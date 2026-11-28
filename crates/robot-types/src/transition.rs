//! The experience and replay storage contract of SPECS.md Section 7.6.
//!
//! "On-policy rollouts and off-policy replay MUST use the same versioned
//! transition and episode schema." This module defines that one schema. The
//! stores themselves live in `robot-learn`; what lives here is the record every
//! store must agree on, because item 7 requires several concurrent stores to be
//! "composable without a second transition format".
//!
//! Three details in the section are load-bearing and are encoded as types:
//!
//! * item 7 — a transition records "which policy or corpus produced them and at
//!   which generation, because a record whose origin is unknown cannot be used
//!   as a behavior target", hence [`TransitionOrigin`];
//! * item 8 — a latent-space action "MUST record the latent-space identity and
//!   version and the decoder artifact required to interpret it", and "a buffer
//!   MUST reject a mixture", hence [`ActionRepresentation`] and
//!   [`TransitionSchema::accepts`];
//! * SPECS.md Section 9.2 — termination and time-limit truncation are distinct,
//!   hence [`Termination`], whose `bootstraps` method is what a return
//!   calculation consults.
//!
//! A fourth, added with SPECS.md Section 9.8: a transition says *which agent*
//! produced it, *which entity* that agent acted through, and what the other
//! sides of the step were, hence [`Transition::agent`], [`Transition::entity`]
//! and [`OpposingSide`]. Section 9.8.2 item 1 is blunt about why — "a store
//! that cannot say which agent produced a transition cannot compute per-side
//! advantages" — and item 6 adds that a self-play run which does not record
//! the opposing side's origin and generation cannot state what it beat. A
//! single-agent transition carries one agent, one entity and no opposing side;
//! [`Transition::SOLE_AGENT`] and [`Transition::SOLE_ENTITY`] are the names
//! single-agent code uses for them, so that a one-agent record is explicit
//! about being one rather than defaulting to a bare zero.

use crate::ids::{AgentId, EntityId};
use crate::rng::SeedStream;
use crate::schema::SchemaVersion;
use crate::tier::Generation;
use core::fmt;

/// The schema version this crate writes for transitions.
pub const TRANSITION_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 0);

/// How an episode step ended.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Termination {
    /// The episode continues.
    Continuing,
    /// A terminal state was reached; the value of the next state is zero.
    Terminal,
    /// A time limit ended the episode; the next state still has value.
    ///
    /// SPECS.md Section 9.2 requires this distinction explicitly, and
    /// PLAN.md Phase 3 lists "Distinguish truncation from terminal failure in
    /// return calculation" as its own work item.
    TimeLimit,
}

impl Termination {
    /// Whether the value of the next state enters the return target.
    #[must_use]
    pub const fn bootstraps(self) -> bool {
        !matches!(self, Self::Terminal)
    }

    /// Whether the episode ends here.
    #[must_use]
    pub const fn ends_episode(self) -> bool {
        !matches!(self, Self::Continuing)
    }

    /// The canonical identifier used in records.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Continuing => "continuing",
            Self::Terminal => "terminal",
            Self::TimeLimit => "time-limit",
        }
    }
}

/// What produced a transition.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum TransitionOrigin {
    /// The policy currently being trained, at a named generation.
    CurrentPolicy {
        /// Learner update count when the transition was collected.
        generation: Generation,
    },
    /// A historical snapshot of the agent's own policy.
    HistoricalPolicy {
        /// Snapshot identity.
        snapshot_id: String,
        /// Generation the snapshot was taken at.
        generation: Generation,
    },
    /// A scripted controller.
    ScriptedPolicy {
        /// Controller identity.
        controller_id: String,
    },
    /// An external corpus, retrieved offline under SPECS.md Section 9.7.
    ///
    /// Every field here is required by Section 9.7.2 item 2: a retrieved
    /// transition is labelled with "its source corpus, source episode,
    /// embodiment and retrieval generation".
    ExternalCorpus {
        /// Corpus identity and revision.
        corpus: String,
        /// Episode within that corpus.
        source_episode: String,
        /// Embodiment the data was produced on. A corpus from another robot is
        /// a cross-embodiment claim under Section 11.1.
        embodiment: String,
        /// Which retrieval pass admitted it.
        retrieval_generation: Generation,
    },
    /// A real robot deployment episode.
    RobotDeployment {
        /// Episode identity in the Section 7.3 records.
        episode_id: String,
        /// Robot profile identity and version.
        robot_profile: String,
    },
}

impl TransitionOrigin {
    /// Whether this origin is the policy currently being optimized.
    #[must_use]
    pub const fn is_on_policy(&self) -> bool {
        matches!(self, Self::CurrentPolicy { .. })
    }

    /// Whether this origin is usable as a behaviour target for supervised
    /// averaging (SPECS.md Section 9.4.2 item 7).
    #[must_use]
    pub const fn is_behavior_target(&self) -> bool {
        matches!(
            self,
            Self::HistoricalPolicy { .. } | Self::ScriptedPolicy { .. }
        )
    }

    /// The embodiment the data came from, where it is known.
    #[must_use]
    pub fn embodiment(&self) -> Option<&str> {
        match self {
            Self::ExternalCorpus { embodiment, .. } => Some(embodiment),
            Self::RobotDeployment { robot_profile, .. } => Some(robot_profile),
            _ => None,
        }
    }

    /// Whether this origin carries an identity a report can name it by.
    ///
    /// SPECS.md Section 9.8.2 item 6 needs this of an opposing side: a
    /// historical snapshot without a snapshot ID, or a scripted opponent
    /// without a controller ID, is an opponent nobody can name afterwards.
    /// The current policy needs no ID (it is the run itself), and a corpus or
    /// deployment origin is identified by its own required fields.
    #[must_use]
    pub fn is_identified(&self) -> bool {
        match self {
            Self::CurrentPolicy { .. } => true,
            Self::HistoricalPolicy { snapshot_id, .. } => !snapshot_id.trim().is_empty(),
            Self::ScriptedPolicy { controller_id } => !controller_id.trim().is_empty(),
            Self::ExternalCorpus {
                corpus,
                source_episode,
                embodiment,
                ..
            } => {
                !corpus.trim().is_empty()
                    && !source_episode.trim().is_empty()
                    && !embodiment.trim().is_empty()
            }
            Self::RobotDeployment {
                episode_id,
                robot_profile,
            } => !episode_id.trim().is_empty() && !robot_profile.trim().is_empty(),
        }
    }

    /// The canonical kind identifier.
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::CurrentPolicy { .. } => "current-policy",
            Self::HistoricalPolicy { .. } => "historical-policy",
            Self::ScriptedPolicy { .. } => "scripted-policy",
            Self::ExternalCorpus { .. } => "external-corpus",
            Self::RobotDeployment { .. } => "robot-deployment",
        }
    }
}

/// The identity of a learned latent action space.
///
/// Inseparable from its decoder: SPECS.md Appendix A.2 defines a latent action
/// space as "identified by version and inseparable from the decoder artifact
/// that interprets it".
#[derive(Clone, PartialEq, Debug)]
pub struct LatentSpaceId {
    /// Stable name of the space.
    pub name: String,
    /// Version of the space.
    pub version: SchemaVersion,
    /// Content identity of the decoder artifact.
    pub decoder_artifact: String,
    /// Dimensionality.
    pub dimension: usize,
    /// The declared bound or manifold constraint.
    pub constraint: LatentConstraint,
}

/// The bound or manifold a latent action is constrained to.
///
/// SPECS.md Section 3 is explicit that this bounds a representation and nothing
/// physical: "A unit-norm latent vector bounds its representation, not joint
/// torques, balance, or contact forces."
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum LatentConstraint {
    /// Components bounded componentwise to `[-bound, bound]`.
    Box {
        /// The bound.
        bound: f64,
    },
    /// Constrained to the unit hypersphere.
    UnitHypersphere,
    /// Constrained to a ball of the given radius.
    Ball {
        /// The radius.
        radius: f64,
    },
}

impl LatentConstraint {
    /// Whether a vector satisfies the constraint, to the given tolerance.
    #[must_use]
    pub fn admits(&self, values: &[f64], tolerance: f64) -> bool {
        if values.iter().any(|v| !v.is_finite()) {
            return false;
        }
        match self {
            Self::Box { bound } => values.iter().all(|v| v.abs() <= bound + tolerance),
            Self::UnitHypersphere => {
                let norm = values.iter().map(|v| v * v).sum::<f64>().sqrt();
                (norm - 1.0).abs() <= tolerance
            }
            Self::Ball { radius } => {
                values.iter().map(|v| v * v).sum::<f64>().sqrt() <= radius + tolerance
            }
        }
    }

    /// The canonical identifier used in records.
    #[must_use]
    pub const fn id(&self) -> &'static str {
        match self {
            Self::Box { .. } => "box",
            Self::UnitHypersphere => "unit-hypersphere",
            Self::Ball { .. } => "ball",
        }
    }
}

/// Which space a transition's action lives in.
#[derive(Clone, PartialEq, Debug)]
pub enum ActionRepresentation {
    /// The actuator action space declared by the robot profile.
    ActuatorSpace,
    /// A learned latent space, with its identity.
    LatentSpace(LatentSpaceId),
}

impl ActionRepresentation {
    /// Whether two representations may share one buffer.
    ///
    /// SPECS.md Section 7.6 item 8: "A latent transition is not interchangeable
    /// with a joint-space transition, and a buffer MUST reject a mixture unless
    /// the schema explicitly carries both."
    #[must_use]
    pub fn interchangeable_with(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::ActuatorSpace, Self::ActuatorSpace) => true,
            (Self::LatentSpace(a), Self::LatentSpace(b)) => a == b,
            _ => false,
        }
    }
}

/// A named reward component.
///
/// SPECS.md Section 9.2: "Log reward terms independently to expose reward
/// exploitation. Persistent torque violations cannot be hidden by a good
/// aggregate return." The aggregate is therefore *derived* from the terms by
/// [`RewardTerms::total`], never stored alongside them where the two could
/// disagree.
#[derive(Clone, PartialEq, Debug)]
pub struct RewardTerm {
    /// Stable, versioned term name from the reward registry.
    pub name: String,
    /// The unweighted value.
    pub value: f64,
    /// The weight applied in the aggregate.
    pub weight: f64,
    /// Whether this term is a style or motion-prior objective.
    ///
    /// SPECS.md Section 9.4.2 item 5: a style score "MUST NOT" be presented as
    /// evidence of feasibility, stability or safety. Marking it in the record is
    /// what lets a report keep that promise mechanically.
    pub is_style_term: bool,
}

/// The reward components of one transition.
#[derive(Clone, Default, PartialEq, Debug)]
pub struct RewardTerms {
    terms: Vec<RewardTerm>,
}

impl RewardTerms {
    /// An empty set.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a term, rejecting a duplicate name.
    pub fn push(&mut self, term: RewardTerm) -> Result<(), TransitionError> {
        if self.terms.iter().any(|t| t.name == term.name) {
            return Err(TransitionError::DuplicateRewardTerm { name: term.name });
        }
        self.terms.push(term);
        Ok(())
    }

    /// The terms.
    #[must_use]
    pub fn terms(&self) -> &[RewardTerm] {
        &self.terms
    }

    /// The weighted sum.
    #[must_use]
    pub fn total(&self) -> f64 {
        self.terms.iter().map(|t| t.value * t.weight).sum()
    }

    /// The weighted sum of the non-style terms only, which is the number a
    /// feasibility or stability claim may be made against.
    #[must_use]
    pub fn task_total(&self) -> f64 {
        self.terms
            .iter()
            .filter(|t| !t.is_style_term)
            .map(|t| t.value * t.weight)
            .sum()
    }

    /// A term by name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&RewardTerm> {
        self.terms.iter().find(|t| t.name == name)
    }
}

/// The declared shape of transitions in a store.
///
/// A store validates every transition against this before admitting it, which is
/// what makes "the same versioned transition and episode schema" enforceable
/// rather than aspirational.
#[derive(Clone, PartialEq, Debug)]
pub struct TransitionSchema {
    /// Schema version.
    pub schema_version: SchemaVersion,
    /// Observation width.
    pub observation_width: usize,
    /// Action width.
    pub action_width: usize,
    /// Which space the actions live in.
    pub action_representation: ActionRepresentation,
    /// Robot profile identity and version these transitions apply to.
    pub robot_profile: String,
}

impl TransitionSchema {
    /// Whether a transition may be admitted to a store with this schema.
    pub fn accepts(&self, t: &Transition) -> Result<(), TransitionError> {
        if !self.schema_version.can_read(t.schema_version) {
            return Err(TransitionError::IncompatibleSchema {
                store: self.schema_version,
                transition: t.schema_version,
            });
        }
        if t.observation.len() != self.observation_width {
            return Err(TransitionError::WidthMismatch {
                field: "observation",
                expected: self.observation_width,
                found: t.observation.len(),
            });
        }
        if t.next_observation.len() != self.observation_width {
            return Err(TransitionError::WidthMismatch {
                field: "next_observation",
                expected: self.observation_width,
                found: t.next_observation.len(),
            });
        }
        if t.action.len() != self.action_width {
            return Err(TransitionError::WidthMismatch {
                field: "action",
                expected: self.action_width,
                found: t.action.len(),
            });
        }
        if !self
            .action_representation
            .interchangeable_with(&t.action_representation)
        {
            return Err(TransitionError::MixedActionSpaces {
                store: Box::new(self.action_representation.clone()),
                transition: Box::new(t.action_representation.clone()),
            });
        }
        if t.robot_profile != self.robot_profile {
            return Err(TransitionError::ProfileMismatch {
                store: self.robot_profile.clone(),
                transition: t.robot_profile.clone(),
            });
        }
        if let ActionRepresentation::LatentSpace(space) = &t.action_representation {
            if !space.constraint.admits(&t.action, 1e-6) {
                return Err(TransitionError::LatentConstraintViolated {
                    constraint: space.constraint,
                });
            }
            if space.dimension != t.action.len() {
                return Err(TransitionError::WidthMismatch {
                    field: "latent_dimension",
                    expected: space.dimension,
                    found: t.action.len(),
                });
            }
        }
        for (i, o) in t.opposing.iter().enumerate() {
            if o.agent == t.agent || o.entity == t.entity {
                return Err(TransitionError::SelfOpposition {
                    agent: t.agent,
                    entity: t.entity,
                });
            }
            if t.opposing[..i].iter().any(|e| e.agent == o.agent) {
                return Err(TransitionError::DuplicateOpposingAgent { agent: o.agent });
            }
            if t.opposing[..i].iter().any(|e| e.entity == o.entity) {
                return Err(TransitionError::DuplicateOpposingEntity { entity: o.entity });
            }
            if !o.origin.is_identified() {
                return Err(TransitionError::UnidentifiedOpposingOrigin {
                    agent: o.agent,
                    kind: o.origin.kind(),
                });
            }
        }
        if let Some(index) = t
            .observation
            .iter()
            .chain(&t.next_observation)
            .chain(&t.action)
            .position(|v| !v.is_finite())
        {
            return Err(TransitionError::NotFinite { index });
        }
        Ok(())
    }
}

/// Another side of the step this transition was collected in.
///
/// SPECS.md Section 9.8.2 item 6: a multi-entity transition records the
/// opposing side's origin "with its snapshot identity and generation", so the
/// held-out accounting of Section 9.4.2 item 6 can be audited after the fact
/// rather than trusted. A bout against the latest snapshot and a bout against
/// a scripted opponent are different experiments, and only the record tells
/// them apart once the run is over.
///
/// "Opposing" here is structural, not adversarial: it is an agent acting
/// through a different entity in the same step. Whether that agent is an
/// opponent is the rule set's business (Section 9.8.5), not this record's.
#[derive(Clone, PartialEq, Debug)]
pub struct OpposingSide {
    /// The other agent.
    pub agent: AgentId,
    /// The entity it acted through, which is not this transition's entity.
    pub entity: EntityId,
    /// What produced its actions, at which generation.
    pub origin: TransitionOrigin,
}

/// One stored transition.
#[derive(Clone, PartialEq, Debug)]
pub struct Transition {
    /// Schema version.
    pub schema_version: SchemaVersion,
    /// Episode this transition belongs to.
    pub episode_id: String,
    /// Timestep within the episode.
    pub timestep: u32,
    /// Environment that produced it.
    pub env_id: crate::ids::EnvId,
    /// The agent that produced the action.
    ///
    /// SPECS.md Section 9.8.2 item 1. Distinct from `env_id`, from `entity`
    /// and from `robot_profile`: two agents in one environment, on one
    /// profile, must still be separable in a store.
    pub agent: AgentId,
    /// The entity the agent acted through.
    pub entity: EntityId,
    /// The other sides of the step, empty for a single-agent transition.
    pub opposing: Vec<OpposingSide>,
    /// Robot profile identity and version.
    pub robot_profile: String,
    /// Observation before the action.
    pub observation: Vec<f64>,
    /// The action.
    pub action: Vec<f64>,
    /// Which space the action lives in.
    pub action_representation: ActionRepresentation,
    /// Reward components.
    pub reward: RewardTerms,
    /// Observation after the action.
    pub next_observation: Vec<f64>,
    /// How the step ended.
    pub termination: Termination,
    /// Per-component validity of the observation.
    pub observation_validity: Vec<bool>,
    /// Task data needed to reproduce reward or goal relabeling.
    pub task_data: Vec<(String, f64)>,
    /// What produced this transition.
    pub origin: TransitionOrigin,
    /// Seed stream of the producing environment.
    pub seeds: SeedStream,
    /// Log-probability of the action under the behaviour policy, where the
    /// algorithm needs it. Absent for corpus data, which has no such policy.
    pub behavior_log_prob: Option<f64>,
}

impl Transition {
    /// The agent of a single-agent run.
    ///
    /// Single-agent code names this instead of writing `AgentId::new(0)`, so
    /// that the one-agent case is a stated case and not an accident of index
    /// zero. SPECS.md Section 9.8.2 item 2 keeps one agent per entity the
    /// simple case; this is what "simple" costs.
    pub const SOLE_AGENT: AgentId = AgentId::new(0);
    /// The entity of a single-entity run.
    pub const SOLE_ENTITY: EntityId = EntityId::new(0);

    /// Whether this transition came from a step with more than one acting
    /// side, which is what makes it a multi-entity record under SPECS.md
    /// Section 9.8.
    #[must_use]
    pub fn is_multi_entity(&self) -> bool {
        !self.opposing.is_empty()
    }

    /// The opposing side acting through `entity`, if it is one of them.
    #[must_use]
    pub fn opposing_on(&self, entity: EntityId) -> Option<&OpposingSide> {
        self.opposing.iter().find(|o| o.entity == entity)
    }

    /// Whether every opposing side's origin is identified well enough to be
    /// named in a report: a historical snapshot has a snapshot ID, a scripted
    /// opponent has a controller ID.
    ///
    /// SPECS.md Section 9.8.2 item 6. An unnamed snapshot is the failure this
    /// catches: "a self-play run cannot state what it beat".
    #[must_use]
    pub fn opposing_sides_are_identified(&self) -> bool {
        self.opposing.iter().all(|o| o.origin.is_identified())
    }
}

/// Why a transition was rejected by a store.
#[derive(Clone, PartialEq, Debug)]
pub enum TransitionError {
    /// A vector width disagreed with the store's schema.
    WidthMismatch {
        /// Which field.
        field: &'static str,
        /// Width the schema declares.
        expected: usize,
        /// Width found.
        found: usize,
    },
    /// The store cannot read this transition's schema version.
    IncompatibleSchema {
        /// Store's version.
        store: SchemaVersion,
        /// Transition's version.
        transition: SchemaVersion,
    },
    /// A latent and a joint-space transition were offered to one buffer.
    ///
    /// Boxed: [`ActionRepresentation::LatentSpace`] carries a
    /// [`LatentSpaceId`] with two owned strings, which otherwise makes this
    /// the dominant variant of `TransitionError` and inflates every `Result`
    /// that returns it — including the hot-ish per-transition `accepts`
    /// check — regardless of which variant actually occurs.
    MixedActionSpaces {
        /// Store's representation.
        store: Box<ActionRepresentation>,
        /// Transition's representation.
        transition: Box<ActionRepresentation>,
    },
    /// The transition came from a different robot profile.
    ProfileMismatch {
        /// Store's profile.
        store: String,
        /// Transition's profile.
        transition: String,
    },
    /// A latent action fell outside its declared constraint.
    LatentConstraintViolated {
        /// The constraint.
        constraint: LatentConstraint,
    },
    /// A component was NaN or infinite.
    NotFinite {
        /// Index into the concatenated observation/action vectors.
        index: usize,
    },
    /// Two reward terms shared a name.
    DuplicateRewardTerm {
        /// The repeated name.
        name: String,
    },
    /// A sampled reference pointed at overwritten storage.
    ///
    /// SPECS.md Section 7.6 item 2: "stale or overwritten references MUST be
    /// rejected".
    StaleGeneration {
        /// Generation the reference expected.
        expected: Generation,
        /// Generation present in storage.
        found: Generation,
    },
    /// A transition named itself as its own opposing side.
    ///
    /// SPECS.md Section 9.8.2: an agent acts through one entity, and an
    /// opposing side acts through a different one. A record that opposes
    /// itself has lost track of which side it is.
    SelfOpposition {
        /// The agent and entity that appeared on both sides.
        agent: AgentId,
        /// The entity.
        entity: EntityId,
    },
    /// One agent appeared twice among the opposing sides.
    DuplicateOpposingAgent {
        /// The repeated agent.
        agent: AgentId,
    },
    /// Two opposing sides claimed the same entity.
    DuplicateOpposingEntity {
        /// The repeated entity.
        entity: EntityId,
    },
    /// An opposing side's origin carries no identity to name it by.
    ///
    /// SPECS.md Section 9.8.2 item 6: a historical snapshot MUST carry its
    /// snapshot identity and a scripted opponent its controller identity,
    /// because an opposing side nobody can name cannot be audited against the
    /// held-out pool of Section 9.4.2 item 6.
    UnidentifiedOpposingOrigin {
        /// The agent whose origin is unnamed.
        agent: AgentId,
        /// The origin's canonical kind.
        kind: &'static str,
    },
    /// An on-policy store filled before the learner consumed it.
    ///
    /// SPECS.md Section 7.6 item 1: on-policy storage "MUST report capacity
    /// exhaustion rather than silently overwrite samples".
    CapacityExhausted {
        /// The store's capacity.
        capacity: usize,
    },
}

impl fmt::Display for TransitionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WidthMismatch {
                field,
                expected,
                found,
            } => {
                write!(f, "{field}: expected width {expected}, found {found}")
            }
            Self::IncompatibleSchema { store, transition } => {
                write!(f, "store reads {store}, transition declares {transition}")
            }
            Self::MixedActionSpaces { store, transition } => write!(
                f,
                "store holds {store:?} actions, transition carries {transition:?}; \
                 a buffer must reject a mixture"
            ),
            Self::ProfileMismatch { store, transition } => {
                write!(
                    f,
                    "store is for {store:?}, transition came from {transition:?}"
                )
            }
            Self::LatentConstraintViolated { constraint } => {
                write!(
                    f,
                    "latent action violates its {} constraint",
                    constraint.id()
                )
            }
            Self::NotFinite { index } => write!(f, "component {index} is not finite"),
            Self::DuplicateRewardTerm { name } => write!(f, "duplicate reward term {name:?}"),
            Self::StaleGeneration { expected, found } => {
                write!(
                    f,
                    "stale reference: expected {expected}, storage holds {found}"
                )
            }
            Self::CapacityExhausted { capacity } => {
                write!(f, "on-policy storage exhausted at capacity {capacity}")
            }
            Self::SelfOpposition { agent, entity } => {
                write!(f, "{agent} on {entity} is listed as its own opposing side")
            }
            Self::DuplicateOpposingAgent { agent } => {
                write!(f, "{agent} appears twice among the opposing sides")
            }
            Self::DuplicateOpposingEntity { entity } => {
                write!(f, "two opposing sides act through {entity}")
            }
            Self::UnidentifiedOpposingOrigin { agent, kind } => write!(
                f,
                "{agent}'s opposing origin is a {kind} with no identity to name it by"
            ),
        }
    }
}

impl core::error::Error for TransitionError {}

/// How a store retains what it is given.
///
/// SPECS.md Section 7.6 item 7: "each store declares its retention policy
/// (bounded ring, reservoir, append-only corpus), its admission rule, and
/// whether its contents are drawn from the current policy, a historical policy
/// or an external corpus."
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RetentionPolicy {
    /// A fixed-capacity ring that overwrites the oldest entry.
    BoundedRing {
        /// Capacity in transitions.
        capacity: usize,
    },
    /// A reservoir sample with the declared capacity.
    Reservoir {
        /// Capacity in transitions.
        capacity: usize,
    },
    /// An append-only corpus that never evicts.
    AppendOnlyCorpus,
    /// On-policy storage that reports exhaustion instead of overwriting.
    OnPolicyBatch {
        /// Capacity in transitions.
        capacity: usize,
    },
}

impl RetentionPolicy {
    /// Whether this policy may overwrite unconsumed samples.
    #[must_use]
    pub const fn may_overwrite(self) -> bool {
        matches!(self, Self::BoundedRing { .. } | Self::Reservoir { .. })
    }

    /// The declared capacity, where the policy is bounded.
    #[must_use]
    pub const fn capacity(self) -> Option<usize> {
        match self {
            Self::BoundedRing { capacity }
            | Self::Reservoir { capacity }
            | Self::OnPolicyBatch { capacity } => Some(capacity),
            Self::AppendOnlyCorpus => None,
        }
    }

    /// The canonical identifier used in records.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::BoundedRing { .. } => "bounded-ring",
            Self::Reservoir { .. } => "reservoir",
            Self::AppendOnlyCorpus => "append-only-corpus",
            Self::OnPolicyBatch { .. } => "on-policy-batch",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ids::EnvId;

    fn schema() -> TransitionSchema {
        TransitionSchema {
            schema_version: TRANSITION_SCHEMA_VERSION,
            observation_width: 3,
            action_width: 2,
            action_representation: ActionRepresentation::ActuatorSpace,
            robot_profile: "fixture-arm/1.0".to_owned(),
        }
    }

    fn transition() -> Transition {
        Transition {
            schema_version: TRANSITION_SCHEMA_VERSION,
            episode_id: "ep-1".to_owned(),
            timestep: 0,
            env_id: EnvId::new(0),
            agent: Transition::SOLE_AGENT,
            entity: Transition::SOLE_ENTITY,
            opposing: Vec::new(),
            robot_profile: "fixture-arm/1.0".to_owned(),
            observation: vec![0.0, 1.0, 2.0],
            action: vec![0.1, -0.1],
            action_representation: ActionRepresentation::ActuatorSpace,
            reward: RewardTerms::new(),
            next_observation: vec![0.1, 1.1, 2.1],
            termination: Termination::Continuing,
            observation_validity: vec![true; 3],
            task_data: Vec::new(),
            origin: TransitionOrigin::CurrentPolicy {
                generation: Generation(4),
            },
            seeds: SeedStream::new(1, 0),
            behavior_log_prob: Some(-1.2),
        }
    }

    fn latent_space() -> LatentSpaceId {
        LatentSpaceId {
            name: "boxing-latent".to_owned(),
            version: SchemaVersion::new(1, 0),
            decoder_artifact: "sha256:deadbeef".to_owned(),
            dimension: 2,
            constraint: LatentConstraint::UnitHypersphere,
        }
    }

    #[test]
    fn truncation_bootstraps_and_termination_does_not() {
        assert!(Termination::TimeLimit.bootstraps());
        assert!(Termination::Continuing.bootstraps());
        assert!(!Termination::Terminal.bootstraps());
        assert!(Termination::TimeLimit.ends_episode());
        assert!(!Termination::Continuing.ends_episode());
    }

    #[test]
    fn a_well_formed_transition_is_admitted() {
        assert!(schema().accepts(&transition()).is_ok());
    }

    #[test]
    fn a_latent_transition_is_rejected_by_a_joint_space_buffer() {
        let mut t = transition();
        t.action_representation = ActionRepresentation::LatentSpace(latent_space());
        t.action = vec![1.0, 0.0];
        assert!(matches!(
            schema().accepts(&t),
            Err(TransitionError::MixedActionSpaces { .. })
        ));
    }

    #[test]
    fn a_latent_buffer_enforces_the_declared_constraint() {
        let space = latent_space();
        let latent_schema = TransitionSchema {
            action_representation: ActionRepresentation::LatentSpace(space.clone()),
            ..schema()
        };
        let mut t = transition();
        t.action_representation = ActionRepresentation::LatentSpace(space);
        t.action = vec![1.0, 0.0];
        assert!(latent_schema.accepts(&t).is_ok());

        t.action = vec![0.3, 0.3];
        assert!(matches!(
            latent_schema.accepts(&t),
            Err(TransitionError::LatentConstraintViolated { .. })
        ));
    }

    #[test]
    fn two_latent_spaces_of_different_versions_do_not_mix() {
        let a = latent_space();
        let mut b = latent_space();
        b.version = SchemaVersion::new(2, 0);
        assert!(!ActionRepresentation::LatentSpace(a.clone())
            .interchangeable_with(&ActionRepresentation::LatentSpace(b)));
        assert!(ActionRepresentation::LatentSpace(a.clone())
            .interchangeable_with(&ActionRepresentation::LatentSpace(a)));
    }

    #[test]
    fn latent_constraints_check_what_they_claim() {
        assert!(LatentConstraint::UnitHypersphere.admits(&[1.0, 0.0], 1e-9));
        assert!(!LatentConstraint::UnitHypersphere.admits(&[0.5, 0.0], 1e-9));
        assert!(LatentConstraint::Box { bound: 1.0 }.admits(&[1.0, -1.0], 1e-9));
        assert!(!LatentConstraint::Box { bound: 1.0 }.admits(&[1.5, 0.0], 1e-9));
        assert!(LatentConstraint::Ball { radius: 2.0 }.admits(&[1.0, 1.0], 1e-9));
        assert!(!LatentConstraint::Ball { radius: 1.0 }.admits(&[1.0, 1.0], 1e-9));
        assert!(!LatentConstraint::Box { bound: 1.0 }.admits(&[f64::NAN], 1e-9));
    }

    #[test]
    fn a_transition_from_another_profile_is_rejected() {
        let mut t = transition();
        t.robot_profile = "other-robot/2.0".to_owned();
        assert!(matches!(
            schema().accepts(&t),
            Err(TransitionError::ProfileMismatch { .. })
        ));
    }

    #[test]
    fn nonfinite_components_are_rejected() {
        let mut t = transition();
        t.action[1] = f64::INFINITY;
        assert!(matches!(
            schema().accepts(&t),
            Err(TransitionError::NotFinite { .. })
        ));
    }

    #[test]
    fn widths_are_checked_on_every_vector() {
        let mut t = transition();
        t.next_observation.pop();
        assert!(matches!(
            schema().accepts(&t),
            Err(TransitionError::WidthMismatch {
                field: "next_observation",
                ..
            })
        ));
    }

    #[test]
    fn a_newer_transition_schema_is_refused() {
        let mut t = transition();
        t.schema_version = SchemaVersion::new(1, 7);
        assert!(matches!(
            schema().accepts(&t),
            Err(TransitionError::IncompatibleSchema { .. })
        ));
    }

    #[test]
    fn style_terms_are_excluded_from_the_task_total() {
        let mut r = RewardTerms::new();
        r.push(RewardTerm {
            name: "tracking".to_owned(),
            value: 2.0,
            weight: 1.0,
            is_style_term: false,
        })
        .unwrap();
        r.push(RewardTerm {
            name: "amp_style".to_owned(),
            value: 10.0,
            weight: 0.5,
            is_style_term: true,
        })
        .unwrap();
        assert!((r.total() - 7.0).abs() < 1e-12);
        assert!((r.task_total() - 2.0).abs() < 1e-12);
        assert!(r.get("tracking").is_some());
        assert!(r.get("absent").is_none());
    }

    #[test]
    fn duplicate_reward_terms_are_rejected() {
        let mut r = RewardTerms::new();
        let term = RewardTerm {
            name: "tracking".to_owned(),
            value: 1.0,
            weight: 1.0,
            is_style_term: false,
        };
        r.push(term.clone()).unwrap();
        assert!(matches!(
            r.push(term),
            Err(TransitionError::DuplicateRewardTerm { .. })
        ));
    }

    #[test]
    fn origins_distinguish_behavior_targets_from_on_policy_data() {
        assert!(TransitionOrigin::CurrentPolicy {
            generation: Generation(0)
        }
        .is_on_policy());
        let hist = TransitionOrigin::HistoricalPolicy {
            snapshot_id: "snap-9".to_owned(),
            generation: Generation(9),
        };
        assert!(hist.is_behavior_target());
        assert!(!hist.is_on_policy());
        assert_eq!(hist.kind(), "historical-policy");
    }

    #[test]
    fn corpus_origins_carry_their_embodiment() {
        let origin = TransitionOrigin::ExternalCorpus {
            corpus: "amass@rev7".to_owned(),
            source_episode: "cmu/02_05".to_owned(),
            embodiment: "human-skeleton".to_owned(),
            retrieval_generation: Generation(2),
        };
        assert_eq!(origin.embodiment(), Some("human-skeleton"));
        assert!(!origin.is_on_policy());
        assert!(!origin.is_behavior_target());
    }

    #[test]
    fn retention_policies_declare_their_overwrite_behavior() {
        assert!(RetentionPolicy::BoundedRing { capacity: 8 }.may_overwrite());
        assert!(!RetentionPolicy::OnPolicyBatch { capacity: 8 }.may_overwrite());
        assert!(!RetentionPolicy::AppendOnlyCorpus.may_overwrite());
        assert_eq!(
            RetentionPolicy::Reservoir { capacity: 4 }.capacity(),
            Some(4)
        );
        assert_eq!(RetentionPolicy::AppendOnlyCorpus.capacity(), None);
    }

    fn opposing(agent: u32, entity: u32, origin: TransitionOrigin) -> OpposingSide {
        OpposingSide {
            agent: AgentId::new(agent),
            entity: EntityId::new(entity),
            origin,
        }
    }

    #[test]
    fn a_single_agent_transition_names_its_one_agent_and_has_no_opposing_side() {
        let t = transition();
        assert_eq!(t.agent, Transition::SOLE_AGENT);
        assert_eq!(t.entity, Transition::SOLE_ENTITY);
        assert!(!t.is_multi_entity());
        assert!(t.opposing_sides_are_identified());
        assert!(schema().accepts(&t).is_ok());
    }

    #[test]
    fn a_two_sided_transition_is_admitted_and_names_the_other_side() {
        let mut t = transition();
        t.agent = AgentId::new(7);
        t.entity = EntityId::new(1);
        t.opposing = vec![opposing(
            3,
            0,
            TransitionOrigin::HistoricalPolicy {
                snapshot_id: "gen-12".to_owned(),
                generation: Generation(12),
            },
        )];
        assert!(schema().accepts(&t).is_ok());
        assert!(t.is_multi_entity());
        let other = t.opposing_on(EntityId::new(0)).expect("the other side");
        assert_eq!(other.agent, AgentId::new(3));
        assert!(!other.origin.is_on_policy());
        assert!(other.origin.is_behavior_target());
        assert!(t.opposing_on(EntityId::new(5)).is_none());
    }

    #[test]
    fn a_transition_that_opposes_itself_is_refused() {
        let mut t = transition();
        // Same agent on the other side.
        t.opposing = vec![opposing(
            Transition::SOLE_AGENT.index(),
            1,
            TransitionOrigin::CurrentPolicy {
                generation: Generation(4),
            },
        )];
        assert_eq!(
            schema().accepts(&t),
            Err(TransitionError::SelfOpposition {
                agent: Transition::SOLE_AGENT,
                entity: Transition::SOLE_ENTITY,
            })
        );
        // Same entity on the other side: two agents on one body are a shared
        // binding, not opposition (`agent::BindingSet` owns that case).
        t.opposing = vec![opposing(
            9,
            Transition::SOLE_ENTITY.index(),
            TransitionOrigin::CurrentPolicy {
                generation: Generation(4),
            },
        )];
        assert!(matches!(
            schema().accepts(&t),
            Err(TransitionError::SelfOpposition { .. })
        ));
    }

    #[test]
    fn a_repeated_opposing_agent_or_entity_is_refused() {
        let gen = || TransitionOrigin::CurrentPolicy {
            generation: Generation(4),
        };
        let mut t = transition();
        t.agent = AgentId::new(5);
        t.entity = EntityId::new(5);
        t.opposing = vec![opposing(1, 1, gen()), opposing(1, 2, gen())];
        assert_eq!(
            schema().accepts(&t),
            Err(TransitionError::DuplicateOpposingAgent {
                agent: AgentId::new(1)
            })
        );
        t.opposing = vec![opposing(1, 1, gen()), opposing(2, 1, gen())];
        assert_eq!(
            schema().accepts(&t),
            Err(TransitionError::DuplicateOpposingEntity {
                entity: EntityId::new(1)
            })
        );
    }

    #[test]
    fn an_unnamed_opposing_snapshot_is_refused_so_a_run_can_state_what_it_beat() {
        let mut t = transition();
        t.agent = AgentId::new(5);
        t.entity = EntityId::new(5);
        t.opposing = vec![opposing(
            1,
            1,
            TransitionOrigin::HistoricalPolicy {
                snapshot_id: "   ".to_owned(),
                generation: Generation(3),
            },
        )];
        assert_eq!(
            schema().accepts(&t),
            Err(TransitionError::UnidentifiedOpposingOrigin {
                agent: AgentId::new(1),
                kind: "historical-policy",
            })
        );
        assert!(!t.opposing_sides_are_identified());
        // A scripted opponent needs its controller ID for the same reason.
        t.opposing = vec![opposing(
            1,
            1,
            TransitionOrigin::ScriptedPolicy {
                controller_id: String::new(),
            },
        )];
        assert!(matches!(
            schema().accepts(&t),
            Err(TransitionError::UnidentifiedOpposingOrigin {
                kind: "scripted-policy",
                ..
            })
        ));
        // Named, and it is admitted.
        t.opposing = vec![opposing(
            1,
            1,
            TransitionOrigin::ScriptedPolicy {
                controller_id: "circler/1".to_owned(),
            },
        )];
        assert!(schema().accepts(&t).is_ok());
    }

    #[test]
    fn the_current_policy_needs_no_snapshot_id_but_a_corpus_needs_its_fields() {
        assert!(TransitionOrigin::CurrentPolicy {
            generation: Generation(0)
        }
        .is_identified());
        assert!(!TransitionOrigin::ExternalCorpus {
            corpus: "cmu/1".to_owned(),
            source_episode: String::new(),
            embodiment: "g1".to_owned(),
            retrieval_generation: Generation(1),
        }
        .is_identified());
        assert!(!TransitionOrigin::RobotDeployment {
            episode_id: "ep".to_owned(),
            robot_profile: " ".to_owned(),
        }
        .is_identified());
    }
}
