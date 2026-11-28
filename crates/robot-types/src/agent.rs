//! Agent identity and the binding between agents and entities.
//!
//! SPECS.md Section 9.8.2. An [`AgentId`](crate::ids::AgentId) says *who
//! acted*; an [`EntityId`](crate::ids::EntityId) says *which body it acted
//! through*; the robot profile says *what that body is*. The three are
//! separate because a competitive run needs all three and they vary
//! independently: two agents may share one entity (item 3), one agent may be
//! bound to different entities across episodes, and both sides of a symmetric
//! bout carry the same profile.
//!
//! An [`AgentBinding`] is the recorded answer to "which agent drives which
//! actuators of which entity, at which rate, in which action space" that item
//! 2 requires. A [`BindingSet`] is a whole environment's bindings, validated
//! once: item 3 refuses two agents writing one actuator *at binding time*
//! rather than reconciling them per step, because a silent resolution is a
//! composition nobody declared.
//!
//! What this module deliberately does not do: it does not place entities (that
//! is the scene's root placement, Section 9.8.1 item 4, `TODO(ME-04)`), it does
//! not know a profile's actuator count (a binding is validated against a
//! profile by the caller that has one, since this crate is below `robot-model`),
//! and it carries no policy or weights — sharing weights between two agents is
//! a learner's choice and Section 9.8.2 item 4 forbids expressing it by sharing
//! identity.

use core::fmt;

use crate::ids::{ActuatorId, AgentId, EntityId};
use crate::time::Duration;
use crate::transition::ActionRepresentation;

/// One agent's authority over one entity: the actuators it writes, the period
/// it writes them at, and the space its actions live in.
///
/// SPECS.md Section 9.8.2 item 2. One agent per entity is the common case and
/// is built by [`AgentBinding::whole_entity`] from the entity's actuator count.
#[derive(Clone, PartialEq, Debug)]
pub struct AgentBinding {
    /// The acting agent.
    pub agent: AgentId,
    /// The entity it acts through.
    pub entity: EntityId,
    /// The actuators this agent writes, in the order its action vector
    /// supplies them. Disjoint from every other binding on the same entity.
    pub actuators: Vec<ActuatorId>,
    /// The period at which this agent is asked for an action. Agents on one
    /// entity may differ: Section 5.1's tiers are per decision layer, so a
    /// tactical agent and a motor agent on one body is the expected case.
    pub control_period: Duration,
    /// Which space this agent's actions live in.
    pub action: ActionRepresentation,
}

impl AgentBinding {
    /// A binding over an entity's first `actuator_count` actuators, in profile
    /// order: the one-agent-one-entity case.
    #[must_use]
    pub fn whole_entity(
        agent: AgentId,
        entity: EntityId,
        actuator_count: usize,
        control_period: Duration,
        action: ActionRepresentation,
    ) -> Self {
        Self {
            agent,
            entity,
            actuators: (0..actuator_count)
                .map(|i| ActuatorId::new(i as u32))
                .collect(),
            control_period,
            action,
        }
    }

    /// Width of the action vector this binding expects, which is its actuator
    /// count in the actuator space and the latent dimension otherwise.
    #[must_use]
    pub fn action_width(&self) -> usize {
        match &self.action {
            ActionRepresentation::ActuatorSpace => self.actuators.len(),
            ActionRepresentation::LatentSpace(space) => space.dimension,
        }
    }
}

/// Why a set of bindings was refused.
///
/// Every variant is a refusal at construction time. SPECS.md Section 9.8.2
/// item 3 requires exactly that: an unresolved conflict is refused when the
/// binding is built, never resolved at runtime.
#[derive(Clone, PartialEq, Debug)]
pub enum BindingError {
    /// No bindings at all: an environment with no acting agent.
    Empty,
    /// The same agent appeared twice. An agent that drives two entities is two
    /// agents, because its transitions would otherwise be indistinguishable.
    DuplicateAgent {
        /// The repeated agent.
        agent: AgentId,
    },
    /// A binding claimed no actuators.
    NoActuators {
        /// The agent.
        agent: AgentId,
    },
    /// A binding listed one actuator twice.
    RepeatedActuator {
        /// The agent.
        agent: AgentId,
        /// The repeated actuator.
        actuator: ActuatorId,
    },
    /// Two agents claimed the same actuator of one entity with no declared
    /// resolution between them.
    ContestedActuator {
        /// The entity.
        entity: EntityId,
        /// The contested actuator.
        actuator: ActuatorId,
        /// The agent that claimed it first.
        first: AgentId,
        /// The agent that claimed it second.
        second: AgentId,
    },
    /// A control period that is zero, negative or not finite.
    InvalidPeriod {
        /// The agent.
        agent: AgentId,
    },
    /// A latent action space whose declared dimension is zero, which no
    /// decoder can interpret.
    EmptyLatentSpace {
        /// The agent.
        agent: AgentId,
    },
}

impl fmt::Display for BindingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "no agent bindings"),
            Self::DuplicateAgent { agent } => write!(f, "{agent} is bound twice"),
            Self::NoActuators { agent } => write!(f, "{agent} claims no actuators"),
            Self::RepeatedActuator { agent, actuator } => {
                write!(f, "{agent} lists {actuator} twice")
            }
            Self::ContestedActuator {
                entity,
                actuator,
                first,
                second,
            } => write!(
                f,
                "{first} and {second} both write {actuator} of {entity} with no declared resolution"
            ),
            Self::InvalidPeriod { agent } => {
                write!(f, "{agent} has a non-positive or non-finite control period")
            }
            Self::EmptyLatentSpace { agent } => {
                write!(f, "{agent} acts in a latent space of dimension zero")
            }
        }
    }
}

impl core::error::Error for BindingError {}

/// Every binding of one environment, validated as a whole.
#[derive(Clone, PartialEq, Debug)]
pub struct BindingSet {
    bindings: Vec<AgentBinding>,
}

impl BindingSet {
    /// Validates and takes ownership of a set of bindings.
    ///
    /// # Errors
    ///
    /// [`BindingError`], naming the agent or actuator at fault. The checks are
    /// SPECS.md Section 9.8.2 items 2 and 3: every agent distinct, every
    /// binding non-empty and internally consistent, and no two agents writing
    /// one actuator of one entity.
    pub fn new(bindings: Vec<AgentBinding>) -> Result<Self, BindingError> {
        if bindings.is_empty() {
            return Err(BindingError::Empty);
        }
        for (i, b) in bindings.iter().enumerate() {
            if bindings[..i].iter().any(|other| other.agent == b.agent) {
                return Err(BindingError::DuplicateAgent { agent: b.agent });
            }
            if b.actuators.is_empty() {
                return Err(BindingError::NoActuators { agent: b.agent });
            }
            let secs = b.control_period.as_secs_f64();
            if !secs.is_finite() || secs <= 0.0 {
                return Err(BindingError::InvalidPeriod { agent: b.agent });
            }
            if let ActionRepresentation::LatentSpace(space) = &b.action {
                if space.dimension == 0 {
                    return Err(BindingError::EmptyLatentSpace { agent: b.agent });
                }
            }
            for (j, a) in b.actuators.iter().enumerate() {
                if b.actuators[..j].contains(a) {
                    return Err(BindingError::RepeatedActuator {
                        agent: b.agent,
                        actuator: *a,
                    });
                }
            }
            // Against every earlier binding on the same entity: an actuator is
            // contested only within an entity, since two entities have their
            // own actuators under the same indices.
            for other in &bindings[..i] {
                if other.entity != b.entity {
                    continue;
                }
                if let Some(a) = b.actuators.iter().find(|a| other.actuators.contains(a)) {
                    return Err(BindingError::ContestedActuator {
                        entity: b.entity,
                        actuator: *a,
                        first: other.agent,
                        second: b.agent,
                    });
                }
            }
        }
        Ok(Self { bindings })
    }

    /// The bindings, in declaration order.
    #[must_use]
    pub fn bindings(&self) -> &[AgentBinding] {
        &self.bindings
    }

    /// The binding of one agent, if it is bound.
    #[must_use]
    pub fn of_agent(&self, agent: AgentId) -> Option<&AgentBinding> {
        self.bindings.iter().find(|b| b.agent == agent)
    }

    /// Every binding on one entity, in declaration order. More than one is the
    /// several-agents-per-entity case of Section 9.8.2 item 3.
    #[must_use]
    pub fn on_entity(&self, entity: EntityId) -> Vec<&AgentBinding> {
        self.bindings
            .iter()
            .filter(|b| b.entity == entity)
            .collect()
    }

    /// The entities that carry at least one agent, in first-appearance order.
    #[must_use]
    pub fn entities(&self) -> Vec<EntityId> {
        let mut out: Vec<EntityId> = Vec::new();
        for b in &self.bindings {
            if !out.contains(&b.entity) {
                out.push(b.entity);
            }
        }
        out
    }

    /// Whether this set describes more than one entity, which is what makes a
    /// run a multi-entity run under Section 9.8.
    #[must_use]
    pub fn is_multi_entity(&self) -> bool {
        self.entities().len() > 1
    }

    /// The agents bound to every entity other than `entity`: the opposing
    /// sides of a bout from that entity's point of view.
    ///
    /// This is geometry-free and rule-free. It says who else is acting, which
    /// is what a transition records (Section 9.8.2 item 6); it says nothing
    /// about who is an opponent, which is the rule set's business
    /// (Section 9.8.5).
    #[must_use]
    pub fn opposing_agents(&self, entity: EntityId) -> Vec<AgentId> {
        self.bindings
            .iter()
            .filter(|b| b.entity != entity)
            .map(|b| b.agent)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::SchemaVersion;
    use crate::transition::{LatentConstraint, LatentSpaceId};

    fn period() -> Duration {
        Duration::from_millis(20)
    }

    fn one(agent: u32, entity: u32, actuators: &[u32]) -> AgentBinding {
        AgentBinding {
            agent: AgentId::new(agent),
            entity: EntityId::new(entity),
            actuators: actuators.iter().map(|&a| ActuatorId::new(a)).collect(),
            control_period: period(),
            action: ActionRepresentation::ActuatorSpace,
        }
    }

    #[test]
    fn the_one_agent_one_entity_case_is_one_call() {
        let b = AgentBinding::whole_entity(
            AgentId::new(0),
            EntityId::new(0),
            29,
            period(),
            ActionRepresentation::ActuatorSpace,
        );
        assert_eq!(b.actuators.len(), 29);
        assert_eq!(b.action_width(), 29);
        let set = BindingSet::new(vec![b]).unwrap();
        assert!(!set.is_multi_entity());
        assert!(set.opposing_agents(EntityId::new(0)).is_empty());
    }

    #[test]
    fn two_entities_each_with_one_agent_is_the_bout() {
        let set = BindingSet::new(vec![
            AgentBinding::whole_entity(
                AgentId::new(0),
                EntityId::new(0),
                29,
                period(),
                ActionRepresentation::ActuatorSpace,
            ),
            AgentBinding::whole_entity(
                AgentId::new(1),
                EntityId::new(1),
                29,
                period(),
                ActionRepresentation::ActuatorSpace,
            ),
        ])
        .unwrap();
        assert!(set.is_multi_entity());
        assert_eq!(set.entities(), vec![EntityId::new(0), EntityId::new(1)]);
        assert_eq!(set.opposing_agents(EntityId::new(0)), vec![AgentId::new(1)]);
        assert_eq!(set.opposing_agents(EntityId::new(1)), vec![AgentId::new(0)]);
    }

    #[test]
    fn several_agents_share_an_entity_when_their_actuators_are_disjoint() {
        // The tactical/expressive split of Section 9.8.2 item 3: lower body to
        // one agent, upper body to another, on one G1.
        let set = BindingSet::new(vec![one(0, 0, &[0, 1, 2, 3]), one(1, 0, &[4, 5, 6])]).unwrap();
        assert_eq!(set.on_entity(EntityId::new(0)).len(), 2);
        assert!(!set.is_multi_entity());
        // Sharing an entity is not opposition.
        assert!(set.opposing_agents(EntityId::new(0)).is_empty());
    }

    #[test]
    fn two_agents_writing_one_actuator_are_refused_by_name() {
        let err = BindingSet::new(vec![one(0, 0, &[0, 1, 2]), one(1, 0, &[2, 3])]).unwrap_err();
        assert_eq!(
            err,
            BindingError::ContestedActuator {
                entity: EntityId::new(0),
                actuator: ActuatorId::new(2),
                first: AgentId::new(0),
                second: AgentId::new(1),
            }
        );
        assert!(err.to_string().contains("no declared resolution"));
    }

    #[test]
    fn the_same_actuator_index_on_two_entities_is_not_a_conflict() {
        // Entity 1's actuator#0 is a different motor from entity 0's.
        let set = BindingSet::new(vec![one(0, 0, &[0, 1]), one(1, 1, &[0, 1])]).unwrap();
        assert!(set.is_multi_entity());
    }

    #[test]
    fn a_degenerate_binding_is_refused() {
        assert_eq!(
            BindingSet::new(Vec::new()).unwrap_err(),
            BindingError::Empty
        );
        assert_eq!(
            BindingSet::new(vec![one(0, 0, &[])]).unwrap_err(),
            BindingError::NoActuators {
                agent: AgentId::new(0)
            }
        );
        assert_eq!(
            BindingSet::new(vec![one(0, 0, &[1, 1])]).unwrap_err(),
            BindingError::RepeatedActuator {
                agent: AgentId::new(0),
                actuator: ActuatorId::new(1),
            }
        );
        assert_eq!(
            BindingSet::new(vec![one(0, 0, &[0]), one(0, 1, &[0])]).unwrap_err(),
            BindingError::DuplicateAgent {
                agent: AgentId::new(0)
            }
        );
        let mut zero_period = one(0, 0, &[0]);
        zero_period.control_period = Duration::ZERO;
        assert_eq!(
            BindingSet::new(vec![zero_period]).unwrap_err(),
            BindingError::InvalidPeriod {
                agent: AgentId::new(0)
            }
        );
    }

    #[test]
    fn a_latent_binding_reports_the_latent_width_and_refuses_dimension_zero() {
        let space = |dimension| {
            ActionRepresentation::LatentSpace(LatentSpaceId {
                name: "skills".to_owned(),
                version: SchemaVersion::new(1, 0),
                decoder_artifact: "blake3:0".to_owned(),
                dimension,
                constraint: LatentConstraint::UnitHypersphere,
            })
        };
        let mut b = one(0, 0, &[0, 1, 2]);
        b.action = space(32);
        assert_eq!(b.action_width(), 32);
        assert!(BindingSet::new(vec![b.clone()]).is_ok());
        b.action = space(0);
        assert_eq!(
            BindingSet::new(vec![b]).unwrap_err(),
            BindingError::EmptyLatentSpace {
                agent: AgentId::new(0)
            }
        );
    }
}
