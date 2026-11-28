//! The bounded on-policy rollout buffer of SPECS.md Section 7.6.
//!
//! "Training storage MUST expose bounded chunks... it MUST NOT require
//! materializing the entire corpus or a complete replay buffer as one
//! allocation. ... On-policy rollout storage MUST report capacity
//! exhaustion rather than silently overwrite samples before the learner
//! consumes them." This buffer is sized once at construction and
//! [`RolloutBuffer::push`] refuses a transition past that capacity rather
//! than wrapping. The refusal is also *counted*
//! ([`RolloutBuffer::refused`], [`TransitionStore::capacity_accounting`]),
//! so that a truncated rollout leaves a record after the fact and not only
//! at the moment it was truncated.
//! [`crate::ppo::PpoAgent::collect_rollout`] reports the stop itself, in a
//! [`crate::ppo::RolloutReport`] that distinguishes a full buffer from a
//! schema rejection; the count is what survives once that report is gone.
//!
//! It stores `robot_types::transition::Transition` directly — the same type
//! an eventual off-policy store would use — rather than a PPO-specific
//! record, which is what Section 7.6's "same versioned transition and
//! episode schema" for on-policy and off-policy data actually means in
//! practice.

use core::fmt;
use robot_types::tier::Generation;
use robot_types::transition::{RetentionPolicy, Transition, TransitionError, TransitionSchema};

use crate::replay::{CapacityAccounting, SlotRef, TransitionStore};

/// Why a transition could not be stored.
#[derive(Clone, PartialEq, Debug)]
pub enum RolloutError {
    /// The buffer is already at capacity.
    CapacityExhausted {
        /// The configured capacity.
        capacity: usize,
    },
    /// The transition did not match this buffer's schema.
    SchemaRejected(TransitionError),
}

impl fmt::Display for RolloutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CapacityExhausted { capacity } => {
                write!(
                    f,
                    "rollout buffer is at capacity ({capacity}); consume it before pushing more"
                )
            }
            Self::SchemaRejected(e) => write!(f, "{e}"),
        }
    }
}

impl core::error::Error for RolloutError {}

/// A fixed-capacity on-policy rollout buffer.
pub struct RolloutBuffer {
    schema: TransitionSchema,
    capacity: usize,
    transitions: Vec<Transition>,
    // Bumped by `clear`, so a `SlotRef` taken before a collection phase ends
    // is refused afterwards instead of reading the next phase's data. An
    // on-policy buffer never overwrites a live slot (`push` refuses at
    // capacity), so this is the only way one of its references goes stale.
    generation: Generation,
    // Capacity accounting (§7.6 item 1). `accepted` and `refused` are
    // lifetime counters, not per-phase ones, and `clear` does not reset
    // them: a collector that lost samples to a full buffer in phase three
    // must still be able to say so in phase four. There is no `evicted`
    // field because this buffer never evicts — that is the whole point of
    // the refusal.
    accepted: u64,
    refused: u64,
}

impl RolloutBuffer {
    /// Builds an empty buffer, reserving its full capacity up front.
    #[must_use]
    pub fn new(schema: TransitionSchema, capacity: usize) -> Self {
        Self {
            schema,
            capacity,
            transitions: Vec::with_capacity(capacity),
            generation: Generation(1),
            accepted: 0,
            refused: 0,
        }
    }

    /// The buffer's capacity.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Transitions currently stored.
    #[must_use]
    pub fn len(&self) -> usize {
        self.transitions.len()
    }

    /// True when the buffer holds no transitions.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.transitions.is_empty()
    }

    /// Appends one transition, checking it against the schema.
    ///
    /// A refused push is also counted, so a caller that discarded the error
    /// can still learn how many samples capacity cost it — see
    /// [`Self::refused`].
    ///
    /// # Errors
    ///
    /// [`RolloutError::CapacityExhausted`] when the buffer is already full
    /// (§7.6 item 1: "MUST report capacity exhaustion rather than silently
    /// overwrite samples"), and [`RolloutError::SchemaRejected`] when the
    /// schema refuses the transition.
    pub fn push(&mut self, transition: Transition) -> Result<(), RolloutError> {
        if self.transitions.len() >= self.capacity {
            self.refused = self.refused.saturating_add(1);
            return Err(RolloutError::CapacityExhausted {
                capacity: self.capacity,
            });
        }
        self.schema
            .accepts(&transition)
            .map_err(RolloutError::SchemaRejected)?;
        self.transitions.push(transition);
        self.accepted = self.accepted.saturating_add(1);
        Ok(())
    }

    /// Pushes accepted over the buffer's life, across clears.
    #[must_use]
    pub const fn accepted(&self) -> u64 {
        self.accepted
    }

    /// Pushes refused because the buffer was full, over its life.
    ///
    /// The same number as [`CapacityAccounting::refused`], for a caller
    /// holding a `RolloutBuffer` concretely rather than as a
    /// [`TransitionStore`]. A schema rejection is not counted here: it is a
    /// refusal about the transition, not about capacity.
    #[must_use]
    pub const fn refused(&self) -> u64 {
        self.refused
    }

    /// The stored transitions, in collection order.
    #[must_use]
    pub fn as_slice(&self) -> &[Transition] {
        &self.transitions
    }

    /// Empties the buffer for reuse, without releasing its reserved
    /// capacity — the next collection phase allocates nothing new.
    ///
    /// Neither the generation nor the capacity counters are reset: the
    /// generation must keep invalidating references taken before the clear,
    /// and the counters record what the buffer's bound cost over its whole
    /// life, which a per-phase reset would hide from the run that wants to
    /// know whether its rollouts were ever truncated.
    pub fn clear(&mut self) {
        self.transitions.clear();
        self.generation = Generation(self.generation.0 + 1);
    }
}

/// The on-policy buffer reads through the same interface as the replay ring
/// (SPECS.md Section 7.6 item 2: "Storage and sampling MUST be separate
/// interfaces"), so a sampler draws from either without knowing which.
///
/// What a sampler is *not* used for here: PPO's own update consumes
/// [`RolloutBuffer::as_slice`] in collection order, because generalized
/// advantage estimation is a sequential derived view over a trajectory
/// (item 3) and not a sampling strategy — drawing its transitions out of
/// order would compute the wrong advantages. See this crate's README.
impl TransitionStore for RolloutBuffer {
    fn len(&self) -> usize {
        self.transitions.len()
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn slot(&self, index: usize) -> Option<SlotRef> {
        (index < self.transitions.len()).then_some(SlotRef {
            index,
            generation: self.generation,
        })
    }

    fn get(&self, slot: SlotRef) -> Result<&Transition, TransitionError> {
        if slot.generation != self.generation {
            return Err(TransitionError::StaleGeneration {
                expected: slot.generation,
                found: self.generation,
            });
        }
        self.transitions
            .get(slot.index)
            .ok_or(TransitionError::WidthMismatch {
                field: "slot index",
                expected: self.transitions.len(),
                found: slot.index,
            })
    }

    fn retention_policy(&self) -> RetentionPolicy {
        RetentionPolicy::OnPolicyBatch {
            capacity: self.capacity,
        }
    }

    fn capacity_accounting(&self) -> CapacityAccounting {
        CapacityAccounting {
            accepted: self.accepted,
            // An on-policy batch refuses instead of overwriting, so it can
            // never evict; a non-zero value here would be a bug in this
            // buffer, not a tuning choice.
            evicted: 0,
            refused: self.refused,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use robot_types::ids::EnvId;
    use robot_types::rng::SeedStream;
    use robot_types::tier::Generation;
    use robot_types::transition::{
        ActionRepresentation, RewardTerms, Termination, TransitionOrigin,
    };

    fn schema() -> TransitionSchema {
        TransitionSchema {
            schema_version: robot_types::transition::TRANSITION_SCHEMA_VERSION,
            observation_width: 2,
            action_width: 1,
            action_representation: ActionRepresentation::ActuatorSpace,
            robot_profile: "pendulum-fixture/1.0".to_owned(),
        }
    }

    fn transition() -> Transition {
        Transition {
            schema_version: robot_types::transition::TRANSITION_SCHEMA_VERSION,
            episode_id: "ep-0".to_owned(),
            timestep: 0,
            env_id: EnvId::new(0),
            agent: Transition::SOLE_AGENT,
            entity: Transition::SOLE_ENTITY,
            opposing: Vec::new(),
            robot_profile: "pendulum-fixture/1.0".to_owned(),
            observation: vec![0.0, 0.0],
            action: vec![0.1],
            action_representation: ActionRepresentation::ActuatorSpace,
            reward: RewardTerms::new(),
            next_observation: vec![0.0, 0.1],
            termination: Termination::Continuing,
            observation_validity: vec![true, true],
            task_data: Vec::new(),
            origin: TransitionOrigin::CurrentPolicy {
                generation: Generation(0),
            },
            seeds: SeedStream::new(1, 0),
            behavior_log_prob: Some(-0.5),
        }
    }

    #[test]
    fn pushing_past_capacity_reports_exhaustion_rather_than_overwriting() {
        let mut buf = RolloutBuffer::new(schema(), 2);
        buf.push(transition()).unwrap();
        buf.push(transition()).unwrap();
        assert_eq!(buf.len(), 2);
        assert_eq!(
            buf.push(transition()),
            Err(RolloutError::CapacityExhausted { capacity: 2 })
        );
        assert_eq!(buf.len(), 2, "the rejected push must not have been stored");
    }

    #[test]
    fn a_schema_mismatched_transition_is_rejected() {
        let mut buf = RolloutBuffer::new(schema(), 4);
        let mut bad = transition();
        bad.action.push(99.0); // now width 2, schema wants 1
        assert!(matches!(
            buf.push(bad),
            Err(RolloutError::SchemaRejected(_))
        ));
        assert!(buf.is_empty());
    }

    #[test]
    fn a_reference_held_across_a_clear_is_refused() {
        // The on-policy buffer never overwrites a live slot, so a collection
        // phase boundary is the only way one of its references goes stale —
        // and a learner holding a batch across it must be told, not served
        // the next phase's transitions.
        let mut buf = RolloutBuffer::new(schema(), 4);
        buf.push(transition()).unwrap();
        let held = buf.slot(0).expect("slot 0 is occupied");
        assert_eq!(buf.get(held).unwrap().timestep, 0);
        assert_eq!(
            buf.retention_policy(),
            RetentionPolicy::OnPolicyBatch { capacity: 4 }
        );
        assert!(
            !buf.retention_policy().may_overwrite(),
            "on-policy storage reports exhaustion instead of overwriting"
        );

        buf.clear();
        assert!(matches!(
            buf.get(held),
            Err(TransitionError::StaleGeneration { .. })
        ));
        buf.push(transition()).unwrap();
        assert!(
            matches!(buf.get(held), Err(TransitionError::StaleGeneration { .. })),
            "refilling the slot must not revive the old reference"
        );
        let fresh = buf.slot(0).expect("slot 0 is occupied again");
        assert_ne!(fresh.generation, held.generation);
        assert_eq!(buf.get(fresh).unwrap().timestep, 0);
    }

    #[test]
    fn a_sampler_draws_from_the_on_policy_buffer_through_the_store_interface() {
        // The separation itself: one sampler, two retention policies, no
        // knowledge of either on the sampler's side.
        use crate::sampler::{SampleBatch, Sampler, UniformSampler};
        let mut buf = RolloutBuffer::new(schema(), 3);
        for _ in 0..3 {
            buf.push(transition()).unwrap();
        }
        let mut sampler = UniformSampler::new(SeedStream::new(9, 9));
        let mut batch = SampleBatch::new(16);
        sampler.sample_into(&buf, 16, &mut batch).unwrap();
        assert_eq!(batch.len(), 16);
        assert!(batch.samples().iter().all(|s| s.slot.index < 3));
        assert!(batch
            .samples()
            .iter()
            .all(|s| s.source_generation == Some(Generation(0))));
    }

    #[test]
    fn a_fresh_buffer_reports_no_capacity_loss() {
        let buf = RolloutBuffer::new(schema(), 2);
        assert_eq!(buf.capacity_accounting(), CapacityAccounting::default());
        assert!(buf.capacity_accounting().is_lossless());
        assert_eq!(buf.refused(), 0);
        assert_eq!(buf.accepted(), 0);
    }

    #[test]
    fn every_refused_push_is_counted_so_a_truncated_rollout_is_visible() {
        let mut buf = RolloutBuffer::new(schema(), 2);
        buf.push(transition()).unwrap();
        buf.push(transition()).unwrap();
        for _ in 0..3 {
            assert_eq!(
                buf.push(transition()),
                Err(RolloutError::CapacityExhausted { capacity: 2 })
            );
        }
        assert_eq!(
            buf.capacity_accounting(),
            CapacityAccounting {
                accepted: 2,
                evicted: 0,
                refused: 3,
            },
            "on-policy storage never evicts, so the loss is all refusals"
        );
        assert_eq!(buf.capacity_accounting().lost(), 3);
        assert!(!buf.capacity_accounting().is_lossless());
        assert_eq!(buf.refused(), 3);
        assert_eq!(buf.len(), 2, "no refused push was stored");
    }

    #[test]
    fn capacity_counters_survive_a_clear_and_exclude_schema_rejections() {
        let mut buf = RolloutBuffer::new(schema(), 1);
        buf.push(transition()).unwrap();
        assert_eq!(
            buf.push(transition()),
            Err(RolloutError::CapacityExhausted { capacity: 1 })
        );

        // A clear starts a new collection phase but must not erase the
        // record that the previous one lost a sample.
        buf.clear();
        assert!(buf.is_empty());
        assert_eq!(
            buf.capacity_accounting(),
            CapacityAccounting {
                accepted: 1,
                evicted: 0,
                refused: 1,
            }
        );

        // A schema rejection is a refusal about the transition, not about
        // capacity, and must not inflate the capacity counters.
        let mut bad = transition();
        bad.action.push(99.0);
        assert!(matches!(
            buf.push(bad),
            Err(RolloutError::SchemaRejected(_))
        ));
        assert_eq!(buf.refused(), 1, "the schema rejection was not counted");
        assert_eq!(buf.accepted(), 1);
    }

    #[test]
    fn clear_empties_without_losing_capacity() {
        let mut buf = RolloutBuffer::new(schema(), 4);
        buf.push(transition()).unwrap();
        buf.clear();
        assert!(buf.is_empty());
        assert_eq!(buf.capacity(), 4);
        for _ in 0..4 {
            buf.push(transition()).unwrap();
        }
        assert_eq!(buf.len(), 4);
    }
}
