//! The store half of SPECS.md Section 7.6 item 2's "storage and sampling MUST
//! be separate interfaces": a read interface every store offers, and the
//! preallocated fixed-capacity replay ring of item 1.
//!
//! [`TransitionStore`] is the whole surface a sampler needs — how many slots
//! are occupied, which [`SlotRef`] each holds, and the transition behind a
//! reference. It deliberately says nothing about retention: [`ReplayRing`]
//! overwrites its oldest entry, [`crate::rollout::RolloutBuffer`] refuses a
//! push past capacity, and a sampler works over either without knowing which.
//!
//! **Generations are what make a reference checkable.** Item 1 asks for
//! "explicit overwrite and generation-ID semantics" and item 2 for "stale or
//! overwritten references MUST be rejected". A [`SlotRef`] therefore names a
//! slot *and* the generation that occupied it when the reference was taken.
//! The ring bumps a slot's generation on every write, so a reference into a
//! slot that has since been overwritten fails
//! [`robot_types::transition::TransitionError::StaleGeneration`] rather than
//! silently reading whatever now lives there — the failure mode that makes a
//! prioritized replay buffer train on the wrong transition.
//!
//! Nothing here is reachable from the control path (item 6): this crate is a
//! training dependency, and `robot-control` does not depend on it.

use core::fmt;

use robot_types::tier::Generation;
use robot_types::transition::{RetentionPolicy, Transition, TransitionError, TransitionSchema};

/// A checkable reference to one stored transition.
///
/// The generation is the store's own write counter for that slot, not the
/// policy generation of [`robot_types::transition::TransitionOrigin`]; a
/// batch records both, because they answer different questions ("is this
/// reference still valid" against "which policy produced this data").
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SlotRef {
    /// Slot index within the store.
    pub index: usize,
    /// The store's generation for that slot when the reference was taken.
    pub generation: Generation,
}

/// The read interface a sampler needs, independent of retention policy.
pub trait TransitionStore {
    /// Slots currently holding a transition.
    fn len(&self) -> usize;

    /// Whether the store holds nothing.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The store's slot count — the index space [`Self::slot`] addresses.
    fn capacity(&self) -> usize;

    /// The reference held by `index`, or `None` when that slot is empty or
    /// out of range.
    fn slot(&self, index: usize) -> Option<SlotRef>;

    /// The transition behind `slot`.
    ///
    /// # Errors
    ///
    /// [`TransitionError::StaleGeneration`] when the slot has been
    /// overwritten (or the store cleared) since the reference was taken, and
    /// [`TransitionError::WidthMismatch`] naming `slot index` when the index
    /// is out of range or empty.
    fn get(&self, slot: SlotRef) -> Result<&Transition, TransitionError>;

    /// The retention policy this store declares (item 7).
    fn retention_policy(&self) -> RetentionPolicy;
}

/// An out-of-range or empty slot, as a typed error rather than a panic.
fn no_such_slot(index: usize, capacity: usize) -> TransitionError {
    TransitionError::WidthMismatch {
        field: "slot index",
        expected: capacity,
        found: index,
    }
}

/// Why a push into a replay ring failed.
#[derive(Clone, PartialEq, Debug)]
pub enum ReplayError {
    /// A ring of zero capacity can hold nothing; the condition is reported at
    /// push time rather than making every later read an `Option`.
    ZeroCapacity,
    /// The transition did not match the ring's schema.
    SchemaRejected(TransitionError),
}

impl fmt::Display for ReplayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroCapacity => f.write_str("replay ring has zero capacity"),
            Self::SchemaRejected(e) => write!(f, "{e}"),
        }
    }
}

impl core::error::Error for ReplayError {}

/// A preallocated fixed-capacity replay ring with explicit overwrite.
///
/// SPECS.md Section 7.6 item 1: "The initial in-memory replay implementation
/// SHOULD use preallocated fixed-capacity ring storage with explicit
/// overwrite and generation-ID semantics." Both vectors are sized once at
/// construction and never grow; a push past capacity overwrites the oldest
/// slot and says so through [`Self::overwritten`], which is the documented
/// difference from the on-policy buffer's refusal.
pub struct ReplayRing {
    schema: TransitionSchema,
    slots: Vec<Option<Transition>>,
    generations: Vec<Generation>,
    next: usize,
    len: usize,
    written: u64,
    overwritten: u64,
}

impl ReplayRing {
    /// A ring of `capacity` slots, fully preallocated.
    #[must_use]
    pub fn new(schema: TransitionSchema, capacity: usize) -> Self {
        let mut slots = Vec::with_capacity(capacity);
        slots.resize_with(capacity, || None);
        Self {
            schema,
            slots,
            generations: vec![Generation(0); capacity],
            next: 0,
            len: 0,
            written: 0,
            overwritten: 0,
        }
    }

    /// Stores one transition, overwriting the oldest slot when full.
    ///
    /// The returned [`SlotRef`] is the only valid way to read it back, and
    /// stops being valid as soon as that slot is written again.
    ///
    /// # Errors
    ///
    /// [`ReplayError::ZeroCapacity`] for a ring with no slots, and
    /// [`ReplayError::SchemaRejected`] when the schema refuses the
    /// transition (width, schema version, action space, profile).
    pub fn push(&mut self, transition: Transition) -> Result<SlotRef, ReplayError> {
        if self.slots.is_empty() {
            return Err(ReplayError::ZeroCapacity);
        }
        self.schema
            .accepts(&transition)
            .map_err(ReplayError::SchemaRejected)?;
        let index = self.next;
        if self.slots[index].is_some() {
            self.overwritten += 1;
        } else {
            self.len += 1;
        }
        // Every write bumps the slot's generation, which is what invalidates
        // any reference taken before it.
        self.generations[index] = Generation(self.generations[index].0 + 1);
        self.slots[index] = Some(transition);
        self.next = (index + 1) % self.slots.len();
        self.written += 1;
        Ok(SlotRef {
            index,
            generation: self.generations[index],
        })
    }

    /// Total pushes accepted over the ring's life.
    #[must_use]
    pub const fn written(&self) -> u64 {
        self.written
    }

    /// How many pushes overwrote an occupied slot.
    #[must_use]
    pub const fn overwritten(&self) -> u64 {
        self.overwritten
    }

    /// Drops every stored transition, invalidating outstanding references.
    ///
    /// Generations are *not* reset: a reference taken before the clear must
    /// stay refusable afterwards, which resetting to zero would undo.
    pub fn clear(&mut self) {
        for (slot, generation) in self.slots.iter_mut().zip(&mut self.generations) {
            if slot.take().is_some() {
                *generation = Generation(generation.0 + 1);
            }
        }
        self.next = 0;
        self.len = 0;
    }
}

impl TransitionStore for ReplayRing {
    fn len(&self) -> usize {
        self.len
    }

    fn capacity(&self) -> usize {
        self.slots.len()
    }

    fn slot(&self, index: usize) -> Option<SlotRef> {
        self.slots.get(index)?.as_ref().map(|_| SlotRef {
            index,
            generation: self.generations[index],
        })
    }

    fn get(&self, slot: SlotRef) -> Result<&Transition, TransitionError> {
        let stored = self
            .slots
            .get(slot.index)
            .ok_or_else(|| no_such_slot(slot.index, self.slots.len()))?;
        let generation = self.generations[slot.index];
        if generation != slot.generation {
            return Err(TransitionError::StaleGeneration {
                expected: slot.generation,
                found: generation,
            });
        }
        stored
            .as_ref()
            .ok_or_else(|| no_such_slot(slot.index, self.slots.len()))
    }

    fn retention_policy(&self) -> RetentionPolicy {
        RetentionPolicy::BoundedRing {
            capacity: self.slots.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{schema, transition_at};

    #[test]
    fn a_reference_into_an_overwritten_slot_is_refused_by_name() {
        let mut ring = ReplayRing::new(schema(), 2);
        let first = ring.push(transition_at(0)).unwrap();
        ring.push(transition_at(1)).unwrap();
        assert_eq!(ring.get(first).unwrap().timestep, 0);

        // The third push wraps onto slot 0 and must invalidate `first`.
        let third = ring.push(transition_at(2)).unwrap();
        assert_eq!(third.index, first.index);
        assert_eq!(
            ring.get(first),
            Err(TransitionError::StaleGeneration {
                expected: Generation(1),
                found: Generation(2),
            })
        );
        assert_eq!(
            ring.get(third).unwrap().timestep,
            2,
            "the current reference still reads the slot"
        );
        assert_eq!(ring.overwritten(), 1);
        assert_eq!(ring.written(), 3);
        assert_eq!(ring.len(), 2, "a wrap does not change occupancy");
    }

    #[test]
    fn the_ring_overwrites_oldest_first_and_never_grows() {
        let mut ring = ReplayRing::new(schema(), 3);
        for t in 0..7 {
            ring.push(transition_at(t)).unwrap();
        }
        assert_eq!(ring.capacity(), 3);
        assert_eq!(ring.len(), 3);
        // After seven pushes into three slots the survivors are 4, 5, 6.
        let mut steps: Vec<u32> = (0..ring.capacity())
            .filter_map(|i| ring.slot(i))
            .map(|s| ring.get(s).unwrap().timestep)
            .collect();
        steps.sort_unstable();
        assert_eq!(steps, vec![4, 5, 6]);
        assert_eq!(ring.overwritten(), 4);
    }

    #[test]
    fn clearing_invalidates_outstanding_references() {
        let mut ring = ReplayRing::new(schema(), 2);
        let held = ring.push(transition_at(0)).unwrap();
        ring.clear();
        assert!(ring.is_empty());
        assert!(matches!(
            ring.get(held),
            Err(TransitionError::StaleGeneration { .. })
        ));
        // Reusing the ring hands out references that do not collide with the
        // invalidated one.
        let fresh = ring.push(transition_at(1)).unwrap();
        assert_ne!(fresh.generation, held.generation);
        assert_eq!(ring.get(fresh).unwrap().timestep, 1);
    }

    #[test]
    fn an_out_of_range_or_empty_slot_is_an_error_not_a_panic() {
        let ring = ReplayRing::new(schema(), 2);
        assert!(ring.slot(0).is_none(), "nothing is stored yet");
        assert!(ring.slot(99).is_none());
        assert!(matches!(
            ring.get(SlotRef {
                index: 99,
                generation: Generation(1)
            }),
            Err(TransitionError::WidthMismatch { .. })
        ));
    }

    #[test]
    fn a_zero_capacity_ring_refuses_rather_than_pretending_to_store() {
        let mut ring = ReplayRing::new(schema(), 0);
        assert_eq!(ring.push(transition_at(0)), Err(ReplayError::ZeroCapacity));
        assert_eq!(ring.capacity(), 0);
        assert!(ring.is_empty());
    }

    #[test]
    fn a_schema_mismatched_transition_is_refused() {
        let mut ring = ReplayRing::new(schema(), 2);
        let mut bad = transition_at(0);
        bad.action.push(9.0);
        assert!(matches!(
            ring.push(bad),
            Err(ReplayError::SchemaRejected(_))
        ));
        assert!(ring.is_empty());
    }

    #[test]
    fn the_ring_declares_its_retention_policy() {
        let ring = ReplayRing::new(schema(), 8);
        assert_eq!(
            ring.retention_policy(),
            RetentionPolicy::BoundedRing { capacity: 8 }
        );
        assert!(
            ring.retention_policy().may_overwrite(),
            "a ring is exactly the policy that may overwrite"
        );
    }
}
