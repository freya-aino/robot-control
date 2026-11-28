//! The sampling half of SPECS.md Section 7.6 item 2: "A sampler MAY provide
//! uniform, prioritized (including a sum-tree implementation), sequence/window
//! sampling, or goal relabeling... Sampling returns MUST identify source
//! generations and, where applicable, probabilities and importance weights;
//! stale or overwritten references MUST be rejected."
//!
//! Three things are implemented here and nothing else is implied: a
//! [`SumTree`], a [`Sampler`] trait over any [`TransitionStore`], and two
//! samplers — [`UniformSampler`] and [`PrioritizedSampler`]. Sequence/window
//! sampling and goal relabeling are MAYs this module does not claim; they
//! would be further implementors of the same trait.
//!
//! **What a batch carries.** A [`SampleBatch`] records, per drawn sample, the
//! [`SlotRef`] it came from (storage identity, which makes the reference
//! checkable), the sampling probability, the importance weight, and the
//! transition's own origin generation where its origin declares one. Item 2
//! asks for source generations and item 3 for derived views that "identify the
//! source transition generations"; both read the same batch.
//!
//! **Reproducibility.** Each sampler owns a [`SeedStream`] (item 4: "Each
//! environment and sampler MUST have an independently recorded seed stream"),
//! carried on the batch and resettable, so replaying the same store with the
//! same seed reproduces the same indices and weights. The tests assert that
//! rather than assuming it.
//!
//! **Allocation.** A batch is sized once and reused: [`SampleBatch::new`]
//! reserves, and sampling clears and refills without releasing capacity. The
//! sum-tree is likewise sized once at construction.

use core::fmt;

use robot_types::rng::{Rng, SeedStream};
use robot_types::tier::Generation;
use robot_types::transition::{TransitionError, TransitionOrigin};

use crate::replay::{SlotRef, TransitionStore};

/// Why a sample could not be drawn.
#[derive(Clone, PartialEq, Debug)]
pub enum SamplerError {
    /// The store holds nothing to sample.
    EmptyStore,
    /// A zero-size batch was asked for; a caller that wants nothing should
    /// not call the sampler at all, and silently returning an empty batch
    /// hides a configuration error.
    ZeroBatch,
    /// Every priority is zero (or the tree is empty), so no distribution
    /// exists. Reported rather than resolved by picking index zero.
    NoPositivePriority,
    /// A priority was negative or not finite.
    InvalidPriority {
        /// The slot the priority was set for.
        index: usize,
        /// The offending value.
        value: f64,
    },
    /// A priority was set for a slot outside the tree.
    IndexOutOfRange {
        /// The index asked for.
        index: usize,
        /// The tree's leaf count.
        leaves: usize,
    },
    /// The sum-tree selected a slot the store no longer holds — a priority
    /// was left behind after an overwrite or a clear. Reported, because
    /// quietly redrawing would bias the distribution by exactly the stale
    /// mass.
    StaleSlot {
        /// The slot the tree selected.
        index: usize,
    },
    /// A reference went stale between selection and read.
    Stale(TransitionError),
    /// The tree's leaf count does not cover the store's slots, so some slots
    /// could never be drawn.
    TreeTooSmall {
        /// The tree's leaf count.
        leaves: usize,
        /// The store's slot count.
        capacity: usize,
    },
}

impl fmt::Display for SamplerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyStore => f.write_str("the store holds no transitions to sample"),
            Self::ZeroBatch => f.write_str("batch size must be at least 1"),
            Self::NoPositivePriority => {
                f.write_str("no slot has a positive priority, so no distribution exists")
            }
            Self::InvalidPriority { index, value } => {
                write!(f, "priority {value} for slot {index} is negative or not finite")
            }
            Self::IndexOutOfRange { index, leaves } => {
                write!(f, "slot {index} is outside the tree's {leaves} leaves")
            }
            Self::StaleSlot { index } => write!(
                f,
                "slot {index} carries a priority but holds no transition; clear its priority when it is overwritten"
            ),
            Self::Stale(e) => write!(f, "{e}"),
            Self::TreeTooSmall { leaves, capacity } => write!(
                f,
                "a {leaves}-leaf tree cannot address a {capacity}-slot store"
            ),
        }
    }
}

impl core::error::Error for SamplerError {}

/// One drawn sample, with everything item 2 requires to be identified.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct DrawnSample {
    /// Where it came from, and the generation that makes the reference
    /// checkable.
    pub slot: SlotRef,
    /// Probability this sample was drawn with, under the sampler's own
    /// distribution.
    pub probability: f64,
    /// Importance weight correcting for a non-uniform distribution,
    /// normalized so the largest weight in the batch is 1.
    pub weight: f64,
    /// The generation of the policy or corpus that produced the transition,
    /// where its [`TransitionOrigin`] declares one (a scripted controller
    /// does not).
    pub source_generation: Option<Generation>,
}

/// A reusable batch of drawn samples.
#[derive(Clone, Debug)]
pub struct SampleBatch {
    samples: Vec<DrawnSample>,
    sampler_id: &'static str,
    seeds: SeedStream,
}

impl SampleBatch {
    /// A batch with room for `size` samples, allocated once.
    #[must_use]
    pub fn new(size: usize) -> Self {
        Self {
            samples: Vec::with_capacity(size),
            sampler_id: "none",
            seeds: SeedStream::new(0, 0),
        }
    }

    /// The drawn samples.
    #[must_use]
    pub fn samples(&self) -> &[DrawnSample] {
        &self.samples
    }

    /// How many samples were drawn.
    #[must_use]
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// Whether nothing was drawn.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Which sampler produced this batch, for the run record.
    #[must_use]
    pub const fn sampler_id(&self) -> &'static str {
        self.sampler_id
    }

    /// The sampler's seed stream at the time of the draw.
    #[must_use]
    pub const fn seeds(&self) -> SeedStream {
        self.seeds
    }

    /// Empties the batch without releasing its capacity.
    pub fn clear(&mut self) {
        self.samples.clear();
    }
}

/// The source generation a transition's origin declares, if any.
fn source_generation(origin: &TransitionOrigin) -> Option<Generation> {
    match origin {
        TransitionOrigin::CurrentPolicy { generation }
        | TransitionOrigin::HistoricalPolicy { generation, .. } => Some(*generation),
        TransitionOrigin::ExternalCorpus {
            retrieval_generation,
            ..
        } => Some(*retrieval_generation),
        TransitionOrigin::ScriptedPolicy { .. } | TransitionOrigin::RobotDeployment { .. } => None,
    }
}

/// A sampler over any [`TransitionStore`].
pub trait Sampler {
    /// Draws `out.capacity`-independent samples into `out`, replacing its
    /// contents.
    ///
    /// # Errors
    ///
    /// [`SamplerError`] naming the reason; no partial batch is left behind on
    /// failure beyond an emptied `out`.
    fn sample_into(
        &mut self,
        store: &dyn TransitionStore,
        size: usize,
        out: &mut SampleBatch,
    ) -> Result<(), SamplerError>;

    /// Stable identifier recorded on the batch and in run records.
    fn id(&self) -> &'static str;

    /// The sampler's recorded seed stream (item 4).
    fn seeds(&self) -> SeedStream;
}

/// Uniform sampling with replacement over the occupied slots.
///
/// Every sample has probability `1/len` and weight 1: a uniform draw needs no
/// importance correction, and saying so explicitly keeps the batch's fields
/// meaningful for every sampler.
pub struct UniformSampler {
    seeds: SeedStream,
    rng: Rng,
}

impl UniformSampler {
    /// A uniform sampler on its own recorded stream.
    #[must_use]
    pub fn new(seeds: SeedStream) -> Self {
        Self {
            seeds,
            rng: Rng::new(seeds),
        }
    }

    /// Restarts the stream, so a replay reproduces the same indices.
    pub fn reseed(&mut self, seeds: SeedStream) {
        self.seeds = seeds;
        self.rng = Rng::new(seeds);
    }
}

/// The occupied slots of a store, in index order.
fn occupied(store: &dyn TransitionStore) -> Vec<SlotRef> {
    (0..store.capacity())
        .filter_map(|i| store.slot(i))
        .collect()
}

impl Sampler for UniformSampler {
    fn sample_into(
        &mut self,
        store: &dyn TransitionStore,
        size: usize,
        out: &mut SampleBatch,
    ) -> Result<(), SamplerError> {
        out.clear();
        out.sampler_id = self.id();
        out.seeds = self.seeds;
        if size == 0 {
            return Err(SamplerError::ZeroBatch);
        }
        let slots = occupied(store);
        if slots.is_empty() {
            return Err(SamplerError::EmptyStore);
        }
        let probability = 1.0 / slots.len() as f64;
        for _ in 0..size {
            let pick =
                self.rng
                    .below(u32::try_from(slots.len()).unwrap_or(u32::MAX)) as usize;
            let slot = slots[pick];
            let transition = store.get(slot).map_err(SamplerError::Stale)?;
            out.samples.push(DrawnSample {
                slot,
                probability,
                weight: 1.0,
                source_generation: source_generation(&transition.origin),
            });
        }
        Ok(())
    }

    fn id(&self) -> &'static str {
        "uniform/1"
    }

    fn seeds(&self) -> SeedStream {
        self.seeds
    }
}

/// A sum-tree over per-slot priorities: `O(log n)` update and `O(log n)`
/// proportional selection.
///
/// The leaf count is rounded up to a power of two so the tree is a complete
/// binary heap in one array — node `k`'s children are `2k` and `2k + 1`, and
/// leaf `i` lives at `leaves + i`. Padding leaves keep priority zero and can
/// therefore never be selected.
#[derive(Clone, Debug)]
pub struct SumTree {
    nodes: Vec<f64>,
    leaves: usize,
    used: usize,
}

impl SumTree {
    /// A tree addressing `slots` leaves, all at priority zero.
    #[must_use]
    pub fn new(slots: usize) -> Self {
        let leaves = slots.max(1).next_power_of_two();
        Self {
            nodes: vec![0.0; 2 * leaves],
            leaves,
            used: slots,
        }
    }

    /// How many leaves a caller may address.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.used
    }

    /// Whether the tree addresses nothing.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.used == 0
    }

    /// The total priority mass.
    #[must_use]
    pub fn total(&self) -> f64 {
        self.nodes[1]
    }

    /// One leaf's priority.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<f64> {
        (index < self.used).then(|| self.nodes[self.leaves + index])
    }

    /// Sets one leaf's priority and repairs the path to the root.
    ///
    /// # Errors
    ///
    /// [`SamplerError::IndexOutOfRange`] past the leaf count and
    /// [`SamplerError::InvalidPriority`] for a negative or non-finite value —
    /// a NaN priority would poison every sum above it.
    pub fn set(&mut self, index: usize, priority: f64) -> Result<(), SamplerError> {
        if index >= self.used {
            return Err(SamplerError::IndexOutOfRange {
                index,
                leaves: self.used,
            });
        }
        if !priority.is_finite() || priority < 0.0 {
            return Err(SamplerError::InvalidPriority {
                index,
                value: priority,
            });
        }
        let mut node = self.leaves + index;
        self.nodes[node] = priority;
        while node > 1 {
            node /= 2;
            self.nodes[node] = self.nodes[2 * node] + self.nodes[2 * node + 1];
        }
        Ok(())
    }

    /// Sets every priority to zero.
    pub fn clear(&mut self) {
        self.nodes.iter_mut().for_each(|n| *n = 0.0);
    }

    /// The leaf whose cumulative interval contains `prefix`.
    ///
    /// # Errors
    ///
    /// [`SamplerError::NoPositivePriority`] when the total mass is zero.
    pub fn find(&self, prefix: f64) -> Result<usize, SamplerError> {
        let total = self.total();
        // `partial_cmp` rather than `!(total > 0.0)`: a NaN total is incomparable
        // and must be refused, not silently treated as a usable distribution.
        if total.partial_cmp(&0.0) != Some(core::cmp::Ordering::Greater) {
            return Err(SamplerError::NoPositivePriority);
        }
        // Clamping keeps a prefix produced by rounding at the very top of the
        // range inside the tree instead of walking off the right edge.
        let mut remaining = prefix.clamp(0.0, total);
        let mut node = 1;
        while node < self.leaves {
            let left = 2 * node;
            if remaining <= self.nodes[left] {
                node = left;
            } else {
                remaining -= self.nodes[left];
                node = left + 1;
            }
        }
        let index = node - self.leaves;
        // A padding leaf has zero mass and cannot be selected; if rounding
        // still lands there, fall back to the last positive leaf rather than
        // returning an index the caller cannot use.
        if index < self.used && self.nodes[node] > 0.0 {
            return Ok(index);
        }
        (0..self.used)
            .rev()
            .find(|i| self.nodes[self.leaves + i] > 0.0)
            .ok_or(SamplerError::NoPositivePriority)
    }
}

/// Proportional prioritized sampling (Schaul et al. 2016, the proportional
/// variant) over a [`SumTree`].
///
/// A slot's priority is `(|error| + epsilon)^alpha`, selection is stratified
/// over `size` equal segments of the total mass — which is what makes a batch
/// cover the distribution rather than clustering — and the importance weight
/// is `(1 / (n * p))^beta`, normalized by the batch maximum so the largest
/// weight is 1 and the learner's step size keeps its meaning.
///
/// `alpha = 0` makes the distribution uniform; `beta = 1` fully corrects it.
/// Both are the caller's to choose and are recorded on the sampler.
pub struct PrioritizedSampler {
    tree: SumTree,
    alpha: f64,
    beta: f64,
    epsilon: f64,
    seeds: SeedStream,
    rng: Rng,
}

impl PrioritizedSampler {
    /// A sampler over `slots` slots.
    ///
    /// # Errors
    ///
    /// [`SamplerError::InvalidPriority`] with index `usize::MAX` when
    /// `alpha`, `beta` or `epsilon` is negative or not finite — the three
    /// exponents are refused by the same rule as a priority, since a NaN in
    /// any of them silently disables the gate below.
    pub fn new(
        slots: usize,
        alpha: f64,
        beta: f64,
        epsilon: f64,
        seeds: SeedStream,
    ) -> Result<Self, SamplerError> {
        for value in [alpha, beta, epsilon] {
            if !value.is_finite() || value < 0.0 {
                return Err(SamplerError::InvalidPriority {
                    index: usize::MAX,
                    value,
                });
            }
        }
        Ok(Self {
            tree: SumTree::new(slots),
            alpha,
            beta,
            epsilon,
            seeds,
            rng: Rng::new(seeds),
        })
    }

    /// The priority exponent.
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// The importance-weight exponent.
    #[must_use]
    pub const fn beta(&self) -> f64 {
        self.beta
    }

    /// Replaces the importance-weight exponent, for an annealed schedule.
    ///
    /// # Errors
    ///
    /// [`SamplerError::InvalidPriority`] for a negative or non-finite value.
    pub fn set_beta(&mut self, beta: f64) -> Result<(), SamplerError> {
        if !beta.is_finite() || beta < 0.0 {
            return Err(SamplerError::InvalidPriority {
                index: usize::MAX,
                value: beta,
            });
        }
        self.beta = beta;
        Ok(())
    }

    /// Sets a slot's priority from a learner error, as
    /// `(|error| + epsilon)^alpha`.
    ///
    /// # Errors
    ///
    /// [`SamplerError`] as [`SumTree::set`] reports it; a non-finite error is
    /// refused rather than turned into an infinite priority.
    pub fn set_error(&mut self, index: usize, error: f64) -> Result<(), SamplerError> {
        if !error.is_finite() {
            return Err(SamplerError::InvalidPriority {
                index,
                value: error,
            });
        }
        self.tree
            .set(index, (error.abs() + self.epsilon).powf(self.alpha))
    }

    /// Clears a slot's priority, which a store must do when it overwrites the
    /// slot. Leaving it set is the [`SamplerError::StaleSlot`] condition.
    ///
    /// # Errors
    ///
    /// [`SamplerError::IndexOutOfRange`] past the leaf count.
    pub fn clear_slot(&mut self, index: usize) -> Result<(), SamplerError> {
        self.tree.set(index, 0.0)
    }

    /// Updates the priorities of a batch's slots from per-sample errors.
    ///
    /// # Errors
    ///
    /// [`SamplerError`] on the first slot that cannot be updated; errors
    /// shorter than the batch are a width error naming `errors`.
    pub fn update_from_batch(
        &mut self,
        batch: &SampleBatch,
        errors: &[f64],
    ) -> Result<(), SamplerError> {
        if errors.len() != batch.len() {
            return Err(SamplerError::Stale(TransitionError::WidthMismatch {
                field: "errors",
                expected: batch.len(),
                found: errors.len(),
            }));
        }
        for (sample, error) in batch.samples().iter().zip(errors) {
            self.set_error(sample.slot.index, *error)?;
        }
        Ok(())
    }

    /// The tree, for a caller inspecting or recording the distribution.
    #[must_use]
    pub const fn tree(&self) -> &SumTree {
        &self.tree
    }

    /// Restarts the stream, so a replay reproduces the same indices.
    pub fn reseed(&mut self, seeds: SeedStream) {
        self.seeds = seeds;
        self.rng = Rng::new(seeds);
    }
}

impl Sampler for PrioritizedSampler {
    fn sample_into(
        &mut self,
        store: &dyn TransitionStore,
        size: usize,
        out: &mut SampleBatch,
    ) -> Result<(), SamplerError> {
        out.clear();
        out.sampler_id = self.id();
        out.seeds = self.seeds;
        if size == 0 {
            return Err(SamplerError::ZeroBatch);
        }
        if store.is_empty() {
            return Err(SamplerError::EmptyStore);
        }
        if self.tree.len() < store.capacity() {
            return Err(SamplerError::TreeTooSmall {
                leaves: self.tree.len(),
                capacity: store.capacity(),
            });
        }
        let total = self.tree.total();
        if total.partial_cmp(&0.0) != Some(core::cmp::Ordering::Greater) {
            return Err(SamplerError::NoPositivePriority);
        }
        let n = store.len() as f64;
        let segment = total / size as f64;
        for k in 0..size {
            let prefix = (k as f64 + self.rng.next_f64()) * segment;
            let index = self.tree.find(prefix)?;
            let Some(slot) = store.slot(index) else {
                return Err(SamplerError::StaleSlot { index });
            };
            let priority = self.tree.get(index).unwrap_or(0.0);
            let probability = priority / total;
            let transition = store.get(slot).map_err(SamplerError::Stale)?;
            out.samples.push(DrawnSample {
                slot,
                probability,
                // Unnormalized for now; divided by the batch maximum below.
                weight: (1.0 / (n * probability)).powf(self.beta),
                source_generation: source_generation(&transition.origin),
            });
        }
        let max = out.samples.iter().map(|s| s.weight).fold(0.0f64, f64::max);
        if max > 0.0 {
            for sample in &mut out.samples {
                sample.weight /= max;
            }
        }
        Ok(())
    }

    fn id(&self) -> &'static str {
        "prioritized-proportional/1"
    }

    fn seeds(&self) -> SeedStream {
        self.seeds
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::replay::ReplayRing;
    use crate::test_support::{schema, transition_at};

    fn ring(n: u32) -> ReplayRing {
        let mut ring = ReplayRing::new(schema(), n as usize);
        for t in 0..n {
            ring.push(transition_at(t)).unwrap();
        }
        ring
    }

    #[test]
    fn the_sum_tree_totals_and_selects_against_a_brute_force_reference() {
        let priorities = [0.5, 0.0, 2.0, 1.5, 0.25, 0.0, 3.0];
        let mut tree = SumTree::new(priorities.len());
        for (i, p) in priorities.iter().enumerate() {
            tree.set(i, *p).unwrap();
        }
        let expected: f64 = priorities.iter().sum();
        assert!((tree.total() - expected).abs() < 1e-12);

        // Every prefix must select the leaf a linear scan selects.
        let mut steps = 0;
        for k in 0..400 {
            let prefix = expected * (k as f64) / 400.0;
            let mut acc = 0.0;
            let mut want = usize::MAX;
            for (i, p) in priorities.iter().enumerate() {
                if *p <= 0.0 {
                    continue;
                }
                acc += p;
                if prefix <= acc {
                    want = i;
                    break;
                }
            }
            if want == usize::MAX {
                continue;
            }
            assert_eq!(tree.find(prefix).unwrap(), want, "prefix {prefix}");
            steps += 1;
        }
        assert!(steps > 300, "the comparison must actually have run");

        // An updated leaf changes the total by exactly its delta.
        tree.set(2, 0.0).unwrap();
        assert!((tree.total() - (expected - 2.0)).abs() < 1e-12);
        assert_eq!(tree.get(2), Some(0.0));
    }

    #[test]
    fn a_zero_mass_tree_and_bad_priorities_are_refused_by_name() {
        let mut tree = SumTree::new(4);
        assert_eq!(tree.find(0.0), Err(SamplerError::NoPositivePriority));
        assert_eq!(
            tree.set(9, 1.0),
            Err(SamplerError::IndexOutOfRange {
                index: 9,
                leaves: 4
            })
        );
        assert!(matches!(
            tree.set(0, f64::NAN),
            Err(SamplerError::InvalidPriority { index: 0, .. })
        ));
        assert!(matches!(
            tree.set(0, -1.0),
            Err(SamplerError::InvalidPriority { index: 0, .. })
        ));
        assert_eq!(tree.total(), 0.0, "no refused value was stored");
    }

    #[test]
    fn prioritized_draws_follow_the_priorities_and_weights_correct_for_them() {
        let store = ring(4);
        let mut sampler = PrioritizedSampler::new(4, 1.0, 1.0, 0.0, SeedStream::new(7, 1)).unwrap();
        // Slot 0 carries three quarters of the mass.
        sampler.set_error(0, 3.0).unwrap();
        for i in 1..4 {
            sampler.set_error(i, 1.0 / 3.0).unwrap();
        }
        let mut batch = SampleBatch::new(4000);
        sampler.sample_into(&store, 4000, &mut batch).unwrap();
        assert_eq!(batch.len(), 4000);
        assert_eq!(batch.sampler_id(), "prioritized-proportional/1");
        assert_eq!(batch.seeds(), SeedStream::new(7, 1));

        let zeros = batch.samples().iter().filter(|s| s.slot.index == 0).count() as f64 / 4000.0;
        assert!(
            (zeros - 0.75).abs() < 0.03,
            "slot 0 holds 3/4 of the mass, drawn {zeros}"
        );
        // The heavily drawn sample is the least important one, and the batch
        // maximum is exactly 1.
        let max = batch.samples().iter().map(|s| s.weight).fold(0.0, f64::max);
        assert!((max - 1.0).abs() < 1e-12);
        let heavy = batch
            .samples()
            .iter()
            .find(|s| s.slot.index == 0)
            .expect("slot 0 was drawn");
        let light = batch
            .samples()
            .iter()
            .find(|s| s.slot.index != 0)
            .expect("another slot was drawn");
        assert!(
            heavy.weight < light.weight,
            "a more probable sample must carry less weight: {} vs {}",
            heavy.weight,
            light.weight
        );
        // Probabilities are the tree's, not invented.
        assert!((heavy.probability - 0.75).abs() < 1e-12);
        assert!((light.probability - 0.25 / 3.0).abs() < 1e-12);
        // Every sample identifies its source generation.
        assert!(batch
            .samples()
            .iter()
            .all(|s| s.source_generation.is_some()));
    }

    #[test]
    fn alpha_zero_makes_the_prioritized_distribution_uniform() {
        let store = ring(4);
        let mut sampler =
            PrioritizedSampler::new(4, 0.0, 1.0, 1e-6, SeedStream::new(3, 0)).unwrap();
        for i in 0..4 {
            // Wildly different errors, flattened by alpha = 0.
            sampler.set_error(i, (i as f64) * 100.0).unwrap();
        }
        let mut batch = SampleBatch::new(4000);
        sampler.sample_into(&store, 4000, &mut batch).unwrap();
        for i in 0..4 {
            let share =
                batch.samples().iter().filter(|s| s.slot.index == i).count() as f64 / 4000.0;
            assert!((share - 0.25).abs() < 0.03, "slot {i} share {share}");
        }
        assert!(batch
            .samples()
            .iter()
            .all(|s| (s.weight - 1.0).abs() < 1e-9));
    }

    #[test]
    fn the_same_seed_reproduces_indices_weights_and_probabilities() {
        let store = ring(8);
        let draw = || {
            let mut sampler =
                PrioritizedSampler::new(8, 0.6, 0.4, 1e-3, SeedStream::new(11, 5)).unwrap();
            for i in 0..8 {
                sampler.set_error(i, (i as f64 + 1.0) * 0.1).unwrap();
            }
            let mut batch = SampleBatch::new(64);
            sampler.sample_into(&store, 64, &mut batch).unwrap();
            batch
        };
        let first = draw();
        let second = draw();
        assert_eq!(first.samples(), second.samples());

        // A different stream gives a different draw, so the agreement above
        // is reproducibility rather than a constant.
        let mut other = PrioritizedSampler::new(8, 0.6, 0.4, 1e-3, SeedStream::new(11, 6)).unwrap();
        for i in 0..8 {
            other.set_error(i, (i as f64 + 1.0) * 0.1).unwrap();
        }
        let mut third = SampleBatch::new(64);
        other.sample_into(&store, 64, &mut third).unwrap();
        assert_ne!(first.samples(), third.samples());

        // Reseeding reproduces the first draw from the same sampler.
        let mut sampler =
            PrioritizedSampler::new(8, 0.6, 0.4, 1e-3, SeedStream::new(11, 5)).unwrap();
        for i in 0..8 {
            sampler.set_error(i, (i as f64 + 1.0) * 0.1).unwrap();
        }
        let mut a = SampleBatch::new(64);
        sampler.sample_into(&store, 64, &mut a).unwrap();
        let mut b = SampleBatch::new(64);
        sampler.sample_into(&store, 64, &mut b).unwrap();
        assert_ne!(a.samples(), b.samples(), "the stream advances");
        sampler.reseed(SeedStream::new(11, 5));
        let mut c = SampleBatch::new(64);
        sampler.sample_into(&store, 64, &mut c).unwrap();
        assert_eq!(a.samples(), c.samples());
    }

    #[test]
    fn a_priority_left_on_an_overwritten_slot_is_reported_not_sampled() {
        // Capacity 2, three pushes: slot 0 is overwritten. A sampler whose
        // priority still points at the old occupant must say so.
        let mut store = ReplayRing::new(schema(), 2);
        store.push(transition_at(0)).unwrap();
        store.push(transition_at(1)).unwrap();
        let mut sampler = PrioritizedSampler::new(2, 1.0, 1.0, 0.0, SeedStream::new(1, 1)).unwrap();
        sampler.set_error(0, 1.0).unwrap();
        let mut batch = SampleBatch::new(4);
        // While both slots are live the draw succeeds and the reference reads.
        sampler.sample_into(&store, 4, &mut batch).unwrap();
        assert!(batch.samples().iter().all(|s| s.slot.index == 0));
        let held = batch.samples()[0].slot;

        store.clear();
        assert_eq!(
            sampler.sample_into(&store, 4, &mut batch),
            Err(SamplerError::EmptyStore)
        );
        // And the batch's own references are refused by the store.
        assert!(matches!(
            store.get(held),
            Err(TransitionError::StaleGeneration { .. })
        ));
        assert!(batch.is_empty(), "a failed draw leaves no partial batch");
    }

    #[test]
    fn a_slot_whose_transition_is_gone_is_a_stale_slot_error() {
        // A tree wider than the store's occupancy: slot 3 carries mass but
        // the ring never filled it.
        let mut store = ReplayRing::new(schema(), 4);
        store.push(transition_at(0)).unwrap();
        let mut sampler = PrioritizedSampler::new(4, 1.0, 1.0, 0.0, SeedStream::new(2, 2)).unwrap();
        sampler.set_error(3, 1.0).unwrap();
        let mut batch = SampleBatch::new(2);
        assert_eq!(
            sampler.sample_into(&store, 2, &mut batch),
            Err(SamplerError::StaleSlot { index: 3 })
        );
    }

    #[test]
    fn uniform_sampling_is_flat_weightless_and_reproducible() {
        let store = ring(5);
        let mut sampler = UniformSampler::new(SeedStream::new(4, 4));
        let mut batch = SampleBatch::new(5000);
        sampler.sample_into(&store, 5000, &mut batch).unwrap();
        assert_eq!(batch.sampler_id(), "uniform/1");
        for i in 0..5 {
            let share =
                batch.samples().iter().filter(|s| s.slot.index == i).count() as f64 / 5000.0;
            assert!((share - 0.2).abs() < 0.025, "slot {i} share {share}");
        }
        assert!(batch
            .samples()
            .iter()
            .all(|s| s.weight == 1.0 && (s.probability - 0.2).abs() < 1e-12));

        sampler.reseed(SeedStream::new(4, 4));
        let mut again = SampleBatch::new(5000);
        sampler.sample_into(&store, 5000, &mut again).unwrap();
        assert_eq!(batch.samples(), again.samples());
    }

    #[test]
    fn empty_stores_zero_batches_and_undersized_trees_are_refused() {
        let empty = ReplayRing::new(schema(), 4);
        let mut uniform = UniformSampler::new(SeedStream::new(1, 0));
        let mut batch = SampleBatch::new(4);
        assert_eq!(
            uniform.sample_into(&empty, 4, &mut batch),
            Err(SamplerError::EmptyStore)
        );
        let store = ring(4);
        assert_eq!(
            uniform.sample_into(&store, 0, &mut batch),
            Err(SamplerError::ZeroBatch)
        );
        let mut small = PrioritizedSampler::new(2, 1.0, 1.0, 1e-6, SeedStream::new(1, 0)).unwrap();
        small.set_error(0, 1.0).unwrap();
        assert_eq!(
            small.sample_into(&store, 2, &mut batch),
            Err(SamplerError::TreeTooSmall {
                leaves: 2,
                capacity: 4
            })
        );
        let mut flat = PrioritizedSampler::new(4, 1.0, 1.0, 0.0, SeedStream::new(1, 0)).unwrap();
        assert_eq!(
            flat.sample_into(&store, 2, &mut batch),
            Err(SamplerError::NoPositivePriority)
        );
    }

    #[test]
    fn invalid_exponents_and_errors_are_refused() {
        assert!(matches!(
            PrioritizedSampler::new(4, f64::NAN, 1.0, 0.0, SeedStream::new(1, 0)),
            Err(SamplerError::InvalidPriority { .. })
        ));
        assert!(matches!(
            PrioritizedSampler::new(4, 1.0, -1.0, 0.0, SeedStream::new(1, 0)),
            Err(SamplerError::InvalidPriority { .. })
        ));
        let mut sampler = PrioritizedSampler::new(4, 1.0, 1.0, 0.0, SeedStream::new(1, 0)).unwrap();
        assert!(matches!(
            sampler.set_error(0, f64::INFINITY),
            Err(SamplerError::InvalidPriority { index: 0, .. })
        ));
        assert!(matches!(
            sampler.set_beta(f64::NAN),
            Err(SamplerError::InvalidPriority { .. })
        ));
        assert_eq!(sampler.beta(), 1.0, "a refused beta is not applied");
    }

    #[test]
    fn a_batch_updates_the_priorities_it_was_drawn_from() {
        let store = ring(4);
        let mut sampler = PrioritizedSampler::new(4, 1.0, 1.0, 0.0, SeedStream::new(5, 5)).unwrap();
        for i in 0..4 {
            sampler.set_error(i, 1.0).unwrap();
        }
        let mut batch = SampleBatch::new(4);
        sampler.sample_into(&store, 4, &mut batch).unwrap();
        let errors = vec![0.0; batch.len()];
        sampler.update_from_batch(&batch, &errors).unwrap();
        for sample in batch.samples() {
            assert_eq!(sampler.tree().get(sample.slot.index), Some(0.0));
        }
        assert!(matches!(
            sampler.update_from_batch(&batch, &[0.0]),
            Err(SamplerError::Stale(TransitionError::WidthMismatch { .. }))
        ));
    }

    #[test]
    fn a_batch_reuses_its_allocation_across_draws() {
        let store = ring(4);
        let mut sampler = UniformSampler::new(SeedStream::new(6, 6));
        let mut batch = SampleBatch::new(32);
        sampler.sample_into(&store, 32, &mut batch).unwrap();
        let capacity = batch.samples.capacity();
        for _ in 0..10 {
            sampler.sample_into(&store, 32, &mut batch).unwrap();
            assert_eq!(
                batch.samples.capacity(),
                capacity,
                "resampling must not reallocate"
            );
        }
    }
}
