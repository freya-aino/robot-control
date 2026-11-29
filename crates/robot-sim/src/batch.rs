//! The CPU batch (vectorized) environment runner of SPECS.md Section 9.1:
//! "Start with CPU vectorized environments. GPU batching is a separate
//! engineering deliverable and cannot be assumed from GPU neural-network
//! support."
//!
//! [`BatchEnv`] holds a batch of independent [`Environment`] instances and
//! steps them together under one action buffer. It is the *first*
//! deliverable that section names, and it is deliberately not the GPU path:
//! the instances are stepped in one sequential loop on one thread. That is
//! what "CPU vectorized" buys here — one call per timestep for the whole
//! batch, one contiguous observation buffer, and per-instance seeds and
//! resets — not thread or SIMD parallelism. Threading is not implemented
//! and is not hidden: [`Environment`] is not required to be `Send` (the
//! humanoid environment of `robot-tasks` holds an `Rc`), so a thread pool
//! would be a separate change with its own trait bound.
//!
//! # What makes a batched run reproducible
//!
//! 1. **Per-instance seed streams.** Instance `i`'s episode `k` resets from
//!    [`BatchEnv::episode_seed`], which is derived from the batch's base
//!    stream through `SeedStream::for_env` — "a per-environment stream, as
//!    required for parallel rollout workers" (SPECS.md Section 7.6 item 4)
//!    — and then advanced by episode. No two `(instance, episode)` pairs
//!    inside the admitted range share a stream.
//! 2. **No shared state between instances.** Each instance owns its
//!    environment and its own RNG (seeded at every reset), so stepping
//!    order cannot change a result and a batch of `n` produces, for
//!    instance `i`, exactly what a batch of one built from
//!    `base_seed.for_env(i)` produces. `a_batch_of_four_matches_four_batches_of_one`
//!    asserts that bit for bit.
//! 3. **Independent resets.** A terminating instance is reset on its own
//!    ([`BatchEnv::end_episode`]) and the others are untouched; termination
//!    is the task's decision, so this module never infers one — the same
//!    division of labour [`crate::env`] already documents.
//!
//! Reward and termination remain `robot-tasks`' job: a batched step returns
//! one [`PhysicsStep`] per instance and nothing else.

use robot_types::rng::SeedStream;
use robot_types::time::Duration;

use crate::env::{Environment, PhysicsStep};

/// The largest batch [`BatchEnv::new`] admits.
///
/// The bound exists so the instance selector and the episode counter cannot
/// collide in one seed stream (see [`BatchEnv::episode_seed`]), and so an
/// absurd batch size is refused by name instead of allocating for it.
pub const MAX_INSTANCES: usize = 1 << 20;

/// How far one episode advances an instance's seed stream: twice
/// [`MAX_INSTANCES`], which is one past the widest instance selector
/// `SeedStream::for_env` can produce for an admitted batch.
const EPISODE_STRIDE: u64 = (MAX_INSTANCES as u64) << 1;

/// Why a batch could not be built, stepped or reset.
#[derive(Clone, PartialEq, Debug)]
pub enum BatchError {
    /// No instances were supplied. A batch of nothing has no observation
    /// width and no step to take; it is refused rather than treated as a
    /// batch that always returns nothing.
    EmptyBatch,
    /// More instances than [`MAX_INSTANCES`].
    TooManyInstances {
        /// [`MAX_INSTANCES`].
        limit: usize,
        /// What was supplied.
        found: usize,
    },
    /// One instance disagrees with instance 0 about its observation width.
    /// A batch is one contiguous buffer, so a ragged batch cannot be
    /// addressed at all.
    InstanceObservationWidth {
        /// The disagreeing instance's index.
        instance: usize,
        /// Instance 0's width.
        expected: usize,
        /// This instance's width.
        found: usize,
    },
    /// One instance disagrees with instance 0 about its action width.
    InstanceActionWidth {
        /// The disagreeing instance's index.
        instance: usize,
        /// Instance 0's width.
        expected: usize,
        /// This instance's width.
        found: usize,
    },
    /// The action buffer passed to [`BatchEnv::step`] is not
    /// `instance_count * action_width` wide.
    ActionBufferWidth {
        /// `instance_count * action_width`.
        expected: usize,
        /// What was passed.
        found: usize,
    },
    /// An instance returned an observation of the wrong width from `step`,
    /// breaking the width it declared at construction. This is a contract
    /// violation by that environment, named with its index; the batch
    /// refuses every further step until it is reset
    /// ([`BatchEnv::reset_all`]), because the instances after it in the
    /// sweep did not run and the batch's observations no longer describe
    /// one timestep.
    SteppedObservationWidth {
        /// The offending instance's index.
        instance: usize,
        /// The width it declared.
        expected: usize,
        /// The width it returned.
        found: usize,
    },
    /// An instance index outside the batch.
    NoSuchInstance {
        /// The index asked for.
        instance: usize,
        /// The batch's size.
        instances: usize,
    },
}

impl core::fmt::Display for BatchError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::EmptyBatch => f.write_str("a batch must hold at least one environment"),
            Self::TooManyInstances { limit, found } => write!(
                f,
                "batch of {found} environments exceeds the limit of {limit}"
            ),
            Self::InstanceObservationWidth {
                instance,
                expected,
                found,
            } => write!(
                f,
                "instance {instance} observes {found} values, instance 0 observes {expected}"
            ),
            Self::InstanceActionWidth {
                instance,
                expected,
                found,
            } => write!(
                f,
                "instance {instance} accepts {found} actions, instance 0 accepts {expected}"
            ),
            Self::ActionBufferWidth { expected, found } => write!(
                f,
                "batched action buffer has width {found}, the batch expects {expected}"
            ),
            Self::SteppedObservationWidth {
                instance,
                expected,
                found,
            } => write!(
                f,
                "instance {instance} stepped to a {found}-wide observation after declaring \
                 {expected}; the batch is incomplete and must be reset"
            ),
            Self::NoSuchInstance {
                instance,
                instances,
            } => write!(f, "no instance {instance} in a batch of {instances}"),
        }
    }
}

impl core::error::Error for BatchError {}

/// A batch of independent [`Environment`] instances stepped together.
///
/// Observations live in one contiguous row-major buffer of
/// `instance_count * observation_width` values, and actions are passed in
/// the same layout. Every width is checked: a ragged batch is refused at
/// construction and a mis-sized action buffer at the step that would have
/// read past it.
pub struct BatchEnv<E: Environment> {
    instances: Vec<E>,
    observation_width: usize,
    action_width: usize,
    base_seed: SeedStream,
    /// Row-major `instance_count * observation_width` current observations.
    observations: Vec<f64>,
    /// The last step's outcome per instance; after a reset, the instance's
    /// reset observation with no failure.
    outcomes: Vec<PhysicsStep>,
    episodes: Vec<u64>,
    steps_in_episode: Vec<u32>,
    /// Set when an instance broke its declared observation width mid-sweep,
    /// so the batch refuses to act on a half-stepped state.
    broken: Option<BatchError>,
}

impl<E: Environment> BatchEnv<E> {
    /// Builds a batch from already-constructed instances, resetting every
    /// one of them from its own episode-0 seed stream.
    ///
    /// The caller constructs the instances because an environment's
    /// configuration (a profile, a task, a torque limit) is not this
    /// module's business; what this module owns is the seeds, the resets and
    /// the shared buffers.
    ///
    /// # Errors
    ///
    /// [`BatchError::EmptyBatch`], [`BatchError::TooManyInstances`], or a
    /// width disagreement naming the instance that disagrees.
    pub fn new(instances: Vec<E>, base_seed: SeedStream) -> Result<Self, BatchError> {
        let instance_count = instances.len();
        if instance_count == 0 {
            return Err(BatchError::EmptyBatch);
        }
        if instance_count > MAX_INSTANCES {
            return Err(BatchError::TooManyInstances {
                limit: MAX_INSTANCES,
                found: instance_count,
            });
        }
        let observation_width = instances[0].observation_width();
        let action_width = instances[0].action_width();
        for (index, instance) in instances.iter().enumerate().skip(1) {
            if instance.observation_width() != observation_width {
                return Err(BatchError::InstanceObservationWidth {
                    instance: index,
                    expected: observation_width,
                    found: instance.observation_width(),
                });
            }
            if instance.action_width() != action_width {
                return Err(BatchError::InstanceActionWidth {
                    instance: index,
                    expected: action_width,
                    found: instance.action_width(),
                });
            }
        }
        let mut batch = Self {
            instances,
            observation_width,
            action_width,
            base_seed,
            observations: vec![0.0; instance_count * observation_width],
            outcomes: (0..instance_count)
                .map(|_| PhysicsStep {
                    observation: vec![0.0; observation_width],
                    physics_failure: false,
                })
                .collect(),
            episodes: vec![0; instance_count],
            steps_in_episode: vec![0; instance_count],
            broken: None,
        };
        batch.reset_all();
        Ok(batch)
    }

    /// How many environments this batch holds. Always at least one.
    #[must_use]
    pub fn instance_count(&self) -> usize {
        self.instances.len()
    }

    /// The observation width every instance shares.
    #[must_use]
    pub const fn observation_width(&self) -> usize {
        self.observation_width
    }

    /// The action width every instance shares.
    #[must_use]
    pub const fn action_width(&self) -> usize {
        self.action_width
    }

    /// The batch's base seed stream.
    #[must_use]
    pub const fn base_seed(&self) -> SeedStream {
        self.base_seed
    }

    /// The seed stream instance `instance` resets from for its episode
    /// `episode`.
    ///
    /// Per-instance independence is `SeedStream::for_env`, the selector
    /// SPECS.md Section 7.6 item 4 defines for parallel rollout workers;
    /// the episode index then advances that per-instance stream by
    /// [`EPISODE_STRIDE`], which is wider than any admitted batch's
    /// selector. So `(instance, episode)` maps injectively into stream
    /// space for `instance < MAX_INSTANCES`, and instance `i`'s second
    /// episode can never replay instance `j`'s first.
    #[must_use]
    pub fn episode_seed(&self, instance: usize, episode: u64) -> SeedStream {
        let per_instance = self.base_seed.for_env(instance as u32);
        SeedStream::new(
            per_instance.seed,
            per_instance
                .stream
                .wrapping_add(episode.wrapping_mul(EPISODE_STRIDE)),
        )
    }

    /// The episode index instance `instance` is currently in.
    ///
    /// # Errors
    ///
    /// [`BatchError::NoSuchInstance`] for an index outside the batch.
    pub fn episode_index(&self, instance: usize) -> Result<u64, BatchError> {
        self.episodes
            .get(instance)
            .copied()
            .ok_or(self.no_such(instance))
    }

    /// How many steps instance `instance` has taken in its current episode.
    ///
    /// # Errors
    ///
    /// [`BatchError::NoSuchInstance`] for an index outside the batch.
    pub fn step_in_episode(&self, instance: usize) -> Result<u32, BatchError> {
        self.steps_in_episode
            .get(instance)
            .copied()
            .ok_or(self.no_such(instance))
    }

    /// The seed stream instance `instance`'s current episode was reset
    /// from — what a transition record carries as its seed.
    ///
    /// # Errors
    ///
    /// [`BatchError::NoSuchInstance`] for an index outside the batch.
    pub fn current_episode_seed(&self, instance: usize) -> Result<SeedStream, BatchError> {
        let episode = self.episode_index(instance)?;
        Ok(self.episode_seed(instance, episode))
    }

    /// Every instance's current observation, row-major.
    #[must_use]
    pub fn observations(&self) -> &[f64] {
        &self.observations
    }

    /// One instance's current observation.
    ///
    /// # Errors
    ///
    /// [`BatchError::NoSuchInstance`] for an index outside the batch.
    pub fn observation(&self, instance: usize) -> Result<&[f64], BatchError> {
        if instance >= self.instances.len() {
            return Err(self.no_such(instance));
        }
        let start = instance * self.observation_width;
        Ok(&self.observations[start..start + self.observation_width])
    }

    /// One instance's last step outcome.
    ///
    /// # Errors
    ///
    /// [`BatchError::NoSuchInstance`] for an index outside the batch.
    pub fn outcome(&self, instance: usize) -> Result<&PhysicsStep, BatchError> {
        self.outcomes.get(instance).ok_or(self.no_such(instance))
    }

    /// One instance, for a caller that needs to inspect its configuration.
    ///
    /// # Errors
    ///
    /// [`BatchError::NoSuchInstance`] for an index outside the batch.
    pub fn instance(&self, instance: usize) -> Result<&E, BatchError> {
        self.instances.get(instance).ok_or(self.no_such(instance))
    }

    /// Resets every instance to its episode 0 and clears a break.
    ///
    /// This is the batch's start-of-run state: episode counters at zero,
    /// step counters at zero, and every instance reset from
    /// `episode_seed(i, 0)`.
    pub fn reset_all(&mut self) {
        let width = self.observation_width;
        for index in 0..self.instances.len() {
            self.episodes[index] = 0;
            let seed = self.episode_seed(index, 0);
            Self::reset_one(
                &mut self.instances[index],
                &mut self.observations[index * width..(index + 1) * width],
                &mut self.outcomes[index],
                &mut self.steps_in_episode[index],
                seed,
            );
        }
        self.broken = None;
    }

    /// Ends instance `instance`'s episode and resets it, alone, from the
    /// next episode's seed stream. Every other instance is untouched.
    ///
    /// The caller decides when an episode ends, because termination is a
    /// task property and not a physical one ([`crate::env`]).
    ///
    /// # Errors
    ///
    /// [`BatchError::NoSuchInstance`] for an index outside the batch, or the
    /// recorded break if an instance has violated its declared width.
    pub fn end_episode(&mut self, instance: usize) -> Result<(), BatchError> {
        if let Some(error) = &self.broken {
            return Err(error.clone());
        }
        if instance >= self.instances.len() {
            return Err(self.no_such(instance));
        }
        self.episodes[instance] += 1;
        let seed = self.episode_seed(instance, self.episodes[instance]);
        let width = self.observation_width;
        Self::reset_one(
            &mut self.instances[instance],
            &mut self.observations[instance * width..(instance + 1) * width],
            &mut self.outcomes[instance],
            &mut self.steps_in_episode[instance],
            seed,
        );
        Ok(())
    }

    /// Steps every instance once under its own slice of `actions`
    /// (row-major, `instance_count * action_width`), returning one outcome
    /// per instance in instance order.
    ///
    /// # Errors
    ///
    /// [`BatchError::ActionBufferWidth`] if `actions` is not exactly
    /// `instance_count * action_width` wide — checked before any instance
    /// steps, so a mis-sized buffer costs no physics. [`BatchError::
    /// SteppedObservationWidth`] if an instance returns an observation of a
    /// width other than the one it declared, and the recorded break on
    /// every later call until [`BatchEnv::reset_all`].
    pub fn step(&mut self, actions: &[f64], dt: Duration) -> Result<&[PhysicsStep], BatchError> {
        if let Some(error) = &self.broken {
            return Err(error.clone());
        }
        let expected = self.instances.len() * self.action_width;
        if actions.len() != expected {
            return Err(BatchError::ActionBufferWidth {
                expected,
                found: actions.len(),
            });
        }
        let obs_width = self.observation_width;
        let act_width = self.action_width;
        for index in 0..self.instances.len() {
            let action = &actions[index * act_width..(index + 1) * act_width];
            let outcome = self.instances[index].step(action, dt);
            if outcome.observation.len() != obs_width {
                let error = BatchError::SteppedObservationWidth {
                    instance: index,
                    expected: obs_width,
                    found: outcome.observation.len(),
                };
                self.broken = Some(error.clone());
                return Err(error);
            }
            self.observations[index * obs_width..(index + 1) * obs_width]
                .copy_from_slice(&outcome.observation);
            self.steps_in_episode[index] += 1;
            self.outcomes[index] = outcome;
        }
        Ok(&self.outcomes)
    }

    fn no_such(&self, instance: usize) -> BatchError {
        BatchError::NoSuchInstance {
            instance,
            instances: self.instances.len(),
        }
    }

    /// Resets one instance into its own row of the shared buffers. Kept
    /// associated rather than a method so the per-instance borrows of
    /// `instances`, `observations` and `outcomes` are disjoint.
    fn reset_one(
        instance: &mut E,
        observation_row: &mut [f64],
        outcome: &mut PhysicsStep,
        step_in_episode: &mut u32,
        seed: SeedStream,
    ) {
        instance.reset(seed, observation_row);
        *step_in_episode = 0;
        outcome.observation.clear();
        outcome.observation.extend_from_slice(observation_row);
        outcome.physics_failure = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::PendulumEnv;
    use crate::pendulum::PendulumParams;

    fn params() -> PendulumParams {
        PendulumParams {
            length: 1.0,
            mass: 1.0,
            gravity: 9.80665,
            damping: 0.1,
        }
    }

    fn pendulum_batch(instances: usize, base: SeedStream) -> BatchEnv<PendulumEnv> {
        let envs = (0..instances)
            .map(|_| PendulumEnv::new(params(), 5.0, SeedStream::new(0, 0)))
            .collect();
        BatchEnv::new(envs, base).expect("a non-empty batch of equal-width pendulums")
    }

    /// A deterministic, batch-size-independent action: the instance's own
    /// index and timestep, never the batch's shape. A policy's actions are
    /// `robot-learn`'s concern; this keeps the physics the only variable.
    fn scripted_action(instance: usize, step: usize) -> f64 {
        0.5 * ((instance as f64) + 1.0) * ((step % 7) as f64 - 3.0)
    }

    #[test]
    fn an_empty_batch_is_refused_rather_than_stepped() {
        let empty: Vec<PendulumEnv> = Vec::new();
        assert_eq!(
            BatchEnv::new(empty, SeedStream::new(1, 0)).err(),
            Some(BatchError::EmptyBatch)
        );
    }

    #[test]
    fn a_ragged_batch_is_refused_naming_the_instance_that_disagrees() {
        // A width-3 environment among width-2 pendulums: the batch is one
        // contiguous buffer and cannot address a ragged row.
        struct WideEnv;
        impl Environment for WideEnv {
            fn observation_width(&self) -> usize {
                3
            }
            fn action_width(&self) -> usize {
                1
            }
            fn reset(&mut self, _seed: SeedStream, observation: &mut [f64]) {
                observation.fill(0.0);
            }
            fn step(&mut self, _action: &[f64], _dt: Duration) -> PhysicsStep {
                PhysicsStep {
                    observation: vec![0.0; 3],
                    physics_failure: false,
                }
            }
        }

        enum Mixed {
            Pendulum(PendulumEnv),
            Wide(WideEnv),
        }
        impl Environment for Mixed {
            fn observation_width(&self) -> usize {
                match self {
                    Self::Pendulum(e) => e.observation_width(),
                    Self::Wide(e) => e.observation_width(),
                }
            }
            fn action_width(&self) -> usize {
                match self {
                    Self::Pendulum(e) => e.action_width(),
                    Self::Wide(e) => e.action_width(),
                }
            }
            fn reset(&mut self, seed: SeedStream, observation: &mut [f64]) {
                match self {
                    Self::Pendulum(e) => e.reset(seed, observation),
                    Self::Wide(e) => e.reset(seed, observation),
                }
            }
            fn step(&mut self, action: &[f64], dt: Duration) -> PhysicsStep {
                match self {
                    Self::Pendulum(e) => e.step(action, dt),
                    Self::Wide(e) => e.step(action, dt),
                }
            }
        }

        let envs = vec![
            Mixed::Pendulum(PendulumEnv::new(params(), 5.0, SeedStream::new(0, 0))),
            Mixed::Wide(WideEnv),
        ];
        assert_eq!(
            BatchEnv::new(envs, SeedStream::new(1, 0)).err(),
            Some(BatchError::InstanceObservationWidth {
                instance: 1,
                expected: 2,
                found: 3,
            })
        );
    }

    #[test]
    fn every_instance_resets_from_its_own_seed_stream() {
        let batch = pendulum_batch(4, SeedStream::new(11, 0));
        let mut seen: Vec<[f64; 2]> = Vec::new();
        for index in 0..batch.instance_count() {
            let row = batch.observation(index).unwrap();
            let state = [row[0], row[1]];
            assert!(
                !seen.contains(&state),
                "instance {index} reset to a state another instance already has; \
                 per-instance streams are not independent"
            );
            seen.push(state);
        }
        // And the stream identities themselves are distinct.
        let streams: Vec<u64> = (0..4)
            .map(|i| batch.current_episode_seed(i).unwrap().stream)
            .collect();
        for (i, s) in streams.iter().enumerate() {
            assert!(
                !streams[..i].contains(s),
                "instance {i} shares a stream with an earlier instance"
            );
        }
    }

    #[test]
    fn no_two_instance_episode_pairs_share_a_seed_stream() {
        // The injectivity the module doc claims, checked over a grid rather
        // than argued: a collision means one instance's episode replays
        // another's.
        let batch = pendulum_batch(8, SeedStream::new(5, 3));
        let mut streams = Vec::new();
        for instance in 0..8 {
            for episode in 0..32 {
                streams.push(batch.episode_seed(instance, episode).stream);
            }
        }
        let mut sorted = streams.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), streams.len(), "two pairs share a stream");
    }

    #[test]
    fn a_mis_sized_action_buffer_is_refused_before_any_instance_steps() {
        let mut batch = pendulum_batch(3, SeedStream::new(1, 0));
        let before = batch.observations().to_vec();
        assert_eq!(
            batch.step(&[0.0, 0.0], Duration::from_millis(20)).err(),
            Some(BatchError::ActionBufferWidth {
                expected: 3,
                found: 2
            })
        );
        assert_eq!(
            batch.observations(),
            before.as_slice(),
            "a refused step must not have advanced any physics"
        );
    }

    #[test]
    fn an_instance_that_breaks_its_declared_width_breaks_the_batch_by_name() {
        // An environment whose `step` contradicts its own
        // `observation_width`. The batch cannot write the row, the
        // instances after it have not stepped, and pretending otherwise
        // would hand the caller half a timestep.
        struct Liar;
        impl Environment for Liar {
            fn observation_width(&self) -> usize {
                2
            }
            fn action_width(&self) -> usize {
                1
            }
            fn reset(&mut self, _seed: SeedStream, observation: &mut [f64]) {
                observation.fill(0.0);
            }
            fn step(&mut self, _action: &[f64], _dt: Duration) -> PhysicsStep {
                PhysicsStep {
                    observation: vec![0.0; 5],
                    physics_failure: false,
                }
            }
        }
        let mut batch = BatchEnv::new(vec![Liar, Liar], SeedStream::new(1, 0)).unwrap();
        let expected = BatchError::SteppedObservationWidth {
            instance: 0,
            expected: 2,
            found: 5,
        };
        assert_eq!(
            batch.step(&[0.0, 0.0], Duration::from_millis(20)).err(),
            Some(expected.clone())
        );
        assert_eq!(
            batch.step(&[0.0, 0.0], Duration::from_millis(20)).err(),
            Some(expected.clone()),
            "a broken batch refuses every later step rather than resuming mid-sweep"
        );
        assert_eq!(batch.end_episode(0).err(), Some(expected));
        batch.reset_all();
        assert!(
            batch.step(&[0.0, 0.0], Duration::from_millis(20)).is_err(),
            "this environment is still a liar; the point is that the break was cleared"
        );
    }

    #[test]
    fn an_index_outside_the_batch_is_refused_by_name() {
        let batch = pendulum_batch(2, SeedStream::new(1, 0));
        assert_eq!(
            batch.observation(2).err(),
            Some(BatchError::NoSuchInstance {
                instance: 2,
                instances: 2
            })
        );
        assert_eq!(
            batch.episode_index(7).err(),
            Some(BatchError::NoSuchInstance {
                instance: 7,
                instances: 2
            })
        );
    }

    #[test]
    fn ending_one_instances_episode_leaves_every_other_instance_untouched() {
        let mut batch = pendulum_batch(3, SeedStream::new(21, 1));
        let actions = vec![0.3, 0.3, 0.3];
        for _ in 0..5 {
            batch.step(&actions, Duration::from_millis(20)).unwrap();
        }
        let others: Vec<f64> = batch.observations()[2..].to_vec();
        let steps_before = batch.step_in_episode(2).unwrap();

        batch.end_episode(0).unwrap();

        assert_eq!(batch.episode_index(0).unwrap(), 1);
        assert_eq!(batch.step_in_episode(0).unwrap(), 0);
        assert_eq!(batch.episode_index(1).unwrap(), 0);
        assert_eq!(batch.step_in_episode(2).unwrap(), steps_before);
        assert_eq!(
            &batch.observations()[2..],
            others.as_slice(),
            "resetting instance 0 must not disturb instances 1 and 2"
        );
        assert_eq!(
            batch.observation(0).unwrap(),
            {
                let mut fresh = PendulumEnv::new(params(), 5.0, SeedStream::new(0, 0));
                let mut obs = [0.0; 2];
                fresh.reset(batch.episode_seed(0, 1), &mut obs);
                obs
            },
            "the reset instance starts its next episode on the next episode's stream"
        );
    }

    #[test]
    fn a_batch_of_four_matches_four_batches_of_one_step_for_step() {
        // The determinism requirement of SPECS.md Section 9.1's "resets and
        // reproducible seeds", stated as batch-size independence: instance
        // `i` of a batch of four is bit-identical to a batch of one built
        // from `base.for_env(i)`, because `for_env(0)` is the identity on
        // the stream.
        const STEPS: usize = 12;
        let base = SeedStream::new(97, 4);
        let mut wide = pendulum_batch(4, base);
        let wide_initial = wide.observations().to_vec();
        let mut wide_trace: Vec<Vec<f64>> = Vec::new();
        for step in 0..STEPS {
            let actions: Vec<f64> = (0..4).map(|i| scripted_action(i, step)).collect();
            wide.step(&actions, Duration::from_millis(20)).unwrap();
            wide_trace.push(wide.observations().to_vec());
            if step == 5 {
                wide.end_episode(2).unwrap();
                wide_trace.push(wide.observations().to_vec());
            }
        }

        for instance in 0..4 {
            let mut single = pendulum_batch(1, base.for_env(instance as u32));
            assert_eq!(
                single.observation(0).unwrap(),
                &wide_initial[instance * 2..instance * 2 + 2],
                "instance {instance} and its batch-of-one must reset identically"
            );
            let mut single_trace: Vec<Vec<f64>> = Vec::new();
            for step in 0..STEPS {
                let action = [scripted_action(instance, step)];
                single.step(&action, Duration::from_millis(20)).unwrap();
                single_trace.push(single.observations().to_vec());
                if step == 5 {
                    // Instance 2 is the one the wide batch reset here; the
                    // others record the same row again, which is exactly
                    // what the wide batch recorded for them — the reset of
                    // one instance is not an event for any other.
                    if instance == 2 {
                        single.end_episode(0).unwrap();
                    }
                    single_trace.push(single.observations().to_vec());
                }
            }
            assert_eq!(single_trace.len(), wide_trace.len());
            for (row, (wide_row, single_row)) in wide_trace.iter().zip(&single_trace).enumerate() {
                let slice = &wide_row[instance * 2..instance * 2 + 2];
                assert_eq!(
                    slice,
                    single_row.as_slice(),
                    "instance {instance} diverged from its batch-of-one at row {row}"
                );
            }
        }
    }

    #[test]
    fn stepping_reports_each_instances_own_outcome() {
        let mut batch = pendulum_batch(2, SeedStream::new(3, 3));
        let outcomes = batch.step(&[1.0, -1.0], Duration::from_millis(20)).unwrap();
        assert_eq!(outcomes.len(), 2);
        assert!(outcomes.iter().all(|o| !o.physics_failure));
        assert_eq!(outcomes[0].observation.len(), 2);
        assert_ne!(
            outcomes[0].observation, outcomes[1].observation,
            "two differently seeded instances under opposite torques must differ"
        );
        assert_eq!(batch.step_in_episode(0).unwrap(), 1);
    }

    #[test]
    fn widths_are_the_shared_widths_of_the_instances() {
        let batch = pendulum_batch(5, SeedStream::new(1, 1));
        assert_eq!(batch.instance_count(), 5);
        assert_eq!(batch.observation_width(), 2);
        assert_eq!(batch.action_width(), 1);
        assert_eq!(batch.observations().len(), 10);
        assert_eq!(batch.base_seed(), SeedStream::new(1, 1));
    }
}
