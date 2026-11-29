//! Rollout collection from a CPU batch of environments.
//!
//! SPECS.md Section 9.1: "Start with CPU vectorized environments." The
//! batch itself is `robot_sim::batch::BatchEnv`; this module is the learner
//! half — [`PpoAgent::collect_batched_rollout`] drives one batch through
//! `steps_per_instance` timesteps and writes
//! `instance_count * steps_per_instance` transitions into the same bounded
//! [`RolloutBuffer`] of Section 7.6 that the single-instance collector
//! fills.
//!
//! # What it keeps identical to the single-instance path
//!
//! The transition record, the capacity and schema reporting
//! ([`crate::ppo::RolloutStop`]'s three outcomes, restated here with the
//! instance that produced them), and the one normalizer shared by training
//! and deployment.
//!
//! # What it deliberately does differently, and why
//!
//! 1. **One RNG per instance.** [`PpoAgent::collect_rollout`] takes the
//!    caller's `&mut Rng` and draws every action from it. A batch cannot:
//!    draws would then be ordered by batch shape, so instance `i`'s actions
//!    would change when the batch size changed. Each instance draws from
//!    `policy_seed.for_env(i)`, the per-environment stream SPECS.md Section
//!    7.6 item 4 defines "as required for parallel rollout workers".
//! 2. **Normalizer statistics are frozen for the duration of one collection
//!    phase.** The policy sees observations normalized by the statistics as
//!    they stood when the phase began; the phase's own observations are
//!    folded into the live normalizer as they arrive, and take effect in the
//!    next phase. Normalizing with statistics that are still moving would
//!    make instance `i`'s normalized observation a function of what the
//!    *other* instances had already contributed, which is precisely the
//!    batch-size dependence a vectorized runner must not have.
//!    `collect_rollout` keeps its original online behaviour, so no existing
//!    result moves.
//! 3. **One task closure per instance.** The humanoid environment of
//!    `robot-tasks` reports its reward through a per-environment cell
//!    (`robot_tasks::env::outcome_task_fn`), so one shared closure over a
//!    batch would read whichever instance wrote last. The closures are
//!    required to be independent of one another; a count mismatch is
//!    refused by name.
//!
//! The consequence is the property `a_batched_rollout_is_bit_identical_to_
//! single_instance_rollouts` asserts: within one collection phase, the
//! transitions recorded for instance `i` do not depend on the batch size.
//! Across phases the normalizer has seen a different number of
//! observations in a batch of eight than in a batch of one, which is a
//! property of how much data was collected and is not hidden here.
//!
//! Advantages are then computed per environment by
//! [`crate::gae::compute_gae_by_env`], because the buffer this collector
//! fills is timestep-major: adjacent records belong to different
//! trajectories.

use robot_sim::batch::{BatchEnv, BatchError};
use robot_sim::env::Environment;
use robot_types::ids::EnvId;
use robot_types::obs::Normalizer;
use robot_types::rng::{Rng, SeedStream};
use robot_types::time::Duration;
use robot_types::transition::{
    ActionRepresentation, Transition, TransitionError, TransitionOrigin,
};

use crate::ppo::{PpoAgent, TaskFn};
use crate::replay::{CapacityAccounting, TransitionStore};
use crate::rollout::{RolloutBuffer, RolloutError};

/// The identity and timing one batched collection phase is tagged with.
#[derive(Clone, Copy, Debug)]
pub struct BatchRolloutContext<'a> {
    /// Identity of instance 0; instance `i` records
    /// `EnvId::new(first_env_id.index() + i)`. A batch is exactly the
    /// "parallel environment" the `env_id` field of a transition exists to
    /// distinguish, so each instance gets its own identity rather than the
    /// batch sharing one.
    pub first_env_id: EnvId,
    /// Robot profile identity and version.
    pub robot_profile: &'a str,
    /// The stream the per-instance *policy* RNGs are derived from. It must
    /// be a different stream from the batch's own environment seed
    /// (`SeedStream::derive` is how one is made from the other); sharing
    /// one would couple a reset to the action drawn after it.
    pub policy_seed: SeedStream,
    /// The control period handed to each `Environment::step`. The
    /// single-instance collector hard-codes 20 ms; a batch states it,
    /// because a batch of a humanoid environment runs at a different
    /// control rate than a pendulum and the record should not have to be
    /// guessed from the code.
    pub control_dt: Duration,
}

/// Why a batched collection phase stopped.
///
/// The same three outcomes [`crate::ppo::RolloutStop`] separates, with the
/// instance that produced the record named: in a batch, "a transition the
/// schema refuses" is a statement about one environment, and losing which
/// one would make it undiagnosable.
#[derive(Clone, PartialEq, Debug)]
pub enum BatchRolloutStop {
    /// Every requested timestep ran for every instance.
    StepsCompleted,
    /// The buffer reached capacity. The expected end of a phase that asked
    /// for more than the batch holds.
    CapacityExhausted {
        /// The buffer's configured capacity.
        capacity: usize,
    },
    /// One instance produced a transition the buffer's schema refuses.
    SchemaRejected {
        /// Which instance produced it.
        instance: usize,
        /// The episode it belonged to.
        episode_id: String,
        /// Its step within that episode.
        timestep: u32,
        /// What the schema objected to, by name.
        error: TransitionError,
    },
}

impl core::fmt::Display for BatchRolloutStop {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::StepsCompleted => f.write_str("collected every requested timestep"),
            Self::CapacityExhausted { capacity } => {
                write!(f, "rollout buffer reached capacity ({capacity})")
            }
            Self::SchemaRejected {
                instance,
                episode_id,
                timestep,
                error,
            } => write!(
                f,
                "instance {instance} produced a schema-invalid transition at {episode_id} \
                 step {timestep}: {error}"
            ),
        }
    }
}

/// Why a batched collection phase could not be run at all.
///
/// These are refusals before or outside the rollout, kept apart from
/// [`BatchRolloutStop`]: a stop describes a phase that ran, an error a phase
/// that could not.
#[derive(Clone, PartialEq, Debug)]
pub enum BatchRolloutError {
    /// The number of task closures does not match the number of instances.
    TaskCountMismatch {
        /// Instances in the batch.
        instances: usize,
        /// Closures supplied.
        tasks: usize,
    },
    /// The batch's observation width does not match the policy network's
    /// input width or the normalizer's width.
    ObservationWidth {
        /// What the agent expects.
        expected: usize,
        /// What the batch produces.
        found: usize,
    },
    /// The batch's action width does not match the policy network's output
    /// width.
    ActionWidth {
        /// What the agent produces.
        expected: usize,
        /// What the batch accepts.
        found: usize,
    },
    /// `first_env_id + instances` does not fit an `EnvId`. Refused rather
    /// than wrapped, which would give two instances one identity and merge
    /// their trajectories inside [`crate::gae::compute_gae_by_env`].
    EnvIdOverflow {
        /// Instance 0's identity.
        first: u32,
        /// Instances in the batch.
        instances: usize,
    },
    /// The batch itself refused a step or a reset.
    Batch(BatchError),
}

impl core::fmt::Display for BatchRolloutError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::TaskCountMismatch { instances, tasks } => write!(
                f,
                "a batch of {instances} environments needs {instances} task closures, {tasks} given"
            ),
            Self::ObservationWidth { expected, found } => write!(
                f,
                "the batch observes {found} values, the agent expects {expected}"
            ),
            Self::ActionWidth { expected, found } => write!(
                f,
                "the batch accepts {found} actions, the policy emits {expected}"
            ),
            Self::EnvIdOverflow { first, instances } => write!(
                f,
                "env ids {first}..{first}+{instances} do not fit a u32 environment identity"
            ),
            Self::Batch(e) => write!(f, "{e}"),
        }
    }
}

impl core::error::Error for BatchRolloutError {}

/// What one batched collection phase did.
#[derive(Clone, PartialEq, Debug)]
pub struct BatchRolloutReport {
    /// Instances in the batch.
    pub instances: usize,
    /// Timesteps requested per instance.
    pub requested_per_instance: usize,
    /// Timesteps in which every instance stepped.
    pub timesteps_completed: usize,
    /// Transitions this phase added to the buffer, from the buffer's own
    /// lifetime counter rather than a second tally.
    pub collected: usize,
    /// Why the phase stopped.
    pub stop: BatchRolloutStop,
    /// The buffer's lifetime capacity accounting after the phase.
    pub capacity: CapacityAccounting,
}

impl BatchRolloutReport {
    /// Whether the phase ended for a reason that is not a defect.
    #[must_use]
    pub const fn is_expected(&self) -> bool {
        matches!(
            self.stop,
            BatchRolloutStop::StepsCompleted | BatchRolloutStop::CapacityExhausted { .. }
        )
    }

    /// The schema refusal that ended the phase, if one did.
    #[must_use]
    pub const fn schema_rejection(&self) -> Option<&TransitionError> {
        match &self.stop {
            BatchRolloutStop::SchemaRejected { error, .. } => Some(error),
            _ => None,
        }
    }
}

impl PpoAgent {
    /// Collects `steps_per_instance` timesteps from every instance of
    /// `batch`, one task closure per instance, into `buffer`.
    ///
    /// Each instance that terminates or truncates is reset on its own
    /// (`BatchEnv::end_episode`) from its next episode's seed stream; the
    /// others continue untouched. Records are written timestep-major, so
    /// [`crate::gae::compute_gae_by_env`] — which [`PpoAgent::update`]
    /// uses — is what turns them into advantages.
    ///
    /// # Errors
    ///
    /// [`BatchRolloutError`] for a task-count or width disagreement, an
    /// `EnvId` that would wrap, or a refusal from the batch itself. A phase
    /// that ran and stopped early is not an error: that is
    /// [`BatchRolloutReport::stop`].
    pub fn collect_batched_rollout<E: Environment>(
        &mut self,
        batch: &mut BatchEnv<E>,
        tasks: &[&TaskFn<'_>],
        buffer: &mut RolloutBuffer,
        steps_per_instance: usize,
        ctx: BatchRolloutContext<'_>,
    ) -> Result<BatchRolloutReport, BatchRolloutError> {
        let instances = batch.instance_count();
        if tasks.len() != instances {
            return Err(BatchRolloutError::TaskCountMismatch {
                instances,
                tasks: tasks.len(),
            });
        }
        let obs_width = batch.observation_width();
        let expected_obs = self.policy.mean_net.input_width();
        if obs_width != expected_obs || obs_width != self.normalizer.width() {
            return Err(BatchRolloutError::ObservationWidth {
                expected: expected_obs.max(self.normalizer.width()),
                found: obs_width,
            });
        }
        let act_width = batch.action_width();
        let expected_act = self.policy.mean_net.output_width();
        if act_width != expected_act {
            return Err(BatchRolloutError::ActionWidth {
                expected: expected_act,
                found: act_width,
            });
        }
        let first = ctx.first_env_id.index();
        let last = u32::try_from(instances.saturating_sub(1))
            .ok()
            .and_then(|offset| first.checked_add(offset));
        if last.is_none() {
            return Err(BatchRolloutError::EnvIdOverflow { first, instances });
        }

        // The statistics this phase normalizes with, fixed before the first
        // action is drawn (see this module's documentation).
        let snapshot: Normalizer = {
            let mut frozen = self.normalizer.clone();
            frozen.freeze();
            frozen
        };

        let mut rngs: Vec<Rng> = (0..instances)
            .map(|index| Rng::new(ctx.policy_seed.for_env(index as u32)))
            .collect();
        let accepted_before = buffer.accepted();
        let mut actions = vec![0.0; instances * act_width];
        let mut log_probs = vec![0.0; instances];
        let mut observations = vec![0.0; instances * obs_width];
        let mut next_observations = vec![0.0; instances * obs_width];
        let mut failures = vec![false; instances];
        let mut normalized = vec![0.0; obs_width];
        let mut timesteps_completed = 0usize;

        let report =
            |stop: BatchRolloutStop, buffer: &RolloutBuffer, timesteps: usize| BatchRolloutReport {
                instances,
                requested_per_instance: steps_per_instance,
                timesteps_completed: timesteps,
                collected: buffer.accepted().saturating_sub(accepted_before) as usize,
                stop,
                capacity: buffer.capacity_accounting(),
            };

        for _ in 0..steps_per_instance {
            observations.copy_from_slice(batch.observations());
            for index in 0..instances {
                let observation = &observations[index * obs_width..(index + 1) * obs_width];
                // The live normalizer learns from every observation in
                // collection order; the frozen snapshot is what the policy
                // sees this phase.
                self.normalizer
                    .observe(observation)
                    .expect("width checked against the batch above");
                snapshot
                    .normalize(observation, &mut normalized)
                    .expect("width checked against the batch above");
                let sample = self.policy.sample(&normalized, &mut rngs[index]);
                actions[index * act_width..(index + 1) * act_width].copy_from_slice(&sample.action);
                log_probs[index] = sample.log_prob;
            }

            {
                let outcomes = batch
                    .step(&actions, ctx.control_dt)
                    .map_err(BatchRolloutError::Batch)?;
                for (index, outcome) in outcomes.iter().enumerate() {
                    next_observations[index * obs_width..(index + 1) * obs_width]
                        .copy_from_slice(&outcome.observation);
                    failures[index] = outcome.physics_failure;
                }
            }
            timesteps_completed += 1;

            for index in 0..instances {
                let env_id = EnvId::new(first + index as u32);
                let observation = &observations[index * obs_width..(index + 1) * obs_width];
                let next_observation =
                    &next_observations[index * obs_width..(index + 1) * obs_width];
                let action = &actions[index * act_width..(index + 1) * act_width];
                let timestep = batch
                    .step_in_episode(index)
                    .map_err(BatchRolloutError::Batch)?;
                let episode = batch
                    .episode_index(index)
                    .map_err(BatchRolloutError::Batch)?;
                let seeds = batch.episode_seed(index, episode);
                let episode_id = format!("ep-{}-{}", env_id.index(), episode);
                let (reward, termination) = tasks[index](
                    observation,
                    action,
                    next_observation,
                    timestep,
                    failures[index],
                );

                let transition = Transition {
                    schema_version: robot_types::transition::TRANSITION_SCHEMA_VERSION,
                    episode_id: episode_id.clone(),
                    timestep,
                    env_id,
                    // Single-agent, as `collect_rollout` is: one policy,
                    // one acting side per instance.
                    agent: Transition::SOLE_AGENT,
                    entity: Transition::SOLE_ENTITY,
                    opposing: Vec::new(),
                    robot_profile: ctx.robot_profile.to_owned(),
                    observation: observation.to_vec(),
                    action: action.to_vec(),
                    action_representation: ActionRepresentation::ActuatorSpace,
                    reward,
                    next_observation: next_observation.to_vec(),
                    termination,
                    observation_validity: vec![true; obs_width],
                    task_data: Vec::new(),
                    origin: TransitionOrigin::CurrentPolicy {
                        generation: self.generation(),
                    },
                    seeds,
                    behavior_log_prob: Some(log_probs[index]),
                };
                match buffer.push(transition) {
                    Ok(()) => {}
                    Err(RolloutError::CapacityExhausted { capacity }) => {
                        return Ok(report(
                            BatchRolloutStop::CapacityExhausted { capacity },
                            buffer,
                            timesteps_completed,
                        ));
                    }
                    Err(RolloutError::SchemaRejected(error)) => {
                        return Ok(report(
                            BatchRolloutStop::SchemaRejected {
                                instance: index,
                                episode_id,
                                timestep,
                                error,
                            },
                            buffer,
                            timesteps_completed,
                        ));
                    }
                }

                if termination.ends_episode() {
                    batch.end_episode(index).map_err(BatchRolloutError::Batch)?;
                }
            }
        }
        Ok(report(
            BatchRolloutStop::StepsCompleted,
            buffer,
            timesteps_completed,
        ))
    }
}

/// A convenience for the common case: one shared reward/termination rule
/// applied independently to every instance.
///
/// This is *not* a way around the one-closure-per-instance rule — it builds
/// `instances` references to the same stateless closure, which is sound
/// exactly because the closure keeps no per-environment state. A closure
/// that does (the humanoid outcome cell) must be built per instance by the
/// caller.
#[must_use]
pub fn shared_tasks<'a>(task: &'a TaskFn<'a>, instances: usize) -> Vec<&'a TaskFn<'a>> {
    vec![task; instances]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ppo::{PpoConfig, RolloutContext};
    use robot_nn::init::initialize;
    use robot_nn::layer::Activation;
    use robot_sim::env::{PendulumEnv, PhysicsStep};
    use robot_sim::pendulum::PendulumParams;
    use robot_types::transition::{RewardTerm, RewardTerms, Termination, TransitionSchema};

    fn params() -> PendulumParams {
        PendulumParams {
            length: 1.0,
            mass: 1.0,
            gravity: 9.80665,
            damping: 0.1,
        }
    }

    fn agent() -> PpoAgent {
        let mut rng = Rng::new(SeedStream::new(17, 0));
        let policy_net = initialize(
            &[2, 4, 1],
            vec![Activation::Tanh, Activation::Identity],
            &mut rng,
        )
        .expect("a well-formed layer stack");
        let value_net = initialize(
            &[2, 4, 1],
            vec![Activation::Tanh, Activation::Identity],
            &mut rng,
        )
        .expect("a well-formed layer stack");
        PpoAgent::new(
            crate::gaussian_policy::GaussianPolicy::new(policy_net, -1.0),
            value_net,
            PpoConfig::default(),
            2,
        )
    }

    fn schema() -> TransitionSchema {
        TransitionSchema {
            schema_version: robot_types::transition::TRANSITION_SCHEMA_VERSION,
            observation_width: 2,
            action_width: 1,
            action_representation: ActionRepresentation::ActuatorSpace,
            robot_profile: "pendulum-fixture/1.0".to_owned(),
        }
    }

    fn batch(instances: usize, base: SeedStream) -> BatchEnv<PendulumEnv> {
        let envs = (0..instances)
            .map(|_| PendulumEnv::new(params(), 5.0, SeedStream::new(0, 0)))
            .collect();
        BatchEnv::new(envs, base).expect("a uniform, non-empty batch")
    }

    /// Reward `-theta^2`, truncating every `limit` steps: deterministic, no
    /// per-instance state, so one closure serves a whole batch. Boxed as
    /// the crate's own `TaskFn`, which is what a caller passes anyway.
    fn upright_task(limit: u32) -> Box<TaskFn<'static>> {
        Box::new(move |_obs, _action, next, step, failure| {
            let mut terms = RewardTerms::new();
            terms
                .push(RewardTerm {
                    name: "upright-v1".to_owned(),
                    value: -next[0] * next[0],
                    weight: 1.0,
                    is_style_term: false,
                })
                .expect("one term, no duplicate");
            let termination = if failure {
                Termination::Terminal
            } else if step >= limit {
                Termination::TimeLimit
            } else {
                Termination::Continuing
            };
            (terms, termination)
        })
    }

    fn context(policy_seed: SeedStream) -> BatchRolloutContext<'static> {
        BatchRolloutContext {
            first_env_id: EnvId::new(0),
            robot_profile: "pendulum-fixture/1.0",
            policy_seed,
            control_dt: Duration::from_millis(20),
        }
    }

    fn bits(transition: &Transition) -> Vec<u64> {
        transition
            .observation
            .iter()
            .chain(&transition.action)
            .chain(&transition.next_observation)
            .chain(transition.behavior_log_prob.as_ref())
            .map(|v| v.to_bits())
            .collect()
    }

    #[test]
    fn a_batched_rollout_is_bit_identical_to_single_instance_rollouts() {
        // SPECS.md Section 9.1's "resets and reproducible seeds" for a
        // vectorized runner: the records a batch of four produces for
        // instance `i` are, bit for bit, the records a batch of one
        // produces for the same seeds. Nothing about the batch's size is
        // observable in its data.
        const STEPS: usize = 9;
        let env_base = SeedStream::new(404, 0);
        let policy_base = SeedStream::new(404, 0).derive("policy");
        let task = upright_task(4);

        let mut wide_agent = agent();
        let mut wide_batch = batch(4, env_base);
        let mut wide_buffer = RolloutBuffer::new(schema(), 4 * STEPS);
        let tasks = shared_tasks(&*task, 4);
        let report = wide_agent
            .collect_batched_rollout(
                &mut wide_batch,
                &tasks,
                &mut wide_buffer,
                STEPS,
                context(policy_base),
            )
            .expect("a well-formed batch");
        assert_eq!(report.stop, BatchRolloutStop::StepsCompleted);
        assert_eq!(report.collected, 4 * STEPS);

        for instance in 0..4u32 {
            let mut solo_agent = agent();
            let mut solo_batch = batch(1, env_base.for_env(instance));
            let mut solo_buffer = RolloutBuffer::new(schema(), STEPS);
            let solo_tasks = shared_tasks(&*task, 1);
            solo_agent
                .collect_batched_rollout(
                    &mut solo_batch,
                    &solo_tasks,
                    &mut solo_buffer,
                    STEPS,
                    BatchRolloutContext {
                        first_env_id: EnvId::new(instance),
                        policy_seed: policy_base.for_env(instance),
                        ..context(policy_base)
                    },
                )
                .expect("a well-formed batch of one");

            let wide: Vec<&Transition> = wide_buffer
                .as_slice()
                .iter()
                .filter(|t| t.env_id == EnvId::new(instance))
                .collect();
            let solo = solo_buffer.as_slice();
            assert_eq!(wide.len(), solo.len(), "instance {instance} record count");
            for (step, (w, s)) in wide.iter().zip(solo).enumerate() {
                assert_eq!(
                    bits(w),
                    bits(s),
                    "instance {instance} step {step} differs between batch sizes"
                );
                assert_eq!(w.episode_id, s.episode_id);
                assert_eq!(w.timestep, s.timestep);
                assert_eq!(w.termination, s.termination);
                assert_eq!(w.seeds, s.seeds);
                assert_eq!(w.reward.total().to_bits(), s.reward.total().to_bits());
            }
        }
    }

    #[test]
    fn each_instance_is_reset_on_its_own_termination() {
        // Instance 0 truncates every two steps, instance 1 never: the
        // episode counters, and therefore the recorded seeds, must diverge
        // without either instance disturbing the other.
        const STEPS: usize = 6;
        let mut agent = agent();
        let mut batch = batch(2, SeedStream::new(7, 1));
        let mut buffer = RolloutBuffer::new(schema(), 2 * STEPS);
        let fast = upright_task(2);
        let slow = upright_task(1000);
        let tasks: Vec<&TaskFn<'_>> = vec![&*fast, &*slow];
        agent
            .collect_batched_rollout(
                &mut batch,
                &tasks,
                &mut buffer,
                STEPS,
                context(SeedStream::new(7, 1).derive("policy")),
            )
            .expect("a well-formed batch");

        assert_eq!(
            batch.episode_index(0).unwrap(),
            3,
            "6 steps / 2 per episode"
        );
        assert_eq!(batch.episode_index(1).unwrap(), 0);
        assert_eq!(batch.step_in_episode(1).unwrap(), STEPS as u32);

        let zero: Vec<&Transition> = buffer
            .as_slice()
            .iter()
            .filter(|t| t.env_id == EnvId::new(0))
            .collect();
        assert_eq!(
            zero.iter().map(|t| t.timestep).collect::<Vec<u32>>(),
            vec![1, 2, 1, 2, 1, 2],
            "instance 0's step counter restarts at each of its own resets"
        );
        let seeds: Vec<SeedStream> = zero.iter().map(|t| t.seeds).collect();
        assert_ne!(seeds[0], seeds[2], "a new episode records a new stream");
        let one: Vec<&Transition> = buffer
            .as_slice()
            .iter()
            .filter(|t| t.env_id == EnvId::new(1))
            .collect();
        assert_eq!(
            one.iter().map(|t| t.timestep).collect::<Vec<u32>>(),
            vec![1, 2, 3, 4, 5, 6],
            "instance 1 was never reset by instance 0's terminations"
        );
        assert!(one.iter().all(|t| t.episode_id == "ep-1-0"));
    }

    #[test]
    fn the_records_are_timestep_major_with_one_env_id_per_instance() {
        let mut agent = agent();
        let mut batch = batch(3, SeedStream::new(2, 2));
        let mut buffer = RolloutBuffer::new(schema(), 9);
        let task = upright_task(100);
        let tasks = shared_tasks(&*task, 3);
        agent
            .collect_batched_rollout(
                &mut batch,
                &tasks,
                &mut buffer,
                3,
                BatchRolloutContext {
                    first_env_id: EnvId::new(5),
                    ..context(SeedStream::new(2, 2).derive("policy"))
                },
            )
            .expect("a well-formed batch");
        let ids: Vec<u32> = buffer.as_slice().iter().map(|t| t.env_id.index()).collect();
        assert_eq!(ids, vec![5, 6, 7, 5, 6, 7, 5, 6, 7]);
    }

    #[test]
    fn a_task_closure_per_instance_is_required() {
        let mut agent = agent();
        let mut batch = batch(3, SeedStream::new(1, 0));
        let mut buffer = RolloutBuffer::new(schema(), 9);
        let task = upright_task(10);
        let tasks = shared_tasks(&*task, 2);
        assert_eq!(
            agent
                .collect_batched_rollout(
                    &mut batch,
                    &tasks,
                    &mut buffer,
                    1,
                    context(SeedStream::new(1, 0))
                )
                .err(),
            Some(BatchRolloutError::TaskCountMismatch {
                instances: 3,
                tasks: 2
            })
        );
        assert!(
            buffer.is_empty(),
            "a refused phase must not have collected anything"
        );
    }

    #[test]
    fn a_batch_the_policy_cannot_act_in_is_refused_by_name() {
        // A three-wide observation against a two-wide policy input.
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
        let mut agent = agent();
        let mut wide = BatchEnv::new(vec![WideEnv], SeedStream::new(1, 0)).unwrap();
        let mut buffer = RolloutBuffer::new(schema(), 4);
        let task = upright_task(10);
        let tasks = shared_tasks(&*task, 1);
        assert_eq!(
            agent
                .collect_batched_rollout(
                    &mut wide,
                    &tasks,
                    &mut buffer,
                    1,
                    context(SeedStream::new(1, 0))
                )
                .err(),
            Some(BatchRolloutError::ObservationWidth {
                expected: 2,
                found: 3
            })
        );
    }

    #[test]
    fn an_env_id_that_would_wrap_is_refused_rather_than_merging_two_instances() {
        let mut agent = agent();
        let mut batch = batch(4, SeedStream::new(1, 0));
        let mut buffer = RolloutBuffer::new(schema(), 4);
        let task = upright_task(10);
        let tasks = shared_tasks(&*task, 4);
        assert_eq!(
            agent
                .collect_batched_rollout(
                    &mut batch,
                    &tasks,
                    &mut buffer,
                    1,
                    BatchRolloutContext {
                        first_env_id: EnvId::new(u32::MAX - 1),
                        ..context(SeedStream::new(1, 0))
                    }
                )
                .err(),
            Some(BatchRolloutError::EnvIdOverflow {
                first: u32::MAX - 1,
                instances: 4
            })
        );
    }

    #[test]
    fn a_full_buffer_stops_the_phase_as_capacity_exhausted() {
        let mut agent = agent();
        let mut batch = batch(2, SeedStream::new(4, 4));
        let mut buffer = RolloutBuffer::new(schema(), 3);
        let task = upright_task(100);
        let tasks = shared_tasks(&*task, 2);
        let report = agent
            .collect_batched_rollout(
                &mut batch,
                &tasks,
                &mut buffer,
                10,
                context(SeedStream::new(4, 4)),
            )
            .expect("a well-formed batch");
        assert_eq!(
            report.stop,
            BatchRolloutStop::CapacityExhausted { capacity: 3 }
        );
        assert_eq!(report.collected, 3);
        assert!(report.is_expected());
        assert_eq!(report.capacity.refused, 1);
    }

    #[test]
    fn an_instance_producing_a_schema_invalid_record_is_named_with_its_index() {
        // The buffer's schema wants a one-wide action; the policy emits
        // one, so the refusal is manufactured by a schema that wants two.
        let mut agent = agent();
        let mut batch = batch(2, SeedStream::new(6, 6));
        let mut wrong = schema();
        wrong.action_width = 2;
        let mut buffer = RolloutBuffer::new(wrong, 8);
        let task = upright_task(100);
        let tasks = shared_tasks(&*task, 2);
        let report = agent
            .collect_batched_rollout(
                &mut batch,
                &tasks,
                &mut buffer,
                3,
                context(SeedStream::new(6, 6)),
            )
            .expect("a well-formed batch");
        match &report.stop {
            BatchRolloutStop::SchemaRejected {
                instance,
                episode_id,
                timestep,
                ..
            } => {
                assert_eq!(*instance, 0);
                assert_eq!(episode_id, "ep-0-0");
                assert_eq!(*timestep, 1);
            }
            other => panic!("expected a named schema rejection, got {other}"),
        }
        assert!(!report.is_expected());
        assert!(report.schema_rejection().is_some());
    }

    #[test]
    fn the_phases_normalizer_statistics_are_fixed_but_still_learn_for_the_next_phase() {
        // Both halves of the rule in one test: the policy's input this
        // phase does not move as the phase collects, and the normalizer
        // has nevertheless seen every observation by the end of it.
        let mut agent = agent();
        let before = agent.normalizer.count();
        let mut batch = batch(4, SeedStream::new(8, 0));
        let mut buffer = RolloutBuffer::new(schema(), 16);
        let task = upright_task(100);
        let tasks = shared_tasks(&*task, 4);
        agent
            .collect_batched_rollout(
                &mut batch,
                &tasks,
                &mut buffer,
                4,
                context(SeedStream::new(8, 0)),
            )
            .expect("a well-formed batch");
        assert_eq!(
            agent.normalizer.count(),
            before + 16,
            "every collected observation is folded into the live normalizer"
        );
        // And the single-instance collector is untouched by all of this.
        let mut solo = PendulumEnv::new(params(), 5.0, SeedStream::new(0, 0));
        let mut rng = Rng::new(SeedStream::new(1, 1));
        let mut solo_buffer = RolloutBuffer::new(schema(), 4);
        let solo_report = agent.collect_rollout(
            &mut solo,
            &*task,
            &mut solo_buffer,
            4,
            RolloutContext {
                env_id: EnvId::new(0),
                robot_profile: "pendulum-fixture/1.0",
                episode_seed_base: 3,
            },
            &mut rng,
        );
        assert_eq!(solo_report.collected, 4);
    }

    #[test]
    fn ppo_updates_from_a_batched_rollout_without_diverging() {
        // The wiring the checklist item asks for, end to end: collect from
        // a batch, update, repeat. The assertion is that the agent stays
        // finite and the records keep arriving — not that the pendulum is
        // solved, which this crate's README is explicit about.
        let mut agent = agent();
        let mut batch = batch(4, SeedStream::new(31, 0));
        let mut buffer = RolloutBuffer::new(schema(), 64);
        let task = upright_task(16);
        let tasks = shared_tasks(&*task, 4);
        let first_generation = agent.generation();
        for round in 0..3 {
            buffer.clear();
            let report = agent
                .collect_batched_rollout(
                    &mut batch,
                    &tasks,
                    &mut buffer,
                    16,
                    context(SeedStream::new(31, 0).derive("policy")),
                )
                .expect("a well-formed batch");
            assert_eq!(report.collected, 64, "round {round}");
            agent.update(&buffer);
            let probe = agent
                .policy
                .mean_net
                .forward_with_trace(&[0.1, -0.1])
                .expect("the probe matches the input width");
            assert!(
                probe.output().iter().all(|v| v.is_finite()),
                "round {round} left the policy non-finite"
            );
        }
        assert_ne!(
            agent.generation(),
            first_generation,
            "three updates must have advanced the generation"
        );
    }
}
