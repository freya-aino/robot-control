//! Measured environment steps per second, and the training-duration
//! estimate SPECS.md Section 9.1 asks to derive from it: "Estimate training
//! duration from measured environment steps per second and required
//! experiment sizes before expanding scale."
//!
//! This module measures; it does not budget. SPECS.md Section 9.1 is
//! explicit that "performance is not budgeted on the current development
//! machine" and that "no run on the current machine may be reported as
//! meeting a runtime target", and the benchmark host is still open question
//! C-08. So a [`ThroughputRun`] carries the host it ran on and
//! [`ThroughputRun::estimate`] returns a duration, never a verdict: nothing
//! here compares a measurement to a target, because there is no designated
//! host to compare on.
//!
//! What it does give is the number that was missing: a measured cost per
//! environment step for a CPU batch (`robot_sim::batch::BatchEnv`, Section
//! 9.1's first deliverable), from which the wall time of an experiment of a
//! stated size follows by division. Two quantities are kept apart, because
//! they answer different questions:
//!
//! 1. [`measure_batch_stepping`] — the simulator's own cost, a batch
//!    stepped under a held action with no policy and no records.
//! 2. [`measure_batched_collection`] — the cost of a PPO collection phase:
//!    the same physics plus policy sampling, normalization and transition
//!    records. This is the number a training-duration estimate needs, and
//!    it is always the smaller rate of the two.
//!
//! Neither includes the optimizer; [`PpoAgent::update`] is a separate cost
//! and is not folded into a per-step rate that would then be wrong for any
//! other epoch count.

use robot_artifacts::toml::{Table, Value};
use robot_sim::batch::{BatchEnv, BatchError};
use robot_sim::env::Environment;
use robot_types::time::{Duration, HostClock, MonotonicClock};

use crate::batch_rollout::{BatchRolloutContext, BatchRolloutError, BatchRolloutReport};
use crate::ppo::{PpoAgent, TaskFn};
use crate::rollout::RolloutBuffer;

/// Why a throughput measurement could not be made, or could not be
/// reported.
#[derive(Clone, PartialEq, Debug)]
pub enum ThroughputError {
    /// Zero timesteps were asked for. A rate over no work is not a rate,
    /// and reporting zero or infinity for it would be a fabricated
    /// measurement.
    ZeroTimesteps,
    /// The clock reported no elapsed time across the run: the work was
    /// below the clock's resolution. Refused rather than divided by, which
    /// would report an infinite rate.
    ElapsedTooShort {
        /// Environment steps that were taken.
        env_steps: u64,
    },
    /// The held action is not one instance's action width.
    ActionWidth {
        /// The batch's action width.
        expected: usize,
        /// What was supplied.
        found: usize,
    },
    /// The batch refused a step.
    Batch(BatchError),
    /// The collection phase was refused.
    Rollout(BatchRolloutError),
}

impl core::fmt::Display for ThroughputError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::ZeroTimesteps => f.write_str("a throughput run needs at least one timestep"),
            Self::ElapsedTooShort { env_steps } => write!(
                f,
                "{env_steps} environment steps elapsed below the clock's resolution; \
                 measure more steps"
            ),
            Self::ActionWidth { expected, found } => write!(
                f,
                "the held action has width {found}, the batch's instances accept {expected}"
            ),
            Self::Batch(e) => write!(f, "{e}"),
            Self::Rollout(e) => write!(f, "{e}"),
        }
    }
}

impl core::error::Error for ThroughputError {}

/// One measured run: what was stepped, how much of it, and how long it
/// took.
///
/// `env_steps` is `instances * timesteps`, the quantity SPECS.md Section
/// 9.1 calls environment steps. `substeps_per_env_step` records how many
/// physics integrations one environment step performs, because an
/// environment step of the humanoid path is five physics steps and a
/// pendulum's is one — a rate quoted without it is not comparable between
/// the two.
#[derive(Clone, PartialEq, Debug)]
pub struct ThroughputRun {
    /// What was measured, as a stable label a record can cite.
    pub label: String,
    /// Instances in the batch.
    pub instances: usize,
    /// Timesteps every instance took.
    pub timesteps: usize,
    /// Physics steps inside one environment step, as declared by the
    /// caller — this module cannot see inside an [`Environment`].
    pub substeps_per_env_step: usize,
    /// Wall time for the whole run, on the host monotonic clock.
    pub elapsed: Duration,
}

impl ThroughputRun {
    /// Environment steps taken: `instances * timesteps`.
    #[must_use]
    pub const fn env_steps(&self) -> u64 {
        (self.instances as u64) * (self.timesteps as u64)
    }

    /// Physics steps taken: `env_steps * substeps_per_env_step`.
    #[must_use]
    pub const fn physics_steps(&self) -> u64 {
        self.env_steps() * (self.substeps_per_env_step as u64)
    }

    /// Environment steps per second of wall time.
    #[must_use]
    pub fn env_steps_per_second(&self) -> f64 {
        self.env_steps() as f64 / self.elapsed.as_secs_f64()
    }

    /// Wall-clock seconds one environment step cost.
    #[must_use]
    pub fn seconds_per_env_step(&self) -> f64 {
        self.elapsed.as_secs_f64() / self.env_steps() as f64
    }

    /// The estimated wall time of an experiment of `env_steps` environment
    /// steps at this measured rate.
    ///
    /// Division, stated as such: it assumes the rate holds at the
    /// experiment's scale, which a measurement at smoke scale on an
    /// undesignated host does not establish. It is the estimate Section 9.1
    /// asks for and nothing more.
    #[must_use]
    pub fn estimate(&self, env_steps: u64) -> Duration {
        Duration::from_secs_f64(env_steps as f64 * self.seconds_per_env_step())
    }

    /// The run as a TOML table, for a `docs/benchmarks/` record.
    ///
    /// Rendered through `robot_artifacts::toml` like every other artifact
    /// in this workspace, so a recorded run parses back into the same
    /// values rather than being hand-typed prose.
    #[must_use]
    pub fn to_table(&self) -> Table {
        let mut table = Table::new();
        table.insert("label", Value::String(self.label.clone()));
        table.insert("instances", Value::Integer(self.instances as i64));
        table.insert("timesteps", Value::Integer(self.timesteps as i64));
        table.insert(
            "substeps_per_env_step",
            Value::Integer(self.substeps_per_env_step as i64),
        );
        table.insert("env_steps", Value::Integer(self.env_steps() as i64));
        table.insert("physics_steps", Value::Integer(self.physics_steps() as i64));
        table.insert(
            "elapsed_s",
            Value::Float(round6(self.elapsed.as_secs_f64())),
        );
        table.insert(
            "env_steps_per_s",
            Value::Float(round6(self.env_steps_per_second())),
        );
        table.insert(
            "us_per_env_step",
            Value::Float(round6(self.seconds_per_env_step() * 1e6)),
        );
        table
    }
}

fn round6(value: f64) -> f64 {
    (value * 1e6).round() / 1e6
}

/// Measures the cost of stepping a batch under one held action, with no
/// policy and no records: the simulator's own throughput.
///
/// `held_action` is one instance's action, applied to every instance — a
/// cost measurement, not a behaviour one, so the action is whatever the
/// caller wants held. `substeps_per_env_step` is declared by the caller and
/// only recorded.
///
/// # Errors
///
/// [`ThroughputError::ZeroTimesteps`], [`ThroughputError::ActionWidth`],
/// [`ThroughputError::Batch`] from the batch itself, or
/// [`ThroughputError::ElapsedTooShort`] if the run finished inside the
/// clock's resolution.
pub fn measure_batch_stepping<E: Environment>(
    label: &str,
    batch: &mut BatchEnv<E>,
    held_action: &[f64],
    timesteps: usize,
    substeps_per_env_step: usize,
    dt: Duration,
) -> Result<ThroughputRun, ThroughputError> {
    if timesteps == 0 {
        return Err(ThroughputError::ZeroTimesteps);
    }
    if held_action.len() != batch.action_width() {
        return Err(ThroughputError::ActionWidth {
            expected: batch.action_width(),
            found: held_action.len(),
        });
    }
    let instances = batch.instance_count();
    let mut actions = Vec::with_capacity(instances * held_action.len());
    for _ in 0..instances {
        actions.extend_from_slice(held_action);
    }

    let clock = HostClock::new();
    let start = clock.now();
    for _ in 0..timesteps {
        batch.step(&actions, dt).map_err(ThroughputError::Batch)?;
    }
    let elapsed = elapsed_since(&clock, start, instances, timesteps)?;
    Ok(ThroughputRun {
        label: label.to_owned(),
        instances,
        timesteps,
        substeps_per_env_step,
        elapsed,
    })
}

/// What one collection measurement is of: the label it records under, how
/// long to run, how many physics steps one environment step performs, and
/// the collection context itself.
///
/// A struct rather than four more parameters, so the call site reads as a
/// description of the run rather than a column of positional arguments.
#[derive(Clone, Copy, Debug)]
pub struct CollectionProbe<'a> {
    /// What this run is called in the record.
    pub label: &'a str,
    /// Timesteps to collect per instance.
    pub timesteps: usize,
    /// Physics steps inside one environment step, recorded only.
    pub substeps_per_env_step: usize,
    /// The collection context handed to `collect_batched_rollout`.
    pub ctx: BatchRolloutContext<'a>,
}

/// Measures one PPO batched collection phase: physics, policy sampling,
/// normalization and transition records together.
///
/// Returns the run and the phase's own [`BatchRolloutReport`], because a
/// rate computed over a phase that stopped early at capacity would
/// overstate the work done — the caller can see both and the report's
/// `collected` is the record count the rate covers.
///
/// # Errors
///
/// [`ThroughputError::ZeroTimesteps`], [`ThroughputError::Rollout`] if the
/// phase was refused, or [`ThroughputError::ElapsedTooShort`].
pub fn measure_batched_collection<E: Environment>(
    agent: &mut PpoAgent,
    batch: &mut BatchEnv<E>,
    tasks: &[&TaskFn<'_>],
    buffer: &mut RolloutBuffer,
    probe: CollectionProbe<'_>,
) -> Result<(ThroughputRun, BatchRolloutReport), ThroughputError> {
    if probe.timesteps == 0 {
        return Err(ThroughputError::ZeroTimesteps);
    }
    let instances = batch.instance_count();
    let clock = HostClock::new();
    let start = clock.now();
    let report = agent
        .collect_batched_rollout(batch, tasks, buffer, probe.timesteps, probe.ctx)
        .map_err(ThroughputError::Rollout)?;
    let completed = report.timesteps_completed;
    let elapsed = elapsed_since(&clock, start, instances, completed)?;
    Ok((
        ThroughputRun {
            label: probe.label.to_owned(),
            instances,
            timesteps: completed,
            substeps_per_env_step: probe.substeps_per_env_step,
            elapsed,
        },
        report,
    ))
}

fn elapsed_since(
    clock: &HostClock,
    start: robot_types::time::Timestamp,
    instances: usize,
    timesteps: usize,
) -> Result<Duration, ThroughputError> {
    let (elapsed, _uncertainty) =
        clock
            .now()
            .since(start)
            .map_err(|_| ThroughputError::ElapsedTooShort {
                env_steps: (instances as u64) * (timesteps as u64),
            })?;
    if elapsed.nanos() <= 0 {
        return Err(ThroughputError::ElapsedTooShort {
            env_steps: (instances as u64) * (timesteps as u64),
        });
    }
    Ok(elapsed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use robot_sim::env::PendulumEnv;
    use robot_sim::pendulum::PendulumParams;
    use robot_types::rng::SeedStream;

    fn params() -> PendulumParams {
        PendulumParams {
            length: 1.0,
            mass: 1.0,
            gravity: 9.80665,
            damping: 0.1,
        }
    }

    fn pendulum_batch(instances: usize) -> BatchEnv<PendulumEnv> {
        let envs = (0..instances)
            .map(|_| PendulumEnv::new(params(), 5.0, SeedStream::new(0, 0)))
            .collect();
        BatchEnv::new(envs, SeedStream::new(99, 0)).expect("a uniform, non-empty batch")
    }

    fn run(instances: usize, timesteps: usize, elapsed_s: f64) -> ThroughputRun {
        ThroughputRun {
            label: "fixture".to_owned(),
            instances,
            timesteps,
            substeps_per_env_step: 1,
            elapsed: Duration::from_secs_f64(elapsed_s),
        }
    }

    #[test]
    fn the_rate_and_the_duration_estimate_are_exact_arithmetic_on_the_measured_run() {
        // 64 instances x 500 timesteps = 32,000 env steps in 2 s is 16,000
        // env steps per second, and a 10^8-step experiment is then 6250 s.
        let r = run(64, 500, 2.0);
        assert_eq!(r.env_steps(), 32_000);
        assert!((r.env_steps_per_second() - 16_000.0).abs() < 1e-9);
        assert!((r.seconds_per_env_step() - 6.25e-5).abs() < 1e-15);
        let estimate = r.estimate(100_000_000);
        assert!(
            (estimate.as_secs_f64() - 6250.0).abs() < 1e-3,
            "got {} s",
            estimate.as_secs_f64()
        );
    }

    #[test]
    fn physics_steps_count_the_substeps_the_caller_declared() {
        let mut r = run(4, 100, 1.0);
        r.substeps_per_env_step = 5;
        assert_eq!(r.env_steps(), 400);
        assert_eq!(r.physics_steps(), 2_000);
    }

    #[test]
    fn a_zero_step_run_is_refused_rather_than_reported_as_an_infinite_rate() {
        let mut batch = pendulum_batch(2);
        assert_eq!(
            measure_batch_stepping("none", &mut batch, &[0.0], 0, 1, Duration::from_millis(20))
                .err(),
            Some(ThroughputError::ZeroTimesteps)
        );
    }

    #[test]
    fn a_held_action_of_the_wrong_width_is_refused_by_name() {
        let mut batch = pendulum_batch(2);
        assert_eq!(
            measure_batch_stepping(
                "wide",
                &mut batch,
                &[0.0, 0.0],
                4,
                1,
                Duration::from_millis(20)
            )
            .err(),
            Some(ThroughputError::ActionWidth {
                expected: 1,
                found: 2
            })
        );
    }

    #[test]
    fn a_measured_pendulum_batch_reports_a_positive_finite_rate() {
        // The measurement itself, at a size small enough to be a test: the
        // assertion is that a real clock produced real work, not that the
        // rate meets anything. There is no designated host to meet a target
        // on (open question C-08).
        let mut batch = pendulum_batch(16);
        let run = measure_batch_stepping(
            "pendulum-batch-16",
            &mut batch,
            &[0.1],
            200,
            1,
            Duration::from_millis(20),
        )
        .expect("a measurable run");
        assert_eq!(run.env_steps(), 3_200);
        assert!(run.elapsed.nanos() > 0);
        assert!(
            run.env_steps_per_second().is_finite() && run.env_steps_per_second() > 0.0,
            "got {} env steps/s",
            run.env_steps_per_second()
        );
    }

    #[test]
    fn a_recorded_run_parses_back_to_the_values_it_reported() {
        // The `docs/benchmarks/` record is machine-written and
        // machine-readable, as every artifact in this workspace is.
        let r = run(8, 125, 0.5);
        let rendered = robot_artifacts::toml::to_string(&r.to_table());
        let parsed = robot_artifacts::toml::parse(&rendered).expect("our own output parses");
        assert_eq!(parsed.require_integer("env_steps").unwrap(), 1_000);
        assert!((parsed.require_float("env_steps_per_s").unwrap() - 2_000.0).abs() < 1e-6);
        assert!((parsed.require_float("us_per_env_step").unwrap() - 500.0).abs() < 1e-6);
        assert_eq!(parsed.require_str("label").unwrap(), "fixture");
    }
}
