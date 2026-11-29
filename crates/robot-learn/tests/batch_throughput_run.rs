//! The environment-steps-per-second run of SPECS.md Section 9.1:
//! "Estimate training duration from measured environment steps per second
//! and required experiment sizes before expanding scale."
//!
//! This is the measurement, not a budget. Section 9.1 also says
//! "performance is not budgeted on the current development machine" and
//! that "no run on the current machine may be reported as meeting a runtime
//! target", and the benchmark host is still open question C-08. So the test
//! asserts that the run is real and self-consistent and prints the figures;
//! no assertion compares a rate to a target, because there is no
//! designated host to compare on. The recorded artifact is
//! `docs/benchmarks/batch-throughput-2026-11-29.toml`, and its header says
//! what it does not discharge.
//!
//! Run it as:
//!
//! ```text
//! HOSTNAME=$(hostname) cargo test -p robot-learn --test batch_throughput_run -- --nocapture
//! ```
//!
//! Two environments are measured because they bracket the cost by three
//! orders of magnitude: the pendulum of `robot-sim` (one integration per
//! environment step) and the vendored G1 standing in `robot-sim`'s world
//! (five 1 ms `implicitfast` steps with the full contact solver per
//! environment step). A training-duration estimate taken from the pendulum
//! would be meaningless for the humanoid, so both are recorded with their
//! substep counts.

use robot_learn::batch_rollout::{shared_tasks, BatchRolloutContext};
use robot_learn::ppo::{PpoAgent, PpoConfig, TaskFn};
use robot_learn::rollout::RolloutBuffer;
use robot_learn::throughput::{
    measure_batch_stepping, measure_batched_collection, CollectionProbe, ThroughputRun,
};
use robot_nn::init::initialize;
use robot_nn::layer::Activation;
use robot_sim::batch::BatchEnv;
use robot_sim::env::{Environment, PendulumEnv};
use robot_sim::pendulum::PendulumParams;
use robot_tasks::env::{g1_stand, outcome_task_fn, DeployableEnv};
use robot_tasks::tasks::StandTask;
use robot_types::ids::EnvId;
use robot_types::rng::{Rng, SeedStream};
use robot_types::time::Duration;
use robot_types::transition::{RewardTerm, RewardTerms, Termination};

/// The default sizes are what every workspace gate runs: small, because one
/// G1 environment step is five 1 ms solver steps with the full contact
/// problem. The recorded artifact in `docs/benchmarks/` was produced at
/// larger sizes through [`size`], and says which; a batch big enough to be
/// a scaling claim is what the designated host of C-08 is waiting for.
const PENDULUM_INSTANCES: usize = 4;
const PENDULUM_TIMESTEPS: usize = 500;
const G1_INSTANCES: usize = 2;
const G1_TIMESTEPS: usize = 20;

/// A run size, overridable for a recorded measurement.
///
/// The gate runs the defaults; `docs/benchmarks/` records a bigger sample
/// and names the variables it set, so the recorded figure has an exact
/// command behind it rather than a number nobody can reproduce.
fn size(variable: &str, default: usize) -> usize {
    match std::env::var(variable) {
        Ok(text) => text
            .parse()
            .unwrap_or_else(|e| panic!("{variable} is not a count: {e}")),
        Err(_) => default,
    }
}

fn pendulum_params() -> PendulumParams {
    PendulumParams {
        length: 1.0,
        mass: 1.0,
        gravity: 9.80665,
        damping: 0.1,
    }
}

fn agent(obs_width: usize, act_width: usize, seed: u64) -> PpoAgent {
    let mut rng = Rng::new(SeedStream::new(seed, 1));
    let policy_net = initialize(
        &[obs_width, 32, act_width],
        vec![Activation::Tanh, Activation::Identity],
        &mut rng,
    )
    .expect("a well-formed layer stack");
    let value_net = initialize(
        &[obs_width, 32, 1],
        vec![Activation::Tanh, Activation::Identity],
        &mut rng,
    )
    .expect("a well-formed layer stack");
    PpoAgent::new(
        robot_learn::gaussian_policy::GaussianPolicy::new(policy_net, -1.5),
        value_net,
        PpoConfig {
            epochs: 1,
            ..PpoConfig::default()
        },
        obs_width,
    )
}

/// A never-terminating, constant-reward task: the rate measured must be the
/// cost of stepping and recording, not of resetting at whatever rate a real
/// task happens to fail.
fn flat_task() -> Box<TaskFn<'static>> {
    Box::new(|_obs, _action, _next, _step, _failure| {
        let mut terms = RewardTerms::new();
        terms
            .push(RewardTerm {
                name: "constant-v1".to_owned(),
                value: 1.0,
                weight: 1.0,
                is_style_term: false,
            })
            .expect("one term");
        (terms, Termination::Continuing)
    })
}

/// Steps the batch before the clock starts, so one-time costs — the first
/// solver pass, the allocations a step makes once, cold caches — are not
/// amortized into a small sample. The first measured G1 run without this
/// reported 16,789 us per environment step against 5,700 us for the same
/// physics measured over a longer window: a warm-up is not a cosmetic
/// choice at this scale, and skipping it would have recorded a figure three
/// times too slow.
fn warm_up<E: Environment>(batch: &mut BatchEnv<E>, timesteps: usize, dt: Duration) {
    let actions = vec![0.0; batch.instance_count() * batch.action_width()];
    for _ in 0..timesteps {
        batch.step(&actions, dt).expect("a well-formed batch");
    }
}

fn host_name() -> String {
    std::env::var("HOSTNAME").unwrap_or_else(|_| "unnamed".to_owned())
}

fn print_run(run: &ThroughputRun) {
    println!("\n[{}]", run.label);
    print!("{}", robot_artifacts::toml::to_string(&run.to_table()));
    // The estimate Section 9.1 asks for, at two experiment sizes stated
    // explicitly rather than implied.
    for env_steps in [1_000_000u64, 100_000_000u64] {
        println!(
            "# {env_steps} env steps -> {:.1} s ({:.2} h)",
            run.estimate(env_steps).as_secs_f64(),
            run.estimate(env_steps).as_secs_f64() / 3600.0
        );
    }
}

/// What a measurement run may assert: that it measured something real, and
/// that the arithmetic in the record is the arithmetic of the run. No
/// assertion compares a rate to a target — SPECS.md Section 9.1 forbids
/// reporting a run on this machine as meeting one, and C-08 has not named a
/// host.
fn check_self_consistent(run: &ThroughputRun, instances: usize) {
    assert!(
        run.elapsed.nanos() > 0,
        "{}: a real clock must produce a non-zero duration",
        run.label
    );
    assert_eq!(run.env_steps(), (instances * run.timesteps) as u64);
    let rate = run.env_steps_per_second();
    assert!(rate.is_finite() && rate > 0.0, "{}: rate {rate}", run.label);
    assert!(
        (run.estimate(run.env_steps()).as_secs_f64() - run.elapsed.as_secs_f64()).abs() < 1e-6,
        "{}: the estimate at the measured size must be the measured time",
        run.label
    );
}

#[test]
fn a_pendulum_batch_throughput_run_measures_env_steps_per_second() {
    // Physics only: a batch stepped under a held action, no policy and no
    // records.
    let instances = size("ROBOT_BENCH_PENDULUM_INSTANCES", PENDULUM_INSTANCES);
    let timesteps = size("ROBOT_BENCH_PENDULUM_TIMESTEPS", PENDULUM_TIMESTEPS);
    let mut pendulum = BatchEnv::new(
        (0..instances)
            .map(|_| PendulumEnv::new(pendulum_params(), 5.0, SeedStream::new(0, 0)))
            .collect(),
        SeedStream::new(2026, 0),
    )
    .expect("a uniform, non-empty batch");
    warm_up(&mut pendulum, 50, Duration::from_millis(20));
    let stepping = measure_batch_stepping(
        "pendulum-stepping",
        &mut pendulum,
        &[0.1],
        timesteps * 4,
        1,
        Duration::from_millis(20),
    )
    .expect("a measurable run");

    // The same physics through a PPO collection phase: policy sampling,
    // normalization and transition records on top.
    let mut agent = agent(2, 1, 7);
    let mut batch = BatchEnv::new(
        (0..instances)
            .map(|_| PendulumEnv::new(pendulum_params(), 5.0, SeedStream::new(0, 0)))
            .collect(),
        SeedStream::new(2026, 0),
    )
    .expect("a uniform, non-empty batch");
    warm_up(&mut batch, 50, Duration::from_millis(20));
    let task = flat_task();
    let tasks = shared_tasks(&*task, instances);
    let mut buffer = RolloutBuffer::new(
        agent.transition_schema("pendulum-fixture/1.0"),
        instances * timesteps,
    );
    let (collection, report) = measure_batched_collection(
        &mut agent,
        &mut batch,
        &tasks,
        &mut buffer,
        CollectionProbe {
            label: "pendulum-collection",
            timesteps,
            substeps_per_env_step: 1,
            ctx: BatchRolloutContext {
                first_env_id: EnvId::new(0),
                robot_profile: "pendulum-fixture/1.0",
                policy_seed: SeedStream::new(2026, 0).derive("policy"),
                control_dt: Duration::from_millis(20),
            },
        },
    )
    .expect("a measurable collection phase");
    assert_eq!(
        report.collected,
        instances * timesteps,
        "the rate must cover a full phase, not one cut short"
    );

    println!(
        "# pendulum batch throughput, host {}, {instances} instances",
        host_name()
    );
    print_run(&stepping);
    print_run(&collection);
    check_self_consistent(&stepping, instances);
    check_self_consistent(&collection, instances);

    // Collecting cannot be cheaper than stepping the same physics: the
    // phase does the same steps plus sampling and records. This is the
    // cross-check that would catch a measurement timing the wrong thing.
    assert!(
        collection.seconds_per_env_step() >= stepping.seconds_per_env_step(),
        "collecting {} us/step is cheaper than stepping {} us/step",
        collection.seconds_per_env_step() * 1e6,
        stepping.seconds_per_env_step() * 1e6
    );
}

#[test]
fn a_g1_stand_batch_throughput_run_measures_env_steps_per_second() {
    // The humanoid cost, which is the one a training-duration estimate for
    // this project actually needs: five 1 ms `implicitfast` steps with the
    // full contact solver per environment step.
    let g1_env = |seed: u64| -> DeployableEnv<StandTask> {
        DeployableEnv::new(
            g1_stand(10_000, SeedStream::new(seed, 0)).expect("the G1 wiring builds"),
        )
        .expect("the stand task's observation is an audited contract")
    };
    let probe = g1_env(1);
    let obs_width = probe.observation_width();
    let act_width = probe.action_width();
    drop(probe);

    let instances = size("ROBOT_BENCH_G1_INSTANCES", G1_INSTANCES);
    let timesteps = size("ROBOT_BENCH_G1_TIMESTEPS", G1_TIMESTEPS);
    let mut stepping_batch = BatchEnv::new(
        (0..instances).map(|i| g1_env(i as u64 + 1)).collect(),
        SeedStream::new(2026, 0).derive("g1"),
    )
    .expect("a uniform, non-empty batch");
    warm_up(&mut stepping_batch, 3, Duration::from_millis(5));
    let stepping = measure_batch_stepping(
        "g1-stand-stepping",
        &mut stepping_batch,
        &vec![0.0; act_width],
        timesteps,
        5,
        Duration::from_millis(5),
    )
    .expect("a measurable run");

    let mut agent = agent(obs_width, act_width, 11);
    let mut batch = BatchEnv::new(
        (0..instances).map(|i| g1_env(i as u64 + 11)).collect(),
        SeedStream::new(2026, 0).derive("g1"),
    )
    .expect("a uniform, non-empty batch");
    // One closure per instance: the humanoid environment reports its reward
    // through a per-environment cell, so a shared closure would read
    // whichever instance wrote last.
    warm_up(&mut batch, 3, Duration::from_millis(5));
    let cells: Vec<_> = (0..instances)
        .map(|i| outcome_task_fn(batch.instance(i).expect("in range").inner().outcome_cell()))
        .collect();
    let tasks: Vec<&TaskFn<'_>> = cells.iter().map(|c| c as &TaskFn<'_>).collect();
    let mut buffer = RolloutBuffer::new(
        agent.transition_schema("unitree-g1-29dof-usd/1.0"),
        instances * timesteps,
    );
    let (collection, report) = measure_batched_collection(
        &mut agent,
        &mut batch,
        &tasks,
        &mut buffer,
        CollectionProbe {
            label: "g1-stand-collection",
            timesteps,
            substeps_per_env_step: 5,
            ctx: BatchRolloutContext {
                first_env_id: EnvId::new(0),
                robot_profile: "unitree-g1-29dof-usd/1.0",
                policy_seed: SeedStream::new(2026, 0).derive("g1-policy"),
                control_dt: Duration::from_millis(5),
            },
        },
    )
    .expect("a measurable collection phase");
    assert_eq!(report.collected, instances * timesteps);

    println!(
        "# g1 stand batch throughput, host {}, {instances} instances",
        host_name()
    );
    print_run(&stepping);
    print_run(&collection);
    check_self_consistent(&stepping, instances);
    check_self_consistent(&collection, instances);
}

/// The recorded artifact must stay the arithmetic of its own run.
///
/// A `docs/benchmarks/` file is prose plus numbers, and prose is where a
/// figure quietly stops matching the run that produced it. This reads the
/// record back through `robot_artifacts::toml` — the same reader every
/// artifact in this workspace uses — and recomputes each rate from the
/// elapsed time and step count beside it.
#[test]
fn the_recorded_throughput_artifact_is_the_arithmetic_of_its_own_run() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/benchmarks/batch-throughput-2026-11-29.toml"
    );
    let text = std::fs::read_to_string(path).expect("the recorded run is committed");
    let table = robot_artifacts::toml::parse(&text).expect("the record parses");
    assert_eq!(
        table.require_str("schema").expect("a schema name"),
        "batch-throughput/1"
    );
    assert!(
        !table
            .require_bool("host_designated")
            .expect("the host's status is recorded"),
        "C-08 has not designated a benchmark host; the record must not claim one"
    );
    assert_eq!(
        table
            .require_str("open_question")
            .expect("the open question"),
        "C-08"
    );

    for (environment, phase) in [
        ("pendulum", "stepping"),
        ("pendulum", "collection"),
        ("g1_stand", "stepping"),
        ("g1_stand", "collection"),
    ] {
        let run = table
            .require_table(environment)
            .expect("an environment table")
            .require_table(phase)
            .expect("a phase table");
        let instances = run.require_integer("instances").expect("instances");
        let timesteps = run.require_integer("timesteps").expect("timesteps");
        let env_steps = run.require_integer("env_steps").expect("env_steps");
        let substeps = run
            .require_integer("substeps_per_env_step")
            .expect("substeps");
        let elapsed = run.require_float("elapsed_s").expect("elapsed_s");
        let rate = run.require_float("env_steps_per_s").expect("rate");
        let us = run.require_float("us_per_env_step").expect("cost");
        assert_eq!(
            env_steps,
            instances * timesteps,
            "{environment}.{phase}: env steps are instances x timesteps"
        );
        assert_eq!(
            run.require_integer("physics_steps").expect("physics_steps"),
            env_steps * substeps,
            "{environment}.{phase}: physics steps count the substeps"
        );
        let recomputed = env_steps as f64 / elapsed;
        assert!(
            (recomputed - rate).abs() / rate < 1e-4,
            "{environment}.{phase}: recorded {rate} env steps/s, its own numbers give {recomputed}"
        );
        assert!(
            (us - 1e6 / rate).abs() / us < 1e-4,
            "{environment}.{phase}: us per step does not match the rate"
        );
    }

    // The Section 9.1 estimate is a division of the recorded rate, not an
    // independent number someone could edit out of step with it.
    let estimate = table.require_table("estimate").expect("the estimate table");
    let basis = table
        .require_table("g1_stand")
        .expect("g1_stand")
        .require_table("collection")
        .expect("collection");
    assert_eq!(
        estimate.require_str("basis").expect("a named basis"),
        "g1_stand.collection"
    );
    let rate = basis.require_float("env_steps_per_s").expect("the rate");
    assert!(
        (estimate.require_float("env_steps_per_s").unwrap() - rate).abs() < 1e-6,
        "the estimate's rate must be the recorded rate"
    );
    let hours = estimate
        .require_float("hours_for_1e8_env_steps")
        .expect("the stated estimate");
    let recomputed = 1e8 / rate / 3600.0;
    assert!(
        (hours - recomputed).abs() / hours < 1e-3,
        "recorded {hours} h for 1e8 env steps, the rate gives {recomputed} h"
    );
}
