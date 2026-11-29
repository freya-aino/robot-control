//! The humanoid training path, end to end: the vendored G1 in `robot-sim`'s
//! world, driven by its declared drives through `robot-tasks`'
//! `HumanoidEnv`, rewarded by the stand task's registry, collected and
//! optimized by this crate's PPO.
//!
//! This is **plumbing qualification, not a training result**: a few PPO
//! iterations at smoke scale verify that every seam carries what it claims —
//! observations flow, rewards are the registry's, falls terminate episodes,
//! the normalizer and both networks update. Nothing here claims the policy
//! learns to stand; that is a compute-scale run this workspace has not
//! performed, and `robot-learn`'s README says so.
//!
//! One of those seams is the audit SPECS.md Section 9.2 requires: "an
//! asymmetric critic may use simulator-only state; exported actors must pass
//! an observation audit proving no privileged inputs remain." The path
//! therefore trains through `robot_tasks::env::DeployableEnv`, the task's
//! observation projected onto the entries a robot can measure, and
//! `the_actor_of_the_humanoid_training_path_reads_no_privileged_entry` runs
//! `ObservationSpec::actor_audit` against the width the actor network was
//! actually built with. Before that wiring existed, the same test failed,
//! naming `base_linear_velocity` and `base_height`.

use robot_learn::ppo::{PpoAgent, PpoConfig, RolloutContext};
use robot_learn::rollout::RolloutBuffer;
use robot_nn::init::initialize;
use robot_nn::layer::Activation;
use robot_sim::env::Environment;
use robot_tasks::env::{g1_stand, outcome_task_fn, DeployableEnv};
use robot_tasks::humanoid::HumanoidTask;
use robot_tasks::tasks::StandTask;
use robot_types::ids::EnvId;
use robot_types::rng::{Rng, SeedStream};

/// The reference humanoid path: the G1 stand environment as a deployable
/// actor sees it. `DeployableEnv::new` runs the Section 9.2 audit on the
/// projection it will hand the policy, so a privileged entry reaching the
/// actor is a construction error here, not a surprise at export.
fn actor_path(max_steps: usize, seed: u64) -> DeployableEnv<StandTask> {
    let inner = g1_stand(max_steps, SeedStream::new(seed, 0)).expect("the reference wiring builds");
    DeployableEnv::new(inner).expect("the stand task's observation is an audited contract")
}

/// The agent the path trains, sized at the environment's widths.
fn actor_agent(env: &DeployableEnv<StandTask>, seed: u64) -> PpoAgent {
    let obs_width = env.observation_width();
    let act_width = env.action_width();
    let mut rng = Rng::new(SeedStream::new(seed, 1));
    let policy_net = initialize(
        &[obs_width, 32, act_width],
        vec![Activation::Tanh, Activation::Identity],
        &mut rng,
    )
    .unwrap();
    let value_net = initialize(
        &[obs_width, 32, 1],
        vec![Activation::Tanh, Activation::Identity],
        &mut rng,
    )
    .unwrap();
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

#[test]
fn ppo_collects_and_updates_on_the_g1_stand_environment() {
    let mut env = actor_path(1_000, 21);
    let obs_width = env.observation_width();
    let act_width = env.action_width();
    assert_eq!(act_width, 29, "the G1 declares 29 drives");
    assert_eq!(
        obs_width,
        env.inner().actor_observation_width(),
        "the policy is sized at the actor's width, not the critic's"
    );

    let mut agent = actor_agent(&env, 21);
    let task_fn = outcome_task_fn(env.outcome_cell());
    let schema = agent.transition_schema("unitree-g1-29dof-usd/1.0");
    const STEPS: usize = 32;
    let mut buffer = RolloutBuffer::new(schema, STEPS);
    let flat_bits = |agent: &PpoAgent| -> Vec<u64> {
        agent
            .policy
            .mean_net
            .layers()
            .iter()
            .flat_map(|l| l.weight().iter().chain(l.bias()).map(|p| p.to_bits()))
            .collect()
    };
    let before = flat_bits(&agent);
    let mut rollout_rng = Rng::new(SeedStream::new(21, 2));
    for _ in 0..2 {
        buffer.clear();
        agent.collect_rollout(
            &mut env,
            &task_fn,
            &mut buffer,
            STEPS,
            RolloutContext {
                env_id: EnvId::new(0),
                robot_profile: "unitree-g1-29dof-usd/1.0",
                episode_seed_base: 5,
            },
            &mut rollout_rng,
        );
        assert_eq!(
            buffer.len(),
            STEPS,
            "every control step yields a transition"
        );
        for t in buffer.as_slice() {
            assert!(t.reward.total().is_finite(), "a non-finite reward escaped");
            assert_eq!(t.observation.len(), obs_width);
            assert_eq!(t.action.len(), act_width);
        }
        agent.update(&buffer);
    }
    let after = flat_bits(&agent);
    assert_ne!(before, after, "the update must actually move the policy");
}

/// SPECS.md Section 9.2: "An asymmetric critic may use simulator-only
/// state; exported actors must pass an observation audit proving no
/// privileged inputs remain." `ObservationSpec::actor_audit` is that audit,
/// and this is what runs it on the observation *this path* hands its actor.
///
/// The audited name set is derived from the actor network's own input width:
/// the entries the environment projects must cover exactly the scalars the
/// network consumes, so the audit cannot pass by auditing a list the policy
/// does not read. The last two assertions are the other half — the
/// privileged entries still exist and are still privileged, because making
/// this test pass by relabelling `base_linear_velocity` as deployable would
/// leave the robot unable to measure its own input.
#[test]
fn the_actor_of_the_humanoid_training_path_reads_no_privileged_entry() {
    let env = actor_path(1_000, 21);
    let agent = actor_agent(&env, 21);
    let spec = env.inner().task().observation_spec();

    let names = env.actor_entry_names();
    let covered: usize = spec
        .entries
        .iter()
        .filter(|e| names.contains(&e.name))
        .map(|e| e.width)
        .sum();
    assert_eq!(
        covered,
        agent.policy.mean_net.input_width(),
        "the audited entries must be exactly what the actor network reads"
    );

    let privileged = spec.actor_audit(&names);
    assert!(
        privileged.is_empty(),
        "the actor of the humanoid training path reads privileged entries {privileged:?} \
         out of {names:?}"
    );

    // The critic's view is still the full one, and it is still privileged.
    assert_eq!(env.inner().observation_width(), spec.width());
    let every_entry: Vec<&str> = spec.entries.iter().map(|e| e.name).collect();
    assert_eq!(
        spec.actor_audit(&every_entry),
        ["base_linear_velocity", "base_height"],
        "the entries an IMU cannot measure must stay privileged"
    );
    assert_eq!(
        spec.width() - covered,
        4,
        "three velocity components and a height are what the projection drops"
    );
}
