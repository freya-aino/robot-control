//! Fixtures shared by this crate's store and sampler tests.

use robot_types::ids::EnvId;
use robot_types::rng::SeedStream;
use robot_types::tier::Generation;
use robot_types::transition::{
    ActionRepresentation, RewardTerms, Termination, Transition, TransitionOrigin, TransitionSchema,
    TRANSITION_SCHEMA_VERSION,
};

/// The two-observation, one-action schema the pendulum fixtures use.
pub fn schema() -> TransitionSchema {
    TransitionSchema {
        schema_version: TRANSITION_SCHEMA_VERSION,
        observation_width: 2,
        action_width: 1,
        action_representation: ActionRepresentation::ActuatorSpace,
        robot_profile: "pendulum-fixture/1.0".to_owned(),
    }
}

/// A transition at `timestep`, distinguishable by that field alone so a test
/// can assert *which* transition a reference resolved to.
pub fn transition_at(timestep: u32) -> Transition {
    Transition {
        schema_version: TRANSITION_SCHEMA_VERSION,
        episode_id: "ep-0".to_owned(),
        timestep,
        env_id: EnvId::new(0),
        // The single-agent, single-entity case of SPECS.md §9.8: these
        // fixtures exercise storage and sampling, not multi-entity identity.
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
            generation: Generation(u64::from(timestep)),
        },
        seeds: SeedStream::new(1, 0),
        behavior_log_prob: Some(-0.5),
    }
}
