//! PPO's capability manifest, per SPECS.md Section 9.3.
//!
//! Section 9.3: "Every algorithm supplies a capability manifest … The manifest
//! MUST declare stable method ID and version, supported
//! interfaces/capabilities, observation and action schema versions, required
//! data, feature gate, determinism limits, and artifact compatibility." The
//! type is `robot_types::capability::CapabilityManifest`; this module is the
//! first implementation that publishes one, and it is the worked example the
//! other declaring crates follow.
//!
//! Everything here is a statement about *this* crate's code at this revision,
//! and it is written to be falsifiable rather than flattering:
//!
//! - PPO's observation and action widths are not PPO's to declare. The agent
//!   trains against any `robot_sim::env::Environment`, so the manifest
//!   declares [`DeclaredWidth::FromEnvironment`] and
//!   [`PpoAgent::capability_manifest`] resolves it to the widths of one
//!   constructed agent's networks.
//! - [`AlgorithmCapability::Export`] and [`AlgorithmCapability::Evaluation`]
//!   are **not** declared. Section 9.3 lists both among an algorithm's
//!   implementations, and this crate has neither: the policy-bundle export
//!   path lives in `robot-artifacts` and `robot-cli`, and evaluation lives in
//!   `robot-eval`. Declaring them because the specification lists them would
//!   be the defect the manifest exists to catch.
//! - Each determinism claim names the test that asserts it, or says it is
//!   merely declared, or says it is not claimed and why. The two scopes this
//!   crate has never measured — across builds and across devices — are not
//!   claimed, not softened.
//!
//! The method is **not** behind a Cargo feature. SPECS.md Section 9.6 item 3
//! keeps "the default feature set … the qualified baseline", and Section 9.2's
//! PPO is that baseline, so the gate is
//! `robot_types::capability::FeatureGate::Baseline` and [`DECLARED_FEATURES`]
//! is empty — a fact `the_declared_feature_list_matches_this_crates_cargo_manifest`
//! checks against this crate's own `Cargo.toml` rather than trusting.

use crate::ppo::PpoAgent;
use robot_types::capability::{
    AlgorithmCapability, CapabilityError, CapabilityManifest, DeclaredWidth, DeterminismClaim,
    DeterminismEvidence, DeterminismLimits, DeterminismScope, ExperienceSource, FeatureGate,
    MethodId, RequiredData, SchemaRef, StoredData, VectorSchema,
    CAPABILITY_MANIFEST_SCHEMA_VERSION,
};
use robot_types::schema::SchemaVersion;
use robot_types::transition::TRANSITION_SCHEMA_VERSION;

/// The stable method ID of this crate's PPO baseline.
pub const PPO_METHOD_ID: &str = "robot-learn/ppo";

/// The implementation version of the PPO baseline.
///
/// Not this crate's package version and not the manifest's schema version: it
/// versions the *method*, so a change in update semantics — the clipped
/// surrogate, the advantage recursion, the normalizer discipline — is a major
/// bump that demotes the claims resting on it under SPECS.md Section 3, while
/// an added, optional capability is a minor one.
pub const PPO_IMPLEMENTATION_VERSION: SchemaVersion = SchemaVersion::new(1, 0);

/// The chunked checkpoint schema version of `crate::checkpoint` (ADR 0007).
///
/// `checkpoint.rs` holds it as a bare integer in its manifest, so it is
/// restated here as `MAJOR.0`; the test
/// `the_checkpoint_artifact_version_is_the_one_checkpoint_rs_writes` keeps the
/// two from drifting.
const CHECKPOINT_SCHEMA_MAJOR: u16 = 2;

/// Every Cargo feature this crate declares.
///
/// One entry, and PPO is not behind it: `retrieval` gates the Section 9.7
/// retrieval-augmented learner of [`crate::retrieval`], which Section 9.6 item
/// 3 keeps out of the default feature set so that the baseline stays the
/// qualified one. PPO's own gate remains
/// `robot_types::capability::FeatureGate::Baseline`.
///
/// `robot_types::capability::CapabilityManifest::validate` takes this list
/// because no crate here can read another's `Cargo.toml` (SPECS.md Section
/// 2.1's dependency closure admits no build script or process launch for it),
/// and the test named in this module's documentation is what keeps the list
/// equal to the file.
pub const DECLARED_FEATURES: &[&str] = &["retrieval"];

/// PPO's capability manifest, with the widths the environment supplies left
/// open.
///
/// # Panics
///
/// Does not panic: every value it builds is a literal checked by this module's
/// tests, and a change that made one invalid would fail
/// `ppos_manifest_validates_against_this_crates_own_feature_list` before it
/// could reach a caller. The `expect` calls are there so the constructors'
/// refusals are not silently discarded.
#[must_use]
pub fn ppo_manifest() -> CapabilityManifest {
    manifest(
        DeclaredWidth::FromEnvironment,
        DeclaredWidth::FromEnvironment,
    )
}

/// Unwraps a constructor's refusal that this module's own literals cannot
/// produce, so that a refusal is never discarded silently.
fn ok<T>(result: Result<T, CapabilityError>) -> T {
    result.expect("robot-learn's own manifest literals are well formed")
}

fn manifest(observation: DeclaredWidth, action: DeclaredWidth) -> CapabilityManifest {
    CapabilityManifest {
        schema_version: CAPABILITY_MANIFEST_SCHEMA_VERSION,
        method: ok(MethodId::parse(PPO_METHOD_ID)),
        version: PPO_IMPLEMENTATION_VERSION,
        capabilities: vec![
            // `PpoAgent::new`.
            AlgorithmCapability::Initialization,
            // `PpoAgent::transition_schema` and the `Normalizer` width.
            AlgorithmCapability::ObservationRequirements,
            // `ActionRepresentation::ActuatorSpace`, bounded by the policy's
            // own squashing in `GaussianPolicy`.
            AlgorithmCapability::ActionContract,
            // `collect_rollout` and `collect_batched_rollout`.
            AlgorithmCapability::ExperienceCollection,
            // `PpoAgent::update`.
            AlgorithmCapability::Update,
            // `crate::checkpoint::{save, load}`.
            AlgorithmCapability::Checkpoint,
            // Export and evaluation are deliberately absent; see the module
            // documentation.
        ],
        observation: ok(VectorSchema::new(
            "observation",
            ok(SchemaRef::new(
                "observation",
                "transition.observation",
                TRANSITION_SCHEMA_VERSION,
            )),
            observation,
        )),
        action: ok(VectorSchema::new(
            "action",
            ok(SchemaRef::new(
                "action",
                "transition.action",
                TRANSITION_SCHEMA_VERSION,
            )),
            action,
        )),
        data: RequiredData {
            experience: ok(ExperienceSource::collected(
                "robot_sim::env::Environment, or a batch of them through \
                 robot_sim::batch::BatchEnv",
            )),
            stored: ok(StoredData::none(
                "PPO is on-policy: every transition it updates on was collected by the \
                 current policy into crate::rollout::RolloutBuffer, and SPECS.md Section 9.3 \
                 adds replay only for algorithms that need it",
            )),
        },
        feature_gate: FeatureGate::Baseline,
        determinism: ppo_determinism_limits(),
        artifacts: vec![
            ok(SchemaRef::new(
                "artifacts",
                "checkpoint",
                SchemaVersion::new(CHECKPOINT_SCHEMA_MAJOR, 0),
            )),
            ok(SchemaRef::new(
                "artifacts",
                "transition",
                TRANSITION_SCHEMA_VERSION,
            )),
        ],
        expected_claim: "PPO with generalized advantage estimation, bounded actions and \
                         observation normalization holds the pendulum upright on multiple \
                         seeds in simulation (SPECS.md Section 14 row A-13). No hardware \
                         claim and no humanoid claim follows from it."
            .to_owned(),
        // PPO retrieves nothing. SPECS.md Section 9.7.1's declaration is
        // `crate::retrieval`'s, behind the `retrieval` feature; `None` here is
        // the statement that this method reads no corpus, and it is what makes
        // the extension removable without touching the baseline manifest.
        retrieval: None,
    }
}

/// What PPO does and does not claim about reproducibility.
///
/// One claim per `DeterminismScope`, as the type requires. Three are asserted
/// by a named test, one is declared from the structure of the code, and two
/// have never been measured and are not claimed.
#[must_use]
pub fn ppo_determinism_limits() -> DeterminismLimits {
    ok(DeterminismLimits::new(vec![
        ok(DeterminismClaim::new(
            DeterminismScope::SameBuildSameDevice,
            true,
            ok(DeterminismEvidence::asserted_by(
                "robot_learn::checkpoint::tests::\
                 resumed_training_matches_an_uninterrupted_run_bit_for_bit",
            )),
            "two runs in one process from the same seeds agree on every weight, Adam moment, \
             normalizer statistic and RNG word; f64 throughout, no atomics and no threads",
        )),
        ok(DeterminismClaim::new(
            DeterminismScope::AcrossResume,
            true,
            ok(DeterminismEvidence::asserted_by(
                "robot_learn::checkpoint::tests::\
                 resumed_training_matches_an_uninterrupted_run_bit_for_bit",
            )),
            "weights, optimizer moments, normalizer statistics and RNG state are restored \
             together, so a resumed run continues the same trajectory; the capacity counters \
             of a resumed run are those of its own process only",
        )),
        ok(DeterminismClaim::new(
            DeterminismScope::AcrossBatchShape,
            true,
            ok(DeterminismEvidence::asserted_by(
                "robot_learn::batch_rollout::tests::\
                 a_batched_rollout_is_bit_identical_to_single_instance_rollouts",
            )),
            "within one collection phase only: instance i's records are bit-identical to a \
             batch of one from the same seed. Across phases they diverge, because a batch of \
             eight has fed the normalizer eight times as many observations — a property of \
             how much data was collected, stated rather than papered over",
        )),
        ok(DeterminismClaim::new(
            DeterminismScope::AcrossThreadCounts,
            true,
            ok(DeterminismEvidence::declared(
                "collection and update run on the calling thread; this crate spawns no thread, \
                 holds no shared mutable state and uses no atomics, so there is no thread count \
                 for a result to depend on",
            )),
            "structural, not measured: there is no parallel runner to compare against, and \
             this claim expires the moment one exists",
        )),
        ok(DeterminismClaim::new(
            DeterminismScope::AcrossBuilds,
            false,
            ok(DeterminismEvidence::not_claimed(
                "no run has been compared across toolchains, optimization levels or target \
                 feature sets; floating-point contraction and libm differences are untested here",
            )),
            "unmeasured: a result reproduced under one build is not evidence about another",
        )),
        ok(DeterminismClaim::new(
            DeterminismScope::AcrossDevices,
            false,
            ok(DeterminismEvidence::not_claimed(
                "every run so far is on one undesignated development host; open question C-08 \
                 has not named a benchmark host, and robot-sim's CPU/GPU agreement gate is a \
                 separate measurement that PPO does not inherit",
            )),
            "unmeasured: SPECS.md Section 9.8.3 item 4's agreement gate is the measurement this \
             would need",
        )),
    ]))
}

impl PpoAgent {
    /// This agent's capability manifest, with the widths it was actually
    /// constructed with.
    ///
    /// [`ppo_manifest`] is the method's static declaration, where the widths
    /// are `DeclaredWidth::FromEnvironment`; this is the same manifest for one
    /// instantiation, which is what a run record should carry. Nothing else
    /// differs — a manifest whose method ID or determinism limits depended on
    /// an instance would not be a manifest.
    #[must_use]
    pub fn capability_manifest(&self) -> CapabilityManifest {
        manifest(
            DeclaredWidth::Fixed(self.policy.mean_net.input_width()),
            DeclaredWidth::Fixed(self.policy.mean_net.output_width()),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gaussian_policy::GaussianPolicy;
    use crate::ppo::PpoConfig;
    use robot_nn::init::initialize;
    use robot_nn::layer::Activation;
    use robot_types::rng::{Rng, SeedStream};

    /// The `[features]` keys of this crate's own `Cargo.toml`, read at compile
    /// time.
    ///
    /// Section 9.6 item 2 requires the gate to name a real Cargo feature, and
    /// a constant restating a file is only as good as the check that they
    /// agree. The parse is deliberately small: lines of the `[features]`
    /// table up to the next table header, each `name = ...` key, comments and
    /// blanks skipped. `include_str!` is `std`, so this adds no dependency.
    fn cargo_features() -> Vec<String> {
        let manifest = include_str!("../Cargo.toml");
        let mut features = Vec::new();
        let mut inside = false;
        for line in manifest.lines() {
            let line = line.trim();
            if line.starts_with('[') {
                inside = line == "[features]";
                continue;
            }
            if !inside || line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some((key, _)) = line.split_once('=') {
                features.push(key.trim().trim_matches('"').to_owned());
            }
        }
        features
    }

    fn agent(obs_width: usize, action_width: usize) -> PpoAgent {
        let mut rng = Rng::new(SeedStream::new(7, 1));
        let stack = [obs_width, 8, action_width];
        let policy_net = initialize(
            &stack,
            vec![Activation::Tanh, Activation::Identity],
            &mut rng,
        )
        .expect("a well-formed layer stack");
        let value_net = initialize(
            &[obs_width, 8, 1],
            vec![Activation::Tanh, Activation::Identity],
            &mut rng,
        )
        .expect("a well-formed layer stack");
        PpoAgent::new(
            GaussianPolicy::new(policy_net, -1.0),
            value_net,
            PpoConfig::default(),
            obs_width,
        )
    }

    #[test]
    fn ppos_manifest_validates_against_this_crates_own_feature_list() {
        let manifest = ppo_manifest();
        assert_eq!(manifest.validate(DECLARED_FEATURES), Ok(()));
        assert_eq!(manifest.method.to_string(), PPO_METHOD_ID);
        assert_eq!(manifest.version, PPO_IMPLEMENTATION_VERSION);
    }

    #[test]
    fn the_declared_feature_list_matches_this_crates_cargo_manifest() {
        let from_file = cargo_features();
        let declared: Vec<String> = DECLARED_FEATURES.iter().map(|f| (*f).to_owned()).collect();
        assert_eq!(
            declared, from_file,
            "DECLARED_FEATURES must be exactly the [features] keys of robot-learn/Cargo.toml"
        );
        // This assertion used to be `from_file.is_empty()`, as a tripwire: "if
        // this crate has grown a feature table, the gate of every method it
        // declares has to be revisited". It fired when `crate::retrieval`
        // added the Section 9.7 `retrieval` feature, and the revisit is what
        // replaced it — the table is enumerated, and PPO's own gate is still
        // asserted to be the baseline rather than inferred from the table
        // being empty.
        assert_eq!(
            from_file,
            ["retrieval"],
            "the only Cargo feature this crate declares is the SPECS.md Section 9.7 retriever; \
             a new one means a new method whose gate and manifest have to be declared"
        );
        assert_eq!(
            ppo_manifest().feature_gate,
            FeatureGate::Baseline,
            "PPO is the qualified baseline of SPECS.md Section 9.2 and stays out of every \
             feature table, whatever else this crate gains"
        );
    }

    #[test]
    fn a_gated_variant_of_ppos_manifest_is_refused_because_the_feature_does_not_exist() {
        // The negative case Section 9.6 item 5 asks every extension to carry:
        // a gate this crate does not declare is refused by name rather than
        // accepted as documentation.
        let mut manifest = ppo_manifest();
        manifest.feature_gate = FeatureGate::feature("ppo").unwrap();
        let error = manifest.validate(DECLARED_FEATURES).unwrap_err();
        assert!(
            matches!(&error, CapabilityError::UnknownFeatureGate { feature, .. }
                if feature.as_str() == "ppo"),
            "expected an unknown-feature-gate refusal, got {error:?}"
        );
        assert!(error.to_string().contains("robot-learn"));
    }

    #[test]
    fn ppo_declares_no_export_and_no_evaluation_because_it_implements_neither() {
        let manifest = ppo_manifest();
        assert!(manifest.declares(AlgorithmCapability::Checkpoint));
        assert!(manifest.declares(AlgorithmCapability::ExperienceCollection));
        assert!(
            !manifest.declares(AlgorithmCapability::Export),
            "the policy-bundle export path is in robot-artifacts and robot-cli, not here"
        );
        assert!(
            !manifest.declares(AlgorithmCapability::Evaluation),
            "evaluation is robot-eval's; a manifest that claimed it would be claiming code \
             this crate does not contain"
        );
    }

    #[test]
    fn ppo_requires_no_stored_dataset_and_says_why() {
        let manifest = ppo_manifest();
        assert!(matches!(manifest.data.stored, StoredData::None { .. }));
        assert!(manifest.data.stored.requirements().is_empty());
        assert!(matches!(
            manifest.data.experience,
            ExperienceSource::Collected { .. }
        ));
    }

    #[test]
    fn only_the_three_measured_determinism_scopes_are_asserted_by_a_test() {
        let limits = ppo_determinism_limits();
        let asserted: Vec<DeterminismScope> = limits.asserted_scopes().collect();
        assert_eq!(
            asserted,
            vec![
                DeterminismScope::SameBuildSameDevice,
                DeterminismScope::AcrossResume,
                DeterminismScope::AcrossBatchShape,
            ]
        );

        let threads = limits.claim(DeterminismScope::AcrossThreadCounts);
        assert!(threads.is_reproducible());
        assert!(!threads.is_asserted());
        assert_eq!(threads.evidence().state(), "declared");

        for scope in [
            DeterminismScope::AcrossBuilds,
            DeterminismScope::AcrossDevices,
        ] {
            let claim = limits.claim(scope);
            assert!(!claim.is_reproducible(), "{scope} must not be claimed");
            assert_eq!(claim.evidence().state(), "not-claimed");
        }
    }

    #[test]
    fn every_asserted_determinism_claim_names_a_test_this_crate_contains() {
        // The evidence-honesty rule with teeth: a claim may cite only a test
        // that exists. The sources are read rather than the names trusted.
        let sources = [
            include_str!("checkpoint.rs"),
            include_str!("batch_rollout.rs"),
            include_str!("gae.rs"),
            include_str!("ppo.rs"),
        ];
        for claim in ppo_determinism_limits().claims() {
            let Some(path) = claim.evidence().test() else {
                continue;
            };
            let name = path
                .rsplit("::")
                .next()
                .expect("a test path has a last segment");
            assert!(
                sources
                    .iter()
                    .any(|source| source.contains(&format!("fn {name}("))),
                "determinism claim for {} cites {path}, which no source in this crate defines",
                claim.scope()
            );
        }
    }

    #[test]
    fn the_checkpoint_artifact_version_is_the_one_checkpoint_rs_writes() {
        let written = include_str!("checkpoint.rs")
            .lines()
            .find_map(|line| {
                line.trim()
                    .strip_prefix("const SCHEMA_VERSION: i64 = ")?
                    .strip_suffix(';')?
                    .parse::<u16>()
                    .ok()
            })
            .expect("checkpoint.rs declares its schema version as an integer constant");
        assert_eq!(written, CHECKPOINT_SCHEMA_MAJOR);

        let checkpoint = ppo_manifest()
            .artifacts
            .into_iter()
            .find(|artifact| artifact.record().as_str() == "checkpoint")
            .expect("the manifest names the checkpoint artifact");
        assert_eq!(checkpoint.version(), SchemaVersion::new(written, 0));
    }

    #[test]
    fn an_agents_manifest_resolves_the_widths_its_networks_were_built_with() {
        let manifest = agent(5, 2).capability_manifest();
        assert_eq!(manifest.validate(DECLARED_FEATURES), Ok(()));
        assert_eq!(manifest.observation.width(), DeclaredWidth::Fixed(5));
        assert_eq!(manifest.action.width(), DeclaredWidth::Fixed(2));
        assert_eq!(
            manifest.observation.schema().version(),
            TRANSITION_SCHEMA_VERSION
        );

        // Everything that is not an instance property is identical to the
        // static declaration.
        let static_manifest = ppo_manifest();
        assert_eq!(manifest.method, static_manifest.method);
        assert_eq!(manifest.determinism, static_manifest.determinism);
        assert_eq!(manifest.capabilities, static_manifest.capabilities);
        assert_eq!(
            static_manifest.observation.width(),
            DeclaredWidth::FromEnvironment
        );
    }

    #[test]
    fn the_declared_action_width_matches_the_transition_schema_the_agent_writes() {
        // The manifest's action contract and the schema the rollout buffer
        // validates against must be the same width, or a conforming rollout
        // would not conform to the manifest.
        let agent = agent(4, 3);
        let schema = agent.transition_schema("g1");
        let manifest = agent.capability_manifest();
        assert_eq!(
            manifest.action.width(),
            DeclaredWidth::Fixed(schema.action_width)
        );
        assert_eq!(
            manifest.observation.width(),
            DeclaredWidth::Fixed(schema.observation_width)
        );
        assert_eq!(manifest.action.schema().version(), schema.schema_version);
    }
}
