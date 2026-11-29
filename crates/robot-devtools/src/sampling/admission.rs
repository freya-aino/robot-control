//! How a proposal enters the project: through the algorithm interface, with a
//! manifest, an ablation and a separate feature flag (SPECS.md Section 9.5
//! item 2).
//!
//! "A proposal is admitted only through the algorithm interface of Section
//! 9.3: a manifest, an ablation and a separate feature flag, with the expected
//! claim stated before the run. An imported idea whose only support is that a
//! model suggested it has evidence state `unverified` and licenses nothing,
//! per Section 3."
//!
//! [`admit`] is the only way to build an [`AdmittedProposal`], and it asks for
//! all four things:
//!
//! | Section 9.5 item 2 asks for | Here |
//! | --- | --- |
//! | the algorithm interface of Section 9.3 | a `robot_types::capability::CapabilityManifest` for the method that will carry the proposal, validated against its declaring crate's own Cargo features |
//! | a manifest | the same type, and [`AdmissionRefusal::Manifest`] when it does not validate |
//! | an ablation | [`AblationPlan`]: the baseline configuration, the configuration with the proposal, the metric and the budget, all four named |
//! | a separate feature flag | [`crate::sampling::ASSISTED_SAMPLING_FEATURE`] on this crate, and [`AdmissionRefusal::UngatedMethod`] when the consuming method is not itself behind one |
//! | the expected claim stated before the run | `CapabilityManifest::expected_claim`, which `validate` refuses blank |
//!
//! # The ablation is two things, and only one of them lives here
//!
//! Section 9.6 item 3 requires that "disabling an extension MUST leave the
//! baseline buildable", and item 6 wants a feature-removal test rather than an
//! assertion. That half is structural and is checked, not declared: this crate
//! is one no other crate may depend on (the `exclusion-gate` binary fails the
//! build on any `[dependencies]` edge to it), and
//! [`crate::sampling::ASSISTED_SAMPLING_FEATURE`] is absent from `default`, so
//! the default workspace build *is* the run with the proposal path removed.
//! `the_default_build_refuses_to_admit_a_well_formed_proposal` is that fact as
//! a test.
//!
//! The other half — the measured comparison between the baseline and the
//! configuration carrying the proposal — is a measurement, and nothing in this
//! module performs one or records a result. [`AblationPlan`] has no field an
//! outcome could be written into and no method returning one. Under
//! `docs/multi-agent-integration.md` class C, the agent that proposes a
//! training distribution (C5) is not the agent that measures it (C7); a
//! producer that also scored its own proposals would be the Section 9.5 item 3
//! failure the decomposition exists to prevent.

use core::fmt;
use std::fmt::Write as _;

use robot_types::capability::{CapabilityError, CapabilityManifest, MethodId};
use robot_types::evidence::EvidenceState;

use super::origin::ProposalOrigin;
use super::proposal::Proposal;
use super::{compiled_in, ASSISTED_SAMPLING_FEATURE};

/// The comparison that must be run before a proposal is believed.
///
/// Declared before the run, per Section 9.5 item 2's "with the expected claim
/// stated before the run", and deliberately inert: it names the two
/// configurations, the metric and the budget, and it carries **no result**.
/// Writing one here would make the proposer the examiner.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct AblationPlan {
    baseline: String,
    with_proposal: String,
    metric: String,
    budget: String,
}

impl AblationPlan {
    /// An ablation plan.
    ///
    /// # Errors
    ///
    /// * [`AdmissionRefusal::AblationIncomplete`] naming the blank field. An
    ///   ablation missing its metric is not an ablation; it is a hope.
    /// * [`AdmissionRefusal::AblationIsNotAComparison`] when the two
    ///   configurations are the same text, which would compare a run with
    ///   itself and always agree.
    pub fn new(
        baseline: impl Into<String>,
        with_proposal: impl Into<String>,
        metric: impl Into<String>,
        budget: impl Into<String>,
    ) -> Result<Self, AdmissionRefusal> {
        let baseline = baseline.into();
        let with_proposal = with_proposal.into();
        let metric = metric.into();
        let budget = budget.into();
        for (field, value) in [
            ("baseline", &baseline),
            ("with_proposal", &with_proposal),
            ("metric", &metric),
            ("budget", &budget),
        ] {
            if value.trim().is_empty() {
                return Err(AdmissionRefusal::AblationIncomplete { field });
            }
        }
        if baseline.trim() == with_proposal.trim() {
            return Err(AdmissionRefusal::AblationIsNotAComparison {
                configuration: baseline,
            });
        }
        Ok(Self {
            baseline,
            with_proposal,
            metric,
            budget,
        })
    }

    /// The baseline configuration: the run with the proposal path removed.
    #[must_use]
    pub fn baseline(&self) -> &str {
        &self.baseline
    }

    /// The configuration carrying the proposal.
    #[must_use]
    pub fn with_proposal(&self) -> &str {
        &self.with_proposal
    }

    /// The metric the two are compared on.
    #[must_use]
    pub fn metric(&self) -> &str {
        &self.metric
    }

    /// The equal budget both are run at (Section 9.3's "compare fixed
    /// budgets").
    #[must_use]
    pub fn budget(&self) -> &str {
        &self.budget
    }
}

/// A proposal that has passed admission, with everything Section 9.5 requires
/// recorded alongside it.
///
/// Built only by [`admit`]. It states no result and no preference: its
/// [`AdmittedProposal::evidence_state`] is `unverified` and there is no method
/// that changes it, because "an imported idea whose only support is that a
/// model suggested it has evidence state `unverified` and licenses nothing".
/// Promotion is `robot_types::evidence::Claim::promote` with an admitting
/// artifact, in a different unit, from a measurement this crate does not make.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct AdmittedProposal {
    proposal: Proposal,
    origin: ProposalOrigin,
    manifest: CapabilityManifest,
    ablation: AblationPlan,
}

impl AdmittedProposal {
    /// The candidate.
    #[must_use]
    pub const fn proposal(&self) -> &Proposal {
        &self.proposal
    }

    /// Where it came from (Section 9.5 item 4).
    #[must_use]
    pub const fn origin(&self) -> &ProposalOrigin {
        &self.origin
    }

    /// The manifest of the method that carries it.
    #[must_use]
    pub const fn manifest(&self) -> &CapabilityManifest {
        &self.manifest
    }

    /// The comparison that must be run.
    #[must_use]
    pub const fn ablation(&self) -> &AblationPlan {
        &self.ablation
    }

    /// The evidence state an admitted proposal has: `unverified`, always.
    ///
    /// Not a field, not an argument and not settable. Section 9.5 item 2 and
    /// Section 3 give an idea supported only by its origin exactly this state,
    /// and the accepted proposal "once reproduced in our code and measured,
    /// stands on that measurement rather than on its origin" — which is a
    /// promotion recorded in the evidence ledger, not a value this type could
    /// hold.
    #[must_use]
    pub const fn evidence_state(&self) -> EvidenceState {
        EvidenceState::Unverified
    }

    /// The run-record annotations for this admission (Section 9.5 item 4).
    ///
    /// The origin's keys, plus the method, its feature gate, the ablation and
    /// the evidence state. Every key is bare, so the record survives a round
    /// trip through a `robot_artifacts::ArtifactManifest`.
    #[must_use]
    pub fn annotations(&self) -> Vec<(String, String)> {
        let mut entries = self.origin.annotations();
        entries.push((
            "assisted-sampling-kind".to_owned(),
            self.proposal.kind().name().to_owned(),
        ));
        entries.push((
            "assisted-sampling-subject".to_owned(),
            self.proposal.subject().to_string(),
        ));
        entries.push((
            "assisted-sampling-method".to_owned(),
            self.manifest.method.to_string(),
        ));
        entries.push((
            "assisted-sampling-feature-gate".to_owned(),
            self.manifest.feature_gate.to_string(),
        ));
        entries.push((
            "assisted-sampling-ablation-baseline".to_owned(),
            self.ablation.baseline.clone(),
        ));
        entries.push((
            "assisted-sampling-ablation-variant".to_owned(),
            self.ablation.with_proposal.clone(),
        ));
        entries.push((
            "assisted-sampling-ablation-metric".to_owned(),
            self.ablation.metric.clone(),
        ));
        entries.push((
            "assisted-sampling-ablation-budget".to_owned(),
            self.ablation.budget.clone(),
        ));
        entries.push((
            "assisted-sampling-evidence-state".to_owned(),
            self.evidence_state().id().to_owned(),
        ));
        entries
    }

    /// The admission as text, deterministic for equal records.
    #[must_use]
    pub fn render(&self) -> String {
        let mut text = format!(
            "admitted proposal: {} for {}\n",
            self.proposal.kind(),
            self.proposal.subject()
        );
        let _ = writeln!(text, "note: {}", self.proposal.note());
        for (key, value) in self.proposal.parameters() {
            let _ = writeln!(text, "parameter {} = {}", key.as_str(), value);
        }
        for (key, value) in self.annotations() {
            let _ = writeln!(text, "{key} = {value}");
        }
        let _ = writeln!(
            text,
            "licenses: {} (SPECS.md Section 3)",
            self.evidence_state().licenses()
        );
        text
    }
}

/// Everything admission checks apart from whether this build carries the
/// capability at all.
///
/// Separate from [`admit`] so that the rules are exercised by the default
/// build, where [`compiled_in`] is false: the ablation of Section 9.5 item 2
/// removes the *availability* of the proposal path, and it should not also
/// remove the tests that say what the path would refuse.
///
/// # Errors
///
/// As [`admit`], minus [`AdmissionRefusal::FeatureNotCompiledIn`].
fn admissibility(
    manifest: &CapabilityManifest,
    declared_features: &[&str],
) -> Result<(), AdmissionRefusal> {
    manifest
        .validate(declared_features)
        .map_err(|error| AdmissionRefusal::Manifest {
            method: manifest.method.clone(),
            error: Box::new(error),
        })?;
    let Some(gate) = manifest.feature_gate.name() else {
        return Err(AdmissionRefusal::UngatedMethod {
            method: manifest.method.clone(),
        });
    };
    if gate.as_str() == ASSISTED_SAMPLING_FEATURE {
        return Err(AdmissionRefusal::ConflatedFeatureGate {
            method: manifest.method.clone(),
            feature: ASSISTED_SAMPLING_FEATURE,
        });
    }
    Ok(())
}

/// Admits one proposal through the algorithm interface.
///
/// The only producer of [`AdmittedProposal`]. `declared_features` is the
/// *consuming* crate's Cargo feature list, supplied by the caller for the same
/// reason `CapabilityManifest::validate` takes it: no crate here can read
/// another's `Cargo.toml`, and the declaring crate's own test is what keeps
/// its list honest.
///
/// # Errors
///
/// * [`AdmissionRefusal::FeatureNotCompiledIn`] — this build does not carry
///   assisted sampling. Checked first: a default build admits nothing,
///   whatever else is well formed.
/// * [`AdmissionRefusal::Manifest`] — the method's manifest does not validate,
///   carrying the named `robot_types::capability::CapabilityError`.
/// * [`AdmissionRefusal::UngatedMethod`] — the method declares
///   `FeatureGate::Baseline`. Section 9.6 item 3: an optional methodology has
///   its own feature flag, and the default feature set stays the qualified
///   baseline, so a proposal cannot enter as part of it.
/// * [`AdmissionRefusal::ConflatedFeatureGate`] — the method's gate is this
///   crate's U2 feature. Section 2.3.1 forbids conflating the three uses "in a
///   decision record, a feature flag or a dependency line"; the consuming
///   method's own gate is a different decision from enabling U2.
pub fn admit(
    proposal: Proposal,
    origin: ProposalOrigin,
    manifest: CapabilityManifest,
    declared_features: &[&str],
    ablation: AblationPlan,
) -> Result<AdmittedProposal, AdmissionRefusal> {
    if !compiled_in() {
        return Err(AdmissionRefusal::FeatureNotCompiledIn {
            feature: ASSISTED_SAMPLING_FEATURE,
        });
    }
    admissibility(&manifest, declared_features)?;
    Ok(AdmittedProposal {
        proposal,
        origin,
        manifest,
        ablation,
    })
}

/// Why a proposal was not admitted.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum AdmissionRefusal {
    /// This build does not carry assisted sampling.
    FeatureNotCompiledIn {
        /// The Cargo feature that would carry it.
        feature: &'static str,
    },
    /// The consuming method's capability manifest does not validate.
    ///
    /// The inner error is boxed because `CapabilityError` carries the
    /// declaring crate's whole feature list in one variant, and a refusal
    /// should not make every `Result` in this module that wide.
    Manifest {
        /// The method it belongs to.
        method: MethodId,
        /// Why the manifest was refused.
        error: Box<CapabilityError>,
    },
    /// The consuming method is part of the default feature set.
    UngatedMethod {
        /// The method.
        method: MethodId,
    },
    /// The consuming method's feature gate is this crate's U2 feature.
    ConflatedFeatureGate {
        /// The method.
        method: MethodId,
        /// The feature both would share.
        feature: &'static str,
    },
    /// An ablation plan left a required field blank.
    AblationIncomplete {
        /// The field.
        field: &'static str,
    },
    /// An ablation plan compared a configuration with itself.
    AblationIsNotAComparison {
        /// The configuration named twice.
        configuration: String,
    },
}

impl fmt::Display for AdmissionRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FeatureNotCompiledIn { feature } => write!(
                f,
                "assisted sampling is not in this build; it needs the {feature:?} feature of \
                 robot-devtools, which SPECS.md Section 2.3 item 1 keeps out of `default`"
            ),
            Self::Manifest { method, error } => {
                write!(f, "the manifest of {method} is not usable: {error}")
            }
            Self::UngatedMethod { method } => write!(
                f,
                "{method} declares the baseline feature gate; SPECS.md Section 9.6 item 3 \
                 gives each optional methodology its own feature flag and keeps the default \
                 feature set the qualified baseline, so a proposal cannot enter through it"
            ),
            Self::ConflatedFeatureGate { method, feature } => write!(
                f,
                "{method} is gated on {feature:?}, this crate's U2 feature; SPECS.md Section \
                 2.3.1 forbids conflating the admissible uses in one feature flag, and the \
                 consuming method's gate is a separate decision"
            ),
            Self::AblationIncomplete { field } => write!(
                f,
                "the ablation plan leaves {field:?} blank; SPECS.md Section 9.5 item 2 admits \
                 a proposal only with an ablation"
            ),
            Self::AblationIsNotAComparison { configuration } => write!(
                f,
                "the ablation plan names {configuration:?} as both the baseline and the \
                 configuration carrying the proposal, which compares a run with itself"
            ),
        }
    }
}

impl core::error::Error for AdmissionRefusal {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::origin::{ModelIdentity, RecordedDate, RequestParameters, ToolIdentity};
    use crate::sampling::proposal::ProposalKind;
    use robot_types::capability::{
        AlgorithmCapability, DeclaredWidth, DeterminismClaim, DeterminismEvidence,
        DeterminismLimits, DeterminismScope, ExperienceSource, FeatureGate, RequiredData,
        SchemaRef, StoredData, VectorSchema, CAPABILITY_MANIFEST_SCHEMA_VERSION,
    };
    use robot_types::schema::SchemaVersion;

    const CONSUMER_FEATURES: &[&str] = &["proposed-curriculum", "assisted-sampling"];

    fn proposal() -> Proposal {
        Proposal::new(
            ProposalKind::Curriculum,
            "stand-then-push",
            vec![(
                "stages".to_owned(),
                "stand,push-small,push-large".to_owned(),
            )],
            "a candidate staging order; measured by nothing in this crate",
        )
        .expect("a well-formed proposal")
    }

    fn origin() -> ProposalOrigin {
        ProposalOrigin::new(
            ToolIdentity::new("proposal-fixture", "0.1.0").expect("a tool identity"),
            ModelIdentity::not_a_model("no model is called anywhere in this workspace")
                .expect("a stated absence"),
            RequestParameters::not_applicable("the fixture was written by hand")
                .expect("a stated absence"),
            RecordedDate::parse("2026-11-29").expect("a date"),
        )
        .expect("a well-formed origin")
    }

    fn ablation() -> AblationPlan {
        AblationPlan::new(
            "ppo-baseline-no-curriculum",
            "ppo-with-proposed-curriculum",
            "stand duration at equal environment steps",
            "2e6 environment steps, five seeds",
        )
        .expect("a well-formed ablation plan")
    }

    /// A manifest for a hypothetical consuming method. It claims no
    /// determinism scope, which is the honest state for code that does not
    /// exist.
    fn manifest(gate: FeatureGate) -> CapabilityManifest {
        let claims = DeterminismScope::ALL
            .into_iter()
            .map(|scope| {
                DeterminismClaim::new(
                    scope,
                    false,
                    DeterminismEvidence::not_claimed("the method is not implemented")
                        .expect("a stated absence"),
                    "nothing is claimed until the method exists",
                )
                .expect("a well-formed claim")
            })
            .collect();
        CapabilityManifest {
            schema_version: CAPABILITY_MANIFEST_SCHEMA_VERSION,
            method: MethodId::parse("robot-learn/proposed-curriculum").expect("a method id"),
            version: SchemaVersion::new(1, 0),
            capabilities: vec![
                AlgorithmCapability::Initialization,
                AlgorithmCapability::ObservationRequirements,
                AlgorithmCapability::ActionContract,
                AlgorithmCapability::Update,
            ],
            observation: VectorSchema::new(
                "observation",
                SchemaRef::new(
                    "observation",
                    "transition.observation",
                    SchemaVersion::new(1, 0),
                )
                .expect("a schema reference"),
                DeclaredWidth::FromEnvironment,
            )
            .expect("a well-formed contract"),
            action: VectorSchema::new(
                "action",
                SchemaRef::new("action", "transition.action", SchemaVersion::new(1, 0))
                    .expect("a schema reference"),
                DeclaredWidth::FromEnvironment,
            )
            .expect("a well-formed contract"),
            data: RequiredData {
                experience: ExperienceSource::collected("robot_sim::env::Environment")
                    .expect("an interface"),
                stored: StoredData::none("the method is on-policy").expect("a stated absence"),
            },
            feature_gate: gate,
            determinism: DeterminismLimits::new(claims).expect("a complete set of scopes"),
            artifacts: vec![
                SchemaRef::new("artifact", "checkpoint", SchemaVersion::new(2, 0))
                    .expect("a schema reference"),
            ],
            expected_claim: "a staged curriculum reaches the stand-duration threshold in fewer \
                             environment steps than the unstaged baseline"
                .to_owned(),
            // A proposal source retrieves nothing. The field arrived with the
            // Section 9.7.1 declaration on the same day this fixture was
            // written, in a separate unit; `None` is the honest value for a
            // curriculum method, not a placeholder.
            retrieval: None,
        }
    }

    #[test]
    fn a_proposal_whose_method_is_part_of_the_baseline_is_refused_by_name() {
        let err = admissibility(&manifest(FeatureGate::Baseline), CONSUMER_FEATURES)
            .expect_err("a baseline gate is refused");
        assert!(matches!(err, AdmissionRefusal::UngatedMethod { .. }));
        assert!(err.to_string().contains("Section 9.6 item 3"));
    }

    #[test]
    fn a_method_gated_on_this_crates_own_u2_feature_is_refused_as_a_conflation() {
        let gate = FeatureGate::feature(ASSISTED_SAMPLING_FEATURE).expect("a feature name");
        let err = admissibility(&manifest(gate), CONSUMER_FEATURES)
            .expect_err("sharing U2's gate is refused");
        assert!(matches!(err, AdmissionRefusal::ConflatedFeatureGate { .. }));
        assert!(err.to_string().contains("2.3.1"));
    }

    #[test]
    fn a_manifest_the_consuming_crate_does_not_declare_a_feature_for_is_refused() {
        let gate = FeatureGate::feature("proposed-curriculum").expect("a feature name");
        let err = admissibility(&manifest(gate), &["something-else"])
            .expect_err("an unknown feature gate is refused");
        match err {
            AdmissionRefusal::Manifest { method, error } => {
                assert_eq!(method.to_string(), "robot-learn/proposed-curriculum");
                assert!(matches!(*error, CapabilityError::UnknownFeatureGate { .. }));
            }
            other => panic!("refused as {other:?}"),
        }
    }

    #[test]
    fn a_well_gated_method_passes_everything_except_the_feature_check() {
        let gate = FeatureGate::feature("proposed-curriculum").expect("a feature name");
        assert_eq!(admissibility(&manifest(gate), CONSUMER_FEATURES), Ok(()));
    }

    #[test]
    fn an_incomplete_ablation_plan_names_the_field_it_is_missing() {
        assert_eq!(
            AblationPlan::new("", "variant", "metric", "budget"),
            Err(AdmissionRefusal::AblationIncomplete { field: "baseline" })
        );
        assert_eq!(
            AblationPlan::new("baseline", "variant", " ", "budget"),
            Err(AdmissionRefusal::AblationIncomplete { field: "metric" })
        );
        assert_eq!(
            AblationPlan::new("same-run", "same-run", "metric", "budget"),
            Err(AdmissionRefusal::AblationIsNotAComparison {
                configuration: "same-run".to_owned(),
            })
        );
    }

    #[test]
    fn an_ablation_plan_has_no_place_to_record_a_result() {
        // Structural, not a promise: the type's whole public surface is four
        // strings describing what must be run. A result would need a new
        // field, which is a reviewable change.
        let plan = ablation();
        let fields = [
            plan.baseline(),
            plan.with_proposal(),
            plan.metric(),
            plan.budget(),
        ];
        assert_eq!(fields.len(), 4);
        let source = include_str!("admission.rs");
        let declaration = source
            .split_once("pub struct AblationPlan {")
            .expect("the struct declaration")
            .1
            .split_once('}')
            .expect("the end of the declaration")
            .0;
        for forbidden in ["f32", "f64", "result", "outcome", "score", "winner"] {
            assert!(
                !declaration.contains(forbidden),
                "AblationPlan has a {forbidden} field; the proposer would then hold the verdict"
            );
        }
    }

    #[cfg(not(feature = "assisted-sampling"))]
    #[test]
    fn the_default_build_refuses_to_admit_a_well_formed_proposal() {
        let gate = FeatureGate::feature("proposed-curriculum").expect("a feature name");
        // Everything else is in order, which is the point: the ablation of
        // Section 9.5 item 2 is the default build, and it removes the path
        // rather than the correctness of the path.
        assert_eq!(
            admissibility(&manifest(gate.clone()), CONSUMER_FEATURES),
            Ok(())
        );
        assert_eq!(
            admit(
                proposal(),
                origin(),
                manifest(gate),
                CONSUMER_FEATURES,
                ablation()
            ),
            Err(AdmissionRefusal::FeatureNotCompiledIn {
                feature: ASSISTED_SAMPLING_FEATURE,
            })
        );
    }

    #[cfg(feature = "assisted-sampling")]
    #[test]
    fn an_admitted_proposal_is_unverified_and_records_its_origin() {
        use robot_artifacts::manifest::is_bare_annotation_key;

        let gate = FeatureGate::feature("proposed-curriculum").expect("a feature name");
        let admitted = admit(
            proposal(),
            origin(),
            manifest(gate),
            CONSUMER_FEATURES,
            ablation(),
        )
        .expect("a well-formed admission");
        assert_eq!(admitted.evidence_state(), EvidenceState::Unverified);
        let annotations = admitted.annotations();
        assert!(annotations
            .iter()
            .all(|(key, _)| is_bare_annotation_key(key)));
        for required in [
            "assisted-sampling-tool",
            "assisted-sampling-model",
            "assisted-sampling-request",
            "assisted-sampling-date",
            "assisted-sampling-method",
            "assisted-sampling-feature-gate",
            "assisted-sampling-ablation-baseline",
            "assisted-sampling-evidence-state",
        ] {
            assert!(
                annotations.iter().any(|(key, _)| key == required),
                "the run record is missing {required}"
            );
        }
        assert!(
            admitted.render().contains("unverified")
                || admitted
                    .render()
                    .contains(EvidenceState::Unverified.licenses())
        );
    }

    #[cfg(feature = "assisted-sampling")]
    #[test]
    fn an_admission_is_refused_when_the_method_is_not_separately_gated() {
        assert_eq!(
            admit(
                proposal(),
                origin(),
                manifest(FeatureGate::Baseline),
                CONSUMER_FEATURES,
                ablation()
            ),
            Err(AdmissionRefusal::UngatedMethod {
                method: MethodId::parse("robot-learn/proposed-curriculum").expect("a method id"),
            })
        );
    }
}
