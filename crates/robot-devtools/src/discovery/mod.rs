//! The attached-agent robot discovery method of SPECS.md Section 7.7: the
//! offline, deterministic part of it, which is all of it that needs no
//! hardware, no network and no model.
//!
//! "This section defines a method by which an agent attaches to a robot and
//! assembles, automatically, what the project needs to know about it: its
//! motion, joint ranges, inertial parameters, available tests, and what
//! external sources state. The method produces a **candidate profile** under
//! Section 7.1 and a **discovery report**. It activates nothing."
//!
//! # Why this lives in `robot-devtools`
//!
//! Section 7.7: "The offline, simulated and web parts of the method are
//! development tooling under U1 of Section 2.3.1", and "No part of the method
//! runs in the control path, in the supervisor of Section 12.1, or on a robot
//! host outside commissioning". Section 2.3 adds that U1 "lives in
//! `robot-devtools` [...] and is a `dev-dependency` of nothing that ships",
//! and that an edge from `robot-control`, `robot-hardware` or `robot-skills`
//! to it "is a policy violation, detectable by the exclusion gate of Section
//! 2.1 and asserted by row A-25". `robot-model` is a dependency of
//! `robot-control`, `robot-hardware` and `robot-supervisor`, so a discovery
//! module there would be compiled into and callable from the control path.
//! Here it is not reachable from one at all, which is also the structural half
//! of row A-50.
//!
//! # The parts
//!
//! | Module | Section 7.7 item |
//! | --- | --- |
//! | [`source`] | 1 (the four classes and their fixed ranking) and 7 (conflicts listed, never merged) |
//! | [`sampling`] | 2 (declared limits first, then simulated sampling with a recorded plan, seed and count) |
//! | [`candidate`] | 4 (inertial parameters from source (a)), 8 (validated, unactivatable candidate) and 11 (staleness) |
//! | [`enumeration`] | 5 (tests from Section 14 and Section 9.1, classified, with no model) |
//! | [`probe`] | 3, refusal only — the probe is not admissible until C-29 |
//! | [`report`] | 9 (attribution and reproducibility) and 10 (offline degradation) |
//! | [`capability`] | 12 (one feature gate per capability, all off by default) |
//!
//! # What this does not do
//!
//! Item 3's motion path does not exist. Item 6's retrieval does not exist:
//! [`source::Source::WebDocument`] is representable, with everything item 6
//! requires recorded, so a retrieved claim can be *carried* and marked a
//! proposal, but nothing here fetches one. Source class (b) is likewise
//! representable and not read: there is no commissioning transport in this
//! crate. Both are reported as not attempted, per item 10.

pub mod candidate;
pub mod capability;
pub mod enumeration;
pub mod probe;
pub mod report;
pub mod sampling;
pub mod source;

use robot_model::profile::RobotProfile;

use candidate::{CandidateError, CandidateProfile};
use capability::{Capability, CapabilitySet};
use report::{
    AttemptStatus, Attribution, DiscoveryReport, InputRecord, SourceAttempt, ToolIdentity,
};
use sampling::{SamplingError, SamplingPlan};
use source::{AgreementTolerances, Claim, SourceClass};

/// One discovery run's inputs.
///
/// Every field is data the caller already has: this method opens no socket and
/// reads no file of its own, so that item 9's "a run on the same inputs [...]
/// MUST reproduce the same candidate profile and report" is a property of the
/// type rather than of the environment.
#[derive(Clone, Debug)]
pub struct DiscoveryRequest<'a> {
    /// The imported robot description — source (a).
    pub profile: &'a RobotProfile,
    /// The import path that produced it, for attribution.
    pub importer: &'a str,
    /// The importer's non-fatal findings.
    pub import_warnings: &'a [String],
    /// The specification text test enumeration reads (item 5).
    pub specification: &'a str,
    /// Every input, hashed by the caller (item 9).
    pub inputs: &'a [InputRecord],
    /// Claims from the robot's declared interface — source (b).
    pub interface_claims: &'a [Claim],
    /// Claims from logged episodes or a probe — source (c).
    pub measurement_claims: &'a [Claim],
    /// Claims extracted from retrieved documents — source (d).
    pub web_claims: &'a [Claim],
    /// The sampling plan of item 2, when the capability is enabled.
    pub sampling: Option<SamplingPlan>,
    /// The capabilities this run requested (item 12).
    pub capabilities: &'a CapabilitySet,
    /// How closely two sources must agree before they disagree.
    pub tolerances: AgreementTolerances,
}

impl<'a> DiscoveryRequest<'a> {
    /// The offline run of item 10: source (a) and whatever measurements the
    /// caller has, no interface data, no web, no model, no sampling.
    #[must_use]
    pub fn offline(
        profile: &'a RobotProfile,
        importer: &'a str,
        specification: &'a str,
        inputs: &'a [InputRecord],
        capabilities: &'a CapabilitySet,
    ) -> Self {
        Self {
            profile,
            importer,
            import_warnings: &[],
            specification,
            inputs,
            interface_claims: &[],
            measurement_claims: &[],
            web_claims: &[],
            sampling: None,
            capabilities,
            tolerances: AgreementTolerances::DECLARED,
        }
    }
}

/// Why a discovery run was refused.
#[derive(Clone, PartialEq, Debug)]
pub enum DiscoveryError {
    /// The candidate profile failed item 8's gate.
    Candidate(CandidateError),
    /// Sampling was asked for and could not run.
    Sampling(SamplingError),
    /// A claim was supplied in the list for one source class but carries
    /// another class's source.
    MisplacedClaim {
        /// The quantity.
        quantity: String,
        /// The list it was supplied in.
        expected: SourceClass,
        /// The class its source actually belongs to.
        found: SourceClass,
    },
    /// Web claims were supplied while web research is gated off. Carrying
    /// them anyway would put unattributed retrieved content in a report that
    /// says the web was not attempted.
    WebResearchDisabled {
        /// How many claims were supplied.
        claims: usize,
    },
}

impl core::fmt::Display for DiscoveryError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Candidate(error) => write!(f, "{error}"),
            Self::Sampling(error) => write!(f, "{error}"),
            Self::MisplacedClaim {
                quantity,
                expected,
                found,
            } => write!(
                f,
                "the claim for {quantity:?} was supplied as {expected} and its source is \
                 {found}; SPECS.md Section 7.7 item 1 ranks by class, so a misfiled claim would \
                 be ranked wrongly"
            ),
            Self::WebResearchDisabled { claims } => write!(
                f,
                "{claims} web claims were supplied while web research is not enabled for this \
                 run (feature {:?}, SPECS.md Section 7.7 item 12); item 10 requires the web \
                 sections be marked not attempted, which they would not be",
                Capability::WebResearch.feature()
            ),
        }
    }
}

impl core::error::Error for DiscoveryError {}

impl From<CandidateError> for DiscoveryError {
    fn from(error: CandidateError) -> Self {
        Self::Candidate(error)
    }
}

impl From<SamplingError> for DiscoveryError {
    fn from(error: SamplingError) -> Self {
        Self::Sampling(error)
    }
}

/// Runs the method.
///
/// # Errors
///
/// [`DiscoveryError`], naming the candidate, the sampling plan, the misfiled
/// claim or the gated capability that stopped the run.
pub fn run(request: &DiscoveryRequest<'_>) -> Result<DiscoveryReport, DiscoveryError> {
    let candidate = CandidateProfile::from_imported(
        request.profile,
        request.importer,
        request.import_warnings,
    )?;

    check_classes(request.interface_claims, SourceClass::DeclaredInterface)?;
    check_classes(request.measurement_claims, SourceClass::LoggedMeasurement)?;
    check_classes(request.web_claims, SourceClass::WebDocument)?;
    if !request.web_claims.is_empty() && !request.capabilities.is_enabled(Capability::WebResearch) {
        return Err(DiscoveryError::WebResearchDisabled {
            claims: request.web_claims.len(),
        });
    }

    let description_claims = candidate.description_claims();
    let mut claims = description_claims.clone();
    claims.extend_from_slice(request.interface_claims);
    claims.extend_from_slice(request.measurement_claims);
    claims.extend_from_slice(request.web_claims);
    let (values, conflicts) = source::resolve(&claims, &request.tolerances);

    let attempts = vec![
        SourceAttempt {
            class: SourceClass::Description,
            status: AttemptStatus::Attempted {
                detail: format!(
                    "{} claims from the imported profile",
                    description_claims.len()
                ),
            },
        },
        SourceAttempt {
            class: SourceClass::DeclaredInterface,
            status: attempted_or_not(
                request.interface_claims.len(),
                "no commissioning transport in this crate; source (b) is representable and \
                 was not read",
            ),
        },
        SourceAttempt {
            class: SourceClass::LoggedMeasurement,
            status: attempted_or_not(
                request.measurement_claims.len(),
                "no logged episodes were supplied to this run",
            ),
        },
        SourceAttempt {
            class: SourceClass::WebDocument,
            status: attempted_or_not(
                request.web_claims.len(),
                "web research is disabled; nothing was retrieved and no claim is carried",
            ),
        },
    ];

    let (sampling, sampling_status) = match &request.sampling {
        Some(plan) => {
            let workspaces =
                sampling::sample_workspace(request.profile, plan, request.capabilities)?;
            let status = AttemptStatus::Attempted {
                detail: format!(
                    "{} links over {} samples under plan {}",
                    workspaces.len(),
                    plan.samples,
                    plan.kind.name()
                ),
            };
            (Some((plan.clone(), workspaces)), status)
        }
        None => (
            None,
            AttemptStatus::NotAttempted {
                reason: if request
                    .capabilities
                    .is_enabled(Capability::SimulatedSampling)
                {
                    "no sampling plan was supplied to this run".to_owned()
                } else {
                    format!(
                        "simulated sampling is disabled; it needs the {:?} feature",
                        Capability::SimulatedSampling.feature()
                    )
                },
            },
        ),
    };

    let (tests, findings) = enumeration::enumerate_tests(request.specification);

    let attribution = Attribution {
        tool: ToolIdentity::current(),
        model: report::no_model(request.capabilities),
        inputs: request.inputs.to_vec(),
        seeds: request
            .sampling
            .as_ref()
            .map(|plan| plan.seed)
            .into_iter()
            .collect(),
        // Section 7.7 item 9: a run that uses live web sources is recorded as
        // not replayable. This crate has no snapshot store, so any enabled
        // retrieval is live by construction.
        replayable: !request.capabilities.is_enabled(Capability::WebResearch),
    };

    Ok(DiscoveryReport::new(
        candidate,
        attempts,
        values,
        conflicts,
        sampling,
        sampling_status,
        tests,
        findings,
        attribution,
    ))
}

fn attempted_or_not(count: usize, reason: &str) -> AttemptStatus {
    if count == 0 {
        AttemptStatus::NotAttempted {
            reason: reason.to_owned(),
        }
    } else {
        AttemptStatus::Attempted {
            detail: format!("{count} claims"),
        }
    }
}

fn check_classes(claims: &[Claim], expected: SourceClass) -> Result<(), DiscoveryError> {
    for claim in claims {
        let found = claim.source.class();
        if found != expected {
            return Err(DiscoveryError::MisplacedClaim {
                quantity: claim.quantity.clone(),
                expected,
                found,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exclusion_gate;
    use candidate::{ActivationRefusal, HumanDecisionRecord};
    use enumeration::TestStatus;
    use report::ModelIdentity;
    use robot_model::fixtures::{unitree_g1_29dof_usd, UNITREE_G1_29DOF_USD_ROOT};
    use source::{Source, Unit, WebDocument};
    use std::path::Path;

    fn specification() -> String {
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../SPECS.md"))
            .expect("the specification is in the repository")
    }

    fn inputs() -> Vec<InputRecord> {
        vec![
            InputRecord::of_path(Path::new(UNITREE_G1_29DOF_USD_ROOT))
                .expect("the vendored G1 root layer is readable"),
            InputRecord::of_path(Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../SPECS.md"
            )))
            .expect("the specification is readable"),
        ]
    }

    fn web_claim(value: f64) -> Claim {
        Claim {
            quantity: "joint/left_knee_joint/position_upper".to_owned(),
            value,
            unit: Unit::Radians,
            source: Source::WebDocument(WebDocument {
                url: "https://example.org/g1-manual.pdf".to_owned(),
                retrieved: "2026-11-29".to_owned(),
                document_version: "1.2".to_owned(),
                content_hash: "sha256:00".to_owned(),
                robot_model: "G1 29dof".to_owned(),
                firmware_version: "unknown".to_owned(),
                query: "unitree g1 knee range".to_owned(),
            }),
        }
    }

    #[test]
    fn a_run_on_the_vendored_g1_reproduces_its_candidate_and_report_exactly() {
        // Row A-47: with no hardware and no network, two runs on the same
        // inputs produce the same candidate profile and the same report.
        let profile = unitree_g1_29dof_usd().expect("the vendored G1 layer imports");
        let specification = specification();
        let inputs = inputs();
        let capabilities = CapabilitySet::offline();
        let request = DiscoveryRequest::offline(
            &profile,
            "robot_model::usd::import_fixed_base",
            &specification,
            &inputs,
            &capabilities,
        );

        let first = run(&request).expect("the offline run succeeds");
        let second = run(&request).expect("the offline run succeeds");
        assert_eq!(first.candidate(), second.candidate());
        assert_eq!(first, second);
        assert_eq!(first.render(), second.render());

        let text = first.render();
        // Limits, inertia and enumerated tests, each with its source.
        assert!(text.contains("value joint/left_knee_joint/position_upper"));
        assert!(text.contains("value joint/left_knee_joint/effort_limit"));
        assert!(text.contains("value link/pelvis/inertia_ixx"));
        assert!(text.contains("from (a) description unitree-g1-29dof-usd@"));
        assert!(text.contains("test A-47 [runnable-in-simulation]"));
        assert!(text.contains("test 9.1/pendulum [runnable-in-simulation]"));
        assert!(text.contains(&SourceClass::declared_ranking()));
        assert!(first.findings().is_empty(), "{:?}", first.findings());
        assert!(first
            .tests()
            .iter()
            .all(|test| matches!(test.status, TestStatus::NotRun { .. })));
    }

    #[test]
    fn the_report_records_the_tool_the_absent_model_every_input_hash_and_the_seeds() {
        let profile = unitree_g1_29dof_usd().expect("the vendored G1 layer imports");
        let specification = specification();
        let inputs = inputs();
        let capabilities = CapabilitySet::offline();
        let report = run(&DiscoveryRequest::offline(
            &profile,
            "robot_model::usd::import_fixed_base",
            &specification,
            &inputs,
            &capabilities,
        ))
        .expect("the offline run succeeds");

        let attribution = report.attribution();
        assert_eq!(attribution.tool.name, "robot_devtools::discovery");
        assert!(!attribution.tool.version.is_empty());
        assert!(matches!(attribution.model, ModelIdentity::None { .. }));
        assert_eq!(attribution.inputs.len(), 2);
        assert!(attribution.replayable, "an offline run is replayable");
        assert!(attribution.seeds.is_empty(), "no sampling, so no seed");
        let text = report.render();
        for input in &attribution.inputs {
            assert!(text.contains(&input.content.to_string()));
        }
        assert!(text.contains("model: none"));
    }

    #[test]
    fn an_offline_run_marks_the_interface_web_and_sampling_sections_not_attempted() {
        // Section 7.7 item 10: the web-derived sections are marked not
        // attempted, not left empty.
        let profile = unitree_g1_29dof_usd().expect("the vendored G1 layer imports");
        let specification = specification();
        let inputs = inputs();
        let capabilities = CapabilitySet::offline();
        let report = run(&DiscoveryRequest::offline(
            &profile,
            "robot_model::usd::import_fixed_base",
            &specification,
            &inputs,
            &capabilities,
        ))
        .expect("the offline run succeeds");

        let status = |class: SourceClass| {
            report
                .attempts()
                .iter()
                .find(|attempt| attempt.class == class)
                .map(|attempt| attempt.status.clone())
                .expect("every class is reported")
        };
        assert!(matches!(
            status(SourceClass::Description),
            AttemptStatus::Attempted { .. }
        ));
        for class in [
            SourceClass::DeclaredInterface,
            SourceClass::LoggedMeasurement,
            SourceClass::WebDocument,
        ] {
            assert!(
                status(class).is_not_attempted(),
                "{class} must be marked not attempted"
            );
        }
        let text = report.render();
        assert!(text.contains("source (d) web document NOT ATTEMPTED"));
        assert!(text.contains("sampling NOT ATTEMPTED"));
        assert!(text.contains("discovery-simulated-sampling"));
    }

    #[test]
    fn test_enumeration_works_with_no_profile_sampling_or_model() {
        // Items 5 and 10: enumeration must work without a model. It is a
        // parse of the specification and nothing else.
        let (tests, findings) = enumeration::enumerate_tests(&specification());
        assert!(findings.is_empty());
        assert!(tests.len() > 60, "58 rows plus six benchmarks");
    }

    #[test]
    fn a_conflicting_web_value_is_listed_with_both_sources_and_is_never_the_one_used() {
        // Row A-49, first half. The claim is carried here through `resolve`
        // directly, because a default build refuses to carry it at all — the
        // next test asserts that refusal.
        let profile = unitree_g1_29dof_usd().expect("the vendored G1 layer imports");
        let candidate =
            CandidateProfile::from_imported(&profile, "robot_model::usd::import_fixed_base", &[])
                .expect("the vendored G1 passes Section 7.1 validation");
        let mut claims = candidate.description_claims();
        claims.push(web_claim(3.5));
        let (values, conflicts) = source::resolve(&claims, &AgreementTolerances::DECLARED);

        assert_eq!(conflicts.len(), 1, "one quantity disagrees");
        let conflict = &conflicts[0];
        assert_eq!(conflict.quantity, "joint/left_knee_joint/position_upper");
        assert_eq!(conflict.values.len(), 2, "both values with both sources");
        assert!(conflict
            .values
            .iter()
            .any(|(_, _, origin)| origin.starts_with("(a) description")));
        assert!(conflict
            .values
            .iter()
            .any(|(_, _, origin)| origin.starts_with("(d) web")));
        assert!(
            (conflict.used - 3.5).abs() > 1e-9,
            "the web value is not the one used"
        );
        let used = values
            .iter()
            .find(|value| value.quantity == conflict.quantity)
            .expect("the knee limit is resolved");
        assert!(!used.proposal, "the description supplied it, not the web");
    }

    #[test]
    fn a_disagreement_blocks_activation_even_with_a_matching_decision_record() {
        // Row A-49, second half, through source (c), which needs no feature
        // gate: a measurement that disagrees with the description is an open
        // item until a human resolves it.
        let profile = unitree_g1_29dof_usd().expect("the vendored G1 layer imports");
        let specification = specification();
        let inputs = inputs();
        let capabilities = CapabilitySet::offline();
        let measured = [Claim {
            quantity: "joint/left_knee_joint/effort_limit".to_owned(),
            value: 11.0,
            unit: Unit::NewtonMetres,
            source: Source::LoggedMeasurement {
                run: "episode-0001".to_owned(),
                excitation: "chirp 0.2-4 Hz".to_owned(),
                residual: 0.013,
                uncertainty: 0.9,
            },
        }];
        let report = run(&DiscoveryRequest {
            measurement_claims: &measured,
            ..DiscoveryRequest::offline(
                &profile,
                "robot_model::usd::import_fixed_base",
                &specification,
                &inputs,
                &capabilities,
            )
        })
        .expect("the run succeeds");

        assert_eq!(report.conflicts().len(), 1);
        let record = HumanDecisionRecord {
            source: "docs/decisions/9999-test.md".to_owned(),
            robot: report.candidate().robot().to_owned(),
            description_version: report.binding().description_version.clone(),
            firmware_version: report.binding().firmware_version.clone(),
        };
        let refusal = report.activation_check(Some(&record)).unwrap_err();
        assert!(
            matches!(refusal, ActivationRefusal::OpenConflicts { count: 1, .. }),
            "{refusal:?}"
        );
        let text = report.render();
        assert!(text.contains("CONFLICT joint/left_knee_joint/effort_limit"));
        assert!(text.contains("(c) measurement episode-0001 excitation chirp 0.2-4 Hz"));
        assert!(text.contains("activation: BLOCKED"));
    }

    #[test]
    fn a_web_claim_cannot_enter_a_report_while_web_research_is_gated_off() {
        let profile = unitree_g1_29dof_usd().expect("the vendored G1 layer imports");
        let specification = specification();
        let inputs = inputs();
        let capabilities = CapabilitySet::offline();
        let web = [web_claim(3.5)];
        let request = DiscoveryRequest {
            web_claims: &web,
            ..DiscoveryRequest::offline(
                &profile,
                "robot_model::usd::import_fixed_base",
                &specification,
                &inputs,
                &capabilities,
            )
        };
        // The run requested no capability, so the claim cannot be carried
        // whether or not this build compiled the feature in.
        assert_eq!(
            run(&request),
            Err(DiscoveryError::WebResearchDisabled { claims: 1 })
        );
        assert!(run(&request)
            .unwrap_err()
            .to_string()
            .contains("not enabled for this run"));
    }

    #[test]
    fn a_claim_filed_under_the_wrong_source_class_is_refused_by_name() {
        let profile = unitree_g1_29dof_usd().expect("the vendored G1 layer imports");
        let specification = specification();
        let inputs = inputs();
        let capabilities = CapabilitySet::offline();
        let misfiled = [web_claim(3.5)];
        let request = DiscoveryRequest {
            measurement_claims: &misfiled,
            ..DiscoveryRequest::offline(
                &profile,
                "robot_model::usd::import_fixed_base",
                &specification,
                &inputs,
                &capabilities,
            )
        };
        assert_eq!(
            run(&request),
            Err(DiscoveryError::MisplacedClaim {
                quantity: "joint/left_knee_joint/position_upper".to_owned(),
                expected: SourceClass::LoggedMeasurement,
                found: SourceClass::WebDocument,
            })
        );
    }

    #[test]
    fn activation_is_refused_until_a_human_decision_record_exists() {
        // Row A-50, the behavioural half.
        let profile = unitree_g1_29dof_usd().expect("the vendored G1 layer imports");
        let specification = specification();
        let inputs = inputs();
        let capabilities = CapabilitySet::offline();
        let report = run(&DiscoveryRequest::offline(
            &profile,
            "robot_model::usd::import_fixed_base",
            &specification,
            &inputs,
            &capabilities,
        ))
        .expect("the offline run succeeds");

        let refusal = report.activation_check(None).unwrap_err();
        assert_eq!(
            refusal,
            ActivationRefusal::NoDecisionRecord {
                robot: "unitree-g1-29dof-usd".to_owned()
            }
        );
        assert!(report.render().contains("activation: BLOCKED"));

        let wrong_robot = HumanDecisionRecord {
            source: "docs/decisions/9999-test.md".to_owned(),
            robot: "some-other-robot".to_owned(),
            description_version: report.binding().description_version.clone(),
            firmware_version: report.binding().firmware_version.clone(),
        };
        assert!(matches!(
            report.activation_check(Some(&wrong_robot)).unwrap_err(),
            ActivationRefusal::RecordDoesNotMatch { field: "robot", .. }
        ));

        let matching = HumanDecisionRecord {
            robot: "unitree-g1-29dof-usd".to_owned(),
            ..wrong_robot
        };
        // Still refused: this offline run did not attempt three of the four
        // source classes, so the report a human would act on is partial.
        assert!(matches!(
            report.activation_check(Some(&matching)).unwrap_err(),
            ActivationRefusal::NotAttempted { .. }
        ));
    }

    #[test]
    fn a_stale_binding_is_reported_against_both_versions() {
        let profile = unitree_g1_29dof_usd().expect("the vendored G1 layer imports");
        let specification = specification();
        let inputs = inputs();
        let capabilities = CapabilitySet::offline();
        let report = run(&DiscoveryRequest::offline(
            &profile,
            "robot_model::usd::import_fixed_base",
            &specification,
            &inputs,
            &capabilities,
        ))
        .expect("the offline run succeeds");
        let binding = report.binding().clone();
        assert!(!report
            .staleness_against(&binding.description_version, &binding.firmware_version)
            .is_stale());
        assert!(report
            .staleness_against("another-revision", &binding.firmware_version)
            .is_stale());
        assert!(report
            .staleness_against(&binding.description_version, "another-firmware")
            .is_stale());
    }

    #[test]
    fn no_shipping_crate_can_reach_the_discovery_method() {
        // Row A-50, the structural half: the method is in a crate the
        // exclusion gate forbids every shipping crate from depending on, so
        // no control path can call it, let alone activate what it produces.
        let crates_dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/.."));
        let mut manifests = Vec::new();
        for entry in std::fs::read_dir(crates_dir).expect("the crates directory is readable") {
            let path = entry.expect("a readable directory entry").path();
            let manifest = path.join("Cargo.toml");
            if !manifest.is_file() {
                continue;
            }
            let name = path
                .file_name()
                .expect("a crate directory has a name")
                .to_string_lossy()
                .into_owned();
            manifests.push((
                name,
                std::fs::read_to_string(&manifest).expect("a readable manifest"),
            ));
        }
        assert!(manifests.len() > 20, "found {} manifests", manifests.len());
        assert_eq!(
            exclusion_gate::devtools_dependents(&manifests),
            Vec::new(),
            "a shipping crate now depends on robot-devtools, so the discovery method of \
             Section 7.7 is reachable from it"
        );
    }

    #[cfg(feature = "discovery-simulated-sampling")]
    mod with_sampling {
        use super::*;
        use robot_types::rng::SeedStream;

        #[test]
        fn a_sampled_run_reproduces_its_workspace_report_exactly() {
            let profile = unitree_g1_29dof_usd().expect("the vendored G1 layer imports");
            let specification = specification();
            let inputs = inputs();
            let mut capabilities = CapabilitySet::offline();
            capabilities
                .enable(Capability::SimulatedSampling)
                .expect("the feature is on in this build");
            let request = DiscoveryRequest {
                sampling: Some(SamplingPlan::kinematic(
                    SeedStream::new(7, 0),
                    128,
                    &["left_wrist_yaw_link", "left_ankle_roll_link"],
                )),
                ..DiscoveryRequest::offline(
                    &profile,
                    "robot_model::usd::import_fixed_base",
                    &specification,
                    &inputs,
                    &capabilities,
                )
            };
            let first = run(&request).expect("the sampled run succeeds");
            let second = run(&request).expect("the sampled run succeeds");
            assert_eq!(first.render(), second.render());
            assert_eq!(first.workspaces().len(), 2);
            let text = first.render();
            assert!(text.contains("sampling plan uniform-independent-joint-angles: 128 samples"));
            assert!(text.contains("seed 7 stream 0"));
            assert!(text.contains("workspace left_wrist_yaw_link over 128 samples"));
            assert_eq!(first.attribution().seeds.len(), 1);
        }
    }
}
