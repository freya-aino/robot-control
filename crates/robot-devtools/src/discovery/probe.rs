//! The commissioning-probe gate of SPECS.md Section 7.7 item 3 — the refusal
//! only, and row A-48.
//!
//! Item 3 permits reading ranges by moving a robot under five simultaneous
//! conditions, and the section's own preamble says the probe "is a separate
//! use that is not admissible until [C-29](SPECS.md) is decided". There is
//! therefore **no motion path in this module**: [`request_probe`] has no
//! outcome that permits a command. It exists to refuse, by name, and to
//! quarantine the candidate when the request itself was unsafe —
//! "A probe that exceeds any declared limit MUST abort and quarantine the
//! candidate profile."
//!
//! The quarantine is structural: [`QuarantinedCandidate`] consumes the
//! [`CandidateProfile`] and exposes no accessor that returns it, so a
//! quarantined candidate cannot be fed onward to a report or an activation
//! check. Getting it back means running discovery again.

use super::candidate::CandidateProfile;
use super::capability::{Capability, CapabilityError, CapabilitySet};

/// The open question that makes the probe inadmissible.
pub const OPEN_QUESTION: &str = "C-29";

/// One commissioning-probe request: a joint-space target and the state of the
/// preconditions item 3 requires.
#[derive(Clone, PartialEq, Debug)]
pub struct ProbeRequest {
    /// Target position per actuated joint, in profile order.
    pub target: Vec<f64>,
    /// Whether this exact command was first run as a dry run in simulation.
    pub dry_run_passed: bool,
    /// The margin inside the declared limit the motion must stay, as the
    /// profile states it.
    pub margin: f64,
}

/// Why a probe was refused. There is no "permitted" variant.
#[derive(Clone, PartialEq, Debug)]
pub enum ProbeRefusal {
    /// The command has the wrong width for the robot's degrees of freedom.
    CommandWidth {
        /// Actuated joints the candidate declares.
        expected: usize,
        /// Values the request carried.
        found: usize,
    },
    /// No simulated dry run preceded the command (item 3, A-48).
    NoDryRun,
    /// A target lies outside its declared limit shrunk by the margin.
    OutsideDeclaredLimit {
        /// The joint.
        joint: String,
        /// The commanded target.
        commanded: f64,
        /// Declared lower limit.
        declared_lower: f64,
        /// Declared upper limit.
        declared_upper: f64,
        /// The margin applied.
        margin: f64,
    },
    /// A target addresses a joint the description gives no limit for, so the
    /// command cannot be shown to stay inside the declared limits.
    NoDeclaredLimit {
        /// The joint.
        joint: String,
    },
    /// The margin itself is not usable.
    UnusableMargin {
        /// The margin given.
        margin: f64,
    },
    /// The hardware-probe capability is feature-gated off (item 12).
    Capability(CapabilityError),
    /// Every precondition this gate can check holds, and the probe is still
    /// refused: item 3 is not admissible until the open question is decided,
    /// and no motion path exists behind this gate.
    NotAdmissible {
        /// The open question, `C-29`.
        open_question: &'static str,
    },
}

impl core::fmt::Display for ProbeRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::CommandWidth { expected, found } => write!(
                f,
                "the probe command carries {found} values and the candidate declares \
                 {expected} actuated joints"
            ),
            Self::NoDryRun => f.write_str(
                "the probe is refused: SPECS.md Section 7.7 item 3 requires each command to be \
                 run first as a dry run in simulation",
            ),
            Self::OutsideDeclaredLimit {
                joint,
                commanded,
                declared_lower,
                declared_upper,
                margin,
            } => write!(
                f,
                "the probe is aborted: joint {joint:?} was commanded to {commanded} outside its \
                 declared range [{declared_lower}, {declared_upper}] shrunk by the margin \
                 {margin}; exploration beyond declared limits is prohibited"
            ),
            Self::NoDeclaredLimit { joint } => write!(
                f,
                "the probe is aborted: joint {joint:?} has no declared position limit, so no \
                 command to it can be shown to stay inside the declared limits"
            ),
            Self::UnusableMargin { margin } => write!(
                f,
                "the probe is refused: {margin} is not a usable limit margin"
            ),
            Self::Capability(error) => write!(f, "{error}"),
            Self::NotAdmissible { open_question } => write!(
                f,
                "the probe is refused: the commissioning probe of SPECS.md Section 7.7 item 3 is \
                 not admissible until {open_question} is decided, and it also needs a Section 12 \
                 safety case; no motion path exists"
            ),
        }
    }
}

impl core::error::Error for ProbeRefusal {}

/// A candidate profile that a refused probe quarantined.
///
/// Holds the candidate so it cannot be used, and nothing more: there is no
/// accessor returning the candidate, and no way to release it.
#[derive(Clone, PartialEq, Debug)]
pub struct QuarantinedCandidate {
    robot: String,
    reason: ProbeRefusal,
    /// Held precisely so it is unusable: the quarantine of SPECS.md Section
    /// 7.7 item 3 *is* this field having no accessor.
    candidate: CandidateProfile,
}

impl QuarantinedCandidate {
    /// The robot whose candidate is quarantined.
    #[must_use]
    pub fn robot(&self) -> &str {
        &self.robot
    }

    /// Why it was quarantined.
    #[must_use]
    pub const fn reason(&self) -> &ProbeRefusal {
        &self.reason
    }
}

impl core::fmt::Display for QuarantinedCandidate {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "the candidate profile for {} is quarantined: {}",
            self.robot, self.reason
        )
    }
}

/// What a probe request produced. Neither variant runs a probe.
#[derive(Clone, PartialEq, Debug)]
pub enum ProbeOutcome {
    /// Refused without acting on the candidate: the gate itself is shut.
    Refused {
        /// Why.
        reason: ProbeRefusal,
        /// The candidate, untouched.
        candidate: CandidateProfile,
    },
    /// Refused *and* the candidate quarantined: the request violated item 3.
    Quarantined(QuarantinedCandidate),
}

/// Checks one commissioning-probe request against item 3 and refuses it.
///
/// The order of checks is the order of severity, so the reason names the worst
/// thing about the request: a malformed command, then a missing dry run, then
/// a target outside the declared limits. Each of those three quarantines the
/// candidate. A request that survives all three is still refused — with
/// [`ProbeRefusal::Capability`] when the feature is off, and
/// [`ProbeRefusal::NotAdmissible`] otherwise — and the candidate is left
/// intact, because nothing unsafe was asked for.
#[must_use]
pub fn request_probe(
    candidate: CandidateProfile,
    request: &ProbeRequest,
    capabilities: &CapabilitySet,
) -> ProbeOutcome {
    let quarantine = |reason: ProbeRefusal, candidate: CandidateProfile| {
        ProbeOutcome::Quarantined(QuarantinedCandidate {
            robot: candidate.robot().to_owned(),
            reason,
            candidate,
        })
    };

    if request.target.len() != candidate.joints().len() {
        return quarantine(
            ProbeRefusal::CommandWidth {
                expected: candidate.joints().len(),
                found: request.target.len(),
            },
            candidate,
        );
    }
    if !request.dry_run_passed {
        return quarantine(ProbeRefusal::NoDryRun, candidate);
    }
    if !request.margin.is_finite() || request.margin < 0.0 {
        return quarantine(
            ProbeRefusal::UnusableMargin {
                margin: request.margin,
            },
            candidate,
        );
    }
    for (joint, &commanded) in candidate.joints().iter().zip(&request.target) {
        let Some((lower, upper)) = joint.position else {
            return quarantine(
                ProbeRefusal::NoDeclaredLimit {
                    joint: joint.name.clone(),
                },
                candidate,
            );
        };
        if !commanded.is_finite()
            || commanded < lower + request.margin
            || commanded > upper - request.margin
        {
            return quarantine(
                ProbeRefusal::OutsideDeclaredLimit {
                    joint: joint.name.clone(),
                    commanded,
                    declared_lower: lower,
                    declared_upper: upper,
                    margin: request.margin,
                },
                candidate,
            );
        }
    }

    if let Err(error) = capabilities.require(Capability::HardwareProbe) {
        return ProbeOutcome::Refused {
            reason: ProbeRefusal::Capability(error),
            candidate,
        };
    }
    ProbeOutcome::Refused {
        reason: ProbeRefusal::NotAdmissible {
            open_question: OPEN_QUESTION,
        },
        candidate,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use robot_model::fixtures::unitree_g1_29dof_usd;

    fn candidate() -> CandidateProfile {
        let profile = unitree_g1_29dof_usd().expect("the vendored G1 layer imports");
        CandidateProfile::from_imported(&profile, "robot_model::usd::import_fixed_base", &[])
            .expect("the vendored G1 passes Section 7.1 validation")
    }

    fn inside_limits(candidate: &CandidateProfile) -> Vec<f64> {
        candidate
            .joints()
            .iter()
            .map(|joint| {
                let (lower, upper) = joint.position.expect("the G1 bounds every actuated joint");
                f64::midpoint(lower, upper)
            })
            .collect()
    }

    #[test]
    fn a_probe_without_a_preceding_dry_run_aborts_and_quarantines() {
        let candidate = candidate();
        let request = ProbeRequest {
            target: inside_limits(&candidate),
            dry_run_passed: false,
            margin: 0.05,
        };
        match request_probe(candidate, &request, &CapabilitySet::offline()) {
            ProbeOutcome::Quarantined(quarantined) => {
                assert_eq!(quarantined.reason(), &ProbeRefusal::NoDryRun);
                assert_eq!(quarantined.robot(), "unitree-g1-29dof-usd");
                assert!(quarantined.to_string().contains("quarantined"));
            }
            other => panic!("a probe without a dry run must quarantine: {other:?}"),
        }
    }

    #[test]
    fn a_command_beyond_a_declared_limit_aborts_and_quarantines() {
        let candidate = candidate();
        let mut target = inside_limits(&candidate);
        let (_, upper) = candidate.joints()[0]
            .position
            .expect("the G1 bounds every actuated joint");
        target[0] = upper + 0.1;
        let request = ProbeRequest {
            target,
            dry_run_passed: true,
            margin: 0.05,
        };
        let joint = candidate.joints()[0].name.clone();
        match request_probe(candidate, &request, &CapabilitySet::offline()) {
            ProbeOutcome::Quarantined(quarantined) => match quarantined.reason() {
                ProbeRefusal::OutsideDeclaredLimit {
                    joint: named,
                    commanded,
                    ..
                } => {
                    assert_eq!(named, &joint);
                    assert!((*commanded - (upper + 0.1)).abs() < 1e-12);
                }
                other => panic!("expected a declared-limit abort, got {other:?}"),
            },
            other => panic!("a command past a limit must quarantine: {other:?}"),
        }
    }

    #[test]
    fn a_target_inside_the_margin_band_still_aborts() {
        let candidate = candidate();
        let mut target = inside_limits(&candidate);
        let (_, upper) = candidate.joints()[0].position.expect("a bounded joint");
        target[0] = upper - 0.01;
        let request = ProbeRequest {
            target,
            dry_run_passed: true,
            margin: 0.05,
        };
        assert!(matches!(
            request_probe(candidate, &request, &CapabilitySet::offline()),
            ProbeOutcome::Quarantined(_)
        ));
    }

    #[test]
    fn a_wrong_width_command_is_refused_by_name_rather_than_indexed() {
        let candidate = candidate();
        let expected = candidate.joints().len();
        let request = ProbeRequest {
            target: vec![0.0; 3],
            dry_run_passed: true,
            margin: 0.0,
        };
        match request_probe(candidate, &request, &CapabilitySet::offline()) {
            ProbeOutcome::Quarantined(quarantined) => assert_eq!(
                quarantined.reason(),
                &ProbeRefusal::CommandWidth { expected, found: 3 }
            ),
            other => panic!("expected a width refusal, got {other:?}"),
        }
    }

    #[test]
    fn a_legal_request_is_still_refused_because_no_motion_path_exists() {
        let candidate = candidate();
        let request = ProbeRequest {
            target: inside_limits(&candidate),
            dry_run_passed: true,
            margin: 0.05,
        };
        match request_probe(candidate, &request, &CapabilitySet::offline()) {
            ProbeOutcome::Refused { reason, candidate } => {
                // The default build also lacks the capability, so the gate
                // names the feature first; either way it is a refusal.
                assert!(
                    matches!(reason, ProbeRefusal::Capability(_))
                        || reason
                            == ProbeRefusal::NotAdmissible {
                                open_question: OPEN_QUESTION
                            },
                    "{reason:?}"
                );
                assert_eq!(candidate.robot(), "unitree-g1-29dof-usd");
            }
            other => panic!("a legal request leaves the candidate intact: {other:?}"),
        }
    }

    #[test]
    fn the_outcome_type_has_no_variant_that_permits_a_probe() {
        // A reader can check this by reading `ProbeOutcome`; a test can check
        // it by exhausting the match, which fails to compile if a third
        // variant is ever added without revisiting item 3 and C-29.
        let candidate = candidate();
        let request = ProbeRequest {
            target: inside_limits(&candidate),
            dry_run_passed: true,
            margin: 0.05,
        };
        let refused = match request_probe(candidate, &request, &CapabilitySet::offline()) {
            ProbeOutcome::Refused { .. } | ProbeOutcome::Quarantined(_) => true,
        };
        assert!(refused);
    }
}
