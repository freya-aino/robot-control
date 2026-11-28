//! The activation gate: everything that must hold before a mode runs,
//! checked in one place.
//!
//! The pieces existed and none of them was called together. `robot-types`
//! checks a mode's preconditions, interlocks and prerequisite
//! ([`ModeEntryEvidence::check`]); `robot-model` validates a profile for a
//! control path ([`RobotProfile::activate`]); and [`crate::hazard`] holds
//! the per-robot, per-mode hazard register of SPECS.md Section 12.2 with
//! [`HazardRegister::ready_for`] as its gate. Nothing in the workspace
//! called that last one, so the register could be absent, unanalysed or
//! invalid and a hardware mode would still start — which is exactly what
//! Section 12.2 forbids: the analysis is required "before that robot first
//! moves under `hw-freestanding-noncontact`".
//!
//! [`gate`] is the single entry point. It is deliberately not reachable
//! from [`crate::supervisor::Supervisor::check_tick`]: activation is a
//! once-per-run decision that reads files and registers, and the control
//! tick may not do either (SPECS.md Section 5). The caller runs this
//! before the first tick and refuses to start on an error.

use crate::hazard::{HazardError, HazardRegister};
use crate::supervisor::Supervisor;
use core::fmt;
use robot_model::profile::{ProfileError, RobotProfile};
use robot_types::ids::ExtensionKey;
use robot_types::mode::{Interlock, ModeEntryEvidence, ModeError, OperatingMode};

/// Why activation was refused.
#[derive(Clone, PartialEq, Debug)]
pub enum ActivationError {
    /// A mode precondition, interlock or prerequisite was not met.
    Mode(ModeError),
    /// The profile is not fit for a control path.
    Profile(ProfileError),
    /// The hazard register does not admit this robot in this mode.
    Hazard(HazardError),
    /// The mode requires the reduced torque and velocity envelope, and the
    /// supervisor has none loaded.
    ///
    /// `Interlock::ReducedEnvelope` is defined as the envelope being loaded
    /// *and* enforced by the supervisor, so arming the interlock without
    /// loading one is not enough. Caught here as well as per tick, because
    /// refusing to start is better than starting and emergency-stopping on
    /// the first tick.
    NoReducedEnvelope {
        /// The mode that requires it.
        mode: OperatingMode,
    },
}

impl fmt::Display for ActivationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mode(e) => write!(f, "{e}"),
            Self::Profile(e) => write!(f, "{e}"),
            Self::Hazard(e) => write!(f, "{e}"),
            Self::NoReducedEnvelope { mode } => write!(
                f,
                "cannot enter {mode}: it requires the reduced envelope and none is loaded"
            ),
        }
    }
}

impl core::error::Error for ActivationError {}

impl From<ModeError> for ActivationError {
    fn from(e: ModeError) -> Self {
        Self::Mode(e)
    }
}

impl From<ProfileError> for ActivationError {
    fn from(e: ProfileError) -> Self {
        Self::Profile(e)
    }
}

impl From<HazardError> for ActivationError {
    fn from(e: HazardError) -> Self {
        Self::Hazard(e)
    }
}

/// What a caller presents to activate a mode.
pub struct Activation<'a> {
    /// The robot, named as the hazard register names it (profile name and
    /// version).
    pub robot: &'a str,
    /// The mode being entered.
    pub mode: OperatingMode,
    /// The profile that will be driven.
    pub profile: &'a RobotProfile,
    /// Every hazard register available, searched for this robot and mode.
    pub registers: &'a [HazardRegister],
    /// The preconditions, interlocks and qualifications the caller claims.
    pub evidence: &'a ModeEntryEvidence,
    /// Namespaced extension keys the caller recognizes.
    pub understood_extensions: &'a [ExtensionKey],
}

/// Checks everything required before `request.mode` may run.
///
/// The order is cheapest-and-most-specific first, so an operator sees the
/// one thing to fix: mode evidence, then the profile, then the hazard
/// register, then the supervisor's own loaded envelope. A simulation mode
/// still has its profile and mode evidence checked; only the hazard
/// register is hardware-only, which is [`HazardRegister::ready_for`]'s own
/// rule, not a relaxation here.
pub fn gate<const N: usize>(
    request: &Activation<'_>,
    supervisor: &Supervisor<N>,
) -> Result<(), ActivationError> {
    request.evidence.check(request.mode)?;
    request.profile.activate(request.understood_extensions)?;
    HazardRegister::ready_for(request.registers, request.robot, request.mode)?;
    if request
        .mode
        .required_interlocks()
        .contains(&Interlock::ReducedEnvelope)
        && !supervisor.has_reduced_envelope()
    {
        return Err(ActivationError::NoReducedEnvelope { mode: request.mode });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envelope::ReducedEnvelope;
    use crate::policy::FaultPolicy;
    use crate::supervisor::{CommandKind, FreshnessLimits};
    use robot_types::mode::Interlock;
    use robot_types::time::Duration;

    fn supervisor(profile: &RobotProfile, reduced: bool) -> Supervisor<16> {
        let s = Supervisor::new(
            profile,
            FaultPolicy::conservative_default(),
            FreshnessLimits {
                observation: Duration::from_millis(100),
                comms: Duration::from_millis(200),
            },
            CommandKind::Position,
        );
        if reduced {
            s.with_reduced_envelope(ReducedEnvelope::new(0.5, 0.5).unwrap())
        } else {
            s
        }
    }

    /// Evidence satisfying every requirement `mode` declares, so the tests
    /// below fail for the one reason each is about.
    fn full_evidence(mode: OperatingMode) -> ModeEntryEvidence {
        let mut e = ModeEntryEvidence::new();
        for p in mode.entry_preconditions() {
            e = e.with_precondition(*p);
        }
        for i in mode.required_interlocks() {
            e = e.with_interlock(*i);
        }
        if let Some(prereq) = mode.prerequisite() {
            e = e.with_qualified(prereq);
        }
        e
    }

    fn analysed_register(robot: &str, mode: OperatingMode) -> HazardRegister {
        let mut r = HazardRegister::initial(robot, mode);
        r.analysis_performed = true;
        for h in &mut r.hazards {
            h.accepted_by = "role:safety-owner".to_owned();
        }
        r
    }

    #[test]
    fn a_hardware_mode_without_a_hazard_register_is_refused() {
        let profile = crate::supervisor::tests::profile();
        let mode = OperatingMode::HwSupported;
        let s = supervisor(&profile, true);
        let request = Activation {
            robot: "test-arm@1.0",
            mode,
            profile: &profile,
            registers: &[],
            evidence: &full_evidence(mode),
            understood_extensions: &[],
        };
        assert_eq!(
            gate(&request, &s),
            Err(ActivationError::Hazard(HazardError::NoRegister))
        );
    }

    #[test]
    fn an_unanalysed_register_is_refused_and_an_analysed_one_admits_the_mode() {
        let profile = crate::supervisor::tests::profile();
        let mode = OperatingMode::HwSupported;
        let s = supervisor(&profile, true);
        let evidence = full_evidence(mode);

        let unanalysed = [HazardRegister::initial("test-arm@1.0", mode)];
        let request = Activation {
            robot: "test-arm@1.0",
            mode,
            profile: &profile,
            registers: &unanalysed,
            evidence: &evidence,
            understood_extensions: &[],
        };
        assert!(matches!(
            gate(&request, &s),
            Err(ActivationError::Hazard(_))
        ));

        let analysed = [analysed_register("test-arm@1.0", mode)];
        let request = Activation {
            robot: "test-arm@1.0",
            mode,
            profile: &profile,
            registers: &analysed,
            evidence: &evidence,
            understood_extensions: &[],
        };
        assert_eq!(gate(&request, &s), Ok(()));
    }

    #[test]
    fn a_mode_requiring_the_reduced_envelope_is_refused_when_none_is_loaded() {
        let profile = crate::supervisor::tests::profile();
        let mode = OperatingMode::HwSupported;
        let registers = [analysed_register("test-arm@1.0", mode)];
        let request = Activation {
            robot: "test-arm@1.0",
            mode,
            profile: &profile,
            registers: &registers,
            evidence: &full_evidence(mode),
            understood_extensions: &[],
        };
        assert!(mode
            .required_interlocks()
            .contains(&Interlock::ReducedEnvelope));
        assert_eq!(
            gate(&request, &supervisor(&profile, false)),
            Err(ActivationError::NoReducedEnvelope { mode })
        );
        assert_eq!(gate(&request, &supervisor(&profile, true)), Ok(()));
    }

    #[test]
    fn missing_mode_evidence_is_reported_before_anything_else() {
        let profile = crate::supervisor::tests::profile();
        let mode = OperatingMode::HwSupported;
        let s = supervisor(&profile, true);
        let request = Activation {
            robot: "test-arm@1.0",
            mode,
            profile: &profile,
            registers: &[],
            evidence: &ModeEntryEvidence::new(),
            understood_extensions: &[],
        };
        // Empty evidence: the first failure is a mode failure, not the
        // missing hazard register, so the operator is told the nearest
        // thing to fix.
        assert!(matches!(gate(&request, &s), Err(ActivationError::Mode(_))));
    }

    /// A simulation mode needs no hazard register — `ready_for` says so —
    /// but it is still gated on its profile and its own mode evidence.
    #[test]
    fn a_simulation_mode_needs_no_register_but_is_still_gated() {
        let profile = crate::supervisor::tests::profile();
        let mode = OperatingMode::SimEval;
        let s = supervisor(&profile, false);
        let request = Activation {
            robot: "test-arm@1.0",
            mode,
            profile: &profile,
            registers: &[],
            evidence: &full_evidence(mode),
            understood_extensions: &[],
        };
        assert_eq!(gate(&request, &s), Ok(()));

        let bare = Activation {
            evidence: &ModeEntryEvidence::new(),
            ..request
        };
        assert!(
            matches!(gate(&bare, &s), Err(ActivationError::Mode(_))),
            "sim-eval declares preconditions of its own"
        );
    }
}
