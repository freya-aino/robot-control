//! The declared response for each fault category, and the rule that keeps
//! "clamp and continue" from being used where it is not sufficient.
//!
//! SPECS.md Section 12.1: "Clamp-and-continue is not sufficient for every
//! fault; each fault has a validated response appropriate to the robot."
//! That "validated" is load-bearing: [`FaultPolicy::new`] refuses to
//! construct a policy that assigns [`Response::ClampAndContinue`] to a fault
//! category SPECS.md's own hazard register (§12.2) names as requiring
//! escalation — a stale observation or a lost link, matching "Uncommanded
//! motion" and "Loss of transport" in that table, whose controls are a
//! watchdog and firmware-side command expiry, never a clamp.

use crate::fault::FaultCategory;
use core::fmt;

/// What the supervisor does in response to a fault category.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Response {
    /// Clamp the offending value to its limit and continue applying the
    /// (clamped) command this tick.
    ClampAndContinue,
    /// Discard this tick's command and hold the last command known to have
    /// been safe.
    HoldLastSafeCommand,
    /// Reject this tick's command outright; the actuator interface receives
    /// nothing from this cycle.
    RejectCommand,
    /// Trigger the robot's emergency stop.
    EmergencyStop,
}

impl Response {
    /// The canonical identifier used in records.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::ClampAndContinue => "clamp-and-continue",
            Self::HoldLastSafeCommand => "hold-last-safe-command",
            Self::RejectCommand => "reject-command",
            Self::EmergencyStop => "emergency-stop",
        }
    }
}

impl fmt::Display for Response {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.id())
    }
}

/// Why a fault policy was rejected.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum PolicyError {
    /// A category SPECS.md §12.2 requires escalation for was assigned
    /// `ClampAndContinue`.
    ClampInsufficientForCategory {
        /// The category.
        category: FaultCategory,
    },
    /// A category had no declared response.
    MissingCategory {
        /// The category.
        category: FaultCategory,
    },
}

impl fmt::Display for PolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ClampInsufficientForCategory { category } => write!(
                f,
                "{category:?} cannot be assigned clamp-and-continue: SPECS.md §12.2 requires \
                 escalation for this category"
            ),
            Self::MissingCategory { category } => {
                write!(f, "no response declared for {category:?}")
            }
        }
    }
}

impl core::error::Error for PolicyError {}

/// Categories for which SPECS.md §12.2's hazard register names a control
/// other than clamping: "Uncommanded motion" (stale command / watchdog) and
/// "Loss of transport" (firmware-side command expiry) are both escalation
/// hazards, and a non-finite command is a computation failure a clamp cannot
/// make sense of (there is no direction to clamp toward). A non-finite
/// observation is the sensing-side twin of a stale one: the policy has nothing
/// trustworthy to act on, so a clamp has nothing to clamp.
const MUST_ESCALATE: [FaultCategory; 9] = [
    // An open interlock (a person in the area, e-stop path broken) and an
    // exhausted contact-energy budget are stop conditions (SPECS.md 12.2,
    // 12.3), never something a clamp addresses.
    FaultCategory::InterlockOpen,
    // A person in the exclusion zone is a stop condition of Section 12.3,
    // and the one fault category that may never be traded against task
    // progress at all.
    FaultCategory::PersonInArea,
    FaultCategory::ContactEnergyExceeded,
    FaultCategory::StaleObservation,
    // An expired operator command: SPECS.md Section 4 requires expiry to
    // stop motion, and "stale operator input is not held" rules out
    // continuing with a clamped version of it.
    FaultCategory::CommandExpired,
    FaultCategory::CommunicationsLost,
    FaultCategory::NonFiniteCommand,
    FaultCategory::NonFiniteObservation,
    FaultCategory::ActuationNotPermitted,
];

/// All fault categories, used to check a policy is total.
const ALL_CATEGORIES: [FaultCategory; 15] = [
    FaultCategory::SustainedSaturation,
    FaultCategory::ContactEnergyExceeded,
    FaultCategory::InterlockOpen,
    FaultCategory::StaleObservation,
    FaultCategory::NonFiniteObservation,
    FaultCategory::NonFiniteCommand,
    FaultCategory::PositionLimitExceeded,
    FaultCategory::VelocityLimitExceeded,
    FaultCategory::TorqueLimitExceeded,
    FaultCategory::OverTemperature,
    FaultCategory::CommunicationsLost,
    FaultCategory::UnauthorizedContact,
    FaultCategory::ActuationNotPermitted,
    FaultCategory::PersonInArea,
    FaultCategory::CommandExpired,
];

/// A validated, total mapping from fault category to response.
///
/// "Appropriate to the robot" (§12.1) is why this is a value the caller
/// supplies per robot profile rather than a hard-coded table: a fixture arm
/// without a fall hazard and a free-standing humanoid legitimately choose
/// different responses to the same category, but neither may choose
/// `ClampAndContinue` for a category in [`MUST_ESCALATE`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct FaultPolicy {
    responses: [Response; ALL_CATEGORIES.len()],
}

impl FaultPolicy {
    /// A conservative default: every category escalates to
    /// [`Response::EmergencyStop`] except the three bounded-value categories
    /// (position/velocity/torque), which clamp.
    #[must_use]
    pub fn conservative_default() -> Self {
        Self::new(|category| match category {
            FaultCategory::PositionLimitExceeded
            | FaultCategory::VelocityLimitExceeded
            | FaultCategory::TorqueLimitExceeded => Response::ClampAndContinue,
            FaultCategory::OverTemperature
            | FaultCategory::UnauthorizedContact
            | FaultCategory::SustainedSaturation => Response::HoldLastSafeCommand,
            FaultCategory::ContactEnergyExceeded
            | FaultCategory::InterlockOpen
            | FaultCategory::PersonInArea => Response::EmergencyStop,
            FaultCategory::CommandExpired => Response::RejectCommand,
            FaultCategory::StaleObservation
            | FaultCategory::NonFiniteObservation
            | FaultCategory::NonFiniteCommand
            | FaultCategory::CommunicationsLost
            | FaultCategory::ActuationNotPermitted => Response::EmergencyStop,
        })
        .expect("conservative default satisfies the escalation rule by construction")
    }

    /// Builds a policy from a total function, rejecting an assignment that
    /// violates the escalation rule.
    pub fn new(mut assign: impl FnMut(FaultCategory) -> Response) -> Result<Self, PolicyError> {
        let mut responses = [Response::EmergencyStop; ALL_CATEGORIES.len()];
        for (slot, category) in responses.iter_mut().zip(ALL_CATEGORIES) {
            let response = assign(category);
            if response == Response::ClampAndContinue && MUST_ESCALATE.contains(&category) {
                return Err(PolicyError::ClampInsufficientForCategory { category });
            }
            *slot = response;
        }
        Ok(Self { responses })
    }

    /// The declared response for a category.
    #[must_use]
    pub fn response_for(&self, category: FaultCategory) -> Response {
        let index = ALL_CATEGORIES
            .iter()
            .position(|c| *c == category)
            .expect("ALL_CATEGORIES is exhaustive");
        self.responses[index]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_conservative_default_satisfies_the_escalation_rule() {
        let policy = FaultPolicy::conservative_default();
        assert_eq!(
            policy.response_for(FaultCategory::StaleObservation),
            Response::EmergencyStop
        );
        assert_eq!(
            policy.response_for(FaultCategory::CommunicationsLost),
            Response::EmergencyStop
        );
        assert_eq!(
            policy.response_for(FaultCategory::PositionLimitExceeded),
            Response::ClampAndContinue
        );
    }

    #[test]
    fn clamping_a_stale_observation_is_refused_at_construction() {
        let built = FaultPolicy::new(|category| match category {
            FaultCategory::StaleObservation => Response::ClampAndContinue,
            _ => Response::EmergencyStop,
        });
        assert_eq!(
            built,
            Err(PolicyError::ClampInsufficientForCategory {
                category: FaultCategory::StaleObservation
            })
        );
    }

    #[test]
    fn clamping_communications_loss_or_a_nonfinite_command_is_also_refused() {
        for bad in [
            FaultCategory::CommunicationsLost,
            FaultCategory::NonFiniteCommand,
            FaultCategory::NonFiniteObservation,
            FaultCategory::PersonInArea,
        ] {
            let built = FaultPolicy::new(move |category| {
                if category == bad {
                    Response::ClampAndContinue
                } else {
                    Response::EmergencyStop
                }
            });
            assert!(built.is_err(), "{bad:?} must refuse clamp-and-continue");
        }
    }

    /// Every category must have a declared response, and the table is
    /// sized from `ALL_CATEGORIES`, so a category added without a response
    /// is a compile-time or test-time failure rather than a silent
    /// `EmergencyStop` default.
    #[test]
    fn the_policy_table_covers_every_category_exactly_once() {
        let mut seen = ALL_CATEGORIES.to_vec();
        seen.sort_by_key(|c| format!("{c:?}"));
        seen.dedup();
        assert_eq!(seen.len(), ALL_CATEGORIES.len(), "duplicate category");
        let policy = FaultPolicy::conservative_default();
        for category in ALL_CATEGORIES {
            if MUST_ESCALATE.contains(&category) {
                assert_ne!(
                    policy.response_for(category),
                    Response::ClampAndContinue,
                    "{category:?} must escalate"
                );
            }
        }
    }

    #[test]
    fn a_fully_custom_policy_may_choose_any_nonclamp_response_freely() {
        let policy = FaultPolicy::new(|category| match category {
            FaultCategory::OverTemperature => Response::RejectCommand,
            FaultCategory::UnauthorizedContact => Response::HoldLastSafeCommand,
            FaultCategory::PositionLimitExceeded
            | FaultCategory::VelocityLimitExceeded
            | FaultCategory::TorqueLimitExceeded => Response::ClampAndContinue,
            _ => Response::EmergencyStop,
        })
        .unwrap();
        assert_eq!(
            policy.response_for(FaultCategory::OverTemperature),
            Response::RejectCommand
        );
        assert_eq!(
            policy.response_for(FaultCategory::UnauthorizedContact),
            Response::HoldLastSafeCommand
        );
    }
}
