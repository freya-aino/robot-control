//! The ordering rule of SPECS.md Section 11.3, enforced rather than
//! described: "a method MUST NOT be scheduled before the methods above it
//! have been measured and found insufficient on the same robot."
//!
//! An [`AdaptationLadder`] holds measurements per robot. Scheduling a
//! method succeeds only when every method above it in [`Method::ORDER`] has
//! a recorded, evidence-backed `insufficient` measurement on that robot.
//! Two methods carry an extra gate the table itself states:
//!
//! - [`Method::SimulationGuidedFineTuning`] updates weights on hardware,
//!   which obligation 7 permits only under Section 4's mode gating *plus a
//!   separate decision*; scheduling it needs a [`HardwareUpdateDecision`].
//! - [`Method::MultiSimulatorRandomization`] needs a second qualified
//!   simulator, which Section 9.1 does not grant; it is refused outright
//!   until a decision record grants one.
//!
//! A third gate comes from Section 11.1's numbered transfer path rather
//! than from Section 11.3's table. Step 7 is "collect targeted evidence of
//! model mismatch" and step 8 is "update the simulator or train a bounded
//! adapter offline": the two methods that *are* step 8 —
//! [`Method::SimulatorCorrection`] and [`Method::BoundedResidual`] — may
//! therefore not be scheduled until step 7 has produced evidence about this
//! robot, and evidence that is not
//! [`crate::mismatch::EvidenceClass::AgainstHardware`] does not license
//! them, because a residual measured against recorded simulation is model
//! error against logged data and says nothing about the robot the method
//! would be deployed on. See [`Method::requires_mismatch_evidence`].

use core::fmt;

use crate::mismatch::{EvidenceClass, MismatchEvidence};

/// The rows of SPECS.md Section 11.3, in their binding order.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Method {
    /// Row 1.
    SystemIdentification,
    /// Row 2.
    HistoryConditioned,
    /// Row 3.
    SimulatorCorrection,
    /// Row 4.
    BoundedResidual,
    /// Row 5.
    SmallAdapterFineTuning,
    /// Row 6.
    TwoPhaseLatent,
    /// Row 7.
    SimulationGuidedFineTuning,
    /// Row 8.
    RetrievalConditioned,
    /// Row 9.
    CrossEmbodiment,
    /// Row 10.
    MultiSimulatorRandomization,
}

impl Method {
    /// Every method, by increasing hardware exposure.
    pub const ORDER: [Self; 10] = [
        Self::SystemIdentification,
        Self::HistoryConditioned,
        Self::SimulatorCorrection,
        Self::BoundedResidual,
        Self::SmallAdapterFineTuning,
        Self::TwoPhaseLatent,
        Self::SimulationGuidedFineTuning,
        Self::RetrievalConditioned,
        Self::CrossEmbodiment,
        Self::MultiSimulatorRandomization,
    ];

    /// Position in [`Method::ORDER`].
    #[must_use]
    pub fn rank(self) -> usize {
        Self::ORDER.iter().position(|m| *m == self).expect("listed")
    }

    /// Whether this method is step 8 of SPECS.md Section 11.1's transfer
    /// path, and so may only be scheduled on the evidence of step 7.
    ///
    /// Step 8 is "update the simulator or train a bounded adapter offline".
    /// Simulator correction is the first branch — Section 11.3 row 3 is a
    /// model "explaining real-vs-sim transition mismatch", which is the
    /// step-7 evidence by definition — and the bounded robot-side residual
    /// is the second. The rows below that (small-adapter fine-tuning,
    /// retrieval, cross-embodiment) are not held behind this gate here:
    /// they carry obligation 5's held-out evaluation, which is a different
    /// requirement, and reading them into step 8 would be this module
    /// inventing a rule the specification does not state.
    #[must_use]
    pub const fn requires_mismatch_evidence(self) -> bool {
        matches!(self, Self::SimulatorCorrection | Self::BoundedResidual)
    }

    /// Stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::SystemIdentification => "system-identification",
            Self::HistoryConditioned => "history-conditioned",
            Self::SimulatorCorrection => "simulator-correction",
            Self::BoundedResidual => "bounded-residual",
            Self::SmallAdapterFineTuning => "small-adapter-fine-tuning",
            Self::TwoPhaseLatent => "two-phase-latent",
            Self::SimulationGuidedFineTuning => "simulation-guided-fine-tuning",
            Self::RetrievalConditioned => "retrieval-conditioned",
            Self::CrossEmbodiment => "cross-embodiment",
            Self::MultiSimulatorRandomization => "multi-simulator-randomization",
        }
    }
}

/// A measured outcome of one method on one robot.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Measurement {
    /// The method.
    pub method: Method,
    /// The robot (profile name and version).
    pub robot: String,
    /// Whether the method was found sufficient.
    pub sufficient: bool,
    /// Where the evidence is (a run directory, a report content ID).
    pub evidence: String,
}

/// The separate decision obligation 7 requires before on-hardware weight
/// updates.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct HardwareUpdateDecision {
    /// The decision record (an ADR path or ID).
    pub record: String,
}

/// A step-7 collection run, as the ladder keeps it.
///
/// The ladder stores the summary rather than the episodes: it needs the
/// hypothesis the run tested, the model it tested, the class of evidence it
/// produced and how many episodes the declared conditions retained. The
/// episodes themselves belong in the run directory the
/// [`crate::mismatch::MismatchEvidence::to_toml`] rendering goes to.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MismatchFinding {
    /// The robot the evidence is about (profile name and version).
    pub robot: String,
    /// The hypothesis the run was declared against.
    pub hypothesis: String,
    /// `model@revision` of the model under test.
    pub model: String,
    /// What the run's weakest record lets it support.
    pub class: EvidenceClass,
    /// Episodes a declared condition retained.
    pub triggered: usize,
}

/// Why a method may not be scheduled.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum LadderError {
    /// A method above has no insufficiency measurement on this robot.
    NotMeasuredInsufficient {
        /// The blocking method.
        blocking: Method,
    },
    /// A measurement had no evidence reference.
    NoEvidence,
    /// A measurement or finding named no robot.
    NoRobot,
    /// Step 8 was scheduled before step 7 collected anything on this robot.
    NoMismatchEvidence {
        /// The method that needs it.
        method: Method,
    },
    /// Step 7 collected evidence on this robot, but none of it is against
    /// hardware, so it does not license step 8.
    MismatchEvidenceIsNotHardware {
        /// The strongest class recorded on this robot.
        best: EvidenceClass,
    },
    /// On-hardware updates need a separate decision.
    NeedsHardwareDecision,
    /// Section 9.1 grants no second simulator.
    NoSecondSimulator,
    /// A method already found sufficient makes the later one unneeded.
    AlreadySufficient {
        /// The sufficient method.
        by: Method,
    },
}

impl fmt::Display for LadderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotMeasuredInsufficient { blocking } => write!(
                f,
                "{} has not been measured and found insufficient on this robot",
                blocking.name()
            ),
            Self::NoEvidence => f.write_str("a measurement needs an evidence reference"),
            Self::NoRobot => f.write_str("a measurement or finding needs a robot"),
            Self::NoMismatchEvidence { method } => write!(
                f,
                "{} needs targeted model-mismatch evidence on this robot first (SPECS.md 11.1 step 7)",
                method.name()
            ),
            Self::MismatchEvidenceIsNotHardware { best } => write!(
                f,
                "the strongest mismatch evidence on this robot is {}, which is not evidence of mismatch with the robot (SPECS.md 11.1 step 7)",
                best.name()
            ),
            Self::NeedsHardwareDecision => f.write_str(
                "on-hardware weight updates need a separate decision record (SPECS.md 11.3 item 7)",
            ),
            Self::NoSecondSimulator => f.write_str(
                "multi-simulator randomization needs a second qualified simulator (SPECS.md 9.1)",
            ),
            Self::AlreadySufficient { by } => {
                write!(f, "{} was already found sufficient", by.name())
            }
        }
    }
}

impl core::error::Error for LadderError {}

/// Measurements, and the gate over them.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct AdaptationLadder {
    measurements: Vec<Measurement>,
    findings: Vec<MismatchFinding>,
}

impl AdaptationLadder {
    /// An empty ladder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a measurement. A later measurement of the same method on the
    /// same robot supersedes an earlier one.
    pub fn record(&mut self, m: Measurement) -> Result<(), LadderError> {
        if m.evidence.trim().is_empty() {
            return Err(LadderError::NoEvidence);
        }
        if m.robot.trim().is_empty() {
            return Err(LadderError::NoRobot);
        }
        self.measurements
            .retain(|x| !(x.method == m.method && x.robot == m.robot));
        self.measurements.push(m);
        Ok(())
    }

    /// Records the outcome of one step-7 collection run against a robot.
    ///
    /// The run has already refused everything it can refuse —
    /// [`crate::mismatch::MismatchCollection::declare`] and `finish` are
    /// what guarantee a named hypothesis, a model identity, uncertainty on
    /// every residual and a condition that actually fired — so the ladder
    /// only needs the robot it is about.
    pub fn record_mismatch(
        &mut self,
        robot: &str,
        evidence: &MismatchEvidence,
    ) -> Result<(), LadderError> {
        if robot.trim().is_empty() {
            return Err(LadderError::NoRobot);
        }
        self.findings.push(MismatchFinding {
            robot: robot.trim().into(),
            hypothesis: evidence.hypothesis.clone(),
            model: evidence.model.label(),
            class: evidence.class(),
            triggered: evidence.records.len(),
        });
        Ok(())
    }

    /// Every step-7 finding recorded for `robot`.
    #[must_use]
    pub fn mismatch_findings(&self, robot: &str) -> Vec<&MismatchFinding> {
        self.findings.iter().filter(|f| f.robot == robot).collect()
    }

    /// The strongest class of mismatch evidence recorded for `robot`.
    ///
    /// Strongest across runs, where [`MismatchEvidence::class`] is the
    /// weakest within one run: a single run is worth what its weakest
    /// record is worth, and a robot is licensed by the best run anyone
    /// completed on it.
    #[must_use]
    pub fn best_mismatch_class(&self, robot: &str) -> Option<EvidenceClass> {
        self.findings
            .iter()
            .filter(|f| f.robot == robot)
            .map(|f| f.class)
            .max()
    }

    /// Whether `method` may be scheduled on `robot`.
    pub fn may_schedule(
        &self,
        method: Method,
        robot: &str,
        decision: Option<&HardwareUpdateDecision>,
    ) -> Result<(), LadderError> {
        if method == Method::MultiSimulatorRandomization {
            return Err(LadderError::NoSecondSimulator);
        }
        for above in &Method::ORDER[..method.rank()] {
            match self
                .measurements
                .iter()
                .find(|m| m.method == *above && m.robot == robot)
            {
                Some(m) if m.sufficient => {
                    return Err(LadderError::AlreadySufficient { by: *above })
                }
                Some(_) => {}
                None => return Err(LadderError::NotMeasuredInsufficient { blocking: *above }),
            }
        }
        if method == Method::SimulationGuidedFineTuning
            && decision.is_none_or(|d| d.record.trim().is_empty())
        {
            return Err(LadderError::NeedsHardwareDecision);
        }
        if method.requires_mismatch_evidence() {
            match self.best_mismatch_class(robot) {
                None => return Err(LadderError::NoMismatchEvidence { method }),
                Some(best) if !best.is_hardware() => {
                    return Err(LadderError::MismatchEvidenceIsNotHardware { best })
                }
                Some(_) => {}
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mismatch::{
        Candidate, CollectionPlan, Comparison, MeasuredAgainst, MismatchCollection, ModelIdentity,
        TriggerCondition,
    };
    use robot_types::mode::OperatingMode;

    fn insufficient(method: Method) -> Measurement {
        Measurement {
            method,
            robot: "g1@1.0".into(),
            sufficient: false,
            evidence: "runs/2026-11-13/report.toml".into(),
        }
    }

    #[test]
    fn system_identification_is_always_schedulable_and_the_rest_wait() {
        let ladder = AdaptationLadder::new();
        assert!(ladder
            .may_schedule(Method::SystemIdentification, "g1@1.0", None)
            .is_ok());
        assert_eq!(
            ladder.may_schedule(Method::HistoryConditioned, "g1@1.0", None),
            Err(LadderError::NotMeasuredInsufficient {
                blocking: Method::SystemIdentification
            })
        );
    }

    #[test]
    fn insufficiency_unlocks_the_next_row_only_on_the_same_robot() {
        let mut ladder = AdaptationLadder::new();
        ladder
            .record(insufficient(Method::SystemIdentification))
            .unwrap();
        assert!(ladder
            .may_schedule(Method::HistoryConditioned, "g1@1.0", None)
            .is_ok());
        assert!(ladder
            .may_schedule(Method::HistoryConditioned, "other@1.0", None)
            .is_err());
        assert!(ladder
            .may_schedule(Method::SimulatorCorrection, "g1@1.0", None)
            .is_err());
    }

    #[test]
    fn a_sufficient_method_closes_the_ladder_below_it() {
        let mut ladder = AdaptationLadder::new();
        ladder
            .record(Measurement {
                sufficient: true,
                ..insufficient(Method::SystemIdentification)
            })
            .unwrap();
        assert_eq!(
            ladder.may_schedule(Method::HistoryConditioned, "g1@1.0", None),
            Err(LadderError::AlreadySufficient {
                by: Method::SystemIdentification
            })
        );
    }

    #[test]
    fn hardware_updates_need_a_decision_and_a_second_simulator_is_never_granted() {
        let mut ladder = AdaptationLadder::new();
        for m in &Method::ORDER[..6] {
            ladder.record(insufficient(*m)).unwrap();
        }
        assert_eq!(
            ladder.may_schedule(Method::SimulationGuidedFineTuning, "g1@1.0", None),
            Err(LadderError::NeedsHardwareDecision)
        );
        let decision = HardwareUpdateDecision {
            record: "docs/decisions/00xx".into(),
        };
        assert!(ladder
            .may_schedule(
                Method::SimulationGuidedFineTuning,
                "g1@1.0",
                Some(&decision)
            )
            .is_ok());
        assert_eq!(
            ladder.may_schedule(
                Method::MultiSimulatorRandomization,
                "g1@1.0",
                Some(&decision)
            ),
            Err(LadderError::NoSecondSimulator)
        );
    }

    #[test]
    fn a_measurement_without_evidence_or_a_robot_is_refused() {
        let mut ladder = AdaptationLadder::new();
        let mut m = insufficient(Method::SystemIdentification);
        m.evidence = " ".into();
        assert_eq!(ladder.record(m), Err(LadderError::NoEvidence));
        let mut m = insufficient(Method::SystemIdentification);
        m.robot = "  ".into();
        assert_eq!(ladder.record(m), Err(LadderError::NoRobot));
    }

    /// Step 7's evidence, collected under `mode`, for the step-8 gate tests.
    fn mismatch_evidence(mode: OperatingMode) -> MismatchEvidence {
        let conditions = [("torque_fraction", 0.99)];
        let mut run = MismatchCollection::declare(CollectionPlan {
            hypothesis: "the knee's viscous damping is underestimated".into(),
            model: ModelIdentity::new("robot-sim/g1", "sha256:aaa").expect("named"),
            triggers: vec![TriggerCondition {
                name: "knee-saturation".into(),
                signal: "torque_fraction".into(),
                comparison: Comparison::Above(0.95),
            }],
            background_every: 8,
        })
        .expect("a declared plan");
        run.offer(
            &Candidate {
                quantity: "knee_torque",
                predicted: 10.0,
                measured: 12.0,
                uncertainty: 0.5,
                conditions: &conditions,
            },
            &MeasuredAgainst::RecordedEpisode {
                episode: "ep-0007".into(),
                recorded_under: mode,
            },
        )
        .expect("a triggered episode");
        run.finish().expect("a closed run")
    }

    /// Rows 1 and 2 recorded insufficient, so only the step-8 gate is left.
    fn ladder_at_step_eight() -> AdaptationLadder {
        let mut ladder = AdaptationLadder::new();
        for m in &Method::ORDER[..2] {
            ladder.record(insufficient(*m)).unwrap();
        }
        ladder
    }

    #[test]
    fn step_eight_is_refused_until_step_seven_has_collected_on_this_robot() {
        let ladder = ladder_at_step_eight();
        assert_eq!(
            ladder.may_schedule(Method::SimulatorCorrection, "g1@1.0", None),
            Err(LadderError::NoMismatchEvidence {
                method: Method::SimulatorCorrection
            })
        );
        assert!(Method::BoundedResidual.requires_mismatch_evidence());
        assert!(!Method::HistoryConditioned.requires_mismatch_evidence());
    }

    #[test]
    fn mismatch_evidence_against_recorded_simulation_does_not_license_step_eight() {
        let mut ladder = ladder_at_step_eight();
        ladder
            .record_mismatch("g1@1.0", &mismatch_evidence(OperatingMode::SimEval))
            .unwrap();
        assert_eq!(
            ladder.may_schedule(Method::SimulatorCorrection, "g1@1.0", None),
            Err(LadderError::MismatchEvidenceIsNotHardware {
                best: EvidenceClass::AgainstRecordedSimulation
            })
        );
        assert_eq!(ladder.mismatch_findings("g1@1.0").len(), 1);
        assert_eq!(ladder.mismatch_findings("other@1.0").len(), 0);
    }

    #[test]
    fn hardware_mismatch_evidence_licenses_step_eight_on_that_robot_alone() {
        let mut ladder = ladder_at_step_eight();
        ladder
            .record_mismatch("g1@1.0", &mismatch_evidence(OperatingMode::HwSupported))
            .unwrap();
        assert!(ladder
            .may_schedule(Method::SimulatorCorrection, "g1@1.0", None)
            .is_ok());
        assert_eq!(
            ladder.best_mismatch_class("g1@1.0"),
            Some(EvidenceClass::AgainstHardware)
        );
        // The same evidence says nothing about another robot, and the rung
        // ordering still comes first there.
        assert_eq!(
            ladder.may_schedule(Method::SimulatorCorrection, "other@1.0", None),
            Err(LadderError::NotMeasuredInsufficient {
                blocking: Method::SystemIdentification
            })
        );
        assert_eq!(ladder.best_mismatch_class("other@1.0"), None);
    }

    #[test]
    fn a_finding_without_a_robot_is_refused() {
        let mut ladder = AdaptationLadder::new();
        assert_eq!(
            ladder.record_mismatch("  ", &mismatch_evidence(OperatingMode::SimEval)),
            Err(LadderError::NoRobot)
        );
    }
}
