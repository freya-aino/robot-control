//! Step 7 of the default transfer path of SPECS.md Section 11.1: "Collect
//! targeted evidence of model mismatch."
//!
//! *Targeted* is the whole of it. Section 11.3's closing paragraph says to
//! "use event-triggered logging of uncertainty, slip, saturation, tracking
//! error and contact anomalies, plus representative successful background
//! samples", because that "avoids retaining every high-rate stream while
//! limiting failure-selection bias". So a collection run here is declared
//! before it starts: a named hypothesis about where one identified model is
//! wrong, the identity of that model, the conditions whose firing retains
//! an episode, and the interval at which an ordinary non-firing sample is
//! kept as background. A run that declares nothing is refused; so is a run
//! whose declared condition never fired, because it probed nothing.
//!
//! The part that is easy to get wrong, and is therefore typed rather than
//! documented: a residual is only evidence of mismatch *with something*.
//! [`MeasuredAgainst`] names that something, [`EvidenceClass`] says what the
//! resulting record can carry, and [`MismatchRecord::cannot_support`] states
//! it in words that travel with the record. A residual computed against the
//! same model that produced the prediction is self-consistency and nothing
//! else. A residual against a deliberately different model says the
//! prediction is sensitive to a modelling choice, not that reality
//! disagrees. Only a residual against data recorded on a physical robot is
//! evidence of mismatch with reality, and as of this writing no robot has
//! been commissioned (open question C-02), so every run this crate has
//! actually performed is in one of the first three classes.
//!
//! Provenance is declared by the caller and cannot be verified from here.
//! This module refuses a *declared* simulation source dressed up as
//! hardware evidence — a variant model that is the model under test, a
//! replay whose original capture mode is unnamed — and it degrades a whole
//! evidence set to the weakest class any of its records carries. It cannot
//! detect a caller that simply lies about the mode.

use robot_artifacts::toml::{self, Table, Value};
use robot_types::mode::OperatingMode;

use core::fmt;

/// The identity of a model being tested: what it is, and which revision.
///
/// Section 11.1's step 7 is evidence about *one* model. A record without
/// this is a residual nobody can act on, which is why
/// [`MismatchCollection::declare`] refuses it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ModelIdentity {
    /// What the model is (a simulator and robot, a fitted joint model).
    pub model: String,
    /// Which revision: a content ID, a run directory, a profile version.
    pub revision: String,
}

impl ModelIdentity {
    /// A model identity, or `None` if either half is blank.
    #[must_use]
    pub fn new(model: &str, revision: &str) -> Option<Self> {
        (!model.trim().is_empty() && !revision.trim().is_empty()).then(|| Self {
            model: model.trim().into(),
            revision: revision.trim().into(),
        })
    }

    /// `model@revision`, for a record or a report line.
    #[must_use]
    pub fn label(&self) -> String {
        format!("{}@{}", self.model, self.revision)
    }
}

/// What the measured value was measured against.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum MeasuredAgainst {
    /// The same model that produced the prediction, re-run. This is a
    /// self-consistency check: determinism, integration-step sensitivity,
    /// an implementation refactor. It is not mismatch evidence.
    SameModel,
    /// A deliberately different model or parameterization.
    VariantModel {
        /// The other model.
        variant: ModelIdentity,
    },
    /// Data recorded in a prior episode, with the mode that episode was
    /// *physically produced* under.
    RecordedEpisode {
        /// Episode content ID or run path.
        episode: String,
        /// The mode the data was produced under. [`OperatingMode::OfflineReplay`]
        /// is refused here: a replay reproduces data captured somewhere
        /// else, and that somewhere else is what determines whether this is
        /// hardware evidence.
        recorded_under: OperatingMode,
    },
}

/// What a record's provenance lets it support.
///
/// The variants are ordered by increasing strength, and
/// [`MismatchEvidence::class`] reports the weakest one in a set: one
/// simulated record in an otherwise hardware set makes the set's claim the
/// simulated one.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum EvidenceClass {
    /// A residual against the model that produced the prediction.
    SelfConsistency,
    /// Two models disagree. Evidence about modelling sensitivity.
    ModelDisagreement,
    /// The model disagrees with data recorded in simulation. Real model
    /// error against logged data, and no statement about any robot.
    AgainstRecordedSimulation,
    /// The model disagrees with data recorded on a physical robot. The only
    /// class that evidences mismatch with reality, and the only one
    /// SPECS.md Section 11.1 step 7 licenses step 8 on.
    AgainstHardware,
}

impl EvidenceClass {
    /// Stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::SelfConsistency => "self-consistency",
            Self::ModelDisagreement => "model-disagreement",
            Self::AgainstRecordedSimulation => "against-recorded-simulation",
            Self::AgainstHardware => "against-hardware",
        }
    }

    /// What a record of this class cannot be used to claim.
    #[must_use]
    pub const fn cannot_support(self) -> &'static str {
        match self {
            Self::SelfConsistency => {
                "nothing about model error: the prediction and the measurement come from the same model"
            }
            Self::ModelDisagreement => {
                "nothing about reality: two models disagreeing says the prediction is sensitive to a modelling choice"
            }
            Self::AgainstRecordedSimulation => {
                "nothing about a physical robot: the reference data was produced in simulation"
            }
            Self::AgainstHardware => {
                "nothing outside the recorded conditions, the measured robot and this model revision"
            }
        }
    }

    /// Whether this class evidences mismatch with a physical robot.
    #[must_use]
    pub const fn is_hardware(self) -> bool {
        matches!(self, Self::AgainstHardware)
    }
}

impl MeasuredAgainst {
    /// The class this provenance yields, or the reason it is unusable.
    fn classify(&self, under_test: &ModelIdentity) -> Result<EvidenceClass, MismatchError> {
        match self {
            Self::SameModel => Ok(EvidenceClass::SelfConsistency),
            Self::VariantModel { variant } => {
                if variant.model.trim().is_empty() || variant.revision.trim().is_empty() {
                    return Err(MismatchError::NoModelIdentity { role: "variant" });
                }
                if variant == under_test {
                    return Err(MismatchError::VariantIsTheModelUnderTest {
                        model: under_test.label(),
                    });
                }
                Ok(EvidenceClass::ModelDisagreement)
            }
            Self::RecordedEpisode {
                episode,
                recorded_under,
            } => {
                if episode.trim().is_empty() {
                    return Err(MismatchError::NoEpisodeIdentity);
                }
                match recorded_under {
                    OperatingMode::OfflineReplay => Err(MismatchError::ReplayIsNotASourceMode),
                    OperatingMode::SimTrain | OperatingMode::SimEval => {
                        Ok(EvidenceClass::AgainstRecordedSimulation)
                    }
                    OperatingMode::HwShadow
                    | OperatingMode::HwSupported
                    | OperatingMode::HwFreestandingNoncontact
                    | OperatingMode::HwContact => Ok(EvidenceClass::AgainstHardware),
                }
            }
        }
    }
}

/// How a declared condition compares its signal against its threshold.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Comparison {
    /// Fires when the signal exceeds the threshold.
    Above(f64),
    /// Fires when the signal falls below the threshold.
    Below(f64),
    /// Fires when the signal's magnitude exceeds the threshold — tracking
    /// error and residual signals, where the sign carries no information
    /// about whether the event happened.
    MagnitudeAbove(f64),
}

impl Comparison {
    fn threshold(self) -> f64 {
        match self {
            Self::Above(t) | Self::Below(t) | Self::MagnitudeAbove(t) => t,
        }
    }

    fn holds(self, value: f64) -> bool {
        match self {
            Self::Above(t) => value > t,
            Self::Below(t) => value < t,
            Self::MagnitudeAbove(t) => value.abs() > t,
        }
    }
}

/// One declared trigger: the event whose occurrence retains an episode.
///
/// Section 11.3's closing paragraph names the signals worth triggering on —
/// "uncertainty, slip, saturation, tracking error and contact anomalies" —
/// and this is one of them, written as data so that a run's retention rule
/// can be read off its plan instead of its collection code.
#[derive(Clone, PartialEq, Debug)]
pub struct TriggerCondition {
    /// Name of the condition, recorded on every episode it retains.
    pub name: String,
    /// The signal it reads, by the name the candidate's conditions use.
    pub signal: String,
    /// The comparison that makes it fire.
    pub comparison: Comparison,
}

impl TriggerCondition {
    /// Whether this condition fires on `conditions`.
    ///
    /// A signal this trigger names and the candidate does not carry is
    /// refused: silently not firing would turn a wiring mistake into an
    /// empty, clean-looking collection run.
    pub fn fires(&self, conditions: &[(&str, f64)]) -> Result<bool, MismatchError> {
        let Some((_, value)) = conditions.iter().find(|(n, _)| *n == self.signal.as_str()) else {
            return Err(MismatchError::SignalMissing {
                trigger: self.name.clone(),
                signal: self.signal.clone(),
            });
        };
        if !value.is_finite() {
            return Err(MismatchError::SignalNotFinite {
                trigger: self.name.clone(),
                signal: self.signal.clone(),
            });
        }
        Ok(self.comparison.holds(*value))
    }
}

/// A candidate sample offered to a collection run.
#[derive(Clone, Copy, Debug)]
pub struct Candidate<'a> {
    /// What was predicted, by name (a joint torque, a contact impulse).
    pub quantity: &'a str,
    /// The model's prediction, in the quantity's units.
    pub predicted: f64,
    /// The measured value, in the same units.
    pub measured: f64,
    /// One standard deviation of the *measurement*, in the same units.
    /// Required and strictly positive: a residual with no uncertainty
    /// cannot be told apart from noise, so it is not evidence.
    pub uncertainty: f64,
    /// The named conditions the sample was taken under. Triggers read
    /// these, and the retained record keeps all of them, because
    /// "under which conditions" is half of what makes the evidence usable.
    pub conditions: &'a [(&'a str, f64)],
}

/// One retained mismatch episode.
#[derive(Clone, PartialEq, Debug)]
pub struct MismatchRecord {
    /// The named hypothesis this run was collected against.
    pub hypothesis: String,
    /// The model under test.
    pub model: ModelIdentity,
    /// What was predicted.
    pub quantity: String,
    /// The prediction.
    pub predicted: f64,
    /// The measurement.
    pub measured: f64,
    /// One standard deviation of the measurement.
    pub uncertainty: f64,
    /// The conditions the sample was taken under.
    pub conditions: Vec<(String, f64)>,
    /// What the measurement was measured against.
    pub measured_against: MeasuredAgainst,
    /// The declared condition that retained this episode, or `None` for a
    /// background sample.
    pub trigger: Option<String>,
    /// What this record's provenance lets it support.
    pub class: EvidenceClass,
}

impl MismatchRecord {
    /// Measured minus predicted.
    #[must_use]
    pub fn residual(&self) -> f64 {
        self.measured - self.predicted
    }

    /// The residual in standard deviations of the measurement. This, not
    /// the raw residual, is what says whether the model and the data
    /// disagree by more than the measurement can resolve.
    #[must_use]
    pub fn standardized_residual(&self) -> f64 {
        self.residual() / self.uncertainty
    }

    /// What this record cannot be used to claim.
    #[must_use]
    pub fn cannot_support(&self) -> &'static str {
        self.class.cannot_support()
    }
}

/// Why a mismatch record or collection run was refused.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum MismatchError {
    /// The run declared no hypothesis to test.
    UnnamedHypothesis,
    /// A model identity was missing or blank.
    NoModelIdentity {
        /// Which model: `"under-test"` or `"variant"`.
        role: &'static str,
    },
    /// The run declared no trigger conditions, so it would collect
    /// continuously or not at all.
    NoDeclaredConditions,
    /// A declared condition has no name, so an episode it retained could
    /// not say what retained it.
    UnnamedCondition,
    /// Two declared conditions share a name.
    DuplicateCondition {
        /// The repeated name.
        name: String,
    },
    /// A condition's threshold is not a finite number.
    ThresholdNotFinite {
        /// The condition.
        trigger: String,
    },
    /// No background-sample interval was declared.
    NoBackgroundSampling,
    /// A condition names a signal the candidate does not carry.
    SignalMissing {
        /// The condition.
        trigger: String,
        /// The signal it reads.
        signal: String,
    },
    /// A signal a condition reads is not a finite number.
    SignalNotFinite {
        /// The condition.
        trigger: String,
        /// The signal it reads.
        signal: String,
    },
    /// A residual with no usable uncertainty.
    ResidualWithoutUncertainty {
        /// The predicted quantity.
        quantity: String,
    },
    /// A prediction or measurement is not a finite number.
    ValueNotFinite {
        /// The predicted quantity.
        quantity: String,
    },
    /// A "variant" model is the model under test, which would dress a
    /// self-consistency residual as a disagreement.
    VariantIsTheModelUnderTest {
        /// The model under test.
        model: String,
    },
    /// A recorded episode without an identity.
    NoEpisodeIdentity,
    /// A replayed episode names replay as its source mode.
    ReplayIsNotASourceMode,
    /// A declared condition never fired over the whole run.
    ConditionNeverFired {
        /// The condition.
        trigger: String,
    },
    /// The run retained no triggered episode.
    NoEpisodesCollected,
}

impl fmt::Display for MismatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnnamedHypothesis => f.write_str(
                "a mismatch collection run needs a named hypothesis (SPECS.md 11.1 step 7)",
            ),
            Self::NoModelIdentity { role } => {
                write!(f, "the {role} model needs a name and a revision")
            }
            Self::NoDeclaredConditions => f.write_str(
                "a mismatch collection run needs at least one declared trigger condition (SPECS.md 11.3)",
            ),
            Self::UnnamedCondition => f.write_str("a declared trigger condition needs a name"),
            Self::DuplicateCondition { name } => {
                write!(f, "two declared conditions are both named {name}")
            }
            Self::ThresholdNotFinite { trigger } => {
                write!(f, "condition {trigger} has a non-finite threshold")
            }
            Self::NoBackgroundSampling => f.write_str(
                "a run needs a background-sample interval of at least 1 (SPECS.md 11.3: representative successful background samples)",
            ),
            Self::SignalMissing { trigger, signal } => {
                write!(f, "condition {trigger} reads signal {signal}, which the candidate does not carry")
            }
            Self::SignalNotFinite { trigger, signal } => {
                write!(f, "condition {trigger} read a non-finite value for signal {signal}")
            }
            Self::ResidualWithoutUncertainty { quantity } => write!(
                f,
                "the residual for {quantity} has no finite positive measurement uncertainty"
            ),
            Self::ValueNotFinite { quantity } => {
                write!(f, "the prediction or measurement for {quantity} is not finite")
            }
            Self::VariantIsTheModelUnderTest { model } => write!(
                f,
                "the variant model is {model}, the model under test: that residual is self-consistency, not disagreement"
            ),
            Self::NoEpisodeIdentity => f.write_str("a recorded episode needs an identity"),
            Self::ReplayIsNotASourceMode => f.write_str(
                "offline replay is not a source mode: name the mode the replayed data was captured under",
            ),
            Self::ConditionNeverFired { trigger } => write!(
                f,
                "condition {trigger} never fired, so this run collected no evidence about it"
            ),
            Self::NoEpisodesCollected => {
                f.write_str("no declared condition fired, so the run retained no episode")
            }
        }
    }
}

impl core::error::Error for MismatchError {}

/// What a run declares before it collects anything.
#[derive(Clone, PartialEq, Debug)]
pub struct CollectionPlan {
    /// The hypothesis under test, in words: where this model is believed to
    /// be wrong, and what would show it.
    pub hypothesis: String,
    /// The model the hypothesis is about.
    pub model: ModelIdentity,
    /// The conditions whose firing retains an episode.
    pub triggers: Vec<TriggerCondition>,
    /// Keep every `background_every`-th non-firing candidate, so the
    /// retained set is not only failures (Section 11.3: "plus
    /// representative successful background samples... limiting
    /// failure-selection bias").
    pub background_every: usize,
}

/// What happened to one offered candidate.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Offered {
    /// Retained because a declared condition fired.
    Collected {
        /// The condition that fired first, in declaration order.
        trigger: String,
    },
    /// Retained as a representative background sample.
    Background,
    /// Not retained.
    Passed,
}

/// A declared, running collection of targeted mismatch episodes.
#[derive(Clone, PartialEq, Debug)]
pub struct MismatchCollection {
    plan: CollectionPlan,
    fire_counts: Vec<u64>,
    records: Vec<MismatchRecord>,
    background: Vec<MismatchRecord>,
    offered: u64,
    passed_since_background: usize,
}

impl MismatchCollection {
    /// Opens a run, refusing a plan that could not produce evidence.
    pub fn declare(plan: CollectionPlan) -> Result<Self, MismatchError> {
        if plan.hypothesis.trim().is_empty() {
            return Err(MismatchError::UnnamedHypothesis);
        }
        if plan.model.model.trim().is_empty() || plan.model.revision.trim().is_empty() {
            return Err(MismatchError::NoModelIdentity { role: "under-test" });
        }
        if plan.triggers.is_empty() {
            return Err(MismatchError::NoDeclaredConditions);
        }
        if plan.background_every == 0 {
            return Err(MismatchError::NoBackgroundSampling);
        }
        for (i, t) in plan.triggers.iter().enumerate() {
            if t.name.trim().is_empty() {
                return Err(MismatchError::UnnamedCondition);
            }
            if !t.comparison.threshold().is_finite() {
                return Err(MismatchError::ThresholdNotFinite {
                    trigger: t.name.clone(),
                });
            }
            if plan.triggers[..i].iter().any(|o| o.name == t.name) {
                return Err(MismatchError::DuplicateCondition {
                    name: t.name.clone(),
                });
            }
        }
        let fire_counts = vec![0; plan.triggers.len()];
        Ok(Self {
            plan,
            fire_counts,
            records: Vec::new(),
            background: Vec::new(),
            offered: 0,
            passed_since_background: 0,
        })
    }

    /// Offers one candidate. It is retained when a declared condition fires,
    /// at the declared background interval otherwise, and discarded in
    /// between — the event-triggered logging of Section 11.3 rather than a
    /// high-rate stream.
    pub fn offer(
        &mut self,
        candidate: &Candidate<'_>,
        measured_against: &MeasuredAgainst,
    ) -> Result<Offered, MismatchError> {
        if !candidate.uncertainty.is_finite() || candidate.uncertainty <= 0.0 {
            return Err(MismatchError::ResidualWithoutUncertainty {
                quantity: candidate.quantity.into(),
            });
        }
        if !candidate.predicted.is_finite() || !candidate.measured.is_finite() {
            return Err(MismatchError::ValueNotFinite {
                quantity: candidate.quantity.into(),
            });
        }
        let class = measured_against.classify(&self.plan.model)?;

        let mut fired: Option<usize> = None;
        for (i, t) in self.plan.triggers.iter().enumerate() {
            if t.fires(candidate.conditions)? && fired.is_none() {
                fired = Some(i);
            }
        }

        self.offered += 1;
        match fired {
            Some(i) => {
                self.fire_counts[i] += 1;
                let name = self.plan.triggers[i].name.clone();
                let record = self.record(candidate, measured_against, class, Some(name.clone()));
                self.records.push(record);
                Ok(Offered::Collected { trigger: name })
            }
            None => {
                self.passed_since_background += 1;
                if self.passed_since_background >= self.plan.background_every {
                    self.passed_since_background = 0;
                    let record = self.record(candidate, measured_against, class, None);
                    self.background.push(record);
                    Ok(Offered::Background)
                } else {
                    Ok(Offered::Passed)
                }
            }
        }
    }

    fn record(
        &self,
        candidate: &Candidate<'_>,
        measured_against: &MeasuredAgainst,
        class: EvidenceClass,
        trigger: Option<String>,
    ) -> MismatchRecord {
        MismatchRecord {
            hypothesis: self.plan.hypothesis.clone(),
            model: self.plan.model.clone(),
            quantity: candidate.quantity.into(),
            predicted: candidate.predicted,
            measured: candidate.measured,
            uncertainty: candidate.uncertainty,
            conditions: candidate
                .conditions
                .iter()
                .map(|(n, v)| ((*n).to_string(), *v))
                .collect(),
            measured_against: measured_against.clone(),
            trigger,
            class,
        }
    }

    /// Closes the run.
    ///
    /// A condition that never fired is refused by name: the run was
    /// declared to probe it, and a plan whose trigger is unreachable (a
    /// threshold above anything the envelope produces, a signal that is
    /// always zero) produces an empty result that reads like agreement.
    pub fn finish(self) -> Result<MismatchEvidence, MismatchError> {
        if self.records.is_empty() {
            return Err(MismatchError::NoEpisodesCollected);
        }
        for (t, count) in self.plan.triggers.iter().zip(&self.fire_counts) {
            if *count == 0 {
                return Err(MismatchError::ConditionNeverFired {
                    trigger: t.name.clone(),
                });
            }
        }
        Ok(MismatchEvidence {
            hypothesis: self.plan.hypothesis,
            model: self.plan.model,
            records: self.records,
            background: self.background,
            offered: self.offered,
        })
    }
}

/// A closed run's evidence about one hypothesis and one model.
#[derive(Clone, PartialEq, Debug)]
pub struct MismatchEvidence {
    /// The hypothesis this is evidence about.
    pub hypothesis: String,
    /// The model it is evidence about.
    pub model: ModelIdentity,
    /// Episodes a declared condition retained.
    pub records: Vec<MismatchRecord>,
    /// Representative non-firing samples.
    pub background: Vec<MismatchRecord>,
    /// Candidates offered, triggered and not.
    pub offered: u64,
}

impl MismatchEvidence {
    /// The weakest class in the set, triggered and background alike. A set
    /// is worth what its weakest record is worth; averaging the classes
    /// would be exactly the kind of claim this module exists to refuse.
    #[must_use]
    pub fn class(&self) -> EvidenceClass {
        self.records
            .iter()
            .chain(&self.background)
            .map(|r| r.class)
            .min()
            .unwrap_or(EvidenceClass::SelfConsistency)
    }

    /// What this evidence set cannot be used to claim.
    #[must_use]
    pub fn cannot_support(&self) -> &'static str {
        self.class().cannot_support()
    }

    /// Mean standardized residual over the triggered episodes. A value well
    /// away from zero is a biased model; a value near zero with large
    /// spread is a noisy measurement, not agreement.
    #[must_use]
    pub fn mean_standardized_residual(&self) -> f64 {
        if self.records.is_empty() {
            return 0.0;
        }
        self.records
            .iter()
            .map(MismatchRecord::standardized_residual)
            .sum::<f64>()
            / self.records.len() as f64
    }

    /// Triggered episodes whose residual exceeds `sigma` standard
    /// deviations of their own measurement.
    #[must_use]
    pub fn beyond(&self, sigma: f64) -> Vec<&MismatchRecord> {
        self.records
            .iter()
            .filter(|r| r.standardized_residual().abs() > sigma)
            .collect()
    }

    /// The evidence as `mismatch-evidence/1` TOML, for a run directory.
    ///
    /// `class` and `cannot_support` are fields, not a footnote: a record
    /// read back out of a run directory carries the limit of its own
    /// provenance with it.
    #[must_use]
    pub fn to_toml(&self) -> String {
        let mut t = Table::new();
        t.insert("schema", Value::String("mismatch-evidence/1".into()));
        t.insert("hypothesis", Value::String(self.hypothesis.clone()));
        t.insert("model", Value::String(self.model.model.clone()));
        t.insert("model_revision", Value::String(self.model.revision.clone()));
        t.insert("class", Value::String(self.class().name().into()));
        t.insert(
            "cannot_support",
            Value::String(self.cannot_support().into()),
        );
        t.insert("offered", Value::Integer(self.offered as i64));
        t.insert("triggered", Value::Integer(self.records.len() as i64));
        t.insert("background", Value::Integer(self.background.len() as i64));
        t.insert(
            "mean_standardized_residual",
            Value::Float(self.mean_standardized_residual()),
        );
        t.insert(
            "episode",
            Value::Array(
                self.records
                    .iter()
                    .chain(&self.background)
                    .map(|r| {
                        let mut e = Table::new();
                        e.insert("quantity", Value::String(r.quantity.clone()));
                        e.insert("predicted", Value::Float(r.predicted));
                        e.insert("measured", Value::Float(r.measured));
                        e.insert("uncertainty", Value::Float(r.uncertainty));
                        e.insert("residual", Value::Float(r.residual()));
                        e.insert(
                            "standardized_residual",
                            Value::Float(r.standardized_residual()),
                        );
                        e.insert("class", Value::String(r.class.name().into()));
                        e.insert(
                            "trigger",
                            Value::String(r.trigger.clone().unwrap_or_else(|| "background".into())),
                        );
                        let mut c = Table::new();
                        for (n, v) in &r.conditions {
                            c.insert(n, Value::Float(*v));
                        }
                        e.insert("condition", Value::Table(c));
                        Value::Table(e)
                    })
                    .collect(),
            ),
        );
        toml::to_string(&t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> ModelIdentity {
        ModelIdentity::new("robot-sim/g1", "sha256:aaa").expect("named")
    }

    fn saturation_trigger() -> TriggerCondition {
        TriggerCondition {
            name: "knee-saturation".into(),
            signal: "torque_fraction".into(),
            comparison: Comparison::Above(0.95),
        }
    }

    fn plan() -> CollectionPlan {
        CollectionPlan {
            hypothesis: "the knee's viscous damping is underestimated at high velocity".into(),
            model: model(),
            triggers: vec![saturation_trigger()],
            background_every: 4,
        }
    }

    fn sim_episode() -> MeasuredAgainst {
        MeasuredAgainst::RecordedEpisode {
            episode: "ep-0007".into(),
            recorded_under: OperatingMode::SimEval,
        }
    }

    fn hw_episode() -> MeasuredAgainst {
        MeasuredAgainst::RecordedEpisode {
            episode: "ep-0007".into(),
            recorded_under: OperatingMode::HwSupported,
        }
    }

    fn candidate<'a>(conditions: &'a [(&'a str, f64)], measured: f64) -> Candidate<'a> {
        Candidate {
            quantity: "knee_torque",
            predicted: 10.0,
            measured,
            uncertainty: 0.5,
            conditions,
        }
    }

    #[test]
    fn a_run_needs_a_hypothesis_a_model_identity_and_a_declared_condition() {
        let mut p = plan();
        p.hypothesis = "  ".into();
        assert_eq!(
            MismatchCollection::declare(p),
            Err(MismatchError::UnnamedHypothesis)
        );

        let mut p = plan();
        p.model.revision = String::new();
        assert_eq!(
            MismatchCollection::declare(p),
            Err(MismatchError::NoModelIdentity { role: "under-test" })
        );

        let mut p = plan();
        p.triggers.clear();
        assert_eq!(
            MismatchCollection::declare(p),
            Err(MismatchError::NoDeclaredConditions)
        );

        let mut p = plan();
        p.background_every = 0;
        assert_eq!(
            MismatchCollection::declare(p),
            Err(MismatchError::NoBackgroundSampling)
        );

        let mut p = plan();
        p.triggers.push(saturation_trigger());
        assert_eq!(
            MismatchCollection::declare(p),
            Err(MismatchError::DuplicateCondition {
                name: "knee-saturation".into()
            })
        );

        let mut p = plan();
        p.triggers[0].comparison = Comparison::Above(f64::NAN);
        assert_eq!(
            MismatchCollection::declare(p),
            Err(MismatchError::ThresholdNotFinite {
                trigger: "knee-saturation".into()
            })
        );
    }

    #[test]
    fn a_residual_without_a_positive_uncertainty_is_refused_by_quantity() {
        let mut run = MismatchCollection::declare(plan()).unwrap();
        let conditions = [("torque_fraction", 0.99)];
        let mut c = candidate(&conditions, 12.0);
        c.uncertainty = 0.0;
        assert_eq!(
            run.offer(&c, &sim_episode()),
            Err(MismatchError::ResidualWithoutUncertainty {
                quantity: "knee_torque".into()
            })
        );
        c.uncertainty = f64::NAN;
        assert!(matches!(
            run.offer(&c, &sim_episode()),
            Err(MismatchError::ResidualWithoutUncertainty { .. })
        ));
        c.uncertainty = 0.5;
        c.measured = f64::INFINITY;
        assert_eq!(
            run.offer(&c, &sim_episode()),
            Err(MismatchError::ValueNotFinite {
                quantity: "knee_torque".into()
            })
        );
    }

    #[test]
    fn a_condition_fires_only_on_its_declared_signal_and_a_missing_one_is_refused() {
        let mut run = MismatchCollection::declare(plan()).unwrap();
        let quiet = [("torque_fraction", 0.10)];
        assert_eq!(
            run.offer(&candidate(&quiet, 10.2), &sim_episode()).unwrap(),
            Offered::Passed
        );
        let loud = [("torque_fraction", 0.99)];
        assert_eq!(
            run.offer(&candidate(&loud, 12.0), &sim_episode()).unwrap(),
            Offered::Collected {
                trigger: "knee-saturation".into()
            }
        );
        let wrong_name = [("knee_torque_fraction", 0.99)];
        assert_eq!(
            run.offer(&candidate(&wrong_name, 12.0), &sim_episode()),
            Err(MismatchError::SignalMissing {
                trigger: "knee-saturation".into(),
                signal: "torque_fraction".into()
            })
        );
        let not_finite = [("torque_fraction", f64::NAN)];
        assert!(matches!(
            run.offer(&candidate(&not_finite, 12.0), &sim_episode()),
            Err(MismatchError::SignalNotFinite { .. })
        ));
    }

    #[test]
    fn a_condition_that_never_fired_cannot_close_a_run() {
        let mut p = plan();
        p.triggers.push(TriggerCondition {
            name: "foot-slip".into(),
            signal: "slip_speed".into(),
            comparison: Comparison::Above(0.05),
        });
        let mut run = MismatchCollection::declare(p).unwrap();
        let conditions = [("torque_fraction", 0.99), ("slip_speed", 0.0)];
        run.offer(&candidate(&conditions, 12.0), &sim_episode())
            .unwrap();
        assert_eq!(
            run.finish(),
            Err(MismatchError::ConditionNeverFired {
                trigger: "foot-slip".into()
            })
        );
    }

    #[test]
    fn a_run_whose_conditions_stayed_quiet_collected_nothing() {
        let mut run = MismatchCollection::declare(plan()).unwrap();
        let quiet = [("torque_fraction", 0.1)];
        for _ in 0..8 {
            run.offer(&candidate(&quiet, 10.1), &sim_episode()).unwrap();
        }
        assert_eq!(run.finish(), Err(MismatchError::NoEpisodesCollected));
    }

    #[test]
    fn background_samples_are_retained_at_the_declared_interval() {
        let mut run = MismatchCollection::declare(plan()).unwrap();
        let quiet = [("torque_fraction", 0.1)];
        let loud = [("torque_fraction", 0.99)];
        let mut outcomes = Vec::new();
        for _ in 0..4 {
            outcomes.push(run.offer(&candidate(&quiet, 10.1), &sim_episode()).unwrap());
        }
        run.offer(&candidate(&loud, 12.0), &sim_episode()).unwrap();
        assert_eq!(
            outcomes,
            vec![
                Offered::Passed,
                Offered::Passed,
                Offered::Passed,
                Offered::Background
            ]
        );
        let evidence = run.finish().unwrap();
        assert_eq!(evidence.offered, 5);
        assert_eq!(evidence.records.len(), 1);
        assert_eq!(evidence.background.len(), 1);
        assert!(evidence.background[0].trigger.is_none());
    }

    #[test]
    fn a_residual_against_the_model_that_made_the_prediction_is_self_consistency_only() {
        let mut run = MismatchCollection::declare(plan()).unwrap();
        let loud = [("torque_fraction", 0.99)];
        run.offer(&candidate(&loud, 12.0), &MeasuredAgainst::SameModel)
            .unwrap();
        let evidence = run.finish().unwrap();
        assert_eq!(evidence.class(), EvidenceClass::SelfConsistency);
        assert!(!evidence.class().is_hardware());
        assert!(evidence.cannot_support().contains("same model"));
    }

    #[test]
    fn a_variant_that_is_the_model_under_test_is_refused_by_name() {
        let mut run = MismatchCollection::declare(plan()).unwrap();
        let loud = [("torque_fraction", 0.99)];
        assert_eq!(
            run.offer(
                &candidate(&loud, 12.0),
                &MeasuredAgainst::VariantModel { variant: model() }
            ),
            Err(MismatchError::VariantIsTheModelUnderTest {
                model: "robot-sim/g1@sha256:aaa".into()
            })
        );
        let other = ModelIdentity::new("robot-sim/g1", "sha256:bbb").unwrap();
        assert_eq!(
            run.offer(
                &candidate(&loud, 12.0),
                &MeasuredAgainst::VariantModel { variant: other }
            )
            .unwrap(),
            Offered::Collected {
                trigger: "knee-saturation".into()
            }
        );
        assert_eq!(
            run.finish().unwrap().class(),
            EvidenceClass::ModelDisagreement
        );
    }

    #[test]
    fn replay_is_refused_as_a_source_mode_and_an_episode_needs_an_identity() {
        let mut run = MismatchCollection::declare(plan()).unwrap();
        let loud = [("torque_fraction", 0.99)];
        assert_eq!(
            run.offer(
                &candidate(&loud, 12.0),
                &MeasuredAgainst::RecordedEpisode {
                    episode: "ep-0007".into(),
                    recorded_under: OperatingMode::OfflineReplay,
                }
            ),
            Err(MismatchError::ReplayIsNotASourceMode)
        );
        assert_eq!(
            run.offer(
                &candidate(&loud, 12.0),
                &MeasuredAgainst::RecordedEpisode {
                    episode: "  ".into(),
                    recorded_under: OperatingMode::HwSupported,
                }
            ),
            Err(MismatchError::NoEpisodeIdentity)
        );
    }

    #[test]
    fn one_simulated_record_degrades_a_hardware_evidence_set_to_its_class() {
        let mut run = MismatchCollection::declare(plan()).unwrap();
        let loud = [("torque_fraction", 0.99)];
        run.offer(&candidate(&loud, 12.0), &hw_episode()).unwrap();
        let evidence = run.clone().finish().unwrap();
        assert_eq!(evidence.class(), EvidenceClass::AgainstHardware);

        run.offer(&candidate(&loud, 12.0), &sim_episode()).unwrap();
        let evidence = run.finish().unwrap();
        assert_eq!(evidence.class(), EvidenceClass::AgainstRecordedSimulation);
        assert!(evidence.cannot_support().contains("physical robot"));
    }

    #[test]
    fn a_known_model_bias_shows_up_as_a_standardized_residual_of_the_right_size() {
        // The model under test underestimates the knee torque by 1.5 N m at
        // high load; the measurement resolves 0.5 N m, so the bias is three
        // standard deviations and must read as such.
        let mut rng = robot_types::rng::Rng::new(robot_types::rng::SeedStream::new(11, 0));
        let mut run = MismatchCollection::declare(plan()).unwrap();
        for i in 0..400 {
            let fraction = if i % 2 == 0 { 0.99 } else { 0.20 };
            let conditions = [("torque_fraction", fraction)];
            let bias = if fraction > 0.95 { 1.5 } else { 0.0 };
            let c = Candidate {
                quantity: "knee_torque",
                predicted: 10.0,
                measured: 10.0 + bias + rng.normal(0.0, 0.5),
                uncertainty: 0.5,
                conditions: &conditions,
            };
            run.offer(&c, &sim_episode()).unwrap();
        }
        let evidence = run.finish().unwrap();
        assert_eq!(evidence.records.len(), 200);
        let z = evidence.mean_standardized_residual();
        assert!((z - 3.0).abs() < 0.3, "mean standardized residual {z}");
        // The background samples are drawn from the unbiased condition, so
        // they must not be counted into the triggered statistic.
        assert_eq!(evidence.background.len(), 200 / plan().background_every);
        assert!(evidence.beyond(2.0).len() > 100);
    }

    #[test]
    fn the_evidence_toml_names_the_class_and_what_it_cannot_support() {
        let mut run = MismatchCollection::declare(plan()).unwrap();
        let loud = [("torque_fraction", 0.99), ("knee_velocity", 8.0)];
        run.offer(&candidate(&loud, 12.0), &sim_episode()).unwrap();
        let rendered = run.finish().unwrap().to_toml();
        let parsed = toml::parse(&rendered).unwrap();
        assert_eq!(parsed.require_str("schema").unwrap(), "mismatch-evidence/1");
        assert_eq!(
            parsed.require_str("class").unwrap(),
            "against-recorded-simulation"
        );
        assert!(parsed
            .require_str("cannot_support")
            .unwrap()
            .contains("produced in simulation"));
        assert_eq!(parsed.require_integer("triggered").unwrap(), 1);
    }
}
