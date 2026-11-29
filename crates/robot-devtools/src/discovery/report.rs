//! The discovery report: attribution and reproducibility (SPECS.md Section
//! 7.7 item 9), offline degradation (item 10) and the activation check
//! (item 8, row A-50).
//!
//! Item 9: "Every output records the tool, and the model identity and version
//! that produced it. It also records the hash of every input, the sources of
//! item 6, and the seeds of item 2. A run on the same inputs and the same
//! source snapshots MUST reproduce the same candidate profile and report."
//!
//! Reproducibility is a property of the whole report, so [`DiscoveryReport`]
//! derives `PartialEq` and [`DiscoveryReport::render`] writes every number at
//! a fixed precision in a fixed order. Nothing in the report reads a clock,
//! an environment variable or a directory listing; every date in it came from
//! an input.
//!
//! Item 10: "The method MUST run with web research and the model disabled. It
//! then produces a report from sources (a) and (c) alone, and marks the
//! web-derived sections as not attempted." Each of the four source classes
//! therefore carries an explicit [`AttemptStatus`] — *not attempted* is a
//! recorded state with a reason, never an empty section a reader might take
//! for "nothing found".

use std::fmt::Write as _;
use std::path::Path;

use robot_artifacts::hash::ContentId;
use robot_types::rng::SeedStream;

use super::candidate::{
    ActivationReadiness, ActivationRefusal, Binding, CandidateProfile, HumanDecisionRecord,
    Staleness,
};
use super::capability::{Capability, CapabilitySet};
use super::enumeration::{self, Finding, TestEntry};
use super::sampling::{SamplingPlan, Workspace};
use super::source::{Conflict, Resolved, SourceClass};

/// The tool that produced a report (item 9).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ToolIdentity {
    /// Crate and module path.
    pub name: String,
    /// Crate version.
    pub version: String,
}

impl ToolIdentity {
    /// This tool, at this build's version.
    #[must_use]
    pub fn current() -> Self {
        Self {
            name: "robot_devtools::discovery".to_owned(),
            version: env!("CARGO_PKG_VERSION").to_owned(),
        }
    }
}

/// The model that produced a report, if any (Section 2.3.1 item 5).
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ModelIdentity {
    /// No model was used. Recorded with the reason, because "no model" is a
    /// claim about how the output was produced, not an absence of one.
    None {
        /// Why: the capability is gated off, or the run was offline.
        reason: String,
    },
    /// A model was used, named and versioned.
    Named {
        /// Model identity.
        identity: String,
        /// Model version.
        version: String,
    },
}

/// One input and the hash of its bytes (item 9).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct InputRecord {
    /// What the input is, as the report names it.
    pub name: String,
    /// Content hash of the exact bytes read.
    pub content: ContentId,
}

impl InputRecord {
    /// Hashes `bytes` as the input called `name`.
    #[must_use]
    pub fn of_bytes(name: &str, bytes: &[u8]) -> Self {
        Self {
            name: name.to_owned(),
            content: ContentId::of(bytes),
        }
    }

    /// Reads `path` and hashes it, naming the input by the path given.
    ///
    /// # Errors
    ///
    /// The underlying I/O error, with the path in the report's own message
    /// left to the caller: an unreadable input is not substitutable.
    pub fn of_path(path: &Path) -> std::io::Result<Self> {
        let bytes = std::fs::read(path)?;
        Ok(Self::of_bytes(&path.display().to_string(), &bytes))
    }
}

/// Everything item 9 requires a run to record about itself.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Attribution {
    /// The tool.
    pub tool: ToolIdentity,
    /// The model identity and version, or the recorded absence of one.
    pub model: ModelIdentity,
    /// Every input, hashed. Order is the caller's and is preserved.
    pub inputs: Vec<InputRecord>,
    /// The seeds of item 2's sampling.
    pub seeds: Vec<SeedStream>,
    /// Whether the run can be replayed. A run that used live web sources is
    /// recorded as not replayable (item 9, Section 13).
    pub replayable: bool,
}

/// Whether a source class or a capability was attempted (item 10).
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum AttemptStatus {
    /// It was, and this is what it contributed.
    Attempted {
        /// What it contributed, e.g. how many claims.
        detail: String,
    },
    /// It was not, for this reason.
    NotAttempted {
        /// Why.
        reason: String,
    },
}

impl AttemptStatus {
    /// Whether this is a recorded non-attempt.
    #[must_use]
    pub const fn is_not_attempted(&self) -> bool {
        matches!(self, Self::NotAttempted { .. })
    }
}

/// One source class and whether this run read it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SourceAttempt {
    /// The class.
    pub class: SourceClass,
    /// Whether it was read.
    pub status: AttemptStatus,
}

/// The result of one discovery run: a candidate profile and a report.
///
/// The report owns the candidate. There is no constructor that takes a
/// candidate and no accessor that gives one up by value, so the only thing a
/// caller can do with a discovered candidate is read it and print it.
#[derive(Clone, PartialEq, Debug)]
pub struct DiscoveryReport {
    robot: String,
    binding: Binding,
    candidate: CandidateProfile,
    attempts: Vec<SourceAttempt>,
    values: Vec<Resolved>,
    conflicts: Vec<Conflict>,
    sampling: Option<(SamplingPlan, Vec<Workspace>)>,
    sampling_status: AttemptStatus,
    tests: Vec<TestEntry>,
    findings: Vec<Finding>,
    attribution: Attribution,
}

impl DiscoveryReport {
    /// Assembles a report. Crate-internal: the runner in
    /// [`super::run`](super::run) is the only producer, so a report cannot be
    /// built around a candidate that skipped item 8's validation.
    #[expect(
        clippy::too_many_arguments,
        reason = "one call site, and each argument is a separately specified part of \
                  SPECS.md Section 7.7's report; bundling them would only move the list"
    )]
    pub(super) fn new(
        candidate: CandidateProfile,
        attempts: Vec<SourceAttempt>,
        values: Vec<Resolved>,
        conflicts: Vec<Conflict>,
        sampling: Option<(SamplingPlan, Vec<Workspace>)>,
        sampling_status: AttemptStatus,
        tests: Vec<TestEntry>,
        findings: Vec<Finding>,
        attribution: Attribution,
    ) -> Self {
        Self {
            robot: candidate.robot().to_owned(),
            binding: candidate.binding().clone(),
            candidate,
            attempts,
            values,
            conflicts,
            sampling,
            sampling_status,
            tests,
            findings,
            attribution,
        }
    }

    /// The candidate profile this run assembled.
    #[must_use]
    pub const fn candidate(&self) -> &CandidateProfile {
        &self.candidate
    }

    /// The description and firmware versions the result is bound to (item 11).
    #[must_use]
    pub const fn binding(&self) -> &Binding {
        &self.binding
    }

    /// Every value used, with its source.
    #[must_use]
    pub fn values(&self) -> &[Resolved] {
        &self.values
    }

    /// Every open disagreement (item 7).
    #[must_use]
    pub fn conflicts(&self) -> &[Conflict] {
        &self.conflicts
    }

    /// Every enumerated test (item 5).
    #[must_use]
    pub fn tests(&self) -> &[TestEntry] {
        &self.tests
    }

    /// What the enumeration could not do.
    #[must_use]
    pub fn findings(&self) -> &[Finding] {
        &self.findings
    }

    /// Which source classes were read and which were not (item 10).
    #[must_use]
    pub fn attempts(&self) -> &[SourceAttempt] {
        &self.attempts
    }

    /// The run's attribution (item 9).
    #[must_use]
    pub const fn attribution(&self) -> &Attribution {
        &self.attribution
    }

    /// The sampled workspaces, if sampling ran.
    #[must_use]
    pub fn workspaces(&self) -> &[Workspace] {
        self.sampling
            .as_ref()
            .map_or(&[], |(_, workspaces)| workspaces.as_slice())
    }

    /// Whether the bound versions still hold (item 11).
    #[must_use]
    pub fn staleness_against(
        &self,
        description_version: &str,
        firmware_version: &str,
    ) -> Staleness {
        self.binding
            .staleness_against(description_version, firmware_version)
    }

    /// The activation check of item 8 and row A-50.
    ///
    /// Refuses while any conflict is open, while any part of the report was
    /// not attempted, or while no matching human decision record exists. The
    /// best it can return is [`ActivationReadiness`], which carries nothing:
    /// activation itself happens elsewhere, by a person, under Sections 11.1
    /// and 12.
    ///
    /// # Errors
    ///
    /// [`ActivationRefusal`], naming what blocks activation.
    pub fn activation_check(
        &self,
        record: Option<&HumanDecisionRecord>,
    ) -> Result<ActivationReadiness, ActivationRefusal> {
        if !self.conflicts.is_empty() {
            return Err(ActivationRefusal::OpenConflicts {
                count: self.conflicts.len(),
                quantities: self
                    .conflicts
                    .iter()
                    .take(3)
                    .map(|conflict| conflict.quantity.clone())
                    .collect(),
            });
        }
        let Some(record) = record else {
            return Err(ActivationRefusal::NoDecisionRecord {
                robot: self.robot.clone(),
            });
        };
        for (field, candidate, decided) in [
            ("robot", self.robot.as_str(), record.robot.as_str()),
            (
                "description version",
                self.binding.description_version.as_str(),
                record.description_version.as_str(),
            ),
            (
                "firmware version",
                self.binding.firmware_version.as_str(),
                record.firmware_version.as_str(),
            ),
        ] {
            if candidate != decided {
                return Err(ActivationRefusal::RecordDoesNotMatch {
                    field,
                    candidate: candidate.to_owned(),
                    record: decided.to_owned(),
                    source: record.source.clone(),
                });
            }
        }
        let not_attempted: Vec<String> = self
            .attempts
            .iter()
            .filter(|attempt| attempt.status.is_not_attempted())
            .map(|attempt| attempt.class.name().to_owned())
            .chain(
                self.sampling_status
                    .is_not_attempted()
                    .then(|| Capability::SimulatedSampling.name().to_owned()),
            )
            .collect();
        if !not_attempted.is_empty() {
            return Err(ActivationRefusal::NotAttempted {
                parts: not_attempted,
            });
        }
        Ok(ActivationReadiness::new())
    }

    /// [`DiscoveryReport::activation_check`] with item 11's staleness checked
    /// first: a result bound to a superseded description or firmware version
    /// is refused before anything else is considered, because it describes a
    /// robot that is no longer the one in front of the caller.
    ///
    /// # Errors
    ///
    /// [`ActivationRefusal::Stale`] first, then as
    /// [`DiscoveryReport::activation_check`].
    pub fn activation_check_at_versions(
        &self,
        record: Option<&HumanDecisionRecord>,
        description_version: &str,
        firmware_version: &str,
    ) -> Result<ActivationReadiness, ActivationRefusal> {
        let staleness = self.staleness_against(description_version, firmware_version);
        if staleness.is_stale() {
            return Err(ActivationRefusal::Stale { staleness });
        }
        self.activation_check(record)
    }

    /// The report as text, deterministic byte for byte on the same inputs.
    #[must_use]
    pub fn render(&self) -> String {
        let mut text = format!("discovery report: {}\n", self.robot);
        let _ = writeln!(
            text,
            "bound to description {} and firmware {} (SPECS.md Section 7.7 item 11)",
            self.binding.description_version, self.binding.firmware_version
        );
        let _ = writeln!(text, "{}", SourceClass::declared_ranking());
        let _ = writeln!(
            text,
            "candidate profile: schema {}, {} actuated joints, {} links, imported by {}",
            self.candidate.schema_version(),
            self.candidate.joints().len(),
            self.candidate.links().len(),
            self.candidate.importer()
        );
        for warning in self.candidate.import_warnings() {
            let _ = writeln!(text, "import warning: {warning}");
        }

        let _ = writeln!(
            text,
            "tool {} {}",
            self.attribution.tool.name, self.attribution.tool.version
        );
        match &self.attribution.model {
            ModelIdentity::None { reason } => {
                let _ = writeln!(text, "model: none ({reason})");
            }
            ModelIdentity::Named { identity, version } => {
                let _ = writeln!(text, "model: {identity} {version}");
            }
        }
        let _ = writeln!(
            text,
            "replayable: {}",
            if self.attribution.replayable {
                "yes"
            } else {
                "no"
            }
        );
        for input in &self.attribution.inputs {
            let _ = writeln!(text, "input {} {}", input.name, input.content);
        }
        for seed in &self.attribution.seeds {
            let _ = writeln!(text, "seed {} stream {}", seed.seed, seed.stream);
        }

        for attempt in &self.attempts {
            match &attempt.status {
                AttemptStatus::Attempted { detail } => {
                    let _ = writeln!(text, "source {} attempted: {detail}", attempt.class);
                }
                AttemptStatus::NotAttempted { reason } => {
                    let _ = writeln!(text, "source {} NOT ATTEMPTED: {reason}", attempt.class);
                }
            }
        }

        match (&self.sampling, &self.sampling_status) {
            (Some((plan, workspaces)), _) => {
                let _ = writeln!(
                    text,
                    "sampling plan {}: {} samples, seed {} stream {}, contact bound {:?}",
                    plan.kind.name(),
                    plan.samples,
                    plan.seed.seed,
                    plan.seed.stream,
                    plan.contact
                );
                for workspace in workspaces {
                    let _ = writeln!(
                        text,
                        "workspace {} over {} samples: x [{:.6}, {:.6}] y [{:.6}, {:.6}] \
                         z [{:.6}, {:.6}]",
                        workspace.link,
                        workspace.samples,
                        workspace.min.x,
                        workspace.max.x,
                        workspace.min.y,
                        workspace.max.y,
                        workspace.min.z,
                        workspace.max.z
                    );
                }
            }
            (None, AttemptStatus::NotAttempted { reason }) => {
                let _ = writeln!(text, "sampling NOT ATTEMPTED: {reason}");
            }
            (None, AttemptStatus::Attempted { detail }) => {
                let _ = writeln!(text, "sampling attempted with no result: {detail}");
            }
        }

        for value in &self.values {
            let tag = if value.proposal { " [PROPOSAL]" } else { "" };
            let _ = writeln!(
                text,
                "value {} = {:.9} {} from {}{tag}",
                value.quantity, value.value, value.unit, value.source
            );
        }
        for conflict in &self.conflicts {
            let _ = writeln!(
                text,
                "CONFLICT {} ({} disagreement, using {:.9} {})",
                conflict.quantity, conflict.disagreement, conflict.used, conflict.used_unit
            );
            for (value, unit, source) in &conflict.values {
                let _ = writeln!(text, "  {value:.9} {unit} from {source}");
            }
        }

        text.push_str(&enumeration::render(&self.tests));
        for finding in &self.findings {
            let _ = writeln!(text, "FINDING {finding}");
        }

        // Checked with no decision record on purpose: the report states the
        // standing position, which is that this method activates nothing. The
        // `Ok` arm is unreachable while `activation_check` requires a record,
        // and is written out rather than unwrapped so that a future change to
        // that order cannot turn a refusal into a silent omission.
        match self.activation_check(None) {
            Ok(_) => text.push_str(
                "activation: open to a human decision under Sections 11.1 and 12; this method \
                 activates nothing\n",
            ),
            Err(refusal) => {
                let _ = writeln!(text, "activation: BLOCKED — {refusal}");
            }
        }
        text
    }
}

/// The model-identity record a run with no model writes (item 10).
#[must_use]
pub fn no_model(capabilities: &CapabilitySet) -> ModelIdentity {
    let reason = if capabilities.is_enabled(Capability::ModelAssistedExtraction) {
        "model-assisted extraction is enabled but no model was supplied to this run".to_owned()
    } else {
        format!(
            "model-assisted extraction is disabled; it needs the {:?} feature",
            Capability::ModelAssistedExtraction.feature()
        )
    };
    ModelIdentity::None { reason }
}
