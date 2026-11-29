//! Where a proposal came from, per SPECS.md Section 9.5 item 4 and Section
//! 13.
//!
//! Section 9.5 item 4: "Every accepted proposal records its origin — tool,
//! model identity and version, request parameters, date — in the run record of
//! Section 13, and a model change demotes the claims resting on it per Section
//! 3." Section 13 says what that record must contain when a model was
//! involved: "the record MUST name the provider, model identifier, version or
//! snapshot, request parameters and date, and MUST state that the result is
//! not replayable if the provider does not guarantee a pinned snapshot."
//!
//! Section 2.3.1 item 5 is the same rule for the other two uses: "a generated
//! artifact MUST be attributable: the record states which tool, model identity
//! and version produced it, so that a later defect can be traced to its origin
//! rather than to an anonymous commit."
//!
//! # Nothing here discovers anything
//!
//! `docs/decisions/0036-a-revision-is-a-three-state-record.md` fixed the rule:
//! an absence has states and is never guessed. So this module reads no clock,
//! no environment variable and no `git`: a tool name, a model identity, a
//! parameter and a date arrive from the caller — a record file, usually — or
//! they are refused. [`ToolIdentity`] deliberately has no `current()`, unlike
//! U1's [`crate::discovery::report::ToolIdentity`], because the tool that
//! produced a *proposal* is not the program reading the record, and defaulting
//! it to this crate's own version would attribute the proposal to its reader.
//!
//! # What is refused rather than defaulted
//!
//! * A blank model identity, when a model was involved
//!   ([`OriginError::MissingModelIdentity`]). There is no `"unknown"` model.
//! * A model identity with no version
//!   ([`OriginError::MissingModelVersion`]): "a hosted model is not
//!   reproducible by recording its name" (Section 13).
//! * "No model" with no reason ([`OriginError::UnexplainedModelAbsence`]).
//!   Human-authored and model-authored are different facts and must not read
//!   the same.
//! * A named model with no request parameters
//!   ([`OriginError::ModelWithoutRequestParameters`]): Section 13 requires
//!   them, and a model call always had some.
//! * A malformed or impossible date ([`OriginError::MalformedDate`]). A date
//!   is not substituted with today's.

use core::fmt;
use std::fmt::Write as _;

/// The tool that produced a proposal (Section 2.3.1 item 5).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ToolIdentity {
    name: String,
    version: String,
}

impl ToolIdentity {
    /// A tool and the version of it that ran.
    ///
    /// # Errors
    ///
    /// [`OriginError::BlankField`] naming `tool` or `tool_version`.
    pub fn new(name: impl Into<String>, version: impl Into<String>) -> Result<Self, OriginError> {
        let name = name.into();
        let version = version.into();
        for (field, value) in [("tool", &name), ("tool_version", &version)] {
            if value.trim().is_empty() {
                return Err(OriginError::BlankField { field });
            }
        }
        Ok(Self { name, version })
    }

    /// The tool's name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The version of it that ran.
    #[must_use]
    pub fn version(&self) -> &str {
        &self.version
    }
}

/// Whether the provider guarantees the exact model state can be called again
/// (Section 13).
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Snapshot {
    /// The provider pins this snapshot, so the call is replayable against it.
    Pinned {
        /// The provider's snapshot identifier.
        snapshot: String,
    },
    /// The provider pins nothing, so the result is not replayable, and the
    /// record says so with the reason rather than leaving a reader to assume.
    NotPinned {
        /// Why no snapshot is pinned.
        reason: String,
    },
}

impl Snapshot {
    /// A pinned snapshot. Refuses a blank identifier.
    ///
    /// # Errors
    ///
    /// [`OriginError::BlankField`] naming `model_snapshot`.
    pub fn pinned(snapshot: impl Into<String>) -> Result<Self, OriginError> {
        let snapshot = snapshot.into();
        if snapshot.trim().is_empty() {
            return Err(OriginError::BlankField {
                field: "model_snapshot",
            });
        }
        Ok(Self::Pinned { snapshot })
    }

    /// A declared absence of a pin. Refuses a blank reason.
    ///
    /// # Errors
    ///
    /// [`OriginError::BlankField`] naming `model_not_pinned_reason`.
    pub fn not_pinned(reason: impl Into<String>) -> Result<Self, OriginError> {
        let reason = reason.into();
        if reason.trim().is_empty() {
            return Err(OriginError::BlankField {
                field: "model_not_pinned_reason",
            });
        }
        Ok(Self::NotPinned { reason })
    }

    /// Whether a call against this snapshot can be replayed.
    #[must_use]
    pub const fn is_pinned(&self) -> bool {
        matches!(self, Self::Pinned { .. })
    }
}

/// The model that produced a proposal, or the recorded absence of one.
///
/// No model is called anywhere in this workspace, so
/// [`ModelIdentity::NotAModel`] is the only state any record in this
/// repository holds today. It is a state with a reason, not an empty field:
/// "written by a person" and "nobody filled this in" are different facts
/// (ADR 0036).
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ModelIdentity {
    /// A model produced it, named, versioned and with its snapshot state.
    Named {
        /// Model identifier as the provider names it.
        identity: String,
        /// Model version.
        version: String,
        /// Whether the provider pins it.
        snapshot: Snapshot,
    },
    /// No model produced it, and this is why — a person wrote the record, or
    /// a seeded producer generated it from a fixture.
    NotAModel {
        /// Why no model was involved.
        reason: String,
    },
}

impl ModelIdentity {
    /// A named, versioned model.
    ///
    /// # Errors
    ///
    /// [`OriginError::MissingModelIdentity`] for a blank identity and
    /// [`OriginError::MissingModelVersion`] for a blank version: a model
    /// identity is refused, never defaulted.
    pub fn named(
        identity: impl Into<String>,
        version: impl Into<String>,
        snapshot: Snapshot,
    ) -> Result<Self, OriginError> {
        let identity = identity.into();
        let version = version.into();
        if identity.trim().is_empty() {
            return Err(OriginError::MissingModelIdentity);
        }
        if version.trim().is_empty() {
            return Err(OriginError::MissingModelVersion { identity });
        }
        Ok(Self::Named {
            identity,
            version,
            snapshot,
        })
    }

    /// A declared absence of a model.
    ///
    /// # Errors
    ///
    /// [`OriginError::UnexplainedModelAbsence`] for a blank reason.
    pub fn not_a_model(reason: impl Into<String>) -> Result<Self, OriginError> {
        let reason = reason.into();
        if reason.trim().is_empty() {
            return Err(OriginError::UnexplainedModelAbsence);
        }
        Ok(Self::NotAModel { reason })
    }

    /// The model identifier, when a model was involved.
    #[must_use]
    pub fn identity(&self) -> Option<&str> {
        match self {
            Self::Named { identity, .. } => Some(identity),
            Self::NotAModel { .. } => None,
        }
    }

    /// The model version, when a model was involved.
    #[must_use]
    pub fn version(&self) -> Option<&str> {
        match self {
            Self::Named { version, .. } => Some(version),
            Self::NotAModel { .. } => None,
        }
    }

    /// Whether a model was involved at all.
    #[must_use]
    pub const fn is_model(&self) -> bool {
        matches!(self, Self::Named { .. })
    }

    /// Whether the origin can be replayed: trivially so when no model was
    /// involved, and only against a pinned snapshot when one was.
    #[must_use]
    pub const fn is_replayable(&self) -> bool {
        match self {
            Self::Named { snapshot, .. } => snapshot.is_pinned(),
            Self::NotAModel { .. } => true,
        }
    }
}

/// The request parameters a proposal was produced under (Section 9.5 item 4).
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum RequestParameters {
    /// The parameters, as text pairs in key order.
    Recorded(Vec<(String, String)>),
    /// No request was made, and this is why — a hand-written record has no
    /// temperature.
    NotApplicable {
        /// Why there are none.
        reason: String,
    },
}

impl RequestParameters {
    /// Parameters from key/value text pairs, sorted by key.
    ///
    /// # Errors
    ///
    /// * [`OriginError::EmptyRequestParameters`] — an empty list, which is
    ///   [`RequestParameters::NotApplicable`] with its reason instead.
    /// * [`OriginError::DuplicateRequestParameter`] — the same key twice.
    /// * [`OriginError::BlankField`] naming `request` — a blank key or value.
    pub fn recorded(entries: Vec<(String, String)>) -> Result<Self, OriginError> {
        if entries.is_empty() {
            return Err(OriginError::EmptyRequestParameters);
        }
        let mut checked: Vec<(String, String)> = Vec::with_capacity(entries.len());
        for (key, value) in entries {
            if key.trim().is_empty() || value.trim().is_empty() {
                return Err(OriginError::BlankField { field: "request" });
            }
            if checked.iter().any(|(earlier, _)| *earlier == key) {
                return Err(OriginError::DuplicateRequestParameter { key });
            }
            checked.push((key, value));
        }
        checked.sort_by(|(left, _), (right, _)| left.cmp(right));
        Ok(Self::Recorded(checked))
    }

    /// A declared absence of request parameters.
    ///
    /// # Errors
    ///
    /// [`OriginError::BlankField`] naming `request_absence_reason`.
    pub fn not_applicable(reason: impl Into<String>) -> Result<Self, OriginError> {
        let reason = reason.into();
        if reason.trim().is_empty() {
            return Err(OriginError::BlankField {
                field: "request_absence_reason",
            });
        }
        Ok(Self::NotApplicable { reason })
    }

    /// The parameters, empty only for [`RequestParameters::NotApplicable`].
    #[must_use]
    pub fn entries(&self) -> &[(String, String)] {
        match self {
            Self::Recorded(entries) => entries,
            Self::NotApplicable { .. } => &[],
        }
    }

    /// The parameters as one line, in key order, for a run-record annotation.
    #[must_use]
    pub fn render(&self) -> String {
        match self {
            Self::Recorded(entries) => {
                let mut text = String::new();
                for (index, (key, value)) in entries.iter().enumerate() {
                    if index > 0 {
                        text.push_str("; ");
                    }
                    let _ = write!(text, "{key}={value}");
                }
                text
            }
            Self::NotApplicable { reason } => format!("none ({reason})"),
        }
    }
}

/// A calendar date, as supplied by a record.
///
/// Validated on the way in and never produced from a clock: this module has no
/// `today()`, because a run record's date is a fact about when the proposal was
/// requested, which the reader of the record cannot know.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RecordedDate {
    year: u16,
    month: u8,
    day: u8,
}

impl RecordedDate {
    /// Parses `YYYY-MM-DD`.
    ///
    /// # Errors
    ///
    /// [`OriginError::MalformedDate`], naming what was wrong: the shape, a
    /// non-numeric field, a month outside 1 to 12, or a day the month does not
    /// have (leap years included, so 2024-02-29 parses and 2023-02-29 does
    /// not).
    pub fn parse(text: &str) -> Result<Self, OriginError> {
        let malformed = |reason: &'static str| OriginError::MalformedDate {
            text: text.to_owned(),
            reason,
        };
        let mut fields = text.split('-');
        let (Some(year), Some(month), Some(day), None) =
            (fields.next(), fields.next(), fields.next(), fields.next())
        else {
            return Err(malformed("expected YYYY-MM-DD"));
        };
        if year.len() != 4 || month.len() != 2 || day.len() != 2 {
            return Err(malformed(
                "expected four-digit year and two-digit month and day",
            ));
        }
        let year: u16 = year
            .parse()
            .map_err(|_| malformed("year is not a number"))?;
        let month: u8 = month
            .parse()
            .map_err(|_| malformed("month is not a number"))?;
        let day: u8 = day.parse().map_err(|_| malformed("day is not a number"))?;
        if !(1..=12).contains(&month) {
            return Err(malformed("month is outside 1 to 12"));
        }
        if day < 1 || day > days_in_month(year, month) {
            return Err(malformed("day is outside the month"));
        }
        Ok(Self { year, month, day })
    }

    /// The year.
    #[must_use]
    pub const fn year(self) -> u16 {
        self.year
    }

    /// The month, 1 to 12.
    #[must_use]
    pub const fn month(self) -> u8 {
        self.month
    }

    /// The day of the month.
    #[must_use]
    pub const fn day(self) -> u8 {
        self.day
    }
}

impl fmt::Display for RecordedDate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:04}-{:02}-{:02}", self.year, self.month, self.day)
    }
}

/// Days in `month` of `year`, Gregorian.
const fn days_in_month(year: u16, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) => 29,
        2 => 28,
        _ => 0,
    }
}

/// Everything Section 9.5 item 4 requires an accepted proposal to record about
/// where it came from.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ProposalOrigin {
    tool: ToolIdentity,
    model: ModelIdentity,
    request: RequestParameters,
    date: RecordedDate,
}

impl ProposalOrigin {
    /// An origin record.
    ///
    /// # Errors
    ///
    /// [`OriginError::ModelWithoutRequestParameters`] when a named model is
    /// paired with [`RequestParameters::NotApplicable`]: Section 13 requires
    /// request parameters wherever a result passed through a model service, so
    /// the combination is refused rather than recorded as a model call nobody
    /// can characterise.
    pub fn new(
        tool: ToolIdentity,
        model: ModelIdentity,
        request: RequestParameters,
        date: RecordedDate,
    ) -> Result<Self, OriginError> {
        if let (ModelIdentity::Named { identity, .. }, RequestParameters::NotApplicable { .. }) =
            (&model, &request)
        {
            return Err(OriginError::ModelWithoutRequestParameters {
                identity: identity.clone(),
            });
        }
        Ok(Self {
            tool,
            model,
            request,
            date,
        })
    }

    /// The tool.
    #[must_use]
    pub const fn tool(&self) -> &ToolIdentity {
        &self.tool
    }

    /// The model identity, or the recorded absence of one.
    #[must_use]
    pub const fn model(&self) -> &ModelIdentity {
        &self.model
    }

    /// The request parameters.
    #[must_use]
    pub const fn request(&self) -> &RequestParameters {
        &self.request
    }

    /// The date the proposal was requested.
    #[must_use]
    pub const fn date(&self) -> RecordedDate {
        self.date
    }

    /// Whether the origin can be replayed (Section 13).
    #[must_use]
    pub const fn is_replayable(&self) -> bool {
        self.model.is_replayable()
    }

    /// The origin as run-record annotations: bare keys, in a fixed order.
    ///
    /// The keys are bare in the sense of
    /// [`robot_artifacts::manifest::is_bare_annotation_key`], so an origin
    /// survives a round trip through an
    /// [`robot_artifacts::ArtifactManifest`] — which is the run record of
    /// SPECS.md Section 13 that item 4 asks the origin to be written into.
    #[must_use]
    pub fn annotations(&self) -> Vec<(String, String)> {
        let mut entries = vec![
            ("assisted-sampling-tool".to_owned(), self.tool.name.clone()),
            (
                "assisted-sampling-tool-version".to_owned(),
                self.tool.version.clone(),
            ),
        ];
        match &self.model {
            ModelIdentity::Named {
                identity,
                version,
                snapshot,
            } => {
                entries.push(("assisted-sampling-model".to_owned(), identity.clone()));
                entries.push((
                    "assisted-sampling-model-version".to_owned(),
                    version.clone(),
                ));
                entries.push((
                    "assisted-sampling-model-snapshot".to_owned(),
                    match snapshot {
                        Snapshot::Pinned { snapshot } => snapshot.clone(),
                        Snapshot::NotPinned { reason } => format!("not pinned ({reason})"),
                    },
                ));
            }
            ModelIdentity::NotAModel { reason } => {
                entries.push((
                    "assisted-sampling-model".to_owned(),
                    format!("none ({reason})"),
                ));
            }
        }
        entries.push((
            "assisted-sampling-request".to_owned(),
            self.request.render(),
        ));
        entries.push(("assisted-sampling-date".to_owned(), self.date.to_string()));
        entries.push((
            "assisted-sampling-replayable".to_owned(),
            if self.is_replayable() { "yes" } else { "no" }.to_owned(),
        ));
        entries
    }

    /// The origin as text, deterministic for equal records.
    #[must_use]
    pub fn render(&self) -> String {
        let mut text = String::new();
        for (key, value) in self.annotations() {
            let _ = writeln!(text, "{key} = {value}");
        }
        text
    }
}

/// Why an origin record was refused.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum OriginError {
    /// A required field was blank.
    BlankField {
        /// The field.
        field: &'static str,
    },
    /// A model was claimed with no identity. There is no default model name.
    MissingModelIdentity,
    /// A model identity was given with no version.
    MissingModelVersion {
        /// The model whose version is missing.
        identity: String,
    },
    /// "No model" was recorded with no reason, which reads identically to an
    /// unfilled field.
    UnexplainedModelAbsence,
    /// A named model with no request parameters.
    ModelWithoutRequestParameters {
        /// The model named.
        identity: String,
    },
    /// `RequestParameters::recorded` was given an empty list.
    EmptyRequestParameters,
    /// The same request parameter twice.
    DuplicateRequestParameter {
        /// The repeated key.
        key: String,
    },
    /// A date that is not a well-formed, possible `YYYY-MM-DD`.
    MalformedDate {
        /// The text supplied.
        text: String,
        /// What was wrong with it.
        reason: &'static str,
    },
}

impl fmt::Display for OriginError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BlankField { field } => {
                write!(f, "origin field {field:?} is required and was left blank")
            }
            Self::MissingModelIdentity => f.write_str(
                "a proposal attributed to a model records no model identity; SPECS.md \
                 Section 9.5 item 4 requires one and there is no default to supply",
            ),
            Self::MissingModelVersion { identity } => write!(
                f,
                "model {identity:?} is recorded with no version; a hosted model is not \
                 reproducible by recording its name (SPECS.md Section 13)"
            ),
            Self::UnexplainedModelAbsence => f.write_str(
                "an origin records no model and no reason for it; \"written by a person\" \
                 and \"nobody filled this in\" must not read the same (ADR 0036)",
            ),
            Self::ModelWithoutRequestParameters { identity } => write!(
                f,
                "model {identity:?} is recorded with no request parameters; SPECS.md \
                 Section 13 requires them wherever a result passed through a model"
            ),
            Self::EmptyRequestParameters => f.write_str(
                "an empty request-parameter list is not an absence state; record \
                 `request_absence_reason` instead",
            ),
            Self::DuplicateRequestParameter { key } => {
                write!(f, "request parameter {key:?} appears twice")
            }
            Self::MalformedDate { text, reason } => {
                write!(f, "date {text:?} is not a usable date: {reason}")
            }
        }
    }
}

impl core::error::Error for OriginError {}

#[cfg(test)]
mod tests {
    use super::*;
    use robot_artifacts::manifest::is_bare_annotation_key;

    fn tool() -> ToolIdentity {
        ToolIdentity::new("proposal-fixture", "0.1.0").expect("a well-formed tool identity")
    }

    fn date() -> RecordedDate {
        RecordedDate::parse("2026-11-29").expect("a well-formed date")
    }

    fn no_model() -> ModelIdentity {
        ModelIdentity::not_a_model("no model is called anywhere in this workspace")
            .expect("a stated absence")
    }

    #[test]
    fn a_model_identity_without_a_name_is_refused_not_defaulted() {
        assert_eq!(
            ModelIdentity::named("  ", "2026-05", Snapshot::pinned("snap-1").unwrap()),
            Err(OriginError::MissingModelIdentity)
        );
        assert_eq!(
            ModelIdentity::named("some-model", "", Snapshot::pinned("snap-1").unwrap()),
            Err(OriginError::MissingModelVersion {
                identity: "some-model".to_owned(),
            })
        );
    }

    #[test]
    fn an_absent_model_must_say_why_it_is_absent() {
        assert_eq!(
            ModelIdentity::not_a_model("   "),
            Err(OriginError::UnexplainedModelAbsence)
        );
        assert!(no_model().identity().is_none());
        assert!(!no_model().is_model());
        assert!(no_model().is_replayable());
    }

    #[test]
    fn a_named_model_with_no_request_parameters_is_refused() {
        let model = ModelIdentity::named(
            "a-model",
            "1.0",
            Snapshot::not_pinned("the provider pins no snapshot").expect("a stated absence"),
        )
        .expect("a well-formed model identity");
        let err = ProposalOrigin::new(
            tool(),
            model,
            RequestParameters::not_applicable("none recorded").expect("a stated absence"),
            date(),
        )
        .expect_err("Section 13 requires request parameters for a model call");
        assert_eq!(
            err,
            OriginError::ModelWithoutRequestParameters {
                identity: "a-model".to_owned(),
            }
        );
    }

    #[test]
    fn an_unpinned_model_makes_the_origin_not_replayable() {
        let model = ModelIdentity::named(
            "a-model",
            "1.0",
            Snapshot::not_pinned("the provider pins no snapshot").expect("a stated absence"),
        )
        .expect("a well-formed model identity");
        let origin = ProposalOrigin::new(
            tool(),
            model,
            RequestParameters::recorded(vec![("temperature".to_owned(), "0".to_owned())])
                .expect("one parameter"),
            date(),
        )
        .expect("a well-formed origin");
        assert!(!origin.is_replayable());
        assert!(origin
            .render()
            .contains("assisted-sampling-replayable = no"));
    }

    #[test]
    fn a_date_is_parsed_and_an_impossible_one_is_refused() {
        assert_eq!(date().to_string(), "2026-11-29");
        assert_eq!(
            RecordedDate::parse("2024-02-29").map(RecordedDate::day),
            Ok(29)
        );
        for (text, reason) in [
            ("2023-02-29", "day is outside the month"),
            ("2026-13-01", "month is outside 1 to 12"),
            ("2026-11-00", "day is outside the month"),
            (
                "2026-1-9",
                "expected four-digit year and two-digit month and day",
            ),
            (
                "29-11-2026",
                "expected four-digit year and two-digit month and day",
            ),
            ("today", "expected YYYY-MM-DD"),
            ("2026-11-29-01", "expected YYYY-MM-DD"),
            ("20x6-11-29", "year is not a number"),
        ] {
            assert_eq!(
                RecordedDate::parse(text),
                Err(OriginError::MalformedDate {
                    text: text.to_owned(),
                    reason,
                }),
                "{text:?} was not refused as expected"
            );
        }
    }

    #[test]
    fn nothing_in_this_module_reads_a_clock_an_environment_or_a_process() {
        let source = include_str!("origin.rs");
        // Each needle is assembled from halves so that this test's own text is
        // not what it finds.
        for forbidden in [
            concat!("System", "Time"),
            concat!("Inst", "ant::now"),
            concat!("std::", "env"),
            concat!("env", "!("),
            concat!("Comm", "and::new"),
            concat!("UNIX_", "EPOCH"),
        ] {
            assert!(
                !source.contains(forbidden),
                "{forbidden} appears in origin.rs; ADR 0036 forbids discovering provenance"
            );
        }
    }

    #[test]
    fn request_parameters_are_held_in_key_order_with_duplicates_refused() {
        let request = RequestParameters::recorded(vec![
            ("top_p".to_owned(), "1".to_owned()),
            ("temperature".to_owned(), "0".to_owned()),
        ])
        .expect("two parameters");
        assert_eq!(request.render(), "temperature=0; top_p=1");
        assert_eq!(
            RequestParameters::recorded(vec![
                ("temperature".to_owned(), "0".to_owned()),
                ("temperature".to_owned(), "1".to_owned()),
            ]),
            Err(OriginError::DuplicateRequestParameter {
                key: "temperature".to_owned(),
            })
        );
        assert_eq!(
            RequestParameters::recorded(vec![]),
            Err(OriginError::EmptyRequestParameters)
        );
    }

    #[test]
    fn every_origin_annotation_key_is_one_a_run_record_can_write_back() {
        let origin = ProposalOrigin::new(
            tool(),
            no_model(),
            RequestParameters::not_applicable("the record was written by hand")
                .expect("a stated absence"),
            date(),
        )
        .expect("a well-formed origin");
        let annotations = origin.annotations();
        assert!(annotations
            .iter()
            .all(|(key, _)| is_bare_annotation_key(key)));
        for required in [
            "assisted-sampling-tool",
            "assisted-sampling-tool-version",
            "assisted-sampling-model",
            "assisted-sampling-request",
            "assisted-sampling-date",
        ] {
            assert!(
                annotations.iter().any(|(key, _)| key == required),
                "Section 9.5 item 4 requires {required} in the run record"
            );
        }
    }

    #[test]
    fn an_origin_survives_a_round_trip_through_a_section_13_run_record() {
        use robot_artifacts::hash::ContentId;
        use robot_artifacts::manifest::{
            ArtifactKind, ArtifactManifest, Environment, Lineage, SourceRevision,
            MANIFEST_SCHEMA_VERSION,
        };
        use robot_types::evidence::EvidenceState;
        use robot_types::schema::SchemaVersion;

        // Section 9.5 item 4 puts the origin "in the run record of Section
        // 13", and `robot_artifacts::ArtifactManifest` is that record here.
        // The round trip is what makes the claim checkable: an annotation that
        // cannot be read back is an origin that was not recorded.
        let origin = ProposalOrigin::new(
            tool(),
            no_model(),
            RequestParameters::not_applicable("the record was written by hand")
                .expect("a stated absence"),
            date(),
        )
        .expect("a well-formed origin");
        let mut record = ArtifactManifest {
            schema_version: MANIFEST_SCHEMA_VERSION,
            kind: ArtifactKind::Checkpoint,
            content: ContentId::of(b"a training run's checkpoint"),
            bytes: 27,
            content_schema_version: SchemaVersion::new(1, 0),
            lineage: Lineage::default(),
            environment: Environment {
                source_revision: SourceRevision::determined("git:0000000")
                    .expect("a determined revision"),
                environment_lock: "devenv.lock:0000000".to_owned(),
                toolchain: "rust-stable".to_owned(),
                host: "x86_64-unknown-linux-gnu".to_owned(),
                dependency_lock: "sha256:0".to_owned(),
            },
            evidence: EvidenceState::Unverified,
            annotations: Vec::new(),
        };
        for (key, value) in origin.annotations() {
            record
                .set_annotation(key, value)
                .expect("every origin key is a bare key");
        }
        let text = record.to_toml().expect("the record serializes");
        let read_back = ArtifactManifest::from_toml(&text).expect("the record reads back");
        for (key, value) in origin.annotations() {
            assert!(
                read_back
                    .annotations
                    .iter()
                    .any(|(k, v)| *k == key && *v == value),
                "the run record lost {key}"
            );
        }
    }

    #[test]
    fn a_tool_identity_cannot_be_blank_and_is_not_defaulted_to_this_crate() {
        assert_eq!(
            ToolIdentity::new("", "0.1.0"),
            Err(OriginError::BlankField { field: "tool" })
        );
        assert_eq!(
            ToolIdentity::new("a-tool", " "),
            Err(OriginError::BlankField {
                field: "tool_version"
            })
        );
    }
}
