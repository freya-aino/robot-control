//! The `proposal-set/1` record: the only producer of proposals in this
//! workspace.
//!
//! No model is called anywhere here and none should be. What SPECS.md Section
//! 9.5 needs implemented is the *discipline* — what a proposal may be, how it
//! enters, what is recorded about it — and a producer that can be driven from
//! a file or a test fixture is what makes that discipline exercisable. The
//! file is the untrusted input of Section 13, so it is parsed with
//! `robot_artifacts::toml`'s bounded subset, every unknown key is refused by
//! name rather than ignored, and a score-shaped key is refused before anything
//! is built ([`crate::sampling::proposal::ProposalError::ScoreLikeName`]).
//!
//! A record carries one origin and one or more proposals:
//!
//! ```toml
//! format = "proposal-set/1"
//!
//! [origin]
//! tool = "hand-written"
//! tool_version = "n/a"
//! date = "2026-11-29"
//! model_absence_reason = "no model is called anywhere in this workspace"
//! request_absence_reason = "the record was written by hand"
//!
//! [[proposal]]
//! kind = "randomization-range"
//! subject = "ground-friction"
//! note = "wider than the calibrated range; to be measured, not assumed"
//!
//! [proposal.parameters]
//! low = "0.6"
//! high = "1.4"
//! ```
//!
//! A model-produced record names the model instead:
//! `model_identity`, `model_version`, and either `model_snapshot` or
//! `model_not_pinned_reason`, with `[origin.request]` holding the request
//! parameters. The two forms are mutually exclusive, and a record that mixes
//! them is refused ([`FixtureError::ContradictoryOrigin`]) rather than read
//! with one half winning.

use core::fmt;
use std::fmt::Write as _;
use std::path::Path;

use robot_artifacts::toml::{self, Table, TomlError, Value};

use super::origin::{
    ModelIdentity, OriginError, ProposalOrigin, RecordedDate, RequestParameters, Snapshot,
    ToolIdentity,
};
use super::proposal::{
    score_like_token, Proposal, ProposalError, ProposalKind, ProposalSet, FORMAT,
};

/// Every key a `proposal-set/1` record may have at the top level.
pub const KNOWN_KEYS: &[&str] = &["format", "origin", "proposal"];

/// Every key `[origin]` may have.
pub const ORIGIN_KEYS: &[&str] = &[
    "tool",
    "tool_version",
    "date",
    "model_identity",
    "model_version",
    "model_snapshot",
    "model_not_pinned_reason",
    "model_absence_reason",
    "request",
    "request_absence_reason",
];

/// Every key one `[[proposal]]` may have.
pub const PROPOSAL_KEYS: &[&str] = &["kind", "subject", "note", "parameters"];

/// A parsed record: one origin and the set it attributes.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ProposalFixture {
    origin: ProposalOrigin,
    proposals: ProposalSet,
}

impl ProposalFixture {
    /// The origin every proposal in this record shares.
    #[must_use]
    pub const fn origin(&self) -> &ProposalOrigin {
        &self.origin
    }

    /// The candidates, in canonical order.
    #[must_use]
    pub const fn proposals(&self) -> &ProposalSet {
        &self.proposals
    }

    /// The record as `proposal-set/1` text.
    ///
    /// Not a byte-for-byte reproduction of the input — the canonical order and
    /// the key order are imposed — but a fixed point: parsing the output
    /// yields an equal record, which
    /// `a_record_round_trips_through_its_own_text` asserts. The origin is
    /// written in full, not as a comment: a proposal set whose origin did not
    /// survive a round trip would lose exactly what Section 9.5 item 4
    /// requires.
    #[must_use]
    pub fn render(&self) -> String {
        let mut text = format!("format = {FORMAT:?}\n\n[origin]\n");
        let _ = writeln!(text, "tool = {:?}", self.origin.tool().name());
        let _ = writeln!(text, "tool_version = {:?}", self.origin.tool().version());
        let _ = writeln!(text, "date = {:?}", self.origin.date().to_string());
        match self.origin.model() {
            ModelIdentity::Named {
                identity,
                version,
                snapshot,
            } => {
                let _ = writeln!(text, "model_identity = {identity:?}");
                let _ = writeln!(text, "model_version = {version:?}");
                match snapshot {
                    Snapshot::Pinned { snapshot } => {
                        let _ = writeln!(text, "model_snapshot = {snapshot:?}");
                    }
                    Snapshot::NotPinned { reason } => {
                        let _ = writeln!(text, "model_not_pinned_reason = {reason:?}");
                    }
                }
            }
            ModelIdentity::NotAModel { reason } => {
                let _ = writeln!(text, "model_absence_reason = {reason:?}");
            }
        }
        match self.origin.request() {
            RequestParameters::NotApplicable { reason } => {
                let _ = writeln!(text, "request_absence_reason = {reason:?}");
            }
            RequestParameters::Recorded(entries) => {
                text.push_str("\n[origin.request]\n");
                for (key, value) in entries {
                    let _ = writeln!(text, "{key} = {value:?}");
                }
            }
        }
        for proposal in self.proposals.proposals() {
            let _ = write!(
                text,
                "\n[[proposal]]\nkind = {:?}\nsubject = {:?}\nnote = {:?}\n\n\
                 [proposal.parameters]\n",
                proposal.kind().name(),
                proposal.subject().as_str(),
                proposal.note()
            );
            for (key, value) in proposal.parameters() {
                let _ = writeln!(text, "{} = {:?}", key.as_str(), value);
            }
        }
        text
    }
}

/// Reads and parses a `proposal-set/1` record from a file.
///
/// The file-driven half of the producer: a proposal set is authored or
/// generated elsewhere, offline, and enters as bytes that are validated before
/// anything reads them (SPECS.md Section 13's untrusted input).
///
/// # Errors
///
/// [`FixtureError::Unreadable`] naming the path, or any
/// [`parse_proposal_set`] refusal. An unreadable record is not substituted
/// with an empty one.
pub fn read_proposal_set(path: &Path) -> Result<ProposalFixture, FixtureError> {
    let text = std::fs::read_to_string(path).map_err(|error| FixtureError::Unreadable {
        path: path.display().to_string(),
        error: error.to_string(),
    })?;
    parse_proposal_set(&text)
}

/// Parses a `proposal-set/1` record.
///
/// # Errors
///
/// [`FixtureError`], naming the key, the kind or the field at fault. Nothing
/// is defaulted: a missing `format`, an unknown key, a score-shaped key, a
/// mixed origin and a malformed date are each refused separately.
pub fn parse_proposal_set(text: &str) -> Result<ProposalFixture, FixtureError> {
    let table = toml::parse(text)?;
    let unknown = table.unknown_keys(KNOWN_KEYS);
    if let Some(key) = unknown.first() {
        return Err(FixtureError::UnknownKey {
            table: "",
            key: key.clone(),
        });
    }
    let format = table.require_str("format")?;
    if format != FORMAT {
        return Err(FixtureError::WrongFormat {
            found: format.to_owned(),
        });
    }
    let origin = parse_origin(table.require_table("origin")?)?;
    let entries = table.require_array("proposal")?;
    if entries.is_empty() {
        return Err(FixtureError::Proposal(ProposalError::EmptySet));
    }
    let mut proposals = Vec::with_capacity(entries.len());
    for entry in entries {
        let Value::Table(entry) = entry else {
            return Err(FixtureError::ProposalNotATable {
                found: entry.type_name(),
            });
        };
        proposals.push(parse_proposal(entry)?);
    }
    Ok(ProposalFixture {
        origin,
        proposals: ProposalSet::new(proposals)?,
    })
}

fn parse_origin(table: &Table) -> Result<ProposalOrigin, FixtureError> {
    if let Some(key) = table.unknown_keys(ORIGIN_KEYS).first() {
        return Err(FixtureError::UnknownKey {
            table: "origin",
            key: key.clone(),
        });
    }
    let tool = ToolIdentity::new(
        table.require_str("tool")?,
        table.require_str("tool_version")?,
    )?;
    let date = RecordedDate::parse(table.require_str("date")?)?;
    let model = parse_model(table)?;
    let request = parse_request(table)?;
    Ok(ProposalOrigin::new(tool, model, request, date)?)
}

/// The model half of an origin: named, or a stated absence, never both and
/// never neither.
fn parse_model(table: &Table) -> Result<ModelIdentity, FixtureError> {
    let identity = table.get("model_identity");
    let absence = table.get("model_absence_reason");
    match (identity, absence) {
        (Some(_), Some(_)) => Err(FixtureError::ContradictoryOrigin {
            named: "model_identity",
            absent: "model_absence_reason",
        }),
        (None, None) => Err(FixtureError::OriginSaysNothingAboutAModel),
        (None, Some(_)) => Ok(ModelIdentity::not_a_model(
            table.require_str("model_absence_reason")?,
        )?),
        (Some(_), None) => {
            let snapshot = match (
                table.get("model_snapshot"),
                table.get("model_not_pinned_reason"),
            ) {
                (Some(_), Some(_)) => {
                    return Err(FixtureError::ContradictoryOrigin {
                        named: "model_snapshot",
                        absent: "model_not_pinned_reason",
                    })
                }
                (Some(_), None) => Snapshot::pinned(table.require_str("model_snapshot")?)?,
                (None, Some(_)) => {
                    Snapshot::not_pinned(table.require_str("model_not_pinned_reason")?)?
                }
                (None, None) => return Err(FixtureError::OriginSaysNothingAboutASnapshot),
            };
            Ok(ModelIdentity::named(
                table.require_str("model_identity")?,
                table.require_str("model_version")?,
                snapshot,
            )?)
        }
    }
}

fn parse_request(table: &Table) -> Result<RequestParameters, FixtureError> {
    match (table.get("request"), table.get("request_absence_reason")) {
        (Some(_), Some(_)) => Err(FixtureError::ContradictoryOrigin {
            named: "request",
            absent: "request_absence_reason",
        }),
        (None, None) => Err(FixtureError::OriginSaysNothingAboutARequest),
        (None, Some(_)) => Ok(RequestParameters::not_applicable(
            table.require_str("request_absence_reason")?,
        )?),
        (Some(_), None) => {
            let request = table.require_table("request")?;
            let mut entries = Vec::with_capacity(request.len());
            for (key, value) in request.iter() {
                entries.push((key.to_owned(), string_value("request", key, value)?));
            }
            Ok(RequestParameters::recorded(entries)?)
        }
    }
}

fn parse_proposal(table: &Table) -> Result<Proposal, FixtureError> {
    if let Some(key) = table.unknown_keys(PROPOSAL_KEYS).first() {
        return Err(FixtureError::UnknownKey {
            table: "proposal",
            key: key.clone(),
        });
    }
    let kind_text = table.require_str("kind")?;
    let kind = ProposalKind::parse(kind_text).ok_or_else(|| FixtureError::UnknownKind {
        found: kind_text.to_owned(),
    })?;
    let subject = table.require_str("subject")?.to_owned();
    let note = table.require_str("note")?.to_owned();
    let parameters = table.require_table("parameters")?;
    let mut entries = Vec::with_capacity(parameters.len());
    for (key, value) in parameters.iter() {
        // Checked here as well as in `Proposal::new` so that the refusal names
        // the key as the *file* spells it, before anything is built from it.
        if let Some(token) = score_like_token(key) {
            return Err(FixtureError::Proposal(ProposalError::ScoreLikeName {
                field: "parameter",
                name: key.to_owned(),
                token,
            }));
        }
        entries.push((key.to_owned(), string_value("parameters", key, value)?));
    }
    Ok(Proposal::new(kind, &subject, entries, note)?)
}

/// A parameter value, refusing a non-string.
///
/// Values are text on purpose: a proposal carries the text a configuration
/// would hold, and a number in the record would be a number a consumer could
/// sort on. The refusal says so rather than coercing.
fn string_value(table: &'static str, key: &str, value: &Value) -> Result<String, FixtureError> {
    value
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| FixtureError::NonTextValue {
            table,
            key: key.to_owned(),
            found: value.type_name(),
        })
}

/// Why a `proposal-set/1` record was refused.
///
/// `Eq` is not derived: `robot_artifacts::toml::TomlError` is only `PartialEq`,
/// because a TOML float value may be `nan`.
#[derive(Clone, PartialEq, Debug)]
pub enum FixtureError {
    /// The record could not be read from its path.
    Unreadable {
        /// The path given.
        path: String,
        /// The underlying I/O error, displayed.
        error: String,
    },
    /// The file is not in the parsed TOML subset, or a key is missing or of
    /// the wrong type.
    Toml(TomlError),
    /// A key outside the known set for its table.
    UnknownKey {
        /// The table, empty for the top level.
        table: &'static str,
        /// The offending key.
        key: String,
    },
    /// The record's `format` is not [`FORMAT`].
    WrongFormat {
        /// The format found.
        found: String,
    },
    /// A `kind` outside SPECS.md Section 9.5 item 1's list.
    UnknownKind {
        /// The kind found.
        found: String,
    },
    /// A `[[proposal]]` entry that is not a table.
    ProposalNotATable {
        /// What it was instead.
        found: &'static str,
    },
    /// A value that must be text was a number, boolean or array.
    NonTextValue {
        /// The table it is in.
        table: &'static str,
        /// The key.
        key: String,
        /// What it was instead.
        found: &'static str,
    },
    /// The origin states a fact and its absence at once.
    ContradictoryOrigin {
        /// The key naming the thing.
        named: &'static str,
        /// The key declaring it absent.
        absent: &'static str,
    },
    /// The origin says neither which model produced the proposals nor that
    /// none did.
    OriginSaysNothingAboutAModel,
    /// A named model with neither a pinned snapshot nor a reason for the
    /// absence of one.
    OriginSaysNothingAboutASnapshot,
    /// The origin records neither request parameters nor their absence.
    OriginSaysNothingAboutARequest,
    /// A proposal or set was refused.
    Proposal(ProposalError),
    /// An origin field was refused.
    Origin(OriginError),
}

impl From<TomlError> for FixtureError {
    fn from(error: TomlError) -> Self {
        Self::Toml(error)
    }
}

impl From<ProposalError> for FixtureError {
    fn from(error: ProposalError) -> Self {
        Self::Proposal(error)
    }
}

impl From<OriginError> for FixtureError {
    fn from(error: OriginError) -> Self {
        Self::Origin(error)
    }
}

impl fmt::Display for FixtureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unreadable { path, error } => {
                write!(f, "{FORMAT} record at {path:?} could not be read: {error}")
            }
            Self::Toml(error) => write!(f, "{FORMAT} record does not parse: {error}"),
            Self::UnknownKey { table, key } => {
                if table.is_empty() {
                    write!(f, "unknown key {key:?} in a {FORMAT} record")
                } else {
                    write!(f, "unknown key {key:?} in [{table}]")
                }
            }
            Self::WrongFormat { found } => {
                write!(f, "format is {found:?}, not {FORMAT:?}")
            }
            Self::UnknownKind { found } => write!(
                f,
                "{found:?} is not one of the proposal kinds SPECS.md Section 9.5 item 1 admits"
            ),
            Self::ProposalNotATable { found } => {
                write!(f, "a [[proposal]] entry is a {found}, not a table")
            }
            Self::NonTextValue { table, key, found } => write!(
                f,
                "{table} key {key:?} is a {found}; a proposal carries the text a configuration \
                 would hold, so that nothing can order a set by it"
            ),
            Self::ContradictoryOrigin { named, absent } => write!(
                f,
                "the origin sets both {named:?} and {absent:?}; an absence is a state, and a \
                 record stating both is refused rather than read with one half winning"
            ),
            Self::OriginSaysNothingAboutAModel => write!(
                f,
                "the origin sets neither \"model_identity\" nor \"model_absence_reason\"; \
                 SPECS.md Section 9.5 item 4 requires the model identity, and its absence is \
                 recorded with a reason, never left blank"
            ),
            Self::OriginSaysNothingAboutASnapshot => write!(
                f,
                "a named model sets neither \"model_snapshot\" nor \
                 \"model_not_pinned_reason\"; SPECS.md Section 13 requires the record to state \
                 that a result is not replayable when the provider pins nothing"
            ),
            Self::OriginSaysNothingAboutARequest => write!(
                f,
                "the origin sets neither \"request\" nor \"request_absence_reason\"; SPECS.md \
                 Section 9.5 item 4 requires the request parameters"
            ),
            Self::Proposal(error) => error.fmt(f),
            Self::Origin(error) => error.fmt(f),
        }
    }
}

impl core::error::Error for FixtureError {}

#[cfg(test)]
mod tests {
    use super::*;

    const HAND_WRITTEN: &str = r#"
format = "proposal-set/1"

[origin]
tool = "hand-written"
tool_version = "n/a"
date = "2026-11-29"
model_absence_reason = "no model is called anywhere in this workspace"
request_absence_reason = "the record was written by hand"

[[proposal]]
kind = "randomization-range"
subject = "ground-friction"
note = "wider than the calibrated range; to be measured, not assumed"

[proposal.parameters]
low = "0.6"
high = "1.4"

[[proposal]]
kind = "expressive-style"
subject = "guard-high"
note = "a style variation for Section 12.5, offered to the arbiter"

[proposal.parameters]
guard_height = "high"
"#;

    #[test]
    fn a_hand_written_record_parses_with_its_absences_stated() {
        let fixture = parse_proposal_set(HAND_WRITTEN).expect("a well-formed record");
        assert_eq!(fixture.proposals().len(), 2);
        assert_eq!(
            fixture.proposals().kinds(),
            vec![
                ProposalKind::RandomizationRange,
                ProposalKind::ExpressiveStyle
            ]
        );
        assert!(!fixture.origin().model().is_model());
        assert!(fixture.origin().is_replayable());
        assert_eq!(fixture.origin().date().to_string(), "2026-11-29");
        let friction = fixture
            .proposals()
            .of_kind(ProposalKind::RandomizationRange)
            .next()
            .expect("the friction proposal");
        assert_eq!(friction.parameter("low"), Some("0.6"));
        assert_eq!(friction.parameter("high"), Some("1.4"));
    }

    #[test]
    fn a_record_round_trips_through_its_own_text() {
        let once = parse_proposal_set(HAND_WRITTEN).expect("a well-formed record");
        let rendered = once.render();
        let twice = parse_proposal_set(&rendered).expect("the rendered record parses");
        assert_eq!(
            once.proposals(),
            twice.proposals(),
            "the rendered proposals differ from the parsed ones"
        );
        assert_eq!(rendered, twice.render(), "rendering is not a fixed point");
    }

    #[test]
    fn a_scored_record_is_refused_naming_the_key_in_the_file() {
        let text = HAND_WRITTEN.replace("low = \"0.6\"", "score = \"0.91\"");
        let err = parse_proposal_set(&text).expect_err("a scored record is refused");
        assert_eq!(
            err,
            FixtureError::Proposal(ProposalError::ScoreLikeName {
                field: "parameter",
                name: "score".to_owned(),
                token: "score",
            })
        );
        assert!(err.to_string().contains("Section 9.5 item 1"));
    }

    #[test]
    fn a_numeric_parameter_is_refused_rather_than_coerced() {
        let text = HAND_WRITTEN.replace("low = \"0.6\"", "low = 0.6");
        assert_eq!(
            parse_proposal_set(&text),
            Err(FixtureError::NonTextValue {
                table: "parameters",
                key: "low".to_owned(),
                found: "float",
            })
        );
    }

    #[test]
    fn an_unknown_key_is_refused_rather_than_ignored() {
        let text = HAND_WRITTEN.replace("tool = \"hand-written\"", "tool = \"x\"\nranking = \"1\"");
        assert_eq!(
            parse_proposal_set(&text),
            Err(FixtureError::UnknownKey {
                table: "origin",
                key: "ranking".to_owned(),
            })
        );
        let text = HAND_WRITTEN.replace(
            "kind = \"randomization-range\"",
            "kind = \"prior\"\nrank = \"1\"",
        );
        assert_eq!(
            parse_proposal_set(&text),
            Err(FixtureError::UnknownKey {
                table: "proposal",
                key: "rank".to_owned(),
            })
        );
    }

    #[test]
    fn an_unknown_kind_is_refused_by_name() {
        let text = HAND_WRITTEN.replace("kind = \"expressive-style\"", "kind = \"threshold\"");
        assert_eq!(
            parse_proposal_set(&text),
            Err(FixtureError::UnknownKind {
                found: "threshold".to_owned(),
            })
        );
    }

    #[test]
    fn an_origin_silent_about_the_model_is_refused() {
        let text = HAND_WRITTEN.replace(
            "model_absence_reason = \"no model is called anywhere in this workspace\"\n",
            "",
        );
        assert_eq!(
            parse_proposal_set(&text),
            Err(FixtureError::OriginSaysNothingAboutAModel)
        );
    }

    #[test]
    fn an_origin_both_naming_a_model_and_denying_one_is_refused() {
        let text = HAND_WRITTEN.replace(
            "model_absence_reason =",
            "model_identity = \"a-model\"\nmodel_version = \"1.0\"\nmodel_absence_reason =",
        );
        assert_eq!(
            parse_proposal_set(&text),
            Err(FixtureError::ContradictoryOrigin {
                named: "model_identity",
                absent: "model_absence_reason",
            })
        );
    }

    /// A record of the shape a model-produced proposal set would have, if one
    /// were ever produced. None is — no model is called anywhere in this
    /// workspace — and this fixture exists so that the record's refusals and
    /// its Section 13 replayability statement are exercised rather than
    /// described.
    const MODEL_ATTRIBUTED: &str = r#"
format = "proposal-set/1"

[origin]
tool = "an-offline-sampling-tool"
tool_version = "0.0.0"
date = "2026-11-29"
model_identity = "a-model"
model_version = "1.0"
model_not_pinned_reason = "the provider guarantees no pinned snapshot"

[origin.request]
temperature = "0"
prompt_digest = "sha256:0"

[[proposal]]
kind = "opponent"
subject = "snapshot-400"
note = "a historical opponent variation; held-out opponents are fixed elsewhere"

[proposal.parameters]
snapshot = "iter-400"
"#;

    #[test]
    fn a_model_record_without_a_snapshot_state_is_refused() {
        let text = HAND_WRITTEN
            .replace(
                "model_absence_reason = \"no model is called anywhere in this workspace\"",
                "model_identity = \"a-model\"\nmodel_version = \"1.0\"",
            )
            .replace(
                "request_absence_reason = \"the record was written by hand\"",
                "[origin.request]\ntemperature = \"0\"",
            );
        assert_eq!(
            parse_proposal_set(&text),
            Err(FixtureError::OriginSaysNothingAboutASnapshot)
        );
    }

    #[test]
    fn a_model_record_states_its_request_parameters_and_its_replayability() {
        let fixture = parse_proposal_set(MODEL_ATTRIBUTED).expect("a model-attributed record");
        assert_eq!(fixture.origin().model().identity(), Some("a-model"));
        assert_eq!(fixture.origin().model().version(), Some("1.0"));
        assert_eq!(
            fixture.origin().request().render(),
            "prompt_digest=sha256:0; temperature=0"
        );
        assert!(
            !fixture.origin().is_replayable(),
            "an unpinned provider left the record replayable; SPECS.md Section 13 requires \
             the record to say so"
        );
        let again = parse_proposal_set(&fixture.render()).expect("the rendered record parses");
        assert_eq!(
            fixture, again,
            "a model origin did not survive a round trip"
        );
    }

    #[test]
    fn a_model_record_with_no_version_is_refused_not_defaulted() {
        let missing = MODEL_ATTRIBUTED.replace("model_version = \"1.0\"\n", "");
        assert!(
            matches!(parse_proposal_set(&missing), Err(FixtureError::Toml(_))),
            "a record with no model_version parsed"
        );
        let blank = MODEL_ATTRIBUTED.replace("model_version = \"1.0\"", "model_version = \"  \"");
        assert_eq!(
            parse_proposal_set(&blank),
            Err(FixtureError::Origin(OriginError::MissingModelVersion {
                identity: "a-model".to_owned(),
            }))
        );
    }

    #[test]
    fn a_record_is_read_from_a_file_and_a_missing_one_names_its_path() {
        let unique = format!(
            "robot-devtools-proposal-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        );
        let dir = std::env::temp_dir().join(unique);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let path = dir.join("proposals.toml");
        std::fs::write(&path, HAND_WRITTEN).expect("write the record");
        let from_file = read_proposal_set(&path).expect("the record reads");
        assert_eq!(
            from_file,
            parse_proposal_set(HAND_WRITTEN).expect("the same record parses")
        );
        let missing = dir.join("absent.toml");
        match read_proposal_set(&missing) {
            Err(FixtureError::Unreadable { path, .. }) => {
                assert_eq!(path, missing.display().to_string());
            }
            other => panic!("a missing record was not refused by path: {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_record_in_another_format_is_refused() {
        let text = HAND_WRITTEN.replace("proposal-set/1", "proposal-set/2");
        assert_eq!(
            parse_proposal_set(&text),
            Err(FixtureError::WrongFormat {
                found: "proposal-set/2".to_owned(),
            })
        );
    }

    #[test]
    fn two_proposals_for_the_same_subject_are_refused_at_the_set_level() {
        let text = HAND_WRITTEN
            .replace("subject = \"guard-high\"", "subject = \"ground-friction\"")
            .replace(
                "kind = \"expressive-style\"",
                "kind = \"randomization-range\"",
            );
        assert_eq!(
            parse_proposal_set(&text),
            Err(FixtureError::Proposal(ProposalError::DuplicateProposal {
                kind: ProposalKind::RandomizationRange,
                subject: "ground-friction".to_owned(),
            }))
        );
    }
}
