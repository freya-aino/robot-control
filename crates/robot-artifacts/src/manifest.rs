//! Artifact manifests, lineage and promotion with a last-known-good artifact.
//!
//! SPECS.md Section 13: "Promotion includes compatibility validation, evaluation
//! report and an immediately available last-known-good artifact." The hazard
//! register in Section 12.2 names "Wrong artifact deployed" with the control
//! "Refuse to activate; last-known-good bundle available immediately".
//!
//! [`PromotionLedger`] is that mechanism: it records which artifact is current,
//! keeps the previous one reachable, and can roll back without consulting
//! anything external.
//!
//! Section 13 also requires that "every run records source revision … A run
//! whose environment cannot be named is not reproducible, whatever else it
//! recorded." [`SourceRevision`] is how this module keeps that answerable after
//! the fact: the revision is a state, so a record that does not know its
//! revision says so instead of writing the placeholder `"unknown"`, which read
//! identically whether the revision was undeterminable or the caller never
//! supplied one.
//!
//! **Migration.** Both of this crate's refusal conventions apply, each where it
//! fits. The schema convention carries the format change —
//! [`MANIFEST_SCHEMA_VERSION`] is `1.1`, since the new `source_revision`
//! absence states are an additive key that a `1.0` reader must refuse rather
//! than guess at — and a `1.1` reader still reads every `1.0` manifest. The
//! named-refusal convention carries the one value it cannot read: a `1.0`
//! manifest whose `source_revision` is the placeholder `"unknown"` is refused
//! by [`ManifestError::PlaceholderSourceRevision`], because reading it as a
//! determined revision would launder exactly the ambiguity this change
//! removes, and picking an absence state for it would invent provenance.

use crate::hash::ContentId;
use crate::toml::{self, Table, TomlError, Value};
use core::fmt;
use robot_types::evidence::EvidenceState;
use robot_types::schema::SchemaVersion;

/// The schema version this crate writes for artifact manifests.
///
/// `1.1` added the recorded-absence states of [`SourceRevision`], which a `1.0`
/// reader would see as a missing `source_revision` key. A `1.1` reader still
/// reads every `1.0` manifest (`SchemaVersion::can_read`), with the one
/// exception named by [`ManifestError::PlaceholderSourceRevision`].
pub const MANIFEST_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 1);

/// What kind of artifact a manifest describes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ArtifactKind {
    /// A canonical motion record.
    MotionRecord,
    /// A retargeted robot reference motion.
    RobotReference,
    /// A recorded robot or simulator episode.
    Episode,
    /// A deployable policy bundle.
    PolicyBundle,
    /// A training checkpoint.
    Checkpoint,
    /// An evaluation report.
    EvaluationReport,
    /// A robot profile.
    RobotProfile,
    /// An acceptance profile.
    AcceptanceProfile,
    /// A skill manifest.
    SkillManifest,
}

impl ArtifactKind {
    /// All kinds.
    pub const ALL: [Self; 9] = [
        Self::MotionRecord,
        Self::RobotReference,
        Self::Episode,
        Self::PolicyBundle,
        Self::Checkpoint,
        Self::EvaluationReport,
        Self::RobotProfile,
        Self::AcceptanceProfile,
        Self::SkillManifest,
    ];

    /// The canonical identifier used in manifests.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::MotionRecord => "motion-record",
            Self::RobotReference => "robot-reference",
            Self::Episode => "episode",
            Self::PolicyBundle => "policy-bundle",
            Self::Checkpoint => "checkpoint",
            Self::EvaluationReport => "evaluation-report",
            Self::RobotProfile => "robot-profile",
            Self::AcceptanceProfile => "acceptance-profile",
            Self::SkillManifest => "skill-manifest",
        }
    }

    /// Parses an identifier.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.id() == text)
    }

    /// Whether promotion of this kind requires an evaluation report.
    #[must_use]
    pub const fn promotion_requires_report(self) -> bool {
        matches!(self, Self::PolicyBundle)
    }
}

/// What a run record knows about the source revision it was built from.
///
/// SPECS.md Section 13 requires every run to record its source revision, and
/// Section 3's evidence discipline requires a record to say what it knows
/// rather than to read plausibly. A single string field cannot do both: a
/// revision that could not be determined, a producer that chose not to record
/// one, and a caller that supplied nothing all collapse into the same text —
/// which is how the placeholder `"unknown"` came to stand for all three. The
/// three are therefore states of this type, not values of a string.
///
/// This type does not determine a revision. Section 2's dependency closure
/// admits no process launch for it, so nothing here shells out to `git` or
/// reads the environment: a revision arrives from the caller or it is absent,
/// and absence is recorded as absence.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum SourceRevision {
    /// The revision was determined and is this text, for example `git:d67a672`.
    ///
    /// Build it through [`SourceRevision::determined`], which refuses blank
    /// text and the legacy `"unknown"` placeholder; [`ArtifactManifest::from_toml`]
    /// applies the same refusal to a manifest read from disk.
    Determined(String),
    /// The producer could not determine a revision and says so, with its
    /// reason — a build from an exported tarball rather than a checkout, say.
    ///
    /// This is a deliberate record of absence, not a failure to record: the
    /// reason is required, and [`SourceRevision::not_recorded`] refuses a blank
    /// one.
    NotRecorded {
        /// Why no revision could be determined.
        reason: String,
    },
    /// Nothing was supplied, and no reason was given either.
    ///
    /// The weakest of the three states, and the one a reader must be able to
    /// tell from the other two: it says the record was never populated, which
    /// is a defect in the producing caller rather than a fact about the build.
    Absent,
}

impl SourceRevision {
    /// The placeholder this crate and `robot-learn` historically wrote in place
    /// of a revision, refused by name rather than read as one.
    pub const PLACEHOLDER: &'static str = "unknown";

    /// A determined revision.
    ///
    /// Refuses blank text, and refuses [`SourceRevision::PLACEHOLDER`] in any
    /// letter case, because neither names a revision.
    pub fn determined(text: impl Into<String>) -> Result<Self, ManifestError> {
        let text = text.into();
        let trimmed = text.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case(Self::PLACEHOLDER) {
            return Err(ManifestError::PlaceholderSourceRevision { text });
        }
        Ok(Self::Determined(text))
    }

    /// A deliberately unrecorded revision, with the reason it is unrecorded.
    ///
    /// Refuses a blank reason: "not recorded" without a reason is
    /// [`SourceRevision::Absent`], and the two must stay distinguishable.
    pub fn not_recorded(reason: impl Into<String>) -> Result<Self, ManifestError> {
        let reason = reason.into();
        if reason.trim().is_empty() {
            return Err(ManifestError::UnexplainedSourceRevision);
        }
        Ok(Self::NotRecorded { reason })
    }

    /// The revision text, when one was determined.
    #[must_use]
    pub fn revision(&self) -> Option<&str> {
        match self {
            Self::Determined(text) => Some(text),
            Self::NotRecorded { .. } | Self::Absent => None,
        }
    }

    /// The stated reason, when the producer deliberately recorded no revision.
    #[must_use]
    pub fn reason(&self) -> Option<&str> {
        match self {
            Self::NotRecorded { reason } => Some(reason),
            Self::Determined(_) | Self::Absent => None,
        }
    }

    /// Whether a revision was determined.
    ///
    /// This is the reproducibility question of SPECS.md Section 13, and it is
    /// false for both absence states: an honest record of absence is still a
    /// record of a run that cannot be reproduced from its revision.
    #[must_use]
    pub const fn is_determined(&self) -> bool {
        matches!(self, Self::Determined(_))
    }

    /// A stable identifier for the state, for reports and messages.
    #[must_use]
    pub const fn state(&self) -> &'static str {
        match self {
            Self::Determined(_) => "determined",
            Self::NotRecorded { .. } => "not-recorded",
            Self::Absent => "absent",
        }
    }
}

impl fmt::Display for SourceRevision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Determined(text) => write!(f, "determined: {text}"),
            Self::NotRecorded { reason } => write!(f, "deliberately not recorded: {reason}"),
            Self::Absent => write!(f, "absent: the producing caller supplied nothing"),
        }
    }
}

/// Where a run executed, recorded so a result can be reproduced.
///
/// SPECS.md Section 13: "Every run records source revision, compiler/toolchain,
/// the `devenv.lock` revision that supplied it, dependency lock, hardware/driver
/// details, seeds, data hashes … A run whose environment cannot be named is not
/// reproducible, whatever else it recorded."
#[derive(Clone, PartialEq, Debug)]
pub struct Environment {
    /// Source revision of this repository, or the recorded absence of one.
    pub source_revision: SourceRevision,
    /// `devenv.lock` revision, per SPECS.md Section 2.2 item 1.
    pub environment_lock: String,
    /// Rust toolchain identity.
    pub toolchain: String,
    /// Host platform triple.
    pub host: String,
    /// Dependency lock digest.
    pub dependency_lock: String,
}

impl Environment {
    /// The first field that does not name what it is supposed to name, if any.
    ///
    /// A run whose environment cannot be named is not reproducible, so the
    /// refusal names the field rather than reporting that something, somewhere,
    /// was missing. A `source_revision` in either absence state of
    /// [`SourceRevision`] counts as unnamed here: the record is honest, and the
    /// run is still not reproducible from it.
    #[must_use]
    pub fn unnamed_field(&self) -> Option<&'static str> {
        if !self.source_revision.is_determined() {
            return Some("source_revision");
        }
        self.blank_text_field()
    }

    /// The first of the free-text environment fields written blank.
    ///
    /// Separate from [`Environment::unnamed_field`] because a blank string is a
    /// malformed record, which parsing refuses, while an absent revision is a
    /// well-formed record of an irreproducible run, which parsing accepts and
    /// promotion refuses.
    fn blank_text_field(&self) -> Option<&'static str> {
        [
            ("environment_lock", &self.environment_lock),
            ("toolchain", &self.toolchain),
            ("host", &self.host),
            ("dependency_lock", &self.dependency_lock),
        ]
        .into_iter()
        .find(|(_, value)| value.trim().is_empty())
        .map(|(field, _)| field)
    }

    /// Whether every field is populated.
    ///
    /// A run whose environment cannot be named is not reproducible, so this is
    /// checked rather than assumed.
    #[must_use]
    pub fn is_named(&self) -> bool {
        self.unnamed_field().is_none()
    }
}

/// The inputs an artifact was derived from.
#[derive(Clone, Default, PartialEq, Debug)]
pub struct Lineage {
    /// Content identities of the artifacts this one was derived from.
    pub inputs: Vec<ContentId>,
    /// Identity of the configuration used.
    pub config: Option<ContentId>,
    /// Identifier of the run that produced the artifact.
    pub run_id: String,
    /// Named held-out sets excluded from the inputs.
    ///
    /// SPECS.md Section 9.7.2 item 3 requires held-out exclusion to be "tested,
    /// not asserted"; naming them here is what the test checks against.
    pub held_out: Vec<String>,
}

impl Lineage {
    /// Whether `candidate` is among this artifact's inputs, transitively
    /// through `resolve`.
    ///
    /// Used to test held-out exclusion: a corpus that reaches an evaluation
    /// episode through two hops is still reaching it.
    pub fn depends_on(
        &self,
        candidate: &ContentId,
        resolve: &dyn Fn(&ContentId) -> Option<Lineage>,
        max_depth: usize,
    ) -> bool {
        if max_depth == 0 {
            return false;
        }
        if self.inputs.contains(candidate) {
            return true;
        }
        self.inputs.iter().any(|input| {
            resolve(input).is_some_and(|l| l.depends_on(candidate, resolve, max_depth - 1))
        })
    }
}

/// A manifest describing one artifact.
#[derive(Clone, PartialEq, Debug)]
pub struct ArtifactManifest {
    /// Schema version of the manifest.
    pub schema_version: SchemaVersion,
    /// What the artifact is.
    pub kind: ArtifactKind,
    /// Identity of the artifact's content blob.
    pub content: ContentId,
    /// Size of the blob in bytes.
    pub bytes: u64,
    /// Schema version of the *content*, which differs from the manifest's own.
    pub content_schema_version: SchemaVersion,
    /// Where it came from.
    pub lineage: Lineage,
    /// Where it was produced.
    pub environment: Environment,
    /// Evidence state of the claims this artifact carries.
    pub evidence: EvidenceState,
    /// Free-form, namespaced annotations preserved across a round trip.
    ///
    /// Each key MUST be a bare key as [`is_bare_annotation_key`] defines it,
    /// because an annotation key becomes a TOML key on disk and only a bare key
    /// survives the trip back. The field stays public for construction, so the
    /// invariant is checked rather than assumed: build an entry through
    /// [`ArtifactManifest::set_annotation`], which refuses an unwritable key at
    /// the call site, or ask [`ArtifactManifest::unwritable_annotation_key`]
    /// before writing. A key that got past both never reaches a file —
    /// [`ArtifactManifest::to_toml`] refuses to serialize it — and one already
    /// on disk, written by an older build or by hand, is refused on read by
    /// [`ManifestError::UnreadableAnnotation`] rather than dropped.
    pub annotations: Vec<(String, String)>,
}

/// Whether `key` is a bare key this crate's TOML subset writes and reads back.
///
/// An annotation key is written verbatim as a TOML key, so the admissible set
/// is not a matter of taste: it is exactly what the reader accepts as one key.
/// `crate::toml`'s `bare_key` consumes a non-empty run of ASCII alphanumerics,
/// `_` and `-`, refuses a leading `"` as the unsupported `quoted key`
/// construct, and treats `.` as the separator between the keys of a dotted
/// path — so `robot-sim.battery` is read back as a *table* `robot-sim`
/// containing `battery`, not as one annotation named `robot-sim.battery`.
/// Anything else (a space, a quote, a non-ASCII byte, the empty key) ends the
/// key where the reader would stop and leaves the rest as syntax it refuses.
///
/// This is the "validation before access" of SPECS.md Section 7.5 applied to
/// the writer: a manifest is also untrusted input when it is read back
/// (Section 13), and a record that cannot be read back is not a run record.
/// The test `the_admissible_annotation_key_is_exactly_what_the_reader_accepts`
/// derives the agreement from the reader rather than restating the rule.
#[must_use]
pub fn is_bare_annotation_key(key: &str) -> bool {
    !key.is_empty()
        && key
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
}

/// Why a manifest was rejected.
#[derive(Clone, PartialEq, Debug)]
pub enum ManifestError {
    /// A TOML-level problem.
    Toml(TomlError),
    /// A content identity did not parse.
    BadContentId {
        /// The field.
        field: &'static str,
        /// The text.
        text: String,
    },
    /// An artifact kind was not recognized.
    UnknownKind {
        /// The identifier found.
        found: String,
    },
    /// An evidence state was not recognized.
    UnknownEvidence {
        /// The identifier found.
        found: String,
    },
    /// The environment was not fully named, and this is the field.
    UnnamedEnvironment {
        /// The field that names nothing.
        field: &'static str,
    },
    /// `source_revision` held a placeholder rather than a revision.
    ///
    /// This is how a pre-1.1 manifest carrying `source_revision = "unknown"`
    /// is refused: the placeholder is indistinguishable from a revision that
    /// could not be determined and from a caller that supplied nothing, so it
    /// is refused by name instead of being read as any of the three. Rewriting
    /// such a manifest means choosing a [`SourceRevision`] state.
    PlaceholderSourceRevision {
        /// The text found.
        text: String,
    },
    /// `source_revision_not_recorded` was present with a blank reason.
    UnexplainedSourceRevision,
    /// Both `source_revision` and `source_revision_not_recorded` were present.
    ConflictingSourceRevision,
    /// A manifest version this build cannot read.
    IncompatibleSchema {
        /// Version this build reads.
        reader: SchemaVersion,
        /// Version found.
        found: SchemaVersion,
    },
    /// An unknown core field was present.
    UnknownField {
        /// The field name.
        field: String,
    },
    /// An annotation key cannot be written and read back by this TOML subset.
    ///
    /// Refused where the key is supplied, so the caller learns it at the call
    /// site that chose the key rather than from an annotation that is missing
    /// two function calls later. See [`is_bare_annotation_key`].
    UnwritableAnnotationKey {
        /// The key that was supplied.
        key: String,
    },
    /// An `[annotations]` entry on disk was not a string.
    ///
    /// The read-side counterpart of
    /// [`ManifestError::UnwritableAnnotationKey`]: a dotted key written by an
    /// older build (or by hand) parses as a nested table, so the entry is
    /// refused by name instead of being filtered out of the annotations a
    /// reader gets back.
    UnreadableAnnotation {
        /// The key as the reader saw it — for a dotted key, the part before
        /// the first `.`, which is the table the rest ended up inside.
        key: String,
        /// What the entry held instead of a string.
        found: &'static str,
    },
}

impl fmt::Display for ManifestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Toml(e) => write!(f, "{e}"),
            Self::BadContentId { field, text } => {
                write!(f, "field {field:?} is not a content identity: {text:?}")
            }
            Self::UnknownKind { found } => write!(f, "unknown artifact kind {found:?}"),
            Self::UnknownEvidence { found } => write!(f, "unknown evidence state {found:?}"),
            Self::UnnamedEnvironment { field } => write!(
                f,
                "environment field {field:?} is not named; such a run is not reproducible"
            ),
            Self::PlaceholderSourceRevision { text } => write!(
                f,
                "source_revision {text:?} is a placeholder, not a revision; record a revision \
                 or state why none was recorded"
            ),
            Self::UnexplainedSourceRevision => write!(
                f,
                "source_revision_not_recorded needs a reason; without one the state is absent"
            ),
            Self::ConflictingSourceRevision => write!(
                f,
                "source_revision and source_revision_not_recorded are both present; \
                 a revision is either determined or not"
            ),
            Self::IncompatibleSchema { reader, found } => {
                write!(f, "manifest version {found}, this build reads {reader}")
            }
            Self::UnknownField { field } => write!(f, "unknown manifest field {field:?}"),
            Self::UnwritableAnnotationKey { key } => write!(
                f,
                "annotation key {key:?} is not a bare key ([A-Za-z0-9_-]+); the manifest TOML \
                 subset would not read it back as this key"
            ),
            Self::UnreadableAnnotation { key, found } => write!(
                f,
                "annotation {key:?} is a {found}, expected a string; a dotted annotation key \
                 reads back as a nested table rather than as the key it was written under"
            ),
        }
    }
}

impl core::error::Error for ManifestError {}

impl From<TomlError> for ManifestError {
    fn from(e: TomlError) -> Self {
        Self::Toml(e)
    }
}

const KNOWN_FIELDS: &[&str] = &[
    "schema_version",
    "kind",
    "content",
    "bytes",
    "content_schema_version",
    "evidence",
    "lineage",
    "environment",
    "annotations",
];

/// Reads the source-revision state out of an `[environment]` table.
///
/// The three states of [`SourceRevision`] are distinguished by which key is
/// present, and every refusal names the key it refused. `"unknown"` under
/// `source_revision` is the pre-1.1 placeholder and is refused by name
/// ([`ManifestError::PlaceholderSourceRevision`]) rather than read as a
/// revision; every other pre-1.1 manifest still reads unchanged.
fn read_source_revision(env: &Table) -> Result<SourceRevision, ManifestError> {
    let determined = match env.get("source_revision") {
        Some(_) => Some(env.require_str("source_revision")?),
        None => None,
    };
    let not_recorded = match env.get("source_revision_not_recorded") {
        Some(_) => Some(env.require_str("source_revision_not_recorded")?),
        None => None,
    };
    match (determined, not_recorded) {
        (Some(_), Some(_)) => Err(ManifestError::ConflictingSourceRevision),
        (Some(text), None) => SourceRevision::determined(text),
        (None, Some(reason)) => SourceRevision::not_recorded(reason),
        (None, None) => Ok(SourceRevision::Absent),
    }
}

impl ArtifactManifest {
    /// Sets an annotation, refusing a key that could not be read back.
    ///
    /// This is where an annotation key is supposed to enter a manifest: the
    /// refusal happens at the call site that chose the key, naming the key,
    /// rather than surfacing as an annotation missing from a later
    /// [`ArtifactManifest::from_toml`]. An existing entry with the same key is
    /// replaced in place, so the annotation order a round trip preserves is the
    /// order the keys were first set in.
    pub fn set_annotation(
        &mut self,
        key: impl Into<String>,
        value: impl Into<String>,
    ) -> Result<(), ManifestError> {
        let key = key.into();
        if !is_bare_annotation_key(&key) {
            return Err(ManifestError::UnwritableAnnotationKey { key });
        }
        let value = value.into();
        match self.annotations.iter_mut().find(|(k, _)| *k == key) {
            Some(entry) => entry.1 = value,
            None => self.annotations.push((key, value)),
        }
        Ok(())
    }

    /// The first annotation key [`to_toml`](Self::to_toml) could not write
    /// readably, if any.
    ///
    /// The same shape as [`Environment::unnamed_field`]: a check a caller that
    /// built `annotations` by field assignment can run before writing, instead
    /// of discovering the problem from a manifest it cannot read back.
    #[must_use]
    pub fn unwritable_annotation_key(&self) -> Option<&str> {
        self.annotations
            .iter()
            .map(|(k, _)| k.as_str())
            .find(|k| !is_bare_annotation_key(k))
    }

    /// Serializes to the manifest TOML subset, refusing a manifest this crate
    /// could not read back.
    ///
    /// An annotation whose key is not a bare key ([`is_bare_annotation_key`])
    /// is [`ManifestError::UnwritableAnnotationKey`] here, naming the key, as
    /// it is in [`ArtifactManifest::set_annotation`]. The two are one refusal
    /// at the two ways a key gets in: the setter catches the call site that
    /// chose the key, and this catches an `annotations` field assigned
    /// directly, so a manifest [`ArtifactManifest::from_toml`] would refuse
    /// cannot be written at all rather than be published and found unreadable
    /// later. That is SPECS.md Section 7.5's "validation before access" applied
    /// to the writer of a record Section 13 requires to stay readable.
    /// [`ArtifactManifest::unwritable_annotation_key`] answers the same
    /// question without building the text.
    pub fn to_toml(&self) -> Result<String, ManifestError> {
        if let Some(key) = self.unwritable_annotation_key() {
            return Err(ManifestError::UnwritableAnnotationKey {
                key: key.to_owned(),
            });
        }
        let mut root = Table::new();
        root.insert(
            "schema_version",
            Value::String(self.schema_version.to_string()),
        );
        root.insert("kind", Value::String(self.kind.id().to_owned()));
        root.insert("content", Value::String(self.content.to_string()));
        root.insert("bytes", Value::Integer(self.bytes as i64));
        root.insert(
            "content_schema_version",
            Value::String(self.content_schema_version.to_string()),
        );
        root.insert("evidence", Value::String(self.evidence.id().to_owned()));

        let mut lineage = Table::new();
        lineage.insert(
            "inputs",
            Value::Array(
                self.lineage
                    .inputs
                    .iter()
                    .map(|i| Value::String(i.to_string()))
                    .collect(),
            ),
        );
        if let Some(cfg) = &self.lineage.config {
            lineage.insert("config", Value::String(cfg.to_string()));
        }
        lineage.insert("run_id", Value::String(self.lineage.run_id.clone()));
        lineage.insert(
            "held_out",
            Value::Array(
                self.lineage
                    .held_out
                    .iter()
                    .map(|h| Value::String(h.clone()))
                    .collect(),
            ),
        );
        root.insert("lineage", Value::Table(lineage));

        let mut env = Table::new();
        // One key per state: a determined revision is written where a pre-1.1
        // manifest wrote it, a recorded absence is written under its own key
        // with its reason, and `Absent` writes nothing — so no key ever holds a
        // placeholder, and the state is which key is present rather than what
        // some string happens to say.
        match &self.environment.source_revision {
            SourceRevision::Determined(revision) => {
                env.insert("source_revision", Value::String(revision.clone()));
            }
            SourceRevision::NotRecorded { reason } => {
                env.insert(
                    "source_revision_not_recorded",
                    Value::String(reason.clone()),
                );
            }
            SourceRevision::Absent => {}
        }
        env.insert(
            "environment_lock",
            Value::String(self.environment.environment_lock.clone()),
        );
        env.insert(
            "toolchain",
            Value::String(self.environment.toolchain.clone()),
        );
        env.insert("host", Value::String(self.environment.host.clone()));
        env.insert(
            "dependency_lock",
            Value::String(self.environment.dependency_lock.clone()),
        );
        root.insert("environment", Value::Table(env));

        if !self.annotations.is_empty() {
            let mut annotations = Table::new();
            for (k, v) in &self.annotations {
                annotations.insert(k.clone(), Value::String(v.clone()));
            }
            root.insert("annotations", Value::Table(annotations));
        }

        Ok(toml::to_string(&root))
    }

    /// Parses a manifest, rejecting unknown core fields.
    pub fn from_toml(text: &str) -> Result<Self, ManifestError> {
        let root = toml::parse(text)?;

        let unknown = root.unknown_keys(KNOWN_FIELDS);
        if let Some(field) = unknown.first() {
            return Err(ManifestError::UnknownField {
                field: field.clone(),
            });
        }

        let schema_version =
            SchemaVersion::parse(root.require_str("schema_version")?).map_err(|_| {
                ManifestError::Toml(TomlError::WrongType {
                    key: "schema_version".to_owned(),
                    expected: "MAJOR.MINOR",
                    found: "string",
                })
            })?;
        if !MANIFEST_SCHEMA_VERSION.can_read(schema_version) {
            return Err(ManifestError::IncompatibleSchema {
                reader: MANIFEST_SCHEMA_VERSION,
                found: schema_version,
            });
        }

        let kind_text = root.require_str("kind")?;
        let kind = ArtifactKind::parse(kind_text).ok_or_else(|| ManifestError::UnknownKind {
            found: kind_text.to_owned(),
        })?;

        let content_text = root.require_str("content")?;
        let content = ContentId::parse(content_text).map_err(|_| ManifestError::BadContentId {
            field: "content",
            text: content_text.to_owned(),
        })?;

        let bytes = u64::try_from(root.require_integer("bytes")?).map_err(|_| {
            ManifestError::Toml(TomlError::WrongType {
                key: "bytes".to_owned(),
                expected: "non-negative integer",
                found: "integer",
            })
        })?;

        let content_schema_version =
            SchemaVersion::parse(root.require_str("content_schema_version")?).map_err(|_| {
                ManifestError::Toml(TomlError::WrongType {
                    key: "content_schema_version".to_owned(),
                    expected: "MAJOR.MINOR",
                    found: "string",
                })
            })?;

        let evidence_text = root.require_str("evidence")?;
        let evidence =
            EvidenceState::parse(evidence_text).ok_or_else(|| ManifestError::UnknownEvidence {
                found: evidence_text.to_owned(),
            })?;

        let lineage_table = root.require_table("lineage")?;
        let mut inputs = Vec::new();
        for item in lineage_table.require_array("inputs")? {
            let text = item.as_str().ok_or_else(|| {
                ManifestError::Toml(TomlError::WrongType {
                    key: "lineage.inputs".to_owned(),
                    expected: "string",
                    found: item.type_name(),
                })
            })?;
            inputs.push(
                ContentId::parse(text).map_err(|_| ManifestError::BadContentId {
                    field: "lineage.inputs",
                    text: text.to_owned(),
                })?,
            );
        }
        let config = match lineage_table.get("config") {
            Some(v) => {
                let text = v.as_str().ok_or_else(|| {
                    ManifestError::Toml(TomlError::WrongType {
                        key: "lineage.config".to_owned(),
                        expected: "string",
                        found: v.type_name(),
                    })
                })?;
                Some(
                    ContentId::parse(text).map_err(|_| ManifestError::BadContentId {
                        field: "lineage.config",
                        text: text.to_owned(),
                    })?,
                )
            }
            None => None,
        };
        // Absent `held_out` is an empty exclusion list; a `held_out` of the
        // wrong type, or one entry of the wrong type, is refused by key rather
        // than filtered away. SPECS.md Section 9.7.2 item 3 wants held-out
        // exclusion tested, and a silently shortened exclusion list is a
        // manifest that understates what it excluded.
        let mut held_out = Vec::new();
        if lineage_table.get("held_out").is_some() {
            for item in lineage_table.require_array("held_out")? {
                let text = item.as_str().ok_or_else(|| {
                    ManifestError::Toml(TomlError::WrongType {
                        key: "lineage.held_out".to_owned(),
                        expected: "string",
                        found: item.type_name(),
                    })
                })?;
                held_out.push(text.to_owned());
            }
        }

        let env_table = root.require_table("environment")?;
        let environment = Environment {
            source_revision: read_source_revision(env_table)?,
            environment_lock: env_table.require_str("environment_lock")?.to_owned(),
            toolchain: env_table.require_str("toolchain")?.to_owned(),
            host: env_table.require_str("host")?.to_owned(),
            dependency_lock: env_table.require_str("dependency_lock")?.to_owned(),
        };
        // A blank environment string is a malformed record and is refused here.
        // An absent `source_revision` is a well-formed record of a run that
        // cannot be reproduced from its revision, so it is readable — the
        // refusal moves to `PromotionLedger::promote`, which is where SPECS.md
        // Section 13's consequence bites. Refusing it here would make the
        // absence states unwritable and send callers back to a placeholder.
        if let Some(field) = environment.blank_text_field() {
            return Err(ManifestError::UnnamedEnvironment { field });
        }

        // No `[annotations]` table is no annotations; one that is not a table,
        // or one entry that is not a string, is refused by name. Dropping such
        // an entry is how a dotted annotation key used to vanish: the writer
        // emitted `robot-sim.battery = "…"`, the reader parsed a nested table
        // `robot-sim`, and the filter below discarded it with an `Ok` on both
        // sides (SPECS.md Section 7.5, validation before access).
        let mut annotations = Vec::new();
        if root.get("annotations").is_some() {
            for (key, value) in root.require_table("annotations")?.iter() {
                let text = value
                    .as_str()
                    .ok_or_else(|| ManifestError::UnreadableAnnotation {
                        key: key.to_owned(),
                        found: value.type_name(),
                    })?;
                annotations.push((key.to_owned(), text.to_owned()));
            }
        }

        Ok(Self {
            schema_version,
            kind,
            content,
            bytes,
            content_schema_version,
            lineage: Lineage {
                inputs,
                config,
                run_id: lineage_table.require_str("run_id")?.to_owned(),
                held_out,
            },
            environment,
            evidence,
            annotations,
        })
    }

    /// The manifest's own identity, over its serialized form.
    ///
    /// Fallible for the one reason [`to_toml`](Self::to_toml) is: a manifest
    /// that cannot be written readably has no serialized form to be the
    /// identity of, and a promotion recorded against a digest of bytes nothing
    /// will ever read is a worse record than a refusal.
    pub fn manifest_id(&self) -> Result<ContentId, ManifestError> {
        Ok(ContentId::of(self.to_toml()?.as_bytes()))
    }
}

/// Why a promotion was refused.
#[derive(Clone, PartialEq, Debug)]
pub enum PromotionError {
    /// The artifact kind requires an evaluation report and none was supplied.
    MissingEvaluationReport {
        /// The artifact.
        artifact: ContentId,
    },
    /// The artifact's evidence state is below the requirement for its mode.
    InsufficientEvidence {
        /// State carried.
        found: EvidenceState,
        /// State required.
        required: EvidenceState,
    },
    /// Compatibility validation was not recorded as passing.
    CompatibilityNotValidated,
    /// There is no previous artifact to roll back to.
    NothingToRollBackTo,
    /// The environment of the producing run was not fully named.
    UnnamedEnvironment {
        /// The field that names nothing.
        field: &'static str,
        /// What the record says about that field, so an absent source revision
        /// reports which absence it is (SPECS.md Section 13).
        state: String,
    },
}

impl fmt::Display for PromotionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingEvaluationReport { artifact } => {
                write!(f, "promotion of {artifact} requires an evaluation report")
            }
            Self::InsufficientEvidence { found, required } => {
                write!(f, "artifact carries {found}, promotion requires {required}")
            }
            Self::CompatibilityNotValidated => {
                write!(
                    f,
                    "compatibility validation has not been recorded as passing"
                )
            }
            Self::NothingToRollBackTo => write!(f, "no previous artifact to roll back to"),
            Self::UnnamedEnvironment { field, state } => {
                write!(
                    f,
                    "producing run does not name {field:?} ({state}); such a run is not \
                     reproducible"
                )
            }
        }
    }
}

impl core::error::Error for PromotionError {}

/// One promotion entry.
#[derive(Clone, PartialEq, Debug)]
pub struct Promotion {
    /// The promoted artifact.
    pub artifact: ContentId,
    /// Its manifest.
    pub manifest: ContentId,
    /// The evaluation report that justified it.
    pub evaluation_report: Option<ContentId>,
    /// Evidence state at promotion.
    pub evidence: EvidenceState,
    /// Free-form note, such as the operator who approved it.
    pub note: String,
}

/// A record of which artifact is current and which is last known good.
///
/// Rollback is a local operation over this ledger: the previous artifact's
/// identity is already here, so recovering does not require re-running anything.
#[derive(Clone, Default, Debug)]
pub struct PromotionLedger {
    history: Vec<Promotion>,
}

impl PromotionLedger {
    /// An empty ledger.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The currently promoted artifact.
    #[must_use]
    pub fn current(&self) -> Option<&Promotion> {
        self.history.last()
    }

    /// The artifact promoted before the current one.
    ///
    /// This is the "immediately available last-known-good artifact" of SPECS.md
    /// Section 13: available because it is a lookup, not a rebuild.
    #[must_use]
    pub fn last_known_good(&self) -> Option<&Promotion> {
        if self.history.len() < 2 {
            None
        } else {
            self.history.get(self.history.len() - 2)
        }
    }

    /// Every promotion, oldest first.
    #[must_use]
    pub fn history(&self) -> &[Promotion] {
        &self.history
    }

    /// Promotes an artifact.
    ///
    /// `compatibility_validated` is the caller's statement that the bundle was
    /// checked against the host profile and envelope. It is a required argument
    /// so that promoting without the check is a visible choice at the call site
    /// rather than an omission.
    pub fn promote(
        &mut self,
        manifest: &ArtifactManifest,
        manifest_id: ContentId,
        evaluation_report: Option<ContentId>,
        compatibility_validated: bool,
        required_evidence: EvidenceState,
        note: impl Into<String>,
    ) -> Result<(), PromotionError> {
        // Both absence states of `SourceRevision` refuse promotion, and the
        // refusal says which one it was: "deliberately not recorded" is a
        // different conversation with the operator than "the caller supplied
        // nothing" (SPECS.md Section 13).
        let env = &manifest.environment;
        if !env.source_revision.is_determined() {
            return Err(PromotionError::UnnamedEnvironment {
                field: "source_revision",
                state: env.source_revision.to_string(),
            });
        }
        if let Some(field) = env.blank_text_field() {
            return Err(PromotionError::UnnamedEnvironment {
                field,
                state: "blank".to_owned(),
            });
        }
        if !compatibility_validated {
            return Err(PromotionError::CompatibilityNotValidated);
        }
        if manifest.kind.promotion_requires_report() && evaluation_report.is_none() {
            return Err(PromotionError::MissingEvaluationReport {
                artifact: manifest.content.clone(),
            });
        }
        if manifest.evidence < required_evidence {
            return Err(PromotionError::InsufficientEvidence {
                found: manifest.evidence,
                required: required_evidence,
            });
        }
        self.history.push(Promotion {
            artifact: manifest.content.clone(),
            manifest: manifest_id,
            evaluation_report,
            evidence: manifest.evidence,
            note: note.into(),
        });
        Ok(())
    }

    /// Rolls back to the last known good artifact, returning it.
    ///
    /// The rolled-back-from entry is removed, so a second rollback goes back
    /// another step rather than oscillating.
    pub fn roll_back(&mut self) -> Result<&Promotion, PromotionError> {
        if self.history.len() < 2 {
            return Err(PromotionError::NothingToRollBackTo);
        }
        self.history.pop();
        Ok(self.history.last().expect("checked length"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn environment() -> Environment {
        Environment {
            source_revision: SourceRevision::determined("git:d67a672").unwrap(),
            environment_lock: "devenv.lock@abc123".to_owned(),
            toolchain: "rustc 1.85.0".to_owned(),
            host: "x86_64-unknown-linux-gnu".to_owned(),
            dependency_lock: "sha256:emptyclosure".to_owned(),
        }
    }

    fn manifest(kind: ArtifactKind, evidence: EvidenceState) -> ArtifactManifest {
        ArtifactManifest {
            schema_version: MANIFEST_SCHEMA_VERSION,
            kind,
            content: ContentId::of(b"artifact bytes"),
            bytes: 14,
            content_schema_version: SchemaVersion::new(1, 0),
            lineage: Lineage {
                inputs: vec![ContentId::of(b"input-a"), ContentId::of(b"input-b")],
                config: Some(ContentId::of(b"config")),
                run_id: "run-001".to_owned(),
                held_out: vec!["session-9".to_owned()],
            },
            environment: environment(),
            evidence,
            annotations: vec![("operator".to_owned(), "freya".to_owned())],
        }
    }

    #[test]
    fn manifests_round_trip_through_toml() {
        let m = manifest(ArtifactKind::PolicyBundle, EvidenceState::ReproducedInSim);
        let text = m.to_toml().unwrap();
        let back = ArtifactManifest::from_toml(&text).unwrap();
        assert_eq!(back, m, "round trip changed the manifest:\n{text}");
        assert_eq!(m.manifest_id().unwrap(), back.manifest_id().unwrap());
    }

    #[test]
    fn a_dotted_annotation_key_is_refused_where_it_is_set_not_lost_on_read() {
        // The defect: `to_toml` wrote `robot-sim.battery = "…"` verbatim, the
        // subset read `.` as the table separator, and `from_toml` returned an
        // empty annotation list with `Ok` on both calls.
        let mut m = manifest(ArtifactKind::Episode, EvidenceState::Unverified);
        assert_eq!(
            m.set_annotation("robot-sim.battery", "b-001"),
            Err(ManifestError::UnwritableAnnotationKey {
                key: "robot-sim.battery".to_owned()
            }),
            "the refusal belongs at the call site that chose the key"
        );
        assert_eq!(
            m.annotations,
            vec![("operator".to_owned(), "freya".to_owned())],
            "a refused annotation is not half-set"
        );

        // And a manifest that was built by field assignment, as the one that
        // hit this was, says so before it is written.
        m.annotations
            .push(("robot-sim.battery".to_owned(), "b-001".to_owned()));
        assert_eq!(
            m.unwritable_annotation_key(),
            Some("robot-sim.battery"),
            "the check must name the offending key"
        );

        // What the old writer put on disk is still refused on read, so a
        // manifest written by that build, or by hand, is not silently
        // shortened. The line is injected rather than serialized, because
        // `to_toml` no longer writes it (see
        // `an_unwritable_annotation_key_cannot_be_serialized_at_all`).
        let text = manifest(ArtifactKind::Episode, EvidenceState::Unverified)
            .to_toml()
            .unwrap()
            .replace(
                "operator = \"freya\"",
                "operator = \"freya\"\nrobot-sim.battery = \"b-001\"",
            );
        assert_eq!(
            ArtifactManifest::from_toml(&text),
            Err(ManifestError::UnreadableAnnotation {
                key: "robot-sim".to_owned(),
                found: "table",
            }),
            "an annotation that cannot be read back is refused, not dropped:\n{text}"
        );
    }

    #[test]
    fn an_unwritable_annotation_key_cannot_be_serialized_at_all() {
        // The last way an unreadable manifest could still be published: the
        // `annotations` field assigned directly, past `set_annotation`, and
        // written by a `to_toml` that could not refuse.
        let mut m = manifest(ArtifactKind::Episode, EvidenceState::Unverified);
        m.annotations
            .push(("robot-sim.battery".to_owned(), "b-001".to_owned()));
        let refusal = ManifestError::UnwritableAnnotationKey {
            key: "robot-sim.battery".to_owned(),
        };
        assert_eq!(m.to_toml(), Err(refusal.clone()));
        // And no identity either: a digest of bytes nothing can read back is
        // not the identity of a run record.
        assert_eq!(m.manifest_id(), Err(refusal));

        // The refusal is about the key, not about having annotations: the same
        // manifest without it writes and reads back.
        m.annotations.pop();
        let text = m.to_toml().expect("every remaining key is a bare key");
        assert_eq!(ArtifactManifest::from_toml(&text).unwrap(), m);
    }

    #[test]
    fn a_hyphen_namespaced_annotation_round_trips_and_keeps_its_order() {
        let mut m = manifest(ArtifactKind::Episode, EvidenceState::Unverified);
        m.annotations.clear();
        m.set_annotation("robot-sim-battery", "b-001").unwrap();
        m.set_annotation("robot_sim_scope", "whole-body").unwrap();
        m.set_annotation("A9", "9").unwrap();
        // Setting a key again replaces it in place rather than appending.
        m.set_annotation("robot-sim-battery", "b-002").unwrap();
        assert_eq!(m.unwritable_annotation_key(), None);
        let text = m.to_toml().unwrap();
        let back = ArtifactManifest::from_toml(&text).unwrap();
        assert_eq!(
            back.annotations,
            vec![
                ("robot-sim-battery".to_owned(), "b-002".to_owned()),
                ("robot_sim_scope".to_owned(), "whole-body".to_owned()),
                ("A9".to_owned(), "9".to_owned()),
            ],
            "annotations round trip in the order they were set:\n{text}"
        );
        assert_eq!(back, m);
    }

    #[test]
    fn the_admissible_annotation_key_is_exactly_what_the_reader_accepts() {
        // Derived from the reader, not from a rule stated twice: for each
        // candidate, write a one-key table through `toml::to_string` and ask
        // whether parsing it back yields that one key with its value.
        let candidates = [
            "battery",
            "robot-sim-battery",
            "robot_sim_scope",
            "A9",
            "9",
            "-",
            "_",
            "robot-sim.battery",
            "a.b.c",
            ".leading",
            "trailing.",
            "has space",
            "has\"quote",
            "has\\backslash",
            "has[bracket]",
            "has=equals",
            "has#hash",
            "ünïcode",
            "",
        ];
        for key in candidates {
            let mut table = Table::new();
            table.insert(key, Value::String("v".to_owned()));
            let text = toml::to_string(&table);
            let reads_back_as_one_key = toml::parse(&text).is_ok_and(|parsed| {
                parsed.len() == 1 && parsed.get(key).and_then(Value::as_str) == Some("v")
            });
            assert_eq!(
                is_bare_annotation_key(key),
                reads_back_as_one_key,
                "is_bare_annotation_key disagrees with the reader about {key:?}, written as:\n\
                 {text}"
            );
        }
    }

    #[test]
    fn an_annotations_table_of_the_wrong_shape_is_refused_by_key() {
        let m = manifest(ArtifactKind::Episode, EvidenceState::Unverified);
        // `annotations` present but not a table at all.
        let text = m
            .to_toml()
            .unwrap()
            .replace("\n[annotations]\noperator = \"freya\"\n", "")
            .replace("kind = ", "annotations = 7\nkind = ");
        assert_eq!(
            ArtifactManifest::from_toml(&text),
            Err(ManifestError::Toml(TomlError::WrongType {
                key: "annotations".to_owned(),
                expected: "table",
                found: "integer",
            })),
            "written:\n{text}"
        );
        // An entry of the wrong type names the entry, not the table.
        let text = m
            .to_toml()
            .unwrap()
            .replace("operator = \"freya\"", "operator = 7");
        assert_eq!(
            ArtifactManifest::from_toml(&text),
            Err(ManifestError::UnreadableAnnotation {
                key: "operator".to_owned(),
                found: "integer",
            })
        );
    }

    #[test]
    fn a_held_out_entry_of_the_wrong_type_is_refused_rather_than_dropped() {
        // Same class as the annotation defect: the exclusion list used to be
        // read with a `filter_map`, so a manifest claiming `held_out =
        // ["session-9", 7]` came back excluding one session instead of being
        // refused (SPECS.md Section 9.7.2 item 3).
        let m = manifest(ArtifactKind::Episode, EvidenceState::Unverified);
        let text = m.to_toml().unwrap().replace(
            "held_out = [\"session-9\"]",
            "held_out = [\"session-9\", 7]",
        );
        assert_eq!(
            ArtifactManifest::from_toml(&text),
            Err(ManifestError::Toml(TomlError::WrongType {
                key: "lineage.held_out".to_owned(),
                expected: "string",
                found: "integer",
            }))
        );
        let text = m
            .to_toml()
            .unwrap()
            .replace("held_out = [\"session-9\"]", "held_out = \"session-9\"");
        assert_eq!(
            ArtifactManifest::from_toml(&text),
            Err(ManifestError::Toml(TomlError::WrongType {
                key: "held_out".to_owned(),
                expected: "array",
                found: "string",
            }))
        );
        // An absent list is still an empty list, not a refusal.
        let text = m
            .to_toml()
            .unwrap()
            .replace("held_out = [\"session-9\"]\n", "");
        assert!(
            ArtifactManifest::from_toml(&text).is_ok_and(|back| back.lineage.held_out.is_empty())
        );
    }

    #[test]
    fn the_annotation_refusals_name_the_key_in_their_message() {
        assert_eq!(
            ManifestError::UnwritableAnnotationKey {
                key: "robot-sim.battery".to_owned()
            }
            .to_string(),
            "annotation key \"robot-sim.battery\" is not a bare key ([A-Za-z0-9_-]+); the \
             manifest TOML subset would not read it back as this key"
        );
        assert_eq!(
            ManifestError::UnreadableAnnotation {
                key: "robot-sim".to_owned(),
                found: "table",
            }
            .to_string(),
            "annotation \"robot-sim\" is a table, expected a string; a dotted annotation key \
             reads back as a nested table rather than as the key it was written under"
        );
    }

    #[test]
    fn unknown_core_fields_are_rejected() {
        // Prepended, so the key lands in the root table rather than inside the
        // last sub-table the writer emitted.
        let text = format!(
            "surprise = 1\n{}",
            manifest(ArtifactKind::Episode, EvidenceState::Unverified)
                .to_toml()
                .unwrap()
        );
        assert!(matches!(
            ArtifactManifest::from_toml(&text),
            Err(ManifestError::UnknownField { .. })
        ));
    }

    #[test]
    fn an_unnamed_environment_is_rejected() {
        let mut m = manifest(ArtifactKind::Episode, EvidenceState::Unverified);
        m.environment.environment_lock = String::new();
        assert!(!m.environment.is_named());
        assert_eq!(
            m.environment.unnamed_field(),
            Some("environment_lock"),
            "the refusal must name the field"
        );
        assert_eq!(
            ArtifactManifest::from_toml(&m.to_toml().unwrap()),
            Err(ManifestError::UnnamedEnvironment {
                field: "environment_lock"
            })
        );
    }

    #[test]
    fn a_determined_revision_round_trips_under_the_key_it_always_used() {
        let m = manifest(ArtifactKind::Checkpoint, EvidenceState::Unverified);
        let text = m.to_toml().unwrap();
        assert!(
            text.contains("source_revision = \"git:d67a672\""),
            "a determined revision keeps the pre-1.1 on-disk key:\n{text}"
        );
        assert!(!text.contains("source_revision_not_recorded"));
        let back = ArtifactManifest::from_toml(&text).unwrap();
        assert_eq!(
            back.environment.source_revision,
            m.environment.source_revision
        );
        assert_eq!(
            back.environment.source_revision.revision(),
            Some("git:d67a672")
        );
        assert!(back.environment.is_named());
    }

    #[test]
    fn a_deliberately_unrecorded_revision_round_trips_with_its_reason() {
        let mut m = manifest(ArtifactKind::Checkpoint, EvidenceState::Unverified);
        m.environment.source_revision =
            SourceRevision::not_recorded("built from an exported tarball, not a checkout").unwrap();
        let text = m.to_toml().unwrap();
        assert!(
            text.contains(
                "source_revision_not_recorded = \"built from an exported tarball, not a checkout\""
            ),
            "the reason is on disk:\n{text}"
        );
        assert!(
            !text.contains("source_revision ="),
            "no key holds a placeholder revision:\n{text}"
        );
        let back = ArtifactManifest::from_toml(&text).unwrap();
        assert_eq!(back, m, "round trip changed the manifest:\n{text}");
        assert_eq!(
            back.environment.source_revision.reason(),
            Some("built from an exported tarball, not a checkout")
        );
        assert_eq!(back.environment.source_revision.state(), "not-recorded");
    }

    #[test]
    fn a_revision_the_caller_never_supplied_round_trips_as_absent() {
        let mut m = manifest(ArtifactKind::Checkpoint, EvidenceState::Unverified);
        m.environment.source_revision = SourceRevision::Absent;
        let text = m.to_toml().unwrap();
        assert!(
            !text.contains("source_revision"),
            "absence is the missing key, not a magic value:\n{text}"
        );
        let back = ArtifactManifest::from_toml(&text).unwrap();
        assert_eq!(back, m);
        assert_eq!(back.environment.source_revision, SourceRevision::Absent);
    }

    #[test]
    fn the_three_revision_states_are_distinguishable_after_the_fact() {
        let determined = SourceRevision::determined("git:abc1234").unwrap();
        let not_recorded = SourceRevision::not_recorded("not a git checkout").unwrap();
        let absent = SourceRevision::Absent;

        assert_eq!(determined.to_string(), "determined: git:abc1234");
        assert_eq!(
            not_recorded.to_string(),
            "deliberately not recorded: not a git checkout"
        );
        assert_eq!(
            absent.to_string(),
            "absent: the producing caller supplied nothing"
        );
        assert_ne!(determined, not_recorded);
        assert_ne!(not_recorded, absent);
        assert!(determined.is_determined());
        assert!(!not_recorded.is_determined());
        assert!(!absent.is_determined());
        assert_eq!(not_recorded.revision(), None);
        assert_eq!(absent.reason(), None);
        assert_eq!(
            [determined.state(), not_recorded.state(), absent.state()],
            ["determined", "not-recorded", "absent"]
        );
    }

    #[test]
    fn a_pre_1_1_manifest_with_an_unknown_placeholder_is_refused_by_name() {
        // The migration case: `source_revision = "unknown"` is what this crate
        // and `robot-learn` wrote before 1.1, and it is unreadable because it
        // could mean any of the three states.
        let text = manifest(ArtifactKind::Checkpoint, EvidenceState::Unverified)
            .to_toml()
            .unwrap()
            .replace("\"git:d67a672\"", "\"unknown\"")
            .replace("schema_version = \"1.1\"", "schema_version = \"1.0\"");
        assert_eq!(
            ArtifactManifest::from_toml(&text),
            Err(ManifestError::PlaceholderSourceRevision {
                text: "unknown".to_owned()
            })
        );
        // Letter case does not launder it, and neither does blank text.
        assert_eq!(
            SourceRevision::determined("UNKNOWN"),
            Err(ManifestError::PlaceholderSourceRevision {
                text: "UNKNOWN".to_owned()
            })
        );
        assert_eq!(
            SourceRevision::determined("   "),
            Err(ManifestError::PlaceholderSourceRevision {
                text: "   ".to_owned()
            })
        );
    }

    #[test]
    fn a_pre_1_1_manifest_with_a_real_revision_still_reads() {
        let text = manifest(ArtifactKind::Episode, EvidenceState::Unverified)
            .to_toml()
            .unwrap()
            .replace("schema_version = \"1.1\"", "schema_version = \"1.0\"");
        let back = ArtifactManifest::from_toml(&text).unwrap();
        assert_eq!(back.schema_version, SchemaVersion::new(1, 0));
        assert_eq!(
            back.environment.source_revision.revision(),
            Some("git:d67a672")
        );
    }

    #[test]
    fn an_unexplained_or_conflicting_revision_state_is_refused() {
        assert_eq!(
            SourceRevision::not_recorded("  "),
            Err(ManifestError::UnexplainedSourceRevision)
        );
        let text = manifest(ArtifactKind::Episode, EvidenceState::Unverified)
            .to_toml()
            .unwrap()
            .replace(
                "source_revision = \"git:d67a672\"",
                "source_revision = \"git:d67a672\"\nsource_revision_not_recorded = \"no checkout\"",
            );
        assert_eq!(
            ArtifactManifest::from_toml(&text),
            Err(ManifestError::ConflictingSourceRevision)
        );
    }

    #[test]
    fn a_revision_key_of_the_wrong_type_is_refused_by_key() {
        let text = manifest(ArtifactKind::Episode, EvidenceState::Unverified)
            .to_toml()
            .unwrap()
            .replace("source_revision = \"git:d67a672\"", "source_revision = 7");
        assert_eq!(
            ArtifactManifest::from_toml(&text),
            Err(ManifestError::Toml(TomlError::WrongType {
                key: "source_revision".to_owned(),
                expected: "string",
                found: "integer",
            }))
        );
    }

    #[test]
    fn promotion_refuses_both_absence_states_and_says_which() {
        let mut ledger = PromotionLedger::new();
        let mut m = manifest(ArtifactKind::PolicyBundle, EvidenceState::ReproducedInSim);
        let promote = |ledger: &mut PromotionLedger, m: &ArtifactManifest| {
            ledger.promote(
                m,
                m.manifest_id().unwrap(),
                Some(ContentId::of(b"report")),
                true,
                EvidenceState::ReproducedInSim,
                "attempt",
            )
        };

        m.environment.source_revision = SourceRevision::Absent;
        assert_eq!(
            promote(&mut ledger, &m),
            Err(PromotionError::UnnamedEnvironment {
                field: "source_revision",
                state: "absent: the producing caller supplied nothing".to_owned(),
            })
        );

        m.environment.source_revision = SourceRevision::not_recorded("no checkout").unwrap();
        assert_eq!(
            promote(&mut ledger, &m),
            Err(PromotionError::UnnamedEnvironment {
                field: "source_revision",
                state: "deliberately not recorded: no checkout".to_owned(),
            })
        );

        m.environment.source_revision = SourceRevision::determined("git:d67a672").unwrap();
        m.environment.toolchain = String::new();
        assert_eq!(
            promote(&mut ledger, &m),
            Err(PromotionError::UnnamedEnvironment {
                field: "toolchain",
                state: "blank".to_owned(),
            })
        );
        assert!(ledger.history().is_empty());
    }

    #[test]
    fn unknown_kinds_and_states_are_rejected() {
        let text = manifest(ArtifactKind::Episode, EvidenceState::Unverified)
            .to_toml()
            .unwrap()
            .replace("\"episode\"", "\"something-else\"");
        assert!(matches!(
            ArtifactManifest::from_toml(&text),
            Err(ManifestError::UnknownKind { .. })
        ));

        let text = manifest(ArtifactKind::Episode, EvidenceState::Unverified)
            .to_toml()
            .unwrap()
            .replace("\"unverified\"", "\"cross_sim_agreement\"");
        assert!(matches!(
            ArtifactManifest::from_toml(&text),
            Err(ManifestError::UnknownEvidence { .. })
        ));
    }

    #[test]
    fn a_malformed_content_identity_is_rejected() {
        let text = manifest(ArtifactKind::Episode, EvidenceState::Unverified)
            .to_toml()
            .unwrap()
            .replace("content = \"sha256:", "content = \"md5:");
        assert!(matches!(
            ArtifactManifest::from_toml(&text),
            Err(ManifestError::BadContentId {
                field: "content",
                ..
            })
        ));
    }

    #[test]
    fn a_future_manifest_version_is_refused() {
        let text = manifest(ArtifactKind::Episode, EvidenceState::Unverified)
            .to_toml()
            .unwrap()
            .replace("schema_version = \"1.1\"", "schema_version = \"1.9\"");
        assert!(matches!(
            ArtifactManifest::from_toml(&text),
            Err(ManifestError::IncompatibleSchema { .. })
        ));
    }

    #[test]
    fn a_bundle_cannot_be_promoted_without_a_report() {
        let mut ledger = PromotionLedger::new();
        let m = manifest(ArtifactKind::PolicyBundle, EvidenceState::ReproducedInSim);
        assert!(matches!(
            ledger.promote(
                &m,
                m.manifest_id().unwrap(),
                None,
                true,
                EvidenceState::ReproducedInSim,
                "first"
            ),
            Err(PromotionError::MissingEvaluationReport { .. })
        ));
    }

    #[test]
    fn promotion_requires_compatibility_validation() {
        let mut ledger = PromotionLedger::new();
        let m = manifest(ArtifactKind::PolicyBundle, EvidenceState::ReproducedInSim);
        assert!(matches!(
            ledger.promote(
                &m,
                m.manifest_id().unwrap(),
                Some(ContentId::of(b"report")),
                false,
                EvidenceState::ReproducedInSim,
                "first"
            ),
            Err(PromotionError::CompatibilityNotValidated)
        ));
    }

    #[test]
    fn promotion_to_hardware_requires_hardware_evidence() {
        let mut ledger = PromotionLedger::new();
        let m = manifest(ArtifactKind::PolicyBundle, EvidenceState::ReproducedInSim);
        assert!(matches!(
            ledger.promote(
                &m,
                m.manifest_id().unwrap(),
                Some(ContentId::of(b"report")),
                true,
                EvidenceState::ValidatedOnHardware,
                "to hardware"
            ),
            Err(PromotionError::InsufficientEvidence { .. })
        ));
    }

    #[test]
    fn rollback_returns_the_previous_artifact() {
        let mut ledger = PromotionLedger::new();
        assert!(ledger.current().is_none());
        assert!(ledger.last_known_good().is_none());
        assert!(matches!(
            ledger.roll_back(),
            Err(PromotionError::NothingToRollBackTo)
        ));

        let mut first = manifest(ArtifactKind::PolicyBundle, EvidenceState::ReproducedInSim);
        first.content = ContentId::of(b"bundle-v1");
        ledger
            .promote(
                &first,
                first.manifest_id().unwrap(),
                Some(ContentId::of(b"report-1")),
                true,
                EvidenceState::ReproducedInSim,
                "v1",
            )
            .unwrap();
        assert_eq!(
            ledger.current().unwrap().artifact,
            ContentId::of(b"bundle-v1")
        );
        assert!(ledger.last_known_good().is_none());

        let mut second = manifest(ArtifactKind::PolicyBundle, EvidenceState::ReproducedInSim);
        second.content = ContentId::of(b"bundle-v2");
        ledger
            .promote(
                &second,
                second.manifest_id().unwrap(),
                Some(ContentId::of(b"report-2")),
                true,
                EvidenceState::ReproducedInSim,
                "v2",
            )
            .unwrap();
        assert_eq!(
            ledger.current().unwrap().artifact,
            ContentId::of(b"bundle-v2")
        );
        assert_eq!(
            ledger.last_known_good().unwrap().artifact,
            ContentId::of(b"bundle-v1")
        );

        let restored = ledger.roll_back().unwrap().artifact.clone();
        assert_eq!(restored, ContentId::of(b"bundle-v1"));
        assert_eq!(ledger.history().len(), 1);
    }

    #[test]
    fn transitive_lineage_finds_a_held_out_episode_two_hops_away() {
        let evaluation = ContentId::of(b"evaluation-episode");
        let intermediate = ContentId::of(b"intermediate");
        let intermediate_lineage = Lineage {
            inputs: vec![evaluation.clone()],
            config: None,
            run_id: "run-mid".to_owned(),
            held_out: Vec::new(),
        };
        let top = Lineage {
            inputs: vec![intermediate.clone()],
            config: None,
            run_id: "run-top".to_owned(),
            held_out: Vec::new(),
        };
        let resolve = |id: &ContentId| -> Option<Lineage> {
            if *id == intermediate {
                Some(intermediate_lineage.clone())
            } else {
                None
            }
        };
        assert!(top.depends_on(&evaluation, &resolve, 8));
        // A depth bound of one only sees direct inputs.
        assert!(!top.depends_on(&evaluation, &resolve, 1));
        assert!(!top.depends_on(&ContentId::of(b"unrelated"), &resolve, 8));
    }

    #[test]
    fn only_bundles_require_a_report() {
        assert!(ArtifactKind::PolicyBundle.promotion_requires_report());
        assert!(!ArtifactKind::Episode.promotion_requires_report());
        for kind in ArtifactKind::ALL {
            assert_eq!(ArtifactKind::parse(kind.id()), Some(kind));
        }
        assert_eq!(ArtifactKind::parse("nonsense"), None);
    }
}
