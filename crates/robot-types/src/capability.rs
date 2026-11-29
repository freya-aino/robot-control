//! The capability manifest every algorithm supplies, per SPECS.md Section 9.3.
//!
//! Section 9.3: "The manifest MUST declare stable method ID and version,
//! supported interfaces/capabilities, observation and action schema versions,
//! required data, feature gate, determinism limits, and artifact
//! compatibility." Section 9.6 item 2 adds that "every implementation MUST
//! publish a machine-readable capability manifest with a unique stable name,
//! implementation/schema versions, supported observation/action/data contracts,
//! declared limits, and feature gate", and that "capability names MUST be
//! validated for uniqueness before a run starts" — which is
//! [`validate_unique`].
//!
//! The manifest lives here, at the bottom of the dependency graph, rather than
//! in `robot-artifacts`, because it is a **schema the declaring crate publishes
//! about itself**, not a stored record: `robot-learn`, `robot-skills` and
//! `robot-adapt` declare manifests and `robot-eval` reads them, and none of
//! them should have to depend on the artifact store to say what it implements.
//! A manifest that is *also* written to disk alongside a run is a serialization
//! of this type, and that belongs in `robot-artifacts` when a run needs it.
//!
//! # Evidence discipline
//!
//! A determinism limit that no test asserts is not a determinism limit, so a
//! claim cannot be made without saying what supports it:
//! [`DeterminismEvidence`] separates a claim asserted by a named test from one
//! merely declared by its implementor and from a scope the method explicitly
//! does not claim. This is SPECS.md Section 3 applied to the manifest: the
//! weakest reading and the strongest reading must not be the same bytes.
//!
//! # Absences are states
//!
//! `docs/decisions/0036-a-revision-is-a-three-state-record.md` fixed the rule
//! this module follows for every field that can be empty: an absence has
//! states and is never guessed. A method that reads no stored dataset says so
//! with a reason ([`StoredData::None`]) rather than carrying an empty list that
//! reads identically to a manifest nobody filled in; a method whose
//! observation width is fixed by the environment it is instantiated against
//! says that ([`DeclaredWidth::FromEnvironment`]) rather than declaring zero.
//!
//! # What this module does not do
//!
//! It does not dispatch, register or load anything. A name-keyed registry over
//! manifests is built once before an offline run (Section 9.6 item 4), and
//! nothing here may be consulted from a control tick.

use crate::ids::Name;
use crate::retrieval::RetrievalDeclaration;
use crate::schema::SchemaVersion;
use core::fmt;

/// The schema version this crate writes for capability manifests.
///
/// Section 9.6 item 1 requires extensions to evolve additively: a new optional
/// field is a minor bump that an older reader refuses rather than guesses at,
/// and a changed meaning is a major bump with a migration.
///
/// `1.1` added the optional [`CapabilityManifest::retrieval`] of SPECS.md
/// Section 9.7.1 — a minor bump, by that rule: no existing field or variant
/// changed meaning, a method that does not retrieve carries `None`, and a
/// reader at `1.0` refuses a `1.1` manifest rather than reading it without
/// the field it does not know about.
pub const CAPABILITY_MANIFEST_SCHEMA_VERSION: SchemaVersion = SchemaVersion::new(1, 1);

/// A stable method identifier: the declaring crate and the method within it.
///
/// Written `robot-learn/ppo`. The crate half is not decoration — it is the
/// crate whose Cargo features [`FeatureGate`] is validated against, and it is
/// what makes two methods of the same name in two crates distinguishable.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MethodId {
    crate_name: Name,
    method: Name,
}

impl MethodId {
    /// A method identifier from its two halves.
    pub fn new(crate_name: &str, method: &str) -> Result<Self, CapabilityError> {
        let crate_name =
            Name::new(crate_name).map_err(|reason| CapabilityError::MalformedMethodId {
                text: crate_name.to_owned(),
                reason: format!("crate name: {reason}"),
            })?;
        let method = Name::new(method).map_err(|reason| CapabilityError::MalformedMethodId {
            text: method.to_owned(),
            reason: format!("method name: {reason}"),
        })?;
        Ok(Self { crate_name, method })
    }

    /// Parses `crate/method`.
    ///
    /// Refuses text with no separator, with more than one, or with either half
    /// blank: a method ID is the key a run record and a registry agree on, so
    /// half an ID is refused rather than completed.
    pub fn parse(text: &str) -> Result<Self, CapabilityError> {
        let malformed = |reason: &str| CapabilityError::MalformedMethodId {
            text: text.to_owned(),
            reason: reason.to_owned(),
        };
        let mut halves = text.split('/');
        let crate_name = halves.next().ok_or_else(|| malformed("no crate half"))?;
        let method = halves
            .next()
            .ok_or_else(|| malformed("expected 'crate/method'"))?;
        if halves.next().is_some() {
            return Err(malformed("more than one '/' separator"));
        }
        Self::new(crate_name, method)
    }

    /// The declaring crate.
    #[must_use]
    pub fn crate_name(&self) -> &Name {
        &self.crate_name
    }

    /// The method within that crate.
    #[must_use]
    pub fn method(&self) -> &Name {
        &self.method
    }
}

impl fmt::Display for MethodId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.crate_name, self.method)
    }
}

impl fmt::Debug for MethodId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.to_string())
    }
}

/// A reference to a versioned record schema, written `transition@1.0`.
///
/// The name is the record the method reads or writes, as the declaring crate's
/// documentation names it; the version is that record's schema version, never
/// the manifest's own.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SchemaRef {
    record: Name,
    version: SchemaVersion,
}

impl SchemaRef {
    /// A reference from a record name and a version.
    pub fn new(
        field: &'static str,
        record: &str,
        version: SchemaVersion,
    ) -> Result<Self, CapabilityError> {
        let record =
            Name::new(record).map_err(|reason| CapabilityError::MalformedSchemaReference {
                field,
                text: record.to_owned(),
                reason: reason.to_string(),
            })?;
        Ok(Self { record, version })
    }

    /// Parses `record@MAJOR.MINOR`.
    ///
    /// Both halves of the refusal are named: a reference that names no record
    /// and a version that does not parse are different defects and are
    /// reported as different errors.
    pub fn parse(field: &'static str, text: &str) -> Result<Self, CapabilityError> {
        let (record, version) =
            text.split_once('@')
                .ok_or_else(|| CapabilityError::MalformedSchemaReference {
                    field,
                    text: text.to_owned(),
                    reason: "expected 'record@MAJOR.MINOR'".to_owned(),
                })?;
        Self::new(field, record, parse_version(field, version)?)
    }

    /// The record this reference names.
    #[must_use]
    pub fn record(&self) -> &Name {
        &self.record
    }

    /// The record's schema version.
    #[must_use]
    pub const fn version(&self) -> SchemaVersion {
        self.version
    }
}

impl fmt::Display for SchemaRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}@{}", self.record, self.version)
    }
}

impl fmt::Debug for SchemaRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.to_string())
    }
}

/// Parses a `MAJOR.MINOR` version, naming the field it belongs to.
///
/// The field name is carried so that a refusal says *which* version did not
/// parse — the manifest holds several.
pub fn parse_version(field: &'static str, text: &str) -> Result<SchemaVersion, CapabilityError> {
    SchemaVersion::parse(text).map_err(|_| CapabilityError::MalformedVersion {
        field,
        text: text.to_owned(),
    })
}

/// How wide a vector the method's observation or action contract is.
///
/// Two states, because a method that does not fix its own width must not
/// declare zero. PPO is the second case: it trains against any
/// `robot_sim::env::Environment`, and the width comes from the environment and
/// the robot profile, not from the algorithm.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DeclaredWidth {
    /// Fixed by the method itself, and never zero.
    Fixed(usize),
    /// Determined by the environment or robot profile the method is
    /// instantiated against. The method fixes the schema, not the width.
    FromEnvironment,
}

/// The observation or action contract: a record schema plus its width.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct VectorSchema {
    schema: SchemaRef,
    width: DeclaredWidth,
}

impl VectorSchema {
    /// A contract from a schema reference and a width.
    ///
    /// Refuses `DeclaredWidth::Fixed(0)`: a zero-width observation is not a
    /// contract, and it is the value a defaulted field would hold.
    pub fn new(
        field: &'static str,
        schema: SchemaRef,
        width: DeclaredWidth,
    ) -> Result<Self, CapabilityError> {
        if width == DeclaredWidth::Fixed(0) {
            return Err(CapabilityError::ZeroWidth { field });
        }
        Ok(Self { schema, width })
    }

    /// The record schema.
    #[must_use]
    pub const fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// The declared width.
    #[must_use]
    pub const fn width(&self) -> DeclaredWidth {
        self.width
    }
}

/// One capability of the Section 9.3 algorithm interface.
///
/// The set is closed and matches the implementations Section 9.3 enumerates:
/// "initialization, observation requirements, action contract, experience
/// collection, update, checkpoint, export, and evaluation". A manifest
/// declares the ones its implementation actually has, which is why the set is
/// not simply assumed to be all of them.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum AlgorithmCapability {
    /// Builds the method's state from a configuration.
    Initialization,
    /// States what observations it requires.
    ObservationRequirements,
    /// States its action contract.
    ActionContract,
    /// Collects experience.
    ExperienceCollection,
    /// Performs an update.
    Update,
    /// Saves and resumes its whole state.
    Checkpoint,
    /// Exports a deployable artifact.
    Export,
    /// Evaluates a trained policy.
    Evaluation,
}

impl AlgorithmCapability {
    /// Every capability, in the order Section 9.3 lists them.
    pub const ALL: [Self; 8] = [
        Self::Initialization,
        Self::ObservationRequirements,
        Self::ActionContract,
        Self::ExperienceCollection,
        Self::Update,
        Self::Checkpoint,
        Self::Export,
        Self::Evaluation,
    ];

    /// The capabilities no algorithm can omit.
    ///
    /// A thing that cannot be initialized, cannot say what it reads, cannot
    /// say what it writes or cannot update is not an algorithm under Section
    /// 9.3. The remaining four are genuinely optional — `robot-learn` has no
    /// export path and no evaluation hook today, and its manifest says so.
    pub const REQUIRED: [Self; 4] = [
        Self::Initialization,
        Self::ObservationRequirements,
        Self::ActionContract,
        Self::Update,
    ];

    /// The canonical identifier used in a manifest.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Initialization => "initialization",
            Self::ObservationRequirements => "observation-requirements",
            Self::ActionContract => "action-contract",
            Self::ExperienceCollection => "experience-collection",
            Self::Update => "update",
            Self::Checkpoint => "checkpoint",
            Self::Export => "export",
            Self::Evaluation => "evaluation",
        }
    }

    /// Parses an identifier.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.id() == text)
    }
}

impl fmt::Display for AlgorithmCapability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.id())
    }
}

/// One stored dataset a method requires.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DataRequirement {
    dataset: Name,
    schema: SchemaRef,
}

impl DataRequirement {
    /// A requirement naming a dataset and the schema it is read at.
    pub fn new(dataset: &str, schema: SchemaRef) -> Result<Self, CapabilityError> {
        let dataset =
            Name::new(dataset).map_err(|reason| CapabilityError::MalformedSchemaReference {
                field: "data.dataset",
                text: dataset.to_owned(),
                reason: reason.to_string(),
            })?;
        Ok(Self { dataset, schema })
    }

    /// The dataset's name.
    #[must_use]
    pub fn dataset(&self) -> &Name {
        &self.dataset
    }

    /// The schema it is read at.
    #[must_use]
    pub const fn schema(&self) -> &SchemaRef {
        &self.schema
    }
}

/// Whether the method collects its own experience, and from what.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ExperienceSource {
    /// The method collects experience through the named interface.
    Collected {
        /// The interface it collects through, for example
        /// `robot_sim::env::Environment`.
        interface: String,
    },
    /// The method collects nothing, and this is why — an offline imitation
    /// learner that reads only a stored corpus, say.
    NotCollected {
        /// Why it collects nothing.
        reason: String,
    },
}

impl ExperienceSource {
    /// Collection through a named interface. Refuses a blank interface.
    pub fn collected(interface: impl Into<String>) -> Result<Self, CapabilityError> {
        let interface = interface.into();
        if interface.trim().is_empty() {
            return Err(CapabilityError::BlankDeclaration {
                field: "data.experience.interface",
            });
        }
        Ok(Self::Collected { interface })
    }

    /// A declared absence of collection. Refuses a blank reason.
    pub fn not_collected(reason: impl Into<String>) -> Result<Self, CapabilityError> {
        let reason = reason.into();
        if reason.trim().is_empty() {
            return Err(CapabilityError::BlankDeclaration {
                field: "data.experience.reason",
            });
        }
        Ok(Self::NotCollected { reason })
    }
}

/// The stored data a method reads, or the recorded absence of any.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum StoredData {
    /// The method reads no stored dataset, and this is why.
    ///
    /// Distinct from an empty [`StoredData::Required`] list, which this type
    /// makes unconstructible: "none, because the method is on-policy" and
    /// "nobody filled this in" are different facts.
    None {
        /// Why no stored dataset is read.
        reason: String,
    },
    /// The named datasets the method reads.
    Required(Vec<DataRequirement>),
}

impl StoredData {
    /// A declared absence of stored inputs. Refuses a blank reason.
    pub fn none(reason: impl Into<String>) -> Result<Self, CapabilityError> {
        let reason = reason.into();
        if reason.trim().is_empty() {
            return Err(CapabilityError::BlankDeclaration {
                field: "data.stored.reason",
            });
        }
        Ok(Self::None { reason })
    }

    /// A non-empty list of required datasets with no repeated dataset name.
    pub fn required(requirements: Vec<DataRequirement>) -> Result<Self, CapabilityError> {
        if requirements.is_empty() {
            return Err(CapabilityError::EmptyStoredDataList);
        }
        for (index, requirement) in requirements.iter().enumerate() {
            if requirements[..index]
                .iter()
                .any(|earlier| earlier.dataset == requirement.dataset)
            {
                return Err(CapabilityError::DuplicateDataRequirement {
                    dataset: requirement.dataset.clone(),
                });
            }
        }
        Ok(Self::Required(requirements))
    }

    /// The requirements, empty only for [`StoredData::None`].
    #[must_use]
    pub fn requirements(&self) -> &[DataRequirement] {
        match self {
            Self::None { .. } => &[],
            Self::Required(requirements) => requirements,
        }
    }
}

/// What data a method requires: what it collects, and what it reads.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct RequiredData {
    /// Experience the method collects itself, or a declared absence.
    pub experience: ExperienceSource,
    /// Stored datasets it reads, or a declared absence.
    pub stored: StoredData,
}

/// The Cargo feature that selects a method's code at build time.
///
/// Section 9.6 item 2: "Cargo features select code at build time; they MUST
/// NOT enable loading executable code at runtime." Section 9.6 item 3 keeps
/// "the default feature set … the qualified baseline", which is what
/// [`FeatureGate::Baseline`] records: the baseline learner is not behind a
/// feature, and claiming a gate it does not have would be as wrong as omitting
/// a gate it does.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum FeatureGate {
    /// Part of the declaring crate's default build: the qualified baseline.
    Baseline,
    /// Behind this Cargo feature of the declaring crate.
    Feature(Name),
}

impl FeatureGate {
    /// A gate on a named Cargo feature.
    pub fn feature(name: &str) -> Result<Self, CapabilityError> {
        let name = Name::new(name).map_err(|reason| CapabilityError::MalformedSchemaReference {
            field: "feature_gate",
            text: name.to_owned(),
            reason: reason.to_string(),
        })?;
        Ok(Self::Feature(name))
    }

    /// The feature name, when the method is gated.
    #[must_use]
    pub const fn name(&self) -> Option<&Name> {
        match self {
            Self::Baseline => None,
            Self::Feature(name) => Some(name),
        }
    }
}

impl fmt::Display for FeatureGate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Baseline => f.write_str("baseline (default features)"),
            Self::Feature(name) => write!(f, "feature {name}"),
        }
    }
}

/// A condition under which a method's results may or may not be reproducible.
///
/// The scopes are the ones a learner's results actually vary across, and every
/// manifest declares all of them: a scope a manifest does not mention would be
/// read as whichever answer the reader hoped for.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum DeterminismScope {
    /// One build, one device, one process, the same recorded seeds.
    SameBuildSameDevice,
    /// A run resumed from a checkpoint against the uninterrupted run.
    AcrossResume,
    /// The same instance's results under a different batch or environment
    /// count.
    AcrossBatchShape,
    /// A different number of worker threads.
    AcrossThreadCounts,
    /// A different toolchain, optimization level or target feature set.
    AcrossBuilds,
    /// A different host, CPU or accelerator.
    AcrossDevices,
}

impl DeterminismScope {
    /// Every scope. A manifest declares each exactly once.
    pub const ALL: [Self; 6] = [
        Self::SameBuildSameDevice,
        Self::AcrossResume,
        Self::AcrossBatchShape,
        Self::AcrossThreadCounts,
        Self::AcrossBuilds,
        Self::AcrossDevices,
    ];

    /// The canonical identifier used in a manifest.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::SameBuildSameDevice => "same-build-same-device",
            Self::AcrossResume => "across-resume",
            Self::AcrossBatchShape => "across-batch-shape",
            Self::AcrossThreadCounts => "across-thread-counts",
            Self::AcrossBuilds => "across-builds",
            Self::AcrossDevices => "across-devices",
        }
    }

    /// Parses an identifier.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.id() == text)
    }

    /// The capability a claim about this scope depends on, if any.
    ///
    /// A claim that a resumed run matches an uninterrupted one is a claim the
    /// manifest cannot support without [`AlgorithmCapability::Checkpoint`]:
    /// there is nothing to resume from.
    #[must_use]
    pub const fn depends_on(self) -> Option<AlgorithmCapability> {
        match self {
            Self::AcrossResume => Some(AlgorithmCapability::Checkpoint),
            Self::AcrossBatchShape => Some(AlgorithmCapability::ExperienceCollection),
            Self::SameBuildSameDevice
            | Self::AcrossThreadCounts
            | Self::AcrossBuilds
            | Self::AcrossDevices => None,
        }
    }
}

impl fmt::Display for DeterminismScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.id())
    }
}

/// What stands behind a determinism claim.
///
/// SPECS.md Section 3's evidence states applied to one narrow claim. A limit
/// no test asserts is not a limit, so the three cases are kept apart in the
/// type rather than in a comment.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum DeterminismEvidence {
    /// A named test in the declaring crate asserts it.
    AssertedBy {
        /// The test's path, as `cargo test --exact` would name it.
        test: String,
    },
    /// The implementor declares it and no test asserts it. `unverified` under
    /// Section 3: it licenses scheduling a measurement and nothing else.
    Declared {
        /// The basis for the declaration — a structural argument, usually.
        basis: String,
    },
    /// The method does not claim this scope, and this is why.
    NotClaimed {
        /// Why the scope is not claimed.
        reason: String,
    },
}

impl DeterminismEvidence {
    /// A claim asserted by a named test. Refuses a blank test name.
    pub fn asserted_by(test: impl Into<String>) -> Result<Self, CapabilityError> {
        let test = test.into();
        if test.trim().is_empty() {
            return Err(CapabilityError::BlankDeclaration {
                field: "determinism.evidence.test",
            });
        }
        Ok(Self::AssertedBy { test })
    }

    /// A declared, untested claim. Refuses a blank basis.
    pub fn declared(basis: impl Into<String>) -> Result<Self, CapabilityError> {
        let basis = basis.into();
        if basis.trim().is_empty() {
            return Err(CapabilityError::BlankDeclaration {
                field: "determinism.evidence.basis",
            });
        }
        Ok(Self::Declared { basis })
    }

    /// An explicitly unclaimed scope. Refuses a blank reason.
    pub fn not_claimed(reason: impl Into<String>) -> Result<Self, CapabilityError> {
        let reason = reason.into();
        if reason.trim().is_empty() {
            return Err(CapabilityError::BlankDeclaration {
                field: "determinism.evidence.reason",
            });
        }
        Ok(Self::NotClaimed { reason })
    }

    /// A stable identifier for the evidence state, for reports and messages.
    #[must_use]
    pub const fn state(&self) -> &'static str {
        match self {
            Self::AssertedBy { .. } => "asserted",
            Self::Declared { .. } => "declared",
            Self::NotClaimed { .. } => "not-claimed",
        }
    }

    /// The test that asserts the claim, when one does.
    #[must_use]
    pub fn test(&self) -> Option<&str> {
        match self {
            Self::AssertedBy { test } => Some(test),
            Self::Declared { .. } | Self::NotClaimed { .. } => None,
        }
    }
}

/// One scope's determinism claim and what supports it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DeterminismClaim {
    scope: DeterminismScope,
    reproducible: bool,
    evidence: DeterminismEvidence,
    qualification: String,
}

impl DeterminismClaim {
    /// A claim about one scope.
    ///
    /// Refuses the two combinations the manifest cannot support: claiming
    /// reproducibility in a scope whose evidence says it is not claimed, and
    /// denying reproducibility while naming a test that asserts it. The
    /// `qualification` is mandatory and non-blank, because the useful part of
    /// a determinism limit is the condition it holds under.
    pub fn new(
        scope: DeterminismScope,
        reproducible: bool,
        evidence: DeterminismEvidence,
        qualification: impl Into<String>,
    ) -> Result<Self, CapabilityError> {
        let qualification = qualification.into();
        if qualification.trim().is_empty() {
            return Err(CapabilityError::BlankDeclaration {
                field: "determinism.qualification",
            });
        }
        match (reproducible, &evidence) {
            (true, DeterminismEvidence::NotClaimed { .. }) => {
                return Err(CapabilityError::UnsupportedDeterminismClaim {
                    scope,
                    reason: "claims reproducibility while declaring the scope unclaimed",
                });
            }
            (false, DeterminismEvidence::AssertedBy { .. }) => {
                return Err(CapabilityError::UnsupportedDeterminismClaim {
                    scope,
                    reason: "denies reproducibility while naming a test that asserts it",
                });
            }
            (false, DeterminismEvidence::Declared { .. }) => {
                return Err(CapabilityError::UnsupportedDeterminismClaim {
                    scope,
                    reason: "denies reproducibility while declaring a basis for it; \
                             a scope that is not reproducible is not claimed",
                });
            }
            (
                true,
                DeterminismEvidence::AssertedBy { .. } | DeterminismEvidence::Declared { .. },
            )
            | (false, DeterminismEvidence::NotClaimed { .. }) => {}
        }
        Ok(Self {
            scope,
            reproducible,
            evidence,
            qualification,
        })
    }

    /// The scope.
    #[must_use]
    pub const fn scope(&self) -> DeterminismScope {
        self.scope
    }

    /// Whether the method claims reproducibility in this scope.
    #[must_use]
    pub const fn is_reproducible(&self) -> bool {
        self.reproducible
    }

    /// Whether a named test asserts the claim, rather than its implementor
    /// declaring it.
    #[must_use]
    pub const fn is_asserted(&self) -> bool {
        matches!(self.evidence, DeterminismEvidence::AssertedBy { .. })
    }

    /// What supports the claim.
    #[must_use]
    pub const fn evidence(&self) -> &DeterminismEvidence {
        &self.evidence
    }

    /// The condition the claim holds under, or the extent of the failure.
    #[must_use]
    pub fn qualification(&self) -> &str {
        &self.qualification
    }
}

/// A method's determinism limits: one claim per scope, no scope omitted.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DeterminismLimits {
    claims: Vec<DeterminismClaim>,
}

impl DeterminismLimits {
    /// The limits from one claim per [`DeterminismScope`].
    ///
    /// Refuses a missing scope and a repeated one. A missing scope is the
    /// defaulting this module exists to prevent: it would let a reader assume
    /// whichever answer suited the claim being made.
    pub fn new(claims: Vec<DeterminismClaim>) -> Result<Self, CapabilityError> {
        for (index, claim) in claims.iter().enumerate() {
            if claims[..index].iter().any(|e| e.scope == claim.scope) {
                return Err(CapabilityError::DuplicateDeterminismScope { scope: claim.scope });
            }
        }
        for scope in DeterminismScope::ALL {
            if !claims.iter().any(|claim| claim.scope == scope) {
                return Err(CapabilityError::MissingDeterminismScope { scope });
            }
        }
        Ok(Self { claims })
    }

    /// The claims, in the order they were supplied.
    #[must_use]
    pub fn claims(&self) -> &[DeterminismClaim] {
        &self.claims
    }

    /// The claim for one scope. Total, because every scope is present.
    #[must_use]
    pub fn claim(&self, scope: DeterminismScope) -> &DeterminismClaim {
        self.claims
            .iter()
            .find(|claim| claim.scope == scope)
            .expect("DeterminismLimits::new admits only a complete set of scopes")
    }

    /// The scopes a named test asserts, which is what a report may cite.
    pub fn asserted_scopes(&self) -> impl Iterator<Item = DeterminismScope> + '_ {
        self.claims
            .iter()
            .filter(|claim| claim.is_asserted())
            .map(DeterminismClaim::scope)
    }
}

/// One algorithm's capability manifest, per SPECS.md Section 9.3.
///
/// Every field is required. There is no `Default`, and no constructor that
/// fills one in: a manifest that does not know what data its method requires
/// is not a manifest, and a defaulted field would be indistinguishable from a
/// declared one after the fact.
///
/// Build the fields through their own validating constructors, then call
/// [`CapabilityManifest::validate`] with the declaring crate's Cargo features
/// for the cross-field rules.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CapabilityManifest {
    /// Schema version of the manifest itself.
    pub schema_version: SchemaVersion,
    /// Stable method identifier.
    pub method: MethodId,
    /// Implementation version of the method, not of this manifest's schema.
    /// A major bump is a behaviour change that demotes dependent claims under
    /// SPECS.md Section 3.
    pub version: SchemaVersion,
    /// The Section 9.3 capabilities the implementation actually has.
    pub capabilities: Vec<AlgorithmCapability>,
    /// The observation contract.
    pub observation: VectorSchema,
    /// The action contract.
    pub action: VectorSchema,
    /// What data the method requires.
    pub data: RequiredData,
    /// The Cargo feature that selects it.
    pub feature_gate: FeatureGate,
    /// What it does and does not claim about reproducibility.
    pub determinism: DeterminismLimits,
    /// The artifact schemas it reads or writes.
    pub artifacts: Vec<SchemaRef>,
    /// The scientific claim the run is expected to support, stated before the
    /// run — SPECS.md Section 9.3 ("expected scientific claim") and Section
    /// 9.5 item 2 ("with the expected claim stated before the run").
    ///
    /// The *evidence state* of that claim is not here: it lives in
    /// [`crate::evidence::Claim`] and in the ledger, because it changes after
    /// the manifest is written.
    pub expected_claim: String,
    /// What a retrieval-augmented method declares under SPECS.md Section
    /// 9.7.1 — corpus, query, retrieval unit, similarity and its version,
    /// admission filter and mixing — and `None` for every method that does
    /// not retrieve.
    ///
    /// The one optional field on this manifest, and optional in the schema
    /// sense of Section 9.6 item 1 rather than in the "nobody filled it in"
    /// sense: `None` states that the method reads no corpus, and a method
    /// that *does* cannot carry `None`, because
    /// [`CapabilityManifest::validate`] refuses a manifest whose declaration
    /// and feature gate disagree. Every element inside it is already
    /// non-defaultable: see [`crate::retrieval`].
    pub retrieval: Option<RetrievalDeclaration>,
}

impl CapabilityManifest {
    /// Checks the manifest's cross-field rules and its feature gate.
    ///
    /// `declared_features` is the declaring crate's own Cargo feature list.
    /// This crate cannot read another crate's `Cargo.toml` — Section 2.1's
    /// dependency closure admits no build-script or process launch for it — so
    /// the features arrive from the caller, exactly as a source revision does
    /// under ADR 0036. The declaring crate's own test is what keeps the list
    /// honest; `robot_learn::capability`'s does it by reading its manifest at
    /// compile time.
    pub fn validate(&self, declared_features: &[&str]) -> Result<(), CapabilityError> {
        if !CAPABILITY_MANIFEST_SCHEMA_VERSION.can_read(self.schema_version) {
            return Err(CapabilityError::IncompatibleSchema {
                reader: CAPABILITY_MANIFEST_SCHEMA_VERSION,
                data: self.schema_version,
            });
        }
        if self.expected_claim.trim().is_empty() {
            return Err(CapabilityError::BlankDeclaration {
                field: "expected_claim",
            });
        }
        for (index, capability) in self.capabilities.iter().enumerate() {
            if self.capabilities[..index].contains(capability) {
                return Err(CapabilityError::DuplicateCapability {
                    capability: *capability,
                });
            }
        }
        for required in AlgorithmCapability::REQUIRED {
            if !self.capabilities.contains(&required) {
                return Err(CapabilityError::MissingRequiredCapability {
                    capability: required,
                });
            }
        }
        if self.artifacts.is_empty() {
            return Err(CapabilityError::NoArtifactCompatibility);
        }
        for (index, artifact) in self.artifacts.iter().enumerate() {
            if self.artifacts[..index]
                .iter()
                .any(|earlier| earlier.record == artifact.record)
            {
                return Err(CapabilityError::DuplicateArtifactCompatibility {
                    record: artifact.record.clone(),
                });
            }
        }
        self.validate_feature_gate(declared_features)?;
        self.validate_retrieval()?;
        self.validate_determinism()
    }

    /// Whether a retrieval declaration agrees with the rest of the manifest.
    ///
    /// The declaration itself cannot be built incoherently — `crate::retrieval`
    /// refuses every blank and contradictory element in its own constructors —
    /// so what is left here is what only the whole manifest can see:
    ///
    /// - A retrieval-augmented method behind no Cargo feature would be part of
    ///   the default build, which Section 9.6 item 3 keeps as "the qualified
    ///   baseline" and Section 9.7.2 item 8 requires the retriever to be
    ///   removable from.
    /// - A method that reads a corpus and declares no stored data has not
    ///   declared its required data (Section 9.3), and
    ///   [`StoredData::None`]'s reason would be contradicted by its own
    ///   corpus list.
    /// - A corpus the method retrieves from and does not require as a dataset
    ///   is a corpus no run record would name.
    fn validate_retrieval(&self) -> Result<(), CapabilityError> {
        let Some(retrieval) = &self.retrieval else {
            return Ok(());
        };
        let refuse = |reason: String| {
            Err(CapabilityError::IncoherentRetrievalDeclaration {
                method: self.method.clone(),
                reason,
            })
        };
        if matches!(self.feature_gate, FeatureGate::Baseline) {
            return refuse(
                "it declares retrieval and no Cargo feature gate, so the retriever could not be \
                 removed without changing the default build (Section 9.7.2 item 8)"
                    .to_owned(),
            );
        }
        if matches!(self.data.stored, StoredData::None { .. }) {
            return refuse(
                "it declares retrieval from a corpus and declares that it reads no stored data"
                    .to_owned(),
            );
        }
        for corpus in retrieval.corpora() {
            if !self
                .data
                .stored
                .requirements()
                .iter()
                .any(|requirement| requirement.dataset() == corpus.name())
            {
                return refuse(format!(
                    "it retrieves from corpus {} and does not require it as a dataset in \
                     data.stored",
                    corpus.name()
                ));
            }
        }
        Ok(())
    }

    /// Whether the gate names a real Cargo feature of the declaring crate.
    fn validate_feature_gate(&self, declared_features: &[&str]) -> Result<(), CapabilityError> {
        let Some(feature) = self.feature_gate.name() else {
            return Ok(());
        };
        if declared_features.contains(&feature.as_str()) {
            Ok(())
        } else {
            Err(CapabilityError::UnknownFeatureGate {
                method: self.method.clone(),
                feature: feature.clone(),
                declared: declared_features.iter().map(|f| (*f).to_owned()).collect(),
            })
        }
    }

    /// Whether every determinism claim is one this manifest can support.
    ///
    /// A claim whose scope depends on a capability the manifest does not
    /// declare is refused by name: a method with no checkpoint cannot claim
    /// that a resumed run reproduces, because it cannot resume.
    fn validate_determinism(&self) -> Result<(), CapabilityError> {
        for claim in self.determinism.claims() {
            if !claim.is_reproducible() {
                continue;
            }
            if let Some(needed) = claim.scope().depends_on() {
                if !self.capabilities.contains(&needed) {
                    return Err(CapabilityError::UnsupportableDeterminismClaim {
                        scope: claim.scope(),
                        missing_capability: needed,
                    });
                }
            }
        }
        Ok(())
    }

    /// Whether the method declares a capability.
    #[must_use]
    pub fn declares(&self, capability: AlgorithmCapability) -> bool {
        self.capabilities.contains(&capability)
    }
}

/// Checks that no two manifests claim the same method ID.
///
/// SPECS.md Section 9.6 item 2: "Capability names MUST be validated for
/// uniqueness before a run starts." A registry built from manifests calls this
/// once, before work begins; nothing calls it from a control tick.
pub fn validate_unique<'a, I>(manifests: I) -> Result<(), CapabilityError>
where
    I: IntoIterator<Item = &'a CapabilityManifest>,
{
    let mut seen: Vec<&MethodId> = Vec::new();
    for manifest in manifests {
        if seen.contains(&&manifest.method) {
            return Err(CapabilityError::DuplicateMethodId {
                method: manifest.method.clone(),
            });
        }
        seen.push(&manifest.method);
    }
    Ok(())
}

/// Why a capability manifest, or a part of one, was refused.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum CapabilityError {
    /// A method ID was blank or not `crate/method`.
    MalformedMethodId {
        /// The text supplied.
        text: String,
        /// What was wrong with it.
        reason: String,
    },
    /// A version did not parse as `MAJOR.MINOR`.
    MalformedVersion {
        /// The field it belongs to.
        field: &'static str,
        /// The text supplied.
        text: String,
    },
    /// A schema reference named nothing, or named something a record name may
    /// not be.
    MalformedSchemaReference {
        /// The field it belongs to.
        field: &'static str,
        /// The text supplied.
        text: String,
        /// What was wrong with it.
        reason: String,
    },
    /// A vector contract declared a width of zero.
    ZeroWidth {
        /// The field it belongs to.
        field: &'static str,
    },
    /// A required free-text declaration was blank.
    BlankDeclaration {
        /// The field left blank.
        field: &'static str,
    },
    /// `StoredData::Required` was given no datasets. The absence of stored
    /// data is [`StoredData::None`], with its reason.
    EmptyStoredDataList,
    /// Two data requirements named the same dataset.
    DuplicateDataRequirement {
        /// The repeated dataset.
        dataset: Name,
    },
    /// The manifest declares the same capability twice.
    DuplicateCapability {
        /// The repeated capability.
        capability: AlgorithmCapability,
    },
    /// The manifest omits a capability no algorithm can omit.
    MissingRequiredCapability {
        /// The missing capability.
        capability: AlgorithmCapability,
    },
    /// The manifest names no artifact schema.
    NoArtifactCompatibility,
    /// Two artifact compatibility entries named the same record.
    DuplicateArtifactCompatibility {
        /// The repeated record.
        record: Name,
    },
    /// The feature gate is not a Cargo feature of the declaring crate.
    UnknownFeatureGate {
        /// The method whose gate it is.
        method: MethodId,
        /// The feature named.
        feature: Name,
        /// The features the declaring crate actually declares.
        declared: Vec<String>,
    },
    /// A determinism scope was not declared at all.
    MissingDeterminismScope {
        /// The missing scope.
        scope: DeterminismScope,
    },
    /// A determinism scope was declared twice.
    DuplicateDeterminismScope {
        /// The repeated scope.
        scope: DeterminismScope,
    },
    /// A determinism claim contradicts its own evidence.
    UnsupportedDeterminismClaim {
        /// The scope claimed.
        scope: DeterminismScope,
        /// The contradiction.
        reason: &'static str,
    },
    /// A determinism claim depends on a capability the manifest does not
    /// declare.
    UnsupportableDeterminismClaim {
        /// The scope claimed.
        scope: DeterminismScope,
        /// The capability the claim needs.
        missing_capability: AlgorithmCapability,
    },
    /// A retrieval declaration contradicts the rest of the manifest it is
    /// attached to. The declaration's own refusals are
    /// [`crate::retrieval::RetrievalDeclarationError`].
    IncoherentRetrievalDeclaration {
        /// The method whose manifest it is.
        method: MethodId,
        /// What contradicts what.
        reason: String,
    },
    /// Two manifests claimed the same method ID.
    DuplicateMethodId {
        /// The repeated identifier.
        method: MethodId,
    },
    /// The manifest's own schema version cannot be read by this build.
    IncompatibleSchema {
        /// What this build supports.
        reader: SchemaVersion,
        /// What the manifest declares.
        data: SchemaVersion,
    },
}

impl fmt::Display for CapabilityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MalformedMethodId { text, reason } => {
                write!(f, "malformed method id {text:?}: {reason}")
            }
            Self::MalformedVersion { field, text } => {
                write!(f, "field {field:?} holds a malformed version {text:?}")
            }
            Self::MalformedSchemaReference {
                field,
                text,
                reason,
            } => write!(
                f,
                "field {field:?} holds a schema reference {text:?} that names nothing: {reason}"
            ),
            Self::ZeroWidth { field } => {
                write!(f, "field {field:?} declares a width of zero")
            }
            Self::BlankDeclaration { field } => {
                write!(f, "field {field:?} is required and was left blank")
            }
            Self::EmptyStoredDataList => f.write_str(
                "stored data was declared required with no datasets; \
                 an absence of stored data is StoredData::None with its reason",
            ),
            Self::DuplicateDataRequirement { dataset } => {
                write!(f, "dataset {dataset} is required twice")
            }
            Self::DuplicateCapability { capability } => {
                write!(f, "capability {capability} is declared twice")
            }
            Self::MissingRequiredCapability { capability } => {
                write!(f, "capability {capability} is required and not declared")
            }
            Self::NoArtifactCompatibility => {
                f.write_str("the manifest names no artifact schema it reads or writes")
            }
            Self::DuplicateArtifactCompatibility { record } => {
                write!(f, "artifact schema {record} is named twice")
            }
            Self::UnknownFeatureGate {
                method,
                feature,
                declared,
            } => write!(
                f,
                "method {method} is gated on feature {feature}, which crate {} does not declare \
                 (it declares: {})",
                method.crate_name(),
                if declared.is_empty() {
                    "no features".to_owned()
                } else {
                    declared.join(", ")
                }
            ),
            Self::MissingDeterminismScope { scope } => {
                write!(f, "determinism scope {scope} is not declared")
            }
            Self::DuplicateDeterminismScope { scope } => {
                write!(f, "determinism scope {scope} is declared twice")
            }
            Self::UnsupportedDeterminismClaim { scope, reason } => {
                write!(f, "determinism claim for {scope} {reason}")
            }
            Self::UnsupportableDeterminismClaim {
                scope,
                missing_capability,
            } => write!(
                f,
                "determinism claim for {scope} needs capability {missing_capability}, \
                 which the manifest does not declare"
            ),
            Self::IncoherentRetrievalDeclaration { method, reason } => {
                write!(
                    f,
                    "method {method} declares retrieval incoherently: {reason}"
                )
            }
            Self::DuplicateMethodId { method } => {
                write!(f, "method id {method} is claimed by two manifests")
            }
            Self::IncompatibleSchema { reader, data } => write!(
                f,
                "this build reads capability manifests at {reader} and the manifest declares {data}"
            ),
        }
    }
}

impl core::error::Error for CapabilityError {}

#[cfg(test)]
mod tests {
    use super::*;

    /// A manifest that validates, for a crate declaring no features. Each
    /// test below breaks exactly one thing about it.
    fn manifest() -> CapabilityManifest {
        CapabilityManifest {
            schema_version: CAPABILITY_MANIFEST_SCHEMA_VERSION,
            method: MethodId::parse("test-crate/method").unwrap(),
            version: SchemaVersion::new(1, 0),
            capabilities: vec![
                AlgorithmCapability::Initialization,
                AlgorithmCapability::ObservationRequirements,
                AlgorithmCapability::ActionContract,
                AlgorithmCapability::ExperienceCollection,
                AlgorithmCapability::Update,
                AlgorithmCapability::Checkpoint,
            ],
            observation: VectorSchema::new(
                "observation",
                SchemaRef::parse("observation", "transition.observation@1.0").unwrap(),
                DeclaredWidth::FromEnvironment,
            )
            .unwrap(),
            action: VectorSchema::new(
                "action",
                SchemaRef::parse("action", "transition.action@1.0").unwrap(),
                DeclaredWidth::Fixed(3),
            )
            .unwrap(),
            data: RequiredData {
                experience: ExperienceSource::collected("test::Environment").unwrap(),
                stored: StoredData::none("on-policy; it reads no stored dataset").unwrap(),
            },
            feature_gate: FeatureGate::Baseline,
            determinism: limits(),
            artifacts: vec![SchemaRef::parse("artifacts", "checkpoint@2.0").unwrap()],
            expected_claim: "the method does what the test says".to_owned(),
            retrieval: None,
        }
    }

    fn limits() -> DeterminismLimits {
        let claims = DeterminismScope::ALL
            .into_iter()
            .map(|scope| match scope {
                DeterminismScope::AcrossBuilds | DeterminismScope::AcrossDevices => {
                    DeterminismClaim::new(
                        scope,
                        false,
                        DeterminismEvidence::not_claimed("never measured").unwrap(),
                        "unmeasured",
                    )
                    .unwrap()
                }
                _ => DeterminismClaim::new(
                    scope,
                    true,
                    DeterminismEvidence::asserted_by("tests::some_test").unwrap(),
                    "from the recorded seeds",
                )
                .unwrap(),
            })
            .collect();
        DeterminismLimits::new(claims).unwrap()
    }

    #[test]
    fn a_complete_manifest_validates_against_a_crate_with_no_features() {
        assert_eq!(manifest().validate(&[]), Ok(()));
    }

    #[test]
    fn a_method_id_is_refused_when_it_is_blank_or_not_crate_slash_method() {
        for text in [
            "",
            "ppo",
            "robot-learn/",
            "/ppo",
            "a/b/c",
            "robot learn/ppo",
        ] {
            assert!(
                matches!(
                    MethodId::parse(text),
                    Err(CapabilityError::MalformedMethodId { .. })
                ),
                "{text:?} should not parse as a method id"
            );
        }
        let id = MethodId::parse("robot-learn/ppo").unwrap();
        assert_eq!(id.to_string(), "robot-learn/ppo");
        assert_eq!(id.crate_name().as_str(), "robot-learn");
        assert_eq!(id.method().as_str(), "ppo");
    }

    #[test]
    fn a_schema_reference_that_names_nothing_is_refused_by_field() {
        assert!(matches!(
            SchemaRef::parse("observation", "@1.0"),
            Err(CapabilityError::MalformedSchemaReference {
                field: "observation",
                ..
            })
        ));
        assert!(matches!(
            SchemaRef::parse("observation", "transition.observation"),
            Err(CapabilityError::MalformedSchemaReference { .. })
        ));
        assert!(matches!(
            SchemaRef::parse("observation", "two words@1.0"),
            Err(CapabilityError::MalformedSchemaReference { .. })
        ));
    }

    #[test]
    fn a_version_that_does_not_parse_is_refused_by_field() {
        for text in ["", "1", "1.x", "x.1", "1.0.0"] {
            assert!(
                matches!(
                    parse_version("version", text),
                    Err(CapabilityError::MalformedVersion {
                        field: "version",
                        ..
                    })
                ),
                "{text:?} should not parse as a version"
            );
        }
        assert_eq!(
            SchemaRef::parse("artifacts", "checkpoint@2.11")
                .unwrap()
                .version(),
            SchemaVersion::new(2, 11)
        );
    }

    #[test]
    fn a_zero_width_contract_is_refused_rather_than_read_as_a_default() {
        assert_eq!(
            VectorSchema::new(
                "action",
                SchemaRef::parse("action", "transition.action@1.0").unwrap(),
                DeclaredWidth::Fixed(0),
            ),
            Err(CapabilityError::ZeroWidth { field: "action" })
        );
    }

    #[test]
    fn a_feature_gate_the_declaring_crate_does_not_declare_is_refused_by_name() {
        let mut m = manifest();
        m.feature_gate = FeatureGate::feature("latent-skills").unwrap();
        let error = m.validate(&["competitive"]).unwrap_err();
        match &error {
            CapabilityError::UnknownFeatureGate {
                method,
                feature,
                declared,
            } => {
                assert_eq!(method.to_string(), "test-crate/method");
                assert_eq!(feature.as_str(), "latent-skills");
                assert_eq!(declared, &vec!["competitive".to_owned()]);
            }
            other => panic!("expected an unknown feature gate, got {other:?}"),
        }
        assert!(error.to_string().contains("latent-skills"));
        assert_eq!(m.validate(&["competitive", "latent-skills"]), Ok(()));
    }

    #[test]
    fn a_baseline_gate_needs_no_feature_to_exist() {
        let m = manifest();
        assert_eq!(m.feature_gate.name(), None);
        assert_eq!(m.validate(&[]), Ok(()));
    }

    #[test]
    fn a_determinism_claim_the_manifest_cannot_support_is_refused_by_scope() {
        // Claiming that a resumed run reproduces, without a checkpoint to
        // resume from.
        let mut m = manifest();
        m.capabilities
            .retain(|c| *c != AlgorithmCapability::Checkpoint);
        assert_eq!(
            m.validate(&[]),
            Err(CapabilityError::UnsupportableDeterminismClaim {
                scope: DeterminismScope::AcrossResume,
                missing_capability: AlgorithmCapability::Checkpoint,
            })
        );
    }

    #[test]
    fn a_determinism_claim_that_contradicts_its_own_evidence_is_refused() {
        assert!(matches!(
            DeterminismClaim::new(
                DeterminismScope::AcrossDevices,
                true,
                DeterminismEvidence::not_claimed("never measured").unwrap(),
                "none",
            ),
            Err(CapabilityError::UnsupportedDeterminismClaim { .. })
        ));
        assert!(matches!(
            DeterminismClaim::new(
                DeterminismScope::AcrossDevices,
                false,
                DeterminismEvidence::asserted_by("tests::t").unwrap(),
                "none",
            ),
            Err(CapabilityError::UnsupportedDeterminismClaim { .. })
        ));
        assert!(matches!(
            DeterminismClaim::new(
                DeterminismScope::AcrossDevices,
                false,
                DeterminismEvidence::declared("single-threaded").unwrap(),
                "none",
            ),
            Err(CapabilityError::UnsupportedDeterminismClaim { .. })
        ));
    }

    #[test]
    fn determinism_limits_refuse_a_missing_or_repeated_scope() {
        let full = limits();
        let one_short: Vec<DeterminismClaim> = full
            .claims()
            .iter()
            .filter(|claim| claim.scope() != DeterminismScope::AcrossThreadCounts)
            .cloned()
            .collect();
        assert_eq!(
            DeterminismLimits::new(one_short),
            Err(CapabilityError::MissingDeterminismScope {
                scope: DeterminismScope::AcrossThreadCounts
            })
        );

        let mut doubled = full.claims().to_vec();
        doubled.push(full.claim(DeterminismScope::AcrossResume).clone());
        assert_eq!(
            DeterminismLimits::new(doubled),
            Err(CapabilityError::DuplicateDeterminismScope {
                scope: DeterminismScope::AcrossResume
            })
        );
    }

    #[test]
    fn an_asserted_claim_is_distinguishable_from_a_merely_declared_one() {
        let claims: Vec<DeterminismClaim> = DeterminismScope::ALL
            .into_iter()
            .map(|scope| {
                let evidence = if scope == DeterminismScope::AcrossThreadCounts {
                    DeterminismEvidence::declared("the crate spawns no thread").unwrap()
                } else {
                    DeterminismEvidence::asserted_by("tests::t").unwrap()
                };
                DeterminismClaim::new(scope, true, evidence, "stated").unwrap()
            })
            .collect();
        let limits = DeterminismLimits::new(claims).unwrap();
        let asserted: Vec<DeterminismScope> = limits.asserted_scopes().collect();
        assert_eq!(asserted.len(), DeterminismScope::ALL.len() - 1);
        assert!(!asserted.contains(&DeterminismScope::AcrossThreadCounts));
        let declared = limits.claim(DeterminismScope::AcrossThreadCounts);
        assert!(declared.is_reproducible());
        assert!(!declared.is_asserted());
        assert_eq!(declared.evidence().state(), "declared");
        assert_eq!(declared.evidence().test(), None);
    }

    #[test]
    fn a_blank_declaration_is_refused_wherever_one_is_required() {
        assert_eq!(
            DeterminismEvidence::asserted_by("  "),
            Err(CapabilityError::BlankDeclaration {
                field: "determinism.evidence.test"
            })
        );
        assert_eq!(
            DeterminismEvidence::declared(""),
            Err(CapabilityError::BlankDeclaration {
                field: "determinism.evidence.basis"
            })
        );
        assert_eq!(
            DeterminismEvidence::not_claimed(""),
            Err(CapabilityError::BlankDeclaration {
                field: "determinism.evidence.reason"
            })
        );
        assert_eq!(
            ExperienceSource::collected(" "),
            Err(CapabilityError::BlankDeclaration {
                field: "data.experience.interface"
            })
        );
        assert_eq!(
            ExperienceSource::not_collected(""),
            Err(CapabilityError::BlankDeclaration {
                field: "data.experience.reason"
            })
        );
        assert_eq!(
            StoredData::none(""),
            Err(CapabilityError::BlankDeclaration {
                field: "data.stored.reason"
            })
        );
        assert_eq!(
            DeterminismClaim::new(
                DeterminismScope::AcrossDevices,
                false,
                DeterminismEvidence::not_claimed("never measured").unwrap(),
                "",
            ),
            Err(CapabilityError::BlankDeclaration {
                field: "determinism.qualification"
            })
        );
        let mut m = manifest();
        m.expected_claim = "   ".to_owned();
        assert_eq!(
            m.validate(&[]),
            Err(CapabilityError::BlankDeclaration {
                field: "expected_claim"
            })
        );
    }

    #[test]
    fn an_absence_of_stored_data_is_a_reason_and_never_an_empty_list() {
        assert_eq!(
            StoredData::required(Vec::new()),
            Err(CapabilityError::EmptyStoredDataList)
        );
        let none = StoredData::none("on-policy").unwrap();
        assert!(none.requirements().is_empty());
        let dataset = DataRequirement::new(
            "g1-capture-v1",
            SchemaRef::parse("data", "motion@1.0").unwrap(),
        )
        .unwrap();
        let repeated = StoredData::required(vec![dataset.clone(), dataset.clone()]);
        assert_eq!(
            repeated,
            Err(CapabilityError::DuplicateDataRequirement {
                dataset: dataset.dataset().clone()
            })
        );
        let one = StoredData::required(vec![dataset]).unwrap();
        assert_eq!(one.requirements().len(), 1);
        assert_eq!(one.requirements()[0].schema().record().as_str(), "motion");
    }

    #[test]
    fn a_manifest_omitting_a_required_capability_is_refused_by_capability() {
        let mut m = manifest();
        m.capabilities.retain(|c| *c != AlgorithmCapability::Update);
        assert_eq!(
            m.validate(&[]),
            Err(CapabilityError::MissingRequiredCapability {
                capability: AlgorithmCapability::Update
            })
        );

        let mut m = manifest();
        m.capabilities.push(AlgorithmCapability::Update);
        assert_eq!(
            m.validate(&[]),
            Err(CapabilityError::DuplicateCapability {
                capability: AlgorithmCapability::Update
            })
        );
    }

    #[test]
    fn a_manifest_naming_no_artifact_or_the_same_one_twice_is_refused() {
        let mut m = manifest();
        m.artifacts.clear();
        assert_eq!(
            m.validate(&[]),
            Err(CapabilityError::NoArtifactCompatibility)
        );

        let mut m = manifest();
        m.artifacts
            .push(SchemaRef::parse("artifacts", "checkpoint@2.0").unwrap());
        assert_eq!(
            m.validate(&[]),
            Err(CapabilityError::DuplicateArtifactCompatibility {
                record: Name::new("checkpoint").unwrap()
            })
        );
    }

    #[test]
    fn two_manifests_claiming_one_method_id_are_refused_before_a_run() {
        let first = manifest();
        let mut second = manifest();
        second.version = SchemaVersion::new(2, 0);
        assert_eq!(
            validate_unique([&first, &second]),
            Err(CapabilityError::DuplicateMethodId {
                method: first.method.clone()
            })
        );

        let mut other = manifest();
        other.method = MethodId::parse("test-crate/other").unwrap();
        assert_eq!(validate_unique([&first, &other]), Ok(()));
        assert_eq!(validate_unique(Vec::<&CapabilityManifest>::new()), Ok(()));
    }

    #[test]
    fn a_manifest_from_a_newer_minor_schema_is_refused_rather_than_read() {
        let mut m = manifest();
        m.schema_version = SchemaVersion::new(
            CAPABILITY_MANIFEST_SCHEMA_VERSION.major,
            CAPABILITY_MANIFEST_SCHEMA_VERSION.minor + 1,
        );
        assert!(matches!(
            m.validate(&[]),
            Err(CapabilityError::IncompatibleSchema { .. })
        ));
    }

    #[test]
    fn every_capability_and_scope_identifier_round_trips() {
        for capability in AlgorithmCapability::ALL {
            assert_eq!(
                AlgorithmCapability::parse(capability.id()),
                Some(capability)
            );
        }
        assert_eq!(AlgorithmCapability::parse("distillation"), None);
        for scope in DeterminismScope::ALL {
            assert_eq!(DeterminismScope::parse(scope.id()), Some(scope));
        }
        assert_eq!(DeterminismScope::parse("across-moons"), None);
    }

    /// A minimal Section 9.7.1 declaration, built from `crate::retrieval`'s
    /// own constructors so that this module tests only the cross-field rules.
    fn retrieval_declaration() -> crate::retrieval::RetrievalDeclaration {
        use crate::motion::SourceLicense;
        use crate::retrieval::{
            AdmissionCheck, AdmissionFilterDeclaration, Alignment, CorpusDeclaration, CorpusIndex,
            CorpusProvenance, EmptyRetrievalBehavior, FeatureSource, MixingDeclaration, MixingRule,
            QueryDeclaration, QueryField, QueryKind, RetrievalDeclaration, RetrievalSchedule,
            RetrievalUnit, RetrievalUnitDeclaration, SimilarityDeclaration, SimilarityMetric,
            TransitionField,
        };
        let features = FeatureSource::structured("mean-observation", "worktree").unwrap();
        RetrievalDeclaration::new(
            vec![CorpusDeclaration::new(
                "fixture-corpus",
                "rev-1",
                SourceLicense {
                    identifier: "repository-authored-fixture".to_owned(),
                    training_permitted: true,
                    redistribution_permitted: false,
                    commercial_permitted: false,
                    retention: None,
                    source_reference: "capability.rs tests".to_owned(),
                },
                CorpusProvenance::Synthetic {
                    generator: "tests".to_owned(),
                    profile: "fixture-humanoid/1.0".to_owned(),
                    is_target: true,
                },
                CorpusIndex::new(features.clone(), 3).unwrap(),
            )
            .unwrap()],
            QueryDeclaration::new(
                QueryKind::StateWindow,
                vec![QueryField::Whole(TransitionField::Observation)],
            )
            .unwrap(),
            RetrievalUnitDeclaration::new(
                RetrievalUnit::SingleTransition,
                SchemaRef::parse("retrieval.unit", "transition@1.0").unwrap(),
            )
            .unwrap(),
            SimilarityDeclaration::new(
                "mean-observation-euclidean",
                "1.0",
                SimilarityMetric::SquaredEuclidean,
                features,
                Alignment::Exact,
            )
            .unwrap(),
            AdmissionFilterDeclaration::new(vec![
                AdmissionCheck::LicensePermitsTraining,
                AdmissionCheck::embodiment_compatible("fixture-humanoid/1.0").unwrap(),
                AdmissionCheck::SchemaConforms,
                AdmissionCheck::HeldOutExcluded,
            ])
            .unwrap(),
            MixingDeclaration::new(
                MixingRule::FixedFraction {
                    retrieved_fraction: 0.25,
                },
                EmptyRetrievalBehavior::TargetOnlyUpdate,
            )
            .unwrap(),
            RetrievalSchedule::Offline,
        )
        .unwrap()
    }

    #[test]
    fn a_manifest_without_retrieval_is_unaffected_by_the_optional_field() {
        // Section 9.6 item 1's additive rule, as a test: the field exists and
        // the baseline manifest neither carries nor needs it.
        let m = manifest();
        assert_eq!(m.retrieval, None);
        assert_eq!(m.validate(&[]), Ok(()));
        assert_eq!(m.schema_version, SchemaVersion::new(1, 1));
    }

    #[test]
    fn a_retrieval_declaration_behind_no_feature_gate_is_refused() {
        let mut m = manifest();
        m.retrieval = Some(retrieval_declaration());
        let error = m.validate(&[]).unwrap_err();
        assert!(
            matches!(&error, CapabilityError::IncoherentRetrievalDeclaration { reason, .. }
                if reason.contains("removed")),
            "expected the removability refusal, got {error:?}"
        );
        assert!(error.to_string().contains("test-crate/method"));
    }

    #[test]
    fn a_retrieval_declaration_whose_corpus_is_not_a_required_dataset_is_refused() {
        let mut m = manifest();
        m.feature_gate = FeatureGate::feature("retrieval").unwrap();
        m.retrieval = Some(retrieval_declaration());

        // Stored data declared absent, while a corpus is retrieved from.
        let error = m.validate(&["retrieval"]).unwrap_err();
        assert!(
            matches!(&error, CapabilityError::IncoherentRetrievalDeclaration { reason, .. }
                if reason.contains("reads no stored data")),
            "expected the stored-data refusal, got {error:?}"
        );

        // A dataset list that names the wrong corpus.
        m.data.stored = StoredData::required(vec![DataRequirement::new(
            "some-other-corpus",
            SchemaRef::parse("data.schema", "transition@1.0").unwrap(),
        )
        .unwrap()])
        .unwrap();
        let error = m.validate(&["retrieval"]).unwrap_err();
        assert!(
            matches!(&error, CapabilityError::IncoherentRetrievalDeclaration { reason, .. }
                if reason.contains("fixture-corpus")),
            "expected the unnamed-corpus refusal, got {error:?}"
        );

        // And the coherent manifest validates.
        m.data.stored = StoredData::required(vec![DataRequirement::new(
            "fixture-corpus",
            SchemaRef::parse("data.schema", "transition@1.0").unwrap(),
        )
        .unwrap()])
        .unwrap();
        assert_eq!(m.validate(&["retrieval"]), Ok(()));
    }

    #[test]
    fn declares_answers_from_the_declared_set_and_not_from_the_closed_enum() {
        let m = manifest();
        assert!(m.declares(AlgorithmCapability::Checkpoint));
        assert!(!m.declares(AlgorithmCapability::Export));
        assert!(!m.declares(AlgorithmCapability::Evaluation));
    }
}
