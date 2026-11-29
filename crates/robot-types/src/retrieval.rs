//! What a retrieval-augmented method declares about itself, per SPECS.md
//! Section 9.7.1.
//!
//! Section 9.7.1: "A retrieval-augmented method is admitted through the
//! experience-retrieval provider of Section 9.3 and MUST declare each of the
//! following in its manifest" — corpus (revisions, licences under Section 7.5
//! and embodiment provenance), query (what is matched and the observation
//! fields it may legally read), retrieval unit (a view over the canonical
//! schema of Section 7.6, "never as a new format"), similarity (metric,
//! feature source, **its version**, and whether alignment is exact,
//! approximate or time-warped), admission filter (the feasibility,
//! embodiment-compatibility and licence checks) and mixing (how retrieved and
//! target data are weighted, "and what the learner does when retrieval
//! returns nothing").
//!
//! [`RetrievalDeclaration`] is that table as a type, reached from
//! [`crate::capability::CapabilityManifest::retrieval`]. It is an **additive
//! optional field** on that manifest with a minor schema bump, per Section
//! 9.6 item 1: a method that does not retrieve carries `None` and is
//! unaffected, and an older reader refuses a newer minor rather than guessing
//! at it.
//!
//! # Nothing here is defaulted
//!
//! There is no `Default` and no constructor that fills a row in. Every
//! element is built through a validating constructor that refuses a blank or
//! incoherent value **by name**, because a defaulted retrieval declaration
//! and a declared one would be indistinguishable after the fact — and the
//! declaration is the only record of what a training set was selected by.
//!
//! # Provenance cannot be overstated
//!
//! [`CorpusClass`] follows the pattern `robot_adapt::mismatch::EvidenceClass`
//! established: provenance is a type, the constructor paths cannot claim more
//! than they were given, and a *set* of corpora takes its weakest member's
//! class. A corpus assembled in this repository is not a dataset, a corpus
//! from another robot is a cross-embodiment claim under Section 11.1, and a
//! licence that was never audited permits nothing
//! ([`crate::motion::SourceLicense::unaudited`]). As of this writing no
//! corpus is licensed for training (open question C-07) and no embedding
//! model exists in this workspace, so every declaration the workspace itself
//! builds is [`CorpusFidelity::Synthetic`] with structured features.
//!
//! # What this module does not do
//!
//! It does not retrieve, index, embed, mix or train — `robot-learn`'s
//! `retrieval` feature does that, offline. Section 9.7.2 item 1 forbids any
//! corpus query, index lookup or embedding computation on the control path,
//! and nothing here is reachable from a control tick.

use crate::capability::SchemaRef;
use crate::ids::Name;
use crate::motion::SourceLicense;
use crate::schema::SchemaVersion;
use crate::transition::{TransitionSchema, TRANSITION_SCHEMA_VERSION};
use core::fmt;

/// The largest share of an update batch retrieved data may take.
///
/// Section 9.7.2 item 4 requires a retrieval-augmented result to be compared
/// "against the same learner trained on the whole corpus, at equal update
/// budget", because "an improvement cannot be attributed to selection rather
/// than to data volume". A rule that puts the corpus in the majority of every
/// batch has already answered that comparison with volume, so
/// [`MixingDeclaration::new`] refuses it rather than letting retrieved data
/// silently dominate the update. A method that wants more says so by being a
/// corpus-training baseline instead.
pub const MAX_RETRIEVED_FRACTION: f64 = 0.5;

/// When retrieval runs.
///
/// Section 9.7.2 item 1: "Retrieval MUST run offline or between episodes. No
/// corpus query, index lookup or embedding computation may occur on the
/// control path." There is deliberately no third variant.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RetrievalSchedule {
    /// Before a run, as a data-selection pass over the corpus.
    Offline,
    /// Between episodes, never within one.
    BetweenEpisodes,
}

impl RetrievalSchedule {
    /// The canonical identifier used in a record.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Offline => "offline",
            Self::BetweenEpisodes => "between-episodes",
        }
    }
}

impl fmt::Display for RetrievalSchedule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.id())
    }
}

/// How a corpus's feature vectors were produced.
///
/// Section 9.7.1's similarity row asks for "the embedding or feature source"
/// and "its version"; Section 9.7.6 adds that an index built with an embedding
/// model "records the model identity and version". Both cases are here, and
/// neither can be built without a name: an index that claims an embedding it
/// cannot name is refused.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum FeatureSource {
    /// Structured features computed in this repository by a named function at
    /// a named revision — Section 10.1's "structured skill tags and numerical
    /// features", which that section makes the starting point.
    Structured {
        /// The function that computes them.
        function: String,
        /// The source revision that computed them.
        revision: String,
    },
    /// An embedding model, with its identity and version (Section 9.7.6). No
    /// embedding model exists in this workspace; this variant exists so that
    /// an index built with one cannot omit what built it.
    EmbeddingModel {
        /// Model identity.
        model: String,
        /// Model version. A change demotes dependent claims under Section 3.
        version: String,
    },
}

impl FeatureSource {
    /// Structured features. Refuses a blank function or revision.
    pub fn structured(
        function: impl Into<String>,
        revision: impl Into<String>,
    ) -> Result<Self, RetrievalDeclarationError> {
        let function = function.into();
        let revision = revision.into();
        if function.trim().is_empty() {
            return Err(RetrievalDeclarationError::FeatureFunctionNotNamed {
                field: "similarity.features.function",
            });
        }
        if revision.trim().is_empty() {
            return Err(RetrievalDeclarationError::FeatureFunctionNotNamed {
                field: "similarity.features.revision",
            });
        }
        Ok(Self::Structured { function, revision })
    }

    /// An embedding model. Refuses a blank identity or version: Section 9.7.6
    /// records both or the index is not recordable.
    pub fn embedding_model(
        model: impl Into<String>,
        version: impl Into<String>,
    ) -> Result<Self, RetrievalDeclarationError> {
        let model = model.into();
        let version = version.into();
        if model.trim().is_empty() {
            return Err(RetrievalDeclarationError::EmbeddingModelNotNamed {
                field: "index.embedding.model",
            });
        }
        if version.trim().is_empty() {
            return Err(RetrievalDeclarationError::EmbeddingModelNotNamed {
                field: "index.embedding.version",
            });
        }
        Ok(Self::EmbeddingModel { model, version })
    }

    /// Whether the features come from an embedding model.
    #[must_use]
    pub const fn is_embedding(&self) -> bool {
        matches!(self, Self::EmbeddingModel { .. })
    }

    /// A stable label for a record: `structured:fn@rev` or `embedding:m@v`.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Structured { function, revision } => format!("structured:{function}@{revision}"),
            Self::EmbeddingModel { model, version } => format!("embedding:{model}@{version}"),
        }
    }
}

/// The index built over one corpus, and what built it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CorpusIndex {
    features: FeatureSource,
    dimension: usize,
}

impl CorpusIndex {
    /// An index of the given feature width. Refuses a width of zero: a
    /// zero-width feature space ranks every fragment equally, which is a
    /// retriever that is doing nothing (Section 9.7.2 item 5).
    pub fn new(
        features: FeatureSource,
        dimension: usize,
    ) -> Result<Self, RetrievalDeclarationError> {
        if dimension == 0 {
            return Err(RetrievalDeclarationError::ZeroIndexDimension);
        }
        Ok(Self {
            features,
            dimension,
        })
    }

    /// What produced the feature vectors.
    #[must_use]
    pub const fn features(&self) -> &FeatureSource {
        &self.features
    }

    /// The feature width every fragment in this corpus is indexed at.
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.dimension
    }
}

/// How faithfully a corpus's data was produced, weakest first.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum CorpusFidelity {
    /// Authored in this repository or generated synthetically. Exercises the
    /// mechanism; says nothing about any robot or any real dataset.
    Synthetic,
    /// Recorded in simulation, by a named simulator revision.
    Simulated,
    /// Recorded on a physical robot.
    Hardware,
}

impl CorpusFidelity {
    /// Stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Synthetic => "synthetic",
            Self::Simulated => "simulated",
            Self::Hardware => "hardware",
        }
    }
}

/// Whether a corpus was produced on the target embodiment, weakest first.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum EmbodimentRelation {
    /// Produced on a different robot. Section 9.7.1: "A corpus assembled from
    /// robots other than the target is a cross-embodiment claim under Section
    /// 11.1."
    CrossEmbodiment,
    /// Produced on the target robot profile itself.
    TargetEmbodiment,
}

impl EmbodimentRelation {
    /// Stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::CrossEmbodiment => "cross-embodiment",
            Self::TargetEmbodiment => "target-embodiment",
        }
    }
}

/// What a corpus, or a set of corpora, lets a result claim.
///
/// Deliberately two independent axes rather than one total order: "recorded on
/// another robot" and "recorded in simulation on the target robot" are not
/// comparable, and inventing a comparison between them would be the kind of
/// quiet overstatement this type exists to prevent. A set's class is the
/// weakest fidelity any member has and the weakest embodiment relation any
/// member has, which is `robot_adapt::mismatch::EvidenceClass`'s rule applied
/// here: one synthetic corpus in an otherwise recorded set makes the set's
/// claim the synthetic one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CorpusClass {
    /// The weakest fidelity in the set.
    pub fidelity: CorpusFidelity,
    /// The weakest embodiment relation in the set.
    pub relation: EmbodimentRelation,
}

impl CorpusClass {
    /// What a training result over data of this class cannot be used to claim.
    #[must_use]
    pub const fn cannot_support(self) -> &'static str {
        match (self.fidelity, self.relation) {
            (CorpusFidelity::Synthetic, _) => {
                "nothing about a dataset: the corpus was authored or generated here, so a result \
                 over it is a statement about the mechanism and not about retrieved data"
            }
            (CorpusFidelity::Simulated, EmbodimentRelation::CrossEmbodiment) => {
                "nothing about the target robot: the corpus was simulated on another embodiment, \
                 which is a cross-embodiment claim under SPECS.md Section 11.1"
            }
            (CorpusFidelity::Simulated, EmbodimentRelation::TargetEmbodiment) => {
                "nothing about a physical robot: the corpus was recorded in simulation"
            }
            (CorpusFidelity::Hardware, EmbodimentRelation::CrossEmbodiment) => {
                "nothing about the target robot without the Section 11.1 cross-embodiment \
                 argument the other robot's data needs"
            }
            (CorpusFidelity::Hardware, EmbodimentRelation::TargetEmbodiment) => {
                "nothing outside the recorded conditions and the robot profile revision the \
                 corpus names"
            }
        }
    }

    /// A stable label for a record.
    #[must_use]
    pub fn label(self) -> String {
        format!("{}/{}", self.fidelity.name(), self.relation.name())
    }
}

/// Where a corpus's data physically came from.
///
/// Section 9.7.1 requires "their embodiment provenance". There is no `Unknown`
/// variant: a corpus whose provenance nobody can state is not declarable here,
/// which is stronger than a flag nobody checks.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum CorpusProvenance {
    /// Recorded on the named robot profile, which is the target.
    TargetRobot {
        /// Robot profile identity and version.
        profile: String,
    },
    /// Recorded on a named robot that is not the target.
    OtherRobot {
        /// Robot profile identity and version.
        profile: String,
    },
    /// Recorded in simulation, by a named simulator revision, on the named
    /// robot profile.
    Simulated {
        /// Simulator identity and revision.
        simulator: String,
        /// Robot profile the simulation used.
        profile: String,
        /// Whether that profile is the target's.
        is_target: bool,
    },
    /// Authored in this repository or generated by a named generator. The
    /// honest class for everything the workspace has today (C-07).
    Synthetic {
        /// What produced the data — a fixture module, a generator function.
        generator: String,
        /// Robot profile the generated data is in the schema of.
        profile: String,
        /// Whether that profile is the target's.
        is_target: bool,
    },
}

impl CorpusProvenance {
    /// The robot profile the data is in the schema of.
    #[must_use]
    pub fn profile(&self) -> &str {
        match self {
            Self::TargetRobot { profile }
            | Self::OtherRobot { profile }
            | Self::Simulated { profile, .. }
            | Self::Synthetic { profile, .. } => profile,
        }
    }

    /// The class this provenance yields on its own.
    #[must_use]
    pub const fn class(&self) -> CorpusClass {
        let (fidelity, is_target) = match self {
            Self::TargetRobot { .. } => (CorpusFidelity::Hardware, true),
            Self::OtherRobot { .. } => (CorpusFidelity::Hardware, false),
            Self::Simulated { is_target, .. } => (CorpusFidelity::Simulated, *is_target),
            Self::Synthetic { is_target, .. } => (CorpusFidelity::Synthetic, *is_target),
        };
        CorpusClass {
            fidelity,
            relation: if is_target {
                EmbodimentRelation::TargetEmbodiment
            } else {
                EmbodimentRelation::CrossEmbodiment
            },
        }
    }

    /// Checks that every string this variant carries is non-blank.
    fn check_named(&self, corpus: &Name) -> Result<(), RetrievalDeclarationError> {
        let blank = |field: &'static str| RetrievalDeclarationError::CorpusProvenanceNotNamed {
            corpus: corpus.clone(),
            field,
        };
        match self {
            Self::TargetRobot { profile } | Self::OtherRobot { profile } => {
                if profile.trim().is_empty() {
                    return Err(blank("corpus.provenance.profile"));
                }
            }
            Self::Simulated {
                simulator, profile, ..
            } => {
                if simulator.trim().is_empty() {
                    return Err(blank("corpus.provenance.simulator"));
                }
                if profile.trim().is_empty() {
                    return Err(blank("corpus.provenance.profile"));
                }
            }
            Self::Synthetic {
                generator, profile, ..
            } => {
                if generator.trim().is_empty() {
                    return Err(blank("corpus.provenance.generator"));
                }
                if profile.trim().is_empty() {
                    return Err(blank("corpus.provenance.profile"));
                }
            }
        }
        Ok(())
    }
}

/// One declared corpus: what it is, which revision, under what licence, from
/// what embodiment, indexed by what.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CorpusDeclaration {
    name: Name,
    revision: String,
    license: SourceLicense,
    provenance: CorpusProvenance,
    index: CorpusIndex,
}

impl CorpusDeclaration {
    /// A corpus declaration, or the named reason it is not one.
    ///
    /// Refuses, by name: an unnamed corpus, a corpus with no revision (Section
    /// 7.5 "dataset revisions"), a corpus whose licence names neither an
    /// identifier nor where its terms were read (Section 7.5 "track license
    /// eligibility"), and a provenance with a blank name.
    ///
    /// A licence that forbids training use is *accepted* here and refused at
    /// admission by [`AdmissionCheck::LicensePermitsTraining`]: the manifest's
    /// job is to state the terms, and C-07's position is that an unaudited
    /// corpus permits nothing, not that it cannot be written down.
    pub fn new(
        name: &str,
        revision: impl Into<String>,
        license: SourceLicense,
        provenance: CorpusProvenance,
        index: CorpusIndex,
    ) -> Result<Self, RetrievalDeclarationError> {
        let name = Name::new(name).map_err(|reason| RetrievalDeclarationError::CorpusNotNamed {
            text: name.to_owned(),
            reason: reason.to_string(),
        })?;
        let revision = revision.into();
        if revision.trim().is_empty() {
            return Err(RetrievalDeclarationError::CorpusRevisionNotDeclared {
                corpus: name.clone(),
            });
        }
        if license.identifier.trim().is_empty() {
            return Err(RetrievalDeclarationError::CorpusLicenseNotDeclared {
                corpus: name.clone(),
                field: "corpus.license.identifier",
            });
        }
        if license.source_reference.trim().is_empty() {
            return Err(RetrievalDeclarationError::CorpusLicenseNotDeclared {
                corpus: name.clone(),
                field: "corpus.license.source_reference",
            });
        }
        provenance.check_named(&name)?;
        Ok(Self {
            name,
            revision,
            license,
            provenance,
            index,
        })
    }

    /// The corpus's name.
    #[must_use]
    pub const fn name(&self) -> &Name {
        &self.name
    }

    /// The exact dataset revision.
    #[must_use]
    pub fn revision(&self) -> &str {
        &self.revision
    }

    /// `name@revision`, which is what a transition's `corpus` label carries.
    #[must_use]
    pub fn label(&self) -> String {
        format!("{}@{}", self.name, self.revision)
    }

    /// The licence its terms were read from.
    #[must_use]
    pub const fn license(&self) -> &SourceLicense {
        &self.license
    }

    /// Whether the terms permit use as training data.
    #[must_use]
    pub const fn permits_training(&self) -> bool {
        self.license.permits_training()
    }

    /// Where the data came from.
    #[must_use]
    pub const fn provenance(&self) -> &CorpusProvenance {
        &self.provenance
    }

    /// The index built over it.
    #[must_use]
    pub const fn index(&self) -> &CorpusIndex {
        &self.index
    }
}

/// What the query is matched on — Section 9.7.1's five listed kinds, closed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum QueryKind {
    /// A target demonstration.
    TargetDemonstration,
    /// A sub-trajectory of the target data.
    SubTrajectory,
    /// A goal.
    Goal,
    /// A window of recent states.
    StateWindow,
    /// A task descriptor.
    TaskDescriptor,
}

impl QueryKind {
    /// The canonical identifier used in a record.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::TargetDemonstration => "target-demonstration",
            Self::SubTrajectory => "sub-trajectory",
            Self::Goal => "goal",
            Self::StateWindow => "state-window",
            Self::TaskDescriptor => "task-descriptor",
        }
    }
}

impl fmt::Display for QueryKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.id())
    }
}

/// One field of the canonical transition record of SPECS.md Section 7.6.
///
/// The set is closed and is exactly the vector-valued and scalar fields a
/// similarity function could read, so a query cannot name a field the schema
/// does not have at the type level; [`TransitionField::parse`] is the refusal
/// for a name that arrives as text.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TransitionField {
    /// The whole observation vector.
    Observation,
    /// The whole action vector.
    Action,
    /// The whole next-observation vector.
    NextObservation,
    /// The total of the reward terms.
    RewardTotal,
    /// The termination/truncation state.
    Termination,
    /// The timestep within the episode.
    Timestep,
}

impl TransitionField {
    /// Every field, in schema order.
    pub const ALL: [Self; 6] = [
        Self::Observation,
        Self::Action,
        Self::NextObservation,
        Self::RewardTotal,
        Self::Termination,
        Self::Timestep,
    ];

    /// The canonical identifier, as the transition record names it.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Observation => "observation",
            Self::Action => "action",
            Self::NextObservation => "next_observation",
            Self::RewardTotal => "reward.total",
            Self::Termination => "termination",
            Self::Timestep => "timestep",
        }
    }

    /// Parses a field name, refusing one the transition schema does not have.
    pub fn parse(text: &str) -> Result<Self, RetrievalDeclarationError> {
        Self::ALL.into_iter().find(|f| f.id() == text).ok_or(
            RetrievalDeclarationError::UnknownTransitionField {
                field: text.to_owned(),
            },
        )
    }
}

impl fmt::Display for TransitionField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.id())
    }
}

/// One thing a query may legally read.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum QueryField {
    /// A whole canonical field.
    Whole(TransitionField),
    /// One component of the observation vector, by index.
    ObservationComponent(usize),
    /// One component of the action vector, by index.
    ActionComponent(usize),
    /// A named task-data key — Section 7.6's "task data required to reproduce
    /// reward or goal relabeling".
    TaskData(String),
}

impl QueryField {
    /// A stable label for a record and for duplicate detection.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Whole(field) => field.id().to_owned(),
            Self::ObservationComponent(index) => format!("observation[{index}]"),
            Self::ActionComponent(index) => format!("action[{index}]"),
            Self::TaskData(key) => format!("task_data[{key}]"),
        }
    }
}

/// What the retriever matches, and the fields it may legally read.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct QueryDeclaration {
    kind: QueryKind,
    fields: Vec<QueryField>,
}

impl QueryDeclaration {
    /// A query declaration, or the named reason it is not one.
    ///
    /// Refuses a query that reads no field at all (a query over nothing
    /// matches everything equally), a repeated field, and a task-data key
    /// with no name. The *widths* are checked against a schema by
    /// [`QueryDeclaration::check_against`], because a declaration is written
    /// before the environment that fixes them is known.
    pub fn new(
        kind: QueryKind,
        fields: Vec<QueryField>,
    ) -> Result<Self, RetrievalDeclarationError> {
        if fields.is_empty() {
            return Err(RetrievalDeclarationError::QueryReadsNoField);
        }
        for (index, field) in fields.iter().enumerate() {
            if let QueryField::TaskData(key) = field {
                if key.trim().is_empty() {
                    return Err(RetrievalDeclarationError::TaskDataKeyNotNamed);
                }
            }
            if fields[..index].contains(field) {
                return Err(RetrievalDeclarationError::DuplicateQueryField {
                    field: field.label(),
                });
            }
        }
        Ok(Self { kind, fields })
    }

    /// What is matched.
    #[must_use]
    pub const fn kind(&self) -> QueryKind {
        self.kind
    }

    /// The fields it may read, in declaration order.
    #[must_use]
    pub fn fields(&self) -> &[QueryField] {
        &self.fields
    }

    /// Checks every component index against the widths a schema declares.
    ///
    /// This is the refusal Section 9.7.1's query row needs with teeth: a query
    /// that names observation component 12 of a 7-wide observation is refused
    /// by name rather than panicking at the first retrieval or silently
    /// reading a neighbouring field.
    pub fn check_against(
        &self,
        schema: &TransitionSchema,
    ) -> Result<(), RetrievalDeclarationError> {
        for field in &self.fields {
            match field {
                QueryField::ObservationComponent(index) if *index >= schema.observation_width => {
                    return Err(RetrievalDeclarationError::QueryComponentOutOfRange {
                        field: "observation",
                        index: *index,
                        width: schema.observation_width,
                    });
                }
                QueryField::ActionComponent(index) if *index >= schema.action_width => {
                    return Err(RetrievalDeclarationError::QueryComponentOutOfRange {
                        field: "action",
                        index: *index,
                        width: schema.action_width,
                    });
                }
                _ => {}
            }
        }
        Ok(())
    }
}

/// The granularity a retrieval returns.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RetrievalUnit {
    /// A whole episode.
    FullEpisode,
    /// A fixed-length window of transitions.
    FixedWindow {
        /// Window length in transitions.
        length: usize,
    },
    /// A sub-trajectory found by alignment, up to a declared length.
    AlignedSubTrajectory {
        /// Longest sub-trajectory the aligner may return.
        max_length: usize,
    },
    /// A single transition.
    SingleTransition,
}

impl RetrievalUnit {
    /// The canonical identifier used in a record.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::FullEpisode => "full-episode",
            Self::FixedWindow { .. } => "fixed-window",
            Self::AlignedSubTrajectory { .. } => "aligned-sub-trajectory",
            Self::SingleTransition => "single-transition",
        }
    }
}

impl fmt::Display for RetrievalUnit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.id())
    }
}

/// The retrieval unit *and the canonical view it is recorded as*.
///
/// Section 9.7.1: the unit is "recorded as a view over the canonical schema of
/// Section 7.6, never as a new format". [`RetrievalUnitDeclaration::new`]
/// therefore refuses a view that names any record other than the transition
/// record, which is the only way this type can be built.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct RetrievalUnitDeclaration {
    unit: RetrievalUnit,
    view: SchemaRef,
}

impl RetrievalUnitDeclaration {
    /// The canonical record a retrieval unit must be a view over.
    pub const CANONICAL_RECORD: &'static str = "transition";

    /// A unit declaration, or the named reason it is not one.
    pub fn new(unit: RetrievalUnit, view: SchemaRef) -> Result<Self, RetrievalDeclarationError> {
        if view.record().as_str() != Self::CANONICAL_RECORD {
            return Err(RetrievalDeclarationError::RetrievalUnitIsANewFormat {
                record: view.record().clone(),
            });
        }
        if !TRANSITION_SCHEMA_VERSION.can_read(view.version()) {
            return Err(RetrievalDeclarationError::RetrievalUnitSchemaUnreadable {
                reader: TRANSITION_SCHEMA_VERSION,
                declared: view.version(),
            });
        }
        match unit {
            RetrievalUnit::FixedWindow { length: 0 }
            | RetrievalUnit::AlignedSubTrajectory { max_length: 0 } => {
                return Err(RetrievalDeclarationError::ZeroLengthRetrievalUnit { unit: unit.id() });
            }
            _ => {}
        }
        Ok(Self { unit, view })
    }

    /// The granularity returned.
    #[must_use]
    pub const fn unit(&self) -> RetrievalUnit {
        self.unit
    }

    /// The canonical schema the unit is a view over.
    #[must_use]
    pub const fn view(&self) -> &SchemaRef {
        &self.view
    }

    /// How many transitions one retrieved fragment may hold, where the unit
    /// bounds it.
    #[must_use]
    pub const fn max_transitions(&self) -> Option<usize> {
        match self.unit {
            RetrievalUnit::FullEpisode => None,
            RetrievalUnit::FixedWindow { length } => Some(length),
            RetrievalUnit::AlignedSubTrajectory { max_length } => Some(max_length),
            RetrievalUnit::SingleTransition => Some(1),
        }
    }
}

/// The metric a similarity function uses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SimilarityMetric {
    /// Squared Euclidean distance — what `robot_skills::index::ExactIndex`
    /// reports, and therefore the metric that needs no square root.
    SquaredEuclidean,
    /// Euclidean distance.
    Euclidean,
    /// Cosine distance over normalized features.
    Cosine,
}

impl SimilarityMetric {
    /// The canonical identifier used in a record.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::SquaredEuclidean => "squared-euclidean",
            Self::Euclidean => "euclidean",
            Self::Cosine => "cosine",
        }
    }
}

impl fmt::Display for SimilarityMetric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.id())
    }
}

/// Whether alignment is exact, approximate or time-warped.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Alignment {
    /// Exact search over the corpus, which Section 9.7.2 item 7 makes the
    /// default implementation.
    Exact,
    /// An approximate index. Section 9.7.2 item 7 adopts one "only after the
    /// crossover measurement", and "recall loss MUST be reported as a property
    /// of the training set it selected"; both are required here and neither
    /// exists in this workspace, so this variant is currently unbuildable in
    /// practice.
    Approximate {
        /// The crossover measurement that justified it.
        crossover_measurement: String,
        /// The measured recall loss, reported as a property of the selected
        /// training set.
        recall_loss: String,
    },
    /// Time-warped alignment over a bounded window.
    TimeWarped {
        /// Warp window in transitions.
        window: usize,
    },
}

impl Alignment {
    /// The canonical identifier used in a record.
    #[must_use]
    pub const fn id(&self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Approximate { .. } => "approximate",
            Self::TimeWarped { .. } => "time-warped",
        }
    }

    /// An approximate alignment, refused unless it names its crossover
    /// measurement and its recall loss.
    pub fn approximate(
        crossover_measurement: impl Into<String>,
        recall_loss: impl Into<String>,
    ) -> Result<Self, RetrievalDeclarationError> {
        let crossover_measurement = crossover_measurement.into();
        let recall_loss = recall_loss.into();
        if crossover_measurement.trim().is_empty() {
            return Err(
                RetrievalDeclarationError::ApproximateSearchWithoutCrossoverMeasurement {
                    field: "similarity.alignment.crossover_measurement",
                },
            );
        }
        if recall_loss.trim().is_empty() {
            return Err(
                RetrievalDeclarationError::ApproximateSearchWithoutCrossoverMeasurement {
                    field: "similarity.alignment.recall_loss",
                },
            );
        }
        Ok(Self::Approximate {
            crossover_measurement,
            recall_loss,
        })
    }

    /// A time-warped alignment over a non-zero window.
    pub fn time_warped(window: usize) -> Result<Self, RetrievalDeclarationError> {
        if window == 0 {
            return Err(RetrievalDeclarationError::ZeroWarpWindow);
        }
        Ok(Self::TimeWarped { window })
    }
}

/// The similarity function, its feature source, its version and its alignment.
///
/// Section 10.1's distinction applies here too, and is stated on the type
/// rather than left to a reader: semantic similarity is not physical
/// compatibility, and nothing in this declaration makes a retrieved fragment
/// *compatible* — that is the admission filter's job.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SimilarityDeclaration {
    function: Name,
    version: SchemaVersion,
    metric: SimilarityMetric,
    features: FeatureSource,
    alignment: Alignment,
}

impl SimilarityDeclaration {
    /// A similarity declaration, or the named reason it is not one.
    ///
    /// `version` is text and is refused when blank or malformed: Section
    /// 9.7.1 requires the feature source's version, and a similarity function
    /// whose version nobody wrote down cannot have a result attributed to it
    /// after it changes.
    pub fn new(
        function: &str,
        version: &str,
        metric: SimilarityMetric,
        features: FeatureSource,
        alignment: Alignment,
    ) -> Result<Self, RetrievalDeclarationError> {
        let function = Name::new(function).map_err(|reason| {
            RetrievalDeclarationError::SimilarityFunctionNotNamed {
                text: function.to_owned(),
                reason: reason.to_string(),
            }
        })?;
        let version = SchemaVersion::parse(version.trim()).map_err(|_| {
            RetrievalDeclarationError::SimilarityVersionNotDeclared {
                function: function.clone(),
                text: version.to_owned(),
            }
        })?;
        Ok(Self {
            function,
            version,
            metric,
            features,
            alignment,
        })
    }

    /// The function's name.
    #[must_use]
    pub const fn function(&self) -> &Name {
        &self.function
    }

    /// Its version.
    #[must_use]
    pub const fn version(&self) -> SchemaVersion {
        self.version
    }

    /// The metric.
    #[must_use]
    pub const fn metric(&self) -> SimilarityMetric {
        self.metric
    }

    /// Where the features come from.
    #[must_use]
    pub const fn features(&self) -> &FeatureSource {
        &self.features
    }

    /// Exact, approximate or time-warped.
    #[must_use]
    pub const fn alignment(&self) -> &Alignment {
        &self.alignment
    }

    /// `function@version`, which is what a retrieval record names.
    #[must_use]
    pub fn label(&self) -> String {
        format!("{}@{}", self.function, self.version)
    }
}

/// One check a retrieved fragment passes before it may enter a batch.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum AdmissionCheck {
    /// The source corpus's licence permits training use (Section 7.5).
    LicensePermitsTraining,
    /// The fragment's embodiment is compatible with the named target profile.
    EmbodimentCompatible {
        /// The target robot profile.
        target_profile: String,
    },
    /// The fragment conforms to the learner's transition schema — widths,
    /// action representation and schema version (Section 7.6).
    SchemaConforms,
    /// The fragment's source episode is not in the held-out set (Section 9.7.2
    /// item 3: held-out data "MUST be excluded from the corpus by
    /// construction").
    HeldOutExcluded,
    /// A named feasibility check, with what it rejects.
    Feasibility {
        /// The check's stable name.
        name: String,
        /// What it rejects, in words a report can carry.
        rejects: String,
    },
}

impl AdmissionCheck {
    /// The three checks Section 9.7.1's admission row names as mandatory,
    /// plus the held-out exclusion Section 9.7.2 item 3 requires.
    pub const MANDATORY: [&'static str; 4] = [
        "license-permits-training",
        "embodiment-compatible",
        "schema-conforms",
        "held-out-excluded",
    ];

    /// The canonical identifier used in a record.
    #[must_use]
    pub const fn id(&self) -> &'static str {
        match self {
            Self::LicensePermitsTraining => "license-permits-training",
            Self::EmbodimentCompatible { .. } => "embodiment-compatible",
            Self::SchemaConforms => "schema-conforms",
            Self::HeldOutExcluded => "held-out-excluded",
            Self::Feasibility { .. } => "feasibility",
        }
    }

    /// The name a report refuses by: the feasibility checks are distinguished
    /// by their own names, the fixed checks by their identifier.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Feasibility { name, .. } => format!("feasibility:{name}"),
            other => other.id().to_owned(),
        }
    }

    /// A feasibility check. Refuses a blank name or a blank statement of what
    /// it rejects: "a feasibility filter" that cannot say what it excludes is
    /// the Section 9.7.1 admission row left unfilled.
    pub fn feasibility(
        name: impl Into<String>,
        rejects: impl Into<String>,
    ) -> Result<Self, RetrievalDeclarationError> {
        let name = name.into();
        let rejects = rejects.into();
        if name.trim().is_empty() {
            return Err(RetrievalDeclarationError::FeasibilityCheckNotNamed {
                field: "admission.feasibility.name",
            });
        }
        if rejects.trim().is_empty() {
            return Err(RetrievalDeclarationError::FeasibilityCheckNotNamed {
                field: "admission.feasibility.rejects",
            });
        }
        Ok(Self::Feasibility { name, rejects })
    }

    /// An embodiment-compatibility check against a named target profile.
    pub fn embodiment_compatible(
        target_profile: impl Into<String>,
    ) -> Result<Self, RetrievalDeclarationError> {
        let target_profile = target_profile.into();
        if target_profile.trim().is_empty() {
            return Err(RetrievalDeclarationError::TargetProfileNotNamed);
        }
        Ok(Self::EmbodimentCompatible { target_profile })
    }
}

/// The checks a retrieved fragment passes before it may enter a batch.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct AdmissionFilterDeclaration {
    checks: Vec<AdmissionCheck>,
}

impl AdmissionFilterDeclaration {
    /// An admission filter, or the named reason it is not one.
    ///
    /// Refuses a filter that admits everything — an empty check list — and a
    /// filter missing any of [`AdmissionCheck::MANDATORY`]. Section 9.7.1
    /// names the licence, embodiment-compatibility and feasibility checks as
    /// the admission row's content and Section 9.7.2 item 3 requires the
    /// held-out exclusion by construction, so a filter that omits one is not
    /// a weaker filter but an unimplemented row.
    pub fn new(checks: Vec<AdmissionCheck>) -> Result<Self, RetrievalDeclarationError> {
        if checks.is_empty() {
            return Err(RetrievalDeclarationError::AdmissionFilterAdmitsEverything);
        }
        for (index, check) in checks.iter().enumerate() {
            if checks[..index].iter().any(|e| e.label() == check.label()) {
                return Err(RetrievalDeclarationError::DuplicateAdmissionCheck {
                    check: check.label(),
                });
            }
        }
        for mandatory in AdmissionCheck::MANDATORY {
            if !checks.iter().any(|check| check.id() == mandatory) {
                return Err(RetrievalDeclarationError::MissingAdmissionCheck { check: mandatory });
            }
        }
        Ok(Self { checks })
    }

    /// The declared checks, in the order they are applied.
    #[must_use]
    pub fn checks(&self) -> &[AdmissionCheck] {
        &self.checks
    }

    /// The target profile the embodiment check names.
    ///
    /// Always present: [`AdmissionFilterDeclaration::new`] cannot build a
    /// filter without an embodiment check.
    #[must_use]
    pub fn target_profile(&self) -> &str {
        self.checks
            .iter()
            .find_map(|check| match check {
                AdmissionCheck::EmbodimentCompatible { target_profile } => Some(&**target_profile),
                _ => None,
            })
            .unwrap_or("")
    }
}

/// What the learner does when retrieval returns nothing.
///
/// Section 9.7.1's mixing row asks for this explicitly, and the two answers
/// mean different things: one continues with a smaller training set, the other
/// says the method is undefined without retrieved data. A silent empty batch
/// is neither.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EmptyRetrievalBehavior {
    /// Train the update on target data alone, and record that retrieval
    /// returned nothing.
    TargetOnlyUpdate,
    /// Refuse the update: this method is not defined without retrieved data.
    RefuseUpdate,
}

impl EmptyRetrievalBehavior {
    /// The canonical identifier used in a record.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::TargetOnlyUpdate => "target-only-update",
            Self::RefuseUpdate => "refuse-update",
        }
    }
}

impl fmt::Display for EmptyRetrievalBehavior {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.id())
    }
}

/// How retrieved and target data are weighted or scheduled in the update.
///
/// `Eq` is implemented by hand rather than derived, and soundly: the only way
/// to obtain a [`MixingDeclaration`] is through its constructor, which refuses
/// every non-finite share, so equality on the `f64` fields of a *constructed*
/// rule is reflexive. The alternative — dropping `Eq` — would propagate to
/// [`crate::capability::CapabilityManifest`] and remove a bound other crates
/// already rely on, for a value that cannot be `NaN`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum MixingRule {
    /// A fixed share of every batch is drawn from retrieved data.
    FixedFraction {
        /// The retrieved share, in `(0, MAX_RETRIEVED_FRACTION]`.
        retrieved_fraction: f64,
    },
    /// The retrieved share moves linearly from `start` to `end` over the first
    /// `updates` updates, and holds at `end` after that.
    Annealed {
        /// Share at update zero.
        start: f64,
        /// Share from `updates` onward.
        end: f64,
        /// Updates the anneal spans.
        updates: u32,
    },
}

impl MixingRule {
    /// The canonical identifier used in a record.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::FixedFraction { .. } => "fixed-fraction",
            Self::Annealed { .. } => "annealed",
        }
    }

    /// The retrieved share at `update`.
    ///
    /// Monotone in `update` for an anneal in either direction, and always
    /// within the bounds [`MixingDeclaration::new`] validated, so a caller
    /// never has to re-check the cap.
    #[must_use]
    pub fn retrieved_fraction_at(self, update: u32) -> f64 {
        match self {
            Self::FixedFraction { retrieved_fraction } => retrieved_fraction,
            Self::Annealed {
                start,
                end,
                updates,
            } => {
                if update >= updates {
                    end
                } else {
                    let t = f64::from(update) / f64::from(updates);
                    start + (end - start) * t
                }
            }
        }
    }
}

impl Eq for MixingRule {}

/// The mixing rule and the empty-retrieval behaviour.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct MixingDeclaration {
    rule: MixingRule,
    when_empty: EmptyRetrievalBehavior,
}

impl MixingDeclaration {
    /// A mixing declaration, or the named reason it is not one.
    ///
    /// Refuses, by name: a share that is not a finite number in `[0, 1]`, a
    /// share above [`MAX_RETRIEVED_FRACTION`] (retrieved data would dominate
    /// the update, and the result would be attributable to data volume rather
    /// than to selection — Section 9.7.2 item 4), a rule whose share is zero
    /// throughout (a retriever that is doing nothing, Section 9.7.2 item 5),
    /// and an anneal over zero updates.
    pub fn new(
        rule: MixingRule,
        when_empty: EmptyRetrievalBehavior,
    ) -> Result<Self, RetrievalDeclarationError> {
        let check = |field: &'static str, value: f64| -> Result<(), RetrievalDeclarationError> {
            if !value.is_finite() || value < 0.0 || value > 1.0 {
                return Err(RetrievalDeclarationError::RetrievedFractionOutOfRange {
                    field,
                    value,
                });
            }
            if value > MAX_RETRIEVED_FRACTION {
                return Err(RetrievalDeclarationError::RetrievedDataWouldDominate {
                    field,
                    value,
                    limit: MAX_RETRIEVED_FRACTION,
                });
            }
            Ok(())
        };
        match rule {
            MixingRule::FixedFraction { retrieved_fraction } => {
                check("mixing.retrieved_fraction", retrieved_fraction)?;
                if retrieved_fraction == 0.0 {
                    return Err(RetrievalDeclarationError::RetrievalWouldNeverBeUsed);
                }
            }
            MixingRule::Annealed {
                start,
                end,
                updates,
            } => {
                check("mixing.start", start)?;
                check("mixing.end", end)?;
                if updates == 0 {
                    return Err(RetrievalDeclarationError::ZeroAnnealUpdates);
                }
                if start == 0.0 && end == 0.0 {
                    return Err(RetrievalDeclarationError::RetrievalWouldNeverBeUsed);
                }
            }
        }
        Ok(Self { rule, when_empty })
    }

    /// The rule.
    #[must_use]
    pub const fn rule(&self) -> MixingRule {
        self.rule
    }

    /// What the learner does when retrieval returns nothing.
    #[must_use]
    pub const fn when_empty(&self) -> EmptyRetrievalBehavior {
        self.when_empty
    }
}

impl Eq for MixingDeclaration {}

/// Everything Section 9.7.1 requires a retrieval-augmented method to declare.
#[derive(Clone, PartialEq, Debug)]
pub struct RetrievalDeclaration {
    corpora: Vec<CorpusDeclaration>,
    query: QueryDeclaration,
    unit: RetrievalUnitDeclaration,
    similarity: SimilarityDeclaration,
    admission: AdmissionFilterDeclaration,
    mixing: MixingDeclaration,
    schedule: RetrievalSchedule,
}

impl RetrievalDeclaration {
    /// The whole Section 9.7.1 table, or the named reason it is incomplete.
    ///
    /// Each element has already refused its own blank and incoherent values in
    /// its own constructor; what is left for this one is the cross-element
    /// coherence no single element can see: at least one corpus, no corpus
    /// declared twice, one feature space across all of them, and every
    /// corpus's index built by the feature source the similarity function
    /// declares. An index built by a model the similarity function does not
    /// use is not a smaller problem than a missing version.
    pub fn new(
        corpora: Vec<CorpusDeclaration>,
        query: QueryDeclaration,
        unit: RetrievalUnitDeclaration,
        similarity: SimilarityDeclaration,
        admission: AdmissionFilterDeclaration,
        mixing: MixingDeclaration,
        schedule: RetrievalSchedule,
    ) -> Result<Self, RetrievalDeclarationError> {
        if corpora.is_empty() {
            return Err(RetrievalDeclarationError::NoCorpusDeclared);
        }
        let dimension = corpora[0].index().dimension();
        for (index, corpus) in corpora.iter().enumerate() {
            if corpora[..index]
                .iter()
                .any(|earlier| earlier.label() == corpus.label())
            {
                return Err(RetrievalDeclarationError::DuplicateCorpus {
                    corpus: corpus.label(),
                });
            }
            if corpus.index().features() != similarity.features() {
                return Err(
                    RetrievalDeclarationError::CorpusIndexDisagreesWithSimilarity {
                        corpus: corpus.label(),
                        index: corpus.index().features().label(),
                        similarity: similarity.features().label(),
                    },
                );
            }
            if corpus.index().dimension() != dimension {
                return Err(RetrievalDeclarationError::IndexDimensionMismatch {
                    corpus: corpus.label(),
                    expected: dimension,
                    found: corpus.index().dimension(),
                });
            }
        }
        Ok(Self {
            corpora,
            query,
            unit,
            similarity,
            admission,
            mixing,
            schedule,
        })
    }

    /// The declared corpora.
    #[must_use]
    pub fn corpora(&self) -> &[CorpusDeclaration] {
        &self.corpora
    }

    /// The query.
    #[must_use]
    pub const fn query(&self) -> &QueryDeclaration {
        &self.query
    }

    /// The retrieval unit and its canonical view.
    #[must_use]
    pub const fn unit(&self) -> &RetrievalUnitDeclaration {
        &self.unit
    }

    /// The similarity function.
    #[must_use]
    pub const fn similarity(&self) -> &SimilarityDeclaration {
        &self.similarity
    }

    /// The admission filter.
    #[must_use]
    pub const fn admission(&self) -> &AdmissionFilterDeclaration {
        &self.admission
    }

    /// The mixing rule.
    #[must_use]
    pub const fn mixing(&self) -> MixingDeclaration {
        self.mixing
    }

    /// When retrieval runs.
    #[must_use]
    pub const fn schedule(&self) -> RetrievalSchedule {
        self.schedule
    }

    /// The feature width every corpus is indexed at, and every query must be.
    #[must_use]
    pub fn index_dimension(&self) -> usize {
        self.corpora[0].index().dimension()
    }

    /// The corpus declared under `label` (`name@revision`).
    #[must_use]
    pub fn corpus(&self, label: &str) -> Option<&CorpusDeclaration> {
        self.corpora.iter().find(|c| c.label() == label)
    }

    /// The class of the whole declared set: the weakest fidelity and the
    /// weakest embodiment relation any corpus in it has.
    ///
    /// The rule `robot_adapt::mismatch::MismatchEvidence::class` uses, for the
    /// same reason: a set is only as strong as its weakest member, and one
    /// synthetic corpus among recorded ones makes the set's claim the
    /// synthetic one.
    #[must_use]
    pub fn class(&self) -> CorpusClass {
        let mut class = self.corpora[0].provenance().class();
        for corpus in &self.corpora[1..] {
            let other = corpus.provenance().class();
            class.fidelity = class.fidelity.min(other.fidelity);
            class.relation = class.relation.min(other.relation);
        }
        class
    }

    /// Whether every declared corpus's licence permits training use.
    ///
    /// False is the honest answer for every corpus this workspace has (open
    /// question C-07), and the admission filter is what acts on it.
    #[must_use]
    pub fn every_license_permits_training(&self) -> bool {
        self.corpora.iter().all(CorpusDeclaration::permits_training)
    }

    /// Checks the declaration against the schema the learner actually trains
    /// at: the query's component indices, and the view's readability.
    pub fn check_against(
        &self,
        schema: &TransitionSchema,
    ) -> Result<(), RetrievalDeclarationError> {
        self.query.check_against(schema)?;
        if !schema.schema_version.can_read(self.unit.view().version()) {
            return Err(RetrievalDeclarationError::RetrievalUnitSchemaUnreadable {
                reader: schema.schema_version,
                declared: self.unit.view().version(),
            });
        }
        Ok(())
    }
}

/// Why a retrieval declaration, or a part of one, was refused.
///
/// Every variant names the element that was wrong and, where there is one, the
/// entity it was wrong about. There is no variant for "invalid declaration".
///
/// Deliberately **not** `Eq`: [`RetrievalDeclarationError::RetrievedFractionOutOfRange`]
/// carries the offending value, and that value may be `NaN` — the one case
/// where reflexive equality would be a lie.
#[derive(Clone, PartialEq, Debug)]
pub enum RetrievalDeclarationError {
    /// A corpus named nothing, or named something a name may not be.
    CorpusNotNamed {
        /// The text supplied.
        text: String,
        /// What was wrong with it.
        reason: String,
    },
    /// A corpus declared no revision. Section 7.5 tracks dataset revisions;
    /// "the dataset" is not a revision.
    CorpusRevisionNotDeclared {
        /// The corpus.
        corpus: Name,
    },
    /// A corpus declared no licence. An absent licence is not a permissive
    /// one: C-07's position is that no corpus is assumed usable.
    CorpusLicenseNotDeclared {
        /// The corpus.
        corpus: Name,
        /// The licence field left blank.
        field: &'static str,
    },
    /// A corpus's embodiment provenance left a name blank.
    CorpusProvenanceNotNamed {
        /// The corpus.
        corpus: Name,
        /// The field left blank.
        field: &'static str,
    },
    /// The declaration names no corpus at all.
    NoCorpusDeclared,
    /// Two corpora were declared at the same name and revision.
    DuplicateCorpus {
        /// The repeated `name@revision`.
        corpus: String,
    },
    /// An index claimed an embedding it could not name (Section 9.7.6).
    EmbeddingModelNotNamed {
        /// The field left blank.
        field: &'static str,
    },
    /// A structured feature source left its function or revision blank.
    FeatureFunctionNotNamed {
        /// The field left blank.
        field: &'static str,
    },
    /// An index declared a feature width of zero.
    ZeroIndexDimension,
    /// Two corpora are indexed at different feature widths, so one index
    /// space does not cover them.
    IndexDimensionMismatch {
        /// The corpus that disagreed.
        corpus: String,
        /// The width the first corpus declared.
        expected: usize,
        /// The width this one declared.
        found: usize,
    },
    /// A corpus's index was built by a different feature source than the
    /// similarity function declares.
    CorpusIndexDisagreesWithSimilarity {
        /// The corpus.
        corpus: String,
        /// What built its index.
        index: String,
        /// What the similarity function declares.
        similarity: String,
    },
    /// The query reads no field, so it cannot distinguish any two fragments.
    QueryReadsNoField,
    /// The query names the same field twice.
    DuplicateQueryField {
        /// The repeated field.
        field: String,
    },
    /// The query names a field the transition schema of Section 7.6 does not
    /// have.
    UnknownTransitionField {
        /// The name supplied.
        field: String,
    },
    /// The query names a component outside the width the schema declares.
    QueryComponentOutOfRange {
        /// The vector field — `observation` or `action`.
        field: &'static str,
        /// The index asked for.
        index: usize,
        /// The declared width.
        width: usize,
    },
    /// A task-data query field named no key.
    TaskDataKeyNotNamed,
    /// The retrieval unit was recorded as a view over something other than
    /// the canonical transition record — a new format, which Section 9.7.1
    /// forbids.
    RetrievalUnitIsANewFormat {
        /// The record the view named.
        record: Name,
    },
    /// The retrieval unit's view names a transition schema version this build
    /// cannot read.
    RetrievalUnitSchemaUnreadable {
        /// What the reader supports.
        reader: SchemaVersion,
        /// What the view declares.
        declared: SchemaVersion,
    },
    /// A windowed or aligned retrieval unit declared a length of zero.
    ZeroLengthRetrievalUnit {
        /// The unit kind.
        unit: &'static str,
    },
    /// The similarity function named nothing, or named something a name may
    /// not be.
    SimilarityFunctionNotNamed {
        /// The text supplied.
        text: String,
        /// What was wrong with it.
        reason: String,
    },
    /// The similarity function declared no version, or a malformed one.
    SimilarityVersionNotDeclared {
        /// The function.
        function: Name,
        /// The text supplied.
        text: String,
    },
    /// An approximate alignment was declared without the crossover
    /// measurement or the recall loss Section 9.7.2 item 7 requires.
    ApproximateSearchWithoutCrossoverMeasurement {
        /// The field left blank.
        field: &'static str,
    },
    /// A time-warped alignment declared a warp window of zero.
    ZeroWarpWindow,
    /// The admission filter has no checks, so it admits everything.
    AdmissionFilterAdmitsEverything,
    /// The admission filter omits a mandatory check.
    MissingAdmissionCheck {
        /// The missing check.
        check: &'static str,
    },
    /// The admission filter declares the same check twice.
    DuplicateAdmissionCheck {
        /// The repeated check.
        check: String,
    },
    /// A feasibility check named nothing, or did not say what it rejects.
    FeasibilityCheckNotNamed {
        /// The field left blank.
        field: &'static str,
    },
    /// The embodiment-compatibility check named no target profile.
    TargetProfileNotNamed,
    /// A mixing share was not a finite number in `[0, 1]`.
    RetrievedFractionOutOfRange {
        /// The field it belongs to.
        field: &'static str,
        /// The value supplied.
        value: f64,
    },
    /// A mixing share above [`MAX_RETRIEVED_FRACTION`] would let retrieved
    /// data dominate the update.
    RetrievedDataWouldDominate {
        /// The field it belongs to.
        field: &'static str,
        /// The share supplied.
        value: f64,
        /// The limit.
        limit: f64,
    },
    /// The mixing rule's share is zero throughout, so retrieval would never
    /// affect an update.
    RetrievalWouldNeverBeUsed,
    /// An annealed mixing rule declared a span of zero updates.
    ZeroAnnealUpdates,
}

impl fmt::Display for RetrievalDeclarationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CorpusNotNamed { text, reason } => {
                write!(f, "corpus name {text:?} names nothing: {reason}")
            }
            Self::CorpusRevisionNotDeclared { corpus } => write!(
                f,
                "corpus {corpus} declares no dataset revision, which SPECS.md Section 7.5 requires"
            ),
            Self::CorpusLicenseNotDeclared { corpus, field } => write!(
                f,
                "corpus {corpus} declares no licence: field {field:?} is blank, and an absent \
                 licence is not a permissive one (open question C-07)"
            ),
            Self::CorpusProvenanceNotNamed { corpus, field } => write!(
                f,
                "corpus {corpus} leaves its embodiment provenance field {field:?} blank"
            ),
            Self::NoCorpusDeclared => f.write_str(
                "a retrieval declaration names no corpus; there is nothing to retrieve from",
            ),
            Self::DuplicateCorpus { corpus } => {
                write!(f, "corpus {corpus} is declared twice")
            }
            Self::EmbeddingModelNotNamed { field } => write!(
                f,
                "an index claims an embedding model it cannot name: field {field:?} is blank, \
                 and SPECS.md Section 9.7.6 records the model identity and version"
            ),
            Self::FeatureFunctionNotNamed { field } => {
                write!(f, "the feature source leaves field {field:?} blank")
            }
            Self::ZeroIndexDimension => f.write_str(
                "an index declares a feature width of zero, which ranks every fragment equally",
            ),
            Self::IndexDimensionMismatch {
                corpus,
                expected,
                found,
            } => write!(
                f,
                "corpus {corpus} is indexed at width {found} and the first corpus at {expected}; \
                 one feature space cannot cover both"
            ),
            Self::CorpusIndexDisagreesWithSimilarity {
                corpus,
                index,
                similarity,
            } => write!(
                f,
                "corpus {corpus} was indexed by {index} and the similarity function declares \
                 {similarity}"
            ),
            Self::QueryReadsNoField => f.write_str(
                "the query reads no field of the transition record, so it cannot distinguish \
                 any two fragments",
            ),
            Self::DuplicateQueryField { field } => {
                write!(f, "the query reads field {field} twice")
            }
            Self::UnknownTransitionField { field } => write!(
                f,
                "the query names field {field:?}, which the SPECS.md Section 7.6 transition \
                 schema does not have (it has: {})",
                TransitionField::ALL
                    .iter()
                    .map(|known| known.id())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Self::QueryComponentOutOfRange {
                field,
                index,
                width,
            } => write!(
                f,
                "the query reads {field} component {index} of a {width}-wide {field}"
            ),
            Self::TaskDataKeyNotNamed => f.write_str("a task-data query field names no key"),
            Self::RetrievalUnitIsANewFormat { record } => write!(
                f,
                "the retrieval unit is recorded as a view over record {record}, not over the \
                 canonical transition record; SPECS.md Section 9.7.1 admits no new format"
            ),
            Self::RetrievalUnitSchemaUnreadable { reader, declared } => write!(
                f,
                "the retrieval unit's view declares transition schema {declared} and the reader \
                 supports {reader}"
            ),
            Self::ZeroLengthRetrievalUnit { unit } => {
                write!(f, "retrieval unit {unit} declares a length of zero")
            }
            Self::SimilarityFunctionNotNamed { text, reason } => {
                write!(f, "similarity function {text:?} names nothing: {reason}")
            }
            Self::SimilarityVersionNotDeclared { function, text } => write!(
                f,
                "similarity function {function} declares version {text:?}, which is not \
                 MAJOR.MINOR; SPECS.md Section 9.7.1 requires its version"
            ),
            Self::ApproximateSearchWithoutCrossoverMeasurement { field } => write!(
                f,
                "approximate alignment leaves field {field:?} blank; SPECS.md Section 9.7.2 \
                 item 7 adopts approximate indexing only after the crossover measurement and \
                 requires the recall loss to be reported"
            ),
            Self::ZeroWarpWindow => {
                f.write_str("time-warped alignment declares a warp window of zero")
            }
            Self::AdmissionFilterAdmitsEverything => f.write_str(
                "the admission filter declares no check, so it admits every fragment; \
                 SPECS.md Section 11.3 row 8's lesson is that the filter, not the metric, is \
                 what makes retrieval safe",
            ),
            Self::MissingAdmissionCheck { check } => write!(
                f,
                "the admission filter omits the mandatory check {check:?}"
            ),
            Self::DuplicateAdmissionCheck { check } => {
                write!(f, "the admission filter declares check {check} twice")
            }
            Self::FeasibilityCheckNotNamed { field } => {
                write!(f, "a feasibility check leaves field {field:?} blank")
            }
            Self::TargetProfileNotNamed => {
                f.write_str("the embodiment-compatibility check names no target robot profile")
            }
            Self::RetrievedFractionOutOfRange { field, value } => write!(
                f,
                "field {field:?} holds a retrieved share of {value}, which is not a finite \
                 number in [0, 1]"
            ),
            Self::RetrievedDataWouldDominate {
                field,
                value,
                limit,
            } => write!(
                f,
                "field {field:?} would draw {value} of every batch from retrieved data, above \
                 the limit of {limit}; retrieved data would dominate the update and the result \
                 would be attributable to data volume rather than to selection (SPECS.md \
                 Section 9.7.2 item 4)"
            ),
            Self::RetrievalWouldNeverBeUsed => f.write_str(
                "the mixing rule draws nothing from retrieved data at any update, so the \
                 retriever would do nothing",
            ),
            Self::ZeroAnnealUpdates => f.write_str("an annealed mixing rule spans zero updates"),
        }
    }
}

impl core::error::Error for RetrievalDeclarationError {}

impl Eq for RetrievalDeclaration {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transition::ActionRepresentation;

    fn license(training: bool) -> SourceLicense {
        SourceLicense {
            identifier: "repository-authored-fixture".to_owned(),
            training_permitted: training,
            redistribution_permitted: false,
            commercial_permitted: false,
            retention: None,
            source_reference: "crates/robot-types/src/retrieval.rs tests, 2026-11-29".to_owned(),
        }
    }

    fn features() -> FeatureSource {
        FeatureSource::structured("mean-observation", "worktree").unwrap()
    }

    fn corpus(name: &str, training: bool) -> CorpusDeclaration {
        CorpusDeclaration::new(
            name,
            "rev-1",
            license(training),
            CorpusProvenance::Synthetic {
                generator: "tests::corpus".to_owned(),
                profile: "fixture-humanoid/1.0".to_owned(),
                is_target: true,
            },
            CorpusIndex::new(features(), 3).unwrap(),
        )
        .unwrap()
    }

    fn query() -> QueryDeclaration {
        QueryDeclaration::new(
            QueryKind::StateWindow,
            vec![
                QueryField::Whole(TransitionField::Observation),
                QueryField::ActionComponent(1),
            ],
        )
        .unwrap()
    }

    fn unit() -> RetrievalUnitDeclaration {
        RetrievalUnitDeclaration::new(
            RetrievalUnit::FixedWindow { length: 4 },
            SchemaRef::new("retrieval.unit", "transition", TRANSITION_SCHEMA_VERSION).unwrap(),
        )
        .unwrap()
    }

    fn similarity() -> SimilarityDeclaration {
        SimilarityDeclaration::new(
            "mean-observation-euclidean",
            "1.0",
            SimilarityMetric::SquaredEuclidean,
            features(),
            Alignment::Exact,
        )
        .unwrap()
    }

    fn admission() -> AdmissionFilterDeclaration {
        AdmissionFilterDeclaration::new(vec![
            AdmissionCheck::LicensePermitsTraining,
            AdmissionCheck::embodiment_compatible("fixture-humanoid/1.0").unwrap(),
            AdmissionCheck::SchemaConforms,
            AdmissionCheck::HeldOutExcluded,
        ])
        .unwrap()
    }

    fn mixing() -> MixingDeclaration {
        MixingDeclaration::new(
            MixingRule::FixedFraction {
                retrieved_fraction: 0.25,
            },
            EmptyRetrievalBehavior::TargetOnlyUpdate,
        )
        .unwrap()
    }

    fn declaration() -> RetrievalDeclaration {
        RetrievalDeclaration::new(
            vec![corpus("fixture-corpus", true)],
            query(),
            unit(),
            similarity(),
            admission(),
            mixing(),
            RetrievalSchedule::Offline,
        )
        .unwrap()
    }

    fn schema() -> TransitionSchema {
        TransitionSchema {
            schema_version: TRANSITION_SCHEMA_VERSION,
            observation_width: 4,
            action_width: 2,
            action_representation: ActionRepresentation::ActuatorSpace,
            robot_profile: "fixture-humanoid/1.0".to_owned(),
        }
    }

    #[test]
    fn a_complete_declaration_carries_every_element_section_9_7_1_lists() {
        let d = declaration();
        assert_eq!(d.corpora().len(), 1);
        assert_eq!(d.query().kind(), QueryKind::StateWindow);
        assert_eq!(d.unit().unit(), RetrievalUnit::FixedWindow { length: 4 });
        assert_eq!(d.similarity().label(), "mean-observation-euclidean@1.0");
        assert_eq!(d.admission().checks().len(), 4);
        assert_eq!(d.schedule(), RetrievalSchedule::Offline);
        assert_eq!(d.index_dimension(), 3);
        assert_eq!(d.check_against(&schema()), Ok(()));
        assert!(d.corpus("fixture-corpus@rev-1").is_some());
        assert!(d.corpus("fixture-corpus").is_none());
    }

    #[test]
    fn an_unnamed_corpus_is_refused_by_name() {
        let error = CorpusDeclaration::new(
            "",
            "rev-1",
            license(true),
            CorpusProvenance::TargetRobot {
                profile: "g1".to_owned(),
            },
            CorpusIndex::new(features(), 2).unwrap(),
        )
        .unwrap_err();
        assert!(matches!(
            error,
            RetrievalDeclarationError::CorpusNotNamed { .. }
        ));
    }

    #[test]
    fn a_corpus_with_no_licence_and_one_with_no_revision_are_both_refused() {
        let mut blank = license(true);
        blank.identifier = String::new();
        assert!(matches!(
            CorpusDeclaration::new(
                "c",
                "rev-1",
                blank,
                CorpusProvenance::TargetRobot {
                    profile: "g1".to_owned()
                },
                CorpusIndex::new(features(), 2).unwrap(),
            ),
            Err(RetrievalDeclarationError::CorpusLicenseNotDeclared { .. })
        ));

        let mut unsourced = license(true);
        unsourced.source_reference = "  ".to_owned();
        assert!(matches!(
            CorpusDeclaration::new(
                "c",
                "rev-1",
                unsourced,
                CorpusProvenance::TargetRobot {
                    profile: "g1".to_owned()
                },
                CorpusIndex::new(features(), 2).unwrap(),
            ),
            Err(RetrievalDeclarationError::CorpusLicenseNotDeclared { .. })
        ));

        assert!(matches!(
            CorpusDeclaration::new(
                "c",
                "   ",
                license(true),
                CorpusProvenance::TargetRobot {
                    profile: "g1".to_owned()
                },
                CorpusIndex::new(features(), 2).unwrap(),
            ),
            Err(RetrievalDeclarationError::CorpusRevisionNotDeclared { .. })
        ));
    }

    #[test]
    fn an_unaudited_licence_is_declarable_and_permits_nothing() {
        // C-07's position: no corpus is assumed usable. The declaration
        // records the terms; the admission filter is what refuses.
        let unaudited = SourceLicense::unaudited("c-07-unaudited");
        let declared = CorpusDeclaration::new(
            "unaudited-corpus",
            "rev-1",
            unaudited,
            CorpusProvenance::Synthetic {
                generator: "tests".to_owned(),
                profile: "fixture-humanoid/1.0".to_owned(),
                is_target: true,
            },
            CorpusIndex::new(features(), 3).unwrap(),
        )
        .unwrap();
        assert!(!declared.permits_training());

        let d = RetrievalDeclaration::new(
            vec![declared, corpus("licensed", true)],
            query(),
            unit(),
            similarity(),
            admission(),
            mixing(),
            RetrievalSchedule::Offline,
        )
        .unwrap();
        assert!(
            !d.every_license_permits_training(),
            "one unaudited corpus in the set is enough to refuse the set"
        );
    }

    #[test]
    fn a_corpus_set_takes_its_weakest_members_class() {
        let hardware_target = CorpusDeclaration::new(
            "hardware",
            "rev-1",
            license(true),
            CorpusProvenance::TargetRobot {
                profile: "fixture-humanoid/1.0".to_owned(),
            },
            CorpusIndex::new(features(), 3).unwrap(),
        )
        .unwrap();
        let simulated_other = CorpusDeclaration::new(
            "simulated",
            "rev-1",
            license(true),
            CorpusProvenance::Simulated {
                simulator: "robot-sim@worktree".to_owned(),
                profile: "other-robot/1.0".to_owned(),
                is_target: false,
            },
            CorpusIndex::new(features(), 3).unwrap(),
        )
        .unwrap();

        assert_eq!(
            hardware_target.provenance().class(),
            CorpusClass {
                fidelity: CorpusFidelity::Hardware,
                relation: EmbodimentRelation::TargetEmbodiment,
            }
        );

        let mixed = RetrievalDeclaration::new(
            vec![hardware_target, simulated_other],
            query(),
            unit(),
            similarity(),
            admission(),
            mixing(),
            RetrievalSchedule::Offline,
        )
        .unwrap();
        assert_eq!(
            mixed.class(),
            CorpusClass {
                fidelity: CorpusFidelity::Simulated,
                relation: EmbodimentRelation::CrossEmbodiment,
            }
        );
        assert!(mixed.class().cannot_support().contains("cross-embodiment"));
        assert_eq!(mixed.class().label(), "simulated/cross-embodiment");
    }

    #[test]
    fn an_index_that_claims_an_embedding_it_cannot_name_is_refused() {
        assert!(matches!(
            FeatureSource::embedding_model("", "1.0"),
            Err(RetrievalDeclarationError::EmbeddingModelNotNamed { .. })
        ));
        assert!(matches!(
            FeatureSource::embedding_model("some-encoder", "   "),
            Err(RetrievalDeclarationError::EmbeddingModelNotNamed { .. })
        ));
        let named = FeatureSource::embedding_model("some-encoder", "3.1").unwrap();
        assert!(named.is_embedding());
        assert_eq!(named.label(), "embedding:some-encoder@3.1");
    }

    #[test]
    fn a_corpus_indexed_by_a_different_feature_source_than_the_similarity_is_refused() {
        let embedded = CorpusDeclaration::new(
            "embedded",
            "rev-1",
            license(true),
            CorpusProvenance::Synthetic {
                generator: "tests".to_owned(),
                profile: "fixture-humanoid/1.0".to_owned(),
                is_target: true,
            },
            CorpusIndex::new(
                FeatureSource::embedding_model("some-encoder", "3.1").unwrap(),
                3,
            )
            .unwrap(),
        )
        .unwrap();
        let error = RetrievalDeclaration::new(
            vec![embedded],
            query(),
            unit(),
            similarity(),
            admission(),
            mixing(),
            RetrievalSchedule::Offline,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            RetrievalDeclarationError::CorpusIndexDisagreesWithSimilarity { .. }
        ));
        assert!(error.to_string().contains("embedding:some-encoder@3.1"));
    }

    #[test]
    fn two_corpora_indexed_at_different_widths_are_refused() {
        let wide = CorpusDeclaration::new(
            "wide",
            "rev-1",
            license(true),
            CorpusProvenance::Synthetic {
                generator: "tests".to_owned(),
                profile: "fixture-humanoid/1.0".to_owned(),
                is_target: true,
            },
            CorpusIndex::new(features(), 5).unwrap(),
        )
        .unwrap();
        assert!(matches!(
            RetrievalDeclaration::new(
                vec![corpus("narrow", true), wide],
                query(),
                unit(),
                similarity(),
                admission(),
                mixing(),
                RetrievalSchedule::Offline,
            ),
            Err(RetrievalDeclarationError::IndexDimensionMismatch { .. })
        ));
        assert!(matches!(
            CorpusIndex::new(features(), 0),
            Err(RetrievalDeclarationError::ZeroIndexDimension)
        ));
    }

    #[test]
    fn a_declaration_with_no_corpus_and_one_with_a_repeated_corpus_are_refused() {
        assert!(matches!(
            RetrievalDeclaration::new(
                Vec::new(),
                query(),
                unit(),
                similarity(),
                admission(),
                mixing(),
                RetrievalSchedule::Offline,
            ),
            Err(RetrievalDeclarationError::NoCorpusDeclared)
        ));
        assert!(matches!(
            RetrievalDeclaration::new(
                vec![corpus("twice", true), corpus("twice", true)],
                query(),
                unit(),
                similarity(),
                admission(),
                mixing(),
                RetrievalSchedule::Offline,
            ),
            Err(RetrievalDeclarationError::DuplicateCorpus { .. })
        ));
    }

    #[test]
    fn a_query_that_names_a_field_the_transition_schema_does_not_have_is_refused() {
        let error = TransitionField::parse("joint_temperature").unwrap_err();
        assert!(matches!(
            error,
            RetrievalDeclarationError::UnknownTransitionField { .. }
        ));
        assert!(error.to_string().contains("next_observation"));
        for field in TransitionField::ALL {
            assert_eq!(TransitionField::parse(field.id()), Ok(field));
        }
    }

    #[test]
    fn a_query_component_outside_the_declared_width_is_refused_by_name() {
        let wide =
            QueryDeclaration::new(QueryKind::Goal, vec![QueryField::ObservationComponent(9)])
                .unwrap();
        assert_eq!(
            wide.check_against(&schema()),
            Err(RetrievalDeclarationError::QueryComponentOutOfRange {
                field: "observation",
                index: 9,
                width: 4,
            })
        );
        let action =
            QueryDeclaration::new(QueryKind::Goal, vec![QueryField::ActionComponent(2)]).unwrap();
        assert!(matches!(
            action.check_against(&schema()),
            Err(RetrievalDeclarationError::QueryComponentOutOfRange {
                field: "action",
                ..
            })
        ));
        // The last legal index is admitted, so the bound is not off by one.
        let edge = QueryDeclaration::new(
            QueryKind::Goal,
            vec![
                QueryField::ObservationComponent(3),
                QueryField::ActionComponent(1),
            ],
        )
        .unwrap();
        assert_eq!(edge.check_against(&schema()), Ok(()));
    }

    #[test]
    fn a_query_that_reads_nothing_or_repeats_a_field_is_refused() {
        assert!(matches!(
            QueryDeclaration::new(QueryKind::Goal, Vec::new()),
            Err(RetrievalDeclarationError::QueryReadsNoField)
        ));
        assert!(matches!(
            QueryDeclaration::new(
                QueryKind::Goal,
                vec![
                    QueryField::ObservationComponent(1),
                    QueryField::ObservationComponent(1),
                ]
            ),
            Err(RetrievalDeclarationError::DuplicateQueryField { .. })
        ));
        assert!(matches!(
            QueryDeclaration::new(QueryKind::Goal, vec![QueryField::TaskData(" ".to_owned())]),
            Err(RetrievalDeclarationError::TaskDataKeyNotNamed)
        ));
    }

    #[test]
    fn a_retrieval_unit_recorded_as_a_new_format_is_refused() {
        let error = RetrievalUnitDeclaration::new(
            RetrievalUnit::SingleTransition,
            SchemaRef::new(
                "retrieval.unit",
                "retrieved-fragment",
                TRANSITION_SCHEMA_VERSION,
            )
            .unwrap(),
        )
        .unwrap_err();
        assert!(matches!(
            error,
            RetrievalDeclarationError::RetrievalUnitIsANewFormat { .. }
        ));
        assert!(error.to_string().contains("no new format"));
        assert!(matches!(
            RetrievalUnitDeclaration::new(
                RetrievalUnit::FixedWindow { length: 0 },
                SchemaRef::new("retrieval.unit", "transition", TRANSITION_SCHEMA_VERSION).unwrap(),
            ),
            Err(RetrievalDeclarationError::ZeroLengthRetrievalUnit { .. })
        ));
        assert_eq!(unit().max_transitions(), Some(4));
    }

    #[test]
    fn a_similarity_function_with_no_version_is_refused() {
        for text in ["", "  ", "1", "one.zero"] {
            let error = SimilarityDeclaration::new(
                "mean-observation-euclidean",
                text,
                SimilarityMetric::Cosine,
                features(),
                Alignment::Exact,
            )
            .unwrap_err();
            assert!(
                matches!(
                    error,
                    RetrievalDeclarationError::SimilarityVersionNotDeclared { .. }
                ),
                "version {text:?} must be refused, got {error:?}"
            );
        }
        assert!(matches!(
            SimilarityDeclaration::new(
                "",
                "1.0",
                SimilarityMetric::Cosine,
                features(),
                Alignment::Exact,
            ),
            Err(RetrievalDeclarationError::SimilarityFunctionNotNamed { .. })
        ));
        assert_eq!(similarity().version(), SchemaVersion::new(1, 0));
        assert_eq!(similarity().metric().id(), "squared-euclidean");
    }

    #[test]
    fn approximate_alignment_without_the_crossover_measurement_is_refused() {
        assert!(matches!(
            Alignment::approximate("", "recall 0.98 at k=8"),
            Err(RetrievalDeclarationError::ApproximateSearchWithoutCrossoverMeasurement { .. })
        ));
        assert!(matches!(
            Alignment::approximate("docs/benchmarks/crossover.toml", "  "),
            Err(RetrievalDeclarationError::ApproximateSearchWithoutCrossoverMeasurement { .. })
        ));
        assert_eq!(Alignment::Exact.id(), "exact");
        assert!(matches!(
            Alignment::time_warped(0),
            Err(RetrievalDeclarationError::ZeroWarpWindow)
        ));
        assert_eq!(
            Alignment::time_warped(3).unwrap(),
            Alignment::TimeWarped { window: 3 }
        );
    }

    #[test]
    fn an_admission_filter_that_admits_everything_is_refused() {
        assert!(matches!(
            AdmissionFilterDeclaration::new(Vec::new()),
            Err(RetrievalDeclarationError::AdmissionFilterAdmitsEverything)
        ));
    }

    #[test]
    fn an_admission_filter_missing_a_mandatory_check_is_refused_by_that_checks_name() {
        for omitted in AdmissionCheck::MANDATORY {
            let checks: Vec<AdmissionCheck> = admission()
                .checks()
                .iter()
                .filter(|check| check.id() != omitted)
                .cloned()
                .collect();
            let error = AdmissionFilterDeclaration::new(checks).unwrap_err();
            assert_eq!(
                error,
                RetrievalDeclarationError::MissingAdmissionCheck { check: omitted }
            );
            assert!(error.to_string().contains(omitted));
        }
    }

    #[test]
    fn a_duplicated_or_unnamed_admission_check_is_refused() {
        let mut checks = admission().checks().to_vec();
        checks.push(AdmissionCheck::SchemaConforms);
        assert!(matches!(
            AdmissionFilterDeclaration::new(checks),
            Err(RetrievalDeclarationError::DuplicateAdmissionCheck { .. })
        ));
        assert!(matches!(
            AdmissionCheck::feasibility("", "a thing"),
            Err(RetrievalDeclarationError::FeasibilityCheckNotNamed { .. })
        ));
        assert!(matches!(
            AdmissionCheck::feasibility("contact-mode", " "),
            Err(RetrievalDeclarationError::FeasibilityCheckNotNamed { .. })
        ));
        assert!(matches!(
            AdmissionCheck::embodiment_compatible(" "),
            Err(RetrievalDeclarationError::TargetProfileNotNamed)
        ));
        assert_eq!(admission().target_profile(), "fixture-humanoid/1.0");
        assert_eq!(
            AdmissionCheck::feasibility("contact-mode", "fragments recorded in flight")
                .unwrap()
                .label(),
            "feasibility:contact-mode"
        );
    }

    #[test]
    fn a_mixing_rule_that_would_let_retrieved_data_dominate_is_refused() {
        let error = MixingDeclaration::new(
            MixingRule::FixedFraction {
                retrieved_fraction: 0.75,
            },
            EmptyRetrievalBehavior::RefuseUpdate,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            RetrievalDeclarationError::RetrievedDataWouldDominate { .. }
        ));
        assert!(error.to_string().contains("data volume"));

        // The cap itself is admitted; it is a limit, not a strict bound.
        assert!(MixingDeclaration::new(
            MixingRule::FixedFraction {
                retrieved_fraction: MAX_RETRIEVED_FRACTION,
            },
            EmptyRetrievalBehavior::RefuseUpdate,
        )
        .is_ok());

        // An anneal cannot smuggle a dominating share in through either end.
        assert!(matches!(
            MixingDeclaration::new(
                MixingRule::Annealed {
                    start: 0.9,
                    end: 0.1,
                    updates: 10,
                },
                EmptyRetrievalBehavior::TargetOnlyUpdate,
            ),
            Err(RetrievalDeclarationError::RetrievedDataWouldDominate { .. })
        ));
    }

    #[test]
    fn a_mixing_rule_that_would_never_use_retrieved_data_is_refused() {
        assert!(matches!(
            MixingDeclaration::new(
                MixingRule::FixedFraction {
                    retrieved_fraction: 0.0,
                },
                EmptyRetrievalBehavior::TargetOnlyUpdate,
            ),
            Err(RetrievalDeclarationError::RetrievalWouldNeverBeUsed)
        ));
        assert!(matches!(
            MixingDeclaration::new(
                MixingRule::Annealed {
                    start: 0.0,
                    end: 0.0,
                    updates: 4,
                },
                EmptyRetrievalBehavior::TargetOnlyUpdate,
            ),
            Err(RetrievalDeclarationError::RetrievalWouldNeverBeUsed)
        ));
        assert!(matches!(
            MixingDeclaration::new(
                MixingRule::Annealed {
                    start: 0.4,
                    end: 0.0,
                    updates: 0,
                },
                EmptyRetrievalBehavior::TargetOnlyUpdate,
            ),
            Err(RetrievalDeclarationError::ZeroAnnealUpdates)
        ));
        for bad in [f64::NAN, -0.1, 1.5] {
            assert!(matches!(
                MixingDeclaration::new(
                    MixingRule::FixedFraction {
                        retrieved_fraction: bad
                    },
                    EmptyRetrievalBehavior::TargetOnlyUpdate,
                ),
                Err(RetrievalDeclarationError::RetrievedFractionOutOfRange { .. })
            ));
        }
    }

    #[test]
    fn an_annealed_share_interpolates_and_then_holds_within_the_cap() {
        let rule = MixingRule::Annealed {
            start: 0.5,
            end: 0.1,
            updates: 4,
        };
        assert!(MixingDeclaration::new(rule, EmptyRetrievalBehavior::RefuseUpdate).is_ok());
        assert_eq!(rule.retrieved_fraction_at(0), 0.5);
        assert!((rule.retrieved_fraction_at(2) - 0.3).abs() < 1e-12);
        assert_eq!(rule.retrieved_fraction_at(4), 0.1);
        assert_eq!(rule.retrieved_fraction_at(400), 0.1);
        for update in 0..16 {
            assert!(rule.retrieved_fraction_at(update) <= MAX_RETRIEVED_FRACTION);
        }
    }

    #[test]
    fn every_declared_identifier_is_stable_and_distinct() {
        let ids = [
            RetrievalSchedule::Offline.id(),
            RetrievalSchedule::BetweenEpisodes.id(),
            QueryKind::TargetDemonstration.id(),
            QueryKind::SubTrajectory.id(),
            QueryKind::Goal.id(),
            QueryKind::StateWindow.id(),
            QueryKind::TaskDescriptor.id(),
            RetrievalUnit::FullEpisode.id(),
            RetrievalUnit::SingleTransition.id(),
            EmptyRetrievalBehavior::TargetOnlyUpdate.id(),
            EmptyRetrievalBehavior::RefuseUpdate.id(),
            MixingRule::FixedFraction {
                retrieved_fraction: 0.1,
            }
            .id(),
        ];
        for (index, id) in ids.iter().enumerate() {
            assert!(!id.is_empty());
            assert!(!ids[..index].contains(id), "identifier {id} is not unique");
        }
    }
}
