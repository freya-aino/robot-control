//! The retrieval-augmented learner of SPECS.md Section 9.7, behind this
//! crate's `retrieval` feature.
//!
//! Section 9.7's structure is "query, corpus, retrieval unit, admission
//! filter, and a learner that trains on the union of target data and retrieved
//! data", and its caveat is that "this is **offline data selection**, and
//! Section 3 forbids reporting it as a runtime capability". Both are taken
//! literally here. What this module adds to the PPO baseline is a stage that
//! *composes the training batch*: it declares its corpora, builds one exact
//! index over admitted fragments, answers a query with the nearest of them,
//! and plans how many of a batch's samples come from retrieved data. It does
//! not update a network; [`crate::ppo`] does, unchanged.
//!
//! | Section 9.7.1 element | Where |
//! | --- | --- |
//! | Corpus, query, retrieval unit, similarity, admission filter, mixing | `robot_types::retrieval::RetrievalDeclaration`, carried by `CapabilityManifest::retrieval` |
//! | The provider seam | [`ExperienceRetrievalProvider`], the Section 9.3 "experience-retrieval provider" row |
//! | The learner that consumes it | [`CorpusRetriever`] plus [`plan_batch`] and [`CorpusRetriever::compose_batch`] |
//!
//! # What is reused rather than rebuilt
//!
//! Section 9.7.2 item 7 makes exact search the default implementation, per
//! Appendix B.2.5. `robot_skills::index::ExactIndex` is that linear scan,
//! benchmarked this week (`docs/benchmarks/exact-search-2026-11-29.toml`), so
//! this module keys it by [`FragmentKey`] instead of adding a second index.
//! Section 10.1's standing position is unchanged by that reuse: approximate
//! indexing is not adopted without the crossover measurement, and
//! `robot_types::retrieval::Alignment::approximate` cannot be constructed
//! without naming it and the recall loss it cost.
//!
//! # Exclusion is by construction
//!
//! Section 9.7.2 item 3: held-out data "MUST be excluded from the corpus by
//! construction and the exclusion MUST be tested, not asserted". The
//! admission filter therefore runs in [`CorpusRetriever::build`], **before**
//! the index exists, so an inadmissible fragment is not merely ranked low —
//! it is not in the structure that ranking reads. That is also the lesson
//! `robot_adapt::retrieval` records for Section 11.3 row 8: a near but
//! inadmissible fragment must never be able to displace a farther admissible
//! one.
//!
//! # What this module does not claim
//!
//! - **No corpus.** Open question C-07 has licensed none, so every corpus a
//!   test here declares is repository-authored and classed
//!   `CorpusFidelity::Synthetic`, whose
//!   `robot_types::retrieval::CorpusClass::cannot_support` says in words that
//!   a result over it is a statement about the mechanism.
//! - **No embedding model.** None exists in this workspace and this module
//!   adds none. The one feature function it authors is
//!   [`declared_field_means`], named and versioned as
//!   `FeatureSource::Structured`; Section 9.7.6's model identity and version
//!   have a field and a refusal waiting for them and nothing to put in it.
//! - **No comparison.** Section 9.7.2 item 4's target-only and whole-corpus
//!   runs at equal budget are not here and are not implied: at the measured
//!   throughput of `docs/benchmarks/batch-throughput-2026-11-29.toml` they are
//!   hundreds of core-hours, and they are a separate unit of work under
//!   `docs/multi-agent-integration.md` class G (G3 is not the author of G2).
//! - **Nothing on the control path.** Section 9.7.2 item 1 and Section 10.6:
//!   `robot-control` does not depend on this crate, and this feature is off by
//!   default.

use core::fmt;

use robot_skills::index::{ExactIndex, IndexError};
use robot_types::capability::{
    AlgorithmCapability, CapabilityManifest, DataRequirement, DeclaredWidth, DeterminismClaim,
    DeterminismEvidence, DeterminismLimits, DeterminismScope, ExperienceSource, FeatureGate,
    MethodId, RequiredData, SchemaRef, StoredData, VectorSchema,
    CAPABILITY_MANIFEST_SCHEMA_VERSION,
};
use robot_types::motion::SourceLicense;
use robot_types::retrieval::{
    AdmissionCheck, AdmissionFilterDeclaration, Alignment, CorpusDeclaration, CorpusIndex,
    CorpusProvenance, EmptyRetrievalBehavior, FeatureSource, MixingDeclaration, MixingRule,
    QueryDeclaration, QueryField, QueryKind, RetrievalDeclaration, RetrievalDeclarationError,
    RetrievalSchedule, RetrievalUnit, RetrievalUnitDeclaration, SimilarityDeclaration,
    SimilarityMetric, TransitionField,
};
use robot_types::schema::SchemaVersion;
use robot_types::tier::Generation;
use robot_types::transition::{
    Transition, TransitionOrigin, TransitionSchema, TRANSITION_SCHEMA_VERSION,
};

use crate::capability::DECLARED_FEATURES;

/// The stable method ID of this crate's retrieval-augmented learner.
pub const RETRIEVAL_METHOD_ID: &str = "robot-learn/retrieval-augmented-ppo";

/// The implementation version of the method.
///
/// Versions the *method*: a change in what the admission filter admits, in how
/// the feature function reduces a fragment, or in how mixing plans a batch is a
/// major bump, because every one of those changes which transitions a result
/// was trained on.
pub const RETRIEVAL_IMPLEMENTATION_VERSION: SchemaVersion = SchemaVersion::new(1, 0);

/// The Cargo feature this method is gated on (SPECS.md Section 9.6 item 3).
pub const RETRIEVAL_FEATURE: &str = "retrieval";

/// The name of the one feature function this crate authors.
pub const FEATURE_FUNCTION: &str = "declared-field-means";

/// Its revision. Bumped when [`declared_field_means`] changes what it
/// computes, because an index built by the old function does not rank against
/// a query built by the new one.
pub const FEATURE_FUNCTION_REVISION: &str = "1";

/// A key into the retrieval index: which declared corpus, which fragment.
///
/// `Copy` and small, because it is what `ExactIndex` stores and what
/// `nearest_into` writes into a caller's fixed-size buffer. The human-readable
/// labels — corpus revision, source episode, embodiment — live on the
/// [`CorpusFragment`] and on every transition's
/// `TransitionOrigin::ExternalCorpus`, which is where SPECS.md Section 9.7.2
/// item 2 requires them.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct FragmentKey {
    /// Index into the declaration's corpus list.
    pub corpus: u16,
    /// Index of the fragment within the corpus, in build order.
    pub fragment: u32,
}

impl fmt::Display for FragmentKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "corpus{}/fragment{}", self.corpus, self.fragment)
    }
}

/// One retrieval unit of a corpus: a view over canonical transitions.
///
/// Never a new format (Section 9.7.1's retrieval-unit row): the fragment holds
/// `robot_types::transition::Transition` values and nothing else, and the
/// labels it reports are read back out of their origins rather than stored
/// beside them, so a fragment cannot disagree with the transitions it holds.
#[derive(Clone, PartialEq, Debug)]
pub struct CorpusFragment {
    key: FragmentKey,
    transitions: Vec<Transition>,
}

impl CorpusFragment {
    /// A fragment over at least one transition.
    ///
    /// # Errors
    ///
    /// [`RetrievalError::EmptyFragment`] for no transitions, and
    /// [`RetrievalError::UnlabelledFragment`] when a transition is not labelled
    /// with an external corpus origin or when two transitions in the fragment
    /// disagree about the corpus, episode or embodiment they came from. Section
    /// 9.7.2 item 2: "a result that cannot name what it trained on is not a
    /// result."
    pub fn new(key: FragmentKey, transitions: Vec<Transition>) -> Result<Self, RetrievalError> {
        let Some(first) = transitions.first() else {
            return Err(RetrievalError::EmptyFragment { fragment: key });
        };
        let label = corpus_label(first).ok_or(RetrievalError::UnlabelledFragment {
            fragment: key,
            reason: "its first transition does not carry a TransitionOrigin::ExternalCorpus \
                     naming a corpus, source episode and embodiment",
        })?;
        for transition in &transitions[1..] {
            if corpus_label(transition).as_ref() != Some(&label) {
                return Err(RetrievalError::UnlabelledFragment {
                    fragment: key,
                    reason: "its transitions disagree about the corpus, source episode or \
                             embodiment they came from",
                });
            }
        }
        Ok(Self { key, transitions })
    }

    /// The fragment's key.
    #[must_use]
    pub const fn key(&self) -> FragmentKey {
        self.key
    }

    /// The canonical transitions it is a view over.
    #[must_use]
    pub fn transitions(&self) -> &[Transition] {
        &self.transitions
    }

    /// The corpus it came from, as `name@revision`.
    #[must_use]
    pub fn corpus(&self) -> &str {
        match &self.transitions[0].origin {
            TransitionOrigin::ExternalCorpus { corpus, .. } => corpus,
            // Unreachable: `new` refuses any other origin.
            _ => "",
        }
    }

    /// The episode within that corpus.
    #[must_use]
    pub fn source_episode(&self) -> &str {
        match &self.transitions[0].origin {
            TransitionOrigin::ExternalCorpus { source_episode, .. } => source_episode,
            _ => "",
        }
    }

    /// The embodiment the data was produced on.
    #[must_use]
    pub fn embodiment(&self) -> &str {
        match &self.transitions[0].origin {
            TransitionOrigin::ExternalCorpus { embodiment, .. } => embodiment,
            _ => "",
        }
    }
}

/// `corpus|episode|embodiment` for an external-corpus transition, or `None`
/// for any other origin or a blank field.
fn corpus_label(transition: &Transition) -> Option<String> {
    match &transition.origin {
        TransitionOrigin::ExternalCorpus {
            corpus,
            source_episode,
            embodiment,
            ..
        } if !corpus.trim().is_empty()
            && !source_episode.trim().is_empty()
            && !embodiment.trim().is_empty() =>
        {
            Some(format!("{corpus}|{source_episode}|{embodiment}"))
        }
        _ => None,
    }
}

/// The episodes a retriever may not reach.
///
/// SPECS.md Section 9.7.2 item 3: evaluation episodes, held-out disturbances,
/// held-out opponents and the Section 11.3 validation session "MUST be excluded
/// from the corpus by construction". The set is a required argument of
/// [`CorpusRetriever::build`] — an empty one is constructible, but only by
/// saying so with [`HeldOutEpisodes::none`] and a reason, so "there is no
/// held-out set" cannot be the result of forgetting to pass one.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct HeldOutEpisodes {
    episodes: Vec<String>,
    absence_reason: Option<String>,
}

impl HeldOutEpisodes {
    /// A held-out set naming episodes. Refuses a blank episode identity and an
    /// empty list (which is [`HeldOutEpisodes::none`]).
    pub fn new(episodes: Vec<String>) -> Result<Self, RetrievalError> {
        if episodes.is_empty() {
            return Err(RetrievalError::EmptyHeldOutSet);
        }
        if episodes.iter().any(|e| e.trim().is_empty()) {
            return Err(RetrievalError::UnnamedHeldOutEpisode);
        }
        Ok(Self {
            episodes,
            absence_reason: None,
        })
    }

    /// A declared absence of held-out episodes, with its reason (ADR 0036: an
    /// absence is a state).
    pub fn none(reason: impl Into<String>) -> Result<Self, RetrievalError> {
        let reason = reason.into();
        if reason.trim().is_empty() {
            return Err(RetrievalError::UnexplainedHeldOutAbsence);
        }
        Ok(Self {
            episodes: Vec::new(),
            absence_reason: Some(reason),
        })
    }

    /// Whether `episode` is held out.
    #[must_use]
    pub fn contains(&self, episode: &str) -> bool {
        self.episodes.iter().any(|held| held == episode)
    }

    /// The episodes named.
    #[must_use]
    pub fn episodes(&self) -> &[String] {
        &self.episodes
    }

    /// Why no episode is held out, where that is the declared state.
    #[must_use]
    pub fn absence_reason(&self) -> Option<&str> {
        self.absence_reason.as_deref()
    }
}

/// A declared feasibility check and the predicate that implements it.
///
/// Section 9.7.1's admission row names "the feasibility … checks a retrieved
/// fragment passes". The *name* is in the manifest and the *predicate* is the
/// caller's, because what makes a fragment infeasible is specific to the
/// deployed robot's observation layout — the same split
/// `robot_skills::descriptor::SkillDescriptor::initiation_guards` makes. A
/// declared check with no predicate is refused by name
/// ([`RetrievalError::UnimplementedFeasibilityCheck`]) rather than treated as
/// passing, which would be an admission filter that admits what it said it
/// would reject.
pub struct FeasibilityPredicate<'a> {
    /// The check's name, as the declaration spells it.
    pub name: &'a str,
    /// Whether this fragment passes.
    pub admits: &'a dyn Fn(&CorpusFragment) -> bool,
}

/// What the admission filter did, per check.
///
/// Section 9.7.2 item 5 wants retrieval quality reported separately from task
/// outcome; this is the admission half of that — the counts, by the name of
/// the check that refused. It is *not* the Section 9.7.2 item 5 report, which
/// also needs corpus coverage and the outcome's sensitivity to the number
/// retrieved and is a separate unit of work.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct AdmissionLedger {
    admitted: usize,
    refused: Vec<(String, usize)>,
    per_corpus: Vec<(String, usize)>,
}

impl AdmissionLedger {
    /// Fragments the filter admitted.
    #[must_use]
    pub const fn admitted(&self) -> usize {
        self.admitted
    }

    /// Fragments refused, over all checks.
    #[must_use]
    pub fn refused(&self) -> usize {
        self.refused.iter().map(|(_, count)| count).sum()
    }

    /// Fragments the named check refused.
    #[must_use]
    pub fn refused_by(&self, check: &str) -> usize {
        self.refused
            .iter()
            .find(|(name, _)| name == check)
            .map_or(0, |(_, count)| *count)
    }

    /// Every check that refused something, with its count, in check order.
    #[must_use]
    pub fn refusals(&self) -> &[(String, usize)] {
        &self.refused
    }

    /// Admitted fragments per corpus label, in declaration order — the corpus
    /// coverage actually used.
    #[must_use]
    pub fn per_corpus(&self) -> &[(String, usize)] {
        &self.per_corpus
    }

    fn admit(&mut self, corpus: &str) {
        self.admitted += 1;
        match self.per_corpus.iter_mut().find(|(name, _)| name == corpus) {
            Some((_, count)) => *count += 1,
            None => self.per_corpus.push((corpus.to_owned(), 1)),
        }
    }

    fn refuse(&mut self, check: String) {
        match self.refused.iter_mut().find(|(name, _)| *name == check) {
            Some((_, count)) => *count += 1,
            None => self.refused.push((check, 1)),
        }
    }
}

/// The Section 9.3 experience-retrieval provider seam.
///
/// Offline and between-episode only, per that section's dispatch column, so
/// dynamic dispatch through this trait is permitted here and nowhere on a
/// control path. The trait is deliberately narrow: a provider says what it
/// declared, what its filter did, and which fragments answer a query. It does
/// not update, checkpoint or evaluate — Section 9.3's warning against a shared
/// learner interface that pretends every method has the same update semantics.
pub trait ExperienceRetrievalProvider {
    /// What this provider declared under Section 9.7.1.
    fn declaration(&self) -> &RetrievalDeclaration;

    /// What its admission filter admitted and refused.
    fn admission_ledger(&self) -> &AdmissionLedger;

    /// The `k` admissible fragments nearest `query`, nearest first.
    ///
    /// # Errors
    ///
    /// [`RetrievalError::QueryWidthMismatch`] when the query is not the width
    /// every corpus is indexed at, and [`RetrievalError::ZeroBatch`] for
    /// `k == 0`.
    fn retrieve(&self, query: &[f64], k: usize) -> Result<Vec<(FragmentKey, f64)>, RetrievalError>;
}

/// The retriever: one exact index over the fragments the admission filter
/// admitted, and the declaration that governs it.
pub struct CorpusRetriever {
    declaration: RetrievalDeclaration,
    fragments: Vec<CorpusFragment>,
    index: ExactIndex<FragmentKey>,
    ledger: AdmissionLedger,
    generation: Generation,
}

impl CorpusRetriever {
    /// Builds a retriever from a declaration and a corpus.
    ///
    /// Every fragment is checked against the declaration and then against each
    /// declared admission check, in declaration order; the first check that
    /// refuses it is the one the ledger counts, and the fragment never reaches
    /// the index. The checks are:
    ///
    /// - `license-permits-training` against the declared corpus's licence,
    /// - `embodiment-compatible` against the target profile the filter names,
    /// - `schema-conforms` through `TransitionSchema::accepts`,
    /// - `held-out-excluded` against `held_out`,
    /// - each declared `feasibility:<name>` through its predicate.
    ///
    /// # Errors
    ///
    /// A *refusal about the declaration or the corpus* rather than about one
    /// fragment's admissibility: an undeclared corpus, a fragment longer than
    /// the retrieval unit permits, a feature width that is not the declared
    /// index dimension, a declared feasibility check with no predicate, or a
    /// query whose declared fields do not fit the learner's schema. A corpus
    /// whose every fragment is refused is *not* an error — that is a retrieval
    /// that returns nothing, and the mixing declaration says what to do about
    /// it.
    pub fn build(
        declaration: RetrievalDeclaration,
        corpus: Vec<CorpusFragment>,
        schema: &TransitionSchema,
        held_out: &HeldOutEpisodes,
        feasibility: &[FeasibilityPredicate<'_>],
        generation: Generation,
    ) -> Result<Self, RetrievalError> {
        declaration
            .check_against(schema)
            .map_err(RetrievalError::Declaration)?;
        let dimension = declaration.index_dimension();
        let fields = declaration.query().fields().len();
        if dimension != fields {
            return Err(RetrievalError::IndexDimensionDoesNotMatchQuery {
                declared: dimension,
                fields,
            });
        }
        for check in declaration.admission().checks() {
            if let AdmissionCheck::Feasibility { name, .. } = check {
                if !feasibility.iter().any(|p| p.name == name) {
                    return Err(RetrievalError::UnimplementedFeasibilityCheck {
                        check: name.clone(),
                    });
                }
            }
        }

        let mut ledger = AdmissionLedger::default();
        let mut admitted = Vec::new();
        let mut entries = Vec::new();
        for fragment in corpus {
            let key = fragment.key();
            let corpus_index = usize::from(key.corpus);
            let declared = declaration.corpora().get(corpus_index).ok_or_else(|| {
                RetrievalError::UndeclaredCorpus {
                    fragment: key,
                    corpus: fragment.corpus().to_owned(),
                }
            })?;
            if declared.label() != fragment.corpus() {
                return Err(RetrievalError::UndeclaredCorpus {
                    fragment: key,
                    corpus: fragment.corpus().to_owned(),
                });
            }
            if let Some(max) = declaration.unit().max_transitions() {
                if fragment.transitions().len() > max {
                    return Err(RetrievalError::FragmentTooLong {
                        fragment: key,
                        unit: declaration.unit().unit().id(),
                        max,
                        found: fragment.transitions().len(),
                    });
                }
            }

            if let Some(refusing) = Self::first_refusal(
                &declaration,
                declared,
                &fragment,
                schema,
                held_out,
                feasibility,
            ) {
                ledger.refuse(refusing);
                continue;
            }

            let features = declared_field_means(declaration.query(), fragment.transitions())?;
            if features.len() != dimension {
                return Err(RetrievalError::FeatureWidthMismatch {
                    fragment: key,
                    expected: dimension,
                    found: features.len(),
                });
            }
            ledger.admit(fragment.corpus());
            entries.push((key, features));
            admitted.push(fragment);
        }

        let index = ExactIndex::build(dimension, entries).map_err(RetrievalError::Index)?;
        Ok(Self {
            declaration,
            fragments: admitted,
            index,
            ledger,
            generation,
        })
    }

    /// The label of the first declared check this fragment fails, or `None`
    /// when it passes all of them.
    fn first_refusal(
        declaration: &RetrievalDeclaration,
        declared: &CorpusDeclaration,
        fragment: &CorpusFragment,
        schema: &TransitionSchema,
        held_out: &HeldOutEpisodes,
        feasibility: &[FeasibilityPredicate<'_>],
    ) -> Option<String> {
        for check in declaration.admission().checks() {
            let passes = match check {
                AdmissionCheck::LicensePermitsTraining => declared.permits_training(),
                AdmissionCheck::EmbodimentCompatible { target_profile } => {
                    fragment.embodiment() == target_profile
                }
                AdmissionCheck::SchemaConforms => fragment
                    .transitions()
                    .iter()
                    .all(|transition| schema.accepts(transition).is_ok()),
                AdmissionCheck::HeldOutExcluded => {
                    !fragment
                        .transitions()
                        .iter()
                        .any(|transition| held_out.contains(&transition.episode_id))
                        && !held_out.contains(fragment.source_episode())
                }
                AdmissionCheck::Feasibility { name, .. } => feasibility
                    .iter()
                    .find(|predicate| predicate.name == name)
                    .is_some_and(|predicate| (predicate.admits)(fragment)),
            };
            if !passes {
                return Some(check.label());
            }
        }
        None
    }

    /// The declaration this retriever was built from.
    #[must_use]
    pub const fn declaration(&self) -> &RetrievalDeclaration {
        &self.declaration
    }

    /// What the admission filter did.
    #[must_use]
    pub const fn ledger(&self) -> &AdmissionLedger {
        &self.ledger
    }

    /// The retrieval pass this retriever labels transitions with.
    #[must_use]
    pub const fn generation(&self) -> Generation {
        self.generation
    }

    /// Admissible fragments in the index.
    #[must_use]
    pub fn len(&self) -> usize {
        self.fragments.len()
    }

    /// Whether the admission filter admitted nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.fragments.is_empty()
    }

    /// The admitted fragment behind a key.
    #[must_use]
    pub fn fragment(&self, key: FragmentKey) -> Option<&CorpusFragment> {
        self.fragments.iter().find(|f| f.key() == key)
    }

    /// Builds the query vector for a target transition from the declared query
    /// fields alone.
    ///
    /// # Errors
    ///
    /// [`RetrievalError::TaskDataKeyMissing`] when the transition does not
    /// carry a declared task-data key, and
    /// [`RetrievalError::QueryComponentOutOfRange`] when a declared component
    /// is outside this transition's own widths.
    pub fn query_from(&self, target: &[Transition]) -> Result<Vec<f64>, RetrievalError> {
        declared_field_means(self.declaration.query(), target)
    }

    /// Composes one update batch from target and retrieved transitions.
    ///
    /// Takes the retrieved keys in rank order and fills `plan.retrieved`
    /// transitions from their fragments, re-labelling each with this
    /// retriever's retrieval generation (Section 9.7.2 item 2: "which
    /// retrieval pass admitted it"), then `plan.target` transitions from
    /// `target`. The batch's composition is reconstructible from the result:
    /// every retrieved transition still names its corpus, source episode and
    /// embodiment.
    ///
    /// # Errors
    ///
    /// [`RetrievalError::NotEnoughTargetData`] and
    /// [`RetrievalError::NotEnoughRetrievedData`] when the plan asks for more
    /// than it was given — a short batch would silently change the mixing
    /// ratio the declaration states.
    pub fn compose_batch(
        &self,
        target: &[Transition],
        retrieved: &[(FragmentKey, f64)],
        plan: BatchPlan,
    ) -> Result<Vec<Transition>, RetrievalError> {
        if target.len() < plan.target {
            return Err(RetrievalError::NotEnoughTargetData {
                needed: plan.target,
                found: target.len(),
            });
        }
        let mut batch = Vec::with_capacity(plan.target + plan.retrieved);
        for (key, _) in retrieved {
            if batch.len() == plan.retrieved {
                break;
            }
            let Some(fragment) = self.fragment(*key) else {
                return Err(RetrievalError::UnknownFragment { fragment: *key });
            };
            for transition in fragment.transitions() {
                if batch.len() == plan.retrieved {
                    break;
                }
                batch.push(self.stamped(transition));
            }
        }
        if batch.len() < plan.retrieved {
            return Err(RetrievalError::NotEnoughRetrievedData {
                needed: plan.retrieved,
                found: batch.len(),
            });
        }
        batch.extend(target[..plan.target].iter().cloned());
        Ok(batch)
    }

    /// A clone of `transition` whose origin names this retrieval pass.
    fn stamped(&self, transition: &Transition) -> Transition {
        let mut stamped = transition.clone();
        if let TransitionOrigin::ExternalCorpus {
            retrieval_generation,
            ..
        } = &mut stamped.origin
        {
            *retrieval_generation = self.generation;
        }
        stamped
    }
}

impl fmt::Debug for CorpusRetriever {
    /// A summary, not the corpus: `ExactIndex` holds no `Debug` and printing
    /// every retrieved transition in a test failure would bury the failure.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CorpusRetriever")
            .field("corpora", &self.declaration.corpora().len())
            .field("admitted", &self.fragments.len())
            .field("refused", &self.ledger.refused())
            .field("dimension", &self.index.dimension())
            .field("generation", &self.generation)
            .finish()
    }
}

impl ExperienceRetrievalProvider for CorpusRetriever {
    fn declaration(&self) -> &RetrievalDeclaration {
        &self.declaration
    }

    fn admission_ledger(&self) -> &AdmissionLedger {
        &self.ledger
    }

    fn retrieve(&self, query: &[f64], k: usize) -> Result<Vec<(FragmentKey, f64)>, RetrievalError> {
        if k == 0 {
            return Err(RetrievalError::ZeroBatch);
        }
        if query.len() != self.index.dimension() {
            return Err(RetrievalError::QueryWidthMismatch {
                expected: self.index.dimension(),
                found: query.len(),
            });
        }
        if self.index.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = vec![
            (
                FragmentKey {
                    corpus: 0,
                    fragment: 0
                },
                0.0
            );
            k
        ];
        let filled = self
            .index
            .nearest_into(query, &mut out)
            .map_err(RetrievalError::Index)?;
        out.truncate(filled);
        Ok(out)
    }
}

/// The one feature function this crate authors: the mean, over a fragment's
/// transitions, of each field the query declares.
///
/// One component per declared query field, in declaration order, so the index
/// width is the field count and a query built from target data is in the same
/// space as the corpus index by construction. A whole vector field reduces to
/// the mean of its components; a termination state to 1 when it ends the
/// episode and 0 otherwise.
///
/// It is a *structured* feature source under Section 10.1 ("Start with
/// structured skill tags and numerical features, and add learned embeddings
/// only when they improve a measured outcome") and is deliberately crude: it
/// exists so the mechanism has something real to rank with, and no claim about
/// retrieval quality rests on it.
///
/// # Errors
///
/// [`RetrievalError::EmptyFragment`], [`RetrievalError::TaskDataKeyMissing`]
/// for a declared key a transition does not carry, and
/// [`RetrievalError::QueryComponentOutOfRange`] for a declared component
/// outside a transition's own width — checked per transition, because a
/// declaration validated against a schema says nothing about a transition that
/// does not conform to it.
pub fn declared_field_means(
    query: &QueryDeclaration,
    transitions: &[Transition],
) -> Result<Vec<f64>, RetrievalError> {
    if transitions.is_empty() {
        return Err(RetrievalError::EmptyFragment {
            fragment: FragmentKey {
                corpus: 0,
                fragment: 0,
            },
        });
    }
    let mut features = vec![0.0; query.fields().len()];
    for transition in transitions {
        for (slot, field) in features.iter_mut().zip(query.fields()) {
            *slot += field_value(field, transition)?;
        }
    }
    let count = transitions.len() as f64;
    for slot in &mut features {
        *slot /= count;
    }
    Ok(features)
}

/// One declared field's value on one transition.
fn field_value(field: &QueryField, transition: &Transition) -> Result<f64, RetrievalError> {
    let mean = |values: &[f64]| -> f64 {
        if values.is_empty() {
            0.0
        } else {
            values.iter().sum::<f64>() / values.len() as f64
        }
    };
    let component = |values: &[f64], index: usize, name: &'static str| {
        values
            .get(index)
            .copied()
            .ok_or(RetrievalError::QueryComponentOutOfRange {
                field: name,
                index,
                width: values.len(),
            })
    };
    match field {
        QueryField::Whole(TransitionField::Observation) => Ok(mean(&transition.observation)),
        QueryField::Whole(TransitionField::Action) => Ok(mean(&transition.action)),
        QueryField::Whole(TransitionField::NextObservation) => {
            Ok(mean(&transition.next_observation))
        }
        QueryField::Whole(TransitionField::RewardTotal) => Ok(transition.reward.total()),
        QueryField::Whole(TransitionField::Termination) => {
            Ok(f64::from(u8::from(transition.termination.ends_episode())))
        }
        QueryField::Whole(TransitionField::Timestep) => Ok(f64::from(transition.timestep)),
        QueryField::ObservationComponent(index) => {
            component(&transition.observation, *index, "observation")
        }
        QueryField::ActionComponent(index) => component(&transition.action, *index, "action"),
        QueryField::TaskData(key) => transition
            .task_data
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| *value)
            .ok_or_else(|| RetrievalError::TaskDataKeyMissing {
                key: key.clone(),
                episode: transition.episode_id.clone(),
            }),
    }
}

/// How many of a batch's samples come from where.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BatchPlan {
    /// Samples drawn from the target data.
    pub target: usize,
    /// Samples drawn from retrieved data.
    pub retrieved: usize,
}

impl BatchPlan {
    /// The batch size this plan sums to.
    #[must_use]
    pub const fn size(self) -> usize {
        self.target + self.retrieved
    }

    /// The retrieved share this plan actually realizes.
    #[must_use]
    pub fn realized_fraction(self) -> f64 {
        if self.size() == 0 {
            0.0
        } else {
            self.retrieved as f64 / self.size() as f64
        }
    }
}

/// Plans one update batch from the declared mixing rule.
///
/// The realized share never exceeds `robot_types::retrieval::MAX_RETRIEVED_FRACTION`
/// of the batch — the declaration's cap, re-imposed here on the integer
/// counts so that rounding cannot cross it — and never exceeds what retrieval
/// actually returned.
///
/// # Errors
///
/// - [`RetrievalError::ZeroBatch`] for an empty batch.
/// - [`RetrievalError::NothingRetrieved`] when retrieval returned nothing and
///   the declaration's [`EmptyRetrievalBehavior::RefuseUpdate`] says the method
///   is not defined without retrieved data. The other behaviour returns a
///   target-only plan, which is a *recorded* fact about that update rather
///   than a silently smaller batch.
/// - [`RetrievalError::BatchTooSmallForDeclaredMixing`] when the declared share
///   is positive but the batch is too small for one retrieved sample to fit
///   under the cap. Refused rather than rounded to nothing, because a
///   declaration that quietly has no effect is the Section 9.7.2 item 5
///   failure — "a single success rate hides a retriever that is doing
///   nothing".
pub fn plan_batch(
    mixing: MixingDeclaration,
    update: u32,
    batch_size: usize,
    retrieved_available: usize,
) -> Result<BatchPlan, RetrievalError> {
    if batch_size == 0 {
        return Err(RetrievalError::ZeroBatch);
    }
    if retrieved_available == 0 {
        return match mixing.when_empty() {
            EmptyRetrievalBehavior::TargetOnlyUpdate => Ok(BatchPlan {
                target: batch_size,
                retrieved: 0,
            }),
            EmptyRetrievalBehavior::RefuseUpdate => Err(RetrievalError::NothingRetrieved),
        };
    }
    let fraction = mixing.rule().retrieved_fraction_at(update);
    #[expect(
        clippy::cast_precision_loss,
        reason = "a batch size beyond 2^53 is not a batch; the ratio is a plan, not an \
                  accounting quantity"
    )]
    let ceiling = (robot_types::retrieval::MAX_RETRIEVED_FRACTION * batch_size as f64) as usize;
    #[expect(
        clippy::cast_precision_loss,
        reason = "see above: batch sizes here are thousands, not quadrillions"
    )]
    let wanted = (fraction * batch_size as f64) as usize;
    // A declared non-zero share draws at least one retrieved sample: rounding
    // it to nothing would make the declaration ineffective without saying so.
    // The cap still wins, so a batch of one yields zero and is refused below
    // rather than given a sample the declaration does not permit.
    let retrieved = wanted
        .max(usize::from(fraction > 0.0))
        .min(ceiling)
        .min(retrieved_available);
    if fraction > 0.0 && retrieved == 0 {
        return Err(RetrievalError::BatchTooSmallForDeclaredMixing {
            batch_size,
            fraction,
        });
    }
    Ok(BatchPlan {
        target: batch_size - retrieved,
        retrieved,
    })
}

/// The retrieval declaration this repository can honestly build: one
/// repository-authored corpus, structured features, exact alignment.
///
/// It is a *fixture*, and its class says so —
/// `CorpusFidelity::Synthetic` — because open question C-07 has licensed no
/// corpus and this workspace holds none. The declaration exists so the
/// mechanism and its refusals are exercised against something real, and so
/// that the shape a licensed corpus would be declared in is already written
/// down.
///
/// # Panics
///
/// Does not panic: every value is a literal this module's tests validate, and
/// a change that made one invalid would fail
/// `the_fixture_declaration_is_a_complete_section_9_7_1_table`. The `expect`
/// calls keep a constructor's refusal from being discarded silently.
#[must_use]
pub fn fixture_declaration(target_profile: &str) -> RetrievalDeclaration {
    let features = ok(FeatureSource::structured(
        FEATURE_FUNCTION,
        FEATURE_FUNCTION_REVISION,
    ));
    let corpus = ok(CorpusDeclaration::new(
        "fixture-corpus",
        "rev-1",
        SourceLicense {
            identifier: "repository-authored-fixture".to_owned(),
            training_permitted: true,
            redistribution_permitted: true,
            commercial_permitted: true,
            retention: None,
            source_reference: "crates/robot-learn/src/retrieval.rs, authored here; no external \
                               corpus is involved and open question C-07 has licensed none"
                .to_owned(),
        },
        CorpusProvenance::Synthetic {
            generator: "robot_learn::retrieval::fixture_declaration".to_owned(),
            profile: target_profile.to_owned(),
            is_target: true,
        },
        ok(CorpusIndex::new(features.clone(), 3)),
    ));
    ok(RetrievalDeclaration::new(
        vec![corpus],
        ok(QueryDeclaration::new(
            QueryKind::StateWindow,
            vec![
                QueryField::Whole(TransitionField::Observation),
                QueryField::Whole(TransitionField::Action),
                QueryField::Whole(TransitionField::RewardTotal),
            ],
        )),
        ok(RetrievalUnitDeclaration::new(
            RetrievalUnit::FixedWindow { length: 4 },
            ok(SchemaRef::new(
                "retrieval.unit",
                "transition",
                TRANSITION_SCHEMA_VERSION,
            )),
        )),
        ok(SimilarityDeclaration::new(
            "declared-field-mean-euclidean",
            "1.0",
            SimilarityMetric::SquaredEuclidean,
            features,
            Alignment::Exact,
        )),
        ok(AdmissionFilterDeclaration::new(vec![
            AdmissionCheck::LicensePermitsTraining,
            ok(AdmissionCheck::embodiment_compatible(target_profile)),
            AdmissionCheck::SchemaConforms,
            AdmissionCheck::HeldOutExcluded,
        ])),
        ok(MixingDeclaration::new(
            MixingRule::FixedFraction {
                retrieved_fraction: 0.25,
            },
            EmptyRetrievalBehavior::TargetOnlyUpdate,
        )),
        RetrievalSchedule::Offline,
    ))
}

/// The capability manifest of the retrieval-augmented learner, for a given
/// declaration.
///
/// Required data is derived from the declaration's own corpus list, so the
/// manifest cannot name a dataset the retriever does not read or omit one it
/// does — which is the cross-field rule
/// `robot_types::capability::CapabilityManifest::validate` enforces.
///
/// # Panics
///
/// Does not panic, for the reason [`fixture_declaration`] gives.
#[must_use]
pub fn retrieval_manifest(declaration: &RetrievalDeclaration) -> CapabilityManifest {
    let requirements = declaration
        .corpora()
        .iter()
        .map(|corpus| {
            ok(DataRequirement::new(
                corpus.name().as_str(),
                ok(SchemaRef::new(
                    "data.schema",
                    "transition",
                    TRANSITION_SCHEMA_VERSION,
                )),
            ))
        })
        .collect();
    CapabilityManifest {
        schema_version: CAPABILITY_MANIFEST_SCHEMA_VERSION,
        method: ok(MethodId::parse(RETRIEVAL_METHOD_ID)),
        version: RETRIEVAL_IMPLEMENTATION_VERSION,
        capabilities: vec![
            // `CorpusRetriever::build`.
            AlgorithmCapability::Initialization,
            // The declared query fields, checked against the learner's schema.
            AlgorithmCapability::ObservationRequirements,
            // `AdmissionCheck::SchemaConforms`, through
            // `TransitionSchema::accepts`.
            AlgorithmCapability::ActionContract,
            // PPO's rollout collection, unchanged by this extension.
            AlgorithmCapability::ExperienceCollection,
            // PPO's update, over the batch `compose_batch` composes.
            AlgorithmCapability::Update,
            // Checkpoint is deliberately absent: `crate::checkpoint` stores
            // the learner's weights, optimizer moments, normalizer and RNG,
            // and knows nothing about a retriever's index or its retrieval
            // generation. A resumed run would therefore resume the learner
            // and rebuild the retriever, which is not the same run, so the
            // capability is not declared and `AcrossResume` is not claimed.
            // Export and evaluation live in other crates, as PPO's manifest
            // records.
        ],
        observation: ok(VectorSchema::new(
            "observation",
            ok(SchemaRef::new(
                "observation",
                "transition.observation",
                TRANSITION_SCHEMA_VERSION,
            )),
            DeclaredWidth::FromEnvironment,
        )),
        action: ok(VectorSchema::new(
            "action",
            ok(SchemaRef::new(
                "action",
                "transition.action",
                TRANSITION_SCHEMA_VERSION,
            )),
            DeclaredWidth::FromEnvironment,
        )),
        data: RequiredData {
            experience: ok(ExperienceSource::collected(
                "robot_sim::env::Environment for the target data, through crate::ppo; the \
                 corpus half is read, not collected",
            )),
            stored: ok(StoredData::required(requirements)),
        },
        feature_gate: ok(FeatureGate::feature(RETRIEVAL_FEATURE)),
        determinism: retrieval_determinism_limits(),
        artifacts: vec![ok(SchemaRef::new(
            "artifacts",
            "transition",
            TRANSITION_SCHEMA_VERSION,
        ))],
        expected_claim: "the Section 9.7.1 elements are declared, none defaulted, and the \
                         admission filter excludes an unlicensed, cross-embodiment, \
                         non-conforming or held-out fragment from the index by construction. \
                         No claim about few-shot performance follows: no corpus is licensed \
                         (open question C-07), no embedding model exists, and the Section \
                         9.7.2 item 4 comparison against target-only and whole-corpus \
                         training at equal budget has not been run."
            .to_owned(),
        retrieval: Some(declaration.clone()),
    }
}

/// What the retriever does and does not claim about reproducibility.
#[must_use]
pub fn retrieval_determinism_limits() -> DeterminismLimits {
    ok(DeterminismLimits::new(vec![
        ok(DeterminismClaim::new(
            DeterminismScope::SameBuildSameDevice,
            true,
            ok(DeterminismEvidence::asserted_by(
                "robot_learn::retrieval::tests::\
                 the_same_corpus_and_query_retrieve_the_same_fragments_twice",
            )),
            "the index is a linear scan over fragments in build order, ties broken by that \
             order; no RNG is consulted anywhere in retrieval, admission or batch planning",
        )),
        ok(DeterminismClaim::new(
            DeterminismScope::AcrossResume,
            false,
            ok(DeterminismEvidence::not_claimed(
                "crate::checkpoint stores no retriever state: not the index, not the admission \
                 ledger and not the retrieval generation, so a resumed run would rebuild the \
                 retriever rather than continue it",
            )),
            "unclaimed, and the manifest does not declare the checkpoint capability either",
        )),
        ok(DeterminismClaim::new(
            DeterminismScope::AcrossBatchShape,
            false,
            ok(DeterminismEvidence::not_claimed(
                "plan_batch's integer counts depend on the batch size by construction — a \
                 declared share of 0.25 draws 2 of 8 and 1 of 4 — so two batch shapes train on \
                 different mixtures and no comparison between them has been run",
            )),
            "unmeasured, and structurally expected to differ: this is a property of the mixing \
             rule, stated rather than papered over",
        )),
        ok(DeterminismClaim::new(
            DeterminismScope::AcrossThreadCounts,
            true,
            ok(DeterminismEvidence::declared(
                "retrieval runs on the calling thread; this module spawns no thread, holds no \
                 shared mutable state and uses no atomics",
            )),
            "structural, not measured: there is no parallel retriever to compare against, and \
             this claim expires the moment one exists",
        )),
        ok(DeterminismClaim::new(
            DeterminismScope::AcrossBuilds,
            false,
            ok(DeterminismEvidence::not_claimed(
                "the feature function sums f64 components in fragment order and no run has been \
                 compared across toolchains or optimization levels",
            )),
            "unmeasured: a result reproduced under one build is not evidence about another",
        )),
        ok(DeterminismClaim::new(
            DeterminismScope::AcrossDevices,
            false,
            ok(DeterminismEvidence::not_claimed(
                "every run so far is on one undesignated development host; open question C-08 \
                 has not named a benchmark host",
            )),
            "unmeasured",
        )),
    ]))
}

/// The feature list [`retrieval_manifest`]'s gate is validated against — this
/// crate's own, from [`crate::capability::DECLARED_FEATURES`].
#[must_use]
pub fn declared_features() -> &'static [&'static str] {
    DECLARED_FEATURES
}

/// Unwraps a constructor's refusal that this module's own literals cannot
/// produce, so a refusal is never discarded silently.
fn ok<T, E: fmt::Debug>(result: Result<T, E>) -> T {
    result.expect("robot-learn's own retrieval literals are well formed")
}

/// Why a retrieval could not be built, answered or composed.
///
/// Distinct from `robot_types::retrieval::RetrievalDeclarationError`, which is
/// about a *declaration*: these are refusals about a corpus, a query or a
/// batch measured against a declaration that is already well formed.
#[derive(Clone, PartialEq, Debug)]
pub enum RetrievalError {
    /// The declaration does not fit the schema the learner trains at.
    Declaration(RetrievalDeclarationError),
    /// The index refused a build or a query.
    Index(IndexError),
    /// A fragment holds no transitions.
    EmptyFragment {
        /// The fragment.
        fragment: FragmentKey,
    },
    /// A fragment is not labelled with the corpus it came from, or its
    /// transitions disagree about it (Section 9.7.2 item 2).
    UnlabelledFragment {
        /// The fragment.
        fragment: FragmentKey,
        /// What was wrong.
        reason: &'static str,
    },
    /// A fragment names a corpus the declaration does not declare.
    UndeclaredCorpus {
        /// The fragment.
        fragment: FragmentKey,
        /// The corpus it claims.
        corpus: String,
    },
    /// A fragment holds more transitions than the declared retrieval unit
    /// permits.
    FragmentTooLong {
        /// The fragment.
        fragment: FragmentKey,
        /// The declared unit.
        unit: &'static str,
        /// The declared bound.
        max: usize,
        /// What the fragment holds.
        found: usize,
    },
    /// The feature function produced a width other than the declared index
    /// dimension.
    FeatureWidthMismatch {
        /// The fragment.
        fragment: FragmentKey,
        /// The declared dimension.
        expected: usize,
        /// What the function produced.
        found: usize,
    },
    /// The declared index dimension is not the number of declared query
    /// fields, so a query could never be in the corpus index's space.
    IndexDimensionDoesNotMatchQuery {
        /// The declared dimension.
        declared: usize,
        /// The declared query's field count.
        fields: usize,
    },
    /// A declared feasibility check has no predicate.
    UnimplementedFeasibilityCheck {
        /// The check's name.
        check: String,
    },
    /// A query reads a component outside a transition's own width.
    QueryComponentOutOfRange {
        /// The vector field.
        field: &'static str,
        /// The index asked for.
        index: usize,
        /// The transition's width.
        width: usize,
    },
    /// A query reads a task-data key a transition does not carry.
    TaskDataKeyMissing {
        /// The key.
        key: String,
        /// The episode whose transition lacks it.
        episode: String,
    },
    /// A query is not the width the index was built at.
    QueryWidthMismatch {
        /// The index's width.
        expected: usize,
        /// The query's width.
        found: usize,
    },
    /// A held-out set was declared with no episodes; the absence of one is
    /// [`HeldOutEpisodes::none`] with its reason.
    EmptyHeldOutSet,
    /// A held-out episode has no identity.
    UnnamedHeldOutEpisode,
    /// A held-out absence was declared without a reason.
    UnexplainedHeldOutAbsence,
    /// A batch of zero samples was asked for.
    ZeroBatch,
    /// Retrieval returned nothing and the declaration refuses the update.
    NothingRetrieved,
    /// The batch is too small for the declared retrieved share to place one
    /// sample under the cap.
    BatchTooSmallForDeclaredMixing {
        /// The batch size.
        batch_size: usize,
        /// The declared share at this update.
        fraction: f64,
    },
    /// The plan asks for more target transitions than were supplied.
    NotEnoughTargetData {
        /// What the plan asks for.
        needed: usize,
        /// What was supplied.
        found: usize,
    },
    /// The plan asks for more retrieved transitions than the ranked fragments
    /// hold.
    NotEnoughRetrievedData {
        /// What the plan asks for.
        needed: usize,
        /// What the fragments hold.
        found: usize,
    },
    /// A ranked key names a fragment this retriever does not hold.
    UnknownFragment {
        /// The key.
        fragment: FragmentKey,
    },
}

impl fmt::Display for RetrievalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Declaration(error) => write!(
                f,
                "the retrieval declaration does not fit the learner's schema: {error}"
            ),
            Self::Index(error) => write!(f, "the retrieval index refused the request: {error}"),
            Self::EmptyFragment { fragment } => {
                write!(f, "fragment {fragment} holds no transitions")
            }
            Self::UnlabelledFragment { fragment, reason } => write!(
                f,
                "fragment {fragment} cannot name what it came from: {reason} (SPECS.md Section \
                 9.7.2 item 2)"
            ),
            Self::UndeclaredCorpus { fragment, corpus } => write!(
                f,
                "fragment {fragment} claims corpus {corpus:?}, which the declaration does not \
                 declare at that index"
            ),
            Self::FragmentTooLong {
                fragment,
                unit,
                max,
                found,
            } => write!(
                f,
                "fragment {fragment} holds {found} transitions and the declared retrieval unit \
                 {unit} permits {max}"
            ),
            Self::FeatureWidthMismatch {
                fragment,
                expected,
                found,
            } => write!(
                f,
                "fragment {fragment} produced {found} features and the index is built at \
                 {expected}"
            ),
            Self::IndexDimensionDoesNotMatchQuery { declared, fields } => write!(
                f,
                "the corpus index is declared at width {declared} and the query declares \
                 {fields} fields, so a query could never be in the index's space"
            ),
            Self::UnimplementedFeasibilityCheck { check } => write!(
                f,
                "the admission filter declares feasibility check {check:?} and no predicate \
                 implements it; a declared check that cannot run would admit what it said it \
                 would reject"
            ),
            Self::QueryComponentOutOfRange {
                field,
                index,
                width,
            } => write!(
                f,
                "the query reads {field} component {index} of a transition whose {field} is \
                 {width} wide"
            ),
            Self::TaskDataKeyMissing { key, episode } => write!(
                f,
                "the query reads task data {key:?}, which a transition of episode {episode:?} \
                 does not carry"
            ),
            Self::QueryWidthMismatch { expected, found } => write!(
                f,
                "the query has width {found} and the index was built at {expected}"
            ),
            Self::EmptyHeldOutSet => f.write_str(
                "a held-out set was declared with no episodes; the absence of one is \
                 HeldOutEpisodes::none with its reason",
            ),
            Self::UnnamedHeldOutEpisode => f.write_str(
                "a held-out episode has no identity, so nothing could be excluded by it",
            ),
            Self::UnexplainedHeldOutAbsence => f.write_str(
                "a held-out absence was declared without a reason (ADR 0036: an absence is a \
                 state with a reason)",
            ),
            Self::ZeroBatch => f.write_str(
                "a batch of zero samples was asked for; a caller that wants nothing should not \
                 plan a batch",
            ),
            Self::NothingRetrieved => f.write_str(
                "retrieval returned nothing and the declaration's empty-retrieval behaviour is \
                 refuse-update",
            ),
            Self::BatchTooSmallForDeclaredMixing {
                batch_size,
                fraction,
            } => write!(
                f,
                "a batch of {batch_size} cannot hold one retrieved sample at the declared share \
                 of {fraction} without exceeding the cap; the declaration would have no effect \
                 at this batch size"
            ),
            Self::NotEnoughTargetData { needed, found } => write!(
                f,
                "the batch plan asks for {needed} target transitions and {found} were supplied"
            ),
            Self::NotEnoughRetrievedData { needed, found } => write!(
                f,
                "the batch plan asks for {needed} retrieved transitions and the ranked fragments \
                 hold {found}"
            ),
            Self::UnknownFragment { fragment } => write!(
                f,
                "ranked key {fragment} names a fragment this retriever does not hold"
            ),
        }
    }
}

impl core::error::Error for RetrievalError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{schema, transition_at};
    use robot_types::capability::CapabilityError;

    const TARGET: &str = "pendulum-fixture/1.0";

    fn corpus_transition(episode: &str, timestep: u32, observation: f64) -> Transition {
        let mut transition = transition_at(timestep);
        transition.episode_id = episode.to_owned();
        transition.observation = vec![observation, observation];
        transition.next_observation = vec![observation, observation];
        transition.action = vec![observation / 2.0];
        transition.origin = TransitionOrigin::ExternalCorpus {
            corpus: "fixture-corpus@rev-1".to_owned(),
            source_episode: episode.to_owned(),
            embodiment: TARGET.to_owned(),
            retrieval_generation: Generation::FIRST,
        };
        transition
    }

    fn fragment(index: u32, episode: &str, observation: f64) -> CorpusFragment {
        CorpusFragment::new(
            FragmentKey {
                corpus: 0,
                fragment: index,
            },
            (0..2)
                .map(|t| corpus_transition(episode, t, observation))
                .collect(),
        )
        .unwrap()
    }

    fn no_held_out() -> HeldOutEpisodes {
        HeldOutEpisodes::none("this fixture corpus has no evaluation split").unwrap()
    }

    fn retriever(
        corpus: Vec<CorpusFragment>,
        held_out: &HeldOutEpisodes,
    ) -> Result<CorpusRetriever, RetrievalError> {
        CorpusRetriever::build(
            fixture_declaration(TARGET),
            corpus,
            &schema(),
            held_out,
            &[],
            Generation(7),
        )
    }

    #[test]
    fn the_fixture_declaration_is_a_complete_section_9_7_1_table() {
        let declaration = fixture_declaration(TARGET);
        assert_eq!(declaration.corpora().len(), 1);
        assert_eq!(declaration.index_dimension(), 3);
        assert_eq!(declaration.query().fields().len(), 3);
        assert_eq!(declaration.schedule(), RetrievalSchedule::Offline);
        assert_eq!(declaration.check_against(&schema()), Ok(()));
        assert!(declaration.every_license_permits_training());
        // The honest class of everything this repository holds.
        assert_eq!(
            declaration.class().fidelity,
            robot_types::retrieval::CorpusFidelity::Synthetic
        );
        assert!(declaration
            .class()
            .cannot_support()
            .contains("about the mechanism"));
    }

    #[test]
    fn the_manifest_validates_against_this_crates_feature_list_and_names_its_gate() {
        let manifest = retrieval_manifest(&fixture_declaration(TARGET));
        assert_eq!(manifest.validate(declared_features()), Ok(()));
        assert_eq!(manifest.method.to_string(), RETRIEVAL_METHOD_ID);
        assert_eq!(
            manifest.feature_gate,
            FeatureGate::feature(RETRIEVAL_FEATURE).unwrap()
        );
        assert!(manifest.retrieval.is_some());
        assert!(!manifest.declares(AlgorithmCapability::Checkpoint));
    }

    #[test]
    fn the_baseline_manifest_is_untouched_by_this_extension() {
        // SPECS.md Section 9.7.2 item 8 and Section 9.6 item 3: the default
        // feature set remains the qualified baseline. With this feature
        // *enabled*, PPO's manifest still declares no retrieval and no gate.
        let ppo = crate::capability::ppo_manifest();
        assert_eq!(ppo.retrieval, None);
        assert_eq!(ppo.feature_gate, FeatureGate::Baseline);
        assert_eq!(ppo.validate(declared_features()), Ok(()));
    }

    #[test]
    fn a_manifest_that_claims_the_baseline_gate_for_retrieval_is_refused() {
        let mut manifest = retrieval_manifest(&fixture_declaration(TARGET));
        manifest.feature_gate = FeatureGate::Baseline;
        let error = manifest.validate(declared_features()).unwrap_err();
        assert!(
            matches!(
                error,
                CapabilityError::IncoherentRetrievalDeclaration { .. }
            ),
            "expected the removability refusal, got {error:?}"
        );
    }

    #[test]
    fn the_nearest_admissible_fragment_is_the_one_retrieved() {
        let retriever = retriever(
            vec![
                fragment(0, "ep-near", 0.0),
                fragment(1, "ep-mid", 1.0),
                fragment(2, "ep-far", 5.0),
            ],
            &no_held_out(),
        )
        .unwrap();
        assert_eq!(retriever.len(), 3);
        assert_eq!(retriever.ledger().admitted(), 3);
        assert_eq!(retriever.ledger().refused(), 0);

        let query = retriever
            .query_from(&[corpus_transition("target", 0, 0.05)])
            .unwrap();
        assert_eq!(query.len(), 3);
        let ranked = retriever.retrieve(&query, 2).unwrap();
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0].0.fragment, 0);
        assert_eq!(ranked[1].0.fragment, 1);
        assert!(ranked[0].1 <= ranked[1].1);
    }

    #[test]
    fn the_same_corpus_and_query_retrieve_the_same_fragments_twice() {
        let corpus = || {
            vec![
                fragment(0, "ep-a", 0.25),
                fragment(1, "ep-b", 0.75),
                fragment(2, "ep-c", 1.25),
            ]
        };
        let query = vec![0.3, 0.15, 0.0];
        let first = retriever(corpus(), &no_held_out())
            .unwrap()
            .retrieve(&query, 3)
            .unwrap();
        let second = retriever(corpus(), &no_held_out())
            .unwrap()
            .retrieve(&query, 3)
            .unwrap();
        assert_eq!(first, second);
    }

    #[test]
    fn a_held_out_episode_cannot_be_retrieved_because_it_is_not_in_the_index() {
        // SPECS.md Section 9.7.2 item 3: excluded by construction, and tested
        // rather than asserted. The held-out fragment is the *nearest* one, so
        // a filter applied after ranking would have returned it.
        let held_out = HeldOutEpisodes::new(vec!["ep-eval".to_owned()]).unwrap();
        let retriever = retriever(
            vec![fragment(0, "ep-eval", 0.0), fragment(1, "ep-train", 2.0)],
            &held_out,
        )
        .unwrap();
        assert_eq!(retriever.len(), 1);
        assert_eq!(retriever.ledger().refused_by("held-out-excluded"), 1);

        let ranked = retriever.retrieve(&[0.0, 0.0, 0.0], 8).unwrap();
        assert_eq!(ranked.len(), 1);
        let only = retriever.fragment(ranked[0].0).unwrap();
        assert_eq!(only.source_episode(), "ep-train");
        for (key, _) in &ranked {
            assert_ne!(
                retriever.fragment(*key).unwrap().source_episode(),
                "ep-eval"
            );
        }
    }

    #[test]
    fn an_unlicensed_corpus_admits_nothing_even_though_it_is_declarable() {
        // C-07: an unaudited licence permits nothing. The declaration records
        // the terms; `license-permits-training` is what refuses.
        let mut declaration_corpora = fixture_declaration(TARGET);
        let unlicensed = CorpusDeclaration::new(
            "fixture-corpus",
            "rev-1",
            SourceLicense::unaudited("c-07-unaudited"),
            CorpusProvenance::Synthetic {
                generator: "tests".to_owned(),
                profile: TARGET.to_owned(),
                is_target: true,
            },
            CorpusIndex::new(
                FeatureSource::structured(FEATURE_FUNCTION, FEATURE_FUNCTION_REVISION).unwrap(),
                3,
            )
            .unwrap(),
        )
        .unwrap();
        assert!(!unlicensed.permits_training());
        declaration_corpora = RetrievalDeclaration::new(
            vec![unlicensed],
            declaration_corpora.query().clone(),
            declaration_corpora.unit().clone(),
            declaration_corpora.similarity().clone(),
            declaration_corpora.admission().clone(),
            declaration_corpora.mixing(),
            declaration_corpora.schedule(),
        )
        .unwrap();

        let retriever = CorpusRetriever::build(
            declaration_corpora,
            vec![fragment(0, "ep-a", 0.0)],
            &schema(),
            &no_held_out(),
            &[],
            Generation::FIRST,
        )
        .unwrap();
        assert!(retriever.is_empty());
        assert_eq!(retriever.ledger().refused_by("license-permits-training"), 1);
        assert_eq!(retriever.retrieve(&[0.0, 0.0, 0.0], 4).unwrap(), Vec::new());
    }

    #[test]
    fn a_fragment_from_another_embodiment_or_a_foreign_schema_is_refused_by_the_named_check() {
        let mut cross = fragment(0, "ep-other-robot", 0.0);
        for transition in &mut cross.transitions {
            if let TransitionOrigin::ExternalCorpus { embodiment, .. } = &mut transition.origin {
                *embodiment = "other-robot/1.0".to_owned();
            }
        }
        let cross_retriever = retriever(vec![cross], &no_held_out()).unwrap();
        assert_eq!(
            cross_retriever.ledger().refused_by("embodiment-compatible"),
            1
        );
        assert!(cross_retriever.is_empty());

        let mut wide = fragment(0, "ep-wide", 0.0);
        for transition in &mut wide.transitions {
            transition.observation.push(1.0);
            transition.observation_validity.push(true);
        }
        let wide_retriever = retriever(vec![wide], &no_held_out()).unwrap();
        assert_eq!(wide_retriever.ledger().refused_by("schema-conforms"), 1);
    }

    #[test]
    fn a_declared_feasibility_check_with_no_predicate_is_refused_by_name() {
        let base = fixture_declaration(TARGET);
        let mut checks = base.admission().checks().to_vec();
        checks.push(
            AdmissionCheck::feasibility(
                "double-support",
                "fragments recorded with no ground contact",
            )
            .unwrap(),
        );
        let declaration = RetrievalDeclaration::new(
            base.corpora().to_vec(),
            base.query().clone(),
            base.unit().clone(),
            base.similarity().clone(),
            AdmissionFilterDeclaration::new(checks).unwrap(),
            base.mixing(),
            base.schedule(),
        )
        .unwrap();

        let error = CorpusRetriever::build(
            declaration.clone(),
            vec![fragment(0, "ep-a", 0.0)],
            &schema(),
            &no_held_out(),
            &[],
            Generation::FIRST,
        )
        .unwrap_err();
        assert_eq!(
            error,
            RetrievalError::UnimplementedFeasibilityCheck {
                check: "double-support".to_owned()
            }
        );

        // With the predicate supplied, it runs and is counted by its own name.
        let refuse_all: &dyn Fn(&CorpusFragment) -> bool = &|_| false;
        let retriever = CorpusRetriever::build(
            declaration,
            vec![fragment(0, "ep-a", 0.0)],
            &schema(),
            &no_held_out(),
            &[FeasibilityPredicate {
                name: "double-support",
                admits: refuse_all,
            }],
            Generation::FIRST,
        )
        .unwrap();
        assert_eq!(
            retriever.ledger().refused_by("feasibility:double-support"),
            1
        );
    }

    #[test]
    fn an_unlabelled_or_disagreeing_fragment_is_refused() {
        let unlabelled = CorpusFragment::new(
            FragmentKey {
                corpus: 0,
                fragment: 0,
            },
            vec![transition_at(0)],
        );
        assert!(matches!(
            unlabelled,
            Err(RetrievalError::UnlabelledFragment { .. })
        ));
        assert!(matches!(
            CorpusFragment::new(
                FragmentKey {
                    corpus: 0,
                    fragment: 0
                },
                Vec::new()
            ),
            Err(RetrievalError::EmptyFragment { .. })
        ));
        let disagreeing = CorpusFragment::new(
            FragmentKey {
                corpus: 0,
                fragment: 0,
            },
            vec![
                corpus_transition("ep-a", 0, 0.0),
                corpus_transition("ep-b", 1, 0.0),
            ],
        );
        assert!(matches!(
            disagreeing,
            Err(RetrievalError::UnlabelledFragment { .. })
        ));
    }

    #[test]
    fn a_fragment_longer_than_the_declared_retrieval_unit_is_refused() {
        let long = CorpusFragment::new(
            FragmentKey {
                corpus: 0,
                fragment: 0,
            },
            (0..5).map(|t| corpus_transition("ep-a", t, 0.0)).collect(),
        )
        .unwrap();
        let error = retriever(vec![long], &no_held_out()).unwrap_err();
        assert!(matches!(
            error,
            RetrievalError::FragmentTooLong {
                max: 4,
                found: 5,
                ..
            }
        ));
    }

    #[test]
    fn a_fragment_naming_an_undeclared_corpus_is_refused() {
        let mut foreign = fragment(0, "ep-a", 0.0);
        for transition in &mut foreign.transitions {
            if let TransitionOrigin::ExternalCorpus { corpus, .. } = &mut transition.origin {
                *corpus = "some-other-corpus@rev-9".to_owned();
            }
        }
        assert!(matches!(
            retriever(vec![foreign], &no_held_out()),
            Err(RetrievalError::UndeclaredCorpus { .. })
        ));

        let mut out_of_range = fragment(0, "ep-a", 0.0);
        out_of_range.key.corpus = 3;
        assert!(matches!(
            retriever(vec![out_of_range], &no_held_out()),
            Err(RetrievalError::UndeclaredCorpus { .. })
        ));
    }

    #[test]
    fn a_query_that_reads_a_missing_task_data_key_is_refused_by_that_key() {
        let query = QueryDeclaration::new(
            QueryKind::Goal,
            vec![QueryField::TaskData("goal_x".to_owned())],
        )
        .unwrap();
        let error = declared_field_means(&query, &[corpus_transition("ep-a", 0, 0.0)]).unwrap_err();
        assert_eq!(
            error,
            RetrievalError::TaskDataKeyMissing {
                key: "goal_x".to_owned(),
                episode: "ep-a".to_owned(),
            }
        );

        let mut carrying = corpus_transition("ep-a", 0, 0.0);
        carrying.task_data.push(("goal_x".to_owned(), 0.5));
        assert_eq!(
            declared_field_means(&query, &[carrying]).unwrap(),
            vec![0.5]
        );
    }

    #[test]
    fn a_query_component_outside_a_transitions_width_is_refused_rather_than_read() {
        let query = QueryDeclaration::new(
            QueryKind::StateWindow,
            vec![QueryField::ObservationComponent(1)],
        )
        .unwrap();
        let mut narrow = corpus_transition("ep-a", 0, 0.0);
        narrow.observation = vec![0.5];
        assert_eq!(
            declared_field_means(&query, &[narrow]).unwrap_err(),
            RetrievalError::QueryComponentOutOfRange {
                field: "observation",
                index: 1,
                width: 1,
            }
        );
    }

    #[test]
    fn a_wrong_width_query_is_refused_and_zero_k_is_refused() {
        let retriever = retriever(vec![fragment(0, "ep-a", 0.0)], &no_held_out()).unwrap();
        assert!(matches!(
            retriever.retrieve(&[0.0, 0.0], 2),
            Err(RetrievalError::QueryWidthMismatch {
                expected: 3,
                found: 2
            })
        ));
        assert_eq!(
            retriever.retrieve(&[0.0, 0.0, 0.0], 0),
            Err(RetrievalError::ZeroBatch)
        );
    }

    #[test]
    fn a_declared_index_width_that_is_not_the_query_field_count_is_refused() {
        let base = fixture_declaration(TARGET);
        let features =
            FeatureSource::structured(FEATURE_FUNCTION, FEATURE_FUNCTION_REVISION).unwrap();
        let wide = CorpusDeclaration::new(
            "fixture-corpus",
            "rev-1",
            base.corpora()[0].license().clone(),
            CorpusProvenance::Synthetic {
                generator: "tests".to_owned(),
                profile: TARGET.to_owned(),
                is_target: true,
            },
            CorpusIndex::new(features, 7).unwrap(),
        )
        .unwrap();
        let declaration = RetrievalDeclaration::new(
            vec![wide],
            base.query().clone(),
            base.unit().clone(),
            base.similarity().clone(),
            base.admission().clone(),
            base.mixing(),
            base.schedule(),
        )
        .unwrap();
        assert_eq!(
            CorpusRetriever::build(
                declaration,
                Vec::new(),
                &schema(),
                &no_held_out(),
                &[],
                Generation::FIRST,
            )
            .unwrap_err(),
            RetrievalError::IndexDimensionDoesNotMatchQuery {
                declared: 7,
                fields: 3
            }
        );
    }

    #[test]
    fn the_declared_mixing_rule_never_lets_retrieved_data_exceed_half_a_batch() {
        let mixing = fixture_declaration(TARGET).mixing();
        for batch_size in 2..64usize {
            let plan = plan_batch(mixing, 0, batch_size, 1000).unwrap();
            assert_eq!(plan.size(), batch_size);
            assert!(
                plan.realized_fraction() <= robot_types::retrieval::MAX_RETRIEVED_FRACTION,
                "batch {batch_size} realized {}",
                plan.realized_fraction()
            );
            assert!(plan.retrieved >= 1, "a declared share must draw something");
        }
        assert_eq!(
            plan_batch(mixing, 0, 8, 1000).unwrap(),
            BatchPlan {
                target: 6,
                retrieved: 2
            }
        );
        // Capped by what retrieval actually returned.
        assert_eq!(
            plan_batch(mixing, 0, 8, 1).unwrap(),
            BatchPlan {
                target: 7,
                retrieved: 1
            }
        );
    }

    #[test]
    fn a_batch_too_small_for_the_declared_share_is_refused_rather_than_rounded_away() {
        let mixing = fixture_declaration(TARGET).mixing();
        assert_eq!(
            plan_batch(mixing, 0, 1, 10),
            Err(RetrievalError::BatchTooSmallForDeclaredMixing {
                batch_size: 1,
                fraction: 0.25,
            })
        );
        assert_eq!(plan_batch(mixing, 0, 0, 10), Err(RetrievalError::ZeroBatch));
    }

    #[test]
    fn an_empty_retrieval_does_what_the_declaration_says_it_does() {
        let target_only = MixingDeclaration::new(
            MixingRule::FixedFraction {
                retrieved_fraction: 0.25,
            },
            EmptyRetrievalBehavior::TargetOnlyUpdate,
        )
        .unwrap();
        assert_eq!(
            plan_batch(target_only, 0, 8, 0).unwrap(),
            BatchPlan {
                target: 8,
                retrieved: 0
            }
        );

        let refuse = MixingDeclaration::new(
            MixingRule::FixedFraction {
                retrieved_fraction: 0.25,
            },
            EmptyRetrievalBehavior::RefuseUpdate,
        )
        .unwrap();
        assert_eq!(
            plan_batch(refuse, 0, 8, 0),
            Err(RetrievalError::NothingRetrieved)
        );
    }

    #[test]
    fn a_composed_batch_names_what_every_retrieved_transition_came_from() {
        // SPECS.md Section 9.7.2 item 2: "A batch whose composition cannot be
        // reconstructed is not a reproducible experiment."
        let retriever = retriever(
            vec![fragment(0, "ep-a", 0.0), fragment(1, "ep-b", 1.0)],
            &no_held_out(),
        )
        .unwrap();
        let ranked = retriever.retrieve(&[0.0, 0.0, 0.0], 2).unwrap();
        let plan = plan_batch(retriever.declaration().mixing(), 0, 8, ranked.len()).unwrap();
        let target: Vec<Transition> = (0..8).map(transition_at).collect();
        let batch = retriever.compose_batch(&target, &ranked, plan).unwrap();

        assert_eq!(batch.len(), 8);
        let retrieved: Vec<&Transition> = batch
            .iter()
            .filter(|t| matches!(t.origin, TransitionOrigin::ExternalCorpus { .. }))
            .collect();
        assert_eq!(retrieved.len(), plan.retrieved);
        for transition in retrieved {
            assert!(transition.origin.is_identified());
            match &transition.origin {
                TransitionOrigin::ExternalCorpus {
                    corpus,
                    source_episode,
                    embodiment,
                    retrieval_generation,
                } => {
                    assert_eq!(corpus, "fixture-corpus@rev-1");
                    assert!(!source_episode.is_empty());
                    assert_eq!(embodiment, TARGET);
                    assert_eq!(*retrieval_generation, Generation(7));
                }
                other => panic!("expected an external-corpus origin, got {other:?}"),
            }
        }
        assert_eq!(
            batch.iter().filter(|t| t.origin.is_on_policy()).count(),
            plan.target
        );
    }

    #[test]
    fn a_plan_asking_for_more_than_was_supplied_is_refused() {
        let retriever = retriever(vec![fragment(0, "ep-a", 0.0)], &no_held_out()).unwrap();
        let ranked = retriever.retrieve(&[0.0, 0.0, 0.0], 1).unwrap();
        assert!(matches!(
            retriever.compose_batch(
                &[transition_at(0)],
                &ranked,
                BatchPlan {
                    target: 4,
                    retrieved: 1
                }
            ),
            Err(RetrievalError::NotEnoughTargetData {
                needed: 4,
                found: 1
            })
        ));
        assert!(matches!(
            retriever.compose_batch(
                &[transition_at(0)],
                &ranked,
                BatchPlan {
                    target: 1,
                    retrieved: 9
                }
            ),
            Err(RetrievalError::NotEnoughRetrievedData { needed: 9, .. })
        ));
        assert!(matches!(
            retriever.compose_batch(
                &[transition_at(0)],
                &[(
                    FragmentKey {
                        corpus: 0,
                        fragment: 99
                    },
                    0.0
                )],
                BatchPlan {
                    target: 1,
                    retrieved: 1
                }
            ),
            Err(RetrievalError::UnknownFragment { .. })
        ));
    }

    #[test]
    fn a_held_out_set_states_its_absence_rather_than_being_empty_by_accident() {
        assert_eq!(
            HeldOutEpisodes::new(Vec::new()),
            Err(RetrievalError::EmptyHeldOutSet)
        );
        assert_eq!(
            HeldOutEpisodes::new(vec![" ".to_owned()]),
            Err(RetrievalError::UnnamedHeldOutEpisode)
        );
        assert_eq!(
            HeldOutEpisodes::none("  "),
            Err(RetrievalError::UnexplainedHeldOutAbsence)
        );
        let declared = no_held_out();
        assert!(declared.episodes().is_empty());
        assert!(declared.absence_reason().is_some());
    }

    #[test]
    fn the_provider_seam_answers_through_dynamic_dispatch_offline() {
        // SPECS.md Section 9.3's experience-retrieval row permits dynamic
        // dispatch offline and nowhere else; this is the offline use.
        let retriever = retriever(vec![fragment(0, "ep-a", 0.0)], &no_held_out()).unwrap();
        let provider: &dyn ExperienceRetrievalProvider = &retriever;
        assert_eq!(provider.declaration().index_dimension(), 3);
        assert_eq!(provider.admission_ledger().admitted(), 1);
        assert_eq!(provider.retrieve(&[0.0, 0.0, 0.0], 1).unwrap().len(), 1);
        assert_eq!(
            provider.admission_ledger().per_corpus(),
            [("fixture-corpus@rev-1".to_owned(), 1)]
        );
    }

    #[test]
    fn every_asserted_determinism_claim_names_a_test_this_module_contains() {
        let source = include_str!("retrieval.rs");
        for claim in retrieval_determinism_limits().claims() {
            let Some(path) = claim.evidence().test() else {
                continue;
            };
            let name = path
                .rsplit("::")
                .next()
                .expect("a test path has a last segment");
            assert!(
                source.contains(&format!("fn {name}(")),
                "determinism claim for {} cites {path}, which this module does not define",
                claim.scope()
            );
        }
    }
}
