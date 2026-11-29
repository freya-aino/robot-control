//! A proposal: what U2 may produce, and nothing else (SPECS.md Section 9.5
//! item 1).
//!
//! "Assisted sampling MAY propose candidate priors, curricula, randomization
//! ranges, scenario and opponent variations, reward-term candidates and
//! expressive style variations. It MUST NOT select among them, score them,
//! weight them or tune a threshold. Selection is the measurement defined by
//! Sections 9.2, 9.4, 10.5 and 14, unchanged."
//!
//! [`ProposalKind`] is that sentence's list, closed, with nothing added to it.
//! The rest of the module is the second sentence, made structural:
//!
//! 1. **No number is storable.** A [`Proposal`]'s parameters are
//!    `(Name, String)` pairs. A randomization range is proposed as the text a
//!    configuration would carry, so there is no field a score could occupy and
//!    no field a consumer could sort on without parsing text the producer was
//!    never asked to write.
//! 2. **No comparison exists.** Neither [`Proposal`] nor [`ProposalSet`]
//!    implements `PartialOrd`, `Ord`, or any method returning a "best",
//!    "top", "first-choice" or ranked view. `a_proposal_implements_no_ordering`
//!    probes that at compile time, so adding `#[derive(PartialOrd)]` later
//!    fails a test rather than quietly admitting a ranking.
//! 3. **Preference-shaped names are refused by name.** A parameter key or a
//!    subject containing a token from [`SCORE_LIKE_TOKENS`] is
//!    [`ProposalError::ScoreLikeName`], naming the key and the token. A
//!    producer that wants to say "this one is best" has to do it in prose
//!    nothing parses.
//! 4. **Input order is discarded.** [`ProposalSet::new`] stores its members in
//!    a canonical order fixed by kind and subject, so neither the file's order
//!    nor the producer's call order can smuggle a ranking past rules 1 to 3.
//!
//! The [`Proposal::note`] field is prose, and prose can always say anything.
//! That is the point: it is recorded, never parsed, and no consumer branches
//! on it. What this module prevents is a *machine-readable* preference — the
//! kind a learner could act on without a person noticing.

use core::fmt;

use robot_types::ids::{Name, NameError};

/// The record format a proposal set is written in.
pub const FORMAT: &str = "proposal-set/1";

/// What a proposal is a candidate for.
///
/// Exactly the list of SPECS.md Section 9.5 item 1, in its order. The set is
/// closed: a kind outside it is a capability decision under Section 2.3.1
/// item 4, not a new enum variant.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ProposalKind {
    /// A candidate prior for a policy or a distribution over one.
    Prior,
    /// A candidate curriculum: the order and staging of a training sequence.
    Curriculum,
    /// A candidate randomization range for a task parameter.
    RandomizationRange,
    /// A candidate scenario variation.
    Scenario,
    /// A candidate opponent variation.
    Opponent,
    /// A candidate reward term.
    RewardTerm,
    /// A candidate expressive style variation, for Section 12.5.
    ExpressiveStyle,
}

impl ProposalKind {
    /// Every kind, in the order Section 9.5 item 1 names them.
    pub const ALL: [Self; 7] = [
        Self::Prior,
        Self::Curriculum,
        Self::RandomizationRange,
        Self::Scenario,
        Self::Opponent,
        Self::RewardTerm,
        Self::ExpressiveStyle,
    ];

    /// The identifier used in a `proposal-set/1` record.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Prior => "prior",
            Self::Curriculum => "curriculum",
            Self::RandomizationRange => "randomization-range",
            Self::Scenario => "scenario",
            Self::Opponent => "opponent",
            Self::RewardTerm => "reward-term",
            Self::ExpressiveStyle => "expressive-style",
        }
    }

    /// Parses an identifier.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.name() == text)
    }

    /// The crate that consumes a configuration of this kind.
    ///
    /// SPECS.md Section 6 names the three consumers of U2's output —
    /// `robot-learn`, `robot-tasks` and `robot-persona` — and the direction is
    /// the whole point: this crate names them, none of them names this crate.
    /// The string is a record, not a dependency; nothing here links against
    /// any of them.
    #[must_use]
    pub const fn consumer(self) -> &'static str {
        match self {
            Self::Prior | Self::Curriculum | Self::RewardTerm => "robot-learn",
            Self::RandomizationRange | Self::Scenario | Self::Opponent => "robot-tasks",
            Self::ExpressiveStyle => "robot-persona",
        }
    }
}

impl fmt::Display for ProposalKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Name tokens a proposal may not use for a parameter or a subject.
///
/// Four clusters, each from a phrase in SPECS.md Section 9.5 item 1 or the U2
/// row of Section 2.3.1:
///
/// * *score it* — `score`, `rating`, `quality`, `merit`, `fitness`, `loss`,
///   `reward` as an estimate of the candidate rather than a term being
///   proposed (`reward-term` is the kind, `reward` is not a parameter name);
/// * *weight it* — `weight`, `weighting`, `priority`, `confidence`,
///   `likelihood`;
/// * *select among them* — `rank`, `ranking`, `order`, `ordering`, `best`,
///   `worst`, `top`, `winner`, `selected`, `selection`, `chosen`;
/// * *prefer one* — `preference`, `preferred`, `recommended`,
///   `recommendation`.
///
/// Matching is on whole tokens of the name, split on `-`, `_` and `.`, so
/// `init_score` and `scenario-rank` are refused and `scoreboard-zone` — a
/// legitimate part of a boxing scenario under Section 9.8.5 — is not.
pub const SCORE_LIKE_TOKENS: &[&str] = &[
    "score",
    "scores",
    "rating",
    "quality",
    "merit",
    "fitness",
    "loss",
    "reward",
    "weight",
    "weights",
    "weighting",
    "priority",
    "confidence",
    "likelihood",
    "rank",
    "ranking",
    "order",
    "ordering",
    "best",
    "worst",
    "top",
    "winner",
    "selected",
    "selection",
    "chosen",
    "preference",
    "preferred",
    "recommended",
    "recommendation",
];

/// The first [`SCORE_LIKE_TOKENS`] entry `text` uses as a whole token.
///
/// Public because [`crate::sampling::fixture`] applies the same check to a
/// record's keys before it builds anything, so a refusal names the key in the
/// file rather than a field of a half-built value.
#[must_use]
pub fn score_like_token(text: &str) -> Option<&'static str> {
    let lowered = text.to_ascii_lowercase();
    lowered
        .split(['-', '_', '.'])
        .find_map(|token| SCORE_LIKE_TOKENS.iter().copied().find(|&t| t == token))
}

/// One candidate, for one kind, with no way to say how good it is.
///
/// Deliberately *not* `PartialOrd`, `Ord`, `PartialEq`-ordered or `Hash`-keyed
/// by anything but its identity: see the module documentation. `PartialEq` is
/// derived because a round-trip test needs it; equality is not an order.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Proposal {
    kind: ProposalKind,
    subject: Name,
    parameters: Vec<(Name, String)>,
    note: String,
}

impl Proposal {
    /// A candidate of `kind` for `subject`, carrying `parameters` and a prose
    /// `note`.
    ///
    /// # Errors
    ///
    /// * [`ProposalError::MalformedName`] — the subject or a parameter key is
    ///   not a [`Name`].
    /// * [`ProposalError::ScoreLikeName`] — the subject or a parameter key
    ///   reads as a score, weight, rank or preference.
    /// * [`ProposalError::NoParameters`] — a candidate with no parameters
    ///   proposes nothing; an empty list is not an absence state here, it is
    ///   an unfilled record.
    /// * [`ProposalError::DuplicateParameter`] — the same key twice, which
    ///   would leave the later value silently winning.
    /// * [`ProposalError::BlankValue`] — a blank parameter value or note. A
    ///   proposal with no stated reason is not reviewable, and Section 9.5
    ///   item 6 needs the reason to recognise a re-sampled suggestion.
    pub fn new(
        kind: ProposalKind,
        subject: &str,
        parameters: Vec<(String, String)>,
        note: impl Into<String>,
    ) -> Result<Self, ProposalError> {
        let subject = checked_name("subject", subject)?;
        if parameters.is_empty() {
            return Err(ProposalError::NoParameters {
                kind,
                subject: subject.to_string(),
            });
        }
        let mut checked: Vec<(Name, String)> = Vec::with_capacity(parameters.len());
        for (key, value) in parameters {
            let key = checked_name("parameter", &key)?;
            if checked.iter().any(|(earlier, _)| *earlier == key) {
                return Err(ProposalError::DuplicateParameter {
                    key: key.to_string(),
                });
            }
            if value.trim().is_empty() {
                return Err(ProposalError::BlankValue {
                    field: "parameter",
                    key: key.to_string(),
                });
            }
            checked.push((key, value));
        }
        checked.sort_by(|(left, _), (right, _)| left.as_str().cmp(right.as_str()));
        let note = note.into();
        if note.trim().is_empty() {
            return Err(ProposalError::BlankValue {
                field: "note",
                key: subject.to_string(),
            });
        }
        Ok(Self {
            kind,
            subject,
            parameters: checked,
            note,
        })
    }

    /// What this is a candidate for.
    #[must_use]
    pub const fn kind(&self) -> ProposalKind {
        self.kind
    }

    /// What it is a candidate *for*: the parameter, task, style or term name.
    #[must_use]
    pub fn subject(&self) -> &Name {
        &self.subject
    }

    /// The parameters, in key order. Key order, not preference order: the list
    /// is sorted by name so that two records differing only in key order are
    /// the same proposal.
    #[must_use]
    pub fn parameters(&self) -> &[(Name, String)] {
        &self.parameters
    }

    /// One parameter's value.
    #[must_use]
    pub fn parameter(&self, key: &str) -> Option<&str> {
        self.parameters
            .iter()
            .find(|(name, _)| name.as_str() == key)
            .map(|(_, value)| value.as_str())
    }

    /// The prose note. Recorded, never parsed.
    #[must_use]
    pub fn note(&self) -> &str {
        &self.note
    }

    /// The identity two proposals of a set may not share.
    fn identity(&self) -> (&'static str, &str) {
        (self.kind.name(), self.subject.as_str())
    }
}

/// A set of candidates, held in a canonical order.
///
/// There is no `first`, no `best` and no `sort_by`: the only order is the one
/// [`ProposalSet::new`] imposes, by kind and then subject. SPECS.md Section
/// 9.5 item 1 forbids selection, and a producer whose file order survived
/// would be selecting by convention.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ProposalSet {
    proposals: Vec<Proposal>,
}

impl ProposalSet {
    /// A set from candidates in any order.
    ///
    /// # Errors
    ///
    /// * [`ProposalError::EmptySet`] — a set with no candidates.
    /// * [`ProposalError::DuplicateProposal`] — two candidates of the same
    ///   kind for the same subject, which no consumer could tell apart.
    pub fn new(proposals: Vec<Proposal>) -> Result<Self, ProposalError> {
        if proposals.is_empty() {
            return Err(ProposalError::EmptySet);
        }
        for (index, proposal) in proposals.iter().enumerate() {
            if proposals[..index]
                .iter()
                .any(|earlier| earlier.identity() == proposal.identity())
            {
                return Err(ProposalError::DuplicateProposal {
                    kind: proposal.kind,
                    subject: proposal.subject.to_string(),
                });
            }
        }
        let mut proposals = proposals;
        // The canonical order is derived from identity alone. `sort_by` here
        // is not an ordering *of* proposals in any evaluative sense, and
        // `Proposal` implements no comparison that would let a caller do this
        // on any other key.
        proposals.sort_by(|left, right| left.identity().cmp(&right.identity()));
        Ok(Self { proposals })
    }

    /// The candidates, in canonical order.
    #[must_use]
    pub fn proposals(&self) -> &[Proposal] {
        &self.proposals
    }

    /// How many candidates the set holds.
    #[must_use]
    pub fn len(&self) -> usize {
        self.proposals.len()
    }

    /// Whether the set is empty. It never is; [`ProposalSet::new`] refuses
    /// one, and this exists because clippy asks for it beside `len`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.proposals.is_empty()
    }

    /// The candidates of one kind, in canonical order.
    pub fn of_kind(&self, kind: ProposalKind) -> impl Iterator<Item = &Proposal> + '_ {
        self.proposals
            .iter()
            .filter(move |proposal| proposal.kind == kind)
    }

    /// The kinds present, in the order of [`ProposalKind::ALL`].
    #[must_use]
    pub fn kinds(&self) -> Vec<ProposalKind> {
        ProposalKind::ALL
            .into_iter()
            .filter(|kind| self.of_kind(*kind).next().is_some())
            .collect()
    }
}

/// Validates a name and refuses a preference-shaped one.
fn checked_name(field: &'static str, text: &str) -> Result<Name, ProposalError> {
    if let Some(token) = score_like_token(text) {
        return Err(ProposalError::ScoreLikeName {
            field,
            name: text.to_owned(),
            token,
        });
    }
    Name::new(text).map_err(|reason| ProposalError::MalformedName {
        field,
        name: text.to_owned(),
        reason,
    })
}

/// Why a proposal, or a set of them, was refused.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ProposalError {
    /// A subject or parameter key is not a well-formed [`Name`].
    MalformedName {
        /// Which field.
        field: &'static str,
        /// The text supplied.
        name: String,
        /// What was wrong with it.
        reason: NameError,
    },
    /// A subject or parameter key names a score, weight, rank or preference.
    ///
    /// The refusal SPECS.md Section 9.5 item 1 exists for: U2 "MUST NOT select
    /// among them, score them, weight them or tune a threshold", so the field
    /// a score would live in does not exist and the name that would announce
    /// one is refused here.
    ScoreLikeName {
        /// Which field.
        field: &'static str,
        /// The name supplied.
        name: String,
        /// The token that made it a score.
        token: &'static str,
    },
    /// A proposal carried no parameters.
    NoParameters {
        /// Its kind.
        kind: ProposalKind,
        /// Its subject.
        subject: String,
    },
    /// The same parameter key twice.
    DuplicateParameter {
        /// The repeated key.
        key: String,
    },
    /// A required value was blank.
    BlankValue {
        /// Which field.
        field: &'static str,
        /// The key or subject it belongs to.
        key: String,
    },
    /// A set with no candidates.
    EmptySet,
    /// Two candidates of the same kind for the same subject.
    DuplicateProposal {
        /// The kind.
        kind: ProposalKind,
        /// The subject.
        subject: String,
    },
}

impl fmt::Display for ProposalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MalformedName {
                field,
                name,
                reason,
            } => write!(f, "{field} {name:?} is not a usable name: {reason}"),
            Self::ScoreLikeName { field, name, token } => write!(
                f,
                "{field} {name:?} uses the token {token:?}: assisted sampling proposes \
                 candidates and MUST NOT score, weight, rank or prefer them \
                 (SPECS.md Section 9.5 item 1), so there is no field for one and no \
                 name that announces one"
            ),
            Self::NoParameters { kind, subject } => write!(
                f,
                "the {kind} proposal for {subject:?} carries no parameters, so it proposes nothing"
            ),
            Self::DuplicateParameter { key } => {
                write!(f, "parameter {key:?} appears twice in one proposal")
            }
            Self::BlankValue { field, key } => {
                write!(f, "{field} {key:?} was left blank and is required")
            }
            Self::EmptySet => f.write_str("a proposal set with no candidates proposes nothing"),
            Self::DuplicateProposal { kind, subject } => write!(
                f,
                "two {kind} proposals for {subject:?}: a set holds one candidate per subject"
            ),
        }
    }
}

impl core::error::Error for ProposalError {}

#[cfg(test)]
mod tests {
    use super::*;
    use core::marker::PhantomData;

    /// A compile-time probe for "does `T` implement `PartialOrd`?".
    ///
    /// The inherent `impl` wins over the blanket trait `impl` when `T:
    /// PartialOrd`, so `Probe::<T>::ordered()` is `true` exactly when an
    /// ordering exists. This is how `a_proposal_implements_no_ordering`
    /// asserts the *absence* of a capability rather than trusting a derive
    /// list someone may extend.
    struct Probe<T>(PhantomData<T>);

    trait Unordered {
        fn ordered() -> bool {
            false
        }
    }

    impl<T> Unordered for Probe<T> {}

    impl<T: PartialOrd> Probe<T> {
        fn ordered() -> bool {
            true
        }
    }

    fn proposal(kind: ProposalKind, subject: &str) -> Proposal {
        Proposal::new(
            kind,
            subject,
            vec![("low".to_owned(), "0.8".to_owned())],
            "a candidate, measured by nothing here",
        )
        .expect("a well-formed proposal")
    }

    #[test]
    fn a_proposal_implements_no_ordering() {
        assert!(
            !Probe::<Proposal>::ordered(),
            "Proposal implements PartialOrd: a set of candidates can now be ranked, \
             which SPECS.md Section 9.5 item 1 forbids"
        );
        assert!(
            !Probe::<ProposalSet>::ordered(),
            "ProposalSet implements PartialOrd"
        );
        assert!(
            !Probe::<ProposalKind>::ordered(),
            "ProposalKind implements PartialOrd: kinds would acquire a precedence"
        );
        // The probe detects an ordering where one exists, so a `false` above
        // means absence rather than a broken probe.
        assert!(Probe::<u8>::ordered(), "the probe does not detect an order");
    }

    #[test]
    fn a_parameter_named_like_a_score_is_refused_by_name() {
        for key in [
            "score",
            "init_score",
            "scenario-rank",
            "weight",
            "sample.weight",
            "preferred",
            "best",
            "confidence",
        ] {
            let err = Proposal::new(
                ProposalKind::Prior,
                "policy-log-std",
                vec![(key.to_owned(), "0.5".to_owned())],
                "a candidate",
            )
            .expect_err("a score-like parameter is refused");
            match err {
                ProposalError::ScoreLikeName {
                    field, ref name, ..
                } => {
                    assert_eq!(field, "parameter");
                    assert_eq!(name, key);
                }
                other => panic!("{key:?} was refused as {other:?}, not as a score"),
            }
            assert!(err.to_string().contains("Section 9.5 item 1"));
        }
    }

    #[test]
    fn a_subject_named_like_a_selection_is_refused_by_name() {
        let err = Proposal::new(
            ProposalKind::Opponent,
            "best-opponent",
            vec![("snapshot".to_owned(), "iter-400".to_owned())],
            "a candidate",
        )
        .expect_err("a score-like subject is refused");
        assert_eq!(
            err,
            ProposalError::ScoreLikeName {
                field: "subject",
                name: "best-opponent".to_owned(),
                token: "best",
            }
        );
    }

    #[test]
    fn a_parameter_that_merely_contains_a_score_word_is_not_refused() {
        // Whole-token matching: a boxing scenario's scoreboard zone is a
        // scenario parameter, not a score for the proposal.
        let kept = Proposal::new(
            ProposalKind::Scenario,
            "ring-boundary",
            vec![("scoreboard_zone".to_owned(), "north".to_owned())],
            "a candidate zone name",
        )
        .expect("a name that only contains a score word is admissible");
        assert_eq!(kept.parameter("scoreboard_zone"), Some("north"));
    }

    #[test]
    fn a_proposal_with_no_parameters_proposes_nothing() {
        let err = Proposal::new(ProposalKind::Curriculum, "stand-then-push", vec![], "note")
            .expect_err("an empty parameter list is refused");
        assert_eq!(
            err,
            ProposalError::NoParameters {
                kind: ProposalKind::Curriculum,
                subject: "stand-then-push".to_owned(),
            }
        );
    }

    #[test]
    fn a_blank_note_and_a_blank_value_are_both_refused() {
        assert_eq!(
            Proposal::new(
                ProposalKind::Prior,
                "policy-log-std",
                vec![("initial".to_owned(), "   ".to_owned())],
                "note"
            ),
            Err(ProposalError::BlankValue {
                field: "parameter",
                key: "initial".to_owned(),
            })
        );
        assert_eq!(
            Proposal::new(
                ProposalKind::Prior,
                "policy-log-std",
                vec![("initial".to_owned(), "-1.0".to_owned())],
                " "
            ),
            Err(ProposalError::BlankValue {
                field: "note",
                key: "policy-log-std".to_owned(),
            })
        );
    }

    #[test]
    fn a_duplicate_parameter_is_refused_rather_than_overwritten() {
        assert_eq!(
            Proposal::new(
                ProposalKind::RandomizationRange,
                "friction",
                vec![
                    ("low".to_owned(), "0.6".to_owned()),
                    ("low".to_owned(), "0.7".to_owned()),
                ],
                "note"
            ),
            Err(ProposalError::DuplicateParameter {
                key: "low".to_owned(),
            })
        );
    }

    #[test]
    fn a_set_discards_the_order_it_was_given_in() {
        let forward = ProposalSet::new(vec![
            proposal(ProposalKind::Prior, "a-prior"),
            proposal(ProposalKind::Prior, "b-prior"),
            proposal(ProposalKind::Scenario, "a-scenario"),
        ])
        .expect("a well-formed set");
        let reversed = ProposalSet::new(vec![
            proposal(ProposalKind::Scenario, "a-scenario"),
            proposal(ProposalKind::Prior, "b-prior"),
            proposal(ProposalKind::Prior, "a-prior"),
        ])
        .expect("a well-formed set");
        assert_eq!(
            forward, reversed,
            "the producer's order survived, which would let a file rank its candidates"
        );
        assert_eq!(forward.proposals(), reversed.proposals());
    }

    #[test]
    fn an_empty_set_and_a_repeated_subject_are_refused() {
        assert_eq!(ProposalSet::new(vec![]), Err(ProposalError::EmptySet));
        assert_eq!(
            ProposalSet::new(vec![
                proposal(ProposalKind::Opponent, "snapshot-400"),
                proposal(ProposalKind::Opponent, "snapshot-400"),
            ]),
            Err(ProposalError::DuplicateProposal {
                kind: ProposalKind::Opponent,
                subject: "snapshot-400".to_owned(),
            })
        );
    }

    #[test]
    fn every_kind_of_section_9_5_item_1_is_representable_and_names_its_consumer() {
        assert_eq!(ProposalKind::ALL.len(), 7);
        for kind in ProposalKind::ALL {
            assert_eq!(ProposalKind::parse(kind.name()), Some(kind));
            assert!(matches!(
                kind.consumer(),
                "robot-learn" | "robot-tasks" | "robot-persona"
            ));
        }
        assert_eq!(ProposalKind::parse("threshold"), None);
    }

    #[test]
    fn the_set_of_score_like_tokens_has_no_duplicate_and_is_lowercase() {
        let mut sorted: Vec<&str> = SCORE_LIKE_TOKENS.to_vec();
        sorted.sort_unstable();
        let mut deduped = sorted.clone();
        deduped.dedup();
        assert_eq!(sorted, deduped, "a repeated token in SCORE_LIKE_TOKENS");
        for token in SCORE_LIKE_TOKENS {
            assert_eq!(*token, token.to_ascii_lowercase());
            assert_eq!(score_like_token(&token.to_ascii_uppercase()), Some(*token));
        }
    }
}
