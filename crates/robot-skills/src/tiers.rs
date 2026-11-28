//! The three retrieval tiers of SPECS.md Section 10.6, kept as distinct
//! types so they cannot be conflated in code the way the section warns
//! against in prose: "They MUST be distinguished in design, in
//! configuration and in every report, because the published latency
//! numbers for one say nothing about another."
//!
//! | Tier | Type here | Deadline |
//! | --- | --- | --- |
//! | R0 — corpus retrieval | not this crate's concern; SPECS.md §9.7 (`robot-learn`'s offline track) | none |
//! | R1 — between-episode working-set selection | [`WorkingSet`] | completes before mode entry |
//! | R2 — in-loop selection | [`Router`] | the only tier with a deadline |

use core::cell::Cell;
use core::fmt;

use crate::descriptor::SkillId;
use crate::index::{ExactIndex, IndexError};
use robot_types::tier::{CrossingRejection, Generation};
use robot_types::time::{Duration, Timestamp};

/// Why the router refused a routing operation.
///
/// SPECS.md Section 10.2: "Log rejection reasons and routing frequency."
/// `Selector` already counts its *own* reasons
/// ([`crate::selection::Rejection`]); this is the router's half, which was
/// previously a bare `bool` — a caller could see that a switch had failed
/// but not whether the working set was missing, stale or simply did not hold
/// the candidate.
///
/// The stale-generation case reuses `robot-types`'
/// [`CrossingRejection::StaleGeneration`] rather than restating it, because
/// installing a working set *is* a tier crossing (R1 to R2) and the
/// vocabulary for refusing one already exists.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RoutingRejection {
    /// The working set was refused at the R1/R2 boundary.
    Crossing(CrossingRejection),
    /// No working set has been installed, so there is nothing to route
    /// within.
    NoWorkingSet,
    /// The installed working set's index holds no skills.
    EmptyIndex,
    /// The candidate is not resident in the current working set.
    NotResident {
        /// The skill asked for.
        candidate: SkillId,
    },
    /// The working set carries no publication time, so its decision age
    /// cannot be measured. Refused rather than reported as zero: Section
    /// 10.6 item 5 calls a decision whose age is unknown "a stale decision
    /// with better latency, which is not an improvement".
    NoPublicationTime,
}

impl RoutingRejection {
    /// The counter slot this reason occupies.
    #[must_use]
    pub const fn kind(self) -> RejectionKind {
        match self {
            Self::Crossing(CrossingRejection::StaleGeneration { .. }) => {
                RejectionKind::StaleGeneration
            }
            Self::Crossing(_) => RejectionKind::OtherCrossing,
            Self::NoWorkingSet => RejectionKind::NoWorkingSet,
            Self::EmptyIndex => RejectionKind::EmptyIndex,
            Self::NotResident { .. } => RejectionKind::NotResident,
            Self::NoPublicationTime => RejectionKind::NoPublicationTime,
        }
    }
}

impl fmt::Display for RoutingRejection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Crossing(e) => write!(f, "working set refused: {e}"),
            Self::NoWorkingSet => f.write_str("no working set is installed"),
            Self::EmptyIndex => f.write_str("the working set's index is empty"),
            Self::NotResident { candidate } => {
                write!(f, "skill {candidate:?} is not resident in the working set")
            }
            Self::NoPublicationTime => f.write_str(
                "the working set records no publication time, so its age is unmeasurable",
            ),
        }
    }
}

impl core::error::Error for RoutingRejection {}

/// The fixed counter slots of [`RoutingRejection`].
///
/// A C-like enum so the counter table is a fixed-size array indexed by
/// `as usize`, with no allocation and no map on the R2 path — the same shape
/// [`crate::selection::RoutingStats`] already uses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RejectionKind {
    /// A working set no newer than the one applied.
    StaleGeneration = 0,
    /// Any other tier-crossing refusal.
    OtherCrossing = 1,
    /// No working set installed.
    NoWorkingSet = 2,
    /// The index is empty.
    EmptyIndex = 3,
    /// The candidate is not resident.
    NotResident = 4,
    /// The working set's age is unmeasurable.
    NoPublicationTime = 5,
}

/// How many counter slots [`RejectionKind`] has.
pub const ROUTER_REJECTION_KINDS: usize = 6;

/// A snapshot of the router's counters, cheap to copy into a report.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct RouterCounts {
    /// Working sets installed.
    pub installs_accepted: u64,
    /// Working sets refused.
    pub installs_rejected: u64,
    /// Queries that returned at least one candidate.
    pub queries_served: u64,
    /// Queries that returned nothing, for any reason (Section 10.6 item 6
    /// keeps this a non-error: R2 retains the current controller).
    pub queries_empty: u64,
    /// Skill switches applied.
    pub switches_accepted: u64,
    /// Skill switches refused.
    pub switches_rejected: u64,
    /// Refusals by reason, indexed by [`RejectionKind`] as `usize`.
    pub rejections: [u64; ROUTER_REJECTION_KINDS],
}

/// The router's counters, written through `&self` so the `&self` query path
/// can count without taking a lock or a mutable borrow.
///
/// `Cell<u64>` is `std`, allocation-free and not `Sync` — which is correct
/// here: a `Router` is owned by one control loop, and sharing one across
/// threads was never permitted.
#[derive(Debug, Default)]
struct Counters {
    installs_accepted: Cell<u64>,
    installs_rejected: Cell<u64>,
    queries_served: Cell<u64>,
    queries_empty: Cell<u64>,
    switches_accepted: Cell<u64>,
    switches_rejected: Cell<u64>,
    rejections: [Cell<u64>; ROUTER_REJECTION_KINDS],
    last: Cell<Option<RoutingRejection>>,
}

impl Counters {
    fn bump(slot: &Cell<u64>) {
        // Saturating: a counter that has run for long enough to wrap must not
        // start over and claim the path was never taken.
        slot.set(slot.get().saturating_add(1));
    }

    fn reject(&self, reason: RoutingRejection) {
        Self::bump(&self.rejections[reason.kind() as usize]);
        self.last.set(Some(reason));
    }

    fn snapshot(&self) -> RouterCounts {
        let mut rejections = [0u64; ROUTER_REJECTION_KINDS];
        for (slot, out) in self.rejections.iter().zip(&mut rejections) {
            *out = slot.get();
        }
        RouterCounts {
            installs_accepted: self.installs_accepted.get(),
            installs_rejected: self.installs_rejected.get(),
            queries_served: self.queries_served.get(),
            queries_empty: self.queries_empty.get(),
            switches_accepted: self.switches_accepted.get(),
            switches_rejected: self.switches_rejected.get(),
            rejections,
        }
    }
}

/// An immutable, generation-tagged working set published by R1 for R2 to
/// read. SPECS.md Section 10.3: "Switch at a defined control boundary using
/// generation-tagged immutable handles."
pub struct WorkingSet {
    generation: Generation,
    index: ExactIndex,
    resident_skills: Vec<SkillId>,
    published_at: Option<Timestamp>,
}

impl WorkingSet {
    /// Builds a working set. This is the R1 operation: "Offline-equivalent,
    /// outside the control process," per Section 10.6 — it is not called
    /// from R2's own query path.
    #[must_use]
    pub fn new(generation: Generation, index: ExactIndex, resident_skills: Vec<SkillId>) -> Self {
        Self {
            generation,
            index,
            resident_skills,
            published_at: None,
        }
    }

    /// Records when R1 produced this working set, which is what makes a
    /// decision age measurable at R2.
    ///
    /// SPECS.md Section 10.6 item 2: R2 cost "MUST be measured as part of
    /// the policy-path compute duration and reported in the tails of
    /// Section 5, **separately from decision age**". Without a production
    /// time there is no decision age to report, only a compute duration,
    /// and item 5 refuses a cache that has the latter without the former.
    /// Optional because a caller that never reports ages (every current
    /// test) should not be forced to invent a clock.
    #[must_use]
    pub fn published_at(mut self, at: Timestamp) -> Self {
        self.published_at = Some(at);
        self
    }

    /// When R1 produced this working set, if it said.
    #[must_use]
    pub const fn produced_at(&self) -> Option<Timestamp> {
        self.published_at
    }

    /// The generation this working set was published at.
    #[must_use]
    pub const fn generation(&self) -> Generation {
        self.generation
    }

    /// The skills kept resident for this working set (safety/recovery and
    /// active experts, per Section 10.3 — "stay resident").
    #[must_use]
    pub fn resident_skills(&self) -> &[SkillId] {
        &self.resident_skills
    }
}

/// The in-loop router: R2. Holds the current working set and the currently
/// active skill, and answers queries with no file, network, embedding or
/// allocation work, per Section 10.6 item 1.
pub struct Router {
    working_set: Option<WorkingSet>,
    current_skill: Option<SkillId>,
    applied_generation: Generation,
    counters: Counters,
    // The age of the working set at the moment it was installed, when the
    // caller supplied a clock. Kept separately from the working set itself
    // because it is a property of the crossing, not of the handle.
    age_at_install: Option<Duration>,
}

impl Default for Router {
    fn default() -> Self {
        Self::new()
    }
}

impl Router {
    /// A router with no working set yet.
    #[must_use]
    pub fn new() -> Self {
        Self {
            working_set: None,
            current_skill: None,
            applied_generation: Generation::FIRST,
            counters: Counters::default(),
            age_at_install: None,
        }
    }

    /// This router's counters, for a report off the control path.
    ///
    /// SPECS.md Section 10.2's "routing frequency": installs, queries and
    /// switches, each split into accepted and refused, plus refusals by
    /// reason. Reading them copies a fixed-size struct and allocates
    /// nothing.
    #[must_use]
    pub fn counts(&self) -> RouterCounts {
        self.counters.snapshot()
    }

    /// The most recent refusal, if any — the reason the bare `bool` returns
    /// could never carry.
    #[must_use]
    pub fn last_rejection(&self) -> Option<RoutingRejection> {
        self.counters.last.get()
    }

    /// Installs a new working set, if its generation is newer than the one
    /// currently applied (SPECS.md §5.1 item 4: stale-generation rejection).
    ///
    /// Returns whether it was installed.
    ///
    /// Retained in `bool` form for existing callers; [`Self::try_install`]
    /// is the same operation with the reason, and both count.
    pub fn install(&mut self, working_set: WorkingSet) -> bool {
        self.try_install(working_set).is_ok()
    }

    /// Installs a new working set, naming the reason when it is refused.
    ///
    /// # Errors
    ///
    /// [`RoutingRejection::Crossing`] carrying
    /// [`CrossingRejection::StaleGeneration`] when the offered generation is
    /// not newer than the applied one.
    pub fn try_install(&mut self, working_set: WorkingSet) -> Result<(), RoutingRejection> {
        if working_set.generation() <= self.applied_generation && self.working_set.is_some() {
            let reason = RoutingRejection::Crossing(CrossingRejection::StaleGeneration {
                offered: working_set.generation(),
                applied: self.applied_generation,
            });
            Counters::bump(&self.counters.installs_rejected);
            self.counters.reject(reason);
            return Err(reason);
        }
        self.applied_generation = working_set.generation();
        self.working_set = Some(working_set);
        Counters::bump(&self.counters.installs_accepted);
        Ok(())
    }

    /// Installs a working set and records its decision age, refusing one
    /// that is already older than `limit`.
    ///
    /// This is the R1-to-R2 crossing of SPECS.md Section 5.1 item 4 with
    /// the age measured rather than assumed: `now` is the control process's
    /// clock, the working set carries R1's own
    /// [`WorkingSet::published_at`], and the difference is the decision age
    /// Section 10.6 item 2 requires to be reported separately from compute
    /// duration. The age is returned as well as recorded, so a caller can
    /// put it straight into a report.
    ///
    /// # Errors
    ///
    /// [`CrossingRejection::Expired`] when the working set is older than
    /// `limit`, [`CrossingRejection::ClockMismatch`] when `now` and the
    /// publication time are on different clocks,
    /// [`CrossingRejection::StaleGeneration`] as [`Self::try_install`], and
    /// [`RoutingRejection::NoPublicationTime`] when the working set never
    /// recorded one -- an unmeasurable age is refused rather than reported
    /// as zero.
    pub fn try_install_at(
        &mut self,
        working_set: WorkingSet,
        now: Timestamp,
        limit: Duration,
    ) -> Result<Duration, RoutingRejection> {
        let Some(produced_at) = working_set.produced_at() else {
            let reason = RoutingRejection::NoPublicationTime;
            Counters::bump(&self.counters.installs_rejected);
            self.counters.reject(reason);
            return Err(reason);
        };
        let age = match now.since(produced_at) {
            Ok((age, _)) => age,
            Err(_) => {
                let reason = RoutingRejection::Crossing(CrossingRejection::ClockMismatch);
                Counters::bump(&self.counters.installs_rejected);
                self.counters.reject(reason);
                return Err(reason);
            }
        };
        if age > limit {
            let reason = RoutingRejection::Crossing(CrossingRejection::Expired { age, limit });
            Counters::bump(&self.counters.installs_rejected);
            self.counters.reject(reason);
            return Err(reason);
        }
        self.try_install(working_set)?;
        self.age_at_install = Some(age);
        Ok(age)
    }

    /// The age the installed working set had when it was installed.
    #[must_use]
    pub const fn age_at_install(&self) -> Option<Duration> {
        self.age_at_install
    }

    /// The decision age of the working set this router is routing within,
    /// as of `now` -- the number Section 10.6 item 2 wants reported
    /// alongside, and separately from, the R2 compute duration.
    ///
    /// `None` when nothing is installed or R1 recorded no publication time;
    /// an unmeasurable age is absent rather than zero.
    #[must_use]
    pub fn decision_age(&self, now: Timestamp) -> Option<Duration> {
        let produced_at = self.working_set.as_ref()?.produced_at()?;
        now.since(produced_at).ok().map(|(age, _)| age)
    }

    /// The currently active skill, if any.
    #[must_use]
    pub const fn current_skill(&self) -> Option<SkillId> {
        self.current_skill
    }

    /// Queries the resident index for the nearest skills to `features`,
    /// writing into `out` with no allocation.
    ///
    /// Section 10.6 item 6: "Every tier MUST have a defined empty-result
    /// behavior... R2 retains the current controller." Accordingly, an
    /// empty result or a missing working set here is `Ok(0)`, never an
    /// error that would stall a decision — the caller is expected to keep
    /// `current_skill` unchanged when this returns 0.
    /// An empty result still records *why* it was empty, which is the half
    /// of Section 10.2's logging requirement the `Ok(0)` return cannot
    /// carry. The behaviour is unchanged: no working set and an empty index
    /// both stay `Ok(0)`, because item 6 requires R2 to retain the current
    /// controller rather than fail.
    pub fn query_into(
        &self,
        features: &[f64],
        out: &mut [(SkillId, f64)],
    ) -> Result<usize, IndexError> {
        let Some(ws) = &self.working_set else {
            Counters::bump(&self.counters.queries_empty);
            self.counters.reject(RoutingRejection::NoWorkingSet);
            return Ok(0);
        };
        if ws.index.is_empty() {
            Counters::bump(&self.counters.queries_empty);
            self.counters.reject(RoutingRejection::EmptyIndex);
            return Ok(0);
        }
        let written = ws.index.nearest_into(features, out)?;
        if written == 0 {
            Counters::bump(&self.counters.queries_empty);
        } else {
            Counters::bump(&self.counters.queries_served);
        }
        Ok(written)
    }

    /// Switches the active skill, if `candidate` is present in the current
    /// working set's resident skills (SPECS.md §10.3: "No expert may be
    /// activated while its input/output schema or state is incompatible" —
    /// residency is the cheap half of that check this router performs;
    /// schema compatibility is the caller's job at bundle-load time).
    pub fn switch_to(&mut self, candidate: SkillId) -> bool {
        self.try_switch_to(candidate).is_ok()
    }

    /// Switches the active skill, naming the reason when it is refused.
    ///
    /// The two refusals the `bool` form conflates are distinct here: a
    /// router with no working set at all
    /// ([`RoutingRejection::NoWorkingSet`]) is a different operational
    /// failure from a working set that does not hold the candidate
    /// ([`RoutingRejection::NotResident`]) — the first says R1 never
    /// published, the second says it published the wrong set.
    ///
    /// # Errors
    ///
    /// [`RoutingRejection::NoWorkingSet`] or
    /// [`RoutingRejection::NotResident`].
    pub fn try_switch_to(&mut self, candidate: SkillId) -> Result<(), RoutingRejection> {
        let Some(ws) = self.working_set.as_ref() else {
            Counters::bump(&self.counters.switches_rejected);
            self.counters.reject(RoutingRejection::NoWorkingSet);
            return Err(RoutingRejection::NoWorkingSet);
        };
        if !ws.resident_skills().contains(&candidate) {
            let reason = RoutingRejection::NotResident { candidate };
            Counters::bump(&self.counters.switches_rejected);
            self.counters.reject(reason);
            return Err(reason);
        }
        self.current_skill = Some(candidate);
        Counters::bump(&self.counters.switches_accepted);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn working_set(generation: Generation) -> WorkingSet {
        let index =
            ExactIndex::build(1, vec![(SkillId(1), vec![0.0]), (SkillId(2), vec![10.0])]).unwrap();
        WorkingSet::new(generation, index, vec![SkillId(1), SkillId(2)])
    }

    fn at(ns: i64) -> Timestamp {
        Timestamp::sampling(ns, robot_types::time::ClockId::Simulation)
    }

    #[test]
    fn install_records_the_decision_age_and_r2_can_read_it_later() {
        let mut router = Router::new();
        assert_eq!(router.age_at_install(), None);
        assert_eq!(router.decision_age(at(0)), None, "nothing installed");

        let ws = working_set(Generation(2)).published_at(at(0));
        let age = router
            .try_install_at(ws, at(40_000_000), Duration::from_millis(100))
            .unwrap();
        assert_eq!(age, Duration::from_millis(40));
        assert_eq!(router.age_at_install(), Some(Duration::from_millis(40)));

        // The R2 reading is the age *now*, which keeps growing while the
        // same working set stays installed -- the number Section 10.6
        // item 2 wants reported separately from compute duration.
        assert_eq!(
            router.decision_age(at(90_000_000)),
            Some(Duration::from_millis(90))
        );
        assert_eq!(
            router.decision_age(at(500_000_000)),
            Some(Duration::from_millis(500))
        );
    }

    #[test]
    fn a_working_set_older_than_the_limit_is_refused_as_expired() {
        let mut router = Router::new();
        let ws = working_set(Generation(2)).published_at(at(0));
        assert_eq!(
            router.try_install_at(ws, at(250_000_000), Duration::from_millis(100)),
            Err(RoutingRejection::Crossing(CrossingRejection::Expired {
                age: Duration::from_millis(250),
                limit: Duration::from_millis(100),
            }))
        );
        assert_eq!(router.counts().installs_rejected, 1);
        assert_eq!(
            router.counts().rejections[RejectionKind::OtherCrossing as usize],
            1
        );
        assert_eq!(router.age_at_install(), None, "nothing was installed");
        let mut out = [(SkillId(0), 0.0); 1];
        assert_eq!(
            router.query_into(&[0.0], &mut out).unwrap(),
            0,
            "and R2 has no working set to route within"
        );
    }

    #[test]
    fn an_unmeasurable_age_is_refused_rather_than_reported_as_zero() {
        let mut router = Router::new();
        // No publication time: the age is unknown, not zero.
        assert_eq!(
            router.try_install_at(
                working_set(Generation(2)),
                at(0),
                Duration::from_millis(100)
            ),
            Err(RoutingRejection::NoPublicationTime)
        );
        assert_eq!(
            router.counts().rejections[RejectionKind::NoPublicationTime as usize],
            1
        );
        assert_eq!(
            router.last_rejection(),
            Some(RoutingRejection::NoPublicationTime)
        );

        // A publication time on a different clock is also refused, by name.
        let foreign = working_set(Generation(2)).published_at(Timestamp::sampling(
            0,
            robot_types::time::ClockId::Source(3),
        ));
        assert_eq!(
            router.try_install_at(foreign, at(10_000_000), Duration::from_millis(100)),
            Err(RoutingRejection::Crossing(CrossingRejection::ClockMismatch))
        );
        assert_eq!(router.counts().installs_rejected, 2);
        assert!(router.working_set.is_none());
    }

    #[test]
    fn the_timestampless_install_still_works_and_reports_no_age() {
        // `install`/`try_install` are unchanged for callers that do not
        // report ages; they simply have no decision age to offer.
        let mut router = Router::new();
        assert!(router.install(working_set(Generation(3))));
        assert_eq!(router.age_at_install(), None);
        assert_eq!(router.decision_age(at(1_000_000)), None);
        assert_eq!(router.counts().installs_accepted, 1);
    }

    #[test]
    fn every_routing_path_is_counted_by_outcome_and_reason() {
        let mut router = Router::new();
        assert_eq!(router.counts(), RouterCounts::default());
        assert_eq!(router.last_rejection(), None);

        // A query before any working set exists: Ok(0), counted, reason
        // recorded. Section 10.6 item 6 keeps this a non-error.
        let mut out = [(SkillId(0), 0.0); 2];
        assert_eq!(router.query_into(&[0.0], &mut out).unwrap(), 0);
        assert_eq!(router.counts().queries_empty, 1);
        assert_eq!(router.counts().queries_served, 0);
        assert_eq!(
            router.counts().rejections[RejectionKind::NoWorkingSet as usize],
            1
        );
        assert_eq!(
            router.last_rejection(),
            Some(RoutingRejection::NoWorkingSet)
        );

        // A switch with no working set is the same reason, counted
        // separately from the query.
        assert_eq!(
            router.try_switch_to(SkillId(1)),
            Err(RoutingRejection::NoWorkingSet)
        );
        assert_eq!(router.counts().switches_rejected, 1);
        assert_eq!(
            router.counts().rejections[RejectionKind::NoWorkingSet as usize],
            2
        );

        // Install, query, switch: the accepted paths.
        router.try_install(working_set(Generation(2))).unwrap();
        assert_eq!(router.counts().installs_accepted, 1);
        assert_eq!(router.query_into(&[0.0], &mut out).unwrap(), 2);
        assert_eq!(router.counts().queries_served, 1);
        router.try_switch_to(SkillId(1)).unwrap();
        assert_eq!(router.counts().switches_accepted, 1);

        // A stale install carries robot-types' own crossing vocabulary.
        assert_eq!(
            router.try_install(working_set(Generation(1))),
            Err(RoutingRejection::Crossing(
                CrossingRejection::StaleGeneration {
                    offered: Generation(1),
                    applied: Generation(2),
                }
            ))
        );
        assert_eq!(router.counts().installs_rejected, 1);
        assert_eq!(
            router.counts().rejections[RejectionKind::StaleGeneration as usize],
            1
        );

        // A candidate the working set does not hold.
        assert_eq!(
            router.try_switch_to(SkillId(7)),
            Err(RoutingRejection::NotResident {
                candidate: SkillId(7)
            })
        );
        assert_eq!(
            router.counts().rejections[RejectionKind::NotResident as usize],
            1
        );
        assert_eq!(router.counts().switches_rejected, 2);

        // The frequency half of Section 10.2: every path has a tally, and
        // the accepted ones were not disturbed by the refusals.
        let c = router.counts();
        assert_eq!(c.installs_accepted, 1);
        assert_eq!(c.queries_served, 1);
        assert_eq!(c.switches_accepted, 1);
        assert_eq!(c.rejections.iter().sum::<u64>(), 4);
    }

    #[test]
    fn an_empty_index_is_reported_as_its_own_reason() {
        // Distinct from "no working set": R1 published, but published
        // nothing to route within.
        let mut router = Router::new();
        router
            .try_install(WorkingSet::new(
                Generation(1),
                ExactIndex::build(1, Vec::new()).unwrap(),
                Vec::new(),
            ))
            .unwrap();
        let mut out = [(SkillId(0), 0.0); 1];
        assert_eq!(router.query_into(&[0.0], &mut out).unwrap(), 0);
        assert_eq!(router.last_rejection(), Some(RoutingRejection::EmptyIndex));
        assert_eq!(
            router.counts().rejections[RejectionKind::EmptyIndex as usize],
            1
        );
        assert_eq!(
            router.counts().rejections[RejectionKind::NoWorkingSet as usize],
            0
        );
    }

    #[test]
    fn the_bool_forms_agree_with_the_reason_forms_and_also_count() {
        // `install` and `switch_to` are retained for existing callers; they
        // must not be a path that skips the counters.
        let mut router = Router::new();
        assert!(router.install(working_set(Generation(5))));
        assert!(!router.install(working_set(Generation(5))));
        assert!(router.switch_to(SkillId(2)));
        assert!(!router.switch_to(SkillId(42)));
        let c = router.counts();
        assert_eq!(
            (
                c.installs_accepted,
                c.installs_rejected,
                c.switches_accepted,
                c.switches_rejected
            ),
            (1, 1, 1, 1)
        );
    }

    #[test]
    fn repeated_refusals_accumulate_monotonically() {
        // The counters saturate rather than wrap, so a long-running loop
        // cannot make a taken path look untaken. Reaching `u64::MAX` by
        // counting is not testable, so what is asserted here is the
        // observable property: every refusal strictly increases the tally.
        let mut router = Router::new();
        let mut last = 0;
        for _ in 0..1000 {
            let _ = router.try_switch_to(SkillId(1));
            let now = router.counts().switches_rejected;
            assert!(now > last);
            last = now;
        }
        assert_eq!(router.counts().switches_rejected, 1000);
    }

    #[test]
    fn a_stale_generation_is_rejected() {
        let mut router = Router::new();
        assert!(router.install(working_set(Generation(2))));
        assert!(
            !router.install(working_set(Generation(1))),
            "older generation must be rejected"
        );
        assert!(
            !router.install(working_set(Generation(2))),
            "equal generation is not newer"
        );
        assert!(router.install(working_set(Generation(3))));
    }

    #[test]
    fn query_with_no_working_set_degrades_to_empty_rather_than_erroring() {
        let router = Router::new();
        let mut out = [(SkillId(0), 0.0); 2];
        assert_eq!(router.query_into(&[0.0], &mut out).unwrap(), 0);
    }

    #[test]
    fn switching_to_a_nonresident_skill_is_refused() {
        let mut router = Router::new();
        router.install(working_set(Generation(1)));
        assert!(router.switch_to(SkillId(1)));
        assert_eq!(router.current_skill(), Some(SkillId(1)));
        assert!(!router.switch_to(SkillId(99)));
        assert_eq!(
            router.current_skill(),
            Some(SkillId(1)),
            "a refused switch must not change state"
        );
    }
}
