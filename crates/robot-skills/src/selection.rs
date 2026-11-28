//! In-loop skill selection (the R2 tier): the state-conditioned feasibility
//! filter and router of SPECS.md Sections 10.1 to 10.4, with the execution
//! state and logging of Section 10.2.
//!
//! [`Selector::decide`] runs at the tactical tier, once per decision, over
//! resident data only and without allocating (Section 10.6 item 1): its
//! candidate buffer, guard table, descriptor table and counters are all
//! sized when the selector is built at R1. Each call does, in order:
//!
//! 1. **Fallback first.** A fall or an emergency override never waits for
//!    retrieval: the configured recovery skill is chosen if it is resident
//!    and its guards pass, preempting any dwell time (Section 10.4:
//!    "Recovery can preempt dwell times"), and otherwise the
//!    [`Decision::Protective`] response is returned. "Guard posture is not
//!    a universal fallback when already falling." A protective decision
//!    also takes the displaced skill *out* of control, clearing
//!    [`ExecutionState::current`] and its standing proposal, so that
//!    skill can only come back through steps 3 to 6 and never by the
//!    `Keep` shortcut in step 5.
//! 2. **Retrieve** the nearest resident candidates. None: keep the current
//!    controller (Section 10.6 item 6).
//! 3. **Out of distribution**: if even the nearest candidate is farther
//!    than the calibrated distance, keep the current controller.
//! 4. **Uncertainty**: if the best two candidates are closer than the
//!    margin and neither is the current skill, the choice is a coin flip;
//!    keep the current controller.
//! 5. **Feasibility, transition and dwell** per candidate: every initiation
//!    guard named by the descriptor must exist in the [`GuardTable`] and
//!    pass on the current [`FeasibilityState`] (an unknown guard fails
//!    closed); the current skill's outgoing transitions must include it; the
//!    current skill must have run its minimum dwell.
//! 6. **Hysteresis**: switch only if the candidate beats the current
//!    skill's own distance by the hysteresis margin.
//!
//! Every rejection is counted by reason and every switch by skill, in fixed
//! arrays ([`RoutingStats`]), which is Section 10.2's "Log rejection
//! reasons and routing frequency". A switch always says how recurrent
//! state is handled ([`RecurrentAction::Reset`]): Section 10.3's "Recurrent
//! state must be reset or transformed by an explicit contract".

use robot_types::ids::Name;

use crate::descriptor::{SkillDescriptor, SkillId};
use crate::tiers::Router;

/// Which feet carry the robot.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stance {
    /// Both feet.
    Double,
    /// Left foot only.
    Left,
    /// Right foot only.
    Right,
    /// Neither (a jump, or a fall).
    Flight,
}

/// What the robot is currently in contact with, which Section 10.1 lists
/// separately from [`Stance`]: stance says which feet are down, contact
/// mode says what the contact *is*.
///
/// A closed set, because a guard switching on it must be exhaustive. An
/// unmeasured contact mode is [`ContactMode::Unknown`] rather than a
/// guess, and the built-in guards refuse on it.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ContactMode {
    /// Feet on the ground and nothing else.
    FeetOnly,
    /// Feet plus a hand, forearm or hip on an external surface.
    FeetAndSupport,
    /// In contact with the opponent (a clinch, a guard touch).
    OpponentContact,
    /// No contact with anything.
    Free,
    /// Not measured. The built-in guards treat this as a missing signal and
    /// refuse, rather than assuming the permissive case.
    #[default]
    Unknown,
}

/// The physical state feasibility is judged on (Section 10.1's "stance,
/// contact mode, joint velocity, available support, reach, actuator health
/// and opponent-relative geometry").
///
/// Every quantity that can go unmeasured is an `Option` or has an explicit
/// unknown variant, and no built-in guard treats absence as permission —
/// Section 10.1's whole point is that "prose asserting that a skill is
/// applicable is not a statement about joint velocity, support or reach",
/// and neither is a missing reading.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct FeasibilityState {
    /// Stance.
    pub stance: Stance,
    /// Largest joint speed fraction of its limit, `[0, 1]`.
    pub joint_speed_fraction: f64,
    /// Whether external support (a wall, a rope) is available.
    pub support_available: bool,
    /// Worst actuator health, `[0, 1]` (thermal and fault margin).
    pub actuator_health: f64,
    /// Distance to the opponent, metres, if one is tracked.
    pub opponent_distance: Option<f64>,
    /// The base is falling.
    pub falling: bool,
    /// What the robot is in contact with.
    pub contact_mode: ContactMode,
    /// Distance to the skill's target as a fraction of the robot's own
    /// reach: `0.0` at the shoulder, `1.0` at full extension, above `1.0`
    /// out of reach. `None` when nothing measured it.
    pub reach_fraction: Option<f64>,
}

impl Default for FeasibilityState {
    /// The maximally *unknown* state: nothing measured, nothing assumed
    /// safe. A caller filling in only the fields it has therefore starts
    /// from a state the built-in guards refuse, not one they wave through.
    fn default() -> Self {
        Self {
            stance: Stance::Flight,
            joint_speed_fraction: 1.0,
            support_available: false,
            actuator_health: 0.0,
            opponent_distance: None,
            falling: false,
            contact_mode: ContactMode::Unknown,
            reach_fraction: None,
        }
    }
}

/// What one guard says about a state.
///
/// Three-valued on purpose. A guard that cannot see the signal it needs is
/// not a guard that passed, and it is not quite the same failure as one
/// that measured the signal and found it unacceptable: the first is a
/// perception or wiring defect, the second is physics. The router refuses
/// both and the log tells them apart
/// ([`Rejection::MissingSignal`] against [`Rejection::Infeasible`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GuardVerdict {
    /// The signal was measured and is acceptable.
    Pass,
    /// The signal was measured and is not acceptable.
    Fail,
    /// The signal this guard needs was not measured.
    Unavailable,
}

impl GuardVerdict {
    /// `Pass` when `ok`, `Fail` otherwise — for a guard over a signal that
    /// is always present.
    #[must_use]
    pub const fn measured(ok: bool) -> Self {
        if ok {
            Self::Pass
        } else {
            Self::Fail
        }
    }
}

/// The outcome of evaluating a descriptor's whole guard list.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum GuardOutcome {
    /// Every guard passed.
    Pass,
    /// A guard measured its signal and refused.
    Failed {
        /// The guard that refused.
        guard: Name,
    },
    /// A guard could not see the signal it needs.
    Unavailable {
        /// The guard that could not evaluate.
        guard: Name,
    },
    /// The descriptor named a guard no code implements.
    Unknown {
        /// The name that is not in the table.
        guard: Name,
    },
}

/// The built-in guards: one per physical signal Section 10.1 lists, each
/// refusing on a missing reading.
///
/// Shipping them here rather than leaving every guard to the caller is what
/// makes "refuse on a missing signal" a property of the code instead of a
/// hope about callers. A caller may still register its own guards; these
/// are the ones whose behaviour this crate tests.
pub mod guards {
    use super::{ContactMode, FeasibilityState, GuardVerdict, Stance};

    /// Both feet down and not falling.
    #[must_use]
    pub fn double_support(s: &FeasibilityState) -> GuardVerdict {
        GuardVerdict::measured(s.stance == Stance::Double && !s.falling)
    }

    /// At least one foot down and not falling.
    #[must_use]
    pub fn any_support(s: &FeasibilityState) -> GuardVerdict {
        GuardVerdict::measured(s.stance != Stance::Flight && !s.falling)
    }

    /// Joints below three quarters of their speed limits.
    #[must_use]
    pub fn joints_unhurried(s: &FeasibilityState) -> GuardVerdict {
        if !s.joint_speed_fraction.is_finite() {
            return GuardVerdict::Unavailable;
        }
        GuardVerdict::measured(s.joint_speed_fraction <= 0.75)
    }

    /// External support available to lean or catch on.
    #[must_use]
    pub fn external_support(s: &FeasibilityState) -> GuardVerdict {
        GuardVerdict::measured(s.support_available)
    }

    /// Actuator health above a half of its margin.
    #[must_use]
    pub fn actuators_healthy(s: &FeasibilityState) -> GuardVerdict {
        if !s.actuator_health.is_finite() {
            return GuardVerdict::Unavailable;
        }
        GuardVerdict::measured(s.actuator_health >= 0.5)
    }

    /// The target is within reach. Refuses when nothing measured reach.
    #[must_use]
    pub fn within_reach(s: &FeasibilityState) -> GuardVerdict {
        match s.reach_fraction {
            Some(f) if f.is_finite() => GuardVerdict::measured(f <= 1.0),
            _ => GuardVerdict::Unavailable,
        }
    }

    /// The opponent is close enough to strike. Refuses when no opponent
    /// distance is tracked: "no reading" is not "in range".
    #[must_use]
    pub fn opponent_in_range(s: &FeasibilityState) -> GuardVerdict {
        match s.opponent_distance {
            Some(d) if d.is_finite() => GuardVerdict::measured(d <= 1.0),
            _ => GuardVerdict::Unavailable,
        }
    }

    /// The opponent is far enough away for a non-contact skill.
    #[must_use]
    pub fn opponent_clear(s: &FeasibilityState) -> GuardVerdict {
        match s.opponent_distance {
            Some(d) if d.is_finite() => GuardVerdict::measured(d > 1.0),
            _ => GuardVerdict::Unavailable,
        }
    }

    /// Feet only, nothing else touching.
    #[must_use]
    pub fn contact_feet_only(s: &FeasibilityState) -> GuardVerdict {
        match s.contact_mode {
            ContactMode::Unknown => GuardVerdict::Unavailable,
            mode => GuardVerdict::measured(mode == ContactMode::FeetOnly),
        }
    }

    /// In contact with the opponent.
    #[must_use]
    pub fn contact_opponent(s: &FeasibilityState) -> GuardVerdict {
        match s.contact_mode {
            ContactMode::Unknown => GuardVerdict::Unavailable,
            mode => GuardVerdict::measured(mode == ContactMode::OpponentContact),
        }
    }
}

/// A named initiation guard.
pub type Guard = fn(&FeasibilityState) -> GuardVerdict;

/// Guard names to predicates, fixed at R1.
#[derive(Clone, Default)]
pub struct GuardTable {
    entries: Vec<(Name, Guard)>,
}

impl GuardTable {
    /// A table over `entries`.
    #[must_use]
    pub fn new(entries: Vec<(Name, Guard)>) -> Self {
        Self { entries }
    }

    /// The table of built-in guards, under the names the
    /// [`guards`] module's functions carry.
    ///
    /// # Panics
    ///
    /// Never: every name here is a valid [`Name`] literal, checked by the
    /// `builtin_names_are_valid` test.
    #[must_use]
    pub fn builtin() -> Self {
        let named: [(&str, Guard); 10] = [
            ("double-support", guards::double_support),
            ("any-support", guards::any_support),
            ("joints-unhurried", guards::joints_unhurried),
            ("external-support", guards::external_support),
            ("actuators-healthy", guards::actuators_healthy),
            ("within-reach", guards::within_reach),
            ("opponent-in-range", guards::opponent_in_range),
            ("opponent-clear", guards::opponent_clear),
            ("contact-feet-only", guards::contact_feet_only),
            ("contact-opponent", guards::contact_opponent),
        ];
        Self::new(
            named
                .into_iter()
                .map(|(n, g)| (Name::new(n).expect("a valid guard-name literal"), g))
                .collect(),
        )
    }

    /// Evaluates every guard in `names`, reporting the first that does not
    /// pass and why.
    ///
    /// Three refusals, deliberately distinguished: a guard that measured
    /// its signal and refused, a guard whose signal was not measured, and a
    /// name no code implements. All three are refusals — a descriptor
    /// naming a check nobody implemented is not feasible, and neither is
    /// one whose check cannot see its input — but they are different
    /// defects and the caller logs them apart.
    #[must_use]
    pub fn evaluate(&self, names: &[Name], state: &FeasibilityState) -> GuardOutcome {
        for name in names {
            let Some((_, guard)) = self.entries.iter().find(|(m, _)| m == name) else {
                return GuardOutcome::Unknown {
                    guard: name.clone(),
                };
            };
            match guard(state) {
                GuardVerdict::Pass => {}
                GuardVerdict::Fail => {
                    return GuardOutcome::Failed {
                        guard: name.clone(),
                    }
                }
                GuardVerdict::Unavailable => {
                    return GuardOutcome::Unavailable {
                        guard: name.clone(),
                    }
                }
            }
        }
        GuardOutcome::Pass
    }

    /// Whether every guard in `names` exists and passes — [`Self::evaluate`]
    /// collapsed to a bool, for a caller that does not log the reason.
    #[must_use]
    pub fn all_pass(&self, names: &[Name], state: &FeasibilityState) -> bool {
        self.evaluate(names, state) == GuardOutcome::Pass
    }
}

/// Why a candidate was not selected.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rejection {
    /// A guard failed or is unknown.
    Infeasible = 0,
    /// The current skill's transition contract does not reach it.
    NoTransition = 1,
    /// The current skill has not run its minimum dwell.
    Dwell = 2,
    /// Not better than the current skill by the hysteresis margin.
    Hysteresis = 3,
    /// Nearest distance beyond the calibrated range.
    OutOfDistribution = 4,
    /// The best two candidates were indistinguishable.
    LowMargin = 5,
    /// The router refused (not resident).
    NotResident = 6,
    /// No descriptor for the retrieved id.
    UnknownSkill = 7,
    /// The query features contained a non-finite value, so no distance to
    /// any candidate is meaningful (and `NaN` would slip past the
    /// out-of-distribution gate, whose comparison is false for it).
    NonFiniteQuery = 8,
    /// The router holds no working set at all, so R1 never published one.
    /// Distinct from [`Self::NotResident`], which means R1 published a set
    /// that does not hold the candidate: the first is a pipeline failure,
    /// the second a working-set composition failure, and counting them in
    /// one slot hides which happened.
    NoWorkingSet = 9,
    /// A guard could not see the signal it needs. Distinct from
    /// [`Self::Infeasible`], which means a guard measured its signal and
    /// refused: this one is a perception or wiring defect, not physics,
    /// and a stack that cannot tell them apart cannot tell a blind robot
    /// from a constrained one.
    MissingSignal = 10,
}

const REJECTIONS: usize = 11;

/// Routing counters, fixed-size.
#[derive(Clone, Debug)]
pub struct RoutingStats {
    /// Rejections, indexed by [`Rejection`] as `usize`.
    pub rejections: [u64; REJECTIONS],
    /// Switches per resident skill, in descriptor order.
    pub switches: Vec<u64>,
    /// Decisions that kept the current controller.
    pub kept: u64,
    /// Decisions that went to recovery or the protective response.
    pub fallbacks: u64,
    /// Protective decisions that took a skill *out* of control.
    ///
    /// Not every fallback displaces one: [`Self::fallbacks`] counts every
    /// entry into the Section 10.4 fallback path, including the ones that
    /// commit the recovery skill and the ones that fire when nothing was
    /// in control to begin with. This counts the ticks on which a running
    /// skill was removed, which is the event that puts a re-arming
    /// decision ahead of the tier.
    pub displacements: u64,
    /// Displaced skills that came back to control by re-qualifying.
    ///
    /// The pair with [`Self::displacements`] is the visible record that
    /// the tier returned to normal operation, and through the gates: a
    /// re-arm is an ordinary [`Decision::Switch`], counted in
    /// [`Self::switches`] as well.
    pub rearms: u64,
}

/// What the recurrent state of the next skill starts from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RecurrentAction {
    /// Zeroed: the only contract implemented.
    Reset,
}

/// A decision.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Decision {
    /// Keep the current controller.
    Keep,
    /// Switch, at the next control boundary.
    Switch {
        /// The new skill.
        to: SkillId,
        /// Recurrent-state handling.
        recurrent: RecurrentAction,
        /// Whether a dwell was preempted by recovery.
        preempted: bool,
    },
    /// No recovery skill is available: the robot-specific protective
    /// response (controlled stop, support seeking) is the caller's to run.
    ///
    /// The selector's own part is to stop naming a current skill: the
    /// displaced one moves to [`ExecutionState::displaced`] and must
    /// re-qualify before it is proposed again.
    Protective,
}

/// Execution state (Section 10.2).
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ExecutionState {
    /// Current skill: the one in control. `None` while the protective
    /// response is what the tier is running, because a skill a protective
    /// decision displaced is not in control and a caller reading this on a
    /// [`Decision::Keep`] must not re-publish it.
    pub current: Option<SkillId>,
    /// When it started, ns.
    pub entered_ns: i64,
    /// The last accepted proposal and its expiry, ns.
    pub last_proposal: Option<(SkillId, i64)>,
    /// An emergency override is active.
    pub emergency_override: bool,
    /// The skill the last protective decision removed from control, kept
    /// as the record of *what* was displaced once [`Self::current`] no
    /// longer names it.
    ///
    /// Read-only as far as the decision goes: it is never consulted as
    /// "what is running", so it cannot restore the skill by itself. It is
    /// cleared when anything is committed.
    pub displaced: Option<SkillId>,
}

/// Selector settings, calibrated per working set.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct SelectorConfig {
    /// Squared feature distance beyond which a query is out of
    /// distribution.
    pub ood_distance: f64,
    /// Smallest gap between the best two squared distances to decide.
    pub min_margin: f64,
    /// How much better (squared distance) a candidate must be than the
    /// current skill.
    pub hysteresis: f64,
    /// Minimum dwell, ns.
    pub min_dwell_ns: i64,
    /// How long an accepted proposal stays valid, ns.
    pub proposal_ttl_ns: i64,
    /// The recovery skill used when falling.
    pub recovery: Option<SkillId>,
}

/// The R2 selector.
pub struct Selector {
    config: SelectorConfig,
    descriptors: Vec<SkillDescriptor>,
    guards: GuardTable,
    buffer: Vec<(SkillId, f64)>,
    /// Execution state.
    pub state: ExecutionState,
    /// Counters.
    pub stats: RoutingStats,
}

impl Selector {
    /// A selector over the resident `descriptors`, considering up to
    /// `candidates` nearest skills per decision. Built at R1.
    #[must_use]
    pub fn new(
        config: SelectorConfig,
        descriptors: Vec<SkillDescriptor>,
        guards: GuardTable,
        candidates: usize,
    ) -> Self {
        let n = descriptors.len();
        Self {
            config,
            descriptors,
            guards,
            buffer: vec![(SkillId(0), 0.0); candidates.max(1)],
            state: ExecutionState {
                current: None,
                entered_ns: 0,
                last_proposal: None,
                emergency_override: false,
                displaced: None,
            },
            stats: RoutingStats {
                rejections: [0; REJECTIONS],
                switches: vec![0; n],
                kept: 0,
                fallbacks: 0,
                displacements: 0,
                rearms: 0,
            },
        }
    }

    fn descriptor(&self, id: SkillId) -> Option<&SkillDescriptor> {
        self.descriptors.iter().find(|d| d.id == id)
    }

    fn reject(&mut self, r: Rejection) {
        self.stats.rejections[r as usize] += 1;
    }

    fn commit(
        &mut self,
        router: &mut Router,
        to: SkillId,
        now_ns: i64,
        preempted: bool,
    ) -> Decision {
        if let Err(reason) = router.try_switch_to(to) {
            // The router's own reason, not a guess: a missing working set
            // and a non-resident candidate are different failures.
            self.reject(match reason {
                crate::tiers::RoutingRejection::NoWorkingSet => Rejection::NoWorkingSet,
                _ => Rejection::NotResident,
            });
            self.stats.kept += 1;
            return Decision::Keep;
        }
        if let Some(i) = self.descriptors.iter().position(|d| d.id == to) {
            self.stats.switches[i] += 1;
        }
        if self.state.displaced == Some(to) {
            // The displaced skill re-qualified: this is the way back, and
            // it went through the gates rather than around them.
            self.stats.rearms += 1;
        }
        self.state.displaced = None;
        self.state.current = Some(to);
        self.state.entered_ns = now_ns;
        self.state.last_proposal = Some((to, now_ns + self.config.proposal_ttl_ns));
        Decision::Switch {
            to,
            recurrent: RecurrentAction::Reset,
            preempted,
        }
    }

    /// The protective response, plus the execution-state change that keeps
    /// re-arming a *checked* decision.
    ///
    /// A protective decision means the displaced skill is not what the
    /// robot is doing any more, so Section 10.2's "current skill" is no
    /// longer it: `current` is cleared and the identity moves to
    /// [`ExecutionState::displaced`], which is a record and never an input
    /// to a decision. Its standing proposal is revoked for the same
    /// reason — a proposal that outlives the situation it was made in is a
    /// stale decision with a timestamp.
    ///
    /// The consequence is the point: with no current skill, the next
    /// decision cannot take the [`Decision::Keep`] shortcut for the
    /// displaced skill, and a caller reading `state.current` on a `Keep`
    /// reads `None` rather than re-publishing it. The skill comes back
    /// only as an ordinary [`Decision::Switch`], having passed the
    /// out-of-distribution gate, the confidence margin and its own
    /// initiation guards on the state as it is *now*, and carrying the
    /// [`RecurrentAction::Reset`] contract an interrupted skill needs
    /// (Section 10.3) — which the `Keep` shortcut never carried. Section
    /// 12.5's rule that expressive or ordinary skills "cannot override
    /// balance recovery" is not satisfied by a skill that merely waits for
    /// the protective tick to end.
    ///
    /// There is no latch to clear, which is why this cannot strand the
    /// tier: the gates that could refuse forever are precisely the ones
    /// that do not apply to a tier with nothing in control — the
    /// transition contract (no descriptor describes entry from the
    /// protective response, and a skill's own outgoing transitions need
    /// not include itself), minimum dwell (nothing is accruing it, and
    /// Section 10.4 lets recovery preempt dwell anyway) and hysteresis
    /// (there is no incumbent distance to beat). What remains is
    /// state-dependent, so it stops refusing when the situation does.
    fn go_protective(&mut self) -> Decision {
        if let Some(displaced) = self.state.current.take() {
            self.state.displaced = Some(displaced);
            self.stats.displacements += 1;
        }
        self.state.last_proposal = None;
        Decision::Protective
    }

    /// The accepted proposal still valid at `now_ns`.
    #[must_use]
    pub fn valid_proposal(&self, now_ns: i64) -> Option<SkillId> {
        self.state
            .last_proposal
            .and_then(|(id, expiry)| (now_ns < expiry).then_some(id))
    }

    /// One decision.
    pub fn decide(
        &mut self,
        router: &mut Router,
        features: &[f64],
        fs: &FeasibilityState,
        now_ns: i64,
    ) -> Decision {
        let dwelling = self.state.current.is_some()
            && now_ns - self.state.entered_ns < self.config.min_dwell_ns;
        if fs.falling || self.state.emergency_override {
            self.stats.fallbacks += 1;
            if let Some(r) = self.config.recovery {
                if self.state.current == Some(r) {
                    return Decision::Keep;
                }
                let ok = self
                    .descriptor(r)
                    .is_some_and(|d| self.guards.all_pass(&d.initiation_guards, fs));
                if ok {
                    // `commit` answers Keep when the router refuses the
                    // switch (recovery not resident). While falling, "keep
                    // the ordinary skill" is not an acceptable translation
                    // of that refusal: fall through to the protective
                    // response, as for a recovery whose guards fail.
                    let d = self.commit(router, r, now_ns, dwelling);
                    if matches!(d, Decision::Keep) {
                        return self.go_protective();
                    }
                    return d;
                }
            }
            return self.go_protective();
        }
        if features.iter().any(|v| !v.is_finite()) {
            self.reject(Rejection::NonFiniteQuery);
            self.stats.kept += 1;
            return Decision::Keep;
        }
        let n = router
            .query_into(features, &mut self.buffer)
            .unwrap_or_default();
        if n == 0 {
            self.stats.kept += 1;
            return Decision::Keep;
        }
        // If even the nearest candidate is out of distribution, no candidate
        // can be in it: the buffer is sorted. This is the early exit; the
        // per-candidate check inside the loop below is the binding one.
        if self.buffer[0].1 > self.config.ood_distance {
            self.reject(Rejection::OutOfDistribution);
            self.stats.kept += 1;
            return Decision::Keep;
        }
        let current = self.state.current;
        if n >= 2
            && self.buffer[1].1 - self.buffer[0].1 < self.config.min_margin
            && current != Some(self.buffer[0].0)
            && current != Some(self.buffer[1].0)
        {
            self.reject(Rejection::LowMargin);
            self.stats.kept += 1;
            return Decision::Keep;
        }
        let current_distance = (0..n)
            .find(|&i| Some(self.buffer[i].0) == current)
            .map_or(f64::INFINITY, |i| self.buffer[i].1);
        for i in 0..n {
            let (id, d) = self.buffer[i];
            if Some(id) == current {
                // The current skill is still the best feasible choice.
                // Reachable only for a skill that *is* in control: a
                // protective decision clears `current`, so a displaced
                // skill is never the `current` this compares against and
                // has to re-qualify like any other candidate.
                self.stats.kept += 1;
                return Decision::Keep;
            }
            // The out-of-distribution gate binds *this* candidate, not just
            // the nearest one. Checking only `buffer[0]` let a candidate far
            // outside the calibrated range be committed whenever the nearer
            // ones were rejected for other reasons -- the gate passed on a
            // skill that was never the one selected.
            if d > self.config.ood_distance {
                self.reject(Rejection::OutOfDistribution);
                continue;
            }
            let Some(desc) = self.descriptor(id) else {
                self.reject(Rejection::UnknownSkill);
                continue;
            };
            match self.guards.evaluate(&desc.initiation_guards, fs) {
                GuardOutcome::Pass => {}
                GuardOutcome::Unavailable { .. } => {
                    self.reject(Rejection::MissingSignal);
                    continue;
                }
                // An unknown guard and a failed guard are both infeasible:
                // a check nobody implemented is not a check that passed.
                GuardOutcome::Failed { .. } | GuardOutcome::Unknown { .. } => {
                    self.reject(Rejection::Infeasible);
                    continue;
                }
            }
            if let Some(c) = current.and_then(|c| self.descriptor(c)) {
                if !c.outgoing_transitions.contains(&id) {
                    self.reject(Rejection::NoTransition);
                    continue;
                }
            }
            if dwelling {
                self.reject(Rejection::Dwell);
                continue;
            }
            if d + self.config.hysteresis > current_distance {
                self.reject(Rejection::Hysteresis);
                continue;
            }
            return self.commit(router, id, now_ns, false);
        }
        self.stats.kept += 1;
        Decision::Keep
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::EmbeddingVersion;
    use crate::index::ExactIndex;
    use crate::tiers::WorkingSet;
    use robot_types::tier::Generation;
    use robot_types::time::Duration;

    fn skill(id: u32, guards: &[&str], next: &[u32]) -> SkillDescriptor {
        SkillDescriptor {
            id: SkillId(id),
            name: Name::new(&format!("s{id}")).unwrap(),
            tags: Vec::new(),
            embedding: vec![0.0],
            embedding_version: EmbeddingVersion(1),
            embodiment_compatibility: vec!["g1".into()],
            initiation_guards: guards.iter().map(|g| Name::new(g).unwrap()).collect(),
            termination_condition: Name::new("done").unwrap(),
            expected_duration: Duration::from_millis(400),
            assumes_ground_contact: true,
            supported_disturbances: Vec::new(),
            inference_memory_bytes: 0,
            outgoing_transitions: next.iter().map(|&n| SkillId(n)).collect(),
        }
    }

    #[test]
    fn a_far_candidate_is_not_committed_because_nearer_ones_were_rejected() {
        // The out-of-distribution gate has to bind the candidate actually
        // selected. The recovery skill sits at distance 49 with no guards,
        // so when every nearer candidate is refused it was previously
        // reachable -- the gate had only ever examined `buffer[0]`.
        let (mut sel, mut router) = setup();
        let nothing_feasible = FeasibilityState {
            stance: Stance::Flight,
            ..standing()
        };
        let decision = sel.decide(&mut router, &[1.0], &nothing_feasible, 10);
        assert_eq!(decision, Decision::Keep, "{decision:?}");
        assert!(
            sel.stats.rejections[Rejection::OutOfDistribution as usize] > 0,
            "the far candidate must be refused as out of distribution"
        );
        assert_eq!(
            sel.state.current, None,
            "and nothing may have been committed"
        );

        // Raising the limit past that distance admits it again, which shows
        // the refusal came from the gate and not from something else in the
        // chain. `ExactIndex` reports *squared* Euclidean distance, so the
        // recovery skill's embedding 49 away sits at 2401.
        let (mut sel, mut router) = setup();
        sel.config.ood_distance = 2500.0;
        let decision = sel.decide(&mut router, &[1.0], &nothing_feasible, 10);
        assert_eq!(
            decision,
            Decision::Switch {
                to: SkillId(9),
                recurrent: RecurrentAction::Reset,
                preempted: false
            },
            "{decision:?}"
        );
    }

    #[test]
    fn builtin_guard_names_are_valid() {
        // `GuardTable::builtin` expects every literal to be a valid Name;
        // this is the test its `# Panics` section points at.
        let table = GuardTable::builtin();
        for name in [
            "double-support",
            "any-support",
            "joints-unhurried",
            "external-support",
            "actuators-healthy",
            "within-reach",
            "opponent-in-range",
            "opponent-clear",
            "contact-feet-only",
            "contact-opponent",
        ] {
            let n = Name::new(name).unwrap();
            assert_ne!(
                table.evaluate(std::slice::from_ref(&n), &standing()),
                GuardOutcome::Unknown { guard: n },
                "{name} must be in the built-in table"
            );
        }
    }

    #[test]
    fn every_builtin_guard_refuses_a_state_that_measured_nothing() {
        // `FeasibilityState::default()` is the maximally unknown state. No
        // built-in guard may pass on it: Section 10.1's signals are
        // permissions, and a missing reading is not one.
        let table = GuardTable::builtin();
        let unknown = FeasibilityState::default();
        for name in [
            "double-support",
            "any-support",
            "actuators-healthy",
            "within-reach",
            "opponent-in-range",
            "opponent-clear",
            "contact-feet-only",
            "contact-opponent",
            "external-support",
        ] {
            let n = Name::new(name).unwrap();
            assert_ne!(
                table.evaluate(&[n], &unknown),
                GuardOutcome::Pass,
                "{name} passed a state that measured nothing"
            );
        }
    }

    #[test]
    fn a_missing_signal_is_unavailable_not_failed() {
        // The distinction the three-valued verdict exists for: the same
        // guard on the same question answers differently depending on
        // whether the signal was read at all.
        let table = GuardTable::builtin();
        let reach = Name::new("within-reach").unwrap();
        let opponent = Name::new("opponent-in-range").unwrap();

        let measured_out_of_reach = FeasibilityState {
            reach_fraction: Some(1.4),
            ..standing()
        };
        assert_eq!(
            table.evaluate(std::slice::from_ref(&reach), &measured_out_of_reach),
            GuardOutcome::Failed {
                guard: reach.clone()
            },
            "a measured 1.4 of reach is physics, not blindness"
        );

        let unmeasured_reach = FeasibilityState {
            reach_fraction: None,
            ..standing()
        };
        assert_eq!(
            table.evaluate(std::slice::from_ref(&reach), &unmeasured_reach),
            GuardOutcome::Unavailable { guard: reach },
        );

        // A NaN reading is unavailable too: it is not a measurement.
        let nan_reach = FeasibilityState {
            reach_fraction: Some(f64::NAN),
            ..standing()
        };
        assert!(matches!(
            table.evaluate(&[Name::new("within-reach").unwrap()], &nan_reach),
            GuardOutcome::Unavailable { .. }
        ));

        let no_opponent = FeasibilityState {
            opponent_distance: None,
            ..standing()
        };
        assert_eq!(
            table.evaluate(std::slice::from_ref(&opponent), &no_opponent),
            GuardOutcome::Unavailable { guard: opponent },
            "no reading is not in range, and not out of range either"
        );
    }

    #[test]
    fn an_unknown_guard_is_its_own_outcome_and_still_refuses() {
        let table = GuardTable::builtin();
        let nobody = Name::new("reads-the-opponents-mind").unwrap();
        assert_eq!(
            table.evaluate(std::slice::from_ref(&nobody), &standing()),
            GuardOutcome::Unknown {
                guard: nobody.clone()
            }
        );
        assert!(
            !table.all_pass(&[nobody], &standing()),
            "a check nobody implemented is not a check that passed"
        );
    }

    #[test]
    fn contact_mode_distinguishes_unknown_from_free() {
        let table = GuardTable::builtin();
        let feet_only = Name::new("contact-feet-only").unwrap();
        let free = FeasibilityState {
            contact_mode: ContactMode::Free,
            ..standing()
        };
        assert_eq!(
            table.evaluate(std::slice::from_ref(&feet_only), &free),
            GuardOutcome::Failed {
                guard: feet_only.clone()
            },
            "measured as airborne: a refusal, not a missing signal"
        );
        let unknown = FeasibilityState {
            contact_mode: ContactMode::Unknown,
            ..standing()
        };
        assert_eq!(
            table.evaluate(std::slice::from_ref(&feet_only), &unknown),
            GuardOutcome::Unavailable { guard: feet_only }
        );
        assert_eq!(
            ContactMode::default(),
            ContactMode::Unknown,
            "the default must be the unknown case, never a permissive one"
        );
    }

    #[test]
    fn the_selector_logs_a_missing_signal_apart_from_infeasibility() {
        // Both refuse the switch; the log has to say which happened,
        // because one is a perception defect and the other is physics.
        let (mut sel, mut router) = setup();
        let blind = FeasibilityState {
            opponent_distance: None,
            ..standing()
        };
        // Skill 2 needs `in_range`, which cannot see its signal, so that
        // candidate is dropped -- and the decision carries on to skill 1,
        // whose guards *are* satisfiable. A blind signal eliminates the
        // candidate that depends on it, not the whole decision.
        assert_eq!(
            sel.decide(&mut router, &[1.0], &blind, 10),
            Decision::Switch {
                to: SkillId(1),
                recurrent: RecurrentAction::Reset,
                preempted: false
            }
        );
        assert!(
            sel.stats.rejections[Rejection::MissingSignal as usize] > 0,
            "a guard that could not see its signal must be logged as such"
        );
        assert_eq!(
            sel.stats.rejections[Rejection::Infeasible as usize],
            0,
            "and must not be logged as measured infeasibility"
        );

        let (mut sel, mut router) = setup();
        let out_of_stance = FeasibilityState {
            stance: Stance::Left,
            ..standing()
        };
        // Every guarded skill is infeasible, and the only unguarded one
        // (the recovery skill at distance 49) is far outside the calibrated
        // range, so nothing is committed. Before the per-candidate
        // out-of-distribution check this switched to that skill, because
        // the gate had only ever looked at the nearest candidate.
        assert_eq!(
            sel.decide(&mut router, &[1.0], &out_of_stance, 10),
            Decision::Keep
        );
        assert!(sel.stats.rejections[Rejection::Infeasible as usize] > 0);
        assert!(sel.stats.rejections[Rejection::OutOfDistribution as usize] > 0);
        assert_eq!(sel.stats.rejections[Rejection::MissingSignal as usize], 0);
    }

    fn double_stance(s: &FeasibilityState) -> GuardVerdict {
        GuardVerdict::measured(s.stance == Stance::Double)
    }

    /// Deliberately written the fail-closed way: a missing opponent
    /// distance is `Unavailable`, not `Fail` and certainly not `Pass`.
    fn in_range(s: &FeasibilityState) -> GuardVerdict {
        match s.opponent_distance {
            Some(d) => GuardVerdict::measured(d < 1.0),
            None => GuardVerdict::Unavailable,
        }
    }

    fn standing() -> FeasibilityState {
        FeasibilityState {
            stance: Stance::Double,
            joint_speed_fraction: 0.1,
            support_available: false,
            actuator_health: 1.0,
            opponent_distance: Some(0.8),
            falling: false,
            contact_mode: ContactMode::FeetOnly,
            reach_fraction: Some(0.5),
        }
    }

    /// guard (1) at feature 0, jab (2) at 1, hook (3) at 1.2, recovery (9)
    /// at 50.
    fn setup() -> (Selector, Router) {
        let skills = vec![
            skill(1, &["double_stance"], &[2, 3, 9]),
            skill(2, &["double_stance", "in_range"], &[1, 9]),
            skill(
                3,
                &["double_stance", "in_range", "unimplemented_check"],
                &[1, 9],
            ),
            skill(9, &[], &[1]),
        ];
        let index = ExactIndex::build(
            1,
            vec![
                (SkillId(1), vec![0.0]),
                (SkillId(2), vec![1.0]),
                (SkillId(3), vec![1.2]),
                (SkillId(9), vec![50.0]),
            ],
        )
        .unwrap();
        let mut router = Router::new();
        assert!(router.install(WorkingSet::new(
            Generation(2),
            index,
            vec![SkillId(1), SkillId(2), SkillId(3), SkillId(9)]
        )));
        let guards = GuardTable::new(vec![
            (Name::new("double_stance").unwrap(), double_stance as Guard),
            (Name::new("in_range").unwrap(), in_range as Guard),
        ]);
        let config = SelectorConfig {
            ood_distance: 4.0,
            min_margin: 0.01,
            hysteresis: 0.1,
            min_dwell_ns: 200_000_000,
            proposal_ttl_ns: 100_000_000,
            recovery: Some(SkillId(9)),
        };
        (Selector::new(config, skills, guards, 4), router)
    }

    #[test]
    fn a_feasible_reachable_candidate_is_switched_to_with_a_reset_contract() {
        let (mut sel, mut router) = setup();
        let d = sel.decide(&mut router, &[0.0], &standing(), 0);
        assert_eq!(
            d,
            Decision::Switch {
                to: SkillId(1),
                recurrent: RecurrentAction::Reset,
                preempted: false
            }
        );
        // Near the jab after the dwell: switch to it.
        let d = sel.decide(&mut router, &[0.9], &standing(), 300_000_000);
        assert_eq!(
            d,
            Decision::Switch {
                to: SkillId(2),
                recurrent: RecurrentAction::Reset,
                preempted: false
            }
        );
        assert_eq!(router.current_skill(), Some(SkillId(2)));
        assert_eq!(sel.valid_proposal(350_000_000), Some(SkillId(2)));
        assert_eq!(sel.valid_proposal(500_000_000), None);
    }

    #[test]
    fn dwell_out_of_distribution_and_unknown_guards_keep_the_current_skill() {
        let (mut sel, mut router) = setup();
        sel.decide(&mut router, &[0.0], &standing(), 0);
        assert_eq!(
            sel.decide(&mut router, &[0.9], &standing(), 50_000_000),
            Decision::Keep
        );
        assert!(sel.stats.rejections[Rejection::Dwell as usize] > 0);
        assert_eq!(
            sel.decide(&mut router, &[30.0], &standing(), 900_000_000),
            Decision::Keep
        );
        assert!(sel.stats.rejections[Rejection::OutOfDistribution as usize] > 0);
        // Nearest to the hook, whose guard list names an unimplemented
        // check: it is infeasible, and the jab is chosen instead.
        let d = sel.decide(&mut router, &[1.2], &standing(), 900_000_000);
        assert_eq!(
            d,
            Decision::Switch {
                to: SkillId(2),
                recurrent: RecurrentAction::Reset,
                preempted: false
            }
        );
        assert!(sel.stats.rejections[Rejection::Infeasible as usize] > 0);
    }

    #[test]
    fn falling_preempts_dwell_for_recovery_or_goes_protective() {
        let (mut sel, mut router) = setup();
        sel.decide(&mut router, &[0.0], &standing(), 0);
        let falling = FeasibilityState {
            falling: true,
            stance: Stance::Flight,
            ..standing()
        };
        let d = sel.decide(&mut router, &[0.0], &falling, 10);
        assert_eq!(
            d,
            Decision::Switch {
                to: SkillId(9),
                recurrent: RecurrentAction::Reset,
                preempted: true
            }
        );
        let (mut sel2, mut router2) = setup();
        sel2.config.recovery = None;
        assert_eq!(
            sel2.decide(&mut router2, &[0.0], &falling, 10),
            Decision::Protective
        );
        assert_eq!(sel2.stats.fallbacks, 1);
    }

    #[test]
    fn an_empty_router_keeps_the_current_controller() {
        let (mut sel, _) = setup();
        let mut empty = Router::new();
        assert_eq!(
            sel.decide(&mut empty, &[0.0], &standing(), 0),
            Decision::Keep
        );
    }

    #[test]
    fn falling_with_a_non_resident_recovery_goes_protective() {
        // The recovery skill is configured and its (empty) guard list
        // passes, but the router refuses the switch. The ordinary skill
        // must not keep running during a fall: the decision falls through
        // to Protective. Both of the router's refusals are exercised,
        // because they are different operational failures and the log now
        // tells them apart.
        let falling = FeasibilityState {
            falling: true,
            stance: Stance::Flight,
            ..standing()
        };

        // 1. No working set at all: R1 never published.
        let (mut sel, _) = setup();
        let mut empty = Router::new();
        assert_eq!(
            sel.decide(&mut empty, &[0.0], &falling, 10),
            Decision::Protective
        );
        assert_eq!(sel.stats.fallbacks, 1);
        assert_eq!(sel.stats.rejections[Rejection::NoWorkingSet as usize], 1);
        assert_eq!(
            sel.stats.rejections[Rejection::NotResident as usize],
            0,
            "a missing working set must not be logged as a composition failure"
        );
        assert_eq!(
            empty.last_rejection(),
            Some(crate::tiers::RoutingRejection::NoWorkingSet)
        );

        // 2. A working set that simply does not hold the recovery skill.
        let (mut sel, _) = setup();
        let mut partial = Router::new();
        assert!(partial.install(WorkingSet::new(
            Generation(2),
            ExactIndex::build(1, vec![(SkillId(99), vec![0.0])]).unwrap(),
            vec![SkillId(99)],
        )));
        assert_eq!(
            sel.decide(&mut partial, &[0.0], &falling, 10),
            Decision::Protective
        );
        assert_eq!(sel.stats.fallbacks, 1);
        assert!(sel.stats.rejections[Rejection::NotResident as usize] > 0);
        assert_eq!(sel.stats.rejections[Rejection::NoWorkingSet as usize], 0);
        assert!(matches!(
            partial.last_rejection(),
            Some(crate::tiers::RoutingRejection::NotResident { .. })
        ));
    }

    #[test]
    fn a_non_finite_query_keeps_and_counts_instead_of_panicking() {
        // NaN distances would both panic the former partial_cmp sort and
        // slip past the out-of-distribution gate (NaN > limit is false).
        let (mut sel, mut router) = setup();
        assert_eq!(
            sel.decide(&mut router, &[f64::NAN], &standing(), 0),
            Decision::Keep
        );
        assert_eq!(sel.stats.rejections[Rejection::NonFiniteQuery as usize], 1);
    }

    #[test]
    fn a_skill_displaced_by_a_protective_decision_does_not_return_unchecked() {
        // Checklist item 10.4.3, the R2 half. On a protective tick the
        // selector used to leave `state.current` pointing at the skill the
        // protective decision displaced, so the next decision took the
        // `Keep` shortcut -- re-arming that skill with no guard,
        // transition, dwell, hysteresis, out-of-distribution or margin
        // check having been re-run since the situation that triggered the
        // protective response.
        let (mut sel, mut router) = setup();
        sel.config.recovery = None;
        assert_eq!(
            sel.decide(&mut router, &[0.0], &standing(), 0),
            Decision::Switch {
                to: SkillId(1),
                recurrent: RecurrentAction::Reset,
                preempted: false
            }
        );
        let falling = FeasibilityState {
            falling: true,
            stance: Stance::Flight,
            ..standing()
        };
        assert_eq!(
            sel.decide(&mut router, &[0.0], &falling, 10),
            Decision::Protective
        );
        assert_eq!(
            sel.state.current, None,
            "a protective decision takes the displaced skill out of control"
        );
        assert_eq!(
            sel.state.displaced,
            Some(SkillId(1)),
            "and says which skill it displaced"
        );
        assert_eq!(
            sel.valid_proposal(10),
            None,
            "and revokes its standing proposal"
        );
        assert_eq!(sel.stats.displacements, 1);
        assert_eq!(sel.stats.rearms, 0);
        assert_eq!(
            sel.stats.fallbacks, 1,
            "the displacement is counted apart from the fallback it came with"
        );

        // The next tick, no longer falling, with skill 1 still the nearest
        // candidate but its stance guard now failing. Every guarded
        // candidate (1, 2, 3) is infeasible and the unguarded recovery
        // skill is out of distribution, so nothing may be published.
        let left = FeasibilityState {
            stance: Stance::Left,
            ..standing()
        };
        let d = sel.decide(&mut router, &[0.0], &left, 500_000_000);
        assert_eq!(d, Decision::Keep, "{d:?}");
        assert_eq!(
            sel.stats.rejections[Rejection::Infeasible as usize],
            3,
            "the displaced skill must face the guards again, not the Keep shortcut"
        );
        assert_eq!(
            sel.state.current, None,
            "and an infeasible displaced skill must not be back in control"
        );
        assert_eq!(
            sel.stats.rearms, 0,
            "it did not re-qualify, so it did not re-arm"
        );
        assert_eq!(
            sel.stats.displacements, 1,
            "and a refused re-arm is not a second displacement"
        );
    }

    #[test]
    fn a_displaced_skill_returns_only_through_the_gates_a_switch_would_face() {
        // The way back, and the reason it cannot lock up: re-arming is an
        // ordinary `Switch` decision, so the first tick on which the skill
        // re-qualifies returns it to control -- carrying the
        // `RecurrentAction::Reset` contract an interrupted skill needs
        // (Section 10.3), which the `Keep` shortcut never carried.
        let (mut sel, mut router) = setup();
        sel.config.recovery = None;
        sel.decide(&mut router, &[0.0], &standing(), 0);
        let falling = FeasibilityState {
            falling: true,
            stance: Stance::Flight,
            ..standing()
        };
        assert_eq!(
            sel.decide(&mut router, &[0.0], &falling, 10),
            Decision::Protective
        );
        // One refused tick first: the refusal is not a latch.
        let left = FeasibilityState {
            stance: Stance::Left,
            ..standing()
        };
        assert_eq!(
            sel.decide(&mut router, &[0.0], &left, 500_000_000),
            Decision::Keep
        );
        let d = sel.decide(&mut router, &[0.0], &standing(), 600_000_000);
        assert_eq!(
            d,
            Decision::Switch {
                to: SkillId(1),
                recurrent: RecurrentAction::Reset,
                preempted: false
            },
            "{d:?}"
        );
        assert_eq!(sel.state.current, Some(SkillId(1)));
        assert_eq!(
            sel.state.displaced, None,
            "the record is cleared once the skill is back in control"
        );
        assert_eq!(sel.stats.displacements, 1);
        assert_eq!(sel.stats.rearms, 1);
        // Section 10.4's transition contract would have locked this tier
        // out permanently had the displaced skill stayed `current`: skill
        // 1's outgoing transitions are 2, 3 and 9, so a self-transition
        // is not in the contract and no `Switch` back to it could ever be
        // committed. That is why the mechanism clears `current` rather
        // than latching it.
        assert!(!sel
            .descriptor(SkillId(1))
            .unwrap()
            .outgoing_transitions
            .contains(&SkillId(1)));
    }

    /// Section 10.2 clauses 2 and 3, in one fixture and both directions
    /// (`docs/decisions/0033-tenure-is-not-a-credential.md`, whose first
    /// implementable unit this is).
    ///
    /// Clause 2: an in-control skill "MUST NOT be unseated solely because
    /// the out-of-distribution distance of this tick's query, or the
    /// separation of this tick's two best candidates, crosses a declared
    /// threshold". Clause 3: tenure is a fact about the present tick, so
    /// once control is interrupted the way back is a fresh decision with
    /// "no grace period and no credit for having been in control".
    ///
    /// Retention is produced here by statement order inside
    /// [`Selector::decide`] — the `Some(id) == current` arm precedes that
    /// candidate's own out-of-distribution test — so the counters are
    /// asserted, not only the [`Decision`]: a refactor that hoisted the
    /// per-candidate gate above the `current` arm would still answer
    /// `Keep`, but it would answer it by refusing the incumbent as out of
    /// distribution and falling out of the loop, which is clause 2's
    /// opposite reached through the same variant. All three retention
    /// paths of the one implementation are exercised, because a change to
    /// one of them would silently change the others.
    ///
    /// The fixture sets thresholds only to *construct* these situations.
    /// Neither `ood_distance` nor `min_margin` has a calibration record,
    /// and nothing here asserts that any value of either is correct.
    #[test]
    fn an_in_control_skill_is_retained_across_both_gates_but_a_displaced_one_must_requalify() {
        let (mut sel, mut router) = setup();
        assert_eq!(
            sel.decide(&mut router, &[0.0], &standing(), 0),
            Decision::Switch {
                to: SkillId(1),
                recurrent: RecurrentAction::Reset,
                preempted: false
            },
            "the fixture starts with skill 1 in control"
        );

        // Path 2: the in-control skill sits at `buffer[i>0]`, beyond
        // `ood_distance`, and the loop answers `Keep` for it before
        // reaching that candidate's own threshold test. The nearer
        // candidates (3 then 2) both need an opponent distance nothing
        // measured, so the loop reaches the incumbent.
        let blind = FeasibilityState {
            opponent_distance: None,
            ..standing()
        };
        let d = sel.decide(&mut router, &[2.5], &blind, 500_000_000);
        assert_eq!(d, Decision::Keep, "{d:?}");
        let incumbent_distance = sel
            .buffer
            .iter()
            .find(|(id, _)| *id == SkillId(1))
            .expect("the in-control skill is among the retrieved candidates")
            .1;
        assert!(
            incumbent_distance > sel.config.ood_distance,
            "the fixture must put the in-control skill beyond the threshold: \
             {incumbent_distance} against {}",
            sel.config.ood_distance
        );
        assert!(
            sel.buffer[0].1 <= sel.config.ood_distance,
            "and the nearest candidate inside it, so the early exit is not what answered"
        );
        assert_eq!(
            sel.state.current,
            Some(SkillId(1)),
            "an in-control skill is retained across the out-of-distribution gate"
        );
        assert_eq!(sel.stats.kept, 1, "it was kept");
        assert_eq!(
            sel.stats.rejections[Rejection::OutOfDistribution as usize],
            0,
            "and kept as the current controller, not refused as out of distribution"
        );
        assert_eq!(
            sel.stats.rejections[Rejection::MissingSignal as usize],
            2,
            "the two nearer candidates were the ones refused"
        );
        assert_eq!(sel.stats.switches[0], 1, "and nothing switched");

        // Path 1: the nearest candidate is beyond the threshold too, so the
        // early exit answers. Same retention, different statement.
        let d = sel.decide(&mut router, &[30.0], &standing(), 600_000_000);
        assert_eq!(d, Decision::Keep, "{d:?}");
        assert!(
            sel.buffer[0].1 > sel.config.ood_distance,
            "the fixture must put even the nearest candidate beyond the threshold"
        );
        assert_eq!(sel.state.current, Some(SkillId(1)));
        assert_eq!(sel.stats.kept, 2);
        assert_eq!(
            sel.stats.rejections[Rejection::OutOfDistribution as usize],
            1,
            "the early exit logs the refusal of the candidates, not of the incumbent"
        );
        assert_eq!(sel.stats.switches[0], 1);

        // Hand control to skill 2, which sits next to skill 3: a query
        // between them makes the two best candidates indistinguishable.
        let d = sel.decide(&mut router, &[1.0], &standing(), 700_000_000);
        assert_eq!(
            d,
            Decision::Switch {
                to: SkillId(2),
                recurrent: RecurrentAction::Reset,
                preempted: false
            },
            "{d:?}"
        );

        // Path 3: the confidence-margin test is skipped outright, because
        // the incumbent is one of the two candidates being compared.
        let d = sel.decide(&mut router, &[1.1], &standing(), 1_000_000_000);
        assert_eq!(d, Decision::Keep, "{d:?}");
        assert!(
            sel.buffer[1].1 - sel.buffer[0].1 < sel.config.min_margin,
            "the fixture must make the two best candidates indistinguishable"
        );
        assert!(
            sel.state.current == Some(sel.buffer[0].0)
                || sel.state.current == Some(sel.buffer[1].0),
            "with the in-control skill one of them"
        );
        assert_eq!(
            sel.state.current,
            Some(SkillId(2)),
            "an in-control skill is retained across the confidence margin"
        );
        assert_eq!(sel.stats.kept, 3, "it was kept");
        assert_eq!(
            sel.stats.rejections[Rejection::LowMargin as usize],
            0,
            "and not refused as a coin flip between itself and its neighbour"
        );

        // The same query with a *different* skill in control does refuse:
        // the skip above came from incumbency, not from an inert gate.
        // Clause 2's asymmetry with a candidate is deliberate.
        let (mut other, mut other_router) = setup();
        other.decide(&mut other_router, &[0.0], &standing(), 0);
        let d = other.decide(&mut other_router, &[1.1], &standing(), 500_000_000);
        assert_eq!(d, Decision::Keep, "{d:?}");
        assert_eq!(
            other.stats.rejections[Rejection::LowMargin as usize],
            1,
            "two indistinguishable candidates, neither of them the current skill"
        );
        assert_eq!(other.state.current, Some(SkillId(1)));

        // Clause 3, the other direction. The protective path interrupts
        // control: `current` is cleared and the identity moves to
        // `displaced`, which is a record and never an input.
        sel.config.recovery = None;
        let falling = FeasibilityState {
            falling: true,
            stance: Stance::Flight,
            ..standing()
        };
        assert_eq!(
            sel.decide(&mut router, &[1.1], &falling, 1_100_000_000),
            Decision::Protective
        );
        assert_eq!(
            sel.state.current, None,
            "tenure ends on the tick it is interrupted"
        );
        assert_eq!(sel.state.displaced, Some(SkillId(2)));
        assert_eq!(sel.stats.displacements, 1);
        assert_eq!(sel.stats.fallbacks, 1);

        // The next tick the same skill is again the nearest candidate and
        // again feasible. It does not come back by the `Keep` shortcut: it
        // re-qualifies as a full switch, carrying the `Reset` contract
        // that shortcut never carried.
        let kept_before = sel.stats.kept;
        let d = sel.decide(&mut router, &[1.0], &standing(), 1_200_000_000);
        assert_eq!(
            d,
            Decision::Switch {
                to: SkillId(2),
                recurrent: RecurrentAction::Reset,
                preempted: false
            },
            "{d:?}"
        );
        assert_eq!(
            sel.stats.kept, kept_before,
            "the way back is a decision, so no tick was answered by keeping it"
        );
        assert_eq!(sel.stats.rearms, 1, "and it is counted as a re-arm");
        assert_eq!(sel.stats.switches[1], 2, "the second switch to skill 2");
        assert_eq!(sel.state.current, Some(SkillId(2)));
        assert_eq!(
            sel.state.displaced, None,
            "the record is cleared once the skill is back in control"
        );
        assert_eq!(sel.stats.displacements, 1);
    }
}
