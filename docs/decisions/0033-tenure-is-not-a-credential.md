# 0033. An in-control skill is retained across the out-of-distribution gate, and tenure is never a credential

- Date: 2026-11-28
- Tracks: the gap surfaced by the 2026-11-28 per-candidate out-of-distribution
  repair in `robot-skills`, in that unit's own words: "in the normal
  (non-displaced) `Keep` shortcut, a current skill sitting at `buffer[i>0]`
  beyond `ood_distance` is kept without its own OOD check — only
  `buffer[0]`'s lower bound was tested. That is arguably §10.6 item 6's
  'retain the current controller' rather than a defect, but it is the same
  shape of hole and is not covered by any test." The unit declined to decide
  it, correctly: retaining versus preempting a running controller is a
  safety-policy call. Opens open question C-37.
- Touches: `SPECS.md` Section 10.2 (three new binding clauses and two
  descriptive paragraphs), Section 10.6 item 6 (one clarifying sentence), the
  document-control table and revision history (`0.10.4-draft`), Appendix C
  (new C-37);
  `docs/spec-checklists/10-retrieval-indexed-policy-bank-and-low-latency.md`
  (its Section 10.2 and 10.6 mirror text, items 10.2.3 and 10.6.3, and a new
  item 10.2.5). No acceptance row is added, renumbered or closed, and
  `robot_eval::matrix::ROWS` is unchanged. No crate source is touched.

Status: accepted.

Mandatory or discretionary: **discretionary**. Section 10 is not in the
document-control table's list of sections whose change requires a decision
record (Sections 2, 4, 5, 7, 12 and 14). The record is written anyway, for
three reasons. The question is a safety-policy choice between two defensible
behaviours of a controller that is driving actuators, so the reasoning has to
be auditable and not reconstructable only from a clause. It was escalated by
an implementing unit that explicitly declined to take it, and an escalation
that is answered only by a sentence appearing in the specification is
indistinguishable from an implementer having decided after all. And the
clause it adds sits directly against Section 5.1 item 8 — which *is* in the
change-control list — so the relationship between the two needs a stated
rationale even though no word of Section 5 is edited here.

## Context

The out-of-distribution gate in `robot-skills`' selector thresholds the
squared distance from this tick's query features to a skill's indexed feature
vector against a single configured `ood_distance`. Three facts, all
established on 2026-11-28 by other units and all cited here rather than
re-derived:

1. A genuine defect in that gate is fixed. It used to examine only the
   nearest candidate, so a skill far outside the calibrated range was
   committed whenever the nearer candidates were rejected for other reasons;
   in that crate's fixture, squared distance 2401 against a limit of 4. The
   check now binds each candidate inside the selection loop.
2. A second, differently shaped hole in the same function was a defect and is
   also fixed: a skill *displaced by a protective decision* returned through
   the keep-the-current-skill shortcut with no feasibility,
   transition-contract, dwell, hysteresis, per-candidate out-of-distribution
   or margin check re-run. The measurement that proved it: on a tick where
   every guarded candidate's guard should fail, **zero** rejections were
   counted, because the shortcut returned before any guard ran. The selector
   now clears the current skill on all three protective exits and a displaced
   skill returns only as a full switch through the gates.
3. `SPECS.md` Section 5.1 item 8 was added the same day (ADR 0030): a
   withdrawn output stops acting on the withdrawal tick and is re-published
   only through a fresh decision that re-runs every check its first
   publication faced, "and having been in control on an earlier tick is not
   one of those checks".

What remained is the ordinary case. A skill that is in control, that has not
been displaced, withdrawn or faulted, and whose own retrieval distance this
tick exceeds `ood_distance`, is retained. It is retained in two distinct
paths: when the nearest candidate is beyond the threshold the selector
answers "keep" at the early exit, and when the in-control skill sits further
down the sorted buffer the loop answers "keep" for it before reaching that
candidate's own threshold test. The confidence-margin test is likewise
skipped when the in-control skill is one of the two candidates being
compared. The behaviour is therefore uniform and is retention — arrived at by
construction rather than by decision, and untested, because the
specification did not say which answer was wanted.

What the specification said before this change. Section 10.2 required that
"candidate selection must include uncertainty and out-of-distribution
detection" — uncapitalized, so context under this document's own
normative-language rule, and about *candidates*, which Section 10.1 defines
as what the retriever produces. Section 10.6 item 6 required R2's
empty-result behaviour to be "retains the current controller or invokes the
fallback of Section 10.4", which is about a retrieval that yields nothing and
not about one that yields only inadmissible candidates. Section 10.3 said a
cold-load failure or late retrieval "retains a compatible current
controller". Section 12.5 forbade expression from overriding balance
recovery. Section 5.1 item 8 governed withdrawal. None of them reached a
skill still in control whose query has drifted: the question was inferred
from a neighbourhood, which is how the implementing unit came to call the
same shape of hole "arguably not a defect".

## Decision

**Retain.** An in-control skill is not unseated solely because this tick's
out-of-distribution distance, or this tick's confidence margin, crosses a
declared threshold. Section 10.2 gains three binding clauses and the two
paragraphs of plain prose that say what the signal is and what the
implementation does today.

- Clause 1 binds the out-of-distribution check to every candidate the
  selector may commit to, with the refusal logged under its own reason. This
  states what fact 1 above repaired.
- Clause 2 is the decision. It states the retention, names Section 10.6 item
  6 as the rule it is continuous with, enumerates what *does* unseat an
  in-control skill (a falling or emergency-override state, another candidate
  that passes every check, a withdrawal under Section 5.1 item 8, a fault or
  a supervisor decision), calls the asymmetry with a candidate deliberate,
  and forbids standing up a continuation check by reusing this threshold.
- Clause 3 states that tenure is a fact about the present tick and never a
  credential about an earlier one, and that a displaced skill is not the
  "current skill" of the execution state.

The reasoning that decided it, in the order that mattered.

The signal does not mean what preemption would need it to mean. `ood_distance`
thresholds a query-to-index distance: it says the present situation is unlike
the situations in the index, which is a statement about how much confidence
the router has in *choosing*. The statement "this controller is operating
outside its validated envelope" is a different statement, and the
specification already has the fields that would carry it — the per-skill
initiation set, termination condition, supported disturbances and contact
assumptions of Section 10.2's first paragraph. The threshold is one number
for the whole deployment and belongs to no skill. Preempting on it would be
preempting a running controller on a global router-confidence number, which
is not what Section 10.2's detection exists to catch, however closely the
preemption argument resembles it.

The hazards are not symmetric. Refusing to admit a skill costs a switch that
does not happen; unseating a running controller costs a switch that does, at
a moment the stack has just declared it does not recognise. Section 10.4
already refuses to make a blanket swap the answer — "Guard posture is not a
universal fallback when already falling", "fallback behavior depends on state
and hardware" — and Section 10.6 item 6 already makes retention the response
when retrieval cannot supply a choice.

Neither of the other two answers can be written without inventing a number.
Preempt yields to the declared-default fallback, which exists and is what a
protective decision now uses, but it fires on `ood_distance`, for which
`robot-skills`' README records that no calibration record exists; a
mis-calibrated threshold then produces repeated falls to the default expert,
which is controller churn with a safety rationale attached. Conditional needs
a margin beyond the threshold, a dwell minimum or a consecutive-tick count —
a second uncalibrated constant, and inventing one is the defect this project
keeps catching. Retain needs no new constant, which is a tiebreaker rather
than the reason, and it is the only one of the three whose clause is
testable today against behaviour that already exists.

Consistency with Section 5.1 item 8, and why the asymmetry is correct. Item 8
forbids *re-publication* of a withdrawn output without a fresh decision, and
rules out prior control as one of the checks. Clause 2 licenses *continuation*
of control that was never interrupted. The two do not overlap, and clause 3
says why in one sentence: withdrawal is an affirmative decision that an
output must stop acting, and retention is the absence of any decision to stop
— tenure in the present tick licenses going on, and tenure in a past tick
licenses nothing at all. Clause 3 therefore restates item 8's prohibition
from the skill tier's side and deliberately does not weaken it: there is no
grace period, no partial re-qualification, and no reading of a displaced
identity as a current one. A reader who finds clause 2 lenient should note
what it does not license: it does not survive a protective decision, a
withdrawal, a fault or a supervisor action, and all four of those end tenure
on the tick they occur.

This record deliberately does **not** decide:

- Whether holding control obliges an in-control skill to satisfy its own
  continuation conditions each tick. That is the mechanism clause 2 leaves
  open, and it is open question **C-37**. It is not decided here because it
  cannot be: the termination condition and the initiation set are stored as
  names of predicates evaluated elsewhere, there is no phase or transition
  status in the skill runtime, and the falling signal has no estimator behind
  it, so a policy would be chosen over signals nobody produces. Clause 2
  forbids the shortcut of reusing the out-of-distribution threshold as that
  check.
- Any value for `ood_distance` or `min_margin`. Both remain per-deployment
  configuration with no calibration record. No clause added here names a
  number.
- Whether the untested status quo needs its own acceptance row. No `| A- |`
  row is added, renumbered or closed by this change, and the gap is reported
  to the owner instead. Clause 2 is a prohibition satisfied by the
  implementation, so it carries no `TODO` marker; what is missing is a test
  that pins it in both directions, and under ADR 0032's rule the right
  instrument is either a row whose scope already covers it (A-16's transition
  criterion is the nearest) naming it, or a row appended with its
  `robot_eval::matrix::ROWS` entry in the same change.

  > Annotation, 2026-11-30, not part of the 2026-11-28 decision. The sentence
  > "what is missing is a test that pins it in both directions" is no longer
  > true, and is left as written because it was true when the decision was
  > taken. The test exists and passes:
  > `selection::tests::an_in_control_skill_is_retained_across_both_gates_but_a_displaced_one_must_requalify`,
  > `crates/robot-skills/src/selection.rs:1427` (`cargo test -p robot-skills
  > --lib an_in_control_skill_is_retained`, 1 passed, 2026-11-30). It pins
  > clause 2 across both gates — all three retention paths of the one
  > implementation, with the rejection counters asserted and not only the
  > `Decision`, so a refactor answering `Keep` by refusing the incumbent as
  > out of distribution fails it — the deliberate asymmetry with a
  > non-incumbent candidate, and clause 3's requalification of a displaced
  > skill as a full switch. What the annotation does **not** claim: it does
  > not pin a continuation check, which clause 2 deliberately left open as
  > C-37, and that question is unaffected. The rest of this bullet stands
  > unchanged — no `| A- |` row is added, renumbered or closed, and the
  > question of which acceptance row should name this behaviour is still the
  > open one.

## Consequences

What this makes possible:

- The keep-the-current-skill path has a stated subject. A reader of the
  selector's `Keep` arm can cite Section 10.2 clause 2 instead of arguing
  from Section 10.6 item 6 about a case that item does not cover.
- The next question in this area is separable. C-37 asks about continuation
  conditions over typed per-skill signals, which is a different mechanism
  with a different cost, and it no longer has to carry the out-of-distribution
  question with it.
- A test can be written whose expected result is known. Before this change
  there was no fact of the matter about whether an in-control skill beyond
  `ood_distance` should be kept, so a test either way would have pinned an
  accident.

What this forbids:

- Unseating a running controller on the out-of-distribution distance or the
  confidence margin alone, in this or any later selector.
- Implementing a continuation check by reusing `ood_distance` with a second
  threshold stacked on it.
- Reading tenure as a qualification. Clause 3 makes "it was in control a
  moment ago" inadmissible as an input to any commitment decision, which is
  Section 5.1 item 8's rule restated where the skill tier can see it.
- Restoring the nearest-candidate-only form of the gate, which clause 1 now
  forbids by a capitalized requirement rather than by a fixed test.

First implementable unit: a test in `robot-skills` that an in-control skill
whose own squared distance exceeds `ood_distance` is answered `Keep` and that
the same skill, once displaced, is not — the two directions of clause 2 and
clause 3 in one fixture, over the existing selector and the existing
`FeasibilityState`, with no new configuration and no calibration value. It
needs no API change and no decision from C-37.

> Annotation, 2026-11-30, not part of the 2026-11-28 decision: this first
> unit has been implemented as described, and the test it names is cited in
> the annotation under "Whether the untested status quo needs its own
> acceptance row" above. It needed no API change, no configuration and no
> value for either threshold, as this paragraph predicted. The acceptance-row
> instrument that bullet asks for was not chosen and is still open.
