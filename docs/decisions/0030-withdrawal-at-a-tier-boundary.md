# 0030. A withdrawn decision stops acting on the withdrawal tick, and is re-published only by a fresh decision

- Date: 2026-11-28
- Tracks: the specification gap found by the 2026-11-28 protective-exit
  repair in `robot-control` and `robot-skills`, in that unit's own words:
  "§10.4 and §12.5 give the rule ('cannot override balance recovery',
  recovery preempts), but neither says which tier owns the 'nothing is in
  control' state across a tier boundary, which is exactly the seam this
  defect lived in." Opens open question C-35.
- Touches: `SPECS.md` Section 5.1 (new item 8 and the paragraph describing
  the one implemented tier boundary), the document-control table and
  revision history (`0.10.2-draft`, and the relocation of the
  `0.10.1-draft` entry into the revision-history table), Appendix C
  (new C-35); `docs/spec-checklists/05-timing-and-execution-model.md`
  (item 5.12) and
  `docs/spec-checklists/10-retrieval-indexed-policy-bank-and-low-latency.md`
  (items 10.3.3, 10.4.1, 10.4.3). No acceptance row is added, renumbered or
  closed, and `robot_eval::matrix::ROWS` is unchanged. No crate source is
  touched by this change.

Status: accepted.

## Context

Three implementation units on 2026-11-28 walked into the same seam, from
both sides of one tier boundary, and the requirement each of them satisfied
was inferred rather than stated.

1. `robot-control`'s `TacticalOperation::decide` left the standing proposal
   in place on a protective decision. The displaced skill's expert
   therefore kept driving until the proposal's time-to-live expired —
   eight ticks on that crate's own fixture. Measured by removing the fix:
   the displaced expert still drives (`left: 2.0, right: 1.0`).
2. `robot-skills`' `Selector::decide` was the same defect from the
   producing side. It left the execution state naming the displaced skill
   and answered "keep" whenever that skill was nearest, so the consuming
   tier's keep-the-current-skill path re-published it one tick later,
   undoing the first fix, with no feasibility, transition-contract, dwell,
   hysteresis, per-candidate out-of-distribution or margin check re-run.
   Measured: on a tick where every guarded candidate's guard should fail,
   **zero** rejections were counted, because the keep shortcut returned
   before any guard ran.
3. The repairs: the selector clears the current skill on all three
   protective exits and moves the identity to a non-input record field; the
   tier revokes its proposal and falls back to the declared default expert;
   and a test in `robot-control` pins the cross-crate invariant from the
   consuming side.

Those measurements belong to the implementing units and are recorded in
their crates. This record cites them and derives nothing new from them.

What the specification said before this change: Section 5.1 item 3 gives
the behaviour when an upper tier is "late, absent or has produced only an
expired output", and item 4 requires outputs crossing a boundary to be
timestamped and rejected on a freshness limit. Section 10.4 gives recovery
preemption and the fallback discipline between skills. Section 12.5 forbids
expression from overriding balance recovery. None of them covers
*withdrawal*: an upper tier that had published a valid output and has now
decided it must not act. Withdrawal is neither lateness nor expiry, and
treating it as expiry is exactly defect 1 — degradation arriving when a
freshness bound set for proposal staleness happened to run out. Nor did any
clause say that the identity of a withdrawn output is a record rather than
a command, which is defect 2.

## Decision

Section 5.1 gains item 8. The clause lives in Section 5.1, not in Section
10.4 or 12.5, because the obligation is a property of a *tier boundary*:
which tier may publish, who degrades when nothing is published, and what
re-publication requires. Section 10.4 is prose about transitions between
skills within the tactical tier and carries no numbered binding clauses;
Section 12.5 is about expression and would have made the rule look like a
personality constraint rather than a hierarchy one. Section 5.1 already
owns items 3 and 4, which item 8 completes: item 3 covers absence, item 4
covers staleness, item 8 covers withdrawal.

Item 8 states four things. (a) Withdrawal takes effect on the tick it is
decided, and the applying tier runs its declared item 3 behaviour from that
tick; it MUST NOT be implemented by letting an item 4 freshness limit
expire, because that limit bounds staleness of an output still wanted.
(b) A withdrawn output is re-published only through a fresh decision that
re-runs every check its first publication faced, and prior control is not
one of those checks. (c) Every tier boundary must be able to represent the
state in which nothing is in control and must declare one owner of it: the
withdrawing tier declares entry and exit, the applying tier's item 3
behaviour is what runs while it holds. (d) The identity of a withdrawn
output may be kept as a record and must not be an input to a later
publication decision.

Section 5.1 also gains a plain-prose paragraph stating what exists: exactly
one tier boundary of this shape, the tactical tier over the policy tier,
satisfying item 8 since the 2026-11-28 repair, with no other boundary in
the workspace publishing an output a lower tier applies.

No clause carries a `TODO` marker and no new marker series is created. Every
sentence of item 8 is satisfied by the only implemented pair, so a marker
would misreport the tree; `ME` stays the sole series, reserved to Section
9.8.

This record deliberately does **not** decide:

- Whether the invariant should be enforced by types rather than by
  documentation plus a test. The implementing unit argued that a test is a
  tripwire and not a guarantee, because the execution state's current-skill
  field is public data anything can write — its own deliberate break wrote
  it in two lines — and proposed a commitment token that is not
  constructible outside the skill tier, carries no default, is minted when
  a skill takes control, dropped when it is displaced, and carried by the
  keep decision, so that the bad state is inexpressible. That is a
  public-API change touching every match on the skill tier's decision type
  in the workspace. It is recorded as open question **C-35** rather than
  decided here, because it is the owner's call and because item 8 is a
  behavioural requirement that the current code meets; the token would
  change how it is guaranteed, not what is required.
- Whether a protective state needs its own acceptance row. None is added.
  The cross-crate test that holds the invariant lives in `robot-control`
  and is cited by the Section 5.1 paragraph and by checklist item 10.3.3.
- What the robot-specific protective response is. Item 8 says the applying
  tier degrades to its declared item 3 behaviour; which response a given
  robot declares remains Section 10.4's and Section 12.1's business, and
  checklist items 10.4.1 and 10.4.3 still record that no controlled-stop or
  support-seeking response exists.

## Consequences

What this makes possible:

- The 2026-11-28 cross-crate test now has a stated subject. A reader of
  `robot-control`'s protective-exit test can cite §5.1 item 8 instead of
  inferring a rule from §10.4 and §12.5.
- Any second tier boundary — a strategy layer above the tactical tier, the
  multi-entity agent interface of §9.8.3 — inherits the withdrawal
  contract before it is built, including the requirement that it be able to
  represent "nothing is in control" at all.

What this forbids:

- Implementing a revocation as "stop refreshing and let the TTL lapse",
  anywhere in the hierarchy. That is now a defect against a capitalized
  requirement, not a design choice.
- Reading a displaced identity on a keep decision and re-publishing it. A
  later change that re-introduces that read breaks item 8 whether or not
  the existing test catches it.
- Adding a second `TODO` series to express "aspirational" tier contracts in
  Section 5. If a future clause in this section is unsatisfied, either the
  clause waits or the series question is decided in its own record.

First implementable unit, when C-35 is decided in favour of the token: the
skill tier stops exposing its current-skill field as plain data and answers
only "what is in control and publishable right now?", with the token minted
in the commit path and dropped on every protective exit. That is one crate's
public surface plus every consumer's match arm, and it is not started before
C-35 closes.
