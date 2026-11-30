# 0038. Simulated mismatch evidence does not license a simulator correction, and that is an inference rather than a quotation

- Date: 2026-11-29
- Tracks: no open question, and recommends one (proposed **C-39**, stated in
  section 4). Written because the unit that implemented SPECS.md Section 11.1
  step 7 on 2026-11-29 had to settle a question the specification does not
  answer in order to write the gate at all, and the side it chose tightens what
  the adaptation ladder permits. A tightening reached by inference must be
  readable as an inference, or the next reader will take it for a requirement.
  Opens no open question and closes none. No `TODO` marker is introduced or
  removed; `ME` remains the only marker series.
- Touches: `crates/robot-adapt/src/mismatch.rs` (`MeasuredAgainst`,
  `EvidenceClass`, `MismatchEvidence::class`), `crates/robot-adapt/src/ladder.rs`
  (`Method::requires_mismatch_evidence`, `AdaptationLadder::record_mismatch`,
  `LadderError::{NoMismatchEvidence, MismatchEvidenceIsNotHardware, NoRobot}`),
  `crates/robot-adapt/README.md`, and checklist item 11.1.5.
  SPECS.md Sections 11.1 and 11.3 are the sections this record reads; **SPECS.md
  is not modified by it.** No acceptance row is added, inserted, renumbered or
  closed; `crates/robot-eval/src/matrix.rs` is not touched. No Appendix C entry
  is opened, no evidence state is promoted, and no ledger is written.
- Status: accepted for the code as it stands, and explicitly reversible at one
  named place.

> Annotation, 2026-11-30: the Appendix C id this record recommends in its
> Tracks line and in section 4, **C-39**, was assigned to a different
> subject by `SPECS.md` `0.10.8-draft`. This record's question is still
> unregistered and is unchanged; see the full annotation at the end of
> section 4 for the next free id and for the registration gap this and ADR
> 0037 share.

## Context

Section 11.1 lists, as step 7, "collect targeted evidence of model mismatch",
and Section 11.3's closing paragraph gives the mechanism, event-triggered
logging. Step 8 is then to update the simulator or train a bounded adapter
offline.

Neither section says that step 7's evidence must be *hardware* evidence for
step 8 to be licensed, and neither says that a residual measured in simulation
against a variant of the same model does not count. The question cannot be
avoided by an implementation: `AdaptationLadder` either refuses a simulator
correction whose only supporting evidence is simulated, or it does not, and
whichever it does becomes the project's position by default.

The surrounding text supports the refusing reading. The ladder of Section 11.3
is framed throughout as increasing hardware exposure, and its central gate
refuses a method until the one below it has been "measured and found
insufficient **on the same robot**". A sim-versus-sim residual is not a
measurement on a robot. But this is the coherence of the section, not a
sentence in it.

## Decision

### 1. The refusing side, chosen deliberately

`Method::requires_mismatch_evidence` is true for exactly `SimulatorCorrection`
and `BoundedResidual` — step 8's two branches and no others. For those two, the
ladder requires recorded mismatch evidence whose class is `AgainstHardware`.
Evidence of class `SelfConsistency`, `ModelDisagreement` or
`AgainstRecordedSimulation` does not license them.

Fine-tuning, retrieval and cross-embodiment transfer were deliberately **not**
folded in: those carry obligation 5's held-out evaluation, which is a different
requirement, and extending step 7's obligation to them would be inventing a
rule Section 11.1 does not state.

### 2. The consequence, stated rather than discovered later

No robot has been commissioned ([C-02](../../SPECS.md) is open), so the
strongest class any run can reach today is `AgainstRecordedSimulation`.
Therefore **the ladder cannot currently be brought to a state in which a
simulator correction or a bounded residual may be scheduled at all.** That is
not a defect introduced by this record; it is what the refusing reading means
while there is no robot. It is recorded here because a future reader meeting
`MismatchEvidenceIsNotHardware` on a tree with no hardware will otherwise read
it as a bug.

The three ladder tests that show the gate opening construct a `RecordedEpisode`
declaring a hardware mode that no episode on disk has. They demonstrate the
gate's logic, not a hardware capability, and they say so.

### 3. Where to reverse it

One place: `Method::requires_mismatch_evidence` and the
`MismatchEvidenceIsNotHardware` arm of `may_schedule`. Nothing else in the
workspace depends on the distinction.

A reasonable argument exists for the permitting side and should not be lost:
step 8's first branch, updating the simulator, never touches the robot, so
licensing it on simulated evidence risks nothing physical. The refusing side was
chosen because the ladder's purpose is to stop a method being adopted before it
has been shown necessary, and a model's disagreement with itself shows nothing
about the world.

### 4. The open question this leaves

Recommended as Appendix C **C-39**, "Does simulated mismatch evidence license
step 8": *may a simulator correction, which never commands a robot, be scheduled
on evidence of class `AgainstRecordedSimulation`, or does Section 11.1 step 7
require hardware evidence for both branches of step 8?* Appendix C is edited by
the project owner, so this record recommends the question and does not open it.
C-01 to C-38 are taken, C-38 having been recommended by ADR 0037 the same day.

> Annotation, 2026-11-30, not part of the 2026-11-29 decision: **the id
> recommended above is taken, and this question is still unregistered.**
> `SPECS.md` `0.10.8-draft` opened C-39 for a different subject — row A-43's
> unconditional "no hinge exceeds its USD limit in any simulated run",
> against a post-violation limit constraint and a deliberate `limit_margin`
> default of 0. That register row is dated, is cited from row A-43 and from
> row A-42, and is not renumbered: this repository treats a C id as stable
> once cited, which is why C-28's removal left a deliberate gap. The
> recommendation in this section was never registered, so there was no row
> to collide with when C-39 was assigned. The sentence above — "C-01 to
> C-38 are taken" — was a correct count on 2026-11-29 and is superseded as
> a count only.
>
> The same thing happened to ADR 0037's recommended C-38, annotated there.
> Two recommendations made on one day, neither registered, both ids since
> assigned to other subjects: the gap is that "recommend a C id and do not
> open it" has no registration step, so a recommended id is reserved
> nowhere and a recommended question is tracked nowhere.
>
> Nothing above is withdrawn. The question stated in this section stands
> exactly as written, it remains the project owner's to open, and this
> annotation does not open it — it records only that the id has moved. The
> next free Appendix C id is **C-42** (C-01 to C-41 are taken, C-28
> excepted; C-41 is ADR 0037's question, registered by owner decision on
> 2026-11-30 while this one was left unregistered by the same decision).

### 5. What this record does not decide

It does not decide whether provenance should be verifiable rather than
caller-declared. `MeasuredAgainst` refuses declared simulation dressed as
disagreement, but a caller that misreports its operating mode is not detectable
here, and no mechanism in the workspace attests an operating mode to a consumer.
That is a separate question and a larger one.

## Consequences

### What this makes possible

A mismatch set carries its own weakest provenance, so a consumer cannot read a
stronger claim out of it than its worst record supports. The ladder's refusals
are now ordered: rung order, then the hardware decision, then the second
simulator, then mismatch evidence — each refusing by name.

### What this forbids

Scheduling a simulator correction or a bounded residual on this tree, as
section 2 states. Any future code that wants to weaken this must change the one
named place and should cite this record or C-39's resolution when it does.

### The first implementable unit

When C-39 is decided in favour of the permitting side: change
`Method::requires_mismatch_evidence` to require only a recorded
`MismatchEvidence` for `SimulatorCorrection`, keep `AgainstHardware` for
`BoundedResidual` if the resolution distinguishes them, and add a ladder test
for each arm. When it is decided in favour of the refusing side: this record
becomes the citation and nothing changes.
