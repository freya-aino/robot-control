# 0034. An acceptance row is artifact-granular, and no multi-entity marker is named outside Section 9.8

- Date: 2026-11-29
- Tracks: open question **C-36**, opened by
  `docs/decisions/0032-a-binding-clause-needs-an-acceptance-row.md`, which
  recorded the gap and explicitly declined the triage: "Some of those
  plausibly sit inside the scope of a section-scoped row that simply does not
  name them; deciding which, clause by clause, is triage this record does not
  perform, because one clause per change is the rule that keeps a Section 14
  edit reviewable." A read-only triage unit then produced the routing this
  record executes, and the project owner accepted it. Bears on `TODO(ME-15)`
  (§9.8.3 item 2), `TODO(ME-21)` (§9.8.4 item 2), `TODO(ME-25)` (§9.8.4 item
  6) and `TODO(ME-26)` (§9.8.5 item 1). Closes no marker and no open question;
  amends C-36.
- Touches: `SPECS.md` Section 14 (rows **A-54**, **A-56**, **A-59** and
  **A-61** — each gains a marker citation and the condition that evaluates it;
  A-54, A-56 and A-61 gain a second requirement source), the document-control
  table and revision history (`0.10.5-draft`) and Appendix C (C-36's
  resolution mechanism and interim position);
  `crates/robot-eval/src/matrix.rs` (three requirement-source strings widened,
  `ROWS` unchanged in length and order). **No acceptance row is added,
  inserted, renumbered or closed; the `| A-` count is 63 before and after and
  `ROWS.len()` stays 63. No `TODO` marker is removed, no clause is softened,
  no artifact cell is added to any ledger and no evidence state is promoted.**
  No crate source other than `matrix.rs` is touched, no file under
  `crates/robot-sim/` or `crates/robot-skills/` is touched, and no other
  decision record, checklist or ledger is touched.

Status: accepted. Nothing here is a measurement. The `robot-sim` contact-record
facts cited below belong to the unit that implemented them on 2026-11-28 and
were not re-run for this record.

## Context

C-36 records a structural defect: of the 35 `ME` markers of Section 9.8,
sixteen were cited by no acceptance row. ME-07 was given row A-63 in
`0.10.3-draft`. A marker is removed, per SPECS.md's normative-language
section, "only by the change that satisfies its clause, together with that
change's evidence-ledger entry and the acceptance row it closes" — so a marker
no row cites is a clause that binds for ever and that no artifact anyone
produces is admissible against.

C-36's own question was whether each uncited marker "is already inside the
scope of a section-scoped row". That question cannot be answered without first
deciding what a row's scope *is*, and the document's existing practice answers
it, which is the first thing this record states rather than invents.

Two facts about the mechanism, verified by reading the code rather than
asserted. `robot_eval::matrix::tests::the_rows_match_the_specification` does
`include_str!` on SPECS.md, collects every line beginning `| A-`, and compares
the ids with `ROWS` **in order**; `ROWS` is `[(&str, &str, &str); 63]`, the
tuple being id, area and requirement source. The required-evidence column is
not in `ROWS` at all. Extending a row's required evidence therefore has no
structural cost, and widening a requirement source is a string edit with no
renumbering.

## Decision

### 1. A Section 14 row is artifact-granular, not clause-granular

The source column says **where the requirement is defined**. The marker list
says **what the row's evidence closes**. A row may cite several sections, and a
section may be cited by several rows; what makes a row one row is that one
named artifact discharges every condition in it.

This is the document's practice already, not a new rule. A-53's source is
`§9.8.1` yet it names only ME-01, ME-02 and ME-05, while ME-03, ME-04, ME-06
and ME-07 sit in that same subsection and are routed elsewhere or nowhere.
Multi-section sources exist: A-50 (`§7.7 item 8, §2.3.1`), A-01 (`§2, §1.1`),
and A-36 spans two documents. A section-scoped source has never meant
"this row owns every clause of that section".

The operative consequence: **a marker belongs in an existing row exactly when
that row's already-named artifact can carry the extra check**, and it is named
there only together with the condition that evaluates it. Naming a marker
without extending the condition produces a row that looks routed and is not —
the evidence that closes the row would say nothing about the clause.

### 2. No `ME` marker is named in a row outside Section 9.8

This follows from A-62 and is not a preference. §9.8.6 item 3 requires that
deleting the feature leave "every acceptance row outside this section
unchanged". Naming an `ME` marker in A-37 (checkpoints) or A-19 (the safety
case) would make a row that is closable today uncloseable without the
multi-entity feature, so the deletion test could not pass. The only candidate
homes for an `ME` marker are **A-53 through A-63**, and a marker that fits none
of them needs a new row or a closure instrument outside Section 14.

### 3. The four routings of this change

- **ME-26 into A-54** (source widened to `§9.8.1 item 6, §9.8.5 item 1`). A-54
  already requires manifolds naming the entity, link and shape on both sides;
  it now also requires that each recorded manifold carry the impulse the solver
  actually applied, the contact normal and the relative velocity at the contact
  point, in the episode record's contact schema, so that a recorded run
  attributes a hit without re-simulation. One artifact — a two-entity contact
  run's episode record — carries both. This also makes **A-60's** dependency
  legible: A-60 requires attribution from solver impulses, which presupposes
  exactly these recorded fields, and that presupposition was implicit until
  now.

  Cited, not re-run: a per-row `ContactIdentity` carrying both sides'
  entity/link/shape, the applied impulse in newton-seconds, the normal and the
  relative velocity landed in `robot-sim` on 2026-11-28. It is reported on a
  `StepReport`, not in an episode record, which is why A-54 and `TODO(ME-26)`
  stay open.

- **ME-25 into A-56** (source widened to `§9.8.2 item 5, §9.8.4 item 6`). A-56
  is the privileged-input row; it now also requires that a volume signal appear
  in an observation only as a declared field of the observation spec with its
  declared availability, and that the deployable projection omit, by name, any
  volume signal no deployed sensor of Section 11.2 produces. The artifact and
  the audit mechanism are identical to A-56's existing ones: Section 9.2's
  privileged-input audit over a deployable projection.

  Deliberately **not** A-59: admissibility of a volume signal in an
  observation is not inertness of a volume in the dynamics, and A-59's artifact
  is a bitwise state comparison that says nothing about an observation spec.

- **ME-21 into A-59** (source unchanged — already `§9.8.4`). A-59 already
  requires that volumes reuse the Section 7.1 primitives and poses; it now also
  requires that a link-attached volume's world pose over a moving trajectory
  equal bit-for-bit the pose the same primitive receives as that link's
  collider, that a scene-attached volume be invariant under entity motion, and
  that a volume declaring both attachments or neither be refused by name. The
  same volume-evaluation run that demonstrates inertness carries the pose
  comparison.

- **ME-15 into A-61** (source widened to `§9.8.5 items 3, 5 and 6, §9.8.3 item
  2`). A-61 already requires an episode record carrying the competitive
  outcome, the agent it applies to, the condition that produced it and the
  rule-set version; it now also requires that an entity's terminal condition be
  recorded as that entity's own, distinct from episode completion, naming the
  rule-set clause that decided whether it ended the episode. A-61 and ME-15
  share one blocker — the versioned rule set of ME-28, open question C-34 — so
  this routing strands nothing behind a dependency it did not already have.

### 4. C-36's unit of change is one row, not one clause

ADR 0032 set "one clause per change" to keep a Section 14 edit reviewable. Four
markers landing in four existing rows, adding no row and renumbering nothing,
is one reviewable change; splitting it across four revisions would buy no
review and cost four revision rows. C-36's resolution mechanism now reads **one
row per change**, and its interim position records the routing of the remaining
markers: nine rows outstanding for ten markers, in the order ME-14, then ME-09
and ME-10 in one row, then ME-03, ME-04, ME-11, ME-22, ME-32, ME-33 and ME-19.

### 5. ME-34 is routed out of Section 14

§9.8.6 item 2 is a prohibition: multi-entity simulation MUST NOT reach the
deployed control path. A prohibition closes by an **absence**, and an absence
is not an artifact in the evidence ledger. Its instrument is a `robot-devtools`
gate in the shape of A-52's "no shipping crate invokes a container runtime",
together with the Section 12 safety case. Stated honestly rather than tidily:
this leaves ME-34 with no Section 14 closure path, so the marker cannot be
removed under the document's present rule. That is recorded in C-36 as part of
the defect, not as its resolution.

### 6. What this record deliberately does not decide

- **The nine outstanding rows.** Their ids, conditions and artifacts are not
  decided here. They follow one row per change, in C-36's stated order.
- **Whether ME-34's gate suffices to remove its marker.** That needs either a
  gate that exists or a change to how a prohibition is discharged, and neither
  is this record's.
- **Any threshold, tolerance or number.** "Bit-for-bit" in A-59 and "the
  impulse the solver actually applied" in A-54 name quantities, not thresholds.
  No measurement is adopted here, and the `robot-sim` facts above are cited to
  their own unit.
- **Anything about the rule set.** C-34 governs ME-28 and therefore A-61's
  closure; ME-15's routing neither anticipates nor constrains it.

## Consequences

### What this makes possible

- The remaining C-36 triage is executable by anyone: the granularity rule says
  when a marker goes into an existing row, the A-62 rule says which rows are
  even candidates, and C-36's interim position gives the order.
- A-60's dependency on recorded impulses, normals and relative velocities is
  now a written requirement of A-54 rather than an assumption of A-60's author.
- Four clauses that could not be discharged by any evidence now have a stated
  condition and a named host artifact.

### What this forbids

- Naming an `ME` marker in a row outside Section 9.8, which would break A-62's
  deletion test.
- Naming a marker in a row without adding, in the same change, the condition
  its evidence evaluates.
- Reading a section-scoped source column as a claim that the row covers every
  clause of that section.
- Treating any of the four rows as closed. All four stay open, no artifact cell
  is written, and the markers stay.

### The first implementable unit

The next C-36 change: a row for ME-14, the multi-acting-agent environment
interface — actions per bound agent, per-agent observation, reward components,
termination and truncation, the episode-level outcome separate from any one
agent's termination, and the step order stated by the environment and recorded
in the run record. It is first because ME-09, ME-10, ME-11 and the ME-15 clause
routed here all presuppose that interface, and a row for any of them written
before it would describe an artifact whose shape is not yet fixed.
