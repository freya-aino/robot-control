# 0032. A binding clause with no acceptance row is a defect in the specification, and its row is appended, never inserted

- Date: 2026-11-28
- Tracks: the Section 14 gap offered by the 2026-11-28 multi-entity
  frame-record unit in the residue of
  `docs/decisions/0031-the-entity-dimension-is-a-frame-format-version.md`,
  in that unit's own words: "One observation, offered and not acted on:
  `grep -n 'ME-07' SPECS.md` matches §9.8.1 item 7 and nothing else, so **no
  acceptance row in Section 14 carries `TODO(ME-07)`** — the multi-entity
  replay round-trip is a binding clause with no row. Adding one is a Section 14
  change requiring the matching `robot_eval::matrix::ROWS` entry in the same
  commit, so it is left to the owner rather than done here." Bears on
  `TODO(ME-07)` (SPECS.md §9.8.1 item 7). Closes no marker and no open
  question; opens C-36.
- Touches: `SPECS.md` Section 14 (new row **A-63**, appended), the
  document-control table and revision history (`0.10.3-draft`) and Appendix C
  (new C-36); `crates/robot-eval/src/matrix.rs` (`ROWS` gains its A-63 entry
  and its length annotation goes from 62 to 63);
  `crates/robot-eval/README.md`, where a stale row count is replaced by no
  count at all. **No acceptance row is closed or renumbered, no artifact cell
  is added to any ledger, no evidence state is promoted, no `TODO` marker is
  removed and no new marker series is created.** No crate source other than
  `matrix.rs` is touched, and no file under `crates/robot-sim/specs/` is
  touched.

Status: accepted. Nothing here is a measurement. Every number about the
multi-entity replay round-trip belongs to the unit that implemented it and is
recorded in ADR 0031; none was re-run for this record.

## Context

SPECS.md's normative-language section states the rule that makes a `TODO`
marker more than a note: "A marker is removed only by the change that
satisfies its clause, together with that change's evidence-ledger entry and
the acceptance row it closes."

§9.8.1 item 7 is a MUST — replay round-trips a multi-entity run, every entity
its own prim with its own time samples, reading back reproducing the
per-entity trajectories — and it carried `TODO(ME-07)`. No row in Section 14
cited that marker. A-53 cites ME-01, ME-02 and ME-05; A-54 cites ME-06; the
series then jumps to A-55, agent identity, in §9.8.2. Verified before acting:
`grep -n 'ME-07' SPECS.md` matched §9.8.1 item 7 and nothing else.

That is not bookkeeping. It is a clause that cannot be satisfied as the
document defines satisfaction. The marker comes out only with the row it
closes; with no row, the marker can never come out, the clause binds for ever
and no artifact anyone produces is admissible against it. A reader doing the
work has no statement of what would count as having done it, and the acceptance
contract — the thing Section 14 is — silently does not cover a requirement the
document makes. A specification that states an obligation and provides no way
to discharge it has misstated the obligation.

The gap is wider than one clause, and the audit that found that is recorded as
C-36 rather than fixed here. Of the 35 `ME` markers, sixteen were cited by no
acceptance row: ME-03, ME-04, ME-07, ME-09, ME-10, ME-11, ME-14, ME-15, ME-19,
ME-21, ME-22, ME-25, ME-26, ME-32, ME-33 and ME-34 (ME-03 and ME-22 are cited
in the Section 9.3 extension-point table, which is a requirements table but not
an acceptance row). Some of those plausibly sit inside the scope of a
section-scoped row that simply does not name them; deciding which, clause by
clause, is triage this record does not perform, because one clause per change
is the rule that keeps a Section 14 edit reviewable.

## Decision

### 1. §9.8.1 item 7 has an acceptance row, and it is A-63

Row A-63, "Multi-entity replay round-trip", source §9.8.1 item 7, carrying
`TODO(ME-07)`. Its condition is written to be checkable against an artifact:
one prim per entity at its own prim path with its own transform and joint time
samples, no entity's samples authored under another's prim, read-back agreeing
with the run record on entity names, entity order and per-entity sample times,
each entity's trajectory within a tolerance the round-trip report declares per
quantity, the residual reported per quantity and per entity rather than as a
single pass, and refusal by name of a replay that declares both a flat and a
per-entity track layout or whose entity count or order disagrees with the run
record.

The closing artifact is a round-trip report over a replay written by a
published run, not by a test fixture. That clause is the substance of what this
row does **not** claim, below.

### 2. A row is appended. It is never inserted, and nothing is renumbered

`robot_eval::matrix::tests::the_rows_match_the_specification` does
`include_str!` on SPECS.md, collects every line beginning `| A-`, and asserts
both that the count equals `ROWS.len()` and that the ids agree **in order**.
A new row therefore goes at the end of the table, whatever its topical
neighbours are: inserting A-63 beside its §9.8.1 siblings A-53 and A-54 would
renumber every row after it, break the ordered comparison, and invalidate every
citation of an A- id in crate sources, checklists, ADRs and the evidence
ledger. Topical adjacency in Section 14 is a convenience; the id is a stable
name, and the "Requirement source" column, not the row's position, says where
a row belongs.

### 3. The SPECS.md row and the `ROWS` entry are one change

The id, area and requirement source of A-63 are added to
`robot_eval::matrix::ROWS` in this same change, with the array's length
annotation raised from 62 to 63, and `cargo test --workspace` is the gate —
not a per-crate run, which cannot observe a test in another crate and so lets
a mismatch reach the next session as a red build.

### 4. What this record deliberately does not decide

- **Whether the other fifteen uncited markers need rows of their own.**
  Recorded as C-36, unrouted.
- **Whether A-63's tolerance should be a number in the specification.** It is
  stated as "the tolerance the round-trip report declares for that quantity",
  which obliges the artifact to declare and to report the residual. The
  thresholds the present codec is reported to meet are another unit's
  measurement, cited in ADR 0031, and a measurement is not an acceptance
  threshold.
- **Anything about the version 1 or version 2 frame formats.** Those are ADR
  0009 and ADR 0031. A-63 is about the USD replay obligation of §9.8.1 item 7
  and does not adopt, extend or constrain either format record.

## Consequences

### What this makes possible

- `TODO(ME-07)` now has a way to be removed: produce the replay, publish the
  round-trip report, enter it in the evidence ledger against A-63, and strike
  the marker in that change.
- The next person to do the multi-entity replay work reads an acceptance
  condition instead of inferring one from a MUST.
- The append-not-insert rule and the `ROWS` coupling are stated in a citable
  place, so the next Section 14 edit does not rediscover them from a red test.

### What this forbids

- Closing A-63 from a unit test. The measurements reported in ADR 0031 — USD
  translations and quaternions exact, joint positions to < 1e-12 rad, a
  two-entity log round-tripping bit-for-bit through `encode_multi` and
  `parse_multi` — are that unit's, were not re-run here, and are a test result,
  not a ledger artifact. A-63 closes on the latter.
- Inserting a future A- row between existing rows, or renumbering one.
- Adding an A- row to SPECS.md without its `ROWS` entry in the same change, or
  verifying such a change with anything less than `cargo test --workspace`.

### What this does not claim, stated plainly

The multi-entity replay work landed on 2026-11-28 and A-63 is **open**. Per
ADR 0031's own residue: no `robot` subcommand composes a multi-entity scene, so
nothing outside tests produces such a replay; the version 2 form is JSON Lines
only, with no CSV, no SVG, no commit protocol, and `artifact::FORMAT` still
`viewer-frames/1`, so a multi-entity log has no transactional publication; and
the multi-entity `CapturedStep` span layout agrees with `World`'s per-entity
accessors **by documentation only**, never measured. Nothing in this record
changes any of that.

### The first implementable unit

A producer: a `robot` subcommand that composes a declared multi-entity scene,
steps it, and writes the replay — with the span agreement of ADR 0031's residue
item 3 measured against `World`'s per-entity accessors rather than documented.
A-63 cannot be evaluated until something outside the test suite writes the
artifact it is about.
