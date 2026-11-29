# 0036. A revision is a three-state record, not a string, and no producer discovers one

- Date: 2026-11-29
- Tracks: no open question. The three-state `SourceRevision` landed in
  `robot_artifacts::manifest` on 2026-11-28 as a record-type change with one
  user; this record is written now, on the day two further record types adopted
  it, because the rule that separates its two absence states is not derivable
  from the type and a caller choosing between them will otherwise guess. Opens
  no open question and closes none. No `TODO` marker is introduced or removed;
  `ME` remains the only marker series.
- Touches: `crates/robot-artifacts/src/manifest.rs`
  (`SourceRevision`, `Environment::source_revision`, `PromotionLedger::promote`,
  `ManifestError::{PlaceholderSourceRevision, UnexplainedSourceRevision,
  ConflictingSourceRevision}`, manifest schema `1.1`),
  `crates/robot-learn/src/checkpoint.rs` (`CheckpointMetadata::source_revision`,
  `save`, `save_with_metadata`, the `source_revision` /
  `source_revision_not_recorded` manifest keys),
  `crates/robot-cli/src/commands/sim.rs` (`RunRecord`, `revision_of`,
  `write_run_manifest`, `NO_REVISION_SUPPLIED`) and
  `crates/robot-cli/src/main.rs` (the `robot sim fidelity --manifest` flag set);
  `docs/decisions/0007-checkpoint-manifest-layout.md` (Status line only — items 7
  and 9 of that record are superseded here and its reasoning is left as written
  history); `crates/robot-cli/README.md`, `README.md`, `docs/guide.md`,
  `PLAN.md` (the command surface this adds).
  SPECS.md Section 13 (run record), Section 3 (evidence discipline) and
  Section 2.1 (dependency closure) are the sections this record reads; **SPECS.md
  is not modified by it.** No acceptance row is added, inserted, renumbered or
  closed: the `| A-` count is 63 before and after,
  `crates/robot-eval/src/matrix.rs` is not touched. No Appendix C entry is
  opened, no evidence state is promoted, and no cell is written to either
  ledger.

Status: accepted.

## Context

SPECS.md Section 13 requires every run to record its source revision. Until
2026-11-28 both record types that carry one held it as a `String`, and both
wrote the text `"unknown"` when they had nothing:
`robot_artifacts::manifest::Environment::source_revision`, and the checkpoint
manifest of ADR 0007, whose item 7 states it in those terms — "`save` defaults
it to `unknown`, while `save_with_metadata` accepts a caller-supplied
revision", with the reader treating an absent key as `unknown` too.

`"unknown"` is three different facts spelled the same way. It is written when a
revision could not be determined; when a producer has no mechanism to determine
one and knows it; and when a caller simply passed nothing. After the fact, a
reader of the file cannot tell which, and each of the three licenses a different
conclusion about whether the run is reproducible. That is precisely the
collapse Section 3's evidence discipline exists to prevent: a record whose
weakest reading and its strongest reading are the same bytes reads as the
strongest.

The second half of the problem is that nothing in this workspace can determine
a revision. Section 2.1's dependency closure, as ADR 0003 records it, admits no
process launch, so there is no `git rev-parse`; `robot-artifacts` reads no
environment variable and no lockfile. A revision therefore arrives from the
caller or it does not arrive. A field that is sometimes discovered and sometimes
supplied would need a record of which; a field that is only ever supplied needs
only a record of whether.

## Decision

### 1. Three states, discriminated on disk by which key is present

`SourceRevision` is `Determined(String)` / `NotRecorded { reason }` / `Absent`.
`Determined` refuses blank text and refuses `"unknown"` in any letter case by
name (`ManifestError::PlaceholderSourceRevision`); `NotRecorded` refuses a blank
reason (`UnexplainedSourceRevision`), because "not recorded" without a reason is
`Absent` and the two must stay distinguishable. On disk the state is carried by
*which key is present* — `source_revision` for a determined revision, a
separate reason key for a stated absence, neither key for `Absent` — so no key
ever holds a value that stands for the absence of a value, and both keys present
at once is a refusal (`ConflictingSourceRevision`) rather than a precedence
rule. `PromotionLedger::promote` refuses both absence states: an artifact may
record that it does not know its revision, and may not be promoted on that
record.

### 2. Nothing discovers provenance

No producer of either record type shells out, reads an environment variable, or
reads a lockfile to populate a revision or any other environment field. This is
ADR 0003 and Section 2.1 applied, not a convenience: a revision arrives from
the caller or it is absent, and absence is recorded as absence.

### 3. `NotRecorded` versus `Absent` — the rule for a future caller

This is the subtle part, and the one a caller will get wrong without it.

- **`NotRecorded { reason }`** means *the producer populated the field and
  stated that it has nothing to put in it.* The reason names the mechanism that
  is missing, in the producer's own words.
- **`Absent`** means *the producer never populated the field.* It is a defect in
  the producing caller, not a fact about the build, and it is the state a
  reader must be able to tell from the other two.

A producer that knows it determines no revision therefore writes `NotRecorded`
with its reason, **never `Absent`**. `Absent` exists so that a record written
by something that did not think about the field at all — including a manifest
from before this type existed — still reads as what it is. No producer in this
workspace writes `Absent` deliberately.

### 4. Both call sites, as of 2026-11-29

- **`robot-learn`'s checkpoint record.** `CheckpointMetadata.source_revision` is
  a `SourceRevision`, not a `String`. `save_with_metadata` takes the state
  rather than `Option<&str>`, so a blank or placeholder revision is
  unrepresentable at the call site: the state cannot be built, so no caller
  reaches the writer with one. `save`, which takes no revision, records
  `NotRecorded` with the reason *"saved through
  robot_learn::checkpoint::save, which takes no revision; this build determines
  none"* — per item 3, the entry point that has no mechanism says so.
- **`robot sim fidelity --manifest`.** This is the **first producer of an
  `ArtifactManifest` anywhere in the workspace**, and it determines nothing: no
  `git`, no `CARGO_PKG_*`, no `devenv.lock` read, not even
  `std::env::consts` for the host triple. All five environment fields are
  operator-supplied flags (`--run-id`, `--toolchain`, `--host`,
  `--environment-lock`, `--dependency-lock`), refused when blank or missing
  before the battery runs rather than after it. Without `--source-revision` the
  default state is `NotRecorded` with the reason *"no --source-revision was
  supplied to `robot sim fidelity`; this build determines none"* — deliberately
  not `Absent`, on exactly the rule of item 3.

### 5. The checkpoint format is not bumped

`robot-learn`'s checkpoint `schema_version` stays **2**. The reason-carrying key
is additive: a v2 checkpoint written before this change has the
`source_revision` key and reads as `Determined`, or has neither key and reads as
`Absent`, and in both cases it loads. Bumping to 3 would have invalidated every
existing v2 checkpoint for a key change that removes nothing and renames
nothing, which is a worse outcome than the one accepted below.

**The accepted consequence.** An old checkpoint whose manifest carries
`source_revision = "unknown"` is now **refused by name** rather than loading.
That is the one behaviour this record breaks, and it is accepted on the ground
that the alternative — reading `"unknown"` as a revision, or silently mapping it
to one of the three states — is the collapse the type exists to end. The refusal
names the key and the placeholder, so the operator's choice is which state the
re-saved checkpoint should carry, which is the choice the old file never
recorded.

### 6. What this record deliberately does not decide

- **Whether the four operator-asserted environment fields should be checked.**
  Nothing verifies that `--toolchain` names the compiler that built the binary,
  that `--host` names this host, that `--environment-lock` is the `devenv.lock`
  revision in use, or that `--dependency-lock` digests the lockfile that was
  resolved. By design: each is an operator assertion, the manifest records it as
  such, and Section 2.1 admits no mechanism that could check any of them
  without a process launch or a lockfile read. **This is a known limit, stated,
  not a gap to be closed by discovery.** A future record may decide to check
  them — through a build-time constant, say, or a caller that is itself inside
  the devenv gate — and that record will have to say what the check costs
  against Section 2.1. Nothing here authorizes closing the limit by having a
  producer go and find out.
- **Whether a determined revision has a syntax.** `git:d67a672` is the form the
  tests and doc comments use; `determined` refuses only blank text and the
  placeholder, and no grammar is imposed here.
- **Whether `robot-artifacts`'s manifest schema `1.1` reader should accept a
  pre-`1.1` manifest carrying the placeholder.** It does not, and that is that
  crate's decision, recorded in its own module documentation; this record states
  the rule and does not restate the version policy around it.
- **Any further adopter.** Two record types carry a revision today. A third
  would adopt the same type and the same `NotRecorded`-versus-`Absent` rule
  without a new record; a third that wanted to *discover* a revision would need
  one.

## Consequences

### What this makes possible

- A reader of either record type can distinguish "this run was built from this
  revision", "this producer has no way to determine one, and here is why", and
  "this field was never populated" — from the file, a year later, without
  knowing which tool wrote it.
- `PromotionLedger::promote` can refuse an unprovenanced artifact by rule rather
  than by string comparison against a placeholder.
- A fidelity report now travels with a run record: `robot sim fidelity --out DIR
  --manifest …` writes `manifest.toml` beside `fidelity.toml`, naming the
  report's content identity, its schema version, the run id and the five
  environment fields, which is what SPECS.md Section 13 asks of a run.

### What this forbids

- Writing a placeholder — `"unknown"` in any case, or blank text — in place of a
  revision, in any record type, including when an operator types it on a command
  line.
- Choosing `Absent` because a producer has nothing to record. A producer that
  has nothing and knows it writes `NotRecorded` with the reason.
- Determining a revision, a toolchain, a host triple or a lock identity inside
  any crate in this workspace, by process launch, environment read or lockfile
  read, without a decision record that answers Section 2.1.
- Reading `robot sim fidelity --manifest`'s environment fields as verified. They
  are operator assertions and the only thing behind them is the command line.

### The first implementable unit

A `--manifest` surface on the one other command that writes an archival
artifact to a directory, reusing `RunRecord` and `revision_of` unchanged, so
that the five-flag spelling and the `NotRecorded` default are the same at both
producers rather than re-decided at the second. The flag parsing in
`crates/robot-cli/src/main.rs` already refuses a record flag without
`--manifest`, `--manifest` without `--out`, and `--manifest` with a missing
field, and those three refusals are what a second producer should inherit
rather than reimplement.
