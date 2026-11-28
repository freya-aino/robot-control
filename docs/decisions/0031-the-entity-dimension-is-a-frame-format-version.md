# 0031. The entity dimension is a second frame-format version beside version 1, and the two refuse each other by name

- Date: 2026-11-28
- Tracks: the format gap flagged by the 2026-11-28 multi-entity frame-record
  unit in `robot-viewer` and `robot-usd`, in that unit's own words: "ADR 0009
  §3 names `schema_version: 1` as *the* format. Adding a version 2 beside it
  is, strictly, a change to a decision record I was told not to touch. I added
  the version and documented the choice and its bounds consequences in
  `crates/robot-viewer/README.md`, including a sentence saying the ADR is left
  to its owner. ADR 0009 needs an amendment by its owner, or the README is the
  only place the v2 format is specified." Bears on `TODO(ME-07)` (SPECS.md
  §9.8.1 item 7, `crates/robot-sim/specs/13-multi-entity-worlds.md` "Done
  when" item 5) and on `TODO(ME-05)`. Closes neither, and closes no open
  question.
- Touches: this record and
  `docs/decisions/0009-test-render-format.md`, whose Status line now records
  that its format scope was extended here. The format it specifies is
  implemented in `crates/robot-viewer/src/pose.rs` (`MultiPoseFrame`,
  `EntityPose`, `MultiPoseLog`, `EntityJoints`, `check_entities`,
  `MAX_ENTITIES`), `crates/robot-viewer/src/jsonl.rs` (`encode_multi`,
  `parse_multi`, `read_multi_file`), `crates/robot-usd/src/replay.rs`
  (`ReplayTracks::{Flat, Entities}`) and
  `crates/robot-cli/src/commands/usd_replay.rs` (`CapturedStep`,
  `CapturedEntity`). **No crate source, no crate README, no `SPECS.md`
  section, no file under `crates/robot-sim/specs/`, no ledger and no
  acceptance row is changed by this record**; it states the contract the
  already-landed code implements. `robot_eval::matrix::ROWS` is unchanged.

Status: accepted. Evidence for every statement here about what the code does
is `code_inspected` — reading `crates/robot-viewer`, `crates/robot-usd` and
`crates/robot-cli/src/commands/usd_replay.rs`, plus the implementing unit's
report. That licenses statements about what the implementation does, never
about whether it is correct or fast. Every number below is the implementing
unit's measurement, cited as such, and no measurement was re-run for this
record.

## Context

SPECS.md §9.8.1 item 7 (`TODO(ME-07)`) requires a replay to round-trip a
multi-entity run, with every entity its own prim carrying its own time
samples; `crates/robot-sim/specs/13-multi-entity-worlds.md` Section 13.1
item 2 requires every recorder that implies one entity to take an entity
index, and its "Done when" item 5 is the same obligation for the writers.

The viewer's frame record could not express that at all. `PoseFrame` holds one
`pelvis_position`, one `pelvis_quaternion` and one `joint_angles`, and
`PoseLog` is `{joints, frames}`. There is no entity dimension anywhere in it,
so the entity index is not a missing argument that a wider signature adds: it
is a missing axis, which is a schema change.

ADR 0009 §3 fixes the frame files, and names `# robot-viewer.pose-frames v1`
and `"schema_version":1` as *the* format. Its §5 fixes the reader bounds, and
its §8 to §10 fix the commit protocol, the staging lock and the streaming
verifier. A record that names one schema version has nothing to say about a
second, and the implementing unit correctly declined to edit it.

The result, before this record, is the actual harm being repaired: the
version 2 format — its header, its per-step line, its refusals, its new
constant and its altered line bound — was specified **only** in
`crates/robot-viewer/README.md`. A crate README states what a crate
implements and deliberately does not implement. It is not a format contract,
because nothing outside that crate is obliged to read it, and because a format
read by `robot-usd` and written through `robot-cli` is not one crate's private
business.

**Would a reader of ADR 0009 alone now be misled? Yes, until this record
exists and is linked from 0009.** Not about version 1 — every sentence ADR
0009 writes about version 1 remains exactly true, and version 1 files are
still written and still read byte for byte. A reader is misled on one point
only, and it is a load-bearing one: ADR 0009 reads as though `schema_version`
has exactly one admissible value, so a reader would conclude that a reader
encountering `2` should reject it as an unknown version rather than dispatch
to a second specified format, and would derive the per-frame line bound from
`4096 + 340 * joints` for a file whose true bound is larger. That is why ADR
0009's Status line is amended, and why the amendment is a pointer rather than
a rewrite: its reasoning is not revised by this record.

## Decision

### 1. Two versions, side by side, each refusing the other by name

Version 1 is retained unchanged, and remains the format of the single-entity
frame dump: `PoseFrame`, `FrameDump`, the CSV and JSON Lines headers, the
per-step SVGs, the commit protocol and `load_committed` are exactly as ADR
0009 fixes them, down to the bytes of a repeated run.

Version 2 is added beside it as the entity-dimensioned JSON Lines form:

- `MultiPoseLog { entities: Vec<EntityJoints>, frames }`, where an
  `EntityJoints` is a `name` and that entity's `joints`.
- `MultiPoseFrame { step, timestamp, entities: Vec<EntityPose> }`, where an
  `EntityPose` is a `name`, a `root_position`, a `root_quaternion` and
  `joint_angles`.
- Codec `jsonl::encode_multi`, `jsonl::parse_multi`, `jsonl::read_multi_file`,
  header `"schema_version":2`.
- Entity order is the scene's declaration order of
  `robot_model::scene::SceneComposition` (ADR 0029 item 3), declared once in
  the header and repeated in every frame.

**A version 1 reader MUST refuse a version 2 file and a version 2 reader MUST
refuse a version 1 file, each naming the version it found and the reader that
handles it.** Neither silently promotes, demotes or converts.

**Refusing beats promoting, and this is the load-bearing reason:** a version 1
file records no entity name anywhere. Promoting one to a multi-entity log
would have to invent that name, and an invented identity is indistinguishable
in the file from a declared one — it would travel into an `EntityId`, a span
binding and an agent binding (§9.8.2) as though it had been declared. Because
the version 1 reader is unchanged and still reads every version 1 file,
refusing costs a caller nothing: the file it has is still readable, by the
reader that knows its shape. A guess would buy no capability and would lose
the ability to tell a declaration from a default.

### 2. `root_*`, not `pelvis_*`, because the clause requires it

Version 2 names the entity's root pose `root_position` and
`root_quaternion`. This is not a naming preference. An entity's root body is
whatever its own profile's free joint carries, per
`crates/robot-sim/specs/13-multi-entity-worlds.md` Section 13.1 item 4 and
per `robot_model::scene`'s `RootPlacement` (ADR 0029 item 1 and item 6); the
version 1 name `pelvis_*` encodes the assumption that the one entity is a
humanoid with a pelvis. A scene is required to be usable with any entity set
whose placements it can satisfy (SPECS.md §9.8.1 item 3), so a field name
that assumes a morphology is a defect in a multi-entity format. Version 1
keeps `pelvis_*`: it is a single-humanoid format and renaming its fields would
change its bytes.

### 3. ADR 0009 §5's bounds are re-derived per entity, not inherited

The bounds are part of this decision, not a description of it. Each of the
following is covered by a test, per the implementing unit.

- **The 999 999-step cap (`MAX_FRAME_STEPS`) is unchanged.** An entity widens
  a line; it does not lengthen a run. The cap's reason in ADR 0009 §5 is the
  six-digit SVG name, and `encode_multi` holds version 2 to the same cap even
  though no SVG is written for a multi-entity frame — a frame record whose step
  index could not be rendered by the single-entity renderer is a record the
  two formats could not be compared through.
- **The 64 KiB header bound is unchanged.** A version 2 header is longer than
  a version 1 header but is bounded the same way, from the declared counts,
  and `MAX_ENTITIES` times `MAX_JOINTS` names fits it.
- **The 8-level JSON nesting bound (`MAX_DEPTH`) is unchanged.** The version 2
  header and step lines reach four levels, so the recursive value parser's
  stack argument in ADR 0009 §5 carries over unaltered.
- **The per-frame line length is the one bound the entity count multiplies.**
  ADR 0009's `4096 + 340 * joints` becomes
  `4096 + Σ_entities (4096 + 340 × that entity's joints)`: a 4096-byte
  allowance for the whole line's fixed fields and punctuation, plus, per
  entity, its own 4096-byte allowance for its name, root position, root
  quaternion and punctuation, plus 340 bytes per declared joint angle. It is
  derived from the **declared** counts, exactly as the version 1 bound is, so
  it is known before a line is read.
- **A new constant, `MAX_ENTITIES = 16`, sits beside the per-entity
  `MAX_JOINTS = 256`**, which is unchanged and still applies per entity. The
  per-entity cap is what keeps the sum above finite without a second rule.
- **A line past the bound is refused before it is buffered in full**, as in
  version 1. This is the property that makes the bound a defence rather than
  an assertion, and it survives the multiplication unchanged.

### 4. Version 2 refusals are by name

`NoEntities`, `TooManyEntities`, `DuplicateEntity`, `InvalidEntityName`,
`EntityCount`, `EntityName` (naming the position and both names, so a frame
**MUST NOT** reorder the header's declaration), and `EntityJointCount`
(naming the entity whose angle count disagrees). Nothing is normalised
silently, which is the same discipline as ADR 0029 item 1 and ADR 0009 §5.
A frame that reorders entities is refused rather than matched by name,
because the declared order *is* the entity order (ADR 0029 item 3) and a
file that reorders it is a file whose spans and identities disagree.

### 5. A replay declares one track layout, not two

In `robot-usd`, `Replay`'s two flat lists become
`ReplayTracks::{Flat, Entities}`, so a replay cannot declare both layouts at
once. `Flat` is the entity-less single-entity layout of ADR 0015 and writes
HEAD's bytes exactly. The implementing unit pinned that against a literal
captured from a detached worktree at `152a8b1`, and additionally compared an
89 MB `replay.usda` plus 40 SVGs produced through the CLI end to end with
`cmp`. Those are its measurements; this record cites them and derives nothing
further from them.

### What this record deliberately does not decide

- **Whether version 2 ever gains the commit protocol, a CSV form, a per-step
  SVG, or an artifact format.** It has none of them today (see Consequences),
  and giving it any of them is its own change with its own record.
- **Whether `artifact::FORMAT` becomes `viewer-frames/2` or gains an entity
  axis under `viewer-frames/1`.** Untouched here; `viewer-frames/1` remains a
  version 1 format only.
- **Whether version 1 is eventually retired.** It is retained, not deprecated.
  No sunset is declared and none is implied.
- **Whether `MAX_ENTITIES = 16` is the right number.** It is a bound chosen to
  make the line bound finite, not a measured scene-size limit; no scene of any
  size has been profiled. Raising it is an edit to this section, and it changes
  the header and line bounds by arithmetic alone.

## Consequences

### What this makes possible

- The version 2 format has a home outside the crate that implements it. A
  second reader — in `robot-usd`, in a future `robot-viewer-app` (ADR 0019),
  or in an external tool — can be written against this record, and a
  disagreement with `crates/robot-viewer` is a defect in one of the two rather
  than a difference of opinion between a crate and its README.
- A reader of ADR 0009 is pointed at the second version rather than left to
  infer that `2` is an unknown value.
- `TODO(ME-07)`'s remaining work is now stated in terms of a specified format
  instead of an implemented one: what is missing is a producer and a
  publication path, not a schema.

### What this forbids

- Promoting a version 1 file to a multi-entity log, anywhere, by inventing an
  entity name. That is now a defect against §1 of this record.
- Deriving a version 2 line bound from ADR 0009's `4096 + 340 * joints`, or
  applying `MAX_JOINTS` to the sum of all entities' joints rather than per
  entity.
- Adding an entity axis to the CSV form or to `svg::render` by widening
  version 1's records. Version 1's bytes are fixed by ADR 0009 and by this
  record's §1.
- Declaring both a flat and a per-entity track layout on one `Replay`.

### The residue, stated rather than hidden

All of the following is reported by the implementing unit and is a known gap,
not an oversight:

1. **Nothing in the workspace produces a version 2 log.** No `robot`
   subcommand composes a multi-entity scene, so outside tests there is no
   writer: the record and its codec exist, and no producer feeds them.
2. **Version 2 is JSON Lines only.** No CSV form, no per-step SVG, no
   `FrameDump` commit protocol, no staging lock, no cross-format bit-for-bit
   verifier, and `artifact::FORMAT` is still `viewer-frames/1`. A multi-entity
   log therefore has **no transactional publication**: it is encoded and
   parsed whole, so none of ADR 0009 §8 to §10 — preflight, staged rename,
   `run.commit`, lock ownership, stale-stage reclaim, streaming verification
   under the lock — applies to it. A reader must not assume any of those
   properties for a version 2 file.
3. **The multi-entity `CapturedStep` span layout is a documented contract that
   has not been measured.** `crates/robot-cli/src/commands/usd_replay.rs`
   documents every vector of a `CapturedStep` as covering the whole scene with
   contiguous per-entity spans in declaration order, the layout of
   `robot_sim::composite::CompositeModel::entities`. That agreement has **not**
   been measured against `World`'s per-entity accessors — which, per ADR 0029's
   consequences, do not take an entity index yet. It is consistent by
   documentation only, and this record does not upgrade it. ADR 0029 made the
   analogous bit-for-bit measurement for the dynamics core before deciding; no
   such measurement exists here, and until one does, a multi-entity replay's
   agreement with the world state it came from is unverified.
4. **`TODO(ME-07)` stays in place, and so does `TODO(ME-05)`.** This record
   specifies a format; it does not satisfy a clause. A marker is removed by the
   change that satisfies it, with that change's evidence-ledger entry and
   acceptance row.
5. **No acceptance row is closed, added or renumbered**, and
   `robot_eval::matrix::ROWS` is unchanged. Row A-53, which carries
   `TODO(ME-05)`, is untouched. No evidence state is promoted anywhere by this
   record. One observation, offered and not acted on: `grep -n 'ME-07' SPECS.md`
   matches §9.8.1 item 7 and nothing else, so **no acceptance row in Section 14
   carries `TODO(ME-07)`** — the multi-entity replay round-trip is a binding
   clause with no row. Adding one is a Section 14 change requiring the matching
   `robot_eval::matrix::ROWS` entry in the same commit, so it is left to the
   owner rather than done here.
6. **No new `TODO` series is created.** `ME` remains the sole series, reserved
   to SPECS.md §9.8.

### A residual risk worth naming

The two formats are kept honest by each reader refusing the other's version,
which is a check on the header and not on the content. A version 2 file whose
header declares one entity is structurally close to a version 1 file and will
be read only by the version 2 reader; nothing prevents a producer from writing
a one-entity version 2 log where a version 1 dump was expected, and such a log
has none of the publication guarantees of item 2 above. The protection is that
`load_committed` remains the only accepted entry point for a dump directory
and knows nothing about version 2, so a version 2 file cannot masquerade as a
committed run.
