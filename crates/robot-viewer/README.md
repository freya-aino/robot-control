# robot-viewer

Inspection data layer for skeletons, contacts and tracking error, per
SPECS.md §6 and PLAN.md's Phase 2. Depends on `robot-types`,
`robot-model` and `robot-artifacts`.

## What's here

| Module | Contents |
| --- | --- |
| `frame` | `ViewerFrame` (one inspection snapshot), `ContactSample` |
| `timeline` | `Timeline`: ordered, single-clock frame sequence with `nearest()` for synchronized playback/scrubbing |
| `pose` | `PoseFrame` (pelvis pose and joint angles per step), `FrameDump` (transactional `--out` writer), `load_committed` (strict read-back); `MultiPoseFrame`/`MultiPoseLog` (schema version 2: one `EntityPose` per entity, in the scene's declaration order) with `check_entities` and the entity-dimensioned frame-line bound |
| `artifact` | A committed dump in `robot-artifacts` content-addressed storage: `publish_committed` stores the two frame files byte for byte under a `viewer-frames/1` manifest (its own format, the way `robot-bundle/1` and `skill-manifest/1` are their consumers'), `load_from_store` resolves a manifest identity back to the same `PoseLog` with the manifest's unknown keys refused, the store re-hashing every blob, the cross-format bit-for-bit check re-run, and the step count held to the manifest |
| `csv`, `jsonl` | Strict readers for the two frame formats written by `FrameDump`. `jsonl` also carries the multi-entity form: `encode_multi` / `parse_multi` / `read_multi_file` for `schema_version` 2 |

The frame dump format, bounds and commit protocol are fixed by `docs/decisions/0009-test-render-format.md` (its render half is superseded by ADR 0039; the dump format is not).

This crate is a data layer only. It draws nothing: ADR 0039 (project-owner decision) makes the USD export the project's visualization and removes every renderer, including the SVG renderer and skeleton playback this crate used to hold.

## The entity dimension, and why it is a version bump

`SPECS.md` Section 9.8.1 item 7 and
`crates/robot-sim/specs/13-multi-entity-worlds.md` Section 13.1 item 2 require
every recorder that implies one entity to take an entity index. `PoseFrame` has
one `pelvis_position`, one `pelvis_quaternion` and one `joint_angles`: the
entity dimension is not a missing argument, it is a missing axis, so it is a
**schema version bump**, not a wider signature.

- **Version 1 is unchanged, byte for byte.** `PoseFrame`, `FrameDump`, the CSV
  and JSON Lines headers (`# robot-viewer.pose-frames v1`,
  `"schema_version":1`), and `load_committed` are as ADR 0009 fixes them, **except that the `svg/`
  directory is gone** (ADR 0039): a version 1 dump is now `frames.csv`,
  `frames.jsonl` and `run.commit`. The two frame files' bytes are unchanged; a
  dump written before the removal carries an `svg/` directory this crate no
  longer reads or checks.
- **Version 2 is the entity-dimensioned JSON Lines form.** Its header declares
  `entities` as `[{"name":…,"joints":[…]}]`; each step line carries one object
  per entity with `root_position`, `root_quaternion` and `joint_angles`. It is
  `jsonl::encode_multi` / `jsonl::parse_multi`, read and written whole rather
  than streamed, because `FrameDump`'s streaming verifier is typed to the
  one-entity `PoseFrame`.
- **Each version's reader refuses the other, by name.** `jsonl::parse` already
  refused any version but 1; `jsonl::parse_multi` refuses a version 1 header
  naming the version it found and the reader that handles it. Reading a
  version 1 file as a multi-entity log would have to invent the entity name
  that file does not record anywhere, and the version 1 reader is still there
  and still reads it, so refusing loses nothing and guesses nothing. The root
  pose is called `root_*` rather than `pelvis_*` because an entity's root body
  is whatever its own profile's free joint carries.
- **What the entity dimension does to ADR 0009 Section 5's bounds.** The
  999 999-step cap (`MAX_FRAME_STEPS`, a six-digit step number; it was fixed
  by the SVG file names and is kept as the dump's own bound) is untouched: an
  entity widens a line, not a run, and `encode_multi` holds its frames to the
  same cap. The 64 KiB header bound and
  the 8-level JSON nesting bound are untouched (the version 2 header and step
  lines reach four levels). The **per-frame line length** is what the entity
  count multiplies: ADR 0009's `4096 + 340 * joints` becomes
  `4096 + Σ_entities (4096 + 340 * that entity's joints)`, derived from the
  declared counts the way the version 1 bound is, and capped by a new
  `MAX_ENTITIES = 16` alongside the per-entity `MAX_JOINTS = 256`. A line past
  that bound is rejected before it is buffered in full, as in version 1.
- **Refused by name in version 2:** no entities (`NoEntities`), more than
  `MAX_ENTITIES` (`TooManyEntities`), a duplicate entity name
  (`DuplicateEntity`), a name the format cannot hold unescaped
  (`InvalidEntityName`), a frame holding the wrong number of entities
  (`EntityCount`), a frame that reorders them (`EntityName`, naming the
  position and both names), and a wrong angle count naming the entity it
  belongs to (`EntityJointCount`).

ADR 0009 Section 3 names version 1 as the format, and this change adds a
version beside it rather than amending it; the ADR itself is left to its owner.

## Why there is no renderer here

ADR 0039 (project-owner decision): visualization is covered by saving USD
files, and the project has no renderer. The Bevy viewer candidate (ADR 0019,
0024) and the std-only SVG renderer are removed, and Appendix B no longer
surveys rendering toolkits. A run is looked at by writing its time-sampled USD
layers (`robot sim multibody --floating --out` writes `replay.usda` and
`replay_playback.usda`) and opening them in external USD tooling. This crate
is the data a consumer needs: frames keyed by timestamp, source and target
skeleton poses, contact state, per-joint tracking error, and the committed
frame dump.

## Why `Timeline` enforces one clock and strict ordering

SPECS.md §5 never treats readings from two different clocks as directly
comparable without a recorded mapping; a playback timeline that silently
mixed `ClockId::Simulation` and `ClockId::HostMonotonic` frames would
reintroduce exactly the confusion `Timestamp::since` exists to prevent.
`Timeline::push` rejects a frame on the wrong clock and rejects a frame
that isn't strictly later than the last one appended — a timeline is an
append-only, time-ordered log, not a general collection you insert into
out of order and sort later.

## Why `worst_tracking_error` returns `Option<f64>`

A frame with no tracking-error data at all (nothing to compare against,
e.g. no reference skeleton loaded) is a different fact than a frame whose
tracking error is genuinely zero. Collapsing both to `0.0` would make a
missing comparison look like a perfect one.

## What's not implemented

There is no rendering of any kind here and none is planned (ADR 0039). A committed dump can be published to and resolved from `robot-artifacts` content-addressed storage (`artifact::publish_committed` / `artifact::load_from_store`, the `viewer-frames/1` manifest, which stores the two frame files; it no longer has any SVG to leave out). Runs are capped at 999 999 steps, and frame files are bounded by line length, joint count and JSON nesting depth (ADR 0009 §5).

Two things the entity dimension deliberately does **not** reach. The CSV form
stays single-entity version 1: a CSV row is one flat record
per step, so an entity axis there means either ragged rows or a column
explosion. The
streaming `FrameDump`, its staging lock and its cross-format bit-for-bit
verifier are therefore single-entity too — a multi-entity log is encoded and
parsed whole (`jsonl::encode_multi` / `jsonl::parse_multi`), so it has no
commit protocol, no publication transaction and no `artifact` manifest of its
own; `artifact::FORMAT` is still `viewer-frames/1` and stores version 1 dumps
only. And nothing in the workspace writes a `MultiPoseLog` yet: the record and
its codec exist, no producer feeds them.

## Testing

`cargo test -p robot-viewer` runs unit tests for the `Timeline` lookups and rejections, the CSV and JSONL strict readers (malformed, truncated and extra-record inputs), the streaming pair verifier (including `-0.0` vs `0.0`), the frame-line and nesting bounds, and for `artifact` (a published run resolving to the same `PoseLog` as the directory read with republishing deduplicating to the same identity, a missing manifest, an uncommitted run refused before publication, a tampered blob refused by the store's own re-hash, wrong formats, unknown keys, non-text manifests, and a lying step count). `cargo test -p robot-viewer` is **124 tests**: 93 in the library and 31 in
`tests/pose_frames.rs` (measured at the SVG/renderer removal, ADR 0039; 142 = 105 + 37 at `HEAD`; 124 after, one test having been added for the write probe after the first post-removal count of 123). Twenty-five of the library's are the entity dimension (recounted: the `#[test]` functions from the first multi-entity test to the end of the test module, `awk 'NR>=1896 && /#\[test\]/{c++} END{print c}' src/pose.rs` gives 10 and `awk 'NR>=1039 && /#\[test\]/{c++} END{print c}' src/jsonl.rs` gives 15; the step-cap test `the_step_cap_is_unchanged_by_the_entity_dimension` is one of them and, by the code owner's account, encodes a multi-entity frame past the cap and refuses it as `TooManySteps` — I read its name and position, not its body):
in `pose`, that a frame must hold exactly the declared entities in their
declared order with one angle per declared joint and finite values throughout,
that `check_entities` refuses an empty, duplicated or unencodable declaration
and keeps the per-entity `MAX_JOINTS` cap, that the frame-line bound gains one
term per entity, and that the six-digit step cap is unchanged; in `jsonl`, the
exact version 2 header line, a two-entity log round-tripping bit for bit with
the two entities' trajectories distinct, each version's reader refusing the
other's header, a reordered or dropped entity refused, a wrong angle count
refused, a duplicate entity name refused in both the encoder and the reader,
and a frame line past the entity-dimensioned bound refused before it is
buffered. Integration tests in `tests/pose_frames.rs` cover the round trip and the commit protocol; there is no golden file any more. (`robot-model` also gained one small addition in this pass: `LinkPoses::from_poses`, letting a consumer build a `LinkPoses` from poses it already has, e.g. read back from a recording, without needing a `RobotProfile` and joint values to recompute them.)
