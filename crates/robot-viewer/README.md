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
| `svg` | Std-only SVG renderer for one `PoseFrame`, pinned by a golden file in `tests/golden/` |
| `skeleton` | Skeleton rendering through the robot profile's own forward kinematics at the frame's pelvis pose, side and front views, pinned by `tests/golden/g1_skeleton.svg`. `render_playback` shows a run's frames in turn with SMIL `<set>` elements, which is markup and not script (SPECS.md §2) |

The frame dump format, bounds and commit protocol are fixed by `docs/decisions/0009-test-render-format.md`.

## The entity dimension, and why it is a version bump

`SPECS.md` Section 9.8.1 item 7 and
`crates/robot-sim/specs/13-multi-entity-worlds.md` Section 13.1 item 2 require
every recorder that implies one entity to take an entity index. `PoseFrame` has
one `pelvis_position`, one `pelvis_quaternion` and one `joint_angles`: the
entity dimension is not a missing argument, it is a missing axis, so it is a
**schema version bump**, not a wider signature.

- **Version 1 is unchanged, byte for byte.** `PoseFrame`, `FrameDump`, the CSV
  and JSON Lines headers (`# robot-viewer.pose-frames v1`,
  `"schema_version":1`), the per-step SVGs and `load_committed` are exactly as
  ADR 0009 fixes them. A repeated `robot sim multibody --out` run writes the
  same bytes as before.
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
  999 999-step cap of the six-digit SVG names is untouched: an entity widens a
  line, not a run, and `encode_multi` holds its frames to the same cap even
  though no SVG is written for a multi-entity frame. The 64 KiB header bound and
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

## Why there's no rendering toolkit here

**Bevy is now the designated rendering candidate** (ADR 0019, project-owner
direction of 2026-11-15): a separate, unpublished `robot-viewer-app` crate
will depend on it once it passes the Appendix B.6 qualification gate, with
this crate staying the std-only data layer that app renders from, and an
offline replay viewer as the first deliverable. Until that gate is run the
situation below still holds: Appendix B marks every rendering candidate
`unverified`, and B.6 has not been run against any of them. This workspace also keeps `[workspace.dependencies]` empty by
policy (`docs/decisions/0003-std-only-default-closure.md`). So this crate
is the data a renderer would need — frames keyed by timestamp, source and
target skeleton poses, contact state, per-joint tracking error — plus a
std-only per-frame SVG (`svg`) for inspection, and stops there. PLAN.md's own framing supports this: §4's CLI surface and §3's
Phase 2 description describe the viewer as a `devenv processes`-hosted
development service (SPECS.md §2.5 item 5: "Nothing declared there is...
a runtime dependency of a deployed robot"), not something `robot-control`
or any shipping crate depends on.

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

Rendering is std-only SVG: the per-frame pelvis and joint-bar picture of `svg`, and `skeleton`'s profile-driven side and front skeleton views with a declarative (SMIL, no script) playback of a whole run. There is no interactive viewer application: Rerun and egui are still unqualified (Appendix B.6). A committed dump can now also be published to and resolved from `robot-artifacts` content-addressed storage (`artifact::publish_committed` / `artifact::load_from_store`, the `viewer-frames/1` manifest); the per-step SVGs are deliberately not stored there, because they are derived output reproducible from the frames through `svg::render`. Runs are capped at 999 999 steps by the six-digit SVG names, and frame files are bounded by line length, joint count and JSON nesting depth (ADR 0009 §5).

Three things the entity dimension deliberately does **not** reach. The CSV form
and the per-step SVG stay single-entity version 1: a CSV row is one flat record
per step, so an entity axis there means either ragged rows or a column
explosion, and `svg::render` draws one pelvis and one bar per joint. The
streaming `FrameDump`, its staging lock and its cross-format bit-for-bit
verifier are therefore single-entity too — a multi-entity log is encoded and
parsed whole (`jsonl::encode_multi` / `jsonl::parse_multi`), so it has no
commit protocol, no publication transaction and no `artifact` manifest of its
own; `artifact::FORMAT` is still `viewer-frames/1` and stores version 1 dumps
only. And nothing in the workspace writes a `MultiPoseLog` yet: the record and
its codec exist, no producer feeds them.

## Testing

`cargo test -p robot-viewer` runs unit tests for `skeleton` (bone count and ground height on the G1, the golden file, SMIL playback without script, width refusal), for the `Timeline` lookups and rejections, the CSV and JSONL strict readers (malformed, truncated and extra-record inputs), the streaming pair verifier (including `-0.0` vs `0.0`), the frame-line and nesting bounds, the SVG renderer, and for `artifact` (a published run resolving to the same `PoseLog` as the directory read with republishing deduplicating to the same identity, a missing manifest, an uncommitted run refused before publication, a tampered blob refused by the store's own re-hash, wrong formats, unknown keys, non-text manifests, and a lying step count). `cargo test -p robot-viewer` is **142 tests**: 105 in the library and 37 in
`tests/pose_frames.rs`. Twenty-five of the library's are the entity dimension:
in `pose`, that a frame must hold exactly the declared entities in their
declared order with one angle per declared joint and finite values throughout,
that `check_entities` refuses an empty, duplicated or unencodable declaration
and keeps the per-entity `MAX_JOINTS` cap, that the frame-line bound gains one
term per entity, and that the six-digit SVG cap is unchanged; in `jsonl`, the
exact version 2 header line, a two-entity log round-tripping bit for bit with
the two entities' trajectories distinct, each version's reader refusing the
other's header, a reordered or dropped entity refused, a wrong angle count
refused, a duplicate entity name refused in both the encoder and the reader,
and a frame line past the entity-dimensioned bound refused before it is
buffered. Integration tests in `tests/pose_frames.rs` cover the golden SVG, the round trip and the commit protocol. Regenerate the golden with `ROBOT_VIEWER_UPDATE_GOLDEN=1 cargo test -p robot-viewer --test pose_frames`. (`robot-model` also gained one small addition in this pass: `LinkPoses::from_poses`, letting a consumer build a `LinkPoses` from poses it already has, e.g. read back from a recording, without needing a `RobotProfile` and joint values to recompute them.)
