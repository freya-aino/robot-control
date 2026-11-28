# robot-usd

A std-only reader for OpenUSD layers: the binary USDC "crate" container, a
minimal layer composer, and a USDA text reader and writer. No third-party crate,
no FFI, no `unsafe`.

## What's here

| Module | Contents |
| --- | --- |
| `compression` | LZ4 block decompression, the `TfFastCompression` container, and the integer codec of `integerCoding.cpp` |
| `crate_file` | `PXR-USDC` reader: bootstrap, table of contents, TOKENS, STRINGS, FIELDS, FIELDSETS, PATHS, SPECS, and every value representation the G1 files use |
| `error` | `UsdError` (`Malformed`, `Unsupported`, I/O) and the crate `Result` |
| `diagnostics` | Non-fatal findings: `shader_warnings` reports MDL material sources that exist only in Omniverse (the four G1 materials, all `OmniPBR.mdl`) |
| `layer` | `Layer` and `Spec`: the format-independent view of one file, with format detection |
| `stage` | Composition in LIVRPS order: sublayers, inherits, variant selections, internal and external references, payloads, specializes; layer offsets applied to time samples; full `SdfListOp` edits; relationship and connection targets remapped through arcs |
| `usda` arcs | `references` and `payload` in USDA text parse as composition arcs — `@asset@`, `</Prim>`, `@asset@</Prim>`, with `prepend`/`append`/`add`/`delete`/`reorder` list edits and an arc's layer offset. Before 2026-11-28 the text front end had no arc syntax at all: the targeted form was a parse error and the bare form parsed as a plain asset path that composition then ignored, so a prim referencing a robot composed empty and nothing said why. An arc written outside a `references`/`payload` field is refused by name |
| `replay` | `write_replay_usda(replay)`: a recorded robot run as a USDA layer with `timeSamples` on link world poses (per frame), UsdPhysics state and `robot:appliedTorque` on joints, and collision and primitive shapes as static children of their links (ADR 0015). `Replay::tracks` is `ReplayTracks::Flat` (one unnamed entity, written flat under `/replay/links` and `/replay/joints`) or `ReplayTracks::Entities` (one `def Xform "{entity}"` per entity above its own `links`/`joints` scopes and its own time samples), per `SPECS.md` Section 9.8.1 item 7 |
| `usda` | `write_usda(stage)` and `parse_layer` / `parse_stage` for the subset the writer emits |
| `value` | `Value`, `ListOp`, `Arc`, `Specifier`, `Variability` |

Byte layouts follow OpenUSD commit `84d8ed1ae0337ce30dca8d91a3fbe7f04eebc358`
(`pxr/usd/sdf/crateFile.cpp`, `crateFile.h`, `crateDataTypes.h`,
`crateValueInliners.h`, `integerCoding.cpp`, `pxr/base/tf/fastCompression.cpp`).

## Conventions

Quaternions are stored as `(x, y, z, w)`, as the crate stores them. USDA text
writes `(w, x, y, z)`, which the replay writer converts. The reader's
`Value::Quatf` documentation that says `(real, i, j, k)` is wrong about the
storage order; the G1 principal axes and identity joint frames confirm `(x, y, z, w)`.

A replay's entity grouping is an enum, not two optional field pairs, so a
replay cannot declare the flat and the entity-grouped layout at once. Two
entities instanced from one source layer have identical link names — that is
correct, and `specs/13-multi-entity-worlds.md` 13.3 item 2 requires it — so
they are separate prims under separate entity prims. The writer refuses a
repeated name rather than emitting one prim twice: `ReplayError::DuplicateEntity`
for two entities of one name, `ReplayError::DuplicateTrack` for two links or two
joints of one name inside the same scope (the flat layout included). USD
composes two specs of one name into one prim and drops the weaker opinion, so a
duplicate would silently lose a track instead of producing a second one — this
crate's own composer is measured doing exactly that in
`a_duplicate_prim_name_composes_into_one_prim_which_is_why_it_is_refused`.

Half-precision values (`half`, `half2..4`, `quath`, arrays) are decoded from
their binary16 bit patterns — subnormals, signed zeros, infinities and NaN —
and widened to the `float` family, which is exact: binary32 represents every
finite binary16 value without rounding. `Value` therefore has no half
variants, and the only information not preserved is the authored type name,
so a USDA round trip re-emits halves as `float`. The decode is pinned by
exact-equality tests on the edge patterns and a strict-monotonicity sweep
over all 31744 positive finite patterns.

## Not implemented (reported by name, never skipped)

- Crate formats older than 0.4.0 and newer than 0.8.x.
- Value types outside those the G1 files use (`UnregisteredValue`, `Spline`,
  `Relocates`, `PathExpression`, `AnimationBlock`, `Permission`) error with
  their type id.
- Composition: variant sets beyond the authored selection of each prim (no
  fallback-driven selection), and standalone connection or relationship-target
  specs that author fields of their own. Each makes composition fail with
  `Unsupported`.
- USDA: the writer emits a subset (prims, typed attributes, relationships,
  connections, time samples, metadata with a type keyword). The authored
  `half` type *name* is not round-tripped (see Conventions: the values
  themselves are decoded exactly and widened).

## Not implemented in `replay`

- An entity prim name is written as given. The writer refuses a *duplicate*
  name but does not check that a name is a legal USD identifier, because the
  names come from `robot_model::scene`'s declaration, which already validated
  them. A caller that invents names elsewhere can still write a layer the
  reader rejects.
- `uniform token purpose = "guide"` on a physics-only shape is written at a
  fixed four-space indent instead of the shape's own. It is a cosmetic defect
  that predates the entity dimension; it is left alone because the one-entity
  layout is pinned byte for byte and fixing it would change those bytes.

## Verification

Unit tests cover LZ4, the container, the integer codec, the TOC and inline
values, and the USDA reader. `replay`'s fourteen tests pin the one-entity layout
**byte for byte** against the writer at commit `152a8b1` (a literal in the test
module, not prose), check that two entities sharing link names become two prims
with two sets of time samples, assert the exact `DuplicateEntity` and
`DuplicateTrack` variants for each duplicate, and round-trip a two-entity
replay back through this crate's own `usda::parse_stage`: per entity, per link,
per frame, the translation samples come back exactly (shortest-round-trip
`Display`) and the joint positions to within 1e-12 rad of the radians written
as degrees. `tests/composition.rs` exercises the arcs the
vendored files don't: inherits, specializes, list edits (delete, reorder,
explicit), sublayer and reference layer offsets on time samples, target
remapping through a reference, and fieldless standalone target specs.
`tests/g1.rs` checks the four vendored layers
against values measured with this crate: all specs decode, 275 composed prims
by type, the joint and link examples, collision geometry, mesh extents against
their points, and a USDA round trip.

`cargo test -p robot-usd` — 55 tests: 37 in the library (14 of them `replay`'s),
9 in `tests/composition.rs` and 9 in `tests/g1.rs`.

`cargo run -p robot-usd --example usd_dump -- <root layer> [prim path] [depth]`
prints the composed tree.
