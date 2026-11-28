# robot-artifacts

Content hashing, manifests, atomic writes, lineage and promotion — how an
artifact is named, written, found again, and rolled back from. Depends only
on `robot-types`.

## What's here

| Module | SPECS.md anchor | Contents |
| --- | --- | --- |
| `hash` | §7.5, §13 | Authored SHA-256 (FIPS 180-4 test vectors), `ContentId` (`sha256:<hex>`), `digest_parts` for order-sensitive manifest hashing |
| `toml` | §2, §7.5, §13 | A bounded, documented TOML **subset** parser/writer; unsupported constructs (dates, inline tables, literal strings, …) are named, not silently skipped |
| `chunk` | §7.5 | Versioned, framed, digest-checked binary chunks for high-rate numerical data: SoA/AoS layout, four dtypes, little-endian on the wire, digest validated before a payload byte is interpreted |
| `bundle` | §7.4, §12.2 | The `robot-bundle/1` directory format (ADR 0016): the full `PolicyBundleManifest` as a digest-sealed TOML manifest plus content-addressed weight blobs, verified size-first before a byte is interpreted; latent constructs and unknown unit symbols refused by name |
| `store` | §13 | `write_atomic`/`write_immutable` (temp file + fsync + rename), the content-addressed `BlobStore`, `RunDirectory` with an immutable input manifest and ordered checkpoints |
| `manifest` | §13, §12.2 | `ArtifactManifest` (TOML-encoded, round-trips exactly), `SourceRevision` as a three-state record rather than a string, `Lineage` with transitive held-out-exclusion testing, `PromotionLedger` with last-known-good rollback |

## Why a hand-rolled TOML parser

SPECS.md Section 7.5 makes TOML the manifest format; Section 13 requires
treating all input — including a manifest read back from disk — as untrusted:
"enforce size limits, reject malformed dimensions, fuzz parsers." Appendix B.6
admits no `toml` crate dependency until it clears qualification (and nothing
in Appendix B currently names one as a shortlist candidate). Rather than block
on that, this module implements and documents the exact subset the platform's
manifests use, with every excluded TOML construct named by
`TomlError::Unsupported` rather than mis-parsed or ignored.

## The atomicity guarantee

`write_atomic` writes to a sibling temporary file, flushes, `fsync`s it,
renames it over the target (atomic within one filesystem, since the temp file
is never on a different device), and best-effort `fsync`s the containing
directory. A reader therefore always sees either the previous artifact or the
complete new one — never a partial write — which is what makes a crash during
a checkpoint recoverable rather than corrupting (SPECS.md §13: "Provide
restartable training, atomic checkpoints").

## Source revision is a state, not a string

SPECS.md §13 requires every run to record its source revision. `Environment`
used to hold it as a `String`, and callers with nothing to put there wrote
`"unknown"` — which, read a year later, is indistinguishable from a revision
that genuinely could not be determined and from a caller that never populated
the field. `manifest::SourceRevision` makes the three states separate:

| State | On disk, under `[environment]` | Means |
| --- | --- | --- |
| `Determined(rev)` | `source_revision = "git:d67a672"` | the revision, as supplied |
| `NotRecorded { reason }` | `source_revision_not_recorded = "<reason>"` | the producer could not determine one and says why |
| `Absent` | neither key present | nothing was supplied and no reason given |

The state is which key is present, so no key can hold a placeholder.
`SourceRevision::determined` refuses blank text and the literal `"unknown"` in
any letter case; `not_recorded` refuses a blank reason, because "not recorded"
without a reason *is* `Absent`. Nothing here determines a revision: this crate
launches no process and reads no environment variable (ADR 0003, §2.1), so a
revision arrives from the caller or it is absent, and absence is recorded as
absence rather than invented.

Parsing accepts all three states — a true record of an irreproducible run is
still a true record — while `PromotionLedger::promote` refuses both absence
states and names which one it saw. Writing stays at
`MANIFEST_SCHEMA_VERSION = 1.1`: a `1.1` reader reads every `1.0` manifest,
except one whose `source_revision` is the `"unknown"` placeholder, which is
refused by `ManifestError::PlaceholderSourceRevision` rather than laundered
into one of the three states (test
`a_pre_1_1_manifest_with_an_unknown_placeholder_is_refused_by_name`).

## Promotion and rollback

`PromotionLedger` implements the hazard control SPECS.md §12.2 names for
"Wrong artifact deployed": *"Refuse to activate; last-known-good bundle
available immediately."* Promotion requires a named, fully-populated
`Environment` (§13: "A run whose environment cannot be named is not
reproducible"), compatibility validation, and — for a policy bundle — an
evaluation report. The refusal names the field that names nothing, and for an
absent source revision it names which absence state it was. `roll_back()` is a
local lookup, not a rebuild.

## Testing

`cargo test -p robot-artifacts` — 79 tests, including: FIPS SHA-256 test
vectors; a deterministic adversarial-input sweep over the TOML parser (not
coverage-guided fuzzing — Appendix B.1 correction 9 keeps `cargo-fuzz`'s
libFuzzer engine out of the default toolchain — but a seeded sweep that
asserts the parser always returns rather than panicking or hanging); bit-flip
corruption tests for the chunk format; a transitive-lineage test proving
held-out exclusion is actually checked, not merely asserted; and round-trip
tests for each of the three `SourceRevision` states plus the named refusals of
the `"unknown"` placeholder, a blank not-recorded reason and both revision keys
present at once.

## What's not implemented

- **Nothing in this workspace populates `Environment` yet.** `SourceRevision`
  makes the absence of a revision recordable and refusable, but no caller —
  no `robot` CLI command, no training driver — builds an `ArtifactManifest` at
  runtime, so no run manifest exists on disk to carry one. The remaining half
  of §13's "every run records …" is a caller change in `robot-cli` and
  `robot-learn`, not here.
- **`robot-learn`'s checkpoint manifest is a separate record** with its own
  `source_revision: String` field (`robot-learn/src/checkpoint.rs`), and still
  defaults to `"unknown"`. It does not go through this module, so this change
  does not reach it.
- **§13 run-record fields this manifest does not carry**: hardware/driver
  details, seeds, data hashes, robot model, simulator configuration, reward
  definition, model versions and the determinism mode of §13.2.
  `Environment` carries only source revision, `devenv.lock` revision,
  toolchain, host and dependency lock; seeds and config hashes live on
  `robot_types::episode::EpisodeRecord` instead. Those are separate fields for
  separate changes, not speculative additions here.
- **No provenance discovery.** This crate will not shell out to `git`, read
  `CARGO_PKG_*`, or inspect `devenv.lock` to fill a field in. A revision is
  supplied or it is absent.
