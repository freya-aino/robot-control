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
| `manifest` | §13, §12.2 | `ArtifactManifest` (TOML-encoded, round-trips exactly), `SourceRevision` as a three-state record rather than a string, `Lineage` with transitive held-out-exclusion testing, `PromotionLedger` with last-known-good rollback, annotation keys refused unless the reader accepts them |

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

## An annotation key the reader cannot read is refused

Annotations are the one part of an `ArtifactManifest` where caller text becomes
a *key* on disk rather than a value. A key is written verbatim, and the TOML
subset reads `.` as the separator of a dotted key path, so `robot-sim.battery`
was written, read back as a nested table named `robot-sim`, and discarded by
the annotation reader's `filter_map` — a caller could write a manifest, read it
back, get `Ok` both times, and find the annotation gone. That is the one thing
the rest of this crate is built not to do (SPECS.md §7.5 requires "validation
before access" for every archive format; §13 treats a manifest read back from
disk as untrusted input).

The admissible key is therefore derived from the reader, not declared: a
non-empty run of ASCII alphanumerics, `_` and `-`, which is exactly what
`toml`'s `bare_key` consumes. `is_bare_annotation_key` states it and a test
checks it against `toml::parse` of what `toml::to_string` wrote.

The refusal sits at every end, because they answer different callers:

| Where | Refusal | Why there |
| --- | --- | --- |
| `ArtifactManifest::set_annotation` | `ManifestError::UnwritableAnnotationKey { key }` | at the call site that chose the key, naming it — the unit that hit this got an empty `Vec` two function calls from its mistake |
| `ArtifactManifest::to_toml`, and so `manifest_id` | `ManifestError::UnwritableAnnotationKey { key }` | the `annotations` field assigned directly, past the setter: a manifest that cannot be read back is never written, so the bad state cannot be *published* |
| `ArtifactManifest::from_toml` | `ManifestError::UnreadableAnnotation { key, found }` | a manifest written by an older build, or by hand, is refused rather than silently shortened |

`to_toml` is therefore `-> Result<String, ManifestError>` and `manifest_id` is
`-> Result<ContentId, ManifestError>`: a manifest with no readable serialized
form has no identity either, and a promotion recorded against the digest of
bytes nothing will read back is a worse record than a refusal.
`unwritable_annotation_key()` stays as the pre-write check — the same shape as
`Environment::unnamed_field` — for a caller that wants the answer without
building the text.

The alternative, making `annotations` private behind `set_annotation`, would be
the stronger guarantee in principle: the unwritable state could not be built at
all. It is not taken here, because `ArtifactManifest` is a plain record whose
other eight fields are public and whose callers build it as a struct literal
(`robot-cli`'s `sim fidelity --manifest` does). Making one field private
removes literal construction of the whole type and requires a builder for all
nine fields — a much larger API change whose added strictness is thin: the
accessor pair that a builder still has to offer (`annotations()` plus a
`set_annotation`) is what exists today, and any `&mut Vec` getter would reopen
exactly the hole. The refusing `to_toml` carries the guarantee that matters —
nothing unreadable reaches a file — and `set_annotation` and
`unwritable_annotation_key` are the belt and braces that name the problem
earlier.

Nothing about the on-disk format changed: `MANIFEST_SCHEMA_VERSION` stays
`1.1`, since a key that was never readable is not a format a reader is losing.

The same silent-drop class was audited across the whole module. Two more read
paths discarded what they could not type and now refuse by key:
`lineage.held_out` (an entry that is not a string, or a `held_out` that is not
an array — a silently shortened exclusion list understates what a run excluded,
against §9.7.2 item 3's "tested, not asserted") and `annotations` itself when
it is present but not a table. Every other caller-supplied string in
`ArtifactManifest`, `Environment` and `Lineage` is written as a *value*, where
the subset's quoting and escaping round-trip, and is read through a
`require_*` accessor that refuses the wrong type by key.

## A directory entry the OS could not report is refused

`std::fs::read_dir` yields an `io::Result` per entry, so `.flatten()` discards
the entries the OS reported an error for. `store` had four such loops, and each
of them turns the surviving entries into a *number*, which makes a dropped entry
a wrong answer returned as `Ok`:

| Site | What the silence cost | Now |
| --- | --- | --- |
| `RunDirectory::latest_checkpoint` | the highest checkpoint under-reported, so a restartable run **resumes from an earlier step than it reached** and reports success — against §13's "restartable training, atomic checkpoints" | `StoreError::UnreadableDirectoryEntry` |
| `BlobStore::used_bytes`, outer and inner listing | a total under its true value, so the quota of §13's "bounded storage quotas" is enforced against a number smaller than the disk | `UnreadableDirectoryEntry`; a `metadata` the OS refuses is `StoreError::Io { operation: "read blob metadata", .. }`, naming the blob's path |
| `BlobStore::list`, outer and inner listing | a blob present but unlisted, indistinguishable from one never stored | `UnreadableDirectoryEntry` |

The variant names the listing, the directory, and how many entries were read
before the failure — `listing a run directory: entry 1 of /runs/run-003 could
not be read: Permission denied` — because `read_dir`'s per-entry error carries
no name for the entry it failed on. That is the limit of what the standard
library reports, and it is recorded here rather than papered over with a
plausible-sounding guess.

Legitimate absence stays legitimate, and the two are separated explicitly rather
than by accident: an absent `blobs` directory and a fan-out directory that
vanished between two listings are `Ok(0)`/`Ok(vec![])`
(`is_absent_directory` tests for `ErrorKind::NotFound` on the *open*, not on an
entry); an empty directory and a run with no checkpoints yet are `Ok(None)`; a
name that is not a blob digest or a `checkpoint-<step>.chunk` is skipped, since
an interrupted `write_atomic` leaves a `.tmp` sibling and a run directory also
holds `inputs.toml` and its outputs. A blob whose bytes are on disk but whose
name is not a digest is skipped by `list` and still counted by `used_bytes`,
which is what each number is for. Tests cover both sides of every one of those:
`a_checkpoint_entry_the_os_cannot_report_is_refused_not_skipped` against
`an_empty_run_directory_is_an_absence_not_a_failure`,
`an_unreadable_store_entry_names_the_listing_and_how_far_it_got` and
`a_blob_whose_size_the_os_will_not_report_is_refused_not_counted_as_zero`
against `a_store_with_no_blobs_yet_reports_zero_rather_than_failing` and
`a_stray_name_in_the_store_is_skipped_but_still_counted_against_the_quota`.

Linux will not produce a per-entry `read_dir` error on demand, so the
checkpoint loop is factored into a private `highest_checkpoint(dir, entries)`
that takes the `io::Result` iterator — the fix's seam is also the test's. The
pre-fix behaviour was recorded against it: a directory holding checkpoints 20
and 1000 with the 1000 entry replaced by the error the OS would have returned
answered `Ok(Some((20, …)))`. The withheld-`metadata` case *is* provoked for
real, by a fan-out directory that is readable but not searchable (`0o400`:
`read_dir` lists the names, `stat` on them is `EACCES`), with the root case —
where permission bits do not restrict `stat` — asserted separately.

Three more members of the same class in `store` went with it:

- `RunDirectory::open` derived `run_id` with `file_name()…unwrap_or_default()`,
  so a path with no final component (`<run>/inner/..`, a bare root) opened a
  record whose identity was the empty string. Now
  `StoreError::UnnamedRunDirectory { path }`: a path that names no run is not a
  run directory.
- `RunDirectory::input_manifest` decoded with `String::from_utf8_lossy`, so an
  immutable input manifest with a stray byte read back with `U+FFFD` in place of
  it and `Ok`. Now refused as `InvalidData`, naming the file.
- `Path::exists()` answers `false` both for "not there" and for "the OS would
  not say". `BlobStore::contains`, `put`'s deduplication check, `get`'s presence
  check, `write_immutable`'s immutability check and `RunDirectory::open`'s
  manifest check all used it; all five now use `Path::try_exists` and propagate.
  `contains` is therefore `-> Result<bool, StoreError>`: it had no caller
  outside this crate's tests, and a `bool` cannot distinguish absence from an
  unanswered question. Nothing about the on-disk layout, the content-addressing
  scheme or the atomic-write protocol changed.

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

`cargo test -p robot-artifacts` — 94 tests, including: FIPS SHA-256 test
vectors; a deterministic adversarial-input sweep over the TOML parser (not
coverage-guided fuzzing — Appendix B.1 correction 9 keeps `cargo-fuzz`'s
libFuzzer engine out of the default toolchain — but a seeded sweep that
asserts the parser always returns rather than panicking or hanging); bit-flip
corruption tests for the chunk format; a transitive-lineage test proving
held-out exclusion is actually checked, not merely asserted; and round-trip
tests for each of the three `SourceRevision` states plus the named refusals of
the `"unknown"` placeholder, a blank not-recorded reason and both revision keys
present at once. The annotation-key rule is tested against the
reader rather than restated (`the_admissible_annotation_key_is_exactly_what_the_reader_accepts`
writes each candidate key through `toml::to_string` and asks whether
`toml::parse` returns that one key), so writer and reader cannot drift apart.
`an_unwritable_annotation_key_cannot_be_serialized_at_all` is the writer's own
refusal by variant: `to_toml` and `manifest_id` both return
`UnwritableAnnotationKey` for a manifest whose `annotations` field was assigned
past `set_annotation`, and the same manifest without that key writes and reads
back unchanged. The `store` listings have a test on each side of the
absence/unreadable distinction (named above), including the one that records
what the dropped entry cost: step 20 returned as `Ok` with step 1000 on disk.

## What's not implemented

- **Only one caller populates `Environment`.** `robot sim fidelity --manifest`
  is the single runtime producer of an `ArtifactManifest` (`robot-cli`), and
  every field it supplies is an operator assertion that nothing here verifies.
  No training driver writes one, so the rest of §13's "every run records …" is
  still a caller change in `robot-learn`, not here.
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
