# robot-cli

The `robot` binary, per PLAN.md §4's proposed CLI surface. Depends on
every other crate in the workspace except `robot-devtools` (deliberately —
see below) and the feature-gated `robot-sim-gpu`.

PLAN.md states its own proposed surface is "interface requirements, not
currently implemented tools." This crate wires a real, honestly-scoped
subset of that surface to actual crate code, and reports every other
named command as not implemented with the specific reason, rather than
omitting it silently or faking a stub that looks finished.

## What's really implemented

| Command | Backed by |
| --- | --- |
| `robot data inspect <path>` | `robot_artifacts::chunk::Chunk::decode` / `robot_artifacts::toml::parse`, auto-detected |
| `robot motion validate <path>` | `motion_io::bvh::parse` + `robot_types::motion::MotionRecord::validate` |
| `robot sim qualify [--steps N] [--dt SECONDS]` | `robot_sim::pendulum`'s undamped energy-conservation benchmark (SPECS.md §9.1, Appendix B.4 item 2) |
| `robot sim multibody [--floating] [--zero-torque] [--dt S] [--steps N] [--out DIR] [--scene FILE] [--actuation drives\|damping\|zero] [--limit-margin RAD] [--integrator euler\|implicitfast\|rk4]` | `robot_sim::world::World` (composite dynamics, exact manifolds, Newton constraint solver) on the vendored G1 USD model with the scene's ground plane (ADR 0015). `--out` writes `robot_viewer::pose` frames (CSV, JSON Lines) and two `robot_usd::replay` USDA files. A floating run is judged over 2 s on pelvis drop, penetration and settled energy; a shorter run is INCONCLUSIVE |
| `robot sim fidelity [--out DIR] [--manifest --run-id ID --toolchain T --host TRIPLE --environment-lock REV --dependency-lock DIGEST [--source-revision REV]]` | `robot_sim::fidelity`'s archival analytic battery at every declared tier. `--out` writes `fidelity.toml` through the library's writer; `--manifest` writes a `robot_artifacts::manifest::ArtifactManifest` beside it as `manifest.toml` — the run record of SPECS.md §13 (see below) |
| `robot eval summarize <values...>` | `robot_eval::stats::summarize` |

## The motion, evaluation, adaptation and training commands

| Command | What it does |
| --- | --- |
| `robot data import <source> --store <dir> [--license <id>] [--training]` | Detects BVH, C3D or AMASS by content, stores the original in a content-addressed `BlobStore` before parsing, and prints the content ID and inspection (rate, validity, licence, guessed up axis and unit). `--training` sets `training_permitted` and records the licence's `source_reference` as *operator-asserted* — the command line is the only thing behind it; no corpus register is consulted (C-07 open), and the printed "terms read from" line says so |
| `robot motion retarget <bvh> --map <file> --out <csv> [--robot g1\|g1-usd] [--unit m\|cm\|mm] [--up y\|z]` | Converts axes and units (guessed and stated, or given). Estimates the ground plane and foot contacts for the map's feet with printed default thresholds. Retargets with the `retarget-map/1` file and writes a `robot-reference/1` CSV. Prints task error, planted slip, unfinished frames and velocity excess |
| `robot motion validate <bvh> --reference <csv> --map <file>` | Runs `motion_validate::validate` on the source and the reference with printed default thresholds, prints the `motion-curation/1` manifest entry, and exits 1 on rejection. Without `--reference` it validates the source record, as before |
| `robot eval run --profile <toml> --results <csv>` | Evaluates `seed,metric,value` rows against an `acceptance-profile/1` file: pass, fail or inconclusive per metric by t interval, with missing and unlisted seeds |
| `robot eval --bundle <dir> --robot <g1-usd\|go2-usd\|h1-usd>` | Reads a `robot-bundle/1` directory (ADR 0016): the digest-sealed manifest and every content-addressed weight blob verify, then `check_activatable` runs against the named vendored robot's real joint limits in sim-eval mode. Exit 0 is "verified and activatable", not a quality claim |
| `robot skills <list\|search> --manifest <toml> [query...]` | Reads a `skill-manifest/1` library (ADR 0016) and lists the typed descriptors, or searches them with the §10.1 lexical catalog (TF-IDF, no model call) |
| `robot adapt identify <csv> [--dead-band RAD_PER_S]` | Identifies one joint's inertia, viscous and Coulomb friction, and offset from `t_s,position_rad,torque_nm` rows, with standard errors and the condition ratio |
| `robot train [--iterations N] [--seed S] --out <dir>` | PPO on the pendulum balance reference task (§9.2: reference tasks before humanoids) with the configuration `robot-learn` measured to stabilize it (150 updates of 2000 steps by default), printing mean step reward per iteration and writing a `robot-learn` checkpoint |
| `robot replay <run-dir>` | Reads a `robot sim multibody --out` frame dump back through `robot-viewer` and checks its timeline. Nothing is drawn (ADR 0039): the visualization is the USD export, `replay.usda` / `replay_playback.usda` from `robot sim multibody --floating --out`, opened in external USD tooling. Any argument after the directory is refused with `64` before the dump is read, so the removed `--svg`, `--robot` and `--every` fail loudly and write nothing |

The axis conversion in the `motion retarget` and `motion validate
--reference` path prints one note built from the conversion it is about
to apply — the transform's recorded name, what it does to the axes, the
metres per source unit, and whether the up axis was stated with `--up`,
guessed by `motion-io`'s heuristic or assumed to be BVH's usual Y-up for
want of anything to guess from. A guess of **X-up is refused** (code
`1`, a real problem found in the data, not a malformed invocation —
where `--up x`, a flag value this build has no conversion for, is code
`64`) and
the refusal says to state the axis with `--up y|z`: the rotation taking
+x to ADR 0022's canonical +z leaves the roll about it undetermined, so
there is no X-up conversion to apply and the earlier behaviour —
announcing an X-up conversion and applying the identity — was the one
thing worse than either converting or refusing.

A smoke run on a 30-frame cm/Y-up BVH arm reach, imported, retargeted
onto the G1 and validated, gave 2.2 mm task error, zero planted-foot slip
and an accepted manifest entry. That run is a check that the pipeline is
wired, not an evaluation.

## The run manifest: `robot sim fidelity --manifest`

SPECS.md §13: *"Every run records source revision, compiler/toolchain, the
`devenv.lock` revision that supplied it, dependency lock, hardware/driver
details, seeds, data hashes … A run whose environment cannot be named is not
reproducible, whatever else it recorded."* `robot-artifacts` has carried
`ArtifactManifest`, `Environment` and `SourceRevision` for a while, and until
this change **nothing in the workspace built one at runtime**, so no run
manifest existed on disk. `robot sim fidelity` is the first producer: it
already writes an artifact (`fidelity.toml`) through an immutable write, so
`--manifest` writes the record of the run that produced it as `manifest.toml`
in the same directory.

```
robot sim fidelity --out DIR --manifest \
  --run-id ID --toolchain "rustc 1.99.1 (…)" --host x86_64-unknown-linux-gnu \
  --environment-lock "devenv.lock nixpkgs rev …" --dependency-lock "sha256:… (Cargo.lock)" \
  [--source-revision git:b4fe9bc]
```

The manifest names the report by content identity and byte count, its own
schema (`1.1`) and the report's (whatever `robot_sim::fidelity::SCHEMA_VERSION`
says — v10 today, and the manifest records the constant rather than a number
written out here), the `run_id`, the five environment
fields, the evidence state the battery earned — `reproduced_in_sim` on a
production pass, `unverified` on a failure, because a failed battery licenses
no claim — and four `robot-sim-` annotations (battery, scope, tier set,
production pass). Its lineage has no inputs and no config: the analytic battery
derives from no stored artifact and reads no configuration file, since its
tiers are `declared_tiers()` in code.

The annotations are namespaced with a **hyphen** (`robot-sim-battery`), not a
dot, because the hyphen is in the rule and the dot is not: an admissible
annotation key is a bare key (`[A-Za-z0-9_-]+`, exactly what
`robot_artifacts::manifest::is_bare_annotation_key` accepts and the TOML subset
reads back), while a dot is that subset's separator between the keys of a
dotted path and would name a table instead. A dotted key is now refused by
`ArtifactManifest::to_toml`, so this is a namespacing convention rather than a
workaround. Writing goes through one function that refuses before the file
exists: `to_toml` rejects a manifest it could not write readably, the
`from_toml` after it rejects anything else this build could not read, and only
then is `manifest.toml` written (immutably). Either refusal exits `1`, not
`64` — every annotation key is a literal in this command, so an unwritable one
is a defect here rather than something the operator typed, and the outcome is
a run that failed to record itself.

**Every field is supplied, none is discovered.** ADR 0003's dependency closure
admits no process launch, so this command does not shell out to `git`, read
`CARGO_PKG_*`, inspect `devenv.lock` or sniff the environment to fill a field
in — the operator names them, or the manifest is not written. Nothing checks
them either: the four environment fields are **operator assertions**, and no
code verifies that `--toolchain` names the compiler that built this binary,
that `--host` names this host, that `--environment-lock` is the `devenv.lock`
revision in use, or that `--dependency-lock` digests the lockfile that was
resolved. ADR 0036 records that as a stated limit rather than a gap to be
closed by discovery. `--run-id` and
the four environment fields are therefore **required** with `--manifest` (a missing or
blank one is refused by name, as is a run-record flag given without
`--manifest`, and `--manifest` without `--out`), and `--source-revision` is
optional with a deliberately inconvenient default: a run that supplies none
records `source_revision_not_recorded = "no --source-revision was supplied to
'robot sim fidelity'; this build determines none"`, never a placeholder. A
reader of such a manifest can conclude that the run is not reproducible from
its revision, that this is the producer's stated position rather than a
forgotten field (which would be `Absent`, the key simply missing), and that
`PromotionLedger::promote` will refuse it until a revision is named. A
`--source-revision` of `unknown` in any letter case, or blank, is refused
**before** the battery runs rather than after.

What §13 asks of a run record and this manifest still does not carry:
hardware/driver details, seeds, data hashes, the robot model, the simulator
configuration, the reward definition, model versions, and the §13.2
determinism mode. They are absent from `robot_artifacts::manifest::Environment`
itself, not dropped here, and each is a separate change.

## What's named but not implemented, and why

- `robot deploy`: waits on a hardware target (C-02); the bundle half of
  its job now exists (`robot eval --bundle` verifies a `robot-bundle/1`
  directory). The library
  pieces they would wire are `robot_control`, `robot_hardware::link` and
  `robot_skills::selection`.
- `robot deps`: deliberately not here (see below). Run
  `cargo run -p robot-devtools --bin devtools -- kb-sweep|kb-search|ledger-diff`.

Every implemented command path also answers `--help` (or `-h`) with its
own synopsis on stdout and exit code `0`, from the one usage table
`print_usage` is generated from; a command this build does not implement
answers its `--help` with its reason and code `2` instead, which is more
use than a synopsis it cannot honour.

Each of these exits with code `2` and a one-line reason on stderr.

## Exit codes

`0` did what it was asked (an answered `--help` included), `64` a malformed
invocation, `1` a command that ran and found a real problem, `2` a command
this build does not implement, `3` an inconclusive run. The dividing line
between `64` and `1` is whether the *invocation* was wrong or the thing it
was pointed at was wrong, and this is what each command does with it. Every
row below also reads a flag-shaped argument it does not recognize as `64`
(see "a fourth state", after the table): the cases named here are the ones
each command refuses for its own reasons.

| Command | `64`, a malformed invocation | `1`, a real problem found |
| --- | --- | --- |
| `data inspect` | no path (from the dispatcher) | the file cannot be read, decoded or validated |
| `data import` | no `--store <dir>`, a `--store` or `--license` with no value | the source cannot be read, the store cannot be opened, the import is refused |
| `motion validate <bvh>` | no path | the BVH does not parse or the record does not validate |
| `motion retarget` | no `--out`, no `--map`, any of `--out`/`--map`/`--robot`/`--unit`/`--up` with no value, a `--robot` this build has no fixture for, `--up` that is not `y` or `z`, a stated `--unit` with no scale | the BVH or the map cannot be read or parsed, the up axis was *guessed* as x, no `--unit` and no guess, contact estimation or retargeting fails, the CSV cannot be written |
| `motion validate --reference` | `--reference` or `--map` absent or with no value, and the `--robot`/`--up`/`--unit` values above | the reference cannot be read or does not match the robot's joints, validation fails, or the verdict is `Rejected` |
| `eval summarize` | an argument that is not a number | fewer than two samples |
| `eval run` | no `--profile` or no `--results`, or either with no value | either file cannot be read, the acceptance profile does not parse, a results line is not `seed,metric,value`, or the profile is not accepted |
| `eval --bundle` | no `--bundle` or `--robot` value, a robot this build has no fixture for | the manifest or a weight blob does not verify, or the bundle is not activatable |
| `skills list\|search` | no subcommand, no `--manifest` value | the manifest cannot be read or parsed |
| `adapt identify` | no CSV path (from the dispatcher), a `--dead-band` with no value or a value that is not a number, a flag-shaped argument that is not `--dead-band` | the CSV cannot be read, a line is not three numbers or carries a field that is not a number, fewer than five samples, or the fit fails |
| `train` | no `--out <dir>`, an `--out` with no value, an `--iterations` or `--seed` with no value or a value that is not a whole number | network initialization or writing the checkpoint fails |
| `replay` | no run directory, or any argument after it (checked before the dump is read, so a missing directory alone is still `1`) | the frame dump cannot be read or its timeline is invalid |
| `sim qualify` | `--dt`/`--steps` absent a value, unparsable, zero or negative | the energy benchmark fails |
| `sim fidelity` | a valueless `--out` or run-record flag, `--manifest` without `--out`, a run-record flag without `--manifest`, a required run-record field missing or blank, a `--source-revision` that is blank or the `unknown` placeholder | the battery fails a check at any tier, the report cannot be written, or the manifest cannot be written (different bytes already at `manifest.toml`, or it would not read back) |
| `sim multibody` | the above, plus an unknown `--tier`, `--actuation`, `--integrator`, `--out` without `--floating`, a timestep quantizing to zero nanoseconds, a step count above the cap | the scene, model or output path is unusable, the run diverges, or the stance verdict is FAIL (`3` when a floating run is shorter than the 2 s qualification duration, so the verdict is INCONCLUSIVE) |
| `deploy`, `deps` | — | — (`2` with the reason; see above) |

The optional numeric flags `--dead-band`, `--iterations` and `--seed`
are read through the same `parse_flag` helper `sim`'s flags use:
an **absent** flag takes the default documented above, and a flag that is
present with a missing or unparsable value is refused with `64` naming the
flag and the value (`error: invalid --iterations value "foo"`). They are
refused before anything is read or written, so no fit runs, no run directory
is created. Until this change all three silently substituted
their default: `robot train --iterations foo --out d` ran the default 20
iterations and exited `0`.

The string-valued flags are the same three states, through the same wording.
A flag typed with nothing after it — `--robot`, `--license`,
`--unit`, `--up`, `--store`, `--map`, `--out`, `--profile`, `--results`,
`--reference` — is refused with `64` and `error: --out needs a value`, where
it used to read as **absent**: `robot replay <dir> --svg` (a flag since removed, ADR 0039) skipped the playback
it was asked for, printed "timeline valid" and exited `0`; `--robot` with no
value silently meant the G1; `--license` with no value stored the
path-derived identifier under an operator who was naming one; `--unit` and
`--up` with no value fell back to `motion-io`'s guess. An **absent** flag is
unchanged — every default in the tables above is the default it was. The
boolean flags `--training`, `--floating` and `--zero-torque` take no value
and are read by presence alone, so they are untouched by this.

A **fourth** state is a word that is not any flag at all, and it was the
reader's hole rather than one command's: every flag in this binary is found by
equality (`parse_flag`, `pipeline`'s `flag`, `position(|a| a == flag)`), so an
argv word that is not *exactly* a flag matched nothing and was dropped. Two
words do that — a misspelled or deleted flag, and a flag fused to its value in
one word, as a shell quoting the two together or a script concatenating
strings produces. `robot sim multibody "--limit-margin 0.2"` therefore ran at
the **default** margin and reported a worst joint excursion of 4.306e-1 rad
over 18914 steps where the margin it was given gives 1.092e-1 over 393,
printing no error and no warning and exiting `0`: the silently altered result
of a measurement someone was taking, and the same silent success `robot replay
<dir> --svg out.svg` used to have. A flag-shaped argument (`--`-prefixed) that
is not a flag of the command is now `64`, naming it — `error: unrecognized
flag "--limit-margn"`, or `error: --limit-margin and its value are one argv
word "--limit-margin 0.2"; pass them as two arguments` when it fuses a flag
this command does read — before anything is read, simulated or written. The
commands checked this way are `sim qualify`, `sim multibody`, `sim fidelity`,
`data import`, `motion retarget`, `motion validate` (both paths: without
`--reference` that path reads no flags at all, so a fused `--reference=r.csv`
used to validate the source alone and report success for a comparison that
never ran), `eval run` and `train`. A flag's **value** is skipped whatever it
looks like, so `--steps -3` is still a value, and a word that is not
flag-shaped is still left to the command — these slices also carry positional
arguments. `--contact`, removed, keeps the refusal that names the formulation
it selected rather than becoming an unrecognized flag.

`adapt identify` is checked too, the `--dead-band` of the `args[3..]` the
dispatcher hands it whole: `robot adapt identify f.csv "--dead-band 0.1"` or
`--dead-bnad 0.1` used to fit the joint at 0.05, print 0.05 and exit `0`.
Checking it rejects only words the command never read — `--dead-band 0.2` as
two words identifies the joint as before, and a positional word is still left
to the command — so this closes the hole without narrowing what the command
accepts.

Two commands are deliberately **not** checked, and each still drops a
flag-shaped word it does not recognize: `robot skills` and `robot eval
--bundle`, whose argument slices start with positional words (a search query,
a bundle directory) and whose own flags are required, so a fused
`--manifest=x` or `--robot=g1-usd` is already refused loudly as a missing flag
rather than silently defaulted.

`adapt identify` counts a CSV row's fields before it parses them. Dropping
the unparsable ones first (`filter_map(|x| x.parse().ok())`) made the
three-field check unfalsifiable from the right: `sed 's/$/,oops/'` over a
well-formed file still reported `58 samples (dead band 0.05 rad/s)`, the same
fit and exit `0`. A row that is not three numbers is now refused by line
number at `1` — the data is what is wrong, not the invocation — in
`eval run`'s shape: `line 2: expected t_s,position_rad,torque_nm`, with
`, and "oops" is not a number` when the width is right and a field is not.

## Why this crate does not depend on `robot-devtools`

SPECS.md §2.3.1 draws a boundary around development-time automation
("no shipping crate depends on it"); `robot-cli` is PLAN.md's shipped
operator surface, not that boundary's tooling, so it does not add
`robot-devtools` to its dependencies even though a `robot deps` command
is named in PLAN.md's proposed surface. That command is listed above as
not implemented rather than implemented against the wrong side of that
boundary.

## Testing

`cargo test -p robot-cli` — 104 tests (102 before the renderer removal of ADR 0039, 99 straight after it; all `test result` lines, 100 re-measured on 2026-11-29 after the trailing-argument refusal added one test, 103 on 2026-11-30 after the unrecognized-flag refusal added three: that the reader tells a fused flag from an unknown one and names both, that a fused or misspelled flag on each `sim` subcommand and on the flagless `motion validate` path is `64` with no output directory created, and the same across `data import`, `motion retarget`, `motion validate --reference`, `eval run` and `train` with nothing read, stored or written. All three fail at `HEAD`; the `sim multibody` case measured exit `3` where `64` was asserted, the run having gone ahead at the default margin. 104 after a fourth test took `adapt identify`'s `args[3..]` pass-through into the same refusal: it measures exit `0` without the check, the fit having run at the default dead band over a well-formed CSV). The per-category figures below were edited by the tests that change removed, not each re-counted: `grep -c '#\[test\]'` on `commands/pipeline.rs` is 28 now against 31 at `HEAD`. Ten of them are the run manifest of
`robot sim fidelity --manifest`: that a run writes a manifest naming the report
by content identity, byte count, both schema versions, run id, every
environment field, the earned evidence state and the four annotations read back
from the file; that a run with no `--source-revision` records
`NotRecorded` with its reason, writes no `source_revision` key, reports
`unnamed_field() == Some("source_revision")` and is refused by
`PromotionLedger::promote`; that a supplied revision is `Determined` and names
the environment; that `unknown`, `UNKNOWN` and blank text are refused before
the battery runs, leaving neither report nor manifest; that a run record
without `--out` is a usage error; that repeating the same run rewrites the same
bytes while a different run record at the same path is refused rather than
overwritten; that a manifest carrying a dotted annotation key is refused with
`robot_artifacts`' own `UnwritableAnnotationKey` message and leaves the `--out`
directory without a `manifest.toml`, while the hyphen-namespaced form of the
same manifest writes; and, at the dispatcher, that `--manifest` without `--out`, a
missing, blank or valueless run-record field, and a run-record flag without
`--manifest` are each refused by name with nothing written. The rest are spread (twenty-eight in
`commands::pipeline`: the `robot-reference/1` CSV round trip, the up-axis
resolution and its reported origin, the refusal of a guessed X-up, that a
stated `--up` applies exactly the conversion its note names, that
`--training` records an operator assertion rather than a verified
permission, and seven on the exit codes above — a missing required
argument in each command that has one, a missing `--map` on both paths
that share it, an unknown `--robot`, a `--up` value that is not an axis, a
stated `--unit` with no scale against the same message over a file whose
unit could not be guessed, each exiting `64`, against the guessed X-up and
the unreadable input that stay `1`, and six on the three optional numeric
flags — one per flag that an unparsable or valueless `--dead-band`,
`--iterations` or `--seed` exits `64` without reading its input or
writing a run directory, and one per flag that the
absent case still resolves to its documented default, and nine on the
string-valued flags and the CSV — that `flag` tells a valueless flag from an
absent one, that a valueless `--robot`, `--license`, `--unit`,
`--up`, `--store`, `--map`, `--out`, `--profile`, `--results` or
`--reference` exits `64` by name without reading, storing or writing
anything, that an absent `--robot` and `--license` still take the
documented default, the G1 and the path-derived identifier, and that a
CSV row with a junk extra column or a junk field is refused at `1` naming the
line where a well-formed file still fits all 60 of its rows) across `main.rs` (dispatch: that an argument past a command's last one is refused by name, not ignored, with `robot replay <dir> --svg out` as the case that used to exit `0`; no
arguments, unknown command, named-but-unimplemented reporting, missing
required argument) and each command module (chunk/TOML auto-detection and
rejection of garbage input, BVH parse-and-validate on a well-formed and a
malformed file, the pendulum benchmark passing at a reasonable timestep
and failing at a deliberately unstable one, numeric-argument parsing and
the distinct usage-vs-failure exit codes for `eval summarize`, multibody
flag validation (`dt`, `steps`, `--out` requires `--floating`, frame and
timestamp caps), the PASS/FAIL/INCONCLUSIVE stance verdict and
byte-identical repeated frame dumps).

Nine of those are `commands::usd_replay`'s entity dimension (`SPECS.md`
Section 9.8.1 item 7, `robot-sim/specs/13-multi-entity-worlds.md` 13.1 item 2):
`build` takes a slice of `CapturedEntity` whose spans are laid end to end in
the scene's declaration order, poses each entity from **its own** `q` span and
its own free root — found by offset, not assumed to be `q[0..7]` or even the
entity's first joint — and refuses, by name, an entity with no floating base,
an unnamed entity among several, no entities at all, and a step vector shorter
than the spans the layout indexes. One unnamed entity is the flat, entity-less
layout of ADR 0015, and `usda` is exactly that case, so the single-entity
output is unchanged: `robot sim multibody --floating --steps 40 --dt 0.001
--out` writes a `replay.usda` byte for byte identical to the one the
pre-entity writer wrote (89 363 741 bytes, compared against a worktree at
commit `152a8b1`), along with identical `replay_playback.usda`, `frames.csv`,
`frames.jsonl` and `run.commit` (and, when the comparison was made, the per-step SVGs that ADR 0039 has since removed). The multi-entity replay has no CLI
caller yet: no `robot` subcommand composes a multi-entity scene, so the
recording path exists and the command surface does not.

`limit_excursion` is deliberately **not** entity-indexed. It returns a tuple
rather than a `Result`, so it cannot refuse a profile that does not match the
`q` it is handed; it stays the single-entity diagnostic of the single-entity
`robot sim multibody` path, and a multi-entity run's per-entity limit
diagnostics are `robot_sim::world::World::limit_fractions_of`.
