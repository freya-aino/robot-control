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
| `robot sim multibody [--floating] [--zero-torque] [--dt S] [--steps N] [--out DIR] [--scene FILE] [--actuation drives\|damping\|zero] [--limit-margin RAD] [--integrator euler\|implicitfast\|rk4]` | `robot_sim::world::World` (composite dynamics, exact manifolds, Newton constraint solver) on the vendored G1 USD model with the scene's ground plane (ADR 0015). `--out` writes `robot_viewer::pose` frames (CSV, JSON Lines, SVG) and two `robot_usd::replay` USDA files. A floating run is judged over 2 s on pelvis drop, penetration and settled energy; a shorter run is INCONCLUSIVE |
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
| `robot replay <run-dir> [--svg <out> [--robot g1-usd\|g1] [--every N]]` | Reads a `robot sim multibody --out` frame dump back through `robot-viewer` and checks its timeline; with `--svg`, writes a side-and-front skeleton playback (SMIL, no script) |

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
was pointed at was wrong, and this is what each command does with it:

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
| `adapt identify` | no CSV path (from the dispatcher), a `--dead-band` with no value or a value that is not a number | the CSV cannot be read, a line is not three numbers or carries a field that is not a number, fewer than five samples, or the fit fails |
| `train` | no `--out <dir>`, an `--out` with no value, an `--iterations` or `--seed` with no value or a value that is not a whole number | network initialization or writing the checkpoint fails |
| `replay` | a `--svg` or `--robot` with no value (both checked before the dump is read, and `--robot` whether or not `--svg` asks for a playback), a `--robot` this build has no fixture for, an `--every` with no value or a value that is not a whole number | the frame dump cannot be read, its timeline is invalid, or the playback SVG cannot be rendered or written |
| `sim qualify` | `--dt`/`--steps` absent a value, unparsable, zero or negative | the energy benchmark fails |
| `sim multibody` | the above, plus an unknown `--tier`, `--actuation`, `--integrator`, `--out` without `--floating`, a timestep quantizing to zero nanoseconds, a step count above the cap | the scene, model or output path is unusable, the run diverges, or the stance verdict is FAIL (`3` when a floating run is shorter than the 2 s qualification duration, so the verdict is INCONCLUSIVE) |
| `deploy`, `deps` | — | — (`2` with the reason; see above) |

The optional numeric flags `--dead-band`, `--iterations`, `--seed` and
`--every` are read through the same `parse_flag` helper `sim`'s flags use:
an **absent** flag takes the default documented above, and a flag that is
present with a missing or unparsable value is refused with `64` naming the
flag and the value (`error: invalid --iterations value "foo"`). They are
refused before anything is read or written, so no fit runs, no run directory
is created and no playback is written. `--every` is checked whether or not
`--svg` asks for a playback. Until this change all four silently substituted
their default: `robot train --iterations foo --out d` ran the default 20
iterations and exited `0`.

The string-valued flags are the same three states, through the same wording.
A flag typed with nothing after it — `--robot`, `--svg`, `--license`,
`--unit`, `--up`, `--store`, `--map`, `--out`, `--profile`, `--results`,
`--reference` — is refused with `64` and `error: --svg needs a value`, where
it used to read as **absent**: `robot replay <dir> --svg` skipped the playback
it was asked for, printed "timeline valid" and exited `0`; `--robot` with no
value silently meant the G1; `--license` with no value stored the
path-derived identifier under an operator who was naming one; `--unit` and
`--up` with no value fell back to `motion-io`'s guess. An **absent** flag is
unchanged — every default in the tables above is the default it was. The
boolean flags `--training`, `--floating` and `--zero-torque` take no value
and are read by presence alone, so they are untouched by this.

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

`cargo test -p robot-cli` — 92 tests (thirty-one are in
`commands::pipeline`: the `robot-reference/1` CSV round trip, the up-axis
resolution and its reported origin, the refusal of a guessed X-up, that a
stated `--up` applies exactly the conversion its note names, that
`--training` records an operator assertion rather than a verified
permission, and seven on the exit codes above — a missing required
argument in each command that has one, a missing `--map` on both paths
that share it, an unknown `--robot`, a `--up` value that is not an axis, a
stated `--unit` with no scale against the same message over a file whose
unit could not be guessed, each exiting `64`, against the guessed X-up and
the unreadable input that stay `1`, and eight on the four optional numeric
flags — one per flag that an unparsable or valueless `--dead-band`,
`--iterations`, `--seed` or `--every` exits `64` without reading its input,
writing a run directory or writing a playback, and one per flag that the
absent case still resolves to its documented default, and ten on the
string-valued flags and the CSV — that `flag` tells a valueless flag from an
absent one, that a valueless `--svg`, `--robot`, `--license`, `--unit`,
`--up`, `--store`, `--map`, `--out`, `--profile`, `--results` or
`--reference` exits `64` by name without reading, storing or writing
anything, that an absent `--robot`, `--svg` and `--license` still take the
documented default, G1 USD playback and path-derived identifier, and that a
CSV row with a junk extra column or a junk field is refused at `1` naming the
line where a well-formed file still fits all 60 of its rows) across `main.rs` (dispatch: no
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
`frames.jsonl`, `run.commit` and SVGs. The multi-entity replay has no CLI
caller yet: no `robot` subcommand composes a multi-entity scene, so the
recording path exists and the command surface does not.

`limit_excursion` is deliberately **not** entity-indexed. It returns a tuple
rather than a `Result`, so it cannot refuse a profile that does not match the
`q` it is handed; it stays the single-entity diagnostic of the single-entity
`robot sim multibody` path, and a multi-entity run's per-entity limit
diagnostics are `robot_sim::world::World::limit_fractions_of`.
