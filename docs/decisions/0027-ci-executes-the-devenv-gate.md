# 0027. CI executes the devenv gate, and the gate compiles the optional features

- Date: 2026-11-28
- Tracks: spec checklist 2.2.4 ("CI executes through `devenv test` /
  `enterTest`", previously `[ ]`), acceptance row A-01's open clause ("the
  CI exclusion gate of §2.1 passes"), and `PLAN.md`'s Phase 0-1 deliverable
  "a `devenv test` CI job".
- Touches: `.github/workflows/gate.yml` (new), `devenv.nix` (`enterTest`,
  `scripts.robot-clippy-features`, the `processes` comment).

Status: accepted.

## Context

`enterTest` has existed since ADR 0001 and defines the gate: format check,
clippy with `-D warnings`, the exclusion and services gates, and the
workspace test suite. Nothing ran it automatically. ADR 0001 recorded "no
CI job exists yet in this revision", and `A-01` could not be closed because
its final clause names a CI exclusion gate. The checks were therefore only
as reliable as each contributor's pre-commit hooks, which is exactly the
condition SPECS.md Section 2.2 item 4 exists to rule out.

Two further facts shaped the decision:

1. The gate compiled no optional feature. `robot-sim-gpu`'s `cubecl`
   feature holds the workspace's only `unsafe` blocks, and
   `robot-viewer-app`'s `bevy` feature holds a 424-line binary; neither was
   ever compiled, linted or type-checked by `devenv test`. This is not a
   hypothetical gap: the evidence ledger's 2026-11-15 row records the
   `cubecl`-gated `cpu_gpu_agreement` suite having already rotted against a
   0.1.6 signature change, "invisible to the default gate because the
   feature is off".
2. Running the feature-on *tests* in CI is not possible and should not be
   faked. The GPU agreement suite needs a device and the viewer needs a
   window; a hosted runner has neither.

## Decision

1. **One CI job, one command.** `.github/workflows/gate.yml` installs Nix
   and devenv and runs `devenv test`, nothing else. The job is deliberately
   not expanded into per-check steps: a step list in the workflow would be
   a second definition of the gate, free to drift from `enterTest`. "Passes
   locally" and "passes CI" therefore denote the same environment, resolved
   through the committed `devenv.lock`.

2. **The gate compiles the optional features, and lints them.** `enterTest`
   gains two lines:

   ```
   cargo clippy -p robot-sim-gpu --features cubecl --all-targets -- -D warnings
   cargo clippy -p robot-viewer-app --features bevy --all-targets -- -D warnings
   ```

   Both were run before this decision was recorded and both are clean.
   Neither needs a GPU or a display, because clippy type-checks and lints
   without executing. The same two lines are available interactively as
   `robot-clippy-features`.

3. **The feature-on tests stay out of the automated gate, and say so.**
   They are run by hand on a machine with a device and a display, and the
   run is recorded in `docs/ledger/evidence-ledger.md` with the hardware it
   ran on. An unrunnable check is not silently skipped; it is named, with
   where its evidence comes from instead.

## Consequences

- Acceptance row A-01's CI clause is dischargeable: the exclusion gate now
  runs on every push to `main` and every pull request.
- The rot class that already happened once — a feature-gated test drifting
  out of compilability unnoticed — is caught at the lint stage.
- The gate is slower. The two feature-on lints build `cubecl`/`wgpu` and
  `bevy` from a cold cache; measured on the development machine at
  1 m 09 s and 1 m 16 s respectively, against a warm `target/`. The cachix
  step keeps the Nix side of that off the critical path; the Cargo side is
  not yet cached in CI, and caching it is left to a later change rather
  than guessed at here.
- A CI provider now appears in the repository. It is build infrastructure,
  not a dependency of the robot: SPECS.md Section 2.2 item 7 still holds,
  and nothing in `.github/` is reachable from a deployed binary.
