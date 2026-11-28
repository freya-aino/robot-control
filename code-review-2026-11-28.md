# Code review — 2026-11-28

> **Fix status (same day).** **H1 is fixed and tested.** `BridgeConfig::load` now compares the
> file's declared `robot` with `profile.name` and refuses a mismatch by name
> (`BridgeError::RobotMismatch`), with a test that changes only the identity line of the
> committed G1 bridge — leaving a mapping that still validates completely — and a second case
> using a same-family profile whose joint names are identical, which the mapping check can
> never see. Fixing it surfaced a second defect the check exists to catch: the committed
> `assets/bridges/unitree_g1.toml` declared `robot = "unitree-g1-29dof"` while every vendored
> profile name carries the importer's `-usd` suffix (`unitree-g1-29dof-usd`, from the
> 2026-11-15 review's H2 fix), so the only bridge in the repository had been naming a robot
> that does not exist in this workspace — invisible because nothing compared the two. The asset
> is corrected, and ADR 0025, the crate README and the module documentation record the check
> and the correction. Gate re-run after the change: fmt clean, clippy clean, exclusion gate ok,
> `cargo test --workspace` 0 failed, 0 ignored, 1451 distinct tests (the new test is the +1 over 1450).
>
> **Status of the rest, later the same day.** Fifteen of the eighteen findings are on
> `main`; this paragraph is the record of where, so that the file cannot be read as still
> calling them open. **H1** is the paragraph above. **M2, M3, M4, M5, M6, L1, L2, L3, L4,
> L6, L7, L8, L10 and L11** — fourteen — landed in eight commits, `d5fdaa6` (robot-sim:
> the `MINVAL` pivot guard, `rne_vel`'s slice and finiteness validation,
> `HullTopology::try_build`, the implicit-agreement test given a control case, the `Blocks`
> layout comment), `792de79` (motion-validate: the unmatched contact site, the indexed
> slices, the non-finite trajectory boundary, the posture caveat at the point of use),
> `52951a8` (motion-retarget: bounds pinning a variable to an infinity), `714fb38`
> (robot-hardware: L1's duration bounds, plus an exact nanosecond comparison of the
> firmware contract — a defect this review missed, found by a concurrent session while
> reading L1's lines), `0036964` (the crate count and the full-`implicit` status),
> `9f1f4a0` (robot-tasks: the reset that could not describe its own state), `0204822`
> (robot-cli: `--help` per command path) and `003d0d3` (the Bevy B.6 ledger row and the
> automation-log entry). Sixteen tests came with them.
>
> Two findings are **implemented and verified but not yet on `main`**: **M1** (the
> feature-on clippy lines in `enterTest`, measured clean at about 70 s each) and **L9** (the
> `processes` comment), both in another session's worktree, and both stated here as
> unlanded rather than closed. **L5** (`GaussianPolicy::sample`'s panic on an observation
> width mismatch) is open and claimed by the session that owns `robot-learn`.
>
> Three measurement corrections came out of the fix pass. The first is in the gate table
> below, which now carries the duplicate-`test result`-line caveat. The other two are
> recorded in `docs/ledger/automation-log.md`: a later gate run of 1487 passed over 43
> `test result` lines was withdrawn as build-directory contention rather than treated as a
> pass, and a test count is henceforth cited only with its binary count and the revision it
> was measured at, because in a shared checkout the revision can move mid-run.

- Revision reviewed: `df80519` (branch `main`), working tree clean.
- Scope: all 25 workspace crates, source and tests — 241 Rust files, 109,219 lines.
- Method: the full gate re-run from scratch, then a reading pass over every module added or
  changed since the previous whole-stack review (`code_review_15_11_26.md`, revision
  `b500baf` — 14,689 insertions across 141 files), plus repository-level checks on the
  dependency policy, the gates, and the documentation claims. Three findings were
  **proved by a temporary probe test** rather than argued from the source; the probes were
  removed and the tree restored (`git status` clean). The newest commit (`eebec45`, full
  `implicit`) additionally got a dedicated deep pass in which all four 6x6 derivative blocks
  were hand-derived against `composite`'s own `cross_motion`/`cross_force`/`mul_inert_vec`, the
  four recursion stages checked against `com_vel`/`rne`, and `solve_dense_lu` re-implemented
  independently and confirmed on random unsymmetric systems (n up to 35, residual ~3e-15) plus
  zero-leading-pivot and singular cases — the mathematics is correct; M4-M6 and L10-L11 come
  out of that pass. Finding ids (H/M/L) are local to this review and unrelated to the M-xx
  milestone ids in PLAN.md.

## Gate status (measured, this host, 2026-11-28)

| Check | Result |
| --- | --- |
| `cargo fmt --all -- --check` | clean (exit 0) |
| `cargo clippy --workspace --all-targets -- -D warnings` | clean (exit 0), 25 crates checked |
| `cargo test --workspace` | **0 failed, 0 ignored** across 64 test binaries; 1451 `test result` lines, which is 1450 distinct tests plus one duplicate — `checkpoint_is_loaded_by_a_separate_process` re-spawns the test binary and its child prints its own summary for a test already counted, so summing those lines overcounts by exactly one |
| `exclusion-gate` | ok — 107 default-closure entries all workspace paths; 712 lockfile packages, no excluded runtime; 25 manifests, none reach `robot-devtools`; 2 `robot-service/1` + 4 `data-source/1` records valid |
| `TODO`/`FIXME`/`XXX`/`HACK` in `crates/` | 0 |
| `unsafe` | 10 blocks, all in `crates/robot-sim-gpu/src/launch.rs` behind the off-by-default `cubecl` feature; 24 of 25 crates `forbid(unsafe_code)`, `robot-sim-gpu` denies it |

## Verdict

The previous review's record held up: all 7 high and all 15 medium findings are genuinely
fixed, not papered over. The fixes are better than the minimum asked for — `check_activatable`
now refuses envelope width *and* non-finiteness by name before any comparison
(`robot-types/src/bundle.rs`), the supervisor folds severity at **detection** time so a full
fault log can no longer downgrade a tick (`supervisor.rs:471-495`), a required interlock with
no monitor to attest it is treated as **open** rather than skipped (`supervisor.rs:430-450`),
and a non-finite temperature now derates to zero torque instead of granting full torque
(`envelope.rs:127-137`). `forward_kinematics` on a floating profile reaches a named error
instead of `transform_at`'s panic. That is the right direction of travel.

The new work is of the same quality as the old. The box QP (`motion-retarget/src/qp.rs`) is a
textbook primal active-set method with a Bland-style tie-break, KKT-checked over 200
randomized problems; the analytic RNE velocity derivative (`robot-sim/src/derivative.rs`) is
held to central finite differences over all 35x35 entries of the floating G1 at a non-trivial
state and to identical zero at rest; the rotation-group filter replaced a component
approximation and *measures* both against the smooth truth; the two new registry gates
(`services_gate`, `sources_gate`) enforce the evidence discipline by type.

What this review found is smaller than last time and clusters differently. There is **no
high-severity defect in the control or supervision path**. The one finding I would fix today
is a trust-boundary omission in the brand-new robot bridge: the file's declared robot identity
is never compared with the profile it is loaded against — the same "wrong artifact" shape as
the previous review's H2, in the module whose entire purpose is to make a new robot a
configuration artifact. The second theme is **coverage**, not code: the `bevy` and `cubecl`
feature-gated code — including the only `unsafe` in the workspace — is outside `devenv test`,
and the evidence ledger already records one instance of that suite rotting unnoticed.

Counts: **1 high, 6 medium, 12 low** — eleven at the time of review, plus L12, a gate-coverage
defect found the same day while landing the fixes. Nothing requires an architectural change.

---

## High

### H1 — a bridge file's declared `robot` is never checked against the profile

`crates/robot-hardware/src/bridge.rs:160` (`let robot = get("robot")?;`), consumed nowhere.

`BridgeConfig::load` validates the mapping exhaustively — every actuated joint mapped exactly
once, indices dense and unique, command validity agreeing with the profile's firmware
contract — but the `robot` key it reads is stored into `BridgeConfig.robot` and never compared
with `profile.name`. The module's own documentation opens with "A `robot-bridge/1` file **names
the robot it serves**", and ADR 0025 makes the bridge the artifact that pairs a robot with the
wire; the pairing itself is unchecked.

**Proved.** A probe that renamed only the identity in the committed G1 bridge and loaded it
against the vendored G1 profile:

```
PROBE foreign robot name accepted: robot="boston-dynamics-atlas"
```

The joint-name mapping is a strong *implicit* check — a bridge for a robot with different
joint names is refused by `UnknownJoint`/`UnmappedJoint`. But it is exactly the wrong thing to
rely on: two profiles of the same robot family (a 29-DoF G1 and a future variant, or the
fixed-base and floating wraps of one model) share joint names while differing in the identity
the rest of the stack gates on. `robot-cli`'s bundle gate builds its host identity from
`"{name}/{profile_version}"` precisely because the name is the identity.

**Failure:** an operator points the loader at the wrong committed bridge file for a host whose
profile happens to share joint names; the mapping validates, the adapter is built, and the
mismatch is discovered by the robot moving.

**Fix (applied).** `load` compares `robot` with `profile.name` immediately after reading it and
returns `BridgeError::RobotMismatch { bridge, profile }`. Two test cases: the committed G1
bridge with only its identity line changed (the mapping still validates completely, which is
the point), and the unmodified file against a same-family profile renamed
`unitree-g1-29dof-usd-rev2` — identical joints, identity the sole difference, the case the
mapping check cannot see. Comparing `profile_version` as well would be stronger but needs a new
key in the format, so that is a v1-vs-v2 decision rather than a bug fix.

**What the fix exposed.** The committed asset declared `robot = "unitree-g1-29dof"`, and the
vendored profile it is tested against is named `unitree-g1-29dof-usd` — the `-usd` suffix the
previous review's H2 fix gave every imported profile. So the one bridge in the repository named
a robot no profile in this workspace carries, and the first run of the new check refused it.
That is the finding behind the finding: an identity field nothing compares drifts, and nothing
reports the drift. The asset now names `unitree-g1-29dof-usd`, with a comment stating the
constraint.

---

## Medium

### M1 — the `bevy` and `cubecl` feature code, including all the `unsafe`, is outside the gate

`devenv.nix` `enterTest` (fmt check, clippy, exclusion gate, `cargo test --workspace`) runs
entirely with default features. `robot-sim-gpu`'s `cubecl` feature holds the workspace's only
10 `unsafe` blocks (`launch.rs:910-1448`); `robot-viewer-app`'s `bevy` feature holds its
424-line binary. Neither is compiled, clippy'd, or tested by the gate — the clippy log checks
both crates, but only their std-only halves.

This is not hypothetical. The evidence ledger's own row for 2026-11-15 records the outcome:
*"The cubecl-gated `cpu_gpu_agreement` suite had rotted against the 0.1.6
`plane_sphere_contact` signature change (two call sites; **invisible to the default gate
because the feature is off**)."* The same mechanism now covers a second feature and a
pinned-but-fast-moving dependency whose ADR 0024 explicitly accepts API drift risk.

**Fix:** add a feature-on compile check to the gate — at minimum
`cargo clippy -p robot-sim-gpu --features cubecl --all-targets -- -D warnings` and the same
for `-p robot-viewer-app --features bevy`, which need no GPU or display. Device and windowed
*tests* legitimately cannot run in `devenv test`; a compile-and-lint check catches the rot
class that has already happened once. If the native inputs make even that impossible in the
default shell, say so in `devenv.nix` and record the cadence at which the feature-on suites
are re-run.

### M2 — `cop::check` silently drops the load of a contact site it has no spec for

`crates/motion-validate/src/cop.rs:99-101`.

```rust
let Some(spec) = contacts.iter().find(|c| c.site == *site) else {
    continue;
};
```

Every other unknown in this module is reported: a loaded foot with no projectable geometry
makes the frame `NotCheckable` **named per site**, and the module header states "reported,
never a silent pass". But a wrench whose site is absent from `contacts` is skipped entirely —
its force and moment never enter the totals, and its absence never enters `unusable`. The
combined centre of pressure is then computed from a *subset* of the ground reaction and
checked against the support polygon of a subset of the feet, and the frame is reported as
`Checked` with a margin that looks authoritative.

Today's single caller (`validate.rs:142`) derives both `contacts` and the wrenches from the
same `config.map.feet`, so the sets agree; `cop::check` is `pub` in a `pub` module and the
guarantee is not structural.

**Fix:** push the site into `unusable` (or a new `UnknownSite` variant) instead of
`continue`, so an unmatched wrench makes the frame unchecked rather than partially checked.

### M3 — `HumanoidEnv::reset` swallows an extractor failure and reports the previous episode

`crates/robot-tasks/src/env.rs:229-235`.

```rust
if let Ok(s) = self.extractor.extract(&self.world, &self.state, &[], self.time) {
    self.observation = self.observe(&s);
    self.prev_state = s;
}
```

`Environment::reset` has no error channel, so a failed extraction leaves `self.observation`
and `self.prev_state` holding the **previous episode's** values while `self.state` is the new
perturbed configuration. The policy then receives an observation that does not describe the
state it is acting on, and the first step's reward is computed against a stale `prev_state`.
Nothing reports it; the rollout looks ordinary. (`new` correctly returns `EnvError::Extract`
for the same failure — only `reset` is silent.)

Two lines below, the same function copies `observation[..width]` with
`width = observation.len().min(self.observation.len())`, which silently truncates or
part-fills a caller buffer of the wrong width rather than reporting the mismatch.

**Fix:** on extraction failure, put the environment into a state the next `step` reports as
`physics_failure: true` (and therefore terminates the episode with zero reward through
`outcome_task_fn`), or record the failure in a flag `step` consults. A reset that cannot
describe its own state must not be indistinguishable from a good one. Assert the observation
width instead of `min`-ing it.

### M4 — public numeric entry points index caller slices they do not validate

Three spots, same shape: the function validates one argument's width by typed error and then
indexes the others.

- `crates/robot-sim/src/derivative.rs:244` — `rne_vel` returns
  `CompositeError::WidthMismatch` for `qd`, then indexes `cvel[i]`, `pos.cinert[i]` for every
  body and `cdof_dot[j]`, `pos.cdof[j]` for every dof. A `cvel`/`cdof_dot` pair from a
  different model, or from before a model rebuild, panics instead of erroring. It also skips
  the `qd.iter().any(|x| !x.is_finite())` check that both `composite::com_vel`
  (`composite.rs:1028`) and `composite::rne` perform, so a non-finite `qd` handed straight to
  `rne_vel` yields an all-NaN matrix with no `CompositeError::NotFinite`.
- `crates/motion-validate/src/cop.rs:82` — `check` iterates `0..trajectory.len()` and indexes
  `dynamics[f]`; a shorter `dynamics` panics. It also indexes `profile.links[spec.link]` and
  `.expect("validated link")` on `poses.by_index(spec.link)`, so a `ContactSpec` with an
  out-of-range link index panics rather than being refused.
- `crates/robot-sim/src/collision.rs:118` — `HullTopology::build` documents "Triangle indices
  must address `points`" and then writes `adjacency_start[s + 1]`; a face index past the
  vertex count panics.

In a workspace whose convention is "refused by name, never averaged", these are the remaining
places where a caller bug becomes a panic instead of an error. They are all reachable only
from inside the workspace today, which is why this is medium and not high.

**Fix:** validate every slice argument's width against the model (one `if` each, reusing the
existing `WidthMismatch`/`CopFrame::NotCheckable` vocabulary), or make the functions take a
struct that cannot be built at the wrong width. Add `rne_vel`'s missing `NotFinite` check.

### M5 — the new dense LU's singularity guard is 285 orders of magnitude looser than the crate's own, and admits infinities

`crates/robot-sim/src/world.rs:1538`:

```rust
if best.partial_cmp(&1e-300) != Some(core::cmp::Ordering::Greater) {
    return Err(CompositeError::SingularInertia { dof: k });
}
```

The comment says "NaN pivots fail this comparison too, which is the point" — true, but `+inf`
passes, and so does any pivot down to 1e-300. The function this replaces on the implicit path,
`composite::factor_m` (`composite.rs:903`), writes
`if !mat[end].is_finite() || mat[end] < MINVAL` with `MINVAL = 1e-15`, documented as `mjMINVAL`
and used consistently elsewhere in the crate (`composite.rs:276`, `:676`).

**Failure:** at a state where `M + h(diag(kd) + ∂bias/∂qvel)` is near-singular or holds an
`inf`, `--integrator implicit` passes the guard, back-substitution divides by a ~1e-20 pivot,
and `qacc` comes back astronomically large or NaN. The step is taken, and the failure surfaces
one call later as `NotFinite { what: "q" }` from `composite::position` — instead of
`SingularInertia { dof: k }` at the point of failure, which is what `euler`, `implicitfast`
and `rk4` all report, and which `specs/03-integrators.md` cites as a measured diagnostic
("singular mass matrix at 0.58 s" for RK4).

**Fix:** `if !best.is_finite() || best < MINVAL`.

### M6 — the test that certifies the two implicit variants agree cannot fail for that reason

`crates/robot-sim/src/world.rs:1661`,
`full_implicit_equals_implicitfast_when_the_bias_derivative_vanishes`.

The test zeroes gravity, passes `tau = 0`, uses no ground, and gives the free body a purely
translational `qd`. So `qfrc_bias` and `qacc` are identically zero and the body translates at
exactly constant velocity. It then asserts each integrator's `q` separately against
`[0.03, -0.02, 0.01]` — and **never compares the two runs to each other**, despite its name.

**Proved.** Adding `SemiImplicitEuler` and `Rk4` to the loop:

```
test world::tests::full_implicit_equals_implicitfast_when_the_bias_derivative_vanishes ... ok
```

All four integrators pass, so the test measures free translation, not the derivative path. The
evidence it is meant to carry is recorded in `crates/robot-sim/specs/03-integrators.md:76-77`
("the two implicit variants agree to rounding when the bias derivative vanishes") and is
therefore unsupported by the test cited for it. The commit's other two claims — the FD
agreement and the asymmetric free-body damping — *are* properly tested.

**Fix:** compare the two runs' `q`/`qd` to each other directly, and pair the test with a
control state where the two must differ (an angular velocity, which is the whole point of the
bias derivative), so the comparison has teeth. Until then, soften the specs claim.

---

## Low

- **L1 — a bridge file's duration fields panic on overflow instead of being refused.**
  `crates/robot-hardware/src/bridge.rs:217-218` computes `Duration::from_nanos(validity_us *
  1000)` after checking only `> 0`. Proved: `command_validity_us = 9223372036854775807` in the
  committed bridge panics at line 217 (`attempt to multiply with overflow` — the release
  profile sets `overflow-checks = true`, so it panics there too). Every other malformed value
  in this reader is refused by name. Bound the two fields (an hour is already absurd for a
  command validity) and add the refusal to `BadDuration`.

- **L2 — the validator's acceptance comparisons are NaN-false; the refusal lives in another
  module.** `report.rs:435` (`*margin < thresholds.min_cop_margin`), `report.rs:465`
  (`peak > bound`) and the root-drift check are all false for NaN, and
  `validate.rs:122`'s `fold(0.0, f64::max)` *discards* NaN, so a non-finite clip would report
  `peak_acceleration = 0.0` and be `Accepted`. I probed this expecting a fail-open and found
  the opposite: `dynamics::estimate` refuses first — a NaN in either a joint sample or the root
  pose comes back as `inverse dynamics: qdd contains a non-finite value`, for both injections.
  So the gate **fails closed today**, by a check in a different module than the one making the
  decision. `Trajectory::from_reference` (`trajectory.rs:110-151`) accepts
  `JointValue::Scalar { value: NaN }` marked `Valid` and a non-finite root pose without
  comment. Refusing non-finite samples there, by name, makes the property local and robust to
  the dynamics path changing.

- **L3 — `solve_box_qp` accepts infinite *equal* bounds as feasible.**
  `crates/motion-retarget/src/qp.rs:132-137` refuses `lo > hi` and NaN via `partial_cmp`, but
  `lo[i] == hi[i] == f64::INFINITY` compares `Equal` and passes; the start projection then sets
  `x[i] = inf` and the gradient becomes NaN for the whole solve. One extra `is_finite` check on
  an equal-bounds pair closes it.

- **L4 — the derived acceleration bound is posture-blind while the gate is not.**
  `motion-validate/src/dynamics.rs` derives each joint's bound as effort over `M_jj` **at the
  zero posture**, and `report.rs` compares it against the peak acceleration over the whole
  clip at arbitrary postures. For a joint whose effective inertia grows substantially away from
  zero (a knee carrying an extended leg), the bound is optimistic, so the gate is weaker than
  it reads. The derivation is documented honestly; what is missing is that caveat stated where
  the threshold is *used*, or a per-frame `M_jj(q)`.

- **L5 — `GaussianPolicy::sample` panics on an observation width mismatch.**
  `crates/robot-learn/src/gaussian_policy.rs:69`,
  `.expect("input width matches the net")` in non-test code. `Policy::act` returns `Result` for
  the same condition. The `sample` signature has no error channel, so this is a deliberate
  trade; it is worth either documenting as a `# Panics` section or routing through a checked
  constructor so the width is a type-level property.

- **L6 — no command implements `--help`, and the usage text promises one.**
  `crates/robot-cli/src/main.rs:304` prints "robot train, robot adapt, robot replay (see each
  command's `--help`)". Measured: `robot --help` → `error: unknown command "--help"`, exit 64;
  `robot sim --help` → `error: unknown sim subcommand "--help"`; `robot train --help` →
  `error: train needs --out <dir>`; `robot replay --help` → `error: --help: no run.commit
  manifest, so this is not a completed run`. Either implement `--help`/`-h` per command or
  change the line to name the real behaviour (bare `robot <command>` prints that command's
  usage).

- **L7 — the Bevy B.6 qualification has no evidence-ledger row.** `docs/decisions/0024` records
  the measurements thoroughly (117 s clean build, 336-crate enabled closure, a license sweep
  over all 336 manifests, a 400-frame headless replay), and `README.md:163` states "Bevy 0.20.1
  is B.6-qualified". `docs/ledger/evidence-ledger.md` has no row for it — `grep -i bevy` over
  the ledger returns nothing — while the comparable cubecl qualification has two rows and even
  `robot-viewer`'s `viewer-frames/1` storage has one. AGENT.md's evidence discipline asks for
  the ledger row, and `robot_eval::matrix::status` reads that table.

- **L8 — crate-count drift.** `AGENT.md:12` ("a Cargo workspace of 24 crates") and
  `PLAN.md:27` ("Repository: 24 crates") both predate `robot-viewer-app`; the workspace has 25
  members. `README.md`'s crate table is in sync (verified mechanically against
  `Cargo.toml`), and every crate has its README.

- **L9 — `devenv.nix`'s `processes` comment is stale.** It says the viewer is "a PLAN.md Phase
  1/2/5 deliverable, not implemented in this revision" and keeps
  `# processes.viewer.exec = "cargo run -p robot-viewer --bin robot-viewer"` commented out.
  The offline replay viewer now exists as `robot-viewer-app` behind the `bevy` feature; the
  comment and the commented-out line should name it (and the feature) or say why it stays out
  of `processes`.

- **L10 — `robot-sim`'s README now says both that full `implicit` is unimplemented and that it
  is implemented.** `crates/robot-sim/README.md:49` appended `mjd_freeMhat`'s `implicitfast`
  case to the "Not yet implemented" list but left the earlier clause intact, so one sentence
  reads: "Not yet implemented: `Ball` joints; **full `implicit` (the qLU path and
  `mjd_freeMhat`'s free-body gyroscopic block)**; … and `mjd_freeMhat`'s standalone-free-body
  special case under `implicitfast` (full `implicit` covers that body through the global
  derivative)." Two more spots in the same file were missed: line 38's module table lists
  `Integrator` as (`Euler`, `ImplicitFast`, `Rk4`), and line 47 says the `world` path runs
  "semi-implicit Euler, `implicitfast` or RK4 per run". `docs/example-system-mapping.md:23`
  carries the same stale "full `implicit` not ported". These files are cited as audit
  evidence, which is why a contradiction in them matters more than ordinary doc drift.

- **L11 — `Blocks`' doc comment documents the transpose of the layout the code uses.**
  `crates/robot-sim/src/derivative.rs:166` says "entry `[row][6 * c + k]`... stored flat as
  `rows * 6 * nv`", but every accessor uses `row[k * nv + c]` (`col`, `set_col`, `add_col`).
  The sentence also trails off mid-clause after the ellipsis. This is the one piece of
  non-obvious indexing in the module, and the comment as written would lead a maintainer to
  transpose a block.

- **L12 — a commit made from a worktree runs no hooks, and leaves no trace of it (added
  2026-11-28, after the review's own fix pass).** `devenv shell` creates
  `.pre-commit-config.yaml` as a gitignored symlink into the Nix store, and only in the
  checkout it is run from. A git worktree therefore has no config file, and `git commit` there
  fails outright with `error: config file not found: .pre-commit-config.yaml` until the
  committer sets `PREK_ALLOW_NO_CONFIG=1`, which the tool itself suggests. Three consequences,
  in increasing order of seriousness. The hooks (`rustfmt`, `clippy`, the exclusion gate) do
  not run for that commit. The escape leaves no record in the commit, so whether the checks
  were run by hand is knowable only from a human saying so. And AGENT.md both forbids
  modifying the symlink (it is machine-local) and, as of today, describes the worktree-per-
  session arrangement that makes every commit hit this — so the two rules together guarantee
  the gate does not cover the committing path the project now recommends.

  **Measured, not hypothesised:** every commit on `main` between `72d1506` and `96cefc2`
  inclusive was made from a worktree with `PREK_ALLOW_NO_CONFIG=1`, by two different sessions.
  Each was gate-checked by hand instead — `cargo fmt --all -- --check`, `cargo clippy
  --workspace --all-targets -- -D warnings` and the `exclusion-gate` binary — and
  `docs/ledger/automation-log.md` records that for this session's share of them. That is a
  compensating control, not the gate.

  **Fix:** make the config reachable from a worktree rather than exempting worktrees. The
  smallest version is a committed `.pre-commit-config.yaml` (or a committed file the symlink
  points at) so every tree has one; the alternative is a `devenv` hook that creates the symlink
  on entry to any worktree of this repository. Either is a `devenv.nix` change and so belongs
  to whoever owns that file. Until then, a worktree commit's checks rest on the
  automation-log entry, which is why this is a finding rather than a note.

---

## Checked and found sound

Recorded so the next review need not redo it:

- **The previous review's fixes.** All 7 highs re-verified in the source: the activation gate
  (H1) and the per-robot USD profile identity (H2, three distinct `robot_profile` strings), the
  skill selector's protective fallback (H3), the supervisor's detection-time severity fold
  (H4), and the hostile-file readers (H5-H7).
- **`derivative::rne_vel`'s mathematics**, checked two ways: all four 6x6 blocks hand-derived
  against `composite`'s `cross_motion`, `cross_force` and `mul_inert_vec` (every entry
  correct); the four recursion stages checked against `com_vel` and `rne`, including the
  Free-joint translations-before-rotations staging and the `cdof_dot[j] * qd[j]` product rule;
  `Blocks::copy_row`'s `split_at_mut` aliasing correct in both directions. The FD test spans
  all 35x35 entries on the floating G1 at a non-trivial posture and velocity (worst relative
  disagreement < 1e-6), with a second test asserting identical zero at rest.
- **`solve_dense_lu`** re-implemented independently and confirmed on random unsymmetric systems
  up to n = 35 (residual ~3e-15), a zero-leading-pivot case and a singular case; the
  `A = M + h(diag(kd) + ∂bias/∂qvel)` assembly has the right sign and orientation, and
  `robot sim multibody --integrator implicit` runs the G1 stance sanely. Only the singularity
  threshold is wrong (M5).
- **`solve_box_qp`** — infeasibility and non-finiteness refused by name, blocking bounds landed
  on exactly, lowest-index multiplier release, iteration cap reported with a feasible iterate,
  KKT asserted over 200 seeded problems including unbounded sides.
- **The two registry gates.** The dispatch in `exclusion_gate.rs:97-102` sends `data-source/1`
  records to `sources_gate` and leaves everything else — including a missing or unparsable
  record — with `services_gate`, whose `MissingRecord`/`Record`/`WrongFormat` refusals cover
  those cases; a record cannot evade both gates by declaring an unknown format. Digest pinning
  is gated on `code_inspected` or better in both directions.
- **The dependency policy.** `[workspace.dependencies]` is empty; `bevy` and `cubecl` are the
  only third-party crates, both pinned with `=`, both optional and off by default, each with an
  ADR; the exclusion gate confirms the default closure is 107 workspace paths and that none of
  the 712 lockfile packages is an excluded runtime.
- **`check_activatable`** (`robot-types/src/bundle.rs`) — widths, finiteness, profile match,
  mode qualification, narrower-than-host containment, latent-decoder presence. One nit not
  worth a finding: an inverted bundle position range (`lo > hi`) passes as vacuously narrower.
- **`ContactSupport::from_confidences`** (`robot-perception/src/attitude.rs`) — an uncertain
  sensor degrades to `Unknown` and never asserts flight; "no sites" is `Unknown`, not
  "airborne".
- **`filter_quats`'s** tangent-space path and `unwrap_branch`'s branch selection, including the
  identity-axis degenerate case, with the retired component filter kept as the measured
  comparison reference.
- **`load_from_blob`** (`robot-skills/src/manifest.rs`) and `robot-viewer`'s
  `viewer-frames/1` round trip — store-verified bytes, non-UTF-8 refused, then parsed under the
  same bounded-TOML limits as a file, with the cross-format bit-for-bit frame check on read.

## Process note

The H1 fix was finished in a git worktree
(`.claude/worktrees/b6-h1-bridge-identity`, branch `worktree-b6-h1-bridge-identity`, based on
the local `df80519`) rather than on `main`. AGENT.md's workflow rules ban that unless the user
asks; the user asked, because a second Claude session was editing the same checkout
concurrently. Per AGENT.md:129 this is stated here rather than left implicit: `main` is the
integration point, each worktree fast-forwards it when a unit is done, and nothing is committed
until the user asks. The review itself (everything above) was done against the main checkout at
`df80519`, which is the same tree.

During the session the tracked `code_review_15_11_26.md` — the previous whole-stack review,
committed in `131e693` — twice disappeared from the main checkout's working tree. It was
restored both times with `git checkout` and verified byte-identical to `HEAD` by hash. Both
disappearances coincided with a `cargo test --workspace` run, which made the test suite the
first suspect. **It is not the cause, and this is not a defect in this repository.** What was
ruled out, each by measurement rather than argument:

- Running all 25 crates' suites one at a time, checking for the file after each: present
  throughout.
- A full `cargo test --workspace` inside a clean, isolated worktree — the only configuration
  the per-crate runs do not cover, and the one that would expose cross-crate parallelism or
  `checkpoint_is_loaded_by_a_separate_process`'s re-spawn of the test binary: 64 test binaries,
  1452 passed, **file present afterwards**.
- `grep -rn 'current_dir()' --include='*.rs' crates/` returns nothing, so no test resolves a
  path against the working directory; every `remove_file`/`remove_dir_all` in the workspace is
  rooted in `std::env::temp_dir()`.
- The shared stash stack is empty, so nothing was stashed (with or without `-u`).
- The stale worktree registered at `/tmp/junie/session-261027-164549-f5uj/wt4` is inert: the
  directory no longer exists on disk, its last reflog entry is 2026-10-27, and no
  Junie/JetBrains/file-watcher process is running. It is parked at `9823b41`, an ancestor that
  predates the file — but a tree-sync to that commit would also have removed the 30 commits'
  worth of files added since, and `git status` showed exactly one deletion and nothing else.
- The concurrent Claude session states it made only read-only calls and worked in its own
  worktree.

The remaining explanation is an actor outside the repository, acting on the main checkout while
two sessions shared it. The mechanism is unidentified and the event did not recur once each
session moved into its own worktree.

**Note added 2026-11-28, and a withdrawn explanation.** A related hazard was identified the
same day and is worth recording next to this, but it is *not* the explanation: two sessions
working in the **same checkout** share that checkout's HEAD and index, which is how one
session's commits landed on a branch another session had switched to. Git **worktrees** do not
share HEAD — verified directly here, each of `.git/HEAD`,
`.git/worktrees/b6-spec-closure/HEAD` and `.git/worktrees/f2-main/HEAD` is a separate file — so
a session in its own worktree cannot move another reader's HEAD, and the sessions that were in
worktrees are excluded from the hazard.

I briefly offered that hazard as an explanation for a `git status` read of mine that I could not
reconcile, and I withdraw it: I cannot point to a specific read of this review's that it
corrupted, the reads I can reconstruct are all accounted for by another session's concurrent
edits, and the one branch switch I did observe in the main checkout announced itself in
`git worktree list` at the time. An explanation that cannot name the read it explains is not
better than no explanation.

So the observation above stands as it was: **observed twice, restored twice, not reproduced,
mechanism unknown.** It is the second unattributed event in that checkout that day, and if the
two share a cause, replacing "unknown" with a mechanism that does not hold would bury the only
lead. `sudo fatrace -f D` would name the deleting process
directly; it is not installed here and needs `CAP_SYS_ADMIN`, so that is the user's call rather
than something to run unprompted. Recorded here because a tracked file vanishing twice deserves
a record, not because anything in `crates/` does it.

Per AGENT.md's automation discipline, this review was produced with development-time
automation (Claude Code, Claude Opus 5) and warrants an entry in
`docs/ledger/automation-log.md` naming this file as its artifact. The three probe tests used
as evidence (H1, L1, L2) were temporary and have been removed; `git status` is clean and the
gate was re-run after restoration.
