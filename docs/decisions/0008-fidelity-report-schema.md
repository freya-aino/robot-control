# 0008. Fidelity report schema and battery contract

- Status: accepted; format selected before the writer; schema v10 (the
  `[[contact]]` admissibility change of the third amendment below) is current.
  Schema v10 is the **first version in this record's history that is not a
  battery change**: the battery identifier stays `shared-analytic-v9`, because
  the check set, the canonical tolerances and the horizons are untouched. The
  two version numbers are from here on independent — `schema_version` versions
  the report's format and its admissibility rules, `battery` versions the
  measured content. Schema v9 (battery identifier `shared-analytic-v9`, the
  stepped-`World` contact row of the second amendment below) was the previous
  baseline; schema v8 (the contact, friction-cone and narrow-phase rows) before
  it; schema v7 (`[[probe]]` table for the measured G1 zero-torque probe,
  `shared-analytic-v7`) was the Step 5 amendment; v6 (seventh check
  `pendulum_trajectory`, per-check `sample`, `tolerance_abs` and
  `tolerance_rel` columns) and v5 (`scope` key, per-tier `[[contact]]` rows,
  `BatteryError::CheckFailed`) are the earlier baselines.
  The v10 reader refuses v5, v6, v7, v8 and v9 reports.
- Date: 2026-10-29 (v6 and v7 amendments); 2026-11-01 (v8 amendment);
  2026-11-29 (v9 and v10 amendments).
- Scope: the archival battery is an **analytic subset**. It contains no
  ground-contact check, so no report qualifies the floating-base G1 contact path.
  The sphere/box contact check is deferred until it can be measured inside the
  ADR 0010 range.
- Touches: `crates/robot-sim/src/fidelity.rs`, `crates/robot-sim/tests/fidelity_extension.rs`,
  `crates/robot-sim/Cargo.toml`, `crates/robot-sim/README.md`, `PLAN.md`,
  `docs/decisions/0008-fidelity-report-schema.md`.

The TOML format was selected before the writer in `robot_sim::fidelity` was
implemented, as PLAN.md Section 2 item 15 requires. Version 2 superseded the
ambiguous version 1 reader contract. Version 3 added the articulated energy-drift
check and replaced the dt-scaled free-fall tolerance. Version 4 adds the
`system` label on every check row, validated strictly by the reader against the
canonical system of each check name, and a `FidelityCheck` trait that the battery
runner iterates over. Version 5 adds the top-level `scope = "analytic-subset"`
key, a `[[contact]]` table that states the G1 contact applicability of every
tier from its timestep alone, and `BatteryError::CheckFailed` for plug-in
failures. Version 6 adds the seventh check `pendulum_trajectory` (the 1 rad
pendulum angle series against `oracle::pendulum_closed_form`), the per-check
`sample` index of the measured worst case, and `tolerance_abs` / `tolerance_rel`
for series rows only. Version 7 adds the `[[probe]]` table: one row for the
measured G1 zero-torque fall at `dt = 5e-4` s, with `scenario`, `system`,
`status`, `step`, `error` and `reason`. A failing probe is recorded as
`status = "fail"` and does not change `all_pass`. Versions 1 through 6 are
rejected rather than silently interpreted as a complete production report. The
v6 series rows are abs-only: `tolerance_rel` must be exactly zero, because a
stored maximum raw error and its index cannot reconstruct a pointwise relative
pass decision. These results are source-faithful checks against an analytic
oracle; they are not measured parity with the reference simulator.

## Context

PLAN.md Phase 3 asks for a fidelity harness in `robot-sim`: a `Check` (name,
tolerance, measured value, pass or fail), a `Tier` (timestep, integrator, solver),
and a runner that writes a report through `robot-artifacts`. SPECS.md Sections 5, 7
and 14 require that numerical claims carry their tolerances, that manifests are TOML,
and that artifacts are immutable. The GPU-only checks (`SIMULATION_SPECS.md`
Section 14.2 CPU-vs-GPU agreement, Section 14.4 contact-budget exhaustion) cannot run
until a GPU backend exists and must still appear in the report.

## Decision

1. **Format: TOML through `robot_artifacts::toml`.** The report is written with
   `toml::to_string` and stored with `robot_artifacts::store::write_immutable`. The
   writer is deterministic: no timestamps, no host paths, and floats use the
   shortest round-trip representation. The same battery run twice gives identical
   bytes. A second write of different bytes to the same path is an error.
2. **File name:** `fidelity.toml` in the directory the caller provides.
3. **Top-level keys:**
   - `schema = "robot-sim.fidelity-report"` (string, fixed)
   - `schema_version = 7` (integer)
   - `scope = "analytic-subset"` (string, fixed). The report covers the analytic
     battery only. It is not a G1 or floating-base qualification; any other value
     is rejected.
   - `battery = "shared-analytic-v7"` (string). The suffix versions the battery
     contents (check set, check definitions, horizons, canonical tolerances). It
     changes together with `schema_version` whenever those change, so the
     identifier always names what was measured. Earlier battery identifiers
     (v1–v5) are rejected, not reinterpreted.
   - `tier_set = "declared"` or `"experimental"` (string). `declared` means
     **exactly** `declared_tiers()` in order, including each name, timestep,
     integrator and solver. `experimental` means a nonempty custom tier list
     that is not the declared list; it is never interpreted as a production
     tier result, even when all its checks pass. `run_battery` selects the mode
     by exact tier equality. Both modes use the same check battery and tolerance
     rules. Neither mode permits relabeling the other's tier set.
   - `all_pass = <bool>`: true only if every applicable check in every tier passed.
     Not-applicable entries do not count; for experimental reports this is
     **only an experimental result**, not a production qualification.
   - **Production qualification is `FidelityReport::production_pass()`**, defined as
     `tier_set == declared && all_pass()`. It is the only predicate that may gate
     production use. `all_pass()` alone does not consider `tier_set` and must not
     be used for qualification.
4. **Tier table, one `[[tier]]` per declared tier:** `name` (string),
   `timestep_ns` (integer, exact), `integrator` (string), `solver` (string).
5. **Check table, one flat `[[check]]` per (tier, check) pair:** `tier` (string
   naming a `[[tier]]`), `name`, `system` (string, the physical system the check
   exercised: `standalone_pendulum`, `point_mass_pendulum_articulated`,
   `double_pendulum_articulated` or `free_body_articulated`; the reader rejects any
   value that differs from the canonical system of `name`), `sample` (integer
   step or sample index associated with `measured`: the second crossing for
   `pendulum_period`, the final step for final-state metrics, or the worst sample
   for max-over-samples metrics such as series checks and `aba_rne_closed_form`),
   `tolerance` (float, scalar only) / `tolerance_abs` + `tolerance_rel` (float,
   series only; `tolerance_rel` must be 0.0), `measured` (float), `pass` (bool).
   A non-finite measured value is written as `nan` or `inf` and always fails. A
   flat array is used so the subset parser and writer stay simple.
5a. **Contact table, one `[[contact]]` per declared tier (v5).** Fields: `tier`,
   `system` (always `g1_floating_base_ground_contact`), `status` and `reason`.
   `status` is `not_applicable` or `not_measured`; it is never a qualified value.
   The status is derived only from the tier timestep against the ADR 0010 validated
   G1 stance range `[5e-5, 4e-4]` s (`[50_000, 400_000]` ns). A timestep outside
   that range is `not_applicable`, for example the 1 ms coarse tier. A timestep
   inside it is `not_measured`, because the analytic battery has no G1 contact
   check. The reader recomputes the expected rows from the tiers and rejects any
   mismatch, so a report cannot claim G1 contact at any tier.
6. **Not-applicable table, one `[[not_applicable]]` per declared check that cannot
   run:** `name` and `reason`. No `measured` or `pass` is written for these, so a
   reader cannot mistake them for a pass.
7. **Pass rule:**
   - For scalar checks: `pass = measured.is_finite() && measured <= tolerance`.
   - For series checks: `pass = measured.is_finite() && measured <= tolerance_abs`.
   Every check's measured value is a non-negative error metric, so these apply.
   Series checks require `tolerance_rel` = 0.0, as maximum raw error cannot audit
   a relative pointwise pass rule.
8. **Reader:** `read_report` validates the structure of the stored report only.
   It reads at most 1 MiB plus one byte and rejects larger files before parsing;
   no timestep or report contents can trigger simulation during an archival read.
   It rejects malformed TOML, unknown keys at every table level, mismatched
   schema/version/battery/tier-set/scope, missing or changed production tiers,
   absent, extra or out-of-order battery checks for any tier, wrong scope,
   [[contact]] rows that differ from the canonical applicability, missing or
   negative `sample` indices, a scalar `tolerance` on a series row or
   `tolerance_abs`/`tolerance_rel` on a scalar row, noncanonical tolerance values
   (including nonzero `tolerance_rel` for a series row), contradictory `pass` or
   `all_pass`, and absent or changed not-applicable entries.
   It returns no partially loaded report. The reader **does not re-run simulation**:
   stored measurements are archival claims, not bit-for-bit outputs to recompute
   with a later solver, toolchain or libm. This version has no
   source-commit/toolchain/platform provenance; callers must not claim
   cross-platform bit-identical replay.
   `FidelityReport::reproduce(max_steps)` is an explicit opt-in same-build,
   same-platform comparison; it validates the report, refuses any run whose
   summed integration steps exceed the caller's cap, and verifies that the `sample`
   index matches the fresh measurement. Its failure does not make a structurally
   sound archival report unreadable.
   **Probe rows (v7).** The reader validates each `[[probe]]` row structurally
   only: `scenario` and `system` are the canonical G1 probe labels, `reason` is the
   canonical text, a `fail` row carries a `step` below the 4000-step window and an
   `error` that names a `DynamicsError` variant, and a `pass` row carries neither.
   The reader does not run the probe. `reproduce(max_steps)` re-runs it, counts its
   4000 steps against `max_steps` before running, and refuses a stored row that
   differs from the fresh measurement. A setup failure of the probe is an error,
   never a `pass` row, and a non-finite state is reported as `NotFinite`.
   `write_report_with_id` returns `robot_artifacts::hash::ContentId` for the
   exact stored bytes; `read_report_verified` checks against an independently
   retained expected ID before parsing. A digest stored only alongside an
   editable report is **not** authenticity/provenance or tamper-proof evidence.
9. **Battery and tiers.** The battery is the same set of checks for every declared
   tier:
   - `pendulum_period`: relative error of the measured period against the exact
     elliptic period `T = 4 K(sin(theta0/2)) / omega0` (K evaluated by the AGM),
     with theta0 = 1 rad, the period taken between two upward zero crossings with
     linear interpolation, tolerance 1e-4.
   - `pendulum_trajectory` (v6): the 1 rad pendulum angle series, sampled at every
     integration step over 4 s, compared with `oracle::pendulum_closed_form` at
     dimensionless time `t * sqrt(g/L)` through `oracle::compare_series`. Index 0
     is the initial state; index `n` is the state after `n` steps. Abs-only:
     `tolerance_abs` is 5e-4 rad at `reference` (100 us) and 5e-3 rad at `coarse`
     (1 ms), and `tolerance_rel` is exactly 0. Each row stores the maximum error
     and its `sample` index. The archival reader does not re-run the series, so
     `reproduce` is the only path that checks the stored `measured` and `sample`
     bit-for-bit against a fresh run. This is a source-faithful
     check against an analytic oracle, not measured the reference simulator parity.
   - `pd_equilibrium`: `|theta_end - theta_target|` for a gravity-compensated PD
     pendulum after 20 s, tolerance 1e-4 rad.
   - `aba_rne_closed_form`: max absolute error of the articulated point-mass pendulum
     forward and inverse dynamics against the textbook closed form, tolerance 1e-9.
     This check does not integrate, so its value does not depend on the tier.
   - `energy_drift`: relative energy drift of the undamped pendulum over 10 s,
     tolerance 0.02. The metric is the maximum relative energy drift over all
     samples `max_i |E_i - E_0| / |E_0|`, recording the worst-step index `i`.
   - `articulated_energy_drift`: relative mechanical-energy drift of a two-link
     planar revolute chain (point masses 1.0 and 0.6 kg, lengths 0.5 and 0.35 m,
     initial angles 0.6 and -0.3 rad, released from rest, no torque) over 10 s.
     Kinetic energy is `ArticulatedBody::kinetic_energy`; potential energy is
     `-sum(m g . p_com)` from forward kinematics of the same profile. Tolerance
     1e-2. A divergent integration (a dynamics error) is recorded as a non-finite
     measurement and therefore fails.
   - `free_fall`: relative error `|z_end - z_exact| / |z_exact|` for a free
     articulated body over 1 s, where `z_exact = -g t^2 / 2` and `t` is the
     simulated horizon (a whole number of steps). Tolerance 1e-2, independent of
     `dt`. The semi-implicit integrator's first-order offset is `g t dt / 2`
     against the exact drop `g t^2 / 2`, so the relative error is exactly `dt / t`:
     1e-4 at 100 us and 1e-3 at 1 ms. The check therefore passes up to
     dt = 10 ms over the 1 s horizon and fails above it (2e-2 at 20 ms, 0.2 at
     200 ms, 1.0 for a 3 s step).
   - Declared tiers: `reference` (dt = 100 us) and `coarse` (dt = 1 ms). Both use
     `integrator = "semi-implicit-euler"` and `solver = "explicit-articulated-body"`.
   - **Step budget.** `run_battery` sums the integration steps of every simulated
     check over every tier (`ceil(horizon / dt)` per check) and refuses the call
     with `BatteryError::StepBudget` if the total exceeds `MAX_BATTERY_STEPS`
     (2 000 000). The check runs after tier validation and before any
     simulation, so a pathological tier (for example dt = 1 ns, about 4.5e10
     steps) fails immediately instead of running for hours. The declared analytic
     tiers need 539 000 steps (49 000 at the coarse tier); the v7 G1 probe adds
     its 4 000-step cap, so `run_battery` and `reproduce` budget up to 543 000
     steps in total. `run_battery_with_limit` takes an explicit limit, and
     `reproduce(max_steps)` uses it with the caller's cap.
 10. **Not applicable (recorded, not run):** `cpu_gpu_agreement`
    (`SIMULATION_SPECS.md` Section 14.2) and `contact_budget_exhaustion`
    (Section 14.4). Each has a `[[not_applicable]]` entry naming the missing GPU
    backend.

## Production qualification scope

`production_pass()` qualifies the analytic subset only: the declared tier set ran
and all seven analytic checks (v6) passed. It does not qualify floating-base G1 ground
contact at any tier. The `contact` rows are the statement of that scope, and a
`coarse` `all_pass = true` must not be read as contact evidence.

## Check plug-in contract

`FidelityCheck` is the extension point for standalone numerical checks. Its
`steps(tier)` value is the check's upper bound on integration steps; both
`run_checks` and the archival battery add those values with checked `u128`
arithmetic before calling `measure`. `run_checks` and default `run_battery` use
the 2 000 000-step limit; `run_battery_with_limit` uses its explicitly supplied
limit. `run_checks` also validates the tier's positive timestep, integrator and
solver before measuring. A custom `measure` result of `Some(value)` yields a result row;
`None` means only that this standalone invocation skips that check. Plug-ins report
their own failures as `BatteryError::CheckFailed { name, message }`; the enum is
`#[non_exhaustive]`. It does not
create a `[[not_applicable]]` report entry. Returning `None` from a built-in
check is an error, because the archival battery requires every check at every
tier. The static `not_applicable_checks()` list is the source of archived N/A
rows (currently GPU-only checks).

Custom results returned by `run_checks` are not themselves archival reports,
and the report reader rejects check names outside the canonical battery. To add
a check to archival reports, the check must be added to the battery registry
and the canonical name/system metadata, its tolerance and definition must be
documented here, and both `SCHEMA_VERSION` and `BATTERY` must be bumped. The
built-in registry consistency test keeps its ordered names, physical systems
and tolerances aligned with the archival reader's canonical tables.

## Consequences

- Tolerances are stated in the report next to each measured value. A check cannot
  pass without a measured value.
- Schema changes require a new `schema_version` and an explicit decision record
  or amendment (as with the v2 tier-set change and the v3 check change recorded here).
- Changing a canonical tolerance or a check's physical definition is a schema
  change, not a parameter tweak.
- The v6 series rows record only a maximum raw error and its index. A reader
  cannot rebuild a pointwise relative decision from them, so `tolerance_rel`
  must be zero. A positive relative tolerance needs extra persisted comparison
  evidence first.
- The writer validates the same structure and one-MiB size limit before creating
  a report file; invalid production tiers cannot be emitted as valid archives.
- The writer and reader live in `robot-sim`, which gains a dependency on
  `robot-artifacts`. `robot-artifacts` depends only on `robot-types`, so no cycle
  exists.
- No new third-party crates are added (ADR 0003).
- The battery re-creates the analytic setups of the existing pendulum and
  articulated tests (same masses, lengths and start angles) and measures them
  through the tier's timestep. It does not assert the existing test results.
  The articulated builders (`double_pendulum`, `free_body` and helpers) are
  currently a copy of the `articulated.rs` test fixtures in `fidelity.rs`, not a
  shared module; consolidating them into one `pub(crate)` fixture module is an
  open follow-up.

## Amendment: schema v8, the contact, friction and collision rows (2026-11-01)

`shared-analytic-v7` becomes `shared-analytic-v8`, `SCHEMA_VERSION` becomes 8,
and a v8 reader refuses a v7 report, as each earlier bump has done. The change
is a check-set change, which this record's own rule says requires a new battery
identifier and a new schema version.

**What changed.** Three checks are added, taking the battery from seven to ten:

| Check | System | Oracle | Tolerance |
| --- | --- | --- | --- |
| `plane_normal_force_balance` | `free_body_plane` | `m g`, a closed form | 0.05 relative |
| `friction_cone_bound` | `free_body_plane` | the feasible set `abs(f_t) <= mu f_n` | 1e-9 N |
| `narrowphase_depth` | `convex_pair_geometry` | sphere-pair closed form, and the separating-axis depth of a box pair | 1e-6 m |

All three are oracles of the kinds `crates/robot-sim/specs/04-fidelity-loop.md`
already admits: two closed forms and one feasible-set property. None compares
against a foreign simulator, and nothing in this amendment changes an existing
check, tolerance or horizon.

**Why.** `crates/robot-sim/specs/appendix-d-mathematical-challenges.md` entry
M-20 recorded that every one of the seven v7 checks exercised a one-degree-of-
freedom pendulum, a single free body, or a PD equilibrium, and that nothing in
the battery touched a contact force, a collision routine, the joint-limit solve
or the constraint solver. Eleven of that audit's twenty-four entries were in
exactly that uncovered region. The appendix argued the two facts were related,
and writing these rows bore that out immediately: the first sample of
`narrowphase_depth` exposed a missing two-vertex polytope construction that made
a head-on collision between two convex shapes report no contact at all. The
randomised fuzz tests had never produced that configuration because random
orientations are never collinear.

**Step budget.** The declared tiers now need 583 000 steps against v7's 539 000.
The two plane-contact checks run a 2 s horizon at each declared tier;
`narrowphase_depth` is geometry only and integrates nothing, so it declares zero
steps. The total remains inside `MAX_BATTERY_STEPS`.

**Naming.** A battery check may not have "contact" in its name, and a test
enforces it. The report's own `[[contact]]` rows are about whether G1
ground-contact qualification applies at a tier, and a check whose name collided
with that could be read as claiming it. The new rows are therefore named for
what they measure, which is why the force-balance check is
`plane_normal_force_balance` rather than anything shorter.

**What these rows do not claim.** They qualify the solver and the narrow phase
on single-body analytic setups. They are not G1 ground-contact qualification,
they do not exercise the legacy penalty contact path, and the
`narrowphase_depth` row deliberately measures each collision path only where it
is meant to be exact: the analytic path on spheres, and the general
signed-volume path on boxes. The general path on a curved surface is bounded by
the expanding polytope's face budget, measured at 1.6e-4 on a deeply
overlapping sphere pair at the default budget, which is a property of the method
and is configurable through `robot_sim::options::CcdConfig`. Holding the battery
to a bound the method cannot meet would make the row meaningless.


## Amendment: schema v9, the row that steps a `World` (2026-11-29)

`shared-analytic-v8` becomes `shared-analytic-v9`, `SCHEMA_VERSION` becomes 9,
and a v9 reader refuses a v8 report, as each earlier bump has done. This is a
check-set change, which this record's own rule says requires a new battery
identifier and a new schema version.

**What changed.** One check is added, taking the battery from ten to eleven:

| Check | System | Oracle | Tolerance |
| --- | --- | --- | --- |
| `stepped_world_row_application_point` | `sphere_on_ground_stepped_world` | hand-derived: for a sphere of radius `r` at rest on the plane `z = h`, the witnesses are `(x, y, z - r)` and `(x, y, h)`, the application point is their midpoint (`depth/2` from each), and the normal's lever arm about the centre of mass is `(h - z - r)/2 = depth/2 - r` | 1e-12 m at both declared tiers |

The row is the first in the battery to carry a tier-indexed tolerance that is
equal at both tiers, and the equality is derived rather than left implicit: the
compared relation is an exact geometric identity at any state, so its error
floor is floating-point rounding (below 1e-15 m for lengths of 0.375 m) and does
not scale with the timestep, while the resting penetration that sets the
falsification gap is 3.78e-4 m at 100 us and at 1 ms alike. The row uses the
existing v6 maximum-error row shape (`tolerance_abs`, `tolerance_rel = 0`, a
`sample` index), so the serialized format is unchanged; what changed is that
the reader now decides a row's shape from a declared table of series checks
(`SERIES_CHECKS`) instead of the single name `pendulum_trajectory`, with a test
holding that table against the per-tier declarations.

**Why.** `crates/robot-sim/specs/appendix-d-mathematical-challenges.md` entry
**M-30**, the residual separated from M-20 on 2026-11-29 (that appendix's
section 1.9): none of the three v8 contact rows reaches `World::build_rows`, so
the battery could not see the contact-row convention the stepper applies. All
20 v8 cells were bitwise identical across the M-29 contact-point change, which
is a statement about the battery's coverage rather than evidence about that
change. This row builds a `World` from a one-sphere fixture under declared
`SimOptions` and steps it, so contact detection and `World::build_rows` are on
a battery row's path, and it reads back the `ContactIdentity` record the stepper
wrote rather than a row the check assembled.

**Evidence that it closes the entry.** M-30's acceptance condition is that the
cell must move beyond its own tolerance when the application point is put back
to the pre-M-29 convention. Substituting `point_a` for `Contact::point()` in
`World::build_rows`, in a scratch copy of the tree, moves the cell from exactly
0.0 to **1.8924957937507814e-4 m** at the `reference` tier (sample 1151) and
**1.890059110141451e-4 m** at the `coarse` tier (sample 108) — a failure by
eight orders of magnitude — while the other twenty cells stay bitwise
identical. The substitution was then reverted.

**The weight is deliberately not the cell.** `m g` is invariant under any choice
of application point, so a row whose oracle is the total normal force cannot
falsify the convention; M-30 says so explicitly. The weight balance of the same
fixture is asserted in the module's own test to one percent (measured 7e-7
relative), and `plane_normal_force_balance` keeps the archival force-balance
cell. This also keeps the new cell in a single unit, metres.

**Step budget.** The declared tiers now need 594 000 steps against v8's
583 000: a 1 s horizon at each declared tier, 10 000 plus 1 000 steps. With the
probe the total is 598 000, inside `MAX_BATTERY_STEPS`. Measured cost of the row
itself: 43.7 ms (reference tier) and 3.4 ms (coarse tier), dev profile, 13th Gen
Intel i5-1334U; the whole two-tier battery plus probe is 607 ms.

**Naming.** The rule that no battery check may have "contact" in its name still
holds and is still enforced by a test, so the row that is entirely about a
contact row is named for the quantity it measures: the application point of the
row a stepped `World` built.

**What this row does not claim.** It is a one-sphere analytic fixture, not the
G1, and it is not G1 ground-contact qualification: the `scope` key is still
`analytic-subset` and the `[[contact]]` rows still say `not_measured` and
`not_applicable`. It qualifies the contact-point convention and the per-row
identity record on the path `World::step` takes, at the two declared tiers, and
nothing more.


## Amendment: schema v10, an admissibility change that is not a battery change (2026-11-29)

`SCHEMA_VERSION` becomes 10, a v10 reader refuses a v9 report, and
**`BATTERY` stays `shared-analytic-v9`**. Nothing measured changed: the check
set, every canonical tolerance, every horizon and all twenty-two archival
`[[check]]` cells are bit-for-bit what schema v9 produced. What changed is what
the reader *admits* as a canonical `[[contact]]` row.

**What changed: the `[[contact]]` rows no longer derive applicability from a
timestep window.** `fidelity::contact_applicability` compared each declared
tier's timestep against `dt in [5e-5, 4e-4] s` — the constants
`G1_CONTACT_MIN_TIMESTEP_NANOS` and `G1_CONTACT_MAX_TIMESTEP_NANOS`, both
removed — and recorded a tier outside it as `not_applicable`, meaning "G1
contact is not qualified at this tier". The function is now dt-independent: it
returns `not_measured` at every tier, for the reason that holds at every
timestep, with the provenance of the retired window carried in the row's own
`reason` text. Decision item 5a above, which derives the status "only from the
tier timestep against the ADR 0010 validated G1 stance range", is superseded by
this amendment and kept as history.

**Why.** That window is ADR 0010's, from its section "Stability and the
measured dt range", and ADR 0010's own header says of it: *"The dt-range
measurements below describe the retired penalty path, which is reached by no
command."* The sweep stepped `MultibodyState::step_with_ground` against the
sphere-penalty law of `contact::GroundContact`. The path every current run
takes is `world::World` — composite dynamics, exact manifolds, the unified
constraint solver — with a different contact law, a different integrator entry
point and a different stability frontier. A window measured on one does not
bound the other, so the verdict was gated on a property of retired code. No
window measured on the live path has replaced it and none is invented here: a
re-derivation would not move a single status, because what makes G1 contact
unmeasured is the absence of a G1 contact *check* (`scope` is still
`analytic-subset`), not the timestep. It would buy only the `not_applicable`
label. The nearest live-path record, the G1 floating-stance sweep in
`crates/robot-sim/specs/09-fidelity-tiers.md`, cannot stand in: it has no cell
below 1e-4 s, so the retired window's lower bound would have to be invented;
ten of its twelve cells predate the Appendix D M-29 contact-point change; and
it judges a PD stance by pelvis drop and settled energy, which is not this
battery's metric. The `reference` and `coarse` tiers are also a *measurement*
axis — the timesteps the analytic battery is evaluated at — not run
configurations, so a G1 stance stability frontier was never the right thing to
judge their contact applicability by.

**The one archival cell that flipped.** The `coarse` tier's `[[contact]]`
status goes from `not_applicable` to `not_measured`. That is the removal of a
claim, not the addition of one: `not_applicable` asserted a *non-qualification
bound* — "G1 contact is not qualified at 1 ms" — that the live `World` path has
never supported with a measurement, while `not_measured` states the fact that
does hold at every timestep. `all_pass` reads `[[check]]` rows only and is
unaffected; no `[[check]]`, `[[not_applicable]]` or `[[probe]]` row moved.

**Why this is a schema bump.** The status flip changes what the reader accepts.
An already-written `shared-analytic-v9` report carrying `status =
"not_applicable"` on its coarse row is refused by `from_toml` for disagreeing
with the canonical rows — under the same version label it was written with,
which is exactly the archival hazard a version number exists to prevent. The
report's *meaning*, and what a reader may accept, changed; so the version
moved.

**Why the battery suffix does not travel with it.** This record's own rule for
the suffix is that it names what was measured: the check set, the check
definitions, the horizons and the canonical tolerances. None of those changed,
so `shared-analytic-v9` still names exactly the battery that produced these
cells, and bumping it would assert a battery change that did not happen —
making every v9 report look as if its numbers were superseded when they are
byte-identical to the v10 ones. The two identifiers are therefore versioned
independently from here on, with distinct meanings stated in
`fidelity.rs`'s own documentation, which previously said the suffix "is bumped
together with `SCHEMA_VERSION`" and now states the split: `SCHEMA_VERSION`
versions the report's format **and its admissibility rules**, `BATTERY`
versions the measured content. This is the first schema change in the project's
history that is not a battery change; v2 through v9 each moved both.

**`ContactStatus::NotApplicable` is retained in the API.** The variant still
parses and still serializes as `not_applicable`, documented as retired and no
longer produced by `contact_applicability`. That is deliberate: a stale v9 row
smuggled into a v10 report must fail as *"contact rows do not match the
canonical G1 contact applicability of the tiers"* — a reader-visible
disagreement with a named status — rather than as an unparseable word, which
would report a malformed file for what is actually a superseded claim. A test
holds that path, and a second test asserts that six timesteps spanning and
straddling the retired window (1 000, 49 999, 50 000, 400 000, 400 001 and
10 000 000 ns) all give the same verdict.

**A known limitation this amendment does not fix: the `[[probe]]` row.** The
report's only *measured* G1 contact number is still the v7 probe, and it runs
ADR 0010's penalty law — `MultibodyState::step_with_ground` with
`G1_PROBE_GROUND` (`stiffness` 2e4, `normal_damping` 200, `friction` 0.8,
`friction_regularization` 1e-3), the sweep's own parameters — at `dt = 5e-4` s,
which is **outside** the `[5e-5, 4e-4]` window this module cited until today.
So the one measured G1 row is a measurement of the retired law at a timestep
that law's own ADR never validated. It is left bit-for-bit as recorded, because
it is an archival measured row and re-running it under a different law would be
a new measurement, not a correction of this one; the fact is documented on
`G1_PROBE_GROUND` and recorded here so no reader takes the probe for live-path
contact evidence. Re-siting the probe on the `World` path is a measurement, and
therefore a future battery change with its own battery-identifier bump.

**Cost.** No change: the declared tiers still need 594 000 steps, 598 000 with
the probe, and the whole two-tier battery plus probe is 607 ms (dev profile,
13th Gen Intel i5-1334U) as recorded in the v9 amendment.
