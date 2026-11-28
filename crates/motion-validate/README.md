# motion-validate

Validation of a retargeted robot reference against its human source, its
robot and a tracking simulation, per SPECS.md §8.2 items 8 and 9 and §8.3.
Depends on `robot-types`, `robot-model`, `robot-sim` (inverse dynamics and
the tracking world), `motion-process` (human forward kinematics),
`motion-retarget` (the map the reference was made with) and
`robot-artifacts` (content IDs and the manifest's TOML).

## What's here

| Module | Contents |
| --- | --- |
| `trajectory` | A `RobotReference` record as arrays, with central-difference velocity, acceleration and jerk, and the base's body-frame twist and its rate |
| `kinematic` | Per-frame normalized endpoint error (against the map's own targets), root drift, planted-foot slip |
| `dynamics` | Floating-base RNE inverse dynamics through `robot-sim`, the base wrench distributed least-norm over the planted feet, joint torques after distribution, unsupported base force with no contact; position, velocity and torque-speed envelope checks |
| `contact` | Contact consistency: labelled-but-lifted and unlabelled-penetrating feet, unsupported base force, pulling contacts, contacts outside the friction cone |
| `cop` | Centre-of-pressure support: the combined CoP (distribution-independent, fixed by the base wrench) against the support polygon projected from the planted feet's declared collision geometry; per-frame `Checked` with a signed margin, `Unloaded`, or `NotCheckable` naming every foot whose contribution could not be used — no projectable geometry, no declared `ContactSpec`, or a link outside the profile |
| `tracking` | Simulated tracking in `robot-sim`'s `World`: declared drives, or an inertia-scaled PD with optional inverse-dynamics feedforward; fixed or floating base on a ground plane; per-frame error, fall detection, per-task-label results |
| `report` | `ValidationReport` (kinematic, dynamics, summaries, contact, tracking as separate fields), `AcceptanceThresholds`, `Verdict`, `RejectionReason` with stable codes |
| `validate` | `validate`: the whole of §8.2 item 8 in one call |
| `package` | `reference_id` (content ID of a canonical text form), `manifest` (the `motion-curation/1` TOML: accepted and rejected references, rejections with codes, frames and messages) |

## Decisions worth knowing

**No single pass/fail field.** §8.3: "A validation report must separate
kinematic error, dynamics violations, contact consistency and task
success... No universal fidelity percentage is a release criterion." The
verdict comes from `ValidationReport::evaluate` against thresholds the
caller supplies, and a rejection names every violating frame.

**Torques need the contacts.** Inverse dynamics alone gives the torques
for a robot bolted at the pelvis. The base wrench the motion needs has to
come from the ground, so it is distributed over the feet the reference
labels as planted. The split is least-norm, with moments weighted by
`1 / moment_length²` against forces. Tests check that a standing G1's
estimated foot forces sum to its weight to 1e-6. A hovering reference with
no contact needs its full weight from nowhere, and a ballistic one needs
no force at all.

**The distribution is an estimate.** It does not enforce unilaterality or
friction. `contact` checks the estimate against both, and a two-foot
violation is reported as found, not as proof that no split works.

**Tracking measures one controller.** A reference this PD (or the model's
drives) tracks is not thereby feasible for every controller. One it fails
is a reference to look at, not proof that no policy could track it.
Results are per task label, so a clip's jab can pass while its hook fails.

**PD gains are bandwidths.** Fixed N m/rad gains under an explicit step
are unstable on a light wrist and soft on a hip. The PD acts in
acceleration units scaled by each joint's effective inertia
`1 / (M⁻¹)ⱼⱼ`, so a bandwidth and damping ratio mean the same on every
joint.

**Rejected examples are kept.** The curation manifest lists rejected
references with every reason's code, frame (−1 when not frame-specific)
and message, so a threshold change can revisit them.

## Limits

- The torque-speed check uses each actuator's envelope through its
  transmission. A joint with no actuator gets its torque reported but no
  envelope check.
- Centre-of-pressure limits are checked against a support polygon derived
  from the feet's **declared collision geometry** (box corners, hull
  vertices, sphere centres, cylinder axis endpoints — the curved shapes
  conservative rather than inflated by radius), so the profile needed no
  new field. The per-foot wrench split is a least-norm estimate, so the
  check judges the **combined** CoP, which the base wrench fixes whatever
  the split. A loaded foot with no projectable geometry makes the frame
  `NotCheckable` by name and rejects unless `allow_unchecked_cop` is set —
  a missing polygon never silently passes. So does a contact wrench at a
  site the caller declares no `ContactSpec` for, a spec naming a link the
  profile does not have, and a `dynamics` slice shorter than the
  trajectory: a centre of pressure computed from part of the ground
  reaction, or against the polygon of part of the feet, must not be
  reported as `Checked`.
- Acceleration and jerk now gate as well as report (project-owner
  direction, 2026-11-15): `dynamics::derived_motion_limits` derives each
  joint's acceleration bound from the profile's own declarations — the
  declared effort limit over the joint's effective inertia `M_jj` at the
  reference posture, read off one inverse-dynamics column and checked
  against the composite-rigid-body diagonal by a cross-algorithm test —
  and the jerk bound as that over the actuator's declared command latency.
  Never invented numbers: a joint with no effort limit, no actuator or a
  zero latency gets an unbounded slot that never rejects, stated rather
  than guessed. `AcceptanceThresholds::motion_limits` is optional
  (`None` keeps the old report-only behaviour), a width mismatch rejects
  as `motion_limits_width`, and violations reject with
  `acceleration_excess`/`jerk_excess` naming the joint.

## Testing

`cargo test -p motion-validate`: 32 tests (measured 2026-11-28 at 152a8b1 with `cargo test --offline -p motion-validate`: 32 passed, 0 failed in the lib unit tests; 0 doc tests). They cover:
- a point mass over a box sole with the hand-computed CoP margin (+0.04 m
  centred, −0.05 m with the sole shifted past the body), the standing G1's
  CoP inside its sole spheres, a 20 m/s² sideways acceleration pushing it
  more than 0.5 m outside, the `NotCheckable` and `Unloaded` paths, and the
  `cop_outside`/`cop_unchecked` rejection codes;
- the G1's standing weight carried exactly by its feet;
- hover flagged and free fall not;
- the torque envelope;
- standing consistent, a lifted labelled foot flagged, a hover flagged, and
  sideways acceleration on one foot leaving the friction cone;
- a bolted G1 elbow swing tracked to under 0.01 rad RMS with feedforward,
  and an impossible 20 Hz swing not tracked;
- a floating G1 standing 400 steps without falling;
- verdicts per frame and per skill, with missing tracking refused when
  required, and limit excess against the declared range;
- reference IDs that are stable and sensitive to every sample, and the
  manifest round-tripping with codes;
- a retargeted standing reach validated end to end and accepted.
