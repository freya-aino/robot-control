# Step 08 — Model compilation, asset import and sensors

[Index](README.md) · [Appendix A](appendix-a-citations.md)

**Status**: **USD import exists and is audited; one of this step's MUSTs is
violated.** Sensors: the ideal joint encoders and site IMU of section 9 item 1 exist (`robot_sim::sensors`); noise lives in `robot_perception::noise`, per Appendix B S-06's default.

The official OpenUSD G1 description is the project's model standard (ADR 0015),
and `robot_model::usd` imports it. Audited against the flattened layer on
2026-11-01, the following is **exact**:

- 30 links, with masses identical to the layer and a total of 33.341142 kg to
  the digit;
- all 30 inertia tensors matching `physics:diagonalInertia` rotated by
  `physics:principalAxes` to within 1e-6, so the principal-axes handling is
  right;
- all 29 joints matching on kind, lower and upper limit, maximum velocity,
  effort and axis, with **zero mismatches** — angular quantities converted from
  degrees, which the layer states them in;
- 29 drives, read into `ActuatorSpec::gains` and the joint effort limit, with
  stiffness and damping converted from per-degree to per-radian (Appendix D
  M-26; see [05](05-passive-forces-and-actuators.md)).

**Item 3 is met.** `robot_model::hull::hull_vertices` reduces each mesh collider
to its convex hull **at import**, which is where this item requires it ("at
compile time, never at simulation time"), and `CollisionGeometry::ConvexHull`
carries the result. The 15 mesh colliders reduce from a median of 19116 raw
vertices each to 27061 hull vertices in total, about tenfold, with none
degenerate. `usd::PROXY_LINKS` and the two bounding boxes it fabricated are
gone. Appendix D M-27 is resolved.

The `Mesh` variant survives for an importer that has not reduced its meshes, and
nothing in the collision pipeline contacts it: a concave mesh is not a convex
shape and must not reach a convex-convex routine
([07](07-collision-pipeline.md) item 2). An importer producing it is declaring
the shape unsimulated, and a run's output says how many such shapes it had.

**Item 1 is moot for this model and still open for URDF.** The G1 USD carries
explicit inertias for every link, so geometry-based inference is not needed to
load it. `robot_model::urdf::parse_link` still treats a missing `<inertial>` as
`MassProperties::MASSLESS`, which is the gap item 1 names, and it still applies
to any URDF import.

**Item 2 is unimplemented and now has a measured argument.** The G1 USD gives 30
links and 29 joints where the vendored URDF fixture gives 39 and 38 — the
difference is fixed joints, and it is exactly what a static-fusing pass would
collapse. That count is also why [`World`](../src/world.rs) must take the
actuated-joint mapping from the profile rather than infer it from a degree-of-
freedom offset, which is recorded in Appendix D section 1.7.5.

Sensors: `robot_sim::sensors::SensorSuite` gives noise-free joint encoders and an IMU at any link site (specific force and angular velocity by finite differences of the site pose, one-sample lag stated). The noise injection point follows Appendix B S-06's default: `robot_perception::noise` (white noise, bias random walk, quantization, delay, with a record naming the point and seed). Previously: the sensor-noise injection point was undecided
(Appendix B S-06).

**Goal**: Geometry-based inertia inference as an opt-in import mode, an optional static-body fusing pass, convex-hull reduction for meshes, a sensor type set, and an explicit sensor-noise policy. Covers old §9 and §10.

**Depends on**: [01](01-state-and-coordinates.md) (joint and link topology), [02](02-pure-dynamics-core.md) (mass properties feed inertia inference).

**Reference formulation**: Tag `3.17.0`, commit `800a109a4bdd02cb60404d565db4ae16fb04a53b` (Appendix A, entries 8 and 9). Function definitions, located by name at the pin:
- `src/engine/engine_sensor.c`: `mj_sensorPos`, `mj_sensorVel`, `mj_sensorAcc` (sensor evaluation stages by position, velocity and acceleration).
- `doc/XMLreference.rst` compiler section for `inertiafromgeom` and `fusestatic`. Inertia inference and static fusing are compiler behaviours, documented there rather than in a single named C function. Convex-hull generation is in the compiler and is not pinned to a function in Step 1.
- `include/reference/mjtype.h` and `mjmodel.h` for the sensor catalog.

Evidence tag: `unverified` for every behavioural claim in this step, including the `sensor_noise` injection point (entry 8). The sensor function definitions are located at the pin, but their bodies were not read in Step 1.

**Purity contract**: Inertia inference (volume and mass from geometry) uses `std` and `f64` arithmetic only. No `Matrix`, `RigidPose` or `HashMap` in algorithm functions (FR-6). Import adapters remain in `robot-model`.

**Inputs/outputs**: Input: URDF link inertial and collision geometry, compiler options. Output: a compiled model with inferred or explicit mass properties, optional fused bodies, and convex hulls for mesh collision.

**Done when**: Inertia inference is opt-in and never changes the default import behavior. Static fusing is a caller-selected transform. Mesh collision is always reduced to a convex hull at compile time. Sensor noise is generated at a declared point and recorded as such.

**Status against Done when**: mesh collision **is** reduced to a convex hull at
compile time. The other three clauses are untouched. A run's own output states
which collision shapes were modelled and which were not, and on the G1 it now
reads 33 modelled and 0 not modelled.

**Challenges**: Appendix D **M-27** (**resolved**) — see above and
[07](07-collision-pipeline.md). **M-26** (**defect**, closed) — an angular
drive's stiffness and damping are per degree, and this importer converted the
joint limits and the maximum velocity from degrees but not the gains, so every
drive was understated by 180/pi. A gain is a torque per unit *angle* and
converts the opposite way to an angle; that asymmetry is the whole error, and it
is worth stating here because this step owns the import.

**Open questions**: Appendix B S-05 (exact inference algorithm) and S-06 (sensor-noise location) are both blocking for this step's sensor-noise and inference items. Both are listed in [Appendix B](appendix-b-open-questions.md).

---

## 9. Sensors

1. The sensor types already named across `robot-types`/`robot-model`/`robot-perception` (joint position/velocity, IMU-style accelerometer/gyro, force/torque, contact) cover the robotics-relevant subset of the reference's 55-type catalog [the reference simulator §8]; this revision does not require matching the full catalog (frame sensors on arbitrary objects, subtree center-of-mass/momentum sensors, geometric-relationship sensors) unless a specific task needs one.
2. Whether a per-sensor noise model is applied by the physics engine itself or left to the caller MUST be an explicit, documented choice — not left ambiguous the way the reference's own `sensor_noise` field is (the research agent confirmed the field exists but could not confirm, without reading `engine_sensor.c` further, whether it is auto-applied [the reference simulator §8, flagged unverified]). This project's own existing convention (`StampKind`, explicit sampling-vs-arrival timestamps) already treats delay/uncertainty as data the producer must declare, not something the consumer infers; sensor noise should follow the same discipline — generated at a declared point in the pipeline, recorded as such.

## 10. Model compilation and asset import

1. `robot_model::urdf::parse_link`'s current behavior — a missing `<inertial>` element silently becomes `MassProperties::MASSLESS` — is a real, now-named gap against the reference's own URDF-import compiler behavior: the reference's `inertiafromgeom` defaults to `"auto"` (infer mass/inertia from the attached collision geometry's volume and a density when `<inertial>` is absent) specifically because, in its own documentation's words, "a number of publicly available URDF models [have] seemingly arbitrary inertias" [the reference simulator §9]. `robot-model` SHOULD add geometry-based inertia inference as an explicit, opt-in import mode (never a silent default change to existing behavior, consistent with `SPECS.md` §7.1's "reject unsupported constructs explicitly" ethos already governing this importer) rather than leaving every under-specified link massless.
2. A static-body-fusing pass (collapsing a chain of links connected only by `Fixed` joints into their parent, matching the reference's own `fusestatic` default for URDF import specifically [the reference simulator §9]) MAY be added as a separate, explicit transform a caller opts into — the vendored G1 fixture's 39 links/38 joints (versus what the reference's own compiler would produce from the identical URDF) is the concrete, already-present example this would change. This MUST remain optional, and the reason is no longer an inspection tool: `SPECS.md` §7.3 requires a recorded run's USD layer to carry **each** link's world pose per step and every collision and primitive shape with its link-frame pose, so a fusing pass applied by default would silently drop prims that the replay the specification requires must contain — and that replay, read in external USD tooling, is now the project's visualization answer (ADR 0039, which removed the viewer this clause used to cite). A GPU-batched dynamics pass benefits from fewer, fused bodies, which is why the transform is admissible at all; a caller that opts into it accepts a replay coarser than its model.
3. Mesh collision geometry MUST be reduced to a convex hull before any narrow-phase collision routine sees it, matching the reference's own compile-time `qhull` step [the reference simulator §4, §9] — never at simulation time, and never passing a full concave mesh into a convex-convex collision routine.

## Multi-entity note

[Step 13](13-multi-entity-worlds.md) section 13.3 requires this importer to be
addressable by prim path, and to report a stage's articulation roots when asked
to discover them, instead of implying the stage's `defaultPrim` is the only
robot. Two entities built from one source layer MUST compile to identical
bodies, joints, actuators, limits and collision geometry, differing only in
identity and placement, and the hulls built here are shared between instances
rather than rebuilt per instance — hulling the G1's 15 mesh colliders twice is
duplicated compile cost that also invites two instances which are not bitwise
identical. Instancing lives in the scene layer that sublayers the vendored
robot layer; the layer itself is not edited, exactly as `SPECS.md` Section 9.1
already forbids editing it to add a collider. Interaction volumes are read in
the same pass as colliders under that section's tag discipline, and a tagged
volume the simulator cannot evaluate refuses the run by name; the tag names are
`SPECS.md` C-32. Platform requirement: `SPECS.md` Section 9.8.1 items 1 and 2
and Section 9.8.4 item 5 (`TODO(ME-01)`, `TODO(ME-02)`, `TODO(ME-24)`).
