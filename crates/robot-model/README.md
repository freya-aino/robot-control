# robot-model

The kinematic tree, inertias, actuator limits, sensor placement and the robot
profile of SPECS.md Section 7.1. Depends on `robot-types` and `robot-usd`
(the latter for the OpenUSD import in `usd`).

## What's here

| Module | SPECS.md anchor | Contents |
| --- | --- | --- |
| `pose` | — | `RigidPose`: a local, un-named translation+rotation, deliberately distinct from `robot_types::frames::Transform` (see below) |
| `joint` | §7.1 | `JointKind` (revolute/continuous/prismatic/fixed/free), `JointLimits`, `JointSpec` with explicit sign/zero-offset conversion |
| `link` | §7.1 | `MassProperties`, `InertiaTensor` with a physical-plausibility check, `CollisionGeometry` (sphere/box/cylinder/convex-hull vertices/mesh-by-reference) |
| `actuator` | §7.1 | `Transmission`, a two-corner `TorqueSpeedEnvelope`, `PdGains`, a single-pole `ThermalLimits` model |
| `sensor` | §7.1 | `SensorKind`, `DiagonalCovariance`, `MissingDataBehavior` as an explicit per-sensor declaration |
| `profile` | §7.1 | `RobotProfile`: identity uniqueness, dangling-reference checks, joint-graph-is-a-tree validation, and the stricter `activate()` gate (extension strictness + independent e-stop) required before a control path |
| `kinematics` | §6 | `forward_kinematics`: one unambiguous computation over the validated tree; `forward_kinematics_floating` for a floating-base profile, taking the free joint's pose explicitly |
| `eig` | — | `eig3`/`eig3_tol`: symmetric 3×3 Jacobi eigendecomposition (`Eig3`), used by `InertiaTensor::is_physically_plausible` for the principal-moment triangle inequality |
| `hull` | robot-sim spec 08 item 3 | `hull_vertices`: incremental convex hull of a point cloud, returning the hull's vertex indices; reduces mesh colliders at import, with coplanar and collinear input handled by dimension. `hull_faces`: the same construction's outward-wound triangles, for the consumer that needs the surface (robot-sim's hull topology for hill-climbing support and the plane-hull contact manifold); `None` for a cloud with no solid hull |
| `urdf` | §7.1 | A minimal authored XML reader plus the URDF kinematic/mass subset this project supports |
| `importer` | — | `ModelImporter` trait (associated `Error`) as the plug-in seam for description formats; `UrdfImporter` wraps `urdf::import_from_str` without changing it |
| `usd` | §7.1, §9.8.1, ADR 0015 | Builds a `RobotProfile` from an OpenUSD robot layer read with `robot-usd`: links and masses from `physics:*`, revolute joints with their frames, limits, drives and gains, and the collision shapes. Refuses anything outside that subset by name. `import_fixed_base_at` imports a named prim path instead of the stage's `defaultPrim`, and `articulation_roots` reports what a stage carries — together the multi-entity composition of §9.8.1, exercised on `assets/scenes/examples/two_g1_bout.usda`, whose two G1 entities import to identical profiles up to the prim path each hull records |
| `scene` | §9.8.1 | `SceneComposition`: the entities a scene declares, in a stable declared order (`EntityId` is the index), each an `EntityDecl` of a `Name`, an untouched `RobotProfile` and a `RootPlacement` — "a named instance of a robot profile with a root placement and nothing else". The scene owns the placements, so one profile placed twice gives two entities differing only in identity and placement, and nothing couples a profile to a scene or a placement to a profile. Behind the default-on `multi-entity` feature (§9.8.6 item 3). Declaration only: applying a placement is `robot-sim`'s, as the root body's initial `q` |
| `volume` | §9.8.4 | `InteractionVolume`: a named region over the same collision primitives as a collider, with a kind (region, zone, boundary) and an attachment (a link, or the scene). It produces signals and never forces — no mass, no inertia, no contact law — and `contains_point` answers the three bounded primitives while returning `None` for a hull or mesh rather than guessing, because those are robot-sim's proximity queries to answer |
| `fixtures` | §3 | Vendored real-robot descriptions built into validated `RobotProfile`s: Unitree's G1 humanoid, 29-DOF rev 1.0, from the URDF (`unitree_g1_29dof`), from the URDF with a floating base (`unitree_g1_29dof_floating_base`), and from the official OpenUSD layers, fixed-base and floating-base (`unitree_g1_29dof_usd`, `unitree_g1_29dof_usd_floating_base`); Unitree's Go2 quadruped (`unitree_go2_12dof_usd`) and H1 humanoid (`unitree_h1_19dof_usd`) from their official OpenUSD layers at the same pinned commit, each with a `_floating_base` variant |

## Why attached-agent discovery is not here

The offline part of SPECS.md §7.7 lived in this crate as `discovery` from
2026-11-15 to 2026-11-29 and now lives in
`robot_devtools::discovery`. §7.7 says its offline, simulated and web parts
"are development tooling under U1 of Section 2.3.1" and that "no part of the
method runs in the control path, in the supervisor of Section 12.1, or on a
robot host outside commissioning"; §2.3 places U1 in `robot-devtools` and
calls an edge from `robot-control`, `robot-hardware` or `robot-skills` to U1
tooling "a policy violation". `robot-control`, `robot-hardware` and
`robot-supervisor` all depend on this crate, so a discovery module here was
compiled into the control path and callable from it — below the resolution of
the exclusion gate, which checks crate edges, not modules. Moving it makes
the containment structural and is the structural half of row A-50. Nothing
was lost: `robot-devtools` depends on this crate, so discovery still reads
profiles, fixtures and `forward_kinematics` from here.

## Why `RigidPose` instead of `robot_types::frames::Transform`

`Transform` exists so that genuinely cross-cutting, named project frames (the
world frame, a sensor's output convention — the things C-04 settled, ADR 0022)
can't be silently composed across a mismatch. A joint's origin, a sensor's
mounting offset and a collision shape's placement aren't that: each is
structurally local to exactly one link. Inventing a synthetic `FrameId` per
link to satisfy `Transform`'s checking would only relabel "the parent link's
own frame" without adding information — and it very nearly produced a subtle
bug during development (an early version of `forward_kinematics` assumed a
link's index coincided with `FrameId::WORLD`'s index, which is false in
general). `RigidPose` is the deliberately un-named equivalent for the local
case, and `forward_kinematics` composes `RigidPose`s, not `Transform`s.

## URDF import: what's supported and what's named as unsupported

Supported: `<link>` with `<inertial>`/`<collision><geometry>`
(box/sphere/cylinder/mesh-by-reference), `<joint type="revolute | continuous |
prismatic | fixed">` with `<parent>`/`<child>`/`<origin>`/`<axis>`/`<limit>`.

Rejected **by name**, never silently dropped (SPECS.md §7.1: "Unsupported
model features must be rejected explicitly rather than silently dropped"):
`floating`/`planar` joint types, a `mimic` element, and any `<transmission>`
block. A real actuator's transmission ratio, gains, thermal curve and command
latency are not in URDF at all — `urdf::placeholder_actuator` exists only for
fixtures and says so in its own doc comment; a real profile authors
`ActuatorSpec` values from the vendor's documentation.

`urdf-rs` (Appendix B.2.4) remains the shortlisted long-term candidate; this
module is the authored interim path required because Appendix B.6 admits no
dependency until it clears qualification, and because "the platform owns
semantic validation" regardless of which parser eventually supplies the raw
XML tree.

## The vendored Unitree G1 fixture

`fixtures::unitree_g1_29dof()` builds a validated `RobotProfile` for
Unitree's G1 humanoid, 29-DOF revision 1.0, from a vendored URDF — see
`assets/robots/unitree_g1/PROVENANCE.md` at the repository root for the
exact source commit, license (BSD-3-Clause, Unitree Robotics), SHA-256,
and what was checked (no `mimic`/`transmission`/`floating`/`planar`
constructs) before vendoring it.

This is a kinematics-only fixture, deliberately. Its actuators are all
`urdf::placeholder_actuator` (joint limits standing in for a real
envelope — URDF has no transmission/gain/thermal/latency data at all),
and its `FirmwareContract` declares `has_independent_estop: false`
because this crate has no cited, verified source for the real robot's
e-stop circuit — not because the real G1 lacks one. `.validate()`
succeeds; `.activate()` correctly fails with `NoIndependentEstop` until
a real, cited firmware contract replaces this one. Use it for forward
kinematics, IK retargeting (`motion-retarget`) and inspection
(`robot-viewer`), not as a claim this profile is safe to drive hardware.

No mesh geometry is vendored for the URDF path — its `.STL` references are
kept as opaque strings, same as any other imported URDF. The mesh colliders
the simulator contacts come from the vendored OpenUSD layer, reduced to
convex hulls by `usd` (ADR 0015).

`fixtures::unitree_g1_29dof_floating_base()` builds on the same import:
it adds an explicit, massless `world` link and a `JointKind::Free` joint
(see below) re-rooting the profile there instead of at `pelvis`, so the
pelvis gains six unconstrained degrees of freedom against world rather
than being implicitly fixed. It still only `.validate()`s, for the same
reason — no cited firmware contract exists either way.

## `JointKind::Free`: the floating base, as a simulation-time construct

`JointKind` gained a fifth variant, `Free` (six degrees of freedom:
translation plus rotation), specifically to let a profile's root attach
to an explicit `world` link rather than being implicitly welded to
whatever frame holds it. It is **never importable from URDF** — the
importer's rejection of a `floating` joint type by name is unchanged —
because `crates/robot-sim/SIMULATION_SPECS.md` Section 1.6 treats a
floating base as a decision the simulation layer makes, not a fact a
robot's own description file asserts about itself.

A `Free` joint has no single axis and no single scalar value, unlike
every other kind here, so two things had to change rather than just
grow a new `match` arm: `JointSpec::validate`'s degenerate-axis check
now only applies to the three single-axis kinds
(`JointKind::has_single_axis`), and `JointSpec::transform_at` —
which takes one `f64` — panics loudly on a `Free` joint rather than
guessing, with a message pointing at `robot_sim::articulated`'s own,
richer position representation. `forward_kinematics` no longer inherits
that panic: on a floating-base profile it returns
`KinematicsError::FreeJointNeedsBasePose` by name, and
`forward_kinematics_floating` takes the base pose explicitly — the free
joint composes the supplied pose exactly as a scalar joint composes its
motion, the scalar joints keep their one value each, and on a profile
without a free joint the same call is the fixed tree rigidly carried by
the base pose (which is what `robot-tasks`' extractor and the viewer
each previously composed by hand). The dynamics solver that integrates
a floating base (`robot_sim::articulated::ArticulatedBody`) still reads
`Free`'s position directly, never through `transform_at`.

`RobotProfile::dof()` also had a real, if currently invisible, bug this
surfaced: it counted actuated *joints*, not their *degrees of freedom*,
which was silently correct only because every joint kind before `Free`
contributed exactly one. It now sums `JointKind::dof_count()`, which is
numerically identical to the old behavior for every profile without a
`Free` joint (i.e. every profile that existed before this change) and
correct for the ones that do.

## Two defects this crate owns, found by the simulation audit (2026-10-31)

The mathematical audit recorded in
`crates/robot-sim/specs/appendix-d-mathematical-challenges.md` read this crate's
mass-property and joint layers alongside `robot-sim`, because the solver
consumes them directly. Two entries are owned here, both measured, both
reachable through a profile that `validate()` accepts.

**M-02 — a declared joint `axis` that is not unit length is accepted, and
breaks `v = S qdot`.** `JointSpec::validate` requires only that the axis have a
usable direction (`axis.normalized(1e-12).is_none()` is the rejection test), and
`urdf::parse_joint` stores `<axis xyz="...">` verbatim. But `transform_at` — and
`robot_sim::articulated::joint_transform` with it — **normalises** the axis,
while `robot_sim::articulated::motion_subspace_basis` uses the **raw** axis. The
pose map therefore reads the coordinate as radians about the unit axis while the
velocity map makes the body's angular velocity `|axis| * qdot`, and the two
contradict each other for any non-unit axis. Measured on a 1 kg point mass 1 m
from the pivot: scaling the declared axis from `(0,1,0)` to `(0,2,0)` — the same
physical axis — changes `qdd` from 9.80665 to 4.903325, kinetic energy at
`qdot = 1` from 0.5 to 2.0, and `tau` for `qdd = 1` from 1.0 to 4.0, against
analytic values of 9.80665, 0.5 and 1.0. Both profiles validate. The trajectory
is wrong, not merely rescaled, because the stepper adds `qdot * dt` to a `q` that
`transform_at` reads as radians. A non-unit axis is common in exported URDF —
the URDF specification says the axis *should* be normalised without requiring it,
and the worked example's own model compiler normalises joint axes at compile
time. This crate has no such step. The fix is one decision: reject a non-unit
axis in `validate` (matching this importer's "reject unsupported constructs
explicitly" ethos) or normalise it once at the boundary in both `transform_at`
and the solver's adapter.

**M-03 — `InertiaTensor::is_physically_plausible` accepts an indefinite
tensor.** It checks finiteness, non-negative diagonals, and the three triangle
inequalities on the **diagonal entries**; the products of inertia `ixy`, `ixz`,
`iyz` are not used. That is equivalent to the physical condition only for an
already-diagonal tensor. `ixx = iyy = izz = 1` with `ixy = 2` returns **true**,
and its eigenvalues are 3, **-1** and 1 — so a body carrying it has negative
kinetic energy about one axis, which can make `robot_sim`'s energy oracles
meaningless and the articulated-body joint inertia non-positive, surfacing as a
`SingularJointInertia` far from its cause. The physical condition is the triangle
inequality on the **principal moments** (the eigenvalues), which is a closed form
or a short Jacobi sweep. Which condition to adopt — that, or the stronger
pseudo-inertia realisability test over mass, centre of mass and tensor jointly —
is open as **S-08** in `crates/robot-sim/specs/appendix-b-open-questions.md`,
because the two reject different inputs. Note that `robot-sim`'s step 05 names
this function as the pattern a future spring-damper sign-preservation check
should follow, so it is a weaker precedent than that reference assumes.

**Both are fixed as of 2026-11-01**, each with the reproducing test the testing
policy asks for.

M-02: `JointSpec::unit_axis` is now the single accessor for a joint's axis, used
by `transform_at` and by both dynamics adapters, so `v = S qdot` holds by
construction. `robot_sim::composite`'s
`a_non_unit_joint_axis_gives_the_same_dynamics_as_a_unit_one` asserts that
scaling every declared axis by 3.5 leaves the mass matrix and the bias force
unchanged.

M-03: the condition now applies to the **principal moments**, computed by the
new `eig` module (a transfer of the example's symmetric 3x3 Jacobi
eigendecomposition, `12_linear_algebra_sparse_numerics.md` section 7). One
deviation is documented at the call site: the example applies the triangle
inequality with no tolerance, which is unusable on eigenvalues produced by
iteration because a thin rod has principal moments `(0, I, I)` and sits exactly
on the boundary, so the test carries a tolerance relative to the largest moment.
Every link of both vendored G1 fixtures passes the stricter condition, which is
asserted — worth pinning, since the check became stronger.

A note from writing those tests, because it illustrates the original defect
better than the counterexample does. The first "obviously valid" tensor written
by hand for the accept-side test — diagonal `(4, 3, 2)` with products
`(1, 0.5, -0.25)` — turned out to have principal moments `(4.65, 2.69, 1.66)`,
and `2.69 + 1.66 < 4.65`. No rigid body has those moments. It passes the old
diagonal-entry test. The accept-side fixture is now built by rotating a valid
diagonal tensor, so it is valid by construction.

## Multi-entity scenes: a composition type above `RobotProfile`

SPECS.md Section 9.8.1 item 5 accepts either a multi-root `RobotProfile` or
"an explicit composition type above `RobotProfile`". The choice was C-31,
resolved 2026-11-28 in favour of the explicit composition by ADR 0029 (owned
by the session holding `TODO(ME-05)`), and `scene` is that composition. The
clause itself is still unsatisfied — the world state, the sensors and the
replay writers now take an entity index, and what remains of item 5 is its
**observation extractors**: nothing in `robot-learn`, `robot_sim::batch` or
`robot_sim::backend` takes one, and the per-entity diagnostics have not been
audited clause by clause. None of that residue is this crate's.

`RobotProfile` is
**unchanged**: it still declares one `root_link`, and its validation still
rejects any link not reachable from it. The second kinematic tree is composed
above that check, never by relaxing it — `SceneComposition::new` calls
`RobotProfile::validate` per entity and reports its `ProfileError` verbatim,
attributed to the offending entity's name and index.

Construction refuses by name, with one `CompositionError` variant each: an
empty entity list (`NoEntities`), two entities with one name
(`DuplicateEntityName`), a profile that fails its own validation
(`InvalidProfile`), and a non-finite root placement (`NonFinitePlacement`).
Nothing is normalised: a NaN translation is not zeroed and a duplicate name is
not suffixed.

What `scene` deliberately does not do, because the clauses belong elsewhere:
it never applies a placement (that enters `robot-sim` as the root body's
initial `q`, spec 13.1 item 3), never compiles a model or partitions a `q`/`qd`
pair (`TODO(ME-05)`), never reads a scene out of USD (a later unit; `usd`'s
`import_fixed_base_at` and `articulation_roots` are what such a reader would
assemble a composition from), and carries no volumes, agent bindings, rule set
or collision-pair classes.

The module is behind the default-on `multi-entity` cargo feature, because
Section 9.8.6 item 3 (`TODO(ME-35)`, row A-30) requires the whole of
Section 9.8 to be removable. Default-on so the workspace gate compiles and
tests it; gated so that `--no-default-features` is the single-entity crate with
nothing else changed, which is measured: 153 tests with the feature, the same
143 as before without it.

## Testing

`cargo test -p robot-model` — 149 tests (139 with `--no-default-features`): joint/link/actuator/sensor validation
boundaries (including `Free`'s own degenerate-axis exemption, its rejection
of position limits, and `transform_at`'s documented panic), profile graph
checks (dangling references, non-tree in-degrees, a
disconnected-but-locally-valid cycle), forward-kinematics composition checked
against hand-computed rotations, URDF import including every explicit
rejection case, and the vendored G1 fixture in both its fixed-base form
(profile validation, the 29-DOF count, the expected joint names, the
activation refusal above, forward kinematics at the zero posture) and its
floating-base form (the added `world` link and `Free` joint, the 35-DOF
count, the same activation refusal); the URDF importer trait wrapper; and, in
`scene`, one test per `CompositionError` variant asserting the variant rather
than that an error occurred, plus one profile placed twice differing only in
identity and placement, the placement name round-tripping, declaration order
being the entity order, and the one-entity composition holding its profile
unchanged.

## The robot model sources (ADR 0015)

The G1 is the official Unitree OpenUSD asset, which Unitree publishes for Isaac
Sim. `fixtures::unitree_g1_29dof_usd()` imports the vendored root layer
(`assets/robots/unitree_g1_usd/`, provenance in its `PROVENANCE.md`) and
`fixtures::unitree_g1_29dof_usd_floating_base()` adds the free base the
simulator uses. The simulator loads the floating variant.

The Go2 quadruped and H1 humanoid come the same way, from the same pinned
`unitreerobotics/unitree_model` commit (`assets/robots/unitree_go2_usd/`,
`assets/robots/unitree_h1_usd/`, provenance alongside each). The Go2's foot
spheres and head segments attach with `PhysicsFixedJoint` prims, which import
as `JointKind::Fixed` edges with no actuator; the G1 and H1 layers contain
only revolute joints. `crates/robot-sim/tests/vendored_robots.rs` checks that
both profiles build floating-base worlds and step.

What the import reads, and where:

- links and masses: prims under the default prim with `physics:mass`, with
  `physics:centerOfMass`, `physics:diagonalInertia` and `physics:principalAxes`;
- joints: `PhysicsRevoluteJoint` prims under `joints/`, with `physics:body0` and
  `physics:body1`, the joint frame in each body (`localPos`/`localRot`), the
  axis, the limits in degrees, the drive force limit, the drive stiffness and
  damping, and `physxJoint:maxJointVelocity`;
- collision: `Sphere`, `Cube`, `Cylinder` and `Mesh` prims under each link's
  `collisions` scope, with their poses from their `xformOp`s. Mesh colliders
  are reduced to their convex hull at import (`CollisionGeometry::ConvexHull`);
  a hull with fewer than four vertices has no volume, is kept as a `Mesh`
  reference and counted in `ImportReport::degenerate_hulls`. Visual meshes
  are counted and not used.

The import is all or nothing, and each count is in `usd::ImportReport`. The
G1 layer gives 30 links, 29 revolute joints, 29 actuators, 10 collision
spheres, 2 boxes, 6 cylinders and 15 collision meshes, reduced to 27,061 hull
vertices in total with none degenerate, plus 35 visual meshes that are counted
and not used.

Measured against the URDF of the same revision (`cargo test -p robot-model`,
2026-11-29), worst case over all 29 actuated joints and all 30 shared links,
each assert stating the tolerance SPECS.md Section 7.1 and Section 14 row A-40
state rather than the measurement:

| Quantity | Worst difference | At | Asserted |
| --- | --- | --- | --- |
| Joint position limit | 3.24193288214758e-7 rad | `left_hip_roll_joint` | 1e-5 rad |
| Drive effort limit | 0 N m | — | 1e-9 N m (§7.1 states 1e-3) |
| Joint velocity limit | 1.7569991221932924e-6 rad s⁻¹ | `left_hip_pitch_joint` | 1e-4 rad s⁻¹ |
| Zero-pose link position | 1.481766681576957e-8 m | `left_wrist_yaw_link` | 1e-6 m |

The position and velocity residuals are consistent with the layer storing
angles and angular rates as single-precision degrees, not with the two
descriptions disagreeing. The effort assert is tighter than the stated
tolerance because the two files agree exactly. The MJCF-era disagreements are
gone with its import path (ADR 0014 is withdrawn).

The two descriptions do not declare the same links, and both comparisons now
fail by name rather than skipping a one-sided one. The URDF has 39 links and 38
joints; the USD layer has 30 rigid bodies and 29 joints, all revolute. The nine
links and nine joints the layer does not carry are exactly the URDF's
fixed attachments — `imu_in_pelvis`, `imu_in_torso`, `d435_link`, `mid360_link`,
`head_link`, `logo_link`, `pelvis_contour_link` and the two `*_rubber_hand`
links — which the vendored layer carries merged into their parent bodies. The
tests list those nine and re-derive each as fixed-jointed in the URDF, so a
link or joint with a degree of freedom can never be excused as merged.

Not in the model: the actuator thermal and latency values are placeholders
from `urdf::placeholder_actuator`, and the firmware contract declares no
independent e-stop, so the profile cannot be activated on a hardware path.
Forward kinematics on a floating profile goes through
`forward_kinematics_floating` with an explicit base pose; the plain entry
point refuses a `Free` joint by name.
