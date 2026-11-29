# 0035. A tolerance is what the asset can support, and a MUST the implementation refuses is withdrawn on its evidence

- Date: 2026-11-29
- Tracks: no open question. Two defects in the Section 7.1 import contract,
  surfaced by the unit that re-audited `robot_model::usd` against the URDF of
  the same revision on 2026-11-29 and routed to this record because neither is
  the implementing unit's to decide: a tolerance the acceptance row defers to
  must be stated in the specification, and a MUST the implementation
  deliberately refuses must be either withdrawn or marked. That unit holds a
  draft evidence-ledger row for **A-40**; this record does not accept it and
  writes to no ledger. Opens no open question and closes none. No `TODO`
  marker is introduced or removed; `ME` remains the only marker series.
- Touches: `SPECS.md` Section 7.1 (the mesh/proxy clause rewritten, three new
  paragraphs: the withdrawal and its evidence, the two-description agreement
  contract with its four tolerances and its name-set rule, and what exists
  today), Section 14 row **A-40** (requirement text only — title `USD model
  import` and source `§7.1` unchanged), and the document-control table and
  revision history (`0.10.6-draft`). **No acceptance row is added, inserted,
  renumbered or closed: the `| A-` count is 63 before and after,
  `crates/robot-eval/src/matrix.rs` is not touched and `ROWS.len()` stays 63.**
  No Appendix C entry is opened, no evidence state is promoted, no artifact
  cell is written to either ledger, and no file under `crates/` is modified —
  including `crates/robot-model/src/usd.rs`, whose two loose assertions this
  record names as work for its owner rather than changing.

Status: accepted.

## Context

### The defect in A-40

Row A-40 required that the vendored G1's "joint limits, effort and velocity
agree with the URDF of the same revision **within the stated tolerance**".
`grep -n tolerance SPECS.md` returned no model-import tolerance and Section 7.1
stated none, so the phrase had no referent: any number satisfies a tolerance
that is never stated. The implementation chose three, in
`robot_model::usd`'s `joint_limits_and_effort_agree_with_the_urdf_of_the_same_revision`:
**1e-4 rad** on position limits, **1e-9 N m** on effort and **1e-3 rad s⁻¹**
on velocity. None of the three is sourced in any document.

The adjacent clause of the same row is the counter-example this record
follows. Zero-pose link positions were required to agree to **1e-6 m** — a
number stated in the specification before anything was measured against it —
and the measurement, taken by the re-audit unit on its own host on 2026-11-29,
came in at 1.481766681576957e-8 m, worst axis, at `left_wrist_yaw_link`: 67
times inside the bound. That figure belongs to that unit and is cited here, not
re-derived.

### What the two files actually store

Read from the assets, not measured as a residual:

- The URDF (`assets/robots/unitree_g1/g1_29dof_rev_1_0.urdf`) authors position
  limits as decimal literals in radians, the finest being four decimal places
  (`2.8798`, `-0.2618`) and the coarsest two (`-0.52`); two limits are given to
  nine decimals (`1.972222054`, `1.614429558`), which are exact machine
  conversions of 113.0 and 92.5 degrees rather than independent precision. It
  authors effort and velocity limits as **integers** (`5`, `25`, `50`, `88`,
  `139` N m; `20`, `22`, `32`, `37` rad s⁻¹).
- The USD layer stores angular quantities in **single-precision degrees** —
  `physics:lowerLimit`, `physics:upperLimit`, `physxJoint:maxJointVelocity` —
  which `robot_model::usd` converts with `f64::to_radians`;
  `drive:angular:physics:maxForce` is a torque in newton metres and is not
  converted. The crate's own documentation records one joint's stored values:
  limits of −144.99841 and 165.00038 degrees and a maximum velocity of
  1833.4648 degrees per second, which are the single-precision renderings of
  the URDF's −2.5307 rad, 2.8798 rad and 32 rad s⁻¹.

So the floor on agreement is set by single precision, and the ceiling — the
smallest difference that could mean anything — is set by the digit in which
each file authors the quantity. The two are five to six orders of magnitude
apart, which is why a tolerance can be stated between them without measuring
anything.

### The defect in the proxy clause

Section 7.1 required: "The simulator MUST therefore use primitive proxies for
those links. Their dimensions MUST be fitted to the bounding box of the USD
pelvis and torso collision meshes". The implementation deliberately does not do
this. The audit recorded as **M-27** in
`crates/robot-sim/specs/appendix-d-mathematical-challenges.md` counted the
layer's collision prims through their instance prototypes — 33: 15 mesh, 10
sphere, 6 cylinder, 2 cube — and found the import contacting 18, dropping the
15 meshes, and adding two axis-aligned boxes the layer does not declare, on
`pelvis` and `torso_link`. That entry's own words: "a bounding box is not the
shape. It encloses the mesh, so it is strictly larger than the geometry it
stands for … A torso modelled as its own AABB is a different robot from the
waist up." M-27 is resolved: meshes are reduced to convex hulls at import by
`robot_model::hull`, `usd::PROXY_LINKS` is gone, and
`the_pelvis_mesh_collider_becomes_a_convex_hull` asserts the pelvis carries no
box collider. Section 9.1 has described the hull path since `0.8.6-draft`.

A binding MUST therefore required what the project considers the wrong
geometry, and a MUST that is contradicted by the artifact the project trusts is
a defect in the specification, not in the artifact.

## Decision

### 1. Section 7.1 states the agreement contract, and A-40 cites it

Where one robot at one revision is described twice, the descriptions MUST
agree, and the agreement MUST be checked: equal actuated-joint name sets, and
per joint

| Quantity | Tolerance | Representation floor | Finest authored digit |
| --- | --- | --- | --- |
| Position limit | **1e-5 rad** | ~3e-7 rad (one last place of a single-precision degree at ~180°) | 1e-4 rad (the URDF's fourth decimal) |
| Effort limit | **1e-3 N m** | ~2e-5 N m (one last place of single precision at ~139 N m) | 1 N m (integer-authored) |
| Velocity limit | **1e-4 rad s⁻¹** | ~2e-6 rad s⁻¹ (one last place of a single-precision degree per second at ~2100°/s) | 1 rad s⁻¹ (integer-authored) |
| Zero-pose link position | **1e-6 m** (unchanged) | ~1e-7 m relative over a limb of order 1 m | — |

Each tolerance is more than an order of magnitude above the floor, so it is
achievable by construction rather than by luck, and at least an order of
magnitude below the finest digit in which either file authors the quantity, so
a difference above it is two descriptions stating different limits for one
robot. No tolerance is a measured residual, and none is the number the existing
tests assert — two of the three are tighter than those assertions and one is
looser.

Why not the test's numbers. **1e-4 rad** is exactly the URDF's own last digit,
so a disagreement in that digit — a genuine inconsistency between two
descriptions — would pass. **1e-9 N m** is four orders *below* single precision
at 139 N m: it is satisfied today only because every effort limit is a small
integer, and the first non-integer limit the vendor ships would fail a clause
no implementation could meet. **1e-3 rad s⁻¹** is three orders above the
representation floor and three below the authored digit, which is defensible in
shape but was chosen by neither argument; 1e-4 rad s⁻¹ is the same shape with
the margin stated.

### 2. One-sided links and joints, and why the counts legitimately differ

A joint or link named by only one description MUST fail the comparison by name
and MUST NOT be skipped — with one exception, taken by name and by
re-derivation rather than by count: a link the vendor's exporter has merged into
its parent body is absent from the exported description, and is excused only
where the other description states its parent joint to be a fixed attachment.
For the G1 of this revision the URDF's 39 links and 38 joints stand against the
layer's 30 and 29, and the difference is exactly the nine fixed attachments
(two IMU frames, the RealSense, the Livox, the head, the logo, the pelvis
contour and the two hand palms). A-40's text now says this, because a reader
comparing 39 to 30 would otherwise read a defect where the asset is correct.

The requirement is total in both directions: a layer link the URDF does not
name fails, a URDF link nothing accounts for fails, and an excused link whose
parent joint is not `JointKind::Fixed` fails.

### 3. The proxy requirement is withdrawn, not softened

Section 7.1 now requires the hull reduction — each mesh collider reduced at
import to the convex hull of its own vertices, carried as hull vertices in the
link frame, contacted through that hull, a mesh with no solid hull kept as a
reference and counted as unreduced — and adds a prohibition the old clause's
removal would otherwise leave implicit: the importer MUST NOT fabricate a
collision shape the layer does not declare. The withdrawal and the M-27
evidence behind it are recorded in descriptive prose alongside, so that a
reader of the `0.8.2-draft` revision row can find what became of its proxies.

The alternative permitted by the brief — leaving the clause standing and
marking it as a MUST nobody satisfies — is rejected on the evidence. A clause is
marked when the requirement is right and unbuilt. Here the requirement is
wrong: it mandates geometry strictly larger than the robot's, for a reason
(no mesh support in the narrow phase) that no longer exists.

### 4. What this record deliberately does not decide

- **Whether a primitive-only pretraining mode is still wanted.** Section 9.1
  already records that question as an open decision and this record leaves it
  exactly as it stands. Withdrawing the pelvis and torso proxies is not an
  answer to it: a selectable primitive mode, if it is ever wanted, would be a
  simulator-side contact mode over declared shapes, not fabricated geometry in
  the importer.
- **Convex hull versus convex decomposition** for the concave shells a torso
  is. That is S-11 in `crates/robot-sim/specs/appendix-b-open-questions.md` and
  belongs to that document's owner.
- **Tolerances for any quantity other than the four tabled above.** Masses,
  inertias and axes are audited elsewhere, by their own units, and this record
  states no bound for them.
- **Whether A-40 may be closed.** It may not, yet; see below. The draft ledger
  row is the owner's to accept, and no artifact cell is written here.
- **Any change to `crates/robot-model`.** The two loose assertions are named,
  not edited.

## Consequences

### What this makes possible

- A-40's limits clause is now checkable: it names three numbers, each with a
  derivation a reviewer can repeat from the two asset files without running
  anything.
- The same derivation generalizes. Any further vendored robot described twice —
  the Go2 and the H1 layers are already imported by the same code path — is
  covered by the Section 7.1 contract without a new tolerance per asset, as
  long as the storage precision of the two descriptions is the one stated
  there.
- Section 7.1 and Section 9.1 now describe one collision-geometry story, so a
  reader of either reaches the hull path.

### What this forbids

- Setting an import tolerance to a measured difference. A tolerance derived
  from the residual it bounds certifies only that the residual did not change.
- Fabricating a collision shape the layer does not declare, in the importer, for
  any link and for any reason.
- Skipping a one-sided joint or link in a cross-description comparison, or
  excusing a merged link by count rather than by name and re-derivation.
- Reading A-40 as closed. Two of its four agreement clauses are satisfied by
  the artifact and unverified by any test: `robot_model::usd` asserts 1e-4 rad
  where Section 7.1 now requires 1e-5 rad, and 1e-3 rad s⁻¹ where it now
  requires 1e-4 rad s⁻¹. The effort assertion (1e-9 N m) is tighter than the
  stated 1e-3 N m and does establish that clause, and the zero-pose assertion
  asserts the stated 1e-6 m.

### The first implementable unit

In `crates/robot-model/src/usd.rs`, tighten the two assertions in
`joint_limits_and_effort_agree_with_the_urdf_of_the_same_revision` to the
stated 1e-5 rad and 1e-4 rad s⁻¹, print the worst difference of each with its
joint name, and record those two numbers with their command, fixture and host
in the evidence ledger alongside the zero-pose figure. That is the whole of
A-40's remaining limits work, and it is a one-line change per assertion.

A confirming check, recorded here as provenance for the claim that the
tightened assertions will pass and **not** as the source of any number above:
on this host on 2026-11-29, a throwaway binary outside the workspace built
against `robot-model` and comparing
`fixtures::unitree_g1_29dof_usd()` with `fixtures::unitree_g1_29dof()` over all
29 actuated joints reported a worst position-limit difference of 3.24e-7 rad at
`left_hip_roll_joint`, a worst velocity-limit difference of 1.76e-6 rad s⁻¹ at
`left_hip_pitch_joint`, and effort differences of exactly zero. It is a local
check on a scratch binary, so it promotes nothing and is not an artifact; the
numbers that count are the ones the crate's own tests will print.
