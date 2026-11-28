# Step 13 — Multi-entity worlds, cross-entity contact and interaction volumes

[Index](README.md) · [Appendix A](appendix-a-citations.md) · [Appendix B](appendix-b-open-questions.md) · [Appendix D](appendix-d-mathematical-challenges.md)

**Status**: **A two-entity world compiles, is placed and steps; cross-entity
pairs are classified and parameterised; contact attribution, the replay and
observation layers, multi-instance import beyond one prim path, and interaction
volumes do not exist.** Read the four paragraphs below as one picture: what the
description layer gives, what this crate now does, what a reader must not assume
from either, and what was measured.

**The description layer**, implemented 2026-11-28 outside this crate:
`robot_model::usd` imports by prim path (`import_fixed_base_at`) and discovers a
stage's articulation roots (`articulation_roots`), `robot_model::volume` declares
interaction volumes over the Section 7.1 collision primitives, and
`assets/scenes/examples/two_g1_bout.usda` composes two G1 entities from the
unmodified vendored layer by USD reference — both importing to the same 30
links, 29 joints and 29 actuated degrees of freedom, differing only in the prim
path each hull records. Making that possible also fixed `robot-usd`'s USDA text
front end, which had no composition-arc syntax at all: a targeted reference was
a parse error and a bare one parsed as an asset path that composition silently
ignored. Also 2026-11-28, and also outside this crate: `robot_model::scene`
(behind a default-on `multi-entity` feature) declares the composition —
`SceneComposition` owning an ordered, private list of `EntityDecl`, each a name,
a `RobotProfile` and a `RootPlacement` — and refuses four inputs by name (no
entities, a duplicate entity name, a profile that fails `validate`, a non-finite
placement). `RobotProfile` and its validation are **unchanged**, which is the
substance of `docs/decisions/0029-entity-composition-above-the-profile.md`.

**What this crate now does.** `composite` carries the partition as offsets:
`EntitySpan` is six `usize`s (`body_adr`, `body_num`, `q_adr`, `q_num`, `v_adr`,
`v_num`), `CompositeModel::entities` is a `Vec` of them, `from_profiles` is a
fold over the **unchanged** `from_profile`, and `entity_count`, `entity`,
`entity_of_body`, `entity_of_dof`, `entity_q` and `entity_qd` read it.
`World::from_profiles` compiles a multi-entity world and `World::from_profile`
is literally `from_profiles(&[p])`, so the one-entity case is the general case by
construction rather than by inspection. Per-entity accessors exist for state
(`entity_span`, `entity_q`, `entity_qd`), actuation (`actuator_span`,
`actuator_torques_of`), the external layout (`q_external_of`, `qd_external_of`)
and the diagnostics (`limit_fractions_of`, `lowest_contact_height_of`,
`kinetic_energy_of`). `rest_state_at` applies a per-entity root placement at
state construction and refuses seven ways by name (`EntityCountMismatch`,
`NotFinite`, `NonUnitQuaternion` against a documented `QUAT_TOLERANCE = 1e-9`,
`NoFreeRoot`, `BelowGround`, `EntitiesOverlap`), rather than resolving an
impossible placement by pushing bodies apart. `pair_can_collide` returns
`Option<PairClass>` over `IntraEntity`, `CrossEntity` and `EntityEnvironment`,
and each class's parameters — `friction`, `condim`, `solref`, `solimp`,
`margin` — are resolved from one of **three named `PairContact` fields on
`World`, one per class**, rather than from a map, per the purity contract below;
`with_pair_friction` keeps its meaning as the intra-entity class, so a
one-entity run is unchanged. `Shape::entity` is an `Option<usize>`, `None`
being a scene collider. `StepReport` counts dropped contacts per class, with
`dropped_contacts` kept as their exact sum. Two single-entity boundaries now
refuse rather than silently acting on entity 0: `from_articulated_velocity` and
`WorldEnv::push_base`. `SensorSuite::new_for_entity` takes an entity index and
keeps its existing width refusal.

**What a reader must not assume.** Four things in the sections below have no
implementation and are not softened by the paragraph above. (i) Contact
attribution: `solver::Row` and `contact_rows` carry no identity fields, so 13.2
item 4 — entity, link and shape on both sides with the applied impulse — is
unimplemented, and `TODO(ME-06)` stands. Classification and parameter resolution
are done; attribution is not. (ii) No **declared** pair list reaches a `World`.
There is no scene or pair-class description layer, so the second half of item 2
of "Done when" — a declared cross-entity pair the narrow phase cannot handle
refuses the run by name — is unsatisfied; the one geometry the narrow phase
cannot handle, a raw `Mesh`, is dropped at compile time with a count instead.
(iii) Replay writers and observation extractors do not take an entity index
(`TODO(ME-07)`). The USD and JSONL writers live in other crates and are
untouched; an independent audit found the USD replay writer would emit two
`def Xform "pelvis"` prims for two entities built from one source layer, and
`robot-cli`'s replay builder reads the base pose from `q[0..7]` unconditionally.
`WorldEnv`'s observation is still one flat `q`/`qd` concatenation: it is
entity-sliceable, but it is not itself entity-indexed. (iv) Sections 13.3
(multi-instance import beyond `import_fixed_base_at`) and 13.4 (interaction
volumes as inert post-step queries) are untouched in this crate.

**What was measured.** The dynamics half of Appendix B S-12 is confirmed by
measurement rather than by reading: a two-tree `CompositeModel` agrees
**bit-for-bit** with the two single-entity models it was composed from
(`assert_eq!` on `f64`, not a tolerance) for the position stage including
`subtree_com`, `crb` — `M` is *exactly* block diagonal, the off-diagonal blocks
zero rather than small — `factor_m`/`solve_ld`, `rne`, `com_vel`,
`inverse_inertia_diagonal`, `forward_dynamics`, `integrate_pos`, 50 successive
`CompositeState::step`s, and `kinetic_energy`, which is additive across
entities. Fixtures: a three-link chain with a dense mass matrix, two free bodies,
and two floating-base G1s (35 degrees of freedom each, 70 in one state vector).
The second measurement is item 4 of "Done when" and
[Appendix D](appendix-d-mathematical-challenges.md) **M-29**. It was negative
when first taken — a two-entity run in contact was **not** invariant under a
permutation of entity order, by 8.5e-4 at 5 mm of penetration — and M-29 is now
fixed: the invariance holds to round-off under Newton, and what remains under
projected Gauss-Seidel is a ~1e-6 sweep-order term that does not depend on
penetration depth and does not accumulate. Item 4 and section 13.2 carry the
numbers.

**Goal**: Specialize `SPECS.md` Section 9.8 for the physics layer: an
entity-indexed world state, cross-entity collision and contact, multi-instance
model compilation, and interaction volumes as inert queries over the post-step
state. This step specializes Section 9.8; it does not amend it, and the platform
requirement numbering there (`TODO(ME-nn)`) is authoritative.

**Depends on**: [01](01-state-and-coordinates.md) (generalized coordinates),
[02](02-pure-dynamics-core.md) (per-tree composite dynamics),
[07](07-collision-pipeline.md) (broad phase, pair filter, narrow phase),
[08](08-model-compilation-and-sensors.md) (USD import and model compilation),
[10](10-cpu-reference-backend.md) (the backend interface this state crosses).

**Reference formulation**: The reference simulator compiles any number of
kinematic trees into one model with one `qpos`/`qvel` pair and one contact
problem over all of them; `body_rootid` is the per-tree root this crate's
`composite` already mirrors (Appendix A, entry 1, `code_inspected` for the
field's meaning as cited there). No new algorithm function is pinned: the
dynamics, collision and solver formulations of steps 02, 06 and 07 are unchanged
by the presence of a second tree, which is the claim this step has to establish
rather than assume.

**Purity contract**: FR-6 unchanged. Entity partitioning is index arithmetic
over plain arrays — per-entity `q`/`qd` spans are offsets, not a map — and no
algorithm module gains a `HashMap` keyed by entity, nor a `RigidPose` or
`Matrix` on an algorithm path. Volume queries are pure functions of the
post-step state and the volume's declared geometry.

**Inputs/outputs**: Input: a scene layer declaring one or more entity instances
by prim path with a root placement each, plus the volumes declared on them or on
the scene. Output: one compiled multi-entity model with a stable entity order
and contiguous per-entity state spans; per-step contacts carrying both sides'
entity, link and shape identity with the solver's applied impulse; per-step
volume signals reported alongside the contacts and affecting nothing.

**Done when**:

1. A two-entity G1 scene compiles, steps and reports per-entity state spans, and
   a one-entity scene compiles to a model that is bitwise identical to the
   present single-entity path (`SPECS.md` row A-53, `TODO(ME-05)`).
2. Two entities in contact produce manifolds naming the entity, link and shape
   on each side with the impulse the solver applied; cross-entity friction comes
   from its own declared pair class; a declared cross-entity pair the narrow
   phase cannot handle refuses the run by name (row A-54, `TODO(ME-06)`).
3. A run with interaction volumes declared matches the same run without them
   bitwise in state, applied forces and constraint rows (row A-59,
   `TODO(ME-23)`).
4. A two-entity run reproduces bitwise on one device from its seeds, placements
   and bindings, and permuting entity iteration order changes nothing, or the
   dependency is recorded (row A-57, `TODO(ME-18)`). **State after the M-29
   change, measured 2026-11-28: this item holds in its first form under the
   Newton solver — permuting entity order changes nothing beyond round-off — and
   in its second form under projected Gauss-Seidel, where the recorded
   dependency is the sweep order alone.** Same fixture throughout: two identical
   0.3 m balls, composed in both entity orders with their placements swapped
   with them so the two runs are compared body for body, `dt` = 1 ms, `condim`
   3, margin 10 mm, cross-entity friction 0.5. A fixed order reproduces bitwise
   under both solvers; with the entities apart, so that no cross-entity row
   exists, the permutation is bitwise over 100 steps under both solvers, warm
   start included. With a coupled cross-entity row the two orders now differ by
   **round-off under Newton at every penetration depth measured** (3.469e-17 at
   5 mm after one step, 1.110e-16 after 100, 2.082e-17 at 1 mm, 3.469e-17 at
   0.1 mm) and by **8.5e-7 to 1.4e-6 under projected Gauss-Seidel with no
   dependence on depth** (1.407e-6 at 5 mm after one step, 2.990e-7 after 100,
   9.437e-7 at 1 mm, 8.470e-7 at 0.1 mm). That residual is the Gauss-Seidel
   sweep-order term: rows are swept in index order and the sweep stops on a
   residual tolerance, so a permuted problem stops at a different iterate. It
   does not accumulate — smaller after 100 steps than after one — which is what
   distinguishes it from a geometric asymmetry, and it is **solver-specific**,
   so an entity-order-independent run is available today by choosing Newton.
   **The superseded measurement, kept because it is what M-29 was written
   from.** Before the change the same fixture differed by 8.546e-4 (Newton) and
   8.547e-4 (projected Gauss-Seidel) after one step at 5 mm of penetration and
   by 4.298e-3 after 100 — four orders of magnitude above the Gauss-Seidel term,
   solver-independent to four significant figures, and first order in the
   penetration depth (1e-3 m gave 1.247e-4, 1e-4 gave 1.144e-5, 1e-5 gave
   1.133e-6). The mechanism was the narrow phase reporting the contact at
   `Contact::point_a`, on the first shape's surface, so permuting the entities
   moved the contact point by the penetration depth and with it the Jacobian's
   lever arms. [Appendix D](appendix-d-mathematical-challenges.md) **M-29**
   holds both measurements and is **fixed** by the second of its two remedies, a
   symmetrised contact point (`Contact::point` is `0.5 (point_a + point_b)` and
   `World::build_rows` applies every row there); the first remedy, a canonical
   row order, is **not** taken and is what would remove the ~1e-6 term that
   remains. Two limits on the measurement, unchanged and stated so it is not
   read wider than it is: the fixture is two spheres, **not** the two-entity G1
   this item's companions name, and no seed or binding varies in it — only the
   entity order and the placements that move with it. One run each, on the
   development host of the unit that made the change, not promoted to
   `reproduced_in_sim`. The marker stays: no run record carries the
   Gauss-Seidel dependency yet, and `TODO(ME-18)` comes out with its
   evidence-ledger row and row A-57, not with this paragraph.
5. The replay writer round-trips a multi-entity run, each entity as its own prim
   with its own time samples (`TODO(ME-07)`).
6. One step's cost on the two-entity G1 fixture is measured on the benchmark
   host, at each named tier of [09](09-fidelity-tiers.md), and reported as a
   number rather than an estimate (`TODO(ME-19)`).

**An indicative cost, which is not item 6.** Two floating-base G1s (`nv` = 70,
`nq` = 72), 0.100 s simulated at `dt` = 500 µs, semi-implicit Euler with the
Newton solver, zero torque, ground collider present: **0.060 s of wall clock in
release, 0.300 ms per step**, and 0.125 s in debug. Measured 2026-11-28, one run
each, on the development host of the agent that wrote the code. It does **not**
satisfy item 6 and is not reported as satisfying it: item 6 requires a
measurement at each named tier of [09](09-fidelity-tiers.md) on the benchmark
host of `SPECS.md` C-08 (`TODO(ME-19)`), no such host exists, so this number
carries no host identity and may not be compared with any other number in this
directory. Two further limits on reading it: one tier, not three, and zero
torque over 0.100 s leaves both robots barely begun to collapse, so the contact
problem is near its smallest — a contact-rich two-entity step is unmeasured.

**Open questions**: [Appendix B](appendix-b-open-questions.md) **S-12** (where
the second tree is described, and whether `composite` truly needs no change:
**first half resolved 2026-11-28 by measurement** — an explicit composition
above the profile, and `composite` needed no change — second half, whether
`World::build_rows` and the collision layer need more than index arithmetic,
answered by audit and open until measured), **S-13** (the batching strategy for
multi-entity environments, extending S-01, untouched) and **S-14** (the
pair-class model for cross-entity contact parameters, and whether islands become
necessary before it is usable: the class table it proposed exists, the declared
pair list does not, and the combined problem's cost is unrun). S-13 blocks any
batched multi-entity backend; S-14 blocks the second half of item 2 of
"Done when".

**Challenges**: [Appendix D](appendix-d-mathematical-challenges.md) **M-29**,
the entity-order dependence of a two-entity contact and the asymmetric
contact-point convention under it, was found by this step's own measurement for
item 4 of "Done when"; its remedy landed in
[07](07-collision-pipeline.md), which is where the entry is owned, and M-29 is
**fixed** on the contact-point convention and open on the canonical row order
that would remove the residual sweep-order term. M-22 bears on this step from the outside: its two measured
numbers — `MAX_DOF = 6` against the G1's 35, and `cond(M) >~ 1e5` against `f32`
— are the reason item 6 of "Done when" is a CPU measurement and the reason S-13
exists.

## 13.1 Entity-indexed state

1. The compiled model MUST declare a stable **entity order** and, for each
   entity, the contiguous `[q_offset, q_len)` and `[v_offset, v_len)` spans it
   owns in the single `q`/`qd` pair. One state vector over all entities is the
   reference formulation's layout and is what keeps the contact problem of
   [06](06-equality-constraints-and-solver.md) one problem.
2. Every accessor, sensor reader, observation extractor, replay writer and
   diagnostic that today implies one entity MUST take an entity index. The
   single-entity signature MUST remain available and MUST agree with the
   one-entity case exactly, so that existing tests and measurements keep their
   meaning (`SPECS.md` `TODO(ME-05)`).
3. Per-entity root placement is applied at state construction, not at import:
   the compiled bodies are placement-independent and the placement enters as the
   root body's initial `q`. A scene that cannot satisfy a declared placement —
   two entities initialised in overlap beyond the contact margin, or an entity
   below the ground collider — MUST refuse the run by name rather than resolve
   it by pushing bodies apart.
4. The `Free`-joint convention of [01](01-state-and-coordinates.md) applies per
   entity, unchanged and without exception. Two entities' root velocity spans
   are the same layout at different offsets; nothing about a second entity
   licenses a second convention, and `from_articulated_velocity`'s conversion
   stays a single-entity boundary.

**State, 2026-11-28.** Items 1, 3 and 4 are implemented in this crate:
`CompositeModel::entities` holds the contiguous spans in declaration order,
`rest_state_at` applies placements at state construction and refuses an
unsatisfiable one by name, and `from_articulated_velocity` refuses a
multi-entity model rather than acting on entity 0. Item 2 is implemented for
accessors, diagnostics and `SensorSuite::new_for_entity` and is **not**
implemented for replay writers or observation extractors, which live in other
crates and still assume one entity (`TODO(ME-07)`); `WorldEnv`'s observation is
one flat `q`/`qd` concatenation, sliceable by entity but not entity-indexed.

## 13.2 Cross-entity collision and contact

1. The broad phase MUST consider cross-entity pairs. The pair filter of
   [07](07-collision-pipeline.md) gains an entity dimension: a pair is
   intra-entity (the existing adjacency and all-pairs self-collision rules,
   unchanged), cross-entity, or entity-against-environment.
2. Contact parameters — friction, including the torsional and rolling
   coefficients of `condim` 4 and 6, impedance and margin — MUST be resolvable
   per pair class, declared rather than inherited. The present
   `World::with_pair_friction` is a single intra-entity scalar and MUST NOT
   silently become the cross-entity value; the pair-class model is S-14.
3. The narrow phase needs no new shape pair: a cross-entity contact is a
   convex-pair query between two placed shapes, which is what `collision`
   already computes. This is the step's main structural claim and item 2 of
   "Done when" is where it is established, not assumed.
4. A contact row MUST carry, on both sides, the entity index, the link and the
   shape, together with the impulse the solver applied, the normal and the
   relative velocity at the contact point. Hit attribution at the platform level
   (`SPECS.md` Section 9.8.5) is built on exactly this and on nothing else; a
   contact record without a counterparty cannot attribute anything.
5. The `contact_slots` budget of [09](09-fidelity-tiers.md) is now shared
   between entities, so its exhaustion is both likelier and more consequential:
   dropping a cross-entity contact silently would drop a scored event. The
   dropped count MUST remain reported per step, and a multi-entity run SHOULD
   report dropped cross-entity contacts separately from dropped intra-entity
   ones.
6. Islands are not required by this step and are not forbidden by it. Two
   entities in contact are one island; two separated entities are two, and the
   solver's cost over one combined problem is the measurement of item 6 rather
   than an argument for islands in advance (S-14 second half).

**State, 2026-11-28.** Items 1, 2 and 5 are implemented: `pair_can_collide`
returns the pair class, each class has its own named `PairContact` field on
`World` carrying `friction`, `condim`, `solref`, `solimp` and `margin`,
`with_pair_friction` remains the intra-entity class so a one-entity run is
unchanged, and `StepReport` reports dropped contacts per class with
`dropped_contacts` their exact sum — the SHOULD of item 5 is met. Item 2's
*declared* half is not: no pair list reaches a `World` from any description
layer, so nothing can declare a pair the narrow phase cannot handle, and a raw
`Mesh` is dropped at compile time with a count instead of refusing a run. Item 3
holds in the sense the item states — the narrow phase needed no new shape pair —
and the measurement for item 4 of "Done when" found what that shared narrow
phase cost instead: its
contact point was reported on the first shape's surface, which made a
cross-entity contact depend on entity order
([Appendix D](appendix-d-mathematical-challenges.md) M-29). That is **fixed** as
of 2026-11-28: `collision::Contact::point` is the midpoint of the two witnesses
and `World::build_rows` applies both branches' rows there, leaving only the
projected Gauss-Seidel sweep-order term that item 4 of "Done when" records.
This section's item 4 is
unimplemented: `solver::Row` and `contact_rows` carry no identity fields, so no
contact row names its two sides or its applied impulse (`TODO(ME-06)`). Islands
remain neither required nor forbidden, and the combined problem's solver cost is
unmeasured.

## 13.3 Multi-instance model compilation

1. The importer MUST be addressable by prim path, and MUST be able to report the
   articulation roots of a stage when asked to discover them, rather than
   implying the stage's `defaultPrim` is the only robot
   (`SPECS.md` `TODO(ME-02)`).
2. Two entities built from one source layer MUST compile to identical bodies,
   joints, actuators, limits and collision geometry; only identity and placement
   may differ. The hulls of [08](08-model-compilation-and-sensors.md) are built
   once per distinct source shape and shared between instances, because hulling
   the G1's 15 mesh colliders twice is pure duplicated compile cost and invites
   two instances that are not bitwise identical.
3. The vendored robot layer MUST NOT be edited to add an instance, exactly as
   Section 9.1 already forbids editing it to add a collider. Instancing lives in
   the scene layer that sublayers it.
4. Volumes declared in USD are read in the same pass as colliders, under the tag
   discipline of Section 9.1, and a tagged volume the simulator cannot evaluate
   MUST refuse the run by name. Tag names are `SPECS.md` C-32.

## 13.4 Interaction volumes

1. A volume is a `CollisionGeometry` with a `RigidPose`, attached to a link or
   to the scene, with a declared kind (region, zone, boundary). It MUST reuse the
   collision primitives; it MUST NOT be a second geometry vocabulary and MUST NOT
   carry mass, inertia or a contact law.
2. Volume evaluation MUST run after the step, as a pure query over the resulting
   state: occupancy and entry/exit for a tested point, body or collider. It MUST
   NOT write `q`, `qd`, an applied force, a constraint row or a solver
   parameter. Item 3 of "Done when" is this requirement as a test.
3. Volume queries SHOULD reuse the existing proximity machinery rather than
   duplicate it: occupancy of a point in a convex shape and overlap of two
   convex shapes are the signed-distance queries `collision` already answers.
   A volume therefore costs a broad-phase entry and a proximity call, and the
   step's cost accounting (item 6) MUST include them.
4. Volume results are reported alongside the step's contacts, in a declared
   order independent of iteration order, and carry the volume's name, kind and
   the entity or scene frame it is attached to. What the platform layer is
   allowed to put into an observation from them is `SPECS.md` Section 9.8.4
   item 6, not this step's business.
