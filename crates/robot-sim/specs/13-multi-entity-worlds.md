# Step 13 — Multi-entity worlds, cross-entity contact and interaction volumes

[Index](README.md) · [Appendix A](appendix-a-citations.md) · [Appendix B](appendix-b-open-questions.md) · [Appendix D](appendix-d-mathematical-challenges.md)

**Status**: **Specification only for the simulator; the description layer has
landed.** Implemented 2026-11-28, outside this crate: `robot_model::usd`
imports by prim path (`import_fixed_base_at`) and discovers a stage's
articulation roots (`articulation_roots`), `robot_model::volume` declares
interaction volumes over the Section 7.1 collision primitives, and
`assets/scenes/examples/two_g1_bout.usda` composes two G1 entities from the
unmodified vendored layer by USD reference — both importing to the same 30
links, 29 joints and 29 actuated degrees of freedom, differing only in the prim
path each hull records. Making that possible also fixed `robot-usd`'s USDA text
front end, which had no composition-arc syntax at all: a targeted reference was
a parse error and a bare one parsed as an asset path that composition silently
ignored. **Nothing in this crate has changed**: one `World` still holds one
robot. `World::from_profile`
takes exactly one `RobotProfile`, a profile declares one `root_link` and its
validation rejects any link not reachable from it, and `import_fixed_base`
imports the stage's `defaultPrim`, so a second kinematic tree cannot currently
be described, compiled or stepped. A scene read by `import_environment`
contributes static colliders only. The one encouraging fact, and it is a reading
of the code rather than a measurement: `composite` already carries a per-tree
`rootid` and computes one reference point per kinematic tree
([02](02-pure-dynamics-core.md)), so the generalization is expected to land in
the profile, model-compilation and world layers rather than in the dynamics
recursions. Appendix B S-12 is open on exactly that expectation.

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
   dependency is recorded (row A-57, `TODO(ME-18)`).
5. The replay writer round-trips a multi-entity run, each entity as its own prim
   with its own time samples (`TODO(ME-07)`).
6. One step's cost on the two-entity G1 fixture is measured on the benchmark
   host, at each named tier of [09](09-fidelity-tiers.md), and reported as a
   number rather than an estimate (`TODO(ME-19)`).

**Open questions**: [Appendix B](appendix-b-open-questions.md) **S-12** (where
the second tree is described: multi-root profile or a composition type, and
whether `composite` truly needs no change), **S-13** (the batching strategy for
multi-entity environments, extending S-01) and **S-14** (the pair-class model
for cross-entity contact parameters, and whether islands become necessary before
it is usable). S-12 blocks items 1 and 2 of "Done when"; S-13 blocks any batched
multi-entity backend; S-14 blocks item 2.

**Challenges**: None found by an audit, because there is no implementation to
audit. [Appendix D](appendix-d-mathematical-challenges.md) M-22 bears on this
step from the outside: its two measured numbers — `MAX_DOF = 6` against the G1's
35, and `cond(M) >~ 1e5` against `f32` — are the reason item 6 of "Done when" is
a CPU measurement and the reason S-13 exists.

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
