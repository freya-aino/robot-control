# 0029. A second kinematic tree is composed above the profile, not inside it

- Date: 2026-11-28
- Tracks: closes C-31, which `docs/decisions/0026-multi-entity-environments.md`
  deliberately stated rather than answered, and the first half of
  `crates/robot-sim/specs/appendix-b-open-questions.md` S-12. Bears on
  `TODO(ME-05)` and row A-53. Does not close either: a marker comes out with
  its evidence-ledger entry and its acceptance row, and no row is closed here.
- Touches: `crates/robot-model` (new `scene` module, behind the `multi-entity`
  feature), `crates/robot-sim` (`composite`: `EntitySpan`,
  `CompositeModel::entities`, `from_profiles`), SPECS.md Appendix C (C-31),
  `crates/robot-sim/specs/appendix-b-open-questions.md` (S-12) and
  `crates/robot-sim/specs/13-multi-entity-worlds.md`. `RobotProfile` and its
  validation are **unchanged**, which is the substance of the decision.

Status: accepted, with the dynamics half measured and the collision half
audited but not yet measured.

## Context

C-31 asked whether a multi-entity world comes from multi-root robot profiles
or from an explicit composition type above `RobotProfile`, and where entity
identity lives. ADR 0026 raised the question and refused to answer it, for a
stated reason: the evidence that the dynamics core needs no change at all was
"a suggestion from reading the code, not a measurement". S-12 fixed the order
of work accordingly — build a two-entity model by hand, step it through the
existing `composite` path, and see what breaks *before* choosing where the
description lives. This record is written after that measurement rather than
before it.

### What was measured

`CompositeModel`'s `bodies` were given a second kinematic tree by shifting the
second compiled model's body indices, `parent`, `rootid`, `dof_adr`,
`qpos_adr`, `ext_dof_adr` and `ext_qpos_adr` past the first's and re-running
`build_dof_tree`. Nothing else was touched. Against the two single-entity
models it was composed from, the two-entity model agrees **bit-for-bit** —
`assert_eq!` on `f64`, not a tolerance, because index arithmetic cannot change
an arithmetic result and a tolerance would hide it if it did:

- the position stage (`xpos`, `xmat`, `cinert`, and `subtree_com`, which is
  already one reference point per tree);
- `crb`: the mass matrix is **exactly** block diagonal, the off-diagonal
  blocks zero rather than small;
- `factor_m`/`solve_ld`, `rne`, `com_vel`, `inverse_inertia_diagonal`,
  `forward_dynamics`, `integrate_pos`, and 50 successive
  `CompositeState::step`s;
- `kinetic_energy`, additive across entities.

On three fixtures: a three-link chain with a dense mass matrix, two free
bodies, and **two floating-base Unitree G1s — 35 degrees of freedom each, 70
in one state vector**. S-12's reading is therefore confirmed for the
recursions and the factorization: `composite` needs no change for a second
tree, and the generalization is index arithmetic.

An audit of everything above `composite.rs` establishes the rest of S-12's
second half by code reading rather than by measurement, and it is recorded
here because it bears on the choice. `solver::point_jacobian` walks
`dof_parentid` up to its own tree root and so writes only that tree's columns;
`contact_rows`'s two-body form already suffices for a cross-entity contact;
no contact row, Jacobian or solver index is tree-relative. The gaps above the
dynamics are identity and parameters, not algorithms.

### Why multi-root profiles were rejected

The multi-root form is not forbidden by `RobotProfile::validate`, which was
the assumption in ADR 0026 and in S-12's interim position. Two instances
attached by `Free` joints to one massless `world` root link satisfy every
check `validate` makes — unique ids, one incoming joint per non-root link,
none at the root, reachability — once the duplicate link and joint names from
the shared source layer are renamed. So the question is not whether it is
possible but whether it is correct, and it is not, for three reasons found in
the code rather than assumed:

1. **It cannot produce the layout the clause requires.**
   `RobotProfile::topological_link_order` is a depth-first walk with an
   explicit stack that pushes all children before popping, so a root with two
   subtrees yields `[root, A, B, B's subtree…, A's subtree…]`. Body, degree-of-
   freedom and position indices follow that order, so the per-entity spans
   would be **interleaved, not contiguous** — and in the **reverse** of
   declaration order, because the stack pops the last-declared subtree first.
   Section 9.8.1 item 5 requires contiguous spans in a stable entity order.
   The factorization's parent-before-child prefix property survives, so this
   is a layout defect, not a dynamics defect; it is nonetheless fatal to the
   clause.
2. **It contradicts Section 9.8.1 item 3.** An entity is "a named instance of
   a robot profile with a root placement and nothing else", and "an entity's
   profile MUST NOT depend on which scene it is placed in". A profile holding
   two instances is a profile that knows how many opponents its scene has.
3. **It weakens the single-entity guarantees to buy the multi-entity case.**
   The single `root_link` and its reachability check are what make
   `topological_link_order` and `CompositeModel::from_profile` total. Relaxing
   them would put every existing single-entity result behind a looser
   invariant, in exchange for a layout that is wrong anyway.

## Decision

**A multi-entity scene is an explicit composition above `RobotProfile`.**

1. `robot_model::scene` declares it: `SceneComposition` owns a private,
   ordered `Vec<EntityDecl>`; an `EntityDecl` is a `Name`, a `RobotProfile`
   and a `RootPlacement`; a `RootPlacement` is an optional `Name` and a
   `RigidPose`. Three fields, nothing else, which is item 3 expressed as a
   type. Construction refuses by name: no entities, a duplicate entity name,
   a profile that fails `validate` (carrying its `ProfileError`, the entity
   name and the index), and a non-finite placement. Nothing is normalised
   silently.
2. **`RobotProfile` and its validation are untouched.** The second tree is
   composed above the profile, never bought by relaxing the profile's
   reachability check.
3. **Entity identity lives in the scene declaration, and the compiled model
   records the order.** Declaration order *is* the entity order and `EntityId`
   is the index into it, so `SceneComposition` exposes no mutator: reordering
   would silently invalidate every `EntityId`, state span and agent binding, so
   a different entity set is a different composition. The compiled order is
   `scene.entities()`'s order **by construction**, not by convention — if the
   two could disagree, the second would be a second declaration.
4. **`robot_sim::composite` carries the spans, as offsets.** `EntitySpan` is
   six `usize`s (`body_adr`, `body_num`, `q_adr`, `q_num`, `v_adr`, `v_num`)
   and `CompositeModel::entities` is a `Vec` of them. Per the purity contract
   of `specs/13`, entity partitioning is index arithmetic over plain arrays —
   offsets, not a map — and no algorithm module gains a `HashMap` keyed by
   entity.
5. **The one-entity case is the general case, by construction.**
   `CompositeModel::from_profiles` is a fold over the **unchanged**
   `from_profile` plus index arithmetic, so `from_profiles(&[p])` is
   `from_profile(p)` in every field, and a model compiled from one profile has
   exactly one span covering everything. The bitwise constraint on the
   single-entity path is met by construction rather than by inspection, which
   is the reason for that shape.
6. **Placement is applied at state construction, not at import**, per
   `specs/13` 13.1 item 3: compiled bodies are placement-independent and the
   placement enters as the root body's initial `q`, inside that entity's own
   span.
7. **Removability** (`TODO(ME-35)`, row A-30): `robot_model::scene` sits
   behind a `multi-entity` cargo feature, default-on so the workspace gate
   measures it. Measured: 153 tests with the feature, and **143 with
   `--no-default-features`, exactly the pre-change suite.**

   *Correction, 2026-11-29:* those two counts no longer identify this crate's
   suite. `robot_model::discovery` moved to `robot-devtools` that day, because
   Section 7.7 forbids the method from the control path and `robot-control`,
   `robot-hardware` and `robot-supervisor` all depend on `robot-model`; its
   four tests left with it. Re-measured on the merge commit: **149 with the
   feature, 139 with `--no-default-features`**. The decision this item records
   is unaffected — the feature-off suite is still exactly the pre-change suite,
   which is the claim, and the difference between the two counts is still ten.
   Only the absolute figures moved, and they are quoted in `devenv.nix` as a
   comment rather than asserted by the gate.

## Consequences

- C-31 is closed. S-12's first half is closed by measurement; its second half —
  whether `World::build_rows` and the collision layer need more than index
  arithmetic — is answered by audit and stays open until measured, and S-14
  (the cross-entity pair-class model) is untouched by this record.
- `TODO(ME-05)` is **not** removed. The compile side exists; the `World` side,
  the sensor and replay writers, and the diagnostics do not. Row A-53
  additionally carries `TODO(ME-01)` and `TODO(ME-02)`, so all three have to
  hold before its artifact cell could be honest, and no row is closed here.
- Section 9.8.1 item 4 is only partly satisfiable in `robot-model`. A
  placement's "own frame convention per Appendix A.3" is implicit in the
  scene's world frame and documented in prose rather than typed, because
  carrying a named `robot_types::frames::Transform` would import the
  cross-frame machinery `robot-model` deliberately keeps out of structural
  poses; and a placement's versioning and its randomized distribution belong
  to the scene artifact and the run record, not to this type. Recorded as a
  known limit of the type, not as a closed clause.
- The Section 9.3 extension point "Entity and scene composition provider"
  (`TODO(ME-03)`) describes a name-keyed registry built before an offline run.
  `SceneComposition` is the record that registry would produce, not the
  registry; the extension point stays open.
- `devenv.nix` runs no `--no-default-features` invocation for any crate, so
  the removability claim above is verified by hand and will rot the way the
  `cubecl`-gated suite did on 2026-11-15. Adding
  `cargo clippy -p robot-model --no-default-features --all-targets` to the
  gate's feature aliases is the follow-up that keeps it true.
