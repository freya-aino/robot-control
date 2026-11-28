# Scenes

`g1_ground.usda` is the G1 scene used by the simulator. It is an OpenUSD layer
that sublayers the vendored Unitree G1 layer
(`../robots/unitree_g1_usd/g1_29dof_rev_1_0.usd`, unmodified) and adds one
collider:

- `/ground` is a `Plane` with `PhysicsCollisionAPI`, normal along Z, at the
  height of its `xformOp:translate` (zero). `physics:dynamicFriction` is its
  Coulomb friction coefficient; `sim:contactStiffness` (N/m) and
  `sim:contactDamping` (N per m/s) are the penalty contact law of ADR 0010.

The ground was added here, in a separate layer, and not written into the
Unitree layer. The Unitree layer is pinned by SHA-256 in its PROVENANCE.md, and
changing it would break that provenance. The composed stage is the Unitree robot
plus this ground.

## Tags

Environment collision is decided by two tags in `sim:tags`, the same in every scene:

- `environment` and `collider`: the prim is a static collider, wherever it is in the
  stage. The simulator reads its shape, pose and contact parameters.
- `environment` alone: visual only, not in contact.
- No tag, or any other tag: not an environment collider.

Robots are recognised by their physics (mass, joints), not by tags. A tagged
collider of a shape the simulator cannot contact yet (box, sphere, cylinder, mesh)
is refused by name. Today the simulator contacts planes; a scene must contain
exactly one. `examples/tagging_example.usda` shows each case and
`examples/raised_plane.usda` a plane at 0.25 m. Run a scene with
`robot sim multibody --floating --scene <file>`.

## Several robots in one scene

`examples/two_g1_bout.usda` places **two** G1 entities, `/scene/red` and
`/scene/blue`, facing each other on a ground plane. Each is a USD *reference*
to the same unmodified vendored layer, so the scene adds placement and identity
and nothing else — the multi-entity scene composition of SPECS.md Section
9.8.1. Both import to the same 30 links, 29 joints and 29 actuated degrees of
freedom, and the only difference between the two profiles is the prim path each
hull records as its source.

Read it with the prim path, not the default prim:

```
robot_model::usd::articulation_roots(scene)          // -> /scene/red, /scene/blue
robot_model::usd::import_fixed_base_at(scene, "/scene/red")
```

The simulator cannot *run* this scene as a bout: one `World` holds one robot,
and the entity-indexed state two would need is specified in
`crates/robot-sim/specs/13-multi-entity-worlds.md` with its open question C-31.
`robot sim multibody --scene examples/two_g1_bout.usda` does not fail — it
reads the scene for its tagged environment colliders only, so it would put its
own single G1 fixture on this ground and ignore both declared entities. Use the
scene through `articulation_roots` and `import_fixed_base_at` instead, which is
what its tests do.

