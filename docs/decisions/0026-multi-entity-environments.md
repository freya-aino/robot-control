# 0026. Multi-entity environments: entities, agent identity, interaction volumes

- Date: 2026-11-28
- Tracks: C-31 (the change-control record for SPECS.md 0.10.0-draft), and
  opens C-32, C-33, C-34. Direction set by the project owner: two G1
  29-DOF robots in one environment, training to fight each other, with
  the environment interchangeable and "the only thing provided is the
  starting root bone location (similar to how it's done in games)".
- Touches: SPECS.md Section 9.8 (new), Section 9.3 (three extension
  points), Section 14 (rows A-53 to A-62), Appendix C (C-31 to C-34);
  `crates/robot-sim/specs/`: the new step 13, multi-entity notes on
  steps 01, 07, 08, 11 and 12, Appendix B (S-12 to S-14) and the index
  (0.2.0-draft). No code.

Status: accepted as a specification; nothing in it is implemented.

## Context

SPECS.md Section 9.4.2 item 6 has required competitive training against a
historical opponent population since 0.7.0-draft, and Section 1 names
boxing as the initial application. The datamodel that was actually built
is single-agent throughout, and an assessment against the owner's goal —
two G1 entities in one scene, in contact, trained adversarially — found
four load-bearing gaps rather than a missing algorithm:

1. **No world holds two robots.** `World::from_profile` takes one
   `RobotProfile`; a profile declares one `root_link` and its validation
   rejects any link not reachable from it, so a second kinematic tree in
   one profile is invalid by construction; `import_fixed_base` imports
   the stage's `defaultPrim`; a scene imported by `import_environment`
   contributes static colliders only. There is therefore no state vector
   in which both robots exist, and so no robot-robot contact.
2. **No agent identity.** `Transition` carries an episode, an `EnvId` and
   a robot profile, and `ids.rs` has no `AgentId`. Two policies writing
   one store are indistinguishable, which breaks per-side advantage
   computation and the held-out accounting Section 9.4.2 item 6 demands.
3. **No multi-agent interface.** `Environment::step` takes one action
   vector; `PpoAgent::collect_rollout` drives one environment with one
   policy. The opponent-and-population provider named as an extension
   point in Section 9.3 does not exist.
4. **No fight semantics.** Nothing expresses target zones, hit
   attribution, score, rounds, ring boundary or a bout outcome.
   `ContactSample` is a per-site normal force with no counterparty,
   `HumanoidState::undesired_contacts` counts ground contacts only, and
   `CompletionReason` has no win, loss or draw. The one boxing task that
   exists (`robot_tasks::tasks::BoxingTask`) strikes a static pad.

The owner's reading of (1), (2) and (4) is that they are tractable, and
this record agrees with reasons. For (3) the owner's premise — that GPU
parallelization is available behind this — does not hold, and the
decision below says so rather than inheriting it.

## Decision

The contract is written as **SPECS.md Section 9.8**, with every clause
carrying a `TODO(ME-nn)` marker (ME-01 to ME-35) because none of it is
implemented. The marker convention is defined in SPECS.md's "How to read
this document": a tagged clause is binding and unsatisfied, and a marker
is removed only by the change that satisfies it, with its ledger entry
and acceptance row. The substance, in four parts:

### 1. Entities come from USD; the scene supplies only a placement

A scene layer sublayers the vendored, unmodified robot layer once per
entity and declares each instance with its own prim path and root
placement. The importer becomes addressable by prim path instead of only
by `defaultPrim`, and can report the articulation roots it finds. An
**entity** is a named instance of a profile with a root placement and
nothing else: the scene supplies the placement, the entity supplies the
body, so a scene is usable with any entity set whose placements it can
satisfy and an entity set is usable in any scene. That is the owner's
game-engine spawn-point model, and it is also what keeps the two sides of
a symmetric bout identical by construction — two entities from one source
layer must produce identical profiles up to identity and placement.

World state becomes entity-indexed: one `q`/`qd` pair partitioned into
contiguous per-entity spans with a stable recorded order, and every
accessor that assumes one entity takes an index, with the single-entity
signature kept as the one-entity case. Collision pairs are classified
intra-entity, cross-entity and entity-against-environment, each class
carrying its own declared friction rather than silently inheriting
`World::with_pair_friction`.

Whether this arrives as multi-root profiles or as a composition type
above `RobotProfile` is deliberately **not** decided here; it is C-31.
The evidence that the dynamics core may need no change at all is that
`robot_sim::composite` already carries a per-tree `rootid` and computes
one reference point per kinematic tree — which is a suggestion from
reading the code, not a measurement, and C-31 closes on a two-entity
fixture compiling and stepping through it.

### 2. Agent identity is separate from entity identity

An `AgentId`, stable within a run and distinct from the environment ID,
the entity index and the profile identity, is recorded on every
transition and episode tick. The agent-to-entity **binding** is explicit
and recorded: which agent drives which actuators of which entity, at
which rate, in which action representation. Several agents may be bound
to one entity — the owner's "multiple agent identities contained in a
robot" — provided their actuator sets are disjoint or their composition
is a declared deterministic resolution; two agents writing one actuator
with no declared resolution is refused at binding time, not reconciled at
runtime. One agent per entity stays the simple case.

Two consequences are stated as requirements because they are easy to lose:
another entity's true state is a **privileged** input under Section 9.2's
audit, admissible to a critic or a scripted opponent and inadmissible in
a deployable observation, which must instead come from
`robot_perception::opponent` with its uncertainty and age; and a
multi-entity transition records the **opposing** side's origin, snapshot
identity and generation, without which a self-play run cannot state what
it beat.

### 3. The GPU premise is corrected, and batching becomes a measurement

`robot-sim-gpu` is a set of single-dispatch CubeCL kernels with
`MAX_DOF = 6` against the G1's 35 degrees of freedom. There is no batched
articulated-body dynamics and no GPU contact, limit or friction solver.
Step 11's own Appendix D M-22 records why raising the cap is not the
change: one thread per environment needs a `35 x 35` per-thread Cholesky
workspace, 4.9 KiB against the present 144 bytes, and `cond(M) >~ 1e5`
makes a dense `f32` factorization of this robot structurally unsuitable
rather than merely less accurate. Two G1 entities roughly double the
degrees of freedom and add a dense cross-entity contact block, so each of
those arguments gets worse.

Therefore: no multi-entity throughput claim may rest on the present GPU
path; the batching strategy for multi-entity environments is decided by
measurement extending S-01 (one thread per environment against
per-tree-level vectorization, on a two-entity G1 fixture, reporting
per-thread working-set size and solver iteration counts alongside any
timing); and no multi-entity batched backend produces training data
before it meets step 12's agreement gate on a two-entity fixture. That is
C-33, and the interim position is CPU only. Separately, the sample cost of
Stage 4 of Section 9.4.1 is budgeted explicitly before it is attempted:
Section 9.1 defers the performance *budget* to a GPU-bound machine, not
the measurement.

### 4. Interaction volumes reuse the collision primitives and never act

The owner's fourth point — runtime signal shapes derived from the same
primitives as colliders — is adopted as **interaction volumes**: named
regions that produce signals and never forces, built from
`robot_model::link::CollisionGeometry` (sphere, box, cylinder, convex
hull, import-time hulled mesh) placed by the same `RigidPose`, attached
either to a link or to the scene. A volume gets no mass, no inertia and
no contact law, and is not a second geometry vocabulary.

The constraint that makes them safe is that volume evaluation is a pure,
order-independent query over the post-step state, reported with the
step's contacts, which alters no state, applied force or constraint row —
testable as bitwise equality between a run with volumes declared and the
same run without them. If a behavior needs a volume to influence
dynamics, it is a collider or a constraint and is declared as one.

Declared kinds are fixed by declaration, not convention: a **region**
reports occupancy and entry/exit, a **zone** labels a part of an entity's
surface for attribution, a **boundary** reports an entity leaving a
declared area. Volumes are tagged in USD under Section 9.1's existing tag
discipline, so a tagged volume the simulator cannot evaluate refuses the
run by name; the tag names are C-32.

### Bout semantics, budgets and removability

Contacts must identify both sides — entity, link and shape on each side,
the solver's applied impulse, the normal and the relative velocity —
because a per-site force with no counterparty cannot attribute a hit.
Attribution comes from the solver's manifolds and impulses, with volumes
only labelling the struck surface: overlap without an impulse is a
geometric coincidence and is not scored. A **rule set** is a versioned,
immutable artifact authored before a run (zones, thresholds, refractory
rule, rounds, fall and boundary conditions, terminal outcomes), it is
unreachable from the learner, and its scoring is validated against
scripted scenarios before any policy is optimized against it. Episode
completion gains competitive outcomes. Cross-entity contact energy is
accounted per entity pair and enforced outside the rewarded policy, with
the supervisor independent of every scoring term. Multi-entity simulation
does not reach the deployed control path. The whole section is a
capability manifest behind its own feature gate, and deleting it leaves
the single-entity simulator, the single-agent environment and every other
acceptance row unchanged.

## Consequences

- Section 9.8 adds ten acceptance rows (A-53 to A-62) and four open
  questions (C-31 to C-34). Change control touches Sections 7, 9, 12 and
  14; this record is the one the revision row names.
- `crates/robot-sim/specs/` gains step 13 and three open questions
  (S-12 to S-14), and steps 01, 07, 08, 11 and 12 record what multi-entity
  state, cross-entity collision, multi-instance import, batching and
  two-entity agreement require of them. The step files specialize Section
  9.8 for the physics layer; they do not amend it.
- Nothing is scheduled by this record. `PLAN.md` Phase 8 remains where
  competitive training lives, Phase 7's noncontact qualification still
  precedes any contact work (row A-21), and Section 15's exclusion of
  production autonomous boxing is unchanged.
- The first implementable unit is C-31's fixture: two G1 entities
  compiled into one entity-indexed state and stepped through the existing
  composite core, with the single-entity path shown bitwise unchanged.
  Everything else in Section 9.8 depends on it.
