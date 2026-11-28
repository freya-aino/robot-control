# Multi-agent integration: designated classes and how to delegate them

Integrating a new element into this platform is **mandatory multi-agent work**.
Not because parallel agents are faster — often they are not — but because this
project's own specification forbids one worker from both proposing a thing and
judging it, and because an integration that is not cut into owned, quantized
units gets discovered in a merge conflict instead of in a plan.

This is a guide to decomposing and delegating that work. It defines no agent
runtime: the roles live in `.claude/agents/`, and the same role may be filled
by a session, a subagent, or a person. What this file fixes is **what the units
are, who may not be the same agent as whom, and what each unit must produce.**

- `SPECS.md` says what must be true of the platform.
- `AGENT.md` says how to work in this repository.
- `.claude/agents/` says what a kind of work demands of whoever does it.
- **This file says how an integration task is cut up and handed out.**

## 1. The rule that makes this mandatory

The specification already separates the proposer from the examiner, in four
places:

- §9.5 items 1–3 — assisted sampling MAY propose priors, curricula,
  randomization ranges, scenarios, opponents and reward-term candidates. It
  **MUST NOT** select among them, score them, weight them or tune a threshold,
  and proposals **MUST NOT** narrow the held-out set: evaluation seeds,
  held-out disturbances and held-out opponents are fixed independently of
  whatever proposed the training distribution, "otherwise the generator and the
  examiner are the same process".
- §9.4.2 item 6 — the held-out evaluation pool is defined independently of the
  training opponent distribution.
- §9.7.2 item 3 — the retriever **MUST NOT** reach held-out data, and the
  exclusion is tested, not asserted.
- §2.3.1 — an agent layer's admissible uses are development-time automation
  (U1), offline design and sampling assistance (U2) and the dependency
  knowledge base (U3). No agent path selects, scores, tunes, promotes an
  evidence state, or closes an acceptance row.

Those are requirements about *who does what*, which is exactly what a
delegation plan encodes. So the decomposition below is not an organizational
preference; for any class whose units include both a proposal and a
measurement, **the proposing agent and the measuring agent MUST be different
agents, and the measuring agent's inputs MUST be fixed before the proposal is
seen.** A single agent doing both has violated §9.5 regardless of how careful
it was.

## 2. What a quantized unit is

A unit is the smallest piece of an integration that can be owned, finished and
checked on its own. Every unit declares five things before work starts:

| Field | Meaning |
| --- | --- |
| **Owned paths** | An explicit list of files, not an area. "The datamodel" overlaps everything; `crates/robot-types/src/transition.rs` overlaps one thing. |
| **Interface** | The types, trait or record fields this unit adds or consumes, named. Two units may proceed in parallel only when their interface is written down first. |
| **Done when** | An observable criterion: a test that fails before and passes after, a measured number with its command, a refused input named by its error. |
| **Record** | What it must write: a crate README, a spec clause with its `TODO(XX-nn)` marker, an ADR, a ledger entry, an acceptance row. |
| **Blocks / blocked by** | The other units and the open questions. A unit blocked on a specification decision is not started; the decision is taken first, as an ADR or an open-question entry. |

Rules that apply to every unit, in every class:

1. **Additive first.** Integration here is mostly new entries on existing
   datamodels. Prefer adding a variant, a field, a registry entry or a new
   module over changing a signature. Where a required field must be added,
   that is its own unit (class A), because it breaks every construction site.
2. **One unit, one owner, one claim.** Claim the paths out loud before
   editing, and claim numbered work — findings, ADR numbers, open-question ids
   — out loud too. See AGENT.md, "Working alongside other sessions".
3. **No unit closes its own evidence.** The unit that writes a capability does
   not promote the claim about it. Measurement and ledger rows are a separate
   unit with a separate owner.
4. **Serialize what must be serialized.** Units that touch one file, or that
   depend on a schema change, run in sequence. Fan-out is for units with
   disjoint path lists and a written interface.
5. **State the transient break.** A declared-but-missing module or a
   half-updated construction site is announced when it starts and when it ends.

## 3. The designated classes

Nine classes. Each lists the units it cuts into, the separation it must
maintain, and what it must produce. The unit lists are a starting decomposition
for a typical task of that class, not a ritual: merge units that are genuinely
one piece of work, split one that turns out to be two, and say which you did.

### A. Extending a shared datamodel

The class every other class depends on, and the one with workspace-wide reach:
a new field, variant, record type or schema version in `robot-types`, or a new
typed identity.

| Unit | Owns | Done when |
| --- | --- | --- |
| A1 — the type | The new type or field, with its validation and refusals | The refusal is named and tested; invalid states cannot be built |
| A2 — the schema contract | `schema_version`, `accepts`-style admission, migration note | A record from the previous version is read or refused deliberately, and the test says which |
| A3 — the ripple | Every construction site and exhaustive match in the workspace | `cargo check --workspace --all-targets` clean, and the list of crates touched is reported |
| A4 — the spec clause | The SPECS.md section, its `TODO(XX-nn)` marker, its acceptance row, `robot_eval::matrix::ROWS` | `cargo test --workspace` green — a per-crate run cannot see the matrix test |
| A5 — the records | Crate README, ledger entry | README states what is implemented and what deliberately is not |

Separation: A4's acceptance row is written by whoever specifies, and closed by
nobody until an artifact exists. A3 is announced as a transient break.
Hazard this class has already produced: three required fields on `Transition`
broke a construction site in another session's worktree, and ten acceptance
rows added without `matrix::ROWS` shipped a red commit.

### B. Designing and creating a new simulation

A new world: entities, scene, colliders, contact classes, fidelity, replay.

| Unit | Owns | Done when |
| --- | --- | --- |
| B1 — the scene description | The USD scene layer and its placements; no edit to a vendored robot layer | The stage composes; discovery reports the entities it declares |
| B2 — the model compilation | Import by prim path, hulls, per-entity state spans | A one-entity scene compiles bitwise-identically to the existing path |
| B3 — the physics | Contact pair classes, solver rows, limits, volumes | Agreement against a closed form, a conservation law or an independent implementation, at a stated tolerance |
| B4 — fidelity and cost | Tier knobs, step cost on the real fixture | Wall clock for a stated simulated duration at a stated `dt`, integrator and tier, on a named host |
| B5 — the spec step | The `crates/robot-sim/specs/` step file: status, done-when, open questions | The step file states what exists, including that nothing does |

Separation: B3 and B4 are not the same agent as B5 where B5 would otherwise
grade its own physics. Vendored assets are pinned and not edited; scene
additions sublayer them.

### C. Creating a new goal for a simulation

Task, reward, termination, metrics, test design, optimization parameters,
finetuning policy. **This class has the strictest separation in the project.**

| Unit | Owns | Done when |
| --- | --- | --- |
| C1 — the task and its observation | Observation spec with the privileged-input audit, action contract, termination vs truncation | The deployable projection contains no privileged input, and the audit test proves it |
| C2 — the reward terms | Named, versioned terms in the registry, each logged as its own component | Every component is separable after the fact; no single scalar |
| C3 — the rule set or success condition | The versioned, immutable artifact: thresholds, zones, round structure, terminal outcomes | Scripted scenarios fix what scores and what does not, before any policy is optimized against it |
| C4 — the held-out set | Evaluation seeds, disturbances, opponents, fixtures | Fixed and recorded **before** C5 exists, and independent of whoever proposed it |
| C5 — the training distribution | Curricula, randomization ranges, scenario and opponent proposals | Proposed only; it selects nothing |
| C6 — the acceptance profile | Thresholds with justification, seed list, run count, duration, author, date | Immutable once a run has been evaluated against it |
| C7 — the measurement | The evaluation run and its report | Task outcome, physical stability and command smoothness reported separately |

Separation, mandatory: **C4 and C6 MUST NOT be the same agent as C5**, and
**C7 MUST NOT be the same agent as C2, C3 or C5.** C4 and C6 are fixed first.
An improvement that appears only on seeds the proposer chose is the §9.5 item 3
failure, and the decomposition is what prevents it rather than detects it.
Changing a threshold after seeing a result produces a new profile version and
invalidates the comparison, which is stated and not quietly re-baselined.

### D. Designing new policies and multi-policy systems

A controller, a latent action space, a composition of several.

| Unit | Owns | Done when |
| --- | --- | --- |
| D1 — the policy module | Observation/action contract, recurrence, inference state, exportable operator set | Static dispatch on any control path; the operator set is exportable |
| D2 — the action space | A learned latent's dimensionality, bound or manifold, versioned identity, decoder artifact | Declared and recorded; a transition in it carries its identity |
| D3 — the composition | Which agent drives which actuators of which entity, at which rate, in which space | Contested actuators refused at binding time, never reconciled per step |
| D4 — the stage boundary | Per-stage checkpoint, feature flag, capability manifest | Deleting a later stage leaves the earlier one usable and qualified |
| D5 — the latency budget | Tier assignment under §5.1 and the measured period | The strategy tier and the policy tier are measured separately, and a single-rate experiment says so |
| D6 — the baseline | The fixed-budget alternative the new design is compared against | Equal budget, multiple seeds, ablation of the part that is claimed to matter |

Separation: D6 and the measurement that uses it are not the proposer of D1–D3.
A style or motion-prior term, including an adversarial discriminator, is a
style objective — logged as its own component, never cited as a feasibility,
stability or safety argument. A bounded latent bounds a representation, not a
contact force.

### E. Adding a new embodiment

A robot, which is a configuration act here and not new code.

| Unit | Owns | Done when |
| --- | --- | --- |
| E1 — the description | Profile from its own source layer, fixtures, pinned provenance | Validates; masses, inertias, limits and axes agree with the source, digit for digit where the source states them |
| E2 — the bridge | The `robot-bridge/1` file mapping every actuated joint to a wire index | Validated against the profile before any transport exists; unknown joints and keys refused by name |
| E3 — the retarget map | The `retarget-map/1` artifact and its measured kinematic error | Error reported per joint against the source motion, not averaged |
| E4 — the acceptance profile | Per-robot thresholds, envelope, timing budget | Recorded against the profile and firmware version it applies to |
| E5 — the transfer claim | What, if anything, carries over from another embodiment | Stated as a cross-embodiment claim with its own measurement, or not claimed |

Separation: E5 is measured by whoever did not author E1–E3. Evidence does not
transfer between embodiments by analogy.

### F. Adding a new data source

A corpus, a format, an intake path.

| Unit | Owns | Done when |
| --- | --- | --- |
| F1 — the license audit | The `data-source/1` record, terms quoted from the source, retention and consent | The audit is per corpus and per sub-dataset; nothing is fetched before it |
| F2 — the import path | Format detection, content-addressed storage, the parsed record | A fixture round-trips through the importer and its digest is pinned |
| F3 — the splits | Splits by subject, session and original motion, before windows or augmentation | The split is reproducible from its seed and recorded |
| F4 — the exclusions | Held-out data excluded from the corpus **by construction** | The exclusion is tested, not asserted |
| F5 — the records | Ledger entry with the exact claim the source is cited for | Evidence state matches what the artifact licenses, and no more |

Separation: F4 is owned by whoever owns C4 for the goal that consumes the
corpus, never by the agent that wants the data.

### G. Adding a provider at a §9.3 extension point

The seams, exactly as SPECS.md §9.3 names them (14 of them). This list is
checked against that table by `robot_devtools::extension_points`, so adding a
seam there and not here fails the gate:

- Algorithm / learner
- Environment and vectorization backend
- Rollout and replay storage
- Policy / model module
- Reward-term registry
- Curriculum / randomization provider
- Evaluation hook
- Export path
- Skill-space / latent interface
- Opponent and population provider
- Experience-retrieval provider
- Entity and scene composition provider
- Interaction-volume kind
- Match-rule and scoring provider

| Unit | Owns | Done when |
| --- | --- | --- |
| G1 — the capability manifest | Stable method id and version, interfaces, schemas, required data, feature gate, determinism limits, the prespecified claim | Registered before the run begins; no lookup from a control tick |
| G2 — the implementation | The provider behind the named interface | Addable without editing unrelated core crates; dispatch form matches the seam's declared scope |
| G3 — the ablation | The comparison the claim requires | Equal budget against the alternative the claim implicitly denies |
| G4 — removability | The feature gate | Deleting the feature leaves the baseline, the shared schema and every other acceptance row unchanged |

Separation: G3 is not the author of G2. A registry is built once before work
begins and supports no register/unregister; build-time composition, never
dynamic loading.

### H. Adding sensing or estimation

A simulated sensor, a noise model, an estimator, an opponent-perception input.

| Unit | Owns | Done when |
| --- | --- | --- |
| H1 — the sensor in simulation | What the model produces, in the model's own units | Ideal output validated against the geometry or dynamics it measures |
| H2 — the noise and latency model | The error model, in `robot-perception`, with its timing declaration | Parameters cite their source or are declared as assumptions |
| H3 — the estimator | The filter and its uncertainty | Reports uncertainty and age; degrades rather than freezing when input stops |
| H4 — the observation field | The spec field and its availability | Privileged unless the deployed robot has a sensor that produces it — the audit decides, not the author |
| H5 — the degradation path | What the consumer does when the estimate is stale, absent or rejected | An unavailable input produces the input-agnostic behavior, tested |

Separation: H4's audit is run by whoever did not add the field. This class's
characteristic failure is training on an input the real robot does not have.

### I. Adding skills or retrieval-bank entries

Descriptors, embeddings, feasibility guards, tiers.

| Unit | Owns | Done when |
| --- | --- | --- |
| I1 — the descriptor | Identity, tags, embedding and its version, embodiment compatibility, guards, duration, transitions | Validated against the embodiment it claims |
| I2 — the two similarities | Semantic intent and physical compatibility, kept distinct | A semantically close but physically infeasible skill is refused, and the refusal is named |
| I3 — the retrieval tier | Which tier the query runs in and its deadline attribution | Within the tier's budget, measured, and never on a control tick when the tier forbids it |
| I4 — the fallback | What executes when retrieval returns nothing or too late | The previous working set, never a late load |

Separation: I3's measurement is not the author of I1.

## 4. The negative designation

**Hardware, the supervisor, and anything inside §12's isolation boundary are
not fanned out.** `robot-supervisor`, `robot-hardware` and `robot-control` stay
structurally isolated from policy, retrieval and personality code, and nothing
routes policy output around the supervisor. Work there has one named owner,
proceeds serially, and carries a safety case. A training constraint, a style
term or a latent bound is never recorded as a hazard control. No agent enables
a hardware path, promotes an evidence state, or closes an acceptance row.

## 5. Keeping these designations current

**This file is part of the code it describes.** A designation that has drifted
from the workspace is worse than none, because it is followed. The obligation:

- **When a new extension point is added** to SPECS.md §9.3, add it to class G's
  list in the same change, in the specification's own order.
  `robot_devtools::extension_points` reads both documents and compares them, so
  this one is enforced and not requested: adding a seam to the specification
  without listing it here fails the gate, and so does inventing one here that
  the specification does not declare.
- **When a new crate is added**, or a crate's scope changes, revisit which
  class owns it and say so in the commit.
- **When a new record type or schema version** appears in `robot-types`, check
  class A's unit list still describes the work, and update it if the ripple is
  different.
- **When a unit list proves wrong in practice** — a unit that was really two, a
  separation that was unenforceable, a "done when" nothing could satisfy — fix
  this file in the same change as the work that proved it, and say in the
  commit what reality disagreed with. The unit tables are a record of what has
  worked, not an aspiration.
- **When a class turns out to be missing**, add it here with its units and its
  separation before starting the work, not after.

This file was written on 2026-11-28 and **no designation in it has yet been
revised by use.** The unit tables are derived from the specification and from
one afternoon's integration work, which is enough to start from and not enough
to trust: the first task in each class should expect to find a unit that was
really two, a separation nothing could enforce, or a "done when" that cannot be
met, and should correct the table here rather than working around it. The file
earns its authority by being corrected, and until it has been, treat a
disagreement between it and what the work actually needs as evidence against
the file.
