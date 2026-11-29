# robot-learn

Rollouts, authored backpropagation, the PPO baseline and the bounded
on-policy buffer of SPECS.md §7.6 and §9.2. Depends on `robot-types`,
`robot-nn`, `robot-sim`, `robot-artifacts` (and `robot-tasks` as a
dev-dependency, for the test suite only).

## What's here

| Module | Contents |
| --- | --- |
| `backprop` | Manual backward pass through a `robot_nn::mlp::Mlp` (authored against `std` under the policy of `docs/decisions/0003-std-only-default-closure.md`; Burn and CubeCL remain unqualified for training) |
| `optimizer` | Adam, with its moment state (`AdamState`) exposed as an owned value so it can be checkpointed |
| `gae` | Generalized advantage estimation, taking a correct per-step bootstrap value — see the bug below |
| `gaussian_policy` | A diagonal Gaussian policy: a mean network plus a state-independent log-std vector |
| `checkpoint` | Save and resume for `PpoAgent` and `Rng`: manifest-based directory layout, atomic write, schema and digest-verified chunks (ADR 0007). |
| `rollout` | `RolloutBuffer`: a bounded on-policy store over `robot_types::transition::Transition` itself, per §7.6; implements `TransitionStore` |
| `replay` | `TransitionStore`, the read interface every store offers, `CapacityAccounting`, what a store's bound cost it, and `ReplayRing`: the preallocated fixed-capacity ring with explicit overwrite and generation IDs of §7.6 item 1 |
| `sampler` | `Sampler` over any store, `SumTree`, `UniformSampler` and `PrioritizedSampler` (proportional variant), with probabilities, importance weights and source generations on every batch — §7.6 item 2 |
| `ppo` | `PpoAgent`: ties everything above into one trainable agent against any `robot_sim::env::Environment`, plus `RolloutReport`/`RolloutStop`, which say why a collection stopped |
| `batch_rollout` | Collection from a CPU batch (`robot_sim::batch::BatchEnv`, SPECS.md §9.1's first deliverable): `PpoAgent::collect_batched_rollout`, one task closure and one policy RNG per instance, independent resets, and `BatchRolloutReport`/`BatchRolloutStop`/`BatchRolloutError` |
| `capability` | PPO's SPECS.md §9.3 capability manifest: `ppo_manifest`, `ppo_determinism_limits`, `PpoAgent::capability_manifest` and `DECLARED_FEATURES` — what the method is, what it reads, what it requires, what gates it and what it does and does not promise about reproducibility |
| `retrieval` | **Behind the `retrieval` feature, off by default.** The SPECS.md §9.7 retrieval-augmented learner: `CorpusRetriever` (the §9.3 experience-retrieval provider), `CorpusFragment`, `HeldOutEpisodes`, `AdmissionLedger`, `declared_field_means`, `plan_batch` and `retrieval_manifest` — offline data selection that composes the batch PPO updates on, never a runtime capability |
| `throughput` | Measured environment steps per second and the §9.1 training-duration estimate derived from it: `measure_batch_stepping` (physics alone), `measure_batched_collection` (a whole PPO phase) and `ThroughputRun`, which renders a `docs/benchmarks/` record through `robot-artifacts` |

## Storage and sampling are separate, and PPO still does not sample

SPECS.md §7.6 item 2 requires that "storage and sampling MUST be separate
interfaces", with prioritized sampling "including a sum-tree
implementation", and that "stale or overwritten references MUST be
rejected". All three are implemented:

- **One read interface, two retention policies.** `replay::TransitionStore`
  exposes occupancy, a `SlotRef` per slot and the transition behind a
  reference. `ReplayRing` declares `RetentionPolicy::BoundedRing` and
  overwrites its oldest slot; `RolloutBuffer` declares
  `RetentionPolicy::OnPolicyBatch` and refuses a push past capacity. A
  sampler draws from either and knows neither.
- **Generations make a reference checkable.** Every ring write bumps that
  slot's generation, so a `SlotRef` taken before the write fails with
  `TransitionError::StaleGeneration` instead of reading the transition that
  replaced it — the failure that would otherwise train a learner on data it
  did not select. The on-policy buffer never overwrites a live slot, so its
  only staleness boundary is `clear()`, which bumps a buffer-wide
  generation. Clearing deliberately does *not* reset generations: a
  reference taken before a clear has to stay refusable after it.
- **Prioritized sampling over a sum-tree.** `(|error| + epsilon)^alpha`
  priorities, stratified selection over equal segments of the total mass,
  and `(1 / (n * p))^beta` importance weights normalized so the batch
  maximum is 1. The tree is a complete binary heap in one array, leaves
  rounded up to a power of two; padding leaves hold zero mass and can never
  be drawn. A zero total mass, a negative or non-finite priority, a
  non-finite exponent, and a tree too small to address the store are each
  refused by name rather than resolved by picking index zero.
- **A stale priority is reported, not resampled.** If the tree selects a
  slot the store no longer holds, the draw fails with
  `SamplerError::StaleSlot`. Quietly redrawing would bias the distribution
  by exactly the stale mass, which is the kind of silent bias this project
  refuses elsewhere.

## A bound that reports what it cost

SPECS.md §7.6 item 1 bounds training storage and requires that "on-policy
rollout storage MUST report capacity exhaustion rather than silently
overwrite samples before the learner consumes them". The refusal itself was
already there (`RolloutError::CapacityExhausted { capacity }`); what was
missing is that nothing *counted* it, so a caller that handled a push error
by stopping — which is exactly what `PpoAgent::collect_rollout` did, before
the section below — left no record that the rollout had been truncated. A bound you cannot
measure is indistinguishable from a bound you never hit.

`TransitionStore::capacity_accounting` now returns
`CapacityAccounting { accepted, evicted, refused }` for any store: pushes
accepted, stored transitions evicted to make room, pushes refused for want
of room, plus `lost()` (evicted + refused) and `is_lossless()`. Three
counters, read in O(1), never a scan and never an allocation, incremented
with `saturating_add` so a long run cannot panic on overflow.

- `ReplayRing` reports `evicted` (the same number as its existing
  `overwritten()`) and, for the degenerate zero-capacity ring that has no
  slot to overwrite, `refused`. Its eviction policy is unchanged: a ring
  that overwrites its oldest entry is doing its job, and the defect was
  only that it did so without a readable total.
- `RolloutBuffer` reports `refused` and can never report an `evicted`, which
  is the measurable form of its declared
  `RetentionPolicy::OnPolicyBatch` — plus concrete `accepted()` and
  `refused()` accessors for callers holding the buffer by type.
- **A schema rejection is not capacity loss** and is not counted. It is a
  refusal about the transition, not about room, and
  `TransitionError`/`RolloutError::SchemaRejected` already name it. Both
  stores have a test asserting the counters stay at zero across one.
- **The counters survive `clear()`**, deliberately, for the same reason
  generations do: they record what the store's bound cost over its whole
  life, and a learner that clears between collection phases would otherwise
  erase the evidence that phase three dropped samples. There is no reset
  method; a counter that can be zeroed is a counter a report can be wrong
  about.
- The trait method has **no default implementation**. A default returning
  zeroes would let a new store claim losslessness it had not measured, so a
  new store has to say what it counts.

What this does *not* cover: the accounting is in-memory only. §7.6 item 5's
persistent chunks would need the counters in the ADR 0007 checkpoint
schema, which is a schema version bump in `checkpoint.rs` and is not done —
a resumed run reports the losses of its own process, not of the run it
resumed.

## The collector says why it stopped

`PpoAgent::collect_rollout` used to answer a failed push with one unnamed
`break` (`if buffer.push(transition).is_err() { break; }`), collapsing the
two meanings `RolloutBuffer::push` keeps apart. A schema-invalid transition
therefore ended the rollout *as if the buffer were full*, and a short
rollout carried no record of its cause. On a path that produces training
data that is an evidence defect, not a tidiness one: a PPO update computed
over a rollout truncated for an unreported reason is a measurement whose
conditions are not recorded.

`collect_rollout` now returns a `RolloutReport { requested, collected,
stop, capacity }`, and the three outcomes are named by `RolloutStop`:

- `StepsCompleted` — every requested step was collected.
- `CapacityExhausted { capacity }` — the fixed batch filled up. This is the
  loop's *normal* terminating condition (PPO collects a fixed batch and the
  caller consumes it before collecting again), and the push the buffer
  refused is counted in `capacity.refused`.
- `SchemaRejected { episode_id, timestep, error }` — the environment
  produced a record the schema refuses. That is a defect in what was
  generated, so it is reported by name, with the record it happened on.
  Collection stops there: the transition is neither stored nor silently
  dropped-and-skipped, because continuing would leave the rest of the
  rollout's provenance unexplained. Nothing panics.

`RolloutStop::is_expected()` separates the first two from the third;
`RolloutReport::schema_rejection()` returns the `TransitionError` by
reference; `RolloutReport::lost()` forwards to the buffer's
`CapacityAccounting::lost()`. The report keeps **no tally of its own** —
`collected` is the difference of `RolloutBuffer::accepted()` across the
call, and `capacity` is `TransitionStore::capacity_accounting()` read in
O(1) at the end of it. Those counters are lifetime counters that survive
`clear()`, so `capacity` describes the buffer, while `requested`,
`collected` and `stop` describe the one call.

A report rather than a `Result<_, _>`: the two expected endings and the one
defect belong to one vocabulary a caller reads per rollout, and an error
return would have moved "how many records were lost" onto the branch that
no longer carries the counters. Nothing about PPO's semantics changed —
`update` still reads `as_slice` in collection order, and `compute_gae`
still takes explicit `next_values`, both for the recorded reasons below.
Existing callers that ignore the report still compile and behave
identically; `rollout.rs`'s module doc still describes the collector as
discarding the error, which is now stale text in a file this change did not
own.

**The recorded pendulum numbers are unaffected, and that is now asserted
rather than argued.** Both measuring tests size the buffer to exactly the
steps they request, so collection ended with `StepsCompleted` and never
reached the old `break` at all; `training_pipeline_runs_without_diverging`
and `ppo_stabilizes_the_pendulum_on_two_seeds` now assert
`RolloutStop::StepsCompleted` and the full step count on every iteration,
so the returns below are evidence about whole rollouts by construction. No
caveat is needed on the 90.8 / 96.2 / 97.1 figures.

**PPO deliberately does not use a sampler.** `PpoAgent::update` still reads
`RolloutBuffer::as_slice` in collection order, and that is not an omission:
generalized advantage estimation is a *sequential derived view* over a
trajectory (§7.6 item 3), so drawing its transitions out of order would
compute wrong advantages, not merely different ones. The separation the
clause asks for is between the interfaces, and it is real — the same
`UniformSampler` draws from the on-policy buffer in a test. A learner that
genuinely wants prioritized replay (an off-policy critic, the §9.4
competitive learner's behaviour buffer) is what `PrioritizedSampler` is
built for, and it needs no new transition format to use it.

**Not implemented, and not claimed.** Item 2's other MAYs — sequence/window
sampling and HER-style goal relabeling — are further implementors of the
same trait and do not exist. No persistence path exists for a ring (§7.6
item 5 chunks cover the on-policy buffer only), capacity accounting is not
persisted into a checkpoint, and no derived cache records a computation
version yet (item 3's second sentence). Neither store declares an
*admission rule* (item 7), and neither has been measured against an SoA
layout (item 1's "or an equivalently measured layout"): both hold
`Vec<Transition>`.

## Collecting from a CPU batch of environments

SPECS.md §9.1: "Start with CPU vectorized environments." The batch itself
is `robot_sim::batch::BatchEnv`; `batch_rollout` is this crate's half.
`PpoAgent::collect_batched_rollout` drives `steps_per_instance` timesteps
across every instance and writes `instances x steps_per_instance`
transitions into the same bounded `RolloutBuffer`, with the same three stop
reasons as the single-instance collector plus the instance that produced
them.

Three things had to differ from `collect_rollout`, and each is a decision
rather than an accident:

1. **One policy RNG per instance**, from `policy_seed.for_env(i)`. Drawing
   every action from one caller-supplied `Rng` would order the draws by
   batch shape, so instance `i`'s actions would change when the batch size
   changed — exactly the dependence a vectorized runner must not have.
2. **The normalizer's statistics are frozen for the duration of one
   collection phase**, and the phase's observations are folded into the
   live normalizer as they arrive for the *next* phase to use. Normalizing
   with moving statistics would make instance `i`'s input a function of
   what the other instances had already contributed.
   `collect_rollout` keeps its original online behaviour, so no existing
   result moved.
3. **One task closure per instance.** `robot_tasks::env::outcome_task_fn`
   reads a per-environment cell, so one shared closure over a batch would
   read whichever instance wrote last. A count mismatch is
   `BatchRolloutError::TaskCountMismatch`, not a silently reused closure.
   `batch_rollout::shared_tasks` exists for the stateless case and says in
   its own documentation that it is not a way around the rule.

Together those give the property
`a_batched_rollout_is_bit_identical_to_single_instance_rollouts` asserts:
within one phase, every value in every record of instance `i` —
observation, action, log-probability, reward, termination, seeds — is bit
for bit what a batch of one built from `base_seed.for_env(i)` produces.
What is *not* claimed: across phases, a batch of eight has fed the
normalizer eight times as many observations as a batch of one, so the two
runs' later phases differ. That is a property of how much data was
collected and is stated rather than papered over.

### The batch forced a GAE fix

A batched buffer is timestep-major: index `t + 1` is a *different*
environment's step. `compute_gae`'s recursion carries `running` from `t + 1`
to `t`, so feeding it such a buffer directly would carry one instance's
advantage chain into another's — the same class of mistake as the
cross-episode bootstrap described below, across environments instead of
across episodes. `gae::compute_gae_by_env` groups indices by `env_id` in
first-appearance order, runs the recursion once per environment and
scatters the results back, and `PpoAgent::update` now uses it. For a buffer
with one `env_id` — every single-instance rollout this crate has ever
collected — the gather is the identity and the results are bit-identical,
which `one_environment_grouped_is_bit_identical_to_the_ungrouped_recursion`
asserts with `to_bits()` rather than a tolerance.

## Environment steps per second, and what it does not license

`throughput` measures; it does not budget. The first recorded run is
`docs/benchmarks/batch-throughput-2026-11-29.toml`: on an undesignated
development host, release profile, the vendored G1 standing through a PPO
collection phase runs at **75.9 environment steps per second** for a batch
of four (13,176 us per environment step, five 1 ms solver steps each), and
the pendulum at 791,354. The §9.1 estimate follows by division: 1e8
environment steps is about 366 hours on one core.

SPECS.md §9.1 says performance "is not budgeted on the current development
machine" and that "no run on the current machine may be reported as meeting
a runtime target", and open question C-08 has not named a benchmark host.
So nothing in `throughput` compares a rate to a target: `ThroughputRun`
carries a duration and an `estimate`, and the record states a verdict
nowhere. Two refusals keep it honest — a zero-timestep run is
`ThroughputError::ZeroTimesteps` rather than an infinite rate, and a run
that finishes inside the clock's resolution is `ElapsedTooShort` rather
than a division by zero.

## A real bug `gae.rs`'s signature now prevents

The first version of `compute_gae` took one scalar `bootstrap_value` for the
segment's last step and inferred every other step's bootstrap as
`values[t + 1]`. That is wrong whenever a rollout chunk holds more than one
episode — which SPECS.md §7.6 explicitly permits — because the step right
after a truncated episode is the *first step of an unrelated, freshly reset
episode*, not a continuation of the one that just ended. `compute_gae` now
takes an explicit `next_values: &[f64]`, one entry per step, each evaluated
directly from that step's own recorded `next_observation`. The bug and its
fix are documented in `gae.rs`'s own doc comment, and
`a_truncation_in_the_middle_of_a_buffer_bootstraps_from_its_own_next_value_not_a_neighbor`
is the regression test that would have caught it.

## The pendulum negative result, and its correction

`ppo::tests::training_pipeline_runs_without_diverging` runs the full
pipeline for twenty update cycles and checks only that nothing diverges.
An earlier version asserted improvement over a zero-action baseline and
could not show it across reset ranges, fall angles and iteration counts.
That was recorded as a negative result rather than tuned away.

The cause was the task, not PPO. `robot-tasks`' `BalanceTask` paid only
negative per-step rewards (`-distance²`), and a fall ended the episode
with zero future value. Near the fall angle, falling was therefore worth
more to the critic than staying up imperfectly: the task paid the agent to
fall. Measured before the fix, at 100 updates of 2000 steps over three
seeds, the deterministic return was −9.1 to −9.4 against −9.7 for zero
action, the same within noise.

`BalanceTask` now has an `alive-v1` term: +1 per step that does not end in
a fall, withheld on the falling step. With it, PPO at learning rate 3e-3,
initial log-std 0, and 150 updates of 2000 steps holds the pendulum up.
Deterministic returns over 20 held-out resets are 90.8, 96.2 and 97.1 on
seeds 1, 2 and 3, against 34.2 for zero action, out of a possible ~100.
These were measured with this crate's test at the current revision in the
devenv toolchain. `ppo_stabilizes_the_pendulum_on_two_seeds` asserts it
for seeds 1 and 2 (above 85, and above baseline + 40); it is the evidence
SPECS.md §14 row A-13 asks for ("PPO solves small reference tasks across
multiple seeds"). `ppo_drives_a_one_step_bandit_policy_mean_toward_the_target`
still isolates the gradient machinery.

This is SPECS.md §3 applied to this crate's own history: the failed
verification was kept as a record, and its correction is recorded with
the measurement that supports it.

## The humanoid training path exists, and what that does and does not claim

`tests/humanoid_training_path.rs` runs the whole humanoid seam end to end:
the vendored G1 in `robot-sim`'s world under its own declared drives,
wrapped by `robot-tasks`' `HumanoidEnv` (`robot_tasks::env::g1_stand`, the
rollout-tier physics settings), rewarded by the stand task's registry
through the outcome channel, collected by `collect_rollout` and optimized
by `update`. The test asserts plumbing facts only: every control step
yields a schema-valid transition with a finite registry reward, widths
match the 29-drive action space, and the update genuinely moves the policy
parameters.

**The actor on this path no longer reads privileged state.** §9.2 requires
that "exported actors must pass an observation audit proving no privileged
inputs remain". `robot-tasks` declared the audit (`actor_audit`) and marks
`base_linear_velocity` and `base_height` privileged in every task — an IMU
measures neither — but nothing invoked it, and this test used to size
*both* networks at `HumanoidEnv::observation_width()`, the full width. The
actor was therefore trained on both entries; run against the actor it
actually built, the audit failed with
`["base_linear_velocity", "base_height"]`. The path now collects through
`robot_tasks::env::DeployableEnv`, which projects the observation onto the
deployable entries and runs the audit where that projection is built, and
`the_actor_of_the_humanoid_training_path_reads_no_privileged_entry` runs
`actor_audit` against the name set derived from the policy network's own
`input_width()` — not a hand-written list — while asserting that the two
entries are still *declared* privileged, since relabelling them would be a
worse defect than the one being fixed.

**The critic is not yet asymmetric, and that is the residue.** §9.2 permits
a critic that reads simulator-only state; `DeployableEnv::inner()` still
offers the full observation, but `PpoAgent` carries one observation per
transition and feeds it to both networks, so on this path the value
network is sized at the actor's width too. A genuine asymmetric critic
needs a second, wider critic observation in `PpoAgent` and in
`robot_types::transition::Transition`; neither change was made here, and
no result depends on it, because nothing humanoid is trained.

**Nothing humanoid is trained.** Two smoke-scale iterations verify the
seams; a policy that stands is a compute-scale run (hours of CPU at the
rollout tier, or the GPU-batched backend `SIMULATION_SPECS.md` targets)
that this workspace has not performed. The claim this section makes is
narrower and new: the path from the vendored robot to a PPO update is
built, tested, and runs.

## Checkpointing

SPECS.md §9.2 requires "checkpoint/resume including optimizer, RNG and
normalizer state." A checkpoint is a directory: one chunk file per piece of
state (networks, log-std, both Adam moment sets, normalizer, config, counters,
RNG, parameter groups) plus a `manifest.toml` written last as the commit point.
The current schema is version 2 (ADR 0007); version-1 checkpoints are rejected.

- `save(dir, &agent, &rng)` takes no revision, so it records
  `SourceRevision::NotRecorded` with that as the reason. It used to write the
  string `"unknown"`.
- `save_with_metadata(dir, &agent, &rng, &revision)` takes a
  `robot_artifacts::manifest::SourceRevision` — a state, not an optional
  string — so a caller with nothing to record chooses between a stated reason
  and `Absent` at the call site. A blank or `"unknown"` revision is now
  unrepresentable rather than refused on the way out:
  `SourceRevision::determined` refuses it when the state is built.
- `load(dir)` returns `(PpoAgent, Rng)`. `load_with_metadata(dir)` also returns
  a `CheckpointMetadata` whose `source_revision` is one of the three states.

### Source revision is a state, not a string

SPECS.md §13 requires every run to record its source revision. This manifest
held it as a `String` that defaulted to `"unknown"` — a value that read
identically whether the revision could not be determined, was deliberately not
recorded, or was simply never supplied. It is now the same three-state
`SourceRevision` `robot_artifacts::manifest::Environment` uses, written as one
key per state, so no key can hold a placeholder:

| State | In `manifest.toml` | Written by |
| --- | --- | --- |
| `Determined(rev)` | `source_revision = "<rev>"` | `save_with_metadata` with a revision |
| `NotRecorded { reason }` | `source_revision_not_recorded = "<reason>"` | `save`, naming itself as the entry point that takes none |
| `Absent` | neither key | nothing — it is what a manifest written before the field existed reads as |

Nothing here determines a revision: ADR 0003's dependency closure admits no
process launch for `git` and this crate reads no environment variable or
lockfile, so a revision arrives from the caller or an absence is recorded as an
absence. A manifest still carrying `source_revision = "unknown"` is refused by
name (`CheckpointError::Manifest` quoting
`ManifestError::PlaceholderSourceRevision`) rather than read as any of the
three, and so is a manifest naming both keys at once. The chunk format is
unchanged, and a determined revision still uses the key it always used, so the
manifest stays at schema version 2; **ADR 0007 item 7 still describes the
`"unknown"` default and needs the records change this did not make.**

Loading is all-or-nothing. Every chunk is checked against its manifest digest and schema, and the policy and value topologies are checked against the observation width and the scalar value output. Parameter-group tables are checked against their networks. The agent is built only after all checks pass. `save` refuses to overwrite an existing manifest. The generation counter lives in the `counters` chunk, not the manifest.

## Parameter groups

`robot_nn::mlp::ParamGroup { name, range, frozen }` names a flat slice of a
network's parameters (layer weights, then biases, layer by layer). `PpoAgent`
keeps one table per network (`set_policy_groups`, `set_value_groups`). The policy table indexes the mean network's parameters followed by the log-std vector, so `log_std` can be frozen like any other slice. Each
table is checked against its network before it is stored: names must be
non-empty and unique, ranges non-empty, inside the parameter count, and
non-overlapping. A frozen group keeps its weights, first moment and second
moment unchanged on every update, so momentum cannot move it; frozen `log_std`
entries are skipped bit for bit. Tables are stored in the `param-groups` chunk,
checked again on save, and re-validated on load.

## PPO's capability manifest

SPECS.md §9.3: "Every algorithm supplies a capability manifest … The manifest
MUST declare stable method ID and version, supported interfaces/capabilities,
observation and action schema versions, required data, feature gate,
determinism limits, and artifact compatibility." The type is
`robot_types::capability::CapabilityManifest`; `capability::ppo_manifest` is
the first implementation that publishes one, and the honest parts of it are the
ones that say *less* than the specification lists:

| Field | What PPO declares | Why |
| --- | --- | --- |
| Method ID / version | `robot-learn/ppo`, implementation `1.0` | The crate half of the ID is the crate whose Cargo features the gate is checked against |
| Capabilities | initialization, observation requirements, action contract, experience collection, update, checkpoint | **Not** export and **not** evaluation. §9.3 lists both, and this crate has neither: bundle export is `robot-artifacts`/`robot-cli`, evaluation is `robot-eval`. Declaring them because the specification lists them is the defect the manifest exists to catch |
| Observation / action | `transition.observation@1.0`, `transition.action@1.0`, both `DeclaredWidth::FromEnvironment` | The widths are not PPO's to declare: it trains against any `robot_sim::env::Environment`. `PpoAgent::capability_manifest` resolves them to one constructed agent's network widths, and a test asserts those equal the `TransitionSchema` the same agent writes |
| Required data | collected through `Environment`/`BatchEnv`; `StoredData::None` with its reason | On-policy, so there is no corpus — recorded as a reason, never as an empty list |
| Feature gate | `FeatureGate::Baseline` | §9.6 item 3 keeps the default feature set the qualified baseline, and §9.2's PPO *is* that baseline. `DECLARED_FEATURES` is empty, and `the_declared_feature_list_matches_this_crates_cargo_manifest` reads this crate's own `Cargo.toml` at compile time rather than trusting the constant |
| Artifacts | `checkpoint@2.0`, `transition@1.0` | The checkpoint major is the integer `checkpoint.rs` actually writes, read back out of the source by a test so the two cannot drift |

### What is asserted and what is only declared

The six determinism scopes are declared in full, because an omitted scope would
be read as whichever answer suited the claim:

- **Same build, same device** and **across resume** — asserted by
  `resumed_training_matches_an_uninterrupted_run_bit_for_bit`.
- **Across batch shape** — asserted by
  `a_batched_rollout_is_bit_identical_to_single_instance_rollouts`, *within one
  collection phase only*. Across phases the runs diverge, because a batch of
  eight has fed the normalizer eight times as many observations; the
  qualification says so in the manifest, not only here.
- **Across thread counts** — **declared, not asserted**: this crate spawns no
  thread, holds no shared mutable state and uses no atomics, so there is no
  thread count for a result to depend on. The claim expires the moment a
  parallel runner exists.
- **Across builds** and **across devices** — **not claimed**. Nothing here has
  been compared across toolchains, optimization levels or hosts, and C-08 has
  named no benchmark host. A limit nothing measured is not a limit.

`every_asserted_determinism_claim_names_a_test_this_crate_contains` reads the
crate's own sources and fails if a claim cites a test that does not exist.
Nothing in this crate consults a manifest at run time: it is a declaration a
run record and a registry read before work begins (§9.6 item 4).

## The §9.7 retriever, and what it does not claim

`retrieval` is the §9.7 retrieval-augmented learner, behind this crate's only
Cargo feature (`retrieval`, **off by default**). What it is: a declaration and
a data-selection stage. §9.7's own opening paragraph calls this "offline data
selection", and §3 forbids reporting it as a runtime capability, so nothing
here updates a network — `ppo` does, over the batch
`CorpusRetriever::compose_batch` composes.

Every element §9.7.1 requires is declared in the capability manifest, as
`robot_types::retrieval::RetrievalDeclaration`, and none of them has a
default:

| Element | Refused by name when |
| --- | --- |
| Corpus | Unnamed, no revision, no licence identifier or no licence source reference, or a provenance with a blank name. There is no `Unknown` provenance variant |
| Query | It reads no field, repeats one, names a field the §7.6 transition schema does not have, or names an observation/action component outside the width the schema declares |
| Retrieval unit | It is a view over any record other than `transition` ("never as a new format"), over an unreadable schema version, or has a length of zero |
| Similarity | The function is unnamed, **its version is blank or malformed**, or an approximate alignment does not name the §9.7.2 item 7 crossover measurement and the recall loss it cost |
| Admission filter | It declares no check (it would admit everything), omits any of the four mandatory checks, repeats one, or declares a feasibility check with no name or no statement of what it rejects |
| Mixing | The retrieved share is not finite in `[0, 1]`, exceeds `MAX_RETRIEVED_FRACTION` (0.5 — retrieved data would dominate and §9.7.2 item 4 could not attribute the result to selection rather than volume), is zero throughout, or anneals over zero updates |

Beyond the declaration, this module refuses: a fragment that cannot name the
corpus, episode and embodiment it came from (§9.7.2 item 2), a fragment whose
transitions disagree about that, a fragment naming an undeclared corpus, a
fragment longer than the declared retrieval unit, a declared index width that
is not the query's field count, a declared feasibility check with no
predicate, a query reading a task-data key a transition does not carry, and a
batch too small for the declared share to place one sample under the cap —
rather than rounding that share to nothing, which is the "retriever that is
doing nothing" of §9.7.2 item 5.

**Exclusion is by construction.** The admission filter runs in
`CorpusRetriever::build`, before the index exists, so a held-out, unlicensed,
cross-embodiment or non-conforming fragment is not in the structure ranking
reads (§9.7.2 item 3, and the lesson `robot_adapt::retrieval` records for
§11.3 row 8). `a_held_out_episode_cannot_be_retrieved_because_it_is_not_in_the_index`
makes the held-out fragment the *nearest* one, so a filter applied after
ranking would have returned it.

**One index, already measured.** §9.7.2 item 7 makes exact search the default,
per Appendix B.2.5, so the retriever keys `robot_skills::index::ExactIndex`
(benchmarked in `docs/benchmarks/exact-search-2026-11-29.toml`) by
`FragmentKey` rather than adding a second index. §10.1's position is unchanged
by the reuse: approximate indexing is not adopted without the crossover
measurement, and `Alignment::approximate` cannot be built without naming it.

### What is absent, and is not papered over

- **No corpus.** C-07 has licensed none. `fixture_declaration` is
  repository-authored and classed `CorpusFidelity::Synthetic`, whose
  `cannot_support()` says in words that a result over it is a statement about
  the mechanism. An unaudited licence is declarable and admits nothing.
- **No embedding model.** None exists here and this change adds none. The one
  feature source is `FeatureSource::Structured { function, revision }` over
  `declared_field_means`. §9.7.6's model identity and version have a field and
  a refusal (`EmbeddingModelNotNamed`) waiting for them, so an index that
  claims an embedding it cannot name is refused — there is simply nothing to
  put in it yet.
- **No comparison.** §9.7.2 item 4's target-only and whole-corpus runs at
  equal budget are **not** here and nothing above implies them: at the
  throughput of `docs/benchmarks/batch-throughput-2026-11-29.toml` they are
  hundreds of core-hours, and they are a different unit of work under
  `docs/multi-agent-integration.md` class G, where G3 is not the author of G2.
- **No checkpoint capability.** `checkpoint` stores no retriever state — not
  the index, not the ledger, not the retrieval generation — so the manifest
  does not declare `Checkpoint` and does not claim `AcrossResume`. A resumed
  run would rebuild the retriever rather than continue it.

### Removability

§9.7.2 item 8 and §9.6 items 3 and 6: with the feature off, nothing in the
default build names the retriever, the shared transition schema is untouched,
and `ppo_manifest()` is byte-identical — `retrieval: None` and
`FeatureGate::Baseline`. With the feature *on*,
`the_baseline_manifest_is_untouched_by_this_extension` asserts the same thing,
and `a_manifest_that_claims_the_baseline_gate_for_retrieval_is_refused` makes
a retrieval declaration behind no feature gate a typed refusal rather than a
review comment. `cargo test -p robot-learn` (no features) is the baseline
suite; `cargo test -p robot-learn --features retrieval` adds this module's.

## Testing

`cargo test -p robot-learn`: 122 library tests plus the two
`humanoid_training_path` integration tests and the three
`batch_throughput_run` ones — the smoke-scale PPO path and
the §9.2 privileged-input audit over the actor it builds (one of the 94, `child_process_reads_checkpoint`, is a helper that only does work when spawned by `checkpoint_is_loaded_by_a_separate_process`). They cover: every gradient (backprop through `Mlp`, the Gaussian policy's log-probability with respect to both mean and log-std) checked against central finite differences; Adam checked against a convex quadratic; GAE checked against a hand-computed trajectory, the truncation/termination distinction, and the cross-episode bootstrap case above; the rollout buffer's capacity-exhaustion and schema-rejection paths; the
capacity accounting above (`every_refused_push_is_counted_so_a_truncated_rollout_is_visible`,
`capacity_counters_survive_a_clear_and_exclude_schema_rejections`,
`a_fresh_buffer_reports_no_capacity_loss`,
`the_ring_reports_what_its_bound_cost_without_a_scan`,
`a_zero_capacity_ring_counts_its_refusals_as_capacity_loss`,
`clearing_the_ring_does_not_reset_its_capacity_counters`,
`a_schema_rejection_is_not_counted_as_capacity_loss`); the collector's three
stop reasons (`a_schema_invalid_transition_is_reported_by_name_not_as_capacity_exhaustion`,
which drives an environment whose observation width changes mid-rollout and
asserts the exact `RolloutStop::SchemaRejected` variant rather than merely
that something went wrong, `a_rollout_that_fits_its_buffer_reports_every_requested_step`,
and `collect_rollout_stops_cleanly_at_buffer_capacity`, which now also
asserts `RolloutStop::CapacityExhausted { capacity: 10 }` and the one
counted refusal); the ring, sampler and
sum-tree tests described above; the checkpoint round trip, the resumed-training bit-equivalence test, the separate-process load, and the rejection tests for schema version, missing chunk, swapped digest, corrupt chunk, truncated manifest and topology mismatch; the three revision states — that `save` writes its stated reason and no `source_revision` key, that a manifest naming neither key loads as `Absent` rather than as `"unknown"`, and that the `"unknown"` placeholder and both keys at once are each refused by name (`a_manifest_naming_no_revision_key_loads_as_absent_rather_than_unknown`, `a_manifest_carrying_the_unknown_placeholder_is_refused_by_name`, `a_manifest_naming_both_revision_keys_is_refused_as_a_contradiction`); parameter-group round trip and out-of-bounds rejection on load; a PPO update in which a frozen policy group stays bit-identical while unfrozen parameters change; invalid group tables leaving the agent unchanged; and the two PPO-level tests described above. The batched collector adds ten of the library tests: batch-size
bit-identity, per-instance resets with diverging episode seeds, the
timestep-major `env_id` layout, the task-count, observation-width and
`EnvId`-overflow refusals, capacity exhaustion and a named per-instance
schema rejection, the frozen-statistics rule in both directions, and a
three-round collect-and-update loop; `gae` adds the two grouping tests
above and `throughput` six, four of them analytic (the rate and the
duration estimate as exact arithmetic, the substep count, and the two
refusals) plus a TOML round trip. The measurement runs themselves are
`crates/robot-learn/tests/batch_throughput_run.rs` (two measurement tests,
one record check), which also reads the
committed `docs/benchmarks/` record back and recomputes every rate in it
from the step count and elapsed time beside it — so a hand-edited figure
fails the gate. `capability` adds ten: that PPO's manifest validates against this crate's own
feature list, that the list equals the `[features]` table of `Cargo.toml`
(now exactly `retrieval`, and PPO's gate is still asserted to be the baseline
rather than inferred from that table being empty), that a gate on a feature
this crate does not declare is refused by
name, that export and evaluation are not declared, that the stored-data absence
carries its reason, that exactly the three measured determinism scopes are
asserted while the thread-count one is only declared and the build and device
ones are not claimed, that every asserted claim names a test this crate
defines, that the checkpoint artifact version is the one `checkpoint.rs`
writes, and the two width tests above.
`GaussianPolicy`'s deterministic trait action and allocation-free sampled action are checked against their existing reference paths. `robot-nn` adds mask tests for `Mlp::frozen_mask`.

`cargo test -p robot-learn --features retrieval`: 147 library tests — the 122
above plus `retrieval`'s 25. Those cover the fixture declaration's
completeness and its synthetic class; the manifest validating against this
crate's feature list and naming its gate; the baseline manifest being
unchanged with the feature on; the baseline-gate refusal; nearest-admissible
ranking; bit-identical repeat retrieval (which is what the
same-build/same-device determinism claim cites); the held-out exclusion test
described above; an unlicensed corpus admitting nothing; the
embodiment-compatibility and schema-conformance refusals counted under their
own check names; a declared feasibility check with and without its predicate;
unlabelled, empty, disagreeing, over-long and undeclared-corpus fragments; a
missing task-data key and an out-of-range component; a wrong-width query and a
zero-k retrieval; a declared index width that is not the query's field count;
the mixing cap holding for every batch size from 2 to 63; the too-small-batch
refusal; both empty-retrieval behaviours; a composed batch in which every
retrieved transition still names its corpus, episode, embodiment and retrieval
generation; the three "plan asks for more than was supplied" refusals; the
held-out set's declared-absence states; the provider seam answering through
`&dyn ExperienceRetrievalProvider`; and that every asserted determinism claim
names a test this module defines.
