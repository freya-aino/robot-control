# robot-adapt

Limited-data adaptation, per SPECS.md §11.3: every row of its method
table that the specification permits, the table's binding order enforced
as code, and the obligations every method carries; plus step 7 of §11.1's
transfer path, the targeted collection of model-mismatch evidence that
licenses the two methods making up step 8. Depends on
`robot-types`, `robot-model`, `robot-nn`, `robot-artifacts`, and
`robot-learn` behind the default `training` feature.

## What's here

| Module | SPECS.md §11 | Contents |
| --- | --- | --- |
| `ladder` | ordering rule, obligation 7 | `AdaptationLadder`: a method may be scheduled only after every method above it has an evidence-backed *insufficient* measurement on the same robot. Simulation-guided fine-tuning also needs a `HardwareUpdateDecision`. Multi-simulator randomization is refused because §9.1 grants no second simulator |
| `mismatch` | §11.1 step 7, §11.3 closing paragraph | `MismatchCollection`: a run declared before it collects — named hypothesis, model identity, the `TriggerCondition`s whose firing retains an episode, and a background-sample interval. `MismatchEvidence` carries the retained episodes, their standardized residuals, and the `EvidenceClass` that says what they can be used to claim |
| `sysid` | row 1 | Ridge least squares with singular values and per-parameter standard errors; `identify_joint` (inertia, viscous, Coulomb, offset) |
| `history` | obligations 2, 3 | `HistoryWindow`: declared deployable observation names (privileged names refused), fixed length, `Short`/`Stale`/`Discontinuous`/`Ready` |
| `encoder` | rows 2, 6 | `ContextEncoder`: the declared default context when the window is not ready, and a count of inputs outside the training envelope. `fit`/`train` (feature `training`) |
| `correction` | row 3 | `CorrectionModel` fitted only on `AlignedTransition`s (real and simulated step from the same start), with held-out error with and without correction |
| `residual` | row 4, obligation 4 | `ResidualBound`: per-dimension authority and rate limits enforced outside the residual, NaN treated as zero, saturation counted per dimension |
| `finetune` | rows 5, 7, obligation 5 | `fine_tune` (feature `training`): only unfrozen `ParamGroup`s train. The outcome always carries the frozen baseline (the rollback artifact) and is accepted only if held-out loss beats it. `GuidedObjective` for the simulation-derived term |
| `retrieval` | row 8 | `retrieve`: an admission filter is required and runs before ranking. Refusals are counted. **Not** the SPECS.md §9.7 experience-retrieval provider — that is `robot_learn::retrieval`, which declares its corpora, query, retrieval unit, similarity and mixing in a capability manifest; this selects whole prior episodes for an adaptation run with a caller's closure and declares nothing. The two are separate mechanisms and share no measurement |
| `morphology` | row 9 | A profile-only morphology descriptor, and `TransferEvidence::claim`: one held-out robot is pretraining-set evidence, two or more distinct ones are a transfer claim |
| `report` | obligations 5, 6 | `AdaptationReport`: baseline and adapted held-out metrics with regressions listed, rollback artifact, and cost in real minutes, real episodes, interventions, downtime and simulation steps; rendered as `adaptation-report/1` TOML |

## Decisions worth knowing

**The order is a gate, not advice.** §11.3: "a method MUST NOT be
scheduled before the methods above it have been measured and found
insufficient on the same robot." `may_schedule` returns the blocking
method. A method found *sufficient* closes the ladder below it.

**A residual is evidence of mismatch with something, and the something
is typed.** `MeasuredAgainst` is the only way to supply a measurement, and
it forces the caller to say where the measurement came from:
`SameModel` (a re-run of the model that made the prediction),
`VariantModel` (a deliberately different model) or `RecordedEpisode`
(logged data, with the mode it was *physically produced* under).
`EvidenceClass` follows from that, ordered `SelfConsistency` <
`ModelDisagreement` < `AgainstRecordedSimulation` < `AgainstHardware`, and
`cannot_support()` states the limit in words that travel with the record
and into the `mismatch-evidence/1` TOML. Within one run the class is the
*weakest* record's: one simulated episode in an otherwise hardware set
makes the set's claim the simulated one. Across runs on one robot,
`AdaptationLadder::best_mismatch_class` takes the strongest, because a
robot is licensed by the best run anyone completed on it.

**Step 7 licenses step 8, and only hardware evidence does.** §11.1's path
puts "collect targeted evidence of model mismatch" before "update the
simulator or train a bounded adapter offline", so
`Method::requires_mismatch_evidence` is true for exactly the two methods
that are step 8 — simulator correction and the bounded residual — and
`may_schedule` refuses them with `NoMismatchEvidence` when step 7 has
collected nothing on that robot and `MismatchEvidenceIsNotHardware` when
what it collected is simulation against recorded simulation. The rows
below are not held behind this gate: they carry obligation 5's held-out
evaluation, which is a different requirement, and reading them into step 8
would be this crate inventing a rule §11.1 does not state.

**Deployment carries no autograd.** §6: "Deployment does not depend on
training autograd code." The deployable parts (history window, encoder
inference, residual bound, ladder, report) build without `robot-learn`.
A robot-side consumer depends on this crate with
`default-features = false`, and both feature sets are linted.

**Out of range is loud.** Row 6's limitation is that a regressed latent
"fails silently outside" its randomization ranges. `ContextEncoder`
records the per-input envelope it was trained on and reports how many
inputs of each window fall outside it.

**Rollback is always there.** `FineTuneOutcome` keeps the untouched
baseline next to the candidate, `accepted` is decided on held-out data,
and `deployable()` returns the baseline whenever the candidate did not
beat it.

## What is not here, and why

- **Multi-simulator randomization** (row 10) needs a second qualified
  simulator. §9.1 does not grant one, so the ladder refuses the method.
- **Hardware mismatch evidence.** No robot has been commissioned (open
  question C-02), so every collection run this crate has performed is
  simulation against simulation or simulation against a recorded
  simulated episode: `EvidenceClass::AgainstRecordedSimulation` at best.
  That is a real capability — it finds model error against logged data,
  with a named hypothesis and a standardized residual — and it is not
  evidence of mismatch with a physical robot. Consequently
  `AdaptationLadder` cannot today be brought to a state where simulator
  correction or the bounded residual may be scheduled, and the tests that
  show the gate opening construct a `RecordedEpisode` whose declared mode
  is a hardware one. Provenance is caller-declared and unverifiable from
  here: the module refuses a *declared* simulation source dressed up as
  disagreement (a variant model that is the model under test, a replay
  that names replay as its source mode), and it cannot detect a caller
  that lies about the mode.
- **Triggering on live signals.** `TriggerCondition` reads named values
  the caller hands it; nothing in `robot-control`, `robot-perception` or
  `robot-sim` feeds it yet, so no episode has been retained from a running
  loop. `robot-perception`'s `BaseStats::rejected` (slip-gate rejections)
  and the episode record's `ActuatorHealth::saturated` are the intended
  sources, and wiring them is the residue of checklist items 11.1.5 and
  11.4.7.
- **Running adaptation on a robot** is not this crate's job. These are
  components and gates. Each method is an extension under §§9.3 and 9.6
  with its own manifest and conformance run, which belong to the training
  and control crates that wire them.

## Testing

`cargo test -p robot-adapt`: 43 tests (39 with `--no-default-features`).
They cover:
- the ladder's order, per-robot scoping, closure by a sufficient method,
  the hardware decision, the refused second simulator, evidence required,
  and step 8 refused without step-7 evidence, refused again when that
  evidence is against recorded simulation, and licensed on one robot only
  by hardware evidence;
- a collection run refused without a hypothesis, a model identity, a
  declared condition or a background interval; a residual refused by
  quantity when its uncertainty is absent; a condition refused when the
  candidate does not carry its signal; a run refused when a declared
  condition never fired or nothing fired at all; a self-consistency
  residual classed as such; a "variant" that is the model under test
  refused by name; replay refused as a source mode; one simulated episode
  degrading a hardware set; background samples kept at the declared
  interval; a known 3-sigma model bias recovered as a mean standardized
  residual of 3.0 ± 0.3 over 200 triggered episodes; and the evidence TOML
  naming its class and what it cannot support;
- exact recovery, unidentifiability and joint dynamics with standard
  errors that shrink with data;
- window states and privileged names refused;
- an encoder that learns damping from history, flags extrapolation, and
  falls back to the default when short;
- a correction learned and validated on held-out data, and one that does
  not generalize, reported as such;
- residual authority, rate and saturation;
- a bias-only adapter accepted, a regressing fine-tune not deployed, and
  a guided objective;
- retrieval filtering before ranking;
- the G1 descriptor and transfer-claim scope;
- the report's regressions and TOML.
