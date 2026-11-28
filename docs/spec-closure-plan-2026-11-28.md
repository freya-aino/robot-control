# Spec closure plan, 2026-11-28

Twenty items drawn from the `[~]` and `[ ]` entries of `docs/spec-checklists/`,
split between two sessions. Every item below was re-verified against the
current tree before being listed: the checklists were last audited 2026-10-30
and roughly thirty commits have landed since, so several of their `[ ]` verdicts
are already false (the incident ring, the NEES machinery, the lexical skill
catalog and the feasibility guard table all exist now). Where that is the case
the item names the open residue, not the whole clause.

Nothing here requires hardware or a training run. The split is by crate, so the
two sessions do not touch the same files.

## Session `robot-control-f2` — runtime, safety supervisor, operability

**Status: all ten done, gate green** (`cargo test --workspace` 1487 passed,
0 failed; fmt and clippy clean; both feature-on lints clean; exclusion gate
ok). Decision records: ADR 0027 and ADR 0028. Two items landed as `[~]`
rather than `[x]` in the checklists, for reasons recorded there and below:
5.13's timing run is unloaded and on no designated host, and 12.2.1's
hazard register needs a named person to accept each residual risk, which
is not an agent's signature to write.

Crates: `robot-control`, `robot-supervisor`, `robot-types` (`mode.rs`,
`fault.rs`), `devenv.nix`, `docs/benchmarks/`.

| # | Clause | What is open |
| --- | --- | --- |
| 1 | 5.11 | `incident.rs` has the fixed pre/post ring and a drop counter, but `control_loop.rs` never references it and `FaultLog` is cleared every tick. Wire the recorder into `ControlLoop::tick` behind a reserved event channel, so a supervisor fault captures its own pre/post window. |
| 2 | 5.13, A-15 | The loop tests drive `SteppedClock` with zero advance, so no wall-clock latency has ever been measured. Add a qualification harness reporting compute duration, sensor-to-command age and decision age as separate numbers, p99.9 against the 8 ms objective, written to `docs/benchmarks/` and admitted to the ledger. |
| 3 | 4.7 | `ControlLoop::tick` has no operator or scripted command input — only the `ControlSource` label exists. Add the input path and bind it to the same envelope and supervisor as the enclosing hardware mode. |
| 4 | 4.8 | `FirmwareContract.command_expiration` is set in fixtures and never read on any tick path. Read it, and make stale operator input stop motion rather than be held. |
| 5 | 4.12 | `Supervisor::check_tick` applies the profile's full joint limits in every mode. Add the reduced torque and velocity envelope for `hw-supported`, and enforce `allowed_modes` (also fixture-only today). |
| 6 | 4.9, 12.3.3 | `TickInput` carries no area or presence signal and `Fault` has no category for one. Add both, and handle a human in the exclusion zone as a stop condition, never a task input. |
| 7 | 12.2.6 | No energy budget accounting exists. Enforce it in the supervisor, outside the policy. |
| 8 | 12.2.1 | Add the per-robot, per-operating-mode hazard register — cause, detection, control, accepted residual risk — as a versioned artifact, with supervisor controls linked to its rows. |
| 9 | 13.17 | No fault-record type exists; `CompletionReason::Fault` carries a bare identifier string. Add a record linking symptom, measurement, resolution, dependency version and episode record, and wire the completion reason to it. |
| 10 | 2.2.4, A-01 | `enterTest` exists but no CI job does, and `scripts.robot-exclusion-gate` cannot fail. Make the gate able to fail and run the suite through `devenv test` in CI, discharging A-01's open clause. |

## Session `robot-control-b6` — storage and sampling, retrieval tiers, importer robustness

Crates: `robot-types` (`transition.rs`, storage), `robot-learn`, `robot-skills`,
`robot-artifacts`, `robot-perception`, `motion-io`, `robot-model`.

| # | Clause | What is open |
| --- | --- | --- |
| 1 | 7.6.2 | No sampler trait exists and `PpoAgent::update` is full-batch over the buffer. Separate storage from sampling, add prioritized sampling via a sum-tree, and reject stale references. |
| 2 | 10.2.3 | Candidate selection has no uncertainty or out-of-distribution detection. Add both. |
| 3 | 10.2.4 | Rejection reasons and routing frequency are not logged. Add bounded, allocation-free counters on the routing path. |
| 4 | 10.6.5 | `ExpertCache` has a byte budget and eviction but no expiry and no decision age. Add explicit cache expiry and record decision age at R1 and R2. |
| 5 | 10.6.1 | Enforce in code that R0 corpus retrieval is offline, has no deadline, and never appears in a deployed bundle — a test, not a convention. |
| 6 | 10.1.4 | `ExactIndex` exists but no exact-search benchmark has been recorded. Run and admit one, since it is the precondition for ever adopting an approximate index. |
| 7 | 10.1.2 | `GuardTable` and `FeasibilityState` cover part of the filter. Extend to the full clause — support polygon, reach, actuator health, opponent geometry — and make routing refuse on a missing signal rather than pass it. |
| 8 | 12.5.3 | The opponent store does not degrade to opponent-agnostic behaviour when unavailable. Make it, and test the unavailable path. |
| 9 | A-06 | `consistency.rs` already computes NEES. What is missing is the battery: sensor-fault, dropout, outlier, slip and conditioning-stress cases measured against declared thresholds. |
| 10 | A-04 | No fuzz sweep exists for the URDF or BVH importers, and `bvh.rs` leaves units to the caller. Add the sweeps and reconcile the units. |

## Not in scope here

The two gates that actually move the project — simulator throughput
qualification (A-12) and the motion tracker (A-14) — are deliberately absent.
Neither is a checklist residue; both are phase-sized work.
