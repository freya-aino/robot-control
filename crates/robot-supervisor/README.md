# robot-supervisor

The independent supervisor of SPECS.md §12.1: the last stage before the
actuator interface. Depends only on `robot-types` and `robot-model`.

This crate is **not** in SPECS.md §6's workspace table. Its extraction is
justified and recorded in
[`docs/decisions/0004-nn-and-supervisor-crate-extraction.md`](../../docs/decisions/0004-nn-and-supervisor-crate-extraction.md):
§12.1 requires the supervisor to "MUST NOT import the policy, retrieval or
personality crates," and as a *crate* with no dependency edge to
`robot-learn`, `robot-skills` or `robot-persona`, that rule is something
`cargo tree` confirms rather than something a reviewer has to remember to
check.

## What's here

| Module | Contents |
| --- | --- |
| `fault` | `Fault` (fifteen categories, each carrying its measurement and limit), `PresenceSource`, `FaultLog<N>`: a fixed-capacity, allocation-free record with an overflow counter |
| `policy` | `Response` (clamp / hold / reject / e-stop), `FaultPolicy`: a validated, total category→response mapping |
| `supervisor` | `Supervisor<N>`: construction-time setup from a `RobotProfile`, then a per-tick `check_tick` that allocates nothing; `with_envelope` installs the monitor below and `with_reduced_envelope` the §4 reduced envelope. `TickInput` carries the `ControlSource` and the applied command's age, so the teleoperation and scripted paths are checked inputs rather than labels |
| `activation` | `activation::gate`: the one place that composes mode evidence, profile activation, the hazard register and the loaded reduced envelope. Not reachable from `check_tick` — activation reads registers and files, and a control tick may do neither |
| `envelope` | `EnvelopeMonitor`: each actuator's torque-speed envelope through its transmission, thermal derating from `derate_start` of the limit to zero at it, consecutive-saturation counting, per-site contact energy budgets, and the interlocks the current mode requires. `ReducedEnvelope`: fractions of each joint's own declared torque and velocity limits, refused outside `(0, 1]` |
| `hazard` | `HazardRegister`: §12.2's per-robot, per-mode register. `validate` refuses an incomplete entry, a hazard nobody accepted, or one whose only control is learned. `ready_for` gates hardware modes on an analysed, valid register. `initial` gives the section's starting table, marked as not analysed |

## "Clamp-and-continue is not sufficient for every fault"

SPECS.md §12.1 states this as a requirement, and §12.2's hazard register
names which faults need more: "Uncommanded motion" (stale command / mode
confusion) is controlled by "watchdog outside the policy process," and "Loss
of transport" by "firmware-side command expiry" — neither is a clamp.
`FaultPolicy::new` enforces this as a constructor-time check: it refuses to
build a policy that assigns `Response::ClampAndContinue` to `NonFiniteObservation`,
`StaleObservation`, `CommunicationsLost`, `NonFiniteCommand` or
`ActuationNotPermitted`. A caller that tries gets a `PolicyError` back, not a
policy that silently does the wrong thing on a robot.

## The checks the control loop now drives (ADR 0028)

Everything in `envelope` depends on being *given* this tick's
measurements, and until ADR 0028 nothing on the real control path called
`EnvelopeMonitor::measure` — the only callers in the workspace were this
crate's own tests. The thermal derating therefore saw a never-written
`NaN`, the saturation counter never advanced, contact energy never
integrated, and the interlock set was whatever a test had last written.
`robot-control` now measures every tick; see that crate's README.

Three rules were added here at the same time, each closing a way the
machinery could be satisfied without being enforced:

- **A presence report is an independent stop condition.**
  `Fault::PersonInArea` carries a `PresenceSource` and escalates on its
  own, and it forces `Interlock::AreaInterlock` open even when the monitor
  reports it closed: a scanner that sees a person while the boundary
  contact still reads closed means the zone is not clear, whatever the
  contact says. §12.3's "perception MUST NOT be the primary control" is
  honoured by keeping the interlock as the control and this as an addition
  to it.
- **`Interlock::ReducedEnvelope` cannot be attested with nothing loaded.**
  The interlock is defined as the envelope being loaded *and* enforced, so
  a mode requiring it is refused unless `with_reduced_envelope` was
  called. `hw-supported` now genuinely runs on a reduced torque and
  velocity envelope rather than the profile's full limits.
- **`command_expiration` and `allowed_modes` are read.** Both were profile
  fields nothing consulted. An operator or scripted command older than the
  firmware's expiry raises `Fault::CommandExpired` and is rejected, never
  clamped (§4.8: a clamp would be holding it). `allowed_modes` is checked
  in the hardware modes only — a simulation run has no firmware in it for
  the contract to speak about.

## Faults beyond fixed limits

Four checks join the original ten categories:
- **`TorqueSpeedExceeded`.** It shares the torque category, so the
  response is the clamp, now to the lower available torque.
- **`SustainedSaturation`.** The conservative default holds the last safe
  command.
- **`ContactEnergyExceeded` and `InterlockOpen`.** These are added to the
  categories a policy may not answer with a clamp: an exhausted energy
  budget and an open interlock are stop conditions (§12.2, §12.3).

The interlock check runs only with an envelope monitor installed, because
something must report which interlocks are closed. A test shows
`hw-supported` stopping when `ReducedEnvelope` is not reported.

## Allocation discipline

SPECS.md §5 extends to the supervisor explicitly: "Its checks run within the
control tick and are subject to the same prohibitions as Section 5: no
allocation." Every `Vec` in `Supervisor` is sized once in `Supervisor::new`
(construction, "before activation," per §5) from the robot profile's joint
and actuator counts. `check_tick` writes into caller-supplied `raw`/`out`
slices and a fixed-size `FaultLog<N>` array; nothing in its call path touches
an allocator. The `N` type parameter is the caller's declared bound on
how many distinct faults one tick could raise — chosen generously (the
doc comment suggests `3 * joint_count + actuator_count` as a floor) — and an
overflow past that bound increments a counter rather than growing, matching
§5's "Log overflow must never block actuation; emit dropped-record counts."

## What it does not do

It does not decide *why* a command was wrong beyond the ten fault
categories it checks, and it does not interpret a latent or
position-residual action semantically (`CommandKind::Unbounded` skips the
physical-limit checks for those, checking only finiteness) — a controller
using such a semantics needs its own bounding logic upstream, because
bounding a residual or a latent vector requires the reference or decoder the
supervisor deliberately has no access to.

## What is not here

- **Recorded fault traces.** The tests drive the supervisor with synthetic
  traces, tick by tick. No recorded fault data exists to replay yet.
- **The hardware emergency stop itself.** §12.3 requires it to work with
  the host off. That is wiring and firmware, tested on the robot, and
  nothing in this crate can stand in for it.
- **A hazard register for a real robot.** `hazard` holds the type, the
  validation rules and the gate, and `activation::gate` now enforces them,
  but no committed register covers the G1. §12.2 requires each residual
  risk to be accepted by a named person, and that signature is not an
  agent's to write. `HazardRegister::initial` produces the unanalysed
  starting structure and the gate refuses it until a human analyses it,
  which is the correct state rather than a gap to be filled in with a
  plausible-looking name.
- **A watchdog independent of the policy process** (checklist 12.2.5).
  Still nothing: the supervisor runs in the same process as the policy.

## Testing

`cargo test -p robot-supervisor`: 43 tests (the original 21, plus the
torque-speed and thermal clamp, sustained saturation, contact energy and
open-interlock stops, the hazard register rules, and from ADR 0028: a
person in the area stopping the robot with every interlock closed, a
presence report not suppressed by a mode without an area interlock, an
expired operator command rejected rather than clamped, an operator command
bound by the same limits as a policy command, the reduced envelope
narrowing the limits only where the mode requires it, a reduced-envelope
interlock refused with none loaded, a hardware mode the firmware does not
allow refused while a simulation mode still runs, the policy table
covering every category exactly once, and the five activation-gate cases):
the escalation rule's
construction-time refusal (including the "custom policy may still choose any
non-clamp response freely" positive case), clamping arithmetic, every
escalation path (stale observation, non-finite command, unauthorized
contact, wrong-mode actuation), the post-e-stop "the stop itself becomes the
new last-safe-command" behavior, and fault-log overflow accounting under a
deliberately undersized capacity.
