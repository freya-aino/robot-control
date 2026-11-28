# 0028. The control loop drives the safety machinery; attestation is per tick

- Date: 2026-11-28
- Tracks: spec checklist items 4.7, 4.8, 4.9, 4.12, 5.11, 12.2.6 and
  12.3.3, and acceptance rows A-15, A-18, A-19 and A-32.
- Touches: `crates/robot-control` (`control_loop`, `qualification`),
  `crates/robot-supervisor` (`supervisor`, `fault`, `policy`, `envelope`,
  `activation`), `crates/robot-types` (`mode`: `Interlock::ALL` and
  `Interlock::COUNT`).

Status: accepted.

## Context

`robot-supervisor` already held most of what SPECS.md Section 12 asks for:
an `EnvelopeMonitor` with torque-speed and thermal derating, saturation
counting and per-site contact-energy integration; a hazard register with a
validation rule that refuses a hazard whose only control is learned; a fault
policy that refuses `clamp-and-continue` for the categories Section 12.2
escalates. `robot-control` held a bounded incident recorder with a fixed
pre/post window and a drop counter.

Reading the code against the spec checklist turned up a pattern across all
of it: **the machinery existed and nothing drove it.**

1. `ControlLoop::tick` never called `EnvelopeMonitor::measure`. The only
   callers in the workspace were unit tests. On the real control path the
   thermal derating saw a never-written `NaN`, the saturation counter never
   advanced, contact energy never integrated and the interlock set was
   whatever a test had last written. Four checks of Section 12.2's hazard
   register could not fire outside a test.
2. The control-loop test fixture attested its interlocks **once, at
   construction**. Nothing renewed them, and nothing noticed, because the
   loop never re-measured. A loop built that way could run a hardware mode
   indefinitely on an interlock report taken before it started.
3. `incident.rs` was complete and unreferenced: `control_loop.rs` contained
   no mention of it, so the reserved event channel of Section 5 captured
   nothing.
4. `FirmwareContract::command_expiration` and `allowed_modes` were profile
   fields no code read. Teleoperation had no input path at all, so Section
   4.8's "command expiry stops motion" had nothing to stop.
5. `Interlock::ReducedEnvelope` is defined as "the reduced envelope is
   loaded and enforced by the supervisor", and the supervisor applied the
   profile's full joint limits in every mode. The interlock could be armed
   and attested with nothing loaded and nothing enforced.
6. `HazardRegister::ready_for` existed and had no callers.

None of these is a bug in a function. Each is a seam where a check was
written, tested in isolation, and never connected — which is the failure
mode a checklist audit catches and a unit test cannot.

## Decision

1. **The loop feeds the monitor every tick.** `ControlLoop::with_safety_taps`
   declares which feedback entries carry joint speeds and per-site contact
   power, plus the control period; `tick` fills preallocated buffers and
   calls `measure` before the command is checked. `envelope_is_fed` reports
   whether a loop has that feed, so a caller can refuse to activate rather
   than mistake quiet for safety.

2. **Interlock attestation is a per-tick statement about now.**
   `set_closed_interlocks` is renewed between ticks by the area-control and
   e-stop path. A loop that stops renewing stops the robot, and a test
   asserts exactly that. This is the one change here that makes previously
   passing behaviour fail, and it should: an attestation that never expires
   is not an attestation.

3. **Presence is an independent stop condition, not a perception input.**
   `Fault::PersonInArea` carries a `PresenceSource` and is in
   `MUST_ESCALATE`; a presence report also forces `Interlock::AreaInterlock`
   open, so the stop does not wait for the boundary contact to agree.
   Section 12.3's "perception MUST NOT be the primary control" is honoured
   by keeping the interlock as the control and this as an addition to it,
   never a replacement — and by refusing to route the report to the policy
   at all.

4. **The operator path is the policy path.** `submit_command` writes into
   the same `raw_action` the policy writes, and the tick then takes the same
   route: supervisor, clamp or escalate, transmit. There is no second set of
   limits and no route to the adapter that skips the supervisor.
   `TickInput` now carries the `ControlSource` and the command's age, so
   "which path is this" is a checked input rather than a label on a report.
   An expired command escalates *and* is dropped, because Section 4.8
   requires both ("stops motion", "is not held").

5. **The reduced envelope is a supervisor-loaded value.**
   `with_reduced_envelope` installs fractions of each joint's own declared
   limits, applied in any mode requiring `Interlock::ReducedEnvelope`. A
   mode that requires it and has none loaded cannot have the interlock
   reported closed, and `activation::gate` refuses to start at all. The
   fractions are of the profile's own limits rather than absolute numbers,
   so one envelope applies to any robot without naming its joints.

6. **One activation gate.** `robot_supervisor::activation::gate` composes
   mode evidence, profile activation, the hazard register and the loaded
   envelope. It is deliberately not reachable from `check_tick`: activation
   reads registers and files, and the control tick may do neither.

7. **Timing is measured on a real clock.** `robot_control::qualification`
   collects per-tick timings and reports compute duration, sensor-to-command
   age and decision age as separate distributions, each carrying its sample
   size, with `is_resolved_at` stating whether a quantile is resolved by the
   sample at all. The first recorded run is
   `docs/benchmarks/runtime-timing-2026-11-28.toml`.

## Consequences

- A loop that does not renew its interlock report cannot drive a hardware
  mode. Existing callers must call `set_closed_interlocks` every tick. This
  is a deliberate break.
- A supervisor with an `EnvelopeMonitor` but no feed will now see its
  interlock set cleared on the first tick and escalate. That is the
  fail-closed direction, but it means a caller who installs a monitor and no
  taps gets a stopped robot rather than a silently unchecked one. Callers
  that want neither should install no monitor.
- `FaultPolicy` is sized from `ALL_CATEGORIES` rather than a literal, so a
  new category is a compile error at the table rather than a silent
  `EmergencyStop` default.
- `robot-control` gains a path dependency on `robot-artifacts` to render the
  timing report in the project's bounded TOML, matching how `robot-sim`
  writes its fidelity report.
- What is still not done, and is not claimed: the timing run is unloaded and
  on no designated hardware, so A-15 remains open; and no hazard register
  for a real robot is committed, because Section 12.2 requires a named
  person to accept each residual risk and that signature is not an agent's
  to write. `HazardRegister::initial` produces the unanalysed starting
  structure, and the gate refuses it until a human analyses it.
