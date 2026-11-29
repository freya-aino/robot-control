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
| `watchdog` | The liveness protocol and the watchdog that runs *outside* the policy process (SPECS.md §5, §12.2): `LivenessState` (the control tick's three atomic stores), `LivenessPublisher`/`PublisherThread` (the file write and acknowledgement read, off the control path), `LivenessFrame` (a fixed 48-byte checksummed frame), `WatchdogLimits`, `WatchdogMonitor`/`ArmedWatchdog` (the deadline state machine on the watchdog's own clock), `SafeStateSink`/`LatchFile` (where a demand goes). The process itself is the `robot-watchdog` binary |
| `bin/robot_watchdog.rs` | The `robot-watchdog` binary: the watchdog *process*. Runs the policy as its child, polls on its own clock, asserts the safe state and ends the child on timeout |
| `bin/liveness_peer.rs` | The `liveness-peer` binary: a synthetic policy process that hangs, slows, dies, stops reporting or shuts down on command. Drives the process tests, and lets an operator verify a watchdog deployment before a robot is involved. It computes and commands nothing |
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

## The watchdog outside the policy process (§5, §12.2)

§5 requires "a watchdog independent of the policy process" and §12.2's
"Uncommanded motion" row requires a "watchdog outside the policy
process". *Outside the process* is the whole content of the requirement,
so this crate does not ship a thread and call it a watchdog. Three
layers are possible and the honest statement of which exist is:

| Layer | Independent of the policy? | Here? |
| --- | --- | --- |
| A timer thread in the policy process | No — same address space, same allocator, same fault domain | Deliberately not |
| A separate host process | Yes, of the policy process; not of the host or its kernel | Yes: the `robot-watchdog` binary |
| Firmware command expiry and an e-stop wired past the host | Yes, including of the host | No, and not testable off a robot |

The protocol is deliberately thin. The control tick calls
`LivenessState::kick`: three relaxed atomic stores and a flag, no
syscall, no allocation, no lock, which is what §5's prohibitions leave
room for on the control path. A `LivenessPublisher` thread — off that
path, in the sense of §5's "construct/export telemetry off-thread" —
encodes the state into a fixed 48-byte checksummed frame and writes it
where the watchdog process reads it, and reads the watchdog's
acknowledgement frame back.

The frame carries the control loop's own tick counter, and that is the
point: a policy process can be healthy enough to keep writing frames
while its control loop has frozen, so the watchdog distinguishes
*frames stopped* (`Expiry::Silent`, `NeverStarted`), *frames arriving
with a frozen tick* (`Expiry::TickStalled`), *ticking far slower than
declared* (`Expiry::TooSlow`), *a monotonic quantity going backwards*
(`Expiry::PeerWentBackwards`), *frames that stay unreadable*
(`Expiry::Unreadable`), *a mode other than the one it was armed for*
(`Expiry::ModeChanged`, §12.2's "mode asserted every tick"), and *the
process being gone* (`Expiry::PeerGone`). Every deadline is measured on
the watchdog's own monotonic clock; the peer's own stamps are validated
for monotonicity and never used as the watchdog's time base, because two
`HostClock`s in two processes share an identity without sharing an
epoch.

On expiry the watchdog writes a `SafeStateDemand` through a
`SafeStateSink` and kills the policy process — it is that process's
*parent*, which is how it can, with no platform-specific signalling and
no `unsafe`. The demand is latched: a peer that recovers cannot
un-demand it. What the demand actually reaches today is a file, and
`LatchFile::describe` says so.

The control loop's side of the interlock is in `robot-control`:
`ControlLoop::watchdog_is_attested` is true only while the watchdog's
acknowledgement is fresher than the installed limit, and
`set_closed_interlocks` drops an `Interlock::IndependentWatchdog`
attestation that is not backed by one. A loop writing frames nobody
reads is not watched; a watchdog that has itself died opens the
interlock and stops the modes that require it.

**What this has been shown to do.** The state machine's deadlines are
pinned against a stepped clock in unit tests, and
`tests/watchdog_outside_the_policy_process.rs` runs the real
`robot-watchdog` binary against the real `liveness-peer` binary for a
peer that hangs, slows to a crawl, stops reporting, dies outright and
stops on purpose, asserting the exit code, the diagnostic and the latch
record each time. None of it has run against hardware, and the latch
file is not a transmit-disable line.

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
- **The firmware half of the independent watchdog** (checklist 12.2.5,
  5.9). The host-side out-of-process watchdog now exists — see below —
  and it is one of *two* layers the requirement names. The other is
  `FirmwareContract::watchdog_timeout`: a command expiry inside the
  firmware, which is the only layer still correct when this host
  disappears entirely (§12.2's "the robot must be safe when the host
  disappears"). It is not implemented, it is not this workspace's to
  implement without a robot (open question C-02), and it is tested on
  hardware or not at all.
- **A transmit-disable line the watchdog can hold open.** The watchdog's
  assertion reaches a latch file and the death of the policy process.
  Moving a relay, opening the e-stop circuit and verifying the readback
  is `robot-hardware` plus wiring; `SafeStateSink` is the seam it plugs
  into and `LatchFile::describe` says in words what it does and does not
  do.
- **Anything that starts the watchdog in a real deployment.** No
  launcher, service unit or `robot-cli` subcommand runs `robot-watchdog`;
  an operator invokes it by hand. The consequence is deliberate rather
  than silent: a loop with no watchdog cannot attest
  `Interlock::IndependentWatchdog`, so the modes that require it
  (`hw-freestanding-noncontact`, `hw-contact`) stop on an open interlock.
- **Any hardware evidence at all.** Nothing in this crate, including the
  watchdog, has ever run against a robot.

## Testing

`cargo test -p robot-supervisor`: 64 unit tests and 7 process tests. The
21 watchdog unit tests cover the frame's round trip and each of its six
refusals, the limit validation, a live peer, a hung peer, a silent peer,
a peer that never starts, a peer gone, an announced shutdown, a too-slow
loop, backwards tick and clock counters, a persistently unreadable
frame, a mode other than the armed one, the once-only latching
assertion, the latch record's contents, a kick reaching a monitor
through a real file with the acknowledgement coming back, and a reading
offered from the wrong clock. The 7 process tests in
`tests/watchdog_outside_the_policy_process.rs` are described above. The
other 43 (the original 21, plus the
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
