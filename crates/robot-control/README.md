# robot-control

The deterministic control runtime of SPECS.md §5, built from this
workspace's already-qualified pieces. Depends on `robot-types`,
`robot-model`, `robot-nn`, `robot-hardware`, `robot-supervisor`,
`robot-perception`, `robot-skills` (now both used) and `robot-artifacts`
(for the timing report's bounded TOML).

## What's here

| Module | Contents |
| --- | --- |
| `control_loop` | `ControlLoop<A, C, N, P = Mlp, O = NoOp>`: poll → infer → supervise → transmit, built once, ticked repeatedly; generic over a `Policy` and a `LoopOperation`, with construction-time width validation (`ConfigError`) |
| `operation` | `LoopOperation<P>` hooks (`check_widths`, `before_tick`, `select_action`, `after_tick`), `NoOp`, `SamplingToggle` (deterministic or sampled action), `ExperienceRecorder` (fixed-capacity ordered transition buffer), and tuple composition |
| `timing` | `TickTiming` (the four distinct quantities of §5), `TimingHistory<N>` (fixed-capacity ring), and `TimingReport`: p50/p95/p99/p99.9/max of compute duration, sensor-to-command age, decision age and deadline margin, each separately, with misses |
| `tactical` | The tactical tier: `TacticalOperation` runs `robot_skills::selection::Selector` at its own period and publishes timestamped, expiring `Proposal`s. `SkillBank` holds resident experts and runs the proposed skill's expert, or the declared default with no valid proposal. `TacticalConfig::validate` enforces §5.1's tier rules |
| `incident` | `IncidentRecorder<PRE, POST>`: §5's reserved safety-event channel, fixed pre/post windows, triggers during a capture dropped and counted, never blocking. Driven by the loop: see below |
| `qualification` | `TimingCollector` and `TimingReport`: a timing qualification run on a real clock, with compute duration, sensor-to-command age and decision age as separate distributions, each carrying its sample size, and `Distribution::is_resolved_at` stating whether a quantile is resolved by the sample at all |

## Allocation discipline

Every `Vec` `ControlLoop` owns (`feedback`, `normalized`, `raw_action`,
`command`) is sized once in `ControlLoop::new`, from the policy network's
own input/output widths. `ControlLoop::tick` writes into these buffers —
taking the `Policy::act` path (or the installed
`LoopOperation::select_action` path) and then calling
`robot_supervisor::supervisor::Supervisor::check_tick`; the loop itself
allocates nothing on the tick path. Custom policies and operations must
also honor the allocation-free contract. `ControlLoop::new`
takes one `ControlLoopConfig` struct rather than eight positional
parameters; that refactor was clippy's `too_many_arguments` lint, not
hand-wringing about style, but the result is also just a better call site.

## What the generic dispatch buys, measured (Appendix D.1-c)

`ControlLoop` is generic over its policy and its operation and nothing on
the tick path is a trait object. SPECS.md Appendix D.1 permits that as the
default for a control path but adds: "Benchmark both effects rather than
assuming the resulting binary is smaller or faster." Nobody had. The
measurement now exists —
[`docs/benchmarks/dispatch-static-vs-dyn-2026-11-29.toml`](../../docs/benchmarks/dispatch-static-vs-dyn-2026-11-29.toml),
produced by `tests/dispatch_benchmark.rs`, which ticks this loop and runs
`Mlp::forward` both ways and asserts the two variants compute the same
action to the last bit — and the result is small enough to be worth stating
plainly:

- **Per forward pass: no resolvable difference.** Over four repetitions the
  trait object's cost changes sign, within ±0.2% of a 13.3 us call.
- **Per tick: about one nanosecond, and the sign belongs to the build.**
  In the recorded build the trait object was *faster* in all four runs
  (0.50 to 1.59 ns per 185 ns tick); in the build immediately before it,
  which differed only in how the benchmark rounds `elapsed_s` for printing
  after the measurement is over, it was slower in all four (0.85 to
  1.95 ns). A formatting helper cannot change dispatch cost, so what moved
  was code layout. Either way the magnitude is about 1% of this fixture's
  tick and 2e-5 percent of §5's 8 ms objective.
- **Per binary: nothing.** The two `tick` bodies that differ only in the
  policy type are byte-identical at 4283 bytes, so the trait object changed
  the tick's machine code by 0 bytes and added a 56-byte vtable.
  `Mlp::forward` is not generic and appears once either way.
- **Where monomorphization does cost something**, for the record: this
  crate's own test binary carries 11 distinct `ControlLoop::tick` bodies,
  45,973 bytes, 4.9% of its `.text`. The 11 are adapter x clock x policy x
  operation, so only erasing the adapter and the clock would shrink that —
  which §5 does not permit for reasons unrelated to size.

So **no size or speed benefit is claimed here**, and none should be
claimed elsewhere on this evidence. The reason this loop is statically
dispatched is the one §5 gives: the control path must not allocate after
activation and must be deterministic, and a `Box<dyn Policy>` resolved at
run time is inadmissible whatever a stopwatch says about it. The host is
also not the designated benchmark host (open question C-08), which is why
checklist item D.1-c is `[~]` and not `[x]`.

## The loop drives the safety machinery (ADR 0028)

`robot-supervisor` holds the envelope checks of §12.2 — torque-speed and
thermal derating, saturation counting, per-site contact-energy integration,
and the requirement that every interlock a mode needs is *reported* closed.
Until ADR 0028 the loop never called `EnvelopeMonitor::measure`, so on the
real control path those four checks saw a never-written `NaN` temperature, a
zero speed, no contact power and whatever interlock set a unit test had last
written. They could not fire outside a test.

Three things changed, and they are the reason a caller's code must change:

- **`with_safety_taps`** declares which feedback entries carry joint speeds
  and per-site contact power, and the control period used to integrate
  energy. `tick` fills preallocated buffers and measures before the command
  is checked. `envelope_is_fed` reports whether a loop has that feed, so a
  caller can refuse to activate instead of mistaking quiet for safety.
- **`set_closed_interlocks` is renewed every tick.** An interlock
  attestation is a statement about now, not a fact established at startup.
  A loop that stops renewing stops the robot; the test
  `a_hardware_mode_stops_when_the_interlock_report_is_not_renewed` asserts
  it. This is a deliberate break with the previous fixture behaviour, which
  attested once at construction and then stood forever.
- **`report_presence`** reports a person inside the exclusion zone (§12.3).
  It reaches the supervisor as `Fault::PersonInArea`, escalates on its own,
  and forces the area interlock open; it is never routed to the policy and
  the policy cannot clear it. The zone's interlock remains the control —
  this is an independent addition to it, not a perception-based replacement.

The **incident channel** is now wired: every tick is recorded, and a tick
the supervisor escalates beyond a clamp triggers a capture whose pre-event
window is the `INCIDENT_PRE` ticks before it and whose post-event window is
the `INCIDENT_POST` ticks from it. `take_incident` drains the capture off
the control path; a trigger arriving while one is in progress or unread is
counted in `dropped_incidents`, never queued.

## The watchdog outside this process (§5, §12.2)

§5 requires "a watchdog independent of the policy process" and §12.2
requires it to be "outside the policy process". The watchdog itself is
`robot-supervisor`'s `robot-watchdog` binary; the loop's part is two
things.

- **`with_liveness` and one kick per completed tick.**
  `LivenessState::kick` is three relaxed atomic stores, called from
  `note_tick` — the one place every path that completed a tick and
  transmitted something passes through, escalations included. A tick that
  did *not* finish never reaches it, which is the condition the watchdog
  is looking for. The tick counter it carries is the loop's own, so a
  frozen loop is visible from outside even while the publisher thread in
  this process keeps writing frames. No file is touched on the tick path:
  the write and the acknowledgement read belong to
  `robot_supervisor::watchdog::LivenessPublisher`, which the caller
  spawns on its own thread (§5: construct and export off-thread).
- **The interlock is attested from the acknowledgement, not from the
  caller's word.** `set_closed_interlocks` drops an
  `Interlock::IndependentWatchdog` attestation unless
  `watchdog_is_attested` holds — a watchdog acknowledgement fresher than
  the installed limit. Same rule as `Interlock::ReducedEnvelope` in the
  supervisor: an attestation with nothing behind it opens the interlock
  and stops a mode that requires it. A watchdog that has itself died
  therefore stops the robot too.

The liveness state must read the loop's own clock, and `with_liveness`
refuses by name (`ConfigError::LivenessClock`) if it does not: the ages
involved are plain subtractions, and two `HostClock` values that were
constructed separately share an identity without sharing an epoch.

What this does *not* give: the firmware-side command expiry of
`FirmwareContract::watchdog_timeout`, which is the layer that holds when
the host is gone, and any transmit-disable line. Neither exists, and
nothing here has run against hardware.

## The operator and scripted path (§4.7, §4.8)

`submit_command` takes an operator or scripted command, with the instant it
was *issued* so transport delay counts against its expiry. It writes into
the same `raw_action` the policy writes and the tick takes the same route:
supervisor, clamp or escalate, transmit. There is no second set of limits
and no route to the adapter that skips the supervisor — §12.1 requires the
supervisor to be reachable on the teleoperation and scripted paths, and the
cheapest way to guarantee that is to have only one path.

A command's age is checked against the profile's
`FirmwareContract::command_expiration`, the same number the firmware uses
to discard it, so host and firmware agree on when a command is dead. An
expired command escalates *and* is dropped: §4.8 requires both, since
"stops motion" and "is not held" are two claims. Width and non-finite
values are refused at submission (`CommandRefused`), where they are
properties of the message; everything else is the supervisor's to judge.

The hook operation does not run on an operator tick. It is a training
sampler, and recording an operator's action as the policy's would poison
the data it collects.

## The two tiers

The **policy tier** handles inference, the supervisor check and
transmission, with real sensor-to-command age and deadline-margin
accounting, exercised end to end against
`robot_hardware::loopback::LoopbackDevice`.

`with_sensors` wires **temperature and contact feedback** into the
supervisor. Temperature taps index actuator temperatures in the feedback
vector. Contact taps index each site's normal force, classified with
hysteresis by `robot_perception::contact::ContactClassifier`. Before this,
those two supervisor checks were passed empty lists. A test shows an
over-temperature reading reaching the supervisor's fault log.

The **tactical tier** is `TacticalOperation`, a `LoopOperation` over a
`SkillBank`. The loop gains two default hooks, `observe_time` and
`decision_age`, so the operation schedules its router on the loop's own
clock and the tick's `TickTiming::decision_age` reports the age of the
proposal applied, attributed to the tier that produced it (§5.1 item 4).
§5.1's rules are checked at construction:
- **Rates:** the tactical period may not be shorter than the policy period.
- **Proposal lifetime:** it may not be shorter than one tactical period.
- **Degradation:** a late, absent or expired proposal runs the declared
  default expert. That is item 3's hold-or-default behaviour, and item 7's
  "removing the highest tier leaves a safe controller".

A `robot_skills::selection::Decision::Protective` takes effect on the tick
it is made: it **revokes** the standing proposal, so the bank drops to its
declared default expert immediately instead of letting the displaced
skill's expert run until the old proposal's TTL expires. That TTL is a
freshness bound, not a protective-response deadline, and depending on it
meant a protective decision had no effect at the moment it was made.
`TacticalOperation::protective_requested` reports the request (it replaced
a public `bool` field that nothing read). Running the robot-specific
protective response -- controlled stop, support seeking -- is still the
safety profile's and the supervisor's, not this tier's: SPECS.md §12.1
keeps the supervisor the last stage before the actuator interface, and
this crate neither commands nor suppresses that response.

The revocation only *stays* revoked because of an invariant that lives in
another crate: `Selector::decide` clears `state.current` on a protective
decision (§10.4), so this tier's `Decision::Keep => selector.state.current`
read has nothing to re-publish. Restore `current` there and the displaced
skill's expert drives again one tick later, having re-run no feasibility,
transition-contract, dwell, hysteresis, out-of-distribution or margin
check. Because that is a cross-crate dependency, the assertion lives on
*this* crate's observable behaviour:
`a_keep_after_a_protective_decision_publishes_no_proposal` drives a
protective tick, then a kept tick on which the displaced skill is the
nearest feasible candidate, and requires the default expert's action and
`applied() == None`. `TacticalStats::displacements` and
`TacticalStats::rearms` mirror `RoutingStats`' counters next to this tier's
own `protective`, so "a skill was taken out of control" and "a displaced
skill re-qualified through the gates" are visible here without being
recomputed or conflated with `defaulted` or `expired`.

In `hw-shadow` the loop disables the adapter's transmit at construction,
verifies by readback every tick that it is still disabled, and sends
nothing. A tick that finds transmit enabled fails with
`TickError::TransmitEnabledInShadow` and never re-enables or disables the
flag itself (SPECS.md §4).

## What is not here

- **The opponent-forecast half of the tactical tier.** It belongs to the
  strategy work of §9.4.
- **A qualification run under representative load, on designated
  hardware** (row A-15). The harness and the first recorded run now exist
  — `docs/benchmarks/runtime-timing-2026-11-28.toml`, p99.9 compute
  duration 55.6 us against the 8 ms objective over 2000 ticks — but the
  device is a loopback in the same process and nothing competes for the
  core, so it is an unloaded floor and does not discharge the row. The
  recorded report says so itself, and keeps a second, contended run whose
  tail is 37x worse so the dependence on conditions stays visible.
- **An operator command for the qualification run.** The report is produced
  by a test, not by a `robot runtime qualify` CLI surface writing a run
  manifest. That wiring belongs to `robot-cli`.

## A transmit-gating bug caught before it shipped

An early version of `tick` decided whether to call `send_command` with a
condition built from `Response != EmergencyStop || mode.authority()...` —
backwards from what the accompanying comment described, and not actually
equivalent to "transmit unless no device is attached." It's now a direct
check on `mode.authority() != ActuationAuthority::None`, matching SPECS.md
§12.2's point that a zero-torque command is itself the safe state and
should still be sent, rather than withheld, so the actuator never holds a
stale prior command.

## Testing

`cargo test -p robot-control`: 72 tests — 70 in the library and 2 in
`tests/dispatch_benchmark.rs`, the Appendix D.1-c measurement above (the
run itself, and the test that re-reads the committed record and recomputes
every derived figure and stated conclusion from its own raw counts, so a
hand-edited number fails the gate). Of the library's 70, 36 are the
original ones: hw-shadow transmit readback (disabled at construction, nothing sent, a re-enabled flag is a tick fault), loopback feedback and deterministic
timing, policy/operation plug-in and composition behavior, buffer reuse,
construction-time width validation, safe supervisor escalation for
non-finite observations and policy errors, and adapter-error precedence.
The new ones cover:
- the router running at its own rate and selecting the expert;
- an expired proposal falling back to the default expert;
- a protective decision revoking a still-valid proposal on the tick it is
  made, so that tick drives the default expert;
- a *kept* decision on the tick after that one publishing no proposal and
  still driving the default expert, even with the displaced skill the
  nearest feasible candidate — the test that pins the cross-crate
  invariant described below;
- tier rules checked at construction;
- the bank refusing mismatched experts;
- the tactical tier running inside the loop with a decision age;
- a temperature tap reaching the supervisor;
- contact hysteresis and a refused tap;
- the four-quantity report;
- incident windows and dropped triggers.

And, from the watchdog work (§5, §12.2):
- a completed tick kicking the liveness state the out-of-process watchdog
  reads, with the mode asserted and the stamp advancing on the loop's own
  clock;
- a tick that ended in an escalation still kicking: a loop refusing
  commands is alive, and that is not the watchdog's business;
- `Interlock::IndependentWatchdog` attested only while an acknowledgement
  is fresher than the limit — not without a feed, not with a feed nobody
  has acknowledged, and not once the acknowledgement has aged out;
- a liveness feed on the wrong clock, or with a non-positive
  acknowledgement limit, refused by name at installation.

And, from ADR 0028 and the timing work:
- a hardware mode stopping when the interlock report is not renewed;
- an escalating tick capturing the window around it, with the triggering
  tick first in the post-event window and the pre-event window ending on
  the tick before it;
- triggers during a capture counted rather than queued;
- a person in the area stopping an otherwise healthy loop;
- the envelope feed integrating contact energy until the budget trips;
- an operator command displacing the policy and still being clamped by the
  same limits, and the policy driving again once the operator stands down;
- an expired operator command stopping motion and not being held;
- a misshapen or non-finite operator command refused at submission;
- the timing collector: the three quantities kept separate, missed
  deadlines and the worst margin, a zero margin counting as missed, an
  error tick failing the run, samples past the reservation dropped and
  counted rather than allocated, a small sample not resolving p99.9, and
  the rendered report round-tripping through `robot-artifacts`;
- the host-clock run itself, which asserts a non-zero duration — the
  assertion that would have failed for every timing number in this
  workspace before it existed.
