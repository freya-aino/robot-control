# robot-hardware

Device traits, loopback and replay devices, and the protocol-adapter
boundary named in SPECS.md §6's workspace table and exercised by §4's
`hw-shadow` mode. Depends only on `robot-types`.

## What's here

| Module | Contents |
| --- | --- |
| `device` | `HardwareAdapter`: the trait every device (simulated or real) implements; `AdapterError`; `FeedbackHeader` |
| `loopback` | `LoopbackDevice`: commands become feedback after a configurable, per-command, independently-counted poll delay |
| `replay` | `ReplayDevice`: deterministic playback of a pre-loaded frame sequence; never actuates; exhaustion is a distinct terminal error, never a repeat |
| `wire` | `robot-wire/1`, this project's documented device protocol: 24-byte header (magic, version, kind, sequence, sender timestamp, command validity, flags, width), `f64` values, CRC-32 trailer. Allocation-free encode/decode into caller buffers |
| `bridge` | `BridgeConfig`: the `robot-bridge/1` configuration of ADR 0025 — a robot described to this layer as an artifact, never code. Validates the whole artifact against the robot's own profile (the declared `robot` equal to the profile's name — compared, not inferred from the mapping — every actuated joint exactly once, indices dense, command validity cross-checked against the firmware contract), builds the `WireAdapter`, and permutes between profile and wire order so no consumer learns a robot-specific ordering. The committed `assets/bridges/unitree_g1.toml` is the first configuration |
| `access` | Who may speak on the command link (SPECS.md §13, ADR 0037): `RestrictedUdp` admits one named peer on one named interface and counts every datagram it refuses; `PeerPolicy` refuses an unspecified, multicast, broadcast, port-zero, family-mismatched or **globally routable** peer by name; `LinkAccess` is the access decision a `WireAdapter` is built under. `CommandAuthentication::MessageAuthentication` exists and cannot be satisfied — `robot-wire/1` carries no authenticator and this project admits no primitive to build one, so it is refused by name rather than approximated |
| `link` | `WireAdapter`: the host side as a `HardwareAdapter` over any `Transport` (`access::RestrictedUdp`, or the in-process `MemoryLink`). Preallocated buffers, newest-frame feedback, counted corrupt/stale/lost frames, device sampling times mapped onto the host clock with a stated uncertainty, transmit disabled at start. `FirmwarePeer`: the reference device side, where commands are valid for their stated period and the watchdog holds position and flags itself when none is |

PLAN.md Phase 5: "Implement a hardware adapter first against a loopback
device, then a replay device, then an actual documented protocol." This
crate delivers all three. The protocol is `robot-wire/1`, documented in
`wire`'s module docs and specified by its tests. It is this project's own
protocol, not a vendor transcription. C-02's design half is now settled
(ADR 0025): a robot plugs in as a `robot-bridge/1` configuration, and
the committed G1 bridge maps the 29 joints onto the motor order read
from the vendor SDK's own example source at a pinned revision
(`paper_verified`, see the evidence ledger — the mapping proved to be
the identity against the vendored profile, now an explicit validated
fact instead of an assumption). The G1's native transport is DDS, an
excluded runtime, so the firmware-side shim speaking `robot-wire/1` on
one side and DDS on the other is the named remaining hardware-bound
work; until a robot exists the bridge drives the loopback and replay
devices, which is what its tests do. This crate links no vendor SDK.

Every field of a bridge file is refused by name, never interpreted
loosely: the declared `robot` must equal the profile's name
(`RobotMismatch` — joint names cannot catch a wrong file, because
profiles of one robot family share them), the two duration fields must be
positive and at most `MAX_DURATION_US` (one hour: they are multiplied by
1000 to reach nanoseconds, and an unbounded value panics in that
multiplication under the `overflow-checks` both profiles set), and a
profile that declares a positive `command_expiration` is the authority,
compared in **nanoseconds** so that a contract which is not a whole
number of microseconds cannot be matched by truncation.

## Who may command this robot

SPECS.md §13: "Restrict command-network access and authenticate remote
control where the transport allows it." This link carries commands, so the
clause is about this crate — and it went live on 2026-11-13, when the UDP
transport landed, sixteen days before anyone noticed (checklist item 13.10,
ADR 0037). The two halves of the clause are not equally met, and the code
says which is which rather than averaging them into "secured".

**Restricted — met.** There is no `impl Transport for UdpSocket`: an
unrestricted socket cannot carry a command, because the trait is not
implemented for it. `access::RestrictedUdp::bind(local)` yields a
`PendingUdp` which is not a `Transport` either, and the only way out of
that state is `admit(device)`, which validates the pair. A device address
that is unspecified, on port zero, multicast, broadcast, of another family
than the local one, or globally routable is refused by name
(`AccessError::RoutablePeer` and friends); a wildcard local interface is
refused too, because the interface is named, never inferred. Every datagram
from another source is dropped before any decode and counted, surfacing as
`LinkStats::unauthorized` next to `corrupt`, `stale` and `lost` — the check
is in this process rather than left to `connect`'s kernel filter precisely
so that the refusal is countable, since §12.2 detects its transport hazards
from counters.

**Authenticated — not met, and refused rather than faked.** A source
address is not a credential. Authenticating a command frame needs a
cryptographic MAC; std has none, ADR 0003 gives the default build an empty
third-party closure, and `robot-wire/1` has no field to carry one.
`CommandAuthentication::MessageAuthentication` therefore returns
`AccessError::MessageAuthenticationUnavailable`. HMAC over this project's
own authored SHA-256 would be a published construction rather than an
invented cipher, and is still refused: the primitive is the easy part, and
key distribution to firmware, rotation, revocation, a replay window and the
per-tick cost at 50 Hz are all undesigned. ADR 0037 records that, and
recommends the open question (proposed C-35) that would settle it.

What stands in authentication's place is a **declaration, not a check**: a
datagram link must carry a `ContainmentAttestation` naming who attested
that both ends sit inside one physically controlled segment, when, and for
which §4 modes. A blank attester, a blank date, no mode, or a mode the
attestation does not name is a refusal. Which modes such a link may drive
is deliberately not defaulted here — the operator names them and the code
refuses the rest, because that is a §12.2 residual risk and it is accepted
by a person, not by a crate.

## Clocks across the link

Feedback carries the device's sampling instant on the device clock. The
loop measures ages on the host clock, so `WireAdapter` maps each stamp.
The offset is the smallest `arrival - sampling` seen: every transport
delay is non-negative, so the least-delayed frame bounds it most tightly.
The mapped stamp carries the configured transport-delay bound as its
uncertainty. A device that does not flag its timestamps as sampling
instants gets arrival stamps, labelled as such (§5).

## The device watchdog

`FirmwarePeer` implements the device side of the command contract. A
command is valid for its stated period from receipt. With no valid
command, the watchdog trips: the device holds position and sets
`FLAG_WATCHDOG` in every feedback frame until a valid command arrives. The
adapter exposes those flags as `device_flags()`. This is SPECS.md §5's
"watchdog independent of the policy process", on the device side of the
link.

## The loopback delay model

Each `send_command` call enqueues an entry with its own countdown
(`delay_ticks + 1`). Every `poll_feedback` call ticks *every* pending
entry's countdown in parallel — not just the one at the front — so that two
commands sent back to back surface independently rather than the second
waiting for the first to fully clear the queue. This was not the first
implementation: an earlier version decremented only the front entry and
failed a two-in-flight test outright (`two_sends_surface_in_order_each_after_its_own_delay`),
which is why that test stays in the suite as the regression it caught.

`LoopbackDevice` is explicitly *not* a zero-allocation implementation
(`send_command` copies into an owned `Vec` each call): it exists to exercise
the runtime's own plumbing during development, and its own doc comment says
so. The allocation-free guarantee SPECS.md §5 requires belongs to the
eventual protocol adapter built against real hardware, not to this test
double.

## What `hw-shadow` actually depends on here

SPECS.md §4's `hw-shadow` entry precondition is "Transmit path disabled and
the disable verified by loopback readback." Concretely: call
`set_transmit_enabled(false)`, then `send_command` — which must return
`AdapterError::TransmitDisabled` without touching any stored state — then
`poll_feedback`, which must return `Ok(None)` because nothing was ever
written. `disabling_transmit_blocks_the_command_and_readback_confirms_it`
exercises exactly that sequence.

## Testing

`cargo test -p robot-hardware`: 36 tests. Ten of them are the access work of
ADR 0037: the refused address classes (routable, multicast, broadcast,
unspecified, port zero, family mismatch, wildcard interface, and the IPv6
unique-local/link-local boundary), the message-authentication refusal, the
attestation rules, the policy-versus-transport disagreements, and two that
close the loop on a live socket —
`an_unadmitted_sender_is_counted_and_its_bytes_are_never_returned` and
`a_command_from_an_unadmitted_host_never_reaches_the_firmware_and_is_counted`,
which sends a **well-formed, correct-CRC** `robot-wire/1` command frame from
a third socket and asserts that the device does not move, the watchdog stays
tripped, and the refusal is counted. 12 are the original ones, covering zero- and multi-tick
delay, two commands in flight at once, transmit-disable readback, width
validation, link-age tracking, deterministic replay with rewind, and replay
exhaustion as a distinct terminal state.
