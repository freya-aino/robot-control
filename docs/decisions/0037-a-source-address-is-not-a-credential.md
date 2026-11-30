# 0037. A source address is not a credential: the command link is restricted, and its authentication is refused by name

- Date: 2026-11-29
- Tracks: spec checklist item 13.10 ("Restrict command-network access and
  authenticate remote control"), which this record corrects from a stale
  `[ ]` to `[~]`, and the "Uncommanded motion" and "Loss of transport" rows
  of SPECS.md Section 12.2. Recommends one new Appendix C open question
  (proposed C-38, stated in section 5 below) and **does not open it**:
  Appendix C is edited by the project owner, and the question is a
  dependency-policy decision, not an implementation choice.
- Touches: `crates/robot-hardware/src/access.rs` (new: `AccessError`,
  `PeerPolicy`, `CommandAuthentication`, `ContainmentAttestation`,
  `LinkAccess`, `PendingUdp`, `RestrictedUdp`),
  `crates/robot-hardware/src/link.rs` (`Transport::{peer, refused_peers}`,
  the removed `impl Transport for UdpSocket`, `WireAdapter::new` now
  fallible and taking a `LinkAccess`, `LinkStats::unauthorized`,
  `FirmwarePeer::refused_peers`), `crates/robot-hardware/src/bridge.rs`
  (`BridgeConfig::adapter`), `crates/robot-hardware/src/lib.rs`,
  `crates/motion-io/src/capture.rs` (`UdpAdapter::bind_from`,
  `refused_sources`, `admitted_source`), both crates' READMEs, checklist
  item 13.10 and its Summary line, and one evidence-ledger row.
  SPECS.md Sections 4, 12 and 13 are the sections this record reads;
  **SPECS.md is not modified by it.** No acceptance row is added or closed,
  no `TODO` marker is introduced or removed, and no evidence state is
  promoted beyond `code_inspected`.

Status: accepted.

> Annotation, 2026-11-30: the Appendix C id this record recommends in its
> Tracks line and in section 5, **C-38**, was assigned to a different
> subject by `SPECS.md` `0.10.8-draft`. This record's question is now
> registered, unchanged in substance, as **C-41** by `0.10.9-draft`; see
> the full annotation at the end of section 5.

## Context

### The defect: an absence claim that stopped being true and was re-audited twice without being rechecked

Checklist item 13.10 read `[ ]` with this evidence:

> `grep -rnE "std::net|TcpStream|UdpSocket|TcpListener" crates` returns
> nothing; no remote-control transport or authentication exists in
> `robot-hardware` or `robot-control`. Note: nothing to restrict yet; the
> requirement becomes live with the first network adapter.

That was written on 2026-10-30 and was true then. It stopped being true on
**2026-11-13**, when two commits landed network code on the same day:
`eb29599` (`robot-wire/1` codec and reference firmware peer —
`crates/robot-hardware/src/link.rs`, a UDP transport for **actuator
commands**) and `91c4083` (`crates/motion-io/src/capture.rs`, a UDP capture
adapter). The same grep now returns eleven lines. The item survived the
2026-11-28 and 2026-11-29 re-audit passes unchanged, because neither pass
re-ran the grep its verdict rested on.

SPECS.md's normative-language table says a MUST violation "must be recorded
as a defect, not a known limitation". That is why this is a record and not a
checklist edit: for sixteen days the project's own audit asserted that no
command-carrying network path existed while one was being driven by the
bridge of ADR 0025.

### The pattern, which is the more useful finding

13.10 is not the only one. The same sweep found item 12.5.3 asserting that
no opponent store exists while `crates/robot-persona/src/memory.rs` had been
one all along, and item 7.7 marked `[ ]` on "grep finds nothing" while
`crates/robot-model/src/discovery.rs` had existed since 2026-11-15. Three
false absence claims in one day are a property of the method, not three
coincidences, and the method is identifiable: **an absence asserted from a
grep is evidence with an expiry date, and nothing in the checklist format
records that date or forces the grep to be re-run.** A positive claim
("`X` exists at `path`") rots loudly — the path stops resolving. A negative
claim ("nothing matches") rots silently, and it rots in the direction that
closes an item instead of opening one.

Two further items in checklist 13 still carry the same false claim inside
otherwise-correct verdicts (13.9: "no download path exists at all (no
`std::net` use in `crates/`)"; 13.11: "no network code in `crates/` (see
13.10)"). They are not corrected here because this change owns item 13.10
only; they are named so the next pass cannot miss them.

### What Section 13 actually requires, read carefully

The clause is one sentence: "Restrict command-network access and
authenticate remote control **where the transport allows it**." Three
observations decide the scope of this change.

1. It is **uncapitalized prose**. Under SPECS.md's normative-language rule,
   uncapitalized prose is "descriptive context, rationale or a correction",
   and only capitalized keywords are binding. Read strictly, 13.10 carries
   no MUST of its own. It is treated as binding here anyway, for a reason
   that does not depend on the keyword: the *capitalized* requirements of
   Section 12.1 ("the supervisor MUST be the last stage before the actuator
   interface, MUST be reachable on every path including teleoperation and
   scripted control") and Section 12.2's hazard rows for uncommanded motion
   and loss of transport are not satisfiable on a link that accepts a
   command datagram from an arbitrary sender. The restriction is the
   enforcement of those clauses on the network path, and this record states
   that reading rather than inventing a MUST.
2. It says **command**-network. The `robot-wire/1` link carries commands;
   `motion-io`'s capture adapter does not, carries no remote control, and is
   an offline crate that the exclusion gate keeps off the control path.
   Capture is therefore recorded as out of 13.10's scope rather than
   silently folded into it — and given an opt-in source restriction anyway,
   labelled as the weaker claim it is.
3. "Where the transport allows it" is the governing qualifier, and on bare
   UDP the honest answer is that it does not. That is the subject of the
   decision below.

## Decision

### 1. Restriction is implemented, in the type system and in a counter

`crates/robot-hardware/src/access.rs` is the new module. The transport for
UDP is `RestrictedUdp`, and there is no longer an `impl Transport for
UdpSocket`: an unrestricted socket cannot be a command link, because the
trait it would need is no longer implemented for it. `RestrictedUdp` is
reached only through `RestrictedUdp::bind(local) -> PendingUdp` followed by
`PendingUdp::admit(device)`. `PendingUdp` is deliberately not a `Transport`,
so the state "bound but admitting anything" cannot be used to carry a frame,
and two ends on ephemeral ports can still learn each other's address.

`PeerPolicy::datagram` refuses, by name and at construction: an unspecified
local interface (`UnspecifiedLocalInterface` — the interface is named, never
inferred), and a device address that is unspecified, on port zero,
multicast, broadcast, of another address family than the local one, or
**globally routable** (`RoutablePeer`). A command link lives on loopback, an
IPv4 private or link-local range, or an IPv6 unique-local or link-local
range; an address outside those is a configuration error, not a deployment
choice.

The source check at receive time is in this process rather than left to
`connect`'s kernel-side filter, and that is a deliberate trade. `connect`
would drop a foreign datagram slightly cheaper and entirely invisibly; a
datagram nobody counted is a datagram nobody can detect, and Section 12.2
detects both of its transport hazards from counters. So each refused
datagram increments `RestrictedUdp::refused_peers`, which `WireAdapter`
surfaces every poll as `LinkStats::unauthorized` — read by the supervisor's
communications-health check alongside `corrupt`, `stale` and `lost`. The
datagram is discarded before any decode, so an unadmitted sender reaches no
parser, no watchdog and no actuator.

### 2. Authentication is refused by name, and not approximated

`CommandAuthentication::MessageAuthentication` exists and **cannot be
satisfied**: constructing a `LinkAccess` with it returns
`AccessError::MessageAuthenticationUnavailable { protocol: "robot-wire/1" }`,
whose message names the protocol and the reason. The reasoning, in order:

- A datagram's source address is not a credential. Anything with write
  access to the segment can put the device's address in a header, so the
  restriction of item 1 bounds *who can reach the port*, and establishes
  nothing about who sent a given frame.
- Authenticating a frame requires a cryptographic message authentication
  code. The standard library has none, and ADR 0003 gives the default build
  an empty third-party closure, so admitting one is an Appendix B.6
  qualification, not an implementation detail.
- This project has an authored SHA-256 (`robot_artifacts::hash`, with FIPS
  vectors), and HMAC over it is a published construction rather than an
  invented cipher. It is still refused, because the primitive is the easy
  part and is not the part that would be wrong. `robot-wire/1` v1 has no
  field to carry an authenticator, so this would be a protocol version bump
  that the firmware shim — which does not exist yet, and whose other side is
  the vendor's DDS surface — must implement identically. Key generation,
  distribution to a robot host and to firmware, storage, rotation and
  revocation have no design here. Replay would need a bound window, not just
  the existing monotonic sequence check. Constant-time comparison and the
  per-tick cost at 50 Hz on the Section 5 control path are measurable, and
  are not measured. Shipping the primitive without the other five would
  produce something that passes a test, says "authenticated" in a run
  record, and is not.
- Therefore: no authenticator is written, and nothing in the code or the
  record claims one. `LinkAccess::is_message_authenticated` returns `false`
  and is a method rather than a comment, so a run record reads the link's
  own answer.

### 3. What stands in its place is a named human attestation, not a check

A datagram command link must declare `CommandAuthentication::
TransportRestriction(ContainmentAttestation)`, and the attestation carries
who attested that both ends sit inside one physically controlled segment,
on what date, and for which SPECS.md Section 4 modes. An attestation with a
blank attester, a blank date or no mode is refused
(`UnattestedContainment { field }`), and building a link for a mode the
attestation does not name is refused (`ModeNotAttested { mode }`).

This is the same discipline as Section 12.2's residual risk, which is
"accepted by whom": the code cannot verify physical containment, so it
refuses to proceed without a person's name against it. It is explicitly
**not** authentication, and the module documentation says so in those words
rather than letting the type name imply otherwise. The attestation is a
constructor argument and not a bridge-file field, because a configuration
file cannot carry a person's acceptance of a residual risk.

Which modes may run on an unauthenticated-but-restricted link is **not
decided here**. Nothing in this change defaults it: the operator names the
modes and the code refuses every mode they did not name. Choosing a maximum
authority for such a link is a safety decision for the project owner, and is
part of the open question below.

### 4. `motion-io`'s capture adapter is out of 13.10's scope, and says so

The capture socket carries inbound motion frames, nothing on it reaches an
actuator, and `motion-io` is an offline crate held off the control path by
`robot_devtools::exclusion_gate::offline_in_control_path`. Section 13's
command-network clause does not cover it; its own Section 13 obligation is
the untrusted-input one, which the parser already meets (a line that does
not match the protocol is counted and dropped, and the receive buffer is
fixed). That status is now recorded in the module documentation instead of
being inferable only by reading the call graph.

`UdpAdapter::bind_from(addr, source)` is added as defence in depth: it
admits one source address and counts what it drops (`refused_sources`).
`bind` keeps its unrestricted behaviour, because a capture rig with several
senders is a legitimate configuration and this is not a command path. The
documentation states plainly that this is a restriction on a sensor stream
and not authentication of one.

### 5. The open question this leaves, stated for the project owner

Recommended as Appendix C **C-38**, "Authentication of the `robot-wire/1`
command link": *does the project admit a cryptographic authenticator on the
command link, and by which route — (a) an Appendix B.6 qualification of a
Rust-native MAC crate under Section 2.1's runtime-exception burden, (b)
project-authored HMAC over the existing authored SHA-256, raised to a
`robot-wire/2` with an authenticator field, a key-management design and a
replay window, or (c) neither, with the restriction plus containment
attestation of this record accepted as the control, and a stated maximum
operating mode for an unauthenticated link?* Until it is answered, the
honest state of item 13.10 is `[~]`: restriction met, authentication
refused by name.

> Annotation, 2026-11-30, not part of the 2026-11-29 decision: **the id
> recommended above is taken, and this question is now registered under a
> different one — C-41.**
> `SPECS.md` `0.10.8-draft` opened C-38 for a different subject — row A-44
> requiring the fabricated pelvis and torso proxies that Section 7.1
> withdrew and row A-40 forbids. That register row is dated, is cited from
> nine Section 14 annotations and from the Appendix C checklist, and is not
> renumbered: this repository treats a C id as stable once cited, which is
> why C-28's removal left a deliberate gap rather than a renumbering. The
> recommendation in this section was never registered, so there was no row
> to collide with when C-38 was assigned.
>
> Nothing above is withdrawn. The question stated in this section stands
> exactly as written, and it is registered under a different id: the
> project owner directed it opened as **C-41** in `SPECS.md`
> `0.10.9-draft`, on the ground this record itself supplies — the `[~]`
> verdict of checklist item 13.10 depends on this question being open, and
> an unregistered dependency of a recorded verdict is what the register
> exists to prevent. C-41 carries this section's three routes with no
> preference between them, and its interim position is the status quo
> (unauthenticated link, restriction plus containment attestation as the
> control, no operating-mode ceiling stated anywhere) rather than a
> leaning. **This record's recommendation is still not an answer**, and
> C-41 does not answer it either.
>
> A reader who comes here looking for C-38 will find the
> proxy-contradiction question instead; read this section's question at
> C-41. The next free Appendix C id is **C-42**. ADR 0038's recommended
> "C-39" was likewise taken and, by the same owner decision, remains
> unregistered; the registration gap the two records share is annotated
> there.

Option (c) is not a cop-out on a link that is physically a cable or a
dedicated segment inside a controlled area under Section 12.3, which is the
only configuration this project has ever described. It becomes one the
moment a command link crosses anything shared — which is exactly what
`RoutablePeer` refuses today.

## Consequences

- `WireAdapter::new` and `BridgeConfig::adapter` are fallible and take a
  `LinkAccess`. There is no way to build a `robot-wire/1` host adapter
  without an access decision; `LinkAccess::in_process(mode)` is the
  decision for a `MemoryLink` pair, and it is refused over a networked
  transport (`NetworkPeerUnderInProcessPolicy`) exactly as a datagram policy
  is refused over a transport that can name no peer
  (`TransportNotRestricted`). No caller outside `robot-hardware` is affected:
  `robot-control` drives the `HardwareAdapter` trait, which is unchanged.
- A host that previously used a bare connected `UdpSocket` as a `Transport`
  no longer compiles. That is the intended break; `RestrictedUdp` is the
  replacement and it validates the address pair the old code did not.
- `LinkStats` gains a field. It is a counter struct with `Default`, so
  existing construction sites are unaffected, and a supervisor that ignores
  `unauthorized` ignores it visibly.
- `Transport` gains two provided methods with conservative defaults
  (`peer` → `None`, `refused_peers` → `0`). A transport that cannot name its
  peer is therefore refused by a datagram policy rather than assumed
  restricted, which is the fail-closed direction.
- What is **not** claimed: no hardware. There is no robot, the firmware-side
  shim is still the named remaining work of ADR 0025, and every measurement
  here is loopback on a development host. `validated_on_hardware` is not
  approached by this change.
