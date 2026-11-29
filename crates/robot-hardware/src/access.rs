//! Who may speak on the `robot-wire/1` command link, and what that
//! restriction is and is not worth.
//!
//! SPECS.md Section 13: "Restrict command-network access and authenticate
//! remote control where the transport allows it. This is operational
//! integrity, not a dependency on a cloud control plane." The command link
//! of [`crate::link`] is the path that clause is about: a datagram on it
//! becomes an actuator command, so an unadmitted sender is the "Uncommanded
//! motion" hazard of SPECS.md Section 12.2 with a network cause.
//!
//! Two halves, and they are not equally met.
//!
//! **Restriction is met.** A [`RestrictedUdp`] transport is bound to one
//! named local interface and admits exactly one device address. Every
//! datagram from any other source is dropped before it reaches the decoder
//! and counted ([`RestrictedUdp::refused_peers`], surfaced as
//! `LinkStats::unauthorized`), so a refusal is visible to the supervisor's
//! communications-health check rather than silent. A peer address that is
//! globally routable, multicast, broadcast, unspecified or on port zero is
//! refused by name at construction: a command link lives on a controlled
//! segment, and an address outside one is a configuration error, not a
//! deployment choice.
//!
//! **Authentication is not met, and is refused rather than faked.** A
//! datagram's source address is not a credential: anything with access to
//! the segment can write it. Authenticating a command frame needs a
//! cryptographic message authentication code, `robot-wire/1` has no field
//! to carry one, the standard library has no such primitive, and ADR 0003
//! gives this workspace an empty default dependency closure. So
//! [`CommandAuthentication::MessageAuthentication`] exists and cannot be
//! satisfied: asking for it returns
//! [`AccessError::MessageAuthenticationUnavailable`]. The alternative — an
//! authenticator this project invents — would put an unqualified primitive,
//! an unsolved key distribution and no replay policy on the one path that
//! moves a multi-kilogram robot, and label it authentication. ADR 0037
//! records that decision and the dependency qualification that would retire
//! it.
//!
//! What stands in authentication's place is therefore a **declaration, not
//! a check**: [`CommandAuthentication::TransportRestriction`] carries a
//! [`ContainmentAttestation`] naming who attested that both ends of the
//! link sit inside one physically controlled segment, when, and for which
//! SPECS.md Section 4 modes. A mode the attestation does not name cannot
//! build a link ([`AccessError::ModeNotAttested`]). This is the same
//! discipline as Section 12.2's residual risk: a human accepts it by name,
//! and the code refuses to proceed without that name.

use core::fmt;
use std::net::{IpAddr, SocketAddr, UdpSocket};

use robot_types::mode::OperatingMode;

use crate::link::Transport;

/// The protocol whose command link this module restricts.
pub const PROTOCOL: &str = "robot-wire/1";

/// Why a command link was refused.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum AccessError {
    /// The device address is the unspecified address (`0.0.0.0` or `::`),
    /// which names no peer.
    UnspecifiedPeer,
    /// The device port is zero: an ephemeral placeholder, never a peer.
    PeerPortZero,
    /// The device address is a multicast group. A command link has one
    /// peer, and a group has no identity to restrict to.
    MulticastPeer {
        /// The address found.
        addr: IpAddr,
    },
    /// The device address is the IPv4 broadcast address.
    BroadcastPeer {
        /// The address found.
        addr: IpAddr,
    },
    /// The device address is globally routable. A command link is confined
    /// to a controlled segment: loopback, an IPv4 private or link-local
    /// range, or an IPv6 unique-local or link-local range.
    RoutablePeer {
        /// The address found.
        addr: IpAddr,
    },
    /// The local interface is unspecified, so the link would accept on
    /// every interface of the host. The interface is named, not inferred.
    UnspecifiedLocalInterface,
    /// The local and device addresses are of different families.
    AddressFamilyMismatch {
        /// The local address.
        local: IpAddr,
        /// The device address.
        device: IpAddr,
    },
    /// A containment attestation named no attester, no date or no mode.
    UnattestedContainment {
        /// Which part was missing.
        field: &'static str,
    },
    /// The attestation does not cover the mode the link is being built for.
    ModeNotAttested {
        /// The mode asked for.
        mode: OperatingMode,
    },
    /// Cryptographic per-frame authentication was required and this
    /// protocol cannot provide it. See this module's documentation and ADR
    /// 0029: the refusal is the honest answer, not a missing feature flag.
    MessageAuthenticationUnavailable {
        /// The protocol that carries no authenticator.
        protocol: &'static str,
    },
    /// The transport's peer is not the device the policy admits.
    PeerOutsidePolicy {
        /// The address the policy admits.
        expected: SocketAddr,
        /// The address the transport is bound to.
        found: SocketAddr,
    },
    /// The policy declares an in-process link and the transport speaks to a
    /// network peer.
    NetworkPeerUnderInProcessPolicy {
        /// The peer the transport reported.
        found: SocketAddr,
    },
    /// The policy admits one datagram peer and the transport cannot name
    /// the peer it is restricted to, so the restriction is unverifiable.
    TransportNotRestricted,
    /// The socket operation failed.
    Io {
        /// What was attempted.
        what: &'static str,
        /// The operating system's message.
        detail: String,
    },
}

impl fmt::Display for AccessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnspecifiedPeer => write!(f, "the device address names no peer"),
            Self::PeerPortZero => write!(f, "device port 0 is a placeholder, not a peer"),
            Self::MulticastPeer { addr } => {
                write!(f, "device address {addr} is a multicast group")
            }
            Self::BroadcastPeer { addr } => write!(f, "device address {addr} is a broadcast"),
            Self::RoutablePeer { addr } => write!(
                f,
                "device address {addr} is globally routable; a command link stays on a \
                 controlled segment (loopback, private, unique-local or link-local)"
            ),
            Self::UnspecifiedLocalInterface => write!(
                f,
                "the local interface is unspecified; name the interface the command link binds"
            ),
            Self::AddressFamilyMismatch { local, device } => write!(
                f,
                "local address {local} and device address {device} are of different families"
            ),
            Self::UnattestedContainment { field } => write!(
                f,
                "the containment attestation has no `{field}`; an unattested link is refused"
            ),
            Self::ModeNotAttested { mode } => write!(
                f,
                "the containment attestation does not cover mode {}",
                mode.id()
            ),
            Self::MessageAuthenticationUnavailable { protocol } => write!(
                f,
                "{protocol} carries no message authenticator and this project has no admissible \
                 primitive to build one (ADR 0003, ADR 0037); authenticated command frames are \
                 unavailable, not silently downgraded"
            ),
            Self::PeerOutsidePolicy { expected, found } => write!(
                f,
                "the transport speaks to {found}, but the access policy admits only {expected}"
            ),
            Self::NetworkPeerUnderInProcessPolicy { found } => write!(
                f,
                "the access policy declares an in-process link, but the transport speaks to {found}"
            ),
            Self::TransportNotRestricted => write!(
                f,
                "the access policy admits one datagram peer, and the transport names no peer it \
                 is restricted to"
            ),
            Self::Io { what, detail } => write!(f, "{what}: {detail}"),
        }
    }
}

impl core::error::Error for AccessError {}

/// An operator's statement that both ends of a command link sit inside one
/// physically controlled segment.
///
/// It is evidence of a procedure, not a check performed by code, which is
/// exactly why it must name a person and a date: SPECS.md Section 12.2
/// requires a residual risk to be "accepted by whom".
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ContainmentAttestation {
    attested_by: String,
    attested_on: String,
    modes: Vec<OperatingMode>,
}

impl ContainmentAttestation {
    /// An attestation by `attested_by` on `attested_on` (an ISO date),
    /// covering `modes`.
    ///
    /// # Errors
    ///
    /// [`AccessError::UnattestedContainment`] naming the missing part: an
    /// attestation with no attester, no date or no mode is not one.
    pub fn new(
        attested_by: &str,
        attested_on: &str,
        modes: Vec<OperatingMode>,
    ) -> Result<Self, AccessError> {
        if attested_by.trim().is_empty() {
            return Err(AccessError::UnattestedContainment {
                field: "attested_by",
            });
        }
        if attested_on.trim().is_empty() {
            return Err(AccessError::UnattestedContainment {
                field: "attested_on",
            });
        }
        if modes.is_empty() {
            return Err(AccessError::UnattestedContainment { field: "modes" });
        }
        Ok(Self {
            attested_by: attested_by.trim().to_owned(),
            attested_on: attested_on.trim().to_owned(),
            modes,
        })
    }

    /// Who attested the containment.
    #[must_use]
    pub fn attested_by(&self) -> &str {
        &self.attested_by
    }

    /// When they attested it.
    #[must_use]
    pub fn attested_on(&self) -> &str {
        &self.attested_on
    }

    /// The modes the attestation covers.
    #[must_use]
    pub fn modes(&self) -> &[OperatingMode] {
        &self.modes
    }

    /// Whether the attestation covers `mode`.
    #[must_use]
    pub fn covers(&self, mode: OperatingMode) -> bool {
        self.modes.contains(&mode)
    }
}

/// What authenticates the peer of a command link.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum CommandAuthentication {
    /// The transport's own address restriction, plus an operator's
    /// attestation that the segment is physically controlled. A source
    /// address is not a credential; this variant says so by requiring the
    /// attestation instead of claiming authentication.
    TransportRestriction(ContainmentAttestation),
    /// A cryptographic authenticator on every command frame. Unavailable in
    /// `robot-wire/1`: requesting it is refused by name
    /// ([`AccessError::MessageAuthenticationUnavailable`]).
    MessageAuthentication,
}

/// Which peers a command link admits.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum PeerPolicy {
    /// No network at all: both ends are in one process
    /// ([`crate::link::MemoryLink`]). There is no remote control to
    /// authenticate.
    InProcess,
    /// Exactly one datagram peer, on a named local interface.
    Datagram {
        /// The interface and port the host binds.
        local: SocketAddr,
        /// The one device address admitted.
        device: SocketAddr,
    },
}

impl PeerPolicy {
    /// A one-peer datagram policy.
    ///
    /// # Errors
    ///
    /// [`AccessError`] naming what is wrong with the pair: an unspecified
    /// local interface, or a device address that is unspecified, on port
    /// zero, multicast, broadcast, globally routable, or of another address
    /// family than the local one.
    pub fn datagram(local: SocketAddr, device: SocketAddr) -> Result<Self, AccessError> {
        if local.ip().is_unspecified() {
            return Err(AccessError::UnspecifiedLocalInterface);
        }
        if device.ip().is_unspecified() {
            return Err(AccessError::UnspecifiedPeer);
        }
        if device.port() == 0 {
            return Err(AccessError::PeerPortZero);
        }
        if local.is_ipv4() != device.is_ipv4() {
            return Err(AccessError::AddressFamilyMismatch {
                local: local.ip(),
                device: device.ip(),
            });
        }
        check_contained(device.ip())?;
        Ok(Self::Datagram { local, device })
    }

    /// The admitted device address, or `None` for an in-process link.
    #[must_use]
    pub const fn device(&self) -> Option<SocketAddr> {
        match self {
            Self::InProcess => None,
            Self::Datagram { device, .. } => Some(*device),
        }
    }
}

/// Refuses an address a command link must not reach.
///
/// Admissible: loopback, the IPv4 private ranges (10/8, 172.16/12,
/// 192.168/16), IPv4 link-local (169.254/16), IPv6 unique-local (fc00::/7)
/// and IPv6 link-local (fe80::/10). The two IPv6 predicates are written out
/// here because `Ipv6Addr::is_unique_local` and `is_unicast_link_local` are
/// unstable in the pinned toolchain; the bit patterns are RFC 4193 and RFC
/// 4291.
fn check_contained(ip: IpAddr) -> Result<(), AccessError> {
    match ip {
        IpAddr::V4(v4) => {
            if v4.is_multicast() {
                return Err(AccessError::MulticastPeer { addr: ip });
            }
            if v4.is_broadcast() {
                return Err(AccessError::BroadcastPeer { addr: ip });
            }
            if v4.is_loopback() || v4.is_private() || v4.is_link_local() {
                return Ok(());
            }
            Err(AccessError::RoutablePeer { addr: ip })
        }
        IpAddr::V6(v6) => {
            if v6.is_multicast() {
                return Err(AccessError::MulticastPeer { addr: ip });
            }
            let first = v6.segments()[0];
            let unique_local = first & 0xfe00 == 0xfc00;
            let link_local = first & 0xffc0 == 0xfe80;
            if v6.is_loopback() || unique_local || link_local {
                return Ok(());
            }
            Err(AccessError::RoutablePeer { addr: ip })
        }
    }
}

/// The access decision a [`crate::link::WireAdapter`] is built under: which
/// peers, authenticated how, for which operating mode.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct LinkAccess {
    peers: PeerPolicy,
    authentication: Option<CommandAuthentication>,
    mode: OperatingMode,
}

impl LinkAccess {
    /// An in-process link for `mode`: no network, so no remote control and
    /// nothing to authenticate.
    #[must_use]
    pub const fn in_process(mode: OperatingMode) -> Self {
        Self {
            peers: PeerPolicy::InProcess,
            authentication: None,
            mode,
        }
    }

    /// A datagram command link for `mode`, admitting one device address.
    ///
    /// # Errors
    ///
    /// [`AccessError`] from [`PeerPolicy::datagram`];
    /// [`AccessError::MessageAuthenticationUnavailable`] if cryptographic
    /// authentication is required (this protocol has none);
    /// [`AccessError::ModeNotAttested`] if the containment attestation does
    /// not cover `mode`.
    pub fn datagram(
        mode: OperatingMode,
        local: SocketAddr,
        device: SocketAddr,
        authentication: CommandAuthentication,
    ) -> Result<Self, AccessError> {
        let peers = PeerPolicy::datagram(local, device)?;
        match &authentication {
            CommandAuthentication::MessageAuthentication => {
                return Err(AccessError::MessageAuthenticationUnavailable { protocol: PROTOCOL });
            }
            CommandAuthentication::TransportRestriction(attestation) => {
                if !attestation.covers(mode) {
                    return Err(AccessError::ModeNotAttested { mode });
                }
            }
        }
        Ok(Self {
            peers,
            authentication: Some(authentication),
            mode,
        })
    }

    /// The peers this link admits.
    #[must_use]
    pub const fn peers(&self) -> &PeerPolicy {
        &self.peers
    }

    /// The authentication the link was built under, or `None` for an
    /// in-process link.
    #[must_use]
    pub const fn authentication(&self) -> Option<&CommandAuthentication> {
        self.authentication.as_ref()
    }

    /// The mode the link was built for.
    #[must_use]
    pub const fn mode(&self) -> OperatingMode {
        self.mode
    }

    /// Whether command frames on this link are cryptographically
    /// authenticated.
    ///
    /// Always `false` today, and a method rather than a constant because
    /// the supervisor's record should read the link's own answer rather
    /// than a comment. `robot-wire/1` has no authenticator field; see
    /// [`AccessError::MessageAuthenticationUnavailable`].
    #[must_use]
    pub const fn is_message_authenticated(&self) -> bool {
        false
    }

    /// Checks a transport's restricted peer against this policy.
    ///
    /// # Errors
    ///
    /// [`AccessError::TransportNotRestricted`] when the policy admits a
    /// datagram peer and the transport names none;
    /// [`AccessError::PeerOutsidePolicy`] when it names a different one;
    /// [`AccessError::NetworkPeerUnderInProcessPolicy`] when an in-process
    /// policy is handed a networked transport.
    pub fn admits(&self, transport_peer: Option<SocketAddr>) -> Result<(), AccessError> {
        match (&self.peers, transport_peer) {
            (PeerPolicy::InProcess, None) => Ok(()),
            (PeerPolicy::InProcess, Some(found)) => {
                Err(AccessError::NetworkPeerUnderInProcessPolicy { found })
            }
            (PeerPolicy::Datagram { .. }, None) => Err(AccessError::TransportNotRestricted),
            (PeerPolicy::Datagram { device, .. }, Some(found)) => {
                if found == *device {
                    Ok(())
                } else {
                    Err(AccessError::PeerOutsidePolicy {
                        expected: *device,
                        found,
                    })
                }
            }
        }
    }
}

/// A bound UDP socket that admits no peer yet.
///
/// It is deliberately not a [`Transport`]: an unrestricted socket cannot
/// carry commands, and the only way out of this state is
/// [`PendingUdp::admit`], which names the one device address and validates
/// it. Two ends on ephemeral ports can therefore learn each other's address
/// without a window in which either would accept anything.
pub struct PendingUdp {
    socket: UdpSocket,
}

impl PendingUdp {
    /// The address actually bound (the resolved port, when `local` asked
    /// for an ephemeral one).
    ///
    /// # Errors
    ///
    /// [`AccessError::Io`] if the socket cannot report its address.
    pub fn local_addr(&self) -> Result<SocketAddr, AccessError> {
        self.socket.local_addr().map_err(|e| AccessError::Io {
            what: "reading the bound address",
            detail: e.to_string(),
        })
    }

    /// Admits exactly `device` and nothing else.
    ///
    /// # Errors
    ///
    /// [`AccessError`] from [`PeerPolicy::datagram`] for an inadmissible
    /// address pair, or [`AccessError::Io`] if the socket cannot be put
    /// into non-blocking mode (SPECS.md Section 5 forbids blocking on the
    /// control path).
    pub fn admit(self, device: SocketAddr) -> Result<RestrictedUdp, AccessError> {
        let local = self.local_addr()?;
        let policy = PeerPolicy::datagram(local, device)?;
        self.socket
            .set_nonblocking(true)
            .map_err(|e| AccessError::Io {
                what: "setting the command socket non-blocking",
                detail: e.to_string(),
            })?;
        Ok(RestrictedUdp {
            socket: self.socket,
            policy,
            device,
            refused: 0,
        })
    }
}

/// A UDP transport bound to one named interface that admits exactly one
/// peer, counting every datagram it refuses.
///
/// The source check is in this process rather than left to `connect`'s
/// kernel-side filter, and that is the point: a datagram the kernel dropped
/// is a datagram nobody counted, and SPECS.md Section 12.2 detects "Loss of
/// transport" and uncommanded motion from counters. A refused datagram is
/// discarded here, before any decode, so an unadmitted sender reaches no
/// parser and no actuator — and it shows up in
/// [`crate::link::LinkStats::unauthorized`].
pub struct RestrictedUdp {
    socket: UdpSocket,
    policy: PeerPolicy,
    device: SocketAddr,
    refused: u64,
}

impl RestrictedUdp {
    /// Binds `local`, admitting no peer until [`PendingUdp::admit`].
    ///
    /// # Errors
    ///
    /// [`AccessError::UnspecifiedLocalInterface`] for a wildcard interface,
    /// or [`AccessError::Io`] if the bind fails.
    pub fn bind(local: SocketAddr) -> Result<PendingUdp, AccessError> {
        if local.ip().is_unspecified() {
            return Err(AccessError::UnspecifiedLocalInterface);
        }
        let socket = UdpSocket::bind(local).map_err(|e| AccessError::Io {
            what: "binding the command socket",
            detail: e.to_string(),
        })?;
        Ok(PendingUdp { socket })
    }

    /// The policy this transport enforces.
    #[must_use]
    pub const fn policy(&self) -> &PeerPolicy {
        &self.policy
    }

    /// Datagrams dropped because their source is not the admitted device.
    #[must_use]
    pub const fn refused_peers(&self) -> u64 {
        self.refused
    }

    /// The address actually bound.
    ///
    /// # Errors
    ///
    /// [`AccessError::Io`] if the socket cannot report its address.
    pub fn local_addr(&self) -> Result<SocketAddr, AccessError> {
        self.socket.local_addr().map_err(|e| AccessError::Io {
            what: "reading the bound address",
            detail: e.to_string(),
        })
    }
}

impl Transport for RestrictedUdp {
    fn send(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        self.socket.send_to(bytes, self.device).map(|_| ())
    }

    fn recv(&mut self, buf: &mut [u8]) -> std::io::Result<Option<usize>> {
        loop {
            match self.socket.recv_from(buf) {
                Ok((n, from)) => {
                    if from == self.device {
                        return Ok(Some(n));
                    }
                    // Refused by name in the counter the supervisor reads:
                    // never decoded, never held, never averaged in.
                    self.refused = self.refused.saturating_add(1);
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => return Ok(None),
                Err(e) => return Err(e),
            }
        }
    }

    fn peer(&self) -> Option<SocketAddr> {
        Some(self.device)
    }

    fn refused_peers(&self) -> u64 {
        self.refused
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn attestation() -> ContainmentAttestation {
        ContainmentAttestation::new(
            "test operator",
            "2026-11-29",
            vec![OperatingMode::HwShadow, OperatingMode::HwSupported],
        )
        .unwrap()
    }

    fn addr(text: &str) -> SocketAddr {
        text.parse().unwrap()
    }

    #[test]
    fn a_globally_routable_device_address_is_refused_by_name() {
        let err = PeerPolicy::datagram(addr("192.168.1.2:9000"), addr("93.184.216.34:9000"));
        assert_eq!(
            err,
            Err(AccessError::RoutablePeer {
                addr: "93.184.216.34".parse().unwrap()
            })
        );
        // The contained ranges a real command segment uses are admitted.
        for device in [
            "127.0.0.1:9000",
            "10.0.0.7:9000",
            "172.16.3.9:9000",
            "192.168.1.3:9000",
            "169.254.7.7:9000",
        ] {
            assert!(
                PeerPolicy::datagram(addr("192.168.1.2:9000"), addr(device)).is_ok(),
                "{device}"
            );
        }
    }

    #[test]
    fn a_group_or_placeholder_device_address_is_refused_by_name() {
        let local = addr("192.168.1.2:9000");
        assert_eq!(
            PeerPolicy::datagram(local, addr("239.1.1.1:9000")),
            Err(AccessError::MulticastPeer {
                addr: "239.1.1.1".parse().unwrap()
            })
        );
        assert_eq!(
            PeerPolicy::datagram(local, addr("255.255.255.255:9000")),
            Err(AccessError::BroadcastPeer {
                addr: "255.255.255.255".parse().unwrap()
            })
        );
        assert_eq!(
            PeerPolicy::datagram(local, addr("0.0.0.0:9000")),
            Err(AccessError::UnspecifiedPeer)
        );
        assert_eq!(
            PeerPolicy::datagram(local, addr("192.168.1.3:0")),
            Err(AccessError::PeerPortZero)
        );
    }

    #[test]
    fn a_wildcard_local_interface_is_refused_and_so_is_a_family_mismatch() {
        assert_eq!(
            PeerPolicy::datagram(addr("0.0.0.0:9000"), addr("192.168.1.3:9000")),
            Err(AccessError::UnspecifiedLocalInterface)
        );
        assert_eq!(
            RestrictedUdp::bind(addr("0.0.0.0:0")).err(),
            Some(AccessError::UnspecifiedLocalInterface)
        );
        assert_eq!(
            PeerPolicy::datagram(addr("127.0.0.1:9000"), addr("[fd00::2]:9000")),
            Err(AccessError::AddressFamilyMismatch {
                local: "127.0.0.1".parse().unwrap(),
                device: "fd00::2".parse().unwrap(),
            })
        );
    }

    #[test]
    fn an_ipv6_peer_is_admitted_only_inside_the_unique_local_and_link_local_ranges() {
        let local = addr("[fd00::1]:9000");
        assert!(PeerPolicy::datagram(local, addr("[fd00::2]:9000")).is_ok());
        assert!(PeerPolicy::datagram(local, addr("[fe80::2]:9000")).is_ok());
        assert!(PeerPolicy::datagram(addr("[::1]:9000"), addr("[::1]:9001")).is_ok());
        assert_eq!(
            PeerPolicy::datagram(local, addr("[2606:2800:220:1::2]:9000")),
            Err(AccessError::RoutablePeer {
                addr: "2606:2800:220:1::2".parse().unwrap()
            })
        );
    }

    #[test]
    fn message_authentication_is_refused_by_name_because_the_protocol_carries_none() {
        let err = LinkAccess::datagram(
            OperatingMode::HwSupported,
            addr("192.168.1.2:9000"),
            addr("192.168.1.3:9000"),
            CommandAuthentication::MessageAuthentication,
        )
        .unwrap_err();
        assert_eq!(
            err,
            AccessError::MessageAuthenticationUnavailable { protocol: PROTOCOL }
        );
        // The message names the protocol and the reason, so a caller is not
        // left looking for a feature flag that does not exist.
        let text = err.to_string();
        assert!(text.contains("robot-wire/1"), "{text}");
        assert!(text.contains("unavailable"), "{text}");
    }

    #[test]
    fn a_link_cannot_be_built_for_a_mode_the_containment_attestation_does_not_cover() {
        let local = addr("192.168.1.2:9000");
        let device = addr("192.168.1.3:9000");
        let auth = CommandAuthentication::TransportRestriction(attestation());
        assert_eq!(
            LinkAccess::datagram(
                OperatingMode::HwFreestandingNoncontact,
                local,
                device,
                auth.clone()
            ),
            Err(AccessError::ModeNotAttested {
                mode: OperatingMode::HwFreestandingNoncontact
            })
        );
        let access = LinkAccess::datagram(OperatingMode::HwSupported, local, device, auth).unwrap();
        assert_eq!(access.mode(), OperatingMode::HwSupported);
        assert_eq!(access.peers().device(), Some(device));
        assert!(!access.is_message_authenticated());
    }

    #[test]
    fn an_attestation_with_no_attester_date_or_mode_is_not_an_attestation() {
        assert_eq!(
            ContainmentAttestation::new("  ", "2026-11-29", vec![OperatingMode::HwShadow]),
            Err(AccessError::UnattestedContainment {
                field: "attested_by"
            })
        );
        assert_eq!(
            ContainmentAttestation::new("operator", "", vec![OperatingMode::HwShadow]),
            Err(AccessError::UnattestedContainment {
                field: "attested_on"
            })
        );
        assert_eq!(
            ContainmentAttestation::new("operator", "2026-11-29", Vec::new()),
            Err(AccessError::UnattestedContainment { field: "modes" })
        );
    }

    #[test]
    fn a_policy_and_a_transport_that_disagree_about_the_peer_are_refused() {
        let device = addr("192.168.1.3:9000");
        let access = LinkAccess::datagram(
            OperatingMode::HwShadow,
            addr("192.168.1.2:9000"),
            device,
            CommandAuthentication::TransportRestriction(attestation()),
        )
        .unwrap();
        assert!(access.admits(Some(device)).is_ok());
        assert_eq!(
            access.admits(Some(addr("192.168.1.4:9000"))),
            Err(AccessError::PeerOutsidePolicy {
                expected: device,
                found: addr("192.168.1.4:9000")
            })
        );
        assert_eq!(
            access.admits(None),
            Err(AccessError::TransportNotRestricted)
        );

        let in_process = LinkAccess::in_process(OperatingMode::SimTrain);
        assert!(in_process.admits(None).is_ok());
        assert_eq!(
            in_process.admits(Some(device)),
            Err(AccessError::NetworkPeerUnderInProcessPolicy { found: device })
        );
        assert!(in_process.authentication().is_none());
    }

    #[test]
    fn an_unadmitted_sender_is_counted_and_its_bytes_are_never_returned() {
        let host = RestrictedUdp::bind(addr("127.0.0.1:0")).unwrap();
        let device = RestrictedUdp::bind(addr("127.0.0.1:0")).unwrap();
        let stranger = UdpSocket::bind("127.0.0.1:0").unwrap();
        let host_addr = host.local_addr().unwrap();
        let device_addr = device.local_addr().unwrap();
        let mut host = host.admit(device_addr).unwrap();
        let mut device = device.admit(host_addr).unwrap();

        stranger.send_to(b"spoofed command", host_addr).unwrap();
        device.send(b"real feedback").unwrap();
        let mut buf = [0_u8; 64];
        // Either datagram may arrive first, so the test polls until both
        // have been accounted for rather than assuming an order: the
        // stranger's is dropped before it is looked at and counted, the
        // device's is returned.
        // The accepted bytes are copied out of the buffer as they arrive,
        // because a refused datagram is written into the caller's buffer by
        // `recv_from` before its source can be known — it is dropped
        // without being decoded, which is the property under test, not
        // dropped without touching the buffer.
        let mut accepted: Option<Vec<u8>> = None;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while accepted.is_none() || host.refused_peers() == 0 {
            assert!(
                std::time::Instant::now() < deadline,
                "a datagram never arrived: accepted={accepted:?} refused={}",
                host.refused_peers()
            );
            if let Some(n) = host.recv(&mut buf).unwrap() {
                accepted = Some(buf[..n].to_vec());
            }
            std::thread::yield_now();
        }
        assert_eq!(accepted.unwrap(), b"real feedback");
        assert_eq!(host.refused_peers(), 1);
        assert_eq!(Transport::peer(&host), Some(device_addr));
    }
}
