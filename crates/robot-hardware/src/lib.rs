//! Device traits, loopback and replay devices, and the protocol-adapter
//! boundary of SPECS.md Section 7.1.
//!
//! PLAN.md Phase 5: "Implement a hardware adapter first against a loopback
//! device, then a replay device, then an actual documented protocol."
//! [`device::HardwareAdapter`] is the trait all three share;
//! [`loopback::LoopbackDevice`] and [`replay::ReplayDevice`] are the first
//! two, and [`link::WireAdapter`] over [`wire`] is the third: this
//! project's own `robot-wire/1`, authored here rather than ported, with
//! every field of a real robot's surface still "a hypothesis requiring
//! hardware verification" per SPECS.md Section 1.1. No designated first
//! hardware target exists yet (C-02's transport half is open), and no
//! vendor SDK is linked.
//!
//! [`link`] is a **command-carrying network path**, so SPECS.md Section
//! 13's "Restrict command-network access and authenticate remote control"
//! applies to it. [`access`] is where that lives, and where the half of
//! the clause this project cannot honestly meet is refused by name instead
//! of approximated (ADR 0037).

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(clippy::all)]

pub mod access;
pub mod bridge;
pub mod device;
pub mod link;
pub mod loopback;
pub mod replay;
pub mod wire;
