//! Development-time automation, the evidence ledger and the dependency
//! knowledge base, per SPECS.md Sections 2.3.1 and 13.1.
//!
//! This crate is developer/CI-only tooling: no shipping crate in this
//! workspace depends on it. [`knowledge_base`] is the typed form of
//! SPECS.md Section 13.1's citation and staleness-on-version-change rules
//! for the dependency knowledge base. [`exclusion_gate`] holds the checks
//! behind the `exclusion-gate` binary that `devenv test` and the git hook
//! run: no excluded runtime in the lockfile, a path-only default closure,
//! and no shipping crate depending on this one (Section 2.1 item 4, row
//! A-25). [`services_gate`] holds the Section 2.4 checks over the
//! `services/` registry of containerized foreign services (rows A-51 and
//! A-52), run by the same binary. [`publish`] snapshots the knowledge base
//! into a content-addressed blob store, so other records can cite one
//! specific state of it by identity. [`extension_points`] compares the
//! extension-point table of SPECS.md Section 9.3 against the list
//! `docs/multi-agent-integration.md` carries, so the delegation guide cannot
//! drift from the seams it designates work for. [`discovery`] is the offline
//! part of the attached-agent robot discovery method of SPECS.md Section 7.7,
//! which that section places under U1 and therefore here, out of reach of the
//! control path. [`sampling`] is the U2 half of the same section: the
//! assisted-sampling discipline of SPECS.md Section 9.5 — what a proposal may
//! be, how it enters through the Section 9.3 algorithm interface, and what is
//! recorded about where it came from — behind its own feature, which is off by
//! default and separate from every U1 gate.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(clippy::all)]

pub mod discovery;
pub mod exclusion_gate;
pub mod extension_points;
pub mod fault_record;
pub mod inventory;
pub mod knowledge_base;
pub mod ledger;
pub mod publish;
pub mod sampling;
pub mod services_gate;
pub mod sources_gate;
