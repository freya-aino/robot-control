//! Inspection data layer for skeletons, contacts and tracking error, per
//! SPECS.md §6 and PLAN.md's Phase 2 viewer requirement.
//!
//! This crate stops at data: [`frame::ViewerFrame`] is one inspection
//! snapshot and [`timeline::Timeline`] sequences them for synchronized
//! playback. Nothing here renders. The project has no renderer and no
//! viewer application: intermediate states are inspected in external USD
//! tooling, through the time-sampled layers `robot-usd` encodes and `robot
//! sim multibody --floating --out <dir>` writes (`replay.usda`). See each
//! module's doc comment and this crate's README for the reasoning.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(clippy::all)]

pub mod artifact;
pub mod csv;
pub mod frame;
pub mod jsonl;
pub mod pose;
pub mod timeline;
