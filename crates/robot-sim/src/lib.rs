//! Simulation interface and authored articulated physics, per SPECS.md
//! Section 9.1. Seeded randomization is the [`env::Environment`]
//! contract; CPU vectorized (batched) environments — the first deliverable
//! that section names — are [`batch::BatchEnv`], a batch of independent
//! [`env::Environment`] instances stepped together on one thread with
//! per-instance seeds and independent resets. The GPU-batched path is the
//! separate, feature-gated `robot-sim-gpu` crate (ADR 0012); no CPU
//! thread or SIMD parallelism exists, and [`batch`] says so itself.
//!
//! **See `SIMULATION_SPECS.md` at the root of this crate for the current
//! target**: GPU-bound, batched execution across thousands of
//! environments, variable fidelity as a first-class interface, a
//! Rust-native GPU-compute path, and a backend-agnostic boundary so
//! every other crate depends on [`env::Environment`] and never on a
//! physics-backend-specific type. That document is grounded in direct
//! research against published GPU-batched simulators, CubeCL and `wgpu`, not a
//! restatement of this module's existing scope.
//!
//! This revision delivers the two smallest qualification benchmarks Section
//! 9.1 and Appendix B.4 name first — "pendulum, actuator step response" and
//! "foot slip, push recovery" — as [`pendulum`] and [`contact`], plus the
//! [`env::Environment`] trait and a [`env::PendulumEnv`] that PLAN.md's
//! first executable backlog item 8 ("Train, checkpoint and reload a tiny
//! PPO policy in a Rust simulator task") can train against. [`spatial`]
//! and [`articulated`] add an authored multi-body dynamics solver (the
//! Articulated-Body and Recursive Newton-Euler algorithms) over any
//! `robot_model::RobotProfile`'s joint tree, including the vendored
//! Unitree G1 fixture.
//!
//! # What this crate does not provide
//!
//! [`articulated::ArticulatedBody`] now handles a floating base too:
//! `robot_model::joint::JointKind::Free` lets a profile's root attach to
//! an explicit `world` link with six unconstrained degrees of freedom,
//! and `robot_model::fixtures::unitree_g1_29dof_floating_base` is a real
//! floating-base G1 (`robot sim multibody --floating` in `robot-cli`).
//! Contact runs through [`world::World`]: the collision pipeline of
//! [`collision`] (plane manifolds, GJK/EPA, convex hulls for mesh colliders)
//! feeds the unified contact, limit and equality solver of [`solver`] and
//! [`newton`], so every one of the G1's 33 declared colliders is simulated.
//! The penalty sphere model of ADR 0010 ([`contact::GroundContact`], applied
//! through `ArticulatedBody::step_with_ground`) is the legacy path, kept as
//! an oracle and reached by no command. A humanoid holds a stance under its
//! declared drives within the qualified `dt` range; it cannot balance or
//! walk, and under zero torque it folds onto its limb hulls because the
//! pelvis and torso carry no collision geometry. That is a documented
//! limitation (see [`world`] and [`articulated`]), not a balance claim.
//!
//! SPECS.md Section 9.1 separately asks to qualify Rapier's multibody and
//! collision capabilities, or a verified alternative, before authoring
//! one; Appendix B.6 admits no candidate until its gates pass
//! (`docs/decisions/0003-std-only-default-closure.md`), and that
//! qualification work has not been performed. [`articulated`] is this
//! project's established answer to exactly that situation elsewhere —
//! `robot_types::math`'s authored linear algebra, `motion-retarget`'s
//! damped-least-squares IK baseline — an authored, independently
//! validated interim, not a claim that qualification is unnecessary.
//! [`pendulum::Pendulum`] and [`contact::ContactBody`] remain the
//! simpler single-body benchmarks they always were, each qualified
//! against its own analytic or energy-conservation reference.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(clippy::all)]

pub mod articulated;
pub mod backend;
pub mod batch;
pub mod collision;
pub mod composite;
pub mod constraint;
pub mod contact;
pub mod derivative;
pub mod env;
pub mod fidelity;
pub mod integrators;
pub mod joint;
pub mod multibody_env;
pub mod newton;
pub mod options;
pub mod oracle;
pub mod passive;
pub mod pendulum;
pub mod sensors;
pub mod solver;
pub mod spatial;
pub mod world;
