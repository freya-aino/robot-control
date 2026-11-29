//! Rollouts, authored autodiff, the PPO baseline and the experience stores
//! of SPECS.md Sections 7.6 and 9.2.
//!
//! [`backprop`] is the authored backward pass for `robot_nn`'s closed
//! operator set (see `docs/decisions/0003-std-only-default-closure.md`).
//! [`optimizer`] is Adam, with its moment state exposed as a value so it can
//! be checkpointed (SPECS.md Section 9.2: "checkpoint/resume including
//! optimizer, RNG and normalizer state"). [`gae`] computes advantages
//! honoring the termination/truncation distinction. [`rollout`] is the
//! bounded on-policy buffer of Section 7.6. [`gaussian_policy`] and [`ppo`]
//! tie all of the above into a trainable agent. [`replay`] and [`sampler`]
//! are Section 7.6 item 2's separated interfaces: a store offers
//! generation-checked references, a sampler draws from any store uniformly or
//! by priority through a sum-tree, and a stale reference is refused rather
//! than read. [`batch_rollout`] collects from the CPU vectorized
//! environments of Section 9.1 (`robot_sim::batch::BatchEnv`) with one task
//! closure and one policy stream per instance, and [`throughput`] measures
//! the environment steps per second that section's training-duration
//! estimate is derived from — a measurement, never a verdict, because the
//! benchmark host of open question C-08 does not exist yet. [`capability`] is
//! the Section 9.3 capability manifest PPO publishes about itself: its method
//! ID and version, the schemas it reads, the data it requires, its feature
//! gate (none — PPO is the qualified baseline) and the determinism limits it
//! can and cannot support.
//!
//! [`retrieval`] is the Section 9.7 retrieval-augmented learner, behind the
//! `retrieval` Cargo feature and **off by default**: Section 9.6 item 3 keeps
//! the default feature set the qualified baseline and Section 9.7.2 item 8
//! requires the retriever to be removable, so nothing in the default build
//! refers to it and PPO's manifest is identical with and without it. It is
//! offline data selection — a stage that declares its corpora and composes
//! the batch PPO updates on — never a runtime capability.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(clippy::all)]

pub mod backprop;
pub mod batch_rollout;
pub mod capability;
pub mod checkpoint;
pub mod gae;
pub mod gaussian_policy;
pub mod optimizer;
pub mod ppo;
pub mod replay;
#[cfg(feature = "retrieval")]
pub mod retrieval;
pub mod rollout;
pub mod sampler;
pub mod throughput;

#[cfg(test)]
mod test_support;
