//! One module per `robot` subcommand group that has a real implementation.

pub mod bundle;
pub mod data;
pub mod eval;
pub mod motion;
pub mod pipeline;
pub mod sim;
pub mod stepper;
pub mod usd_replay;

/// Exit code for a command that did what it was asked. `--help` is a
/// request a build answers, not a malformed invocation, so it exits with
/// this rather than [`EXIT_USAGE`].
pub const EXIT_OK: i32 = 0;
/// Exit code for a command that ran and found a problem (a rejected
/// motion, a failed qualification run, bad input).
pub const EXIT_FAILURE: i32 = 1;
/// Exit code for a command this build does not implement yet.
pub const EXIT_NOT_IMPLEMENTED: i32 = 2;
/// Exit code for a malformed invocation (missing argument, bad flag).
pub const EXIT_USAGE: i32 = 64;
