//! The watchdog of SPECS.md Section 5 and Section 12.2 driven as what it
//! is: a separate operating-system process watching another one.
//!
//! Every case here spawns the real `robot-watchdog` binary, which spawns
//! the `liveness-peer` binary as its child, and asserts what the watchdog
//! did about a peer that hangs, slows down, stops reporting, dies
//! outright, or stops on purpose. The unit tests in
//! `robot_supervisor::watchdog` pin the state machine's exact deadlines
//! against a stepped clock; these pin that the process really is
//! independent of the peer — it keeps polling while the peer is wedged,
//! and it reaches its verdict without the peer's cooperation.
//!
//! What these tests cannot show: that anything happens to a robot. The
//! watchdog's assertion is a latch file and the death of the policy
//! process. The transmit-disable line and the firmware command expiry
//! that a real safe state needs do not exist in this workspace, and no
//! part of this has run against hardware.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// The exit code the watchdog uses for "a deadline passed".
const EXIT_SAFE_STATE: i32 = 17;

fn scratch(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("robot-watchdog-test-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch directory");
    dir
}

struct Run {
    output: Output,
    latch: PathBuf,
    heartbeat: PathBuf,
}

impl Run {
    fn stderr(&self) -> String {
        String::from_utf8_lossy(&self.output.stderr).into_owned()
    }

    fn latch_record(&self) -> String {
        std::fs::read_to_string(&self.latch).unwrap_or_default()
    }

    fn code(&self) -> Option<i32> {
        self.output.status.code()
    }
}

/// Runs the watchdog over a peer that fails in the named way.
///
/// The numbers are deliberately slow for a control loop and fast for a
/// test: timeouts in the tens of milliseconds with a 10 ms poll, and a
/// peer ticking at 5 ms. They are the same *relationships* a real
/// deployment has — poll well inside the timeout, timeout well above the
/// tick period — scaled so the suite stays quick.
///
/// The three limits are per-case, and every case slackens the ones it is
/// not testing to ten times the poll period or more. A test host under
/// load delays the *peer* as much as the watchdog, and a deadline left
/// tight would then fire for the right reason in the wrong case.
///
/// `frame_timeout_ms` and `tick_timeout_ms` are per-case because the two
/// deadlines overlap for a peer that stops reporting: with nothing
/// arriving, neither the frame clock nor the tick clock advances, so
/// whichever limit is shorter is the one that fires. A case that means to
/// exercise one of them slackens the other, rather than asserting the
/// outcome of a race.
fn watch(
    name: &str,
    then: &str,
    extra_peer_args: &[&str],
    frame_timeout_ms: &str,
    tick_timeout_ms: &str,
    max_tick_period_ms: &str,
) -> Run {
    let dir = scratch(name);
    let heartbeat = dir.join("heartbeat");
    let ack = dir.join("ack");
    let latch = dir.join("safe-state.latch");

    let mut peer = vec![
        env!("CARGO_BIN_EXE_liveness-peer").to_owned(),
        "--heartbeat".to_owned(),
        heartbeat.display().to_string(),
        "--ack".to_owned(),
        ack.display().to_string(),
        "--publish-ms".to_owned(),
        "5".to_owned(),
        "--tick-ms".to_owned(),
        "5".to_owned(),
        "--ticks".to_owned(),
        "10".to_owned(),
        "--mode".to_owned(),
        "hw-freestanding-noncontact".to_owned(),
        "--then".to_owned(),
        then.to_owned(),
    ];
    peer.extend(extra_peer_args.iter().map(|arg| (*arg).to_owned()));

    let mut command = Command::new(env!("CARGO_BIN_EXE_robot-watchdog"));
    command.args([
        "--heartbeat",
        &heartbeat.display().to_string(),
        "--ack",
        &ack.display().to_string(),
        "--latch",
        &latch.display().to_string(),
        "--frame-timeout-ms",
        frame_timeout_ms,
        "--tick-timeout-ms",
        tick_timeout_ms,
        "--max-tick-period-ms",
        max_tick_period_ms,
        "--poll-ms",
        "10",
        "--mode",
        "hw-freestanding-noncontact",
        "--",
    ]);
    command.args(&peer);
    let output = command.output().expect("the watchdog binary runs");
    Run {
        output,
        latch,
        heartbeat,
    }
}

fn clean(run: &Run) {
    if let Some(dir) = run.latch.parent() {
        let _ = std::fs::remove_dir_all(dir);
    }
}

/// The case the whole requirement exists for: the policy's control loop
/// has stopped advancing while the process is still alive and still
/// reporting. Nothing inside that process is in a position to notice.
#[test]
fn a_hung_policy_process_is_stopped_by_the_watchdog_and_the_reason_is_named() {
    // A slack frame timeout: the peer keeps publishing, so the only
    // deadline that can fire is the tick one.
    let run = watch("hung", "hang", &[], "400", "40", "400");
    assert_eq!(
        run.code(),
        Some(EXIT_SAFE_STATE),
        "stderr: {}",
        run.stderr()
    );
    let stderr = run.stderr();
    assert!(
        stderr.contains("control tick frozen"),
        "the diagnostic must name the frozen tick: {stderr}"
    );
    let record = run.latch_record();
    assert!(record.contains("reason = tick-stalled"), "{record}");
    assert!(
        record.contains("interlock = independent-watchdog"),
        "{record}"
    );
    assert!(
        Path::new(&run.heartbeat).exists(),
        "the peer did publish before hanging"
    );
    clean(&run);
}

/// A peer whose loop still runs but far slower than it declared. The
/// watchdog measures the period on its own clock, so a peer that lies
/// about its own time base cannot talk its way out of this.
#[test]
fn a_policy_process_ticking_far_slower_than_declared_is_stopped_as_too_slow() {
    let run = watch("slow", "slow", &["--slow-ms", "120"], "400", "400", "25");
    assert_eq!(
        run.code(),
        Some(EXIT_SAFE_STATE),
        "stderr: {}",
        run.stderr()
    );
    let record = run.latch_record();
    // With both timeouts slackened to 400 ms, the 25 ms period limit is
    // the only deadline a 120 ms loop can trip.
    assert!(record.contains("reason = too-slow"), "{record}");
    clean(&run);
}

/// The peer process is gone. It never said it was going, so the watchdog
/// treats even a zero exit status as a disappearance: a policy process
/// that vanishes leaves the robot holding whatever it last commanded.
#[test]
fn a_policy_process_that_dies_outright_is_reported_as_gone_not_as_a_clean_stop() {
    let run = watch("died", "die", &[], "400", "400", "400");
    assert_eq!(
        run.code(),
        Some(EXIT_SAFE_STATE),
        "stderr: {}",
        run.stderr()
    );
    let record = run.latch_record();
    assert!(record.contains("reason = peer-gone"), "{record}");
    let stderr = run.stderr();
    assert!(
        stderr.contains("while still reporting as running"),
        "{stderr}"
    );
    clean(&run);
}

/// The peer keeps ticking but its reporter stops. From outside, a process
/// whose frames stop is indistinguishable from one that is gone, and it
/// is treated the same way.
#[test]
fn a_policy_process_that_stops_reporting_is_stopped_even_though_its_loop_is_healthy() {
    // A slack tick timeout: the loop behind the silence is healthy, and
    // what is under test is that silence alone stops the robot.
    let run = watch("silent", "stop-publishing", &[], "40", "400", "400");
    assert_eq!(
        run.code(),
        Some(EXIT_SAFE_STATE),
        "stderr: {}",
        run.stderr()
    );
    let record = run.latch_record();
    assert!(record.contains("reason = silent"), "{record}");
    clean(&run);
}

/// An announced stop is not a fault: no latch is written and the watchdog
/// exits zero. Without this the watchdog would be unusable — every
/// orderly shutdown would demand a safe state — and the distinction is
/// the peer's own announcement, which it can only make while it is still
/// running.
#[test]
fn a_policy_process_that_announces_its_shutdown_leaves_no_safe_state_demand() {
    let run = watch("clean", "shutdown", &[], "400", "400", "400");
    assert_eq!(run.code(), Some(0), "stderr: {}", run.stderr());
    assert!(
        !run.latch.exists(),
        "an orderly shutdown must not latch a safe-state demand"
    );
    let stderr = run.stderr();
    assert!(stderr.contains("announced its shutdown"), "{stderr}");
    clean(&run);
}

/// The watchdog refuses an unconfigured deadline rather than choosing
/// one, and refuses a poll period too slow to detect the timeout it was
/// given.
#[test]
fn the_watchdog_refuses_a_missing_or_unusable_configuration_by_name() {
    let dir = scratch("usage");
    let missing = Command::new(env!("CARGO_BIN_EXE_robot-watchdog"))
        .args([
            "--heartbeat",
            &dir.join("heartbeat").display().to_string(),
            "--latch",
            &dir.join("latch").display().to_string(),
            "--poll-ms",
            "10",
            "--",
            env!("CARGO_BIN_EXE_liveness-peer"),
        ])
        .output()
        .expect("the watchdog binary runs");
    assert_eq!(missing.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&missing.stderr).into_owned();
    assert!(
        stderr.contains("--frame-timeout-ms is required"),
        "{stderr}"
    );

    let slow = Command::new(env!("CARGO_BIN_EXE_robot-watchdog"))
        .args([
            "--heartbeat",
            &dir.join("heartbeat").display().to_string(),
            "--latch",
            &dir.join("latch").display().to_string(),
            "--frame-timeout-ms",
            "40",
            "--tick-timeout-ms",
            "40",
            "--max-tick-period-ms",
            "25",
            "--poll-ms",
            "40",
            "--",
            env!("CARGO_BIN_EXE_liveness-peer"),
        ])
        .output()
        .expect("the watchdog binary runs");
    assert_eq!(slow.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&slow.stderr).into_owned();
    assert!(stderr.contains("is not shorter than"), "{stderr}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A policy process that never starts reporting at all — a bad path, a
/// crash before the first frame, a build without the publisher wired —
/// does not get to move the robot while nobody is watching.
#[test]
fn a_peer_that_never_reports_is_refused_rather_than_waited_for_forever() {
    let dir = scratch("never");
    let output = Command::new(env!("CARGO_BIN_EXE_robot-watchdog"))
        .args([
            "--heartbeat",
            &dir.join("heartbeat").display().to_string(),
            "--latch",
            &dir.join("latch").display().to_string(),
            "--frame-timeout-ms",
            "40",
            "--tick-timeout-ms",
            "40",
            "--max-tick-period-ms",
            "25",
            "--poll-ms",
            "10",
            "--",
            env!("CARGO_BIN_EXE_liveness-peer"),
            "--heartbeat",
            &dir.join("elsewhere").display().to_string(),
            "--publish-ms",
            "5",
            "--tick-ms",
            "5",
            "--ticks",
            "10000",
            "--then",
            "hang",
        ])
        .output()
        .expect("the watchdog binary runs");
    assert_eq!(output.status.code(), Some(EXIT_SAFE_STATE));
    let record = std::fs::read_to_string(dir.join("latch")).unwrap_or_default();
    assert!(record.contains("reason = never-started"), "{record}");
    let _ = std::fs::remove_dir_all(&dir);
}
