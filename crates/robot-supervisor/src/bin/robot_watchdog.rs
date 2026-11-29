//! `robot-watchdog`: the watchdog outside the policy process, required by
//! SPECS.md Section 5 ("a watchdog independent of the policy process"),
//! Section 12.2's "Uncommanded motion" row ("watchdog outside the policy
//! process") and Section 4's interlock list for
//! `hw-freestanding-noncontact` and `hw-contact`.
//!
//! It runs the policy as its *child*, so its own scheduling, address
//! space and fault domain are separate from the thing it watches, and so
//! it can end that child when a deadline passes. Every deadline is
//! measured on this process's own monotonic clock
//! (`robot_types::time::HostClock`); the peer's own stamps are validated,
//! never trusted as this process's time base.
//!
//! What it can do on expiry is the honest limit of this layer: it writes
//! a safe-state demand to the latch file for the hardware bridge to read,
//! and it kills the policy process so that nothing further is commanded.
//! It does **not** hold a transmit-disable line, verify a readback, or
//! open an emergency-stop circuit — that is `robot-hardware` plus
//! firmware, and the firmware-side command expiry of
//! `FirmwareContract::watchdog_timeout` is the only layer that remains
//! correct when this whole host disappears. None of it exists yet, and
//! nothing here has run against hardware.
//!
//! Usage:
//!
//! ```text
//! robot-watchdog --heartbeat <path> --latch <path>
//!                --frame-timeout-ms <n> --tick-timeout-ms <n>
//!                --max-tick-period-ms <n> --poll-ms <n>
//!                [--ack <path>] [--mode <mode-id>]
//!                -- <policy-command> [args...]
//! ```
//!
//! Exit codes: 0, the policy announced a shutdown and exited; 17, a
//! deadline passed and the safe state was demanded; 2, the watchdog could
//! not be configured or could not start the policy.

use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::process::{Child, Command, ExitCode};

use robot_supervisor::watchdog::{
    ArmedWatchdog, Expiry, LatchFile, LivenessFrame, PeerState, SafeStateSink, Sample, Verdict,
    WatchdogLimits, WatchdogMonitor, FRAME_LEN,
};
use robot_types::mode::OperatingMode;
use robot_types::time::{Duration, HostClock, MonotonicClock};

/// A deadline passed and the safe state was demanded.
const EXIT_SAFE_STATE: u8 = 17;
/// The watchdog could not be configured or could not start the policy.
const EXIT_USAGE: u8 = 2;

struct Options {
    heartbeat: PathBuf,
    ack: Option<PathBuf>,
    latch: PathBuf,
    limits: WatchdogLimits,
    armed_for: Option<OperatingMode>,
    command: Vec<String>,
}

/// Parses the arguments, refusing a missing or unreadable one by name.
///
/// Nothing is defaulted: every deadline this process enforces is a safety
/// number, and a watchdog that silently chose one would be a watchdog
/// nobody configured.
fn parse(args: impl Iterator<Item = String>) -> Result<Options, String> {
    let args: Vec<String> = args.collect();
    let mut heartbeat = None;
    let mut ack = None;
    let mut latch = None;
    let mut frame_timeout = None;
    let mut tick_timeout = None;
    let mut max_tick_period = None;
    let mut poll_period = None;
    let mut armed_for = None;
    let mut command = Vec::new();

    let mut index = 0;
    while index < args.len() {
        let arg = args[index].clone();
        index += 1;
        let value = |index: &mut usize| -> Result<String, String> {
            let value = args
                .get(*index)
                .cloned()
                .ok_or_else(|| format!("{arg} needs a value"))?;
            *index += 1;
            Ok(value)
        };
        match arg.as_str() {
            "--heartbeat" => heartbeat = Some(PathBuf::from(value(&mut index)?)),
            "--ack" => ack = Some(PathBuf::from(value(&mut index)?)),
            "--latch" => latch = Some(PathBuf::from(value(&mut index)?)),
            "--frame-timeout-ms" => frame_timeout = Some(millis(&value(&mut index)?, &arg)?),
            "--tick-timeout-ms" => tick_timeout = Some(millis(&value(&mut index)?, &arg)?),
            "--max-tick-period-ms" => max_tick_period = Some(millis(&value(&mut index)?, &arg)?),
            "--poll-ms" => poll_period = Some(millis(&value(&mut index)?, &arg)?),
            "--mode" => {
                let text = value(&mut index)?;
                armed_for = Some(
                    OperatingMode::parse(&text)
                        .ok_or_else(|| format!("--mode names no operating mode: {text}"))?,
                );
            }
            "--" => {
                command.extend_from_slice(&args[index..]);
                break;
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }

    let required = |name: &str, value: Option<PathBuf>| -> Result<PathBuf, String> {
        value.ok_or_else(|| format!("{name} is required"))
    };
    let required_duration = |name: &str, value: Option<Duration>| -> Result<Duration, String> {
        value.ok_or_else(|| format!("{name} is required"))
    };
    let limits = WatchdogLimits {
        frame_timeout: required_duration("--frame-timeout-ms", frame_timeout)?,
        tick_timeout: required_duration("--tick-timeout-ms", tick_timeout)?,
        max_tick_period: required_duration("--max-tick-period-ms", max_tick_period)?,
        poll_period: required_duration("--poll-ms", poll_period)?,
    }
    .validate()
    .map_err(|error| error.to_string())?;
    if command.is_empty() {
        return Err("the policy command is required after `--`".to_owned());
    }
    Ok(Options {
        heartbeat: required("--heartbeat", heartbeat)?,
        ack,
        latch: required("--latch", latch)?,
        limits,
        armed_for,
        command,
    })
}

fn millis(text: &str, name: &str) -> Result<Duration, String> {
    let value: i64 = text
        .parse()
        .map_err(|_| format!("{name} is not a whole number of milliseconds: {text}"))?;
    Ok(Duration::from_millis(value))
}

fn main() -> ExitCode {
    let options = match parse(std::env::args().skip(1)) {
        Ok(options) => options,
        Err(message) => {
            eprintln!("robot-watchdog: {message}");
            return ExitCode::from(EXIT_USAGE);
        }
    };
    match run(options) {
        Ok(code) => ExitCode::from(code),
        Err(message) => {
            eprintln!("robot-watchdog: {message}");
            ExitCode::from(EXIT_USAGE)
        }
    }
}

fn run(options: Options) -> Result<u8, String> {
    let clock = HostClock::new();
    let mut child = Command::new(&options.command[0])
        .args(&options.command[1..])
        .spawn()
        .map_err(|error| format!("cannot start the policy process: {error}"))?;

    let mut monitor = WatchdogMonitor::new(options.limits, clock.now());
    if let Some(mode) = options.armed_for {
        monitor = monitor.armed_for(mode);
    }
    let mut armed = ArmedWatchdog::new(monitor, LatchFile::new(options.latch.clone()));
    let poll = std::time::Duration::from_nanos(
        u64::try_from(options.limits.poll_period.nanos().max(1)).unwrap_or(1),
    );

    let mut buffer = [0u8; FRAME_LEN];
    let mut sequence = 0u64;
    let mut last_accepted = 0u64;

    loop {
        std::thread::sleep(poll);
        let now = clock.now();

        let read = read_heartbeat(&options.heartbeat, &mut buffer);
        let sample = match read {
            Some(filled) if filled == FRAME_LEN => Sample::Frame(&buffer),
            _ => Sample::NoFrame,
        };
        let verdict = armed.poll(now, sample).map_err(|error| error.to_string())?;
        if let Verdict::Live { sequence, .. } = verdict {
            last_accepted = sequence;
        }

        let verdict = match verdict {
            Verdict::Expired(_) | Verdict::StoppedCleanly { .. } => verdict,
            // The peer being gone is only asked about when nothing else
            // has already decided, so that its last frame is read first.
            _ => match child
                .try_wait()
                .map_err(|error| format!("cannot read the policy process's status: {error}"))?
            {
                Some(status) => armed
                    .poll(
                        clock.now(),
                        Sample::PeerExited {
                            code: status.code(),
                        },
                    )
                    .map_err(|error| error.to_string())?,
                None => verdict,
            },
        };

        sequence = sequence.wrapping_add(1);
        if let Some(path) = &options.ack {
            acknowledge(path, sequence, last_accepted, &options, &clock);
        }

        match verdict {
            Verdict::Starting | Verdict::Live { .. } => {}
            Verdict::StoppedCleanly { tick } => {
                eprintln!(
                    "robot-watchdog: the policy process announced its shutdown and exited after \
                     tick {tick}"
                );
                return Ok(0);
            }
            Verdict::Expired(expiry) => {
                report(&expiry, &armed, &options);
                stop_child(&mut child);
                return Ok(EXIT_SAFE_STATE);
            }
        }
    }
}

fn report<S: SafeStateSink>(expiry: &Expiry, armed: &ArmedWatchdog<S>, options: &Options) {
    eprintln!("robot-watchdog: safe state demanded: {expiry}");
    eprintln!("robot-watchdog: reason id {}", expiry.id());
    eprintln!("robot-watchdog: latch {}", options.latch.display());
    eprintln!(
        "robot-watchdog: assertion reaches: {}",
        armed.sink().describe()
    );
    eprintln!(
        "robot-watchdog: the firmware-side command expiry of the robot profile is the layer that \
         holds when this host is gone; this process cannot assert it"
    );
}

/// Ends the policy process. The watchdog is its parent, which is what
/// makes this possible without any platform-specific signalling: a
/// policy process that is gone commands nothing further, and the
/// firmware's command expiry is what releases the last command it sent.
fn stop_child(child: &mut Child) {
    if let Err(error) = child.kill() {
        eprintln!("robot-watchdog: cannot stop the policy process: {error}");
    }
    match child.wait() {
        Ok(status) => eprintln!("robot-watchdog: policy process ended: {status}"),
        Err(error) => eprintln!("robot-watchdog: cannot reap the policy process: {error}"),
    }
}

/// Reads the heartbeat file, treating every failure as "nothing readable
/// yet": absence, a short file and a permission error all age out against
/// the frame timeout rather than ending the watchdog.
fn read_heartbeat(path: &std::path::Path, buffer: &mut [u8; FRAME_LEN]) -> Option<usize> {
    let mut file = std::fs::File::open(path).ok()?;
    file.seek(SeekFrom::Start(0)).ok()?;
    let mut filled = 0;
    while filled < FRAME_LEN {
        match file.read(&mut buffer[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return None,
        }
    }
    Some(filled)
}

/// Writes the acknowledgement the policy process reads back, so that the
/// control loop can tell whether anything is watching it. A failure is
/// reported and otherwise ignored: the watchdog's own job does not depend
/// on it, and the peer treats a stale acknowledgement exactly as it
/// treats none.
fn acknowledge(
    path: &std::path::Path,
    sequence: u64,
    acknowledged: u64,
    options: &Options,
    clock: &HostClock,
) {
    let frame = LivenessFrame {
        sequence,
        tick: 0,
        stamp_nanos: clock.now().nanos(),
        mode: options.armed_for.unwrap_or(OperatingMode::OfflineReplay),
        state: PeerState::Running,
        acknowledged,
    };
    let write = || -> std::io::Result<()> {
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(path)?;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&frame.encode_ack())?;
        file.flush()
    };
    if let Err(error) = write() {
        eprintln!(
            "robot-watchdog: cannot write the acknowledgement to {}: {error}",
            path.display()
        );
    }
}
