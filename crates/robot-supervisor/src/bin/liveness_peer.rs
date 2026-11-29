//! `liveness-peer`: a synthetic policy process for the watchdog.
//!
//! It holds a `robot_supervisor::watchdog::LivenessState`, kicks it from a
//! loop at a declared period, publishes it from a
//! `LivenessPublisher` thread, and then — on command — fails in one of the
//! ways a real policy process can fail. It computes nothing and commands
//! nothing: it exists so that `robot-watchdog` can be driven against a
//! hung, slow, silent or dead peer in a test, and so that an operator can
//! verify a watchdog deployment against a known-good peer before a robot
//! is involved.
//!
//! Usage:
//!
//! ```text
//! liveness-peer --heartbeat <path> [--ack <path>] --publish-ms <n>
//!               --tick-ms <n> --ticks <n> --mode <mode-id>
//!               --then hang|slow|die|shutdown|stop-publishing
//!               [--slow-ms <n>]
//! ```
//!
//! `--then` is what the peer does after `--ticks` ticks:
//!
//! - `hang`: stops kicking and sleeps forever. The publisher thread keeps
//!   writing frames, so the frames stay fresh while the tick counter
//!   freezes — the case a thread-based watchdog inside this process would
//!   be least likely to catch.
//! - `slow`: keeps ticking at `--slow-ms` instead of `--tick-ms`.
//! - `die`: exits immediately without announcing anything.
//! - `shutdown`: announces an orderly shutdown, publishes it, and exits.
//! - `stop-publishing`: stops the publisher thread but keeps ticking, so
//!   frames stop arriving while the loop is healthy.

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use robot_supervisor::watchdog::{LivenessPublisher, LivenessState};
use robot_types::mode::OperatingMode;
use robot_types::time::{Duration, HostClock, MonotonicClock};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Then {
    Hang,
    Slow,
    Die,
    Shutdown,
    StopPublishing,
}

impl Then {
    fn parse(text: &str) -> Option<Self> {
        match text {
            "hang" => Some(Self::Hang),
            "slow" => Some(Self::Slow),
            "die" => Some(Self::Die),
            "shutdown" => Some(Self::Shutdown),
            "stop-publishing" => Some(Self::StopPublishing),
            _ => None,
        }
    }
}

struct Options {
    heartbeat: PathBuf,
    ack: Option<PathBuf>,
    publish: Duration,
    tick: Duration,
    slow: Duration,
    ticks: u64,
    mode: OperatingMode,
    then: Then,
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => ExitCode::from(code),
        Err(message) => {
            eprintln!("liveness-peer: {message}");
            ExitCode::from(2)
        }
    }
}

fn parse() -> Result<Options, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut heartbeat = None;
    let mut ack = None;
    let mut publish = None;
    let mut tick = None;
    let mut slow = None;
    let mut ticks = None;
    let mut mode = OperatingMode::HwFreestandingNoncontact;
    let mut then = None;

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
            "--publish-ms" => publish = Some(millis(&value(&mut index)?, &arg)?),
            "--tick-ms" => tick = Some(millis(&value(&mut index)?, &arg)?),
            "--slow-ms" => slow = Some(millis(&value(&mut index)?, &arg)?),
            "--ticks" => {
                let text = value(&mut index)?;
                ticks = Some(
                    text.parse::<u64>()
                        .map_err(|_| format!("--ticks is not a whole number: {text}"))?,
                );
            }
            "--mode" => {
                let text = value(&mut index)?;
                mode = OperatingMode::parse(&text)
                    .ok_or_else(|| format!("--mode names no operating mode: {text}"))?;
            }
            "--then" => {
                let text = value(&mut index)?;
                then = Some(Then::parse(&text).ok_or_else(|| {
                    format!(
                        "--then is not one of hang, slow, die, shutdown, stop-publishing: {text}"
                    )
                })?);
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(Options {
        heartbeat: heartbeat.ok_or("--heartbeat is required")?,
        ack,
        publish: publish.ok_or("--publish-ms is required")?,
        tick: tick.ok_or("--tick-ms is required")?,
        slow: slow.unwrap_or(Duration::from_millis(200)),
        ticks: ticks.ok_or("--ticks is required")?,
        mode,
        then: then.ok_or("--then is required")?,
    })
}

fn millis(text: &str, name: &str) -> Result<Duration, String> {
    let value: i64 = text
        .parse()
        .map_err(|_| format!("{name} is not a whole number of milliseconds: {text}"))?;
    Ok(Duration::from_millis(value))
}

fn sleep(duration: Duration) {
    std::thread::sleep(std::time::Duration::from_nanos(
        u64::try_from(duration.nanos().max(0)).unwrap_or(0),
    ));
}

fn run() -> Result<u8, String> {
    let options = parse()?;
    let clock = HostClock::new();
    let state = Arc::new(LivenessState::new(clock.id()));
    let mut publisher = LivenessPublisher::open(Arc::clone(&state), &options.heartbeat)
        .map_err(|error| error.to_string())?;
    if let Some(path) = &options.ack {
        publisher = publisher
            .with_acknowledgements(path)
            .map_err(|error| error.to_string())?;
    }
    let mut thread = Some(publisher.spawn(options.publish, clock.clone()));

    let mut tick = 0u64;
    while tick < options.ticks {
        tick += 1;
        state.kick(clock.now(), tick, options.mode);
        sleep(options.tick);
    }

    match options.then {
        Then::Hang => {
            // The loop is gone; the reporter is not. Nothing advances the
            // tick counter from here, and only something outside this
            // process can notice.
            loop {
                sleep(Duration::from_millis(50));
            }
        }
        Then::Slow => loop {
            tick += 1;
            state.kick(clock.now(), tick, options.mode);
            sleep(options.slow);
        },
        Then::Die => {
            // No announcement, no final frame: the process is simply
            // gone, as it would be on a panic or an operating-system
            // kill.
            std::process::exit(0);
        }
        Then::Shutdown => {
            state.announce_shutdown();
            // Long enough for the publisher to write the announcement
            // before the process ends.
            sleep(options.publish.saturating_mul(3));
            if let Some(thread) = thread.take() {
                thread.stop();
            }
            Ok(0)
        }
        Then::StopPublishing => {
            if let Some(thread) = thread.take() {
                thread.stop();
            }
            loop {
                tick += 1;
                state.kick(clock.now(), tick, options.mode);
                sleep(options.tick);
            }
        }
    }
}
