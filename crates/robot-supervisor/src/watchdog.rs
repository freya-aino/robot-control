//! The watchdog that runs outside the policy process, and the liveness
//! protocol it watches.
//!
//! SPECS.md Section 5: "Use monotonic timestamps, fixed-capacity queues,
//! explicit freshness limits, CPU affinity and scheduling configuration
//! where available, and a watchdog independent of the policy process."
//! SPECS.md Section 12.2, row "Uncommanded motion": the controls are
//! "Command expiry counters, independent watchdog, transmit-disable
//! readback" and the mitigation is "Short command expiry in firmware;
//! watchdog outside the policy process; mode asserted every tick".
//! SPECS.md Section 4 lists [`Interlock::IndependentWatchdog`] among the
//! interlocks `hw-freestanding-noncontact` and `hw-contact` require.
//!
//! # What is independent here, and what is not
//!
//! There are three candidate layers, and only one of them is in this
//! module:
//!
//! 1. A thread inside the policy process. **Not independent**: it shares
//!    an address space, an allocator and a fault domain with the thing it
//!    is watching. Nothing here is such a thread, and
//!    [`LivenessPublisher`] — which *is* a thread in the policy process —
//!    is deliberately only the *reporter*; it can never assert a safe
//!    state, and a watchdog that only ever saw the publisher's frames
//!    still stops the robot when the control loop freezes, because the
//!    tick counter the loop advances is carried in the frame.
//! 2. A separate host process. **What this module implements**: the
//!    `robot-watchdog` binary polls on its own clock and its own
//!    scheduling, holds the policy process as its *child* so it can end
//!    it, and asserts a safe state through [`SafeStateSink`] on timeout.
//!    It survives a policy process that hangs, stops reporting, reports
//!    frozen ticks, or exits.
//! 3. Firmware-side command expiry, and an emergency stop wired
//!    independently of the host. **Absent.** It lives behind
//!    `robot_model::profile::FirmwareContract::watchdog_timeout`, and it
//!    is the only layer that is still correct when the whole host
//!    disappears. Nothing in this workspace has ever run against
//!    hardware, so the firmware half of the requirement is not satisfied
//!    by this module and is not claimed to be.
//!
//! # The protocol
//!
//! The policy process holds a [`LivenessState`]: three atomics the
//! control tick writes with [`LivenessState::kick`] (no syscall, no
//! allocation, no lock — SPECS.md Section 5 forbids file reads, blocking
//! and allocation on the control path). A [`LivenessPublisher`] thread,
//! off that path, encodes the state into a fixed 48-byte
//! [`LivenessFrame`] and writes it to a file the watchdog process reads;
//! the same thread reads the watchdog's acknowledgement frame back and
//! records it, so the control loop can tell whether anything is actually
//! watching it (see [`LivenessState::ack_age`]).
//!
//! Every deadline in [`WatchdogMonitor`] is measured on the watchdog's
//! *own* monotonic clock. The peer's stamps are never subtracted from the
//! watchdog's: two `HostClock`s in two processes have unrelated origins
//! (`robot_types::time::HostClock` captures its own at construction), so
//! a cross-process difference would be meaningless. The peer's stamp and
//! tick counter are treated as data to validate — they must not go
//! backwards — and the watchdog's own clock decides when something is
//! late.

use core::fmt;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;

use robot_types::mode::{Interlock, OperatingMode};
use robot_types::time::{ClockId, Duration, MonotonicClock, Timestamp};

/// The length of every frame of this protocol, in bytes.
pub const FRAME_LEN: usize = 48;

/// The magic prefix of a frame: "robot watchdog, revision 1".
const MAGIC: [u8; 4] = *b"RWD1";

const KIND_LIVENESS: u8 = 1;
const KIND_ACK: u8 = 2;

const STATE_RUNNING: u8 = 0;
const STATE_SHUTTING_DOWN: u8 = 1;

/// What the policy process says it is doing.
///
/// The distinction exists so that an *orderly* stop is not reported as a
/// fault: a peer that announces [`PeerState::ShuttingDown`] and then exits
/// has done what it said, while a peer that exits while still claiming to
/// run has disappeared and the safe state is asserted.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PeerState {
    /// Running and expecting to be watched.
    Running,
    /// Shutting down on purpose; a subsequent exit is orderly.
    ShuttingDown,
}

impl PeerState {
    const fn code(self) -> u8 {
        match self {
            Self::Running => STATE_RUNNING,
            Self::ShuttingDown => STATE_SHUTTING_DOWN,
        }
    }

    const fn from_code(code: u8) -> Option<Self> {
        match code {
            STATE_RUNNING => Some(Self::Running),
            STATE_SHUTTING_DOWN => Some(Self::ShuttingDown),
            _ => None,
        }
    }

    /// The canonical identifier used in records.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::ShuttingDown => "shutting-down",
        }
    }
}

/// One frame of the liveness protocol, in either direction.
///
/// Fixed width, self-describing and checksummed, because the reader may
/// read it while the writer is part-way through writing it: a torn read
/// fails the checksum and is named as such rather than being interpreted.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LivenessFrame {
    /// Monotonically increasing frame counter of the *writer*.
    pub sequence: u64,
    /// The control loop's tick counter at the moment it last kicked.
    pub tick: u64,
    /// The writer's own monotonic reading, in nanoseconds on its own
    /// clock. Comparable only against other readings of the same clock.
    pub stamp_nanos: i64,
    /// The mode the policy process asserts it is running in (SPECS.md
    /// Section 12.2: "mode asserted every tick").
    pub mode: OperatingMode,
    /// Whether the peer is running or stopping on purpose.
    pub state: PeerState,
    /// In an acknowledgement frame, the peer `sequence` the watchdog last
    /// accepted; zero in a liveness frame.
    pub acknowledged: u64,
}

/// Why a frame could not be read.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FrameError {
    /// Fewer bytes than a frame.
    TooShort {
        /// Bytes available.
        found: usize,
        /// Bytes a frame needs.
        expected: usize,
    },
    /// The magic prefix did not match; this is not a frame of this
    /// protocol.
    BadMagic {
        /// The four bytes found.
        found: [u8; 4],
    },
    /// A frame of the wrong direction.
    WrongKind {
        /// The kind byte found.
        found: u8,
        /// The kind byte expected.
        expected: u8,
    },
    /// The checksum did not match: a torn or corrupted frame.
    ChecksumMismatch {
        /// Checksum carried by the frame.
        found: u64,
        /// Checksum computed over its bytes.
        expected: u64,
    },
    /// The mode code names no mode this build knows.
    UnknownMode {
        /// The code found.
        code: u8,
    },
    /// The peer-state code names no state this build knows.
    UnknownPeerState {
        /// The code found.
        code: u8,
    },
}

impl fmt::Display for FrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort { found, expected } => {
                write!(f, "liveness frame is {found} bytes, needs {expected}")
            }
            Self::BadMagic { found } => {
                write!(f, "not a liveness frame: magic {found:?}")
            }
            Self::WrongKind { found, expected } => {
                write!(f, "liveness frame kind {found}, expected {expected}")
            }
            Self::ChecksumMismatch { found, expected } => write!(
                f,
                "liveness frame checksum {found:#x} does not match {expected:#x} over its bytes \
                 (torn or corrupted frame)"
            ),
            Self::UnknownMode { code } => {
                write!(f, "liveness frame names unknown mode code {code}")
            }
            Self::UnknownPeerState { code } => {
                write!(f, "liveness frame names unknown peer state code {code}")
            }
        }
    }
}

impl core::error::Error for FrameError {}

/// FNV-1a over a frame's payload. Not a security property: this guards
/// against a torn read of a file being written concurrently, which is the
/// failure mode this protocol actually has.
fn checksum(payload: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in payload {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

impl LivenessFrame {
    fn encode_kind(&self, kind: u8) -> [u8; FRAME_LEN] {
        let mut bytes = [0u8; FRAME_LEN];
        bytes[0..4].copy_from_slice(&MAGIC);
        bytes[4] = kind;
        bytes[5] = self.state.code();
        bytes[6] = mode_code(self.mode);
        bytes[8..16].copy_from_slice(&self.sequence.to_le_bytes());
        bytes[16..24].copy_from_slice(&self.tick.to_le_bytes());
        bytes[24..32].copy_from_slice(&self.stamp_nanos.to_le_bytes());
        bytes[32..40].copy_from_slice(&self.acknowledged.to_le_bytes());
        let sum = checksum(&bytes[0..40]);
        bytes[40..48].copy_from_slice(&sum.to_le_bytes());
        bytes
    }

    /// Encodes a liveness frame: policy process to watchdog.
    #[must_use]
    pub fn encode(&self) -> [u8; FRAME_LEN] {
        self.encode_kind(KIND_LIVENESS)
    }

    /// Encodes an acknowledgement frame: watchdog to policy process.
    #[must_use]
    pub fn encode_ack(&self) -> [u8; FRAME_LEN] {
        self.encode_kind(KIND_ACK)
    }

    /// Decodes a liveness frame, refusing anything that is not one.
    pub fn decode(bytes: &[u8]) -> Result<Self, FrameError> {
        Self::decode_kind(bytes, KIND_LIVENESS)
    }

    /// Decodes an acknowledgement frame.
    pub fn decode_ack(bytes: &[u8]) -> Result<Self, FrameError> {
        Self::decode_kind(bytes, KIND_ACK)
    }

    fn decode_kind(bytes: &[u8], expected: u8) -> Result<Self, FrameError> {
        if bytes.len() < FRAME_LEN {
            return Err(FrameError::TooShort {
                found: bytes.len(),
                expected: FRAME_LEN,
            });
        }
        let bytes = &bytes[0..FRAME_LEN];
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&bytes[0..4]);
        if magic != MAGIC {
            return Err(FrameError::BadMagic { found: magic });
        }
        if bytes[4] != expected {
            return Err(FrameError::WrongKind {
                found: bytes[4],
                expected,
            });
        }
        let found = u64::from_le_bytes(array8(&bytes[40..48]));
        let computed = checksum(&bytes[0..40]);
        if found != computed {
            return Err(FrameError::ChecksumMismatch {
                found,
                expected: computed,
            });
        }
        let state = PeerState::from_code(bytes[5])
            .ok_or(FrameError::UnknownPeerState { code: bytes[5] })?;
        let mode = mode_from_code(bytes[6]).ok_or(FrameError::UnknownMode { code: bytes[6] })?;
        Ok(Self {
            sequence: u64::from_le_bytes(array8(&bytes[8..16])),
            tick: u64::from_le_bytes(array8(&bytes[16..24])),
            stamp_nanos: i64::from_le_bytes(array8(&bytes[24..32])),
            mode,
            state,
            acknowledged: u64::from_le_bytes(array8(&bytes[32..40])),
        })
    }
}

/// Copies an eight-byte window. The caller has already checked the slice
/// is long enough, and the fixed indices above make that a local fact.
fn array8(slice: &[u8]) -> [u8; 8] {
    let mut out = [0u8; 8];
    out.copy_from_slice(slice);
    out
}

fn mode_code(mode: OperatingMode) -> u8 {
    let index = OperatingMode::ALL
        .iter()
        .position(|m| *m == mode)
        .expect("OperatingMode::ALL is exhaustive");
    u8::try_from(index).expect("seven modes fit in a byte")
}

fn mode_from_code(code: u8) -> Option<OperatingMode> {
    OperatingMode::ALL.get(usize::from(code)).copied()
}

/// The policy process's shared liveness state.
///
/// The control tick's only interaction with the watchdog is
/// [`LivenessState::kick`]: three relaxed atomic stores. No file is
/// touched, nothing is allocated and no lock is taken, which is what
/// SPECS.md Section 5 requires of anything on the control path. The file
/// write happens on the [`LivenessPublisher`] thread.
#[derive(Debug)]
pub struct LivenessState {
    // The clock every reading written here must come from. Two
    // timestamps are only comparable on one clock
    // (`robot_types::time::Timestamp::since` enforces that where it can),
    // and the ages this type computes are plain subtractions on the hot
    // path, so the clock is fixed at construction and readings from
    // another one are refused rather than subtracted.
    clock: ClockId,
    clock_mismatches: AtomicU64,
    tick: AtomicU64,
    stamp_nanos: AtomicI64,
    mode: AtomicU8,
    state: AtomicU8,
    kicked: AtomicBool,
    // The policy process's *own* monotonic reading at the moment the
    // publisher last read a fresh acknowledgement, and the watchdog
    // sequence it carried. Written by the publisher thread, read by the
    // control tick; both readings are on the same clock, so their
    // difference is meaningful.
    ack_nanos: AtomicI64,
    ack_sequence: AtomicU64,
    acked: AtomicBool,
}

impl LivenessState {
    /// A state that has never been kicked, reading `clock`.
    ///
    /// `clock` must be the clock the control loop ticks on, and the
    /// [`LivenessPublisher`] must be given the *same clock value* — a
    /// clone of it, not a freshly constructed one, because
    /// `robot_types::time::HostClock::new` captures its own origin and two
    /// such clocks share an identity without sharing an epoch.
    #[must_use]
    pub fn new(clock: ClockId) -> Self {
        Self {
            clock,
            clock_mismatches: AtomicU64::new(0),
            tick: AtomicU64::new(0),
            stamp_nanos: AtomicI64::new(0),
            mode: AtomicU8::new(mode_code(OperatingMode::OfflineReplay)),
            state: AtomicU8::new(STATE_RUNNING),
            kicked: AtomicBool::new(false),
            ack_nanos: AtomicI64::new(0),
            ack_sequence: AtomicU64::new(0),
            acked: AtomicBool::new(false),
        }
    }

    /// The clock this state's readings must come from.
    #[must_use]
    pub fn clock(&self) -> ClockId {
        self.clock
    }

    /// Readings offered from the wrong clock and therefore not stored.
    ///
    /// A control tick cannot return an error to anybody, so a reading from
    /// the wrong clock is counted here instead of being subtracted from
    /// readings it is not comparable with. A caller qualifying a loop
    /// should assert this is zero.
    #[must_use]
    pub fn clock_mismatches(&self) -> u64 {
        self.clock_mismatches.load(Ordering::Relaxed)
    }

    /// Records that the control loop completed tick `tick` at `now` in
    /// `mode`.
    ///
    /// Called from the control tick. Allocation-free and lock-free: three
    /// stores and a flag. A `now` from another clock still advances the
    /// tick counter — the counter is what liveness is — but its stamp is
    /// not stored and the mismatch is counted.
    pub fn kick(&self, now: Timestamp, tick: u64, mode: OperatingMode) {
        self.tick.store(tick, Ordering::Relaxed);
        if now.clock() == self.clock {
            self.stamp_nanos.store(now.nanos(), Ordering::Relaxed);
        } else {
            self.clock_mismatches.fetch_add(1, Ordering::Relaxed);
        }
        self.mode.store(mode_code(mode), Ordering::Relaxed);
        self.kicked.store(true, Ordering::Release);
    }

    /// Announces an orderly stop, so that the watchdog does not read the
    /// subsequent exit as a disappearance.
    pub fn announce_shutdown(&self) {
        self.state.store(STATE_SHUTTING_DOWN, Ordering::Relaxed);
    }

    /// Whether the control loop has kicked at least once.
    #[must_use]
    pub fn has_kicked(&self) -> bool {
        self.kicked.load(Ordering::Acquire)
    }

    /// The frame the publisher would write, with `sequence`.
    #[must_use]
    pub fn frame(&self, sequence: u64) -> LivenessFrame {
        LivenessFrame {
            sequence,
            tick: self.tick.load(Ordering::Relaxed),
            stamp_nanos: self.stamp_nanos.load(Ordering::Relaxed),
            mode: mode_from_code(self.mode.load(Ordering::Relaxed))
                .unwrap_or(OperatingMode::OfflineReplay),
            state: PeerState::from_code(self.state.load(Ordering::Relaxed))
                .unwrap_or(PeerState::Running),
            acknowledged: 0,
        }
    }

    /// Records an acknowledgement frame read from the watchdog at local
    /// instant `now`.
    ///
    /// Refuses a `now` from another clock by name: the age computed from
    /// it would be a difference of two unrelated epochs, and the interlock
    /// attestation rests on that age.
    pub fn record_ack(&self, now: Timestamp, watchdog_sequence: u64) -> Result<(), ClockMismatch> {
        if now.clock() != self.clock {
            self.clock_mismatches.fetch_add(1, Ordering::Relaxed);
            return Err(ClockMismatch {
                expected: self.clock,
                found: now.clock(),
            });
        }
        self.ack_nanos.store(now.nanos(), Ordering::Relaxed);
        self.ack_sequence
            .store(watchdog_sequence, Ordering::Relaxed);
        self.acked.store(true, Ordering::Release);
        Ok(())
    }

    /// How long ago the watchdog was last heard from, on the policy
    /// process's own clock, or `None` if it has never been heard from.
    ///
    /// This is the control loop's only evidence that a watchdog exists:
    /// writing frames nobody reads is not an interlock. Readable from the
    /// control tick — two atomic loads and a subtraction.
    #[must_use]
    pub fn ack_age(&self, now: Timestamp) -> Option<Duration> {
        // A reading from another clock cannot judge this one's freshness,
        // so the answer is "no usable acknowledgement" — which opens the
        // interlock rather than attesting it on an incomparable number.
        if !self.acked.load(Ordering::Acquire) || now.clock() != self.clock {
            return None;
        }
        Some(Duration::from_nanos(
            now.nanos()
                .saturating_sub(self.ack_nanos.load(Ordering::Relaxed)),
        ))
    }

    /// The watchdog frame counter last acknowledged.
    #[must_use]
    pub fn acknowledged_sequence(&self) -> u64 {
        self.ack_sequence.load(Ordering::Relaxed)
    }
}

/// A reading offered from a clock other than the one a
/// [`LivenessState`] was built for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ClockMismatch {
    /// The clock the state reads.
    pub expected: ClockId,
    /// The clock the reading came from.
    pub found: ClockId,
}

impl fmt::Display for ClockMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "liveness reading is on clock {} but this state reads {}",
            self.found, self.expected
        )
    }
}

impl core::error::Error for ClockMismatch {}

/// Why a publisher could not be opened or could not publish.
#[derive(Debug)]
pub enum PublishError {
    /// The heartbeat or acknowledgement file could not be opened or
    /// written.
    Io {
        /// The path involved.
        path: PathBuf,
        /// What the operating system said.
        source: std::io::Error,
    },
    /// An acknowledgement file existed but did not contain a usable
    /// acknowledgement frame.
    Ack {
        /// The path involved.
        path: PathBuf,
        /// Why the frame was refused.
        source: FrameError,
    },
    /// The publisher was given a clock the state does not read, so the
    /// acknowledgement's age would be meaningless.
    Clock(ClockMismatch),
}

impl fmt::Display for PublishError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => {
                write!(f, "liveness file {}: {source}", path.display())
            }
            Self::Ack { path, source } => {
                write!(f, "acknowledgement file {}: {source}", path.display())
            }
            Self::Clock(mismatch) => write!(f, "{mismatch}"),
        }
    }
}

impl core::error::Error for PublishError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Ack { source, .. } => Some(source),
            Self::Clock(mismatch) => Some(mismatch),
        }
    }
}

/// Writes the policy process's liveness frames, and reads the watchdog's
/// acknowledgements back.
///
/// Lives *off* the control path: the control tick only calls
/// [`LivenessState::kick`]. This is a reporter and nothing else — it
/// cannot stop the robot, and a watchdog is not independent because this
/// exists. Its value is that the frame it writes carries the control
/// loop's own tick counter, so a frozen loop inside a healthy process is
/// visible to the watchdog as frames that arrive with a stale tick.
pub struct LivenessPublisher {
    state: Arc<LivenessState>,
    heartbeat_path: PathBuf,
    heartbeat: File,
    ack: Option<(PathBuf, File)>,
    sequence: u64,
    buffer: [u8; FRAME_LEN],
}

impl LivenessPublisher {
    /// Opens (creating) the heartbeat file at `path`.
    pub fn open(state: Arc<LivenessState>, path: &Path) -> Result<Self, PublishError> {
        let heartbeat = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(path)
            .map_err(|source| PublishError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        Ok(Self {
            state,
            heartbeat_path: path.to_path_buf(),
            heartbeat,
            ack: None,
            sequence: 0,
            buffer: [0u8; FRAME_LEN],
        })
    }

    /// Also reads the watchdog's acknowledgement frames from `path`.
    ///
    /// An absent file is not an error here: the watchdog may not have
    /// written its first acknowledgement yet, and
    /// [`LivenessState::ack_age`] reports `None` until it has.
    pub fn with_acknowledgements(mut self, path: &Path) -> Result<Self, PublishError> {
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(path)
            .map_err(|source| PublishError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        self.ack = Some((path.to_path_buf(), file));
        Ok(self)
    }

    /// Writes one frame and reads at most one acknowledgement.
    ///
    /// The clock is the policy process's own, and the acknowledgement's
    /// arrival instant is stamped with it, so the age the control loop
    /// reads is a single-clock difference.
    pub fn publish_once(&mut self, clock: &impl MonotonicClock) -> Result<u64, PublishError> {
        self.sequence = self.sequence.wrapping_add(1);
        let frame = self.state.frame(self.sequence);
        let bytes = frame.encode();
        self.heartbeat
            .seek(SeekFrom::Start(0))
            .and_then(|_| self.heartbeat.write_all(&bytes))
            .and_then(|()| self.heartbeat.flush())
            .map_err(|source| PublishError::Io {
                path: self.heartbeat_path.clone(),
                source,
            })?;
        if let Some((path, file)) = &mut self.ack {
            let read = file
                .seek(SeekFrom::Start(0))
                .and_then(|_| read_frame(file, &mut self.buffer))
                .map_err(|source| PublishError::Io {
                    path: path.clone(),
                    source,
                })?;
            if read == FRAME_LEN {
                match LivenessFrame::decode_ack(&self.buffer) {
                    Ok(ack) => self
                        .state
                        .record_ack(clock.now(), ack.sequence)
                        .map_err(PublishError::Clock)?,
                    // A torn read is expected: the watchdog may be writing
                    // the frame right now. It is not recorded as an
                    // acknowledgement, so a *persistently* unreadable
                    // acknowledgement file ages out exactly like a missing
                    // one and stops the robot.
                    Err(FrameError::ChecksumMismatch { .. }) => {}
                    Err(source) => {
                        return Err(PublishError::Ack {
                            path: path.clone(),
                            source,
                        })
                    }
                }
            }
        }
        Ok(self.sequence)
    }

    /// The frames written so far.
    #[must_use]
    pub fn sequence(&self) -> u64 {
        self.sequence
    }

    /// Runs the publisher on its own thread, writing one frame every
    /// `period`.
    ///
    /// Off the control path by construction: the control tick's only
    /// contact with this is [`LivenessState::kick`]. A failed write is
    /// counted rather than panicking the policy process — the watchdog is
    /// the thing that reacts to frames not arriving, and a reporter that
    /// killed the loop it reports on would be the opposite of a safety
    /// measure. [`PublisherThread::publish_errors`] makes the count
    /// visible so the condition is never silent.
    ///
    /// `clock` must be the *same clock value* the control loop ticks on —
    /// a clone, not a new `HostClock`, which would carry a different
    /// origin. A reading from another clock is refused by
    /// [`LivenessState::record_ack`] and counted in
    /// [`PublisherThread::publish_errors`].
    #[must_use]
    pub fn spawn<C: MonotonicClock + Send + 'static>(
        mut self,
        period: Duration,
        clock: C,
    ) -> PublisherThread {
        let stop = Arc::new(AtomicBool::new(false));
        let errors = Arc::new(AtomicU64::new(0));
        let sleep =
            std::time::Duration::from_nanos(u64::try_from(period.nanos().max(1)).unwrap_or(1));
        let thread_stop = Arc::clone(&stop);
        let thread_errors = Arc::clone(&errors);
        let handle = std::thread::Builder::new()
            .name("liveness-publisher".to_owned())
            .spawn(move || {
                while !thread_stop.load(Ordering::Acquire) {
                    if self.publish_once(&clock).is_err() {
                        thread_errors.fetch_add(1, Ordering::Relaxed);
                    }
                    std::thread::sleep(sleep);
                }
            })
            .ok();
        PublisherThread {
            stop,
            errors,
            handle,
        }
    }
}

/// A running [`LivenessPublisher`] thread.
pub struct PublisherThread {
    stop: Arc<AtomicBool>,
    errors: Arc<AtomicU64>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl PublisherThread {
    /// How many frames failed to be written.
    #[must_use]
    pub fn publish_errors(&self) -> u64 {
        self.errors.load(Ordering::Relaxed)
    }

    /// Whether the thread was started at all. A publisher whose thread
    /// the operating system refused to create reports no liveness, which
    /// the watchdog reads as `NeverStarted`; the caller is told here
    /// rather than left to infer it.
    #[must_use]
    pub fn is_running(&self) -> bool {
        self.handle.is_some()
    }

    /// Stops the thread and waits for it, returning the publish-error
    /// count.
    pub fn stop(mut self) -> u64 {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        self.publish_errors()
    }
}

impl Drop for PublisherThread {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Reads up to one frame, tolerating a short file.
fn read_frame(file: &mut File, buffer: &mut [u8; FRAME_LEN]) -> std::io::Result<usize> {
    let mut filled = 0;
    while filled < FRAME_LEN {
        match file.read(&mut buffer[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(filled)
}

/// The deadlines the watchdog enforces, all on its own clock.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct WatchdogLimits {
    /// How long the watchdog will wait without reading a *new* frame
    /// before asserting the safe state. Covers a dead publisher thread
    /// and a dead process.
    pub frame_timeout: Duration,
    /// How long the watchdog will wait for the peer's *tick counter* to
    /// advance before asserting the safe state. Covers a hung control
    /// loop inside a process whose publisher is still healthy.
    pub tick_timeout: Duration,
    /// The longest mean interval between ticks the watchdog accepts,
    /// measured over the frames it reads. Covers a loop that is running
    /// but far slower than its declared period.
    pub max_tick_period: Duration,
    /// How often the watchdog intends to poll. Recorded here so that the
    /// relationship to the timeouts can be checked rather than assumed.
    pub poll_period: Duration,
}

/// Why a set of limits is not usable.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LimitsError {
    /// A limit was zero or negative.
    NotPositive {
        /// Which limit.
        limit: &'static str,
        /// The value given.
        value: Duration,
    },
    /// The poll period is not short enough to detect the timeout it is
    /// meant to detect.
    PollTooSlow {
        /// The poll period given.
        poll_period: Duration,
        /// The shortest timeout it must detect.
        timeout: Duration,
    },
}

impl fmt::Display for LimitsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotPositive { limit, value } => {
                write!(f, "watchdog {limit} must be positive, got {value}")
            }
            Self::PollTooSlow {
                poll_period,
                timeout,
            } => write!(
                f,
                "watchdog poll period {poll_period} is not shorter than its {timeout} timeout, so \
                 the timeout could be missed"
            ),
        }
    }
}

impl core::error::Error for LimitsError {}

impl WatchdogLimits {
    /// Checks the limits are positive and that the poll period is at most
    /// half the shortest timeout.
    ///
    /// Half, not equal: a watchdog polling exactly at its timeout detects
    /// an expiry one whole period late in the worst case, which doubles
    /// the time the robot keeps the last command.
    pub fn validate(&self) -> Result<Self, LimitsError> {
        for (limit, value) in [
            ("frame-timeout", self.frame_timeout),
            ("tick-timeout", self.tick_timeout),
            ("max-tick-period", self.max_tick_period),
            ("poll-period", self.poll_period),
        ] {
            if !value.is_positive() {
                return Err(LimitsError::NotPositive { limit, value });
            }
        }
        let shortest = self.frame_timeout.min(self.tick_timeout);
        if self.poll_period.saturating_mul(2) > shortest {
            return Err(LimitsError::PollTooSlow {
                poll_period: self.poll_period,
                timeout: shortest,
            });
        }
        Ok(*self)
    }
}

/// What the watchdog observed on one poll.
#[derive(Clone, Copy, Debug)]
pub enum Sample<'a> {
    /// The bytes currently in the heartbeat file.
    Frame(&'a [u8]),
    /// Nothing readable yet: the file is absent or shorter than a frame.
    NoFrame,
    /// The peer process has exited, with this status code if it had one.
    PeerExited {
        /// The exit code, where the platform reported one.
        code: Option<i32>,
    },
}

/// Why the watchdog asserted the safe state.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Expiry {
    /// No first frame arrived within the frame timeout.
    NeverStarted {
        /// How long the watchdog waited.
        waited: Duration,
        /// The limit.
        limit: Duration,
    },
    /// Frames stopped arriving.
    Silent {
        /// The last frame counter seen.
        sequence: u64,
        /// How long since a new frame.
        silent_for: Duration,
        /// The limit.
        limit: Duration,
    },
    /// Frames are arriving, but the control loop's tick counter is not
    /// advancing: a hung loop in a live process.
    TickStalled {
        /// The frozen tick counter.
        tick: u64,
        /// How long it has been frozen.
        stalled_for: Duration,
        /// The limit.
        limit: Duration,
    },
    /// The loop is ticking, but far slower than its declared period.
    TooSlow {
        /// Mean interval per tick over the observed window.
        observed_period: Duration,
        /// The limit.
        limit: Duration,
    },
    /// The peer's tick counter or its own clock went backwards: the
    /// reports are not a monotonic account of a running loop.
    PeerWentBackwards {
        /// What went backwards.
        quantity: &'static str,
        /// The value previously reported.
        previous: i64,
        /// The value now reported.
        received: i64,
    },
    /// The peer's frames could not be read for longer than the frame
    /// timeout.
    Unreadable {
        /// Why the last frame was refused.
        reason: FrameError,
        /// How long nothing readable has arrived.
        silent_for: Duration,
        /// The limit.
        limit: Duration,
    },
    /// The peer process is gone while still claiming to run.
    PeerGone {
        /// Its exit code, where the platform reported one.
        code: Option<i32>,
        /// The last tick counter it reported.
        tick: u64,
    },
    /// The peer asserted a mode whose authority moves hardware while the
    /// watchdog was configured for a different one.
    ModeChanged {
        /// The mode the watchdog was armed for.
        armed_for: OperatingMode,
        /// The mode the peer now asserts.
        asserted: OperatingMode,
    },
}

impl fmt::Display for Expiry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NeverStarted { waited, limit } => write!(
                f,
                "no liveness frame in {waited} (limit {limit}): the policy process never started \
                 reporting"
            ),
            Self::Silent {
                sequence,
                silent_for,
                limit,
            } => write!(
                f,
                "no new liveness frame for {silent_for} (limit {limit}); last frame {sequence}"
            ),
            Self::TickStalled {
                tick,
                stalled_for,
                limit,
            } => write!(
                f,
                "control tick frozen at {tick} for {stalled_for} (limit {limit}): the policy \
                 process is reporting but its loop has hung"
            ),
            Self::TooSlow {
                observed_period,
                limit,
            } => write!(
                f,
                "control loop ticking every {observed_period} on average, slower than its {limit} \
                 limit"
            ),
            Self::PeerWentBackwards {
                quantity,
                previous,
                received,
            } => write!(
                f,
                "policy process reported {quantity} {received} after {previous}: a monotonic \
                 quantity went backwards"
            ),
            Self::Unreadable {
                reason,
                silent_for,
                limit,
            } => write!(
                f,
                "no readable liveness frame for {silent_for} (limit {limit}); last refusal: \
                 {reason}"
            ),
            Self::PeerGone { code, tick } => match code {
                Some(code) => write!(
                    f,
                    "policy process exited with status {code} while still reporting as running \
                     (last tick {tick})"
                ),
                None => write!(
                    f,
                    "policy process exited with no status while still reporting as running (last \
                     tick {tick})"
                ),
            },
            Self::ModeChanged {
                armed_for,
                asserted,
            } => write!(
                f,
                "policy process asserts mode {} but the watchdog was armed for {}",
                asserted.id(),
                armed_for.id()
            ),
        }
    }
}

impl Expiry {
    /// The canonical identifier used in the safe-state demand record.
    #[must_use]
    pub const fn id(&self) -> &'static str {
        match self {
            Self::NeverStarted { .. } => "never-started",
            Self::Silent { .. } => "silent",
            Self::TickStalled { .. } => "tick-stalled",
            Self::TooSlow { .. } => "too-slow",
            Self::PeerWentBackwards { .. } => "peer-went-backwards",
            Self::Unreadable { .. } => "unreadable",
            Self::PeerGone { .. } => "peer-gone",
            Self::ModeChanged { .. } => "mode-changed",
        }
    }
}

/// The watchdog's reading of one poll.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Verdict {
    /// Waiting for the first frame, still inside the frame timeout.
    Starting,
    /// The peer is alive and ticking.
    Live {
        /// Its last frame counter.
        sequence: u64,
        /// Its last tick counter.
        tick: u64,
    },
    /// The peer announced an orderly stop and exited.
    StoppedCleanly {
        /// Its last tick counter.
        tick: u64,
    },
    /// A deadline passed: the safe state is demanded.
    Expired(Expiry),
}

/// The out-of-process watchdog's state machine.
///
/// Deliberately a pure state machine over an injected clock and an
/// injected sample: the process that owns it (the `robot-watchdog`
/// binary) supplies its own scheduling, and the same machine is driven in
/// tests by `robot_types::time::SteppedClock` so that the exact tick a
/// deadline fires on is asserted rather than slept for.
///
/// Once expired it stays expired. A watchdog that recovers on its own
/// after demanding a safe state would un-demand it, and only an operator
/// may do that.
#[derive(Clone, Debug)]
pub struct WatchdogMonitor {
    limits: WatchdogLimits,
    armed_for: Option<OperatingMode>,
    started: Option<Timestamp>,
    // Last accepted frame and when (on the watchdog's clock) it arrived.
    last_sequence: Option<u64>,
    last_frame_at: Option<Timestamp>,
    last_tick: u64,
    last_tick_at: Option<Timestamp>,
    last_peer_nanos: i64,
    last_error: Option<FrameError>,
    // The peer announced an orderly stop in its last fresh frame.
    shutdown: bool,
    expiry: Option<Expiry>,
}

impl WatchdogMonitor {
    /// A monitor that starts waiting for its first frame at `now`.
    #[must_use]
    pub fn new(limits: WatchdogLimits, now: Timestamp) -> Self {
        Self {
            limits,
            armed_for: None,
            started: Some(now),
            last_sequence: None,
            last_frame_at: None,
            last_tick: 0,
            last_tick_at: None,
            last_peer_nanos: i64::MIN,
            last_error: None,
            shutdown: false,
            expiry: None,
        }
    }

    /// Requires the peer to assert `mode` in every frame (SPECS.md
    /// Section 12.2: "mode asserted every tick"). A frame asserting any
    /// other mode is an expiry, not a note.
    #[must_use]
    pub fn armed_for(mut self, mode: OperatingMode) -> Self {
        self.armed_for = Some(mode);
        self
    }

    /// The limits in force.
    #[must_use]
    pub fn limits(&self) -> WatchdogLimits {
        self.limits
    }

    /// The expiry, once one has been reached.
    #[must_use]
    pub fn expiry(&self) -> Option<Expiry> {
        self.expiry
    }

    /// Advances the machine by one poll at `now`.
    pub fn step(&mut self, now: Timestamp, sample: Sample<'_>) -> Verdict {
        if let Some(expiry) = self.expiry {
            return Verdict::Expired(expiry);
        }
        let verdict = self.evaluate(now, sample);
        if let Verdict::Expired(expiry) = verdict {
            self.expiry = Some(expiry);
        }
        verdict
    }

    fn evaluate(&mut self, now: Timestamp, sample: Sample<'_>) -> Verdict {
        match sample {
            Sample::PeerExited { code } => {
                // An orderly stop is one the peer announced in a frame it
                // wrote while it was still running. Anything else is a
                // disappearance, including a zero exit status: a policy
                // process that stops without saying so leaves the robot
                // holding its last command.
                if self.shutdown {
                    Verdict::StoppedCleanly {
                        tick: self.last_tick,
                    }
                } else {
                    Verdict::Expired(Expiry::PeerGone {
                        code,
                        tick: self.last_tick,
                    })
                }
            }
            Sample::NoFrame => self.silence(now),
            Sample::Frame(bytes) => match LivenessFrame::decode(bytes) {
                Ok(frame) => self.accept(now, frame),
                Err(reason) => {
                    self.last_error = Some(reason);
                    self.silence(now)
                }
            },
        }
    }

    /// Nothing new arrived on this poll: has the frame timeout passed?
    fn silence(&mut self, now: Timestamp) -> Verdict {
        let since = self
            .last_frame_at
            .or(self.started)
            .and_then(|then| now.since(then).ok().map(|(age, _)| age))
            .unwrap_or(Duration::ZERO);
        if since > self.limits.frame_timeout {
            return match (self.last_sequence, self.last_error) {
                (_, Some(reason)) => Verdict::Expired(Expiry::Unreadable {
                    reason,
                    silent_for: since,
                    limit: self.limits.frame_timeout,
                }),
                (Some(sequence), None) => Verdict::Expired(Expiry::Silent {
                    sequence,
                    silent_for: since,
                    limit: self.limits.frame_timeout,
                }),
                (None, None) => Verdict::Expired(Expiry::NeverStarted {
                    waited: since,
                    limit: self.limits.frame_timeout,
                }),
            };
        }
        match self.last_sequence {
            None => Verdict::Starting,
            Some(sequence) => self.tick_verdict(now, sequence),
        }
    }

    fn accept(&mut self, now: Timestamp, frame: LivenessFrame) -> Verdict {
        if let Some(armed_for) = self.armed_for {
            if frame.mode != armed_for {
                return Verdict::Expired(Expiry::ModeChanged {
                    armed_for,
                    asserted: frame.mode,
                });
            }
        }
        if let Some(previous) = self.last_sequence {
            if frame.sequence < previous {
                return Verdict::Expired(Expiry::PeerWentBackwards {
                    quantity: "frame sequence",
                    previous: i64::try_from(previous).unwrap_or(i64::MAX),
                    received: i64::try_from(frame.sequence).unwrap_or(i64::MAX),
                });
            }
            // The same frame as last poll is not news. The file still
            // holds a valid frame, but nobody has written one since, so
            // this poll is silence and ages against the frame timeout —
            // otherwise a publisher that died would look alive forever
            // because its last frame is still readable.
            if frame.sequence == previous {
                return self.silence(now);
            }
        }
        if frame.tick < self.last_tick {
            return Verdict::Expired(Expiry::PeerWentBackwards {
                quantity: "control tick",
                previous: i64::try_from(self.last_tick).unwrap_or(i64::MAX),
                received: i64::try_from(frame.tick).unwrap_or(i64::MAX),
            });
        }
        if self.last_peer_nanos != i64::MIN && frame.stamp_nanos < self.last_peer_nanos {
            return Verdict::Expired(Expiry::PeerWentBackwards {
                quantity: "its own monotonic clock",
                previous: self.last_peer_nanos,
                received: frame.stamp_nanos,
            });
        }
        self.last_error = None;
        self.last_sequence = Some(frame.sequence);
        self.last_frame_at = Some(now);
        self.last_peer_nanos = frame.stamp_nanos;
        self.shutdown = frame.state == PeerState::ShuttingDown;

        // The mean interval per tick over this frame's advance. Measured
        // on the watchdog's own clock over the ticks the peer reports, so
        // it needs no agreement between the two processes' clocks.
        let advanced = frame.tick - self.last_tick;
        if advanced > 0 {
            if let Some(previous_at) = self.last_tick_at {
                let elapsed = now
                    .since(previous_at)
                    .ok()
                    .map(|(age, _)| age)
                    .unwrap_or(Duration::ZERO);
                let ticks = i64::try_from(advanced).unwrap_or(i64::MAX).max(1);
                let period = Duration::from_nanos(elapsed.nanos() / ticks);
                if period > self.limits.max_tick_period {
                    return Verdict::Expired(Expiry::TooSlow {
                        observed_period: period,
                        limit: self.limits.max_tick_period,
                    });
                }
            }
        }
        if advanced > 0 || self.last_tick_at.is_none() {
            self.last_tick = frame.tick;
            self.last_tick_at = Some(now);
        }
        self.tick_verdict(now, frame.sequence)
    }

    /// With frames arriving, the remaining question is whether the loop
    /// behind them is still ticking.
    fn tick_verdict(&mut self, now: Timestamp, sequence: u64) -> Verdict {
        let since = self
            .last_tick_at
            .or(self.started)
            .and_then(|then| now.since(then).ok().map(|(age, _)| age))
            .unwrap_or(Duration::ZERO);
        if since > self.limits.tick_timeout {
            return Verdict::Expired(Expiry::TickStalled {
                tick: self.last_tick,
                stalled_for: since,
                limit: self.limits.tick_timeout,
            });
        }
        Verdict::Live {
            sequence,
            tick: self.last_tick,
        }
    }
}

/// A demand that the robot be put into its safe state, with the reason.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SafeStateDemand {
    /// Why.
    pub expiry: Expiry,
    /// The watchdog's own monotonic reading when it decided.
    pub at: Timestamp,
    /// The interlock this demand opens.
    pub interlock: Interlock,
}

impl SafeStateDemand {
    /// The demand for `expiry`, decided at `at`.
    #[must_use]
    pub fn new(expiry: Expiry, at: Timestamp) -> Self {
        Self {
            expiry,
            at,
            interlock: Interlock::IndependentWatchdog,
        }
    }

    /// The record written to the latch, one `key = value` per line.
    ///
    /// Deliberately a flat, fixed set of keys rather than a general
    /// serializer: whatever reads this is a safety path, and a reader for
    /// eight keys is auditable.
    #[must_use]
    pub fn to_record(&self) -> String {
        format!(
            "interlock = {}\nreason = {}\nat-nanos = {}\nclock = {}\ndetail = {}\n",
            self.interlock.id(),
            self.expiry.id(),
            self.at.nanos(),
            self.at.clock(),
            self.expiry
        )
    }
}

/// Why a safe state could not be asserted.
#[derive(Debug)]
pub enum SafeStateError {
    /// The latch could not be written.
    Io {
        /// The path involved.
        path: PathBuf,
        /// What the operating system said.
        source: std::io::Error,
    },
}

impl fmt::Display for SafeStateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => {
                write!(
                    f,
                    "cannot assert safe state through {}: {source}",
                    path.display()
                )
            }
        }
    }
}

impl core::error::Error for SafeStateError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
        }
    }
}

/// Where a safe-state demand goes.
///
/// **This is the seam, and the hardware side of it does not exist yet.**
/// A real assertion is a transmit-disable line held open and a verified
/// readback, plus the firmware command expiry that holds when the host is
/// gone — both of them in `robot-hardware` and in firmware, neither
/// written, and neither testable anywhere but on a robot. The
/// implementation in this module ([`LatchFile`]) records the demand where
/// the hardware bridge can find it and refuses to pretend it did more
/// than that.
pub trait SafeStateSink {
    /// Asserts the safe state. Called at most once per watchdog run.
    fn assert_safe_state(&mut self, demand: &SafeStateDemand) -> Result<(), SafeStateError>;

    /// What this sink actually does, for the diagnostic the watchdog
    /// prints. An operator reading "latch file only" learns something a
    /// reader of "safe state asserted" does not.
    fn describe(&self) -> &'static str;
}

/// Writes the demand to a file, and nothing else.
///
/// The file is written to a sibling temporary path and renamed, so a
/// reader never sees half a record. It is the host-side half of the
/// interlock: it tells whatever holds the transmit-disable line that the
/// watchdog has expired. It does not itself move a relay.
#[derive(Clone, Debug)]
pub struct LatchFile {
    path: PathBuf,
}

impl LatchFile {
    /// A latch at `path`.
    #[must_use]
    pub fn new(path: PathBuf) -> Self {
        Self { path }
    }

    /// The latch path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl SafeStateSink for LatchFile {
    fn assert_safe_state(&mut self, demand: &SafeStateDemand) -> Result<(), SafeStateError> {
        let temporary = self.path.with_extension("partial");
        let write = |path: &Path| -> std::io::Result<()> {
            let mut file = File::create(path)?;
            file.write_all(demand.to_record().as_bytes())?;
            file.flush()
        };
        write(&temporary).map_err(|source| SafeStateError::Io {
            path: temporary.clone(),
            source,
        })?;
        std::fs::rename(&temporary, &self.path).map_err(|source| SafeStateError::Io {
            path: self.path.clone(),
            source,
        })
    }

    fn describe(&self) -> &'static str {
        "latch file written for the hardware bridge; no transmit-disable line is wired"
    }
}

/// A monitor bound to a safe-state sink: the whole watchdog, minus its
/// scheduling and its sampling, which belong to the process that owns it.
pub struct ArmedWatchdog<S: SafeStateSink> {
    monitor: WatchdogMonitor,
    sink: S,
    asserted: Option<SafeStateDemand>,
}

impl<S: SafeStateSink> ArmedWatchdog<S> {
    /// Arms `monitor` against `sink`.
    pub fn new(monitor: WatchdogMonitor, sink: S) -> Self {
        Self {
            monitor,
            sink,
            asserted: None,
        }
    }

    /// Polls once, asserting the safe state the first time a deadline
    /// passes.
    ///
    /// The assertion happens before the verdict is returned, so a caller
    /// that ignores the return value has still stopped the robot.
    pub fn poll(&mut self, now: Timestamp, sample: Sample<'_>) -> Result<Verdict, SafeStateError> {
        let verdict = self.monitor.step(now, sample);
        if let Verdict::Expired(expiry) = verdict {
            if self.asserted.is_none() {
                let demand = SafeStateDemand::new(expiry, now);
                self.sink.assert_safe_state(&demand)?;
                self.asserted = Some(demand);
            }
        }
        Ok(verdict)
    }

    /// The demand asserted, if one was.
    #[must_use]
    pub fn asserted(&self) -> Option<&SafeStateDemand> {
        self.asserted.as_ref()
    }

    /// The sink, for a caller that needs to describe it.
    pub fn sink(&self) -> &S {
        &self.sink
    }

    /// The monitor.
    pub fn monitor(&self) -> &WatchdogMonitor {
        &self.monitor
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use robot_types::time::{ClockId, SteppedClock};

    const MS: i64 = 1_000_000;

    fn at(nanos: i64) -> Timestamp {
        Timestamp::sampling(nanos, ClockId::HostMonotonic)
    }

    fn limits() -> WatchdogLimits {
        WatchdogLimits {
            frame_timeout: Duration::from_millis(100),
            tick_timeout: Duration::from_millis(100),
            max_tick_period: Duration::from_millis(20),
            poll_period: Duration::from_millis(10),
        }
        .validate()
        .expect("fixture limits are valid")
    }

    fn frame(sequence: u64, tick: u64, stamp_nanos: i64) -> LivenessFrame {
        LivenessFrame {
            sequence,
            tick,
            stamp_nanos,
            mode: OperatingMode::HwFreestandingNoncontact,
            state: PeerState::Running,
            acknowledged: 0,
        }
    }

    /// A sink that records instead of acting, for the cases where what is
    /// under test is *that* the demand was made, not where it went.
    #[derive(Default)]
    struct Recorder {
        demands: Vec<SafeStateDemand>,
    }

    impl SafeStateSink for Recorder {
        fn assert_safe_state(&mut self, demand: &SafeStateDemand) -> Result<(), SafeStateError> {
            self.demands.push(demand.clone());
            Ok(())
        }

        fn describe(&self) -> &'static str {
            "test recorder; nothing is asserted anywhere"
        }
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "robot-supervisor-watchdog-{}-{name}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("scratch directory");
        dir
    }

    #[test]
    fn a_frame_round_trips_through_its_encoding() {
        let original = frame(7, 1234, 99 * MS);
        let decoded = LivenessFrame::decode(&original.encode()).unwrap();
        assert_eq!(decoded, original);
        let ack = LivenessFrame {
            acknowledged: 7,
            ..frame(3, 0, 0)
        };
        assert_eq!(LivenessFrame::decode_ack(&ack.encode_ack()).unwrap(), ack);
    }

    #[test]
    fn a_frame_shorter_than_one_frame_is_refused_by_name() {
        let bytes = frame(1, 1, 0).encode();
        assert_eq!(
            LivenessFrame::decode(&bytes[0..FRAME_LEN - 1]),
            Err(FrameError::TooShort {
                found: FRAME_LEN - 1,
                expected: FRAME_LEN
            })
        );
        assert_eq!(
            LivenessFrame::decode(&[0u8; FRAME_LEN]),
            Err(FrameError::BadMagic {
                found: [0, 0, 0, 0]
            })
        );
    }

    #[test]
    fn a_torn_or_corrupted_frame_is_refused_as_a_checksum_mismatch() {
        let mut bytes = frame(5, 11, 3 * MS).encode();
        bytes[16] ^= 0x01;
        assert!(matches!(
            LivenessFrame::decode(&bytes),
            Err(FrameError::ChecksumMismatch { .. })
        ));
    }

    #[test]
    fn an_acknowledgement_is_not_accepted_where_a_liveness_frame_belongs() {
        let bytes = frame(5, 11, 0).encode_ack();
        assert_eq!(
            LivenessFrame::decode(&bytes),
            Err(FrameError::WrongKind {
                found: KIND_ACK,
                expected: KIND_LIVENESS
            })
        );
    }

    /// A mode code this build does not know could be a newer peer. It is
    /// refused by name rather than read as some default mode, because the
    /// watchdog's mode assertion (SPECS.md 12.2) would otherwise pass on a
    /// mode nobody checked.
    #[test]
    fn an_unknown_mode_or_peer_state_code_is_refused_rather_than_defaulted() {
        let mut bytes = frame(1, 1, 0).encode();
        bytes[6] = 42;
        let sum = checksum(&bytes[0..40]);
        bytes[40..48].copy_from_slice(&sum.to_le_bytes());
        assert_eq!(
            LivenessFrame::decode(&bytes),
            Err(FrameError::UnknownMode { code: 42 })
        );

        let mut bytes = frame(1, 1, 0).encode();
        bytes[5] = 9;
        let sum = checksum(&bytes[0..40]);
        bytes[40..48].copy_from_slice(&sum.to_le_bytes());
        assert_eq!(
            LivenessFrame::decode(&bytes),
            Err(FrameError::UnknownPeerState { code: 9 })
        );
    }

    #[test]
    fn limits_must_be_positive_and_polled_at_least_twice_per_timeout() {
        let mut bad = limits();
        bad.tick_timeout = Duration::ZERO;
        assert_eq!(
            bad.validate(),
            Err(LimitsError::NotPositive {
                limit: "tick-timeout",
                value: Duration::ZERO
            })
        );

        let mut slow = limits();
        slow.poll_period = Duration::from_millis(60);
        assert_eq!(
            slow.validate(),
            Err(LimitsError::PollTooSlow {
                poll_period: Duration::from_millis(60),
                timeout: Duration::from_millis(100),
            })
        );
    }

    #[test]
    fn a_peer_that_keeps_ticking_stays_live() {
        let mut clock = SteppedClock::new(0, ClockId::HostMonotonic);
        let mut monitor = WatchdogMonitor::new(limits(), clock.now());
        for i in 1..=50u64 {
            clock.advance(Duration::from_millis(10));
            let stamp = i64::try_from(i).unwrap() * 10 * MS;
            let bytes = frame(i, i, stamp).encode();
            assert_eq!(
                monitor.step(clock.now(), Sample::Frame(&bytes)),
                Verdict::Live {
                    sequence: i,
                    tick: i
                }
            );
        }
        assert_eq!(monitor.expiry(), None);
    }

    /// The hung-policy case: the process is healthy enough to keep
    /// publishing — the publisher thread is off the control path — but the
    /// control loop behind it has stopped advancing its tick counter.
    #[test]
    fn a_hung_peer_that_still_publishes_frames_expires_on_the_tick_timeout() {
        let mut clock = SteppedClock::new(0, ClockId::HostMonotonic);
        let mut monitor = WatchdogMonitor::new(limits(), clock.now());
        clock.advance(Duration::from_millis(10));
        let bytes = frame(1, 100, 10 * MS).encode();
        assert!(matches!(
            monitor.step(clock.now(), Sample::Frame(&bytes)),
            Verdict::Live { .. }
        ));

        let mut sequence = 1;
        let mut verdict = Verdict::Starting;
        for _ in 0..20 {
            clock.advance(Duration::from_millis(10));
            sequence += 1;
            let bytes = frame(sequence, 100, 10 * MS).encode();
            verdict = monitor.step(clock.now(), Sample::Frame(&bytes));
            if matches!(verdict, Verdict::Expired(_)) {
                break;
            }
        }
        match verdict {
            Verdict::Expired(Expiry::TickStalled {
                tick,
                stalled_for,
                limit,
            }) => {
                assert_eq!(tick, 100);
                assert_eq!(limit, Duration::from_millis(100));
                assert!(stalled_for > limit, "{stalled_for} must exceed {limit}");
                assert!(
                    stalled_for <= limit + limits().poll_period,
                    "detected {stalled_for} after the {limit} limit, more than one poll late"
                );
            }
            other => panic!("expected a stalled tick, got {other:?}"),
        }
    }

    #[test]
    fn a_peer_that_stops_publishing_expires_on_the_frame_timeout() {
        let mut clock = SteppedClock::new(0, ClockId::HostMonotonic);
        let mut monitor = WatchdogMonitor::new(limits(), clock.now());
        clock.advance(Duration::from_millis(10));
        let bytes = frame(4, 40, 10 * MS).encode();
        assert!(matches!(
            monitor.step(clock.now(), Sample::Frame(&bytes)),
            Verdict::Live { .. }
        ));

        // The same readable frame forever: nobody is writing it any more.
        let mut verdict = Verdict::Starting;
        for _ in 0..20 {
            clock.advance(Duration::from_millis(10));
            verdict = monitor.step(clock.now(), Sample::Frame(&bytes));
            if matches!(verdict, Verdict::Expired(_)) {
                break;
            }
        }
        match verdict {
            Verdict::Expired(Expiry::Silent {
                sequence,
                silent_for,
                limit,
            }) => {
                assert_eq!(sequence, 4);
                assert!(silent_for > limit);
            }
            other => panic!("expected silence, got {other:?}"),
        }
    }

    #[test]
    fn a_peer_that_never_reports_at_all_expires_as_never_started() {
        let mut clock = SteppedClock::new(0, ClockId::HostMonotonic);
        let mut monitor = WatchdogMonitor::new(limits(), clock.now());
        let mut verdict = Verdict::Starting;
        for _ in 0..20 {
            clock.advance(Duration::from_millis(10));
            verdict = monitor.step(clock.now(), Sample::NoFrame);
            if matches!(verdict, Verdict::Expired(_)) {
                break;
            }
        }
        assert!(
            matches!(verdict, Verdict::Expired(Expiry::NeverStarted { .. })),
            "{verdict:?}"
        );
    }

    #[test]
    fn a_peer_that_dies_while_claiming_to_run_expires_as_gone() {
        let mut clock = SteppedClock::new(0, ClockId::HostMonotonic);
        let mut monitor = WatchdogMonitor::new(limits(), clock.now());
        clock.advance(Duration::from_millis(10));
        let bytes = frame(1, 17, 10 * MS).encode();
        monitor.step(clock.now(), Sample::Frame(&bytes));
        clock.advance(Duration::from_millis(5));
        assert_eq!(
            monitor.step(clock.now(), Sample::PeerExited { code: Some(0) }),
            Verdict::Expired(Expiry::PeerGone {
                code: Some(0),
                tick: 17
            }),
            "a zero exit status is still a disappearance when the peer never announced it"
        );
    }

    #[test]
    fn a_peer_that_announced_its_shutdown_and_then_exits_is_not_a_fault() {
        let mut clock = SteppedClock::new(0, ClockId::HostMonotonic);
        let mut monitor = WatchdogMonitor::new(limits(), clock.now());
        clock.advance(Duration::from_millis(10));
        monitor.step(clock.now(), Sample::Frame(&frame(1, 17, 10 * MS).encode()));
        clock.advance(Duration::from_millis(10));
        let announced = LivenessFrame {
            state: PeerState::ShuttingDown,
            ..frame(2, 18, 20 * MS)
        };
        monitor.step(clock.now(), Sample::Frame(&announced.encode()));
        clock.advance(Duration::from_millis(5));
        assert_eq!(
            monitor.step(clock.now(), Sample::PeerExited { code: Some(0) }),
            Verdict::StoppedCleanly { tick: 18 }
        );
        assert_eq!(monitor.expiry(), None);
    }

    /// The slow-peer case: the loop is alive and its counter advances, but
    /// it is taking far longer per tick than it declared. Measured on the
    /// watchdog's own clock against the ticks the peer reports.
    #[test]
    fn a_loop_ticking_slower_than_its_declared_period_expires_as_too_slow() {
        let mut clock = SteppedClock::new(0, ClockId::HostMonotonic);
        let mut monitor = WatchdogMonitor::new(limits(), clock.now());
        clock.advance(Duration::from_millis(10));
        monitor.step(clock.now(), Sample::Frame(&frame(1, 1, 10 * MS).encode()));
        // One tick in 80 ms: inside the tick timeout, four times the 20 ms
        // period limit.
        clock.advance(Duration::from_millis(80));
        let verdict = monitor.step(clock.now(), Sample::Frame(&frame(2, 2, 90 * MS).encode()));
        match verdict {
            Verdict::Expired(Expiry::TooSlow {
                observed_period,
                limit,
            }) => {
                assert_eq!(observed_period, Duration::from_millis(80));
                assert_eq!(limit, Duration::from_millis(20));
            }
            other => panic!("expected too-slow, got {other:?}"),
        }
    }

    #[test]
    fn a_peer_whose_tick_counter_or_clock_goes_backwards_is_refused_by_name() {
        let mut monitor = WatchdogMonitor::new(limits(), at(0));
        monitor.step(at(10 * MS), Sample::Frame(&frame(1, 50, 10 * MS).encode()));
        assert_eq!(
            monitor.step(at(20 * MS), Sample::Frame(&frame(2, 49, 20 * MS).encode())),
            Verdict::Expired(Expiry::PeerWentBackwards {
                quantity: "control tick",
                previous: 50,
                received: 49
            })
        );

        let mut monitor = WatchdogMonitor::new(limits(), at(0));
        monitor.step(at(10 * MS), Sample::Frame(&frame(1, 50, 10 * MS).encode()));
        assert_eq!(
            monitor.step(at(20 * MS), Sample::Frame(&frame(2, 51, 5 * MS).encode())),
            Verdict::Expired(Expiry::PeerWentBackwards {
                quantity: "its own monotonic clock",
                previous: 10 * MS,
                received: 5 * MS
            })
        );
    }

    #[test]
    fn a_heartbeat_that_stays_unreadable_expires_naming_the_last_refusal() {
        let mut clock = SteppedClock::new(0, ClockId::HostMonotonic);
        let mut monitor = WatchdogMonitor::new(limits(), clock.now());
        let mut corrupt = frame(1, 1, 0).encode();
        corrupt[24] ^= 0xff;
        let mut verdict = Verdict::Starting;
        for _ in 0..20 {
            clock.advance(Duration::from_millis(10));
            verdict = monitor.step(clock.now(), Sample::Frame(&corrupt));
            if matches!(verdict, Verdict::Expired(_)) {
                break;
            }
        }
        assert!(
            matches!(
                verdict,
                Verdict::Expired(Expiry::Unreadable {
                    reason: FrameError::ChecksumMismatch { .. },
                    ..
                })
            ),
            "{verdict:?}"
        );
    }

    /// SPECS.md 12.2: "mode asserted every tick". A watchdog armed for one
    /// mode treats a frame asserting another as an expiry, because a mode
    /// change that did not pass back through the entry preconditions
    /// (SPECS.md Section 4) is exactly the "mode confusion" cause in that
    /// hazard row.
    #[test]
    fn a_mode_other_than_the_one_the_watchdog_was_armed_for_expires() {
        let mut monitor =
            WatchdogMonitor::new(limits(), at(0)).armed_for(OperatingMode::HwSupported);
        assert_eq!(
            monitor.step(at(10 * MS), Sample::Frame(&frame(1, 1, 0).encode())),
            Verdict::Expired(Expiry::ModeChanged {
                armed_for: OperatingMode::HwSupported,
                asserted: OperatingMode::HwFreestandingNoncontact
            })
        );
    }

    #[test]
    fn the_safe_state_is_asserted_once_and_never_cleared_by_recovery() {
        let mut armed =
            ArmedWatchdog::new(WatchdogMonitor::new(limits(), at(0)), Recorder::default());
        assert_eq!(
            armed.poll(at(10 * MS), Sample::NoFrame).unwrap(),
            Verdict::Starting
        );
        let verdict = armed.poll(at(200 * MS), Sample::NoFrame).unwrap();
        assert!(matches!(
            verdict,
            Verdict::Expired(Expiry::NeverStarted { .. })
        ));
        // A peer that comes back cannot un-demand the safe state.
        let after = armed
            .poll(at(210 * MS), Sample::Frame(&frame(1, 1, 0).encode()))
            .unwrap();
        assert_eq!(after, verdict);
        assert_eq!(armed.sink().demands.len(), 1, "asserted exactly once");
        assert_eq!(
            armed.asserted().unwrap().interlock,
            Interlock::IndependentWatchdog
        );
    }

    #[test]
    fn the_latch_file_records_the_interlock_the_reason_and_the_instant() {
        let dir = scratch("latch");
        let path = dir.join("safe-state.latch");
        let mut latch = LatchFile::new(path.clone());
        let demand = SafeStateDemand::new(
            Expiry::TickStalled {
                tick: 42,
                stalled_for: Duration::from_millis(150),
                limit: Duration::from_millis(100),
            },
            at(7 * MS),
        );
        latch.assert_safe_state(&demand).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("interlock = independent-watchdog"), "{text}");
        assert!(text.contains("reason = tick-stalled"), "{text}");
        assert!(text.contains("at-nanos = 7000000"), "{text}");
        assert!(text.contains("clock = host-monotonic"), "{text}");
        assert!(text.contains("frozen at 42"), "{text}");
        assert!(
            !dir.join("safe-state.partial").exists(),
            "temporary left behind"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The two halves of the protocol, through a real file: the control
    /// tick kicks, the publisher writes, the monitor reads it as live, and
    /// the watchdog's acknowledgement comes back far enough for
    /// `ack_age` to stop reporting `None`.
    #[test]
    fn a_kick_reaches_the_monitor_through_the_file_and_the_acknowledgement_comes_back() {
        let dir = scratch("round-trip");
        let heartbeat = dir.join("heartbeat");
        let ack = dir.join("ack");

        let state = Arc::new(LivenessState::new(ClockId::HostMonotonic));
        let mut publisher = LivenessPublisher::open(Arc::clone(&state), &heartbeat)
            .unwrap()
            .with_acknowledgements(&ack)
            .unwrap();
        let clock = SteppedClock::new(1_000, ClockId::HostMonotonic);

        assert_eq!(state.ack_age(clock.now()), None, "nothing has acknowledged");
        assert!(!state.has_kicked());
        state.kick(at(5 * MS), 11, OperatingMode::HwFreestandingNoncontact);
        assert!(state.has_kicked());
        assert_eq!(state.clock_mismatches(), 0);
        publisher.publish_once(&clock).unwrap();

        let bytes = std::fs::read(&heartbeat).unwrap();
        let decoded = LivenessFrame::decode(&bytes).unwrap();
        assert_eq!(decoded.tick, 11);
        assert_eq!(decoded.sequence, 1);
        assert_eq!(decoded.mode, OperatingMode::HwFreestandingNoncontact);

        let mut monitor = WatchdogMonitor::new(limits(), at(0));
        assert_eq!(
            monitor.step(at(10 * MS), Sample::Frame(&bytes)),
            Verdict::Live {
                sequence: 1,
                tick: 11
            }
        );

        // The watchdog acknowledges; the publisher picks it up and the
        // control tick can see that something is watching.
        let acknowledgement = LivenessFrame {
            acknowledged: 1,
            ..frame(3, 0, 0)
        };
        std::fs::write(&ack, acknowledgement.encode_ack()).unwrap();
        publisher.publish_once(&clock).unwrap();
        assert_eq!(state.acknowledged_sequence(), 3);
        assert_eq!(state.ack_age(clock.now()), Some(Duration::ZERO));
        assert_eq!(publisher.sequence(), 2);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn an_announced_shutdown_is_carried_in_the_published_frame() {
        let dir = scratch("shutdown");
        let heartbeat = dir.join("heartbeat");
        let state = Arc::new(LivenessState::new(ClockId::HostMonotonic));
        let mut publisher = LivenessPublisher::open(Arc::clone(&state), &heartbeat).unwrap();
        state.kick(at(MS), 3, OperatingMode::SimTrain);
        state.announce_shutdown();
        publisher
            .publish_once(&SteppedClock::new(0, ClockId::HostMonotonic))
            .unwrap();
        let frame = LivenessFrame::decode(&std::fs::read(&heartbeat).unwrap()).unwrap();
        assert_eq!(frame.state, PeerState::ShuttingDown);
        assert_eq!(frame.mode, OperatingMode::SimTrain);
        std::fs::remove_dir_all(&dir).ok();
    }
    /// Two monotonic clocks are not one clock. The ages this state
    /// computes are plain subtractions, so a reading from another clock is
    /// refused by name on the publisher's side and reads as "no
    /// acknowledgement" on the tick's side — which opens the interlock
    /// rather than attesting it on an incomparable difference.
    #[test]
    fn a_reading_from_another_clock_is_refused_rather_than_subtracted() {
        let state = LivenessState::new(ClockId::HostMonotonic);
        let wrong = Timestamp::sampling(5 * MS, ClockId::Simulation);
        assert_eq!(
            state.record_ack(wrong, 1),
            Err(ClockMismatch {
                expected: ClockId::HostMonotonic,
                found: ClockId::Simulation
            })
        );
        assert_eq!(state.ack_age(at(6 * MS)), None);
        assert_eq!(state.clock_mismatches(), 1);

        // The tick counter still advances on a wrong-clock kick — liveness
        // is the counter — but the stamp is not stored.
        state.kick(wrong, 9, OperatingMode::SimTrain);
        assert_eq!(state.frame(1).tick, 9);
        assert_eq!(state.frame(1).stamp_nanos, 0);
        assert_eq!(state.clock_mismatches(), 2);

        state.record_ack(at(10 * MS), 2).unwrap();
        assert_eq!(state.ack_age(at(12 * MS)), Some(Duration::from_millis(2)));
        assert_eq!(
            state.ack_age(Timestamp::sampling(12 * MS, ClockId::Simulation)),
            None,
            "an age asked for on the wrong clock is no age at all"
        );
    }
}
