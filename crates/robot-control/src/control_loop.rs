//! The deterministic control loop: poll feedback, infer, supervise,
//! transmit — one preallocated structure, driven one tick at a time.
//!
//! SPECS.md Section 5: "The control path MUST NOT perform file reads,
//! network database queries, model downloads, heap allocation after
//! activation, locks with unbounded contention, GPU compilation, logging
//! flushes, or model loading." [`ControlLoop::new`] does every allocation;
//! [`ControlLoop::tick`] touches none of its own buffers' capacity, only
//! their contents.
//!
//! The loop runs the policy tier every tick. An upper tier attaches as a
//! [`LoopOperation`]: the loop tells it the time
//! ([`LoopOperation::observe_time`]) and records the age of the decision it
//! applied ([`LoopOperation::decision_age`]) as the tick's decision age, so
//! the two tiers' timing stays separate (SPECS.md Section 5.1).
//! `crate::tactical::TacticalOperation` is that tier for the skill router.

use crate::incident::{Incident, IncidentRecorder, TickRecord};
use crate::operation::{LoopOperation, NoOp, TickView, WidthMismatch};
use crate::timing::TickTiming;
use robot_hardware::device::HardwareAdapter;
use robot_nn::mlp::{Mlp, MlpError, Scratch};
use robot_nn::policy::Policy;
use robot_perception::contact::ContactClassifier;
use robot_supervisor::fault::PresenceSource;
use robot_supervisor::policy::Response;
use robot_supervisor::supervisor::{FreshnessLimits, Supervisor, TickInput};
use robot_supervisor::watchdog::LivenessState;
use robot_types::ids::ContactSiteId;
use robot_types::mode::{ControlSource, Interlock, OperatingMode};
use robot_types::obs::{Normalizer, VectorError};
use robot_types::time::{Duration, MonotonicClock, Timestamp};
use robot_types::units::{Celsius, Newtons};
use std::sync::Arc;

/// Ticks of pre-event context an incident capture keeps.
///
/// Fixed here rather than exposed as a const generic on [`ControlLoop`]:
/// SPECS.md Section 5 requires the buffer to be *bounded*, not tunable, and
/// a third const parameter on the loop would force every caller to name a
/// window they have no basis to choose. At a 1 kHz control rate this is
/// 64 ms before the trigger and 32 ms after.
pub const INCIDENT_PRE: usize = 64;

/// Ticks of post-event context an incident capture keeps. See
/// [`INCIDENT_PRE`].
pub const INCIDENT_POST: usize = 32;

/// Why a tick could not run to completion.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TickError {
    /// The hardware adapter reported a fault.
    Adapter(robot_hardware::device::AdapterError),
    /// The supervisor reported a fault (a width mismatch; genuine faults
    /// are handled, not propagated as errors — see
    /// `robot_supervisor::policy::Response`).
    Supervisor(robot_supervisor::supervisor::SupervisorError),
    /// The policy or a hook operation failed to produce an action.
    Policy(MlpError),
    /// An observation component was NaN or infinite. The policy and the hook
    /// operation did not run; the supervisor recorded the fault, and its
    /// declared safe command was transmitted wherever a normal command would
    /// have been. The next tick proceeds normally.
    NonFiniteObservation {
        /// Index of the first non-finite component.
        index: usize,
    },
    /// The observation did not have the width the loop was built for.
    ObservationWidth {
        /// The width the loop was built for.
        width: usize,
    },
    /// The mode is `hw-shadow` but the adapter reports transmit enabled.
    /// SPECS.md Section 4: shadow "disables transmit and verifies it by
    /// loopback readback each tick". The command was computed and
    /// discarded; nothing was sent, and transmit is not re-enabled.
    TransmitEnabledInShadow,
}

impl core::fmt::Display for TickError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Adapter(e) => write!(f, "{e}"),
            Self::Supervisor(e) => write!(f, "{e}"),
            Self::Policy(e) => write!(f, "policy failed: {e}"),
            Self::NonFiniteObservation { index } => {
                write!(f, "observation component {index} is not finite")
            }
            Self::ObservationWidth { width } => {
                write!(f, "observation width differs from the built width {width}")
            }
            Self::TransmitEnabledInShadow => {
                write!(
                    f,
                    "hw-shadow requires transmit disabled, but the adapter reports it enabled"
                )
            }
        }
    }
}

impl core::error::Error for TickError {}

/// Why an operator or scripted command was refused at submission.
///
/// Submission is the right place for these two: a width or a `NaN` is a
/// property of the message, knowable without a tick, and refusing it here
/// keeps the operator path's failures distinct from the robot's. Everything
/// else about the command — limits, mode authority, expiry — is checked by
/// the supervisor on the tick that applies it, because SPECS.md Section
/// 12.1 requires the supervisor to be reachable on the teleoperation and
/// scripted paths too, not bypassed by an earlier check that looks similar.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CommandRefused {
    /// The command's width differs from the loop's action width.
    Width {
        /// The loop's action width.
        expected: usize,
        /// The width submitted.
        found: usize,
    },
    /// A commanded value was NaN or infinite.
    NotFinite {
        /// Index of the first non-finite component.
        index: usize,
    },
}

impl core::fmt::Display for CommandRefused {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Width { expected, found } => {
                write!(f, "command width {found}, loop commands {expected} joints")
            }
            Self::NotFinite { index } => {
                write!(f, "command component {index} is not finite")
            }
        }
    }
}

impl core::error::Error for CommandRefused {}

/// Why a [`ControlLoop`] could not be built from its parts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ConfigError {
    /// The normalizer's width differs from the policy's input width.
    Normalizer {
        /// The policy's input width.
        expected: usize,
        /// The normalizer's width.
        found: usize,
    },
    /// A hook operation does not fit the loop's widths.
    Operation(WidthMismatch),
    /// The supervisor was built for a different number of joints than the
    /// policy's action width.
    Supervisor {
        /// The policy's output width.
        expected: usize,
        /// The supervisor's width.
        found: usize,
    },
    /// The single-width hardware adapter differs from the selected policy
    /// input or output width.
    Adapter {
        /// Whether the adapter width must match the policy input or output.
        component: AdapterComponent,
        /// The policy width for the selected component.
        expected: usize,
        /// The adapter's width.
        found: usize,
    },
    /// The safety taps declared a joint-speed count other than the
    /// supervisor's width.
    SafetyTapWidth {
        /// The supervisor's actuated-joint count.
        expected: usize,
        /// The number of joint-speed taps declared.
        found: usize,
    },
    /// A sensor tap indexes past the feedback width.
    SensorTap {
        /// The tap index.
        index: usize,
        /// The feedback width.
        width: usize,
    },
    /// The acknowledgement limit a liveness feed was installed with is not
    /// a positive duration, so no acknowledgement could ever be fresh
    /// enough and the watchdog interlock could never be attested.
    LivenessAckLimit {
        /// The limit given.
        limit: Duration,
    },
    /// The liveness state reads a different clock from the loop's, so the
    /// acknowledgement ages it computes would not be comparable with this
    /// loop's instants.
    LivenessClock {
        /// The loop's clock.
        expected: robot_types::time::ClockId,
        /// The clock the state reads.
        found: robot_types::time::ClockId,
    },
}

/// Which policy width a single-width hardware adapter must match.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AdapterComponent {
    /// Feedback width, matching the policy input.
    Input,
    /// Command width, matching the policy output.
    Output,
}

impl core::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::SensorTap { index, width } => {
                write!(
                    f,
                    "sensor tap index {index} is past the feedback width {width}"
                )
            }
            Self::SafetyTapWidth { expected, found } => {
                write!(
                    f,
                    "{found} joint-speed taps, supervisor has {expected} actuated joints"
                )
            }
            Self::Normalizer { expected, found } => {
                write!(f, "normalizer width is {found}, policy consumes {expected}")
            }
            Self::Operation(e) => write!(f, "{e}"),
            Self::LivenessAckLimit { limit } => write!(
                f,
                "the watchdog acknowledgement limit must be positive, got {limit}"
            ),
            Self::LivenessClock { expected, found } => write!(
                f,
                "the liveness state reads clock {found}, this loop ticks on {expected}"
            ),
            Self::Supervisor { expected, found } => {
                write!(f, "supervisor width is {found}, policy produces {expected}")
            }
            Self::Adapter {
                component,
                expected,
                found,
            } => {
                let role = match component {
                    AdapterComponent::Input => "consumes",
                    AdapterComponent::Output => "produces",
                };
                write!(f, "adapter width is {found}, policy {role} {expected}")
            }
        }
    }
}

impl core::error::Error for ConfigError {}

/// Everything [`ControlLoop::new`] needs, bundled so construction takes one
/// argument instead of eight.
pub struct ControlLoopConfig<A: HardwareAdapter, C: MonotonicClock, const N: usize, P: Policy = Mlp>
{
    /// The policy.
    pub policy: P,
    /// Frozen observation normalizer.
    pub normalizer: Normalizer,
    /// The supervisor.
    pub supervisor: Supervisor<N>,
    /// The hardware adapter.
    pub adapter: A,
    /// The clock.
    pub clock: C,
    /// Operating mode this loop runs under.
    pub mode: OperatingMode,
    /// Per-tick compute budget.
    pub budget: Duration,
    /// Freshness limits passed through to the supervisor's own checks (and
    /// used here to synthesize an age when no feedback has ever arrived).
    pub freshness: FreshnessLimits,
}

/// The deterministic control loop.
///
/// `P` is the policy and `O` the hook operation. Both default to the existing
/// concrete types, so `ControlLoop<A, C, N>` names the same loop as before.
pub struct ControlLoop<
    A: HardwareAdapter,
    C: MonotonicClock,
    const N: usize,
    P: Policy = Mlp,
    O: LoopOperation<P> = NoOp,
> {
    policy: P,
    operation: O,
    scratch: Scratch,
    normalizer: Normalizer,
    supervisor: Supervisor<N>,
    pub(crate) adapter: A,
    pub(crate) clock: C,
    mode: OperatingMode,
    budget: Duration,
    observation_freshness_limit: Duration,

    // Preallocated working buffers; every `tick` call reuses these.
    feedback: Vec<f64>,
    normalized: Vec<f64>,
    raw_action: Vec<f64>,
    command: Vec<f64>,
    last_feedback_time: Option<Timestamp>,

    // Sensor taps into the feedback vector (see `with_sensors`); the
    // buffers are sized there and only cleared and refilled per tick.
    temperature_taps: Vec<usize>,
    temperatures: Vec<Celsius>,
    contact_taps: Vec<(ContactSiteId, usize, ContactClassifier)>,
    active_contacts: Vec<ContactSiteId>,
    permitted_contacts: Vec<ContactSiteId>,

    // Area presence, set between ticks by the area-control path (SPECS.md
    // Section 12.3). It is deliberately not read from the feedback vector:
    // the exclusion zone is not a robot sensor, and a presence report must
    // survive a dead or lying adapter.
    presence: Option<PresenceSource>,

    // The envelope feed (SPECS.md Section 12.2). Without it the
    // supervisor's thermal derating, saturation, contact-energy and
    // interlock checks have no measurements and silently never fire, so
    // the loop fills these buffers every tick and hands them to the
    // monitor before the command is checked.
    speed_taps: Vec<usize>,
    joint_speeds: Vec<f64>,
    power_taps: Vec<(ContactSiteId, usize)>,
    contact_power: Vec<(ContactSiteId, f64)>,
    closed_interlocks: Vec<Interlock>,
    tick_period: Duration,

    // The operator and scripted command path (SPECS.md Sections 4.7 and
    // 4.8). Preallocated; a standing `operator_stamp` means a submitted
    // command is pending, and it is cleared when the command expires so
    // stale operator input is not held.
    operator_command: Vec<f64>,
    operator_stamp: Option<Timestamp>,
    operator_source: ControlSource,

    // The reserved safety-event channel (SPECS.md Section 5).
    incidents: IncidentRecorder<INCIDENT_PRE, INCIDENT_POST>,
    tick_index: u64,

    // The liveness feed the watchdog *outside this process* reads
    // (SPECS.md Section 5, Section 12.2). `kick` is three atomic stores on
    // the tick path; the file write and the acknowledgement read happen on
    // `robot_supervisor::watchdog::PublisherThread`, off this path.
    // `liveness_ack_limit` is how stale the watchdog's acknowledgement may
    // be before this loop stops attesting `Interlock::IndependentWatchdog`.
    liveness: Option<Arc<LivenessState>>,
    liveness_ack_limit: Duration,
}

/// Which feedback entries carry supervisor inputs.
///
/// Before this, the loop passed the supervisor empty temperature and
/// contact lists, so its thermal and contact checks never saw data. A
/// temperature tap names the feedback index of an actuator temperature, in
/// profile actuator order; a contact tap names the feedback index of a
/// site's normal force, classified with hysteresis by
/// `robot_perception::contact::ContactClassifier`.
#[derive(Clone, Debug)]
pub struct SensorTaps {
    /// Feedback indices of actuator temperatures, degrees Celsius.
    pub temperatures: Vec<usize>,
    /// Contact sites, the feedback index of each one's normal force, and
    /// its classifier.
    pub contacts: Vec<(ContactSiteId, usize, ContactClassifier)>,
    /// Sites the current mode permits to be in contact.
    pub permitted_contacts: Vec<ContactSiteId>,
}

/// Which feedback entries carry the supervisor's envelope measurements.
///
/// SPECS.md Section 12.2 requires the torque-speed, thermal, saturation and
/// contact-energy checks to be enforced outside the learned component. The
/// supervisor's `EnvelopeMonitor` does that, but only from measurements it
/// is given: before these taps existed the loop never called `measure`, so
/// on the real control path every one of those checks saw a zero speed, a
/// `NaN` temperature and no contact power.
#[derive(Clone, Debug)]
pub struct SafetyTaps {
    /// Feedback indices of joint speeds, radians per second, in
    /// actuated-joint order. Either empty, or exactly as long as the
    /// supervisor's width.
    pub joint_speeds: Vec<usize>,
    /// Contact sites and the feedback index of each one's contact power,
    /// watts.
    pub contact_power: Vec<(ContactSiteId, usize)>,
    /// The control period, used to integrate contact power into energy.
    pub tick_period: Duration,
    /// Interlocks reported closed at activation. Updated between ticks with
    /// [`ControlLoop::set_closed_interlocks`].
    pub closed_interlocks: Vec<Interlock>,
}

impl<A: HardwareAdapter, C: MonotonicClock, const N: usize, P: Policy>
    ControlLoop<A, C, N, P, NoOp>
{
    /// Builds the loop with no hook operation, allocating every working
    /// buffer up front.
    #[must_use]
    pub fn new(config: ControlLoopConfig<A, C, N, P>) -> Self {
        Self::with_operation(config, NoOp)
    }
}

impl<A: HardwareAdapter, C: MonotonicClock, const N: usize, P: Policy, O: LoopOperation<P>>
    ControlLoop<A, C, N, P, O>
{
    /// Builds the loop with `operation` installed, allocating every working
    /// buffer up front.
    ///
    /// # Panics
    ///
    /// Panics if the configuration does not fit together. The same mismatch is
    /// reported as an error by [`ControlLoop::try_with_operation`].
    #[must_use]
    pub fn with_operation(config: ControlLoopConfig<A, C, N, P>, operation: O) -> Self {
        Self::try_with_operation(config, operation)
            .unwrap_or_else(|error| panic!("invalid control loop configuration: {error}"))
    }

    /// Builds the loop with `operation` installed. The normalizer and the
    /// operation are checked against the policy's widths before any working
    /// buffer is allocated.
    pub fn try_with_operation(
        config: ControlLoopConfig<A, C, N, P>,
        operation: O,
    ) -> Result<Self, ConfigError> {
        let ControlLoopConfig {
            policy,
            normalizer,
            supervisor,
            mut adapter,
            clock,
            mode,
            budget,
            freshness,
        } = config;
        if mode == OperatingMode::HwShadow {
            // SPECS.md Section 4: hw-shadow "disables transmit". Done here,
            // once, before activation; every tick then verifies it by
            // readback (`transmit`).
            adapter.set_transmit_enabled(false);
        }
        let obs_width = policy.input_width();
        let action_width = policy.output_width();
        let normalizer_width = normalizer.mean().len();
        if normalizer_width != obs_width {
            return Err(ConfigError::Normalizer {
                expected: obs_width,
                found: normalizer_width,
            });
        }
        let supervisor_width = supervisor.width();
        if supervisor_width != action_width {
            return Err(ConfigError::Supervisor {
                expected: action_width,
                found: supervisor_width,
            });
        }
        let adapter_width = adapter.width();
        if adapter_width != obs_width {
            return Err(ConfigError::Adapter {
                component: AdapterComponent::Input,
                expected: obs_width,
                found: adapter_width,
            });
        }
        if adapter_width != action_width {
            return Err(ConfigError::Adapter {
                component: AdapterComponent::Output,
                expected: action_width,
                found: adapter_width,
            });
        }
        operation
            .check_widths(obs_width, action_width)
            .map_err(ConfigError::Operation)?;
        let scratch = Scratch::new(policy.scratch_len());
        Ok(Self {
            policy,
            operation,
            scratch,
            normalizer,
            supervisor,
            adapter,
            clock,
            mode,
            budget,
            observation_freshness_limit: freshness.observation,
            feedback: vec![0.0; obs_width],
            normalized: vec![0.0; obs_width],
            raw_action: vec![0.0; action_width],
            command: vec![0.0; action_width],
            last_feedback_time: None,
            temperature_taps: Vec::new(),
            temperatures: Vec::new(),
            contact_taps: Vec::new(),
            active_contacts: Vec::new(),
            permitted_contacts: Vec::new(),
            presence: None,
            speed_taps: Vec::new(),
            joint_speeds: Vec::new(),
            power_taps: Vec::new(),
            contact_power: Vec::new(),
            closed_interlocks: Vec::with_capacity(Interlock::COUNT),
            tick_period: Duration::ZERO,
            operator_command: vec![0.0; action_width],
            operator_stamp: None,
            operator_source: ControlSource::Policy,
            incidents: IncidentRecorder::new(),
            tick_index: 0,
            liveness: None,
            liveness_ack_limit: Duration::ZERO,
        })
    }

    /// The most recent supervisor response, for a caller building a report.
    #[must_use]
    pub fn supervisor_log(&self) -> &robot_supervisor::fault::FaultLog<N> {
        self.supervisor.log()
    }

    /// The installed hook operation, for a caller that reads or adjusts it
    /// between ticks.
    #[must_use]
    pub fn operation(&self) -> &O {
        &self.operation
    }

    /// Mutable access to the installed hook operation, for example to toggle
    /// sampling between ticks.
    pub fn operation_mut(&mut self) -> &mut O {
        &mut self.operation
    }

    /// Wires temperature and contact feedback into the supervisor. Taps
    /// that index past the feedback width are refused here, not on the
    /// first tick.
    pub fn with_sensors(mut self, taps: SensorTaps) -> Result<Self, ConfigError> {
        let width = self.feedback.len();
        if let Some(&i) = taps
            .temperatures
            .iter()
            .chain(taps.contacts.iter().map(|(_, i, _)| i))
            .find(|&&i| i >= width)
        {
            return Err(ConfigError::SensorTap { index: i, width });
        }
        self.temperatures = Vec::with_capacity(taps.temperatures.len());
        self.active_contacts = Vec::with_capacity(taps.contacts.len());
        self.temperature_taps = taps.temperatures;
        self.contact_taps = taps.contacts;
        self.permitted_contacts = taps.permitted_contacts;
        Ok(self)
    }

    /// Contact sites classified in contact on the last tick.
    #[must_use]
    pub fn active_contacts(&self) -> &[ContactSiteId] {
        &self.active_contacts
    }

    /// Reports a person inside the exclusion zone, or clears the report.
    ///
    /// SPECS.md Section 12.3: a human entering the zone is a violation, not
    /// a target. The report reaches the supervisor as
    /// [`robot_supervisor::fault::Fault::PersonInArea`] on the next tick and
    /// forces the area interlock open; it is never routed to the policy, and
    /// the policy cannot clear it.
    pub fn report_presence(&mut self, source: Option<PresenceSource>) {
        self.presence = source;
    }

    /// The presence report currently standing.
    #[must_use]
    pub fn presence(&self) -> Option<PresenceSource> {
        self.presence
    }

    /// Wires the supervisor's envelope measurements into the loop.
    ///
    /// Taps that index past the feedback width, or a joint-speed count
    /// other than the supervisor's width, are refused here rather than on
    /// the first tick. A loop built without this call leaves the envelope
    /// monitor unfed, which is why [`ControlLoop::tick`] reports the
    /// condition through [`ControlLoop::envelope_is_fed`] instead of
    /// pretending the checks ran.
    pub fn with_safety_taps(mut self, taps: SafetyTaps) -> Result<Self, ConfigError> {
        let width = self.feedback.len();
        if let Some(&i) = taps
            .joint_speeds
            .iter()
            .chain(taps.contact_power.iter().map(|(_, i)| i))
            .find(|&&i| i >= width)
        {
            return Err(ConfigError::SensorTap { index: i, width });
        }
        let expected = self.supervisor.width();
        if !taps.joint_speeds.is_empty() && taps.joint_speeds.len() != expected {
            return Err(ConfigError::SafetyTapWidth {
                expected,
                found: taps.joint_speeds.len(),
            });
        }
        self.joint_speeds = vec![0.0; taps.joint_speeds.len()];
        self.contact_power = taps
            .contact_power
            .iter()
            .map(|(site, _)| (*site, 0.0))
            .collect();
        self.closed_interlocks.clear();
        for i in taps.closed_interlocks.into_iter().take(Interlock::COUNT) {
            self.closed_interlocks.push(i);
        }
        self.speed_taps = taps.joint_speeds;
        self.power_taps = taps.contact_power;
        self.tick_period = taps.tick_period;
        Ok(self)
    }

    /// Installs the liveness feed the out-of-process watchdog reads
    /// (SPECS.md Section 5: "a watchdog independent of the policy
    /// process").
    ///
    /// The loop's whole contribution is
    /// [`LivenessState::kick`] once per completed tick: three relaxed
    /// atomic stores, no syscall, no allocation, nothing SPECS.md
    /// Section 5 forbids on the control path. Writing the frames and
    /// reading the watchdog's acknowledgement belong to
    /// `robot_supervisor::watchdog::LivenessPublisher`, which the caller
    /// spawns on its own thread.
    ///
    /// `ack_limit` is how old the watchdog's last acknowledgement may be
    /// before this loop stops attesting
    /// [`Interlock::IndependentWatchdog`]: a loop writing frames nobody
    /// reads is not watched, and must not claim to be.
    pub fn with_liveness(
        mut self,
        state: Arc<LivenessState>,
        ack_limit: Duration,
    ) -> Result<Self, ConfigError> {
        if !ack_limit.is_positive() {
            return Err(ConfigError::LivenessAckLimit { limit: ack_limit });
        }
        if state.clock() != self.clock.id() {
            return Err(ConfigError::LivenessClock {
                expected: self.clock.id(),
                found: state.clock(),
            });
        }
        self.liveness = Some(state);
        self.liveness_ack_limit = ack_limit;
        Ok(self)
    }

    /// Whether a liveness feed is installed at all.
    #[must_use]
    pub fn liveness_is_published(&self) -> bool {
        self.liveness.is_some()
    }

    /// Whether an independent watchdog has acknowledged this loop's
    /// liveness within the installed limit.
    ///
    /// This is the evidence behind [`Interlock::IndependentWatchdog`].
    /// False means one of: no feed installed, no acknowledgement ever
    /// read, or the last one is older than the limit — a watchdog that
    /// has itself died is not an interlock either, so the interlock opens
    /// and the mode that requires it stops.
    #[must_use]
    pub fn watchdog_is_attested(&self) -> bool {
        let Some(state) = &self.liveness else {
            return false;
        };
        state
            .ack_age(self.clock.now())
            .is_some_and(|age| age <= self.liveness_ack_limit)
    }

    /// Updates the interlocks reported closed, between ticks.
    ///
    /// Reported by the area-control and e-stop path, not by the policy. The
    /// buffer is preallocated, so a report longer than
    /// [`Interlock::COUNT`] is truncated rather than allocating; it cannot
    /// be longer without repeating an interlock.
    ///
    /// [`Interlock::IndependentWatchdog`] is the one entry this method
    /// does not take the caller's word for: it is kept only while
    /// [`ControlLoop::watchdog_is_attested`] holds. The interlock is
    /// defined as a watchdog *outside this process* being alive and
    /// watching (SPECS.md Section 12.2), and this process can know that
    /// only from the acknowledgement it reads back. The same rule as
    /// `Interlock::ReducedEnvelope` in `robot-supervisor`: an attestation
    /// with nothing behind it is dropped, which opens the interlock and
    /// stops a mode that requires it.
    pub fn set_closed_interlocks(&mut self, closed: &[Interlock]) {
        let watchdog = self.watchdog_is_attested();
        self.closed_interlocks.clear();
        for i in closed.iter().take(self.closed_interlocks.capacity()) {
            if *i == Interlock::IndependentWatchdog && !watchdog {
                continue;
            }
            self.closed_interlocks.push(*i);
        }
    }

    /// Submits an operator or scripted command, to be applied from the
    /// next tick until it expires.
    ///
    /// SPECS.md Section 4.7: teleoperation and scripted control are "bound
    /// by the same envelope and supervisor as the enclosing hardware
    /// mode". That is why this writes into the same `raw_action` the policy
    /// writes and then takes the same path: supervisor, clamp or escalate,
    /// transmit. There is no route from here to the adapter that skips the
    /// supervisor, and the loop holds no second set of limits.
    ///
    /// The command carries the instant it was *issued*, not the instant it
    /// arrived, so transport delay counts against its expiry
    /// (Section 4.8). Allocates nothing: the values are copied into a
    /// buffer sized at construction.
    pub fn submit_command(
        &mut self,
        values: &[f64],
        issued: Timestamp,
        source: ControlSource,
    ) -> Result<(), CommandRefused> {
        if values.len() != self.operator_command.len() {
            return Err(CommandRefused::Width {
                expected: self.operator_command.len(),
                found: values.len(),
            });
        }
        if let Some(index) = values.iter().position(|v| !v.is_finite()) {
            return Err(CommandRefused::NotFinite { index });
        }
        self.operator_command.copy_from_slice(values);
        self.operator_stamp = Some(issued);
        self.operator_source = source;
        Ok(())
    }

    /// Discards any pending operator or scripted command.
    ///
    /// The operator's own way of standing down, and what the loop does to
    /// an expired command itself: Section 4.8 requires stale operator
    /// input not to be held.
    pub fn clear_command(&mut self) {
        self.operator_stamp = None;
    }

    /// Whether an operator or scripted command is pending.
    #[must_use]
    pub fn command_pending(&self) -> bool {
        self.operator_stamp.is_some()
    }

    /// Whether this loop feeds the supervisor's envelope monitor.
    ///
    /// False when the supervisor has a monitor that nothing measures into:
    /// the thermal, saturation and contact-energy checks would then never
    /// fire. A caller activating a hardware mode should refuse on a false
    /// here rather than treat the quiet as safety.
    #[must_use]
    pub fn envelope_is_fed(&self) -> bool {
        !self.speed_taps.is_empty() || !self.power_taps.is_empty()
    }

    /// Takes a completed incident capture, freeing the channel.
    ///
    /// Called off the control thread: the capture is drained between ticks
    /// by whatever writes incident records, and a trigger arriving while a
    /// capture is still waiting is counted in
    /// [`ControlLoop::dropped_incidents`] rather than queued (SPECS.md
    /// Section 5: log overflow must never block actuation).
    pub fn take_incident(&mut self) -> Option<Incident<INCIDENT_PRE, INCIDENT_POST>> {
        self.incidents.take()
    }

    /// Incident triggers dropped because the channel was busy.
    #[must_use]
    pub fn dropped_incidents(&self) -> u64 {
        self.incidents.dropped()
    }

    /// Feeds this tick's measurements to the supervisor's envelope monitor.
    ///
    /// Reads the tapped feedback entries into the preallocated buffers and
    /// hands them over; allocates nothing. The borrow is split by
    /// destructuring `self`, because the monitor lives inside the
    /// supervisor and the measurements live beside it.
    fn feed_envelope(&mut self) {
        let Self {
            supervisor,
            feedback,
            temperatures,
            speed_taps,
            joint_speeds,
            power_taps,
            contact_power,
            closed_interlocks,
            tick_period,
            ..
        } = self;
        for (slot, &i) in joint_speeds.iter_mut().zip(speed_taps.iter()) {
            *slot = feedback[i];
        }
        for (slot, &(_, i)) in contact_power.iter_mut().zip(power_taps.iter()) {
            slot.1 = feedback[i];
        }
        let dt = tick_period.as_secs_f64();
        if let Some(monitor) = supervisor.envelope_mut() {
            monitor.measure(
                joint_speeds,
                temperatures,
                contact_power,
                dt,
                closed_interlocks,
            );
        }
    }

    fn read_sensors(&mut self) {
        self.temperatures.clear();
        for &i in &self.temperature_taps {
            self.temperatures.push(Celsius(self.feedback[i]));
        }
        self.active_contacts.clear();
        for (site, i, classifier) in &mut self.contact_taps {
            let (in_contact, _) = classifier.update(Newtons(self.feedback[*i]));
            if in_contact {
                self.active_contacts.push(*site);
            }
        }
    }

    /// Checks `raw_action` against the supervisor and transmits the resulting
    /// command. A transmission error takes precedence over any earlier error
    /// from the same tick; the supervisor's fault log still records what
    /// happened.
    fn supervise_and_transmit(
        &mut self,
        now: Timestamp,
        observation_age: Option<Duration>,
        source: ControlSource,
        command_age: Option<Duration>,
    ) -> Result<Response, TickError> {
        let comms_age = self.adapter.link_age(now).unwrap_or(Duration::ZERO);
        let supervisor_input = TickInput {
            mode: self.mode,
            observation_age: observation_age
                .unwrap_or(self.observation_freshness_limit + Duration::from_nanos(1)),
            comms_age,
            temperatures: &self.temperatures,
            active_contacts: &self.active_contacts,
            permitted_contacts: &self.permitted_contacts,
            presence: self.presence,
            source,
            command_age,
        };
        let response: Response = self
            .supervisor
            .check_tick(&supervisor_input, &self.raw_action, &mut self.command)
            .map_err(TickError::Supervisor)?;

        self.transmit(now)?;
        Ok(response)
    }

    /// Transmits `command` according to the mode's actuation authority.
    ///
    /// Even an emergency-stop command (all zeros) is transmitted wherever a
    /// device is attached at all: withholding a command leaves the actuator
    /// holding its last command, the uncommanded motion hazard of SPECS.md
    /// Section 12.2. `offline-replay`, which has no device, skips the call.
    /// `hw-shadow` computes and discards: nothing is sent, and the adapter
    /// must read back transmit-disabled every tick (SPECS.md Section 4), or
    /// the tick fails with [`TickError::TransmitEnabledInShadow`] without
    /// ever enabling transmit as a fallback.
    fn transmit(&mut self, now: Timestamp) -> Result<(), TickError> {
        use robot_types::mode::ActuationAuthority;
        match self.mode {
            OperatingMode::HwShadow => {
                if self.adapter.transmit_enabled() {
                    return Err(TickError::TransmitEnabledInShadow);
                }
                Ok(())
            }
            mode if mode.authority() == ActuationAuthority::None => Ok(()),
            _ => self
                .adapter
                .send_command(&self.command, now)
                .map_err(TickError::Adapter),
        }
    }

    /// Handles a tick whose observation cannot be used: the supervisor
    /// records [`robot_supervisor::fault::Fault::NonFiniteObservation`] and
    /// produces its declared safe command, which is transmitted exactly where
    /// a normal tick's command would be. The policy and the hook operation
    /// are not run, because there is no valid observation to give them.
    fn escalate_unusable_observation(
        &mut self,
        now: Timestamp,
        observation_age: Option<Duration>,
        index: usize,
    ) -> Result<Response, TickError> {
        let supervisor_input = TickInput {
            mode: self.mode,
            observation_age: observation_age
                .unwrap_or(self.observation_freshness_limit + Duration::from_nanos(1)),
            comms_age: self.adapter.link_age(now).unwrap_or(Duration::ZERO),
            temperatures: &self.temperatures,
            active_contacts: &self.active_contacts,
            permitted_contacts: &self.permitted_contacts,
            presence: self.presence,
            source: self.operator_source_now(),
            command_age: None,
        };
        let response = self
            .supervisor
            .reject_observation(&supervisor_input, index, &mut self.command)
            .map_err(TickError::Supervisor)?;
        self.transmit(now)?;
        Ok(response)
    }

    /// The timing of a tick that ended early: the compute duration measured
    /// to this point, with no sensor-to-command or decision age, because no
    /// command was computed from a usable observation. Reported this way
    /// rather than as zero, which would read as a fast tick.
    fn partial_timing(&self, compute_start: Timestamp) -> TickTiming {
        let (compute_duration, _) = self
            .clock
            .now()
            .since(compute_start)
            .unwrap_or((Duration::ZERO, Duration::ZERO));
        TickTiming {
            compute_duration,
            sensor_to_command_age: None,
            decision_age: None,
            deadline_margin: self.budget - compute_duration,
        }
    }

    /// The source that would produce this tick's command: the operator or
    /// script while one is pending, the policy otherwise.
    fn operator_source_now(&self) -> ControlSource {
        if self.operator_stamp.is_some() {
            self.operator_source
        } else {
            ControlSource::Policy
        }
    }

    /// The age of the pending operator command at `now`.
    ///
    /// A stamp the clock cannot subtract — a different clock, or an instant
    /// in the future — is reported as one nanosecond past expiry rather
    /// than as unknown or as zero: an unreadable age is the case the expiry
    /// rule exists for, and reading it as fresh would fail open.
    fn command_age_at(&self, now: Timestamp) -> Option<Duration> {
        let issued = self.operator_stamp?;
        Some(
            now.since(issued)
                .ok()
                .map(|(age, _)| age)
                .unwrap_or(self.supervisor.command_expiration() + Duration::from_nanos(1)),
        )
    }

    /// Records the tick on the reserved safety-event channel, triggering a
    /// capture when the supervisor escalated beyond a clamp.
    ///
    /// SPECS.md Section 5: the channel is reserved and the buffer bounded,
    /// so a trigger that arrives while a capture is in progress or unread
    /// is counted and discarded rather than queued — recording must never
    /// delay actuation. The trigger precedes the record, so the triggering
    /// tick is the first of the post-event window.
    fn note_tick(&mut self, timing: TickTiming, response: Response) {
        if response != Response::ClampAndContinue {
            self.incidents.trigger(response.id(), self.tick_index);
        }
        self.incidents.record(TickRecord {
            tick: self.tick_index,
            timing,
            response,
        });
        self.tick_index = self.tick_index.wrapping_add(1);

        // The kick goes last, and only here: `note_tick` is on every path
        // that completed a tick and transmitted something, including the
        // ones that ended in an escalation. A tick that *did not* finish —
        // a hung policy, a wedged adapter call — never reaches this, which
        // is exactly the condition the watchdog outside this process is
        // looking for. The tick counter it carries is the one above, so a
        // frozen loop is visible to the watchdog even while the publisher
        // thread keeps writing frames.
        if let Some(state) = &self.liveness {
            state.kick(self.clock.now(), self.tick_index, self.mode);
        }
    }

    /// Runs one control tick: poll, infer, supervise, transmit.
    ///
    /// # Errors and hooks
    ///
    /// An error ends the tick at the stage that failed, and the hook
    /// operation is told only about stages that happened:
    ///
    /// - `before_tick` runs once the observation is normalized. A failure
    ///   before that (adapter poll, non-finite or mis-sized observation)
    ///   fires no hook.
    /// - `after_tick` runs only when the whole tick succeeded. If
    ///   `select_action`, the supervisor or `send_command` fails, `before_tick`
    ///   has fired and `after_tick` will not, so an operation must not assume
    ///   the two calls are paired, and a sampled action whose transmission
    ///   failed is not recorded.
    /// - A non-finite observation is not silent: the supervisor logs the
    ///   fault and its safe command is transmitted before
    ///   [`TickError::NonFiniteObservation`] is returned.
    pub fn tick(&mut self) -> Result<TickTiming, TickError> {
        let now = self.clock.now();
        let compute_start = self.clock.now();

        let feedback_header = self
            .adapter
            .poll_feedback(&mut self.feedback)
            .map_err(TickError::Adapter)?;
        if let Some(header) = feedback_header {
            self.last_feedback_time = Some(header.timestamp);
        }
        self.read_sensors();
        self.feed_envelope();

        let observation_age = match self.last_feedback_time {
            Some(t) => now.since(t).ok().map(|(age, _)| age),
            None => None,
        };

        if let Err(error) = self
            .normalizer
            .normalize(&self.feedback, &mut self.normalized)
        {
            return Err(match error {
                VectorError::NotFinite { index } => {
                    let response =
                        self.escalate_unusable_observation(now, observation_age, index)?;
                    let timing = self.partial_timing(compute_start);
                    self.note_tick(timing, response);
                    TickError::NonFiniteObservation { index }
                }
                _ => TickError::ObservationWidth {
                    width: self.feedback.len(),
                },
            });
        }

        // An operator or scripted command, while one is pending, is what
        // this tick applies. The hook operation does not run on such a
        // tick: it is a training sampler, and recording an operator's
        // action as the policy's would poison the data it collects.
        let command_age = self.command_age_at(now);
        if let Some(age) = command_age {
            let source = self.operator_source;
            self.raw_action.copy_from_slice(&self.operator_command);
            let response =
                self.supervise_and_transmit(now, observation_age, source, command_age)?;
            if age > self.supervisor.command_expiration() {
                // Section 4.8: stale operator input is not held. The
                // supervisor has already escalated this tick; dropping the
                // command stops it being applied again on the next one.
                self.operator_stamp = None;
            }
            let compute_end = self.clock.now();
            let (compute_duration, _) = compute_end
                .since(compute_start)
                .unwrap_or((Duration::ZERO, Duration::ZERO));
            let timing = TickTiming {
                compute_duration,
                sensor_to_command_age: match self.last_feedback_time {
                    Some(t) => compute_end.since(t).ok().map(|(age, _)| age),
                    None => None,
                },
                // The operator is the upper tier on this tick, so the
                // command's own age is this tick's decision age in the
                // sense of SPECS.md Section 5.1.
                decision_age: Some(age),
                deadline_margin: self.budget - compute_duration,
            };
            self.note_tick(timing, response);
            return Ok(timing);
        }

        self.operation.observe_time(now);
        self.operation.before_tick(&self.normalized);
        let log_prob = match self.operation.select_action(
            &self.policy,
            &self.normalized,
            &mut self.raw_action,
            &mut self.scratch,
        ) {
            Ok(log_prob) => log_prob,
            Err(error) => {
                // A failed policy produced no usable action: supervise it as a
                // non-finite command so the declared safe response is sent.
                self.raw_action.fill(f64::NAN);
                let response =
                    self.supervise_and_transmit(now, observation_age, ControlSource::Policy, None)?;
                let timing = self.partial_timing(compute_start);
                self.note_tick(timing, response);
                return Err(TickError::Policy(error));
            }
        };

        let response =
            self.supervise_and_transmit(now, observation_age, ControlSource::Policy, None)?;
        self.operation.after_tick(&TickView {
            observation: &self.normalized,
            raw_action: &self.raw_action,
            command: &self.command,
            response,
            log_prob,
        });

        let compute_end = self.clock.now();
        let (compute_duration, _) = compute_end
            .since(compute_start)
            .unwrap_or((Duration::ZERO, Duration::ZERO));
        let sensor_to_command_age = match self.last_feedback_time {
            Some(t) => compute_end.since(t).ok().map(|(age, _)| age),
            None => None,
        };

        let timing = TickTiming {
            compute_duration,
            sensor_to_command_age,
            decision_age: self.operation.decision_age(compute_end),
            deadline_margin: self.budget - compute_duration,
        };
        self.note_tick(timing, response);
        Ok(timing)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use robot_hardware::device::AdapterError;
    use robot_hardware::loopback::LoopbackDevice;
    use robot_hardware::replay::{RecordedFrame, ReplayDevice};
    use robot_nn::layer::{Activation, Linear};
    use robot_supervisor::policy::FaultPolicy;
    use robot_supervisor::supervisor::CommandKind;
    use robot_supervisor::watchdog::LivenessState;
    use robot_types::time::{ClockId, SteppedClock, Timestamp};

    pub(crate) fn identity_policy() -> Mlp {
        let layer = Linear::new(2, 2, vec![1.0, 0.0, 0.0, 1.0], vec![0.0, 0.0]).unwrap();
        Mlp::new(vec![layer], vec![Activation::Identity]).unwrap()
    }

    /// A minimal two-joint profile, just enough for `Supervisor::new` to
    /// extract limits from. Not a claim about any real robot.
    pub(crate) fn two_joint_profile() -> robot_model::profile::RobotProfile {
        use robot_model::actuator::{
            ActuatorSpec, PdGains, ThermalLimits, TorqueSpeedEnvelope, Transmission,
        };
        use robot_model::joint::{JointKind, JointLimits, JointSpec};
        use robot_model::link::{LinkSpec, MassProperties};
        use robot_model::pose::RigidPose;
        use robot_model::profile::{FirmwareContract, PROFILE_SCHEMA_VERSION};
        use robot_types::frames::{FrameId, GravityConvention, Vec3};
        use robot_types::ids::{ActuatorId, JointId, LinkId, Name};
        use robot_types::schema::ExtensionTable;
        use robot_types::units::{
            Amperes, Celsius, Kilograms, NewtonMetres, Radians, RadiansPerSecond, Range,
        };

        let mut mp = MassProperties::MASSLESS;
        mp.mass = Kilograms(1.0);
        let link = |id: u32, name: &str| LinkSpec {
            id: LinkId::new(id),
            name: Name::new(name).unwrap(),
            mass: mp,
            collision: Vec::new(),
        };
        let joint = |id: u32, name: &str, parent: u32, child: u32| JointSpec {
            id: JointId::new(id),
            name: Name::new(name).unwrap(),
            kind: JointKind::Revolute,
            parent: LinkId::new(parent),
            child: LinkId::new(child),
            origin: RigidPose::IDENTITY,
            axis: Vec3::unit_z(),
            limits: JointLimits::bounded(
                Range::<Radians>::new(Radians(-3.0), Radians(3.0)).unwrap(),
                RadiansPerSecond(10.0),
                NewtonMetres(50.0),
            ),
            sign: 1.0,
            zero_offset: 0.0,
        };
        let actuator = |id: u32, name: &str, joint: u32| ActuatorSpec {
            id: ActuatorId::new(id),
            name: Name::new(name).unwrap(),
            joint: JointId::new(joint),
            transmission: Transmission::DIRECT,
            envelope: TorqueSpeedEnvelope {
                stall_torque: NewtonMetres(50.0),
                corner_speed: RadiansPerSecond(5.0),
                no_load_speed: RadiansPerSecond(10.0),
            },
            gains: Some(PdGains { kp: 1.0, kd: 0.1 }),
            command_latency: Duration::from_millis(1),
            thermal: ThermalLimits {
                limit: Celsius(80.0),
                ambient: Celsius(25.0),
                time_constant: Duration::from_secs(10),
                current_at_limit: Amperes(10.0),
            },
            current_uncertainty: Amperes(0.1),
        };
        robot_model::profile::RobotProfile {
            schema_version: PROFILE_SCHEMA_VERSION,
            name: Name::new("fixture-biped").unwrap(),
            profile_version: "1.0".to_owned(),
            joints: vec![joint(0, "left", 0, 1), joint(1, "right", 0, 2)],
            links: vec![link(0, "base"), link(1, "left-limb"), link(2, "right-limb")],
            actuators: vec![actuator(0, "left-motor", 0), actuator(1, "right-motor", 1)],
            sensors: Vec::new(),
            root_link: LinkId::new(0),
            gravity: GravityConvention::minus_z_standard(FrameId::WORLD),
            firmware: FirmwareContract {
                version: "1.0".to_owned(),
                command_expiration: Duration::from_millis(100),
                watchdog_timeout: Duration::from_millis(200),
                has_independent_estop: true,
                allowed_modes: vec![OperatingMode::HwSupported],
            },
            extensions: ExtensionTable::new(),
        }
    }

    /// A supervisor whose envelope monitor attests the mode's required
    /// interlocks closed: without one, a hardware mode is (correctly)
    /// refused with `InterlockOpen` on every tick.
    pub(crate) fn attested_supervisor(
        profile: &robot_model::profile::RobotProfile,
        mode: OperatingMode,
    ) -> Supervisor<8> {
        use robot_supervisor::envelope::{EnvelopeConfig, EnvelopeMonitor};
        use robot_types::units::Celsius;
        let mut s = Supervisor::new(
            profile,
            FaultPolicy::conservative_default(),
            FreshnessLimits {
                observation: Duration::from_millis(50),
                comms: Duration::from_millis(100),
            },
            CommandKind::Position,
        )
        .with_envelope(EnvelopeMonitor::new(
            profile,
            EnvelopeConfig {
                derate_start: 0.9,
                max_saturated_ticks: u32::MAX,
                contact_budgets: Vec::new(),
            },
        ))
        // `hw-supported` requires `Interlock::ReducedEnvelope`, which the
        // supervisor will not report closed unless an envelope is actually
        // loaded. Half of the profile's torque and velocity limits.
        .with_reduced_envelope(robot_supervisor::envelope::ReducedEnvelope::new(0.5, 0.5).unwrap());
        s.envelope_mut().unwrap().measure(
            &[0.0, 0.0],
            &[Celsius(25.0), Celsius(25.0)],
            &[],
            0.0,
            mode.required_interlocks(),
        );
        s
    }

    /// A loop whose interlocks are attested on every tick, which is what
    /// SPECS.md Section 12.2 requires: before the loop fed the envelope
    /// monitor, the attestation in `attested_supervisor` was made once at
    /// construction and then stood forever, so a loop could run a hardware
    /// mode for an hour on an interlock report taken before it started.
    fn build_attested_loop() -> ControlLoop<LoopbackDevice, SteppedClock, 8> {
        let mut loop_ = build_loop();
        loop_.set_closed_interlocks(OperatingMode::HwSupported.required_interlocks());
        loop_
    }

    fn build_loop() -> ControlLoop<LoopbackDevice, SteppedClock, 8> {
        let policy = identity_policy();
        let normalizer = Normalizer::new(2, 5.0);
        let profile = two_joint_profile();
        let mode = OperatingMode::HwSupported;
        let supervisor = attested_supervisor(&profile, mode);
        let adapter = LoopbackDevice::new(2, 0);
        let clock = SteppedClock::new(0, ClockId::Simulation);
        ControlLoop::new(ControlLoopConfig {
            policy,
            normalizer,
            supervisor,
            adapter,
            clock,
            mode,
            budget: Duration::from_millis(8),
            freshness: FreshnessLimits {
                observation: Duration::from_millis(50),
                comms: Duration::from_millis(100),
            },
        })
    }

    fn build_loop_in(mode: OperatingMode) -> ControlLoop<LoopbackDevice, SteppedClock, 8> {
        let profile = two_joint_profile();
        let supervisor = attested_supervisor(&profile, mode);
        ControlLoop::new(ControlLoopConfig {
            policy: identity_policy(),
            normalizer: Normalizer::new(2, 5.0),
            supervisor,
            adapter: LoopbackDevice::new(2, 0),
            clock: SteppedClock::new(0, ClockId::Simulation),
            mode,
            budget: Duration::from_millis(8),
            freshness: FreshnessLimits {
                observation: Duration::from_millis(50),
                comms: Duration::from_millis(100),
            },
        })
    }

    #[test]
    fn hw_shadow_disables_transmit_and_sends_nothing() {
        // SPECS.md Section 4: hw-shadow "disables transmit and verifies it
        // by loopback readback each tick". The loopback device starts with
        // transmit enabled; construction in hw-shadow must turn it off.
        let mut loop_ = build_loop_in(OperatingMode::HwShadow);
        assert!(!loop_.adapter.transmit_enabled());
        loop_.tick().unwrap();
        loop_.tick().unwrap();
        // Nothing reached the device: a poll finds no pending command.
        let mut sink = [0.0; 2];
        assert_eq!(loop_.adapter.poll_feedback(&mut sink).unwrap(), None);
        assert!(!loop_.adapter.transmit_enabled());
    }

    #[test]
    fn hw_shadow_with_transmit_enabled_is_a_tick_fault_and_never_re_enables() {
        let mut loop_ = build_loop_in(OperatingMode::HwShadow);
        // Something outside the loop re-enabled transmit between ticks.
        loop_.adapter.set_transmit_enabled(true);
        assert!(matches!(
            loop_.tick(),
            Err(TickError::TransmitEnabledInShadow)
        ));
        // The loop reports it and sends nothing; it does not silently flip
        // the flag either way as a "fallback".
        let mut sink = [0.0; 2];
        assert_eq!(loop_.adapter.poll_feedback(&mut sink).unwrap(), None);
        assert!(loop_.adapter.transmit_enabled());
    }

    #[test]
    fn a_tick_with_no_feedback_yet_still_produces_a_safe_command() {
        let mut loop_ = build_loop();
        let timing = loop_.tick().unwrap();
        // No feedback was ever sent to the loopback device, so observation
        // age is unmeasurable; the supervisor must still produce *something*
        // rather than panicking or blocking.
        assert!(timing.sensor_to_command_age.is_none());
        assert!(timing.compute_duration.nanos() >= 0);
    }

    #[test]
    fn feedback_through_the_loopback_device_is_consumed_next_tick() {
        let mut loop_ = build_loop();
        // Prime the loopback device so the first poll has something to read.
        loop_
            .adapter
            .send_command(&[0.1, -0.1], loop_.clock.now())
            .unwrap();
        let timing = loop_.tick().unwrap();
        assert!(timing.sensor_to_command_age.is_some());
    }

    #[test]
    fn deadline_margin_reflects_the_configured_budget() {
        let mut loop_ = build_loop();
        let timing = loop_.tick().unwrap();
        // A stepped clock with no advancement reports zero compute duration,
        // so the margin should equal the full budget.
        assert_eq!(timing.deadline_margin, Duration::from_millis(8));
    }

    /// A policy that is not `Mlp`, to show the loop accepts any `Policy`.
    struct ConstantPolicy;

    impl Policy for ConstantPolicy {
        fn input_width(&self) -> usize {
            2
        }

        fn output_width(&self) -> usize {
            2
        }

        fn scratch_len(&self) -> usize {
            0
        }

        fn act(
            &self,
            _observation: &[f64],
            action: &mut [f64],
            _scratch: &mut Scratch,
        ) -> Result<(), robot_nn::mlp::MlpError> {
            action.fill(0.25);
            Ok(())
        }
    }

    #[derive(Default)]
    struct CountingOp {
        ticks: usize,
    }

    impl<P: Policy> LoopOperation<P> for CountingOp {
        fn after_tick(&mut self, _tick: &TickView<'_>) {
            self.ticks += 1;
        }
    }

    fn build_loop_with<P: Policy, O: LoopOperation<P>>(
        policy: P,
        operation: O,
    ) -> ControlLoop<LoopbackDevice, SteppedClock, 8, P, O> {
        let normalizer = Normalizer::new(2, 5.0);
        let profile = two_joint_profile();
        let mode = OperatingMode::HwSupported;
        let supervisor = attested_supervisor(&profile, mode);
        let adapter = LoopbackDevice::new(2, 0);
        let clock = SteppedClock::new(0, ClockId::Simulation);
        ControlLoop::with_operation(
            ControlLoopConfig {
                policy,
                normalizer,
                supervisor,
                adapter,
                clock,
                mode,
                budget: Duration::from_millis(8),
                freshness: FreshnessLimits {
                    observation: Duration::from_millis(50),
                    comms: Duration::from_millis(100),
                },
            },
            operation,
        )
    }

    #[test]
    fn external_policy_and_hook_run_without_editing_the_loop() {
        let mut loop_ = build_loop_with(ConstantPolicy, CountingOp::default());
        loop_.tick().unwrap();
        loop_.tick().unwrap();
        assert_eq!(loop_.operation().ticks, 2);
    }

    #[test]
    fn installed_operation_is_reachable_through_operation_mut() {
        let mut loop_ = build_loop_with(identity_policy(), CountingOp::default());
        loop_.operation_mut().ticks = 10;
        loop_.tick().unwrap();
        assert_eq!(loop_.operation().ticks, 11);
    }

    #[test]
    fn experience_recorder_captures_one_transition_per_tick() {
        let recorder = crate::operation::ExperienceRecorder::new(2, 2, 4);
        let mut loop_ = build_loop_with(identity_policy(), recorder);
        loop_.tick().unwrap();
        loop_.tick().unwrap();
        assert_eq!(loop_.operation().len(), 2);
        assert!(loop_.operation().last().is_some());
    }

    /// Builds the loop like `build_loop_with`, but returns the construction
    /// error instead of panicking.
    fn try_build<P: Policy, O: LoopOperation<P>>(
        policy: P,
        normalizer_width: usize,
        operation: O,
    ) -> Result<ControlLoop<LoopbackDevice, SteppedClock, 8, P, O>, ConfigError> {
        try_build_with_adapter_width(policy, normalizer_width, 2, operation)
    }

    fn try_build_with_adapter_width<P: Policy, O: LoopOperation<P>>(
        policy: P,
        normalizer_width: usize,
        adapter_width: usize,
        operation: O,
    ) -> Result<ControlLoop<LoopbackDevice, SteppedClock, 8, P, O>, ConfigError> {
        let profile = two_joint_profile();
        let mode = OperatingMode::HwSupported;
        let supervisor = attested_supervisor(&profile, mode);
        ControlLoop::try_with_operation(
            ControlLoopConfig {
                policy,
                normalizer: Normalizer::new(normalizer_width, 5.0),
                supervisor,
                adapter: LoopbackDevice::new(adapter_width, 0),
                clock: SteppedClock::new(0, ClockId::Simulation),
                mode,
                budget: Duration::from_millis(8),
                freshness: FreshnessLimits {
                    observation: Duration::from_millis(50),
                    comms: Duration::from_millis(100),
                },
            },
            operation,
        )
    }

    fn build_loop_with_replay<P: Policy, O: LoopOperation<P>>(
        policy: P,
        operation: O,
        feedback: [f64; 2],
    ) -> ControlLoop<ReplayDevice, SteppedClock, 8, P, O> {
        build_loop_with_replay_in(OperatingMode::HwSupported, policy, operation, feedback)
    }

    fn build_loop_with_replay_in<P: Policy, O: LoopOperation<P>>(
        mode: OperatingMode,
        policy: P,
        operation: O,
        feedback: [f64; 2],
    ) -> ControlLoop<ReplayDevice, SteppedClock, 8, P, O> {
        let profile = two_joint_profile();
        let supervisor = attested_supervisor(&profile, mode);
        let adapter = ReplayDevice::new(
            2,
            vec![RecordedFrame {
                values: feedback.to_vec(),
                timestamp: Timestamp::sampling(0, ClockId::Simulation),
                is_sampling_instant: true,
            }],
        )
        .unwrap();
        ControlLoop::with_operation(
            ControlLoopConfig {
                policy,
                normalizer: Normalizer::new(2, 5.0),
                supervisor,
                adapter,
                clock: SteppedClock::new(0, ClockId::Simulation),
                mode,
                budget: Duration::from_millis(8),
                freshness: FreshnessLimits {
                    observation: Duration::from_millis(50),
                    comms: Duration::from_millis(100),
                },
            },
            operation,
        )
    }

    #[test]
    fn the_tactical_tier_runs_inside_the_loop_and_reports_decision_age() {
        use crate::tactical::{SkillBank, TacticalConfig, TacticalOperation};
        use robot_skills::descriptor::{EmbeddingVersion, SkillDescriptor, SkillId};
        use robot_skills::index::ExactIndex;
        use robot_skills::selection::{
            FeasibilityState, GuardTable, Selector, SelectorConfig, Stance,
        };
        use robot_skills::tiers::{Router, WorkingSet};
        use robot_types::ids::Name;
        use robot_types::tier::Generation;

        let skill = |id: u32| SkillDescriptor {
            id: SkillId(id),
            name: Name::new(&format!("s{id}")).unwrap(),
            tags: Vec::new(),
            embedding: vec![0.0],
            embedding_version: EmbeddingVersion(1),
            embodiment_compatibility: Vec::new(),
            initiation_guards: Vec::new(),
            termination_condition: Name::new("done").unwrap(),
            expected_duration: Duration::from_millis(100),
            assumes_ground_contact: true,
            supported_disturbances: Vec::new(),
            inference_memory_bytes: 0,
            outgoing_transitions: Vec::new(),
        };
        fn features(obs: &[f64], out: &mut [f64]) {
            out[0] = obs[0];
        }
        fn feasible(_: &[f64]) -> FeasibilityState {
            FeasibilityState {
                stance: Stance::Double,
                joint_speed_fraction: 0.0,
                support_available: false,
                actuator_health: 1.0,
                opponent_distance: None,
                falling: false,
                ..FeasibilityState::default()
            }
        }
        let mut router = Router::new();
        router.install(WorkingSet::new(
            Generation(2),
            ExactIndex::build(1, vec![(SkillId(1), vec![0.0])]).unwrap(),
            vec![SkillId(1)],
        ));
        let selector = Selector::new(
            SelectorConfig {
                ood_distance: 100.0,
                min_margin: 0.0,
                hysteresis: 0.0,
                min_dwell_ns: 0,
                proposal_ttl_ns: 100_000_000,
                recovery: None,
            },
            vec![skill(1)],
            GuardTable::default(),
            1,
        );
        let op = TacticalOperation::new(
            TacticalConfig {
                policy_period: Duration::from_millis(10),
                tactical_period: Duration::from_millis(40),
                proposal_ttl: Duration::from_millis(100),
            },
            selector,
            router,
            1,
            features,
            feasible,
        )
        .unwrap();
        let bank = SkillBank::new(vec![(SkillId(1), identity_policy())], SkillId(1)).unwrap();
        let mut loop_ =
            build_loop_with_replay_in(OperatingMode::OfflineReplay, bank, op, [0.1, 0.2]);
        let timing = loop_.tick().unwrap();
        assert!(timing.decision_age.is_some());
        assert_eq!(loop_.operation().stats.decisions, 1);
    }

    #[test]
    fn a_temperature_tap_reaches_the_supervisor() {
        let mut loop_ =
            build_loop_with_replay(identity_policy(), crate::operation::NoOp, [500.0, 0.0])
                .with_sensors(SensorTaps {
                    temperatures: vec![0, 1],
                    contacts: Vec::new(),
                    permitted_contacts: Vec::new(),
                })
                .unwrap();
        let _ = loop_.tick();
        let over = loop_
            .supervisor_log()
            .entries()
            .iter()
            .flatten()
            .any(|f| matches!(f, robot_supervisor::fault::Fault::OverTemperature { .. }));
        assert!(over, "{:?}", loop_.supervisor_log().entries());
    }

    #[test]
    fn a_contact_tap_classifies_with_hysteresis_and_a_bad_tap_is_refused() {
        use robot_perception::contact::{ContactClassifier, ContactThresholds};
        use robot_types::units::Newtons;
        let site = ContactSiteId::new(3);
        let classifier = ContactClassifier::new(
            site,
            ContactThresholds::new(Newtons(20.0), Newtons(5.0)).unwrap(),
        );
        let mut loop_ =
            build_loop_with_replay(identity_policy(), crate::operation::NoOp, [0.0, 40.0])
                .with_sensors(SensorTaps {
                    temperatures: Vec::new(),
                    contacts: vec![(site, 1, classifier.clone())],
                    permitted_contacts: vec![site],
                })
                .unwrap();
        let _ = loop_.tick();
        assert_eq!(loop_.active_contacts(), &[site]);
        let bad = build_loop_with_replay(identity_policy(), crate::operation::NoOp, [0.0, 0.0])
            .with_sensors(SensorTaps {
                temperatures: vec![7],
                contacts: Vec::new(),
                permitted_contacts: Vec::new(),
            });
        assert!(matches!(
            bad,
            Err(ConfigError::SensorTap { index: 7, width: 2 })
        ));
    }

    /// A policy whose every evaluation fails.
    struct FailingPolicy;

    impl Policy for FailingPolicy {
        fn input_width(&self) -> usize {
            2
        }

        fn output_width(&self) -> usize {
            2
        }

        fn scratch_len(&self) -> usize {
            0
        }

        fn act(
            &self,
            _observation: &[f64],
            _action: &mut [f64],
            _scratch: &mut Scratch,
        ) -> Result<(), robot_nn::mlp::MlpError> {
            Err(robot_nn::mlp::MlpError::Empty)
        }
    }

    /// A policy of configurable widths that always outputs zeros, for the
    /// construction checks.
    struct SizedPolicy {
        input: usize,
        output: usize,
    }

    impl Policy for SizedPolicy {
        fn input_width(&self) -> usize {
            self.input
        }

        fn output_width(&self) -> usize {
            self.output
        }

        fn scratch_len(&self) -> usize {
            0
        }

        fn act(
            &self,
            _observation: &[f64],
            action: &mut [f64],
            _scratch: &mut Scratch,
        ) -> Result<(), robot_nn::mlp::MlpError> {
            action.fill(0.0);
            Ok(())
        }
    }

    /// SPECS.md Section 4.7: teleoperation and scripted control are bound
    /// by the same envelope and supervisor as the enclosing hardware mode.
    /// The operator's command displaces the policy's, and takes the same
    /// path to the device.
    #[test]
    fn an_operator_command_displaces_the_policy_and_is_still_supervised() {
        let mut loop_ = build_attested_loop();
        nominal_tick(&mut loop_);
        assert_eq!(loop_.command, vec![0.1, -0.1], "the policy's own output");

        let issued = loop_.clock.now();
        loop_
            .submit_command(&[0.4, -0.4], issued, ControlSource::Teleoperation)
            .unwrap();
        assert!(loop_.command_pending());
        nominal_tick(&mut loop_);
        assert_eq!(
            loop_.command,
            vec![0.4, -0.4],
            "the operator's command, not the policy's"
        );

        // And it is clamped by the same limits: the fixture's position
        // range is [-3, 3] rad, so an out-of-range operator command is
        // clamped exactly as a policy command would be, not passed through.
        loop_
            .submit_command(&[9.0, -9.0], loop_.clock.now(), ControlSource::Scripted)
            .unwrap();
        nominal_tick(&mut loop_);
        assert_eq!(loop_.command, vec![3.0, -3.0]);

        loop_.clear_command();
        assert!(!loop_.command_pending());
        nominal_tick(&mut loop_);
        assert_ne!(
            loop_.command,
            vec![3.0, -3.0],
            "with the operator stood down its command is no longer applied"
        );
        assert_eq!(
            loop_.command, loop_.raw_action,
            "the policy's own action drives the tick again"
        );
    }

    /// SPECS.md Section 4.8: command expiry stops motion, and stale
    /// operator input is not held. The loop drops the command rather than
    /// re-applying it on the next tick.
    #[test]
    fn an_expired_operator_command_stops_motion_and_is_not_held() {
        use robot_supervisor::fault::Fault;

        let mut loop_ = build_attested_loop();
        let issued = loop_.clock.now();
        loop_
            .submit_command(&[0.4, -0.4], issued, ControlSource::Teleoperation)
            .unwrap();

        // The profile's firmware expiry is 100 ms; step the clock past it.
        loop_.clock.advance(Duration::from_millis(101));
        nominal_tick(&mut loop_);
        assert_eq!(loop_.command, vec![0.0, 0.0], "expiry stops motion");
        assert!(loop_
            .supervisor_log()
            .entries()
            .iter()
            .flatten()
            .any(|f| matches!(f, Fault::CommandExpired { .. })));
        assert!(
            !loop_.command_pending(),
            "the stale command is dropped, not held"
        );

        // The next tick is the policy's again: no expiry fault, because
        // there is no longer a command to be stale. (The commanded values
        // are not asserted here: the loopback device still holds the echo
        // of the stop this loop transmitted, so the next observation is
        // that stop, not the value just submitted.)
        nominal_tick(&mut loop_);
        assert!(!loop_
            .supervisor_log()
            .entries()
            .iter()
            .flatten()
            .any(|f| matches!(f, Fault::CommandExpired { .. })));
    }

    /// A malformed command is refused at submission, where it is a
    /// property of the message, rather than reaching the tick path.
    #[test]
    fn a_misshapen_or_non_finite_operator_command_is_refused_at_submission() {
        let mut loop_ = build_attested_loop();
        let now = loop_.clock.now();
        assert_eq!(
            loop_.submit_command(&[0.1], now, ControlSource::Teleoperation),
            Err(CommandRefused::Width {
                expected: 2,
                found: 1
            })
        );
        assert_eq!(
            loop_.submit_command(&[0.1, f64::NAN], now, ControlSource::Teleoperation),
            Err(CommandRefused::NotFinite { index: 1 })
        );
        assert!(
            !loop_.command_pending(),
            "a refused command leaves nothing pending"
        );
    }

    /// SPECS.md Section 12.2 requires every interlock a mode needs to be
    /// *reported* closed, which is a per-tick statement about now, not a
    /// fact established once at startup. A loop that stops renewing the
    /// report must stop the robot.
    #[test]
    fn a_hardware_mode_stops_when_the_interlock_report_is_not_renewed() {
        use robot_supervisor::fault::Fault;

        let mut loop_ = build_loop();
        loop_
            .adapter
            .send_command(&[0.1, -0.1], loop_.clock.now())
            .unwrap();
        loop_.tick().unwrap();
        assert_eq!(
            loop_.command,
            vec![0.0, 0.0],
            "no interlock report this tick, so hw-supported cannot run"
        );
        assert!(loop_
            .supervisor_log()
            .entries()
            .iter()
            .flatten()
            .any(|f| matches!(f, Fault::InterlockOpen { .. })));
    }

    /// One nominal tick: fresh feedback and a renewed interlock report.
    /// Both are needed — with nothing pending the loopback device reports no
    /// feedback header, the observation reads as stale, and the supervisor
    /// escalates, which would make every tick an incident.
    fn nominal_tick(loop_: &mut ControlLoop<LoopbackDevice, SteppedClock, 8>) {
        loop_.set_closed_interlocks(OperatingMode::HwSupported.required_interlocks());
        let now = loop_.clock.now();
        loop_.adapter.send_command(&[0.1, -0.1], now).unwrap();
        loop_.tick().unwrap();
    }

    /// The channel of SPECS.md Section 5, end to end: a tick the supervisor
    /// escalates freezes the preceding window and collects the following
    /// one, and the capture is drained off the control path.
    #[test]
    fn an_escalating_tick_captures_the_window_around_it() {
        let mut loop_ = build_attested_loop();
        for _ in 0..4 {
            nominal_tick(&mut loop_);
            assert_eq!(loop_.command, vec![0.1, -0.1], "this tick is nominal");
        }
        assert!(
            loop_.take_incident().is_none(),
            "nominal ticks trigger nothing"
        );
        assert_eq!(loop_.dropped_incidents(), 0);

        // A person in the exclusion zone: an emergency stop, and the tick
        // the capture is anchored on.
        loop_.report_presence(Some(PresenceSource::AreaSensor));
        nominal_tick(&mut loop_);
        let trigger_tick = loop_.tick_index - 1;
        loop_.report_presence(None);

        for _ in 0..INCIDENT_POST {
            nominal_tick(&mut loop_);
        }

        let incident = loop_.take_incident().expect("the capture completed");
        assert_eq!(incident.reason, Response::EmergencyStop.id());
        assert_eq!(incident.at_tick, trigger_tick);
        let before: Vec<u64> = incident.before.iter().flatten().map(|r| r.tick).collect();
        let after: Vec<u64> = incident.after.iter().flatten().map(|r| r.tick).collect();
        assert_eq!(
            before.last().copied(),
            Some(trigger_tick - 1),
            "the pre-event window ends on the tick before the trigger"
        );
        assert_eq!(
            after.first().copied(),
            Some(trigger_tick),
            "the triggering tick is the first of the post-event window"
        );
        assert_eq!(after.len(), INCIDENT_POST);
        assert_eq!(
            incident.after[0].map(|r| r.response),
            Some(Response::EmergencyStop),
            "the captured record carries the response that triggered it"
        );
        assert!(loop_.take_incident().is_none(), "the channel is freed");
    }

    /// Section 5 again: "Log overflow must never block actuation; emit
    /// dropped-record counts." A standing fault triggers on every tick; the
    /// channel holds one capture and counts the rest.
    #[test]
    fn triggers_arriving_during_a_capture_are_counted_not_queued() {
        let mut loop_ = build_attested_loop();
        loop_.report_presence(Some(PresenceSource::Operator));
        for _ in 0..8 {
            nominal_tick(&mut loop_);
        }
        assert!(
            loop_.dropped_incidents() >= 7,
            "one capture, the rest counted: {}",
            loop_.dropped_incidents()
        );
    }

    /// A presence report is not a policy input: it reaches the supervisor
    /// and stops the robot while the observation and the policy are
    /// perfectly healthy.
    #[test]
    fn a_person_in_the_area_stops_an_otherwise_healthy_loop() {
        use robot_supervisor::fault::Fault;

        let mut loop_ = build_attested_loop();
        nominal_tick(&mut loop_);
        assert_eq!(loop_.command, vec![0.1, -0.1]);

        loop_.report_presence(Some(PresenceSource::BoundaryContact));
        nominal_tick(&mut loop_);
        assert_eq!(loop_.command, vec![0.0, 0.0]);
        assert_eq!(loop_.presence(), Some(PresenceSource::BoundaryContact));
        assert!(loop_
            .supervisor_log()
            .entries()
            .iter()
            .flatten()
            .any(|f| matches!(f, Fault::PersonInArea { .. })));
    }

    /// The envelope feed of SPECS.md Section 12.2: contact energy is
    /// integrated from measured power by the supervisor, outside the
    /// policy, and trips its budget. Before the loop fed the monitor this
    /// check could not fire at all on the control path.
    #[test]
    fn the_envelope_feed_integrates_contact_energy_until_the_budget_trips() {
        use robot_supervisor::envelope::{EnvelopeConfig, EnvelopeMonitor};
        use robot_supervisor::fault::Fault;
        use robot_types::units::Celsius;

        let profile = two_joint_profile();
        let site = ContactSiteId::new(1);
        let mode = OperatingMode::HwSupported;
        let mut supervisor = Supervisor::<8>::new(
            &profile,
            FaultPolicy::conservative_default(),
            FreshnessLimits {
                observation: Duration::from_millis(50),
                comms: Duration::from_millis(100),
            },
            CommandKind::Position,
        )
        .with_envelope(EnvelopeMonitor::new(
            &profile,
            EnvelopeConfig {
                derate_start: 0.9,
                max_saturated_ticks: u32::MAX,
                // 2 mJ: two ticks of 1 W over a 1 ms period.
                contact_budgets: vec![(site, 0.002)],
            },
        ));
        supervisor.envelope_mut().unwrap().measure(
            &[0.0, 0.0],
            &[Celsius(25.0), Celsius(25.0)],
            &[],
            0.0,
            mode.required_interlocks(),
        );
        let mut loop_ = ControlLoop::new(ControlLoopConfig {
            policy: identity_policy(),
            normalizer: Normalizer::new(2, 5.0),
            supervisor,
            adapter: LoopbackDevice::new(2, 0),
            clock: SteppedClock::new(0, ClockId::Simulation),
            mode,
            budget: Duration::from_millis(8),
            freshness: FreshnessLimits {
                observation: Duration::from_millis(50),
                comms: Duration::from_millis(100),
            },
        })
        .with_safety_taps(SafetyTaps {
            joint_speeds: vec![0, 1],
            // Feedback entry 0 doubles as the site's contact power in this
            // fixture; the loopback device echoes the command, so the
            // commanded value is the measured watts on the next tick.
            contact_power: vec![(site, 0)],
            tick_period: Duration::from_millis(1),
            closed_interlocks: mode.required_interlocks().to_vec(),
        })
        .unwrap();
        assert!(loop_.envelope_is_fed());

        let mut tripped = None;
        for tick in 0..6 {
            loop_.set_closed_interlocks(mode.required_interlocks());
            loop_
                .adapter
                .send_command(&[1.0, 0.0], loop_.clock.now())
                .unwrap();
            loop_.tick().unwrap();
            if loop_
                .supervisor_log()
                .entries()
                .iter()
                .flatten()
                .any(|f| matches!(f, Fault::ContactEnergyExceeded { .. }))
            {
                tripped = Some(tick);
                break;
            }
        }
        assert!(
            tripped.is_some(),
            "1 W over 1 ms ticks must exhaust a 2 mJ budget"
        );
        assert_eq!(loop_.command, vec![0.0, 0.0], "the budget trip stops it");
    }

    #[test]
    fn default_policy_command_is_the_policy_output_for_a_fixed_observation() {
        let mut loop_ = build_attested_loop();
        loop_
            .adapter
            .send_command(&[0.1, -0.1], loop_.clock.now())
            .unwrap();
        loop_.tick().unwrap();
        // Fresh normalizer is the identity and the identity policy passes it
        // through, so the supervised command equals the observation.
        assert_eq!(loop_.command, vec![0.1, -0.1]);
    }

    #[test]
    fn a_nan_observation_is_a_tick_error_not_a_panic() {
        let mut loop_ = build_loop();
        loop_
            .adapter
            .send_command(&[f64::NAN, 0.0], loop_.clock.now())
            .unwrap();
        assert!(matches!(
            loop_.tick(),
            Err(TickError::NonFiniteObservation { index: 0 })
        ));
        loop_
            .adapter
            .send_command(&[0.1, -0.1], loop_.clock.now())
            .unwrap();
        assert!(loop_.tick().is_ok());
    }

    #[test]
    fn a_nan_observation_is_a_supervisor_fault_and_transmits_the_safe_command() {
        use robot_supervisor::fault::Fault;

        let mut loop_ = build_attested_loop();
        // A good tick first, so a non-zero last command exists.
        loop_
            .adapter
            .send_command(&[0.1, -0.1], loop_.clock.now())
            .unwrap();
        loop_.tick().unwrap();
        // Drain the echo of that tick's own command.
        let mut sink = [0.0; 2];
        loop_.adapter.poll_feedback(&mut sink).unwrap();
        assert_eq!(sink, [0.1, -0.1]);

        loop_
            .adapter
            .send_command(&[0.1, f64::INFINITY], loop_.clock.now())
            .unwrap();
        assert_eq!(
            loop_.tick().err(),
            Some(TickError::NonFiniteObservation { index: 1 })
        );

        // The supervisor saw it and logged it with the index.
        assert!(loop_
            .supervisor_log()
            .entries()
            .contains(&Some(Fault::NonFiniteObservation { index: 1 })));
        // The conservative policy escalates it to an emergency stop, so the
        // command that went out is all zeros, not a value derived from the
        // bad observation and not silence.
        assert_eq!(loop_.command, vec![0.0, 0.0]);
        loop_.adapter.poll_feedback(&mut sink).unwrap();
        assert_eq!(sink, [0.0, 0.0]);
    }

    #[test]
    fn a_nan_observation_skips_the_hooks_and_the_policy() {
        let mut loop_ = build_loop_with(ConstantPolicy, CountingOp::default());
        loop_
            .adapter
            .send_command(&[f64::NAN, 0.0], loop_.clock.now())
            .unwrap();
        assert!(loop_.tick().is_err());
        assert_eq!(loop_.operation().ticks, 0);
        assert_eq!(loop_.raw_action, vec![0.0, 0.0]);
    }

    #[test]
    fn a_failed_policy_is_supervised_and_sends_the_safe_command() {
        use robot_supervisor::fault::Fault;
        use robot_types::ids::JointId;

        #[derive(Default)]
        struct PairCounter {
            before: usize,
            after: usize,
        }
        impl<P: Policy> LoopOperation<P> for PairCounter {
            fn before_tick(&mut self, _observation: &[f64]) {
                self.before += 1;
            }
            fn after_tick(&mut self, _tick: &TickView<'_>) {
                self.after += 1;
            }
        }
        let mut loop_ = build_loop_with(FailingPolicy, PairCounter::default());
        assert!(matches!(
            loop_.tick(),
            Err(TickError::Policy(robot_nn::mlp::MlpError::Empty))
        ));
        assert_eq!(loop_.operation().before, 1);
        assert_eq!(loop_.operation().after, 0);
        // The failure is a supervisor fault on every joint, not silence.
        for joint in [0, 1] {
            assert!(loop_
                .supervisor_log()
                .entries()
                .contains(&Some(Fault::NonFiniteCommand {
                    joint: JointId::new(joint),
                })));
        }
        // The conservative policy's emergency stop is transmitted: zeros.
        assert_eq!(loop_.command, vec![0.0, 0.0]);
        let mut sink = [0.0; 2];
        loop_.adapter.poll_feedback(&mut sink).unwrap();
        assert_eq!(sink, [0.0, 0.0]);
    }

    #[test]
    fn adapter_send_failure_takes_precedence_over_non_finite_observation() {
        use robot_supervisor::fault::Fault;

        let mut loop_ = build_loop_with_replay(identity_policy(), NoOp, [f64::NAN, 0.0]);
        assert!(matches!(
            loop_.tick(),
            Err(TickError::Adapter(AdapterError::TransmitDisabled))
        ));
        assert!(loop_
            .supervisor_log()
            .entries()
            .contains(&Some(Fault::NonFiniteObservation { index: 0 })));
    }

    #[test]
    fn adapter_send_failure_takes_precedence_over_policy_failure() {
        use robot_supervisor::fault::Fault;
        use robot_types::ids::JointId;

        let mut loop_ = build_loop_with_replay(FailingPolicy, NoOp, [0.0, 0.0]);
        assert!(matches!(
            loop_.tick(),
            Err(TickError::Adapter(AdapterError::TransmitDisabled))
        ));
        for joint in [0, 1] {
            assert!(loop_
                .supervisor_log()
                .entries()
                .contains(&Some(Fault::NonFiniteCommand {
                    joint: JointId::new(joint),
                })));
        }
    }

    #[test]
    fn the_tick_path_reuses_its_buffers_across_ticks() {
        // Safe in-repo regression evidence for SPECS.md Section 5 (the crate
        // forbids `unsafe`, so a counting allocator cannot live here): every
        // working buffer keeps its address and capacity, and the recorder's
        // capacity does not move, across many ticks with sampling and
        // recording installed.
        let operation = (
            crate::operation::SamplingToggle::new(robot_types::rng::SeedStream::new(7, 0), true),
            crate::operation::ExperienceRecorder::new(2, 2, 4),
        );
        let mut loop_ = build_loop_with(crate::operation::tests::identity_gaussian(), operation);
        loop_
            .adapter
            .send_command(&[0.1, -0.1], loop_.clock.now())
            .unwrap();
        loop_.tick().unwrap();
        fn addresses<P: Policy, O: LoopOperation<P>>(
            l: &ControlLoop<LoopbackDevice, SteppedClock, 8, P, O>,
        ) -> [(usize, usize); 4] {
            [
                (l.feedback.as_ptr() as usize, l.feedback.capacity()),
                (l.normalized.as_ptr() as usize, l.normalized.capacity()),
                (l.raw_action.as_ptr() as usize, l.raw_action.capacity()),
                (l.command.as_ptr() as usize, l.command.capacity()),
            ]
        }
        let before = addresses(&loop_);
        for _ in 0..50 {
            loop_.tick().unwrap();
        }
        assert_eq!(addresses(&loop_), before);
        assert_eq!(loop_.operation().1.capacity(), 4);
        assert_eq!(loop_.operation().1.len(), 4);
    }

    #[test]
    fn a_policy_error_is_a_tick_error_not_a_panic() {
        let mut loop_ = build_loop_with(FailingPolicy, NoOp);
        assert!(matches!(
            loop_.tick(),
            Err(TickError::Policy(robot_nn::mlp::MlpError::Empty))
        ));
    }

    #[test]
    fn an_operation_that_does_not_fit_the_policy_is_rejected_at_construction() {
        let recorder = crate::operation::ExperienceRecorder::new(3, 2, 4);
        assert_eq!(
            try_build(identity_policy(), 2, recorder).err(),
            Some(ConfigError::Operation(WidthMismatch {
                component: "observation",
                expected: 2,
                found: 3,
            }))
        );
    }

    #[test]
    fn a_supervisor_that_does_not_fit_the_policy_is_rejected_at_construction() {
        let wide = SizedPolicy {
            input: 2,
            output: 3,
        };
        assert_eq!(
            try_build(wide, 2, NoOp).err(),
            Some(ConfigError::Supervisor {
                expected: 3,
                found: 2,
            })
        );
    }

    #[test]
    fn an_adapter_that_does_not_fit_either_policy_width_is_rejected_at_construction() {
        assert_eq!(
            try_build_with_adapter_width(
                SizedPolicy {
                    input: 3,
                    output: 2,
                },
                3,
                3,
                NoOp,
            )
            .err(),
            Some(ConfigError::Adapter {
                component: AdapterComponent::Output,
                expected: 2,
                found: 3,
            })
        );

        let unequal_width_policy = SizedPolicy {
            input: 3,
            output: 2,
        };
        assert_eq!(
            try_build_with_adapter_width(unequal_width_policy, 3, 2, NoOp).err(),
            Some(ConfigError::Adapter {
                component: AdapterComponent::Input,
                expected: 3,
                found: 2,
            })
        );
    }

    #[test]
    fn a_normalizer_that_does_not_fit_the_policy_is_rejected_at_construction() {
        assert_eq!(
            try_build(identity_policy(), 3, NoOp).err(),
            Some(ConfigError::Normalizer {
                expected: 2,
                found: 3,
            })
        );
    }

    #[test]
    fn sampling_and_recording_run_together_through_the_loop() {
        let policy = crate::operation::tests::identity_gaussian();
        let operation = (
            crate::operation::SamplingToggle::new(robot_types::rng::SeedStream::new(5, 0), true),
            crate::operation::ExperienceRecorder::new(2, 2, 8),
        );
        let mut loop_ = build_loop_with(policy, operation);
        for _ in 0..3 {
            loop_.tick().unwrap();
        }
        let recorder = &loop_.operation().1;
        assert_eq!(recorder.len(), 3);
        let last = recorder.last().unwrap();
        assert!(last.log_prob.is_some_and(f64::is_finite));
        assert_ne!(last.raw_action, &[0.0, 0.0][..]);
    }
    /// SPECS.md Section 5 requires "a watchdog independent of the policy
    /// process". The loop's whole part in that is a kick per completed
    /// tick; the watchdog that reads it is the `robot-watchdog` process,
    /// and nothing in this process can stand in for it.
    #[test]
    fn a_completed_tick_kicks_the_liveness_state_the_watchdog_reads() {
        let state = Arc::new(LivenessState::new(ClockId::Simulation));
        let mut loop_ = build_attested_loop()
            .with_liveness(Arc::clone(&state), Duration::from_millis(50))
            .unwrap();
        assert!(!state.has_kicked(), "nothing has ticked yet");

        loop_.clock.advance(Duration::from_millis(1));
        loop_.tick().unwrap();
        assert!(state.has_kicked());
        let first = state.frame(1);
        assert_eq!(first.tick, 1, "the tick counter the watchdog watches");
        assert_eq!(first.mode, OperatingMode::HwSupported, "mode asserted");

        loop_.clock.advance(Duration::from_millis(1));
        loop_.tick().unwrap();
        assert_eq!(state.frame(2).tick, 2);
        assert!(
            state.frame(2).stamp_nanos > first.stamp_nanos,
            "the stamp advances with the loop's own clock"
        );
        assert_eq!(state.clock_mismatches(), 0);
    }

    /// A tick that fails still transmitted the supervisor's safe command,
    /// so the loop is alive and says so. The watchdog's business is a loop
    /// that has stopped, not one that is refusing commands.
    #[test]
    fn a_tick_that_ends_in_an_escalation_still_kicks() {
        let state = Arc::new(LivenessState::new(ClockId::Simulation));
        let mut loop_ = build_attested_loop()
            .with_liveness(Arc::clone(&state), Duration::from_millis(50))
            .unwrap();
        loop_
            .adapter
            .send_command(&[f64::NAN, 0.0], loop_.clock.now())
            .unwrap();
        loop_.clock.advance(Duration::from_millis(1));
        assert!(matches!(
            loop_.tick(),
            Err(TickError::NonFiniteObservation { .. })
        ));
        assert_eq!(state.frame(1).tick, 1, "the loop is alive and reported it");
    }

    /// The interlock is a watchdog *outside this process* being alive and
    /// watching (SPECS.md Section 12.2). The only evidence of that
    /// available here is the acknowledgement read back, so an attestation
    /// without one is dropped — and it ages out, because a watchdog that
    /// has itself died is not an interlock either.
    #[test]
    fn the_independent_watchdog_interlock_is_attested_only_while_a_watchdog_acknowledges() {
        let mut unwatched = build_loop();
        unwatched
            .set_closed_interlocks(&[Interlock::EmergencyStop, Interlock::IndependentWatchdog]);
        assert!(
            !unwatched
                .closed_interlocks
                .contains(&Interlock::IndependentWatchdog),
            "no liveness feed, so nothing is watching"
        );
        assert!(
            unwatched
                .closed_interlocks
                .contains(&Interlock::EmergencyStop),
            "the rest of the report stands"
        );

        let state = Arc::new(LivenessState::new(ClockId::Simulation));
        let mut watched = build_loop()
            .with_liveness(Arc::clone(&state), Duration::from_millis(50))
            .unwrap();
        watched.set_closed_interlocks(&[Interlock::IndependentWatchdog]);
        assert!(
            !watched.watchdog_is_attested(),
            "a feed nobody has acknowledged is not a watchdog"
        );
        assert!(!watched
            .closed_interlocks
            .contains(&Interlock::IndependentWatchdog));

        state.record_ack(watched.clock.now(), 1).unwrap();
        watched.set_closed_interlocks(&[Interlock::IndependentWatchdog]);
        assert!(watched.watchdog_is_attested());
        assert!(watched
            .closed_interlocks
            .contains(&Interlock::IndependentWatchdog));

        watched.clock.advance(Duration::from_millis(51));
        watched.set_closed_interlocks(&[Interlock::IndependentWatchdog]);
        assert!(
            !watched.watchdog_is_attested(),
            "an acknowledgement older than the limit is not an attestation"
        );
        assert!(!watched
            .closed_interlocks
            .contains(&Interlock::IndependentWatchdog));
    }

    #[test]
    fn a_liveness_feed_on_the_wrong_clock_or_with_no_usable_limit_is_refused_by_name() {
        let state = Arc::new(LivenessState::new(ClockId::Simulation));
        assert_eq!(
            build_loop()
                .with_liveness(Arc::clone(&state), Duration::ZERO)
                .err(),
            Some(ConfigError::LivenessAckLimit {
                limit: Duration::ZERO
            })
        );
        let host = Arc::new(LivenessState::new(ClockId::HostMonotonic));
        assert_eq!(
            build_loop()
                .with_liveness(host, Duration::from_millis(50))
                .err(),
            Some(ConfigError::LivenessClock {
                expected: ClockId::Simulation,
                found: ClockId::HostMonotonic
            })
        );
    }
}
