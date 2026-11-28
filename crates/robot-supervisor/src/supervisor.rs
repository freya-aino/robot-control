//! The supervisor: the last stage before the actuator interface.
//!
//! SPECS.md Section 12.1: "The supervisor MUST be the last stage before the
//! actuator interface, MUST be reachable on every path including
//! teleoperation and scripted control, and MUST NOT import the policy,
//! retrieval or personality crates." This crate's `Cargo.toml` has no
//! dependency edge to `robot-learn`, `robot-skills` or `robot-persona` —
//! making the second half of that requirement a build-time fact, per
//! `docs/decisions/0004-nn-and-supervisor-crate-extraction.md`.
//!
//! [`Supervisor::check_tick`] performs every check in one allocation-free
//! pass: it is constructed once from a validated `robot_model::RobotProfile`
//! (which does the heap work), and every subsequent call writes into
//! caller-owned buffers and a fixed-capacity [`crate::fault::FaultLog`].

use crate::envelope::{EnvelopeMonitor, ReducedEnvelope};
use crate::fault::{Fault, FaultLog, PresenceSource};
use crate::policy::{FaultPolicy, Response};
use robot_model::profile::RobotProfile;
use robot_types::ids::{ActuatorId, ContactSiteId, JointId};
use robot_types::mode::{ActuationAuthority, ControlSource, Interlock, OperatingMode};
use robot_types::time::Duration;
use robot_types::units::{Celsius, NewtonMetres, Radians, RadiansPerSecond, Range};

/// Which physical quantity the command vector represents.
///
/// Mirrors the subset of `robot_types::obs::ActionSemantics` the supervisor
/// knows how to bound; a bundle using a semantics outside this set (a latent
/// action, a position residual) is not interpretable here without the
/// reference the controller holds, and the supervisor correctly does not
/// attempt it — those semantics still pass through `NonFiniteCommand`
/// checking, just not the physical-limit checks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CommandKind {
    /// Each component is a target joint position.
    Position,
    /// Each component is a target joint velocity.
    Velocity,
    /// Each component is a joint torque.
    Torque,
    /// A kind the supervisor does not bound physically (only finiteness is
    /// checked).
    Unbounded,
}

/// What the supervisor observed on one tick.
#[derive(Clone, Copy, Debug)]
pub struct TickInput<'a> {
    /// Current operating mode.
    pub mode: OperatingMode,
    /// Age of the observation this command was computed from.
    pub observation_age: Duration,
    /// Age of the last confirmed communications heartbeat.
    pub comms_age: Duration,
    /// Measured actuator temperatures, in profile actuator order.
    pub temperatures: &'a [Celsius],
    /// Sites currently detected in contact.
    pub active_contacts: &'a [ContactSiteId],
    /// Sites with contact permission this tick.
    pub permitted_contacts: &'a [ContactSiteId],
    /// Who produced this tick's command.
    ///
    /// SPECS.md Section 12.1 requires the supervisor to be "reachable on
    /// every path including teleoperation and scripted control"; carrying
    /// the source makes which path it is a checked input rather than a
    /// label on a report.
    pub source: ControlSource,
    /// Age of an operator or scripted command at the moment it is checked,
    /// or `None` when the policy produced this tick's values.
    pub command_age: Option<Duration>,
    /// A person reported inside the exclusion zone, and what reported it.
    ///
    /// `None` means no report, which is not the same as a cleared zone: the
    /// area interlock of SPECS.md Section 12.3 is what attests clearance,
    /// and this field only adds an independent stop condition on top of it.
    pub presence: Option<PresenceSource>,
}

/// Why a supervisor could not be constructed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SupervisorError {
    /// The command width did not match the profile's actuated joint count.
    WidthMismatch {
        /// Expected width.
        expected: usize,
        /// Width configured.
        found: usize,
    },
}

impl core::fmt::Display for SupervisorError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::WidthMismatch { expected, found } => {
                write!(
                    f,
                    "configured width {found}, profile has {expected} actuated joints"
                )
            }
        }
    }
}

impl core::error::Error for SupervisorError {}

/// Freshness limits applied to inputs.
#[derive(Clone, Copy, Debug)]
pub struct FreshnessLimits {
    /// Maximum age of the observation a command may be computed from.
    pub observation: Duration,
    /// Maximum age of the last confirmed communications heartbeat.
    pub comms: Duration,
}

/// The supervisor.
///
/// `N` bounds the fault log's capacity; choose it comfortably above
/// `3 * joint_count + actuator_count` so a worst-case tick (every joint over
/// every limit, every actuator hot) still records without overflowing.
pub struct Supervisor<const N: usize> {
    joint_ids: Vec<JointId>,
    position_limits: Vec<Option<Range<Radians>>>,
    velocity_limits: Vec<RadiansPerSecond>,
    torque_limits: Vec<NewtonMetres>,
    actuator_ids: Vec<ActuatorId>,
    thermal_limits: Vec<Celsius>,
    policy: FaultPolicy,
    freshness: FreshnessLimits,
    // The profile's firmware command expiry. The profile is the authority
    // on it (the hardware bridge says the same), so it is read from the
    // profile here rather than configured beside it.
    command_expiration: Duration,
    // Modes the firmware declares it accepts commands in. Empty means the
    // profile declares no restriction.
    allowed_modes: Vec<OperatingMode>,
    command_kind: CommandKind,
    last_safe_command: Vec<f64>,
    log: FaultLog<N>,
    // The most severe declared response over every fault *detected* this
    // tick, folded at detection time so that a full fault log can never
    // downgrade the tick's response (the log drops records past capacity;
    // it must not drop severity).
    worst: Response,
    envelope: Option<EnvelopeMonitor>,
    reduced: Option<ReducedEnvelope>,
    // This tick's effective limits per joint. `effort_now` and
    // `velocity_now` are the profile's limits narrowed by the reduced
    // envelope when the mode requires one; `torque_now` is `effort_now`
    // lowered further by the envelope monitor's torque-speed and thermal
    // derating. Recomputed at the top of every `check_tick`, because the
    // mode can change between ticks.
    effort_now: Vec<f64>,
    velocity_now: Vec<f64>,
    torque_now: Vec<f64>,
}

impl<const N: usize> Supervisor<N> {
    /// Builds a supervisor from a validated profile.
    ///
    /// Every allocation happens here, before activation, per SPECS.md
    /// Section 5: "allocate working memory before activation."
    pub fn new(
        profile: &RobotProfile,
        policy: FaultPolicy,
        freshness: FreshnessLimits,
        command_kind: CommandKind,
    ) -> Self {
        let joints: Vec<_> = profile.actuated_joints().collect();
        let joint_ids: Vec<_> = joints.iter().map(|j| j.id).collect();
        let position_limits = joints.iter().map(|j| j.limits.position).collect();
        let velocity_limits = joints.iter().map(|j| j.limits.velocity).collect();
        let torque_limits = joints.iter().map(|j| j.limits.effort).collect();
        let actuator_ids = profile.actuators.iter().map(|a| a.id).collect();
        let thermal_limits = profile.actuators.iter().map(|a| a.thermal.limit).collect();
        let width = joint_ids.len();
        let efforts: Vec<f64> = joints.iter().map(|j| j.limits.effort.value()).collect();
        let velocities: Vec<f64> = joints.iter().map(|j| j.limits.velocity.value()).collect();
        Self {
            joint_ids,
            position_limits,
            velocity_limits,
            torque_limits,
            actuator_ids,
            thermal_limits,
            policy,
            freshness,
            command_expiration: profile.firmware.command_expiration,
            allowed_modes: profile.firmware.allowed_modes.clone(),
            command_kind,
            last_safe_command: vec![0.0; width],
            log: FaultLog::new(),
            worst: Response::ClampAndContinue,
            envelope: None,
            reduced: None,
            torque_now: efforts.clone(),
            effort_now: efforts,
            velocity_now: velocities,
        }
    }

    /// Number of actuated joints this supervisor was built for.
    /// Installs the envelope monitor (torque-speed, thermal derating,
    /// saturation duration, contact energy, interlocks).
    #[must_use]
    pub fn with_envelope(mut self, monitor: EnvelopeMonitor) -> Self {
        self.envelope = Some(monitor);
        self
    }

    /// Installs the reduced torque and velocity envelope of SPECS.md
    /// Section 4, applied in every mode that requires
    /// [`Interlock::ReducedEnvelope`].
    ///
    /// Without one installed, such a mode cannot have that interlock
    /// reported closed: the interlock is defined as the envelope being
    /// loaded *and* enforced, so attesting it with nothing loaded would be
    /// a false attestation.
    #[must_use]
    pub fn with_reduced_envelope(mut self, reduced: ReducedEnvelope) -> Self {
        self.reduced = Some(reduced);
        self
    }

    /// Whether a reduced torque and velocity envelope is loaded.
    #[must_use]
    pub fn has_reduced_envelope(&self) -> bool {
        self.reduced.is_some()
    }

    /// The profile's firmware command expiry, which bounds how old an
    /// operator or scripted command may be when it is applied.
    #[must_use]
    pub fn command_expiration(&self) -> Duration {
        self.command_expiration
    }

    /// The envelope monitor, to record a tick's measurements before
    /// `check_tick`.
    pub fn envelope_mut(&mut self) -> Option<&mut EnvelopeMonitor> {
        self.envelope.as_mut()
    }

    /// Number of actuated joints this supervisor checks.
    #[must_use]
    pub fn width(&self) -> usize {
        self.joint_ids.len()
    }

    /// The faults recorded on the most recent call to
    /// [`Supervisor::check_tick`].
    #[must_use]
    pub fn log(&self) -> &FaultLog<N> {
        &self.log
    }

    /// The command currently held as "last known safe", for inspection or
    /// for seeding a replay.
    #[must_use]
    pub fn last_safe_command(&self) -> &[f64] {
        &self.last_safe_command
    }

    /// Checks one tick's command against every rule and writes the command
    /// to actually apply into `out`.
    ///
    /// Allocates nothing. `raw` and `out` must both have length
    /// [`Supervisor::width`], and the fault log from the previous tick is
    /// cleared before this one is recorded.
    pub fn check_tick(
        &mut self,
        input: &TickInput<'_>,
        raw: &[f64],
        out: &mut [f64],
    ) -> Result<Response, SupervisorError> {
        if raw.len() != self.width() || out.len() != self.width() {
            return Err(SupervisorError::WidthMismatch {
                expected: self.width(),
                found: raw.len(),
            });
        }

        self.log.clear();
        self.worst = Response::ClampAndContinue;
        self.apply_envelope_for(input.mode);
        self.record_input_faults(input);

        for (i, &value) in raw.iter().enumerate() {
            if !value.is_finite() {
                Self::note(
                    &self.policy,
                    &mut self.log,
                    &mut self.worst,
                    Fault::NonFiniteCommand {
                        joint: self.joint_ids[i],
                    },
                );
                continue;
            }
            match self.command_kind {
                CommandKind::Position => {
                    if let Some(limit) = self.position_limits[i] {
                        if !limit.contains(Radians(value)) {
                            Self::note(
                                &self.policy,
                                &mut self.log,
                                &mut self.worst,
                                Fault::PositionLimitExceeded {
                                    joint: self.joint_ids[i],
                                    commanded: Radians(value),
                                    limit,
                                },
                            );
                        }
                    }
                }
                CommandKind::Velocity => {
                    let limit = RadiansPerSecond(self.velocity_now[i]);
                    if value.abs() > limit.value() {
                        Self::note(
                            &self.policy,
                            &mut self.log,
                            &mut self.worst,
                            Fault::VelocityLimitExceeded {
                                joint: self.joint_ids[i],
                                commanded: RadiansPerSecond(value),
                                limit,
                            },
                        );
                    }
                }
                CommandKind::Torque => {
                    let limit = NewtonMetres(self.effort_now[i]);
                    let available = self.envelope.as_ref().and_then(|m| m.available_torque(i));
                    self.torque_now[i] = available.map_or(limit.value(), |a| a.min(limit.value()));
                    if value.abs() > limit.value() {
                        Self::note(
                            &self.policy,
                            &mut self.log,
                            &mut self.worst,
                            Fault::TorqueLimitExceeded {
                                joint: self.joint_ids[i],
                                commanded: NewtonMetres(value),
                                limit,
                            },
                        );
                    } else if value.abs() > self.torque_now[i] {
                        Self::note(
                            &self.policy,
                            &mut self.log,
                            &mut self.worst,
                            Fault::TorqueSpeedExceeded {
                                joint: self.joint_ids[i],
                                commanded: NewtonMetres(value),
                                available: NewtonMetres(self.torque_now[i]),
                            },
                        );
                    }
                }
                CommandKind::Unbounded => {}
            }
        }

        if self.envelope.is_some() {
            for (i, &value) in raw.iter().enumerate() {
                let clamped = value.is_finite() && self.clamp_one(i, value) != value;
                if let Some(ticks) = self
                    .envelope
                    .as_mut()
                    .and_then(|m| m.saturation(i, clamped))
                {
                    Self::note(
                        &self.policy,
                        &mut self.log,
                        &mut self.worst,
                        Fault::SustainedSaturation {
                            joint: self.joint_ids[i],
                            ticks,
                        },
                    );
                }
            }
        }

        self.record_context_faults(input);

        let response = self.most_severe_response();
        self.apply(response, raw, out);
        Ok(response)
    }

    /// Handles a tick whose observation had a non-finite component at
    /// `index`, so no action could be computed from it.
    ///
    /// Records [`Fault::NonFiniteObservation`] together with every other
    /// fault this tick's inputs show, then writes the declared safe command
    /// into `out`: the last safe command or zeros, never a value derived from
    /// the bad observation. The policy forbids clamping this category, so the
    /// response is always hold, reject or emergency stop; if a caller-built
    /// policy ever produced a clamp it is treated as a hold, because there is
    /// no raw command to clamp.
    ///
    /// Allocates nothing. `out` must have length [`Supervisor::width`].
    pub fn reject_observation(
        &mut self,
        input: &TickInput<'_>,
        index: usize,
        out: &mut [f64],
    ) -> Result<Response, SupervisorError> {
        if out.len() != self.width() {
            return Err(SupervisorError::WidthMismatch {
                expected: self.width(),
                found: out.len(),
            });
        }

        self.log.clear();
        self.worst = Response::ClampAndContinue;
        Self::note(
            &self.policy,
            &mut self.log,
            &mut self.worst,
            Fault::NonFiniteObservation { index },
        );
        self.record_input_faults(input);
        self.record_context_faults(input);

        let response = match self.most_severe_response() {
            Response::ClampAndContinue => Response::HoldLastSafeCommand,
            other => other,
        };
        self.apply(response, &[], out);
        Ok(response)
    }

    /// Records the faults that come from the tick's timing and mode, which
    /// do not depend on the command's values.
    fn record_input_faults(&mut self, input: &TickInput<'_>) {
        if input.observation_age > self.freshness.observation {
            Self::note(
                &self.policy,
                &mut self.log,
                &mut self.worst,
                Fault::StaleObservation {
                    age: input.observation_age,
                    limit: self.freshness.observation,
                },
            );
        }
        if input.comms_age > self.freshness.comms {
            Self::note(
                &self.policy,
                &mut self.log,
                &mut self.worst,
                Fault::CommunicationsLost {
                    age: input.comms_age,
                    limit: self.freshness.comms,
                },
            );
        }
        if input.mode.authority() == ActuationAuthority::None {
            Self::note(
                &self.policy,
                &mut self.log,
                &mut self.worst,
                Fault::ActuationNotPermitted { mode: input.mode },
            );
        }

        // The firmware's own declaration of the modes it accepts commands
        // in. It was profile data nothing read until now, so a profile
        // could declare `hw-supported` only and be driven in `hw-contact`
        // without complaint. Two deliberate limits: it is checked only in
        // the hardware modes, because a simulation run has no firmware in
        // it for the contract to speak about; and an empty list declares no
        // restriction, which is not the same as permitting everything
        // silently, since the mode's own authority check above still
        // applies.
        if input.mode.is_hardware()
            && !self.allowed_modes.is_empty()
            && !self.allowed_modes.contains(&input.mode)
        {
            Self::note(
                &self.policy,
                &mut self.log,
                &mut self.worst,
                Fault::ActuationNotPermitted { mode: input.mode },
            );
        }

        // SPECS.md Section 4: teleoperation command expiry stops motion,
        // and stale operator input is not held. The age is measured by the
        // caller at the moment the command is applied, against the
        // profile's firmware expiry — the same number the firmware uses to
        // discard it independently, so host and firmware agree on when a
        // command is dead.
        if let Some(age) = input.command_age {
            if age > self.command_expiration {
                Self::note(
                    &self.policy,
                    &mut self.log,
                    &mut self.worst,
                    Fault::CommandExpired {
                        source: input.source,
                        age,
                        limit: self.command_expiration,
                    },
                );
            }
        }
    }

    /// Narrows this tick's effective limits to the reduced envelope when
    /// the mode requires one. A mode that does not require it runs on the
    /// profile's own limits.
    fn apply_envelope_for(&mut self, mode: OperatingMode) {
        let reduced = self.reduced.filter(|_| {
            mode.required_interlocks()
                .contains(&Interlock::ReducedEnvelope)
        });
        let (tf, vf) = reduced.map_or((1.0, 1.0), |r| (r.torque_fraction, r.velocity_fraction));
        for i in 0..self.joint_ids.len() {
            self.effort_now[i] = self.torque_limits[i].value() * tf;
            self.velocity_now[i] = self.velocity_limits[i].value() * vf;
            self.torque_now[i] = self.effort_now[i];
        }
    }

    /// Records the temperature and contact faults.
    fn record_context_faults(&mut self, input: &TickInput<'_>) {
        for (i, &temp) in input.temperatures.iter().enumerate() {
            // A reading that is not a finite number is a failed sensor, not
            // a cool actuator: `NaN >= limit` is false, so without the
            // explicit check it would pass silently at full torque.
            if i < self.thermal_limits.len()
                && (!temp.value().is_finite() || temp.value() >= self.thermal_limits[i].value())
            {
                Self::note(
                    &self.policy,
                    &mut self.log,
                    &mut self.worst,
                    Fault::OverTemperature {
                        actuator: self.actuator_ids[i],
                        measured: temp,
                        limit: self.thermal_limits[i],
                    },
                );
            }
        }

        for &site in input.active_contacts {
            if !input.permitted_contacts.contains(&site) {
                Self::note(
                    &self.policy,
                    &mut self.log,
                    &mut self.worst,
                    Fault::UnauthorizedContact { site },
                );
            }
        }

        if let Some(m) = &self.envelope {
            for (site, energy, budget) in m.over_budget() {
                Self::note(
                    &self.policy,
                    &mut self.log,
                    &mut self.worst,
                    Fault::ContactEnergyExceeded {
                        site,
                        energy,
                        budget,
                    },
                );
            }
        }

        // SPECS.md Section 12.3: "A human entering the exclusion zone is
        // handled as a violation (Section 12.3), not as a target." The
        // report escalates on its own, so the stop does not depend on the
        // boundary contact having opened as well.
        if let Some(source) = input.presence {
            Self::note(
                &self.policy,
                &mut self.log,
                &mut self.worst,
                Fault::PersonInArea { source },
            );
        }

        // The interlock requirement comes from the *mode*, not from the
        // envelope configuration: without a monitor to attest closure, a
        // required interlock cannot be verified closed and is treated as
        // open. A supervisor without an envelope monitor therefore refuses
        // every mode that requires interlocks, instead of skipping the check.
        for &interlock in input.mode.required_interlocks() {
            // A presence report also forces the area interlock open. A
            // scanner that sees a person while the boundary contact still
            // reads closed means the zone is not clear, whatever the
            // contact says; believing the contact there would fail open on
            // the one hazard Section 12.3 exists to close.
            let closed = self
                .envelope
                .as_ref()
                .is_some_and(|m| m.is_closed(interlock))
                && !(interlock == Interlock::AreaInterlock && input.presence.is_some())
                // `ReducedEnvelope` is defined as the envelope being loaded
                // *and* enforced by the supervisor. With none installed
                // there is nothing enforcing it, so the attestation cannot
                // be believed however the monitor reports it.
                && !(interlock == Interlock::ReducedEnvelope && self.reduced.is_none());
            if !closed {
                Self::note(
                    &self.policy,
                    &mut self.log,
                    &mut self.worst,
                    Fault::InterlockOpen { interlock },
                );
            }
        }
    }

    /// Records a detected fault: folds its declared response into the
    /// tick's severity *before* the log's capacity is consulted, then logs
    /// it (the log drops records past capacity and only counts them; a
    /// dropped record must never mean a downgraded response).
    fn note(policy: &FaultPolicy, log: &mut FaultLog<N>, worst: &mut Response, fault: Fault) {
        fn severity(r: Response) -> u8 {
            match r {
                Response::ClampAndContinue => 0,
                Response::HoldLastSafeCommand => 1,
                Response::RejectCommand => 2,
                Response::EmergencyStop => 3,
            }
        }
        let response = policy.response_for(fault.category());
        if severity(response) > severity(*worst) {
            *worst = response;
        }
        log.push(fault);
    }

    /// The most severe declared response among this tick's *detected*
    /// faults — including any the log had no room to record — or
    /// [`Response::ClampAndContinue`] when there are none (the vacuous
    /// case: nothing to clamp, the command passes through).
    fn most_severe_response(&self) -> Response {
        self.worst
    }

    fn apply(&mut self, response: Response, raw: &[f64], out: &mut [f64]) {
        match response {
            Response::ClampAndContinue => {
                for (i, (&value, o)) in raw.iter().zip(out.iter_mut()).enumerate() {
                    *o = self.clamp_one(i, value);
                }
                self.last_safe_command.copy_from_slice(out);
            }
            Response::HoldLastSafeCommand | Response::RejectCommand => {
                out.copy_from_slice(&self.last_safe_command);
            }
            Response::EmergencyStop => {
                for o in out.iter_mut() {
                    *o = 0.0;
                }
                self.last_safe_command.copy_from_slice(out);
            }
        }
    }

    fn clamp_one(&self, index: usize, value: f64) -> f64 {
        if !value.is_finite() {
            return 0.0;
        }
        match self.command_kind {
            CommandKind::Position => match self.position_limits[index] {
                Some(limit) => limit.clamp(Radians(value)).value(),
                None => value,
            },
            CommandKind::Velocity => {
                value.clamp(-self.velocity_now[index], self.velocity_now[index])
            }
            CommandKind::Torque => value.clamp(-self.torque_now[index], self.torque_now[index]),
            CommandKind::Unbounded => value,
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::fault::FaultCategory;
    use robot_model::actuator::{
        ActuatorSpec, PdGains, ThermalLimits, TorqueSpeedEnvelope, Transmission,
    };
    use robot_model::joint::{JointKind, JointLimits, JointSpec};
    use robot_model::link::{LinkSpec, MassProperties};
    use robot_model::pose::RigidPose;
    use robot_model::profile::{FirmwareContract, PROFILE_SCHEMA_VERSION};
    use robot_types::frames::{FrameId, GravityConvention, Vec3};
    use robot_types::ids::{LinkId, Name};
    use robot_types::mode::OperatingMode;
    use robot_types::schema::ExtensionTable;
    use robot_types::units::{Amperes, Kilograms};

    pub(crate) fn profile() -> RobotProfile {
        let mut mp = MassProperties::MASSLESS;
        mp.mass = Kilograms(1.0);
        let link0 = LinkSpec {
            id: LinkId::new(0),
            name: Name::new("base").unwrap(),
            mass: mp,
            collision: Vec::new(),
        };
        let link1 = LinkSpec {
            id: LinkId::new(1),
            name: Name::new("arm").unwrap(),
            mass: mp,
            collision: Vec::new(),
        };
        let joint = JointSpec {
            id: JointId::new(0),
            name: Name::new("elbow").unwrap(),
            kind: JointKind::Revolute,
            parent: LinkId::new(0),
            child: LinkId::new(1),
            origin: RigidPose::IDENTITY,
            axis: Vec3::unit_z(),
            limits: JointLimits::bounded(
                Range::<Radians>::new(Radians(-1.0), Radians(1.0)).unwrap(),
                RadiansPerSecond(2.0),
                NewtonMetres(5.0),
            ),
            sign: 1.0,
            zero_offset: 0.0,
        };
        let actuator = ActuatorSpec {
            id: ActuatorId::new(0),
            name: Name::new("elbow-motor").unwrap(),
            joint: JointId::new(0),
            transmission: Transmission::DIRECT,
            envelope: TorqueSpeedEnvelope {
                stall_torque: NewtonMetres(5.0),
                corner_speed: RadiansPerSecond(1.0),
                no_load_speed: RadiansPerSecond(2.0),
            },
            gains: Some(PdGains { kp: 1.0, kd: 0.1 }),
            command_latency: Duration::from_millis(1),
            thermal: ThermalLimits {
                limit: Celsius(80.0),
                ambient: Celsius(25.0),
                time_constant: Duration::from_secs(10),
                current_at_limit: Amperes(5.0),
            },
            current_uncertainty: Amperes(0.01),
        };
        RobotProfile {
            schema_version: PROFILE_SCHEMA_VERSION,
            name: Name::new("fixture-arm").unwrap(),
            profile_version: "1.0".to_owned(),
            joints: vec![joint],
            links: vec![link0, link1],
            actuators: vec![actuator],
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

    // Sim-eval: the plain `supervisor()` fixture installs no envelope
    // monitor, and a hardware mode's required interlocks are treated as
    // open when no monitor can attest them closed. Hardware modes are
    // exercised by the envelope tests, which measure interlock closure.
    fn nominal_input() -> TickInput<'static> {
        TickInput {
            mode: OperatingMode::SimEval,
            observation_age: Duration::from_millis(1),
            comms_age: Duration::from_millis(1),
            temperatures: &[Celsius(40.0)],
            active_contacts: &[],
            permitted_contacts: &[],
            presence: None,
            source: ControlSource::Policy,
            command_age: None,
        }
    }

    fn supervisor() -> Supervisor<16> {
        Supervisor::new(
            &profile(),
            FaultPolicy::conservative_default(),
            FreshnessLimits {
                observation: Duration::from_millis(100),
                comms: Duration::from_millis(200),
            },
            CommandKind::Position,
        )
    }

    fn torque_supervisor(budget: f64) -> Supervisor<16> {
        use crate::envelope::{EnvelopeConfig, EnvelopeMonitor};
        let p = profile();
        let monitor = EnvelopeMonitor::new(
            &p,
            EnvelopeConfig {
                derate_start: 0.5,
                max_saturated_ticks: 3,
                contact_budgets: vec![(ContactSiteId::new(1), budget)],
            },
        );
        Supervisor::new(
            &p,
            FaultPolicy::conservative_default(),
            FreshnessLimits {
                observation: Duration::from_millis(100),
                comms: Duration::from_millis(200),
            },
            CommandKind::Torque,
        )
        .with_envelope(monitor)
    }

    const SUPPORTED: [robot_types::mode::Interlock; 3] = [
        robot_types::mode::Interlock::EmergencyStop,
        robot_types::mode::Interlock::SupportFixture,
        robot_types::mode::Interlock::ReducedEnvelope,
    ];

    #[test]
    fn the_torque_speed_envelope_and_thermal_derating_lower_the_clamp() {
        let mut s = torque_supervisor(100.0);
        let mut out = [0.0];
        // At 1.5 rad/s the envelope gives 5 * (2 - 1.5) / (2 - 1) = 2.5 N m.
        s.envelope_mut()
            .unwrap()
            .measure(&[1.5], &[Celsius(30.0)], &[], 0.01, &SUPPORTED);
        let r = s.check_tick(&nominal_input(), &[4.0], &mut out).unwrap();
        assert_eq!(r, Response::ClampAndContinue);
        assert!((out[0] - 2.5).abs() < 1e-12, "{out:?}");
        assert!(s
            .log()
            .entries()
            .iter()
            .flatten()
            .any(|f| matches!(f, Fault::TorqueSpeedExceeded { .. })));
        // Standing still but hot: derating starts at 52.5 C, zero at 80 C;
        // 66.25 C leaves half of 5 N m.
        s.envelope_mut()
            .unwrap()
            .measure(&[0.0], &[Celsius(66.25)], &[], 0.01, &SUPPORTED);
        s.check_tick(&nominal_input(), &[4.0], &mut out).unwrap();
        assert!((out[0] - 2.5).abs() < 1e-9, "{out:?}");
    }

    #[test]
    fn sustained_saturation_escalates_after_its_tick_count() {
        let mut s = torque_supervisor(100.0);
        let mut out = [0.0];
        let mut last = Response::ClampAndContinue;
        for _ in 0..3 {
            s.envelope_mut()
                .unwrap()
                .measure(&[0.0], &[Celsius(30.0)], &[], 0.01, &SUPPORTED);
            last = s.check_tick(&nominal_input(), &[4.9], &mut out).unwrap();
        }
        assert_eq!(
            last,
            Response::ClampAndContinue,
            "4.9 is inside the 5 N m effort limit"
        );
        for _ in 0..3 {
            s.envelope_mut()
                .unwrap()
                .measure(&[1.5], &[Celsius(30.0)], &[], 0.01, &SUPPORTED);
            last = s.check_tick(&nominal_input(), &[4.9], &mut out).unwrap();
        }
        assert_eq!(last, Response::HoldLastSafeCommand);
        assert!(s
            .log()
            .entries()
            .iter()
            .flatten()
            .any(|f| matches!(f, Fault::SustainedSaturation { ticks: 3, .. })));
    }

    #[test]
    fn an_exhausted_contact_budget_and_an_open_interlock_stop_the_robot() {
        let mut s = torque_supervisor(1.0);
        let mut out = [0.0];
        let site = ContactSiteId::new(1);
        s.envelope_mut().unwrap().measure(
            &[0.0],
            &[Celsius(30.0)],
            &[(site, 150.0)],
            0.01,
            &SUPPORTED,
        );
        assert_eq!(
            s.check_tick(&nominal_input(), &[0.0], &mut out).unwrap(),
            Response::EmergencyStop
        );
        assert!(s
            .log()
            .entries()
            .iter()
            .flatten()
            .any(|f| matches!(f, Fault::ContactEnergyExceeded { .. })));

        let mut s = torque_supervisor(100.0);
        s.envelope_mut()
            .unwrap()
            .measure(&[0.0], &[Celsius(30.0)], &[], 0.01, &SUPPORTED[..2]);
        let mut input = nominal_input();
        input.mode = OperatingMode::HwSupported;
        assert_eq!(
            s.check_tick(&input, &[0.0], &mut out).unwrap(),
            Response::EmergencyStop
        );
        assert!(s.log().entries().iter().flatten().any(|f| matches!(
            f,
            Fault::InterlockOpen {
                interlock: robot_types::mode::Interlock::ReducedEnvelope
            }
        )));
    }

    #[test]
    fn a_nominal_command_passes_through_unclamped() {
        let mut sup = supervisor();
        let mut out = [0.0];
        let response = sup.check_tick(&nominal_input(), &[0.5], &mut out).unwrap();
        assert_eq!(response, Response::ClampAndContinue);
        assert!((out[0] - 0.5).abs() < 1e-12);
        assert!(sup.log().is_empty());
    }

    #[test]
    fn a_non_finite_observation_is_logged_and_escalates_to_a_safe_command() {
        let mut sup = supervisor();
        let mut out = [0.0];
        sup.check_tick(&nominal_input(), &[0.5], &mut out).unwrap();
        assert!((sup.last_safe_command()[0] - 0.5).abs() < 1e-12);

        let response = sup
            .reject_observation(&nominal_input(), 3, &mut out)
            .unwrap();
        assert_eq!(response, Response::EmergencyStop);
        assert_eq!(out, [0.0]);
        assert_eq!(
            sup.log().entries(),
            &[Some(Fault::NonFiniteObservation { index: 3 })]
        );
    }

    #[test]
    fn a_hold_policy_for_a_non_finite_observation_replays_the_last_safe_command() {
        let policy = FaultPolicy::new(|category| match category {
            FaultCategory::NonFiniteObservation => Response::HoldLastSafeCommand,
            _ => Response::EmergencyStop,
        })
        .unwrap();
        let mut sup: Supervisor<16> = Supervisor::new(
            &profile(),
            policy,
            FreshnessLimits {
                observation: Duration::from_millis(100),
                comms: Duration::from_millis(200),
            },
            CommandKind::Position,
        );
        let mut out = [0.0];
        sup.check_tick(&nominal_input(), &[0.5], &mut out).unwrap();
        assert!((sup.last_safe_command()[0] - 0.5).abs() < 1e-12);

        let mut held = [9.0];
        let r = sup
            .reject_observation(&nominal_input(), 0, &mut held)
            .unwrap();
        assert_eq!(r, Response::HoldLastSafeCommand);
        assert!((held[0] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn a_non_finite_observation_keeps_the_other_faults_of_the_tick() {
        let mut sup = supervisor();
        let mut out = [1.0];
        let mut input = nominal_input();
        input.comms_age = Duration::from_secs(5);
        sup.reject_observation(&input, 0, &mut out).unwrap();
        assert_eq!(sup.log().len(), 2);
    }

    #[test]
    fn rejecting_an_observation_checks_the_output_width() {
        let mut sup = supervisor();
        let mut out = [0.0, 0.0];
        assert!(matches!(
            sup.reject_observation(&nominal_input(), 0, &mut out),
            Err(SupervisorError::WidthMismatch { .. })
        ));
    }

    #[test]
    fn a_position_beyond_the_limit_is_clamped_and_logged() {
        let mut sup = supervisor();
        let mut out = [0.0];
        let response = sup.check_tick(&nominal_input(), &[5.0], &mut out).unwrap();
        assert_eq!(response, Response::ClampAndContinue);
        assert!(
            (out[0] - 1.0).abs() < 1e-12,
            "should clamp to the upper limit"
        );
        assert_eq!(sup.log().len(), 1);
    }

    #[test]
    fn a_stale_observation_escalates_to_emergency_stop_and_zeros_the_command() {
        let mut sup = supervisor();
        let mut input = nominal_input();
        input.observation_age = Duration::from_millis(500);
        let mut out = [0.0];
        let response = sup.check_tick(&input, &[0.3], &mut out).unwrap();
        assert_eq!(response, Response::EmergencyStop);
        assert_eq!(out[0], 0.0);
    }

    #[test]
    fn a_nonfinite_command_escalates_and_never_reaches_the_actuator() {
        let mut sup = supervisor();
        let mut out = [0.0];
        let response = sup
            .check_tick(&nominal_input(), &[f64::NAN], &mut out)
            .unwrap();
        assert_eq!(response, Response::EmergencyStop);
        assert_eq!(out[0], 0.0);
    }

    #[test]
    fn after_an_emergency_stop_the_held_safe_command_is_the_stop_itself() {
        let mut sup = supervisor();
        let mut out = [0.0];
        // Force an e-stop via stale observation.
        let mut bad = nominal_input();
        bad.observation_age = Duration::from_millis(999);
        sup.check_tick(&bad, &[0.3], &mut out).unwrap();
        assert_eq!(sup.last_safe_command(), &[0.0]);

        // A subsequent over-temperature fault (configured to Hold) must hold
        // the post-e-stop safe command, not whatever was commanded earlier.
        let mut hot = nominal_input();
        hot.temperatures = &[Celsius(90.0)];
        let response = sup.check_tick(&hot, &[0.9], &mut out).unwrap();
        assert_eq!(response, Response::HoldLastSafeCommand);
        assert_eq!(out[0], 0.0);
    }

    #[test]
    fn an_unauthorized_contact_is_detected() {
        let mut sup = supervisor();
        let mut input = nominal_input();
        let site = ContactSiteId::new(3);
        input.active_contacts = core::slice::from_ref(&site);
        let mut out = [0.0];
        let response = sup.check_tick(&input, &[0.1], &mut out).unwrap();
        assert_eq!(response, Response::HoldLastSafeCommand);
        assert_eq!(sup.log().len(), 1);
    }

    #[test]
    fn actuation_in_a_non_actuating_mode_is_flagged() {
        let mut sup = supervisor();
        let mut input = nominal_input();
        input.mode = OperatingMode::OfflineReplay;
        let mut out = [0.0];
        let response = sup.check_tick(&input, &[0.1], &mut out).unwrap();
        assert_eq!(response, Response::EmergencyStop);
    }

    #[test]
    fn width_mismatch_is_rejected_rather_than_panicking() {
        let mut sup = supervisor();
        let mut out = [0.0, 0.0];
        assert!(matches!(
            sup.check_tick(&nominal_input(), &[0.1, 0.2], &mut out),
            Err(SupervisorError::WidthMismatch { .. })
        ));
    }

    #[test]
    fn the_fault_log_overflow_counter_is_exposed_when_capacity_is_tiny() {
        let mut sup: Supervisor<1> = Supervisor::new(
            &profile(),
            FaultPolicy::conservative_default(),
            FreshnessLimits {
                observation: Duration::from_millis(1),
                comms: Duration::from_millis(1),
            },
            CommandKind::Position,
        );
        let mut bad = nominal_input();
        bad.observation_age = Duration::from_millis(999);
        bad.comms_age = Duration::from_millis(999);
        let mut out = [0.0];
        sup.check_tick(&bad, &[0.1], &mut out).unwrap();
        assert_eq!(
            sup.log().overflowed(),
            1,
            "two faults into a one-slot log must overflow once"
        );
    }

    #[test]
    fn a_fault_dropped_by_a_full_log_still_escalates_the_response() {
        // One log slot: the stale-observation fault (hold category) fills
        // it, and the interlock-open fault — detected later in the tick,
        // escalation category — is dropped by the log. The response must
        // come from every *detected* fault, not every recorded one.
        let mut sup: Supervisor<1> = Supervisor::new(
            &profile(),
            FaultPolicy::conservative_default(),
            FreshnessLimits {
                observation: Duration::from_millis(1),
                comms: Duration::from_millis(1),
            },
            CommandKind::Position,
        );
        let mut bad = nominal_input();
        bad.observation_age = Duration::from_millis(999);
        bad.mode = OperatingMode::HwSupported; // interlocks unverifiable: open
        let mut out = [0.0];
        let response = sup.check_tick(&bad, &[0.1], &mut out).unwrap();
        assert_eq!(response, Response::EmergencyStop);
        assert!(sup.log().overflowed() > 0);
        assert!(
            !sup.log()
                .entries()
                .iter()
                .flatten()
                .any(|f| matches!(f, Fault::InterlockOpen { .. })),
            "the escalating fault itself was dropped; only its severity survived"
        );
    }

    #[test]
    fn a_hardware_mode_without_an_envelope_monitor_is_refused() {
        // The interlock requirement comes from the mode. With no monitor to
        // attest closure, every required interlock counts as open.
        let mut sup = supervisor();
        let mut input = nominal_input();
        input.mode = OperatingMode::HwSupported;
        let mut out = [0.0];
        let response = sup.check_tick(&input, &[0.0], &mut out).unwrap();
        assert_eq!(response, Response::EmergencyStop);
        assert!(sup
            .log()
            .entries()
            .iter()
            .flatten()
            .any(|f| matches!(f, Fault::InterlockOpen { .. })));
    }

    #[test]
    fn a_non_finite_temperature_is_a_fault_not_full_torque() {
        let mut sup = supervisor();
        let mut input = nominal_input();
        input.temperatures = &[Celsius(f64::NAN)];
        let mut out = [0.0];
        let response = sup.check_tick(&input, &[0.0], &mut out).unwrap();
        assert!(sup
            .log()
            .entries()
            .iter()
            .flatten()
            .any(|f| matches!(f, Fault::OverTemperature { .. })));
        assert_ne!(response, Response::ClampAndContinue);
    }

    /// SPECS.md Section 4: "Teleoperation command expiry stops motion" and
    /// stale operator input "is not held". A clamp would be holding it.
    #[test]
    fn an_expired_operator_command_is_rejected_not_clamped() {
        let mut s = supervisor();
        let mut out = [0.0];
        let mut input = nominal_input();
        input.source = ControlSource::Teleoperation;

        input.command_age = Some(Duration::from_millis(10));
        assert_eq!(
            s.check_tick(&input, &[0.5], &mut out).unwrap(),
            Response::ClampAndContinue,
            "10 ms is inside the profile's 100 ms expiry"
        );
        assert_eq!(out, [0.5], "a fresh operator command is applied");

        input.command_age = Some(Duration::from_millis(101));
        let response = s.check_tick(&input, &[0.5], &mut out).unwrap();
        assert_eq!(response, Response::RejectCommand);
        let faults: Vec<_> = s.log().entries().iter().flatten().copied().collect();
        assert!(
            faults.iter().any(|f| matches!(
                f,
                Fault::CommandExpired {
                    source: ControlSource::Teleoperation,
                    ..
                }
            )),
            "{faults:?}"
        );
    }

    /// Section 12.1: the supervisor is "reachable on every path including
    /// teleoperation and scripted control". The same limits apply, and the
    /// loop holds no second set for the operator.
    #[test]
    fn an_operator_command_is_bound_by_the_same_limits_as_a_policy_command() {
        let mut s = supervisor();
        let mut out = [0.0];
        let mut policy_out = [0.0];

        let mut operator = nominal_input();
        operator.source = ControlSource::Scripted;
        operator.command_age = Some(Duration::from_millis(1));
        let operator_response = s.check_tick(&operator, &[7.5], &mut out).unwrap();

        let policy_response = s
            .check_tick(&nominal_input(), &[7.5], &mut policy_out)
            .unwrap();

        assert_eq!(out, policy_out, "the same clamp, whoever asked");
        assert_eq!(out, [1.0], "clamped to the joint's position range");
        assert_eq!(operator_response, policy_response);
    }

    /// SPECS.md Section 4: "`hw-supported` enforces a reduced torque and
    /// velocity envelope." Before this the supervisor applied the
    /// profile's full limits in every mode.
    #[test]
    fn the_reduced_envelope_narrows_the_limits_only_where_the_mode_requires_it() {
        use crate::envelope::{EnvelopeConfig, EnvelopeMonitor, ReducedEnvelope};

        let mut p = profile();
        p.firmware.allowed_modes = Vec::new();
        let mut s = Supervisor::<16>::new(
            &p,
            FaultPolicy::conservative_default(),
            FreshnessLimits {
                observation: Duration::from_millis(100),
                comms: Duration::from_millis(200),
            },
            CommandKind::Velocity,
        )
        .with_envelope(EnvelopeMonitor::new(
            &p,
            EnvelopeConfig {
                derate_start: 0.5,
                max_saturated_ticks: u32::MAX,
                contact_budgets: Vec::new(),
            },
        ))
        .with_reduced_envelope(ReducedEnvelope::new(0.25, 0.25).unwrap());
        let mut out = [0.0];

        // sim-eval does not require the reduced envelope: the profile's own
        // 2 rad/s limit stands.
        let response = s.check_tick(&nominal_input(), &[1.8], &mut out).unwrap();
        assert_eq!(out, [1.8]);
        assert_eq!(response, Response::ClampAndContinue);

        // hw-supported does require it: a quarter of 2 rad/s is 0.5.
        s.envelope_mut()
            .unwrap()
            .measure(&[0.0], &[Celsius(30.0)], &[], 0.01, &SUPPORTED);
        let mut input = nominal_input();
        input.mode = OperatingMode::HwSupported;
        s.check_tick(&input, &[1.8], &mut out).unwrap();
        assert_eq!(out, [0.5], "clamped to the reduced envelope");
        assert!(s.log().entries().iter().flatten().any(|f| matches!(
            f,
            Fault::VelocityLimitExceeded {
                limit: RadiansPerSecond(l),
                ..
            } if (l - 0.5).abs() < 1e-12
        )));
    }

    /// `Interlock::ReducedEnvelope` is "the reduced envelope is loaded and
    /// enforced by the supervisor". Attesting it with nothing loaded is a
    /// false attestation, so the supervisor refuses to believe it.
    #[test]
    fn a_reduced_envelope_interlock_cannot_be_attested_with_none_loaded() {
        let mut s = torque_supervisor(100.0);
        let mut out = [0.0];
        let mut input = nominal_input();
        input.mode = OperatingMode::HwSupported;
        s.envelope_mut()
            .unwrap()
            .measure(&[0.0], &[Celsius(30.0)], &[], 0.01, &SUPPORTED);

        assert_eq!(
            s.check_tick(&input, &[0.0], &mut out).unwrap(),
            Response::EmergencyStop,
            "every interlock reported closed, but none is loaded"
        );
        assert!(s.log().entries().iter().flatten().any(|f| matches!(
            f,
            Fault::InterlockOpen {
                interlock: Interlock::ReducedEnvelope
            }
        )));
    }

    /// The firmware contract's `allowed_modes` was profile data nothing
    /// read. It is read now, in the hardware modes only.
    #[test]
    fn a_hardware_mode_the_firmware_does_not_allow_is_refused() {
        let mut s = freestanding_supervisor();
        let mut out = [0.0];
        let mut input = nominal_input();
        input.mode = OperatingMode::HwContact;
        s.envelope_mut()
            .unwrap()
            .measure(&[0.0], &[Celsius(30.0)], &[], 0.01, &FREESTANDING);

        assert_eq!(
            s.check_tick(&input, &[0.0], &mut out).unwrap(),
            Response::EmergencyStop
        );
        assert!(s.log().entries().iter().flatten().any(|f| matches!(
            f,
            Fault::ActuationNotPermitted {
                mode: OperatingMode::HwContact
            }
        )));

        // A simulation mode has no firmware in it, so the declaration says
        // nothing about it and sim-eval still runs.
        let mut sim = nominal_input();
        sim.mode = OperatingMode::SimEval;
        assert_eq!(
            s.check_tick(&sim, &[0.0], &mut out).unwrap(),
            Response::ClampAndContinue
        );
    }

    const FREESTANDING: [robot_types::mode::Interlock; 3] = [
        robot_types::mode::Interlock::EmergencyStop,
        robot_types::mode::Interlock::AreaInterlock,
        robot_types::mode::Interlock::IndependentWatchdog,
    ];

    /// SPECS.md Section 12.3. The point of the test is the *closed*
    /// interlock set: the stop must not depend on the boundary contact
    /// having opened, because a scanner can see a person before the gate
    /// reports anything.
    /// A supervisor whose profile admits `hw-freestanding-noncontact`,
    /// the mode whose required interlocks include the area interlock.
    fn freestanding_supervisor() -> Supervisor<16> {
        use crate::envelope::{EnvelopeConfig, EnvelopeMonitor};
        let mut p = profile();
        p.firmware.allowed_modes = vec![OperatingMode::HwFreestandingNoncontact];
        let monitor = EnvelopeMonitor::new(
            &p,
            EnvelopeConfig {
                derate_start: 0.5,
                max_saturated_ticks: u32::MAX,
                contact_budgets: Vec::new(),
            },
        );
        Supervisor::new(
            &p,
            FaultPolicy::conservative_default(),
            FreshnessLimits {
                observation: Duration::from_millis(100),
                comms: Duration::from_millis(200),
            },
            CommandKind::Position,
        )
        .with_envelope(monitor)
    }

    #[test]
    fn a_person_in_the_area_stops_the_robot_with_every_interlock_closed() {
        let mut s = freestanding_supervisor();
        let mut out = [0.0];
        let mut input = nominal_input();
        input.mode = OperatingMode::HwFreestandingNoncontact;

        s.envelope_mut()
            .unwrap()
            .measure(&[0.0], &[Celsius(30.0)], &[], 0.01, &FREESTANDING);
        assert_eq!(
            s.check_tick(&input, &[0.0], &mut out).unwrap(),
            Response::ClampAndContinue,
            "with the zone clear and every interlock closed the tick is nominal"
        );

        s.envelope_mut()
            .unwrap()
            .measure(&[0.0], &[Celsius(30.0)], &[], 0.01, &FREESTANDING);
        input.presence = Some(PresenceSource::AreaSensor);
        assert_eq!(
            s.check_tick(&input, &[0.0], &mut out).unwrap(),
            Response::EmergencyStop
        );
        let faults: Vec<_> = s.log().entries().iter().flatten().copied().collect();
        assert!(
            faults.iter().any(|f| matches!(
                f,
                Fault::PersonInArea {
                    source: PresenceSource::AreaSensor
                }
            )),
            "{faults:?}"
        );
        assert!(
            faults.iter().any(|f| matches!(
                f,
                Fault::InterlockOpen {
                    interlock: Interlock::AreaInterlock
                }
            )),
            "a presence report forces the area interlock open: {faults:?}"
        );
    }

    /// The presence report must not be silently discarded in a mode that
    /// does not require an area interlock at all: the fault stands on its
    /// own, so a mis-declared mode cannot suppress it.
    #[test]
    fn a_presence_report_is_not_suppressed_by_a_mode_without_an_area_interlock() {
        let mut s = supervisor();
        let mut out = [0.0];
        let mut input = nominal_input();
        input.presence = Some(PresenceSource::Operator);
        assert_eq!(
            s.check_tick(&input, &[0.0], &mut out).unwrap(),
            Response::EmergencyStop
        );
        assert!(s
            .log()
            .entries()
            .iter()
            .flatten()
            .any(|f| matches!(f, Fault::PersonInArea { .. })));
    }
}
