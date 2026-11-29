//! The generics-against-trait-objects measurement SPECS.md Appendix D.1
//! requires before any size or speed claim about dispatch.
//!
//! Appendix D.1: "Rust generics are monomorphized for concrete types and
//! provide compile-time method dispatch. This is the preferred default for
//! a control-path implementation ...; it trades runtime indirection for
//! compile-time and binary-size growth. **Benchmark both effects rather
//! than assuming the resulting binary is smaller or faster.**" Checklist
//! item D.1-c is that sentence.
//!
//! The claim being policed is this workspace's own: checklist item 6.6
//! argues the control path is statically dispatched, citing that `grep -rn
//! 'dyn |Box<' crates/robot-control/src crates/robot-hardware/src
//! crates/robot-supervisor/src crates/robot-nn/src` is empty. Nothing had
//! measured what that buys. This file measures it, on the real tick
//! (`robot_control::control_loop::ControlLoop::tick`) and the real forward
//! pass (`robot_nn::mlp::Mlp::forward` through `robot_nn::policy::Policy`),
//! against a trait-object formulation of the same work.
//!
//! Three properties of this file are deliberate:
//!
//! 1. **The `dyn` variant lives outside the library.** [`BoxedPolicy`] is
//!    in `tests/`, not `src/`, so it cannot become a second production path
//!    and the `grep` item 6.6 cites keeps returning nothing. That is also
//!    why the two-joint fixture below is written out again here instead of
//!    imported: `robot-control`'s own fixtures are `#[cfg(test)]` items of
//!    the library, and reaching them would have meant putting
//!    `Box<dyn Policy>` in `src/`.
//! 2. **Nothing here asserts a speed verdict.** SPECS.md Section 5's
//!    reason for static dispatch on the control path is determinism and
//!    allocation-freedom, which a stopwatch neither confirms nor refutes,
//!    and open question C-08 has not designated a benchmark host. The
//!    measurement test asserts that the run is real, that both variants
//!    compute the *same* action, and that each reported percentile is
//!    resolved by its own sample.
//! 3. **The recorded result is a null result, and the record says why.**
//!    The committed artifact
//!    `docs/benchmarks/dispatch-static-vs-dyn-2026-11-29.toml` records four
//!    repetitions whose forward-pass difference changes sign, and a
//!    per-tick difference of about one nanosecond whose sign is *opposite*
//!    between two builds that differ only in how this file rounds
//!    `elapsed_s` for printing. Those statements are fields in the record,
//!    not just prose, and
//!    `the_recorded_dispatch_artifact_is_the_arithmetic_of_its_own_run`
//!    recomputes each of them from the runs beside it.
//!
//! No `criterion` and no bench harness: the default dependency closure is
//! empty (`docs/decisions/0003-std-only-default-closure.md`), so timing is
//! `std::time::Instant`, as in `robot_control::qualification` (which
//! produced `docs/benchmarks/runtime-timing-2026-11-28.toml` the same way)
//! and in `crates/robot-skills/tests/exact_search_benchmark.rs`.
//!
//! The recorded run is:
//!
//! ```text
//! HOSTNAME=$(hostname) cargo test -p robot-control --release \
//!     --test dispatch_benchmark -- --nocapture --test-threads=1
//! ```
//!
//! The size half is not a stopwatch and is not measured from inside a
//! running test: it is read off the compiled test binary with `nm`, by the
//! commands the artifact records. A test cannot inspect its own
//! monomorphizations, so the artifact's `[size]` table is transcribed —
//! which is exactly why the re-parsing test recomputes every derived byte
//! figure from the raw counts beside it.

use robot_artifacts::toml::{to_string, Table, Value};
use robot_control::control_loop::{ControlLoop, ControlLoopConfig};
use robot_hardware::loopback::LoopbackDevice;
use robot_model::actuator::{
    ActuatorSpec, PdGains, ThermalLimits, TorqueSpeedEnvelope, Transmission,
};
use robot_model::joint::{JointKind, JointLimits, JointSpec};
use robot_model::link::{LinkSpec, MassProperties};
use robot_model::pose::RigidPose;
use robot_model::profile::{FirmwareContract, RobotProfile, PROFILE_SCHEMA_VERSION};
use robot_nn::init::initialize;
use robot_nn::layer::{Activation, Linear};
use robot_nn::mlp::{Mlp, MlpError, Scratch};
use robot_nn::policy::Policy;
use robot_supervisor::envelope::{EnvelopeConfig, EnvelopeMonitor, ReducedEnvelope};
use robot_supervisor::policy::FaultPolicy;
use robot_supervisor::supervisor::{CommandKind, FreshnessLimits, Supervisor};
use robot_types::frames::{FrameId, GravityConvention, Vec3};
use robot_types::ids::{ActuatorId, JointId, LinkId, Name};
use robot_types::mode::{Interlock, OperatingMode};
use robot_types::obs::Normalizer;
use robot_types::rng::{Rng, SeedStream};
use robot_types::schema::ExtensionTable;
use robot_types::time::{Duration, HostClock};
use robot_types::units::{
    Amperes, Celsius, Kilograms, NewtonMetres, Radians, RadiansPerSecond, Range,
};
use std::hint::black_box;
use std::time::Instant;

/// A minimal two-joint profile, just enough for `Supervisor::new` to
/// extract limits from. Not a claim about any real robot. The same fixture
/// as `robot_control::control_loop`'s own `two_joint_profile`, written out
/// here for the reason stated in this file's header.
fn two_joint_profile() -> RobotProfile {
    let mut mp = MassProperties::MASSLESS;
    mp.mass = Kilograms(1.0);
    let link = |id: u32, name: &str| LinkSpec {
        id: LinkId::new(id),
        name: Name::new(name).expect("a well-formed name"),
        mass: mp,
        collision: Vec::new(),
    };
    let joint = |id: u32, name: &str, parent: u32, child: u32| JointSpec {
        id: JointId::new(id),
        name: Name::new(name).expect("a well-formed name"),
        kind: JointKind::Revolute,
        parent: LinkId::new(parent),
        child: LinkId::new(child),
        origin: RigidPose::IDENTITY,
        axis: Vec3::unit_z(),
        limits: JointLimits::bounded(
            Range::<Radians>::new(Radians(-3.0), Radians(3.0)).expect("an ordered range"),
            RadiansPerSecond(10.0),
            NewtonMetres(50.0),
        ),
        sign: 1.0,
        zero_offset: 0.0,
    };
    let actuator = |id: u32, name: &str, joint: u32| ActuatorSpec {
        id: ActuatorId::new(id),
        name: Name::new(name).expect("a well-formed name"),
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
    RobotProfile {
        schema_version: PROFILE_SCHEMA_VERSION,
        name: Name::new("fixture-biped").expect("a well-formed name"),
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
/// interlocks closed: without one, a hardware mode is (correctly) refused
/// with `InterlockOpen` on every tick, and the ticks measured would be
/// escalations rather than nominal ticks.
fn attested_supervisor(profile: &RobotProfile, mode: OperatingMode) -> Supervisor<8> {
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
    .with_reduced_envelope(ReducedEnvelope::new(0.5, 0.5).expect("a halved envelope"));
    s.envelope_mut()
        .expect("an envelope was installed")
        .measure(
            &[0.0, 0.0],
            &[Celsius(25.0), Celsius(25.0)],
            &[],
            0.0,
            mode.required_interlocks(),
        );
    s
}

/// Schema identifier of the rendered record.
const SCHEMA: &str = "dispatch-benchmark/1";

/// The committed artifact this module produces and re-reads.
const ARTIFACT: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../docs/benchmarks/dispatch-static-vs-dyn-2026-11-29.toml"
);

/// Seeded so the weights, and therefore the arithmetic both variants do,
/// are reproducible: `robot_types::rng` is the deterministic PRNG.
const SEED: u64 = 0xD10C_2026;

/// Layer widths of the recorded forward-pass network: a plausible deployed
/// policy for the vendored 29-degree-of-freedom G1 — 96 observation
/// components in, two hidden layers, 29 joint targets out.
const WIDTHS_RECORDED: [usize; 4] = [96, 128, 128, 29];

/// Layer widths an unoptimized gate build runs. The dev profile runs the
/// same f64 loops without inlining or vectorization, and the full
/// workspace suite runs this binary beside `robot-control`'s own wall-clock
/// qualification test, whose tail is already contention-sensitive
/// (`docs/benchmarks/runtime-timing-2026-11-28.toml` records a 37x tail
/// regression from exactly that). So the gate exercises the machinery on a
/// small network, costing about a tenth of a second, and the artifact comes
/// from `--release`, which it states.
const WIDTHS_GATE: [usize; 4] = [16, 32, 32, 4];

/// A trait-object policy: one `Box<dyn Policy>` behind the same trait the
/// loop calls, so every inference is an indirect call through a vtable
/// instead of a monomorphized one.
///
/// This is the *only* trait-object formulation of the control path in the
/// workspace, it lives in `tests/` rather than in the library, and it is
/// here to be measured. It forwards without adding work: the width and
/// scratch questions are answered by the boxed policy itself, so the
/// difference between this and the generic path is the indirection and
/// nothing else.
struct BoxedPolicy {
    inner: Box<dyn Policy>,
}

impl Policy for BoxedPolicy {
    fn input_width(&self) -> usize {
        self.inner.input_width()
    }

    fn output_width(&self) -> usize {
        self.inner.output_width()
    }

    fn scratch_len(&self) -> usize {
        self.inner.scratch_len()
    }

    fn act(
        &self,
        observation: &[f64],
        action: &mut [f64],
        scratch: &mut Scratch,
    ) -> Result<(), MlpError> {
        self.inner.act(observation, action, scratch)
    }
}

/// How this build is sized. Stated in the record, because a dev-profile
/// figure and a release figure are not the same measurement.
struct RunSize {
    widths: [usize; 4],
    /// Forward-pass samples per variant. Each is a timed batch of
    /// [`RunSize::calls_per_sample`] calls.
    forward_samples: usize,
    /// Calls per timed forward-pass batch. A single forward pass is tens of
    /// nanoseconds to tens of microseconds and `Instant::now` costs tens of
    /// nanoseconds itself, so one call per sample would partly measure the
    /// clock; the batch amortizes it and the record reports per-call cost
    /// derived from the batch.
    calls_per_sample: usize,
    /// Ticks per variant.
    ticks: usize,
}

fn run_size() -> RunSize {
    if cfg!(debug_assertions) {
        RunSize {
            widths: WIDTHS_GATE,
            forward_samples: 400,
            calls_per_sample: 16,
            ticks: 400,
        }
    } else {
        RunSize {
            widths: WIDTHS_RECORDED,
            forward_samples: 4_000,
            calls_per_sample: 8,
            ticks: 5_000,
        }
    }
}

/// One variant's timed samples, in nanoseconds.
struct Timed {
    label: &'static str,
    /// Per-unit cost of each sample: per call for the forward pass, per
    /// tick for the loop.
    per_unit_ns: Vec<f64>,
    /// Units measured in total.
    units: usize,
    /// Wall time of the whole measured sequence.
    elapsed_s: f64,
}

impl Timed {
    fn with_capacity(label: &'static str, samples: usize) -> Self {
        Self {
            label,
            per_unit_ns: Vec::with_capacity(samples),
            units: 0,
            elapsed_s: 0.0,
        }
    }

    fn sorted(&mut self) -> &[f64] {
        self.per_unit_ns.sort_by(f64::total_cmp);
        &self.per_unit_ns
    }

    /// Whether `q` is resolved by this sample at all, rather than being the
    /// maximum under a percentile's name. Same rule as
    /// `robot_control::qualification::Distribution::is_resolved_at`.
    fn is_resolved_at(&self, q: f64) -> bool {
        (self.per_unit_ns.len() as f64) * (1.0 - q) >= 1.0
    }

    fn mean_ns(&self) -> f64 {
        self.elapsed_s * 1e9 / self.units as f64
    }

    fn table(&mut self) -> Table {
        let samples = self.per_unit_ns.len();
        let units = self.units;
        let elapsed_s = self.elapsed_s;
        let mean = self.mean_ns();
        let resolved_999 = self.is_resolved_at(0.999);
        let label = self.label.to_owned();
        let sorted = self.sorted();
        let mut t = Table::new();
        t.insert("label", Value::String(label));
        t.insert("samples", Value::Integer(samples as i64));
        t.insert("units", Value::Integer(units as i64));
        t.insert("elapsed_s", Value::Float(round9(elapsed_s)));
        t.insert("mean_ns", Value::Float(round3(mean)));
        t.insert("min_ns", Value::Float(round3(sorted[0])));
        t.insert("p50_ns", Value::Float(round3(quantile(sorted, 0.50))));
        t.insert("p99_ns", Value::Float(round3(quantile(sorted, 0.99))));
        t.insert("p999_ns", Value::Float(round3(quantile(sorted, 0.999))));
        t.insert("max_ns", Value::Float(round3(sorted[sorted.len() - 1])));
        t.insert("p999_resolved", Value::Boolean(resolved_999));
        t
    }
}

fn round3(x: f64) -> f64 {
    (x * 1e3).round() / 1e3
}

/// Elapsed seconds are kept to the nanosecond, not to the microsecond: the
/// re-parsing test recomputes each mean from `elapsed_s` and the unit
/// count, and over 5000 ticks of 190 ns a microsecond of rounding is 0.1 ns
/// of mean — which would make the record's own arithmetic uncheckable at
/// the resolution the comparison needs.
fn round9(x: f64) -> f64 {
    (x * 1e9).round() / 1e9
}

/// The spread of one quantity's dyn-minus-static difference across the
/// recorded repetitions. Built while re-reading the committed record, so
/// the record's stated conclusions can be checked against its own runs.
#[derive(Default)]
struct Spread {
    differences_ns: Vec<f64>,
    percents: Vec<f64>,
}

impl Spread {
    fn add(&mut self, difference_ns: f64, percent: f64) {
        self.differences_ns.push(difference_ns);
        self.percents.push(percent);
    }

    /// Whether the difference is positive in one repetition and negative in
    /// another — the condition under which no repetition locates a cost or
    /// a benefit.
    fn changes_sign(&self) -> bool {
        self.differences_ns.iter().any(|d| *d > 0.0) && self.differences_ns.iter().any(|d| *d < 0.0)
    }

    fn min_ns(&self) -> f64 {
        self.differences_ns
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
    }

    fn max_ns(&self) -> f64 {
        self.differences_ns
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
    }

    fn abs_max_percent(&self) -> f64 {
        self.percents
            .iter()
            .map(|p| p.abs())
            .fold(0.0_f64, f64::max)
    }
}

/// Nearest-rank quantile of an already sorted sample, as in
/// [`robot_control::qualification`].
fn quantile(sorted: &[f64], q: f64) -> f64 {
    let last = sorted.len() - 1;
    let rank = (q * last as f64).round();
    sorted[(rank as usize).min(last)]
}

/// The difference between two variants, as the record states it: raw means
/// and percentiles stay in their own tables, and this table is the
/// subtraction, labelled so a reader knows which way round it is.
fn delta(statik: &mut Timed, dynamic: &mut Timed) -> Table {
    let s = statik.mean_ns();
    let d = dynamic.mean_ns();
    let s50 = quantile(statik.sorted(), 0.50);
    let d50 = quantile(dynamic.sorted(), 0.50);
    // The minimum is the least-interrupted sample of each variant, and on a
    // loaded machine it is the only one of these three estimators that is
    // not mostly scheduling. It is reported alongside, not instead: a
    // minimum is not a distribution.
    let smin = statik.sorted()[0];
    let dmin = dynamic.sorted()[0];
    let mut t = Table::new();
    t.insert("basis", Value::String("dyn minus static".to_owned()));
    t.insert("static_mean_ns", Value::Float(round3(s)));
    t.insert("dyn_mean_ns", Value::Float(round3(d)));
    t.insert("mean_ns", Value::Float(round3(d - s)));
    t.insert("mean_percent", Value::Float(round3(100.0 * (d - s) / s)));
    t.insert("static_p50_ns", Value::Float(round3(s50)));
    t.insert("dyn_p50_ns", Value::Float(round3(d50)));
    t.insert("p50_ns", Value::Float(round3(d50 - s50)));
    t.insert(
        "p50_percent",
        Value::Float(round3(100.0 * (d50 - s50) / s50)),
    );
    t.insert("static_min_ns", Value::Float(round3(smin)));
    t.insert("dyn_min_ns", Value::Float(round3(dmin)));
    t.insert("min_ns", Value::Float(round3(dmin - smin)));
    t.insert(
        "min_percent",
        Value::Float(round3(100.0 * (dmin - smin) / smin)),
    );
    t
}

/// The network both variants run. One `Mlp`, cloned, so the weights are
/// identical and the two paths do the same arithmetic.
fn network(widths: &[usize; 4]) -> Mlp {
    let mut rng = Rng::new(SeedStream::new(SEED, 1).derive("dispatch-benchmark"));
    initialize(
        widths,
        vec![Activation::Tanh, Activation::Tanh, Activation::Identity],
        &mut rng,
    )
    .expect("a well-formed layer stack")
}

/// A reproducible observation of `width` components.
fn observation(width: usize) -> Vec<f64> {
    let mut rng = Rng::new(SeedStream::new(SEED, 2).derive("observation"));
    (0..width).map(|_| rng.standard_normal()).collect()
}

/// One timed batch of forward passes through a statically dispatched
/// policy. Generic, so the call monomorphizes exactly as the loop's does.
fn static_batch<P: Policy>(
    policy: &P,
    observation: &[f64],
    action: &mut [f64],
    scratch: &mut Scratch,
    calls: usize,
) -> (f64, f64) {
    let started = Instant::now();
    let mut sink = 0.0;
    for _ in 0..calls {
        policy
            .act(black_box(observation), action, scratch)
            .expect("the observation has the policy's width");
        sink += black_box(action[0]);
    }
    (started.elapsed().as_secs_f64(), sink)
}

/// The same batch through a trait object. The only difference from
/// [`static_batch`] is that `policy` is unsized, so `act` is an indirect
/// call the compiler cannot inline or hoist.
fn dyn_batch(
    policy: &dyn Policy,
    observation: &[f64],
    action: &mut [f64],
    scratch: &mut Scratch,
    calls: usize,
) -> (f64, f64) {
    let started = Instant::now();
    let mut sink = 0.0;
    for _ in 0..calls {
        policy
            .act(black_box(observation), action, scratch)
            .expect("the observation has the policy's width");
        sink += black_box(action[0]);
    }
    (started.elapsed().as_secs_f64(), sink)
}

/// The forward-pass measurement: the same network, the same weights, the
/// same observation, called through a concrete type and through a trait
/// object, interleaved sample by sample so neither variant owns a
/// different part of the run's thermal or scheduling history.
fn measure_forward(size: &RunSize) -> (Timed, Timed, Vec<f64>, Vec<f64>) {
    let net = network(&size.widths);
    let obs = observation(net.input_width());
    let boxed: Box<dyn Policy> = Box::new(network(&size.widths));

    let mut static_action = vec![0.0; net.output_width()];
    let mut dyn_action = vec![0.0; net.output_width()];
    let mut static_scratch = Scratch::new(net.scratch_len());
    let mut dyn_scratch = Scratch::new(net.scratch_len());

    let mut statik = Timed::with_capacity("mlp-forward-static", size.forward_samples);
    let mut dynamic = Timed::with_capacity("mlp-forward-dyn", size.forward_samples);

    // Warm-up, outside both clocks: the first pass pays for cold caches and
    // the branch predictor's ignorance, and at these sample sizes that cost
    // would land entirely in one variant's minimum.
    let _ = static_batch(
        &net,
        &obs,
        &mut static_action,
        &mut static_scratch,
        size.calls_per_sample,
    );
    let _ = dyn_batch(
        &*boxed,
        &obs,
        &mut dyn_action,
        &mut dyn_scratch,
        size.calls_per_sample,
    );

    let calls = size.calls_per_sample as f64;
    for _ in 0..size.forward_samples {
        let (elapsed, _) = static_batch(
            &net,
            &obs,
            &mut static_action,
            &mut static_scratch,
            size.calls_per_sample,
        );
        statik.per_unit_ns.push(elapsed * 1e9 / calls);
        statik.units += size.calls_per_sample;
        statik.elapsed_s += elapsed;

        let (elapsed, _) = dyn_batch(
            &*boxed,
            &obs,
            &mut dyn_action,
            &mut dyn_scratch,
            size.calls_per_sample,
        );
        dynamic.per_unit_ns.push(elapsed * 1e9 / calls);
        dynamic.units += size.calls_per_sample;
        dynamic.elapsed_s += elapsed;
    }
    (statik, dynamic, static_action, dyn_action)
}

/// A two-joint loop over the given policy, built exactly as
/// [`robot_control::qualification`]'s host-clock run builds its own.
fn loop_over<P: Policy>(policy: P) -> ControlLoop<LoopbackDevice, HostClock, 8, P> {
    let profile = two_joint_profile();
    let mode = OperatingMode::HwSupported;
    ControlLoop::new(ControlLoopConfig {
        policy,
        normalizer: Normalizer::new(2, 5.0),
        supervisor: attested_supervisor(&profile, mode),
        adapter: LoopbackDevice::new(2, 0),
        clock: HostClock::new(),
        mode,
        budget: Duration::from_millis(8),
        freshness: FreshnessLimits {
            observation: Duration::from_millis(50),
            comms: Duration::from_millis(100),
        },
    })
}

/// One nominal tick: renew the interlock report, then time `tick` alone.
/// Renewing is the caller's obligation under ADR 0028, not the runtime's
/// cost, and timing it would put the same constant in both variants while
/// diluting the difference being measured.
///
/// No feedback is injected. The loop transmits its own command every tick
/// and the loopback device is built with `delay_ticks = 0`, so each tick
/// polls the previous tick's command as feedback — which is what makes the
/// measured ticks nominal, and is checked after the run by requiring the
/// supervisor's fault log to be empty.
fn timed_tick<P: Policy>(
    loop_: &mut ControlLoop<LoopbackDevice, HostClock, 8, P>,
    closed: &[Interlock],
) -> f64 {
    loop_.set_closed_interlocks(closed);
    let started = Instant::now();
    let timing = loop_.tick().expect("a nominal tick");
    let elapsed = started.elapsed().as_secs_f64();
    black_box(timing.compute_duration.nanos());
    elapsed * 1e9
}

/// The tick measurement: two loops differing only in how the policy is
/// dispatched, ticked alternately.
fn measure_tick(size: &RunSize) -> (Timed, Timed) {
    let net = {
        let layer = Linear::new(2, 2, vec![1.0, 0.0, 0.0, 1.0], vec![0.0, 0.0])
            .expect("a two-by-two identity layer");
        Mlp::new(vec![layer], vec![Activation::Identity]).expect("one layer, one activation")
    };
    let mut static_loop = loop_over(net.clone());
    let mut dyn_loop = loop_over(BoxedPolicy {
        inner: Box::new(net),
    });
    let closed: Vec<Interlock> = OperatingMode::HwSupported.required_interlocks().to_vec();

    let mut statik = Timed::with_capacity("control-tick-static", size.ticks);
    let mut dynamic = Timed::with_capacity("control-tick-dyn", size.ticks);
    // Warm-up, and the first tick of all, which has no prior command to
    // poll as feedback and is therefore the one tick that legitimately
    // escalates. Faults logged here are excluded from the nominal check
    // below by counting from after the warm-up.
    for _ in 0..16 {
        timed_tick(&mut static_loop, &closed);
        timed_tick(&mut dyn_loop, &closed);
    }
    let faults_before = (faults_seen(&static_loop), faults_seen(&dyn_loop));
    for _ in 0..size.ticks {
        let ns = timed_tick(&mut static_loop, &closed);
        statik.per_unit_ns.push(ns);
        statik.units += 1;
        statik.elapsed_s += ns / 1e9;

        let ns = timed_tick(&mut dyn_loop, &closed);
        dynamic.per_unit_ns.push(ns);
        dynamic.units += 1;
        dynamic.elapsed_s += ns / 1e9;
    }
    // A measured tick must be a nominal tick. An escalating tick takes a
    // different route through `tick` — the safe command instead of the
    // policy's — so a run that quietly escalated would be timing the
    // supervisor's fallback and not dispatch at all.
    assert_eq!(
        (faults_seen(&static_loop), faults_seen(&dyn_loop)),
        faults_before,
        "the supervisor logged a fault during the measured ticks, so these \
         are not nominal ticks"
    );
    (statik, dynamic)
}

/// Faults the supervisor has logged, including those its bounded log
/// dropped. Monotone, so comparing it before and after the measured phase
/// says whether anything escalated during it.
fn faults_seen<P: Policy>(loop_: &ControlLoop<LoopbackDevice, HostClock, 8, P>) -> (usize, u32) {
    let log = loop_.supervisor_log();
    (log.len(), log.overflowed())
}

/// The host this ran on, as far as the environment can say. Part of the
/// result: SPECS.md Section 3 does not let a measurement transfer to
/// another machine.
fn host_name() -> String {
    std::env::var("HOSTNAME")
        .or_else(|_| std::env::var("HOST"))
        .unwrap_or_else(|_| "unnamed-host".to_owned())
}

fn render(
    size: &RunSize,
    forward: (&mut Timed, &mut Timed),
    tick: (&mut Timed, &mut Timed),
) -> String {
    let (fwd_static, fwd_dyn) = forward;
    let (tick_static, tick_dyn) = tick;
    let mut root = Table::new();
    root.insert("schema", Value::String(SCHEMA.to_owned()));
    root.insert("host", Value::String(host_name()));
    root.insert(
        "profile",
        Value::String(
            if cfg!(debug_assertions) {
                "dev"
            } else {
                "release"
            }
            .to_owned(),
        ),
    );
    root.insert("clock", Value::String("HostMonotonic".to_owned()));
    root.insert("seed", Value::Integer(SEED as i64));
    root.insert("host_designated", Value::Boolean(false));
    root.insert("open_question", Value::String("C-08".to_owned()));

    let mut fwd = Table::new();
    fwd.insert(
        "network",
        Value::String(
            size.widths
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join("-"),
        ),
    );
    fwd.insert(
        "calls_per_sample",
        Value::Integer(size.calls_per_sample as i64),
    );
    fwd.insert("delta", Value::Table(delta(fwd_static, fwd_dyn)));
    fwd.insert("static", Value::Table(fwd_static.table()));
    fwd.insert("dynamic", Value::Table(fwd_dyn.table()));
    root.insert("forward", Value::Table(fwd));

    let mut t = Table::new();
    t.insert("joints", Value::Integer(2));
    t.insert("adapter", Value::String("loopback".to_owned()));
    t.insert("mode", Value::String("hw-supported".to_owned()));
    t.insert("delta", Value::Table(delta(tick_static, tick_dyn)));
    t.insert("static", Value::Table(tick_static.table()));
    t.insert("dynamic", Value::Table(tick_dyn.table()));
    root.insert("tick", Value::Table(t));

    to_string(&root)
}

/// The measurement run. Prints the record under `--nocapture`.
///
/// What it asserts is that the run happened and is self-consistent: both
/// variants ran, both produced the *same* action to the last bit, and every
/// percentile reported is resolved by its own sample. It asserts nothing
/// about which dispatch is faster. On an undesignated host (C-08) a
/// nanosecond-scale difference is not a verdict, and SPECS.md Section 5's
/// reason for static dispatch on the control path — determinism and no
/// allocation after activation — is not a thing a stopwatch can test.
#[test]
fn a_dispatch_run_measures_static_and_dynamic_on_the_same_work() {
    let size = run_size();
    let (mut fwd_static, mut fwd_dyn, static_action, dyn_action) = measure_forward(&size);
    let (mut tick_static, mut tick_dyn) = measure_tick(&size);

    assert_eq!(
        static_action, dyn_action,
        "the two variants must compute the same action, or the comparison \
         is between two different pieces of work"
    );
    for timed in [&fwd_static, &fwd_dyn, &tick_static, &tick_dyn] {
        assert_eq!(timed.per_unit_ns.len(), timed.per_unit_ns.capacity());
        assert!(
            timed.mean_ns() > 0.0,
            "{}: a real clock must produce a non-zero duration",
            timed.label
        );
        assert!(
            timed.is_resolved_at(0.99),
            "{}: p99 rests on {} samples, which does not resolve it",
            timed.label,
            timed.per_unit_ns.len()
        );
    }
    assert_eq!(
        fwd_static.units,
        size.forward_samples * size.calls_per_sample
    );
    assert_eq!(tick_static.units, size.ticks);

    let report = render(
        &size,
        (&mut fwd_static, &mut fwd_dyn),
        (&mut tick_static, &mut tick_dyn),
    );
    println!("{report}");
    let parsed =
        robot_artifacts::toml::parse(&report).expect("the record is in the bounded subset");
    assert_eq!(parsed.require_str("schema").unwrap(), SCHEMA);
    assert!(!parsed.require_bool("host_designated").unwrap());
}

/// The rendered record must stay the arithmetic of its own run.
///
/// A `docs/benchmarks/` file is prose plus numbers, and prose is where a
/// figure quietly stops matching the run behind it — this session found
/// stale quoted measurements in four separate records. So the committed
/// artifact is read back through `robot_artifacts::toml` and every derived
/// figure is recomputed from the raw counts beside it: the means from
/// elapsed time and unit counts, the deltas from the two means, and the
/// size table's differences and per-instantiation costs from the symbol
/// byte counts. A hand-edited number fails here.
#[test]
fn the_recorded_dispatch_artifact_is_the_arithmetic_of_its_own_run() {
    let text = std::fs::read_to_string(ARTIFACT).expect("the recorded run is committed");
    let table = robot_artifacts::toml::parse(&text).expect("the record parses");
    assert_eq!(table.require_str("schema").expect("a schema name"), SCHEMA);
    assert!(
        !table
            .require_bool("host_designated")
            .expect("the host's status is recorded"),
        "C-08 has not designated a benchmark host; the record must not claim one"
    );
    assert_eq!(
        table
            .require_str("open_question")
            .expect("the open question"),
        "C-08"
    );

    for section in ["forward", "tick"] {
        let outer = table.require_table(section).expect("a measured section");
        for variant in ["static", "dynamic"] {
            let v = outer.require_table(variant).expect("a variant table");
            let samples = v.require_integer("samples").expect("samples");
            let units = v.require_integer("units").expect("units");
            let elapsed = v.require_float("elapsed_s").expect("elapsed_s");
            let mean = v.require_float("mean_ns").expect("mean_ns");
            let recomputed = elapsed * 1e9 / units as f64;
            assert!(
                (recomputed - mean).abs() / mean < 1e-4,
                "{section}.{variant}: recorded {mean} ns per unit, its own \
                 numbers give {recomputed}"
            );
            assert_eq!(
                v.require_bool("p999_resolved").expect("resolution"),
                (samples as f64) * 0.001 >= 1.0,
                "{section}.{variant}: p99.9 resolution does not follow from \
                 its own sample size"
            );
            // Percentiles are an ordering, and a record whose ordering is
            // broken was edited, not measured.
            let mut previous = f64::NEG_INFINITY;
            for key in ["min_ns", "p50_ns", "p99_ns", "p999_ns", "max_ns"] {
                let value = v.require_float(key).expect("a percentile");
                assert!(
                    value >= previous,
                    "{section}.{variant}: {key} is below the previous quantile"
                );
                previous = value;
            }
        }
        // The delta table is a subtraction of the two variants' own
        // figures, not an independent number.
        let d = outer.require_table("delta").expect("the delta table");
        assert_eq!(d.require_str("basis").unwrap(), "dyn minus static");
        for (stat_key, dyn_key, difference, percent, source) in [
            (
                "static_mean_ns",
                "dyn_mean_ns",
                "mean_ns",
                "mean_percent",
                "mean_ns",
            ),
            (
                "static_p50_ns",
                "dyn_p50_ns",
                "p50_ns",
                "p50_percent",
                "p50_ns",
            ),
            (
                "static_min_ns",
                "dyn_min_ns",
                "min_ns",
                "min_percent",
                "min_ns",
            ),
        ] {
            let s = d.require_float(stat_key).expect("the static figure");
            let y = d.require_float(dyn_key).expect("the dyn figure");
            assert!(
                (s - outer
                    .require_table("static")
                    .unwrap()
                    .require_float(source)
                    .unwrap())
                .abs()
                    < 1e-3,
                "{section}.delta.{stat_key} is not the static variant's own {source}"
            );
            assert!(
                (y - outer
                    .require_table("dynamic")
                    .unwrap()
                    .require_float(source)
                    .unwrap())
                .abs()
                    < 1e-3,
                "{section}.delta.{dyn_key} is not the dyn variant's own {source}"
            );
            let recorded = d.require_float(difference).expect("the difference");
            assert!(
                (recorded - (y - s)).abs() < 2e-3,
                "{section}.delta.{difference}: recorded {recorded}, {y} - {s} \
                 is {}",
                y - s
            );
            let recorded_percent = d.require_float(percent).expect("the percentage");
            let recomputed_percent = 100.0 * (y - s) / s;
            assert!(
                (recorded_percent - recomputed_percent).abs() < 1e-2,
                "{section}.delta.{percent}: recorded {recorded_percent}, its \
                 own figures give {recomputed_percent}"
            );
        }
    }

    // The four repetitions are the evidence behind the record's two
    // conclusions, and `[conclusion]` states those conclusions as fields
    // precisely so they can be recomputed from the repetitions rather than
    // believed. Each run's percentage and nanosecond difference come from
    // its own means and minima; the sign behaviour, the ranges and the
    // extremes then have to agree with what `[conclusion]` claims. A
    // record edited to read as a consistent benefit, or a conclusion left
    // behind by a re-recorded run, fails here.
    let repeats = table.require_table("repeat").expect("the repeat table");
    let mut forward = Spread::default();
    let mut tick = Spread::default();
    for run in ["r1", "r2", "r3", "r4"] {
        let r = repeats.require_table(run).expect("a repetition");
        for (prefix, spread) in [("forward", &mut forward), ("tick", &mut tick)] {
            let s = r
                .require_float(&format!("{prefix}_static_mean_ns"))
                .expect("the static mean");
            let y = r
                .require_float(&format!("{prefix}_dyn_mean_ns"))
                .expect("the dyn mean");
            let recorded = r
                .require_float(&format!("{prefix}_delta_percent"))
                .expect("the percentage");
            let recomputed = 100.0 * (y - s) / s;
            assert!(
                (recorded - recomputed).abs() < 1e-2,
                "repeat.{run}.{prefix}_delta_percent: recorded {recorded}, \
                 its own means give {recomputed}"
            );
            let smin = r
                .require_float(&format!("{prefix}_static_min_ns"))
                .expect("the static minimum");
            let ymin = r
                .require_float(&format!("{prefix}_dyn_min_ns"))
                .expect("the dyn minimum");
            let recorded_min = r
                .require_float(&format!("{prefix}_min_delta_ns"))
                .expect("the minimum's difference");
            assert!(
                (recorded_min - (ymin - smin)).abs() < 2e-3,
                "repeat.{run}.{prefix}_min_delta_ns: recorded {recorded_min}, \
                 its own minima give {}",
                ymin - smin
            );
            spread.add(y - s, recomputed);
        }
    }

    // The preceding build's tick runs, kept because their sign is the
    // opposite of the recorded build's. Only the means are recorded for
    // them, and the same recomputation applies.
    let earlier = table
        .require_table("earlier_build")
        .expect("the earlier build's runs");
    let mut earlier_tick = Spread::default();
    for run in ["r1", "r2", "r3", "r4"] {
        let r = earlier.require_table(run).expect("a repetition");
        let s = r
            .require_float("tick_static_mean_ns")
            .expect("the static mean");
        let y = r.require_float("tick_dyn_mean_ns").expect("the dyn mean");
        let recorded = r
            .require_float("tick_delta_percent")
            .expect("the percentage");
        let recomputed = 100.0 * (y - s) / s;
        assert!(
            (recorded - recomputed).abs() < 1e-2,
            "earlier_build.{run}.tick_delta_percent: recorded {recorded}, \
             its own means give {recomputed}"
        );
        earlier_tick.add(y - s, recomputed);
    }

    let conclusion = table
        .require_table("conclusion")
        .expect("the conclusion table");
    for (key, spread) in [
        ("forward_delta_changes_sign", &forward),
        ("tick_delta_changes_sign", &tick),
        ("earlier_build_tick_delta_changes_sign", &earlier_tick),
    ] {
        assert_eq!(
            conclusion.require_bool(key).expect("a sign claim"),
            spread.changes_sign(),
            "conclusion.{key} does not follow from the repetitions beside it"
        );
    }
    // The load-bearing claim of the whole record: the tick difference is
    // consistent inside each build and opposite between the two, which is
    // what makes it layout rather than dispatch. It is a field, so it is
    // recomputed here from the two sets of runs.
    assert_eq!(
        conclusion
            .require_bool("tick_delta_sign_differs_between_builds")
            .expect("the cross-build claim"),
        tick.max_ns() * earlier_tick.min_ns() < 0.0,
        "conclusion.tick_delta_sign_differs_between_builds does not follow \
         from [repeat] and [earlier_build]"
    );
    for (key, claimed, measured) in [
        (
            "forward_delta_percent_abs_max",
            conclusion
                .require_float("forward_delta_percent_abs_max")
                .expect("the forward extreme"),
            forward.abs_max_percent(),
        ),
        (
            "tick_delta_ns_min",
            conclusion
                .require_float("tick_delta_ns_min")
                .expect("the tick minimum"),
            tick.min_ns(),
        ),
        (
            "tick_delta_ns_max",
            conclusion
                .require_float("tick_delta_ns_max")
                .expect("the tick maximum"),
            tick.max_ns(),
        ),
        (
            "tick_delta_percent_abs_max",
            conclusion
                .require_float("tick_delta_percent_abs_max")
                .expect("the tick extreme"),
            tick.abs_max_percent(),
        ),
        (
            "earlier_build_tick_delta_ns_min",
            conclusion
                .require_float("earlier_build_tick_delta_ns_min")
                .expect("the earlier minimum"),
            earlier_tick.min_ns(),
        ),
        (
            "earlier_build_tick_delta_ns_max",
            conclusion
                .require_float("earlier_build_tick_delta_ns_max")
                .expect("the earlier maximum"),
            earlier_tick.max_ns(),
        ),
    ] {
        assert!(
            (claimed - measured).abs() < 1e-2,
            "conclusion.{key}: recorded {claimed}, the repetitions give {measured}"
        );
    }

    // The size half, which is the one such benchmarks skip. Appendix D.1
    // names binary-size growth explicitly, so the record carries symbol
    // byte counts read off the compiled binary with `nm`, and every
    // derived figure is recomputed here.
    let size = table.require_table("size").expect("the size table");
    let statik = size.require_table("static").expect("the static symbols");
    let dynamic = size.require_table("dynamic").expect("the dyn symbols");
    let instantiations = statik
        .require_integer("instantiations")
        .expect("monomorphization count");
    let static_bytes = statik.require_integer("text_bytes").expect("text bytes");
    assert!(
        instantiations >= 1,
        "a static path has at least one monomorphization"
    );
    let per = statik
        .require_float("bytes_per_instantiation")
        .expect("the per-instantiation cost");
    let recomputed = static_bytes as f64 / instantiations as f64;
    assert!(
        (per - recomputed).abs() < 1e-2,
        "size.static.bytes_per_instantiation: recorded {per}, {static_bytes} \
         bytes over {instantiations} instantiations is {recomputed}"
    );
    let share = statik
        .require_float("share_of_text_percent")
        .expect("the share of .text");
    // The share is of the binary the count was taken in, which is named
    // beside it: the monomorphization family is counted in the crate's own
    // test binary, not in this benchmark's.
    let text_bytes = statik
        .require_integer("text_bytes_of_binary")
        .expect("the .text size of that binary");
    let recomputed = 100.0 * static_bytes as f64 / text_bytes as f64;
    assert!(
        (share - recomputed).abs() < 1e-2,
        "size.static.share_of_text_percent: recorded {share}, {static_bytes} \
         of {text_bytes} bytes is {recomputed}"
    );

    // The vtable is arithmetic on the trait's method count, which the
    // record says; it is not a symbol `nm` can name.
    let entries = dynamic
        .require_integer("vtable_entries")
        .expect("vtable entries");
    let pointer = dynamic
        .require_integer("pointer_bytes")
        .expect("the pointer width");
    assert_eq!(
        dynamic
            .require_integer("vtable_bytes")
            .expect("vtable size"),
        entries * pointer,
        "size.dynamic.vtable_bytes is not its own entry count at its own pointer width"
    );

    // The delta is the pair of `tick` bodies that differ only in the
    // policy type: the static side is the comparable body, not the sum of
    // all eleven, which differ in adapter and clock too.
    let delta = size.require_table("delta").expect("the size delta");
    let comparable = statik
        .require_integer("comparable_text_bytes")
        .expect("the comparable body");
    let dyn_bytes = dynamic.require_integer("text_bytes").expect("text bytes");
    assert_eq!(
        delta
            .require_integer("static_text_bytes")
            .expect("the static side"),
        comparable,
        "size.delta.static_text_bytes is not the comparable monomorphization"
    );
    assert_eq!(
        delta
            .require_integer("dyn_text_bytes")
            .expect("the dyn side"),
        dyn_bytes,
        "size.delta.dyn_text_bytes is not the dyn variant's own body"
    );
    let recorded = delta.require_integer("text_bytes").expect("the difference");
    assert_eq!(
        recorded,
        dyn_bytes - comparable,
        "size.delta.text_bytes is not the difference of the two counts beside it"
    );
    let percent = delta.require_float("text_percent").expect("the percentage");
    let recomputed = 100.0 * (dyn_bytes - comparable) as f64 / comparable as f64;
    assert!(
        (percent - recomputed).abs() < 1e-2,
        "size.delta.text_percent: recorded {percent}, its own counts give {recomputed}"
    );
}
