//! The control-loop timing qualification run of SPECS.md Section 5.
//!
//! Section 5's initial engineering objective is "p99.9 under 8 ms on
//! representative load", and acceptance row A-15 requires "measured
//! end-to-end deadline/freshness results on designated hardware under
//! load; compute duration, sensor-to-command age and decision age reported
//! separately".
//!
//! Nothing measured any of it. [`crate::timing::TimingHistory`] keeps a
//! bounded ring of recent ticks, which is what a running robot needs, but
//! the loop's own tests drive a `SteppedClock` the test never advances, so
//! every measured duration in the workspace was exactly zero and no
//! percentile existed. `docs/benchmarks/` was empty.
//!
//! This module is the missing piece: a collector that takes each tick's
//! [`TickTiming`] and a report that states the three quantities
//! *separately*, with the sample size next to every percentile.
//!
//! Three deliberate properties:
//!
//! 1. **Nothing is collapsed.** Section 5 forbids reporting one number for
//!    compute duration and decision age, so [`TimingReport`] has a separate
//!    [`Distribution`] for each, and the sensor and decision ages are
//!    `Option`al because a tick may genuinely have neither.
//! 2. **The sample size travels with the percentile.** A p99.9 over 200
//!    ticks is the maximum wearing a percentile's name.
//!    [`Distribution::is_resolved_at`] says whether a quantile is resolved
//!    by the sample at all, and the rendered report carries `ticks` beside
//!    every number, so a reader can refuse an unresolved one.
//! 3. **Collection allocates nothing per tick.** The sample buffer is
//!    reserved up front and [`TimingCollector::record`] never grows it; a
//!    run longer than the reservation stops sampling and counts the
//!    overflow rather than allocating inside the measured loop, which
//!    would measure the allocator.
//!
//! What this module does not do is claim a hard-real-time guarantee.
//! Section 5 is explicit that scheduling measurements are not one, and a
//! report produced here is a measurement on the host it ran on, named in
//! the report.

use crate::timing::TickTiming;
use robot_artifacts::toml::{to_string, Table, Value};
use robot_types::time::{ClockId, Duration};

/// The schema identifier of a rendered report.
pub const TIMING_REPORT_SCHEMA: &str = "runtime-timing/1";

/// A measured distribution of one timing quantity.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Distribution {
    /// Number of samples it was computed from.
    pub samples: usize,
    /// Smallest sample.
    pub min: Duration,
    /// Median.
    pub p50: Duration,
    /// 99th percentile.
    pub p99: Duration,
    /// 99.9th percentile.
    pub p999: Duration,
    /// Largest sample.
    pub max: Duration,
}

impl Distribution {
    /// Computes the distribution of `samples`, which is sorted in place.
    ///
    /// Returns `None` for an empty sample: a distribution over nothing is
    /// not a distribution, and reporting zeros for it would read as a fast
    /// loop.
    #[must_use]
    pub fn of(samples: &mut [Duration]) -> Option<Self> {
        if samples.is_empty() {
            return None;
        }
        samples.sort_unstable_by_key(|d| d.nanos());
        Some(Self {
            samples: samples.len(),
            min: samples[0],
            p50: quantile(samples, 0.50),
            p99: quantile(samples, 0.99),
            p999: quantile(samples, 0.999),
            max: samples[samples.len() - 1],
        })
    }

    /// Whether this sample is large enough for `q` to be a percentile
    /// rather than the maximum under another name.
    ///
    /// A quantile `q` is resolved when at least one sample is expected to
    /// fall above it, i.e. `samples * (1 - q) >= 1`. p99.9 therefore needs
    /// a thousand ticks.
    #[must_use]
    pub fn is_resolved_at(&self, q: f64) -> bool {
        (self.samples as f64) * (1.0 - q) >= 1.0
    }
}

/// The nearest-rank quantile of an already sorted sample.
fn quantile(sorted: &[Duration], q: f64) -> Duration {
    let last = sorted.len() - 1;
    let rank = (q * last as f64).round();
    // `rank` is in [0, last] by construction for q in [0, 1]; the clamp is
    // belt and braces against a rounding surprise at the top end.
    let index = (rank as usize).min(last);
    sorted[index]
}

/// Collects one qualification run's per-tick timings.
pub struct TimingCollector {
    compute: Vec<Duration>,
    sensor_age: Vec<Duration>,
    decision_age: Vec<Duration>,
    worst_margin: Option<Duration>,
    missed_deadlines: u64,
    ticks: u64,
    errors: u64,
    dropped: u64,
    capacity: usize,
}

impl TimingCollector {
    /// A collector that can hold `ticks` samples of each quantity without
    /// allocating again.
    #[must_use]
    pub fn with_capacity(ticks: usize) -> Self {
        Self {
            compute: Vec::with_capacity(ticks),
            sensor_age: Vec::with_capacity(ticks),
            decision_age: Vec::with_capacity(ticks),
            worst_margin: None,
            missed_deadlines: 0,
            ticks: 0,
            errors: 0,
            dropped: 0,
            capacity: ticks,
        }
    }

    /// Records one successful tick.
    ///
    /// Past the reserved capacity the sample is dropped and counted: the
    /// alternative is a reallocation inside the loop being measured.
    pub fn record(&mut self, timing: &TickTiming) {
        self.ticks += 1;
        if !timing.deadline_margin.is_positive() {
            self.missed_deadlines += 1;
        }
        self.worst_margin = Some(match self.worst_margin {
            Some(m) if m.nanos() <= timing.deadline_margin.nanos() => m,
            _ => timing.deadline_margin,
        });
        if self.compute.len() == self.capacity {
            self.dropped += 1;
            return;
        }
        self.compute.push(timing.compute_duration);
        if let Some(age) = timing.sensor_to_command_age {
            self.sensor_age.push(age);
        }
        if let Some(age) = timing.decision_age {
            self.decision_age.push(age);
        }
    }

    /// Records a tick that returned an error.
    ///
    /// Counted separately and never silently: a run whose ticks failed has
    /// not demonstrated a timing profile, whatever the surviving ticks say.
    pub fn record_error(&mut self) {
        self.ticks += 1;
        self.errors += 1;
    }

    /// Builds the report.
    #[must_use]
    pub fn report(
        mut self,
        budget: Duration,
        clock: ClockId,
        host: impl Into<String>,
    ) -> TimingReport {
        TimingReport {
            schema: TIMING_REPORT_SCHEMA,
            host: host.into(),
            clock,
            budget,
            ticks: self.ticks,
            errors: self.errors,
            dropped_samples: self.dropped,
            missed_deadlines: self.missed_deadlines,
            worst_deadline_margin: self.worst_margin,
            compute_duration: Distribution::of(&mut self.compute),
            sensor_to_command_age: Distribution::of(&mut self.sensor_age),
            decision_age: Distribution::of(&mut self.decision_age),
        }
    }
}

/// One qualification run's result.
#[derive(Clone, PartialEq, Debug)]
pub struct TimingReport {
    /// Schema identifier.
    pub schema: &'static str,
    /// The host it ran on. Evidence does not transfer to another machine
    /// (SPECS.md Section 3), so the host is part of the result.
    pub host: String,
    /// The clock the durations were measured with.
    pub clock: ClockId,
    /// The deadline budget each tick was given.
    pub budget: Duration,
    /// Ticks attempted.
    pub ticks: u64,
    /// Ticks that returned an error.
    pub errors: u64,
    /// Samples dropped past the collector's reservation.
    pub dropped_samples: u64,
    /// Ticks whose deadline margin was not positive.
    pub missed_deadlines: u64,
    /// The smallest deadline margin seen, negative if a deadline was
    /// missed.
    pub worst_deadline_margin: Option<Duration>,
    /// Compute duration: the loop's own work.
    pub compute_duration: Option<Distribution>,
    /// Sensor-to-command age, where a tick had one.
    pub sensor_to_command_age: Option<Distribution>,
    /// Decision age of the upper tier, where a tick had one.
    pub decision_age: Option<Distribution>,
}

impl TimingReport {
    /// Whether every tick met its deadline.
    #[must_use]
    pub fn met_every_deadline(&self) -> bool {
        self.missed_deadlines == 0 && self.errors == 0
    }

    /// Whether compute duration's p99.9 is within `objective`, and whether
    /// the sample resolves p99.9 at all.
    ///
    /// Both are returned together on purpose: "p99.9 under 8 ms" over 100
    /// ticks is not a result, and a caller that reads only the first half
    /// of this pair would report it as one.
    #[must_use]
    pub fn meets_objective(&self, objective: Duration) -> (bool, bool) {
        match &self.compute_duration {
            Some(d) => (d.p999.nanos() <= objective.nanos(), d.is_resolved_at(0.999)),
            None => (false, false),
        }
    }

    /// Renders the report as the bounded TOML of
    /// [`robot_artifacts::toml`], for `docs/benchmarks/` or the ledger.
    #[must_use]
    pub fn to_toml(&self) -> String {
        let mut t = Table::new();
        t.insert("schema", Value::String(self.schema.to_owned()));
        t.insert("host", Value::String(self.host.clone()));
        t.insert("clock", Value::String(format!("{:?}", self.clock)));
        t.insert("budget_us", Value::Float(micros(self.budget)));
        t.insert("ticks", Value::Float(self.ticks as f64));
        t.insert("errors", Value::Float(self.errors as f64));
        t.insert("dropped_samples", Value::Float(self.dropped_samples as f64));
        t.insert(
            "missed_deadlines",
            Value::Float(self.missed_deadlines as f64),
        );
        if let Some(m) = self.worst_deadline_margin {
            t.insert("worst_deadline_margin_us", Value::Float(micros(m)));
        }
        for (name, d) in [
            ("compute_duration", &self.compute_duration),
            ("sensor_to_command_age", &self.sensor_to_command_age),
            ("decision_age", &self.decision_age),
        ] {
            if let Some(d) = d {
                let mut inner = Table::new();
                inner.insert("samples", Value::Float(d.samples as f64));
                inner.insert("min_us", Value::Float(micros(d.min)));
                inner.insert("p50_us", Value::Float(micros(d.p50)));
                inner.insert("p99_us", Value::Float(micros(d.p99)));
                inner.insert("p999_us", Value::Float(micros(d.p999)));
                inner.insert("max_us", Value::Float(micros(d.max)));
                inner.insert("p99_resolved", Value::Boolean(d.is_resolved_at(0.99)));
                inner.insert("p999_resolved", Value::Boolean(d.is_resolved_at(0.999)));
                t.insert(name, Value::Table(inner));
            }
        }
        to_string(&t)
    }
}

fn micros(d: Duration) -> f64 {
    d.nanos() as f64 / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn timing(compute_us: i64, margin_us: i64) -> TickTiming {
        TickTiming {
            compute_duration: Duration::from_micros(compute_us),
            sensor_to_command_age: Some(Duration::from_micros(compute_us + 50)),
            decision_age: Some(Duration::from_micros(compute_us * 2)),
            deadline_margin: Duration::from_micros(margin_us),
        }
    }

    #[test]
    fn an_empty_run_has_no_distribution_rather_than_zeros() {
        let report = TimingCollector::with_capacity(4).report(
            Duration::from_millis(8),
            ClockId::HostMonotonic,
            "none",
        );
        assert_eq!(report.compute_duration, None);
        assert_eq!(report.ticks, 0);
        assert_eq!(
            report.meets_objective(Duration::from_millis(8)),
            (false, false)
        );
    }

    #[test]
    fn the_three_quantities_are_reported_separately() {
        let mut c = TimingCollector::with_capacity(16);
        for i in 1..=10 {
            c.record(&timing(i * 100, 1000));
        }
        let report = c.report(Duration::from_millis(8), ClockId::HostMonotonic, "test");
        let compute = report.compute_duration.unwrap();
        let sensor = report.sensor_to_command_age.unwrap();
        let decision = report.decision_age.unwrap();
        assert_eq!(compute.max, Duration::from_micros(1000));
        assert_eq!(sensor.max, Duration::from_micros(1050));
        assert_eq!(decision.max, Duration::from_micros(2000));
        assert_ne!(
            compute.max, decision.max,
            "SPECS.md Section 5 forbids collapsing these into one number"
        );
    }

    #[test]
    fn a_missed_deadline_is_counted_and_the_worst_margin_kept() {
        let mut c = TimingCollector::with_capacity(8);
        c.record(&timing(100, 500));
        c.record(&timing(9000, -1000));
        c.record(&timing(100, 200));
        let report = c.report(Duration::from_millis(8), ClockId::HostMonotonic, "test");
        assert_eq!(report.missed_deadlines, 1);
        assert_eq!(
            report.worst_deadline_margin,
            Some(Duration::from_micros(-1000))
        );
        assert!(!report.met_every_deadline());
    }

    #[test]
    fn a_zero_margin_counts_as_missed() {
        let mut c = TimingCollector::with_capacity(2);
        c.record(&timing(100, 0));
        let report = c.report(Duration::from_millis(8), ClockId::HostMonotonic, "test");
        assert_eq!(
            report.missed_deadlines, 1,
            "a tick that exactly consumed its budget has no margin left"
        );
    }

    #[test]
    fn an_error_tick_is_counted_and_fails_the_run() {
        let mut c = TimingCollector::with_capacity(4);
        c.record(&timing(100, 500));
        c.record_error();
        let report = c.report(Duration::from_millis(8), ClockId::HostMonotonic, "test");
        assert_eq!(report.ticks, 2);
        assert_eq!(report.errors, 1);
        assert!(
            !report.met_every_deadline(),
            "a run with a failed tick has demonstrated nothing about timing"
        );
    }

    #[test]
    fn samples_past_the_reservation_are_dropped_and_counted_not_allocated() {
        let mut c = TimingCollector::with_capacity(3);
        for _ in 0..10 {
            c.record(&timing(100, 500));
        }
        let report = c.report(Duration::from_millis(8), ClockId::HostMonotonic, "test");
        assert_eq!(report.ticks, 10);
        assert_eq!(report.dropped_samples, 7);
        assert_eq!(report.compute_duration.unwrap().samples, 3);
        assert_eq!(
            report.missed_deadlines, 0,
            "deadline accounting covers every tick, sampled or not"
        );
    }

    /// The honesty rule: p99.9 over a small sample is the maximum under
    /// another name, and the report says so.
    #[test]
    fn a_small_sample_does_not_resolve_p999() {
        let mut small = vec![Duration::from_micros(1); 200];
        let d = Distribution::of(&mut small).unwrap();
        assert!(d.is_resolved_at(0.99), "200 ticks resolve p99");
        assert!(!d.is_resolved_at(0.999), "200 ticks do not resolve p99.9");

        let mut large = vec![Duration::from_micros(1); 1000];
        assert!(Distribution::of(&mut large).unwrap().is_resolved_at(0.999));
    }

    #[test]
    fn the_objective_check_reports_the_verdict_and_whether_it_is_resolved() {
        let mut c = TimingCollector::with_capacity(2000);
        for _ in 0..1000 {
            c.record(&timing(100, 7000));
        }
        let report = c.report(Duration::from_millis(8), ClockId::HostMonotonic, "test");
        let (within, resolved) = report.meets_objective(Duration::from_millis(8));
        assert!(within);
        assert!(resolved);
    }

    /// The qualification run itself, on the host clock.
    ///
    /// This is what SPECS.md Section 5.13 and acceptance row A-15 ask for
    /// and what did not exist: the loop driven by a real monotonic clock
    /// for enough ticks to resolve p99.9, with the three quantities
    /// measured separately. Every earlier timing number in this workspace
    /// came from a `SteppedClock` the test never advanced, so it was
    /// exactly zero.
    ///
    /// The load here is the loop itself and a loopback device, not a robot
    /// under contention, so the result is a floor: a lower bound on what
    /// the runtime costs with nothing competing for the core. Section 5's
    /// "representative load" is not met by this run and the recorded
    /// report says so. The assertions are therefore about the run being
    /// real and self-consistent, not about the robot being qualified.
    #[test]
    fn a_host_clock_run_measures_the_three_quantities_and_resolves_p999() {
        use crate::control_loop::tests::{attested_supervisor, identity_policy, two_joint_profile};
        use crate::control_loop::{ControlLoop, ControlLoopConfig};
        use robot_hardware::device::HardwareAdapter;
        use robot_hardware::loopback::LoopbackDevice;
        use robot_supervisor::supervisor::FreshnessLimits;
        use robot_types::mode::{Interlock, OperatingMode};
        use robot_types::obs::Normalizer;
        use robot_types::time::HostClock;
        use robot_types::time::MonotonicClock;

        const TICKS: usize = 2_000;
        let budget = Duration::from_millis(8);
        let profile = two_joint_profile();
        let mode = OperatingMode::HwSupported;
        let mut loop_ = ControlLoop::new(ControlLoopConfig {
            policy: identity_policy(),
            normalizer: Normalizer::new(2, 5.0),
            supervisor: attested_supervisor(&profile, mode),
            adapter: LoopbackDevice::new(2, 0),
            clock: HostClock::new(),
            mode,
            budget,
            freshness: FreshnessLimits {
                observation: Duration::from_millis(50),
                comms: Duration::from_millis(100),
            },
        });

        let closed: Vec<Interlock> = mode.required_interlocks().to_vec();
        let mut collector = TimingCollector::with_capacity(TICKS);
        for _ in 0..TICKS {
            // Renew the interlock report and give the loop fresh feedback,
            // so the ticks measured are nominal ticks rather than
            // escalations.
            loop_.set_closed_interlocks(&closed);
            let now = loop_.clock.now();
            loop_.adapter.send_command(&[0.1, -0.1], now).unwrap();
            match loop_.tick() {
                Ok(timing) => collector.record(&timing),
                Err(_) => collector.record_error(),
            }
        }

        let report = collector.report(budget, ClockId::HostMonotonic, host_name());
        assert_eq!(report.ticks, TICKS as u64);
        assert_eq!(report.errors, 0, "every tick ran to completion");
        assert_eq!(report.dropped_samples, 0);

        let compute = report.compute_duration.expect("samples were collected");
        assert!(
            compute.max.nanos() > 0,
            "a real clock must produce a non-zero duration; this is the \
             assertion that would have failed for every timing number in \
             this workspace before the host-clock run existed"
        );
        assert!(compute.min.nanos() <= compute.p50.nanos());
        assert!(compute.p50.nanos() <= compute.p99.nanos());
        assert!(compute.p99.nanos() <= compute.p999.nanos());
        assert!(compute.p999.nanos() <= compute.max.nanos());

        assert!(
            report.sensor_to_command_age.is_some(),
            "a tick that polled feedback has a sensor-to-command age"
        );
        assert!(
            report.decision_age.is_none(),
            "no upper tier ran, so there is no decision age to report, and \
             reporting zero for it would be a claim about a tier that did \
             not exist"
        );

        // The objective's verdict and whether the sample resolves it.
        let (within, resolved) = report.meets_objective(Duration::from_millis(8));
        assert!(resolved, "{TICKS} ticks resolve p99.9");
        assert!(
            within,
            "p99.9 compute duration {} us exceeds the 8 ms objective",
            micros(compute.p999)
        );
        assert!(report.met_every_deadline());

        // Printed so a recorded report can be copied into
        // docs/benchmarks/ verbatim rather than retyped.
        println!("{}", report.to_toml());
    }

    /// The host this ran on, as far as the environment can say. Part of the
    /// result: SPECS.md Section 3 does not let a measurement transfer to
    /// another machine.
    fn host_name() -> String {
        std::env::var("HOSTNAME")
            .or_else(|_| std::env::var("HOST"))
            .unwrap_or_else(|_| "unnamed-host".to_owned())
    }

    #[test]
    fn the_rendered_report_round_trips_and_names_its_schema() {
        let mut c = TimingCollector::with_capacity(8);
        c.record(&timing(250, 7750));
        let report = c.report(Duration::from_millis(8), ClockId::HostMonotonic, "dev-host");
        let text = report.to_toml();
        let parsed = robot_artifacts::toml::parse(&text).unwrap();
        assert_eq!(parsed.require_str("schema").unwrap(), TIMING_REPORT_SCHEMA);
        assert_eq!(parsed.require_str("host").unwrap(), "dev-host");
        let compute = parsed.require_table("compute_duration").unwrap();
        assert!((compute.require_float("p50_us").unwrap() - 250.0).abs() < 1e-9);
        assert!(!compute.require_bool("p999_resolved").unwrap());
    }
}
