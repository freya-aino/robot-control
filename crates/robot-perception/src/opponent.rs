//! Opponent tracking, per SPECS.md Section 11.2: "Opponent perception
//! supplies tracked pose/range/velocity with uncertainty and age; a
//! tactical policy must handle occlusion and missing detections."
//!
//! [`OpponentTracker`] is a constant-velocity Kalman filter over the
//! opponent's position and velocity. A detection is a position with its
//! own covariance from whatever detector produced it; it is gated, so a
//! false detection far from the track is rejected and counted rather than
//! dragging the estimate. Between detections the track coasts: its mean
//! moves at the estimated velocity and its covariance grows, so an
//! occluded opponent is reported as *less certain*, not as frozen. Every
//! estimate carries its age (time since the last admitted detection), and
//! past `max_age` the tracker reports nothing: a tactical policy reading it
//! must then use its opponent-agnostic behavior, as Section 12.5 requires
//! of any opponent input.

use robot_types::frames::Vec3;
use robot_types::math::Matrix;

use crate::linear_kf::{FilterError, KalmanFilter};

/// The current estimate, with its uncertainty and age.
#[derive(Clone, PartialEq, Debug)]
pub struct TrackEstimate {
    /// Position.
    pub position: Vec3,
    /// Velocity.
    pub velocity: Vec3,
    /// Position standard deviation (largest axis), metres.
    pub position_sigma: f64,
    /// Seconds since the last admitted detection.
    pub age: f64,
}

/// Counters.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct TrackerStats {
    /// Detections admitted.
    pub admitted: u64,
    /// Detections rejected by the gate.
    pub rejected: u64,
    /// Tracks started.
    pub started: u64,
}

/// A single-opponent tracker.
pub struct OpponentTracker {
    kf: Option<KalmanFilter>,
    time: f64,
    last_detection: f64,
    q_acc: f64,
    max_age: f64,
    gate: f64,
    /// Counters.
    pub stats: TrackerStats,
}

impl OpponentTracker {
    /// A tracker with acceleration noise `q_acc` (m/s²) that drops its
    /// track after `max_age` seconds without a detection.
    #[must_use]
    pub fn new(q_acc: f64, max_age: f64) -> Self {
        Self {
            kf: None,
            time: 0.0,
            last_detection: 0.0,
            q_acc,
            max_age,
            gate: crate::base::CHI2_3_999,
            stats: TrackerStats::default(),
        }
    }

    /// Coasts the track to time `t` (seconds).
    pub fn predict_to(&mut self, t: f64) -> Result<(), FilterError> {
        let dt = t - self.time;
        self.time = t;
        let Some(kf) = &mut self.kf else {
            return Ok(());
        };
        if dt <= 0.0 {
            return Ok(());
        }
        let mut f = Matrix::identity(6);
        for i in 0..3 {
            f[(i, i + 3)] = dt;
        }
        // The same discrete white-noise-acceleration matrix `base` propagates
        // with, over the same `[p; v]` state and the same per-axis layout, so
        // it is the same function rather than a second copy of the six lines
        // — see [`crate::base::process_noise`] for the derivation and the two
        // analytic tests that guard it.
        let q = crate::base::process_noise(self.q_acc, dt);
        kf.predict(&f, &q)
    }

    /// Feeds a detection at time `t` with position standard deviation
    /// `sigma`. Starts a track if none exists (or the old one aged out);
    /// returns whether the detection was admitted.
    pub fn detect(&mut self, t: f64, position: Vec3, sigma: f64) -> Result<bool, FilterError> {
        self.predict_to(t)?;
        let aged_out = t - self.last_detection > self.max_age;
        if self.kf.is_none() || aged_out {
            let x0 = Matrix::column(&[position.x, position.y, position.z, 0.0, 0.0, 0.0]);
            let mut p0 = Matrix::zeros(6, 6);
            for i in 0..3 {
                p0[(i, i)] = sigma * sigma;
                p0[(i + 3, i + 3)] = 4.0; // up to ~2 m/s unknown
            }
            self.kf = Some(KalmanFilter::new(x0, p0)?);
            self.last_detection = t;
            self.stats.started += 1;
            self.stats.admitted += 1;
            return Ok(true);
        }
        let kf = self.kf.as_mut().expect("present");
        let mut h = Matrix::zeros(3, 6);
        for i in 0..3 {
            h[(i, i)] = 1.0;
        }
        let r = Matrix::diagonal(&[sigma * sigma; 3]);
        let ok = kf.gated_update(&h, &r, &Matrix::column(&position.to_xyz()), self.gate)?;
        if ok {
            self.last_detection = t;
            self.stats.admitted += 1;
        } else {
            self.stats.rejected += 1;
        }
        Ok(ok)
    }

    /// The estimate at the current time, or `None` when there is no live
    /// track.
    #[must_use]
    pub fn estimate(&self) -> Option<TrackEstimate> {
        let kf = self.kf.as_ref()?;
        let age = self.time - self.last_detection;
        if age > self.max_age {
            return None;
        }
        let m = kf.mean();
        let p = kf.covariance();
        let sigma = (0..3).map(|i| p[(i, i)]).fold(0.0, f64::max).sqrt();
        Some(TrackEstimate {
            position: Vec3::new(m[(0, 0)], m[(1, 0)], m[(2, 0)]),
            velocity: Vec3::new(m[(3, 0)], m[(4, 0)], m[(5, 0)]),
            position_sigma: sigma,
            age,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_moving_opponent_is_tracked_and_coasts_through_occlusion() {
        let mut t = OpponentTracker::new(1.0, 0.5);
        let truth = |s: f64| Vec3::new(1.5 - 0.5 * s, 0.2 * s, 1.2);
        for k in 0..40 {
            let s = k as f64 * 0.02;
            t.detect(s, truth(s), 0.02).unwrap();
        }
        let e = t.estimate().unwrap();
        assert!(
            (e.velocity - Vec3::new(-0.5, 0.2, 0.0)).norm() < 0.1,
            "{e:?}"
        );
        let sigma_seen = e.position_sigma;
        // Occluded for 0.3 s: the track coasts forward and grows uncertain.
        t.predict_to(0.78 + 0.3).unwrap();
        let e = t.estimate().unwrap();
        assert!((e.position - truth(1.08)).norm() < 0.05, "{e:?}");
        assert!(e.position_sigma > sigma_seen);
        assert!((e.age - 0.3).abs() < 1e-9);
        // Past the maximum age: no estimate.
        t.predict_to(1.5).unwrap();
        assert!(t.estimate().is_none());
    }

    #[test]
    fn coasting_grows_the_covariance_by_exactly_the_guarded_process_noise_matrix() {
        // SPECS.md Section 11.2 requires this crate to specify its covariance
        // propagation; `predict_to`'s share of that is `P' = F P Fᵀ + Q`, with
        // `Q` the discrete white-noise-acceleration matrix derived and checked
        // analytically in [`crate::base`]. This tracker used to build that
        // matrix from its own copy of the six lines, so the analytic guard
        // covered one copy and not the other. It now calls the same function,
        // and this test is what keeps the call site from drifting back: the
        // covariance after one coast must equal `F P Fᵀ + base::process_noise`
        // *exactly*, recomputed here from the pre-coast covariance.
        //
        // Exact, not approximate, on purpose. `KalmanFilter::predict` performs
        // `f.mul(&p).mul(&fᵀ).add(q)` and this test performs the identical
        // sequence on the identical inputs, so every bit must agree; any
        // inequality means `predict_to` fed `predict` a different `Q` (or a
        // different `F`) than the guarded derivation produces.
        let q_acc = 1.3;
        let mut t = OpponentTracker::new(q_acc, 0.5);
        for k in 0..10 {
            let s = k as f64 * 0.02;
            t.detect(s, Vec3::new(1.5 - 0.5 * s, 0.2 * s, 1.2), 0.02)
                .unwrap();
        }
        let before = t.kf.as_ref().expect("track started").covariance().clone();
        // `predict_to` coasts over `target - self.time`, so the interval is
        // read off the tracker's own clock rather than retyped as a literal:
        // the difference of two f64 times is not bit-identical to the nominal
        // step, and this test compares bits.
        let target = 0.18 + 0.037;
        let dt = target - t.time;

        let mut f = Matrix::identity(6);
        for i in 0..3 {
            f[(i, i + 3)] = dt;
        }
        let expected = f
            .mul(&before)
            .unwrap()
            .mul(&f.transposed())
            .unwrap()
            .add(&crate::base::process_noise(q_acc, dt))
            .unwrap();

        t.predict_to(target).unwrap();
        let after = t.kf.as_ref().expect("track still live").covariance();
        for row in 0..6 {
            for col in 0..6 {
                assert_eq!(
                    after[(row, col)],
                    expected[(row, col)],
                    "coasted covariance at ({row}, {col}) is not F P Fᵀ + base::process_noise; \
                     the call site no longer uses the guarded derivation"
                );
            }
        }
        // Guard the guard: the process noise must actually have moved
        // something, or the comparison above would hold for a zero `Q` too.
        assert!(
            after[(3, 3)] > before[(3, 3)],
            "coasting did not grow the velocity variance, so this test would \
             pass against a zero process noise"
        );
    }

    #[test]
    fn a_false_detection_is_rejected_and_a_lost_track_restarts() {
        let mut t = OpponentTracker::new(1.0, 0.5);
        for k in 0..20 {
            t.detect(k as f64 * 0.02, Vec3::new(1.0, 0.0, 1.2), 0.02)
                .unwrap();
        }
        assert!(!t.detect(0.4, Vec3::new(3.0, 2.0, 1.2), 0.02).unwrap());
        assert_eq!(t.stats.rejected, 1);
        assert!(t.detect(2.0, Vec3::new(3.0, 2.0, 1.2), 0.02).unwrap());
        assert_eq!(t.stats.started, 2);
    }
}
