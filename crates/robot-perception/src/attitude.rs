//! A multiplicative error-state attitude filter with gyro bias estimation.
//!
//! SPECS.md Section 11.2: "The estimation module in `robot-perception` must
//! specify orientation/error-state conventions, IMU bias dynamics, contact
//! assumptions, covariance propagation and measurement gating." Every one of
//! those is named explicitly below rather than left implicit:
//!
//! * **Orientation convention:** the nominal attitude is a unit quaternion
//!   `q` (world-from-body, i.e. `q.rotate(v)` maps a body-frame vector into
//!   world); the error state is a small rotation vector `δθ` such that the
//!   true attitude is `q_true = q ⊗ exp(δθ/2)` (multiplicative, body-frame
//!   error — the standard MEKF convention).
//! * **IMU bias dynamics:** the gyro bias `b` is a separate nominal state,
//!   modeled as a random walk; its error `δb` is the error state's other
//!   three components.
//! * **Contact/motion assumption:** the accelerometer correction assumes the
//!   body is not undergoing large linear acceleration. Two conditions
//!   enforce that. The specific-force magnitude gate is a proxy for
//!   "approximately static" and is always applied; it is dependency-free
//!   but weak, and it wrongly admits a swing-phase or jumping sample whose
//!   magnitude happens to sit in the band while the body genuinely
//!   accelerates. The explicit [`ContactSupport`] condition exists because
//!   of that:
//!   [`AttitudeFilter::correct_with_accelerometer_in_contact`] refuses the
//!   update outright for [`ContactSupport::Airborne`] and passes `Supported`
//!   and `Unknown` through to the magnitude and Mahalanobis gates.
//!   [`ContactSupport::from_confidences`] derives the condition from
//!   `contact::ContactClassifier` outputs. With no contact information
//!   (`Unknown`, which [`AttitudeFilter::correct_with_accelerometer`] uses)
//!   only the magnitude proxy decides, so that limit remains. Which
//!   contact sites count as support on a given robot stays with the
//!   integrating crate.
//! * **Covariance propagation and gating:** both delegate to
//!   [`crate::linear_kf::KalmanFilter`], so the numerical machinery is the
//!   one already validated against analytic cases in that module.
//!
//! This is an authored baseline, per
//! `docs/decisions/0003-std-only-default-closure.md`, standing in for the
//! Appendix B.2.9 candidates until one is qualified.

use crate::linear_kf::{FilterError, KalmanFilter};
use core::ops::Mul;
use robot_types::frames::{GravityConvention, Quat, Vec3};
use robot_types::math::Matrix;
use robot_types::time::Duration;

/// Tuning and noise parameters for the attitude filter.
#[derive(Clone, Copy, Debug)]
pub struct AttitudeFilterConfig {
    /// Gyro measurement noise spectral density (rad/s per sqrt(Hz)), applied
    /// as a simple white-noise variance scaled by `dt` for discretization.
    pub gyro_noise_variance: f64,
    /// Gyro bias random-walk variance per second.
    pub bias_random_walk_variance: f64,
    /// Accelerometer measurement noise variance on the normalized
    /// specific-force direction.
    pub accel_noise_variance: f64,
    /// Fractional tolerance on specific-force magnitude (relative to
    /// standard gravity) outside which the accelerometer update is skipped
    /// entirely, before even reaching the Mahalanobis gate — this is the
    /// "body is not undergoing large linear acceleration" assumption, made
    /// explicit and checked rather than silently relied upon.
    pub max_specific_force_deviation: f64,
    /// Mahalanobis-squared gate applied to the accelerometer innovation
    /// after the magnitude check passes.
    pub mahalanobis_gate: f64,
}

impl Default for AttitudeFilterConfig {
    /// Defaults are starting points for qualification, not a validated
    /// tuning for any specific IMU; SPECS.md Section 11.2 requires comparing
    /// against analytic or synthetic truth before trusting any tuning.
    fn default() -> Self {
        Self {
            gyro_noise_variance: 1e-4,
            bias_random_walk_variance: 1e-7,
            accel_noise_variance: 1e-2,
            max_specific_force_deviation: 0.2,
            mahalanobis_gate: 16.0, // ~chi2 99.9th percentile at 3 DOF is ~16.3
        }
    }
}

/// The attitude filter.
pub struct AttitudeFilter {
    /// Nominal attitude: world-from-body.
    q: Quat,
    /// Nominal gyro bias.
    bias: Vec3,
    /// Error-state covariance filter, over `[δθ (3), δb (3)]`.
    kf: KalmanFilter,
    config: AttitudeFilterConfig,
    gravity: GravityConvention,
}

/// The contact condition a caller supplies to the accelerometer gate —
/// SPECS.md Section 11.2's "contact assumptions", as an explicit input
/// rather than an assumption this filter makes on its own.
///
/// Robot-independent by construction: it says what the caller knows about
/// support, not which feet a particular robot has.
/// [`ContactSupport::from_confidences`] derives it from
/// [`crate::contact::ContactClassifier`] outputs.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ContactSupport {
    /// At least one contact is confidently load-bearing: the
    /// quasi-static assumption behind an accelerometer attitude update is
    /// as good as it gets, and the magnitude and Mahalanobis gates decide.
    Supported,
    /// Every contact is confidently off: the body is ballistic. In free
    /// fall the specific force carries **no attitude information at all**
    /// (it reads near zero), and during a swing or jump a reading can pass
    /// the magnitude band while the body genuinely accelerates — exactly
    /// the sample the magnitude proxy wrongly admits. The accelerometer
    /// update is refused outright.
    Airborne,
    /// No contact information. The magnitude proxy alone decides, which is
    /// the filter's original dependency-free behaviour and the default.
    #[default]
    Unknown,
}

impl ContactSupport {
    /// Derives the support state from per-site contact confidences
    /// (`ContactClassifier::update`'s `(in_contact, confidence)` pairs).
    ///
    /// Any site confidently in contact (`in_contact` with confidence at
    /// least `threshold`) is support. Airborne needs *every* site
    /// confidently out of contact — an uncertain sensor must degrade to
    /// [`Self::Unknown`], never assert flight. No sites at all is
    /// `Unknown`, because "no sensors" is not "no contact".
    #[must_use]
    pub fn from_confidences<I>(sites: I, threshold: f64) -> Self
    where
        I: IntoIterator<Item = (bool, f64)>,
    {
        let mut saw_any = false;
        let mut all_confidently_off = true;
        for (in_contact, confidence) in sites {
            saw_any = true;
            if in_contact {
                if confidence >= threshold {
                    return Self::Supported;
                }
                all_confidently_off = false;
            } else if confidence < threshold {
                all_confidently_off = false;
            }
        }
        if saw_any && all_confidently_off {
            Self::Airborne
        } else {
            Self::Unknown
        }
    }
}

/// A consistency report over one correction, for the qualification suite
/// SPECS.md Section 11.2 asks for ("Compare observable-state error and
/// covariance consistency against analytic or synthetic truth").
#[derive(Clone, Copy, Debug)]
pub struct CorrectionReport {
    /// Whether the contact condition admitted the sample ([`ContactSupport::Airborne`]
    /// refuses it before anything else runs; `Supported` and `Unknown` admit).
    pub contact_admitted: bool,
    /// Whether the magnitude check admitted the sample at all.
    pub magnitude_admitted: bool,
    /// Whether the Mahalanobis gate admitted it (only meaningful if
    /// `magnitude_admitted`).
    pub gate_admitted: bool,
    /// Squared Mahalanobis distance of the innovation, if computed.
    pub mahalanobis_squared: Option<f64>,
}

impl AttitudeFilter {
    /// Builds a filter from an initial attitude, zero bias, and the given
    /// initial uncertainty (radians for attitude, rad/s for bias, both as
    /// standard deviations).
    pub fn new(
        initial_attitude: Quat,
        gravity: GravityConvention,
        config: AttitudeFilterConfig,
        initial_attitude_std: f64,
        initial_bias_std: f64,
    ) -> Result<Self, FilterError> {
        let p0 = Matrix::diagonal(&[
            initial_attitude_std.powi(2),
            initial_attitude_std.powi(2),
            initial_attitude_std.powi(2),
            initial_bias_std.powi(2),
            initial_bias_std.powi(2),
            initial_bias_std.powi(2),
        ]);
        let kf = KalmanFilter::new(Matrix::zeros(6, 1), p0)?;
        Ok(Self {
            q: initial_attitude.normalized(),
            bias: Vec3::ZERO,
            kf,
            config,
            gravity,
        })
    }

    /// Current best attitude estimate.
    #[must_use]
    pub const fn attitude(&self) -> Quat {
        self.q
    }

    /// Current best gyro bias estimate.
    #[must_use]
    pub const fn bias(&self) -> Vec3 {
        self.bias
    }

    /// Current error-state covariance (6x6, `[δθ, δb]`).
    #[must_use]
    pub fn covariance(&self) -> &Matrix {
        self.kf.covariance()
    }

    /// Propagates the filter forward using a gyro measurement.
    ///
    /// `dt` must be positive; a non-positive or non-finite step is rejected
    /// rather than silently skipped, since it would otherwise corrupt the
    /// discretized process-noise scaling.
    pub fn propagate(&mut self, gyro_measurement: Vec3, dt: Duration) -> Result<(), FilterError> {
        let dt_s = dt.as_secs_f64();
        if !(dt_s > 0.0 && dt_s.is_finite()) {
            return Err(FilterError::InvalidStep);
        }

        let omega_hat = gyro_measurement - self.bias;
        // Nominal propagation: integrate the quaternion by the bias-corrected
        // angular rate over this step.
        let delta = Quat::from_rotation_vector(omega_hat * dt_s);
        self.q = self.q.mul(delta).normalized();

        let f = error_state_transition(omega_hat, dt_s);
        let q_proc = process_noise(
            self.config.gyro_noise_variance,
            self.config.bias_random_walk_variance,
            dt_s,
        );
        self.kf.predict(&f, &q_proc)?;
        Ok(())
    }

    /// The predicted body-frame "up" direction (opposite gravity) at the
    /// current attitude estimate.
    fn predicted_up_body(&self) -> Vec3 {
        self.q.conjugate().rotate(-self.gravity.down)
    }

    /// Corrects the filter using a raw (non-unit) accelerometer reading,
    /// interpreted as specific force in the body frame, with no contact
    /// information ([`ContactSupport::Unknown`]).
    ///
    /// Returns a report describing whether, and why, the correction was or
    /// was not applied.
    pub fn correct_with_accelerometer(
        &mut self,
        specific_force: Vec3,
    ) -> Result<CorrectionReport, FilterError> {
        self.correct_with_accelerometer_in_contact(specific_force, ContactSupport::Unknown)
    }

    /// [`Self::correct_with_accelerometer`] conditioned on the caller's
    /// contact knowledge: [`ContactSupport::Airborne`] refuses the update
    /// outright (a ballistic body's specific force says nothing about its
    /// attitude), the other states fall through to the magnitude and
    /// Mahalanobis gates unchanged.
    ///
    /// This is the contact-conditioned gating the README previously named
    /// as future work, as a robot-independent hook: which sites make up
    /// "support" stays the caller's knowledge, this filter only consumes
    /// the resulting [`ContactSupport`].
    pub fn correct_with_accelerometer_in_contact(
        &mut self,
        specific_force: Vec3,
        support: ContactSupport,
    ) -> Result<CorrectionReport, FilterError> {
        if support == ContactSupport::Airborne {
            return Ok(CorrectionReport {
                contact_admitted: false,
                magnitude_admitted: false,
                gate_admitted: false,
                mahalanobis_squared: None,
            });
        }
        let magnitude = specific_force.norm();
        let g = self.gravity.magnitude;
        if !magnitude.is_finite()
            || (magnitude - g).abs() > self.config.max_specific_force_deviation * g
        {
            return Ok(CorrectionReport {
                contact_admitted: true,
                magnitude_admitted: false,
                gate_admitted: false,
                mahalanobis_squared: None,
            });
        }
        let Some(measured_up) = specific_force.normalized(1e-9) else {
            return Ok(CorrectionReport {
                contact_admitted: true,
                magnitude_admitted: false,
                gate_admitted: false,
                mahalanobis_squared: None,
            });
        };

        let predicted_up = self.predicted_up_body();
        let h = measurement_jacobian(predicted_up);
        let r = Matrix::diagonal(&[
            self.config.accel_noise_variance,
            self.config.accel_noise_variance,
            self.config.accel_noise_variance,
        ]);
        let z = Matrix::column(&measured_up.to_xyz());
        let predicted_z = Matrix::column(&predicted_up.to_xyz());
        let y = z.sub(&predicted_z)?;
        let s = h.mul(self.kf.covariance())?.mul(&h.transposed())?.add(&r)?;
        let d2 = self.kf.mahalanobis_squared(&y, &s)?;

        if d2 > self.config.mahalanobis_gate {
            return Ok(CorrectionReport {
                contact_admitted: true,
                magnitude_admitted: true,
                gate_admitted: false,
                mahalanobis_squared: Some(d2),
            });
        }

        self.kf.apply_update(&h, &r, &y, &s)?;
        self.inject_and_reset()?;
        Ok(CorrectionReport {
            contact_admitted: true,
            magnitude_admitted: true,
            gate_admitted: true,
            mahalanobis_squared: Some(d2),
        })
    }

    /// Injects the error-state correction into the nominal state and resets
    /// the error state to zero — the standard ESKF "injection and reset"
    /// step, required because the filter's linear algebra operates on the
    /// small error while the true attitude lives on a manifold the linear
    /// state cannot represent directly.
    fn inject_and_reset(&mut self) -> Result<(), FilterError> {
        let mean = self.kf.mean();
        let delta_theta = Vec3::new(mean[(0, 0)], mean[(1, 0)], mean[(2, 0)]);
        let delta_bias = Vec3::new(mean[(3, 0)], mean[(4, 0)], mean[(5, 0)]);
        self.q = self
            .q
            .mul(Quat::from_rotation_vector(delta_theta))
            .normalized();
        self.bias = self.bias + delta_bias;
        self.kf.reset_mean(Matrix::zeros(6, 1))
    }
}

/// The skew-symmetric cross-product matrix of `v`, such that
/// `skew(v) * w == v.cross(w)`.
fn skew(v: Vec3) -> Matrix {
    Matrix::from_row_major(3, 3, &[0.0, -v.z, v.y, v.z, 0.0, -v.x, -v.y, v.x, 0.0])
        .expect("3x3 skew matrix has nine entries")
}

/// The hand-derived error-state transition matrix `F` over `[δθ, δb]` for a
/// step of `dt_s` seconds at the bias-corrected rate `omega_hat`.
///
/// Derivation, in this module's conventions (`q_true = q ⊗ exp(δθ/2)` as a
/// quaternion, i.e. `δθ` is a body-frame rotation vector, and
/// `b_true = b + δb`, so the true rate is `omega_hat - δb`). Writing the
/// nominal step as `exp(ω̂ dt)` and the true step as `exp((ω̂ - δb) dt)`,
///
/// ```text
/// exp(δθ⁺) = exp(-ω̂ dt) exp(δθ) exp((ω̂ - δb) dt)
///          ≈ exp(exp(-[ω̂]ₓ dt) δθ) exp(-δb dt)
/// ```
///
/// to first order in the error, so `δθ⁺ ≈ exp(-[ω̂]ₓ dt) δθ - δb dt` and
/// `δb⁺ = δb` (the bias is a random walk, whose error is driven only by
/// process noise). `F` uses the small-angle truncations
/// `exp(-[ω̂]ₓ dt) ≈ I - [ω̂]ₓ dt` and `J_r(ω̂ dt) dt ≈ I dt`, both of which
/// drop terms of order `(|ω̂| dt)²`; `error_state_transition_matches_central_
/// finite_differences_of_the_exact_propagation` measures that residual, and
/// a companion test confirms it shrinks quadratically with `dt` rather than
/// linearly, which is what a sign or transpose slip would do.
///
/// Validated against central finite differences of the exact nonlinear error
/// propagation in this module's tests, per SPECS.md Section 11.2: "Autodiff
/// Jacobians are optional and require validation, as do hand-derived
/// Jacobians."
fn error_state_transition(omega_hat: Vec3, dt_s: f64) -> Matrix {
    let wx = skew(omega_hat);
    let mut f = Matrix::identity(6);
    for r in 0..3 {
        for c in 0..3 {
            f[(r, c)] -= wx[(r, c)] * dt_s;
            f[(r, c + 3)] = if r == c { -dt_s } else { 0.0 };
        }
    }
    f
}

/// The discrete process-noise covariance of the error state `[δθ, δb]` over
/// `dt_s` seconds, for a gyro white-noise variance of
/// `gyro_noise_variance` (rad²/s² per second of integration) and a bias
/// random-walk variance of `bias_random_walk_variance` (rad²/s² per second).
///
/// Derivation, stated because SPECS.md Section 11.2 requires this module to
/// specify its covariance propagation. The continuous error dynamics of this
/// module's model are
///
/// ```text
/// δθ' = -[ω̂]ₓ δθ - δb - n_g,    δb' = n_b
/// ```
///
/// with `n_g` the gyro's white noise (variance `σ_g²` per second) and `n_b`
/// the bias random walk's (variance `σ_b²` per second). Over one step the
/// two drivers enter different halves of the state and nothing couples them,
/// so to first order in `dt` the discretization is the block diagonal
///
/// ```text
/// Q = [[σ_g² dt · I₃,        0      ],
///      [     0,       σ_b² dt · I₃ ]]
/// ```
///
/// Both blocks carry `dt` to the **first** power, and each block sees only
/// its own variance: the gyro noise drives the attitude error and nothing
/// else over the step, the bias walk drives the bias error and nothing else.
/// This is the "simple white-noise variance scaled by `dt`" that
/// [`AttitudeFilterConfig::gyro_noise_variance`]'s units describe.
///
/// What this first-order form drops, named rather than hidden: the exact
/// (Van Loan) discretization of the same model also carries the bias walk
/// into the attitude block as `σ_b² dt³/3` and couples the two blocks by
/// `-σ_b² dt²/2`, plus the `O((|ω̂| dt)²)` effect of `-[ω̂]ₓ` on the gyro
/// block. At the rates and steps this filter runs (`dt` of order 1 ms,
/// `σ_b²` of order 1e-7) those terms are below `σ_g² dt` by nine orders of
/// magnitude or more, which is why the first-order form is the one built.
///
/// Checked element-wise against that closed form in this module's tests,
/// together with the two structural properties a tolerance cannot express —
/// linearity in `dt`, and that each block responds to its own variance
/// alone. The attitude consistency tests cannot supply that guard: they
/// compare the reported covariance against the error spread, and a `Q` wrong
/// by a constant factor scales both.
fn process_noise(gyro_noise_variance: f64, bias_random_walk_variance: f64, dt_s: f64) -> Matrix {
    let mut q = Matrix::zeros(6, 6);
    for i in 0..3 {
        q[(i, i)] = gyro_noise_variance * dt_s;
        q[(i + 3, i + 3)] = bias_random_walk_variance * dt_s;
    }
    q
}

/// The measurement Jacobian `d(predicted_up)/d(δθ)` at `predicted_up`,
/// returned as a 3x6 matrix (the trailing three columns, with respect to
/// bias, are zero: the bias does not directly affect the predicted
/// accelerometer direction).
///
/// For a small rotation error `δθ` applied as `q ⊗ exp(δθ/2)`, the rotated
/// vector `R(q)^T v` changes to first order by `-[R(q)^T v]_x δθ`, i.e. the
/// Jacobian is the negative skew matrix of the predicted vector itself. This
/// is validated against central finite differences in this module's tests,
/// per SPECS.md Section 11.2's requirement that hand-derived Jacobians be
/// validated.
fn measurement_jacobian(predicted_up: Vec3) -> Matrix {
    // Derivation: with q_true = q ⊗ exp(δ/2) (body-frame error) and
    // predicted = q.conjugate().rotate(v), expanding to first order in δ
    // gives measurement(q_true) ≈ predicted + predicted × δ, so the
    // Jacobian is the linear operator `predicted ×`, i.e. skew(predicted).
    let skew_predicted = skew(predicted_up);
    let mut h = Matrix::zeros(3, 6);
    for r in 0..3 {
        for c in 0..3 {
            h[(r, c)] = skew_predicted[(r, c)];
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use robot_types::frames::FrameId;
    use robot_types::units::Radians;

    fn config() -> AttitudeFilterConfig {
        AttitudeFilterConfig::default()
    }

    fn gravity() -> GravityConvention {
        GravityConvention::minus_z_standard(FrameId::WORLD)
    }

    #[test]
    fn pure_gyro_propagation_matches_exact_integration_for_constant_rate() {
        let mut filter =
            AttitudeFilter::new(Quat::IDENTITY, gravity(), config(), 1e-3, 1e-4).unwrap();
        let omega = Vec3::new(0.0, 0.0, 1.0); // 1 rad/s about Z
        let dt = Duration::from_millis(10);
        for _ in 0..100 {
            filter.propagate(omega, dt).unwrap();
        }
        // 100 steps of 10ms at 1 rad/s = 1 radian total rotation about Z.
        let expected = Quat::from_rz(Radians(1.0)).unwrap();
        assert!(filter.attitude().angle_to(expected).value() < 1e-6);
    }

    #[test]
    fn measurement_jacobian_matches_central_finite_differences() {
        // Validate the hand-derived Jacobian the way SPECS.md Section 11.2
        // requires: against finite differences of the actual nonlinear
        // measurement function.
        let q = Quat::from_axis_angle(Vec3::new(0.3, -0.5, 0.2), Radians(0.6)).unwrap();
        let down = Vec3::new(0.1, 0.2, -0.97).normalized(1e-9).unwrap();
        let measurement = |q: Quat| -> Vec3 { q.conjugate().rotate(-down) };
        let predicted = measurement(q);
        let analytic = measurement_jacobian(predicted);

        let eps = 1e-6;
        for axis in 0..3 {
            let mut delta = Vec3::ZERO;
            match axis {
                0 => delta.x = eps,
                1 => delta.y = eps,
                _ => delta.z = eps,
            }
            let q_plus = q.mul(Quat::from_rotation_vector(delta));
            let q_minus = q.mul(Quat::from_rotation_vector(-delta));
            let numeric = (measurement(q_plus) - measurement(q_minus)) * (1.0 / (2.0 * eps));
            let analytic_col = Vec3::new(
                analytic[(0, axis)],
                analytic[(1, axis)],
                analytic[(2, axis)],
            );
            assert!(
                (numeric - analytic_col).norm() < 1e-3,
                "axis {axis}: numeric {numeric:?} vs analytic {analytic_col:?}"
            );
        }
    }

    /// The exact nonlinear error-state propagation that `F` linearizes: the
    /// error state `[δθ, δb]` carried one step of `dt_s` at the
    /// bias-corrected rate `omega_hat`, with no approximation beyond
    /// floating point. `δθ` is the body-frame rotation vector of
    /// `q_next⁻¹ ⊗ q_true_next`, and the true rate is `omega_hat - δb`
    /// because the true bias is `b + δb` (the convention
    /// `inject_and_reset` uses).
    fn exact_error_propagation(q: Quat, omega_hat: Vec3, dt_s: f64, error: [f64; 6]) -> [f64; 6] {
        let delta_theta = Vec3::new(error[0], error[1], error[2]);
        let delta_bias = Vec3::new(error[3], error[4], error[5]);
        let q_true = q.mul(Quat::from_rotation_vector(delta_theta)).normalized();
        let q_true_next = q_true
            .mul(Quat::from_rotation_vector((omega_hat - delta_bias) * dt_s))
            .normalized();
        // Exactly the nominal step `propagate` takes.
        let q_next = q
            .mul(Quat::from_rotation_vector(omega_hat * dt_s))
            .normalized();
        let next = q_next
            .conjugate()
            .mul(q_true_next)
            .normalized()
            .to_rotation_vector();
        [
            next.x,
            next.y,
            next.z,
            delta_bias.x,
            delta_bias.y,
            delta_bias.z,
        ]
    }

    /// The worst element-wise gap between the hand-derived `F` and a central
    /// finite difference of [`exact_error_propagation`], at an attitude well
    /// away from identity and a rate with three distinct non-zero
    /// components — a sign slip or a transpose of the antisymmetric
    /// `-[ω̂]ₓ dt` generator is invisible at zero rate, on the diagonal, and
    /// for any rate with repeated or zero components.
    fn worst_transition_discrepancy(dt_s: f64, h: f64) -> f64 {
        let q = Quat::from_axis_angle(Vec3::new(0.3, -0.5, 0.2), Radians(0.6)).unwrap();
        let omega_hat = Vec3::new(0.7, -1.3, 2.1);
        let f = error_state_transition(omega_hat, dt_s);
        let mut worst = 0.0_f64;
        for col in 0..6 {
            let mut plus = [0.0; 6];
            let mut minus = [0.0; 6];
            plus[col] = h;
            minus[col] = -h;
            let g_plus = exact_error_propagation(q, omega_hat, dt_s, plus);
            let g_minus = exact_error_propagation(q, omega_hat, dt_s, minus);
            for row in 0..6 {
                let numeric = (g_plus[row] - g_minus[row]) / (2.0 * h);
                worst = worst.max((numeric - f[(row, col)]).abs());
            }
        }
        worst
    }

    #[test]
    fn error_state_transition_matches_central_finite_differences_of_the_exact_propagation() {
        // `measurement_jacobian` has had this guard since its first (wrong-
        // signed) draft; `propagate`'s hand-built F had none, and SPECS.md
        // Section 11.2 requires hand-derived Jacobians to be validated too.
        //
        // Perturbation: h = 1e-6, the same choice as
        // `measurement_jacobian_matches_central_finite_differences`, and for
        // the same reason — the central difference's truncation is O(h²)
        // ≈ 1e-12 and its round-off is O(eps/h) ≈ 1e-10, so h sits in the
        // flat part of that trade and neither term is visible below.
        //
        // Tolerance: 1e-4, and unlike the measurement check this is not
        // round-off driven but set by F's own documented small-angle
        // truncation. At dt = 1 ms with |ω̂| ≈ 2.6 rad/s the dropped
        // (|ω̂| dt)² terms are at most |ω̂|² dt²/2 ≈ 3.3e-6, while a sign
        // flip or a transpose of the -[ω̂]ₓ dt block moves an off-diagonal
        // element by 2|ω̂_i| dt ≥ 1.4e-3. 1e-4 therefore sits an order of
        // magnitude above the approximation that is meant to be there and
        // an order below the smallest error that must not be.
        let worst = worst_transition_discrepancy(1e-3, 1e-6);
        assert!(
            worst < 1e-4,
            "worst element-wise F discrepancy {worst:e} exceeds the small-angle truncation budget"
        );
        // The residual must also be non-zero: an identically zero gap would
        // mean the finite difference never exercised the nonlinearity, and
        // the test would be asserting nothing.
        assert!(
            worst > 1e-9,
            "the finite difference saw no nonlinearity at all ({worst:e})"
        );
    }

    #[test]
    fn the_error_state_transition_residual_shrinks_quadratically_as_the_step_halves() {
        // F's only error is meant to be the (|ω̂| dt)² truncation of
        // exp(-[ω̂]ₓ dt) and of the bias block's right Jacobian, so halving
        // dt must cut the worst discrepancy by about four. A sign or
        // transpose slip in -[ω̂]ₓ dt is linear in dt and would cut it by
        // about two, so this separates "approximate on purpose" from
        // "wrong" in a way a single tolerance cannot.
        let coarse = worst_transition_discrepancy(2e-3, 1e-6);
        let fine = worst_transition_discrepancy(1e-3, 1e-6);
        let ratio = coarse / fine;
        assert!(
            (3.0..5.0).contains(&ratio),
            "expected ~4x quadratic shrinkage, got {ratio} (coarse {coarse:e}, fine {fine:e})"
        );
    }

    /// The closed-form error-state process noise, built independently of
    /// [`process_noise`]: two scaled 3x3 identity blocks placed on the `δθ`
    /// and `δb` halves of the state with `Matrix` operations, so the check
    /// agrees with the implementation only if the block *placement* and the
    /// power of `dt` match, not because it retypes the same loop.
    fn closed_form_process_noise(
        gyro_noise_variance: f64,
        bias_random_walk_variance: f64,
        dt_s: f64,
    ) -> Matrix {
        let gyro_block = Matrix::identity(3).scaled(gyro_noise_variance * dt_s);
        let bias_block = Matrix::identity(3).scaled(bias_random_walk_variance * dt_s);
        let mut q = Matrix::zeros(6, 6);
        for row in 0..3 {
            for col in 0..3 {
                q[(row, col)] = gyro_block[(row, col)];
                q[(row + 3, col + 3)] = bias_block[(row, col)];
            }
        }
        q
    }

    #[test]
    fn the_process_noise_matrix_matches_the_closed_form_gyro_and_bias_walk_blocks() {
        // SPECS.md Section 11.2: "Compare observable-state error and
        // covariance consistency against analytic or synthetic truth." The
        // attitude consistency tests are the synthetic half and they are the
        // guard least able to catch this matrix: they ask whether the
        // reported covariance matches the error spread, and a `Q` wrong by a
        // factor scales both sides. This is the analytic half, and it is an
        // algebraic identity rather than an approximation.
        //
        // The two variances are deliberately far apart (0.041 against
        // 0.0027, a factor of ~15): with equal variances a swap of the gyro
        // and bias-walk blocks would be undetectable, which is one of the
        // only two ways this diagonal construction can be wrong. The other
        // is the power of `dt`, which the three widely separated steps and
        // the linearity check below pin down.
        //
        // Tolerance: 4 ulps, relative. `process_noise` and
        // `closed_form_process_noise` reach each diagonal entry by different
        // routes (a direct product against a scaled identity), so the only
        // admissible difference is rounding in that one multiplication.
        // Structural zeros are held to exact zero: no rounding can turn a
        // zero into a non-zero, and every off-diagonal entry of this model is
        // structurally zero — the three axes are independent and the
        // first-order discretization couples δθ to δb not at all.
        let tolerance = 4.0 * f64::EPSILON;
        let gyro_noise_variance = 0.041;
        let bias_random_walk_variance = 0.0027;
        let mut worst_relative = 0.0_f64;
        for dt_s in [1e-3, 5e-3, 1.0 / 3.0] {
            let q = process_noise(gyro_noise_variance, bias_random_walk_variance, dt_s);
            let expected =
                closed_form_process_noise(gyro_noise_variance, bias_random_walk_variance, dt_s);
            for row in 0..q.rows() {
                for col in 0..q.cols() {
                    if expected[(row, col)] == 0.0 {
                        assert_eq!(
                            q[(row, col)],
                            0.0,
                            "q_proc[({row}, {col})] at dt = {dt_s} must be exactly zero: the \
                             three axes are independent and the first-order discretization has \
                             no δθ-δb cross term"
                        );
                        continue;
                    }
                    let relative =
                        (q[(row, col)] - expected[(row, col)]).abs() / expected[(row, col)].abs();
                    assert!(
                        relative < tolerance,
                        "q_proc[({row}, {col})] at dt = {dt_s}: {} vs closed form {}, relative \
                         gap {relative:e} exceeds {tolerance:e} of rounding",
                        q[(row, col)],
                        expected[(row, col)]
                    );
                    worst_relative = worst_relative.max(relative);
                }
            }
        }
        // Reported so a future change can see what the margin actually is.
        println!("worst relative gap against the closed form: {worst_relative:e}");
    }

    #[test]
    fn the_process_noise_matrix_is_linear_in_the_step_and_separates_the_two_variances() {
        // Two consequences of `Q = diag(σ_g² dt · I₃, σ_b² dt · I₃)` that a
        // tolerance on a single evaluation cannot express, and that between
        // them kill both failure modes of this construction:
        //
        //  - linearity in `dt`: doubling the step doubles every entry. Any
        //    other power of `dt` — the `dt²` a mis-copied white-noise-
        //    acceleration block would bring — scales by 4 or more instead.
        //    Asserted exactly: `2·(v·dt)` and `v·(2·dt)` differ only by a
        //    scaling by a power of two, which is exact in binary floating
        //    point, so bit equality is the right assertion and a weaker one
        //    would admit a near-linear wrong answer.
        //  - variance separation: perturbing the gyro variance alone must
        //    move the δθ block and leave the δb block bit-identical, and the
        //    converse. This holds whatever the two variances are, so it
        //    kills a swap independently of their values — unlike the
        //    element-wise check, which needs them distinct.
        let gyro_noise_variance = 0.041;
        let bias_random_walk_variance = 0.0027;
        let dt_s = 5e-3;
        let q = process_noise(gyro_noise_variance, bias_random_walk_variance, dt_s);

        let doubled_step =
            process_noise(gyro_noise_variance, bias_random_walk_variance, 2.0 * dt_s);
        for row in 0..6 {
            for col in 0..6 {
                assert_eq!(
                    doubled_step[(row, col)],
                    2.0 * q[(row, col)],
                    "doubling dt did not double q_proc[({row}, {col})]: the entry is not linear \
                     in the step"
                );
            }
        }

        let gyro_changed =
            process_noise(2.0 * gyro_noise_variance, bias_random_walk_variance, dt_s);
        let bias_changed =
            process_noise(gyro_noise_variance, 2.0 * bias_random_walk_variance, dt_s);
        for i in 0..3 {
            assert!(
                gyro_changed[(i, i)] > q[(i, i)],
                "axis {i}: the δθ block did not respond to the gyro variance"
            );
            assert_eq!(
                gyro_changed[(i + 3, i + 3)],
                q[(i + 3, i + 3)],
                "axis {i}: the δb block moved when only the gyro variance changed, so the two \
                 variances are not separated across the blocks"
            );
            assert!(
                bias_changed[(i + 3, i + 3)] > q[(i + 3, i + 3)],
                "axis {i}: the δb block did not respond to the bias random-walk variance"
            );
            assert_eq!(
                bias_changed[(i, i)],
                q[(i, i)],
                "axis {i}: the δθ block moved when only the bias random-walk variance changed, \
                 so the two variances are not separated across the blocks"
            );
        }
    }

    #[test]
    fn accelerometer_correction_reduces_a_known_tilt_error() {
        // Start with a known 10-degree roll error relative to true level.
        let true_attitude = Quat::IDENTITY;
        let initial_estimate = Quat::from_rx(Radians(0.1745)).unwrap(); // ~10 deg
        let mut filter =
            AttitudeFilter::new(initial_estimate, gravity(), config(), 0.3, 1e-4).unwrap();

        let g = gravity();
        let true_specific_force = true_attitude.conjugate().rotate(-g.down) * g.magnitude;

        let mut previous_error = filter.attitude().angle_to(true_attitude).value();
        for _ in 0..20 {
            let report = filter
                .correct_with_accelerometer(true_specific_force)
                .unwrap();
            assert!(report.magnitude_admitted && report.gate_admitted);
            let error = filter.attitude().angle_to(true_attitude).value();
            assert!(
                error <= previous_error + 1e-9,
                "tilt error must not increase: {error} vs {previous_error}"
            );
            previous_error = error;
        }
        assert!(
            previous_error < 0.01,
            "residual tilt error too large: {previous_error}"
        );
    }

    #[test]
    fn large_specific_force_deviation_is_rejected_before_the_gate() {
        let mut filter =
            AttitudeFilter::new(Quat::IDENTITY, gravity(), config(), 0.1, 1e-4).unwrap();
        // A large linear acceleration added on top of gravity: this is not
        // "the body is static", and the filter must say so rather than
        // treating it as a valid gravity-direction measurement.
        let g = gravity();
        let specific_force = (-g.down * g.magnitude) + Vec3::new(8.0, 0.0, 0.0);
        let report = filter.correct_with_accelerometer(specific_force).unwrap();
        assert!(!report.magnitude_admitted);
        assert!(report.mahalanobis_squared.is_none());
    }

    #[test]
    fn an_outlier_within_magnitude_but_wrong_direction_can_still_be_gated() {
        // Right magnitude, but attitude estimate already very confident and
        // precise, so a modestly inconsistent direction should be flagged by
        // the Mahalanobis gate even though the magnitude check passes.
        let g = gravity();
        let mut filter = AttitudeFilter::new(Quat::IDENTITY, g, config(), 1e-5, 1e-6).unwrap();
        // Direction tilted by about 30 degrees but same magnitude.
        let tilted = Quat::from_rx(Radians(0.5)).unwrap().rotate(-g.down) * g.magnitude;
        let report = filter.correct_with_accelerometer(tilted).unwrap();
        assert!(report.magnitude_admitted);
        assert!(
            !report.gate_admitted,
            "a confident filter must gate out a large direction mismatch"
        );
    }

    #[test]
    fn bias_offsets_the_integrated_rotation() {
        // A nonzero estimated bias must be subtracted from the raw gyro
        // reading before integration: feeding the true rate while carrying a
        // bias estimate equal to that rate should integrate to (approximately)
        // no rotation at all.
        let mut filter =
            AttitudeFilter::new(Quat::IDENTITY, gravity(), config(), 1e-3, 1e-4).unwrap();
        filter.bias = Vec3::new(0.0, 0.0, 0.5);
        let dt = Duration::from_millis(10);
        for _ in 0..50 {
            filter.propagate(Vec3::new(0.0, 0.0, 0.5), dt).unwrap();
        }
        assert!(filter.attitude().angle_to(Quat::IDENTITY).value() < 1e-6);
    }

    #[test]
    fn an_airborne_body_gets_no_accelerometer_update_even_at_gravity_magnitude() {
        // The sample the magnitude proxy wrongly admits: a swing-phase
        // reading at exactly |g| while the body genuinely accelerates.
        // Contact knowledge is what refuses it.
        let gravity = GravityConvention::minus_z_standard(FrameId::WORLD);
        let mut filter = AttitudeFilter::new(
            Quat::IDENTITY,
            gravity,
            AttitudeFilterConfig::default(),
            0.1,
            0.01,
        )
        .unwrap();
        let before = filter.attitude();
        // A tilted at-gravity reading that the plain gates would accept.
        let misleading = Vec3::new(2.0, 0.0, 9.6);
        let misleading = misleading.normalized(1e-12).unwrap() * gravity.magnitude;
        let report = filter
            .correct_with_accelerometer_in_contact(misleading, ContactSupport::Airborne)
            .unwrap();
        assert!(!report.contact_admitted);
        assert!(!report.magnitude_admitted && !report.gate_admitted);
        assert_eq!(
            filter.attitude(),
            before,
            "an airborne update must not move the state"
        );
        // The same reading under support is admitted by the earlier gates.
        let admitted = filter
            .correct_with_accelerometer_in_contact(misleading, ContactSupport::Supported)
            .unwrap();
        assert!(admitted.contact_admitted && admitted.magnitude_admitted);
    }

    #[test]
    fn contact_support_is_derived_conservatively_from_confidences() {
        use super::ContactSupport as S;
        // One confident stance foot is support, whatever the other reads.
        assert_eq!(
            S::from_confidences([(true, 0.9), (false, 0.9)], 0.5),
            S::Supported
        );
        // Airborne needs every site confidently off.
        assert_eq!(
            S::from_confidences([(false, 0.9), (false, 0.8)], 0.5),
            S::Airborne
        );
        // An uncertain sensor degrades to Unknown, never asserts flight.
        assert_eq!(
            S::from_confidences([(false, 0.9), (false, 0.2)], 0.5),
            S::Unknown
        );
        // A tentative contact (in contact, low confidence) is Unknown too.
        assert_eq!(S::from_confidences([(true, 0.1)], 0.5), S::Unknown);
        // No sensors is not "no contact".
        assert_eq!(S::from_confidences([], 0.5), S::Unknown);
    }
}
