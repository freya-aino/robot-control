//! Quaternion algebra for joint and equality-constraint residuals.
//!
//! Source of truth: `docs/example-system-specs/07_constraints.md` sections 6.3
//! and 13.3, which write the weld equality's orientation residual and its
//! Coriolis term entirely in terms of four quaternion operations —
//! `mju_mulQuat`, `mju_negQuat`, `mju_mulQuatAxis` and `mju_derivQuat`. They
//! live in their own module because `crate::spatial` carries the spatial-vector
//! algebra of the local-frame recursions and has only the
//! quaternion-to-rotation direction; a weld residual needs the other direction
//! and the product, and `crate::solver` is not the place to define them.
//!
//! The residual these build is the one `SPECS.md` Section 7 item 3 requires:
//! the **vector part** of `q_2^-1 q_1 q_rel`, which is `sin(theta/2) * axis`
//! and therefore has no wrap-around discontinuity, rather than an Euler-angle
//! difference or a raw four-component quaternion difference. It is weak (the
//! derivative vanishes) near a half-turn of misalignment, which the example's
//! own documentation says and which is stated here because a reader of a weld
//! residual needs to know it.
//!
//! Purity contract (FR-6): `std` and plain `[f64; 3]`, `[f64; 4]` and
//! `[f64; 9]` arrays with explicit formulas. No `robot_types::math::Matrix`, no
//! `RigidPose`, no `HashMap`.
//!
//! A quaternion here is `[w, x, y, z]`, the ordering
//! `robot_types::frames::Quat` names its components with and the ordering
//! `crate::spatial::rotation_from_quat` takes.

/// `mju_mulQuat`: the Hamilton product `a (x) b`.
///
/// Composition order matches rotation-matrix multiplication:
/// `rotation_from_quat(mul_quat(a, b)) == mat3_mul(R(a), R(b))`, which the
/// module's tests assert rather than assume.
#[must_use]
pub fn mul_quat(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] + a[2] * b[0] + a[3] * b[1] - a[1] * b[3],
        a[0] * b[3] + a[3] * b[0] + a[1] * b[2] - a[2] * b[1],
    ]
}

/// `mju_negQuat`: the conjugate `(w, -x, -y, -z)`.
///
/// For a unit quaternion this is the inverse rotation, which is the only way
/// the example uses it (07 section 6.3 calls it `neg`).
#[must_use]
pub fn neg_quat(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

/// `mju_mulQuatAxis`: `q (x) (0, a)`, the product with a pure-vector
/// quaternion.
///
/// Written out as the example writes it (07 section 6.3) rather than as
/// [`mul_quat`] with a zero scalar part, because this is the inner operation of
/// the weld rotational Jacobian: it runs once per degree of freedom per weld.
#[must_use]
pub fn mul_quat_axis(q: [f64; 4], a: [f64; 3]) -> [f64; 4] {
    [
        -q[1] * a[0] - q[2] * a[1] - q[3] * a[2],
        q[0] * a[0] + q[2] * a[2] - q[3] * a[1],
        q[0] * a[1] + q[3] * a[0] - q[1] * a[2],
        q[0] * a[2] + q[1] * a[1] - q[2] * a[0],
    ]
}

/// `mju_derivQuat`: `0.5 (0, omega) (x) q`, the time derivative of `q` under
/// the **world-frame** angular velocity `omega` (07 section 13.3).
///
/// The frame matters: `omega` left-multiplies, so it is the spatial angular
/// velocity, which is what `crate::composite::com_vel` stores in the first
/// three entries of `cvel`. A body-frame angular velocity would
/// right-multiply, and the two differ by the body's own rotation.
#[must_use]
pub fn deriv_quat(q: [f64; 4], omega: [f64; 3]) -> [f64; 4] {
    [
        0.5 * (-omega[0] * q[1] - omega[1] * q[2] - omega[2] * q[3]),
        0.5 * (omega[0] * q[0] + omega[1] * q[3] - omega[2] * q[2]),
        0.5 * (-omega[0] * q[3] + omega[1] * q[0] + omega[2] * q[1]),
        0.5 * (omega[0] * q[2] - omega[1] * q[1] + omega[2] * q[0]),
    ]
}

/// The unit quaternion of a rotation matrix, row-major
/// (`mju_mat2Quat`).
///
/// Shepperd's branch: the component with the largest magnitude is recovered
/// from the trace combination that is numerically best conditioned for it, and
/// the other three follow by division. Taking the naive `w = sqrt(1 + tr)/4`
/// branch unconditionally loses most of the precision near a half-turn, which
/// is exactly the configuration a weld constraint reaches when it is far from
/// satisfied.
///
/// The sign is fixed by requiring `w >= 0`, so the result is one of the two
/// representatives of the rotation and the one continuous with the identity.
#[must_use]
pub fn quat_from_mat3(m: [f64; 9]) -> [f64; 4] {
    let (m00, m01, m02) = (m[0], m[1], m[2]);
    let (m10, m11, m12) = (m[3], m[4], m[5]);
    let (m20, m21, m22) = (m[6], m[7], m[8]);
    let trace = m00 + m11 + m22;
    let mut q = if trace > 0.0 {
        let s = (1.0 + trace).sqrt() * 2.0;
        [0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s]
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        [(m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s]
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        [(m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s]
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        [(m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s]
    };
    if q[0] < 0.0 {
        for c in &mut q {
            *c = -*c;
        }
    }
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n > 1e-12 {
        for c in &mut q {
            *c /= n;
        }
    } else {
        q = [1.0, 0.0, 0.0, 0.0];
    }
    q
}

/// Whether `q` is a unit quaternion to within `tol`.
///
/// Used by the equality-constraint declarations of [`crate::world`] to refuse a
/// relative pose that is not a rotation, by name, instead of normalising it
/// quietly.
#[must_use]
pub fn is_unit_quat(q: [f64; 4], tol: f64) -> bool {
    if q.iter().any(|c| !c.is_finite()) {
        return false;
    }
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    (n2 - 1.0).abs() <= tol
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spatial::{mat3_mul, mat3_mul_vec, rotation_from_quat};
    use robot_types::rng::{Rng, SeedStream};

    /// A pseudo-random unit quaternion.
    fn random_quat(rng: &mut Rng) -> [f64; 4] {
        loop {
            let q = [
                rng.uniform(-1.0, 1.0),
                rng.uniform(-1.0, 1.0),
                rng.uniform(-1.0, 1.0),
                rng.uniform(-1.0, 1.0),
            ];
            let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
            if n > 0.2 {
                return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
            }
        }
    }

    #[test]
    fn the_quaternion_product_is_the_rotation_product() {
        let mut rng = Rng::new(SeedStream::new(7, 0));
        let mut worst = 0.0f64;
        for _ in 0..500 {
            let a = random_quat(&mut rng);
            let b = random_quat(&mut rng);
            let left = rotation_from_quat(
                mul_quat(a, b)[0],
                mul_quat(a, b)[1],
                mul_quat(a, b)[2],
                mul_quat(a, b)[3],
            );
            let right = mat3_mul(
                rotation_from_quat(a[0], a[1], a[2], a[3]),
                rotation_from_quat(b[0], b[1], b[2], b[3]),
            );
            for (x, y) in left.iter().zip(&right) {
                worst = worst.max((x - y).abs());
            }
        }
        assert!(worst < 1e-14, "worst entry disagreement {worst}");
    }

    #[test]
    fn the_matrix_to_quaternion_map_round_trips() {
        let mut rng = Rng::new(SeedStream::new(11, 0));
        let mut worst = 0.0f64;
        for _ in 0..1000 {
            let q = random_quat(&mut rng);
            // Fix the sign the same way `quat_from_mat3` does, so the
            // comparison is between representatives of the same rotation.
            let q = if q[0] < 0.0 {
                [-q[0], -q[1], -q[2], -q[3]]
            } else {
                q
            };
            let back = quat_from_mat3(rotation_from_quat(q[0], q[1], q[2], q[3]));
            for (x, y) in q.iter().zip(&back) {
                worst = worst.max((x - y).abs());
            }
        }
        assert!(worst < 1e-14, "worst component disagreement {worst}");
    }

    #[test]
    fn the_matrix_to_quaternion_map_holds_at_a_half_turn() {
        // A half-turn about each axis is where the `w` branch degenerates.
        for axis in 0..3 {
            let mut q = [0.0; 4];
            q[axis + 1] = 1.0;
            let back = quat_from_mat3(rotation_from_quat(q[0], q[1], q[2], q[3]));
            let m_back = rotation_from_quat(back[0], back[1], back[2], back[3]);
            let m = rotation_from_quat(q[0], q[1], q[2], q[3]);
            for (x, y) in m.iter().zip(&m_back) {
                assert!((x - y).abs() < 1e-15, "half-turn about axis {axis}");
            }
        }
    }

    #[test]
    fn multiplying_by_an_axis_agrees_with_the_general_product() {
        let mut rng = Rng::new(SeedStream::new(13, 0));
        for _ in 0..200 {
            let q = random_quat(&mut rng);
            let a = [
                rng.uniform(-2.0, 2.0),
                rng.uniform(-2.0, 2.0),
                rng.uniform(-2.0, 2.0),
            ];
            let left = mul_quat_axis(q, a);
            let right = mul_quat(q, [0.0, a[0], a[1], a[2]]);
            for (x, y) in left.iter().zip(&right) {
                assert!((x - y).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn the_quaternion_derivative_matches_a_central_finite_difference() {
        // A body spinning at a constant world-frame `omega`: its orientation
        // at time `t` is `exp(omega t / 2) q0`, so the analytic derivative at
        // zero must equal the central difference of that.
        let mut rng = Rng::new(SeedStream::new(17, 0));
        let mut worst = 0.0f64;
        for _ in 0..200 {
            let q0 = random_quat(&mut rng);
            let omega = [
                rng.uniform(-3.0, 3.0),
                rng.uniform(-3.0, 3.0),
                rng.uniform(-3.0, 3.0),
            ];
            let analytic = deriv_quat(q0, omega);
            let h = 1e-6;
            let rotate = |t: f64| -> [f64; 4] {
                let n = (omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2]).sqrt();
                let half = 0.5 * n * t;
                let s = if n > 0.0 { half.sin() / n } else { 0.0 };
                mul_quat([half.cos(), omega[0] * s, omega[1] * s, omega[2] * s], q0)
            };
            let plus = rotate(h);
            let minus = rotate(-h);
            for k in 0..4 {
                let fd = (plus[k] - minus[k]) / (2.0 * h);
                worst = worst.max((fd - analytic[k]).abs());
            }
        }
        // The central difference of a smooth function at `h = 1e-6` carries an
        // `O(h^2)` truncation error times a derivative of order `|omega|^3 / 8`
        // (below 4 here) plus `O(eps/h) ~ 1e-10` of rounding.
        assert!(worst < 1e-9, "worst derivative disagreement {worst}");
    }

    #[test]
    fn the_derivative_is_the_world_frame_one() {
        // `deriv_quat` left-multiplies, so for `q` a quarter turn about `z` and
        // `omega = x`, the rotated axis must move as the *world* `x` axis does,
        // not the body one. This is the distinction that made the free joint's
        // momentum drift (Appendix D M-01), so it is asserted rather than
        // commented.
        let q = [
            (core::f64::consts::FRAC_PI_4).cos(),
            0.0,
            0.0,
            (core::f64::consts::FRAC_PI_4).sin(),
        ];
        let omega = [1.0, 0.0, 0.0];
        let h = 1e-7;
        let d = deriv_quat(q, omega);
        let advanced = [
            q[0] + h * d[0],
            q[1] + h * d[1],
            q[2] + h * d[2],
            q[3] + h * d[3],
        ];
        let m0 = rotation_from_quat(q[0], q[1], q[2], q[3]);
        let m1 = rotation_from_quat(advanced[0], advanced[1], advanced[2], advanced[3]);
        // A point on the body's own z axis, which `omega = x` must sweep
        // towards `-y` in the world frame.
        let p = [0.0, 0.0, 1.0];
        let v = mat3_mul_vec(m1, p);
        let v0 = mat3_mul_vec(m0, p);
        let rate = [(v[0] - v0[0]) / h, (v[1] - v0[1]) / h, (v[2] - v0[2]) / h];
        // omega x p = x cross z = -y.
        assert!(rate[0].abs() < 1e-6, "{rate:?}");
        assert!((rate[1] + 1.0).abs() < 1e-6, "{rate:?}");
        assert!(rate[2].abs() < 1e-6, "{rate:?}");
    }

    #[test]
    fn a_non_unit_quaternion_is_not_accepted_as_a_rotation() {
        assert!(is_unit_quat([1.0, 0.0, 0.0, 0.0], 1e-9));
        assert!(!is_unit_quat([0.0, 0.0, 0.0, 0.0], 1e-9));
        assert!(!is_unit_quat([1.5, 0.0, 0.0, 0.0], 1e-9));
        assert!(!is_unit_quat([f64::NAN, 0.0, 0.0, 0.0], 1e-9));
    }
}
