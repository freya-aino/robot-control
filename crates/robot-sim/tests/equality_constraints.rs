//! Connect and weld equality constraints, through the public API.
//!
//! `crates/robot-sim/specs/06-equality-constraints-and-solver.md` old Section 7
//! items 2 and 3 require connect and weld constraints to be solved by the same
//! problem as contact, with the weld's orientation residual in the
//! exponential-map encoding. These tests establish that four ways, in
//! increasing order of what they would catch:
//!
//! 1. **Against a closed form.** A known relative rotation gives a known
//!    residual, `sin(theta/2) * axis`.
//! 2. **Against central finite differences of the kinematics, over every one
//!    of the real G1's 35 degrees of freedom.** The Jacobian rows and the
//!    `Jdot v` terms of both constraint kinds, on
//!    `unitree_g1_29dof_floating_base`, at a non-trivial configuration and a
//!    non-trivial velocity. A sign error in the weld's quaternion Jacobian
//!    survives everything else here; it does not survive this. Measured worst
//!    disagreement: 2.3e-10 absolute on Jacobian entries of order 0.9, and
//!    3e-10 relative on `Jdot v`.
//! 3. **Against the ABA/RNE oracle.** A free body pinned to the world by a
//!    connect constraint is a compound pendulum, and `crate::articulated`'s
//!    revolute-joint model of the same pendulum is the independent
//!    implementation. The two agree to the softness of the constraint, and the
//!    disagreement tracks `(1 - d)/d` as the formulation predicts, which is
//!    a stronger statement than any single tolerance: measured 6.87e-2,
//!    6.27e-3, 6.20e-4 and 6.19e-5 relative at impedances 0.9, 0.99, 0.999 and
//!    0.9999 — one decade of agreement per decade of hardness, with the anchor
//!    separation falling the same way (7.8e-4 m to 8.2e-7 m).
//! 4. **By refusal.** Every declaration that would build a degenerate row set
//!    is refused by a named variant.

use robot_model::fixtures;
use robot_model::joint::{JointKind, JointLimits, JointSpec};
use robot_model::link::{InertiaTensor, LinkSpec, MassProperties};
use robot_model::pose::RigidPose;
use robot_model::profile::{FirmwareContract, RobotProfile, PROFILE_SCHEMA_VERSION};
use robot_sim::articulated::ArticulatedBody;
use robot_sim::composite::{com_vel, integrate_pos, position, CompositeModel, CompositeState};
use robot_sim::joint::{mul_quat, quat_from_mat3};
use robot_sim::options::{Integrator, SimOptions, SolverAlgorithm};
use robot_sim::solver::{connect_rows, default_solimp, default_solref, weld_rows, Row};
use robot_sim::world::{EqualityDeclarationError, World};
use robot_types::frames::{GravityConvention, Vec3};
use robot_types::ids::{JointId, LinkId, Name};
use robot_types::rng::{Rng, SeedStream};
use robot_types::schema::ExtensionTable;
use robot_types::time::Duration;
use robot_types::units::{Kilograms, NewtonMetres, RadiansPerSecond};

/// A single rigid body with the given mass and diagonal inertia, attached to an
/// explicit `world` link by the named joint kind. With `JointKind::Free` it is
/// the free body the connect and weld tests pin; with `JointKind::Revolute` it
/// is the articulated oracle's pendulum.
fn one_body(kind: JointKind, mass: f64, inertia: f64, com: Vec3, axis: Vec3) -> RobotProfile {
    RobotProfile {
        schema_version: PROFILE_SCHEMA_VERSION,
        name: Name::new("rig").unwrap(),
        profile_version: "test".to_owned(),
        joints: vec![JointSpec {
            id: JointId::new(0),
            name: Name::new("attachment").unwrap(),
            kind,
            parent: LinkId::new(0),
            child: LinkId::new(1),
            origin: RigidPose::IDENTITY,
            axis,
            limits: JointLimits::unbounded(RadiansPerSecond(1e6), NewtonMetres(1e6)),
            sign: 1.0,
            zero_offset: 0.0,
        }],
        links: vec![
            LinkSpec {
                id: LinkId::new(0),
                name: Name::new("world").unwrap(),
                mass: MassProperties::MASSLESS,
                collision: Vec::new(),
            },
            LinkSpec {
                id: LinkId::new(1),
                name: Name::new("body").unwrap(),
                mass: MassProperties {
                    mass: Kilograms(mass),
                    center_of_mass: com,
                    inertia: InertiaTensor {
                        ixx: inertia,
                        iyy: inertia,
                        izz: inertia,
                        ixy: 0.0,
                        ixz: 0.0,
                        iyz: 0.0,
                    },
                },
                collision: Vec::new(),
            },
        ],
        actuators: Vec::new(),
        sensors: Vec::new(),
        root_link: LinkId::new(0),
        gravity: GravityConvention::minus_z_standard(robot_types::frames::FrameId::WORLD),
        firmware: FirmwareContract {
            version: "test".to_owned(),
            command_expiration: Duration::ZERO,
            watchdog_timeout: Duration::ZERO,
            has_independent_estop: false,
            allowed_modes: Vec::new(),
        },
        extensions: ExtensionTable::new(),
    }
}

/// The real G1 with a floating pelvis, the fixture every numerical claim below
/// is made on (`dof = 35`, `nq = 36`).
fn g1() -> RobotProfile {
    fixtures::unitree_g1_29dof_floating_base().expect("the vendored G1 fixture loads")
}

/// A configuration that is not the rest pose and a velocity that is not zero:
/// the rest state advanced by a pseudo-random velocity for one tenth of a
/// second, so every quaternion is a genuine rotation and every joint is off its
/// zero.
fn stirred_state(model: &CompositeModel, seed: u64) -> CompositeState {
    let mut rng = Rng::new(SeedStream::new(seed, 0));
    let mut state = CompositeState::identity(model);
    let kick: Vec<f64> = (0..model.nv()).map(|_| rng.uniform(-1.5, 1.5)).collect();
    integrate_pos(model, &mut state.q, &kick, 0.1).unwrap();
    state.qd = (0..model.nv()).map(|_| rng.uniform(-0.8, 0.8)).collect();
    state
}

/// Two bodies of the G1 that are far apart in the tree, so that the relative
/// Jacobian of a constraint between them is dense rather than nearly empty.
fn far_apart(model: &CompositeModel) -> (usize, usize) {
    let moving: Vec<usize> = (0..model.bodies.len())
        .filter(|i| model.bodies[*i].dof_num > 0)
        .collect();
    (moving[moving.len() - 1], moving[moving.len() / 2])
}

/// The rows of one connect constraint at a state.
#[allow(clippy::too_many_arguments)]
fn connect_at(
    model: &CompositeModel,
    q: &[f64],
    qd: &[f64],
    body_a: usize,
    anchor_a: [f64; 3],
    body_b: Option<usize>,
    anchor_b: [f64; 3],
) -> Vec<Row> {
    let pos = position(model, q).unwrap();
    let (cvel, cdof_dot) = com_vel(model, &pos, qd).unwrap();
    let mut rows = Vec::new();
    connect_rows(
        model,
        &pos,
        &cvel,
        &cdof_dot,
        qd,
        body_a,
        anchor_a,
        body_b,
        anchor_b,
        default_solref(),
        default_solimp(),
        &mut rows,
    )
    .unwrap();
    rows
}

/// The rows of one weld constraint at a state.
#[allow(clippy::too_many_arguments)]
fn weld_at(
    model: &CompositeModel,
    q: &[f64],
    qd: &[f64],
    body_a: usize,
    anchor_a: [f64; 3],
    body_b: Option<usize>,
    anchor_b: [f64; 3],
    relpose: [f64; 4],
    torquescale: f64,
) -> Vec<Row> {
    let pos = position(model, q).unwrap();
    let (cvel, cdof_dot) = com_vel(model, &pos, qd).unwrap();
    let mut rows = Vec::new();
    weld_rows(
        model,
        &pos,
        &cvel,
        &cdof_dot,
        qd,
        body_a,
        anchor_a,
        body_b,
        anchor_b,
        relpose,
        torquescale,
        default_solref(),
        default_solimp(),
        &mut rows,
    )
    .unwrap();
    rows
}

/// `q` advanced by `h` along degree of freedom `dof`, through the model's own
/// position integrator so that a quaternion coordinate follows the exponential
/// map rather than being perturbed component-wise.
fn nudged(model: &CompositeModel, q: &[f64], dof: usize, h: f64) -> Vec<f64> {
    let mut out = q.to_vec();
    let mut v = vec![0.0; model.nv()];
    v[dof] = 1.0;
    integrate_pos(model, &mut out, &v, h).unwrap();
    out
}

/// The central difference of a residual vector along degree of freedom `dof`.
fn fd_column(
    model: &CompositeModel,
    q: &[f64],
    dof: usize,
    h: f64,
    residual: &dyn Fn(&[f64]) -> Vec<f64>,
) -> Vec<f64> {
    let plus = residual(&nudged(model, q, dof, h));
    let minus = residual(&nudged(model, q, dof, -h));
    plus.iter()
        .zip(&minus)
        .map(|(p, m)| (p - m) / (2.0 * h))
        .collect()
}

/// `h = 1e-6` for every finite difference below. The central difference of a
/// smooth residual carries `O(h^2)` truncation plus `O(eps_machine / h)`
/// rounding, so the error floor is about `1e-10` either way — and that floor is
/// what the assertions below actually hit: measured over three stirred
/// configurations of the floating G1, the worst Jacobian entry disagreement is
/// 2.3e-10 absolute against entries of order 0.9 (2.1e-8 relative on entries
/// above 1e-3), and the worst `Jdot v` disagreement is 3e-10 relative. The
/// tolerances are those measurements with about two orders of margin, which is
/// the margin the difference quotient's own noise needs, not room for an error
/// in the Jacobian.
const FD_STEP: f64 = 1e-6;

#[test]
fn a_welds_orientation_residual_is_the_half_angle_sine_of_the_misalignment() {
    // Closed form, no solver: a free body rotated by `theta` about x relative
    // to its weld target must report `torquescale * sin(theta/2) * x` in its
    // three rotational rows, and nothing in the other two components.
    let profile = one_body(JointKind::Free, 2.0, 0.05, Vec3::ZERO, Vec3::unit_z());
    let model = CompositeModel::from_profile(&profile);
    let qd = vec![0.0; model.nv()];
    for theta in [0.0f64, 0.1, 1.0, 2.0, 3.0] {
        let mut q = CompositeState::identity(&model).q;
        let (s, c) = (theta / 2.0).sin_cos();
        q[3] = c;
        q[4] = s;
        q[5] = 0.0;
        q[6] = 0.0;
        for torquescale in [1.0, 0.25] {
            let rows = weld_at(
                &model,
                &q,
                &qd,
                0,
                [0.0; 3],
                None,
                [0.0; 3],
                [1.0, 0.0, 0.0, 0.0],
                torquescale,
            );
            assert_eq!(rows.len(), 6, "a weld is six rows");
            let expected = torquescale * (theta / 2.0).sin();
            assert!(
                (rows[3].pos - expected).abs() < 1e-14,
                "theta {theta}: residual {} against sin(theta/2) {expected}",
                rows[3].pos
            );
            assert!(rows[4].pos.abs() < 1e-14 && rows[5].pos.abs() < 1e-14);
            // The three translational rows see no error: the anchors coincide.
            for r in &rows[..3] {
                assert!(r.pos.abs() < 1e-14);
            }
        }
    }
}

#[test]
fn a_connects_residual_is_the_anchor_offset_and_it_vanishes_when_they_coincide() {
    let profile = one_body(JointKind::Free, 2.0, 0.05, Vec3::ZERO, Vec3::unit_z());
    let model = CompositeModel::from_profile(&profile);
    let qd = vec![0.0; model.nv()];
    let q = CompositeState::identity(&model).q;
    let rows = connect_at(&model, &q, &qd, 0, [0.0, 0.0, 0.2], None, [0.0, 0.0, 0.2]);
    assert_eq!(rows.len(), 3, "a connect is three rows");
    for r in &rows {
        assert!(r.pos.abs() < 1e-15, "coincident anchors: {}", r.pos);
    }
    let offset = connect_at(&model, &q, &qd, 0, [0.0, 0.0, 0.2], None, [0.1, -0.3, 0.2]);
    let got: Vec<f64> = offset.iter().map(|r| r.pos).collect();
    assert!((got[0] + 0.1).abs() < 1e-15, "{got:?}");
    assert!((got[1] - 0.3).abs() < 1e-15, "{got:?}");
    assert!(got[2].abs() < 1e-15, "{got:?}");
    // One impedance for the group, at the norm of the residual (07 section 4).
    let norm = (0.1f64 * 0.1 + 0.3 * 0.3).sqrt();
    for r in &offset {
        assert!((r.pos_imp - norm).abs() < 1e-15);
    }
}

#[test]
fn connect_jacobian_matches_central_finite_differences_on_the_real_g1() {
    let profile = g1();
    let model = CompositeModel::from_profile(&profile);
    let state = stirred_state(&model, 20_261_129);
    let (body_a, body_b) = far_apart(&model);
    let nv = model.nv();
    let zero = vec![0.0; nv];
    let anchor_a = [0.03, -0.02, 0.05];
    let anchor_b = [-0.01, 0.04, 0.02];

    for other in [Some(body_b), None] {
        let residual = |q: &[f64]| -> Vec<f64> {
            connect_at(&model, q, &zero, body_a, anchor_a, other, anchor_b)
                .iter()
                .map(|r| r.pos)
                .collect()
        };
        let rows = connect_at(&model, &state.q, &zero, body_a, anchor_a, other, anchor_b);
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for dof in 0..nv {
            let fd = fd_column(&model, &state.q, dof, FD_STEP, &residual);
            for (r, row) in rows.iter().enumerate() {
                worst = worst.max((row.jacobian[dof] - fd[r]).abs());
                scale = scale.max(row.jacobian[dof].abs());
            }
        }
        assert!(scale > 0.1, "the test configuration is degenerate: {scale}");
        assert!(
            worst < 1e-8,
            "connect Jacobian against finite differences: worst {worst}, \
             largest entry {scale}, body_b {other:?}"
        );
    }
}

#[test]
fn weld_jacobian_matches_central_finite_differences_on_the_real_g1() {
    // The rotational half of this is the quaternion Jacobian of 07 section
    // 6.3. It is the one piece of the weld that cannot be checked by
    // inspection, and a sign error in it is invisible in a settled simulation.
    let profile = g1();
    let model = CompositeModel::from_profile(&profile);
    let state = stirred_state(&model, 4_457);
    let (body_a, body_b) = far_apart(&model);
    let nv = model.nv();
    let zero = vec![0.0; nv];
    let anchor_a = [0.02, 0.01, -0.03];
    let anchor_b = [0.05, -0.02, 0.01];
    // A relative pose that is not the identity, so the `relpose` factor is
    // exercised rather than cancelling.
    let relpose = {
        let (s, c) = (0.3f64).sin_cos();
        [c, s * 0.6, s * 0.8, 0.0]
    };
    let torquescale = 0.75;

    for other in [Some(body_b), None] {
        let residual = |q: &[f64]| -> Vec<f64> {
            weld_at(
                &model,
                q,
                &zero,
                body_a,
                anchor_a,
                other,
                anchor_b,
                relpose,
                torquescale,
            )
            .iter()
            .map(|r| r.pos)
            .collect()
        };
        let rows = weld_at(
            &model,
            &state.q,
            &zero,
            body_a,
            anchor_a,
            other,
            anchor_b,
            relpose,
            torquescale,
        );
        let mut worst = [0.0f64; 2];
        let mut scale = [0.0f64; 2];
        for dof in 0..nv {
            let fd = fd_column(&model, &state.q, dof, FD_STEP, &residual);
            for (r, row) in rows.iter().enumerate() {
                let half = usize::from(r >= 3);
                worst[half] = worst[half].max((row.jacobian[dof] - fd[r]).abs());
                scale[half] = scale[half].max(row.jacobian[dof].abs());
            }
        }
        assert!(
            scale[0] > 0.1 && scale[1] > 0.1,
            "the test configuration is degenerate: {scale:?}"
        );
        assert!(
            worst[0] < 1e-8 && worst[1] < 1e-8,
            "weld Jacobian against finite differences: translational worst {}, \
             rotational worst {}, largest entries {scale:?}, body_b {other:?}",
            worst[0],
            worst[1]
        );
    }
}

#[test]
fn equality_jdot_v_matches_central_finite_differences_on_the_real_g1() {
    // `Jdot v` is the term Appendix D M-11 records as having been missing
    // entirely from the unconstrained acceleration, and 07 section 13.3
    // computes it for connect and weld rows and for no other equality. Here it
    // is checked as what it is: the time derivative of `J(q) v` along the
    // trajectory `q(t)` that `v` generates.
    let profile = g1();
    let model = CompositeModel::from_profile(&profile);
    let state = stirred_state(&model, 99_173);
    let (body_a, body_b) = far_apart(&model);
    let v = state.qd.clone();
    let anchor_a = [0.02, -0.04, 0.06];
    let anchor_b = [0.03, 0.02, -0.01];
    let relpose = {
        let (s, c) = (0.2f64).sin_cos();
        [c, 0.0, s, 0.0]
    };

    // `J(q) v` as a function of configuration, for each constraint kind.
    let jv_connect = |q: &[f64]| -> Vec<f64> {
        connect_at(&model, q, &v, body_a, anchor_a, Some(body_b), anchor_b)
            .iter()
            .map(|row| row.jacobian.iter().zip(&v).map(|(j, x)| j * x).sum())
            .collect()
    };
    let jv_weld = |q: &[f64]| -> Vec<f64> {
        weld_at(
            &model,
            q,
            &v,
            body_a,
            anchor_a,
            Some(body_b),
            anchor_b,
            relpose,
            0.75,
        )
        .iter()
        .map(|row| row.jacobian.iter().zip(&v).map(|(j, x)| j * x).sum())
        .collect()
    };

    for (what, rows, jv) in [
        (
            "connect",
            connect_at(
                &model,
                &state.q,
                &v,
                body_a,
                anchor_a,
                Some(body_b),
                anchor_b,
            ),
            &jv_connect as &dyn Fn(&[f64]) -> Vec<f64>,
        ),
        (
            "weld",
            weld_at(
                &model,
                &state.q,
                &v,
                body_a,
                anchor_a,
                Some(body_b),
                anchor_b,
                relpose,
                0.75,
            ),
            &jv_weld as &dyn Fn(&[f64]) -> Vec<f64>,
        ),
    ] {
        // The trajectory is `q` advanced by the velocity itself, which is what
        // makes the difference quotient `d(Jv)/dt` and not a partial
        // derivative.
        let mut plus = state.q.clone();
        let mut minus = state.q.clone();
        integrate_pos(&model, &mut plus, &v, FD_STEP).unwrap();
        integrate_pos(&model, &mut minus, &v, -FD_STEP).unwrap();
        let (a, b) = (jv(&plus), jv(&minus));
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for (i, row) in rows.iter().enumerate() {
            let fd = (a[i] - b[i]) / (2.0 * FD_STEP);
            worst = worst.max((row.jdot_v - fd).abs());
            scale = scale.max(fd.abs());
        }
        assert!(
            scale > 0.1,
            "{what}: the term is too small to test: {scale}"
        );
        // Relative, because `Jdot v` on a stirred G1 is of order 10 and the
        // finite-difference floor scales with the quantity itself.
        assert!(
            worst / scale < 1e-8,
            "{what} Jdot v against finite differences: worst {worst}, \
             largest term {scale}"
        );
    }
}

/// The angle both pendulums are released from. Straight down is an
/// equilibrium, so a comparison made there would compare two zeros.
const START_ANGLE: f64 = 0.4;

/// One step of a free body pinned to the world at `pivot` by a connect
/// constraint, returning the body's angular velocity about `y` afterwards.
///
/// The body is the compound pendulum `pendulum_oracle` models with a revolute
/// joint: mass `m`, isotropic inertia `i`, centre of mass `com` below the pivot.
fn connect_pendulum_step(impedance: f64, dt: f64, steps: usize) -> (f64, f64) {
    let (m, i, l) = (3.0, 0.04, 0.35);
    let profile = one_body(
        JointKind::Free,
        m,
        i,
        Vec3::new(0.0, 0.0, -l),
        Vec3::unit_y(),
    );
    let options = SimOptions {
        timestep: Duration::from_secs_f64(dt),
        solver: SolverAlgorithm::Newton,
        // Semi-implicit Euler on both sides, so the only difference between
        // this run and the oracle is the dynamics and the constraint, not the
        // integrator.
        integrator: Integrator::SemiImplicitEuler,
        solimp: [impedance, impedance, 0.001, 0.5, 2.0],
        ..SimOptions::default()
    };
    let mut world = World::from_profile(&profile, options)
        .with_connect(0, [0.0; 3], None, [0.0; 3])
        .expect("a free body pinned to the world is a legal connect");
    let mut state = world.rest_state();
    // Released from `START_ANGLE` about y, with the pivot — the body's own
    // origin — at the world anchor, so the constraint starts satisfied and
    // gravity has a moment about the pin.
    let (sin, cos) = (START_ANGLE / 2.0).sin_cos();
    state.q[3] = cos;
    state.q[5] = sin;
    let tau = vec![0.0; world.nv()];
    let mut report = None;
    for _ in 0..steps {
        report = Some(world.step(&mut state, &tau).unwrap());
    }
    let report = report.unwrap();
    assert_eq!(report.equalities, 3, "three rows, every step");
    assert_eq!(report.rows, 3, "no contact and no limit in this rig");
    // The free joint's angular velocity is the last three degrees of freedom.
    (state.qd[4], world.equality_residual(&state.q).unwrap()[0])
}

/// The same pendulum as an `ArticulatedBody` revolute joint: the ABA/RNE path,
/// which is this crate's independent implementation and the oracle the
/// composite path is checked against.
fn pendulum_oracle(dt: f64, steps: usize) -> f64 {
    let (m, i, l) = (3.0, 0.04, 0.35);
    let profile = one_body(
        JointKind::Revolute,
        m,
        i,
        Vec3::new(0.0, 0.0, -l),
        Vec3::unit_y(),
    );
    let body = ArticulatedBody::from_profile(&profile);
    let mut q = vec![START_ANGLE; body.dof()];
    let mut qd = vec![0.0; body.dof()];
    let tau = vec![0.0; body.dof()];
    for _ in 0..steps {
        let acc = body
            .forward_dynamics(&q, &qd, &tau, profile.gravity.acceleration())
            .unwrap();
        for k in 0..body.dof() {
            qd[k] += dt * acc[k];
            q[k] += dt * qd[k];
        }
    }
    qd[0]
}

#[test]
fn a_connect_pinned_free_body_agrees_with_the_articulated_pendulum_oracle() {
    // At rest a pendulum hanging straight down has zero angular acceleration,
    // so the comparison is made after a sideways start: the oracle and the
    // constrained free body are released from the same configuration with the
    // same gravity, and the rate they reach is compared.
    //
    // This is the test that says what a *soft* equality is worth. The
    // constraint's regularisation is `R = (1 - d)/d * A_ii`, so the pinned body
    // is not a rigid pin: it deviates from one by a factor that must fall with
    // `(1 - d)/d` and by nothing else. Asserting the trend is a stronger
    // statement than asserting one tolerance, because a wrong Jacobian with a
    // lucky constant would pass the latter.
    let dt = 2e-4;
    let steps = 200;
    let oracle = pendulum_oracle(dt, steps);
    assert!(
        oracle.abs() > 1e-3,
        "the oracle pendulum did not move: {oracle}"
    );
    let mut previous: Option<f64> = None;
    let mut measured = Vec::new();
    for impedance in [0.9, 0.99, 0.999, 0.9999] {
        let (rate, residual) = connect_pendulum_step(impedance, dt, steps);
        let relative = ((rate - oracle) / oracle).abs();
        measured.push((impedance, relative, residual));
        if let Some(p) = previous {
            assert!(
                relative < p,
                "raising the impedance did not bring the constrained body closer \
                 to the rigid pin: {measured:?}"
            );
        }
        previous = Some(relative);
    }
    // The hardest setting is the claim: at `d = 0.9999` the softly constrained
    // free body tracks the revolute-joint oracle to better than one part in a
    // thousand of its own rate. That number is the softness of the constraint,
    // not the accuracy of the Jacobian — the finite-difference tests above are
    // what bound the Jacobian, to 1e-7.
    let (_, best, residual) = *measured.last().unwrap();
    assert!(
        best < 1e-4,
        "hardest impedance still disagrees by {best}: {measured:?}"
    );
    // And the pin holds: the anchor separation stays sub-millimetre.
    assert!(
        residual.abs() < 1e-3,
        "the pinned anchor drifted by {residual} m"
    );
}

#[test]
fn a_weld_to_the_world_holds_a_free_body_against_gravity() {
    // Six rows, and the body must stay where it was welded. The residual is
    // reported rather than assumed zero: a soft constraint sags, and how much
    // is the impedance's business.
    let profile = one_body(JointKind::Free, 5.0, 0.08, Vec3::ZERO, Vec3::unit_z());
    let options = SimOptions {
        timestep: Duration::from_secs_f64(5e-4),
        solimp: [0.9999, 0.9999, 0.001, 0.5, 2.0],
        ..SimOptions::default()
    };
    let mut world = World::from_profile(&profile, options)
        .with_weld(0, [0.0; 3], None, [0.0; 3], [1.0, 0.0, 0.0, 0.0], 1.0)
        .expect("welding a free body to the world is legal");
    assert_eq!(world.equality_row_count(), 6);
    let mut state = world.rest_state();
    let tau = vec![0.0; world.nv()];
    let mut worst_translation = 0.0f64;
    let mut worst_rotation = 0.0f64;
    for _ in 0..2000 {
        let report = world.step(&mut state, &tau).unwrap();
        assert_eq!(report.equalities, 6);
        let r = world.equality_residual(&state.q).unwrap();
        worst_translation =
            worst_translation.max((r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt().abs());
        worst_rotation = worst_rotation.max((r[3] * r[3] + r[4] * r[4] + r[5] * r[5]).sqrt().abs());
    }
    // One second of a 5 kg body hanging on six soft rows. Measured, then
    // bounded with margin: the body sags by a fraction of a millimetre and does
    // not rotate at all, because gravity applies no moment about its own
    // centre of mass.
    // Measured: 3.92e-7 m of sag at this impedance of 0.9999, and 3.92e-4 m at
    // 0.9 — the same factor of a thousand, because sag is `R` times the weight
    // and `R = (1 - d)/d * A_ii`.
    assert!(
        worst_translation < 1e-6,
        "the welded body sagged {worst_translation} m"
    );
    assert!(
        worst_rotation < 1e-9,
        "the welded body rotated: {worst_rotation}"
    );
}

/// The relative pose and anchor that weld G1 bodies `a` and `b` together
/// exactly as they stand at configuration `q`: `relpose = q_a^-1 q_b`, and
/// body `b`'s origin expressed in body `a`'s frame.
fn measured_weld(
    model: &CompositeModel,
    q: &[f64],
    body_a: usize,
    body_b: usize,
) -> ([f64; 3], [f64; 4]) {
    let pos = position(model, q).unwrap();
    let qa = quat_from_mat3(pos.xmat[body_a]);
    let qb = quat_from_mat3(pos.xmat[body_b]);
    let relpose = mul_quat([qa[0], -qa[1], -qa[2], -qa[3]], qb);
    let d = [
        pos.xpos[body_b][0] - pos.xpos[body_a][0],
        pos.xpos[body_b][1] - pos.xpos[body_a][1],
        pos.xpos[body_b][2] - pos.xpos[body_a][2],
    ];
    let m = pos.xmat[body_a];
    let anchor_a = [
        m[0] * d[0] + m[3] * d[1] + m[6] * d[2],
        m[1] * d[0] + m[4] * d[1] + m[7] * d[2],
        m[2] * d[0] + m[5] * d[1] + m[8] * d[2],
    ];
    (anchor_a, relpose)
}

#[test]
fn a_weld_closes_a_loop_in_the_real_g1_and_keeps_it_closed() {
    // The real fixture, and the case a weld exists for: two links of one robot
    // held rigidly together, which the joint tree cannot express at all
    // (`specs/01` item 4 keeps the tree a tree and sends a closed loop here).
    // The loop is declared at the pose the two links already have, so it starts
    // satisfied to rounding, and the robot is then dropped.
    let profile = g1();
    let model = CompositeModel::from_profile(&profile);
    let (body_a, body_b) = far_apart(&model);
    let options = SimOptions {
        timestep: Duration::from_secs_f64(5e-4),
        ..SimOptions::default()
    };
    let rest = World::from_profile(&profile, options).rest_state();
    let (anchor_a, relpose) = measured_weld(&model, &rest.q, body_a, body_b);
    let mut world = World::from_profile(&profile, options)
        .with_weld(body_a, anchor_a, Some(body_b), [0.0; 3], relpose, 1.0)
        .expect("two distinct G1 links may be welded");
    let mut state = world.rest_state();
    let tau = vec![0.0; world.nv()];
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let start = norm(&world.equality_residual(&state.q).unwrap());
    assert!(start < 1e-12, "the loop did not start closed: {start}");
    let mut worst = start;
    for _ in 0..1000 {
        let report = world.step(&mut state, &tau).unwrap();
        assert_eq!(report.equalities, 6);
        assert!(
            report.solver_residual.is_finite(),
            "the solver diverged on the welded G1"
        );
        worst = worst.max(norm(&world.equality_residual(&state.q).unwrap()));
    }
    assert!(
        state.q.iter().all(|x| x.is_finite()),
        "the welded G1 produced a non-finite configuration"
    );
    // Measured: half a second of free fall at `dt = 0.5 ms` opens the loop by
    // 5.3e-9 at the default `solimp` impedance of 0.9, and by 2.6e-10 at
    // 0.9999 — so the bound below is the measurement with two orders of
    // margin, not a guess.
    assert!(worst < 1e-7, "the weld opened to {worst}");
}

#[test]
fn a_violated_weld_pulls_the_two_g1_links_together() {
    // The other half of the claim: the constraint does work. Welding the two
    // links' *origins* together asks for something the rest pose is 0.94 m
    // away from, and the rows must close that distance rather than merely not
    // make it worse.
    let profile = g1();
    let model = CompositeModel::from_profile(&profile);
    let (body_a, body_b) = far_apart(&model);
    let options = SimOptions {
        timestep: Duration::from_secs_f64(5e-4),
        ..SimOptions::default()
    };
    let mut world = World::from_profile(&profile, options)
        .with_weld(
            body_a,
            [0.0; 3],
            Some(body_b),
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            1.0,
        )
        .expect("two distinct G1 links may be welded");
    let mut state = world.rest_state();
    let tau = vec![0.0; world.nv()];
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let start = norm(&world.equality_residual(&state.q).unwrap());
    assert!(start > 0.9, "the rest pose is not violated enough: {start}");
    let mut final_residual = start;
    for _ in 0..1000 {
        world.step(&mut state, &tau).unwrap();
        final_residual = norm(&world.equality_residual(&state.q).unwrap());
    }
    // Measured: 0.943 at the rest pose, 0.019 after 0.5 s, having oscillated
    // on the way (a soft equality adds no damping of its own). Bounded at a
    // tenth of the initial violation, which is far above the measurement.
    assert!(
        final_residual < 0.1 * start,
        "the weld did not close: {start} to {final_residual}"
    );
}

#[test]
fn equality_rows_come_first_and_the_contact_record_stays_aligned() {
    // Equality, then contact, then limit (07 section 1's fixed order), and the
    // contact identity record keeps naming its own absolute row so it still
    // indexes the solved forces when equality rows sit in front of it.
    let profile = g1();
    let model = CompositeModel::from_profile(&profile);
    let (body_a, body_b) = far_apart(&model);
    let options = SimOptions {
        timestep: Duration::from_secs_f64(5e-4),
        ..SimOptions::default()
    };
    let mut world = World::from_profile(&profile, options)
        .with_ground(robot_sim::world::Ground {
            height: 0.0,
            friction: 0.8,
        })
        .with_connect(body_a, [0.0; 3], Some(body_b), [0.0; 3])
        .expect("two distinct G1 links may be connected");
    let mut state = world.rest_state();
    // Drop it onto the plane so there is contact as well as the equality.
    state.q[2] = 0.35;
    let tau = vec![0.0; world.nv()];
    let mut report = world.step(&mut state, &tau).unwrap();
    for _ in 0..300 {
        report = world.step(&mut state, &tau).unwrap();
    }
    assert_eq!(report.equalities, 3);
    assert!(report.contacts > 0, "the G1 never reached the plane");
    for (i, record) in report.contact_identity.iter().enumerate() {
        assert_eq!(
            record.row,
            i + report.equalities,
            "the contact record lost its alignment with the row list"
        );
    }
}

#[test]
fn every_degenerate_equality_declaration_is_refused_by_name() {
    let profile = g1();
    let model = CompositeModel::from_profile(&profile);
    let bodies = model.bodies.len();
    let (body_a, body_b) = far_apart(&model);
    let options = SimOptions::default();
    let fresh = || World::from_profile(&profile, options);

    let refused = |r: Result<World, EqualityDeclarationError>| -> EqualityDeclarationError {
        match r {
            Ok(_) => panic!("a degenerate equality declaration was accepted"),
            Err(e) => e,
        }
    };

    assert_eq!(
        refused(fresh().with_connect(bodies + 7, [0.0; 3], None, [0.0; 3])),
        EqualityDeclarationError::UnknownBody {
            body: bodies + 7,
            bodies
        }
    );
    assert_eq!(
        refused(fresh().with_connect(body_a, [0.0; 3], Some(body_a), [0.0; 3])),
        EqualityDeclarationError::SameBody { body: body_a }
    );
    assert_eq!(
        refused(fresh().with_connect(body_a, [f64::NAN, 0.0, 0.0], None, [0.0; 3])),
        EqualityDeclarationError::AnchorNotFinite
    );
    assert_eq!(
        refused(fresh().with_weld(
            body_a,
            [0.0; 3],
            Some(body_b),
            [0.0; 3],
            [1.0, 1.0, 0.0, 0.0],
            1.0
        )),
        EqualityDeclarationError::RelativePoseNotARotation {
            relpose: [1.0, 1.0, 0.0, 0.0]
        }
    );
    assert_eq!(
        refused(fresh().with_weld(
            body_a,
            [0.0; 3],
            Some(body_b),
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            0.0
        )),
        EqualityDeclarationError::TorqueScaleNotPositive { torquescale: 0.0 }
    );
    // Two bodies of one weld group: joined through joints that carry no degree
    // of freedom, so nothing in `qvel` can change the residual.
    let welded_pair = (0..bodies).find_map(|i| {
        let parent = model.bodies[i].parent?;
        (model.bodies[i].dof_num == 0).then_some((i, parent))
    });
    if let Some((child, parent)) = welded_pair {
        let refusal = refused(fresh().with_connect(child, [0.0; 3], Some(parent), [0.0; 3]));
        assert!(
            matches!(refusal, EqualityDeclarationError::RigidlyConnected { .. }),
            "a constraint inside one weld group was refused for the wrong reason: {refusal:?}"
        );
    }
    // And every refusal says what it is in words, because a named variant that
    // prints nothing useful is half a refusal.
    let message = EqualityDeclarationError::SameBody { body: 4 }.to_string();
    assert!(message.contains("body 4"), "{message}");
}

#[test]
fn a_weld_at_a_measured_relative_pose_starts_satisfied() {
    // How a caller welds two bodies *as they stand*: measure the relative
    // rotation and pass it as `relpose`. Checked on the G1, because the two
    // links' declared frames differ there by a real rotation rather than by the
    // identity a hand-built rig would give.
    let profile = g1();
    let model = CompositeModel::from_profile(&profile);
    let (body_a, body_b) = far_apart(&model);
    let state = stirred_state(&model, 777);
    let pos = position(&model, &state.q).unwrap();
    let qa = quat_from_mat3(pos.xmat[body_a]);
    let qb = quat_from_mat3(pos.xmat[body_b]);
    // relpose = qa^-1 qb, so that qa * relpose = qb and the residual vanishes.
    let relpose = mul_quat([qa[0], -qa[1], -qa[2], -qa[3]], qb);
    // The anchors likewise: body b's origin, expressed in body a's frame.
    let d = [
        pos.xpos[body_b][0] - pos.xpos[body_a][0],
        pos.xpos[body_b][1] - pos.xpos[body_a][1],
        pos.xpos[body_b][2] - pos.xpos[body_a][2],
    ];
    let m = pos.xmat[body_a];
    let anchor_a = [
        m[0] * d[0] + m[3] * d[1] + m[6] * d[2],
        m[1] * d[0] + m[4] * d[1] + m[7] * d[2],
        m[2] * d[0] + m[5] * d[1] + m[8] * d[2],
    ];
    let rows = weld_at(
        &model,
        &state.q,
        &vec![0.0; model.nv()],
        body_a,
        anchor_a,
        Some(body_b),
        [0.0; 3],
        relpose,
        1.0,
    );
    for (i, row) in rows.iter().enumerate() {
        assert!(
            row.pos.abs() < 1e-12,
            "row {i} of a weld declared at the measured relative pose is {}",
            row.pos
        );
    }
}
