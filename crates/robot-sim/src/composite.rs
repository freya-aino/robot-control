//! Composite-rigid-body dynamics in the example formulation's own coordinate
//! system: the mass matrix `M(q)`, its `L' D L` factorization over the degree-of-freedom
//! tree, and the bias force, all expressed in **world orientation with the
//! reference point at the owning tree's centre of mass**.
//!
//! Why this module exists alongside [`crate::articulated`]. The articulated-body
//! algorithm in that module works in each body's own local frame and never forms
//! `M`. Three things the specifications require cannot be built on it:
//! an implicit-in-velocity integrator needs a dense or factorised `M`
//! (`specs/03-integrators.md` item 4), a constraint solver needs
//! `A = J M^-1 J^T` and the exact diagonal `A_ii`
//! (`specs/06-equality-constraints-and-solver.md` item 2), and the
//! degree-of-freedom-tree factorization below is the structure a batched GPU
//! backend parallelises over (`specs/11-gpu-batched-backend.md`). Appendix D
//! entries M-18 and M-24 record both gaps.
//!
//! Source of truth. Every formula here is transferred from
//! `docs/example-system-specs/02_kinematics_dynamics_smooth.md`, which the
//! project now treats as the governing reference for simulation mathematics.
//! Section numbers in the doc comments below are that file's. The quantities
//! named `cinert`, `cdof`, `cvel` and `crb` keep the example's names so a
//! reader can follow the formulas across.
//!
//! Conventions, from §0 of that file:
//! - A spatial 6-vector is **rotation first, then translation**: motion
//!   `[omega; v]`, force `[torque; f]`. This matches [`crate::spatial`].
//! - Every `c`-prefixed quantity is in **world orientation** with its reference
//!   point at `subtree_com[root]`, one reference point per kinematic tree. This
//!   is the one place this crate departs from [`crate::spatial`]'s body-local
//!   convention, and it is deliberate: it is the example's own choice, made so
//!   the same quantities serve collision and the constraint solver.
//! - A spatial inertia is a 10-vector
//!   `[Ixx, Iyy, Izz, Ixy, Ixz, Iyz, hx, hy, hz, m]` with `h = m (com - ref)`.
//!
//! Purity contract (FR-6): `std` and plain `f64` arrays and `Vec<f64>` only. No
//! `robot_types::math::Matrix`, no `RigidPose`, no `HashMap` in any algorithm
//! function. [`CompositeModel::from_profile`] is the single boundary adapter
//! and is the only function here that sees a `robot-model` type.
//!
//! Deliberate omissions, each a named optimisation rather than a formula
//! change, so that no result below differs from the example because of them:
//! - The `body_simple` / `dof_simplenum` / `dof_M0` reduction (§2.9). That
//!   optimisation drops off-diagonal entries of `M` that are *identically zero*
//!   for qualifying bodies. This module stores them as explicit zeros instead.
//!   The factorization and solve are unaffected; only `nC` is larger.
//! - Armature (`dof_armature`, `mj_actuatorArmature`) and tendon armature
//!   (`mj_tendonArmature`). `robot-model` has no armature field, so the
//!   diagonal seed is zero. When armature is added it enters at exactly the
//!   place marked in [`crb`].
//! - Sleeping (`body_awake`) and mocap bodies. Neither exists in this project.
//! - `Ball` joints, which `robot-model` does not have
//!   (`specs/appendix-b-open-questions.md` S-04). The three rotational degrees
//!   of freedom of a `Free` joint use the ball formula, so the code path is
//!   present and exercised; only the standalone joint type is missing.

use crate::spatial::{
    add3, cross3, dot3, mat3_mul, mat3_mul_vec, rotation_from_quat, scale3, sub3,
};
use robot_model::joint::JointKind;
use robot_model::profile::RobotProfile;

/// Minimum value allowed in a denominator, `mjMINVAL` of §0.
pub const MINVAL: f64 = 1e-15;

/// One body of the composite model: the link and the joint attaching it to its
/// parent, reduced to plain arrays.
///
/// This mirrors the private `Body` of [`crate::articulated`] rather than
/// sharing it, so that this module's model is a flat, allocation-free
/// description that a kernel can consume directly. Unifying the two adapters is
/// deferred, not forgotten.
#[derive(Clone, Debug)]
pub struct CompositeBody {
    /// Joint kind attaching this body to its parent.
    pub kind: JointKind,
    /// Joint axis in the parent's frame, **already normalised** by
    /// [`CompositeModel::from_profile`] (Appendix D M-02).
    pub axis: [f64; 3],
    /// Joint origin in the parent link's frame: row-major rotation.
    pub origin_rot: [f64; 9],
    /// Joint origin in the parent link's frame: translation.
    pub origin_trans: [f64; 3],
    /// Index into `bodies` of the parent, or `None` when the parent is the
    /// fixed base (the profile's root link).
    pub parent: Option<usize>,
    /// Index of the kinematic tree this body belongs to, as a body index: the
    /// top-most ancestor below the base. The example's `body_rootid`.
    pub rootid: usize,
    /// Offset of this body's own degrees of freedom in **internal** (tree)
    /// order. See [`CompositeModel`] on the two orderings.
    pub dof_adr: usize,
    /// Number of degrees of freedom: 0 (`Fixed`), 1 (single-axis) or 6 (`Free`).
    pub dof_num: usize,
    /// Offset of this body's own position coordinates in **internal** order.
    pub qpos_adr: usize,
    /// Number of position coordinates: 0, 1 or 7 (`Free`).
    pub qpos_num: usize,
    /// Offset of this body's degrees of freedom in **external** order, the
    /// `RobotProfile::actuated_joints` order that
    /// [`crate::articulated::ArticulatedBody`] and every `q`/`qd` vector in the
    /// rest of the project use.
    pub ext_dof_adr: usize,
    /// Offset of this body's position coordinates in **external** order.
    pub ext_qpos_adr: usize,
    /// Mass.
    pub mass: f64,
    /// Centre of mass in this body's own link frame.
    pub com: [f64; 3],
    /// Rotational inertia about the centre of mass, row-major, in the link
    /// frame.
    pub inertia: [f64; 9],
}

/// The degree-of-freedom tree and the sparsity pattern of `M`, both model
/// constants (§2.9).
///
/// `M` is stored lower-triangular in compressed sparse row form. Row `i` holds
/// the ancestors of degree of freedom `i` in **ascending** order followed by
/// `i` itself, so the diagonal is the **last** entry of each row, at
/// `rowadr[i] + rownnz[i] - 1`.
///
/// The factorization in [`factor_m`] relies on a prefix property: when `i` is
/// an ancestor of `k`, row `i`'s column list is a prefix of row `k`'s. That
/// holds for any numbering in which a parent's degrees of freedom precede its
/// children's, because then every ancestor chain is ascending and the elements
/// of `k`'s chain below `i` are exactly `i`'s own chain. The example numbers
/// degrees of freedom depth-first; this module inherits
/// `RobotProfile::topological_link_order`, which is parent-before-child. The
/// prefix property, and therefore the factorization, holds either way.
#[derive(Clone, Debug)]
pub struct DofTree {
    /// Number of degrees of freedom.
    pub nv: usize,
    /// Previous degree of freedom in the tree, `-1` at a tree root
    /// (`dof_parentid`). Always less than its own index.
    pub dof_parentid: Vec<isize>,
    /// Body owning each degree of freedom (`dof_bodyid`).
    pub dof_bodyid: Vec<usize>,
    /// Non-zeros in each row of `M`.
    pub rownnz: Vec<usize>,
    /// Start of each row of `M`.
    pub rowadr: Vec<usize>,
    /// Column index of each stored entry of `M`.
    pub colind: Vec<usize>,
    /// Total stored entries of `M` (`nC`).
    pub nc: usize,
}

impl DofTree {
    /// Position of row `i`'s diagonal entry in a `nc`-long value array.
    #[must_use]
    pub fn diag_adr(&self, i: usize) -> usize {
        self.rowadr[i] + self.rownnz[i] - 1
    }
}

/// The contiguous span one entity owns in a compiled model.
///
/// `SPECS.md` Section 9.8.1 item 5 (`TODO(ME-05)`) requires the world state to
/// be entity-indexed: "a single `q`/`qd` pair partitioned into contiguous
/// per-entity spans, with a stable entity order recorded in the compiled
/// model". This is that record, and `specs/13-multi-entity-worlds.md`'s purity
/// contract is why it is six offsets rather than a map: "per-entity `q`/`qd`
/// spans are offsets, not a map", so entity partitioning stays index
/// arithmetic over plain arrays on every algorithm path.
///
/// Bodies are contiguous too, which is not required by the clause but follows
/// from how a model is composed ([`CompositeModel::from_profiles`] appends one
/// compiled tree after another) and is what lets a contact row name the entity
/// of a body without a search.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct EntitySpan {
    /// First body index this entity owns.
    pub body_adr: usize,
    /// Number of bodies it owns.
    pub body_num: usize,
    /// First position coordinate it owns, in **internal** order.
    pub q_adr: usize,
    /// Number of position coordinates it owns.
    pub q_num: usize,
    /// First degree of freedom it owns, in **internal** order.
    pub v_adr: usize,
    /// Number of degrees of freedom it owns.
    pub v_num: usize,
}

impl EntitySpan {
    /// Whether this entity owns `body`.
    #[must_use]
    pub fn holds_body(&self, body: usize) -> bool {
        body >= self.body_adr && body < self.body_adr + self.body_num
    }

    /// Whether this entity owns degree of freedom `dof`, in internal order.
    #[must_use]
    pub fn holds_dof(&self, dof: usize) -> bool {
        dof >= self.v_adr && dof < self.v_adr + self.v_num
    }
}

/// A profile reduced to the plain-array model this module's algorithms read.
///
/// # Two degree-of-freedom orderings
///
/// Every algorithm in this module numbers degrees of freedom **parents before
/// children** ("internal" order), because [`DofTree`]'s prefix property, and so
/// [`factor_m`], require it. The example numbers them depth-first for the same
/// reason (§0: "Dofs are numbered depth-first so `dof_parentid[i] < i`. This is
/// the elimination tree for the inertia factorization.").
///
/// The rest of this project numbers them in `RobotProfile::actuated_joints`
/// order ("external" order), which is the profile's authoring order and skips
/// `Fixed` joints. For a serial chain authored root-first the two coincide; for
/// the G1 they do not, because its joint list interleaves the legs, torso and
/// arms while the tree visits each branch in turn.
///
/// Rather than renumber the project's `q`/`qd` vectors — a cross-crate breaking
/// change — this model carries the permutation between the two and exposes it
/// through [`CompositeModel::dof_to_internal`] and its three companions. The
/// example anticipates exactly this indirection: `mj_factorM` and `mj_solveLD`
/// take an optional `index[]` with `k = index ? index[j] : j` (§2.10, §2.11).
///
/// **Every function in this module takes and returns internal order.** Convert
/// at the boundary, once, and the conversion is the identity whenever the
/// profile is authored root-first.
#[derive(Clone, Debug)]
pub struct CompositeModel {
    /// Bodies, parents before children.
    pub bodies: Vec<CompositeBody>,
    /// Degree-of-freedom tree and `M` pattern, in internal order.
    pub tree: DofTree,
    /// Width of a position vector.
    pub nq: usize,
    /// Gravity as a world 3-vector.
    pub gravity: [f64; 3],
    /// `dof_ext_of_int[i]` is the external index of internal degree of freedom
    /// `i`.
    pub dof_ext_of_int: Vec<usize>,
    /// `qpos_ext_of_int[i]` is the external index of internal position
    /// coordinate `i`.
    pub qpos_ext_of_int: Vec<usize>,
    /// One span per entity, in the stable entity order of the composition
    /// this model was compiled from (`SPECS.md` Section 9.8.1 item 5).
    ///
    /// A model compiled from one profile has exactly one span, covering
    /// everything, so the single-entity case is the one-entity case of the
    /// general one rather than a different shape.
    pub entities: Vec<EntitySpan>,
}

/// Output of the position stage (§2.1, §2.2, §2.3).
#[derive(Clone, Debug)]
pub struct Position {
    /// World pose of each body: row-major rotation.
    pub xmat: Vec<[f64; 9]>,
    /// World pose of each body: translation.
    pub xpos: Vec<[f64; 3]>,
    /// World centre of mass of each body (`xipos`).
    pub xipos: Vec<[f64; 3]>,
    /// World rotation of each body's inertial frame (`ximat`). Equal to
    /// `xmat` here, because `robot-model` expresses a link's inertia in the
    /// link frame rather than in a separate principal frame.
    pub ximat: Vec<[f64; 9]>,
    /// World anchor of each body's joint (`xanchor`).
    pub xanchor: Vec<[f64; 3]>,
    /// World axis of each body's joint (`xaxis`).
    pub xaxis: Vec<[f64; 3]>,
    /// Centre of mass of each body's own kinematic tree (`subtree_com`),
    /// indexed by body and already resolved to the tree root's value.
    pub subtree_com: Vec<[f64; 3]>,
    /// Spatial inertia of each body about its tree centre of mass, in world
    /// orientation (`cinert`), as a 10-vector.
    pub cinert: Vec<[f64; 10]>,
    /// Motion subspace of each degree of freedom in the same frame (`cdof`).
    pub cdof: Vec<[f64; 6]>,
}

/// Why a composite-dynamics computation could not run.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CompositeError {
    /// A vector did not have the expected width.
    WidthMismatch {
        /// Which vector.
        what: &'static str,
        /// Expected width.
        expected: usize,
        /// Width supplied.
        found: usize,
    },
    /// A supplied value was not finite.
    NotFinite {
        /// Which vector.
        what: &'static str,
    },
    /// `M` had a diagonal entry at or below [`MINVAL`] during factorization, at
    /// the named degree of freedom. The example clamps and warns
    /// (`mjWARN_INERTIA`); this port reports instead, so the caller decides.
    SingularInertia {
        /// The degree of freedom whose pivot was clamped.
        dof: usize,
    },
}

impl core::fmt::Display for CompositeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::WidthMismatch {
                what,
                expected,
                found,
            } => write!(f, "{what} must have {expected} entries, found {found}"),
            Self::NotFinite { what } => write!(f, "{what} contains a non-finite value"),
            Self::SingularInertia { dof } => {
                write!(f, "mass matrix is singular at degree of freedom {dof}")
            }
        }
    }
}

impl core::error::Error for CompositeError {}

/// `mju_normalize3` of §0: returns the unit vector, or `(1, 0, 0)` when the
/// norm is below [`MINVAL`], together with the original norm.
#[must_use]
pub fn normalize3(v: [f64; 3]) -> ([f64; 3], f64) {
    let n = dot3(v, v).sqrt();
    if !n.is_finite() || n < MINVAL {
        ([1.0, 0.0, 0.0], n)
    } else {
        (scale3(v, 1.0 / n), n)
    }
}

/// `mju_inertCom` of §1.3, generalised from the example's principal-moment
/// input to a full symmetric tensor.
///
/// The example passes `inert[3]`, a body's principal moments, with `mat` the
/// rotation of its principal frame, and forms `mat diag(inert) mat'`.
/// `robot-model` stores a link's inertia as a full symmetric tensor in the link
/// frame, so this takes `inertia` (row-major 3x3, about the centre of mass) and
/// forms `mat inertia mat'`. With a diagonal `inertia` the two agree exactly;
/// the generalisation adds the products of inertia the example's compiler would
/// have rotated away. It is not a deviation from the formula, only from the
/// input format.
///
/// `dif` is `com_world - reference_point`, and `mass` the body's mass. The
/// parallel-axis terms are the example's, term for term.
#[must_use]
pub fn inert_com(inertia: [f64; 9], mat: [f64; 9], dif: [f64; 3], mass: f64) -> [f64; 10] {
    // I_world = mat * inertia * mat'
    let mut mi = [0.0; 9];
    for r in 0..3 {
        for c in 0..3 {
            mi[r * 3 + c] = (0..3).map(|k| mat[r * 3 + k] * inertia[k * 3 + c]).sum();
        }
    }
    let mut iw = [0.0; 9];
    for r in 0..3 {
        for c in 0..3 {
            iw[r * 3 + c] = (0..3).map(|k| mi[r * 3 + k] * mat[c * 3 + k]).sum();
        }
    }
    let (d0, d1, d2) = (dif[0], dif[1], dif[2]);
    [
        iw[0] + mass * (d1 * d1 + d2 * d2),
        iw[4] + mass * (d0 * d0 + d2 * d2),
        iw[8] + mass * (d0 * d0 + d1 * d1),
        iw[1] - mass * d0 * d1,
        iw[2] - mass * d0 * d2,
        iw[5] - mass * d1 * d2,
        mass * d0,
        mass * d1,
        mass * d2,
        mass,
    ]
}

/// `mju_mulInertVec` of §1.3: a 10-vector spatial inertia applied to a motion
/// vector, `f = [I omega + h x v ; m v - h x omega]`.
#[must_use]
pub fn mul_inert_vec(i: &[f64; 10], v: [f64; 6]) -> [f64; 6] {
    [
        i[0] * v[0] + i[3] * v[1] + i[4] * v[2] - i[8] * v[4] + i[7] * v[5],
        i[3] * v[0] + i[1] * v[1] + i[5] * v[2] + i[8] * v[3] - i[6] * v[5],
        i[4] * v[0] + i[5] * v[1] + i[2] * v[2] - i[7] * v[3] + i[6] * v[4],
        i[8] * v[1] - i[7] * v[2] + i[9] * v[3],
        i[6] * v[2] - i[8] * v[0] + i[9] * v[4],
        i[7] * v[0] - i[6] * v[1] + i[9] * v[5],
    ]
}

/// `mju_dofCom` of §1.3. A rotational degree of freedom about `axis` whose
/// anchor is offset from the reference point by `offset` moves the reference
/// point at `axis x offset`; a translational one does not rotate it.
#[must_use]
pub fn dof_com(axis: [f64; 3], offset: Option<[f64; 3]>) -> [f64; 6] {
    match offset {
        Some(o) => {
            let l = cross3(axis, o);
            [axis[0], axis[1], axis[2], l[0], l[1], l[2]]
        }
        None => [0.0, 0.0, 0.0, axis[0], axis[1], axis[2]],
    }
}

/// `mju_crossMotion` of §1.3: the spatial motion cross product.
#[must_use]
pub fn cross_motion(v: [f64; 6], m: [f64; 6]) -> [f64; 6] {
    [
        -v[2] * m[1] + v[1] * m[2],
        v[2] * m[0] - v[0] * m[2],
        -v[1] * m[0] + v[0] * m[1],
        -v[2] * m[4] + v[1] * m[5] + (-v[5] * m[1] + v[4] * m[2]),
        v[2] * m[3] - v[0] * m[5] + (v[5] * m[0] - v[3] * m[2]),
        -v[1] * m[3] + v[0] * m[4] + (-v[4] * m[0] + v[3] * m[1]),
    ]
}

/// `mju_crossForce` of §1.3: the spatial force cross product,
/// `[omega x torque + v x F ; omega x F]`.
#[must_use]
pub fn cross_force(v: [f64; 6], f: [f64; 6]) -> [f64; 6] {
    [
        -v[2] * f[1] + v[1] * f[2] + (-v[5] * f[4] + v[4] * f[5]),
        v[2] * f[0] - v[0] * f[2] + (v[5] * f[3] - v[3] * f[5]),
        -v[1] * f[0] + v[0] * f[1] + (-v[4] * f[3] + v[3] * f[4]),
        -v[2] * f[4] + v[1] * f[5],
        v[2] * f[3] - v[0] * f[5],
        -v[1] * f[3] + v[0] * f[4],
    ]
}

/// `mji_dot6` of §0.
#[must_use]
pub fn dot6(a: [f64; 6], b: [f64; 6]) -> f64 {
    ((a[0] * b[0] + a[2] * b[2]) + (a[1] * b[1] + a[3] * b[3])) + (a[4] * b[4] + a[5] * b[5])
}

/// The rotation of `angle` about the already-normalised `axis`
/// (`mju_axisAngle2Quat` then `mju_quat2Mat`, §2.1 `HINGE`).
fn axis_angle_rotation(axis: [f64; 3], angle: f64) -> [f64; 9] {
    if !angle.is_finite() {
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    }
    let half = angle * 0.5;
    let s = half.sin();
    rotation_from_quat(half.cos(), axis[0] * s, axis[1] * s, axis[2] * s)
}

impl CompositeModel {
    /// Boundary adapter: reduces a validated profile to plain arrays.
    ///
    /// Assumes `profile.validate()` has passed, as
    /// `robot_model::kinematics::forward_kinematics` does.
    ///
    /// Two things happen here that the rest of the module relies on:
    /// - **Every joint axis is normalised** (§0 `mju_normalize3`). The example's
    ///   compiler normalises joint axes at compile time; this project's
    ///   importer does not, and Appendix D M-02 records that a non-unit axis
    ///   makes the motion subspace disagree with the pose map. Normalising once
    ///   here makes `v = S qdot` hold by construction.
    /// - Degrees of freedom are numbered parents before children, which is what
    ///   [`DofTree`]'s prefix property needs.
    #[must_use]
    pub fn from_profile(profile: &RobotProfile) -> Self {
        // External layout: RobotProfile::actuated_joints order, exactly as
        // ArticulatedBody::from_profile assigns it.
        let mut ext_dof = Vec::new();
        let mut ext_qpos = Vec::new();
        let mut next_ext_dof = 0usize;
        let mut next_ext_qpos = 0usize;
        for j in profile.actuated_joints() {
            ext_dof.push((j.id, next_ext_dof));
            next_ext_dof += j.kind.dof_count();
            ext_qpos.push((j.id, next_ext_qpos));
            next_ext_qpos += match j.kind {
                JointKind::Fixed => 0,
                JointKind::Revolute | JointKind::Continuous | JointKind::Prismatic => 1,
                JointKind::Free => 7,
            };
        }

        let order = profile.topological_link_order();
        let mut bodies: Vec<CompositeBody> = Vec::with_capacity(order.len().saturating_sub(1));
        let mut body_index: Vec<(robot_types::ids::LinkId, usize)> = Vec::new();
        let mut next_dof = 0usize;
        let mut next_qpos = 0usize;

        for link_id in order.into_iter().skip(1) {
            let joint = profile
                .parent_joint_of(link_id)
                .expect("every non-root link has exactly one parent joint in a validated profile");
            let link = profile
                .link(link_id)
                .expect("link exists in a validated profile");
            let parent = body_index
                .iter()
                .find(|(id, _)| *id == joint.parent)
                .map(|(_, index)| *index);
            let index = bodies.len();
            let dof_num = joint.kind.dof_count();
            let qpos_num = match joint.kind {
                JointKind::Fixed => 0,
                JointKind::Revolute | JointKind::Continuous | JointKind::Prismatic => 1,
                JointKind::Free => 7,
            };
            // Appendix D M-02: the unit axis, from the one accessor every
            // consumer is required to use.
            let u = joint.unit_axis();
            let axis = [u.x, u.y, u.z];
            let q = joint.origin.rotation;
            let t = joint.origin.translation;
            let props = &link.mass;
            let com = props.center_of_mass;
            let i = &props.inertia;
            let rootid = parent.map_or(index, |p| bodies[p].rootid);
            bodies.push(CompositeBody {
                kind: joint.kind,
                axis,
                origin_rot: rotation_from_quat(q.w, q.x, q.y, q.z),
                origin_trans: [t.x, t.y, t.z],
                parent,
                rootid,
                dof_adr: next_dof,
                dof_num,
                qpos_adr: next_qpos,
                qpos_num,
                ext_dof_adr: ext_dof
                    .iter()
                    .find(|(id, _)| *id == joint.id)
                    .map_or(0, |(_, a)| *a),
                ext_qpos_adr: ext_qpos
                    .iter()
                    .find(|(id, _)| *id == joint.id)
                    .map_or(0, |(_, a)| *a),
                mass: props.mass.value(),
                com: [com.x, com.y, com.z],
                inertia: [
                    i.ixx, i.ixy, i.ixz, i.ixy, i.iyy, i.iyz, i.ixz, i.iyz, i.izz,
                ],
            });
            next_dof += dof_num;
            next_qpos += qpos_num;
            body_index.push((link_id, index));
        }

        let g = profile.gravity.acceleration();
        let tree = build_dof_tree(&bodies, next_dof);
        let mut dof_ext_of_int = vec![0usize; next_dof];
        let mut qpos_ext_of_int = vec![0usize; next_qpos];
        for body in &bodies {
            for k in 0..body.dof_num {
                dof_ext_of_int[body.dof_adr + k] = body.ext_dof_adr + k;
            }
            for k in 0..body.qpos_num {
                qpos_ext_of_int[body.qpos_adr + k] = body.ext_qpos_adr + k;
            }
        }
        let entities = vec![EntitySpan {
            body_adr: 0,
            body_num: bodies.len(),
            q_adr: 0,
            q_num: next_qpos,
            v_adr: 0,
            v_num: next_dof,
        }];
        Self {
            bodies,
            tree,
            nq: next_qpos,
            gravity: [g.x, g.y, g.z],
            dof_ext_of_int,
            qpos_ext_of_int,
            entities,
        }
    }

    /// Builds one model holding several entities, in the given order.
    ///
    /// `SPECS.md` Section 9.8.1 item 5 (`TODO(ME-05)`) requires an
    /// entity-indexed state, and `specs/13-multi-entity-worlds.md` item 1 of
    /// "Done when" requires that a one-entity scene still compile to the model
    /// the single-entity path produces. Both are satisfied the same way: this
    /// function compiles each profile with [`Self::from_profile`], unchanged,
    /// and appends the results. One profile therefore goes through exactly the
    /// code it went through before, and `from_profiles(&[p])` is
    /// `from_profile(p)` in every field.
    ///
    /// Appending is index arithmetic and nothing else: the second tree's body
    /// indices, `parent`, `rootid`, `dof_adr`, `qpos_adr`, `ext_dof_adr` and
    /// `ext_qpos_adr` shift past the first's, and [`build_dof_tree`] is re-run
    /// over the result. That this suffices is the first half of Appendix B
    /// S-12 and it is measured, not assumed: the module's own tests show the
    /// position stage, `crb` (`M` is exactly block diagonal), the
    /// factorization, `rne`, `com_vel`, `forward_dynamics`, `integrate_pos`
    /// and `kinetic_energy` agreeing bit-for-bit with the per-entity results,
    /// on a three-link chain, two free bodies and two floating-base G1s.
    ///
    /// A placement is **not** applied here. Per `specs/13` item 3 of 13.1 the
    /// compiled bodies are placement-independent and an entity's root
    /// placement enters as its root body's initial `q`, inside that entity's
    /// own span.
    ///
    /// # Panics
    ///
    /// If `profiles` is empty, or if two profiles declare different gravity:
    /// one model has one gravity vector, and silently taking the first
    /// profile's would make an entity fall at a rate its own description does
    /// not state. A caller composing a scene is expected to have refused both
    /// cases by name already (`robot_model::scene`).
    #[must_use]
    pub fn from_profiles(profiles: &[&RobotProfile]) -> Self {
        assert!(
            !profiles.is_empty(),
            "a composition declares at least one entity"
        );
        let mut model = Self::from_profile(profiles[0]);
        for profile in &profiles[1..] {
            let next = Self::from_profile(profile);
            assert!(
                model.gravity == next.gravity,
                "entities of one scene share one gravity vector"
            );
            model.append(&next);
        }
        model
    }

    /// Appends `other`'s tree, shifting every index past this model's own.
    fn append(&mut self, other: &Self) {
        let body_shift = self.bodies.len();
        let v_shift = self.nv();
        let q_shift = self.nq;
        self.bodies.reserve(other.bodies.len());
        for body in &other.bodies {
            let mut moved = body.clone();
            moved.parent = body.parent.map(|p| p + body_shift);
            moved.rootid = body.rootid + body_shift;
            moved.dof_adr += v_shift;
            moved.qpos_adr += q_shift;
            // The external layout is partitioned per entity as well, so an
            // entity's external span is contiguous for the same reason its
            // internal one is.
            moved.ext_dof_adr += v_shift;
            moved.ext_qpos_adr += q_shift;
            self.bodies.push(moved);
        }
        let nv = v_shift + other.nv();
        self.nq = q_shift + other.nq;
        self.tree = build_dof_tree(&self.bodies, nv);
        self.dof_ext_of_int = vec![0; nv];
        self.qpos_ext_of_int = vec![0; self.nq];
        for body in &self.bodies {
            for k in 0..body.dof_num {
                self.dof_ext_of_int[body.dof_adr + k] = body.ext_dof_adr + k;
            }
            for k in 0..body.qpos_num {
                self.qpos_ext_of_int[body.qpos_adr + k] = body.ext_qpos_adr + k;
            }
        }
        for span in &other.entities {
            self.entities.push(EntitySpan {
                body_adr: span.body_adr + body_shift,
                body_num: span.body_num,
                q_adr: span.q_adr + q_shift,
                q_num: span.q_num,
                v_adr: span.v_adr + v_shift,
                v_num: span.v_num,
            });
        }
    }

    /// Number of entities. One for a model compiled from a single profile.
    #[must_use]
    pub fn entity_count(&self) -> usize {
        self.entities.len()
    }

    /// The span of entity `entity`, or `None` if the model has no such entity.
    #[must_use]
    pub fn entity(&self, entity: usize) -> Option<&EntitySpan> {
        self.entities.get(entity)
    }

    /// Which entity owns `body`, or `None` for a body index out of range.
    ///
    /// A linear scan over entities, which is what keeps the lookup allocation
    /// free and map free; a scene holds a handful of entities, not a
    /// population of them.
    #[must_use]
    pub fn entity_of_body(&self, body: usize) -> Option<usize> {
        self.entities.iter().position(|s| s.holds_body(body))
    }

    /// Which entity owns internal degree of freedom `dof`, or `None` when the
    /// index is out of range.
    #[must_use]
    pub fn entity_of_dof(&self, dof: usize) -> Option<usize> {
        self.entities.iter().position(|s| s.holds_dof(dof))
    }

    /// The slice of a full-width position vector that belongs to `entity`.
    ///
    /// This is the entity-indexed accessor 13.1 item 2 of
    /// `specs/13-multi-entity-worlds.md` requires, in its simplest form: the
    /// caller keeps one `q` and reads one entity's part of it.
    #[must_use]
    pub fn entity_q<'a>(&self, entity: usize, q: &'a [f64]) -> Option<&'a [f64]> {
        let span = self.entity(entity)?;
        q.get(span.q_adr..span.q_adr + span.q_num)
    }

    /// The slice of a full-width velocity vector that belongs to `entity`.
    #[must_use]
    pub fn entity_qd<'a>(&self, entity: usize, qd: &'a [f64]) -> Option<&'a [f64]> {
        let span = self.entity(entity)?;
        qd.get(span.v_adr..span.v_adr + span.v_num)
    }

    /// Number of degrees of freedom.
    #[must_use]
    pub fn nv(&self) -> usize {
        self.tree.nv
    }

    /// Whether the two orderings coincide, so that no conversion is needed.
    /// True for any profile whose joints are authored parents before children.
    #[must_use]
    pub fn ordering_is_identity(&self) -> bool {
        self.dof_ext_of_int.iter().enumerate().all(|(i, e)| i == *e)
            && self
                .qpos_ext_of_int
                .iter()
                .enumerate()
                .all(|(i, e)| i == *e)
    }

    /// Reorders an external-layout velocity, acceleration or force vector into
    /// internal order.
    ///
    /// # Errors
    ///
    /// [`CompositeError::WidthMismatch`] if `external` is not `nv` wide.
    pub fn dof_to_internal(&self, external: &[f64]) -> Result<Vec<f64>, CompositeError> {
        permute(external, &self.dof_ext_of_int, "qd", true)
    }

    /// Reorders an internal-layout degree-of-freedom vector into external
    /// order.
    ///
    /// # Errors
    ///
    /// [`CompositeError::WidthMismatch`] if `internal` is not `nv` wide.
    pub fn dof_to_external(&self, internal: &[f64]) -> Result<Vec<f64>, CompositeError> {
        permute(internal, &self.dof_ext_of_int, "qd", false)
    }

    /// Reorders an external-layout position vector into internal order.
    ///
    /// # Errors
    ///
    /// [`CompositeError::WidthMismatch`] if `external` is not `nq` wide.
    pub fn qpos_to_internal(&self, external: &[f64]) -> Result<Vec<f64>, CompositeError> {
        permute(external, &self.qpos_ext_of_int, "q", true)
    }

    /// Reorders an internal-layout position vector into external order.
    ///
    /// # Errors
    ///
    /// [`CompositeError::WidthMismatch`] if `internal` is not `nq` wide.
    pub fn qpos_to_external(&self, internal: &[f64]) -> Result<Vec<f64>, CompositeError> {
        permute(internal, &self.qpos_ext_of_int, "q", false)
    }
}

/// Gathers (`gather = true`: `out[i] = v[map[i]]`) or scatters
/// (`out[map[i]] = v[i]`) through a permutation.
fn permute(
    v: &[f64],
    map: &[usize],
    what: &'static str,
    gather: bool,
) -> Result<Vec<f64>, CompositeError> {
    if v.len() != map.len() {
        return Err(CompositeError::WidthMismatch {
            what,
            expected: map.len(),
            found: v.len(),
        });
    }
    let mut out = vec![0.0; v.len()];
    for (i, &e) in map.iter().enumerate() {
        if gather {
            out[i] = v[e];
        } else {
            out[e] = v[i];
        }
    }
    Ok(out)
}

/// Builds the degree-of-freedom tree and the `M` sparsity pattern (§2.9).
fn build_dof_tree(bodies: &[CompositeBody], nv: usize) -> DofTree {
    let mut dof_parentid = vec![-1isize; nv];
    let mut dof_bodyid = vec![0usize; nv];

    // The last degree of freedom of the closest ancestor body that has any.
    let mut last_dof_of: Vec<isize> = vec![-1; bodies.len()];
    for (b, body) in bodies.iter().enumerate() {
        let inherited = body.parent.map_or(-1, |p| last_dof_of[p]);
        for k in 0..body.dof_num {
            let i = body.dof_adr + k;
            dof_bodyid[i] = b;
            // Within one joint the degrees of freedom chain to each other, so a
            // free joint's six form a path, matching the example's depth-first
            // numbering.
            dof_parentid[i] = if k == 0 { inherited } else { (i - 1) as isize };
        }
        last_dof_of[b] = if body.dof_num > 0 {
            (body.dof_adr + body.dof_num - 1) as isize
        } else {
            inherited
        };
    }

    let mut rownnz = vec![0usize; nv];
    let mut rowadr = vec![0usize; nv];
    let mut colind = Vec::new();
    for i in 0..nv {
        rowadr[i] = colind.len();
        // Ancestors of i, ascending, then i. Collected by walking up and
        // reversing, which yields ascending order because dof_parentid < index.
        let mut chain = Vec::new();
        let mut j = dof_parentid[i];
        while j >= 0 {
            chain.push(j as usize);
            j = dof_parentid[j as usize];
        }
        chain.reverse();
        rownnz[i] = chain.len() + 1;
        colind.extend(chain);
        colind.push(i);
    }
    let nc = colind.len();
    DofTree {
        nv,
        dof_parentid,
        dof_bodyid,
        rownnz,
        rowadr,
        colind,
        nc,
    }
}

/// The pose a body's joint contributes relative to its parent's frame, and the
/// joint's anchor and axis in that same parent frame (§2.1).
fn joint_local(body: &CompositeBody, q: &[f64]) -> ([f64; 9], [f64; 3]) {
    let value = if body.qpos_num >= 1 {
        q[body.qpos_adr]
    } else {
        0.0
    };
    let (rot, trans) = match body.kind {
        JointKind::Fixed => ([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [0.0; 3]),
        JointKind::Revolute | JointKind::Continuous => {
            (axis_angle_rotation(body.axis, value), [0.0; 3])
        }
        // The axis is already unit, so the shift is the axis times the value.
        JointKind::Prismatic => (
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            scale3(body.axis, value),
        ),
        JointKind::Free => {
            let s = &q[body.qpos_adr..body.qpos_adr + 7];
            let n = (s[3] * s[3] + s[4] * s[4] + s[5] * s[5] + s[6] * s[6]).sqrt();
            let rot = if n.is_finite() && n >= MINVAL {
                rotation_from_quat(s[3] / n, s[4] / n, s[5] / n, s[6] / n)
            } else {
                [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            };
            (rot, [s[0], s[1], s[2]])
        }
    };
    (
        mat3_mul(body.origin_rot, rot),
        add3(mat3_mul_vec(body.origin_rot, trans), body.origin_trans),
    )
}

/// The position stage: body poses, inertial frames, tree centres of mass,
/// `cinert` and `cdof` (§2.1, §2.2, §2.3).
///
/// # Errors
///
/// [`CompositeError::WidthMismatch`] if `q` is not [`CompositeModel::nq`] wide,
/// [`CompositeError::NotFinite`] if it holds a non-finite value.
pub fn position(model: &CompositeModel, q: &[f64]) -> Result<Position, CompositeError> {
    if q.len() != model.nq {
        return Err(CompositeError::WidthMismatch {
            what: "q",
            expected: model.nq,
            found: q.len(),
        });
    }
    if q.iter().any(|x| !x.is_finite()) {
        return Err(CompositeError::NotFinite { what: "q" });
    }
    let n = model.bodies.len();
    let mut xmat = Vec::with_capacity(n);
    let mut xpos = Vec::with_capacity(n);
    let mut xanchor = Vec::with_capacity(n);
    let mut xaxis = Vec::with_capacity(n);

    // §2.1: body poses, parents before children.
    for body in &model.bodies {
        let (lrot, ltrans) = joint_local(body, q);
        let (prot, ppos) = match body.parent {
            Some(p) => (xmat[p], xpos[p]),
            None => ([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [0.0; 3]),
        };
        let world_rot = mat3_mul(prot, lrot);
        let world_pos = add3(mat3_mul_vec(prot, ltrans), ppos);
        xmat.push(world_rot);
        xpos.push(world_pos);
        // §2.1. For a `Free` joint the anchor is the body's own world position
        // ("xanchor[j] = xpos"), because the joint's reference point travels
        // with the body. For every other kind it is the joint origin carried
        // into world by the parent alone: a hinge rotates about a point that
        // does not move, and a slide's `cdof` is `[0; axis]`, which uses no
        // offset at all.
        //
        // Getting this wrong is not subtle in its effect. With the anchor held
        // at the parent's frame, a displaced free body acquires an offset equal
        // to its own displacement, the rotational `cdof` pick up a spurious
        // `axis x offset` lever arm, and a force-free spinning body diverges
        // instead of travelling in a straight line.
        xanchor.push(match body.kind {
            JointKind::Free => world_pos,
            _ => add3(mat3_mul_vec(prot, body.origin_trans), ppos),
        });
        // The axis is the declared axis carried into world through the parent
        // and the joint origin's own rotation, the frame it is declared in. A
        // `Free` joint has no single axis; its rotational subspace uses the
        // body frame axes directly (§2.3).
        let axis_frame = mat3_mul(prot, body.origin_rot);
        xaxis.push(mat3_mul_vec(axis_frame, body.axis));
    }

    // §2.2: inertial frames. robot-model keeps a link's inertia in the link
    // frame, so ximat is xmat and xipos is the centre of mass carried to world.
    let mut xipos = Vec::with_capacity(n);
    let ximat = xmat.clone();
    for (i, body) in model.bodies.iter().enumerate() {
        xipos.push(add3(mat3_mul_vec(xmat[i], body.com), xpos[i]));
    }

    // §2.3: subtree centre of mass, accumulated backwards then divided.
    let mut acc = vec![[0.0; 3]; n];
    let mut submass = vec![0.0; n];
    for (i, body) in model.bodies.iter().enumerate() {
        acc[i] = scale3(xipos[i], body.mass);
        submass[i] = body.mass;
    }
    for i in (0..n).rev() {
        if let Some(p) = model.bodies[i].parent {
            acc[p] = add3(acc[p], acc[i]);
            submass[p] += submass[i];
        }
    }
    let mut tree_com = vec![[0.0; 3]; n];
    for i in 0..n {
        tree_com[i] = if submass[i] < MINVAL {
            xipos[i]
        } else {
            scale3(acc[i], 1.0 / submass[i])
        };
    }
    // One reference point per tree: every body uses its root's value.
    let mut subtree_com = vec![[0.0; 3]; n];
    for i in 0..n {
        subtree_com[i] = tree_com[model.bodies[i].rootid];
    }

    // §2.3: cinert and cdof about that reference point, in world orientation.
    let mut cinert = Vec::with_capacity(n);
    for (i, body) in model.bodies.iter().enumerate() {
        let dif = sub3(xipos[i], subtree_com[i]);
        cinert.push(inert_com(body.inertia, ximat[i], dif, body.mass));
    }

    let mut cdof = vec![[0.0; 6]; model.tree.nv];
    for (i, body) in model.bodies.iter().enumerate() {
        if body.dof_num == 0 {
            continue;
        }
        let offset = sub3(subtree_com[i], xanchor[i]);
        let adr = body.dof_adr;
        match body.kind {
            JointKind::Fixed => {}
            JointKind::Revolute | JointKind::Continuous => {
                cdof[adr] = dof_com(xaxis[i], Some(offset));
            }
            JointKind::Prismatic => {
                cdof[adr] = dof_com(xaxis[i], None);
            }
            JointKind::Free => {
                // §2.3 FREE: three unit world translations first, then the
                // three rotational degrees of freedom as a ball joint about the
                // body's own frame axes. This is the ordering and the frame
                // Appendix D M-01 records the previous implementation as
                // contradicting.
                cdof[adr] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
                cdof[adr + 1] = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
                cdof[adr + 2] = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
                for k in 0..3 {
                    // Column k of xmat: the k-th body axis in world.
                    let axis = [xmat[i][k], xmat[i][3 + k], xmat[i][6 + k]];
                    cdof[adr + 3 + k] = dof_com(axis, Some(offset));
                }
            }
        }
    }

    Ok(Position {
        xmat,
        xpos,
        xipos,
        ximat,
        xanchor,
        xaxis,
        subtree_com,
        cinert,
        cdof,
    })
}

/// Composite-rigid-body mass matrix (§2.9 `mj_crb` and `mj_makeM`).
///
/// Returns `M` in the compressed sparse row pattern of [`DofTree`]:
/// `M_ij = cdof_j . (I^c_{body(i)} cdof_i)` for every `j` that is an ancestor
/// of, or equal to, `i`, with `I^c` the composite inertia of the subtree rooted
/// at `body(i)`.
///
/// The diagonal seed is zero because this project has no armature; the example
/// seeds it with `dof_armature[i] + mj_actuatorArmature(...)`. That is the only
/// term missing, and it enters additively at the marked line.
#[must_use]
pub fn crb(model: &CompositeModel, pos: &Position) -> Vec<f64> {
    let n = model.bodies.len();
    // Composite inertia: cinert accumulated from the leaves.
    let mut crb_inert = pos.cinert.clone();
    for i in (0..n).rev() {
        if let Some(p) = model.bodies[i].parent {
            let add = crb_inert[i];
            for (dst, src) in crb_inert[p].iter_mut().zip(&add) {
                *dst += *src;
            }
        }
    }

    let tree = &model.tree;
    let mut m = vec![0.0; tree.nc];
    for i in 0..tree.nv {
        let mut adr = tree.diag_adr(i);
        // Armature would be seeded here: m[adr] = armature[i] + ...
        let buf = mul_inert_vec(&crb_inert[tree.dof_bodyid[i]], pos.cdof[i]);
        let mut j = i as isize;
        while j >= 0 {
            m[adr] += dot6(pos.cdof[j as usize], buf);
            if adr == tree.rowadr[i] {
                break;
            }
            adr -= 1;
            j = tree.dof_parentid[j as usize];
        }
    }
    m
}

/// The `L' D L` factorization of `M` over the degree-of-freedom tree
/// (§2.10 `mj_factorM`).
///
/// Returns `(ld, diag_inv)`: `ld` holds `D` on the diagonal and the unit
/// lower-triangular `L` off it, in the same pattern as `m`; `diag_inv[i]` is
/// `1 / D_i`.
///
/// The example clamps a diagonal below [`MINVAL`] to [`MINVAL`] and raises
/// `mjWARN_INERTIA`. This port reports [`CompositeError::SingularInertia`]
/// instead, naming the degree of freedom, so a caller can decide rather than
/// silently continuing on a clamped pivot. That is the same choice
/// `crate::integrators::implicit_damping_euler_step` already makes.
///
/// # Errors
///
/// [`CompositeError::SingularInertia`] when a pivot is at or below [`MINVAL`]
/// or is not finite.
pub fn factor_m(tree: &DofTree, m: &[f64]) -> Result<(Vec<f64>, Vec<f64>), CompositeError> {
    let mut mat = m.to_vec();
    let mut diag_inv = vec![0.0; tree.nv];
    for k in (0..tree.nv).rev() {
        let start = tree.rowadr[k];
        let end = tree.diag_adr(k);
        if !mat[end].is_finite() || mat[end] < MINVAL {
            return Err(CompositeError::SingularInertia { dof: k });
        }
        let inv_d = 1.0 / mat[end];
        diag_inv[k] = inv_d;
        // Prefix update: row i is an ancestor of k, so row i's columns are the
        // first rownnz[i] columns of row k.
        let mut adr = end;
        while adr > start {
            adr -= 1;
            let i = tree.colind[adr];
            let factor = mat[adr] * inv_d;
            if factor == 0.0 {
                continue;
            }
            let ri = tree.rowadr[i];
            let ni = tree.rownnz[i];
            // Row i ends before row k begins, because i < k and rows are laid
            // out in index order, so the two ranges never overlap.
            let (left, right) = mat.split_at_mut(start);
            for (dst, src) in left[ri..ri + ni].iter_mut().zip(&right[..ni]) {
                *dst -= *src * factor;
            }
        }
        for value in &mut mat[start..end] {
            *value *= inv_d;
        }
    }
    Ok((mat, diag_inv))
}

/// In-place `x <- M^-1 x` by back-substitution (§2.11 `mj_solveLD`).
///
/// `ld` and `diag_inv` come from [`factor_m`].
pub fn solve_ld(tree: &DofTree, ld: &[f64], diag_inv: &[f64], x: &mut [f64]) {
    // x <- L^-T x
    for i in (0..tree.nv).rev() {
        if tree.rownnz[i] == 1 {
            continue;
        }
        let xi = x[i];
        if xi != 0.0 {
            let start = tree.rowadr[i];
            let end = tree.diag_adr(i);
            for (&col, &l) in tree.colind[start..end].iter().zip(&ld[start..end]) {
                x[col] -= l * xi;
            }
        }
    }
    // x <- D^-1 x
    for i in 0..tree.nv {
        x[i] *= diag_inv[i];
    }
    // x <- L^-1 x
    for i in 0..tree.nv {
        if tree.rownnz[i] == 1 {
            continue;
        }
        let start = tree.rowadr[i];
        let end = tree.diag_adr(i);
        let mut sum = 0.0;
        for (&col, &l) in tree.colind[start..end].iter().zip(&ld[start..end]) {
            sum += l * x[col];
        }
        x[i] -= sum;
    }
}

/// `res = M vec` for the symmetric sparse `M` (§2.11 `mj_mulM`).
#[must_use]
pub fn mul_m(tree: &DofTree, m: &[f64], vec: &[f64]) -> Vec<f64> {
    let mut res = vec![0.0; tree.nv];
    for i in 0..tree.nv {
        let diag = tree.diag_adr(i);
        res[i] += m[diag] * vec[i];
        let start = tree.rowadr[i];
        for (&j, &value) in tree.colind[start..diag].iter().zip(&m[start..diag]) {
            res[i] += value * vec[j];
            res[j] += value * vec[i];
        }
    }
    res
}

/// `M` as a dense row-major `nv x nv` matrix (§2.11 `mj_fullM`), for callers
/// that need one — the implicit integrator of [`crate::integrators`] takes a
/// dense `M`, and Appendix D M-18 records that nothing produced one before.
#[must_use]
pub fn full_m(tree: &DofTree, m: &[f64]) -> Vec<f64> {
    let nv = tree.nv;
    let mut out = vec![0.0; nv * nv];
    for i in 0..nv {
        let start = tree.rowadr[i];
        let end = tree.diag_adr(i) + 1;
        for (&j, &value) in tree.colind[start..end].iter().zip(&m[start..end]) {
            out[i * nv + j] = value;
            out[j * nv + i] = value;
        }
    }
    out
}

/// Body spatial velocities and the time derivative of the motion subspace,
/// both in the composite frame: the output of [`com_vel`].
pub type ComVel = (Vec<[f64; 6]>, Vec<[f64; 6]>);

/// The velocity stage: `cvel` and `cdof_dot` (§3.1 `mj_comVel`).
///
/// # Errors
///
/// [`CompositeError::WidthMismatch`] or [`CompositeError::NotFinite`] on a bad
/// `qd`.
pub fn com_vel(
    model: &CompositeModel,
    pos: &Position,
    qd: &[f64],
) -> Result<ComVel, CompositeError> {
    let nv = model.tree.nv;
    if qd.len() != nv {
        return Err(CompositeError::WidthMismatch {
            what: "qd",
            expected: nv,
            found: qd.len(),
        });
    }
    if qd.iter().any(|x| !x.is_finite()) {
        return Err(CompositeError::NotFinite { what: "qd" });
    }
    let n = model.bodies.len();
    let mut cvel = vec![[0.0; 6]; n];
    let mut cdof_dot = vec![[0.0; 6]; nv];

    for (i, body) in model.bodies.iter().enumerate() {
        let mut v = body.parent.map_or([0.0; 6], |p| cvel[p]);
        let adr = body.dof_adr;
        match body.kind {
            JointKind::Fixed => {}
            JointKind::Free => {
                // Translation first: cdof_dot is zero for the three world
                // translations, and the velocity they add is seen by the
                // rotational degrees of freedom that follow (§3.1).
                for k in 0..3 {
                    let s = qd[adr + k];
                    if s != 0.0 {
                        for (dst, src) in v.iter_mut().zip(&pos.cdof[adr + k]) {
                            *dst += *src * s;
                        }
                    }
                }
                // Then the ball block, whose cdof_dot uses the velocity before
                // the ball's own contribution.
                for k in 0..3 {
                    cdof_dot[adr + 3 + k] = cross_motion(v, pos.cdof[adr + 3 + k]);
                }
                for k in 0..3 {
                    let s = qd[adr + 3 + k];
                    if s != 0.0 {
                        for (dst, src) in v.iter_mut().zip(&pos.cdof[adr + 3 + k]) {
                            *dst += *src * s;
                        }
                    }
                }
            }
            JointKind::Revolute | JointKind::Continuous | JointKind::Prismatic => {
                cdof_dot[adr] = cross_motion(v, pos.cdof[adr]);
                let s = qd[adr];
                if s != 0.0 {
                    for (dst, src) in v.iter_mut().zip(&pos.cdof[adr]) {
                        *dst += *src * s;
                    }
                }
            }
        }
        cvel[i] = v;
    }
    Ok((cvel, cdof_dot))
}

/// Recursive Newton-Euler in the composite frame (§3.3 `mj_rne`).
///
/// With `qdd = None` the result is the bias force `qfrc_bias`: Coriolis,
/// centrifugal and gravity. With `qdd = Some(..)` it is the full inverse
/// dynamics, `M qdd + bias`.
///
/// Gravity enters as a fictitious base acceleration `cacc[0] = [0; -g]`, the
/// same trick [`crate::articulated::ArticulatedBody::inverse_dynamics`] uses in
/// the local frame.
///
/// # Errors
///
/// [`CompositeError::WidthMismatch`] or [`CompositeError::NotFinite`] on a bad
/// `qd` or `qdd`.
pub fn rne(
    model: &CompositeModel,
    pos: &Position,
    qd: &[f64],
    qdd: Option<&[f64]>,
) -> Result<Vec<f64>, CompositeError> {
    let nv = model.tree.nv;
    if let Some(a) = qdd {
        if a.len() != nv {
            return Err(CompositeError::WidthMismatch {
                what: "qdd",
                expected: nv,
                found: a.len(),
            });
        }
        if a.iter().any(|x| !x.is_finite()) {
            return Err(CompositeError::NotFinite { what: "qdd" });
        }
    }
    let (cvel, cdof_dot) = com_vel(model, pos, qd)?;
    let n = model.bodies.len();
    let g = model.gravity;
    let base_acc = [0.0, 0.0, 0.0, -g[0], -g[1], -g[2]];

    let mut cacc = vec![[0.0; 6]; n];
    let mut f = vec![[0.0; 6]; n];
    for (i, body) in model.bodies.iter().enumerate() {
        let mut a = body.parent.map_or(base_acc, |p| cacc[p]);
        let adr = body.dof_adr;
        for k in 0..body.dof_num {
            let s = qd[adr + k];
            if s != 0.0 {
                for (dst, src) in a.iter_mut().zip(&cdof_dot[adr + k]) {
                    *dst += *src * s;
                }
            }
        }
        if let Some(acc) = qdd {
            for k in 0..body.dof_num {
                let s = acc[adr + k];
                if s != 0.0 {
                    for (dst, src) in a.iter_mut().zip(&pos.cdof[adr + k]) {
                        *dst += *src * s;
                    }
                }
            }
        }
        cacc[i] = a;
        let mut fi = mul_inert_vec(&pos.cinert[i], a);
        let momentum = mul_inert_vec(&pos.cinert[i], cvel[i]);
        let coriolis = cross_force(cvel[i], momentum);
        for (dst, src) in fi.iter_mut().zip(&coriolis) {
            *dst += *src;
        }
        f[i] = fi;
    }
    for i in (0..n).rev() {
        if let Some(p) = model.bodies[i].parent {
            let add = f[i];
            for (dst, src) in f[p].iter_mut().zip(&add) {
                *dst += *src;
            }
        }
    }
    let tree = &model.tree;
    let mut out = vec![0.0; nv];
    for i in 0..nv {
        out[i] = dot6(pos.cdof[i], f[tree.dof_bodyid[i]]);
    }
    Ok(out)
}

/// The exact diagonal of `M^-1`, one entry per degree of freedom.
///
/// This replaces the `nv`-forward-dynamics-passes construction Appendix D M-24
/// records: one [`crb`] plus one [`factor_m`] plus `nv` back-substitutions,
/// instead of `nv` full articulated-body passes.
///
/// # Errors
///
/// [`CompositeError::SingularInertia`] if `M` cannot be factorised.
pub fn inverse_inertia_diagonal(
    model: &CompositeModel,
    pos: &Position,
) -> Result<Vec<f64>, CompositeError> {
    let tree = &model.tree;
    let m = crb(model, pos);
    let (ld, diag_inv) = factor_m(tree, &m)?;
    let mut out = vec![0.0; tree.nv];
    let mut e = vec![0.0; tree.nv];
    for j in 0..tree.nv {
        e.iter_mut().for_each(|v| *v = 0.0);
        e[j] = 1.0;
        solve_ld(tree, &ld, &diag_inv, &mut e);
        out[j] = e[j];
    }
    Ok(out)
}

/// Forward dynamics: `qacc = M^-1 (tau - qfrc_bias)` (§5 `mj_forward`, §8.3).
///
/// This is the example's own execution path and it is **not** the
/// articulated-body algorithm. The example forms `M`, factorises it and solves;
/// it has no `mj_aba`. Two consequences matter here.
///
/// First, it is the reason a `Free` joint can carry the example's velocity
/// convention at all. A world-frame linear motion subspace is
/// configuration-dependent, so the articulated-body recursion would need the
/// `Sdot qdot` term its `v x S qdot` bias has no place for. Forming `M` sidesteps
/// that: the configuration dependence lives in `cdof` and `cdof_dot`, which
/// [`position`] and [`com_vel`] compute explicitly.
///
/// Second, `tau` here is a generalized force over all degrees of freedom and
/// already includes any constraint or contact force, exactly as the example's
/// `qfrc_smooth + qfrc_constraint` does.
///
/// # Errors
///
/// [`CompositeError::WidthMismatch`] or [`CompositeError::NotFinite`] on a bad
/// input, [`CompositeError::SingularInertia`] if `M` cannot be factorised.
pub fn forward_dynamics(
    model: &CompositeModel,
    pos: &Position,
    qd: &[f64],
    tau: &[f64],
) -> Result<Vec<f64>, CompositeError> {
    let nv = model.tree.nv;
    if tau.len() != nv {
        return Err(CompositeError::WidthMismatch {
            what: "tau",
            expected: nv,
            found: tau.len(),
        });
    }
    if tau.iter().any(|x| !x.is_finite()) {
        return Err(CompositeError::NotFinite { what: "tau" });
    }
    let bias = rne(model, pos, qd, None)?;
    let m = crb(model, pos);
    let (ld, diag_inv) = factor_m(&model.tree, &m)?;
    let mut qacc: Vec<f64> = tau.iter().zip(&bias).map(|(t, b)| t - b).collect();
    solve_ld(&model.tree, &ld, &diag_inv, &mut qacc);
    Ok(qacc)
}

/// `mju_quatIntegrate(quat, vel, scale)` of §8.3: rotates `quat` by the
/// body-frame angular velocity `vel` over `scale`.
///
/// This is an exact axis-angle (exponential-map) update, not the first-order
/// `q + dt/2 q omega` step. The example's order of operations is reproduced
/// exactly, because it is load-bearing: `quat` is normalised **before** the
/// multiplication and deliberately **not** after it.
#[must_use]
pub fn quat_integrate(quat: [f64; 4], vel: [f64; 3], scale: f64) -> [f64; 4] {
    let (axis, norm) = normalize3(vel);
    let angle = scale * norm;
    // axisAngle2Quat: angle == 0 gives the identity.
    let qrot = if angle == 0.0 {
        [1.0, 0.0, 0.0, 0.0]
    } else {
        let half = angle * 0.5;
        let s = half.sin();
        [half.cos(), axis[0] * s, axis[1] * s, axis[2] * s]
    };
    // normalize4: fall back on a degenerate quaternion, and skip the rescale
    // when it is already unit to within MINVAL.
    let n = (quat[0] * quat[0] + quat[1] * quat[1] + quat[2] * quat[2] + quat[3] * quat[3]).sqrt();
    let q = if !n.is_finite() || n < MINVAL {
        [1.0, 0.0, 0.0, 0.0]
    } else if (n - 1.0).abs() > MINVAL {
        [quat[0] / n, quat[1] / n, quat[2] / n, quat[3] / n]
    } else {
        quat
    };
    mul_quat(q, qrot)
}

/// Hamilton product `a (x) b`, `[w, x, y, z]` ordering (§1.2 `mju_mulQuat`).
#[must_use]
pub fn mul_quat(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] + a[2] * b[0] + a[3] * b[1] - a[1] * b[3],
        a[0] * b[3] + a[3] * b[0] + a[1] * b[2] - a[2] * b[1],
    ]
}

/// `mj_integratePosInd` of §8.3: advances `q` by `dt` using the velocity `v`.
///
/// Per joint kind:
/// - `Free`: `q[0:3] += dt * v[0:3]` — a plain world-frame translation,
///   because the example's free-joint linear velocity **is** world-frame. Then
///   the quaternion by [`quat_integrate`] with `v[3:6]`, the body-frame angular
///   velocity.
/// - single-axis: `q += dt * v`.
///
/// Both `q` and `v` are in internal order.
///
/// # Errors
///
/// [`CompositeError::WidthMismatch`] or [`CompositeError::NotFinite`] on a bad
/// input.
pub fn integrate_pos(
    model: &CompositeModel,
    q: &mut [f64],
    v: &[f64],
    dt: f64,
) -> Result<(), CompositeError> {
    if q.len() != model.nq {
        return Err(CompositeError::WidthMismatch {
            what: "q",
            expected: model.nq,
            found: q.len(),
        });
    }
    if v.len() != model.tree.nv {
        return Err(CompositeError::WidthMismatch {
            what: "qd",
            expected: model.tree.nv,
            found: v.len(),
        });
    }
    if !dt.is_finite() {
        return Err(CompositeError::NotFinite { what: "dt" });
    }
    for body in &model.bodies {
        let (pa, va) = (body.qpos_adr, body.dof_adr);
        match body.kind {
            JointKind::Fixed => {}
            JointKind::Revolute | JointKind::Continuous | JointKind::Prismatic => {
                q[pa] += dt * v[va];
            }
            JointKind::Free => {
                for k in 0..3 {
                    q[pa + k] += dt * v[va + k];
                }
                let updated = quat_integrate(
                    [q[pa + 3], q[pa + 4], q[pa + 5], q[pa + 6]],
                    [v[va + 3], v[va + 4], v[va + 5]],
                    dt,
                );
                q[pa + 3..pa + 7].copy_from_slice(&updated);
            }
        }
    }
    Ok(())
}

/// Configuration and velocity in internal order, steppable against a
/// [`CompositeModel`].
///
/// `q` is [`CompositeModel::nq`] wide and `qd` is [`CompositeModel::nv`] wide;
/// the two differ whenever the model holds a `Free` joint.
#[derive(Clone, Debug, PartialEq)]
pub struct CompositeState {
    /// Position coordinates, internal order.
    pub q: Vec<f64>,
    /// Velocity coordinates, internal order.
    pub qd: Vec<f64>,
}

impl CompositeState {
    /// A state at rest at `q`.
    #[must_use]
    pub fn at_rest(q: Vec<f64>, nv: usize) -> Self {
        Self {
            qd: vec![0.0; nv],
            q,
        }
    }

    /// The identity configuration of a model whose first joint is `Free`:
    /// origin, identity quaternion, then zeros.
    #[must_use]
    pub fn identity(model: &CompositeModel) -> Self {
        let mut q = vec![0.0; model.nq];
        for body in &model.bodies {
            if body.kind == JointKind::Free {
                q[body.qpos_adr + 3] = 1.0;
            }
        }
        Self::at_rest(q, model.nv())
    }

    /// One semi-implicit Euler step (§8.3 `mj_advance`): the velocity is
    /// updated from the acceleration first, then the position is integrated
    /// with the **new** velocity.
    ///
    /// # Errors
    ///
    /// Whatever [`forward_dynamics`] and [`integrate_pos`] report.
    pub fn step(
        &mut self,
        model: &CompositeModel,
        tau: &[f64],
        dt: f64,
    ) -> Result<(), CompositeError> {
        let pos = position(model, &self.q)?;
        let qacc = forward_dynamics(model, &pos, &self.qd, tau)?;
        for (v, a) in self.qd.iter_mut().zip(&qacc) {
            *v += dt * a;
        }
        let qd = self.qd.clone();
        integrate_pos(model, &mut self.q, &qd, dt)
    }

    /// Total kinetic energy, `0.5 qd' M qd`.
    ///
    /// # Errors
    ///
    /// Whatever [`position`] reports.
    pub fn kinetic_energy(&self, model: &CompositeModel) -> Result<f64, CompositeError> {
        let pos = position(model, &self.q)?;
        let m = crb(model, &pos);
        let mv = mul_m(&model.tree, &m, &self.qd);
        Ok(0.5 * self.qd.iter().zip(&mv).map(|(a, b)| a * b).sum::<f64>())
    }
}

/// `bortzCoef(xx)` of 02 section 1.2, the coefficient of the second-order term
/// of the inverse differential of the exponential map, with `xx = |r|^2`.
///
/// Below `1.75^2` the example uses a nine-term Horner polynomial, because the
/// closed form `(1 - (x/2)/tan(x/2)) / xx` loses all significance as `x`
/// approaches zero. Both branches are reproduced, with the example's
/// double-precision coefficients.
#[must_use]
pub fn bortz_coef(xx: f64) -> f64 {
    // Transcribed verbatim from the example's double-precision table. The
    // trailing digits exceed what `f64` represents, so trimming them would not
    // change a single bit of the result -- but it would make the table
    // impossible to diff against the source of truth, which for a transferred
    // constant list is the property worth keeping. This is the documented
    // reason `AGENT.md` asks for before an allow.
    #[allow(clippy::excessive_precision)]
    const C: [f64; 9] = [
        0.083_333_333_333_333_384,
        0.001_388_888_888_885_975_5,
        3.306_878_309_443_320_1e-5,
        8.267_194_907_152_073_4e-7,
        2.087_690_064_203_914_2e-8,
        5.282_849_430_384_458_8e-10,
        1.345_548_595_105_788_8e-11,
        3.161_551_550_077_821_9e-13,
        1.230_313_397_310_169e-14,
    ];
    if xx < 3.0625 {
        let mut acc = 0.0;
        for c in C.iter().rev() {
            acc = acc * xx + c;
        }
        acc
    } else {
        let x = xx.sqrt();
        let half = 0.5 * x;
        (1.0 - half / half.tan()) / xx
    }
}

/// `mju_derivExpmap(r, vel)` of 02 section 1.2:
/// `dexp^-1_{-r}(vel) = vel + 0.5 r x vel + c(|r|^2) r x (r x vel)`, with `r`
/// first reduced to an angle in `(-pi, pi]`.
#[must_use]
pub fn deriv_expmap(r: [f64; 3], vel: [f64; 3]) -> [f64; 3] {
    let mut r = r;
    let xx = dot3(r, r);
    if xx > core::f64::consts::PI * core::f64::consts::PI {
        let x = xx.sqrt();
        let tau = 2.0 * core::f64::consts::PI;
        let wrapped = x - tau * (x / tau + 0.5).floor();
        r = scale3(r, wrapped / x);
    }
    let c = bortz_coef(dot3(r, r));
    let rxv = cross3(r, vel);
    let rxrxv = cross3(r, rxv);
    add3(add3(vel, scale3(rxv, 0.5)), scale3(rxrxv, c))
}

/// `rkCorrectVel` of 01 section 9.4: the Runge-Kutta-Munthe-Kaas correction,
/// applied in place to the rotational degrees of freedom of every `Free` joint.
///
/// Rotational velocities do not live in a vector space, so weighting stage
/// velocities as if they did is what makes a naive Runge-Kutta step on a
/// rotating body only first-order accurate in its orientation. The correction
/// maps each stage velocity back through the differential of the exponential
/// map at the stage's own rotation increment, which is what recovers the
/// method's order on the rotation manifold.
pub fn rk_correct_free_velocity(model: &CompositeModel, vel: &mut [f64], dqvel: &[f64], dt: f64) {
    for body in &model.bodies {
        if body.kind != JointKind::Free {
            continue;
        }
        let a = body.dof_adr + 3;
        let rot = [dt * dqvel[a], dt * dqvel[a + 1], dt * dqvel[a + 2]];
        let v = [vel[a], vel[a + 1], vel[a + 2]];
        let corrected = deriv_expmap(rot, v);
        vel[a..a + 3].copy_from_slice(&corrected);
    }
}

impl CompositeState {
    /// One classical fourth-order Runge-Kutta step (01 section 9.4,
    /// `mj_RungeKutta` with `N = 4`).
    ///
    /// Unlike [`crate::integrators::rk4_step`] this handles a `Free` joint,
    /// which is the whole point. Appendix D M-19 records that the scalar port
    /// asserts `q.len() == qd.len()` and advances stage positions by
    /// `q + h * v`, so it rejects a free joint outright -- and even with the
    /// widths reconciled, `q + h * v` leaves the quaternion manifold. That
    /// matters because the one configuration step 03 item 4 specifies RK4
    /// *for* is a free-floating tumbling body.
    ///
    /// Two things make this correct for such a body. Stage positions advance
    /// through [`integrate_pos`], so the quaternion follows an exact
    /// exponential-map update rather than a linear one; and stage velocities
    /// carry the RKMK correction of [`rk_correct_vel`], without which the
    /// orientation would still be integrated to first order however many
    /// stages are taken.
    ///
    /// The example's own asymmetry is reproduced: the corrected stage velocity
    /// feeds the Butcher sums, while the force evaluation at each stage uses
    /// the **uncorrected** one, because that is the velocity the stage state
    /// actually has.
    ///
    /// # Errors
    ///
    /// Whatever [`forward_dynamics`] and [`integrate_pos`] report.
    pub fn rk4_step(
        &mut self,
        model: &CompositeModel,
        tau: &[f64],
        dt: f64,
    ) -> Result<(), CompositeError> {
        const A: [[f64; 3]; 3] = [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]];
        const B: [f64; 4] = [1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0];
        let nv = model.nv();

        // Stage 0 is the current state.
        let q0 = self.q.clone();
        let qd0 = self.qd.clone();
        let pos0 = position(model, &q0)?;
        let f0 = forward_dynamics(model, &pos0, &qd0, tau)?;

        // Per stage: the velocity that enters the Butcher sums (corrected for
        // stages 1..3) and the acceleration.
        let mut stage_vel: Vec<Vec<f64>> = vec![qd0.clone()];
        let mut stage_acc: Vec<Vec<f64>> = vec![f0];

        for i in 1..4 {
            let mut d_qvel = vec![0.0; nv];
            let mut d_qacc = vec![0.0; nv];
            for j in 0..i {
                let a = A[i - 1][j];
                if a == 0.0 {
                    continue;
                }
                for k in 0..nv {
                    d_qvel[k] += a * stage_vel[j][k];
                    d_qacc[k] += a * stage_acc[j][k];
                }
            }
            let mut qi = q0.clone();
            integrate_pos(model, &mut qi, &d_qvel, dt)?;
            let qdi: Vec<f64> = qd0.iter().zip(&d_qacc).map(|(v, a)| v + dt * a).collect();

            // The force evaluation uses the uncorrected stage velocity.
            let posi = position(model, &qi)?;
            let fi = forward_dynamics(model, &posi, &qdi, tau)?;

            // The Butcher sums use the corrected one.
            let mut corrected = qdi;
            rk_correct_free_velocity(model, &mut corrected, &d_qvel, dt);
            stage_vel.push(corrected);
            stage_acc.push(fi);
        }

        // B-weighted combination, then one advance with it.
        let mut d_qvel = vec![0.0; nv];
        let mut d_qacc = vec![0.0; nv];
        for j in 0..4 {
            for k in 0..nv {
                d_qvel[k] += B[j] * stage_vel[j][k];
                d_qacc[k] += B[j] * stage_acc[j][k];
            }
        }
        for (v, a) in self.qd.iter_mut().zip(&d_qacc) {
            *v += dt * a;
        }
        // The position advances with the weighted mean velocity, not with the
        // updated one: `mj_advance(..., qacc = dX[nv:2nv], qvel = dX[0:nv])`.
        integrate_pos(model, &mut self.q, &d_qvel, dt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::articulated::ArticulatedBody;
    use robot_types::frames::Vec3;

    /// `M` column by column from inverse dynamics: column `j` is
    /// `inverse_dynamics(q, qd = 0, qdd = e_j, gravity = 0)`, which is exactly
    /// `M(q) e_j`. This uses [`ArticulatedBody`]'s local-frame recursive
    /// Newton-Euler, a different algorithm in a different coordinate frame from
    /// [`crb`], so agreement between the two is an independent check rather
    /// than a restatement.
    fn mass_matrix_from_inverse_dynamics(body: &ArticulatedBody, q: &[f64]) -> Vec<f64> {
        let nv = body.dof();
        let zeros = vec![0.0; nv];
        let mut unit = vec![0.0; nv];
        let mut out = vec![0.0; nv * nv];
        for j in 0..nv {
            unit[j] = 1.0;
            let column = body
                .inverse_dynamics(q, &zeros, &unit, Vec3::ZERO)
                .expect("inverse dynamics on a valid profile");
            for (i, value) in column.iter().enumerate() {
                out[i * nv + j] = *value;
            }
            unit[j] = 0.0;
        }
        out
    }

    /// Reorders a dense `nv x nv` matrix from internal to external degree-of-
    /// freedom order, so it can be compared with an `ArticulatedBody` result.
    fn permute_matrix(model: &CompositeModel, internal: &[f64]) -> Vec<f64> {
        let nv = model.nv();
        let mut out = vec![0.0; nv * nv];
        for i in 0..nv {
            for j in 0..nv {
                out[model.dof_ext_of_int[i] * nv + model.dof_ext_of_int[j]] = internal[i * nv + j];
            }
        }
        out
    }

    fn assert_close(actual: &[f64], expected: &[f64], tol: f64, what: &str) {
        assert_eq!(actual.len(), expected.len(), "{what}: width");
        for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
            let scale = 1.0_f64.max(e.abs());
            assert!(
                (a - e).abs() <= tol * scale,
                "{what}: entry {i} is {a}, expected {e} (tolerance {tol} relative)"
            );
        }
    }

    /// A three-link chain with real rotational inertia, off-origin centres of
    /// mass, non-parallel axes and a rotated joint origin, so that the mass
    /// matrix is genuinely dense and the parallel-axis and frame-rotation terms
    /// are all exercised.
    fn three_link_chain() -> RobotProfile {
        use robot_model::joint::{JointLimits, JointSpec};
        use robot_model::link::{InertiaTensor, LinkSpec, MassProperties};
        use robot_model::pose::RigidPose;
        use robot_model::profile::{FirmwareContract, PROFILE_SCHEMA_VERSION};
        use robot_types::frames::{GravityConvention, Quat};
        use robot_types::ids::{JointId, LinkId, Name};
        use robot_types::schema::ExtensionTable;
        use robot_types::time::Duration;
        use robot_types::units::{Kilograms, NewtonMetres, Radians, RadiansPerSecond, Range};

        fn link(id: u32, name: &str, mass: f64, com: Vec3, i: InertiaTensor) -> LinkSpec {
            LinkSpec {
                id: LinkId::new(id),
                name: Name::new(name).unwrap(),
                mass: MassProperties {
                    mass: Kilograms(mass),
                    center_of_mass: com,
                    inertia: i,
                },
                collision: Vec::new(),
            }
        }
        fn joint(
            id: u32,
            name: &str,
            parent: u32,
            child: u32,
            origin: RigidPose,
            axis: Vec3,
            kind: JointKind,
        ) -> JointSpec {
            JointSpec {
                id: JointId::new(id),
                name: Name::new(name).unwrap(),
                kind,
                parent: LinkId::new(parent),
                child: LinkId::new(child),
                origin,
                axis,
                limits: JointLimits::bounded(
                    Range::<Radians>::new(Radians(-3.0), Radians(3.0)).unwrap(),
                    RadiansPerSecond(1000.0),
                    NewtonMetres(1000.0),
                ),
                sign: 1.0,
                zero_offset: 0.0,
            }
        }
        let inertia = |ixx: f64, iyy: f64, izz: f64| InertiaTensor {
            ixx,
            iyy,
            izz,
            ixy: 0.01,
            ixz: -0.02,
            iyz: 0.015,
        };
        RobotProfile {
            schema_version: PROFILE_SCHEMA_VERSION,
            name: Name::new("three-link").unwrap(),
            profile_version: "test".to_owned(),
            joints: vec![
                joint(
                    0,
                    "j0",
                    0,
                    1,
                    RigidPose::IDENTITY,
                    Vec3::unit_y(),
                    JointKind::Revolute,
                ),
                joint(
                    1,
                    "j1",
                    1,
                    2,
                    RigidPose::new(
                        Vec3::new(0.4, 0.05, -0.1),
                        Quat::from_axis_angle(Vec3::new(1.0, 2.0, -1.0), Radians(0.5)).unwrap(),
                    ),
                    Vec3::unit_z(),
                    JointKind::Revolute,
                ),
                joint(
                    2,
                    "j2",
                    2,
                    3,
                    RigidPose::new(
                        Vec3::new(0.3, -0.12, 0.07),
                        Quat::from_axis_angle(Vec3::new(-2.0, 1.0, 3.0), Radians(-0.4)).unwrap(),
                    ),
                    Vec3::unit_x(),
                    JointKind::Revolute,
                ),
            ],
            links: vec![
                link(0, "base", 0.0, Vec3::ZERO, InertiaTensor::ZERO),
                link(
                    1,
                    "l1",
                    2.4,
                    Vec3::new(0.2, 0.03, -0.05),
                    inertia(0.05, 0.07, 0.04),
                ),
                link(
                    2,
                    "l2",
                    1.7,
                    Vec3::new(0.15, -0.04, 0.02),
                    inertia(0.03, 0.02, 0.035),
                ),
                link(
                    3,
                    "l3",
                    0.9,
                    Vec3::new(0.1, 0.02, 0.01),
                    inertia(0.012, 0.015, 0.009),
                ),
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

    #[test]
    fn crb_matches_the_mass_matrix_from_inverse_dynamics_on_a_double_pendulum() {
        let profile = crate::articulated::tests::double_pendulum(1.3, 0.7, 0.9, 0.5);
        let body = ArticulatedBody::from_profile(&profile);
        let model = CompositeModel::from_profile(&profile);
        assert_eq!(model.nv(), body.dof());

        for q in [
            vec![0.0, 0.0],
            vec![0.4, -0.9],
            vec![1.7, 2.3],
            vec![-2.5, 0.15],
        ] {
            let pos = position(&model, &q).unwrap();
            let dense = full_m(&model.tree, &crb(&model, &pos));
            let reference = mass_matrix_from_inverse_dynamics(&body, &q);
            assert_close(&dense, &reference, 1e-11, &format!("M at q = {q:?}"));
        }
    }

    #[test]
    fn crb_matches_the_mass_matrix_from_inverse_dynamics_on_a_three_link_chain() {
        let profile = three_link_chain();
        let body = ArticulatedBody::from_profile(&profile);
        let model = CompositeModel::from_profile(&profile);
        for q in [
            vec![0.0, 0.0, 0.0],
            vec![0.3, -0.7, 1.1],
            vec![-1.2, 2.0, -0.45],
        ] {
            let pos = position(&model, &q).unwrap();
            let dense = full_m(&model.tree, &crb(&model, &pos));
            let reference = mass_matrix_from_inverse_dynamics(&body, &q);
            assert_close(&dense, &reference, 1e-11, &format!("M at q = {q:?}"));
        }
    }

    #[test]
    fn crb_matches_the_mass_matrix_from_inverse_dynamics_on_the_fixed_base_g1() {
        let profile = robot_model::fixtures::unitree_g1_29dof().unwrap();
        let body = ArticulatedBody::from_profile(&profile);
        let model = CompositeModel::from_profile(&profile);
        assert_eq!(model.nv(), body.dof(), "the two adapters agree on nv");

        let nv = model.nv();
        // A configuration away from zero, deterministic and spread over the
        // whole robot so that no joint sits at an accidentally simplifying
        // angle. Built in external order, the layout the rest of the project
        // uses, then converted once.
        let q_ext: Vec<f64> = (0..nv)
            .map(|i| 0.37 * ((i % 7) as f64) - 0.9 * ((i % 3) as f64) + 0.11)
            .collect();
        assert!(
            !model.ordering_is_identity(),
            "the G1 is the fixture whose two orderings differ; if this ever \
             becomes an identity the permutation is no longer being exercised"
        );
        let q = model.qpos_to_internal(&q_ext).unwrap();
        let pos = position(&model, &q).unwrap();
        let dense = permute_matrix(&model, &full_m(&model.tree, &crb(&model, &pos)));
        let reference = mass_matrix_from_inverse_dynamics(&body, &q_ext);
        assert_close(&dense, &reference, 1e-10, "M on the fixed-base G1");
    }

    #[test]
    fn the_mass_matrix_is_symmetric_and_positive_definite_on_the_g1() {
        let profile = robot_model::fixtures::unitree_g1_29dof().unwrap();
        let model = CompositeModel::from_profile(&profile);
        let nv = model.nv();
        let q = vec![0.2; nv];
        let pos = position(&model, &q).unwrap();
        let m = crb(&model, &pos);
        let dense = full_m(&model.tree, &m);
        for i in 0..nv {
            for j in 0..nv {
                let a = dense[i * nv + j];
                let b = dense[j * nv + i];
                assert!((a - b).abs() <= 1e-12 * 1.0_f64.max(a.abs()), "M[{i},{j}]");
            }
        }
        // Positive definiteness is exactly what factor_m succeeding means: it
        // refuses a pivot at or below MINVAL.
        factor_m(&model.tree, &m).expect("M is positive definite");
    }

    #[test]
    fn factor_and_solve_invert_the_mass_matrix() {
        let profile = three_link_chain();
        let model = CompositeModel::from_profile(&profile);
        let q = vec![0.3, -0.7, 1.1];
        let pos = position(&model, &q).unwrap();
        let m = crb(&model, &pos);
        let (ld, diag_inv) = factor_m(&model.tree, &m).unwrap();
        let nv = model.nv();

        // M^-1 column by column, then M * M^-1 must be the identity.
        let mut inverse = vec![0.0; nv * nv];
        for j in 0..nv {
            let mut e = vec![0.0; nv];
            e[j] = 1.0;
            solve_ld(&model.tree, &ld, &diag_inv, &mut e);
            for i in 0..nv {
                inverse[i * nv + j] = e[i];
            }
        }
        let dense = full_m(&model.tree, &m);
        for i in 0..nv {
            for j in 0..nv {
                let mut sum = 0.0;
                for k in 0..nv {
                    sum += dense[i * nv + k] * inverse[k * nv + j];
                }
                let want = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (sum - want).abs() < 1e-10,
                    "(M M^-1)[{i},{j}] = {sum}, expected {want}"
                );
            }
        }
    }

    #[test]
    fn solve_ld_round_trips_against_mul_m_on_the_g1() {
        let profile = robot_model::fixtures::unitree_g1_29dof().unwrap();
        let model = CompositeModel::from_profile(&profile);
        let nv = model.nv();
        let q: Vec<f64> = (0..nv).map(|i| 0.05 * (i as f64) - 0.4).collect();
        // Any q works here: this check never leaves internal order.
        let pos = position(&model, &q).unwrap();
        let m = crb(&model, &pos);
        let (ld, diag_inv) = factor_m(&model.tree, &m).unwrap();

        let x: Vec<f64> = (0..nv).map(|i| 0.3 * ((i % 5) as f64) - 0.6).collect();
        // y = M x, then M^-1 y must recover x.
        let mut round = mul_m(&model.tree, &m, &x);
        solve_ld(&model.tree, &ld, &diag_inv, &mut round);
        assert_close(&round, &x, 1e-9, "M^-1 M x");
    }

    #[test]
    fn mul_m_matches_the_dense_product() {
        let profile = three_link_chain();
        let model = CompositeModel::from_profile(&profile);
        let q = vec![0.9, 0.2, -1.4];
        let pos = position(&model, &q).unwrap();
        let m = crb(&model, &pos);
        let dense = full_m(&model.tree, &m);
        let nv = model.nv();
        let x = vec![0.7, -1.1, 2.3];
        let sparse = mul_m(&model.tree, &m, &x);
        let expected: Vec<f64> = (0..nv)
            .map(|i| (0..nv).map(|j| dense[i * nv + j] * x[j]).sum())
            .collect();
        assert_close(&sparse, &expected, 1e-12, "M x");
    }

    #[test]
    fn the_bias_force_matches_the_local_frame_recursion() {
        // qfrc_bias is Coriolis, centrifugal and gravity: inverse dynamics at
        // zero acceleration. The composite-frame recursion of this module and
        // the body-local recursion of `articulated` are different algorithms in
        // different frames, so this is a cross-check.
        let profile = three_link_chain();
        let body = ArticulatedBody::from_profile(&profile);
        let model = CompositeModel::from_profile(&profile);
        let gravity = profile.gravity.acceleration();
        let zeros = vec![0.0; model.nv()];

        for (q, qd) in [
            (vec![0.0, 0.0, 0.0], vec![0.0, 0.0, 0.0]),
            (vec![0.3, -0.7, 1.1], vec![0.0, 0.0, 0.0]),
            (vec![0.3, -0.7, 1.1], vec![1.3, -0.8, 2.1]),
            (vec![-1.2, 2.0, -0.45], vec![-2.0, 0.5, 0.9]),
        ] {
            let pos = position(&model, &q).unwrap();
            let actual = rne(&model, &pos, &qd, None).unwrap();
            let expected = body.inverse_dynamics(&q, &qd, &zeros, gravity).unwrap();
            assert_close(
                &actual,
                &expected,
                1e-10,
                &format!("bias at q={q:?} qd={qd:?}"),
            );
        }
    }

    #[test]
    fn the_bias_force_matches_the_local_frame_recursion_on_the_g1() {
        let profile = robot_model::fixtures::unitree_g1_29dof().unwrap();
        let body = ArticulatedBody::from_profile(&profile);
        let model = CompositeModel::from_profile(&profile);
        let gravity = profile.gravity.acceleration();
        let nv = model.nv();
        let q_ext: Vec<f64> = (0..nv).map(|i| 0.23 * ((i % 5) as f64) - 0.3).collect();
        let qd_ext: Vec<f64> = (0..nv).map(|i| 0.4 * ((i % 4) as f64) - 0.5).collect();
        let zeros = vec![0.0; nv];

        let q = model.qpos_to_internal(&q_ext).unwrap();
        let qd = model.dof_to_internal(&qd_ext).unwrap();
        let pos = position(&model, &q).unwrap();
        let actual = model
            .dof_to_external(&rne(&model, &pos, &qd, None).unwrap())
            .unwrap();
        let expected = body
            .inverse_dynamics(&q_ext, &qd_ext, &zeros, gravity)
            .unwrap();
        assert_close(&actual, &expected, 1e-9, "bias on the fixed-base G1");
    }

    #[test]
    fn full_inverse_dynamics_matches_the_local_frame_recursion() {
        let profile = three_link_chain();
        let body = ArticulatedBody::from_profile(&profile);
        let model = CompositeModel::from_profile(&profile);
        let gravity = profile.gravity.acceleration();
        let q = vec![0.3, -0.7, 1.1];
        let qd = vec![1.3, -0.8, 2.1];
        let qdd = vec![-0.6, 2.2, 0.4];

        let pos = position(&model, &q).unwrap();
        let actual = rne(&model, &pos, &qd, Some(&qdd)).unwrap();
        let expected = body.inverse_dynamics(&q, &qd, &qdd, gravity).unwrap();
        assert_close(&actual, &expected, 1e-10, "M qdd + bias");
    }

    #[test]
    fn rne_with_acceleration_equals_m_times_acceleration_plus_bias() {
        // An internal consistency check that does not involve `articulated`:
        // the same quantity through two routes inside this module.
        let profile = three_link_chain();
        let model = CompositeModel::from_profile(&profile);
        let q = vec![0.45, 1.2, -0.3];
        let qd = vec![0.9, -1.4, 0.2];
        let qdd = vec![2.0, 0.3, -1.1];
        let pos = position(&model, &q).unwrap();

        let full = rne(&model, &pos, &qd, Some(&qdd)).unwrap();
        let bias = rne(&model, &pos, &qd, None).unwrap();
        let m = crb(&model, &pos);
        let m_qdd = mul_m(&model.tree, &m, &qdd);
        let combined: Vec<f64> = m_qdd.iter().zip(&bias).map(|(a, b)| a + b).collect();
        assert_close(&full, &combined, 1e-11, "rne(qdd) vs M qdd + bias");
    }

    #[test]
    fn the_inverse_inertia_diagonal_matches_the_articulated_construction() {
        // Appendix D M-24: the same quantity, previously obtained with nv full
        // articulated-body passes, now from one factorization.
        let profile = robot_model::fixtures::unitree_g1_29dof().unwrap();
        let body = ArticulatedBody::from_profile(&profile);
        let model = CompositeModel::from_profile(&profile);
        let nv = model.nv();
        let q_ext: Vec<f64> = (0..nv).map(|i| 0.17 * ((i % 6) as f64) - 0.2).collect();
        let q = model.qpos_to_internal(&q_ext).unwrap();
        let pos = position(&model, &q).unwrap();

        let actual = model
            .dof_to_external(&inverse_inertia_diagonal(&model, &pos).unwrap())
            .unwrap();
        let expected = body.inverse_inertia_diagonal(&q_ext).unwrap();
        assert_close(&actual, &expected, 1e-8, "diag(M^-1)");
    }

    #[test]
    fn the_dof_tree_pattern_has_the_prefix_property_the_factorization_needs() {
        // factor_m's prefix update is only correct if, for every ancestor i of
        // k, row i's column list is a prefix of row k's. Checked directly on
        // the G1, whose tree branches at the pelvis into legs, torso and arms.
        let profile = robot_model::fixtures::unitree_g1_29dof().unwrap();
        let model = CompositeModel::from_profile(&profile);
        let tree = &model.tree;
        for k in 0..tree.nv {
            let row_k = &tree.colind[tree.rowadr[k]..tree.rowadr[k] + tree.rownnz[k]];
            assert_eq!(*row_k.last().unwrap(), k, "row {k} ends at its diagonal");
            assert!(
                row_k.windows(2).all(|w| w[0] < w[1]),
                "row {k} is ascending"
            );
            let mut j = tree.dof_parentid[k];
            while j >= 0 {
                let i = j as usize;
                let row_i = &tree.colind[tree.rowadr[i]..tree.rowadr[i] + tree.rownnz[i]];
                assert!(
                    row_k.starts_with(row_i),
                    "row {i} must be a prefix of row {k}"
                );
                j = tree.dof_parentid[i];
            }
        }
    }

    #[test]
    fn a_non_unit_joint_axis_gives_the_same_dynamics_as_a_unit_one() {
        // Appendix D M-02. The axis is normalised at the boundary, so scaling a
        // declared axis must not change the mass matrix or the bias force.
        let mut scaled = three_link_chain();
        for joint in &mut scaled.joints {
            let a = joint.axis;
            joint.axis = Vec3::new(a.x * 3.5, a.y * 3.5, a.z * 3.5);
        }
        let unit = three_link_chain();
        let q = vec![0.4, -0.8, 1.0];
        let qd = vec![0.5, 1.1, -0.7];

        let m_unit = CompositeModel::from_profile(&unit);
        let m_scaled = CompositeModel::from_profile(&scaled);
        let p_unit = position(&m_unit, &q).unwrap();
        let p_scaled = position(&m_scaled, &q).unwrap();
        assert_close(
            &full_m(&m_scaled.tree, &crb(&m_scaled, &p_scaled)),
            &full_m(&m_unit.tree, &crb(&m_unit, &p_unit)),
            1e-12,
            "M is invariant to axis scaling",
        );
        assert_close(
            &rne(&m_scaled, &p_scaled, &qd, None).unwrap(),
            &rne(&m_unit, &p_unit, &qd, None).unwrap(),
            1e-12,
            "bias is invariant to axis scaling",
        );
    }

    #[test]
    fn position_rejects_a_bad_configuration_vector() {
        let profile = three_link_chain();
        let model = CompositeModel::from_profile(&profile);
        assert_eq!(
            position(&model, &[0.0, 0.0]).unwrap_err(),
            CompositeError::WidthMismatch {
                what: "q",
                expected: 3,
                found: 2
            }
        );
        assert_eq!(
            position(&model, &[0.0, f64::NAN, 0.0]).unwrap_err(),
            CompositeError::NotFinite { what: "q" }
        );
    }

    #[test]
    fn a_massless_chain_reports_a_singular_inertia_rather_than_clamping() {
        // The example clamps the pivot to MINVAL and warns; this port reports.
        let profile = crate::articulated::tests::double_pendulum(0.0, 1.0, 0.0, 1.0);
        let model = CompositeModel::from_profile(&profile);
        let pos = position(&model, &[0.0, 0.0]).unwrap();
        let m = crb(&model, &pos);
        assert!(matches!(
            factor_m(&model.tree, &m),
            Err(CompositeError::SingularInertia { .. })
        ));
    }

    #[test]
    fn spatial_helpers_match_hand_derived_values() {
        // mul_inert_vec: f = [I w + h x v ; m v - h x w].
        // I = diag(2,3,4), h = (0,0,1), m = 5, w = (1,0,0), v = (0,1,0).
        // I w = (2,0,0); h x v = (0*0-1*1, 1*0-0*0, 0*1-0*0) = (-1,0,0)
        //   -> top = (1,0,0)
        // m v = (0,5,0); h x w = (0*0-1*0, 1*1-0*0, 0*0-0*1) = (0,1,0)
        //   -> bottom = (0,4,0)
        let inert = [2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 5.0];
        let f = mul_inert_vec(&inert, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        assert_close(&f, &[1.0, 0.0, 0.0, 0.0, 4.0, 0.0], 1e-15, "mul_inert_vec");

        // dof_com for a hinge: [axis ; axis x offset].
        let d = dof_com([0.0, 0.0, 1.0], Some([1.0, 0.0, 0.0]));
        assert_close(&d, &[0.0, 0.0, 1.0, 0.0, 1.0, 0.0], 1e-15, "dof_com hinge");
        // and for a slide: [0 ; axis].
        let s = dof_com([0.0, 1.0, 0.0], None);
        assert_close(&s, &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0], 1e-15, "dof_com slide");

        // cross_motion([w;v], [w';v']) = [w x w' ; w x v' + v x w'].
        let cm = cross_motion(
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        );
        assert_close(&cm, &[0.0, 0.0, 1.0, 0.0, 0.0, 0.0], 1e-15, "cross_motion");
        // cross_force([w;v], [t;F]) = [w x t + v x F ; w x F].
        let cf = cross_force(
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        );
        assert_close(&cf, &[0.0, 0.0, 0.0, 0.0, 0.0, 1.0], 1e-15, "cross_force");
    }

    #[test]
    fn normalize3_falls_back_like_the_example() {
        let (v, n) = normalize3([0.0, 0.0, 0.0]);
        assert_eq!(v, [1.0, 0.0, 0.0]);
        assert_eq!(n, 0.0);
        let (v, n) = normalize3([0.0, 3.0, 4.0]);
        assert!((n - 5.0).abs() < 1e-15);
        assert_close(&v, &[0.0, 0.6, 0.8], 1e-15, "normalize3");
    }

    /// A single free body: a `world` base link and one `Free` joint.
    fn free_body(mass: f64, inertia: InertiaTensorLit) -> RobotProfile {
        use robot_model::joint::{JointLimits, JointSpec};
        use robot_model::link::{InertiaTensor, LinkSpec, MassProperties};
        use robot_model::pose::RigidPose;
        use robot_model::profile::{FirmwareContract, PROFILE_SCHEMA_VERSION};
        use robot_types::frames::GravityConvention;
        use robot_types::ids::{JointId, LinkId, Name};
        use robot_types::schema::ExtensionTable;
        use robot_types::time::Duration;
        use robot_types::units::{Kilograms, NewtonMetres, RadiansPerSecond};

        RobotProfile {
            schema_version: PROFILE_SCHEMA_VERSION,
            name: Name::new("free-body").unwrap(),
            profile_version: "test".to_owned(),
            joints: vec![JointSpec {
                id: JointId::new(0),
                name: Name::new("floating").unwrap(),
                kind: JointKind::Free,
                parent: LinkId::new(0),
                child: LinkId::new(1),
                origin: RigidPose::IDENTITY,
                axis: Vec3::unit_z(),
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
                        center_of_mass: Vec3::ZERO,
                        inertia: InertiaTensor {
                            ixx: inertia.0,
                            iyy: inertia.1,
                            izz: inertia.2,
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

    type InertiaTensorLit = (f64, f64, f64);

    #[test]
    fn a_free_joint_lays_its_degrees_of_freedom_out_as_the_example_does() {
        // §2.3: three unit world translations first, then three rotational
        // degrees of freedom on the body axes. Appendix D M-01 recorded the
        // previous layout as angular-first and body-local in both halves.
        let profile = free_body(2.0, (0.1, 0.2, 0.3));
        let model = CompositeModel::from_profile(&profile);
        assert_eq!(model.nv(), 6);
        assert_eq!(model.nq, 7);

        // At a non-identity orientation the translational subspace must still
        // be the world axes, and the rotational one the body axes.
        let angle = 0.7_f64;
        let (s, c) = (angle.sin(), angle.cos());
        // A rotation of `angle` about world +z.
        let q = vec![
            0.0,
            0.0,
            0.0,
            (angle / 2.0).cos(),
            0.0,
            0.0,
            (angle / 2.0).sin(),
        ];
        let pos = position(&model, &q).unwrap();
        assert_close(
            &pos.cdof[0],
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            1e-14,
            "translation dof 0 is world +x",
        );
        assert_close(
            &pos.cdof[1],
            &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            1e-14,
            "translation dof 1 is world +y",
        );
        assert_close(
            &pos.cdof[2],
            &[0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            1e-14,
            "translation dof 2 is world +z",
        );
        // Rotational dof 0 is the body's own x axis carried into world, which
        // for a rotation about +z is (cos, sin, 0).
        assert_close(
            &pos.cdof[3][..3],
            &[c, s, 0.0],
            1e-14,
            "rotation dof 0 is the body x axis in world",
        );
    }

    /// Runs a force-free, torque-free free body and returns the relative
    /// world-linear-velocity drift and the relative kinetic-energy drift.
    fn free_body_drift(inertia: InertiaTensorLit, dt: f64, seconds: f64) -> (f64, f64) {
        let profile = free_body(2.0, inertia);
        let mut model = CompositeModel::from_profile(&profile);
        // No gravity: isolate the convention from any applied force.
        model.gravity = [0.0, 0.0, 0.0];

        let mut state = CompositeState::identity(&model);
        // World linear velocity first, then body angular velocity.
        state.qd = vec![1.0, 0.0, 0.0, 3.0, 5.0, 7.0];
        let v0 = [state.qd[0], state.qd[1], state.qd[2]];
        let ke0 = state.kinetic_energy(&model).unwrap();
        let tau = vec![0.0; 6];

        let steps = (seconds / dt).round() as usize;
        for _ in 0..steps {
            state.step(&model, &tau, dt).unwrap();
        }
        let v1 = [state.qd[0], state.qd[1], state.qd[2]];
        let dv =
            ((v1[0] - v0[0]).powi(2) + (v1[1] - v0[1]).powi(2) + (v1[2] - v0[2]).powi(2)).sqrt();
        let speed = (v0[0] * v0[0] + v0[1] * v0[1] + v0[2] * v0[2]).sqrt();
        let ke1 = state.kinetic_energy(&model).unwrap();
        (dv / speed, (ke1 - ke0).abs() / ke0)
    }

    #[test]
    fn a_force_free_body_conserves_world_linear_momentum_exactly() {
        // This is the measurement Appendix D M-01 reports as failing. Under the
        // previous body-local linear-velocity convention the body-frame linear
        // acceleration was -omega x u, a bookkeeping term that cancels the
        // rotation of the frame the velocity is expressed in, and an explicit
        // step cancels it only to O(dt). The measured drift over one simulated
        // second at dt = 1e-4 was 3.93e-3 with an isotropic inertia and 4.61e-3
        // with an anisotropic one, and exactly zero with no spin -- which is
        // what identified the convention rather than the integrator as the
        // cause.
        //
        // With the example's world-frame linear velocity there is nothing to
        // cancel. The translational rows of M are a constant m*I decoupled from
        // the rotational ones and their bias force is zero, so qacc[0..3] is
        // identically zero and qvel[0..3] is a constant of the motion. The
        // bound below is machine precision, and it holds whatever the spin.
        for inertia in [(0.1, 0.1, 0.1), (0.02, 0.10, 0.30), (0.3, 0.05, 0.17)] {
            let (dv, _) = free_body_drift(inertia, 1e-4, 1.0);
            assert!(
                dv < 1e-14,
                "world linear velocity must be conserved exactly; drifted {dv} for {inertia:?}"
            );
        }
    }

    #[test]
    fn a_force_free_body_travels_in_a_straight_line_while_spinning() {
        let profile = free_body(2.0, (0.02, 0.10, 0.30));
        let mut model = CompositeModel::from_profile(&profile);
        model.gravity = [0.0, 0.0, 0.0];
        let mut state = CompositeState::identity(&model);
        state.qd = vec![1.0, 0.0, 0.0, 3.0, 5.0, 7.0];
        let tau = vec![0.0; 6];
        for _ in 0..10_000 {
            state.step(&model, &tau, 1e-4).unwrap();
        }
        // One second at 1 m/s along world +x, whatever the body did rotationally.
        assert!(
            (state.q[0] - 1.0).abs() < 1e-12,
            "x = {}, expected 1.0",
            state.q[0]
        );
        assert!(state.q[1].abs() < 1e-12 && state.q[2].abs() < 1e-12);
    }

    #[test]
    fn an_isotropic_spinning_body_conserves_kinetic_energy_exactly() {
        // With an isotropic inertia Euler's equations give omega_dot = 0, so
        // there is no rotational integration error to make, and the exact
        // exponential-map orientation update introduces none either.
        let (_, ke) = free_body_drift((0.1, 0.1, 0.1), 1e-4, 1.0);
        assert!(ke < 1e-14, "kinetic energy drifted {ke}");
    }

    #[test]
    fn anisotropic_rotational_energy_drift_is_first_order_in_the_timestep() {
        // A non-isotropic free body tumbles under Euler's equations, which are
        // nonlinear in omega, and the semi-implicit velocity update is
        // first-order. The resulting energy drift is a property of the
        // integrator, not of the coordinate convention: Appendix D M-01's
        // controls showed it vanishing at zero spin and shrinking towards the
        // isotropic case, and the convention fix above leaves it where it was
        // (1.94e-2 measured before, 1.84e-2 after, at dt = 1e-4 over 1 s).
        //
        // Rather than assert a magnitude, assert the order: halving the
        // timestep must roughly halve the drift. That is what distinguishes
        // integration error from a modelling error, and this drift is the
        // quantity step 03 item 4 wants an implicit or RK4 integrator for
        // (Appendix D M-19 records that RK4 cannot currently take a `Free`
        // joint at all).
        let inertia = (0.02, 0.10, 0.30);
        let (_, coarse) = free_body_drift(inertia, 2e-4, 0.5);
        let (_, fine) = free_body_drift(inertia, 1e-4, 0.5);
        let (_, finer) = free_body_drift(inertia, 5e-5, 0.5);
        assert!(
            coarse > fine && fine > finer,
            "drift must shrink with the timestep: {coarse}, {fine}, {finer}"
        );
        // First order means a ratio near 2 for each halving. The band is wide
        // because the point is the order, not a calibration.
        let r1 = coarse / fine;
        let r2 = fine / finer;
        assert!(
            (1.5..3.0).contains(&r1) && (1.5..3.0).contains(&r2),
            "ratios {r1} and {r2} should each be near 2 for a first-order method"
        );
    }

    #[test]
    fn a_free_body_under_gravity_follows_the_discrete_projectile_formula() {
        let profile = free_body(1.7, (0.05, 0.06, 0.07));
        let model = CompositeModel::from_profile(&profile);
        let g = model.gravity[2];
        let mut state = CompositeState::identity(&model);
        let tau = vec![0.0; 6];
        let dt = 1e-3;
        let steps = 500;
        for _ in 0..steps {
            state.step(&model, &tau, dt).unwrap();
        }
        // Semi-implicit Euler on a constant acceleration is exact for the
        // velocity and gives the closed form sum for the position:
        // v_n = n h g, z_n = h^2 g n(n+1)/2.
        let n = steps as f64;
        let expected_v = n * dt * g;
        let expected_z = dt * dt * g * n * (n + 1.0) / 2.0;
        assert!(
            (state.qd[2] - expected_v).abs() < 1e-12,
            "vz = {}, expected {expected_v}",
            state.qd[2]
        );
        assert!(
            (state.q[2] - expected_z).abs() < 1e-10,
            "z = {}, expected {expected_z}",
            state.q[2]
        );
        // Gravity acts on the world z translation only: nothing else moved.
        assert!(state.q[0].abs() < 1e-15 && state.q[1].abs() < 1e-15);
        assert!(state.qd[3].abs() < 1e-15 && state.qd[4].abs() < 1e-15);
    }

    #[test]
    fn quat_integrate_matches_a_hand_derived_rotation() {
        // A quarter turn about +z: omega = (0,0,pi/2) for one second.
        let q = quat_integrate(
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, core::f64::consts::FRAC_PI_2],
            1.0,
        );
        let half = core::f64::consts::FRAC_PI_4;
        assert_close(
            &q,
            &[half.cos(), 0.0, 0.0, half.sin()],
            1e-15,
            "quarter turn about +z",
        );
        // Zero velocity is the identity and leaves the quaternion alone.
        let same = quat_integrate([0.5, 0.5, 0.5, 0.5], [0.0, 0.0, 0.0], 0.1);
        assert_close(&same, &[0.5, 0.5, 0.5, 0.5], 1e-15, "zero velocity");
        // The update is exact, so N steps of angle/N equal one step of angle.
        let mut acc = [1.0, 0.0, 0.0, 0.0];
        for _ in 0..1000 {
            acc = quat_integrate(acc, [0.0, 0.0, 1.0], 1e-3);
        }
        let once = quat_integrate([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.0);
        assert_close(&acc, &once, 1e-12, "exactness of the exponential map");
        // and the result stays unit to machine precision over those 1000 steps.
        let n = (acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2] + acc[3] * acc[3]).sqrt();
        assert!((n - 1.0).abs() < 1e-14, "norm drifted to {n}");
    }

    #[test]
    fn forward_dynamics_inverts_inverse_dynamics_on_a_free_body() {
        let profile = free_body(2.3, (0.04, 0.09, 0.15));
        let model = CompositeModel::from_profile(&profile);
        let q = vec![0.3, -0.2, 1.1, 0.6, 0.5, -0.5, 0.37416573867739417];
        let qd = vec![0.5, -1.2, 0.7, 2.0, -0.4, 1.3];
        let pos = position(&model, &q).unwrap();
        let qdd = vec![1.1, 0.2, -0.9, 0.3, -1.4, 0.8];

        let tau = rne(&model, &pos, &qd, Some(&qdd)).unwrap();
        let recovered = forward_dynamics(&model, &pos, &qd, &tau).unwrap();
        assert_close(&recovered, &qdd, 1e-10, "forward o inverse = identity");
    }

    #[test]
    fn forward_dynamics_inverts_inverse_dynamics_on_the_floating_g1() {
        let profile = robot_model::fixtures::unitree_g1_29dof_floating_base().unwrap();
        let model = CompositeModel::from_profile(&profile);
        let nv = model.nv();
        assert_eq!(nv, 35);
        assert_eq!(model.nq, 36);

        let mut q = vec![0.0; model.nq];
        for body in &model.bodies {
            if body.kind == JointKind::Free {
                q[body.qpos_adr + 3] = 1.0;
            } else if body.qpos_num == 1 {
                q[body.qpos_adr] = 0.19 * ((body.qpos_adr % 5) as f64) - 0.25;
            }
        }
        let qd: Vec<f64> = (0..nv).map(|i| 0.3 * ((i % 7) as f64) - 0.6).collect();
        let qdd: Vec<f64> = (0..nv).map(|i| 0.2 * ((i % 4) as f64) - 0.3).collect();

        let pos = position(&model, &q).unwrap();
        let tau = rne(&model, &pos, &qd, Some(&qdd)).unwrap();
        let recovered = forward_dynamics(&model, &pos, &qd, &tau).unwrap();
        assert_close(
            &recovered,
            &qdd,
            1e-8,
            "forward o inverse on the floating G1",
        );
    }

    #[test]
    fn the_floating_g1_falls_under_gravity_at_exactly_g() {
        // With no contact and no torque the whole robot is in free fall, so the
        // base's world linear acceleration is exactly gravity, whatever the
        // joint configuration. This is a property of the world-frame
        // convention: it is the translational rows of M being m_total * I with
        // zero bias.
        let profile = robot_model::fixtures::unitree_g1_29dof_floating_base().unwrap();
        let model = CompositeModel::from_profile(&profile);
        let free = model
            .bodies
            .iter()
            .find(|b| b.kind == JointKind::Free)
            .expect("the floating fixture has a Free joint");
        let (pa, va) = (free.qpos_adr, free.dof_adr);

        let mut q = vec![0.0; model.nq];
        q[pa + 3] = 1.0;
        for body in &model.bodies {
            if body.kind != JointKind::Free && body.qpos_num == 1 {
                q[body.qpos_adr] = 0.3;
            }
        }
        let qd = vec![0.0; model.nv()];
        let tau = vec![0.0; model.nv()];
        let pos = position(&model, &q).unwrap();
        let qacc = forward_dynamics(&model, &pos, &qd, &tau).unwrap();
        assert!(
            (qacc[va]).abs() < 1e-9 && (qacc[va + 1]).abs() < 1e-9,
            "no horizontal acceleration in free fall: {:?}",
            &qacc[va..va + 3]
        );
        assert!(
            (qacc[va + 2] - model.gravity[2]).abs() < 1e-9,
            "vertical acceleration is {} , expected g = {}",
            qacc[va + 2],
            model.gravity[2]
        );
    }

    #[test]
    fn integrate_pos_rejects_bad_input() {
        let profile = free_body(1.0, (0.1, 0.1, 0.1));
        let model = CompositeModel::from_profile(&profile);
        let mut q = vec![0.0; 7];
        assert!(integrate_pos(&model, &mut q, &[0.0; 5], 1e-3).is_err());
        assert!(integrate_pos(&model, &mut q, &[0.0; 6], f64::NAN).is_err());
    }
    fn free_body_drift_rk4(inertia: InertiaTensorLit, dt: f64, seconds: f64) -> (f64, f64) {
        let profile = free_body(2.0, inertia);
        let mut model = CompositeModel::from_profile(&profile);
        model.gravity = [0.0, 0.0, 0.0];
        let mut state = CompositeState::identity(&model);
        state.qd = vec![1.0, 0.0, 0.0, 3.0, 5.0, 7.0];
        let v0 = [state.qd[0], state.qd[1], state.qd[2]];
        let ke0 = state.kinetic_energy(&model).unwrap();
        let tau = vec![0.0; 6];
        let steps = (seconds / dt).round() as usize;
        for _ in 0..steps {
            state.rk4_step(&model, &tau, dt).unwrap();
        }
        let v1 = [state.qd[0], state.qd[1], state.qd[2]];
        let dv =
            ((v1[0] - v0[0]).powi(2) + (v1[1] - v0[1]).powi(2) + (v1[2] - v0[2]).powi(2)).sqrt();
        let ke1 = state.kinetic_energy(&model).unwrap();
        (dv, (ke1 - ke0).abs() / ke0)
    }

    #[test]
    fn rk4_integrates_a_free_joint_at_all() {
        // Appendix D M-19: the scalar port rejects a `Free` joint outright,
        // which is the one configuration step 03 item 4 specifies RK4 for.
        let profile = free_body(2.0, (0.02, 0.10, 0.30));
        let model = CompositeModel::from_profile(&profile);
        let mut state = CompositeState::identity(&model);
        state.qd = vec![0.5, -0.2, 0.3, 1.0, 2.0, -1.5];
        let tau = vec![0.0; 6];
        state.rk4_step(&model, &tau, 1e-3).unwrap();
        assert!(state.q.iter().all(|v| v.is_finite()));
        // The quaternion stays unit, which a linear stage update would not keep.
        let n = (state.q[3] * state.q[3]
            + state.q[4] * state.q[4]
            + state.q[5] * state.q[5]
            + state.q[6] * state.q[6])
            .sqrt();
        assert!((n - 1.0).abs() < 1e-14, "quaternion norm {n}");
    }

    #[test]
    fn rk4_conserves_world_linear_momentum_exactly_on_a_free_body() {
        for inertia in [(0.1, 0.1, 0.1), (0.02, 0.10, 0.30)] {
            let (dv, _) = free_body_drift_rk4(inertia, 1e-3, 1.0);
            assert!(dv < 1e-12, "linear velocity drifted {dv} for {inertia:?}");
        }
    }

    #[test]
    fn rk4_is_higher_order_than_the_semi_implicit_step_on_a_tumbling_body() {
        // The energy drift of an anisotropic tumbling free body is the quantity
        // step 03 item 4 wants RK4 for, and the semi-implicit step was measured
        // to be first-order in it (see
        // `anisotropic_rotational_energy_drift_is_first_order_in_the_timestep`).
        //
        // Two things are asserted, because either alone would be weak. First
        // that RK4's drift is far smaller at the same timestep -- not a
        // constant-factor win but orders of magnitude. Second that it shrinks
        // much faster than first order when the timestep is halved, which is
        // what "higher order" means and what a mere constant-factor
        // improvement would not show.
        let inertia = (0.02, 0.10, 0.30);
        let (_, euler) = free_body_drift(inertia, 1e-3, 0.5);
        let (_, rk4_coarse) = free_body_drift_rk4(inertia, 1e-3, 0.5);
        let (_, rk4_fine) = free_body_drift_rk4(inertia, 5e-4, 0.5);

        assert!(
            rk4_coarse < euler / 100.0,
            "rk4 drift {rk4_coarse} should be far below the semi-implicit {euler}"
        );
        // Guard against the fine result being so small it is pure rounding,
        // which would make the ratio meaningless.
        if rk4_fine > 1e-14 {
            let ratio = rk4_coarse / rk4_fine;
            assert!(
                ratio > 4.0,
                "halving the timestep should cut the drift by much more than \
                 the factor of 2 a first-order method gives; got {ratio}"
            );
        }
    }

    #[test]
    fn deriv_expmap_and_bortz_coef_match_hand_derived_values() {
        // At zero rotation the correction is the identity.
        let v = [0.3, -0.7, 1.1];
        assert_close(&deriv_expmap([0.0; 3], v), &v, 1e-15, "zero rotation");
        // The Bortz coefficient's two branches meet at `1.75^2 = 3.0625`: the
        // nine-term polynomial below, the closed form at or above. They agree
        // only to about 3.2e-7 there, which is the truncation error of the
        // example's own coefficients at the top of their range and not a
        // transcription mistake -- the polynomial is chosen for the
        // small-angle regime, where the closed form loses all significance,
        // and 1.75 rad is the far end of it. The bound below records the
        // measured discontinuity rather than wishing it away; anything much
        // tighter would be asserting a property the formulation does not have.
        let just_below = 3.0624_f64;
        let just_above = 3.0626_f64;
        let x = just_above.sqrt();
        let closed = (1.0 - (0.5 * x) / (0.5 * x).tan()) / just_above;
        let jump = (bortz_coef(just_below) - bortz_coef(just_above)).abs();
        assert!(
            jump < 1e-6,
            "the two branches disagree by {jump} at the switch: {} vs {}",
            bortz_coef(just_below),
            bortz_coef(just_above)
        );
        assert!(
            jump > 1e-8,
            "the discontinuity is expected to be around 3e-7; got {jump}, which \
             suggests the coefficients changed"
        );
        assert!((bortz_coef(just_above) - closed).abs() < 1e-15);
        // Small-angle limit: the coefficient tends to 1/12.
        assert!((bortz_coef(0.0) - 1.0 / 12.0).abs() < 1e-15);
        // A rotation parallel to the velocity leaves it unchanged, because both
        // cross products vanish.
        let r = [0.0, 0.0, 0.4];
        let along = [0.0, 0.0, 2.0];
        assert_close(&deriv_expmap(r, along), &along, 1e-15, "parallel");
    }

    // ---------------------------------------------------------------------
    // Multi-entity compilation (`SPECS.md` Section 9.8.1 item 5,
    // `TODO(ME-05)`; `specs/13-multi-entity-worlds.md` 13.1).
    //
    // Appendix B S-12 asks whether the reading that this module needs no
    // change for a second kinematic tree — it already carries a per-tree
    // `rootid` and one reference point per tree — is actually true of its
    // recursions, its factorization and the rows built over them, and it fixes
    // the order: build the two-entity model and step it before choosing where
    // the description lives. These tests are that measurement. Each one
    // compares a two-entity model against the two single-entity models it was
    // composed from with `assert_eq!` on `f64`, not a tolerance: the claim is
    // bit-for-bit agreement, because index arithmetic cannot change an
    // arithmetic result, and a tolerance would hide it if it did.
    // ---------------------------------------------------------------------

    /// `q` or `qd` for a two-entity model from the two single-entity vectors,
    /// which is the span arithmetic a caller does.
    fn join(a: &[f64], b: &[f64]) -> Vec<f64> {
        let mut out = a.to_vec();
        out.extend_from_slice(b);
        out
    }

    #[test]
    fn one_profile_compiles_to_the_present_single_entity_model() {
        // The constraint on the description form C-31 picks, and the reason
        // `from_profiles` is a fold over the unchanged `from_profile`.
        let profile = three_link_chain();
        let one = CompositeModel::from_profile(&profile);
        let composed = CompositeModel::from_profiles(&[&profile]);
        assert_eq!(composed.nq, one.nq);
        assert_eq!(composed.nv(), one.nv());
        assert_eq!(composed.gravity, one.gravity);
        assert_eq!(composed.dof_ext_of_int, one.dof_ext_of_int);
        assert_eq!(composed.qpos_ext_of_int, one.qpos_ext_of_int);
        assert_eq!(composed.tree.dof_parentid, one.tree.dof_parentid);
        assert_eq!(composed.tree.dof_bodyid, one.tree.dof_bodyid);
        assert_eq!(composed.tree.rownnz, one.tree.rownnz);
        assert_eq!(composed.tree.rowadr, one.tree.rowadr);
        assert_eq!(composed.tree.colind, one.tree.colind);
        assert_eq!(composed.tree.nc, one.tree.nc);
        assert_eq!(composed.bodies.len(), one.bodies.len());
        for (b, (got, want)) in composed.bodies.iter().zip(&one.bodies).enumerate() {
            assert_eq!(got.parent, want.parent, "parent of body {b}");
            assert_eq!(got.rootid, want.rootid, "rootid of body {b}");
            assert_eq!(got.dof_adr, want.dof_adr, "dof_adr of body {b}");
            assert_eq!(got.qpos_adr, want.qpos_adr, "qpos_adr of body {b}");
            assert_eq!(got.ext_dof_adr, want.ext_dof_adr, "ext_dof_adr of body {b}");
            assert_eq!(
                got.ext_qpos_adr, want.ext_qpos_adr,
                "ext_qpos_adr of body {b}"
            );
        }
        // One entity, one span, covering everything.
        assert_eq!(one.entity_count(), 1);
        assert_eq!(composed.entities, one.entities);
        assert_eq!(
            composed.entities[0],
            EntitySpan {
                body_adr: 0,
                body_num: one.bodies.len(),
                q_adr: 0,
                q_num: one.nq,
                v_adr: 0,
                v_num: one.nv(),
            }
        );
    }

    #[test]
    fn two_entities_own_contiguous_spans_in_a_stable_order() {
        let profile = three_link_chain();
        let one = CompositeModel::from_profile(&profile);
        let two = CompositeModel::from_profiles(&[&profile, &profile]);
        assert_eq!(two.entity_count(), 2);
        assert_eq!(two.nq, 2 * one.nq);
        assert_eq!(two.nv(), 2 * one.nv());

        let a = *two.entity(0).expect("entity 0");
        let b = *two.entity(1).expect("entity 1");
        assert_eq!(a.q_adr, 0);
        assert_eq!(a.v_adr, 0);
        // Contiguous and exhaustive: the second span starts where the first
        // ends, and together they cover the state.
        assert_eq!(b.q_adr, a.q_adr + a.q_num);
        assert_eq!(b.v_adr, a.v_adr + a.v_num);
        assert_eq!(b.body_adr, a.body_adr + a.body_num);
        assert_eq!(a.q_num + b.q_num, two.nq);
        assert_eq!(a.v_num + b.v_num, two.nv());
        assert_eq!(a.body_num + b.body_num, two.bodies.len());
        assert!(two.entity(2).is_none());

        for body in 0..two.bodies.len() {
            let expected = usize::from(body >= a.body_num);
            assert_eq!(
                two.entity_of_body(body),
                Some(expected),
                "entity of body {body}"
            );
        }
        for dof in 0..two.nv() {
            let expected = usize::from(dof >= a.v_num);
            assert_eq!(
                two.entity_of_dof(dof),
                Some(expected),
                "entity of dof {dof}"
            );
        }
        assert_eq!(two.entity_of_body(two.bodies.len()), None);
        assert_eq!(two.entity_of_dof(two.nv()), None);

        // The entity-indexed accessor of 13.1 item 2: one state vector, read
        // one entity at a time.
        let qa = vec![0.3, -0.7, 1.1];
        let qb = vec![-0.2, 0.5, 0.9];
        let q = join(&qa, &qb);
        assert_eq!(two.entity_q(0, &q), Some(&qa[..]));
        assert_eq!(two.entity_q(1, &q), Some(&qb[..]));
        assert_eq!(two.entity_qd(1, &q), Some(&qb[..]));
        assert_eq!(two.entity_q(2, &q), None);
    }

    #[test]
    fn two_entities_make_the_mass_matrix_block_diagonal() {
        let profile = three_link_chain();
        let one = CompositeModel::from_profile(&profile);
        let two = CompositeModel::from_profiles(&[&profile, &profile]);

        let qa = [0.3, -0.7, 1.1];
        let qb = [-0.2, 0.5, 0.9];
        let pos_a = position(&one, &qa).expect("first entity");
        let pos_b = position(&one, &qb).expect("second entity");
        let pos = position(&two, &join(&qa, &qb)).expect("two entities");

        let n = one.nv();
        let m = full_m(&two.tree, &crb(&two, &pos));
        let ma = full_m(&one.tree, &crb(&one, &pos_a));
        let mb = full_m(&one.tree, &crb(&one, &pos_b));
        for i in 0..2 * n {
            for j in 0..2 * n {
                let got = m[i * 2 * n + j];
                let want = if i < n && j < n {
                    ma[i * n + j]
                } else if i >= n && j >= n {
                    mb[(i - n) * n + (j - n)]
                } else {
                    // Two entities not in contact are dynamically
                    // independent, so the off-diagonal blocks are not
                    // small — they are zero.
                    0.0
                };
                assert_eq!(
                    got, want,
                    "M[{i}][{j}] of the two-entity model is {got}, expected {want}"
                );
            }
        }
    }

    #[test]
    fn two_entities_step_exactly_as_two_separate_models_do() {
        let profile = three_link_chain();
        let one = CompositeModel::from_profile(&profile);
        let two = CompositeModel::from_profiles(&[&profile, &profile]);

        let qa = vec![0.3, -0.7, 1.1];
        let qb = vec![-0.2, 0.5, 0.9];
        let qda = vec![0.1, 0.2, -0.3];
        let qdb = vec![-0.4, 0.05, 0.6];
        let taua = vec![1.0, -2.0, 0.5];
        let taub = vec![-0.25, 0.75, 3.0];

        let pos_a = position(&one, &qa).expect("first entity");
        let pos_b = position(&one, &qb).expect("second entity");
        let pos = position(&two, &join(&qa, &qb)).expect("two entities");

        // The position stage is per body, so the second entity's entries must
        // be what the single-entity model computes, to the bit.
        let shift = one.bodies.len();
        for b in 0..shift {
            assert_eq!(pos.xpos[b], pos_a.xpos[b], "xpos of entity 0 body {b}");
            assert_eq!(pos.xmat[b], pos_a.xmat[b], "xmat of entity 0 body {b}");
            assert_eq!(
                pos.subtree_com[b], pos_a.subtree_com[b],
                "subtree_com of entity 0 body {b}"
            );
            assert_eq!(
                pos.cinert[b], pos_a.cinert[b],
                "cinert of entity 0 body {b}"
            );
            assert_eq!(
                pos.xpos[b + shift],
                pos_b.xpos[b],
                "xpos of entity 1 body {b}"
            );
            assert_eq!(
                pos.xmat[b + shift],
                pos_b.xmat[b],
                "xmat of entity 1 body {b}"
            );
            assert_eq!(
                pos.subtree_com[b + shift],
                pos_b.subtree_com[b],
                "subtree_com of entity 1 body {b}"
            );
        }

        let bias = rne(&two, &pos, &join(&qda, &qdb), None).expect("two-entity bias");
        let bias_a = rne(&one, &pos_a, &qda, None).expect("entity 0 bias");
        let bias_b = rne(&one, &pos_b, &qdb, None).expect("entity 1 bias");
        assert_eq!(bias, join(&bias_a, &bias_b), "qfrc_bias");

        let acc =
            forward_dynamics(&two, &pos, &join(&qda, &qdb), &join(&taua, &taub)).expect("two");
        let acc_a = forward_dynamics(&one, &pos_a, &qda, &taua).expect("entity 0");
        let acc_b = forward_dynamics(&one, &pos_b, &qdb, &taub).expect("entity 1");
        assert_eq!(acc, join(&acc_a, &acc_b), "qacc");

        let diag = inverse_inertia_diagonal(&two, &pos).expect("two-entity inverse inertia");
        let diag_a = inverse_inertia_diagonal(&one, &pos_a).expect("entity 0");
        let diag_b = inverse_inertia_diagonal(&one, &pos_b).expect("entity 1");
        assert_eq!(diag, join(&diag_a, &diag_b), "M^-1 diagonal");
    }

    #[test]
    fn two_free_entities_keep_the_free_joint_convention_per_entity() {
        // 13.1 item 4: the `Free`-joint convention applies per entity,
        // unchanged and without exception — two root velocity spans are the
        // same layout at different offsets.
        let profile = free_body(2.0, (0.1, 0.2, 0.3));
        let one = CompositeModel::from_profile(&profile);
        let two = CompositeModel::from_profiles(&[&profile, &profile]);
        assert_eq!(one.nq, 7);
        assert_eq!(two.nq, 14);
        assert_eq!(two.nv(), 12);

        // 13.1 item 3: the placement enters as the root body's initial `q`,
        // inside that entity's own span. Nothing else distinguishes them.
        let qa = vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0];
        let qb = vec![0.6, -0.3, 2.0, 1.0, 0.0, 0.0, 0.0];
        let qda = vec![0.2, 0.0, 0.0, 0.0, 0.0, 0.5];
        let qdb = vec![0.0, -0.1, 0.0, 0.3, 0.0, 0.0];

        let mut state = CompositeState::at_rest(join(&qa, &qb), two.nv());
        state.qd = join(&qda, &qdb);
        let mut state_a = CompositeState::at_rest(qa.clone(), one.nv());
        state_a.qd = qda.clone();
        let mut state_b = CompositeState::at_rest(qb.clone(), one.nv());
        state_b.qd = qdb.clone();

        let dt = 1e-3;
        let tau = vec![0.0; two.nv()];
        let tau_one = vec![0.0; one.nv()];
        for _ in 0..50 {
            state.step(&two, &tau, dt).expect("two-entity step");
            state_a.step(&one, &tau_one, dt).expect("entity 0 step");
            state_b.step(&one, &tau_one, dt).expect("entity 1 step");
        }
        assert_eq!(state.q, join(&state_a.q, &state_b.q), "q after 50 steps");
        assert_eq!(
            state.qd,
            join(&state_a.qd, &state_b.qd),
            "qd after 50 steps"
        );

        let ke = state
            .kinetic_energy(&two)
            .expect("two-entity kinetic energy");
        let ke_a = state_a.kinetic_energy(&one).expect("entity 0");
        let ke_b = state_b.kinetic_energy(&one).expect("entity 1");
        assert!(
            (ke - (ke_a + ke_b)).abs() <= 1e-15 * (1.0 + ke.abs()),
            "kinetic energy {ke} is not the sum {ke_a} + {ke_b}"
        );
    }

    #[test]
    fn two_g1_entities_compile_and_step_through_the_composite_path() {
        // The fixture C-31 closes on: two floating-base G1s, 35 degrees of
        // freedom each, in one state vector.
        let profile =
            robot_model::fixtures::unitree_g1_29dof_floating_base().expect("the G1 fixture");
        let one = CompositeModel::from_profile(&profile);
        let two = CompositeModel::from_profiles(&[&profile, &profile]);
        assert_eq!(two.entity_count(), 2);
        assert_eq!(two.nv(), 2 * one.nv());
        assert_eq!(two.nq, 2 * one.nq);

        let mut qa = vec![0.0; one.nq];
        qa[2] = 0.8;
        qa[3] = 1.0;
        let mut qb = qa.clone();
        // The second entity's root placement: 1.5 m away, turned to face it.
        qb[0] = 1.5;
        qb[3] = 0.0;
        qb[6] = 1.0;

        let pos_a = position(&one, &qa).expect("entity 0");
        let pos_b = position(&one, &qb).expect("entity 1");
        let pos = position(&two, &join(&qa, &qb)).expect("two entities");
        let shift = one.bodies.len();
        for b in 0..shift {
            assert_eq!(pos.xpos[b], pos_a.xpos[b], "xpos of entity 0 body {b}");
            assert_eq!(
                pos.xpos[b + shift],
                pos_b.xpos[b],
                "xpos of entity 1 body {b}"
            );
        }

        let zeros_one = vec![0.0; one.nv()];
        let zeros_two = vec![0.0; two.nv()];
        let acc = forward_dynamics(&two, &pos, &zeros_two, &zeros_two).expect("two entities");
        let acc_a = forward_dynamics(&one, &pos_a, &zeros_one, &zeros_one).expect("entity 0");
        let acc_b = forward_dynamics(&one, &pos_b, &zeros_one, &zeros_one).expect("entity 1");
        assert_eq!(acc, join(&acc_a, &acc_b), "qacc on the two-entity G1");
    }
}
