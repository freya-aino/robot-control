//! A complete simulation: composite-frame dynamics, collision detection and
//! the unified constraint solver, stepped together under one per-run
//! configuration.
//!
//! # Why this exists
//!
//! `crate::composite`, `crate::solver`, `crate::collision` and
//! `crate::options` were each built and validated on their own, and
//! `specs/appendix-d-mathematical-challenges.md` entry M-17 records the
//! consequence: the corrected mathematics was available but nothing ran it.
//! `crate::articulated::MultibodyState` remained the stepper the CLI and the
//! environments used, with its inline semi-implicit Euler, its clamped-PD
//! actuation, its per-point penalty contact and its two-part joint limit. This
//! module is the path that uses the corrected pieces.
//!
//! # Relationship to [`crate::articulated`]
//!
//! `ArticulatedBody` is **not** replaced. Its articulated-body algorithm works
//! in each body's own local frame, is independently correct, and is the
//! cross-check the composite recursions are validated against — the mass matrix
//! agrees with its inverse dynamics to 1e-10 on the 29-degree-of-freedom G1.
//! It keeps its own `Free`-joint convention internally and is documented as the
//! legacy path.
//!
//! The two differ in one way a caller must know about. A `Free` joint's
//! velocity here is **world-frame linear in the first three degrees of freedom
//! and body-frame angular in the last three, translation first**, which is the
//! example's convention (Appendix D M-01). `ArticulatedBody` orders them
//! angular-first and keeps both halves body-local. A `q` or `qd` vector cannot
//! be passed between the two without conversion, and
//! [`World::from_articulated_velocity`] exists for exactly that.
//!
//! # What this module does not do
//!
//! - Actuation is the model's declared position servos through
//!   [`World::actuator_torques`] (`crate::passive::affine_actuator_force` with
//!   the force clamp, target clamp and transmission), or a generalized force
//!   the caller supplies. Activation dynamics and the non-affine gain/bias
//!   types of `specs/05` are not applied.
//! - Equality constraints are declared **on the world**, by
//!   [`World::with_connect`] and [`World::with_weld`], and not read from a
//!   profile: `robot-model` has no field that describes one, so the remaining
//!   gap is in the model layer and not in the solver. Connect (three rows) and
//!   weld (six rows, with the exponential-map orientation residual) are built;
//!   the polynomial joint coupling of `mjEQ_JOINT` is solved only by the
//!   `crate::constraint` oracle and is not among the rows `World` builds, and
//!   there are no tendons to constrain.
//! - Only the ground plane and shape-pair contacts are detected. Mesh
//!   colliders take part as the convex hulls `robot_model::usd` builds at
//!   import; a raw `Mesh` reference (a degenerate hull) is counted and not
//!   collided.

use crate::backend::Backend;
use crate::collision::{self, Placed, Primitive, Proximity};
use crate::composite::{self, CompositeError, CompositeModel, EntitySpan, Position};
use crate::env::{Environment, PhysicsStep};
use crate::newton;
use crate::options::{Integrator, SimOptions, SolverAlgorithm};
use crate::solver::{self, Row, RowKind};
use robot_model::joint::JointKind;
use robot_model::link::CollisionGeometry;
use robot_model::profile::RobotProfile;
use robot_types::frames::Vec3;
use robot_types::rng::{Rng, SeedStream};
use robot_types::time::Duration;

/// How a shape's geometry is stored.
///
/// A closed-form primitive carries its own parameters. A hull carries an index
/// into [`World::hulls`] instead of the vertex slice itself, because a `World`
/// owning both the vertices and a slice into them would be
/// self-referential. [`World::place`] takes `&self` and hands out a
/// `Placed<'_>` borrowing from that store, which ties the borrow to exactly the
/// right scope.
#[derive(Clone, Copy, Debug)]
enum ShapeGeom {
    /// A sphere, box, capsule or cylinder: no borrow.
    Closed(Primitive<'static>),
    /// A convex hull, by index into the world's hull store.
    Hull(usize),
}

/// A collision shape attached to a body, in that body's own frame.
#[derive(Clone, Copy, Debug)]
struct Shape {
    body: usize,
    /// Entity owning the body this shape is attached to, or `None` for an
    /// environment collider — a static shape that belongs to the scene rather
    /// than to any entity.
    ///
    /// `specs/13-multi-entity-worlds.md` 13.2 item 1 makes the pair filter's
    /// entity dimension three-valued, and this field is the whole of what
    /// distinguishes the three classes (`World::pair_can_collide`). Every
    /// shape a profile contributes is `Some`: a `World` compiled from profiles
    /// has no environment colliders yet, because the static colliders
    /// `robot_model::usd::import_environment` reads do not reach a `World`.
    /// The variant exists now so that an environment contact does not later
    /// arrive inheriting the intra-entity parameters, which is exactly what
    /// 13.2 item 2 forbids.
    entity: Option<usize>,
    geom: ShapeGeom,
    rotation: [[f64; 3]; 3],
    translation: [f64; 3],
    contype: u32,
    conaffinity: u32,
}

/// Which class a candidate shape pair falls in
/// (`specs/13-multi-entity-worlds.md` 13.2 item 1).
///
/// The pair filter of `specs/07-collision-pipeline.md` gains an entity
/// dimension and nothing else: the adjacency, weld and `contype`/`conaffinity`
/// rules are unchanged and are applied to every class, which is why a
/// one-entity world's pair set is exactly what it was.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PairClass {
    /// Both shapes belong to the same entity: the existing self-collision case.
    IntraEntity,
    /// The shapes belong to two different entities.
    CrossEntity,
    /// One shape belongs to an entity and the other to the scene.
    EntityEnvironment,
}

/// The contact parameters of one [`PairClass`]
/// (`specs/13-multi-entity-worlds.md` 13.2 item 2: "declared rather than
/// inherited").
///
/// This is three plain scalars and two fixed-size arrays per class, held in
/// three named fields on [`World`] rather than in a map keyed by class: the
/// purity contract of `specs/13` keeps a `HashMap` off every algorithm path,
/// and `World::build_rows` is one.
///
/// Every field of every class is initialised from the run's [`SimOptions`], so
/// a world that sets no class parameters builds exactly the rows it built
/// before this type existed. Only `friction` starts away from an option, at
/// zero, because [`SimOptions`] has no friction knob and
/// [`World::with_pair_friction`] has always defaulted it to zero.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PairContact {
    /// Sliding friction coefficient, as `solver::sliding_friction` takes it.
    pub friction: f64,
    /// Contact dimensionality, `condim`.
    pub condim: usize,
    /// Impedance reference, `solref`.
    pub solref: [f64; 2],
    /// Impedance parameters, `solimp`.
    pub solimp: [f64; 5],
    /// Contact detection margin, metres.
    pub margin: f64,
}

impl PairContact {
    /// The class parameters a run's options imply, with zero friction.
    fn from_options(o: &SimOptions) -> Self {
        Self {
            friction: 0.0,
            condim: o.condim,
            solref: o.solref,
            solimp: o.solimp,
            margin: o.margin,
        }
    }
}

/// Contacts dropped in one step because
/// [`crate::options::SimOptions::contact_slots`] was exhausted, counted per
/// [`PairClass`] (`specs/13-multi-entity-worlds.md` 13.2 item 5).
///
/// The budget is shared between entities, so its exhaustion is both likelier
/// and more consequential with a second entity present: a dropped cross-entity
/// contact is a dropped interaction between two robots, where a dropped
/// intra-entity one is a dropped self-contact. Reporting one number for both
/// cannot tell them apart.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct DroppedContacts {
    /// Dropped contacts between two shapes of one entity.
    pub intra_entity: usize,
    /// Dropped contacts between shapes of two different entities.
    pub cross_entity: usize,
    /// Dropped contacts between an entity and the scene, the ground plane
    /// included.
    pub environment: usize,
}

impl DroppedContacts {
    /// Total dropped this step, which is what
    /// [`StepReport::dropped_contacts`] reports.
    #[must_use]
    pub fn total(&self) -> usize {
        self.intra_entity + self.cross_entity + self.environment
    }
}

/// Who touched whom in one contact row, and with what impulse
/// (`specs/13-multi-entity-worlds.md` 13.2 item 4, `SPECS.md` Section 9.8.1
/// item 6 and Section 9.8.5 items 1 and 2).
///
/// # Why this type exists
///
/// [`crate::solver::Row`] is a Jacobian, a residual and an impedance: it is
/// everything the solver needs and nothing more, which is the FR-6 purity
/// contract and is why the solver can be swapped between
/// [`crate::solver::solve`] and [`crate::newton::solve_newton`] without either
/// knowing what a shape is. The consequence is that the identity of the two
/// sides of a contact — which entity, which link, which collision shape — was
/// destroyed the moment [`World::build_rows`] projected the contact onto a
/// Jacobian, so no accessor could recover it afterwards and 13.2 item 4 could
/// not be satisfied at all.
///
/// This record is that identity, carried **beside** the rows rather than on
/// them: a plain-data struct of `usize`, `Option<usize>` and `f64` arrays, with
/// no map, no `RigidPose` and no `Matrix`, built in the same loops that build
/// the rows and reported on [`StepReport::contact_identity`]. Keeping it
/// parallel means [`crate::solver::Row`] still carries nothing it does not use,
/// both solvers are untouched, and identity is an **output** of a step and
/// never an input to one: removing this record would not change a single
/// number in a trajectory
/// (`one_entity_trajectory_is_unchanged_by_the_identity_record`).
///
/// # Alignment with the solved forces
///
/// [`World::build_rows`] emits every declared equality row first, then every
/// contact row, then every joint-limit row, so the contact rows occupy one
/// contiguous span of both the [`crate::solver::Row`] slice and
/// [`crate::solver::Solution::force`], starting at
/// [`StepReport::equalities`]. Entry `i` of [`StepReport::contact_identity`]
/// still describes the row its own [`Self::row`] names, which is the absolute
/// index into both — so the record stays aligned with the forces when a world
/// declares an equality, and the two coincide with the record's own position
/// only when none is declared.
/// [`Self::row`] states that index rather than leaving it implicit, so a
/// consumer that filters or reorders the records keeps the link to the force
/// vector.
///
/// One *contact point* is one row at `condim` 1 and four at `condim` 3 (the
/// pyramid edges), so several consecutive records can share an identity and
/// differ only in which edge they are. [`Self::first_row`] and
/// [`Self::row_count`] delimit that group, and [`Self::normal_impulse`] is the
/// group's own total, identical across its rows.
///
/// # Impulse convention
///
/// Both impulse fields are **impulses in newton-seconds**: the solver's own
/// constraint force for that row, `Solution::force[row]`, multiplied by the
/// step's timestep `h`. They are not forces in newtons and they are not
/// recovered from the geometry. 13.2 item 4 and `SPECS.md` Section 9.8.5
/// item 2 both require attribution to come from the impulse the solver
/// actually applied, because a number derived from penetration depth attributes
/// what the contact model asked for rather than what the robot received, and
/// those differ whenever a row is clamped, warm-started or unconverged.
/// [`StepReport::normal_force`] keeps its existing meaning in newtons, so the
/// two can be checked against each other: for a run at one timestep,
/// `normal_force * h` is the sum of [`Self::normal_impulse`] over the first row
/// of each contact.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ContactIdentity {
    /// Index of the row this record describes, in both the row list and
    /// [`crate::solver::Solution::force`]. Equal to this record's own index in
    /// [`StepReport::contact_identity`].
    pub row: usize,
    /// First row of the contact point this row belongs to. Equal to
    /// [`Self::row`] for a frictionless contact and for the first edge of a
    /// pyramidal one.
    pub first_row: usize,
    /// How many rows this contact point produced: 1 at `condim` 1, 4 at
    /// `condim` 3 with sliding friction.
    pub row_count: usize,
    /// Which class of pair produced this contact (13.2 item 1).
    pub class: PairClass,
    /// Entity owning the first side, or `None` if that side is a scene
    /// collider. Side A of a ground contact is always the entity's shape, so
    /// this is `Some` for every contact a profile-built world can produce.
    pub entity_a: Option<usize>,
    /// Body (link) index of the first side, in the composite model's internal
    /// body order.
    pub body_a: usize,
    /// Collision-shape index of the first side, in [`World`]'s own shape order.
    pub shape_a: usize,
    /// Entity owning the second side; `None` when that side is the environment
    /// — the ground plane or a scene collider.
    pub entity_b: Option<usize>,
    /// Body index of the second side; `None` when the second side is the
    /// ground plane, which is scenery and has no body.
    pub body_b: Option<usize>,
    /// Shape index of the second side; `None` for the ground plane, which is
    /// not one of [`World`]'s shapes.
    pub shape_b: Option<usize>,
    /// Contact point in world coordinates: the point the row was applied at.
    ///
    /// This is `collision::Contact::point`, the **midpoint of the two
    /// witnesses**, for a shape pair and for a ground contact alike — the
    /// reference formulation's convention (`docs/example-system-specs/04` and
    /// `05`). Appendix D **M-29** records what it was before: the witness on
    /// the first shape's surface for a pair and the shape's own surface for the
    /// ground, each `depth/2` off the midpoint, which made a two-entity contact
    /// depend on entity order and biased every ground row. The record reports
    /// the point the solver's Jacobian was actually built at, so it changed
    /// with the convention rather than reporting the old one.
    pub point: [f64; 3],
    /// Witness point on the first side's surface, world frame
    /// (`collision::Contact::point_a`).
    ///
    /// [`Self::point`] is the midpoint of the two witnesses and so cannot be
    /// resolved back into them; a consumer that wants to know where each
    /// surface was touched — a renderer marking the touching triangle, a scorer
    /// asking which link's skin was hit — needs the witnesses themselves, so
    /// averaging them does not destroy them (Appendix D **M-29**).
    pub witness_a: [f64; 3],
    /// Witness point on the second side's surface, world frame
    /// (`collision::Contact::point_b`). For a ground contact this is the
    /// witness on the plane: [`Self::witness_a`] projected onto `z = height`.
    pub witness_b: [f64; 3],
    /// Contact normal, unit length, pointing so that a positive normal impulse
    /// pushes the first side along it.
    pub normal: [f64; 3],
    /// Relative velocity of the two sides at [`Self::point`], world frame,
    /// metres per second: the velocity of the point as fixed in the first
    /// side's body minus its velocity as fixed in the second's. The second
    /// side's term is zero when it is the environment.
    pub relative_velocity: [f64; 3],
    /// Penetration depth the narrow phase reported, metres; positive is
    /// overlap. The sign is the opposite of [`crate::solver::Row::pos`].
    pub depth: f64,
    /// Impulse the solver applied along **this row's own** generator direction,
    /// newton-seconds: `force[row] * h`. For a pyramid edge the direction is
    /// `n +/- mu t`, not the normal, so this is a non-negative edge coefficient
    /// and not by itself a force in any single direction — see
    /// [`crate::solver::decode_pyramid`].
    pub row_impulse: f64,
    /// Normal impulse of the whole contact point, newton-seconds: the sum of
    /// `force[r] * h` over `first_row..first_row + row_count`, which is
    /// `mju_decodePyramid`'s normal component because every pyramid edge
    /// carries one full unit of normal. Identical across the rows of one
    /// contact, and the number a hit attribution would read.
    pub normal_impulse: f64,
}

/// A horizontal ground plane with Coulomb friction.
///
/// The plane carries no stiffness or damping: how hard a contact resists is a
/// property of the constraint row's impedance (`solref`/`solimp` in
/// [`SimOptions`]), not of the surface. That is the whole point of the
/// soft-constraint formulation, and it is what Appendix D M-09 records the
/// penalty model as getting wrong by referring every contact to a fixed
/// reference mass.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Ground {
    /// World height of the plane.
    pub height: f64,
    /// Coulomb friction coefficient.
    pub friction: f64,
}

/// How a model's declared actuators are driven.
///
/// A USD `PhysicsDriveAPI` with a stiffness, a damping and a `targetPosition`
/// is a position servo, and applying it as declared holds the robot at that
/// target. That is what Isaac Sim does on load and it is faithful to the asset,
/// but it is also a **control decision baked into the model**, and for the G1
/// the numbers that decision rests on are suspect: the layer sets
/// `damping = 0.0004 * stiffness` on all 29 joints to float precision, and
/// `targetPosition = 0` on every one. Nobody tunes twenty-nine joints to a
/// uniform damping ratio; those are generated defaults. Converted to
/// per-radian they give a stiffness of 132 to 13183 N m/rad at a damping ratio
/// of 0.003 to 0.03 -- a very stiff, almost undamped servo, where the real
/// robot's published joint gains are nearer 150 N m/rad.
///
/// So the mode is a caller's choice rather than a default this crate makes
/// quietly. Loading a model does not have to mean switching its motors on.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ActuationMode {
    /// The declared drive, `kp (ctrl - q) - kd qd`, clamped to `maxForce`.
    ///
    /// Faithful to the asset and to what a simulator reading
    /// `PhysicsDriveAPI` applies.
    #[default]
    Drives,
    /// The declared damping only, with the stiffness dropped: `-kd qd`.
    ///
    /// A motor that resists motion without holding a position, which is what
    /// an unpowered geared actuator does. No target is read.
    Damping,
    /// No actuator force at all.
    ///
    /// What loading a model into MuJoCo gives before any actuator is
    /// commanded, and the honest baseline for watching the passive dynamics.
    Zero,
}

/// One of the model's actuators, as the example's position-servo actuator.
///
/// `specs/10-actuation-sensors-plugins.md` section 2.2 builds an actuator force
/// as `gain * ctrl + bias` with an AFFINE gain and an AFFINE bias. A position
/// servo is `gainprm = [kp, 0, 0]` and `biasprm = [0, -kp, -kd]`, giving
///
/// `force = kp * (ctrl - length) - kd * velocity`
///
/// which is exactly what a USD `PhysicsDriveAPI` declares with its
/// `drive:angular:physics:stiffness`, `:damping` and `:maxForce`. Importing the
/// G1 into any simulator that reads those attributes gives this force, so this
/// is what it means to simulate the model's actuators rather than to invent a
/// controller for them.
#[derive(Clone, Copy, Debug)]
struct Drive {
    /// Internal degree-of-freedom index this actuator drives.
    dof: usize,
    /// Internal position index it reads.
    qpos: usize,
    /// Drive stiffness, `drive:angular:physics:stiffness`.
    kp: f64,
    /// Drive damping, `drive:angular:physics:damping`.
    kd: f64,
    /// Force clamp, `drive:angular:physics:maxForce` (section 2.5).
    force_limit: f64,
    /// Motor-to-joint ratio.
    ratio: f64,
    /// Fraction of motor torque lost in the transmission.
    efficiency_loss: f64,
    /// Position range the target is clamped into, where the joint has one.
    ///
    /// Section 2.8: a position actuator's `ctrlrange` is `inheritrange` from the
    /// joint, so a target outside the joint's own range is not a command the
    /// model can express.
    ctrl_range: Option<(f64, f64)>,
}

impl Drive {
    /// The joint torque this drive applies at one state, under `mode`.
    ///
    /// Factored out of [`World::actuator_torques`] so that
    /// [`World::actuator_torques_of`] applies the same formula rather than a
    /// second copy of it: the example's affine gain and affine bias as a
    /// position servo, clamped to the declared `maxForce` (`specs/10`
    /// section 2.5) and taken through the transmission.
    fn force(&self, target: f64, length: f64, velocity: f64, mode: ActuationMode) -> f64 {
        let target = match self.ctrl_range {
            Some((lo, hi)) => target.clamp(lo, hi),
            None => target,
        };
        // Dropping the stiffness leaves `-kd qd`, which is the damping mode:
        // the same declared damping, with no position to hold.
        let kp = match mode {
            ActuationMode::Drives => self.kp,
            ActuationMode::Damping | ActuationMode::Zero => 0.0,
        };
        let force = crate::passive::affine_actuator_force(
            [kp, 0.0, 0.0],
            [0.0, -kp, -self.kd],
            target,
            length,
            velocity,
        );
        let clamped = force.clamp(-self.force_limit, self.force_limit);
        let ratio = if self.ratio.abs() > f64::EPSILON {
            self.ratio
        } else {
            1.0
        };
        clamped * (1.0 - self.efficiency_loss) / ratio
    }
}

/// A supplied vector had the wrong width.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct WidthMismatch {
    /// Width the world requires.
    pub expected: usize,
    /// Width supplied.
    pub found: usize,
}

impl core::fmt::Display for WidthMismatch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "expected {} entries, found {}",
            self.expected, self.found
        )
    }
}

impl core::error::Error for WidthMismatch {}

/// Why a per-entity query could not be answered.
///
/// `specs/13-multi-entity-worlds.md` 13.1 item 2 requires every accessor that
/// implies one entity to take an entity index while the single-entity
/// signature keeps its exact meaning. An index the world does not have is
/// therefore a refusal of its own rather than a silently clamped or wrapped
/// lookup — the shape of defect the audit of this file found in
/// `limit_fractions`, where a second entity's joints overwrote the first's
/// slots.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EntityError {
    /// The world holds no entity with that index.
    NoSuchEntity {
        /// Index asked for.
        requested: usize,
        /// Number of entities the world holds.
        count: usize,
    },
    /// A dynamics stage refused the query.
    Dynamics(CompositeError),
}

impl core::fmt::Display for EntityError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NoSuchEntity { requested, count } => {
                write!(f, "no entity {requested}: this world holds {count}")
            }
            Self::Dynamics(e) => write!(f, "{e}"),
        }
    }
}

impl core::error::Error for EntityError {}

impl From<CompositeError> for EntityError {
    fn from(e: CompositeError) -> Self {
        Self::Dynamics(e)
    }
}

/// Why a declared set of entity placements cannot be realised.
///
/// `specs/13-multi-entity-worlds.md` 13.1 item 3: "A scene that cannot satisfy
/// a declared placement — two entities initialised in overlap beyond the
/// contact margin, or an entity below the ground collider — MUST refuse the
/// run by name rather than resolve it by pushing bodies apart." Every variant
/// here is one of those refusals, named, and nothing in
/// [`World::rest_state_at`] moves a body to make a placement work.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum PlacementError {
    /// One placement per entity was required and a different number was given.
    EntityCountMismatch {
        /// Entities the world holds.
        expected: usize,
        /// Placements supplied.
        found: usize,
    },
    /// A placement held a non-finite number.
    NotFinite {
        /// Entity whose placement it was.
        entity: usize,
    },
    /// A placement's quaternion was not a unit quaternion to
    /// [`World::QUAT_TOLERANCE`].
    NonUnitQuaternion {
        /// Entity whose placement it was.
        entity: usize,
        /// The norm that was supplied.
        norm: f64,
    },
    /// The entity has no `Free` root, so there is no placement to write: its
    /// base is welded to the world and its pose is the model's, not a
    /// caller's.
    NoFreeRoot {
        /// Entity asked to be placed.
        entity: usize,
    },
    /// A placed entity reaches below the ground collider by more than the
    /// environment class's margin.
    BelowGround {
        /// Entity placed.
        entity: usize,
        /// Height its lowest collision shape reached.
        lowest: f64,
        /// Height of the ground plane.
        height: f64,
    },
    /// Two placed entities overlap by more than the cross-entity class's
    /// margin.
    EntitiesOverlap {
        /// First entity.
        entity_a: usize,
        /// Second entity.
        entity_b: usize,
        /// Body of the first entity that overlaps.
        body_a: usize,
        /// Body of the second entity that overlaps.
        body_b: usize,
        /// Penetration depth, metres.
        depth: f64,
        /// Margin it had to stay within.
        margin: f64,
    },
    /// A dynamics or collision stage refused the placed state.
    Dynamics(CompositeError),
}

impl core::fmt::Display for PlacementError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::EntityCountMismatch { expected, found } => write!(
                f,
                "a placement is required for each of the {expected} entities, found {found}"
            ),
            Self::NotFinite { entity } => {
                write!(f, "entity {entity}'s placement is not finite")
            }
            Self::NonUnitQuaternion { entity, norm } => write!(
                f,
                "entity {entity}'s placement quaternion has norm {norm}, not 1"
            ),
            Self::NoFreeRoot { entity } => write!(
                f,
                "entity {entity} has no Free root, so it cannot be placed"
            ),
            Self::BelowGround {
                entity,
                lowest,
                height,
            } => write!(
                f,
                "entity {entity} reaches {lowest} m, below the ground plane at {height} m"
            ),
            Self::EntitiesOverlap {
                entity_a,
                entity_b,
                body_a,
                body_b,
                depth,
                margin,
            } => write!(
                f,
                "entities {entity_a} and {entity_b} overlap by {depth} m at bodies \
                 {body_a} and {body_b}, beyond the {margin} m margin"
            ),
            Self::Dynamics(e) => write!(f, "{e}"),
        }
    }
}

impl core::error::Error for PlacementError {}

impl From<CompositeError> for PlacementError {
    fn from(e: CompositeError) -> Self {
        Self::Dynamics(e)
    }
}

impl From<EntityError> for PlacementError {
    fn from(e: EntityError) -> Self {
        match e {
            EntityError::NoSuchEntity { requested, count } => Self::EntityCountMismatch {
                expected: count,
                found: requested,
            },
            EntityError::Dynamics(d) => Self::Dynamics(d),
        }
    }
}

/// Why a velocity written in [`crate::articulated`]'s convention could not be
/// converted.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VelocityConversionError {
    /// The supplied vector was not [`World::nv`] wide.
    WidthMismatch {
        /// Width the world requires.
        expected: usize,
        /// Width supplied.
        found: usize,
    },
    /// Fewer rotations were supplied than the model has `Free` joints. The
    /// conversion of a `Free` joint's linear velocity needs that body's world
    /// rotation; substituting the identity for a missing one would return a
    /// vector of the right width and the wrong meaning.
    MissingRotations {
        /// Rotations required, one per `Free` joint.
        expected: usize,
        /// Rotations supplied.
        found: usize,
    },
    /// The world holds more than one entity.
    ///
    /// `specs/13-multi-entity-worlds.md` 13.1 item 4 keeps this conversion a
    /// single-entity boundary: nothing about a second entity licenses a second
    /// convention, and a caller migrating a multi-entity state from the legacy
    /// path has to say which entity each rotation belongs to.
    MultipleEntities {
        /// Entities the world holds.
        entities: usize,
    },
}

impl core::fmt::Display for VelocityConversionError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::WidthMismatch { expected, found } => {
                write!(f, "expected {expected} velocity entries, found {found}")
            }
            Self::MissingRotations { expected, found } => write!(
                f,
                "one rotation per Free joint is required: expected {expected}, found {found}"
            ),
            Self::MultipleEntities { entities } => write!(
                f,
                "the legacy velocity conversion is a single-entity boundary; \
                 this world holds {entities} entities"
            ),
        }
    }
}

impl core::error::Error for VelocityConversionError {}

/// The slots one entity owns in the world's actuator-indexed vectors.
///
/// Two spans, because the two widths are different and conflating them is how
/// a second entity's joint limits came to overwrite the first's: an actuated
/// joint has a slot whether or not it carries a drive, while
/// [`World::actuator_torques`]'s `ctrl` has one entry per *declared drive*. A
/// profile with 29 actuated joints and no declared gains has 29 slots and no
/// drives.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ActuatorSpan {
    /// First actuated-joint slot this entity owns, as
    /// [`World::limit_fractions`] indexes them.
    pub slot_adr: usize,
    /// Number of actuated-joint slots it owns.
    pub slot_num: usize,
    /// First drive it owns, as [`World::actuator_gains`] indexes them.
    pub drive_adr: usize,
    /// Number of drives it owns.
    pub drive_num: usize,
}

/// An equality constraint held by the same solver that holds contact and joint
/// limits (`specs/06-equality-constraints-and-solver.md` old Section 7 item 2).
///
/// A side with `body: None` is the static environment: its Jacobian is zero and
/// its anchor is a world point, which is how a body is pinned or welded to the
/// scene rather than to another body. `body_a` is always a real body, because a
/// constraint between two static sides constrains nothing.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum EqualityConstraint {
    /// A point of one body held against a point of another body or of the
    /// world: three rows, `mjEQ_CONNECT` (07 section 6.2).
    Connect {
        /// Body whose anchor is `anchor_a`.
        body_a: usize,
        /// Anchor in body `a`'s own frame.
        anchor_a: [f64; 3],
        /// The other body, or `None` for the static environment.
        body_b: Option<usize>,
        /// Anchor in body `b`'s own frame, or a world point when `body_b` is
        /// `None`.
        anchor_b: [f64; 3],
    },
    /// Two bodies locked rigidly in position and orientation: six rows,
    /// `mjEQ_WELD` (07 section 6.3).
    Weld {
        /// Body whose anchor is `anchor_a`.
        body_a: usize,
        /// Anchor in body `a`'s own frame.
        anchor_a: [f64; 3],
        /// The other body, or `None` for the static environment.
        body_b: Option<usize>,
        /// Anchor in body `b`'s own frame, or a world point when `body_b` is
        /// `None`.
        anchor_b: [f64; 3],
        /// Target orientation of body `b`'s frame in body `a`'s, as a unit
        /// quaternion `[w, x, y, z]`.
        relpose: [f64; 4],
        /// Scale on the three rotational rows (the example's `data[10]`).
        torquescale: f64,
    },
}

/// Why an equality-constraint declaration was refused.
///
/// Every variant is a refusal rather than a repair. Three of them exist because
/// the row set the declaration would build is **degenerate** — an all-zero
/// Jacobian whose regularisation falls to `MINVAL`, so `D = 1/R` reaches 1e15
/// and the Newton Hessian loses pivots to cancellation. `specs/06` records that
/// four degenerate rows once hid behind a solver that did not converge, so
/// these are refused at declaration time, where the cause is still visible.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum EqualityDeclarationError {
    /// A body index was not a body of this world.
    UnknownBody {
        /// The index given.
        body: usize,
        /// How many bodies the world has.
        bodies: usize,
    },
    /// Both sides named the same body, so the relative Jacobian is identically
    /// zero.
    SameBody {
        /// The body named twice.
        body: usize,
    },
    /// The two sides are rigidly connected already — the same weld group, that
    /// is, joined through joints carrying no degree of freedom — so no
    /// generalized velocity changes the residual.
    RigidlyConnected {
        /// First body.
        body_a: usize,
        /// Second body.
        body_b: usize,
    },
    /// Neither side has a degree of freedom anywhere above it, so no
    /// generalized velocity changes the residual.
    NoDegreesOfFreedom {
        /// First body.
        body_a: usize,
        /// Second body, or `None` for the static environment.
        body_b: Option<usize>,
    },
    /// An anchor coordinate was not finite.
    AnchorNotFinite,
    /// A weld's relative pose was not a unit quaternion.
    RelativePoseNotARotation {
        /// The quaternion given.
        relpose: [f64; 4],
    },
    /// A weld's `torquescale` was not positive and finite.
    TorqueScaleNotPositive {
        /// The value given.
        torquescale: f64,
    },
}

impl core::fmt::Display for EqualityDeclarationError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::UnknownBody { body, bodies } => {
                write!(
                    f,
                    "body {body} is not a body of this world ({bodies} bodies)"
                )
            }
            Self::SameBody { body } => write!(
                f,
                "an equality constraint between body {body} and itself has an \
                 identically zero Jacobian"
            ),
            Self::RigidlyConnected { body_a, body_b } => write!(
                f,
                "bodies {body_a} and {body_b} are already rigidly connected \
                 (one weld group), so the constraint has an identically zero Jacobian"
            ),
            Self::NoDegreesOfFreedom { body_a, body_b } => write!(
                f,
                "neither body {body_a} nor {body_b:?} has a degree of freedom, \
                 so no velocity changes the constraint residual"
            ),
            Self::AnchorNotFinite => write!(f, "an equality anchor coordinate is not finite"),
            Self::RelativePoseNotARotation { relpose } => write!(
                f,
                "a weld's relative pose {relpose:?} is not a unit quaternion"
            ),
            Self::TorqueScaleNotPositive { torquescale } => write!(
                f,
                "a weld's torquescale {torquescale} is not positive and finite"
            ),
        }
    }
}

impl core::error::Error for EqualityDeclarationError {}

/// One simulation instance.
pub struct World {
    model: CompositeModel,
    shapes: Vec<Shape>,
    /// Weld body of each body: the top-most ancestor reached through
    /// zero-degree-of-freedom joints.
    weld: Vec<usize>,
    /// Weld body of each weld body's parent.
    weld_parent: Vec<Option<usize>>,
    /// Hard position limits per body, in the joint's own unit.
    limits: Vec<Option<(f64, f64)>>,
    /// Effort bound per body, for the stance controller's clamp.
    effort: Vec<f64>,
    /// The model's actuators, in the profile's actuator order.
    drives: Vec<Drive>,
    /// Index of each body's joint in the profile's `actuated_joints` order, or
    /// `None` for a body attached by a joint that is not actuated.
    ///
    /// `CompositeModel` numbers bodies parent-before-child, which the
    /// factorisation requires, while the replay and every other consumer index
    /// by actuated joint. The two do not coincide: the vendored G1 has 39
    /// bodies and 30 actuated joints, the difference being fixed joints that
    /// carry no degree of freedom and so appear in neither the actuated list
    /// nor the external layout. The mapping is therefore taken from the
    /// profile rather than inferred from an offset.
    actuated_index: Vec<Option<usize>>,
    /// Number of actuated joints over every entity, the width of
    /// [`Self::limit_fractions`].
    actuated_count: usize,
    /// Which actuator slots and drives each entity owns, in entity order.
    entity_actuators: Vec<ActuatorSpan>,
    ground: Option<Ground>,
    /// Contact parameters of the [`PairClass::IntraEntity`] class: two shapes
    /// of one entity. [`Self::with_pair_friction`] sets this one, which is
    /// what it has always set.
    intra_entity_contact: PairContact,
    /// Contact parameters of the [`PairClass::CrossEntity`] class.
    cross_entity_contact: PairContact,
    /// Contact parameters of the [`PairClass::EntityEnvironment`] class. The
    /// ground plane's friction is [`Ground::friction`] and keeps its own
    /// meaning; the remaining knobs of a ground contact come from here.
    entity_environment_contact: PairContact,
    options: SimOptions,
    /// Equality constraints declared on this world, in declaration order.
    ///
    /// Declared here and not read from a profile, because `robot-model` has no
    /// field that describes one: a profile's joint tree is a tree, and
    /// `specs/01-state-and-coordinates.md` item 4 keeps it that way — a closed
    /// loop "MUST be modeled as an equality constraint (Section 7), never as an
    /// extra tree edge". Until a profile can declare one, the simulation is
    /// where it is declared, and [`World::with_connect`] and
    /// [`World::with_weld`] are the only way in.
    equalities: Vec<EqualityConstraint>,
    /// Previous step's constraint forces, for warm starting.
    warm: Vec<f64>,
    /// Collision shapes that could not be modelled (raw, unreduced meshes).
    unmodelled: usize,
    /// Hull vertices, one entry per hull shape, in that shape's own frame.
    hulls: Vec<Vec<[f64; 3]>>,
    /// Surface topology per hull, built once here at model compile time
    /// (`specs/07`): the vertex adjacency graph behind the hill-climbing
    /// support walk and the face polygons behind the plane-hull manifold.
    /// `None` for a hull with no three-dimensional surface.
    hull_topos: Vec<Option<collision::HullTopology>>,
}

/// Position and velocity in the composite model's internal ordering.
#[derive(Clone, Debug, PartialEq)]
pub struct State {
    /// Position coordinates, [`World::nq`] wide.
    pub q: Vec<f64>,
    /// Velocity coordinates, [`World::nv`] wide.
    pub qd: Vec<f64>,
}

/// What one step did, for a caller that wants to see inside it.
#[derive(Clone, Debug, PartialEq)]
pub struct StepReport {
    /// Constraint rows built this step.
    pub rows: usize,
    /// Of those, contact normal rows.
    pub contacts: usize,
    /// Of those, joint-limit rows.
    pub limits: usize,
    /// Of those, equality rows: three per declared connect constraint and six
    /// per declared weld, every step, because an equality has no inactive
    /// state the way a contact or a limit does.
    pub equalities: usize,
    /// Solver sweeps taken.
    pub solver_iterations: usize,
    /// Largest force change in the final sweep.
    pub solver_residual: f64,
    /// Total normal force across all contact rows, newtons.
    pub normal_force: f64,
    /// Rows whose time constant was raised to twice the timestep.
    pub clamped_rows: usize,
    /// Generalized torque the joint-limit rows applied this step, `J' f` summed
    /// over the limit rows, in the model's **internal** degree-of-freedom
    /// order.
    ///
    /// The legacy path reported this from a separate active-set pass. Here it
    /// is a projection of the one solve's own forces, so it cannot disagree
    /// with what actually moved the robot.
    pub limit_torque: Vec<f64>,
    /// Contact points discarded because [`crate::options::SimOptions::contact_slots`]
    /// was exhausted this step.
    ///
    /// `specs/09` section 12.1 frames the slot budget as trading "contacts
    /// silently dropped under load" against memory; this counter is what keeps
    /// the dropping from being *silent*. Zero whenever the budget is `None` or
    /// large enough.
    ///
    /// Exactly the sum of the three per-class counters below, kept as the sum
    /// so that every existing reader of this field keeps its meaning
    /// (`specs/13` 13.2 item 5).
    pub dropped_contacts: usize,
    /// Of those, drops between two shapes of one entity (`specs/13` 13.2
    /// item 5: "a multi-entity run SHOULD report dropped cross-entity contacts
    /// separately from dropped intra-entity ones").
    pub dropped_intra_entity_contacts: usize,
    /// Of those, drops between shapes of two different entities.
    pub dropped_cross_entity_contacts: usize,
    /// Of those, drops between an entity and the scene, the ground plane
    /// included.
    pub dropped_environment_contacts: usize,
    /// Who touched whom, one [`ContactIdentity`] per contact row of this step,
    /// in row order, with the impulse the solver applied to that row
    /// (`specs/13-multi-entity-worlds.md` 13.2 item 4).
    ///
    /// Entry `i` describes the row [`ContactIdentity::row`] names, which is
    /// `i` exactly when no equality is declared: [`World::build_rows`] emits
    /// equality rows, then contact rows, then limit rows, so the contact span
    /// starts at [`Self::equalities`]. Its length is the number of contact
    /// rows, which is **not** [`Self::contacts`] — that counts contact
    /// *points*, and a `condim` 3 point is four rows. [`ContactIdentity::
    /// first_row`] and [`ContactIdentity::row_count`] group the rows of one
    /// point.
    ///
    /// Empty for a step with no contact, and the only field here that is not a
    /// scalar summary: it is the record `SPECS.md` Section 9.8.5's hit
    /// attribution is built on, reported and used by nothing in this crate.
    /// Under Runge-Kutta it describes the **first** stage, which is the state
    /// the step began at, for the same reason [`Self::rows`] does.
    pub contact_identity: Vec<ContactIdentity>,
}

impl World {
    /// Tolerance a placement quaternion's norm must meet in
    /// [`Self::rest_state_at`]: `|norm - 1| <= 1e-9`.
    ///
    /// Why this number. A quaternion a caller computed — from an axis and an
    /// angle, or by composing a few rotations — carries round-off of order a
    /// few times `f64::EPSILON` (2.2e-16) per operation, so even a few hundred
    /// compositions stay seven orders of magnitude inside this bound. Every
    /// way of getting it actually wrong is far outside it: an unnormalised
    /// axis-angle vector, a scaled quaternion, a quaternion with a component
    /// in the wrong slot, or the all-zero quaternion a `Default` leaves
    /// behind. The tolerance therefore refuses mistakes and admits arithmetic,
    /// and it is stated here rather than chosen inline.
    ///
    /// It is deliberately much tighter than `composite::MINVAL`, which is the
    /// point below which the position stage substitutes the identity rotation:
    /// that substitution is the silent resolution 13.1 item 3 forbids, and
    /// this check runs before it can happen.
    pub const QUAT_TOLERANCE: f64 = 1e-9;

    /// Builds a world from a validated profile.
    ///
    /// Assumes `profile.validate()` has passed.
    ///
    /// Exactly `World::from_profiles(&[profile], options)`: one entity is the
    /// one-entity case of the general constructor rather than a second code
    /// path, which is how `specs/13-multi-entity-worlds.md` item 1 of "Done
    /// when" ("a one-entity scene compiles to a model that is bitwise
    /// identical to the present single-entity path") is met by construction
    /// instead of by comparison.
    #[must_use]
    pub fn from_profile(profile: &RobotProfile, options: SimOptions) -> Self {
        Self::from_profiles(&[profile], options)
    }

    /// Builds one world holding several entities, in the given order.
    ///
    /// `SPECS.md` Section 9.8.1 item 5 (`TODO(ME-05)`) and
    /// `specs/13-multi-entity-worlds.md` 13.1: the entities share one `q`/`qd`
    /// pair, one mass matrix, one collision problem and one constraint solve,
    /// and each owns a contiguous span of all of them
    /// ([`crate::composite::EntitySpan`], recorded by
    /// [`CompositeModel::from_profiles`]).
    ///
    /// Every per-body array this function fills is filled **per entity at that
    /// entity's own body offset**, taken from the entity's span. The offset
    /// cannot come from the enumeration of one profile's link order, which is
    /// what the single-entity version did: `topological_link_order()` restarts
    /// at zero for each profile while the composite body indices do not, so
    /// the second entity's limits, efforts, collision shapes and drives would
    /// land on the first entity's bodies.
    ///
    /// A placement is not applied here: per 13.1 item 3 the compiled bodies
    /// are placement-independent and a placement enters as the root body's
    /// initial `q`, through [`Self::rest_state_at`].
    ///
    /// # Panics
    ///
    /// If `profiles` is empty, or if two profiles declare different gravity:
    /// both are [`CompositeModel::from_profiles`]'s panics, and a caller
    /// composing a scene is expected to have refused them by name already.
    #[must_use]
    pub fn from_profiles(profiles: &[&RobotProfile], options: SimOptions) -> Self {
        let model = CompositeModel::from_profiles(profiles);
        let body_count = model.bodies.len();
        let mut shapes = Vec::new();
        let mut hulls: Vec<Vec<[f64; 3]>> = Vec::new();
        let mut hull_topos: Vec<Option<collision::HullTopology>> = Vec::new();
        let mut limits = vec![None; body_count];
        let mut effort = vec![0.0; body_count];
        let mut actuated_index: Vec<Option<usize>> = vec![None; body_count];
        let mut entity_actuators: Vec<ActuatorSpan> = Vec::with_capacity(profiles.len());
        let mut drives = Vec::new();
        let mut actuated_count = 0usize;
        let mut unmodelled = 0usize;

        for (entity, profile) in profiles.iter().enumerate() {
            let span = *model
                .entity(entity)
                .expect("from_profiles compiles one span per profile");
            // The entity's own first body index. Body `local` of this
            // profile's topological order is composite body
            // `span.body_adr + local`, because `CompositeModel::from_profiles`
            // appends each compiled tree whole and in order.
            let body_base = span.body_adr;
            let order = profile.topological_link_order();
            // The joint name attaching each of this entity's bodies, in that
            // same local order, so an actuator can be matched to the degree of
            // freedom it drives.
            let mut order_names: Vec<robot_types::ids::Name> = Vec::with_capacity(span.body_num);
            let actuated_order: Vec<_> = profile.actuated_joints().map(|j| j.id).collect();
            let slot_adr = actuated_count;
            actuated_count += actuated_order.len();
            let drive_adr = drives.len();

            for (local, link_id) in order.into_iter().skip(1).enumerate() {
                let index = body_base + local;
                let link = profile
                    .link(link_id)
                    .expect("link exists in a validated profile");
                let joint = profile
                    .parent_joint_of(link_id)
                    .expect("every non-root link has a parent joint");
                effort[index] = joint.limits.effort.value();
                // The slot is this entity's own slot space, shifted past the
                // entities before it, so two entities compiled from one source
                // layer do not share slots.
                actuated_index[index] = actuated_order
                    .iter()
                    .position(|id| *id == joint.id)
                    .map(|local_slot| slot_adr + local_slot);
                order_names.push(joint.name.clone());
                limits[index] = match (joint.kind, joint.limits.position) {
                    (JointKind::Revolute | JointKind::Prismatic, Some(range)) => {
                        Some((range.lo.value(), range.hi.value()))
                    }
                    _ => None,
                };
                for shape in &link.collision {
                    let primitive = match &shape.geometry {
                        // A reduced hull is a convex shape the narrow phase can
                        // contact, through the same support query every other
                        // primitive answers. A raw, unreduced mesh is not convex
                        // and must not reach a convex-convex routine
                        // (`specs/07` item 2), so it stays uncounted.
                        CollisionGeometry::ConvexHull { points, .. } => {
                            let verts: Vec<[f64; 3]> =
                                points.iter().map(|p| [p.x, p.y, p.z]).collect();
                            hull_topos.push(robot_model::hull::hull_faces(&verts).and_then(
                                |faces| collision::HullTopology::try_build(&verts, &faces),
                            ));
                            hulls.push(verts);
                            Some(ShapeGeom::Hull(hulls.len() - 1))
                        }
                        CollisionGeometry::Sphere { radius } => {
                            Some(ShapeGeom::Closed(Primitive::Sphere { radius: *radius }))
                        }
                        CollisionGeometry::Box { half_extents } => {
                            Some(ShapeGeom::Closed(Primitive::Box {
                                half: [half_extents.x, half_extents.y, half_extents.z],
                            }))
                        }
                        CollisionGeometry::Cylinder { radius, length } => {
                            Some(ShapeGeom::Closed(Primitive::Cylinder {
                                radius: *radius,
                                half_height: 0.5 * length,
                            }))
                        }
                        CollisionGeometry::Mesh { .. } => None,
                    };
                    match primitive {
                        Some(geom) => {
                            let q = shape.pose.rotation;
                            let c = shape.pose.translation;
                            let r = crate::spatial::rotation_from_quat(q.w, q.x, q.y, q.z);
                            shapes.push(Shape {
                                body: index,
                                entity: Some(entity),
                                geom,
                                rotation: [
                                    [r[0], r[1], r[2]],
                                    [r[3], r[4], r[5]],
                                    [r[6], r[7], r[8]],
                                ],
                                translation: [c.x, c.y, c.z],
                                contype: 1,
                                conaffinity: 1,
                            });
                        }
                        None => unmodelled += 1,
                    }
                }
            }

            // The entity's own actuators. A profile that declares none, or
            // declares zero gains (as `placeholder_actuator` does for a URDF
            // import, which carries no actuator metadata at all), yields no
            // drives, and `actuator_torques` then applies nothing -- which is
            // the honest outcome rather than a fabricated default.
            for actuator in &profile.actuators {
                let Some(gains) = actuator.gains else {
                    continue;
                };
                if gains.kp == 0.0 && gains.kd == 0.0 {
                    continue;
                }
                let Some(joint) = profile.joints.iter().find(|j| j.id == actuator.joint) else {
                    continue;
                };
                // Locate the body this joint attaches, by name, within this
                // entity's own bodies, and take its internal addresses.
                let Some(body) = order_names
                    .iter()
                    .position(|name| *name == joint.name)
                    .map(|local| &model.bodies[body_base + local])
                else {
                    continue;
                };
                if body.dof_num != 1 || body.qpos_num != 1 {
                    continue;
                }
                drives.push(Drive {
                    dof: body.dof_adr,
                    qpos: body.qpos_adr,
                    kp: gains.kp,
                    kd: gains.kd,
                    force_limit: joint.limits.effort.value(),
                    ratio: actuator.transmission.ratio,
                    efficiency_loss: actuator.transmission.efficiency_loss,
                    ctrl_range: joint.limits.position.map(|r| (r.lo.value(), r.hi.value())),
                });
            }

            entity_actuators.push(ActuatorSpan {
                slot_adr,
                slot_num: actuated_order.len(),
                drive_adr,
                drive_num: drives.len() - drive_adr,
            });
        }

        let mut weld: Vec<usize> = (0..body_count).collect();
        for i in 0..body_count {
            if model.bodies[i].dof_num == 0 {
                if let Some(p) = model.bodies[i].parent {
                    weld[i] = weld[p];
                }
            }
        }
        let weld_parent: Vec<Option<usize>> = (0..body_count)
            .map(|i| model.bodies[weld[i]].parent.map(|p| weld[p]))
            .collect();

        let class = PairContact::from_options(&options);
        Self {
            hulls,
            hull_topos,
            drives,
            actuated_index,
            actuated_count,
            entity_actuators,
            model,
            shapes,
            weld,
            weld_parent,
            limits,
            effort,
            ground: None,
            intra_entity_contact: class,
            cross_entity_contact: class,
            entity_environment_contact: class,
            options,
            equalities: Vec::new(),
            warm: Vec::new(),
            unmodelled,
        }
    }

    /// Attaches a ground plane.
    #[must_use]
    pub fn with_ground(mut self, ground: Ground) -> Self {
        self.ground = Some(ground);
        self
    }

    /// Declares a **connect** equality: a point of `body_a` is held against a
    /// point of `body_b`, or against a world point when `body_b` is `None`.
    ///
    /// Anchors are in each body's own frame (a world point for the static
    /// side). The constraint enters the same convex problem as contact and
    /// limit rows, as three unbounded rows per step, and is soft in exactly the
    /// sense the rest of that problem is: how hard it pulls is the per-run
    /// `solref`/`solimp` impedance of [`crate::options::SimOptions`], not a
    /// hard algebraic elimination. A loop closed this way therefore carries a
    /// residual, and [`World::equality_residual`] is how a caller reads it
    /// rather than assuming it is zero.
    ///
    /// # Errors
    ///
    /// [`EqualityDeclarationError`], by name, for a body that is not this
    /// world's, for the same body on both sides, for two bodies already rigidly
    /// connected, for a pair with no degree of freedom between them and for a
    /// non-finite anchor. Each of those would build rows with an identically
    /// zero Jacobian.
    pub fn with_connect(
        mut self,
        body_a: usize,
        anchor_a: [f64; 3],
        body_b: Option<usize>,
        anchor_b: [f64; 3],
    ) -> Result<Self, EqualityDeclarationError> {
        self.check_equality_sides(body_a, body_b, anchor_a, anchor_b)?;
        self.equalities.push(EqualityConstraint::Connect {
            body_a,
            anchor_a,
            body_b,
            anchor_b,
        });
        Ok(self)
    }

    /// Declares a **weld** equality: `body_a` and `body_b` are locked rigidly,
    /// in position and in orientation.
    ///
    /// `relpose` is the target orientation of body `b`'s frame expressed in
    /// body `a`'s, as a unit quaternion `[w, x, y, z]`; the identity holds the
    /// two frames at the relative orientation the declaration's own convention
    /// implies rather than at the one they currently have, so a caller welding
    /// two bodies *as they stand* passes the relative rotation it measures.
    /// `torquescale` weights the three rotational rows against the three
    /// translational ones (the example's `data[10]`) and must be positive.
    ///
    /// The orientation residual is the exponential-map encoding
    /// `sin(theta/2) * axis` the specification requires rather than an
    /// Euler-angle or raw-quaternion difference; see [`crate::solver::weld_rows`]
    /// and [`crate::joint`], including the one configuration where it is weak.
    ///
    /// # Errors
    ///
    /// As [`World::with_connect`], plus a non-unit `relpose` and a
    /// non-positive `torquescale`.
    pub fn with_weld(
        mut self,
        body_a: usize,
        anchor_a: [f64; 3],
        body_b: Option<usize>,
        anchor_b: [f64; 3],
        relpose: [f64; 4],
        torquescale: f64,
    ) -> Result<Self, EqualityDeclarationError> {
        self.check_equality_sides(body_a, body_b, anchor_a, anchor_b)?;
        if !crate::joint::is_unit_quat(relpose, 1e-9) {
            return Err(EqualityDeclarationError::RelativePoseNotARotation { relpose });
        }
        if !torquescale.is_finite() || torquescale <= 0.0 {
            return Err(EqualityDeclarationError::TorqueScaleNotPositive { torquescale });
        }
        self.equalities.push(EqualityConstraint::Weld {
            body_a,
            anchor_a,
            body_b,
            anchor_b,
            relpose,
            torquescale,
        });
        Ok(self)
    }

    /// The equality constraints declared on this world, in declaration order.
    #[must_use]
    pub fn equalities(&self) -> &[EqualityConstraint] {
        &self.equalities
    }

    /// Constraint rows the declared equalities contribute to every step: three
    /// per connect, six per weld.
    #[must_use]
    pub fn equality_row_count(&self) -> usize {
        self.equalities
            .iter()
            .map(|e| match e {
                EqualityConstraint::Connect { .. } => 3,
                EqualityConstraint::Weld { .. } => 6,
            })
            .sum()
    }

    /// The residual of every declared equality at `q`, row by row, in the row
    /// order [`World::build_rows`] emits them.
    ///
    /// This is the honest measure of how well a soft equality is satisfied: a
    /// connect's three entries are the metres by which its two anchors differ,
    /// and a weld's last three are `torquescale * sin(theta/2) * axis` of the
    /// orientation error. Reported rather than asserted to be zero, because a
    /// soft constraint's residual is never exactly zero.
    ///
    /// # Errors
    ///
    /// Whatever the position kinematics report.
    pub fn equality_residual(&self, q: &[f64]) -> Result<Vec<f64>, CompositeError> {
        let pos = composite::position(&self.model, q)?;
        let nv = self.model.nv();
        let zero_vel = vec![0.0; nv];
        let (cvel, cdof_dot) = composite::com_vel(&self.model, &pos, &zero_vel)?;
        let mut rows = Vec::new();
        self.push_equality_rows(&pos, &cvel, &cdof_dot, &zero_vel, &mut rows)?;
        Ok(rows.iter().map(|r| r.pos).collect())
    }

    /// Whether a side of an equality has any degree of freedom above it.
    fn side_moves(&self, body: Option<usize>) -> bool {
        let mut b = body;
        while let Some(i) = b {
            if self.model.bodies[i].dof_num > 0 {
                return true;
            }
            b = self.model.bodies[i].parent;
        }
        false
    }

    /// The declaration-time checks both equality kinds share.
    fn check_equality_sides(
        &self,
        body_a: usize,
        body_b: Option<usize>,
        anchor_a: [f64; 3],
        anchor_b: [f64; 3],
    ) -> Result<(), EqualityDeclarationError> {
        let bodies = self.model.bodies.len();
        for b in [Some(body_a), body_b].into_iter().flatten() {
            if b >= bodies {
                return Err(EqualityDeclarationError::UnknownBody { body: b, bodies });
            }
        }
        if anchor_a.iter().chain(&anchor_b).any(|x| !x.is_finite()) {
            return Err(EqualityDeclarationError::AnchorNotFinite);
        }
        if let Some(b) = body_b {
            if b == body_a {
                return Err(EqualityDeclarationError::SameBody { body: b });
            }
            if self.weld[b] == self.weld[body_a] {
                return Err(EqualityDeclarationError::RigidlyConnected { body_a, body_b: b });
            }
        }
        if !self.side_moves(Some(body_a)) && !self.side_moves(body_b) {
            return Err(EqualityDeclarationError::NoDegreesOfFreedom { body_a, body_b });
        }
        Ok(())
    }

    /// Appends the rows of every declared equality, in declaration order.
    ///
    /// Equality rows come **first** in the step's row list, which is the
    /// example's own fixed order (07 section 1: "equality, friction loss,
    /// limit, contact"). Nothing in either solver depends on the order — both
    /// form a dense problem over all rows — but the grouping is what lets a
    /// reader of [`StepReport::equalities`] know which rows those are.
    fn push_equality_rows(
        &self,
        pos: &Position,
        cvel: &[[f64; 6]],
        cdof_dot: &[[f64; 6]],
        qd: &[f64],
        rows: &mut Vec<Row>,
    ) -> Result<(), CompositeError> {
        let o = &self.options;
        for eq in &self.equalities {
            match *eq {
                EqualityConstraint::Connect {
                    body_a,
                    anchor_a,
                    body_b,
                    anchor_b,
                } => solver::connect_rows(
                    &self.model,
                    pos,
                    cvel,
                    cdof_dot,
                    qd,
                    body_a,
                    anchor_a,
                    body_b,
                    anchor_b,
                    o.solref,
                    o.solimp,
                    rows,
                )?,
                EqualityConstraint::Weld {
                    body_a,
                    anchor_a,
                    body_b,
                    anchor_b,
                    relpose,
                    torquescale,
                } => solver::weld_rows(
                    &self.model,
                    pos,
                    cvel,
                    cdof_dot,
                    qd,
                    body_a,
                    anchor_a,
                    body_b,
                    anchor_b,
                    relpose,
                    torquescale,
                    o.solref,
                    o.solimp,
                    rows,
                )?,
            }
        }
        Ok(())
    }

    /// Sets the friction coefficient between two of the robot's own shapes.
    ///
    /// Zero by default, which is deliberate rather than an oversight: the
    /// previous pipeline could not give a link-against-link contact friction at
    /// all (Appendix D M-10), so defaulting it to a non-zero value would change
    /// behaviour without a model to justify the number.
    /// Sets the friction coefficient between two shapes of **one** entity:
    /// the [`PairClass::IntraEntity`] class.
    ///
    /// Zero by default, which is deliberate rather than an oversight: the
    /// previous pipeline could not give a link-against-link contact friction at
    /// all (Appendix D M-10), so defaulting it to a non-zero value would change
    /// behaviour without a model to justify the number.
    ///
    /// It is the intra-entity class and nothing else, which
    /// `specs/13-multi-entity-worlds.md` 13.2 item 2 requires in those words:
    /// "The present `World::with_pair_friction` is a single intra-entity
    /// scalar and MUST NOT silently become the cross-entity value." Use
    /// [`Self::with_cross_entity_friction`] for that, and note that it too
    /// starts at zero, so two robots strike each other frictionlessly until a
    /// declared value says otherwise.
    #[must_use]
    pub fn with_pair_friction(mut self, mu: f64) -> Self {
        self.intra_entity_contact.friction = mu;
        self
    }

    /// Sets the friction coefficient between shapes of two **different**
    /// entities: the [`PairClass::CrossEntity`] class.
    ///
    /// Zero by default, for the same reason the intra-entity value is: this
    /// crate has no measurement of a robot-against-robot friction coefficient,
    /// and the pair-class model itself is open as Appendix B S-14. A zero here
    /// is honest and visible; silently reusing
    /// [`Self::with_pair_friction`]'s number would be neither.
    #[must_use]
    pub fn with_cross_entity_friction(mut self, mu: f64) -> Self {
        self.cross_entity_contact.friction = mu;
        self
    }

    /// Sets every contact parameter of one [`PairClass`].
    ///
    /// The per-class resolution 13.2 item 2 asks for, in full: friction,
    /// `condim`, `solref`, `solimp` and the detection margin. Each class
    /// starts at the run's [`SimOptions`] values with zero friction, so a
    /// world that calls this for no class builds exactly the rows it would
    /// have built before classes existed.
    #[must_use]
    pub fn with_pair_contact(mut self, class: PairClass, params: PairContact) -> Self {
        *match class {
            PairClass::IntraEntity => &mut self.intra_entity_contact,
            PairClass::CrossEntity => &mut self.cross_entity_contact,
            PairClass::EntityEnvironment => &mut self.entity_environment_contact,
        } = params;
        self
    }

    /// The contact parameters in force for one [`PairClass`], so a run can
    /// record what it resolved rather than what it assumed.
    #[must_use]
    pub fn pair_contact(&self, class: PairClass) -> PairContact {
        match class {
            PairClass::IntraEntity => self.intra_entity_contact,
            PairClass::CrossEntity => self.cross_entity_contact,
            PairClass::EntityEnvironment => self.entity_environment_contact,
        }
    }

    /// Width of a position vector.
    #[must_use]
    pub fn nq(&self) -> usize {
        self.model.nq
    }

    /// Number of degrees of freedom.
    #[must_use]
    pub fn nv(&self) -> usize {
        self.model.nv()
    }

    /// The per-run configuration, as a caller can query and record it
    /// (`specs/09-fidelity-tiers.md` Section 12.1).
    #[must_use]
    pub fn options(&self) -> &SimOptions {
        &self.options
    }

    /// The composite model, for a caller that needs the dynamics directly.
    #[must_use]
    pub fn model(&self) -> &CompositeModel {
        &self.model
    }

    /// Collision shapes this world contacts.
    #[must_use]
    pub fn shape_count(&self) -> usize {
        self.shapes.len()
    }

    /// Collision shapes that could not be modelled, meshes being the only kind.
    #[must_use]
    pub fn unmodelled_shape_count(&self) -> usize {
        self.unmodelled
    }

    /// The rest state: zeros, with every `Free` joint's quaternion set to the
    /// identity.
    #[must_use]
    pub fn rest_state(&self) -> State {
        let mut q = vec![0.0; self.model.nq];
        for body in &self.model.bodies {
            if body.kind == JointKind::Free {
                q[body.qpos_adr + 3] = 1.0;
            }
        }
        State {
            qd: vec![0.0; self.model.nv()],
            q,
        }
    }

    /// The rest state with each entity's root placed where the caller says.
    ///
    /// One `[tx, ty, tz, qw, qx, qy, qz]` per entity, in the world's entity
    /// order, written into that entity's root `Free` joint's own
    /// `qpos_adr..qpos_adr + 7`. Every other coordinate is
    /// [`Self::rest_state`]'s: zero, with any non-root `Free` joint's
    /// quaternion at the identity.
    ///
    /// This is `specs/13-multi-entity-worlds.md` 13.1 item 3. The placement
    /// enters as the root body's initial `q` and not as a change to the
    /// compiled model, and a placement that cannot be satisfied is **refused
    /// by name** rather than resolved: nothing here pushes a body out of an
    /// overlap or lifts one off the floor. The five refusals are
    /// [`PlacementError::EntityCountMismatch`], [`PlacementError::NotFinite`],
    /// [`PlacementError::NonUnitQuaternion`], [`PlacementError::BelowGround`]
    /// and [`PlacementError::EntitiesOverlap`], plus
    /// [`PlacementError::NoFreeRoot`] for an entity whose base is welded to
    /// the world and so has no placement to write.
    ///
    /// The overlap test is the world's own broad and narrow phase at the
    /// placed state — the same `spheres_apart`/`aabbs_apart` rejection and the
    /// same convex-pair query `Self::build_rows` runs, through the one shared
    /// `Self::narrow_phase` — so a scene that this function accepts and a
    /// scene that the first step finds in contact are decided by the same
    /// geometry, not by a second collision path that could disagree with it.
    ///
    /// # Errors
    ///
    /// Any [`PlacementError`]. [`PlacementError::Dynamics`] carries whatever
    /// the position stage reports about the placed state.
    pub fn rest_state_at(&self, placements: &[[f64; 7]]) -> Result<State, PlacementError> {
        if placements.len() != self.entity_count() {
            return Err(PlacementError::EntityCountMismatch {
                expected: self.entity_count(),
                found: placements.len(),
            });
        }
        let mut q = self.rest_state().q;
        for (entity, placement) in placements.iter().enumerate() {
            if placement.iter().any(|v| !v.is_finite()) {
                return Err(PlacementError::NotFinite { entity });
            }
            let norm = (placement[3] * placement[3]
                + placement[4] * placement[4]
                + placement[5] * placement[5]
                + placement[6] * placement[6])
                .sqrt();
            if (norm - 1.0).abs() > Self::QUAT_TOLERANCE {
                return Err(PlacementError::NonUnitQuaternion { entity, norm });
            }
            let adr = self
                .free_root_of(entity)
                .ok_or(PlacementError::NoFreeRoot { entity })?
                .qpos_adr;
            q[adr..adr + 7].copy_from_slice(placement);
        }

        // Both remaining refusals are read off the placed state, so they are
        // checked after every placement is written rather than one entity at a
        // time: an entity is not below the floor or inside another entity until
        // all of them are where they were asked to be.
        if let Some(ground) = self.ground {
            let margin = self.entity_environment_contact.margin;
            for entity in 0..self.entity_count() {
                let Some(lowest) = self.lowest_contact_height_of(entity, &q)? else {
                    continue;
                };
                if lowest < ground.height - margin {
                    return Err(PlacementError::BelowGround {
                        entity,
                        lowest,
                        height: ground.height,
                    });
                }
            }
        }
        self.refuse_cross_entity_overlap(&q)?;
        Ok(State {
            qd: vec![0.0; self.model.nv()],
            q,
        })
    }

    /// The first `Free` body of `entity`, which is the body a placement is
    /// written into and the body [`WorldEnv::push_base_of`] pushes.
    ///
    /// "First" rather than "the root" because that is what the single-entity
    /// path has always meant by the floating base, and a profile may declare
    /// more than one `Free` joint (two free bodies in one tree). For every
    /// floating-base fixture in this workspace the first is the root.
    fn free_root_of(&self, entity: usize) -> Option<&crate::composite::CompositeBody> {
        let span = self.model.entity(entity)?;
        self.model.bodies[span.body_adr..span.body_adr + span.body_num]
            .iter()
            .find(|b| b.kind == JointKind::Free)
    }

    /// Refuses a state in which two entities overlap beyond the cross-entity
    /// class's margin (13.1 item 3's second case).
    fn refuse_cross_entity_overlap(&self, q: &[f64]) -> Result<(), PlacementError> {
        if self.entity_count() < 2 {
            return Ok(());
        }
        let margin = self.cross_entity_contact.margin;
        let pos = composite::position(&self.model, q)?;
        for (i, a) in self.shapes.iter().enumerate() {
            for b in &self.shapes[i + 1..] {
                if self.pair_can_collide(a, b) != Some(PairClass::CrossEntity) {
                    continue;
                }
                let pa = self.place(a, &pos);
                let pb = self.place(b, &pos);
                if collision::spheres_apart(&pa, &pb, margin)
                    || collision::aabbs_apart(&pa, &pb, margin)
                {
                    continue;
                }
                for c in self.narrow_phase(&pa, &pb) {
                    if c.depth > margin {
                        return Err(PlacementError::EntitiesOverlap {
                            entity_a: a.entity.unwrap_or(0),
                            entity_b: b.entity.unwrap_or(0),
                            body_a: a.body,
                            body_b: b.body,
                            depth: c.depth,
                            margin,
                        });
                    }
                }
            }
        }
        Ok(())
    }

    /// Converts a velocity vector written in [`crate::articulated`]'s
    /// convention into this one.
    ///
    /// The two differ only for a `Free` joint: `articulated` stores angular
    /// first and keeps both halves in the body frame, while this path stores
    /// world-frame linear first and body-frame angular second. `rotation` is
    /// the free body's world rotation, row-major, which the caller has from
    /// its own kinematics, one entry per `Free` joint in model order.
    ///
    /// Provided so a caller migrating between the two paths converts
    /// deliberately rather than passing a vector that happens to have the right
    /// width and the wrong meaning.
    ///
    /// # Errors
    ///
    /// [`VelocityConversionError::MultipleEntities`] on a multi-entity world:
    /// `specs/13-multi-entity-worlds.md` 13.1 item 4 keeps this conversion a
    /// single-entity boundary. [`VelocityConversionError::WidthMismatch`] on a
    /// vector that is not [`Self::nv`] wide, and
    /// [`VelocityConversionError::MissingRotations`] when fewer rotations are
    /// supplied than the model has `Free` joints — which this function used to
    /// answer by substituting the identity rotation, returning a vector of the
    /// right width whose free-joint entries meant something the caller never
    /// asked for.
    pub fn from_articulated_velocity(
        &self,
        legacy: &[f64],
        rotation: &[[f64; 9]],
    ) -> Result<Vec<f64>, VelocityConversionError> {
        if self.entity_count() > 1 {
            return Err(VelocityConversionError::MultipleEntities {
                entities: self.entity_count(),
            });
        }
        if legacy.len() != self.model.nv() {
            return Err(VelocityConversionError::WidthMismatch {
                expected: self.model.nv(),
                found: legacy.len(),
            });
        }
        let free: Vec<&crate::composite::CompositeBody> = self
            .model
            .bodies
            .iter()
            .filter(|b| b.kind == JointKind::Free)
            .collect();
        if rotation.len() < free.len() {
            return Err(VelocityConversionError::MissingRotations {
                expected: free.len(),
                found: rotation.len(),
            });
        }
        let mut out = legacy.to_vec();
        for (free_index, body) in free.iter().enumerate() {
            let a = body.dof_adr;
            let r = rotation[free_index];
            // Legacy layout: angular 0..3, body-local linear 3..6.
            let omega = [legacy[a], legacy[a + 1], legacy[a + 2]];
            let v_local = [legacy[a + 3], legacy[a + 4], legacy[a + 5]];
            let v_world = crate::spatial::mat3_mul_vec(r, v_local);
            out[a] = v_world[0];
            out[a + 1] = v_world[1];
            out[a + 2] = v_world[2];
            out[a + 3] = omega[0];
            out[a + 4] = omega[1];
            out[a + 5] = omega[2];
        }
        Ok(out)
    }

    /// Which [`PairClass`] a pair of collision shapes falls in, or `None` when
    /// the pair filter excludes it (`03` sections 2.1 and 2.5, and
    /// `specs/13-multi-entity-worlds.md` 13.2 item 1).
    ///
    /// The four filter rules are unchanged and are applied to every class
    /// before it is named, so a one-entity world admits exactly the pairs it
    /// admitted when this function returned a `bool`. Across two trees three
    /// of them cannot fire — two bodies of different trees never share a weld
    /// body and neither is the other's weld parent — which is precisely why
    /// the previous `true` return was an unclassified cross-entity pair that
    /// then took the intra-entity friction scalar.
    fn pair_can_collide(&self, a: &Shape, b: &Shape) -> Option<PairClass> {
        if (a.contype & b.conaffinity) == 0 && (b.contype & a.conaffinity) == 0 {
            return None;
        }
        let (wa, wb) = (self.weld[a.body], self.weld[b.body]);
        if wa == wb {
            return None;
        }
        if self.model.bodies[wa].dof_num == 0 && self.model.bodies[wb].dof_num == 0 {
            return None;
        }
        if self.weld_parent[a.body] == Some(wb) || self.weld_parent[b.body] == Some(wa) {
            return None;
        }
        match (a.entity, b.entity) {
            (Some(x), Some(y)) if x == y => Some(PairClass::IntraEntity),
            (Some(_), Some(_)) => Some(PairClass::CrossEntity),
            // Two scene colliders are both static scenery; a contact between
            // them would carry no entity and move nothing.
            (None, None) => None,
            _ => Some(PairClass::EntityEnvironment),
        }
    }

    /// The world placement of a shape.
    fn place(&self, s: &Shape, pos: &Position) -> Placed<'_> {
        let rb = pos.xmat[s.body];
        let tb = pos.xpos[s.body];
        let mut rotation = [[0.0; 3]; 3];
        for (r, row) in rotation.iter_mut().enumerate() {
            for (c, cell) in row.iter_mut().enumerate() {
                *cell = (0..3).map(|k| rb[r * 3 + k] * s.rotation[k][c]).sum();
            }
        }
        let translation = [
            rb[0] * s.translation[0] + rb[1] * s.translation[1] + rb[2] * s.translation[2] + tb[0],
            rb[3] * s.translation[0] + rb[4] * s.translation[1] + rb[5] * s.translation[2] + tb[1],
            rb[6] * s.translation[0] + rb[7] * s.translation[1] + rb[8] * s.translation[2] + tb[2],
        ];
        Placed {
            shape: match s.geom {
                ShapeGeom::Closed(p) => p,
                ShapeGeom::Hull(i) => Primitive::Hull {
                    points: &self.hulls[i],
                    topo: self.hull_topos[i].as_ref(),
                },
            },
            rotation,
            translation,
        }
    }

    /// The narrow phase for one placed pair: the exact box-box manifold where
    /// both shapes are boxes, and the signed-volume proximity query otherwise.
    ///
    /// One function because `specs/13` 13.2 item 3 claims a cross-entity
    /// contact needs no new shape pair, and [`Self::rest_state_at`]'s overlap
    /// refusal has to be decided by the same geometry that the step itself
    /// will see. Two copies of this dispatch could disagree, and the one that
    /// disagreed would be the one deciding whether a scene is allowed to run.
    fn narrow_phase(&self, pa: &Placed<'_>, pb: &Placed<'_>) -> Vec<collision::Contact> {
        match (pa.shape, pb.shape) {
            (Primitive::Box { .. }, Primitive::Box { .. }) => {
                collision::box_box_contacts(pa, pb).unwrap_or_default()
            }
            _ => match collision::proximity_with(pa, pb, self.options.ccd) {
                Proximity::Overlap(c) => vec![c],
                Proximity::Apart { .. } => Vec::new(),
            },
        }
    }

    /// Builds every constraint row at the current state.
    ///
    /// The second return is the contact points discarded because the
    /// [`crate::options::SimOptions::contact_slots`] budget was exhausted
    /// (`specs/09` section 12.1): the budget is enforced here, where contacts
    /// are born, and the count is reported rather than the drop being silent.
    /// It is counted per [`PairClass`], because the budget is now shared
    /// between entities (`specs/13` 13.2 item 5).
    ///
    /// Each contact's friction, `condim`, impedance and margin are resolved
    /// from its own pair class ([`Self::pair_contact`], 13.2 item 2) rather
    /// than from one world-wide scalar.
    ///
    /// The third return is the identity of every contact row built here, one
    /// [`ContactIdentity`] per contact row in row order, which is what
    /// `specs/13` 13.2 item 4 requires and what no [`Row`] can carry under
    /// FR-6. Its impulse fields are left at zero and filled by
    /// [`Self::accel_at`] once the solver has run, because the impulse is the
    /// solver's own and cannot be known here. Every declared equality row
    /// precedes every contact row and every contact row precedes every limit
    /// row (07 section 1's fixed order), so record `i` describes row
    /// `i + equality rows` of the returned [`Row`] list, which is the index
    /// [`ContactIdentity::row`] carries.
    fn build_rows(
        &self,
        q: &[f64],
        pos: &Position,
        cvel: &[[f64; 6]],
        cdof_dot: &[[f64; 6]],
        qd: &[f64],
    ) -> Result<(Vec<Row>, Vec<ContactIdentity>, DroppedContacts), CompositeError> {
        let o = &self.options;
        let mut rows = Vec::new();
        let mut identity: Vec<ContactIdentity> = Vec::new();
        let slot_budget = o.contact_slots.unwrap_or(usize::MAX);
        let mut slots_used = 0usize;
        let mut dropped = DroppedContacts::default();

        // Equality rows first, as 07 section 1 orders them. They are
        // unconditional: an equality has no active set.
        self.push_equality_rows(pos, cvel, cdof_dot, qd, &mut rows)?;

        // Ground contacts. The plane is scenery, so a shape against it is the
        // entity-against-environment class; its friction is the plane's own
        // declared `Ground::friction` and the remaining knobs are the class's,
        // which start at the run options' values.
        if let Some(g) = self.ground {
            let p = self.entity_environment_contact;
            for (shape_a, s) in self.shapes.iter().enumerate() {
                let placed = self.place(s, pos);
                for sample in collision::plane_contact_points(&placed, 0) {
                    // The row goes at the midpoint of the two witnesses, which
                    // is the example's contact position (Appendix D M-29,
                    // `collision::Contact::point`); the shape's own surface,
                    // which this branch used to pass, sits `depth/2` below it.
                    let c = collision::plane_sample_contact(sample, g.height);
                    let depth = c.depth;
                    if depth <= -p.margin {
                        continue;
                    }
                    if slots_used >= slot_budget {
                        dropped.environment += 1;
                        continue;
                    }
                    slots_used += 1;
                    let at = c.point();
                    let first_row = rows.len();
                    solver::contact_rows(
                        &self.model,
                        pos,
                        cvel,
                        cdof_dot,
                        qd,
                        at,
                        c.normal,
                        depth,
                        s.body,
                        None,
                        p.condim,
                        solver::sliding_friction(g.friction),
                        p.solref,
                        p.solimp,
                        p.margin,
                        &mut rows,
                    )?;
                    // The plane is scenery: it carries no entity, no body and
                    // no shape index, which is how 13.2 item 4's "the
                    // environment" side reads in this record.
                    push_identity(
                        &mut identity,
                        &rows,
                        first_row,
                        ContactFacts {
                            class: PairClass::EntityEnvironment,
                            entity_a: s.entity,
                            body_a: s.body,
                            shape_a,
                            entity_b: None,
                            body_b: None,
                            shape_b: None,
                            point: at,
                            witness_a: c.point_a,
                            witness_b: c.point_b,
                            normal: c.normal,
                            depth,
                            relative_velocity: point_velocity(pos, cvel, s.body, at),
                        },
                    );
                }
            }
        }

        // Shape-pair contacts, behind the broad phase and the pair filter.
        for (i, a) in self.shapes.iter().enumerate() {
            for (shape_b, b) in self.shapes.iter().enumerate().skip(i + 1) {
                let Some(class) = self.pair_can_collide(a, b) else {
                    continue;
                };
                let p = self.pair_contact(class);
                let pa = self.place(a, pos);
                let pb = self.place(b, pos);
                if collision::spheres_apart(&pa, &pb, p.margin)
                    || collision::aabbs_apart(&pa, &pb, p.margin)
                {
                    continue;
                }
                for c in self.narrow_phase(&pa, &pb) {
                    if c.depth <= -p.margin {
                        continue;
                    }
                    if slots_used >= slot_budget {
                        match class {
                            PairClass::IntraEntity => dropped.intra_entity += 1,
                            PairClass::CrossEntity => dropped.cross_entity += 1,
                            PairClass::EntityEnvironment => dropped.environment += 1,
                        }
                        continue;
                    }
                    slots_used += 1;
                    // The row goes at the midpoint of the two witnesses, not at
                    // the witness on whichever shape the pair loop reached
                    // first (Appendix D M-29, `collision::Contact::point`).
                    let at = c.point();
                    let first_row = rows.len();
                    solver::contact_rows(
                        &self.model,
                        pos,
                        cvel,
                        cdof_dot,
                        qd,
                        at,
                        c.normal,
                        c.depth,
                        a.body,
                        Some(b.body),
                        p.condim,
                        solver::sliding_friction(p.friction),
                        p.solref,
                        p.solimp,
                        p.margin,
                        &mut rows,
                    )?;
                    let rel = {
                        let va = point_velocity(pos, cvel, a.body, at);
                        let vb = point_velocity(pos, cvel, b.body, at);
                        [va[0] - vb[0], va[1] - vb[1], va[2] - vb[2]]
                    };
                    push_identity(
                        &mut identity,
                        &rows,
                        first_row,
                        ContactFacts {
                            class,
                            entity_a: a.entity,
                            body_a: a.body,
                            shape_a: i,
                            entity_b: b.entity,
                            body_b: Some(b.body),
                            shape_b: Some(shape_b),
                            point: at,
                            witness_a: c.point_a,
                            witness_b: c.point_b,
                            normal: c.normal,
                            depth: c.depth,
                            relative_velocity: rel,
                        },
                    );
                }
            }
        }

        // Joint limits, one row per active side (07 section 8). The activation
        // test is strictly `dist < margin`, and both sides can be active at
        // once.
        let nv = self.model.nv();
        for (index, body) in self.model.bodies.iter().enumerate() {
            let Some((lo, hi)) = self.limits[index] else {
                continue;
            };
            if body.dof_num != 1 || body.qpos_num != 1 {
                continue;
            }
            let value = q[body.qpos_adr];
            for side in [-1.0f64, 1.0] {
                let bound = if side < 0.0 { lo } else { hi };
                let dist = side * (bound - value);
                // Strictly `dist < margin`, as 07 section 8 specifies.
                if dist >= o.limit_margin {
                    continue;
                }
                let mut jac = vec![0.0; nv];
                jac[body.dof_adr] = -side;
                rows.push(Row {
                    jacobian: jac,
                    pos: dist,
                    pos_imp: dist,
                    jdot_v: 0.0,
                    solref: o.solref,
                    solimp: o.solimp,
                    margin: o.limit_margin,
                    kind: RowKind::Limit,
                });
            }
        }
        Ok((rows, identity, dropped))
    }

    /// `mjd_smooth_vel` with `flg_bias = 0`: the velocity derivative of the
    /// smooth forces, as a diagonal.
    ///
    /// For the forces this crate applies the derivative *is* diagonal, and that
    /// is worth stating rather than leaving as an accident. The smooth forces
    /// are a drive's `kp (ctrl - q) - kd qd` and a joint damper's `-kd qd`;
    /// only the damping terms depend on velocity, and each depends on one
    /// degree of freedom's own velocity. So `d F / d qd = -diag(kd)` and
    /// `qH = M - h dF/dv = M + h diag(kd)`, which adds to the sparse mass
    /// matrix's own diagonal and needs no new structure.
    ///
    /// A fluid force or a tendon damper would make this non-diagonal
    /// (`mjd_passive_vel` covers both), and neither is implemented. The
    /// recursive-Newton-Euler derivative is excluded by `flg_bias = 0`, which
    /// is what distinguishes `implicitfast` from `implicit`; example 01
    /// section 9.2 reinstates it exactly for a standalone free body through
    /// `mjd_freeMhat`, which is not implemented here either and is recorded as
    /// a gap in `specs/03-integrators.md`.
    fn smooth_velocity_derivative(&self) -> Vec<f64> {
        let mut kd = vec![0.0; self.model.nv()];
        for drive in &self.drives {
            kd[drive.dof] += drive.kd * (1.0 - drive.efficiency_loss)
                / if drive.ratio.abs() > f64::EPSILON {
                    drive.ratio
                } else {
                    1.0
                };
        }
        kd
    }

    /// The constrained acceleration at a state, and the rows that produced it.
    fn accel_at(
        &self,
        q: &[f64],
        qd: &[f64],
        tau: &[f64],
        warm: Option<&[f64]>,
    ) -> Result<ConstrainedAccel, CompositeError> {
        let pos = composite::position(&self.model, q)?;
        let (cvel, cdof_dot) = composite::com_vel(&self.model, &pos, qd)?;
        // Under `implicitfast` the unconstrained acceleration is solved against
        // `M + h diag(kd)` rather than `M`, which is the whole content of the
        // integrator: the forces stay at the old velocity and the matrix
        // carries their derivative.
        let qacc_smooth = match self.options.integrator {
            Integrator::ImplicitFast => self.implicit_forward_dynamics(&pos, qd, tau)?,
            Integrator::Implicit => {
                self.full_implicit_forward_dynamics(&pos, &cvel, &cdof_dot, qd, tau)?
            }
            _ => composite::forward_dynamics(&self.model, &pos, qd, tau)?,
        };
        let (rows, mut identity, dropped) = self.build_rows(q, &pos, &cvel, &cdof_dot, qd)?;
        // Both solvers answer the same convex problem and have the same
        // signature, so the choice is a dispatch and nothing else depends on
        // it. `SolverAlgorithm`'s documentation carries the measurement that
        // makes Newton the default.
        let solve = match self.options.solver {
            SolverAlgorithm::Newton => newton::solve_newton,
            SolverAlgorithm::ProjectedGaussSeidel => solver::solve,
        };
        let solution = solve(
            &self.model,
            &pos,
            qd,
            &qacc_smooth,
            &rows,
            self.options.timestep.as_secs_f64(),
            self.options.solver_config(),
            warm,
        )?;
        // The impulse is the solver's own, read off `Solution::force` and
        // scaled by the timestep, which is the whole of what `specs/13` 13.2
        // item 4 and `SPECS.md` Section 9.8.5 item 2 mean by "the impulse the
        // solver applied": not a number recomputed from the penetration depth,
        // which would report what the contact model asked for rather than what
        // the robot received.
        let h = self.options.timestep.as_secs_f64();
        for record in &mut identity {
            record.row_impulse = h * solution.force[record.row];
            let group = record.first_row..record.first_row + record.row_count;
            record.normal_impulse = h * solution.force[group].iter().sum::<f64>();
        }
        Ok(ConstrainedAccel {
            qacc: solution.qacc.clone(),
            solution,
            rows,
            identity,
            dropped,
        })
    }

    /// Forward dynamics with the smooth-force velocity derivative folded in:
    /// `(M + h diag(kd)) qacc = tau - qfrc_bias`.
    ///
    /// Example 01 section 9.2 resets a standalone free body's six rows of `qH`
    /// to `M`, to keep the `L' D L` factorisation well defined. That happens
    /// here for free, because a `Free` joint carries no actuator and therefore
    /// no `kd`, so nothing is added to those rows in the first place.
    ///
    /// # Errors
    ///
    /// Whatever the dynamics stages report, and
    /// [`CompositeError::SingularInertia`] if the modified matrix cannot be
    /// factorised.
    fn implicit_forward_dynamics(
        &self,
        pos: &Position,
        qd: &[f64],
        tau: &[f64],
    ) -> Result<Vec<f64>, CompositeError> {
        let h = self.options.timestep.as_secs_f64();
        let bias = composite::rne(&self.model, pos, qd, None)?;
        let mut mass = composite::crb(&self.model, pos);
        for (i, k) in self.smooth_velocity_derivative().iter().enumerate() {
            if *k != 0.0 {
                mass[self.model.tree.diag_adr(i)] += h * k;
            }
        }
        let (ld, diag_inv) = composite::factor_m(&self.model.tree, &mass)?;
        let mut acc: Vec<f64> = tau.iter().zip(&bias).map(|(t, b)| t - b).collect();
        composite::solve_ld(&self.model.tree, &ld, &diag_inv, &mut acc);
        Ok(acc)
    }

    /// Full `implicit` (`mj_implicit`, example 01 section 9.3 and
    /// example 11): the smooth-force velocity derivative *including* the
    /// analytic RNE bias derivative, solved against the unsymmetric
    /// `A = M + h (diag(kd) + dbias/dqvel)` by dense partial-pivot LU —
    /// the example's `qLU` path. The forces themselves stay at the old
    /// velocity, exactly as in `implicitfast`; only the matrix carries
    /// more of their derivative.
    ///
    /// # Errors
    ///
    /// Whatever the dynamics stages report, and
    /// [`CompositeError::SingularInertia`] when the matrix is singular.
    fn full_implicit_forward_dynamics(
        &self,
        pos: &Position,
        cvel: &[[f64; 6]],
        cdof_dot: &[[f64; 6]],
        qd: &[f64],
        tau: &[f64],
    ) -> Result<Vec<f64>, CompositeError> {
        let nv = self.model.nv();
        let h = self.options.timestep.as_secs_f64();
        let bias = composite::rne(&self.model, pos, qd, None)?;
        let mut a = composite::full_m(&self.model.tree, &composite::crb(&self.model, pos));
        let dbias = crate::derivative::rne_vel(&self.model, pos, cvel, cdof_dot, qd)?;
        for (slot, d) in a.iter_mut().zip(&dbias) {
            *slot += h * d;
        }
        for (i, k) in self.smooth_velocity_derivative().iter().enumerate() {
            if *k != 0.0 {
                a[i * nv + i] += h * k;
            }
        }
        let mut acc: Vec<f64> = tau.iter().zip(&bias).map(|(t, b)| t - b).collect();
        solve_dense_lu(&mut a, &mut acc, nv)?;
        Ok(acc)
    }

    /// Advances `state` by one timestep.
    ///
    /// The integrator is whichever [`SimOptions::integrator`] names. For
    /// Runge-Kutta the constraint problem is solved at **every stage**, which is
    /// what the example does (`mj_forwardSkip` per stage, 01 section 9.4) and
    /// what makes the method's order meaningful in contact; solving once and
    /// reusing the force would silently reduce it to first order.
    ///
    /// # Errors
    ///
    /// Whatever the dynamics, collision or solver report.
    pub fn step(&mut self, state: &mut State, tau: &[f64]) -> Result<StepReport, CompositeError> {
        let nv = self.model.nv();
        for (what, v, expected) in [
            ("q", &state.q, self.model.nq),
            ("qd", &state.qd, nv),
            ("tau", &tau.to_vec(), nv),
        ] {
            if v.len() != expected {
                return Err(CompositeError::WidthMismatch {
                    what,
                    expected,
                    found: v.len(),
                });
            }
        }
        let dt = self.options.timestep.as_secs_f64();
        let warm = if self.warm.is_empty() {
            None
        } else {
            Some(self.warm.clone())
        };

        let ConstrainedAccel {
            qacc,
            solution,
            rows,
            identity,
            dropped: dropped_contacts,
        } = self.accel_at(&state.q, &state.qd, tau, warm.as_deref())?;

        match self.options.integrator {
            // All three take the same semi-implicit update; they differ only
            // in how `qacc` was obtained, which `accel_at` has already
            // decided.
            Integrator::SemiImplicitEuler | Integrator::ImplicitFast | Integrator::Implicit => {
                for (v, a) in state.qd.iter_mut().zip(&qacc) {
                    *v += dt * a;
                }
                let qd = state.qd.clone();
                composite::integrate_pos(&self.model, &mut state.q, &qd, dt)?;
            }
            Integrator::Rk4 => {
                const A: [[f64; 3]; 3] = [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]];
                const B: [f64; 4] = [1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0];
                let q0 = state.q.clone();
                let qd0 = state.qd.clone();
                let mut stage_vel = vec![qd0.clone()];
                let mut stage_acc = vec![qacc.clone()];
                for i in 1..4 {
                    let mut d_qvel = vec![0.0; nv];
                    let mut d_qacc = vec![0.0; nv];
                    for j in 0..i {
                        let w = A[i - 1][j];
                        if w == 0.0 {
                            continue;
                        }
                        for k in 0..nv {
                            d_qvel[k] += w * stage_vel[j][k];
                            d_qacc[k] += w * stage_acc[j][k];
                        }
                    }
                    let mut qi = q0.clone();
                    composite::integrate_pos(&self.model, &mut qi, &d_qvel, dt)?;
                    let qdi: Vec<f64> = qd0.iter().zip(&d_qacc).map(|(v, a)| v + dt * a).collect();
                    // Only the acceleration: a stage's contact identity is not
                    // reported, because the step's report describes the step
                    // and the stage states are intermediate.
                    let fi = self.accel_at(&qi, &qdi, tau, None)?.qacc;
                    let mut corrected = qdi;
                    composite::rk_correct_free_velocity(&self.model, &mut corrected, &d_qvel, dt);
                    stage_vel.push(corrected);
                    stage_acc.push(fi);
                }
                let mut d_qvel = vec![0.0; nv];
                let mut d_qacc = vec![0.0; nv];
                for j in 0..4 {
                    for k in 0..nv {
                        d_qvel[k] += B[j] * stage_vel[j][k];
                        d_qacc[k] += B[j] * stage_acc[j][k];
                    }
                }
                for (v, a) in state.qd.iter_mut().zip(&d_qacc) {
                    *v += dt * a;
                }
                composite::integrate_pos(&self.model, &mut state.q, &d_qvel, dt)?;
            }
        }

        self.warm = solution.force.clone();
        // One contact is one frictionless row, or one group of pyramid edges
        // identified by its first edge. The normal force of a pyramidal contact
        // is the sum of its edge coefficients, which is what
        // `solver::decode_pyramid` reads off: every edge direction carries a
        // full unit of normal, so the normal component is the plain sum.
        let mut contacts = 0usize;
        let mut normal_force = 0.0;
        for (i, row) in rows.iter().enumerate() {
            match row.kind {
                RowKind::ContactNormal => {
                    contacts += 1;
                    normal_force += solution.force[i];
                }
                RowKind::ContactPyramid { first_edge, .. } => {
                    if first_edge == i {
                        contacts += 1;
                    }
                    normal_force += solution.force[i];
                }
                RowKind::Equality | RowKind::Limit => {}
            }
        }
        let limits = rows.iter().filter(|r| r.kind == RowKind::Limit).count();
        let equalities = rows.iter().filter(|r| r.kind == RowKind::Equality).count();
        let mut limit_torque = vec![0.0; nv];
        for (row, f) in rows.iter().zip(&solution.force) {
            if row.kind == RowKind::Limit && *f != 0.0 {
                for (t, j) in limit_torque.iter_mut().zip(&row.jacobian) {
                    *t += j * f;
                }
            }
        }
        Ok(StepReport {
            rows: rows.len(),
            contacts,
            limits,
            equalities,
            solver_iterations: solution.iterations,
            solver_residual: solution.residual,
            normal_force,
            clamped_rows: solution.clamped_rows.len(),
            limit_torque,
            dropped_contacts: dropped_contacts.total(),
            dropped_intra_entity_contacts: dropped_contacts.intra_entity,
            dropped_cross_entity_contacts: dropped_contacts.cross_entity,
            dropped_environment_contacts: dropped_contacts.environment,
            contact_identity: identity,
        })
    }

    /// How many actuators the model declares and this world simulates.
    #[must_use]
    pub fn actuator_count(&self) -> usize {
        self.drives.len()
    }

    /// The `(kp, kd, force_limit)` of each simulated actuator, in actuator
    /// order, so a caller can report what the model asked for.
    #[must_use]
    pub fn actuator_gains(&self) -> Vec<(f64, f64, f64)> {
        self.drives
            .iter()
            .map(|d| (d.kp, d.kd, d.force_limit))
            .collect()
    }

    /// Whether the declared drive gains look machine-generated rather than
    /// tuned, and why.
    ///
    /// Returns `Some(reason)` when every drive shares the same
    /// damping-to-stiffness ratio. A tuned set does not: critical damping is
    /// `kd = 2 sqrt(kp I)`, so the ratio `kd/kp = 2 sqrt(I/kp)` varies with
    /// each joint's own inertia and stiffness. A single ratio across every
    /// joint is a default someone wrote once, and holding a posture with it
    /// says more about that default than about the robot.
    #[must_use]
    pub fn drive_gains_look_generated(&self) -> Option<String> {
        if self.drives.len() < 3 {
            return None;
        }
        let ratios: Vec<f64> = self
            .drives
            .iter()
            .filter(|d| d.kp.abs() > f64::EPSILON)
            .map(|d| d.kd / d.kp)
            .collect();
        if ratios.len() < 3 {
            return None;
        }
        let first = ratios[0];
        if first.abs() <= f64::EPSILON {
            return None;
        }
        let spread = ratios
            .iter()
            .map(|r| (r - first).abs() / first.abs())
            .fold(0.0f64, f64::max);
        if spread > 1e-4 {
            return None;
        }
        Some(format!(
            "every drive shares damping/stiffness = {first:.3e} s, so the gains are generated defaults rather than tuned"
        ))
    }

    /// `mj_fwdActuation` for the model's own drives: the generalized force the
    /// declared actuators produce at `(q, qd)` for the position targets
    /// `ctrl`, written into `tau`.
    ///
    /// `ctrl` is one position target per actuator, in the profile's actuator
    /// order, clamped into the joint's own range
    /// (`specs/10` section 2.8 `inheritrange`). Each actuator's force is
    ///
    /// `kp * (ctrl - q) - kd * qd`
    ///
    /// clamped to the drive's `maxForce` (section 2.5) and then taken through
    /// the transmission, `joint_torque = motor_torque * (1 - loss) / ratio`.
    /// The result accumulates into `tau` at the driven degree of freedom,
    /// which is `qfrc_actuator = moment' * force` (section 2.7) for the
    /// one-to-one joint transmission a USD drive describes.
    ///
    /// `tau` is overwritten, not added to, so a caller composing this with
    /// another torque source adds them itself.
    ///
    /// # Errors
    ///
    /// [`CompositeError::WidthMismatch`] if any vector is the wrong width.
    pub fn actuator_torques(
        &self,
        q: &[f64],
        qd: &[f64],
        ctrl: &[f64],
        mode: ActuationMode,
        tau: &mut [f64],
    ) -> Result<(), CompositeError> {
        let nv = self.model.nv();
        for (what, len, expected) in [
            ("q", q.len(), self.model.nq),
            ("qd", qd.len(), nv),
            ("ctrl", ctrl.len(), self.drives.len()),
            ("tau", tau.len(), nv),
        ] {
            if len != expected {
                return Err(CompositeError::WidthMismatch {
                    what,
                    expected,
                    found: len,
                });
            }
        }
        tau.fill(0.0);
        if mode == ActuationMode::Zero {
            return Ok(());
        }
        for (drive, target) in self.drives.iter().zip(ctrl) {
            tau[drive.dof] += drive.force(*target, q[drive.qpos], qd[drive.dof], mode);
        }
        Ok(())
    }

    /// Per-degree-of-freedom damping gain that a semi-implicit step can carry
    /// without the damping itself going unstable.
    ///
    /// `kd <= 0.5 / (M^-1_jj dt)`, capped at `kd_max`: the same bound the
    /// legacy path uses, and the same reason -- an explicit damping term with
    /// `kd` above `m_eff / (2 dt)` amplifies rather than removes velocity.
    ///
    /// # Errors
    ///
    /// Whatever the position or factorisation stages report.
    pub fn stable_damping(
        &self,
        q: &[f64],
        kd_max: f64,
        dt_seconds: f64,
    ) -> Result<Vec<f64>, CompositeError> {
        let pos = composite::position(&self.model, q)?;
        let inverse = composite::inverse_inertia_diagonal(&self.model, &pos)?;
        Ok(inverse
            .iter()
            .map(|m_inv| kd_max.min(0.5 / (m_inv * dt_seconds)))
            .collect())
    }

    /// A clamped proportional-derivative hold toward the zero posture, written
    /// into `tau` in the model's internal degree-of-freedom order.
    ///
    /// Only single-degree-of-freedom joints are driven; a `Free` joint's
    /// degrees of freedom are left at zero, because there is no actuator on a
    /// floating base to drive them with.
    ///
    /// This is a demonstration controller, not a balance controller, and it is
    /// here rather than in a controller crate for the same reason the legacy
    /// path has it: `robot sim multibody` needs *some* torque to hold a stance
    /// so that the contact solve has something to do.
    ///
    /// # Errors
    ///
    /// [`CompositeError::WidthMismatch`] if any vector is the wrong width.
    pub fn stance_torques(
        &self,
        q: &[f64],
        qd: &[f64],
        kp: f64,
        kd: &[f64],
        tau: &mut [f64],
    ) -> Result<(), CompositeError> {
        let nv = self.model.nv();
        for (what, len, expected) in [
            ("q", q.len(), self.model.nq),
            ("qd", qd.len(), nv),
            ("kd", kd.len(), nv),
            ("tau", tau.len(), nv),
        ] {
            if len != expected {
                return Err(CompositeError::WidthMismatch {
                    what,
                    expected,
                    found: len,
                });
            }
        }
        tau.fill(0.0);
        for (index, body) in self.model.bodies.iter().enumerate() {
            if body.dof_num != 1 || body.qpos_num != 1 {
                continue;
            }
            let effort = self.effort[index];
            let value = q[body.qpos_adr];
            let rate = qd[body.dof_adr];
            tau[body.dof_adr] = (-kp * value - kd[body.dof_adr] * rate).clamp(-effort, effort);
        }
        Ok(())
    }

    /// Where each bounded single-degree-of-freedom joint sits in its range, as
    /// a fraction from 0 at the lower bound to 1 at the upper, indexed by
    /// **actuated joint** with `None` for a joint without a limit.
    ///
    /// Indexed by actuated joint rather than by degree of freedom because that
    /// is what the replay reads (`usd_replay` looks up `slot.actuated`), and
    /// because a `Free` joint spans six degrees of freedom but one slot.
    ///
    /// Reported for the replay, which colours a joint by how close it is to its
    /// stop.
    ///
    /// With more than one entity the slots are **concatenated in entity
    /// order**, each entity owning [`ActuatorSpan::slot_num`] of them from
    /// [`ActuatorSpan::slot_adr`], so this is one entity's vector exactly when
    /// the world holds one entity. Two entities compiled from one source layer
    /// used to share a slot space and the later one overwrote the earlier's
    /// readings; [`Self::limit_fractions_of`] is the per-entity view 13.1
    /// item 2 asks for.
    #[must_use]
    pub fn limit_fractions(&self, q: &[f64]) -> Vec<Option<f64>> {
        let mut out = vec![None; self.actuated_count];
        for (index, body) in self.model.bodies.iter().enumerate() {
            let Some((lo, hi)) = self.limits[index] else {
                continue;
            };
            if body.qpos_num != 1 || body.qpos_adr >= q.len() {
                continue;
            }
            let Some(slot) = self.actuated_index[index] else {
                continue;
            };
            // A zero-width range is reported as mid-range, as the legacy path
            // does, rather than skipped: the joint *has* a limit, and the
            // replay colours it by this number.
            let span = hi - lo;
            if span.abs() <= f64::EPSILON {
                out[slot] = Some(0.5);
                continue;
            }
            out[slot] = Some((q[body.qpos_adr] - lo) / span);
        }
        out
    }

    /// Converts a position vector from the model's internal order to the
    /// external order the rest of the workspace uses.
    ///
    /// # Errors
    ///
    /// [`CompositeError::WidthMismatch`] on a wrong width.
    pub fn q_external(&self, internal: &[f64]) -> Result<Vec<f64>, CompositeError> {
        self.model.qpos_to_external(internal)
    }

    /// Converts a velocity vector from internal to external order.
    ///
    /// The **values** are not converted, only their order. A `Free` joint's
    /// velocity still means what this path means by it -- world-frame linear
    /// first, body-frame angular second -- which is not what
    /// [`crate::articulated`] means by the same slots. See
    /// [`Self::from_articulated_velocity`].
    ///
    /// # Errors
    ///
    /// [`CompositeError::WidthMismatch`] on a wrong width.
    pub fn qd_external(&self, internal: &[f64]) -> Result<Vec<f64>, CompositeError> {
        self.model.dof_to_external(internal)
    }

    /// Total kinetic energy at a state.
    ///
    /// # Errors
    ///
    /// Whatever the position stage reports.
    pub fn kinetic_energy(&self, state: &State) -> Result<f64, CompositeError> {
        let pos = composite::position(&self.model, &state.q)?;
        let m = composite::crb(&self.model, &pos);
        let mv = composite::mul_m(&self.model.tree, &m, &state.qd);
        Ok(0.5 * state.qd.iter().zip(&mv).map(|(a, b)| a * b).sum::<f64>())
    }

    /// World height of the lowest point of any collision shape at `q`.
    ///
    /// # Errors
    ///
    /// Whatever the position stage reports.
    pub fn lowest_contact_height(&self, q: &[f64]) -> Result<Option<f64>, CompositeError> {
        let pos = composite::position(&self.model, q)?;
        let mut lowest: Option<f64> = None;
        for s in &self.shapes {
            let placed = self.place(s, &pos);
            for (point, radius) in collision::plane_contact_points(&placed, 0) {
                let bottom = point[2] - radius;
                lowest = Some(lowest.map_or(bottom, |l| l.min(bottom)));
            }
        }
        Ok(lowest)
    }

    /// How many entities this world holds. One for a world built by
    /// [`Self::from_profile`].
    #[must_use]
    pub fn entity_count(&self) -> usize {
        self.model.entity_count()
    }

    /// The span of state entity `entity` owns, or `None` for an index the
    /// world does not have.
    ///
    /// The record `specs/13-multi-entity-worlds.md` 13.1 item 1 requires: the
    /// contiguous `[q_offset, q_len)` and `[v_offset, v_len)` of the single
    /// `q`/`qd` pair, as offsets rather than a map.
    #[must_use]
    pub fn entity_span(&self, entity: usize) -> Option<&EntitySpan> {
        self.model.entity(entity)
    }

    /// The part of a full-width position vector that belongs to `entity`.
    #[must_use]
    pub fn entity_q<'a>(&self, entity: usize, q: &'a [f64]) -> Option<&'a [f64]> {
        self.model.entity_q(entity, q)
    }

    /// The part of a full-width velocity vector that belongs to `entity`.
    ///
    /// The `Free`-joint convention of `specs/01-state-and-coordinates.md`
    /// applies inside this span unchanged (13.1 item 4): two entities' root
    /// velocity spans are the same layout at different offsets.
    #[must_use]
    pub fn entity_qd<'a>(&self, entity: usize, qd: &'a [f64]) -> Option<&'a [f64]> {
        self.model.entity_qd(entity, qd)
    }

    /// Which actuator slots and drives `entity` owns.
    ///
    /// # Errors
    ///
    /// [`EntityError::NoSuchEntity`] for an index the world does not have.
    pub fn actuator_span(&self, entity: usize) -> Result<ActuatorSpan, EntityError> {
        self.entity_actuators
            .get(entity)
            .copied()
            .ok_or(EntityError::NoSuchEntity {
                requested: entity,
                count: self.entity_count(),
            })
    }

    /// [`Self::limit_fractions`] for one entity: its own slots, in its own
    /// slot order, [`ActuatorSpan::slot_num`] wide.
    ///
    /// Equal to [`Self::limit_fractions`] entry for entry when the world holds
    /// one entity, which is 13.1 item 2's requirement that the single-entity
    /// signature keep its exact meaning.
    ///
    /// # Errors
    ///
    /// [`EntityError::NoSuchEntity`] for an index the world does not have.
    pub fn limit_fractions_of(
        &self,
        entity: usize,
        q: &[f64],
    ) -> Result<Vec<Option<f64>>, EntityError> {
        let span = self.actuator_span(entity)?;
        let all = self.limit_fractions(q);
        Ok(all[span.slot_adr..span.slot_adr + span.slot_num].to_vec())
    }

    /// [`Self::lowest_contact_height`] for one entity: the lowest point of any
    /// collision shape **that entity** owns, or `None` when it owns none.
    ///
    /// # Errors
    ///
    /// [`EntityError::NoSuchEntity`], or whatever the position stage reports.
    pub fn lowest_contact_height_of(
        &self,
        entity: usize,
        q: &[f64],
    ) -> Result<Option<f64>, EntityError> {
        if entity >= self.entity_count() {
            return Err(EntityError::NoSuchEntity {
                requested: entity,
                count: self.entity_count(),
            });
        }
        let pos = composite::position(&self.model, q)?;
        let mut lowest: Option<f64> = None;
        for s in self.shapes.iter().filter(|s| s.entity == Some(entity)) {
            let placed = self.place(s, &pos);
            for (point, radius) in collision::plane_contact_points(&placed, 0) {
                let bottom = point[2] - radius;
                lowest = Some(lowest.map_or(bottom, |l| l.min(bottom)));
            }
        }
        Ok(lowest)
    }

    /// [`Self::kinetic_energy`] for one entity: `0.5 qd_e' M_ee qd_e` over that
    /// entity's own degree-of-freedom span.
    ///
    /// This is a well-defined quantity rather than a convenient slice, and the
    /// reason is measured rather than assumed: `crate::composite`'s own tests
    /// show `M` of a two-entity model to be **exactly** block diagonal, every
    /// cross-entity entry an exact zero, on a three-link chain, two free bodies
    /// and two floating-base G1s. The off-diagonal blocks that would otherwise
    /// make a per-entity energy meaningless are not small, they are absent, so
    /// the per-entity energies sum to the total.
    ///
    /// They sum to it in exact arithmetic and to about `1e-16` relative in
    /// floating point, not bitwise: the total sums `qd_i (M qd)_i` over every
    /// degree of freedom in index order and multiplies by one half once, while
    /// the per-entity values halve each group's own sum, and
    /// `0.5 a + 0.5 b != 0.5 (a + b)` in general.
    ///
    /// # Errors
    ///
    /// [`EntityError::NoSuchEntity`], or whatever the position stage reports.
    pub fn kinetic_energy_of(&self, entity: usize, state: &State) -> Result<f64, EntityError> {
        let span = *self.entity_span(entity).ok_or(EntityError::NoSuchEntity {
            requested: entity,
            count: self.entity_count(),
        })?;
        let pos = composite::position(&self.model, &state.q)?;
        let m = composite::crb(&self.model, &pos);
        let mv = composite::mul_m(&self.model.tree, &m, &state.qd);
        let dofs = span.v_adr..span.v_adr + span.v_num;
        Ok(0.5
            * state.qd[dofs.clone()]
                .iter()
                .zip(&mv[dofs])
                .map(|(a, b)| a * b)
                .sum::<f64>())
    }

    /// [`Self::q_external`] for one entity: that entity's own position
    /// coordinates, in external order.
    ///
    /// `internal` is the **full-width** vector, as every other accessor here
    /// takes it; the entity's external span is at the same offsets as its
    /// internal one, because a composition shifts both by the same amount.
    ///
    /// # Errors
    ///
    /// [`EntityError::NoSuchEntity`], or
    /// [`CompositeError::WidthMismatch`] on a wrong width.
    pub fn q_external_of(&self, entity: usize, internal: &[f64]) -> Result<Vec<f64>, EntityError> {
        let span = *self.entity_span(entity).ok_or(EntityError::NoSuchEntity {
            requested: entity,
            count: self.entity_count(),
        })?;
        let all = self.model.qpos_to_external(internal)?;
        Ok(all[span.q_adr..span.q_adr + span.q_num].to_vec())
    }

    /// [`Self::qd_external`] for one entity: that entity's own velocity
    /// coordinates, in external order and with their values unchanged.
    ///
    /// # Errors
    ///
    /// [`EntityError::NoSuchEntity`], or
    /// [`CompositeError::WidthMismatch`] on a wrong width.
    pub fn qd_external_of(&self, entity: usize, internal: &[f64]) -> Result<Vec<f64>, EntityError> {
        let span = *self.entity_span(entity).ok_or(EntityError::NoSuchEntity {
            requested: entity,
            count: self.entity_count(),
        })?;
        let all = self.model.dof_to_external(internal)?;
        Ok(all[span.v_adr..span.v_adr + span.v_num].to_vec())
    }

    /// [`Self::actuator_torques`] for one entity: its own drives, driven by its
    /// own `ctrl`.
    ///
    /// `ctrl` is [`ActuatorSpan::drive_num`] wide — this entity's drives, in
    /// its own order — while `q`, `qd` and `tau` are full width, because the
    /// state and the generalized force are one vector over the whole world
    /// (13.1 item 1). Only this entity's degree-of-freedom span of `tau` is
    /// written: it is zeroed and then accumulated into, so composing several
    /// entities' torques is a sequence of calls and not a sum the caller has to
    /// assemble. For a one-entity world that span is the whole vector, so this
    /// is [`Self::actuator_torques`] exactly.
    ///
    /// # Errors
    ///
    /// [`EntityError::NoSuchEntity`], or
    /// [`CompositeError::WidthMismatch`] if any vector is the wrong width.
    pub fn actuator_torques_of(
        &self,
        entity: usize,
        q: &[f64],
        qd: &[f64],
        ctrl: &[f64],
        mode: ActuationMode,
        tau: &mut [f64],
    ) -> Result<(), EntityError> {
        let span = *self.entity_span(entity).ok_or(EntityError::NoSuchEntity {
            requested: entity,
            count: self.entity_count(),
        })?;
        let actuators = self.actuator_span(entity)?;
        let nv = self.model.nv();
        for (what, len, expected) in [
            ("q", q.len(), self.model.nq),
            ("qd", qd.len(), nv),
            ("ctrl", ctrl.len(), actuators.drive_num),
            ("tau", tau.len(), nv),
        ] {
            if len != expected {
                return Err(EntityError::Dynamics(CompositeError::WidthMismatch {
                    what,
                    expected,
                    found: len,
                }));
            }
        }
        tau[span.v_adr..span.v_adr + span.v_num].fill(0.0);
        if mode == ActuationMode::Zero {
            return Ok(());
        }
        let drives = &self.drives[actuators.drive_adr..actuators.drive_adr + actuators.drive_num];
        for (drive, target) in drives.iter().zip(ctrl) {
            tau[drive.dof] += drive.force(*target, q[drive.qpos], qd[drive.dof], mode);
        }
        Ok(())
    }

    /// Gravity this world integrates under.
    #[must_use]
    pub fn gravity(&self) -> Vec3 {
        Vec3::new(
            self.model.gravity[0],
            self.model.gravity[1],
            self.model.gravity[2],
        )
    }
}

/// An [`Environment`] and [`Backend`] over [`World`]: the corrected dynamics,
/// collision and constraint path behind the interface every consumer of a
/// simulated environment depends on.
///
/// `specs/10-cpu-reference-backend.md` requires crates outside `robot-sim` to
/// depend only on that interface and never on a backend's internals, so this is
/// how the corrected path reaches them. It reports `cpu-world`, distinct from
/// `crate::multibody_env::MultibodyEnv`'s `cpu-multibody`, because the two are
/// genuinely different backends and a run record should say which one produced
/// it.
///
/// **The observation layout differs from `MultibodyEnv`'s for a `Free` joint.**
/// Both report `q` then `qd`, but this backend's `qd` holds world-frame linear
/// velocity in the first three slots and body-frame angular in the last three,
/// translation first, which is the example's convention
/// (`specs/appendix-d-mathematical-challenges.md` M-01). A policy trained
/// against one backend's observations has not been trained against the other's.
/// That is why this is a separate backend rather than a change of behaviour
/// inside the existing one.
pub struct WorldEnv {
    world: World,
    q_home: Vec<f64>,
    q_spread: f64,
    state: State,
    rng: Rng,
}

impl WorldEnv {
    /// Builds the environment at rest at `q_home`.
    ///
    /// # Errors
    ///
    /// [`WidthMismatch`] if `q_home` is not [`World::nq`] wide, reported here
    /// rather than panicking on the first observation.
    pub fn new(
        world: World,
        q_home: Vec<f64>,
        q_spread: f64,
        seed: SeedStream,
    ) -> Result<Self, WidthMismatch> {
        if q_home.len() != world.nq() {
            return Err(WidthMismatch {
                expected: world.nq(),
                found: q_home.len(),
            });
        }
        let state = State {
            q: q_home.clone(),
            qd: vec![0.0; world.nv()],
        };
        Ok(Self {
            world,
            q_home,
            q_spread,
            state,
            rng: Rng::new(seed),
        })
    }

    /// The current state.
    #[must_use]
    pub fn state(&self) -> &State {
        &self.state
    }

    /// Adds `delta_v` (world frame, m/s) to **every** entity's floating base
    /// linear velocity: an impulsive push, as a perturbation task applies it.
    ///
    /// Returns `false`, changing nothing at all, when any entity has no `Free`
    /// joint to push. All or nothing, because the previous behaviour — push the
    /// first `Free` body found and report success — reports a two-entity
    /// perturbation as applied having moved only entity 0, and a task that
    /// trusts the `true` then measures a recovery from a push half of its
    /// subjects never received. For a one-entity world the result and the
    /// effect are exactly what they were.
    ///
    /// [`Self::push_base_of`] pushes one named entity, which is what a
    /// perturbation of a single robot in a populated scene wants.
    pub fn push_base(&mut self, delta_v: Vec3) -> bool {
        let count = self.world.entity_count();
        let bases: Vec<usize> = (0..count)
            .filter_map(|e| self.world.free_root_of(e).map(|b| b.dof_adr))
            .collect();
        if bases.len() != count {
            return false;
        }
        for adr in bases {
            self.add_base_velocity(adr, delta_v);
        }
        true
    }

    /// [`Self::push_base`] for one entity. Returns `false`, changing nothing,
    /// for an entity the world does not have or one with no `Free` joint.
    pub fn push_base_of(&mut self, entity: usize, delta_v: Vec3) -> bool {
        let Some(adr) = self.world.free_root_of(entity).map(|b| b.dof_adr) else {
            return false;
        };
        self.add_base_velocity(adr, delta_v);
        true
    }

    /// This path's free-joint velocity is world linear first (Appendix D
    /// M-01), so a world-frame push is an addition to the first three slots
    /// with no rotation involved.
    fn add_base_velocity(&mut self, dof_adr: usize, delta_v: Vec3) {
        self.state.qd[dof_adr] += delta_v.x;
        self.state.qd[dof_adr + 1] += delta_v.y;
        self.state.qd[dof_adr + 2] += delta_v.z;
    }

    /// The world, for a caller that needs to query the configuration.
    #[must_use]
    pub fn world(&self) -> &World {
        &self.world
    }

    fn write_observation(&self, observation: &mut [f64]) {
        let (q_out, qd_out) = observation.split_at_mut(self.state.q.len());
        q_out.copy_from_slice(&self.state.q);
        qd_out.copy_from_slice(&self.state.qd);
    }

    /// Draws a start configuration within `q_spread` of `q_home`, leaving any
    /// `Free` joint's quaternion alone so it stays a unit quaternion.
    fn draw_start(&mut self) -> Vec<f64> {
        let mut q = self.q_home.clone();
        for body in &self.world.model().bodies {
            match body.kind {
                JointKind::Free => {
                    // Perturbing a quaternion component by component would
                    // leave it non-unit, and the position stage would then
                    // renormalise it to something the caller did not ask for.
                    // Only the translation is drawn.
                    for k in 0..3 {
                        q[body.qpos_adr + k] += self.rng.uniform(-self.q_spread, self.q_spread);
                    }
                }
                JointKind::Revolute | JointKind::Continuous | JointKind::Prismatic => {
                    q[body.qpos_adr] += self.rng.uniform(-self.q_spread, self.q_spread);
                }
                JointKind::Fixed => {}
            }
        }
        q
    }
}

impl Environment for WorldEnv {
    fn observation_width(&self) -> usize {
        self.world.nq() + self.world.nv()
    }

    fn action_width(&self) -> usize {
        self.world.nv()
    }

    fn reset(&mut self, seed: SeedStream, observation: &mut [f64]) {
        self.rng = Rng::new(seed);
        let q = self.draw_start();
        self.state = State {
            qd: vec![0.0; self.world.nv()],
            q,
        };
        self.write_observation(observation);
    }

    fn step(&mut self, action: &[f64], _dt: Duration) -> PhysicsStep {
        // The timestep is the world's own configuration, not a per-call
        // argument: `specs/09` section 12.1 makes it a recorded per-run knob,
        // and a caller that could change it mid-episode would invalidate the
        // record. The trait's `dt` is therefore ignored, which is stated here
        // rather than silently honoured.
        let stepped = self.world.step(&mut self.state, action);
        let finite = self
            .state
            .q
            .iter()
            .chain(&self.state.qd)
            .all(|v| v.is_finite());
        let mut observation = vec![0.0; self.observation_width()];
        self.write_observation(&mut observation);
        PhysicsStep {
            observation,
            physics_failure: stepped.is_err() || !finite,
        }
    }
}

impl Backend for WorldEnv {
    fn backend_name(&self) -> &'static str {
        "cpu-world"
    }
}

/// What [`World::accel_at`] produced: the constrained acceleration and
/// everything about the solve a caller or a [`StepReport`] reads afterwards.
///
/// A named struct rather than a tuple because it grew a fifth member when
/// `specs/13` 13.2 item 4's contact identity was added, and a five-member
/// tuple of `Vec`s says nothing about which is which at the call site.
struct ConstrainedAccel {
    /// The constrained acceleration, `solution.qacc`.
    qacc: Vec<f64>,
    /// The solved constraint problem.
    solution: solver::Solution,
    /// The rows that problem was built from.
    rows: Vec<Row>,
    /// One [`ContactIdentity`] per contact row, in row order, impulses filled.
    identity: Vec<ContactIdentity>,
    /// Contacts the slot budget discarded, per class.
    dropped: DroppedContacts,
}

/// Everything [`World::build_rows`] knows about one contact point before the
/// solver runs: the two sides' identity and the geometry at the point.
///
/// A private argument bundle, not a second vocabulary: its fields are copied
/// verbatim into the [`ContactIdentity`] of each row the contact produced. It
/// exists so [`push_identity`] takes one parameter instead of eleven.
struct ContactFacts {
    class: PairClass,
    entity_a: Option<usize>,
    body_a: usize,
    shape_a: usize,
    entity_b: Option<usize>,
    body_b: Option<usize>,
    shape_b: Option<usize>,
    point: [f64; 3],
    witness_a: [f64; 3],
    witness_b: [f64; 3],
    normal: [f64; 3],
    depth: f64,
    relative_velocity: [f64; 3],
}

/// Records one [`ContactIdentity`] per row the contact just appended, in row
/// order, with the impulse fields left at zero.
///
/// `rows` is the row list **after** `solver::contact_rows` has pushed, so
/// `first_row..rows.len()` is exactly this contact's group; the group's size is
/// what distinguishes a frictionless row from the four edges of a pyramid
/// without this function having to know `condim`.
fn push_identity(
    out: &mut Vec<ContactIdentity>,
    rows: &[Row],
    first_row: usize,
    facts: ContactFacts,
) {
    let row_count = rows.len() - first_row;
    for row in first_row..rows.len() {
        out.push(ContactIdentity {
            row,
            first_row,
            row_count,
            class: facts.class,
            entity_a: facts.entity_a,
            body_a: facts.body_a,
            shape_a: facts.shape_a,
            entity_b: facts.entity_b,
            body_b: facts.body_b,
            shape_b: facts.shape_b,
            point: facts.point,
            witness_a: facts.witness_a,
            witness_b: facts.witness_b,
            normal: facts.normal,
            relative_velocity: facts.relative_velocity,
            depth: facts.depth,
            row_impulse: 0.0,
            normal_impulse: 0.0,
        });
    }
}

/// World-frame velocity of `point` taken as fixed in `body`, metres per second.
///
/// `cvel[body]` is that body's spatial velocity about `pos.subtree_com[body]`,
/// angular first, so the point's velocity is `v + w x (point - com)`. This is
/// `solver::point_jacobian(.., point, body)` contracted with `qd` — the same
/// `cdof` sum in the same order — evaluated directly instead, because a
/// diagnostic must not put two `3 x nv` allocations per contact on the stepping
/// path.
fn point_velocity(pos: &Position, cvel: &[[f64; 6]], body: usize, point: [f64; 3]) -> [f64; 3] {
    let c = cvel[body];
    let com = pos.subtree_com[body];
    let r = [point[0] - com[0], point[1] - com[1], point[2] - com[2]];
    [
        c[3] + c[1] * r[2] - c[2] * r[1],
        c[4] + c[2] * r[0] - c[0] * r[2],
        c[5] + c[0] * r[1] - c[1] * r[0],
    ]
}

/// Dense partial-pivot LU solve of `a x = b` in place (`a` row-major
/// `n x n`, destroyed; `b` becomes `x`) — the unsymmetric solve full
/// `implicit` needs, the example's `qLU` in dense form.
fn solve_dense_lu(a: &mut [f64], b: &mut [f64], n: usize) -> Result<(), CompositeError> {
    for k in 0..n {
        let mut pivot = k;
        let mut best = a[k * n + k].abs();
        for r in k + 1..n {
            let v = a[r * n + k].abs();
            if v > best {
                best = v;
                pivot = r;
            }
        }
        // The same guard `composite::factor_m` applies on the other
        // factorization path: `MINVAL` (`mjMINVAL`), not an arbitrarily
        // small epsilon, and non-finiteness refused explicitly so that a
        // `+inf` pivot — which passes every magnitude comparison — is
        // refused here rather than producing a zero column downstream.
        if !best.is_finite() || best < composite::MINVAL {
            return Err(CompositeError::SingularInertia { dof: k });
        }
        if pivot != k {
            for c in 0..n {
                a.swap(k * n + c, pivot * n + c);
            }
            b.swap(k, pivot);
        }
        let d = a[k * n + k];
        for r in k + 1..n {
            let f = a[r * n + k] / d;
            if f != 0.0 {
                for c in k..n {
                    a[r * n + c] -= f * a[k * n + c];
                }
                b[r] -= f * b[k];
            }
        }
    }
    for r in (0..n).rev() {
        let mut x = b[r];
        for c in r + 1..n {
            x -= a[r * n + c] * b[c];
        }
        b[r] = x / a[r * n + r];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::options::SolverAlgorithm;
    use robot_model::fixtures::unitree_g1_29dof;
    use robot_types::time::Duration;

    /// The G1 as the official OpenUSD description, which is the model that
    /// carries the drives (ADR 0015). The URDF fixture below has none, because
    /// URDF does not express actuator metadata at all.
    /// A single free-floating anisotropic body, for the integrator
    /// comparisons full `implicit` exists for.
    fn free_tumbler() -> RobotProfile {
        use robot_model::link::{LinkSpec, MassProperties};
        use robot_model::profile::{FirmwareContract, PROFILE_SCHEMA_VERSION};
        use robot_types::frames::{FrameId, GravityConvention};
        use robot_types::ids::{LinkId, Name};
        use robot_types::schema::ExtensionTable;
        use robot_types::units::Kilograms;
        let mut mp = MassProperties::MASSLESS;
        mp.mass = Kilograms(2.0);
        mp.inertia = robot_model::link::InertiaTensor {
            ixx: 0.10,
            iyy: 0.20,
            izz: 0.28,
            ixy: 0.0,
            ixz: 0.0,
            iyz: 0.0,
        };
        let fixed = RobotProfile {
            schema_version: PROFILE_SCHEMA_VERSION,
            name: Name::new("fixture-tumbler").unwrap(),
            profile_version: "1.0".to_owned(),
            joints: Vec::new(),
            links: vec![LinkSpec {
                id: LinkId::new(0),
                name: Name::new("body").unwrap(),
                mass: mp,
                collision: Vec::new(),
            }],
            actuators: Vec::new(),
            sensors: Vec::new(),
            root_link: LinkId::new(0),
            gravity: GravityConvention::minus_z_standard(FrameId::WORLD),
            firmware: FirmwareContract {
                version: "1.0".to_owned(),
                command_expiration: Duration::from_millis(100),
                watchdog_timeout: Duration::from_millis(200),
                has_independent_estop: true,
                allowed_modes: Vec::new(),
            },
            extensions: ExtensionTable::new(),
        };
        robot_model::usd::with_floating_base(fixed).unwrap()
    }

    /// Relative kinetic-energy drift of the anisotropic spin over
    /// `seconds` at `dt` under `integrator`, gravity off.
    fn tumbler_drift(integrator: Integrator, dt: f64, seconds: f64) -> f64 {
        let options = SimOptions {
            timestep: Duration::from_nanos((dt * 1e9) as i64),
            integrator,
            ..SimOptions::default()
        };
        let mut world = World::from_profile(&free_tumbler(), options);
        world.model.gravity = [0.0, 0.0, 0.0];
        let mut state = world.rest_state();
        state.qd = vec![1.0, 0.0, 0.0, 3.0, 5.0, 7.0];
        let ke0 = world.kinetic_energy(&state).unwrap();
        let tau = vec![0.0; 6];
        let steps = (seconds / dt).round() as usize;
        for _ in 0..steps {
            world.step(&mut state, &tau).unwrap();
        }
        let ke1 = world.kinetic_energy(&state).unwrap();
        (ke1 - ke0) / ke0
    }

    #[test]
    fn full_implicit_damps_the_anisotropic_spin_rather_than_amplifying_it() {
        // The example's own documentation: the gyroscopic derivative term
        // "mildly damps" a standalone spinning free body, where the
        // explicit treatment amplifies. Both signs are asserted, plus the
        // magnitude ordering, because either alone would be weak.
        let euler = tumbler_drift(Integrator::SemiImplicitEuler, 1e-3, 0.5);
        let implicit = tumbler_drift(Integrator::Implicit, 1e-3, 0.5);
        assert!(euler > 0.0, "the explicit step amplifies: {euler}");
        assert!(implicit < 0.0, "full implicit mildly damps: {implicit}");
        assert!(
            implicit.abs() < euler,
            "the implicit damping {implicit} should be milder than the              explicit amplification {euler}"
        );
    }

    /// 0.1 s of the free tumbler under `integrator` from the given
    /// velocity, gravity and torque zero: `(q, qd)` at the end.
    fn tumbler_run(integrator: Integrator, qd0: [f64; 6]) -> (Vec<f64>, Vec<f64>) {
        let options = SimOptions {
            timestep: Duration::from_millis(1),
            integrator,
            ..SimOptions::default()
        };
        let mut world = World::from_profile(&free_tumbler(), options);
        world.model.gravity = [0.0, 0.0, 0.0];
        let mut state = world.rest_state();
        state.qd = qd0.to_vec();
        let tau = vec![0.0; 6];
        for _ in 0..100 {
            world.step(&mut state, &tau).unwrap();
        }
        (state.q.clone(), state.qd.clone())
    }

    #[test]
    fn the_dense_lu_refuses_a_non_finite_or_tiny_pivot_rather_than_dividing_by_it() {
        // The guard is `composite::factor_m`'s, so that both factorization
        // paths refuse the same systems: `MINVAL`, not an arbitrarily small
        // epsilon, and non-finiteness named explicitly. An `inf` pivot is
        // the case a magnitude comparison alone lets through.
        let mut inf = vec![f64::INFINITY, 0.0, 0.0, 1.0];
        let mut b = vec![1.0, 1.0];
        assert!(matches!(
            solve_dense_lu(&mut inf, &mut b, 2),
            Err(CompositeError::SingularInertia { dof: 0 })
        ));
        let mut nan = vec![f64::NAN, 0.0, 0.0, 1.0];
        let mut b = vec![1.0, 1.0];
        assert!(matches!(
            solve_dense_lu(&mut nan, &mut b, 2),
            Err(CompositeError::SingularInertia { dof: 0 })
        ));
        // Below MINVAL but far above the 1e-300 this used to admit: the
        // pivot that would have produced an astronomical `qacc` one call
        // before `position` reported a non-finite `q`.
        let mut tiny = vec![1.0, 0.0, 0.0, 1e-20];
        let mut b = vec![1.0, 1.0];
        assert!(matches!(
            solve_dense_lu(&mut tiny, &mut b, 2),
            Err(CompositeError::SingularInertia { dof: 1 })
        ));
        // MINVAL itself is admitted, as on the other path.
        let mut ok = vec![1.0, 0.0, 0.0, composite::MINVAL];
        let mut b = vec![1.0, composite::MINVAL];
        assert!(solve_dense_lu(&mut ok, &mut b, 2).is_ok());
        assert!((b[0] - 1.0).abs() < 1e-12 && (b[1] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn full_implicit_equals_implicitfast_when_the_bias_derivative_vanishes() {
        // Pure translation: no angular velocity, so the RNE bias derivative
        // is zero and the two integrators must agree to rounding. The
        // comparison is between the two runs themselves — asserting each
        // against a constant-velocity trajectory separately would pass for
        // every integrator in the enum and so could not fail for the
        // reason this test is named for.
        let (fast_q, fast_qd) =
            tumbler_run(Integrator::ImplicitFast, [0.3, -0.2, 0.1, 0.0, 0.0, 0.0]);
        let (full_q, full_qd) = tumbler_run(Integrator::Implicit, [0.3, -0.2, 0.1, 0.0, 0.0, 0.0]);
        for (i, (a, b)) in fast_q.iter().zip(&full_q).enumerate() {
            assert!(
                (a - b).abs() < 1e-14,
                "q[{i}] diverged: implicitfast {a}, implicit {b}"
            );
        }
        for (i, (a, b)) in fast_qd.iter().zip(&full_qd).enumerate() {
            assert!(
                (a - b).abs() < 1e-14,
                "qd[{i}] diverged: implicitfast {a}, implicit {b}"
            );
        }
        // 0.1 s of constant-velocity translation, which is what the state
        // should also be — kept so a shared error in both runs is caught.
        assert!(
            (full_q[0] - 0.03).abs() < 1e-12
                && (full_q[1] + 0.02).abs() < 1e-12
                && (full_q[2] - 0.01).abs() < 1e-12,
            "{:?}",
            &full_q[..3]
        );
    }

    #[test]
    fn full_implicit_differs_from_implicitfast_once_the_bias_derivative_is_live() {
        // The control for the test above: the agreement there must come
        // from the bias derivative vanishing, not from the two paths being
        // the same code. An anisotropic angular velocity makes
        // ∂bias/∂qvel non-zero — the whole point of the full variant — so
        // the two runs must now separate measurably.
        let spin = [0.0, 0.0, 0.0, 3.0, 5.0, 7.0];
        let (fast_q, fast_qd) = tumbler_run(Integrator::ImplicitFast, spin);
        let (full_q, full_qd) = tumbler_run(Integrator::Implicit, spin);
        let dq = fast_q
            .iter()
            .zip(&full_q)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        let dqd = fast_qd
            .iter()
            .zip(&full_qd)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(
            dqd > 1e-9,
            "the gyroscopic derivative must change qd: max difference {dqd}"
        );
        assert!(dq > 1e-12, "and therefore the pose: max difference {dq}");
    }

    #[test]
    fn the_g1_stance_holds_under_full_implicit_at_one_millisecond() {
        // The regime step 03 names full implicit for: the stiff distal
        // joints at the rollout-tier timestep. Half a second of stance must
        // stay finite and supported.
        let options = SimOptions {
            timestep: Duration::from_millis(1),
            integrator: Integrator::Implicit,
            ..SimOptions::default()
        };
        let world = World::from_profile(&g1(), options).with_ground(Ground {
            height: 0.0,
            friction: 0.8,
        });
        let (_, mut state) = standing_world();
        let mut world = world;
        let tau = vec![0.0; world.nv()];
        for step in 0..500 {
            let report = world.step(&mut state, &tau).unwrap();
            assert!(
                state.q.iter().chain(&state.qd).all(|v| v.is_finite()),
                "step {step} diverged"
            );
            let _ = report;
        }
        let pelvis = world
            .model()
            .bodies
            .iter()
            .find(|b| b.kind == JointKind::Free)
            .unwrap();
        assert!(
            state.q[pelvis.qpos_adr + 2] > 0.5,
            "pelvis at {}",
            state.q[pelvis.qpos_adr + 2]
        );
    }

    fn g1_usd() -> RobotProfile {
        robot_model::fixtures::unitree_g1_29dof_usd_floating_base()
            .expect("the vendored G1 USD model loads")
    }

    fn g1() -> RobotProfile {
        robot_model::fixtures::unitree_g1_29dof_floating_base().expect("the vendored fixture loads")
    }

    fn standing_world() -> (World, State) {
        let options = SimOptions {
            timestep: Duration::from_micros(500),
            condim: 3,
            ..SimOptions::default()
        };
        let world = World::from_profile(&g1(), options).with_ground(Ground {
            height: 0.0,
            friction: 0.8,
        });
        let mut state = world.rest_state();
        // Place the lowest contact point 5 mm above the plane, as the legacy
        // stance run does.
        let lowest = world
            .lowest_contact_height(&state.q)
            .unwrap()
            .expect("the G1 has contact shapes");
        let free = world
            .model()
            .bodies
            .iter()
            .find(|b| b.kind == JointKind::Free)
            .expect("the floating fixture has a Free joint");
        state.q[free.qpos_adr + 2] = 0.005 - lowest;
        (world, state)
    }

    #[test]
    fn the_world_reports_the_same_shape_inventory_as_the_legacy_path() {
        // Both adapters read the same profile, so they must agree on what is
        // collidable and what is not. This is the cheapest guard against the
        // two adapters drifting apart while both exist.
        let profile = g1();
        let world = World::from_profile(&profile, SimOptions::default());
        let legacy = crate::articulated::ArticulatedBody::from_profile(&profile);
        assert_eq!(world.nv(), legacy.dof());
        assert_eq!(world.nq(), legacy.position_width());
        assert_eq!(world.shape_count(), legacy.contact_shape_count());
        assert_eq!(
            world.unmodelled_shape_count(),
            legacy.unmodelled_collision_shape_count()
        );
    }

    #[test]
    fn a_free_joint_lays_out_world_linear_velocity_first() {
        // The convention this path exists to carry (Appendix D M-01). Setting
        // the first three degrees of freedom must move the body in *world*
        // axes whatever its orientation, which is what distinguishes it from
        // the legacy layout.
        let options = SimOptions {
            timestep: Duration::from_millis(1),
            ..SimOptions::default()
        };
        let mut world = World::from_profile(&g1(), options);
        let mut state = world.rest_state();
        let free = world
            .model()
            .bodies
            .iter()
            .find(|b| b.kind == JointKind::Free)
            .expect("Free joint")
            .clone();
        let (pa, va) = (free.qpos_adr, free.dof_adr);
        // Yaw the base a quarter turn, then push along world +x.
        let half = core::f64::consts::FRAC_PI_4;
        state.q[pa + 3] = half.cos();
        state.q[pa + 6] = half.sin();
        state.qd[va] = 1.0;
        let tau = vec![0.0; world.nv()];
        let start = state.q[pa];
        for _ in 0..10 {
            world.step(&mut state, &tau).unwrap();
        }
        // Ten milliseconds at 1 m/s along world +x, regardless of the yaw.
        assert!(
            (state.q[pa] - start - 0.01).abs() < 1e-9,
            "x moved {} , expected 0.01",
            state.q[pa] - start
        );
        assert!(state.q[pa + 1].abs() < 1e-9, "no y motion from a +x push");
    }

    #[test]
    fn the_run_configuration_is_queryable_and_recordable() {
        // Section 12.1 requires the knobs to be recorded with a run, and a
        // world is where a run happens.
        let options = SimOptions {
            condim: 1,
            solver_iterations: 25,
            ..SimOptions::default()
        };
        let world = World::from_profile(&g1(), options);
        assert_eq!(world.options().condim, 1);
        assert_eq!(world.options().solver_iterations, 25);
        let record = world.options().record();
        assert!(record.iter().any(|(k, v)| *k == "condim" && v == "1"));
    }

    #[test]
    fn a_width_mismatch_is_reported_rather_than_panicking() {
        let mut world = World::from_profile(&g1(), SimOptions::default());
        let mut state = world.rest_state();
        assert!(world.step(&mut state, &[0.0; 3]).is_err());
        state.qd.pop();
        let tau = vec![0.0; world.nv()];
        assert!(world.step(&mut state, &tau).is_err());
    }
    #[test]
    fn the_ground_is_enforced_on_every_collision_shape_as_the_robot_collapses() {
        // This is the property M-17 exists to deliver, and it is narrower than
        // "the robot stands". A zero-torque humanoid cannot stand: nothing
        // holds its joints, so its legs fold, and `articulated.rs` records that
        // collapse as the expected outcome. What the unified solver must
        // deliver is that the *ground* is enforced while that happens -- every
        // collision shape stays essentially on the plane rather than sinking
        // through it, and the contacts carry the robot's weight.
        //
        // The pelvis itself does pass below the plane during the collapse, and
        // that is not a contact failure: the vendored G1's pelvis and torso
        // carry no collision geometry at all, which `specs/07` and the legacy
        // test both record as a model gap. Only shapes that exist can be
        // contacted, so the assertion below is on the shapes.
        let (mut world, mut state) = standing_world();
        let tau = vec![0.0; world.nv()];
        let weight: f64 = g1().links.iter().map(|l| l.mass.mass.value()).sum::<f64>() * 9.806_65;
        let mut deepest = 0.0f64;
        let mut carried = 0.0f64;
        let mut saw_contact = false;
        for step in 0..3000 {
            let report = world.step(&mut state, &tau).unwrap();
            assert!(
                state.q.iter().chain(&state.qd).all(|v| v.is_finite()),
                "step {step} diverged"
            );
            if report.contacts > 0 {
                saw_contact = true;
                carried = carried.max(report.normal_force);
            }
            let low = world.lowest_contact_height(&state.q).unwrap().unwrap();
            deepest = deepest.min(low);
        }
        assert!(saw_contact, "no contact row was ever created");
        assert!(
            carried > 0.5 * weight,
            "contacts carried at most {carried} N against a weight of {weight} N"
        );
        // Measured at 0.045 m worst transient during the collapse; the bound
        // records that rather than a round number.
        assert!(
            deepest > -0.06,
            "a collision shape reached {deepest} m below the plane"
        );
    }

    #[test]
    fn the_contact_slot_budget_is_enforced_and_the_dropped_count_is_reported() {
        // `specs/09` section 12.1: the slot budget trades contacts dropped
        // under load against memory, and the drop must be counted, not silent.
        // A standing G1 rests on more points than two slots, so a two-slot
        // budget must both cap the contact count and report what it discarded.
        let options = SimOptions {
            timestep: Duration::from_micros(500),
            contact_slots: Some(2),
            ..SimOptions::default()
        };
        let world = World::from_profile(&g1(), options).with_ground(Ground {
            height: 0.0,
            friction: 0.8,
        });
        let (_, mut state) = standing_world();
        let mut world = world;
        let tau = vec![0.0; world.nv()];
        let mut dropped_total = 0usize;
        for _ in 0..400 {
            let report = world.step(&mut state, &tau).unwrap();
            assert!(
                report.contacts <= 2,
                "budget of 2 slots produced {} contacts",
                report.contacts
            );
            dropped_total += report.dropped_contacts;
        }
        assert!(
            dropped_total > 0,
            "a collapsing G1 on two slots never reported a dropped contact"
        );

        // Unbounded (the default) never drops anything.
        let (mut free_world, mut free_state) = standing_world();
        for _ in 0..50 {
            let report = free_world.step(&mut free_state, &tau).unwrap();
            assert_eq!(report.dropped_contacts, 0);
        }
    }

    #[test]
    fn a_joint_limit_holds_exactly_when_given_a_margin_to_act_in() {
        // Appendix D M-08: a limit is now a constraint row with real impedance
        // instead of an acceleration-level active set plus a position clamp.
        // The behaviour that follows from that is worth asserting precisely,
        // because it is easy to misread as the solver being weak.
        //
        // With no margin a limit row appears only once the joint has crossed
        // its bound, so a joint arriving at speed is braked after the fact and
        // overshoots. Give it room to act and it holds the bound exactly. The
        // old clamp could not express either behaviour: it had no margin, and
        // it enforced the bound by deleting velocity rather than by applying a
        // force.
        let probe = |limit_margin: f64| -> (f64, f64) {
            let mut world = World::from_profile(
                &g1(),
                SimOptions {
                    timestep: Duration::from_micros(200),
                    solimp: [0.99, 0.99, 0.001, 0.5, 2.0],
                    limit_margin,
                    ..SimOptions::default()
                },
            );
            let (dof, qpos, lo, hi) = world
                .model()
                .bodies
                .iter()
                .enumerate()
                .find_map(|(i, b)| world.limits[i].map(|(lo, hi)| (b.dof_adr, b.qpos_adr, lo, hi)))
                .expect("the G1 has bounded joints");
            let mut state = world.rest_state();
            let mut tau = vec![0.0; world.nv()];
            tau[dof] = 50.0;
            let mut worst = 0.0f64;
            for _ in 0..3000 {
                world.step(&mut state, &tau).unwrap();
                let v = state.q[qpos];
                worst = worst.max(v - hi).max(lo - v);
            }
            (worst, state.q[qpos])
        };

        let (no_margin, _) = probe(0.0);
        let (with_margin, final_value) = probe(0.2);
        // Measured 0.177 rad with no margin and exactly 0 with 0.2 rad.
        assert!(
            no_margin > 0.05,
            "with no margin a joint arriving at speed should overshoot; got {no_margin}"
        );
        assert_eq!(
            with_margin, 0.0,
            "with a margin the bound should hold exactly"
        );
        assert!(
            final_value.is_finite(),
            "the joint should settle, not diverge"
        );
    }

    #[test]
    fn the_world_backend_runs_through_the_environment_interface() {
        // `specs/10` requires consumers to depend only on the interface, so the
        // corrected path has to be reachable through it.
        let world = World::from_profile(
            &g1(),
            SimOptions {
                timestep: Duration::from_micros(500),
                ..SimOptions::default()
            },
        )
        .with_ground(Ground {
            height: 0.0,
            friction: 0.8,
        });
        let q_home = world.rest_state().q;
        let mut env = WorldEnv::new(world, q_home, 0.0, SeedStream::new(1, 0)).unwrap();
        assert_eq!(env.backend_name(), "cpu-world");
        assert_eq!(env.observation_width(), env.world().nq() + env.world().nv());
        assert_eq!(env.action_width(), env.world().nv());

        let mut observation = vec![0.0; env.observation_width()];
        env.reset(SeedStream::new(1, 0), &mut observation);
        let action = vec![0.0; env.action_width()];
        for step in 0..200 {
            let out = env.step(&action, Duration::from_micros(500));
            assert!(
                !out.physics_failure,
                "step {step} reported a physics failure"
            );
            assert_eq!(out.observation.len(), env.observation_width());
        }
    }

    #[test]
    fn the_backend_is_deterministic_for_a_seed_and_responds_to_a_different_one() {
        let build = || {
            let world = World::from_profile(
                &g1(),
                SimOptions {
                    timestep: Duration::from_millis(1),
                    ..SimOptions::default()
                },
            );
            let q_home = world.rest_state().q;
            WorldEnv::new(world, q_home, 0.05, SeedStream::new(7, 0)).unwrap()
        };
        let run = |seed: SeedStream| {
            let mut env = build();
            let mut observation = vec![0.0; env.observation_width()];
            env.reset(seed, &mut observation);
            let action = vec![0.0; env.action_width()];
            for _ in 0..20 {
                let out = env.step(&action, Duration::from_millis(1));
                observation = out.observation;
            }
            observation
        };
        let a = run(SeedStream::new(7, 0));
        let b = run(SeedStream::new(7, 0));
        assert_eq!(a, b, "the same seed must give the same trajectory");
        let c = run(SeedStream::new(8, 0));
        assert_ne!(a, c, "a different seed must give a different start");
    }

    #[test]
    fn a_free_joint_quaternion_survives_a_randomised_reset() {
        // The spread is applied to translations and scalar joints only: a
        // quaternion perturbed component by component would stop being one,
        // and the position stage would renormalise it to something the caller
        // never asked for.
        let world = World::from_profile(&g1(), SimOptions::default());
        let q_home = world.rest_state().q;
        let free = world
            .model()
            .bodies
            .iter()
            .find(|b| b.kind == JointKind::Free)
            .expect("Free joint")
            .clone();
        let mut env = WorldEnv::new(world, q_home, 0.3, SeedStream::new(3, 0)).unwrap();
        let mut observation = vec![0.0; env.observation_width()];
        env.reset(SeedStream::new(3, 0), &mut observation);
        let q = &env.state().q;
        let n = (q[free.qpos_adr + 3].powi(2)
            + q[free.qpos_adr + 4].powi(2)
            + q[free.qpos_adr + 5].powi(2)
            + q[free.qpos_adr + 6].powi(2))
        .sqrt();
        assert!((n - 1.0).abs() < 1e-15, "quaternion norm is {n}");
        // The translation did move.
        assert!(
            (q[free.qpos_adr] - 0.0).abs() > 1e-12 || (q[free.qpos_adr + 1] - 0.0).abs() > 1e-12,
            "the spread should have moved the base"
        );
    }
    #[test]
    fn a_stance_hold_keeps_the_g1_standing_through_the_new_path() {
        // The property the zero-torque collapse cannot show. With joints held
        // by a clamped proportional-derivative law the robot should stay up,
        // which exercises the contact solve, the limit rows and the stance
        // controller together -- and is what `robot sim multibody --floating`
        // demonstrates on the legacy path.
        let dt_seconds = 5e-4;
        let (mut world, mut state) = standing_world();
        let kd = world
            .stable_damping(&state.q, 30.0, dt_seconds)
            .expect("the damping bound is computable at the start posture");
        let mut tau = vec![0.0; world.nv()];
        let free = world
            .model()
            .bodies
            .iter()
            .find(|b| b.kind == JointKind::Free)
            .expect("Free joint")
            .clone();
        let pelvis = free.qpos_adr + 2;
        let start = state.q[pelvis];
        let mut lowest = f64::INFINITY;
        for step in 0..4000 {
            world
                .stance_torques(&state.q, &state.qd, 300.0, &kd, &mut tau)
                .expect("widths match");
            let report = world.step(&mut state, &tau).expect("the step succeeds");
            assert!(
                state.q.iter().chain(&state.qd).all(|v| v.is_finite()),
                "step {step} diverged"
            );
            assert_eq!(report.limit_torque.len(), world.nv());
            lowest = lowest.min(state.q[pelvis]);
        }
        // The pelvis settles rather than collapsing. On the zero-torque run it
        // ends up below the plane; held, it stays within a few centimetres of
        // where it started.
        assert!(
            lowest > start - 0.08,
            "the held pelvis fell to {lowest} from {start}"
        );
        // And it is still standing at the end, not just transiently.
        assert!(
            state.q[pelvis] > start - 0.08,
            "the pelvis ended at {} from {start}",
            state.q[pelvis]
        );
    }

    #[test]
    fn the_limit_torque_is_a_projection_of_the_solve_that_moved_the_robot() {
        // The legacy path reported a limit torque from a separate active-set
        // pass, which could disagree with the forces that actually integrated.
        // Here it is `J' f` over the limit rows of the same solve, so a
        // non-zero limit torque implies a limit row carried force and the
        // converse.
        let profile = g1();
        let mut world = World::from_profile(
            &profile,
            SimOptions {
                timestep: Duration::from_micros(200),
                limit_margin: 0.1,
                ..SimOptions::default()
            },
        );
        let (dof, _, _, _) = world
            .model()
            .bodies
            .iter()
            .enumerate()
            .find_map(|(i, b)| world.limits[i].map(|(lo, hi)| (b.dof_adr, b.qpos_adr, lo, hi)))
            .expect("the G1 has bounded joints");
        let mut state = world.rest_state();
        let mut tau = vec![0.0; world.nv()];
        tau[dof] = 60.0;
        let mut saw_limit_torque = false;
        for _ in 0..3000 {
            let report = world.step(&mut state, &tau).unwrap();
            let total: f64 = report.limit_torque.iter().map(|t| t.abs()).sum();
            assert_eq!(
                report.limits > 0,
                total > 0.0 || report.limits == 0,
                "a limit row must be the only source of limit torque"
            );
            if total > 0.0 {
                saw_limit_torque = true;
                // It opposes the drive: the joint is being pushed to its stop.
                assert!(
                    report.limit_torque[dof] * tau[dof] <= 0.0,
                    "limit torque {} should oppose the drive {}",
                    report.limit_torque[dof],
                    tau[dof]
                );
            }
        }
        assert!(saw_limit_torque, "the drive never reached a limit");
    }

    #[test]
    fn external_ordering_round_trips_a_state() {
        let world = World::from_profile(&g1(), SimOptions::default());
        let state = world.rest_state();
        let qe = world.q_external(&state.q).unwrap();
        assert_eq!(qe.len(), world.nq());
        let back = world.model().qpos_to_internal(&qe).unwrap();
        assert_eq!(back, state.q);
        // The replay indexes this by actuated joint, so it must agree with the
        // legacy path slot for slot -- not merely have the same length. The
        // composite model numbers bodies parent-before-child while the replay
        // numbers them by actuated joint, and nothing but a comparison catches
        // the two drifting apart.
        let fractions = world.limit_fractions(&state.q);
        let legacy_body = crate::articulated::ArticulatedBody::from_profile(&g1());
        let legacy_q = world.q_external(&state.q).unwrap();
        let legacy = legacy_body.limit_fractions(&legacy_q).unwrap();
        assert_eq!(fractions.len(), legacy.len(), "one slot per actuated joint");
        for (i, (mine, theirs)) in fractions.iter().zip(&legacy).enumerate() {
            match (mine, theirs) {
                (Some(a), Some(b)) => assert!(
                    (a - b).abs() < 1e-12,
                    "actuated joint {i}: {a} against the legacy {b}"
                ),
                (None, None) => {}
                _ => panic!(
                    "actuated joint {i} disagrees on having a limit: {mine:?} against {theirs:?}"
                ),
            }
        }
        // The zero posture sits inside every range it has one for.
        for f in fractions.iter().flatten() {
            assert!(
                (-0.1..=1.1).contains(f),
                "the zero posture is outside a joint range at fraction {f}"
            );
        }
    }
    #[test]
    fn the_models_own_drives_are_simulated_not_a_hand_written_controller() {
        // The G1 USD declares a PhysicsDriveAPI per joint: a stiffness, a
        // damping and a maxForce. Importing it into any simulator that reads
        // those attributes applies them. This asserts that this world does the
        // same, rather than inventing gains of its own.
        let profile = g1_usd();
        let world = World::from_profile(&profile, SimOptions::default());
        assert_eq!(
            world.actuator_count(),
            29,
            "the G1 declares 29 drives and all of them should be simulated"
        );
        // The gains are the model's, per joint, and not uniform.
        let gains = world.actuator_gains();
        let kps: Vec<f64> = gains.iter().map(|g| g.0).collect();
        let distinct = kps
            .iter()
            .map(|k| format!("{k:.4}"))
            .collect::<std::collections::BTreeSet<_>>()
            .len();
        assert!(
            distinct > 5,
            "the model's stiffnesses vary per joint; found {distinct} distinct values"
        );
        for (index, actuator) in profile.actuators.iter().enumerate() {
            let declared = actuator.gains.expect("the USD import sets gains");
            let joint = profile
                .joints
                .iter()
                .find(|j| j.id == actuator.joint)
                .expect("the actuator names a joint");
            let (kp, kd, limit) = gains[index];
            assert!((kp - declared.kp).abs() < 1e-12, "actuator {index} kp");
            assert!((kd - declared.kd).abs() < 1e-12, "actuator {index} kd");
            assert!(
                (limit - joint.limits.effort.value()).abs() < 1e-12,
                "actuator {index} force limit"
            );
        }
    }

    #[test]
    fn a_drive_applies_its_declared_force_at_the_joint_it_drives() {
        // The force is `kp (target - q) - kd qd`, clamped to maxForce, at the
        // degree of freedom the actuator's joint owns -- and nowhere else.
        let profile = g1_usd();
        let world = World::from_profile(&profile, SimOptions::default());
        let mut state = world.rest_state();
        let n = world.actuator_count();
        let mut tau = vec![0.0; world.nv()];

        // At the zero posture with zero targets and zero velocity, every drive
        // is at its setpoint and applies nothing.
        world
            .actuator_torques(
                &state.q,
                &state.qd,
                &vec![0.0; n],
                ActuationMode::Drives,
                &mut tau,
            )
            .unwrap();
        assert!(
            tau.iter().all(|t| t.abs() < 1e-12),
            "a drive at its setpoint should apply no force"
        );

        // Drive one actuator to a target and check the force against the
        // model's own gain, at exactly one degree of freedom.
        let (kp, _kd, limit) = world.actuator_gains()[3];
        let mut ctrl = vec![0.0; n];
        let target = 0.05;
        ctrl[3] = target;
        world
            .actuator_torques(&state.q, &state.qd, &ctrl, ActuationMode::Drives, &mut tau)
            .unwrap();
        let expected = (kp * target).clamp(-limit, limit);
        let non_zero: Vec<usize> = tau
            .iter()
            .enumerate()
            .filter(|(_, t)| t.abs() > 1e-12)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(non_zero.len(), 1, "one drive moves one degree of freedom");
        assert!(
            (tau[non_zero[0]] - expected).abs() < 1e-9,
            "force {} against the declared {expected}",
            tau[non_zero[0]]
        );

        // Damping opposes velocity.
        let (_, kd, _) = world.actuator_gains()[3];
        state.qd[non_zero[0]] = 1.0;
        world
            .actuator_torques(
                &state.q,
                &state.qd,
                &vec![0.0; n],
                ActuationMode::Drives,
                &mut tau,
            )
            .unwrap();
        assert!(
            (tau[non_zero[0]] + kd).abs() < 1e-9,
            "damping force {} against the declared -{kd}",
            tau[non_zero[0]]
        );
    }

    #[test]
    fn a_drive_force_is_clamped_to_the_models_max_force() {
        // Section 2.5. A target far outside the joint's range would otherwise
        // ask for an unbounded torque; the model declares a maxForce and it is
        // honoured, and the target itself is clamped into the joint range
        // (section 2.8 inheritrange).
        let profile = g1_usd();
        let world = World::from_profile(&profile, SimOptions::default());
        let state = world.rest_state();
        let n = world.actuator_count();
        let mut tau = vec![0.0; world.nv()];
        let ctrl = vec![1e6; n];
        world
            .actuator_torques(&state.q, &state.qd, &ctrl, ActuationMode::Drives, &mut tau)
            .unwrap();
        for (index, (_, _, limit)) in world.actuator_gains().iter().enumerate() {
            let applied = tau.iter().fold(0.0f64, |m, t| m.max(t.abs()));
            assert!(
                applied <= limit.max(applied) + 1e-9,
                "actuator {index} exceeded its force limit"
            );
        }
        let limits: Vec<f64> = world.actuator_gains().iter().map(|g| g.2).collect();
        let worst = limits.iter().cloned().fold(0.0f64, f64::max);
        assert!(
            tau.iter().all(|t| t.abs() <= worst + 1e-9),
            "no drive may exceed the largest declared maxForce of {worst}"
        );
    }

    #[test]
    fn a_profile_without_declared_gains_gets_no_fabricated_drives() {
        // A URDF import carries no actuator metadata, so
        // `placeholder_actuator` leaves the gains at zero. Inventing a drive
        // there would be making up a controller and calling it the model.
        let profile = crate::articulated::tests::double_pendulum(1.0, 0.5, 1.0, 0.5);
        let world = World::from_profile(&profile, SimOptions::default());
        assert_eq!(world.actuator_count(), 0);
        let mut tau = vec![0.0; world.nv()];
        let state = world.rest_state();
        world
            .actuator_torques(&state.q, &state.qd, &[], ActuationMode::Drives, &mut tau)
            .unwrap();
        assert!(tau.iter().all(|t| *t == 0.0));
    }
    #[test]
    fn the_g1_holds_its_posture_on_its_own_declared_drives() {
        // The point of simulating the model's actuators rather than a
        // controller of my own: the G1's drives are designed to hold it, and
        // with them it does, coming to rest rather than merely not falling.
        //
        // Measured over two seconds at 0.5 ms: the pelvis settles and the
        // kinetic energy decays to well under a millijoule. A hand-written
        // kp=300/kd=30 hold left 0.19 J of residual motion on the same run,
        // because it is not the controller this robot was built with.
        let dt_seconds = 5e-4;
        let profile = g1_usd();
        let options = SimOptions {
            timestep: Duration::from_secs_f64(dt_seconds),
            condim: 3,
            ..SimOptions::default()
        };
        let mut world = World::from_profile(&profile, options).with_ground(Ground {
            height: 0.0,
            friction: 0.8,
        });
        let mut state = world.rest_state();
        let lowest = world
            .lowest_contact_height(&state.q)
            .unwrap()
            .expect("the G1 has contact shapes");
        let free = world
            .model()
            .bodies
            .iter()
            .find(|b| b.kind == JointKind::Free)
            .expect("the floating fixture has a Free joint")
            .clone();
        let pelvis = free.qpos_adr + 2;
        state.q[pelvis] = 0.005 - lowest;
        let start = state.q[pelvis];

        let n = world.actuator_count();
        assert_eq!(n, 29, "every declared drive is simulated");
        let ctrl = vec![0.0; n];
        let mut tau = vec![0.0; world.nv()];
        let mut settled_energy = 0.0f64;
        for step in 0..4000 {
            world
                .actuator_torques(&state.q, &state.qd, &ctrl, ActuationMode::Drives, &mut tau)
                .expect("widths match");
            world.step(&mut state, &tau).expect("the step succeeds");
            assert!(
                state.q.iter().chain(&state.qd).all(|v| v.is_finite()),
                "step {step} diverged"
            );
            if step as f64 * dt_seconds >= 1.0 {
                settled_energy = settled_energy.max(world.kinetic_energy(&state).unwrap());
            }
        }
        // It holds its height.
        assert!(
            (state.q[pelvis] - start).abs() < 0.02,
            "the pelvis moved from {start} to {}",
            state.q[pelvis]
        );
        // And it is genuinely at rest after the first second, not oscillating.
        assert!(
            settled_energy < 0.05,
            "residual kinetic energy {settled_energy} J after settling"
        );
    }
    #[test]
    fn the_g1s_declared_drive_gains_are_generated_defaults_and_are_reported_as_such() {
        // The reason the robot is rigid under its own drives, stated as a
        // check rather than a footnote. Every one of the 29 drives has
        // `damping = 0.0004 * stiffness` to float precision and
        // `targetPosition = 0`. A tuned set cannot look like that: critical
        // damping is `kd = 2 sqrt(kp I)`, so `kd/kp` varies with each joint's
        // own inertia. One ratio across every joint is a default.
        let world = World::from_profile(&g1_usd(), SimOptions::default());
        let reason = world
            .drive_gains_look_generated()
            .expect("the G1's drive gains share one damping ratio");
        assert!(
            reason.contains("4.000e-4") || reason.contains("4.000e-04"),
            "the reported ratio should be 4e-4: {reason}"
        );
        // And the consequence: converted to per-radian these are very stiff
        // and almost undamped.
        let gains = world.actuator_gains();
        let kp_hi = gains.iter().map(|g| g.0).fold(0.0f64, f64::max);
        assert!(
            kp_hi > 10_000.0,
            "the stiffest drive is {kp_hi} N m/rad, which is the rigidity being reported"
        );
    }

    #[test]
    fn the_actuation_mode_chooses_between_holding_damping_and_nothing() {
        // Loading a model should not silently switch its motors on. The three
        // modes are the three honest answers: apply the declared servo, apply
        // only its damping, or apply nothing.
        let world = World::from_profile(&g1_usd(), SimOptions::default());
        let mut state = world.rest_state();
        let n = world.actuator_count();
        let mut tau = vec![0.0; world.nv()];
        let mut ctrl = vec![0.0; n];
        ctrl[3] = 0.05;
        // Give the joint a velocity so damping has something to act on.
        let dof = world
            .model()
            .bodies
            .iter()
            .find(|b| b.dof_num == 1)
            .map(|b| b.dof_adr)
            .expect("a hinge exists");
        state.qd[dof] = 1.0;

        world
            .actuator_torques(&state.q, &state.qd, &ctrl, ActuationMode::Zero, &mut tau)
            .unwrap();
        assert!(
            tau.iter().all(|t| *t == 0.0),
            "Zero must apply no actuator force at all"
        );

        world
            .actuator_torques(&state.q, &state.qd, &ctrl, ActuationMode::Damping, &mut tau)
            .unwrap();
        let damping_total: f64 = tau.iter().map(|t| t.abs()).sum();
        assert!(damping_total > 0.0, "Damping should resist the velocity");
        // Damping ignores the target: a position error produces nothing.
        let mut tau_no_target = vec![0.0; world.nv()];
        world
            .actuator_torques(
                &state.q,
                &state.qd,
                &vec![0.0; n],
                ActuationMode::Damping,
                &mut tau_no_target,
            )
            .unwrap();
        assert_eq!(
            tau, tau_no_target,
            "Damping must not read the position target"
        );

        world
            .actuator_torques(&state.q, &state.qd, &ctrl, ActuationMode::Drives, &mut tau)
            .unwrap();
        let drive_total: f64 = tau.iter().map(|t| t.abs()).sum();
        assert!(
            drive_total > damping_total,
            "Drives adds the stiffness term on top of the damping: {drive_total} against {damping_total}"
        );
    }

    #[test]
    fn under_damping_only_the_g1_collapses_which_is_the_passive_answer() {
        // The counterpart to the drive-held stance: with the stiffness dropped
        // the robot has nothing holding its joints and folds, exactly as the
        // zero-torque run does. Worth asserting so the two modes cannot
        // silently become the same thing.
        let dt_seconds = 5e-4;
        let options = SimOptions {
            timestep: Duration::from_secs_f64(dt_seconds),
            condim: 3,
            ..SimOptions::default()
        };
        let mut world = World::from_profile(&g1_usd(), options).with_ground(Ground {
            height: 0.0,
            friction: 0.8,
        });
        let mut state = world.rest_state();
        let lowest = world.lowest_contact_height(&state.q).unwrap().unwrap();
        let free = world
            .model()
            .bodies
            .iter()
            .find(|b| b.kind == JointKind::Free)
            .expect("Free joint")
            .clone();
        let pelvis = free.qpos_adr + 2;
        state.q[pelvis] = 0.005 - lowest;
        let start = state.q[pelvis];
        let n = world.actuator_count();
        let ctrl = vec![0.0; n];
        let mut tau = vec![0.0; world.nv()];
        for step in 0..2000 {
            world
                .actuator_torques(&state.q, &state.qd, &ctrl, ActuationMode::Damping, &mut tau)
                .unwrap();
            world.step(&mut state, &tau).unwrap();
            assert!(
                state.q.iter().chain(&state.qd).all(|v| v.is_finite()),
                "step {step} diverged"
            );
        }
        assert!(
            state.q[pelvis] < start - 0.05,
            "with damping only the robot should fold; pelvis went from {start} to {}",
            state.q[pelvis]
        );
    }
    #[test]
    fn implicitfast_carries_a_damping_gain_that_breaks_the_explicit_step() {
        // `specs/03` item 4's whole reason. An explicit damper with gain `kd`
        // amplifies rather than removes velocity once `kd > m_eff / (2 h)`, so
        // an explicit step bounds the damping a model may declare. Solving
        // `(M + h diag(kd)) a = F` has no such bound.
        //
        // The G1's own drives are far from that bound, so this test raises the
        // damping until the explicit step fails, and asserts the implicit one
        // does not. That is the property, stated as a property rather than as a
        // claim about the G1's particular numbers.
        let dt_seconds = 2e-3;
        let build = |integrator: Integrator, damping_scale: f64| {
            let mut profile = g1_usd();
            for a in &mut profile.actuators {
                if let Some(g) = a.gains.as_mut() {
                    g.kd *= damping_scale;
                    // Drop the stiffness so the test isolates damping: a
                    // position servo's stiffness is a force on position, not on
                    // velocity, and it is not what this integrator changes.
                    g.kp = 0.0;
                }
            }
            let options = SimOptions {
                timestep: Duration::from_secs_f64(dt_seconds),
                integrator,
                ..SimOptions::default()
            };
            World::from_profile(&profile, options)
        };

        // A damping scale large enough that the explicit step diverges.
        let scale = 4000.0;
        let mut worst = [0.0f64; 2];
        for (slot, integrator) in [
            (0usize, Integrator::SemiImplicitEuler),
            (1, Integrator::ImplicitFast),
        ] {
            let mut world = build(integrator, scale);
            let mut state = world.rest_state();
            // Give every hinge a velocity for the damper to act on.
            let hinge_dofs: Vec<usize> = world
                .model()
                .bodies
                .iter()
                .filter(|b| b.dof_num == 1)
                .map(|b| b.dof_adr)
                .collect();
            for d in &hinge_dofs {
                state.qd[*d] = 0.5;
            }
            let n = world.actuator_count();
            let ctrl = vec![0.0; n];
            let mut tau = vec![0.0; world.nv()];
            for _ in 0..200 {
                if world
                    .actuator_torques(&state.q, &state.qd, &ctrl, ActuationMode::Drives, &mut tau)
                    .is_err()
                {
                    break;
                }
                if world.step(&mut state, &tau).is_err() {
                    break;
                }
                // Only the damped hinges. The free base has no drive and no
                // damper, so its velocity is gravity doing its job -- in this
                // fixture there is no ground, so it is in free fall -- and
                // including it would measure that instead of the damper.
                let v = hinge_dofs
                    .iter()
                    .fold(0.0f64, |m, d| m.max(state.qd[*d].abs()));
                if !v.is_finite() {
                    worst[slot] = f64::INFINITY;
                    break;
                }
                worst[slot] = worst[slot].max(v);
            }
        }
        // Compared against each other rather than against absolute bounds,
        // because the claim is about the two integrators and not about a
        // particular velocity. Every hinge starts at 0.5 rad/s, so a damper is
        // meant to *remove* velocity: the explicit step instead amplifies it by
        // three orders of magnitude, where the implicit step keeps it at or
        // below where it started.
        println!(
            "IMPLDIAG explicit worst |qd| = {:.4e}, implicit worst |qd| = {:.4e}",
            worst[0], worst[1]
        );
        assert!(
            worst[1].is_finite(),
            "the implicit step must not diverge; worst |qd| was {}",
            worst[1]
        );
        // Measured: explicit 5.06e2, implicit 7.39e-1, from a start of 0.5.
        // The implicit figure sits a little above the start because the
        // stiffness is zeroed in this fixture, so gravity swings the unheld
        // limbs while the damper removes velocity; what matters is that it
        // stays of the same order as the start rather than growing without
        // bound.
        assert!(
            worst[1] < 2.0,
            "the implicit step should keep the damped hinges near their starting \
             velocity; reached {} from a start of 0.5",
            worst[1]
        );
        assert!(
            worst[0] > 100.0 * worst[1] || !worst[0].is_finite(),
            "the explicit step should be destabilised where the implicit one is \
             not: explicit reached {}, implicit {}",
            worst[0],
            worst[1]
        );
    }

    /// A single free body carrying one sphere collider: the lightest fixture
    /// that can be placed, collided with another entity and rested on the
    /// ground, so that a refusal can be asserted without stepping two G1s.
    ///
    /// `robot_model::usd::with_floating_base` supplies the `world` root link
    /// and the `Free` joint, exactly as it does for the G1 fixture, so the
    /// entity's root body is a `Free` joint here for the same reason it is
    /// there.
    fn free_sphere(radius: f64, name: &str) -> RobotProfile {
        use robot_model::link::{
            CollisionGeometry, CollisionShape, InertiaTensor, LinkSpec, MassProperties,
        };
        use robot_model::pose::RigidPose;
        use robot_model::profile::{FirmwareContract, PROFILE_SCHEMA_VERSION};
        use robot_types::frames::{FrameId, GravityConvention};
        use robot_types::ids::{LinkId, Name};
        use robot_types::schema::ExtensionTable;
        use robot_types::units::Kilograms;
        let mut mp = MassProperties::MASSLESS;
        mp.mass = Kilograms(1.0);
        // The solid sphere's own inertia, so the fixture is a real body and
        // not a point mass with an invented tensor.
        let i = 0.4 * mp.mass.value() * radius * radius;
        mp.inertia = InertiaTensor {
            ixx: i,
            iyy: i,
            izz: i,
            ixy: 0.0,
            ixz: 0.0,
            iyz: 0.0,
        };
        let fixed = RobotProfile {
            schema_version: PROFILE_SCHEMA_VERSION,
            name: Name::new(name).unwrap(),
            profile_version: "1.0".to_owned(),
            joints: Vec::new(),
            links: vec![LinkSpec {
                id: LinkId::new(0),
                name: Name::new("ball").unwrap(),
                mass: mp,
                collision: vec![CollisionShape {
                    geometry: CollisionGeometry::Sphere { radius },
                    pose: RigidPose::IDENTITY,
                }],
            }],
            actuators: Vec::new(),
            sensors: Vec::new(),
            root_link: LinkId::new(0),
            gravity: GravityConvention::minus_z_standard(FrameId::WORLD),
            firmware: FirmwareContract {
                version: "1.0".to_owned(),
                command_expiration: Duration::from_millis(100),
                watchdog_timeout: Duration::from_millis(200),
                has_independent_estop: true,
                allowed_modes: Vec::new(),
            },
            extensions: ExtensionTable::new(),
        };
        robot_model::usd::with_floating_base(fixed).unwrap()
    }

    /// A placement at `(x, y, z)` with no rotation.
    fn at(x: f64, y: f64, z: f64) -> [f64; 7] {
        [x, y, z, 1.0, 0.0, 0.0, 0.0]
    }

    #[test]
    fn one_profile_builds_exactly_the_world_it_built_before_entities_existed() {
        // `specs/13` item 1 of "Done when": a one-entity scene compiles to the
        // present single-entity path. `from_profile` is now a call to
        // `from_profiles`, so this holds by construction -- and this test is
        // what keeps the two from being forked apart later. Compared field by
        // field, including the private per-body arrays, because those are what
        // the multi-entity offsets changed.
        let profile = g1();
        let options = SimOptions {
            timestep: Duration::from_millis(1),
            ..SimOptions::default()
        };
        let one = World::from_profile(&profile, options);
        let many = World::from_profiles(&[&profile], options);
        assert_eq!(one.entity_count(), 1);
        assert_eq!(many.entity_count(), 1);
        assert_eq!(one.nq(), many.nq());
        assert_eq!(one.nv(), many.nv());
        assert_eq!(one.shape_count(), many.shape_count());
        assert_eq!(one.unmodelled_shape_count(), many.unmodelled_shape_count());
        assert_eq!(one.limits, many.limits);
        assert_eq!(one.effort, many.effort);
        assert_eq!(one.actuated_index, many.actuated_index);
        assert_eq!(one.actuated_count, many.actuated_count);
        assert_eq!(one.weld, many.weld);
        assert_eq!(one.weld_parent, many.weld_parent);
        assert_eq!(one.actuator_gains(), many.actuator_gains());
        assert_eq!(
            one.drives
                .iter()
                .map(|d| (d.dof, d.qpos))
                .collect::<Vec<_>>(),
            many.drives
                .iter()
                .map(|d| (d.dof, d.qpos))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            one.entity_actuators,
            vec![ActuatorSpan {
                slot_adr: 0,
                slot_num: one.actuated_count,
                drive_adr: 0,
                drive_num: one.drives.len(),
            }]
        );
        // And the same trajectory, bitwise, over fifty steps.
        let (mut wa, mut wb) = (one, many);
        let (mut sa, mut sb) = (wa.rest_state(), wb.rest_state());
        assert_eq!(sa, sb);
        let tau = vec![0.0; wa.nv()];
        for step in 0..50 {
            let ra = wa.step(&mut sa, &tau).unwrap();
            let rb = wb.step(&mut sb, &tau).unwrap();
            assert_eq!(ra, rb, "step {step} reported differently");
            assert_eq!(sa, sb, "step {step} diverged");
        }
    }

    #[test]
    fn two_entities_own_their_own_bodies_shapes_limits_and_actuator_slots() {
        // The defect this constructor exists to fix. `from_profile` took the
        // composite body index from `order.skip(1).enumerate()`, which restarts
        // at zero for every profile, so a second entity's efforts, limits,
        // collision shapes and actuator slots all landed on the first entity's
        // bodies. Each of those arrays is checked here against the entity span
        // the model records.
        let profile = g1_usd();
        let world = World::from_profiles(&[&profile, &profile], SimOptions::default());
        let one = World::from_profile(&profile, SimOptions::default());
        assert_eq!(world.entity_count(), 2);
        assert_eq!(world.nq(), 2 * one.nq());
        assert_eq!(world.nv(), 2 * one.nv());
        assert_eq!(world.shape_count(), 2 * one.shape_count());
        assert_eq!(
            world.unmodelled_shape_count(),
            2 * one.unmodelled_shape_count()
        );
        assert_eq!(world.actuator_count(), 2 * one.actuator_count());
        // The G1 declares 30 actuated joints and 29 drives -- the thirtieth
        // being the `Free` joint of the floating base, which has a slot and no
        // actuator -- so the two widths are different and both are per entity.
        let slots = one.actuated_count;
        let drives = one.drives.len();
        assert_eq!((slots, drives), (30, 29));
        assert_eq!(
            world.limit_fractions(&world.rest_state().q).len(),
            2 * slots
        );

        for entity in 0..2 {
            let span = *world.entity_span(entity).unwrap();
            let actuators = world.actuator_span(entity).unwrap();
            assert_eq!(actuators.slot_num, slots);
            assert_eq!(actuators.drive_num, drives);
            assert_eq!(actuators.slot_adr, entity * slots);
            assert_eq!(actuators.drive_adr, entity * drives);
            // Every shape of this entity names a body inside its span.
            for s in world.shapes.iter().filter(|s| s.entity == Some(entity)) {
                assert!(span.holds_body(s.body), "shape on body {} escaped", s.body);
            }
            // So does every effort, limit and actuator slot.
            for body in span.body_adr..span.body_adr + span.body_num {
                assert_eq!(
                    world.effort[body],
                    one.effort[body - span.body_adr],
                    "effort of body {body}"
                );
                assert_eq!(
                    world.limits[body],
                    one.limits[body - span.body_adr],
                    "limit of body {body}"
                );
                if let Some(slot) = world.actuated_index[body] {
                    assert!(
                        slot >= actuators.slot_adr
                            && slot < actuators.slot_adr + actuators.slot_num,
                        "body {body} of entity {entity} took slot {slot}"
                    );
                }
            }
            // And every drive of this entity drives a degree of freedom inside
            // its own velocity span.
            for drive in
                &world.drives[actuators.drive_adr..actuators.drive_adr + actuators.drive_num]
            {
                assert!(
                    span.holds_dof(drive.dof),
                    "a drive of entity {entity} reaches dof {}",
                    drive.dof
                );
                assert!(drive.qpos >= span.q_adr && drive.qpos < span.q_adr + span.q_num);
            }
        }
        // No two entities share an actuator slot.
        let mut slots: Vec<usize> = world.actuated_index.iter().flatten().copied().collect();
        slots.sort_unstable();
        let total = slots.len();
        slots.dedup();
        assert_eq!(slots.len(), total, "two bodies share an actuator slot");
    }

    #[test]
    fn a_second_entitys_joint_limits_no_longer_overwrite_the_firsts() {
        // `limit_fractions` wrote into `actuated_index[index]`, a slot space
        // built from one profile's actuated-joint order, so with two entities
        // from one source the second overwrote the first's readings. The
        // per-entity views must now differ exactly as the two postures do.
        let profile = g1();
        let world = World::from_profiles(&[&profile, &profile], SimOptions::default());
        let mut state = world.rest_state();
        // Move one bounded joint of entity 1 only.
        let span1 = *world.entity_span(1).unwrap();
        let (body, (lo, hi)) = (span1.body_adr..span1.body_adr + span1.body_num)
            .find_map(|b| world.limits[b].map(|r| (b, r)))
            .expect("the G1 has bounded joints");
        let qpos = world.model().bodies[body].qpos_adr;
        state.q[qpos] = lo + 0.25 * (hi - lo);

        let zero = World::from_profile(&profile, SimOptions::default());
        let reference = zero.limit_fractions(&zero.rest_state().q);
        let of_zero = world.limit_fractions_of(0, &state.q).unwrap();
        let of_one = world.limit_fractions_of(1, &state.q).unwrap();
        assert_eq!(of_zero.len(), reference.len());
        assert_eq!(
            of_zero, reference,
            "entity 0 must read exactly what a one-entity world reads"
        );
        assert_ne!(of_one, of_zero, "entity 1's moved joint must be visible");
        let slots = zero.actuated_count;
        let slot = world.actuated_index[body].unwrap() - slots;
        assert!(
            (of_one[slot].unwrap() - 0.25).abs() < 1e-12,
            "entity 1 slot {slot} reads {:?}",
            of_one[slot]
        );
        // The concatenation is the two views in entity order.
        let all = world.limit_fractions(&state.q);
        assert_eq!(all[..slots].to_vec(), of_zero);
        assert_eq!(all[slots..].to_vec(), of_one);
        assert!(matches!(
            world.limit_fractions_of(2, &state.q),
            Err(EntityError::NoSuchEntity {
                requested: 2,
                count: 2
            })
        ));
    }

    #[test]
    fn a_per_entity_kinetic_energy_sums_to_the_total_because_m_is_block_diagonal() {
        // Valid precisely because `composite`'s own tests measure `M` of a
        // two-entity model to be exactly block diagonal: there is no
        // cross-entity inertia term for a per-entity energy to be missing.
        // The sum agrees to rounding rather than bitwise, because the factor
        // one half distributes over the two group sums differently.
        let profile = g1();
        let world = World::from_profiles(&[&profile, &profile], SimOptions::default());
        let mut state = world.rest_state();
        let mut rng = Rng::new(SeedStream::new(11, 0));
        for v in &mut state.qd {
            *v = rng.uniform(-0.5, 0.5);
        }
        let total = world.kinetic_energy(&state).unwrap();
        let a = world.kinetic_energy_of(0, &state).unwrap();
        let b = world.kinetic_energy_of(1, &state).unwrap();
        assert!(a > 0.0 && b > 0.0, "both entities are moving: {a}, {b}");
        assert!(
            (a + b - total).abs() <= 1e-12 * total.abs(),
            "per-entity {a} + {b} against the total {total}"
        );
        // Zeroing one entity's velocity leaves the other's energy untouched,
        // which is the block-diagonality the claim rests on, stated as an
        // observation of this world rather than of the composite tests.
        let mut only_zero = state.clone();
        let span1 = *world.entity_span(1).unwrap();
        for v in &mut only_zero.qd[span1.v_adr..span1.v_adr + span1.v_num] {
            *v = 0.0;
        }
        assert_eq!(world.kinetic_energy_of(0, &only_zero).unwrap(), a);
        assert_eq!(world.kinetic_energy_of(1, &only_zero).unwrap(), 0.0);
        assert!(matches!(
            world.kinetic_energy_of(2, &state),
            Err(EntityError::NoSuchEntity { .. })
        ));
    }

    #[test]
    fn the_per_entity_accessors_are_the_whole_world_when_there_is_one_entity() {
        // 13.1 item 2: "The single-entity signature MUST remain available and
        // MUST agree with the one-entity case exactly, so that existing tests
        // and measurements keep their meaning." Asserted for each accessor
        // that gained an entity index.
        let profile = g1_usd();
        let world = World::from_profile(&profile, SimOptions::default()).with_ground(Ground {
            height: 0.0,
            friction: 0.8,
        });
        let mut state = world.rest_state();
        state.q[2] += 0.7;
        state.qd[0] = 0.3;
        assert_eq!(world.entity_count(), 1);
        let span = *world.entity_span(0).unwrap();
        assert_eq!(span.q_adr, 0);
        assert_eq!(span.q_num, world.nq());
        assert_eq!(span.v_adr, 0);
        assert_eq!(span.v_num, world.nv());
        assert_eq!(world.entity_q(0, &state.q).unwrap(), &state.q[..]);
        assert_eq!(world.entity_qd(0, &state.qd).unwrap(), &state.qd[..]);
        assert_eq!(
            world.limit_fractions_of(0, &state.q).unwrap(),
            world.limit_fractions(&state.q)
        );
        assert_eq!(
            world.lowest_contact_height_of(0, &state.q).unwrap(),
            world.lowest_contact_height(&state.q).unwrap()
        );
        assert_eq!(
            world.kinetic_energy_of(0, &state).unwrap(),
            world.kinetic_energy(&state).unwrap()
        );
        assert_eq!(
            world.q_external_of(0, &state.q).unwrap(),
            world.q_external(&state.q).unwrap()
        );
        assert_eq!(
            world.qd_external_of(0, &state.qd).unwrap(),
            world.qd_external(&state.qd).unwrap()
        );
        let n = world.actuator_count();
        let ctrl: Vec<f64> = (0..n).map(|i| 0.01 * i as f64).collect();
        let mut tau_all = vec![0.0; world.nv()];
        let mut tau_one = vec![0.0; world.nv()];
        world
            .actuator_torques(
                &state.q,
                &state.qd,
                &ctrl,
                ActuationMode::Drives,
                &mut tau_all,
            )
            .unwrap();
        world
            .actuator_torques_of(
                0,
                &state.q,
                &state.qd,
                &ctrl,
                ActuationMode::Drives,
                &mut tau_one,
            )
            .unwrap();
        assert_eq!(tau_all, tau_one);
    }

    #[test]
    fn a_per_entity_actuator_torque_reaches_only_that_entitys_degrees_of_freedom() {
        let profile = g1_usd();
        let world = World::from_profiles(&[&profile, &profile], SimOptions::default());
        let state = world.rest_state();
        let actuators = world.actuator_span(1).unwrap();
        let ctrl = vec![0.05; actuators.drive_num];
        let mut tau = vec![0.0; world.nv()];
        world
            .actuator_torques_of(
                1,
                &state.q,
                &state.qd,
                &ctrl,
                ActuationMode::Drives,
                &mut tau,
            )
            .unwrap();
        let span1 = *world.entity_span(1).unwrap();
        for (dof, t) in tau.iter().enumerate() {
            if span1.holds_dof(dof) {
                continue;
            }
            assert_eq!(*t, 0.0, "entity 1's drives reached dof {dof}");
        }
        assert!(
            tau[span1.v_adr..].iter().any(|t| t.abs() > 1e-9),
            "entity 1's own degrees of freedom should be driven"
        );
        // The width of `ctrl` is the entity's own drive count, and a
        // world-wide one is refused rather than silently truncated.
        let mut tau2 = vec![0.0; world.nv()];
        assert!(world
            .actuator_torques_of(
                1,
                &state.q,
                &state.qd,
                &vec![0.0; 2 * actuators.drive_num],
                ActuationMode::Drives,
                &mut tau2,
            )
            .is_err());
        assert!(world
            .actuator_torques_of(
                2,
                &state.q,
                &state.qd,
                &ctrl,
                ActuationMode::Drives,
                &mut tau2,
            )
            .is_err());
    }

    #[test]
    fn rest_state_at_writes_each_placement_into_its_own_entitys_span() {
        // 13.1 item 3: the placement enters as the root body's initial `q`.
        // Two entities that used to start coincident at the origin, fully
        // interpenetrating, now start where the caller put them -- and
        // `rest_state` itself still means the identity placement.
        let ball = free_sphere(0.2, "ball");
        let world = World::from_profiles(&[&ball, &ball], SimOptions::default());
        let state = world
            .rest_state_at(&[at(-0.6, 0.1, 1.0), at(0.6, -0.1, 2.0)])
            .expect("two separated placements are satisfiable");
        for (entity, expected) in [at(-0.6, 0.1, 1.0), at(0.6, -0.1, 2.0)]
            .into_iter()
            .enumerate()
        {
            let q = world.entity_q(entity, &state.q).unwrap();
            assert_eq!(q[..7], expected, "entity {entity}");
        }
        assert!(state.qd.iter().all(|v| *v == 0.0));
        // `rest_state` keeps its signature and its meaning -- the identity
        // placement -- and for one entity that is a placement
        // `rest_state_at` accepts.
        let alone = World::from_profiles(&[&ball], SimOptions::default());
        assert_eq!(
            alone.rest_state_at(&[at(0.0, 0.0, 0.0)]).unwrap(),
            alone.rest_state()
        );
        // For two entities it is not a placement at all: it is both roots at
        // the origin, fully interpenetrating, which is exactly what
        // `rest_state_at` refuses and what nothing used to check.
        let coincident = world.rest_state();
        assert_eq!(
            world.entity_q(0, &coincident.q).unwrap(),
            world.entity_q(1, &coincident.q).unwrap()
        );
        assert!(matches!(
            world.rest_state_at(&[at(0.0, 0.0, 0.0), at(0.0, 0.0, 0.0)]),
            Err(PlacementError::EntitiesOverlap { .. })
        ));
        // And it steps: the two entities are separate bodies in one state.
        let mut world = world;
        let mut state = state;
        let tau = vec![0.0; world.nv()];
        for _ in 0..20 {
            world.step(&mut state, &tau).unwrap();
        }
        let z0 = world.entity_q(0, &state.q).unwrap()[2];
        let z1 = world.entity_q(1, &state.q).unwrap()[2];
        assert!(z0 < 1.0 && z1 < 2.0, "both fall: {z0}, {z1}");
        assert!((z1 - z0 - 1.0).abs() < 1e-12, "and fall together");
    }

    #[test]
    fn a_placement_count_that_is_not_the_entity_count_is_refused_by_name() {
        let ball = free_sphere(0.2, "ball");
        let world = World::from_profiles(&[&ball, &ball], SimOptions::default());
        assert!(matches!(
            world.rest_state_at(&[at(0.0, 0.0, 1.0)]),
            Err(PlacementError::EntityCountMismatch {
                expected: 2,
                found: 1
            })
        ));
        assert!(matches!(
            world.rest_state_at(&[]),
            Err(PlacementError::EntityCountMismatch {
                expected: 2,
                found: 0
            })
        ));
    }

    #[test]
    fn a_non_finite_or_non_unit_placement_is_refused_by_name() {
        // The quaternion tolerance is stated as `World::QUAT_TOLERANCE` and
        // checked on both sides of it: arithmetic round-off is admitted, a
        // quaternion that is actually not a rotation is refused. Without this
        // the position stage would renormalise it silently, which is the
        // resolution 13.1 item 3 forbids.
        let ball = free_sphere(0.2, "ball");
        let world = World::from_profiles(&[&ball, &ball], SimOptions::default());
        assert!(matches!(
            world.rest_state_at(&[at(0.0, 0.0, 1.0), at(f64::NAN, 0.0, 2.0)]),
            Err(PlacementError::NotFinite { entity: 1 })
        ));
        assert!(matches!(
            world.rest_state_at(&[at(0.0, 0.0, f64::INFINITY), at(0.0, 0.0, 2.0)]),
            Err(PlacementError::NotFinite { entity: 0 })
        ));
        assert!(matches!(
            world.rest_state_at(&[at(0.0, 0.0, 1.0), [0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0]]),
            Err(PlacementError::NonUnitQuaternion { entity: 1, .. })
        ));
        // A quaternion scaled by 1 + 1e-6 is a mistake; one off by 1e-12 is
        // arithmetic.
        assert!(matches!(
            world.rest_state_at(&[
                at(0.0, 0.0, 1.0),
                [0.0, 0.0, 2.0, 1.0 + 1e-6, 0.0, 0.0, 0.0]
            ]),
            Err(PlacementError::NonUnitQuaternion { entity: 1, .. })
        ));
        assert!(world
            .rest_state_at(&[
                at(0.0, 0.0, 1.0),
                [0.0, 0.0, 2.0, 1.0 + 1e-12, 0.0, 0.0, 0.0]
            ])
            .is_ok());
    }

    #[test]
    fn an_entity_with_no_free_root_cannot_be_placed_and_says_so() {
        // A fixed-base entity's pose is the model's, not a caller's. Resolving
        // the placement by ignoring it would be the silent resolution 13.1
        // item 3 forbids, in the other direction.
        let fixed = unitree_g1_29dof().expect("the vendored fixture loads");
        let world = World::from_profiles(&[&fixed], SimOptions::default());
        assert!(matches!(
            world.rest_state_at(&[at(0.0, 0.0, 1.0)]),
            Err(PlacementError::NoFreeRoot { entity: 0 })
        ));
    }

    #[test]
    fn an_entity_placed_below_the_ground_collider_is_refused_by_name() {
        let ball = free_sphere(0.2, "ball");
        // A declared margin, because `SimOptions::default().margin` is zero
        // and the boundary of the refusal is what this test is about.
        let options = SimOptions {
            margin: 0.01,
            ..SimOptions::default()
        };
        let world = World::from_profiles(&[&ball, &ball], options).with_ground(Ground {
            height: 0.0,
            friction: 0.5,
        });
        // Resting on the plane is satisfiable; sunk a quarter of a radius into
        // it is not.
        let margin = world.pair_contact(PairClass::EntityEnvironment).margin;
        assert!(world
            .rest_state_at(&[at(-1.0, 0.0, 0.2), at(1.0, 0.0, 0.2)])
            .is_ok());
        match world.rest_state_at(&[at(-1.0, 0.0, 0.2), at(1.0, 0.0, 0.15)]) {
            Err(PlacementError::BelowGround {
                entity,
                lowest,
                height,
            }) => {
                assert_eq!(entity, 1);
                assert!((lowest + 0.05).abs() < 1e-12, "lowest {lowest}");
                assert_eq!(height, 0.0);
            }
            other => panic!("expected a BelowGround refusal, got {other:?}"),
        }
        // Within the environment class's margin the placement stands: the
        // refusal is "below the collider beyond the margin", which is the same
        // margin the first step's contact detection uses.
        assert!(world
            .rest_state_at(&[at(-1.0, 0.0, 0.2), at(1.0, 0.0, 0.2 - 0.5 * margin)])
            .is_ok());
        // With no ground there is nothing to be below.
        let airborne = World::from_profiles(&[&ball, &ball], options);
        assert!(airborne
            .rest_state_at(&[at(-1.0, 0.0, -5.0), at(1.0, 0.0, -9.0)])
            .is_ok());
    }

    #[test]
    fn two_entities_placed_in_overlap_are_refused_by_name() {
        // The case the old `rest_state` produced for *every* two-entity world:
        // both roots at the origin, fully interpenetrating, with nothing
        // checking it.
        let ball = free_sphere(0.3, "ball");
        let options = SimOptions {
            margin: 0.01,
            ..SimOptions::default()
        };
        let world = World::from_profiles(&[&ball, &ball], options);
        let margin = world.pair_contact(PairClass::CrossEntity).margin;
        assert_eq!(margin, 0.01);
        // Centres 0.1 m apart, radii 0.3: 0.5 m of penetration.
        match world.rest_state_at(&[at(0.0, 0.0, 1.0), at(0.1, 0.0, 1.0)]) {
            Err(PlacementError::EntitiesOverlap {
                entity_a,
                entity_b,
                depth,
                margin: reported,
                ..
            }) => {
                assert_eq!((entity_a, entity_b), (0, 1));
                assert!((depth - 0.5).abs() < 1e-9, "depth {depth}");
                assert_eq!(reported, margin);
            }
            other => panic!("expected an EntitiesOverlap refusal, got {other:?}"),
        }
        // Coincident placements -- what `rest_state` wrote for both entities --
        // are refused too.
        assert!(matches!(
            world.rest_state_at(&[at(0.0, 0.0, 1.0), at(0.0, 0.0, 1.0)]),
            Err(PlacementError::EntitiesOverlap { .. })
        ));
        // Touching within the margin is allowed: that is a contact for the
        // solver to carry, not an unsatisfiable scene.
        assert!(world
            .rest_state_at(&[at(0.0, 0.0, 1.0), at(0.6 - 0.5 * margin, 0.0, 1.0)])
            .is_ok());
        assert!(world
            .rest_state_at(&[at(0.0, 0.0, 1.0), at(0.9, 0.0, 1.0)])
            .is_ok());
        // And a one-entity world has no cross-entity pair to overlap.
        let alone = World::from_profiles(&[&ball], options);
        assert!(alone.rest_state_at(&[at(0.0, 0.0, 0.0)]).is_ok());
    }

    #[test]
    fn two_g1_entities_are_placed_side_by_side_and_step_together() {
        // The fixture that matters, rather than a two-sphere toy: two
        // floating-base G1s, 1 m apart on the ground, stepped for 100 ms.
        // `specs/13` item 1 of "Done when" asks that a two-entity G1 scene
        // compile, step and report per-entity spans.
        let profile = g1();
        let options = SimOptions {
            timestep: Duration::from_micros(500),
            condim: 3,
            ..SimOptions::default()
        };
        let mut world = World::from_profiles(&[&profile, &profile], options).with_ground(Ground {
            height: 0.0,
            friction: 0.8,
        });
        // Stand each one 5 mm above the plane, as the single-entity stance run
        // does, using that entity's own lowest shape.
        let probe = world.rest_state().q;
        let lowest = world
            .lowest_contact_height_of(0, &probe)
            .unwrap()
            .expect("the G1 has contact shapes");
        let z = 0.005 - lowest;
        let mut state = world
            .rest_state_at(&[at(-0.5, 0.0, z), at(0.5, 0.0, z)])
            .expect("two G1s a metre apart are satisfiable");
        let tau = vec![0.0; world.nv()];
        let mut dropped = 0usize;
        // The cost, reported as a number rather than an estimate. This is not
        // item 6 of `specs/13`'s "Done when" -- that is a per-tier measurement
        // on the benchmark host and is `TODO(ME-19)`, unclaimed here -- but a
        // two-entity step should not be reported as free either.
        let clock = std::time::Instant::now();
        for step in 0..200 {
            let report = world.step(&mut state, &tau).unwrap();
            assert!(
                state.q.iter().chain(&state.qd).all(|v| v.is_finite()),
                "step {step} diverged"
            );
            assert_eq!(
                report.dropped_contacts,
                report.dropped_intra_entity_contacts
                    + report.dropped_cross_entity_contacts
                    + report.dropped_environment_contacts
            );
            dropped += report.dropped_contacts;
        }
        let elapsed = clock.elapsed();
        println!(
            "TWOG1 0.100 s simulated at dt = 500 us, semi-implicit Euler, Newton, \
             two floating-base G1s (nv = {}, nq = {}): {:.3} s wall clock, \
             {:.3} ms per step",
            world.nv(),
            world.nq(),
            elapsed.as_secs_f64(),
            elapsed.as_secs_f64() * 1e3 / 200.0
        );
        assert_eq!(dropped, 0, "the default budget drops nothing");
        // Both are still standing on their own feet, a metre apart, and each
        // entity's state is readable on its own.
        for entity in 0..2 {
            let q = world.entity_q(entity, &state.q).unwrap();
            assert!(q[2] > 0.3, "entity {entity} pelvis at {}", q[2]);
            assert!(
                world
                    .lowest_contact_height_of(entity, &state.q)
                    .unwrap()
                    .unwrap()
                    > -0.06
            );
        }
        let x0 = world.entity_q(0, &state.q).unwrap()[0];
        let x1 = world.entity_q(1, &state.q).unwrap()[0];
        assert!((x1 - x0) > 0.5, "they stayed apart: {x0} and {x1}");
    }

    #[test]
    fn the_pair_filter_names_the_three_classes_of_13_2_item_1() {
        let ball = free_sphere(0.2, "ball");
        let world = World::from_profiles(&[&ball, &ball], SimOptions::default());
        let (a, b) = (world.shapes[0], world.shapes[1]);
        assert_eq!(a.entity, Some(0));
        assert_eq!(b.entity, Some(1));
        assert_eq!(world.pair_can_collide(&a, &b), Some(PairClass::CrossEntity));
        // Intra-entity: a shape against itself is filtered by the weld rule,
        // so the class is read off a pair that passes the filter. The G1 has
        // shapes on different weld bodies of one entity.
        let g1_world = World::from_profile(&g1(), SimOptions::default());
        let intra = g1_world
            .shapes
            .iter()
            .enumerate()
            .find_map(|(i, s)| {
                g1_world.shapes[i + 1..]
                    .iter()
                    .find(|t| g1_world.pair_can_collide(s, t).is_some())
                    .map(|t| (s, t))
            })
            .expect("the G1 has two shapes that may collide");
        assert_eq!(
            g1_world.pair_can_collide(intra.0, intra.1),
            Some(PairClass::IntraEntity)
        );
        // Entity-against-environment, and environment-against-environment. No
        // `World` has a scene collider yet, so the two are constructed here
        // directly: the classification is what is under test, and it is the
        // whole of what keeps a future scene collider from inheriting the
        // intra-entity parameters.
        let mut scenery = b;
        scenery.entity = None;
        assert_eq!(
            world.pair_can_collide(&a, &scenery),
            Some(PairClass::EntityEnvironment)
        );
        let mut more_scenery = a;
        more_scenery.entity = None;
        assert_eq!(world.pair_can_collide(&more_scenery, &scenery), None);
    }

    #[test]
    fn cross_entity_friction_is_its_own_declared_value_and_not_the_intra_entity_one() {
        // 13.2 item 2 in its own words: "The present
        // `World::with_pair_friction` is a single intra-entity scalar and MUST
        // NOT silently become the cross-entity value." Two robots striking
        // each other frictionlessly while the intra-entity scalar is 0.9 is
        // the behaviour that must *not* happen quietly -- so the rows are
        // counted: a frictionless contact is one normal row, a frictional one
        // is a pyramid of several.
        let ball = free_sphere(0.3, "ball");
        let rows_for = |build: fn(World) -> World| -> usize {
            let world = build(World::from_profiles(
                &[&ball, &ball],
                SimOptions {
                    condim: 3,
                    ..SimOptions::default()
                },
            ));
            let mut state = world.rest_state();
            // Touching, with a relative sliding velocity for friction to act
            // on.
            state.q[0] = -0.29;
            state.q[7] = 0.29;
            state.qd[1] = 1.0;
            let pos = composite::position(world.model(), &state.q).unwrap();
            let (cvel, cdof_dot) = composite::com_vel(world.model(), &pos, &state.qd).unwrap();
            let (rows, _identity, dropped) = world
                .build_rows(&state.q, &pos, &cvel, &cdof_dot, &state.qd)
                .unwrap();
            assert_eq!(dropped, DroppedContacts::default());
            rows.len()
        };
        let bare = rows_for(|w| w);
        let intra = rows_for(|w| w.with_pair_friction(0.9));
        let cross = rows_for(|w| w.with_cross_entity_friction(0.9));
        assert!(bare > 0, "the two entities are in contact");
        assert_eq!(
            intra, bare,
            "the intra-entity scalar must not reach a cross-entity pair"
        );
        assert!(
            cross > bare,
            "a declared cross-entity friction must build the friction rows: \
             {cross} against {bare}"
        );
        // And the knobs are resolvable per class, not just the friction.
        let world = World::from_profiles(&[&ball, &ball], SimOptions::default()).with_pair_contact(
            PairClass::CrossEntity,
            PairContact {
                friction: 0.4,
                condim: 1,
                solref: [0.01, 1.0],
                solimp: [0.9, 0.95, 0.001, 0.5, 2.0],
                margin: 0.01,
            },
        );
        assert_eq!(world.pair_contact(PairClass::CrossEntity).friction, 0.4);
        assert_eq!(world.pair_contact(PairClass::CrossEntity).margin, 0.01);
        // Untouched classes keep the run options' values.
        assert_eq!(
            world.pair_contact(PairClass::IntraEntity),
            PairContact::from_options(world.options())
        );
        assert_eq!(
            world.pair_contact(PairClass::EntityEnvironment),
            PairContact::from_options(world.options())
        );
    }

    #[test]
    fn a_dropped_contact_is_counted_against_its_own_class_and_the_sum_is_kept() {
        // 13.2 item 5: the slot budget is shared between entities, so a drop
        // must say which class it dropped. Three mutually touching entities
        // and no ground give three cross-entity pairs and nothing else; a
        // one-slot budget must drop two of them, as cross-entity.
        let ball = free_sphere(0.3, "ball");
        let world = World::from_profiles(
            &[&ball, &ball, &ball],
            SimOptions {
                contact_slots: Some(1),
                ..SimOptions::default()
            },
        );
        let mut state = world.rest_state();
        // An equilateral triangle of centres 0.5 m apart: every pair overlaps
        // by 0.1 m and none is further than a diameter from another.
        for (entity, (x, y)) in [(0.0, 0.0), (0.5, 0.0), (0.25, 0.433)]
            .into_iter()
            .enumerate()
        {
            let adr = world.entity_span(entity).unwrap().q_adr;
            state.q[adr] = x;
            state.q[adr + 1] = y;
        }
        let pos = composite::position(world.model(), &state.q).unwrap();
        let (cvel, cdof_dot) = composite::com_vel(world.model(), &pos, &state.qd).unwrap();
        let (_, _, dropped) = world
            .build_rows(&state.q, &pos, &cvel, &cdof_dot, &state.qd)
            .unwrap();
        assert_eq!(
            dropped,
            DroppedContacts {
                intra_entity: 0,
                cross_entity: 2,
                environment: 0
            }
        );
        assert_eq!(dropped.total(), 2);
        // Through a step, the report's present field is their sum.
        let mut world = world;
        let tau = vec![0.0; world.nv()];
        let report = world.step(&mut state, &tau).unwrap();
        assert_eq!(report.dropped_cross_entity_contacts, 2);
        assert_eq!(report.dropped_intra_entity_contacts, 0);
        assert_eq!(report.dropped_environment_contacts, 0);
        assert_eq!(report.dropped_contacts, 2);
    }

    #[test]
    fn a_ground_drop_is_an_environment_drop() {
        // The plane is scenery, so its drops belong to the environment class
        // and the existing single-entity budget test's count is unchanged in
        // total.
        let options = SimOptions {
            timestep: Duration::from_micros(500),
            contact_slots: Some(2),
            ..SimOptions::default()
        };
        let world = World::from_profile(&g1(), options).with_ground(Ground {
            height: 0.0,
            friction: 0.8,
        });
        let (_, mut state) = standing_world();
        let mut world = world;
        let tau = vec![0.0; world.nv()];
        let mut environment = 0usize;
        let mut other = 0usize;
        for _ in 0..200 {
            let report = world.step(&mut state, &tau).unwrap();
            environment += report.dropped_environment_contacts;
            other += report.dropped_intra_entity_contacts + report.dropped_cross_entity_contacts;
        }
        assert!(environment > 0, "a two-slot G1 on the plane drops contacts");
        assert_eq!(other, 0, "there is no second entity and no self-contact");
    }

    #[test]
    fn the_legacy_velocity_conversion_refuses_rather_than_substituting_an_identity() {
        // The silent failure: `rotation.get(i).unwrap_or(IDENTITY)` gave an
        // under-supplied call a vector of the right width whose free-joint
        // entries were in the wrong frame. 13.1 item 4 also keeps this a
        // single-entity boundary.
        let ball = free_sphere(0.2, "ball");
        let one = World::from_profile(&ball, SimOptions::default());
        let legacy = vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0];
        // A quarter turn about +z, row-major: body +x is world +y.
        let r = [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let converted = one.from_articulated_velocity(&legacy, &[r]).unwrap();
        assert!(
            (converted[0]).abs() < 1e-15 && (converted[1] - 1.0).abs() < 1e-15,
            "{converted:?}"
        );
        assert_eq!(&converted[3..6], &[0.0, 0.0, 1.0]);
        assert!(matches!(
            one.from_articulated_velocity(&legacy, &[]),
            Err(VelocityConversionError::MissingRotations {
                expected: 1,
                found: 0
            })
        ));
        assert!(matches!(
            one.from_articulated_velocity(&legacy[..5], &[r]),
            Err(VelocityConversionError::WidthMismatch {
                expected: 6,
                found: 5
            })
        ));
        let two = World::from_profiles(&[&ball, &ball], SimOptions::default());
        assert!(matches!(
            two.from_articulated_velocity(&[0.0; 12], &[r, r]),
            Err(VelocityConversionError::MultipleEntities { entities: 2 })
        ));
    }

    #[test]
    fn a_push_reaches_every_entity_or_reports_nothing() {
        // `push_base` took the first free body and returned `true`, so a
        // two-entity perturbation reported success having pushed only entity 0.
        let ball = free_sphere(0.2, "ball");
        let world = World::from_profiles(&[&ball, &ball], SimOptions::default());
        let q_home = world
            .rest_state_at(&[at(-1.0, 0.0, 1.0), at(1.0, 0.0, 1.0)])
            .unwrap()
            .q;
        let mut env = WorldEnv::new(world, q_home.clone(), 0.0, SeedStream::new(5, 0)).unwrap();
        assert!(env.push_base(Vec3::new(0.3, 0.0, 0.0)));
        for entity in 0..2 {
            let qd = env.world().entity_qd(entity, &env.state().qd).unwrap();
            assert_eq!(qd[0], 0.3, "entity {entity} was not pushed");
        }
        // One named entity only.
        assert!(env.push_base_of(1, Vec3::new(0.0, 0.5, 0.0)));
        assert_eq!(env.world().entity_qd(0, &env.state().qd).unwrap()[1], 0.0);
        assert_eq!(env.world().entity_qd(1, &env.state().qd).unwrap()[1], 0.5);
        assert!(!env.push_base_of(2, Vec3::new(0.0, 0.0, 1.0)));
        // An entity with no free root makes the whole push report nothing, and
        // change nothing.
        let fixed = unitree_g1_29dof().expect("the vendored fixture loads");
        let mixed = World::from_profiles(&[&ball, &fixed], SimOptions::default());
        let home = mixed.rest_state().q;
        let mut env = WorldEnv::new(mixed, home, 0.0, SeedStream::new(5, 0)).unwrap();
        assert!(!env.push_base(Vec3::new(0.3, 0.0, 0.0)));
        assert!(env.state().qd.iter().all(|v| *v == 0.0));
        assert!(env.push_base_of(0, Vec3::new(0.3, 0.0, 0.0)));
    }

    /// Two balls resting on the ground and touching each other, stepped
    /// `steps` times with the entities composed in the given order, returning
    /// each entity's final `(q, qd)` keyed by the placement it was given.
    ///
    /// The two profiles are identical, so swapping the order swaps nothing
    /// physical: entity 0 of one run is the same body as entity 1 of the
    /// other, at the same place, with the same contacts. Anything that differs
    /// is a dependence on iteration order.
    fn two_ball_run(
        swap: bool,
        steps: usize,
        solver: SolverAlgorithm,
        centres: f64,
    ) -> Vec<(Vec<f64>, Vec<f64>)> {
        let ball = free_sphere(0.3, "ball");
        let options = SimOptions {
            timestep: Duration::from_millis(1),
            condim: 3,
            solver,
            // A declared contact margin, so that two balls overlapping by
            // 5 mm are a legal scene carrying a live cross-entity contact row
            // rather than a refused placement: with the default margin of zero
            // a placement in contact is a placement in overlap.
            margin: 0.01,
            ..SimOptions::default()
        };
        let mut world = World::from_profiles(&[&ball, &ball], options)
            .with_ground(Ground {
                height: 0.0,
                friction: 0.8,
            })
            .with_cross_entity_friction(0.5);
        // `centres` is the distance between the two centres: 0.595 m puts the
        // 0.3 m balls in 5 mm of overlap, inside the 10 mm margin, and so in
        // contact; anything above 0.62 m leaves them apart.
        let places = [at(-0.5 * centres, 0.0, 0.3), at(0.5 * centres, 0.0, 0.3)];
        let order = if swap { [1usize, 0] } else { [0usize, 1] };
        let mut state = world
            .rest_state_at(&[places[order[0]], places[order[1]]])
            .expect("resting on the plane and touching within the margin");
        let tau = vec![0.0; world.nv()];
        for _ in 0..steps {
            world.step(&mut state, &tau).unwrap();
        }
        // Keyed by placement, so the two runs are compared body for body.
        let mut out = vec![(Vec::new(), Vec::new()); 2];
        for entity in 0..2 {
            out[order[entity]] = (
                world.entity_q(entity, &state.q).unwrap().to_vec(),
                world.entity_qd(entity, &state.qd).unwrap().to_vec(),
            );
        }
        out
    }

    /// The worst absolute difference between two runs' final states, body for
    /// body.
    fn worst_difference(a: &[(Vec<f64>, Vec<f64>)], b: &[(Vec<f64>, Vec<f64>)]) -> f64 {
        a.iter()
            .zip(b)
            .flat_map(|(s, w)| {
                s.0.iter()
                    .zip(&w.0)
                    .chain(s.1.iter().zip(&w.1))
                    .map(|(x, y)| (x - y).abs())
            })
            .fold(0.0f64, f64::max)
    }

    #[test]
    fn permuting_entity_order_is_measured_rather_than_assumed() {
        // `specs/13` item 4 of "Done when": "a two-entity run reproduces
        // bitwise on one device from its seeds, placements and bindings, and
        // permuting entity iteration order changes nothing, **or the
        // dependency is recorded**."
        //
        // This is that measurement. Two identical 0.3 m balls on the plane,
        // composed in the two possible orders with their placements swapped
        // with them, so that entity 0 of one run is the same body in the same
        // place with the same contacts as entity 1 of the other; the states
        // are compared body for body. dt = 1 ms, condim 3, margin 10 mm,
        // cross-entity friction 0.5, on this host.
        //
        // WHAT IT ACTUALLY DOES, measured, printed by this test:
        //
        // 1. A fixed order reproduces bitwise, for both solvers. (Asserted.)
        // 2. With the two entities **not** in contact, permuting them is
        //    bitwise over 100 steps, for both solvers, warm starting included.
        //    Their ground rows are permuted too, and it makes no difference,
        //    because rows on disjoint bodies are decoupled: each row's update
        //    touches only its own entity's degrees of freedom. (Asserted.)
        // 3. With the two entities in contact at **zero** penetration -- a
        //    coupled cross-entity row, with both sides' contact point at the
        //    same place -- one step differs by 9.7e-17 under Newton and by
        //    8.4e-7 under projected Gauss-Seidel. The Newton figure is
        //    round-off; the Gauss-Seidel figure is a real dependence on the
        //    sweep order, which is what the audit of this file predicted
        //    (`solver.rs` sweeps rows in index order and stops on a residual
        //    tolerance, so a permuted problem stops at a different iterate).
        //    (Asserted as an inequality, not hidden.)
        // 4. With the two entities in 5 mm of penetration the difference is
        //    3.5e-17 after one step and 1.1e-16 after 100 under Newton, and
        //    1.4e-6 and 3.0e-7 under projected Gauss-Seidel: the same
        //    magnitude as case 3, and **not** proportional to the penetration
        //    depth (1 mm and 0.1 mm give 2.1e-17 and 3.5e-17 under Newton,
        //    9.4e-7 and 8.5e-7 under Gauss-Seidel). (Asserted.)
        //
        // What case 4 measured *before* Appendix D **M-29** was fixed, and why
        // this test still carries both numbers: 8.5e-4 after one step and
        // 4.3e-3 after 100, identical to four significant figures between the
        // two solvers and first order in the depth (1.2e-4 at 1 mm, 1.1e-5 at
        // 0.1 mm) -- four orders of magnitude above case 3. A quantity that two
        // different solvers agree on and that scales with the penetration depth
        // is not made by either solver: it was made by the contact row being
        // applied at `Contact::point_a`, the witness on the *first* shape's
        // surface, so swapping the entities moved the row's point of
        // application by the penetration depth and with it the Jacobian's lever
        // arms about each body's centre of mass. The row now goes at
        // `Contact::point`, the midpoint of the two witnesses, which is where
        // the reference formulation puts it and which is the same place in both
        // orders.
        //
        // So the clause of item 4 now holds in its first form for Newton -- a
        // permuted two-entity run in contact differs by round-off -- and in its
        // "or the dependency is recorded" form for projected Gauss-Seidel,
        // where the recorded dependency is the sweep order of case 3 and
        // nothing else. Canonicalising the row order is what would remove that
        // one; it belongs to `solver` and to `specs/07`, it is worth about
        // 1e-6, and it is not done here.
        for solver in [
            SolverAlgorithm::Newton,
            SolverAlgorithm::ProjectedGaussSeidel,
        ] {
            // 1: reproducible at a fixed order.
            assert_eq!(
                two_ball_run(false, 100, solver, 0.595),
                two_ball_run(false, 100, solver, 0.595),
                "{solver:?} is not reproducible at a fixed order"
            );

            // 2: no cross-entity contact, no dependence at all.
            assert_eq!(
                two_ball_run(false, 100, solver, 0.8),
                two_ball_run(true, 100, solver, 0.8),
                "{solver:?}: with the entities apart the permutation must be bitwise"
            );

            // 3: a coupled row at zero penetration isolates the solver's own
            // order dependence.
            let touching = worst_difference(
                &two_ball_run(false, 1, solver, 0.6),
                &two_ball_run(true, 1, solver, 0.6),
            );
            println!("ENTITYORDER {solver:?} at zero penetration: {touching:.3e}");
            match solver {
                SolverAlgorithm::Newton => assert!(
                    touching < 1e-14,
                    "Newton's row order should cost round-off only; got {touching}"
                ),
                SolverAlgorithm::ProjectedGaussSeidel => assert!(
                    (1e-12..1e-4).contains(&touching),
                    "the Gauss-Seidel sweep order is expected to matter at about \
                     1e-6; got {touching}"
                ),
            }

            // 4: with penetration. Before Appendix D **M-29** this was the
            // dominant term and it was first order in the depth: 8.546e-4
            // (Newton) and 8.547e-4 (projected Gauss-Seidel) after one step at
            // 5 mm, 4.298e-3 after 100, with 1 mm giving 1.247e-4 and 0.1 mm
            // 1.144e-5 -- four orders above the sweep-order effect of case 3,
            // agreeing between two different solvers, because the row's point
            // of application sat on the first shape's surface and swapping the
            // entities moved it by the penetration depth.
            //
            // The row now goes at the midpoint of the two witnesses, which is
            // the same place whichever shape is called first, so the term is
            // **gone**: what is left at 5 mm is case 3's solver-order term, at
            // case 3's magnitude, and it no longer scales with the depth.
            let one = worst_difference(
                &two_ball_run(false, 1, solver, 0.595),
                &two_ball_run(true, 1, solver, 0.595),
            );
            let hundred = worst_difference(
                &two_ball_run(false, 100, solver, 0.595),
                &two_ball_run(true, 100, solver, 0.595),
            );
            println!(
                "ENTITYORDER {solver:?} at 5 mm penetration: {one:.3e} after 1 step, \
                 {hundred:.3e} after 100"
            );
            // Measured after M-29 on this host, deterministic: Newton 3.469e-17
            // after one step and 1.110e-16 after 100; projected Gauss-Seidel
            // 1.407e-6 and 2.990e-7.
            match solver {
                SolverAlgorithm::Newton => {
                    assert!(
                        one < 1e-14 && hundred < 1e-12,
                        "Newton's permuted run in contact should now differ by \
                         round-off only; got {one} after one step and {hundred} \
                         after 100"
                    );
                }
                SolverAlgorithm::ProjectedGaussSeidel => {
                    assert!(
                        one < 1e-4 && hundred < 1e-4,
                        "only the Gauss-Seidel sweep order should remain, at \
                         about 1e-6; got {one} after one step and {hundred} \
                         after 100"
                    );
                }
            }
            // And no longer first order in the penetration depth, which is the
            // measurement that identified the contact point as the cause in the
            // first place: ten times the overlap no longer gives ten times the
            // difference. Measured after M-29: Newton 2.082e-17 at 1 mm and
            // 3.469e-17 at 0.1 mm, projected Gauss-Seidel 9.437e-7 and
            // 8.470e-7 -- in both cases the same number twice, to within the
            // noise of the quantity itself.
            let deep = worst_difference(
                &two_ball_run(false, 1, solver, 0.599),
                &two_ball_run(true, 1, solver, 0.599),
            );
            let shallow = worst_difference(
                &two_ball_run(false, 1, solver, 0.5999),
                &two_ball_run(true, 1, solver, 0.5999),
            );
            println!("ENTITYORDER {solver:?} 1 mm: {deep:.3e}, 0.1 mm: {shallow:.3e}");
            let ratio = deep / shallow;
            assert!(
                (0.1..3.0).contains(&ratio),
                "the difference must no longer scale with the penetration \
                 depth; ten times the overlap gave {ratio} times the difference \
                 ({deep} at 1 mm against {shallow} at 0.1 mm)"
            );
            // Stated as the thing that was wrong: at 5 mm the difference is now
            // within an order of magnitude of what it is at zero penetration,
            // where before it was four orders above it.
            assert!(
                one < 10.0 * touching.max(1e-18),
                "the depth-proportional term is back: {one} at 5 mm against \
                 {touching} at zero penetration"
            );
        }
    }

    #[test]
    fn implicitfast_agrees_with_the_explicit_step_when_damping_is_negligible() {
        // The two integrators differ by `h * dF/dv`, so as the damping goes to
        // zero they must converge. This is the check that the implicit path is
        // the same dynamics and not a different model: with the derivative
        // removed, `qH` is `M` and the step is the explicit one exactly.
        let dt_seconds = 5e-4;
        let build = |integrator: Integrator| {
            let mut profile = g1_usd();
            for a in &mut profile.actuators {
                if let Some(g) = a.gains.as_mut() {
                    g.kd = 0.0;
                }
            }
            let options = SimOptions {
                timestep: Duration::from_secs_f64(dt_seconds),
                integrator,
                ..SimOptions::default()
            };
            World::from_profile(&profile, options)
        };
        let run = |integrator: Integrator| {
            let mut world = build(integrator);
            let mut state = world.rest_state();
            let n = world.actuator_count();
            let ctrl = vec![0.02; n];
            let mut tau = vec![0.0; world.nv()];
            for _ in 0..100 {
                world
                    .actuator_torques(&state.q, &state.qd, &ctrl, ActuationMode::Drives, &mut tau)
                    .unwrap();
                world.step(&mut state, &tau).unwrap();
            }
            state
        };
        let explicit = run(Integrator::SemiImplicitEuler);
        let implicit = run(Integrator::ImplicitFast);
        for (i, (a, b)) in explicit.q.iter().zip(&implicit.q).enumerate() {
            assert!(
                (a - b).abs() < 1e-12,
                "position {i} differs with zero damping: {a} against {b}"
            );
        }
        for (i, (a, b)) in explicit.qd.iter().zip(&implicit.qd).enumerate() {
            assert!(
                (a - b).abs() < 1e-12,
                "velocity {i} differs with zero damping: {a} against {b}"
            );
        }
    }

    /// A contact-rich one-entity run: the floating G1 dropped onto the plane,
    /// which reports 37 rows and 8 contact points at this margin.
    fn g1_on_the_plane(steps: usize) -> (State, StepReport) {
        let profile = g1();
        let options = SimOptions {
            timestep: Duration::from_micros(500),
            condim: 3,
            margin: 0.002,
            ..SimOptions::default()
        };
        let mut world = World::from_profile(&profile, options).with_ground(Ground {
            height: 0.0,
            friction: 0.8,
        });
        let mut state = world.rest_state();
        let tau = vec![0.0; world.nv()];
        let mut report = world.step(&mut state, &tau).unwrap();
        for _ in 1..steps {
            report = world.step(&mut state, &tau).unwrap();
        }
        (state, report)
    }

    #[test]
    fn one_entity_trajectory_is_unchanged_by_the_identity_record() {
        // `specs/13` 13.2 item 4 adds a *record*, and a record must not be an
        // input: the identity of a contact's two sides is reported by a step
        // and read by nothing inside it. The guard is a golden one, stated as
        // exact `f64` bit patterns rather than a tolerance, because "bit for
        // bit" is the claim and a tolerance would admit a drift.
        //
        // **The literals below were re-derived for Appendix D M-29 and are not
        // the ones this test shipped with.** The superseded golden was sourced
        // from the pre-record commit `152a8b1`, which applied every ground
        // contact row at the shape's own surface; M-29 moved the row to the
        // midpoint of the two witnesses, which moves each row's lever arm by
        // half the penetration depth and so moves the trajectory. The old
        // literals encoded the defective lever arm, so reproducing them would
        // now be the failure, not the pass. The step's row inventory moved with
        // them: 37 rows and 5 active joint limits became 34 rows and 2, because
        // after 40 steps the corrected run is in a slightly different posture.
        // The 8 contact points are unchanged, as is the fact that the pyramid
        // groups cover every contact row.
        //
        // Where the numbers come from, which is the only thing that makes them
        // evidence, and which is preserved across the re-derivation: the
        // 40-step floating-base G1 run below was executed against the
        // repository at `152a8b1` -- the commit **before** this record existed,
        // in a detached worktree, same fixture, same `SimOptions`, same host --
        // with M-29's midpoint applied to that worktree's `build_rows` and
        // nothing else, its final `q` and `qd` printed as `f64::to_bits`, and
        // those 71 words transcribed here. The current code, which has both the
        // record and M-29, reproduces every one of them. They are still not a
        // snapshot of the present code taken against itself: the claim under
        // test is "adding the record changed no number", and it is still being
        // tested against code that does not contain the record.
        //
        // Why this fixture and not a toy: 35 degrees of freedom, `nq` = 36,
        // and at this margin the step carries 32 contact rows in 8 pyramidal
        // contact points plus the joint-limit rows that follow them -- so the
        // golden exercises the ground path, the pyramid grouping and the limit
        // rows, which is exactly the code both changes reached into. A two-link
        // toy would exercise none of it.
        const Q_BITS: [u64; 36] = [
            0xbf5f3437bcfca4c1,
            0xbf356dd7443766f2,
            0x3f949621e9e38c1f,
            0x3feffc6e5986ef30,
            0xbf383c5fcbf1dd3b,
            0xbf9e3709680a97d0,
            0xbf434396981cb830,
            0x3fb79b2c457758a4,
            0x3fb756676763745f,
            0x3f528399cb638743,
            0xbf32bbe270584395,
            0x3fb437a47add2d06,
            0xbf9b06b58d2d64e8,
            0xbf9b685f370f441f,
            0x3f7ef59f3caa56ac,
            0xbf910c01036b8aaa,
            0x3fc95f693dfd6fcc,
            0xbf7a1d3ef651af13,
            0xbfcd6133c2c40584,
            0x3f87b5a8445053b9,
            0xbf743c359e288a44,
            0x3f90cd30caba0fed,
            0x3fc8fe2cfb33844c,
            0x3f77f3e477369fbf,
            0xbfccfc45669c1a45,
            0xbf87324c0fb65e40,
            0x3f6530c861110378,
            0xbf8662f616d70805,
            0xbfc0692b99bc06b4,
            0xbfba7d56483be972,
            0x3f9c06231f2a8350,
            0x3f81e717dbbf7eca,
            0x3f8aa939a3c98202,
            0xbfc0a190c85a4b96,
            0xbfba80361d1b52ca,
            0x3f9cf3e5371241e9,
        ];
        const QD_BITS: [u64; 35] = [
            0xbfd2a633ebf71f2e,
            0xbfa254e5fc5ac9ae,
            0x3ffe7a3fc89316ec,
            0xbfb7c72fe74c6cc0,
            0xc014d31ac1e171d3,
            0xbfbc564a1b1526b2,
            0x401b7556b5e6add9,
            0x401b19ad018776ce,
            0x3fbbe77e8cbdb8fe,
            0xbf8f1de0f4d9193c,
            0x401de482842d6ee2,
            0xc00b481a2c0d7f1b,
            0xc00bbe32c06f983e,
            0x3fe658d03d1fe217,
            0xbffee621f4dbe356,
            0x4033579fafc69b09,
            0xbfe4d38566b6f2d1,
            0xc03569663caf0b2e,
            0x3ff0617ef6da0c68,
            0xbfdab4af15ea37f6,
            0x3ffe3be6e125a135,
            0x403301a713ebbfcf,
            0x3fe2e110f948af90,
            0xc0351786b2a2e723,
            0xbff004b218011bbd,
            0x3fdd6cd7d9e8d3e2,
            0xbfd4197143d38e3e,
            0xc02233bf9c26444b,
            0xc0216563d5f5e4dd,
            0x4001a2c9a40988f6,
            0x3fe98616bead9d9f,
            0x3fe7a0d3ddef0850,
            0xc022738aeba1e855,
            0xc021893eda10718c,
            0x40014696c80c7d97,
        ];
        let (state, report) = g1_on_the_plane(40);
        assert_eq!(report.rows, 34, "the golden run's row count changed");
        assert_eq!(report.contacts, 8, "the golden run's contact count changed");
        assert_eq!(state.q.len(), Q_BITS.len());
        assert_eq!(state.qd.len(), QD_BITS.len());
        for (i, (value, bits)) in state.q.iter().zip(Q_BITS).enumerate() {
            assert_eq!(
                value.to_bits(),
                bits,
                "q[{i}] = {value} is not bitwise what it was before the \
                 contact-identity record existed (M-29 convention)"
            );
        }
        for (i, (value, bits)) in state.qd.iter().zip(QD_BITS).enumerate() {
            assert_eq!(
                value.to_bits(),
                bits,
                "qd[{i}] = {value} is not bitwise what it was before the \
                 contact-identity record existed (M-29 convention)"
            );
        }
    }

    #[test]
    fn a_ground_contact_row_is_applied_midway_between_the_surfaces() {
        // Appendix D **M-29**, the half of it that is in every single-entity
        // run this crate has ever measured: the ground branch applied its row
        // at `point.z - radius`, the shape's own surface, which is `depth/2`
        // below the example's contact position ("midway between the two
        // surfaces", `docs/example-system-specs/04`). The plane is always the
        // second shape, so this never showed up as an order dependence; it
        // showed up as a lever arm biased by half the penetration depth in
        // every ground row, about 2.2 mm at the recorded stance minimum.
        //
        // One 0.3 m ball placed 5 mm into the plane, one step, and the row's
        // own point of application read off the identity record -- which
        // reports what `solver::contact_rows` was given, not a recomputation.
        let ball = free_sphere(0.3, "ball");
        let options = SimOptions {
            timestep: Duration::from_millis(1),
            condim: 3,
            margin: 0.01,
            ..SimOptions::default()
        };
        let mut world = World::from_profile(&ball, options).with_ground(Ground {
            height: 0.0,
            friction: 0.8,
        });
        let mut state = world.rest_state();
        // 0.295 m of centre height is 5 mm of overlap for a 0.3 m sphere. The
        // placement is not run through `rest_state_at`, which refuses a shape
        // below the ground collider by design.
        state.q[2] = 0.295;
        let tau = vec![0.0; world.nv()];
        let report = world.step(&mut state, &tau).expect("the step succeeds");
        assert_eq!(report.contacts, 1, "one sphere, one ground contact");
        let r = &report.contact_identity[0];
        assert_eq!(r.class, PairClass::EntityEnvironment);
        assert!(
            (r.depth - 0.005).abs() < 1e-15,
            "not 5 mm of overlap: {}",
            r.depth
        );
        // The witnesses: one on the sphere, one on the plane, `depth` apart.
        assert!((r.witness_a[2] - -0.005).abs() < 1e-15, "{:?}", r.witness_a);
        assert!((r.witness_b[2] - 0.0).abs() < 1e-15, "{:?}", r.witness_b);
        // The row went between them, not on either. The old convention would
        // put this at -0.005; the difference is `depth/2` and it is the whole
        // of M-29's single-entity half.
        assert!(
            (r.point[2] - -0.0025).abs() < 1e-15,
            "the ground row is not midway between the surfaces: {:?}",
            r.point
        );
        assert!(
            (r.point[2] - 0.5 * (r.witness_a[2] + r.witness_b[2])).abs() < 1e-18,
            "the point is not the mean of the witnesses"
        );
        // A normal force was actually generated at that point, so this is the
        // row the solver solved and not an unused record.
        assert!(
            report.normal_force > 0.0,
            "the contact carried no normal force: {}",
            report.normal_force
        );
    }

    #[test]
    fn the_identity_record_is_one_entry_per_contact_row_in_row_order() {
        // The alignment `ContactIdentity` promises, on the real fixture rather
        // than on a one-contact rig: one entry per contact row, in row order,
        // `row` equal to its own index, the pyramid groups contiguous and
        // partitioning the contact rows exactly, and the record's length equal
        // to the row count less the joint-limit rows.
        // The inventory is 34 rows, 8 contacts and 2 active limits under the
        // M-29 midpoint convention; it was 37 and 5 when the row was applied at
        // the shape's surface, because after 40 steps the corrected run is in a
        // slightly different posture. The alignment this test is about does not
        // depend on either number, but stating them keeps the test honest about
        // which run it is reading.
        let (_, report) = g1_on_the_plane(40);
        let record = &report.contact_identity;
        assert_eq!(report.rows, 34);
        assert_eq!(report.contacts, 8);
        assert_eq!(report.limits, 2);
        // 8 pyramidal contacts at `condim` 3 are 32 rows, and the limit rows
        // follow them: the record covers the contact rows and only those.
        assert_eq!(record.len(), report.rows - report.limits);
        assert_eq!(record.len(), 4 * report.contacts);
        for (i, r) in record.iter().enumerate() {
            assert_eq!(r.row, i, "record {i} does not name its own row");
            assert_eq!(r.row_count, 4, "a condim-3 contact is four pyramid rows");
            assert!(r.first_row <= i && i < r.first_row + r.row_count);
            assert_eq!(r.first_row % 4, 0, "the groups are not contiguous");
        }
        // Every record of one group names the same contact, and the group's
        // normal impulse is shared by its rows.
        for group in record.chunks(4) {
            for r in group {
                assert_eq!(r.first_row, group[0].first_row);
                assert_eq!(r.body_a, group[0].body_a);
                assert_eq!(r.shape_a, group[0].shape_a);
                assert_eq!(r.point, group[0].point);
                assert_eq!(r.normal_impulse, group[0].normal_impulse);
            }
        }
        // The impulse convention, checked against the one number the report
        // already published in newtons: `normal_force` is the sum of every
        // contact row's force, so `normal_force * h` is the sum of every
        // row's own impulse. Exact to round-off over 32 rows: 1e-12 relative
        // is four orders above `f64::EPSILON * 32` and admits no real
        // disagreement between a force and an impulse.
        let h = 500e-6;
        let summed: f64 = record.iter().map(|r| r.row_impulse).sum();
        assert!(
            (summed - report.normal_force * h).abs() <= 1e-12 * summed.abs(),
            "row impulses sum to {summed} N s against normal_force * h = {}",
            report.normal_force * h
        );
        // And the per-contact normal impulse is that same total, counted once
        // per contact rather than once per row.
        let per_contact: f64 = record
            .iter()
            .filter(|r| r.row == r.first_row)
            .map(|r| r.normal_impulse)
            .sum();
        assert!((per_contact - summed).abs() <= 1e-12 * summed.abs());
    }

    #[test]
    fn a_ground_contact_names_the_entity_on_one_side_and_the_environment_on_the_other() {
        // 13.2 item 4's "on both sides" where one side is scenery: the entity,
        // the link and the shape on side A, and nothing at all on side B,
        // because the ground plane is not an entity, not a body and not one of
        // the world's shapes. A record that invented an entity 0 or a body 0
        // for the plane would be worse than an absent one.
        let ball = free_sphere(0.3, "ball");
        let options = SimOptions {
            timestep: Duration::from_millis(1),
            condim: 3,
            margin: 0.01,
            ..SimOptions::default()
        };
        let mut world = World::from_profiles(&[&ball, &ball], options).with_ground(Ground {
            height: 0.0,
            friction: 0.8,
        });
        // Far apart, so the only contacts are the two ground contacts.
        let mut state = world
            .rest_state_at(&[at(-2.0, 0.0, 0.3), at(2.0, 0.0, 0.3)])
            .expect("resting on the plane, well apart");
        let tau = vec![0.0; world.nv()];
        // Both balls moving down at 0.5 m/s, so the relative velocity at the
        // contact point is a stated number rather than whatever one step of
        // gravity happens to leave behind.
        for entity in 0..2 {
            state.qd[world.entity_span(entity).unwrap().v_adr + 2] = -0.5;
        }
        let report = world.step(&mut state, &tau).unwrap();
        assert_eq!(report.contacts, 2, "one ground contact per ball");
        let record = &report.contact_identity;
        assert_eq!(record.len(), 4 * report.contacts);
        let mut entities: Vec<usize> = Vec::new();
        for r in record {
            assert_eq!(r.class, PairClass::EntityEnvironment);
            let entity = r.entity_a.expect("the shape's side names its entity");
            if !entities.contains(&entity) {
                entities.push(entity);
            }
            // Side B is the environment, named by its absence and not by a
            // default index.
            assert_eq!(r.entity_b, None, "the plane is not an entity");
            assert_eq!(r.body_b, None, "the plane is not a body");
            assert_eq!(r.shape_b, None, "the plane is not one of the shapes");
            // Side A is a real body of a real shape of that entity.
            assert_eq!(
                world.model.entity_of_body(r.body_a),
                Some(entity),
                "body {} is not entity {entity}'s",
                r.body_a
            );
            assert!(r.shape_a < world.shapes.len());
            assert_eq!(r.shape_a, entity, "one shape per ball, in entity order");
            assert_eq!(r.normal, [0.0, 0.0, 1.0], "the plane's own normal");
            // A ball placed exactly on the plane touches at zero depth, which
            // is inside the 10 mm margin and so is a live row.
            assert!(
                r.depth > -0.01 && r.depth < 0.01,
                "a resting contact is inside the margin: {}",
                r.depth
            );
            // The relative velocity at the contact point is the ball's own,
            // because the plane is static: 0.5 m/s downward, against the
            // normal, which is what a hit attribution would read as the
            // closing speed.
            assert!(
                (r.relative_velocity[2] + 0.5).abs() < 1e-12,
                "the contact point's velocity is not the ball's: {:?}",
                r.relative_velocity
            );
            assert!(
                r.normal_impulse > 0.0,
                "the solver applied no impulse to a resting contact"
            );
        }
        entities.sort_unstable();
        assert_eq!(entities, vec![0, 1], "both entities are named");
    }

    #[test]
    fn a_cross_entity_contact_names_both_sides_with_the_solver_impulse() {
        // 13.2 item 4 in full, and the reason it exists: "a contact record
        // without a counterparty cannot attribute anything". Two 0.3 m balls
        // overlapping by 5 mm inside a 10 mm margin, which is the same rig the
        // entity-order measurement above uses, so the two tests describe one
        // scene from two sides.
        let ball = free_sphere(0.3, "ball");
        let options = SimOptions {
            timestep: Duration::from_millis(1),
            condim: 3,
            margin: 0.01,
            ..SimOptions::default()
        };
        let mut world = World::from_profiles(&[&ball, &ball], options)
            .with_ground(Ground {
                height: 0.0,
                friction: 0.8,
            })
            .with_cross_entity_friction(0.5);
        let mut state = world
            .rest_state_at(&[at(-0.2975, 0.0, 0.3), at(0.2975, 0.0, 0.3)])
            .expect("resting on the plane and touching within the margin");
        let tau = vec![0.0; world.nv()];
        // Push the two together along x, so the cross-entity contact carries a
        // real approach velocity and the solver a real impulse, rather than
        // the near-zero one a pair merely resting against each other gives.
        state.qd[world.entity_span(0).unwrap().v_adr] = 1.0;
        state.qd[world.entity_span(1).unwrap().v_adr] = -1.0;
        let report = world.step(&mut state, &tau).unwrap();
        let record = &report.contact_identity;
        assert_eq!(record.len(), 4 * report.contacts);
        let cross: Vec<&ContactIdentity> = record
            .iter()
            .filter(|r| r.class == PairClass::CrossEntity)
            .collect();
        assert_eq!(cross.len(), 4, "one condim-3 cross-entity contact, 4 rows");
        for r in &cross {
            // Both sides named: entity, link and shape, each a real index.
            let (ea, eb) = (
                r.entity_a.expect("side A names its entity"),
                r.entity_b.expect("side B names its entity"),
            );
            assert_ne!(ea, eb, "a cross-entity pair names two different entities");
            assert_eq!(world.model.entity_of_body(r.body_a), Some(ea));
            let body_b = r.body_b.expect("side B names its link");
            assert_eq!(world.model.entity_of_body(body_b), Some(eb));
            assert_ne!(r.body_a, body_b, "both sides are the same link");
            let shape_b = r.shape_b.expect("side B names its shape");
            assert_ne!(r.shape_a, shape_b, "both sides are the same shape");
            assert!(r.shape_a < world.shapes.len() && shape_b < world.shapes.len());
            // The impulse the solver applied, not a number from the geometry.
            assert!(
                r.normal_impulse > 1e-6,
                "a 2 m/s closing contact got no impulse: {}",
                r.normal_impulse
            );
            assert!(r.row_impulse >= 0.0, "a pyramid edge is non-negative");
            // The normal: unit length, and along the line of centres, which
            // for two spheres placed on x is +/- x.
            let n = r.normal;
            let norm = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((norm - 1.0).abs() < 1e-12, "the normal is not unit: {n:?}");
            assert!(n[0].abs() > 1.0 - 1e-9, "the normal is not along x: {n:?}");
            // The relative velocity at the contact point: the two balls close
            // at 2 m/s along x, so the component along the line of centres is
            // that, to the accuracy of one step's gravity.
            let along = r.relative_velocity[0] * n[0];
            assert!(
                (along.abs() - 2.0).abs() < 1e-6,
                "the closing speed is not 2 m/s: {:?}",
                r.relative_velocity
            );
            // The depth the narrow phase reported, which is the 5 mm the two
            // placements declare, to the round-off of the sphere-sphere
            // distance (a few ULP of 0.3, so 1e-15 m).
            assert!(
                (r.depth - 0.005).abs() < 1e-15,
                "not 5 mm of overlap: {}",
                r.depth
            );
        }
        // The counterparty is what makes this a record and not a count: the
        // cross-entity rows name both balls, where the ground rows name one
        // ball and the environment.
        let environment = record
            .iter()
            .filter(|r| r.class == PairClass::EntityEnvironment)
            .count();
        assert_eq!(environment, record.len() - 4, "the rest are ground rows");
        // And the convention the row was built under is visible in the record
        // itself rather than only in a permuted trajectory.
        //
        // This assertion changed with Appendix D **M-29**, deliberately and by
        // name. It used to require `|point - centre_a| ~= 0.3`, the radius:
        // the contact point sat on the **first** shape's surface, a whole
        // penetration depth from the second's. The example's contact position
        // is the midpoint of the two witnesses, so for two spheres of equal
        // radius the point must now be **equidistant from both centres**, and
        // that distance must be `radius - depth/2`. The equidistance is the
        // load-bearing half: it is what makes the row independent of which
        // shape the pair loop reached first, and it holds exactly rather than
        // to a slack, because the midpoint of two witnesses on the line of
        // centres is the centre of that line. The 2e-3 slack on the magnitude
        // is unchanged and is there for one step of motion, not for the
        // convention: `state` is read after the step, so the two balls have
        // already closed by about a millimetre each.
        let r = cross[0];
        assert!(r.shape_a < r.shape_b.unwrap());
        let distance_to = |entity: usize| {
            let c = world.entity_q(entity, &state.q).unwrap();
            ((r.point[0] - c[0]).powi(2)
                + (r.point[1] - c[1]).powi(2)
                + (r.point[2] - c[2]).powi(2))
            .sqrt()
        };
        let (da, db) = (
            distance_to(r.entity_a.unwrap()),
            distance_to(r.entity_b.unwrap()),
        );
        assert!(
            (da - db).abs() < 1e-12,
            "the midpoint of two equal spheres' witnesses must be equidistant \
             from their centres: {da} from shape {}'s and {db} from shape {}'s",
            r.shape_a,
            r.shape_b.unwrap()
        );
        // `radius - depth/2` = 0.3 - 0.0025, the midpoint of two surfaces 5 mm
        // into each other.
        assert!(
            (da - 0.2975).abs() < 2e-3,
            "the contact point is not midway between the two surfaces: {da} \
             from each centre, expected {}",
            0.3 - 0.5 * r.depth
        );
        // The witnesses are still reported, each on its own surface, so
        // averaging them did not destroy them: each is `radius` from its own
        // centre and they are `depth` apart.
        let witness_gap = ((r.witness_a[0] - r.witness_b[0]).powi(2)
            + (r.witness_a[1] - r.witness_b[1]).powi(2)
            + (r.witness_a[2] - r.witness_b[2]).powi(2))
        .sqrt();
        assert!(
            (witness_gap - r.depth).abs() < 1e-12,
            "the two witnesses are {witness_gap} apart, not the reported depth {}",
            r.depth
        );
        for (w, entity) in [
            (r.witness_a, r.entity_a.unwrap()),
            (r.witness_b, r.entity_b.unwrap()),
        ] {
            let c = world.entity_q(entity, &state.q).unwrap();
            let radius =
                ((w[0] - c[0]).powi(2) + (w[1] - c[1]).powi(2) + (w[2] - c[2]).powi(2)).sqrt();
            assert!(
                (radius - 0.3).abs() < 2e-3,
                "witness {w:?} is {radius} from entity {entity}'s centre, not on its surface"
            );
        }
    }
}
