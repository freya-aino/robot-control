//! Builds a [`RobotProfile`] from an OpenUSD robot description, read with
//! [`robot_usd`] (ADR 0015).
//!
//! The description is the Unitree G1 model, which Unitree publishes for Isaac
//! Sim, and it uses the USD physics schemas:
//!
//! - each link is a child of the default prim that carries `physics:mass`,
//!   `physics:centerOfMass`, `physics:diagonalInertia` and `physics:principalAxes`;
//! - each joint is a `PhysicsRevoluteJoint` under `joints/`, with
//!   `physics:body0` and `physics:body1` relationships, the joint frame in each
//!   body (`physics:localPos0/1`, `physics:localRot0/1`), `physics:axis`, and
//!   `physics:lowerLimit` and `physics:upperLimit` in degrees;
//! - the drive of each joint (`drive:angular:physics:*`) gives the effort limit,
//!   the stiffness and the damping -- both converted from per-degree to
//!   per-radian, since USD states angular quantities in degrees -- and
//!   `physxJoint:maxJointVelocity` gives the
//!   velocity limit in degrees per second;
//! - collision shapes are `Sphere`, `Cube`, `Cylinder` and `Mesh` prims under
//!   `<link>/collisions`, with their pose in the link frame given by `xformOp`s.
//!
//! Anything outside this subset is refused by name with
//! [`UsdImportError::Unsupported`], never dropped.
//!
//! Quaternions are read as the crate stores them: `(x, y, z, w)`.

use crate::actuator::{ActuatorSpec, PdGains};
use crate::joint::{JointKind, JointLimits, JointSpec};
use crate::link::{CollisionGeometry, CollisionShape, InertiaTensor, LinkSpec, MassProperties};
use crate::pose::RigidPose;
use crate::profile::{FirmwareContract, ProfileError, RobotProfile, PROFILE_SCHEMA_VERSION};
use crate::urdf::placeholder_actuator;
use core::fmt;
use robot_types::frames::{FrameId, GravityConvention, Quat, Vec3};
use robot_types::ids::{JointId, LinkId, Name, NameError};
use robot_types::schema::ExtensionTable;
use robot_types::time::Duration;
use robot_types::units::{Kilograms, NewtonMetres, Radians, RadiansPerSecond, Range};
use robot_usd::stage::{Prim, Stage};
use robot_usd::value::Value;
use robot_usd::UsdError;
use std::path::Path;

/// Counts of what an import read, so that nothing is dropped unseen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImportReport {
    /// Rigid links (prims with `physics:mass`), excluding the `world` link.
    pub links: usize,
    /// Joints of every supported kind (revolute and fixed).
    pub joints: usize,
    /// Collision spheres.
    pub collision_spheres: usize,
    /// Collision boxes (`Cube` prims).
    pub collision_boxes: usize,
    /// Collision cylinders.
    pub collision_cylinders: usize,
    /// Collision meshes, kept as references to the USD mesh prim.
    pub collision_meshes: usize,
    /// Visual mesh prims, kept as references and not used by the physics.
    pub visual_meshes: usize,
    /// Hull vertices kept across every reduced mesh collider.
    pub hull_vertices: usize,
    /// Mesh colliders whose hull had fewer than four vertices, so they describe
    /// no volume and are not simulated.
    pub degenerate_hulls: usize,
}

/// Why a USD robot description could not be imported.
#[derive(Debug)]
pub enum UsdImportError {
    /// The layers could not be read or composed.
    Usd(UsdError),
    /// A required prim or attribute was absent.
    Missing {
        /// The prim path.
        path: String,
        /// The missing part.
        what: &'static str,
    },
    /// An attribute had a type or value this importer does not accept.
    BadValue {
        /// The prim path.
        path: String,
        /// The attribute.
        what: &'static str,
    },
    /// A construct outside the supported subset.
    Unsupported {
        /// The construct's name.
        construct: String,
        /// The prim it appeared on.
        path: String,
    },
    /// A name failed the project's name rules.
    Name(NameError),
    /// The assembled profile failed validation.
    Profile(ProfileError),
}

impl fmt::Display for UsdImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Usd(e) => write!(f, "{e}"),
            Self::Missing { path, what } => write!(f, "{path} has no {what}"),
            Self::BadValue { path, what } => write!(f, "{path} has an unusable {what}"),
            Self::Unsupported { construct, path } => {
                write!(f, "unsupported USD construct {construct} on {path}")
            }
            Self::Name(e) => write!(f, "{e}"),
            Self::Profile(e) => write!(f, "{e}"),
        }
    }
}

impl core::error::Error for UsdImportError {}

impl From<UsdError> for UsdImportError {
    fn from(e: UsdError) -> Self {
        Self::Usd(e)
    }
}
impl From<NameError> for UsdImportError {
    fn from(e: NameError) -> Self {
        Self::Name(e)
    }
}
impl From<ProfileError> for UsdImportError {
    fn from(e: ProfileError) -> Self {
        Self::Profile(e)
    }
}

/// The attribute's default value, if it has one.
fn attr<'a>(prim: &'a Prim, name: &str) -> Option<&'a Value> {
    prim.property(name).and_then(|p| p.default.as_ref())
}

fn f64_of(v: &Value) -> Option<f64> {
    match v {
        Value::Double(d) => Some(*d),
        Value::Float(f) => Some(f64::from(*f)),
        _ => None,
    }
}

fn vec3_of(v: &Value) -> Option<[f64; 3]> {
    match v {
        Value::Vec3d(a) => Some(*a),
        Value::Vec3f(a) => Some([f64::from(a[0]), f64::from(a[1]), f64::from(a[2])]),
        _ => None,
    }
}

/// A quaternion value as `[x, y, z, w]`.
fn quat_of(v: &Value) -> Option<[f64; 4]> {
    match v {
        Value::Quatd(a) => Some(*a),
        Value::Quatf(a) => Some([
            f64::from(a[0]),
            f64::from(a[1]),
            f64::from(a[2]),
            f64::from(a[3]),
        ]),
        _ => None,
    }
}

fn quat_xyzw(a: [f64; 4]) -> Quat {
    Quat {
        w: a[3],
        x: a[0],
        y: a[1],
        z: a[2],
    }
}

fn identity_xyzw() -> [f64; 4] {
    [0.0, 0.0, 0.0, 1.0]
}

/// Degrees in one radian, for converting a per-degree drive gain to per-radian.
///
/// USD states angular quantities in degrees, so a stiffness in torque per
/// degree is `180/pi` times smaller than the same stiffness per radian.
const DEGREES_PER_RADIAN: f64 = 180.0 / core::f64::consts::PI;

fn required_f64(prim: &Prim, name: &'static str) -> Result<f64, UsdImportError> {
    let v = attr(prim, name).ok_or_else(|| UsdImportError::Missing {
        path: prim.path.clone(),
        what: name,
    })?;
    f64_of(v).ok_or(UsdImportError::BadValue {
        path: prim.path.clone(),
        what: name,
    })
}

fn optional_f64(prim: &Prim, name: &'static str) -> Result<Option<f64>, UsdImportError> {
    match attr(prim, name) {
        None => Ok(None),
        Some(v) => f64_of(v).map(Some).ok_or(UsdImportError::BadValue {
            path: prim.path.clone(),
            what: name,
        }),
    }
}

fn optional_vec3(
    prim: &Prim,
    name: &'static str,
    default: [f64; 3],
) -> Result<[f64; 3], UsdImportError> {
    match attr(prim, name) {
        None => Ok(default),
        Some(v) => vec3_of(v).ok_or(UsdImportError::BadValue {
            path: prim.path.clone(),
            what: name,
        }),
    }
}

fn optional_quat(prim: &Prim, name: &'static str) -> Result<[f64; 4], UsdImportError> {
    match attr(prim, name) {
        None => Ok(identity_xyzw()),
        Some(v) => quat_of(v).ok_or(UsdImportError::BadValue {
            path: prim.path.clone(),
            what: name,
        }),
    }
}

/// The single target of a relationship.
fn single_target(prim: &Prim, name: &'static str) -> Result<String, UsdImportError> {
    let p = prim.property(name).ok_or_else(|| UsdImportError::Missing {
        path: prim.path.clone(),
        what: name,
    })?;
    match p.targets.as_slice() {
        [one] => Ok(one.clone()),
        _ => Err(UsdImportError::BadValue {
            path: prim.path.clone(),
            what: name,
        }),
    }
}

/// `physics:axis` as a unit vector.
fn axis_of(prim: &Prim) -> Result<Vec3, UsdImportError> {
    let token = attr(prim, "physics:axis")
        .and_then(Value::as_str)
        .ok_or_else(|| UsdImportError::Missing {
            path: prim.path.clone(),
            what: "physics:axis",
        })?;
    match token {
        "X" => Ok(Vec3::new(1.0, 0.0, 0.0)),
        "Y" => Ok(Vec3::new(0.0, 1.0, 0.0)),
        "Z" => Ok(Vec3::new(0.0, 0.0, 1.0)),
        _ => Err(UsdImportError::BadValue {
            path: prim.path.clone(),
            what: "physics:axis",
        }),
    }
}

/// The rotation matrix of a unit quaternion, row-major.
fn rotation_matrix(q: Quat) -> [[f64; 3]; 3] {
    let (w, x, y, z) = (q.w, q.x, q.y, q.z);
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

/// `R diag(d) Rᵀ`: the inertia tensor of principal moments `d` whose frame is
/// rotated by `q` from the body frame.
fn tensor_from_principal(q: Quat, d: [f64; 3]) -> InertiaTensor {
    let r = rotation_matrix(q);
    let m = |i: usize, j: usize| (0..3).map(|k| r[i][k] * d[k] * r[j][k]).sum::<f64>();
    InertiaTensor {
        ixx: m(0, 0),
        iyy: m(1, 1),
        izz: m(2, 2),
        ixy: m(0, 1),
        ixz: m(0, 2),
        iyz: m(1, 2),
    }
}

fn mass_of(link: &Prim) -> Result<MassProperties, UsdImportError> {
    let mass = required_f64(link, "physics:mass")?;
    let center = optional_vec3(link, "physics:centerOfMass", [0.0; 3])?;
    let diagonal = optional_vec3(link, "physics:diagonalInertia", [0.0; 3])?;
    let axes = optional_quat(link, "physics:principalAxes")?;
    Ok(MassProperties {
        mass: Kilograms(mass),
        center_of_mass: Vec3::new(center[0], center[1], center[2]),
        inertia: tensor_from_principal(quat_xyzw(axes), diagonal),
    })
}

/// A prim's local transform as `(pose, scale)`, from its `xformOpOrder`.
///
/// Only `translate`, `orient` and `scale`, in that order, are accepted. Any
/// other op is refused, so the composition below is exact.
fn local_transform(prim: &Prim) -> Result<(RigidPose, [f64; 3]), UsdImportError> {
    let order: Vec<String> = match attr(prim, "xformOpOrder") {
        None => Vec::new(),
        Some(Value::Array(items)) => items
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .ok_or(UsdImportError::BadValue {
                        path: prim.path.clone(),
                        what: "xformOpOrder",
                    })
            })
            .collect::<Result<_, _>>()?,
        Some(_) => {
            return Err(UsdImportError::BadValue {
                path: prim.path.clone(),
                what: "xformOpOrder",
            })
        }
    };
    let allowed = ["xformOp:translate", "xformOp:orient", "xformOp:scale"];
    let mut last = 0usize;
    for name in &order {
        let Some(pos) = allowed.iter().position(|a| a == name) else {
            return Err(UsdImportError::Unsupported {
                construct: format!("xform op {name}"),
                path: prim.path.clone(),
            });
        };
        if pos < last {
            return Err(UsdImportError::Unsupported {
                construct: "xform ops out of translate-orient-scale order".to_owned(),
                path: prim.path.clone(),
            });
        }
        last = pos;
    }
    let translation = optional_vec3(prim, "xformOp:translate", [0.0; 3])?;
    let rotation = optional_quat(prim, "xformOp:orient")?;
    let scale = optional_vec3(prim, "xformOp:scale", [1.0; 3])?;
    Ok((
        RigidPose::new(
            Vec3::new(translation[0], translation[1], translation[2]),
            quat_xyzw(rotation),
        ),
        scale,
    ))
}

fn collect_collisions(
    prim: &Prim,
    pose: RigidPose,
    scale: [f64; 3],
    out: &mut Vec<CollisionShape>,
    report: &mut ImportReport,
) -> Result<(), UsdImportError> {
    for child in &prim.children {
        let (local, local_scale) = local_transform(child)?;
        let child_scale = [
            scale[0] * local_scale[0],
            scale[1] * local_scale[1],
            scale[2] * local_scale[2],
        ];
        let child_pose = pose.compose(&local);
        let ty = child.type_name.as_deref().unwrap_or("");
        let shape = match ty {
            "Sphere" => {
                let radius = required_f64(child, "radius")?;
                report.collision_spheres += 1;
                Some(CollisionGeometry::Sphere {
                    radius: radius
                        * child_scale[0]
                            .abs()
                            .max(child_scale[1].abs())
                            .max(child_scale[2].abs()),
                })
            }
            "Cube" => {
                let size = optional_f64(child, "size")?.unwrap_or(2.0);
                report.collision_boxes += 1;
                Some(CollisionGeometry::Box {
                    half_extents: Vec3::new(
                        size * child_scale[0].abs() / 2.0,
                        size * child_scale[1].abs() / 2.0,
                        size * child_scale[2].abs() / 2.0,
                    ),
                })
            }
            "Cylinder" => {
                let axis = attr(child, "axis").and_then(Value::as_str).unwrap_or("Z");
                if axis != "Z" {
                    return Err(UsdImportError::Unsupported {
                        construct: format!("cylinder axis {axis}"),
                        path: child.path.clone(),
                    });
                }
                let radius = required_f64(child, "radius")?;
                let height = optional_f64(child, "height")?.unwrap_or(2.0);
                report.collision_cylinders += 1;
                Some(CollisionGeometry::Cylinder {
                    radius: radius * child_scale[0].abs().max(child_scale[1].abs()),
                    length: height * child_scale[2].abs(),
                })
            }
            "Mesh" => {
                report.collision_meshes += 1;
                // Reduce the mesh to its convex hull here, at import, because
                // `specs/08-model-compilation-and-sensors.md` item 3 requires
                // it before any narrow-phase routine sees the shape and never
                // at simulation time. The G1's collision meshes carry 4266 to
                // 154230 vertices each; a support query is
                // `argmax_i (v_i . d)`, so the raw cloud would cost tens of
                // thousands of dot products per GJK iteration.
                //
                // The reduction changes no collision answer: the support
                // function of a point set equals the support function of its
                // convex hull.
                let raw = point_array(child)?;
                let scaled: Vec<[f64; 3]> = raw
                    .iter()
                    .map(|v| {
                        [
                            v[0] * child_scale[0],
                            v[1] * child_scale[1],
                            v[2] * child_scale[2],
                        ]
                    })
                    .collect();
                let keep = crate::hull::hull_vertices(&scaled);
                if keep.len() >= 4 {
                    report.hull_vertices += keep.len();
                    Some(CollisionGeometry::ConvexHull {
                        points: keep
                            .iter()
                            .map(|i| Vec3::new(scaled[*i][0], scaled[*i][1], scaled[*i][2]))
                            .collect(),
                        source: child.path.clone(),
                    })
                } else {
                    // Fewer than four hull vertices is a degenerate shell with
                    // no volume. It is kept as a reference and not simulated,
                    // which the report counts, rather than handed to a
                    // convex-convex routine as a flat object.
                    report.degenerate_hulls += 1;
                    Some(CollisionGeometry::Mesh {
                        content_id: child.path.clone(),
                        scale: Vec3::new(child_scale[0], child_scale[1], child_scale[2]),
                    })
                }
            }
            _ => None,
        };
        match shape {
            Some(geometry) => {
                // A scaled ancestor with a child that is displaced would need the
                // scale applied to the displacement too. The G1 has none; refuse
                // it rather than place the shape wrongly.
                let displaced = local.translation != Vec3::ZERO;
                if displaced && scale != [1.0; 3] {
                    return Err(UsdImportError::Unsupported {
                        construct: "translated collision shape under a scaled ancestor".to_owned(),
                        path: child.path.clone(),
                    });
                }
                out.push(CollisionShape {
                    geometry,
                    pose: child_pose,
                });
            }
            None => collect_collisions(child, child_pose, child_scale, out, report)?,
        }
    }
    Ok(())
}

fn count_visual_meshes(prim: &Prim) -> usize {
    prim.children
        .iter()
        .map(|c| usize::from(c.type_name.as_deref() == Some("Mesh")) + count_visual_meshes(c))
        .sum()
}

/// Imports the robot described by `root_layer`, as a fixed-base profile whose
/// root is the link with no incoming joint.
///
/// # Errors
///
/// Returns the first unreadable layer, missing or ill-typed attribute, or
/// unsupported construct. The import is all or nothing.
pub fn import_fixed_base(
    root_layer: &Path,
) -> Result<(RobotProfile, ImportReport), UsdImportError> {
    let (profile, report, _warnings) = import_fixed_base_with_warnings(root_layer)?;
    Ok((profile, report))
}

/// As [`import_fixed_base`], and also returns the non-fatal findings of the
/// composed stage, such as Omniverse-only materials (see
/// `robot_usd::diagnostics`).
///
/// # Errors
///
/// As [`import_fixed_base`].
pub fn import_fixed_base_with_warnings(
    root_layer: &Path,
) -> Result<
    (
        RobotProfile,
        ImportReport,
        Vec<robot_usd::diagnostics::Warning>,
    ),
    UsdImportError,
> {
    import_at_with_warnings(root_layer, None)
}

/// Imports the robot at `prim_path` of `root_layer`, rather than the stage's
/// `defaultPrim`.
///
/// This is what a scene holding several entities needs: SPECS.md Section 9.8.1
/// item 2 requires the importer to be "addressable by prim path, not only by
/// the stage's `defaultPrim`", because two entities instanced from one source
/// layer are two prims of one stage and `defaultPrim` can name only one of
/// them (`TODO(ME-02)`). Use [`articulation_roots`] to discover what a stage
/// contains before naming a path.
///
/// `prim_path` may be given with or without its leading slash.
///
/// # Errors
///
/// As [`import_fixed_base`], plus [`UsdImportError::Missing`] naming
/// `prim_path` when the stage has no such prim.
pub fn import_fixed_base_at(
    root_layer: &Path,
    prim_path: &str,
) -> Result<(RobotProfile, ImportReport), UsdImportError> {
    let (profile, report, _warnings) = import_at_with_warnings(root_layer, Some(prim_path))?;
    Ok((profile, report))
}

/// As [`import_fixed_base_at`], and also returns the non-fatal findings of the
/// composed stage.
///
/// # Errors
///
/// As [`import_fixed_base_at`].
pub fn import_fixed_base_at_with_warnings(
    root_layer: &Path,
    prim_path: &str,
) -> Result<
    (
        RobotProfile,
        ImportReport,
        Vec<robot_usd::diagnostics::Warning>,
    ),
    UsdImportError,
> {
    import_at_with_warnings(root_layer, Some(prim_path))
}

/// The one import path. `None` means the stage's `defaultPrim`, which is the
/// single-entity case every existing caller takes.
fn import_at_with_warnings(
    root_layer: &Path,
    prim_path: Option<&str>,
) -> Result<
    (
        RobotProfile,
        ImportReport,
        Vec<robot_usd::diagnostics::Warning>,
    ),
    UsdImportError,
> {
    let stage = Stage::compose(root_layer)?;
    let warnings = robot_usd::diagnostics::shader_warnings(&stage);
    let (robot_path, what) = match prim_path {
        Some(path) => (
            format!("/{}", path.trim_start_matches('/')),
            "the named prim",
        ),
        None => {
            let default = stage
                .metadata
                .get("defaultPrim")
                .and_then(Value::as_str)
                .ok_or(UsdImportError::Missing {
                    path: "/".to_owned(),
                    what: "defaultPrim",
                })?
                .to_owned();
            (format!("/{default}"), "the default prim")
        }
    };
    let robot = stage.prim(&robot_path).ok_or(UsdImportError::Missing {
        path: robot_path.clone(),
        what,
    })?;

    let mut report = ImportReport::default();
    let mut links: Vec<LinkSpec> = Vec::new();
    let mut link_paths: Vec<String> = Vec::new();
    for child in &robot.children {
        if child.property("physics:mass").is_none() {
            continue;
        }
        let id = LinkId::new(links.len() as u32);
        let mass = mass_of(child)?;
        let mut collision = Vec::new();
        if let Some(scope) = child.child("collisions") {
            collect_collisions(
                scope,
                RigidPose::IDENTITY,
                [1.0; 3],
                &mut collision,
                &mut report,
            )?;
        }
        if let Some(scope) = child.child("visuals") {
            report.visual_meshes += count_visual_meshes(scope);
        }
        links.push(LinkSpec {
            id,
            name: Name::new(&child.name)?,
            mass,
            collision,
        });
        link_paths.push(child.path.clone());
    }
    report.links = links.len();

    let link_index = |path: &str| link_paths.iter().position(|p| p == path);
    let mut joints: Vec<JointSpec> = Vec::new();
    let mut actuators: Vec<ActuatorSpec> = Vec::new();
    if let Some(scope) = robot.child("joints") {
        for joint in &scope.children {
            let fixed = match joint.type_name.as_deref() {
                Some("PhysicsRevoluteJoint") => false,
                // A rigid attachment (the Go2's foot spheres); an edge in the
                // link graph with no degree of freedom and no drive.
                Some("PhysicsFixedJoint") => true,
                other => {
                    return Err(UsdImportError::Unsupported {
                        construct: format!("joint type {}", other.unwrap_or("(none)")),
                        path: joint.path.clone(),
                    });
                }
            };
            let body0 = single_target(joint, "physics:body0")?;
            let body1 = single_target(joint, "physics:body1")?;
            let parent = link_index(&body0).ok_or_else(|| UsdImportError::Missing {
                path: joint.path.clone(),
                what: "a link for body0",
            })?;
            let child = link_index(&body1).ok_or_else(|| UsdImportError::Missing {
                path: joint.path.clone(),
                what: "a link for body1",
            })?;

            // The joint frame is `body0 * localPos0` and `body1 * localPos1`.
            // The child's pose relative to the parent at zero is their ratio.
            let frame0 = RigidPose::new(
                {
                    let t = optional_vec3(joint, "physics:localPos0", [0.0; 3])?;
                    Vec3::new(t[0], t[1], t[2])
                },
                quat_xyzw(optional_quat(joint, "physics:localRot0")?),
            );
            let frame1 = RigidPose::new(
                {
                    let t = optional_vec3(joint, "physics:localPos1", [0.0; 3])?;
                    Vec3::new(t[0], t[1], t[2])
                },
                quat_xyzw(optional_quat(joint, "physics:localRot1")?),
            );
            let origin = frame0.compose(&frame1.inverse());

            if fixed {
                joints.push(JointSpec {
                    id: JointId::new(joints.len() as u32),
                    name: Name::new(&joint.name)?,
                    kind: JointKind::Fixed,
                    parent: LinkId::new(parent as u32),
                    child: LinkId::new(child as u32),
                    origin,
                    axis: Vec3::unit_z(),
                    limits: JointLimits::unbounded(RadiansPerSecond(0.0), NewtonMetres(0.0)),
                    sign: 1.0,
                    zero_offset: 0.0,
                });
                continue;
            }

            let lower = required_f64(joint, "physics:lowerLimit")?.to_radians();
            let upper = required_f64(joint, "physics:upperLimit")?.to_radians();
            let velocity = optional_f64(joint, "physxJoint:maxJointVelocity")?
                .map(f64::to_radians)
                .ok_or(UsdImportError::Missing {
                    path: joint.path.clone(),
                    what: "physxJoint:maxJointVelocity",
                })?;
            let effort = required_f64(joint, "drive:angular:physics:maxForce")?;
            // An angular drive's stiffness and damping are **per degree**, as
            // every other angular quantity in a USD physics layer is in
            // degrees: this file states the knee's range as -145 to 165 and its
            // maximum velocity as 1833, which only make sense as degrees and
            // degrees per second, and both are converted above.
            //
            // A gain is per unit angle, so it converts the other way: a
            // stiffness of 24.84 N m per degree is 1423 N m per radian. Reading
            // these as per-radian understates every drive by a factor of
            // 180/pi, which left the G1 unable to hold its own posture -- it
            // folded and fell. `maxForce` is a torque, not a gain, so it is
            // not converted.
            let stiffness =
                required_f64(joint, "drive:angular:physics:stiffness")? * DEGREES_PER_RADIAN;
            let damping =
                required_f64(joint, "drive:angular:physics:damping")? * DEGREES_PER_RADIAN;

            let id = JointId::new(joints.len() as u32);
            let spec = JointSpec {
                id,
                name: Name::new(&joint.name)?,
                kind: JointKind::Revolute,
                parent: LinkId::new(parent as u32),
                child: LinkId::new(child as u32),
                origin,
                axis: axis_of(joint)?,
                limits: JointLimits::bounded(
                    Range {
                        lo: Radians(lower),
                        hi: Radians(upper),
                    },
                    RadiansPerSecond(velocity),
                    NewtonMetres(effort),
                ),
                sign: 1.0,
                zero_offset: 0.0,
            };
            let mut actuator = placeholder_actuator(joints.len() as u32, &spec);
            actuator.gains = Some(PdGains {
                kp: stiffness,
                kd: damping,
            });
            joints.push(spec);
            actuators.push(ActuatorSpec {
                id: actuator.id,
                name: actuator.name,
                joint: actuator.joint,
                ..actuator
            });
        }
    }
    report.joints = joints.len();

    let roots: Vec<usize> = (0..links.len())
        .filter(|i| !joints.iter().any(|j| j.child == LinkId::new(*i as u32)))
        .collect();
    let root = match roots.as_slice() {
        [one] => *one,
        _ => {
            return Err(UsdImportError::BadValue {
                path: robot_path,
                what: "single root link (no incoming joint)",
            })
        }
    };

    // The profile's identity is what the Section 12.2 "wrong artifact
    // deployed" gate matches on, so it must differ per robot: derive it from
    // the root layer's file name. A vendored fixture with a cited provenance
    // replaces it with its recorded identity (see `fixtures`).
    let stem = root_layer
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or_else(|| UsdImportError::BadValue {
            path: root_layer.display().to_string(),
            what: "file stem usable as a profile name",
        })?;
    let derived: String = stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    let profile = RobotProfile {
        schema_version: PROFILE_SCHEMA_VERSION,
        name: Name::new(&format!("{derived}-usd"))?,
        profile_version: "usd-import (no cited version)".to_owned(),
        joints,
        links,
        actuators,
        sensors: Vec::new(),
        root_link: LinkId::new(root as u32),
        gravity: GravityConvention::minus_z_standard(FrameId::WORLD),
        firmware: FirmwareContract {
            version: "unspecified (no cited source)".to_owned(),
            command_expiration: Duration::ZERO,
            watchdog_timeout: Duration::ZERO,
            has_independent_estop: false,
            allowed_modes: Vec::new(),
        },
        extensions: ExtensionTable::new(),
    };
    profile.validate()?;
    Ok((profile, report, warnings))
}

/// One articulation root a stage declares: a prim that carries a robot.
///
/// SPECS.md Section 9.8.1 item 2 requires the importer to "report the
/// articulation roots it found when asked to discover them", so that a scene
/// with several entities can be read without guessing prim paths. Every field
/// is what the stage says, not an inference: `declares_api` records whether
/// the prim carries `PhysicsArticulationRootAPI`, and the counts are the
/// children this importer would read as links and joints.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ArticulationRoot {
    /// The prim path, for example `/G1`.
    pub path: String,
    /// Whether the prim declares `PhysicsArticulationRootAPI`.
    pub declares_api: bool,
    /// Children carrying `physics:mass`, which this importer reads as links.
    pub links: usize,
    /// Children of the prim's `joints` scope, if it has one.
    pub joints: usize,
    /// Whether the stage's `defaultPrim` names this prim.
    pub is_default_prim: bool,
}

/// Reports every articulation root of `root_layer`, in composed order.
///
/// A prim is reported when it carries at least one child with `physics:mass`
/// — the thing this importer reads as a link — and either declares
/// `PhysicsArticulationRootAPI` or has a `joints` scope. That rule is
/// deliberately the importer's own: it reports what
/// [`import_fixed_base_at`] could actually read, so a discovered path can be
/// handed straight to it. A prim with mass-bearing children and no joints at
/// all is not reported, because it is a static assembly rather than an
/// articulation.
///
/// Robots are recognised by their physics, never by a tag, which is the rule
/// Section 9.1 already states for colliders.
///
/// # Errors
///
/// [`UsdImportError`] if the stage cannot be composed. Discovery itself does
/// not fail: a stage with no articulation returns an empty list, which is a
/// fact about the stage and not an error.
pub fn articulation_roots(root_layer: &Path) -> Result<Vec<ArticulationRoot>, UsdImportError> {
    let stage = Stage::compose(root_layer)?;
    let default_path = stage
        .metadata
        .get("defaultPrim")
        .and_then(Value::as_str)
        .map(|d| format!("/{d}"));
    let mut found = Vec::new();
    stage.for_each_prim(|prim| {
        let links = prim
            .children
            .iter()
            .filter(|c| c.property("physics:mass").is_some())
            .count();
        if links == 0 {
            return;
        }
        let joints = prim.child("joints").map_or(0, |s| s.children.len());
        let declares_api = prim
            .api_schemas
            .iter()
            .any(|s| s == "PhysicsArticulationRootAPI");
        if !declares_api && joints == 0 {
            return;
        }
        found.push(ArticulationRoot {
            path: prim.path.clone(),
            declares_api,
            links,
            joints,
            is_default_prim: default_path.as_deref() == Some(prim.path.as_str()),
        });
    });
    Ok(found)
}

/// A visual mesh of a link, with its geometry, for drawing only.
#[derive(Clone, Debug, PartialEq)]
pub struct VisualMesh {
    /// The link the mesh belongs to.
    pub link: String,
    /// The mesh prim's name.
    pub name: String,
    /// Pose of the mesh in the link frame, scale applied to the points.
    pub pose: RigidPose,
    /// Vertex positions in the mesh frame, metres, scale already applied.
    pub points: Vec<[f64; 3]>,
    /// Vertices per face.
    pub face_vertex_counts: Vec<i32>,
    /// Flattened vertex indices of the faces.
    pub face_vertex_indices: Vec<i32>,
}

fn int_array(prim: &Prim, name: &'static str) -> Result<Vec<i32>, UsdImportError> {
    let value = attr(prim, name).ok_or_else(|| UsdImportError::Missing {
        path: prim.path.clone(),
        what: name,
    })?;
    let Value::Array(items) = value else {
        return Err(UsdImportError::BadValue {
            path: prim.path.clone(),
            what: name,
        });
    };
    items
        .iter()
        .map(|v| match v {
            Value::Int(i) => Ok(*i),
            _ => Err(UsdImportError::BadValue {
                path: prim.path.clone(),
                what: name,
            }),
        })
        .collect()
}

fn point_array(prim: &Prim) -> Result<Vec<[f64; 3]>, UsdImportError> {
    let value = attr(prim, "points").ok_or_else(|| UsdImportError::Missing {
        path: prim.path.clone(),
        what: "points",
    })?;
    let Value::Array(items) = value else {
        return Err(UsdImportError::BadValue {
            path: prim.path.clone(),
            what: "points",
        });
    };
    items
        .iter()
        .map(|v| {
            vec3_of(v).ok_or(UsdImportError::BadValue {
                path: prim.path.clone(),
                what: "points",
            })
        })
        .collect()
}

fn collect_visual_meshes(
    prim: &Prim,
    link: &str,
    pose: RigidPose,
    scale: [f64; 3],
    out: &mut Vec<VisualMesh>,
) -> Result<(), UsdImportError> {
    for child in &prim.children {
        let (local, local_scale) = local_transform(child)?;
        let child_scale = [
            scale[0] * local_scale[0],
            scale[1] * local_scale[1],
            scale[2] * local_scale[2],
        ];
        let child_pose = pose.compose(&local);
        if child.type_name.as_deref() == Some("Mesh") {
            let points: Vec<[f64; 3]> = point_array(child)?
                .into_iter()
                .map(|p| {
                    [
                        p[0] * child_scale[0],
                        p[1] * child_scale[1],
                        p[2] * child_scale[2],
                    ]
                })
                .collect();
            out.push(VisualMesh {
                link: link.to_owned(),
                name: child.name.clone(),
                pose: child_pose,
                points,
                face_vertex_counts: int_array(child, "faceVertexCounts")?,
                face_vertex_indices: int_array(child, "faceVertexIndices")?,
            });
        } else {
            collect_visual_meshes(child, link, child_pose, child_scale, out)?;
        }
    }
    Ok(())
}

/// The visual meshes of every link of the robot layer, with their geometry.
///
/// These are for display. Physics does not use them.
///
/// # Errors
///
/// Returns the first unreadable layer, missing attribute, or unsupported xform.
pub fn import_visual_meshes(root_layer: &Path) -> Result<Vec<VisualMesh>, UsdImportError> {
    let stage = Stage::compose(root_layer)?;
    let default = stage
        .metadata
        .get("defaultPrim")
        .and_then(Value::as_str)
        .ok_or(UsdImportError::Missing {
            path: "/".to_owned(),
            what: "defaultPrim",
        })?
        .to_owned();
    let robot_path = format!("/{default}");
    let robot = stage.prim(&robot_path).ok_or(UsdImportError::Missing {
        path: robot_path,
        what: "the default prim",
    })?;
    let mut out = Vec::new();
    for link in &robot.children {
        if link.property("physics:mass").is_none() {
            continue;
        }
        if let Some(scope) = link.child("visuals") {
            collect_visual_meshes(scope, &link.name, RigidPose::IDENTITY, [1.0; 3], &mut out)?;
        }
    }
    Ok(out)
}

/// The ground collider of a scene: an infinite plane with a Z normal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroundPlane {
    /// Height of the plane above the origin, metres (its translation along Z).
    pub height: f64,
    /// Penalty normal stiffness, N per metre of penetration (`sim:contactStiffness`).
    pub stiffness: f64,
    /// Penalty normal damping, N per metre per second (`sim:contactDamping`).
    pub normal_damping: f64,
    /// Coulomb friction coefficient (`physics:dynamicFriction`).
    pub friction: f64,
}

/// The tags a scene prim can carry, in its `sim:tags` token array.
///
/// These tags are the same in every scene and are recognised by the importer
/// wherever the prim sits in the stage. A robot is recognised by its physics
/// (`physics:mass`, joints), not by a tag. A prim tagged `environment` and
/// `collider` is simulated as a static obstacle; `environment` alone is visual
/// only; any other tag is preserved by the file and ignored here.
pub const TAG_ENVIRONMENT: &str = "environment";
/// See [`TAG_ENVIRONMENT`].
pub const TAG_COLLIDER: &str = "collider";

/// The static colliders of a scene, read from its `environment` + `collider`
/// tagged prims.
#[derive(Clone, Debug, PartialEq)]
pub struct EnvironmentScene {
    /// Infinite planes with a Z normal, one per tagged `Plane`.
    pub planes: Vec<GroundPlane>,
    /// Tagged colliders of a shape this crate cannot simulate yet, by prim path.
    pub unsupported: Vec<String>,
    /// Prims tagged `environment` but not `collider`: visual only.
    pub visual_only: usize,
}

fn tags_of(prim: &Prim) -> Vec<String> {
    attr(prim, "sim:tags")
        .and_then(|v| match v {
            Value::Array(items) => Some(
                items
                    .iter()
                    .filter_map(|t| t.as_str().map(str::to_owned))
                    .collect(),
            ),
            _ => None,
        })
        .unwrap_or_default()
}

fn walk_environment(prim: &Prim, out: &mut EnvironmentScene) -> Result<(), UsdImportError> {
    let tags = tags_of(prim);
    let environment = tags.iter().any(|t| t == TAG_ENVIRONMENT);
    let collider = tags.iter().any(|t| t == TAG_COLLIDER);
    if environment && collider {
        match prim.type_name.as_deref() {
            Some("Plane") => {
                let axis = attr(prim, "axis").and_then(Value::as_str).unwrap_or("Z");
                if axis != "Z" {
                    return Err(UsdImportError::Unsupported {
                        construct: format!("plane axis {axis}"),
                        path: prim.path.clone(),
                    });
                }
                let (pose, _scale) = local_transform(prim)?;
                if pose.rotation != quat_xyzw(identity_xyzw()) {
                    return Err(UsdImportError::Unsupported {
                        construct: "rotated plane".to_owned(),
                        path: prim.path.clone(),
                    });
                }
                out.planes.push(GroundPlane {
                    height: pose.translation.z,
                    stiffness: required_f64(prim, "sim:contactStiffness")?,
                    normal_damping: required_f64(prim, "sim:contactDamping")?,
                    friction: required_f64(prim, "physics:dynamicFriction")?,
                });
            }
            _ => out.unsupported.push(prim.path.clone()),
        }
    } else if environment {
        out.visual_only += 1;
    }
    for child in &prim.children {
        walk_environment(child, out)?;
    }
    Ok(())
}

/// Reads every environment collider of a scene layer, wherever it sits in the
/// stage.
///
/// # Errors
///
/// Returns an error if the layer cannot be composed, or a tagged plane has a
/// non-Z axis, a rotation, or a missing contact parameter.
pub fn import_environment(scene_layer: &Path) -> Result<EnvironmentScene, UsdImportError> {
    let stage = Stage::compose(scene_layer)?;
    let mut out = EnvironmentScene {
        planes: Vec::new(),
        unsupported: Vec::new(),
        visual_only: 0,
    };
    for prim in &stage.prims {
        walk_environment(prim, &mut out)?;
    }
    Ok(out)
}

/// The profile with its root attached to a massless `world` link through a
/// free joint at the origin, as [`crate::fixtures::unitree_g1_29dof_floating_base`]
/// builds it. The free joint is first in the joint list.
///
/// # Errors
///
/// Returns the profile's own validation error.
pub fn with_floating_base(mut profile: RobotProfile) -> Result<RobotProfile, ProfileError> {
    let world_link = LinkId::new(profile.links.len() as u32);
    let floating_joint = JointId::new(profile.joints.len() as u32);
    let old_root = profile.root_link;
    profile.links.push(LinkSpec {
        id: world_link,
        name: Name::new("world").expect("valid literal"),
        mass: MassProperties::MASSLESS,
        collision: Vec::new(),
    });
    profile.joints.insert(
        0,
        JointSpec {
            id: floating_joint,
            name: Name::new("floating_base").expect("valid literal"),
            kind: JointKind::Free,
            parent: world_link,
            child: old_root,
            origin: RigidPose::IDENTITY,
            axis: Vec3::ZERO,
            limits: JointLimits::unbounded(RadiansPerSecond(1000.0), NewtonMetres(0.0)),
            sign: 1.0,
            zero_offset: 0.0,
        },
    );
    profile.root_link = world_link;
    profile.validate()?;
    Ok(profile)
}

/// The mass of a link as the USD states it, for callers that compare sources.
#[must_use]
pub fn link_mass(profile: &RobotProfile, name: &str) -> Option<f64> {
    profile
        .links
        .iter()
        .find(|l| l.name.as_str() == name)
        .map(|l| l.mass.mass.value())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn principal_inertia_with_identity_axes_is_the_diagonal() {
        let t = tensor_from_principal(Quat::IDENTITY, [1.0, 2.0, 3.0]);
        assert_eq!((t.ixx, t.iyy, t.izz), (1.0, 2.0, 3.0));
        assert_eq!((t.ixy, t.ixz, t.iyz), (0.0, 0.0, 0.0));
    }

    #[test]
    fn a_quarter_turn_about_z_swaps_the_principal_moments_of_x_and_y() {
        let q = Quat {
            w: core::f64::consts::FRAC_1_SQRT_2,
            x: 0.0,
            y: 0.0,
            z: core::f64::consts::FRAC_1_SQRT_2,
        };
        let t = tensor_from_principal(q, [1.0, 2.0, 3.0]);
        assert!((t.ixx - 2.0).abs() < 1e-12, "{t:?}");
        assert!((t.iyy - 1.0).abs() < 1e-12, "{t:?}");
        assert!((t.izz - 3.0).abs() < 1e-12, "{t:?}");
    }

    #[test]
    fn quaternion_values_are_read_as_x_y_z_w() {
        let q = quat_xyzw([0.0, 0.0, 0.5, 0.866]);
        assert_eq!((q.x, q.y, q.z, q.w), (0.0, 0.0, 0.5, 0.866));
    }
}

#[cfg(test)]
mod g1 {
    use super::*;
    use crate::fixtures;

    fn layer() -> &'static Path {
        Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../assets/robots/unitree_g1_usd/g1_29dof_rev_1_0.usd"
        ))
    }

    #[test]
    fn the_official_g1_layer_imports_with_the_measured_counts() {
        // Measured on 2026-10-30 from the vendored layer (see
        // assets/robots/unitree_g1_usd/PROVENANCE.md).
        let (profile, report) = import_fixed_base(layer()).unwrap();
        assert_eq!(
            report,
            ImportReport {
                links: 30,
                joints: 29,
                collision_spheres: 10,
                collision_boxes: 2,
                collision_cylinders: 6,
                collision_meshes: 15,
                visual_meshes: 35,
                // Measured 2026-11-01: the 15 mesh colliders reduce from a
                // median of 19116 raw vertices each to 27061 hull vertices in
                // total, about a tenfold reduction, with none degenerate.
                hull_vertices: 27_061,
                degenerate_hulls: 0,
            }
        );
        assert_eq!(profile.links.len(), 30);
        assert_eq!(profile.actuators.len(), 29);
        assert_eq!(profile.root_link, profile.links[0].id);
        assert_eq!(profile.links[0].name.as_str(), "pelvis");
    }

    #[test]
    fn the_pelvis_mesh_collider_becomes_a_convex_hull() {
        // Appendix D M-27: the pelvis used to get an axis-aligned bounding box
        // fitted to its collision mesh, because the narrow phase had no mesh
        // support. A bounding box is not the shape -- it strictly encloses it --
        // so the proxy is gone and the mesh is reduced to its own convex hull
        // instead.
        let (profile, _) = import_fixed_base(layer()).unwrap();
        let pelvis = profile
            .links
            .iter()
            .find(|l| l.name.as_str() == "pelvis")
            .unwrap();
        assert!(
            !pelvis
                .collision
                .iter()
                .any(|c| matches!(c.geometry, CollisionGeometry::Box { .. })),
            "the fabricated bounding-box proxy must be gone"
        );
        let hull = pelvis
            .collision
            .iter()
            .find_map(|c| match &c.geometry {
                CollisionGeometry::ConvexHull { points, source } => Some((points, source)),
                _ => None,
            })
            .expect("the pelvis mesh is reduced to a hull");
        assert!(hull.0.len() >= 4, "a hull needs a volume");
        assert!(
            hull.1.contains("pelvis"),
            "the hull records the mesh it came from: {}",
            hull.1
        );
        // The hull is a real reduction, but a modest one, and the number is
        // worth pinning rather than bounding loosely. Measured 2026-11-01: the
        // pelvis collision mesh carries about 19000 vertices and its hull keeps
        // 5583. A finely tessellated convex shell genuinely has most of its
        // vertices on its hull -- what the reduction removes is the concave
        // interior of the shell, not surface detail.
        //
        // The cost that leaves is real: a support query is `argmax` over those
        // 5583 points. The example answers it in `mjc_hillclimbSupport` by
        // walking a vertex adjacency graph instead of scanning, above a
        // ten-vertex threshold, which is the next piece of work this owns
        // (`specs/07-collision-pipeline.md`).
        assert_eq!(
            hull.0.len(),
            5583,
            "the pelvis hull's vertex count changed; if that is intended, \
             re-measure rather than widening the bound"
        );
        // And it lies within the mesh's own extent in z, which the old proxy
        // test measured as about -0.152 to -0.028 in the link frame.
        let zs: Vec<f64> = hull.0.iter().map(|p| p.z).collect();
        let lo = zs.iter().cloned().fold(f64::INFINITY, f64::min);
        let hi = zs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        assert!(lo > -0.25 && hi < 0.10, "hull z span {lo} to {hi}");
    }

    #[test]
    fn masses_and_centres_of_mass_are_the_stated_values() {
        let (profile, _) = import_fixed_base(layer()).unwrap();
        let pelvis = profile
            .links
            .iter()
            .find(|l| l.name.as_str() == "pelvis")
            .unwrap();
        assert!(
            (pelvis.mass.mass.value() - 3.814).abs() < 1e-3,
            "{:?}",
            pelvis.mass
        );
        let hip = profile
            .links
            .iter()
            .find(|l| l.name.as_str() == "left_hip_pitch_link")
            .unwrap();
        assert!((hip.mass.mass.value() - 1.35).abs() < 1e-6);
    }

    #[test]
    fn joint_limits_and_effort_agree_with_the_urdf_of_the_same_revision() {
        let usd = fixtures::unitree_g1_29dof_usd().unwrap();
        let urdf = fixtures::unitree_g1_29dof().unwrap();
        let actuated = |p: &RobotProfile| -> Vec<String> {
            p.joints
                .iter()
                .filter(|j| j.kind.is_actuated())
                .map(|j| j.name.to_string())
                .collect()
        };
        let (from_usd, from_urdf) = (actuated(&usd), actuated(&urdf));
        // A-40 compares two descriptions of one robot, so a joint named by
        // only one of them is a disagreement to report by name, not a
        // comparison to skip: the previous one-sided loop passed a joint that
        // only the URDF declared without ever looking at it.
        let only_in_usd: Vec<&String> = from_usd
            .iter()
            .filter(|n| !from_urdf.contains(*n))
            .collect();
        let only_in_urdf: Vec<&String> = from_urdf
            .iter()
            .filter(|n| !from_usd.contains(*n))
            .collect();
        assert!(
            only_in_usd.is_empty() && only_in_urdf.is_empty(),
            "actuated joints differ: only in the USD {only_in_usd:?}, \
             only in the URDF {only_in_urdf:?}"
        );
        assert_eq!(
            from_usd.len(),
            29,
            "the 29-DOF revision declares 29 actuated joints"
        );
        // The worst difference of each quantity is printed with the joint it
        // came from, as the zero-pose comparison prints `WORST_FK`: row A-40
        // closes on a recorded worst case, and a number nobody can read in the
        // test output is a number that gets quoted wrong later.
        let mut worst_position: (f64, String) = (0.0, String::new());
        let mut worst_effort: (f64, String) = (0.0, String::new());
        let mut worst_velocity: (f64, String) = (0.0, String::new());
        for name in &from_usd {
            let joint = usd
                .joint_by_name(name)
                .expect("just enumerated from the USD");
            let reference = urdf.joint_by_name(name).expect("the name sets agree");
            let a = joint
                .limits
                .position
                .unwrap_or_else(|| panic!("the USD states no position limits for {name}"));
            let b = reference
                .limits
                .position
                .unwrap_or_else(|| panic!("the URDF states no position limits for {name}"));
            for d in [
                (a.lo.value() - b.lo.value()).abs(),
                (a.hi.value() - b.hi.value()).abs(),
            ] {
                if d > worst_position.0 {
                    worst_position = (d, name.clone());
                }
            }
            let d = (joint.limits.effort.value() - reference.limits.effort.value()).abs();
            if d > worst_effort.0 {
                worst_effort = (d, name.clone());
            }
            let d = (joint.limits.velocity.value() - reference.limits.velocity.value()).abs();
            if d > worst_velocity.0 {
                worst_velocity = (d, name.clone());
            }
        }
        println!("WORST_POSITION_LIMIT {worst_position:?}");
        println!("WORST_EFFORT_LIMIT {worst_effort:?}");
        println!("WORST_VELOCITY_LIMIT {worst_velocity:?}");
        // SPECS.md Section 7.1 states the position-limit tolerance as 1e-5 rad
        // and Section 14 row A-40 requires that number; the assert states it
        // rather than the 1e-4 rad it asserted before, which was ten times
        // looser than the clause it stood for. Measured 2026-11-29 over all 29
        // actuated joints, both ends of each limit: the worst difference is
        // 3.24193288214758e-7 rad at `left_hip_roll_joint`, about 31 times
        // inside the stated tolerance and consistent with the layer storing
        // the limit as single-precision degrees.
        assert!(
            worst_position.0 < 1e-5,
            "largest position-limit difference {worst_position:?}"
        );
        // §7.1 states 1e-3 N m; this assert is deliberately tighter, because
        // the two descriptions agree on effort exactly — the worst difference
        // is 0 N m, measured 2026-11-29 — and a test stricter than its clause
        // still establishes the clause.
        assert!(
            worst_effort.0 < 1e-9,
            "largest effort-limit difference {worst_effort:?}"
        );
        // §7.1 states the velocity-limit tolerance as 1e-4 rad s⁻¹ and row
        // A-40 requires it; the assert was 1e-3 rad s⁻¹, ten times looser.
        // Measured 2026-11-29: the worst difference is 1.7569991221932924e-6
        // rad s⁻¹ at `left_hip_pitch_joint`, about 57 times inside the
        // tolerance.
        assert!(
            worst_velocity.0 < 1e-4,
            "largest velocity-limit difference {worst_velocity:?}"
        );

        // The joints with no limits to compare are accounted for too, so that
        // no joint in either model goes unexamined: the USD layer declares no
        // fixed joint at all, and the URDF's nine are exactly the fixed
        // attachments of the nine links the layer merged into their parent
        // bodies (see `zero_pose_link_positions_...`).
        let unactuated = |p: &RobotProfile| -> Vec<String> {
            let mut names: Vec<String> = p
                .joints
                .iter()
                .filter(|j| !j.kind.is_actuated())
                .map(|j| j.name.to_string())
                .collect();
            names.sort();
            names
        };
        assert!(
            unactuated(&usd).is_empty(),
            "the USD layer gained an unactuated joint: {:?}",
            unactuated(&usd)
        );
        assert_eq!(
            unactuated(&urdf),
            vec![
                "d435_joint",
                "head_joint",
                "imu_in_pelvis_joint",
                "imu_in_torso_joint",
                "left_hand_palm_joint",
                "logo_joint",
                "mid360_joint",
                "pelvis_contour_joint",
                "right_hand_palm_joint",
            ]
        );
        assert_eq!((usd.joints.len(), urdf.joints.len()), (29, 38));
    }

    #[test]
    fn the_drive_gains_come_from_the_usd_drives_converted_to_radians() {
        // The layer states `left_hip_pitch_joint`'s drive as
        // `stiffness = 24.844929` and `damping = 0.009937972`, and its limits
        // as -144.99841 to 165.00038 with `maxJointVelocity = 1833.4648`.
        // Those limits and that velocity are only sensible as degrees, which is
        // why they are converted; a gain stated per degree is therefore
        // `180/pi` times *smaller* than the same gain per radian, and converts
        // the other way.
        //
        // The numbers are written as the raw attribute times the conversion
        // rather than as constants, so the test states the claim it is making.
        let profile = fixtures::unitree_g1_29dof_usd().unwrap();
        let hip = profile
            .actuators
            .iter()
            .find(|a| a.name.as_str() == "left_hip_pitch_joint")
            .unwrap();
        let gains = hip.gains.expect("USD drives state gains");
        let per_radian = 180.0 / core::f64::consts::PI;
        assert!(
            (gains.kp - 24.844_929 * per_radian).abs() < 1e-3,
            "stiffness {} should be 24.844929 N m per degree in N m per radian",
            gains.kp
        );
        assert!(
            (gains.kd - 0.009_937_972 * per_radian).abs() < 1e-6,
            "damping {} should be 0.009937972 N m s per degree in N m s per radian",
            gains.kd
        );
        // Sanity on the magnitude: a degree of error should give back the
        // attribute's own number in newton metres.
        assert!(
            (gains.kp.to_radians() - 24.844_929).abs() < 1e-4,
            "one degree of error should give 24.84 N m"
        );
        // `maxForce` is a torque, not a gain, so it is not converted.
        let joint = profile
            .joints
            .iter()
            .find(|j| j.id == hip.joint)
            .expect("the actuator names a joint");
        assert!((joint.limits.effort.value() - 88.0).abs() < 1e-9);
    }

    #[test]
    fn the_collision_shapes_are_captured_with_their_primitive_types() {
        let profile = fixtures::unitree_g1_29dof_usd().unwrap();
        let ankle_spheres: usize = profile
            .links
            .iter()
            .filter(|l| l.name.as_str().ends_with("ankle_roll_link"))
            .map(|l| {
                l.collision
                    .iter()
                    .filter(|c| matches!(c.geometry, CollisionGeometry::Sphere { .. }))
                    .count()
            })
            .sum();
        assert_eq!(ankle_spheres, 10, "five spheres per ankle in the USD");
        // Every box in the profile is a box the layer declares: the two
        // fabricated proxies are gone (Appendix D M-27).
        let boxes = profile
            .links
            .iter()
            .flat_map(|l| l.collision.iter())
            .filter(|c| matches!(c.geometry, CollisionGeometry::Box { .. }))
            .count();
        assert_eq!(boxes, 2, "one foot box per ankle");
    }

    #[test]
    fn the_floating_variant_validates_and_still_refuses_activation() {
        let profile = fixtures::unitree_g1_29dof_usd_floating_base().unwrap();
        assert_eq!(profile.dof(), 35);
        assert_eq!(profile.joints[0].kind, JointKind::Free);
        // No extensions are declared, so the e-stop gate is the refusal.
        let err = profile.activate(&[]).unwrap_err();
        assert!(matches!(err, ProfileError::NoIndependentEstop), "{err:?}");
    }

    #[test]
    fn zero_pose_link_positions_agree_with_the_urdf_relative_to_the_pelvis() {
        let usd = fixtures::unitree_g1_29dof_usd().unwrap();
        let urdf = fixtures::unitree_g1_29dof().unwrap();
        let positions = |p: &RobotProfile| -> std::collections::BTreeMap<String, [f64; 3]> {
            let q = vec![0.0; p.actuated_joints().count()];
            let poses = crate::kinematics::forward_kinematics(p, &q).unwrap();
            let base = poses.as_slice()[p
                .links
                .iter()
                .position(|l| l.name.as_str() == "pelvis")
                .unwrap()]
            .translation;
            p.links
                .iter()
                .enumerate()
                .map(|(i, l)| {
                    let t = poses.as_slice()[i].translation;
                    (
                        l.name.to_string(),
                        [t.x - base.x, t.y - base.y, t.z - base.z],
                    )
                })
                .collect()
        };
        let (a, b) = (positions(&usd), positions(&urdf));
        // Both directions, by name. The previous `if let Some(got)` compared
        // only the names the USD happens to share with the URDF, so a link in
        // one model and not the other was skipped in silence -- and nine of
        // them were. The two descriptions genuinely declare different link
        // sets: the URDF names 39 links, the vendored USD layer carries 30
        // rigid bodies, and the nine it does not carry are each attached in
        // the URDF by a *fixed* joint (two IMU frames, the RealSense and
        // Livox sensor frames, the head, the logo, the pelvis contour shell
        // and the two rubber hands). They are absent from the layer -- the
        // exporter merged each into its parent body -- not dropped by this
        // importer. So every name must be accounted for: a USD link the URDF
        // does not name is a failure, and a URDF link the USD does not name
        // is a failure unless it is one of these nine, each of which the
        // assert below re-derives as fixed-jointed, so no actuated link can
        // ever hide in this list.
        const MERGED_INTO_PARENT: [&str; 9] = [
            "d435_link",
            "head_link",
            "imu_in_pelvis",
            "imu_in_torso",
            "left_rubber_hand",
            "logo_link",
            "mid360_link",
            "pelvis_contour_link",
            "right_rubber_hand",
        ];
        let only_in_usd: Vec<&String> = a.keys().filter(|n| !b.contains_key(*n)).collect();
        assert!(
            only_in_usd.is_empty(),
            "the USD declares links the URDF does not name: {only_in_usd:?}"
        );
        let unaccounted: Vec<&String> = b
            .keys()
            .filter(|n| !a.contains_key(*n) && !MERGED_INTO_PARENT.contains(&n.as_str()))
            .collect();
        assert!(
            unaccounted.is_empty(),
            "the URDF declares links the USD does not name and nothing accounts for: \
             {unaccounted:?}"
        );
        for name in MERGED_INTO_PARENT {
            assert!(
                !a.contains_key(name),
                "{name} is in the USD import now; take it out of the merged list \
                 and compare it like any other link"
            );
            let link = urdf
                .links
                .iter()
                .find(|l| l.name.as_str() == name)
                .unwrap_or_else(|| panic!("the URDF no longer declares {name}"));
            let joint = urdf
                .parent_joint_of(link.id)
                .unwrap_or_else(|| panic!("{name} has no parent joint in the URDF"));
            assert_eq!(
                joint.kind,
                JointKind::Fixed,
                "{name} is {:?} in the URDF, not a fixed attachment: a link with a \
                 degree of freedom may not be excused as merged",
                joint.kind
            );
        }
        assert_eq!(a.len(), 30, "the USD layer's rigid bodies");
        assert_eq!(b.len(), 39, "the URDF's links");
        let mut worst: (f64, String) = (0.0, String::new());
        // Every link the USD declares, which the checks above showed the URDF
        // also declares.
        for (name, got) in &a {
            let expected = b.get(name).expect("every USD link is named by the URDF");
            for axis in 0..3 {
                let d = (got[axis] - expected[axis]).abs();
                if d > worst.0 {
                    worst = (d, name.clone());
                }
            }
        }
        println!("WORST_FK {worst:?}");
        // SPECS.md Section 14 row A-40 states the tolerance as 1e-6 m, and the
        // assert now states that number rather than a looser one. Measured
        // 2026-11-29 over all 30 links: the worst single-axis difference is
        // 1.481766681576957e-8 m at `left_wrist_yaw_link`, about 67 times
        // inside the row. The residual's size is consistent with the layer
        // storing joint frames in single precision (a relative 1e-7 over the
        // wrist's distance from the pelvis) rather than with the two models
        // disagreeing about the kinematics.
        assert!(worst.0 < 1e-6, "largest zero-pose difference {worst:?}");
    }

    #[test]
    fn the_omniverse_only_shaders_are_warnings_and_do_not_stop_the_import() {
        let (_profile, _report, warnings) = import_fixed_base_with_warnings(layer()).unwrap();
        // Four MDL material shaders, all sourced from OmniPBR.mdl (measured
        // 2026-10-30). Each is a warning, not an error.
        assert_eq!(warnings.len(), 4, "{warnings:?}");
        assert!(warnings.iter().all(|w| w.message.contains("OmniPBR.mdl")));
        assert!(warnings.iter().all(|w| w
            .message
            .contains("Geometry, joints and physics are unaffected")));
    }

    #[test]
    fn the_scene_ground_is_read_from_its_environment_collider() {
        let scene = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../assets/scenes/g1_ground.usda"
        ));
        let env = import_environment(scene).unwrap();
        assert_eq!(env.planes.len(), 1);
        let ground = env.planes[0];
        assert_eq!(ground.height, 0.0);
        assert_eq!(ground.stiffness, 20_000.0);
        assert_eq!(ground.normal_damping, 200.0);
        assert!((ground.friction - 0.8).abs() < 1e-6);
        assert!(env.unsupported.is_empty());
    }

    #[test]
    fn the_robot_layer_alone_has_no_environment() {
        let env = import_environment(layer()).unwrap();
        assert!(env.planes.is_empty());
        assert!(env.unsupported.is_empty());
    }

    #[test]
    fn the_tags_select_colliders_in_any_scene_and_ignore_the_rest() {
        let scene = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../assets/scenes/examples/tagging_example.usda"
        ));
        let env = import_environment(scene).unwrap();
        // One tagged plane is simulated, at its own height.
        assert_eq!(env.planes.len(), 1);
        assert!((env.planes[0].height - 0.25).abs() < 1e-12);
        // A tagged box is a collider this crate cannot simulate yet: named, not dropped.
        assert_eq!(env.unsupported, vec!["/scene/tagged_box".to_owned()]);
        // A prim tagged environment only is visual.
        assert_eq!(env.visual_only, 1);
    }

    #[test]
    fn a_missing_layer_is_an_error_not_an_empty_robot() {
        let err = import_fixed_base(Path::new("/nonexistent/g1.usd")).unwrap_err();
        assert!(matches!(err, UsdImportError::Usd(_)));
    }

    fn two_g1_scene() -> &'static Path {
        Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../assets/scenes/examples/two_g1_bout.usda"
        ))
    }

    #[test]
    fn the_g1_layer_reports_one_articulation_root_and_it_is_the_default_prim() {
        let roots = articulation_roots(layer()).unwrap();
        assert_eq!(roots.len(), 1, "{roots:?}");
        let r = &roots[0];
        assert_eq!(r.path, "/g1_29dof_rev_1_0");
        assert!(r.is_default_prim);
        // The same counts the import reports, from the same stage.
        assert_eq!((r.links, r.joints), (30, 29));
    }

    #[test]
    fn importing_the_default_prim_by_path_is_the_same_import() {
        let (by_default, _) = import_fixed_base(layer()).unwrap();
        let (by_path, _) = import_fixed_base_at(layer(), "/g1_29dof_rev_1_0").unwrap();
        assert_eq!(by_default, by_path);
        // The leading slash is optional.
        let (bare, _) = import_fixed_base_at(layer(), "g1_29dof_rev_1_0").unwrap();
        assert_eq!(by_default, bare);
    }

    #[test]
    fn an_unknown_prim_path_is_refused_by_name() {
        let err = import_fixed_base_at(layer(), "/not_a_robot").unwrap_err();
        assert!(
            matches!(
                &err,
                UsdImportError::Missing { path, what }
                    if path == "/not_a_robot" && *what == "the named prim"
            ),
            "{err}"
        );
    }

    #[test]
    fn a_scene_sublayering_the_robot_discovers_it_and_not_the_ground() {
        let scene = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../assets/scenes/g1_ground.usda"
        ));
        let roots = articulation_roots(scene).unwrap();
        assert_eq!(roots.len(), 1, "{roots:?}");
        assert_eq!(roots[0].path, "/g1_29dof_rev_1_0");
        // `/ground` carries no mass-bearing child, so it is not an
        // articulation; robots are recognised by their physics, not by tags.
    }

    #[test]
    fn a_two_entity_scene_discovers_both_and_imports_each_by_path() {
        // SPECS.md Section 9.8.1 items 1 and 2: two entities referencing the
        // unmodified vendored layer, each at its own prim path, must import to
        // profiles identical up to identity and placement.
        let roots = articulation_roots(two_g1_scene()).unwrap();
        let paths: Vec<&str> = roots.iter().map(|r| r.path.as_str()).collect();
        assert_eq!(paths, vec!["/scene/red", "/scene/blue"], "{roots:?}");
        assert!(roots.iter().all(|r| (r.links, r.joints) == (30, 29)));
        assert!(roots.iter().all(|r| !r.is_default_prim));

        let (red, red_report) = import_fixed_base_at(two_g1_scene(), "/scene/red").unwrap();
        let (blue, blue_report) = import_fixed_base_at(two_g1_scene(), "/scene/blue").unwrap();
        assert_eq!(red_report, blue_report);
        assert_eq!((red.links.len(), red.joints.len(), red.dof()), (30, 29, 29));

        // Identical bodies. The *only* difference between the two profiles is
        // identity: a hull's `source` is its mesh prim's path, so red's hulls
        // name `/scene/red/...` and blue's `/scene/blue/...`. Everything with
        // physical meaning — masses, inertias, joint origins, axes, limits,
        // actuators and every hull vertex — is equal, which is what Section
        // 9.8.1 item 2 requires of two entities from one source layer.
        let strip = |p: &RobotProfile, prefix: &str| {
            let mut p = p.clone();
            for link in &mut p.links {
                for shape in &mut link.collision {
                    if let CollisionGeometry::ConvexHull { source, .. } = &mut shape.geometry {
                        *source = source.trim_start_matches(prefix).to_owned();
                    }
                }
            }
            p
        };
        assert_ne!(red, blue, "the hull sources carry each entity's own path");
        assert_eq!(strip(&red, "/scene/red"), strip(&blue, "/scene/blue"));

        // And the same body as the robot imported from its own layer: the
        // reference composes the body, and the scene supplies only a
        // placement, which the profile does not carry at all (step 13 section
        // 13.1 item 3 applies a placement at state construction, not at
        // import). Note blue is yawed in the scene and red is not, and their
        // profiles still agree — a profile that depended on its placement
        // would fail here.
        let (alone, alone_report) = import_fixed_base(layer()).unwrap();
        assert_eq!(alone_report, red_report);
        assert_eq!(alone.joints, red.joints);
        assert_eq!(alone.actuators, red.actuators);
        assert_eq!(
            strip(&alone, "/g1_29dof_rev_1_0").links,
            strip(&red, "/scene/red").links
        );
    }
}
