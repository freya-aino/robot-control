//! Writes a recorded robot run as a USDA layer with time samples (ADR 0015).
//!
//! The layer is an ordinary OpenUSD text file. Each link is a flat `Xform`
//! under `/replay/links` whose world pose is time-sampled per frame; its
//! collision and primitive shapes are children with static local poses, so a
//! viewer moves them with the link. Each joint is an `Xform` under
//! `/replay/joints` carrying the UsdPhysics state attributes
//! (`state:angular:physics:position` in degrees, `state:angular:physics:velocity`
//! in degrees per second) and the custom `robot:appliedTorque` in N·m. Time codes
//! are frame indices, and `timeCodesPerSecond` is the frame rate.
//!
//! A run with more than one entity is written as [`ReplayTracks::Entities`]:
//! one `def Xform "{entity}"` under `/replay` per entity, each with its own
//! `links` and `joints` scopes and its own time samples, which is what
//! `SPECS.md` Section 9.8.1 item 7 and `robot-sim`'s `specs/13-multi-entity-worlds.md`
//! Section 13.1 item 2 require. Two entities instanced from one source layer have
//! the same link names, so the flat layout would emit the same prim twice;
//! [`ReplayTracks::Flat`] is therefore the one-entity, entity-less layout and
//! writes exactly the bytes it wrote before the entity dimension existed.
//! A duplicate entity name, or a duplicate link or joint name inside one
//! entity, is refused by name rather than written as one prim.
//!
//! Quaternions are written in USD text order, `(w, x, y, z)`. The reader in this
//! crate stores them as `(x, y, z, w)`; the two conventions are not interchanged.

use core::fmt::Write as _;

/// The geometry of one shape, in the frame of its link.
#[derive(Clone, Debug, PartialEq)]
pub enum ReplayShapeKind {
    /// A sphere of this radius (metres).
    Sphere {
        /// Radius in metres.
        radius: f64,
    },
    /// A box with these full edge lengths (metres).
    Cube {
        /// Full edge lengths along the shape's axes.
        extents: [f64; 3],
    },
    /// A cylinder along Z with this radius and height (metres).
    Cylinder {
        /// Radius in metres.
        radius: f64,
        /// Full height in metres.
        height: f64,
    },
    /// A reference to a mesh prim of the source asset; no geometry is written.
    MeshReference {
        /// The source prim path.
        path: String,
    },
    /// A mesh written with its geometry, in the shape's frame.
    Mesh {
        /// Vertex positions, metres.
        points: Vec<[f64; 3]>,
        /// Vertices per face.
        face_vertex_counts: Vec<i32>,
        /// Vertex indices of the faces, flattened.
        face_vertex_indices: Vec<i32>,
    },
}

/// A shape attached to a link.
#[derive(Clone, Debug, PartialEq)]
pub struct ReplayShape {
    /// The prim name.
    pub name: String,
    /// What it is.
    pub kind: ReplayShapeKind,
    /// Translation in the link frame (metres).
    pub translation: [f64; 3],
    /// Orientation in the link frame, `(x, y, z, w)`.
    pub orientation: [f64; 4],
    /// `true` for a physics-only shape (`purpose = "guide"` in the source).
    pub physics_only: bool,
}

/// One link's world pose at every frame.
#[derive(Clone, Debug, PartialEq)]
pub struct ReplayLink {
    /// The prim name.
    pub name: String,
    /// World translation per frame (metres).
    pub translation: Vec<[f64; 3]>,
    /// World orientation per frame, `(x, y, z, w)`.
    pub orientation: Vec<[f64; 4]>,
    /// Shapes attached to the link.
    pub shapes: Vec<ReplayShape>,
}

/// One joint's state and torque at every frame.
#[derive(Clone, Debug, PartialEq)]
pub struct ReplayJoint {
    /// The prim name.
    pub name: String,
    /// Joint position per frame, radians.
    pub position: Vec<f64>,
    /// Joint velocity per frame, radians per second.
    pub velocity: Vec<f64>,
    /// Applied torque per frame, N·m.
    pub applied_torque: Vec<f64>,
    /// Position within the joint's range per frame, `0` at the lower limit and
    /// `1` at the upper; `None` for a joint without limits.
    pub limit_fraction: Option<Vec<f64>>,
    /// Hard-limit constraint torque per frame, N·m; zero where no limit acted.
    pub limit_torque: Vec<f64>,
}

/// A joint is in proximity to a limit when its fraction of range is at or below
/// this value, or at or above [`PROXIMITY_UPPER`] (SPECS 9.1: the outer 5 % of
/// each end of the range).
pub const PROXIMITY_LOWER: f64 = 0.05;
/// The upper proximity bound; see [`PROXIMITY_LOWER`].
pub const PROXIMITY_UPPER: f64 = 0.95;

/// One entity's tracks, written as its own prim under `/replay`
/// (`SPECS.md` 9.8.1 item 7, `specs/13-multi-entity-worlds.md` 13.1 item 2).
#[derive(Clone, Debug, PartialEq)]
pub struct ReplayEntity {
    /// The prim name, which is the entity name of the scene declaration. Two
    /// entities of one replay may not share it.
    pub name: String,
    /// Links of this entity, in a fixed order. Two entities instanced from one
    /// source layer carry the same link names, which is correct: they are
    /// separate prims under separate entity prims.
    pub links: Vec<ReplayLink>,
    /// Joints of this entity, in a fixed order.
    pub joints: Vec<ReplayJoint>,
}

/// How a replay's link and joint tracks are grouped into prims.
///
/// The two forms are the one-entity and the many-entity layout. They are a
/// single enum rather than two optional field pairs so that a replay cannot
/// declare both at once.
#[derive(Clone, Debug, PartialEq)]
pub enum ReplayTracks {
    /// One entity, unnamed, written flat under `/replay/links` and
    /// `/replay/joints`. This is the layout of ADR 0015, byte for byte.
    Flat {
        /// Links, in a fixed order.
        links: Vec<ReplayLink>,
        /// Joints, in a fixed order.
        joints: Vec<ReplayJoint>,
    },
    /// One named entity per prim under `/replay`, in a fixed order.
    Entities(Vec<ReplayEntity>),
}

impl ReplayTracks {
    /// The entity prims and their tracks, with the flat layout seen as one
    /// unnamed entity. Iteration order is the written order.
    fn groups(&self) -> Vec<(Option<&str>, &[ReplayLink], &[ReplayJoint])> {
        match self {
            Self::Flat { links, joints } => vec![(None, links.as_slice(), joints.as_slice())],
            Self::Entities(entities) => entities
                .iter()
                .map(|e| {
                    (
                        Some(e.name.as_str()),
                        e.links.as_slice(),
                        e.joints.as_slice(),
                    )
                })
                .collect(),
        }
    }
}

/// A recorded run.
#[derive(Clone, Debug, PartialEq)]
pub struct Replay {
    /// Frames per second of simulated time.
    pub frames_per_second: f64,
    /// The run's tracks, flat or grouped by entity.
    pub tracks: ReplayTracks,
    /// The ground collider of the scene the run used, if any.
    pub ground: Option<ReplayGround>,
}

/// The ground collider of a run, written as a `Plane` prim.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReplayGround {
    /// Height along Z, metres.
    pub height: f64,
    /// Penalty normal stiffness, N per metre.
    pub stiffness: f64,
    /// Penalty normal damping, N per metre per second.
    pub normal_damping: f64,
    /// Coulomb friction coefficient.
    pub friction: f64,
}

/// Why a replay could not be written.
#[derive(Debug, Clone, PartialEq)]
pub enum ReplayError {
    /// A value was NaN or infinite, which USD cannot store.
    NotFinite {
        /// What the value belongs to.
        what: String,
    },
    /// Two tracks have different numbers of frames.
    FrameCount {
        /// The track name.
        track: String,
        /// Frames the replay has.
        expected: usize,
        /// Frames the track has.
        found: usize,
    },
    /// Two entities of the replay carry the same name, so they would compose
    /// into one prim instead of two entities.
    DuplicateEntity {
        /// The name both entities carry.
        name: String,
    },
    /// Two links or two joints of one entity carry the same name, so the
    /// writer would emit the same prim definition twice.
    DuplicateTrack {
        /// The entity that holds both, or `None` for the flat layout.
        entity: Option<String>,
        /// `"link"` or `"joint"`.
        kind: &'static str,
        /// The name both tracks carry.
        name: String,
    },
}

impl core::fmt::Display for ReplayError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NotFinite { what } => {
                write!(f, "{what} is not finite and cannot be stored in USD")
            }
            Self::FrameCount {
                track,
                expected,
                found,
            } => write!(
                f,
                "track {track} has {found} frames, the replay has {expected}"
            ),
            Self::DuplicateEntity { name } => {
                write!(f, "two entities of the replay are both named {name}")
            }
            Self::DuplicateTrack {
                entity: Some(entity),
                kind,
                name,
            } => write!(f, "entity {entity} has two {kind}s named {name}"),
            Self::DuplicateTrack {
                entity: None,
                kind,
                name,
            } => write!(f, "the replay has two {kind}s named {name}"),
        }
    }
}

impl core::error::Error for ReplayError {}

/// A finite number as USD text. Values below 1e-6 in magnitude use exponent
/// notation, which USD accepts, so that near-zero samples do not bloat the file.
fn number(value: f64) -> String {
    if value != 0.0 && value.abs() < 1e-6 {
        format!("{value:e}")
    } else {
        format!("{value}")
    }
}

fn finite(value: f64, what: impl FnOnce() -> String) -> Result<f64, ReplayError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(ReplayError::NotFinite { what: what() })
    }
}

fn vec3(v: [f64; 3], what: impl Fn() -> String) -> Result<String, ReplayError> {
    Ok(format!(
        "({}, {}, {})",
        number(finite(v[0], &what)?),
        number(finite(v[1], &what)?),
        number(finite(v[2], &what)?)
    ))
}

/// A quaternion in USD text order from storage order.
fn quat_text(q: [f64; 4], what: impl Fn() -> String) -> Result<String, ReplayError> {
    Ok(format!(
        "({}, {}, {}, {})",
        number(finite(q[3], &what)?),
        number(finite(q[0], &what)?),
        number(finite(q[1], &what)?),
        number(finite(q[2], &what)?)
    ))
}

/// The `timeSamples` block of one attribute.
fn samples(values: impl Iterator<Item = String>) -> String {
    let body: Vec<String> = values
        .enumerate()
        .map(|(frame, v)| format!("{frame}: {v}"))
        .collect();
    format!("{{ {} }}", body.join(", "))
}

fn check_frames(track: &str, expected: usize, found: usize) -> Result<(), ReplayError> {
    if expected == found {
        Ok(())
    } else {
        Err(ReplayError::FrameCount {
            track: track.to_owned(),
            expected,
            found,
        })
    }
}

fn write_shape(out: &mut String, indent: &str, shape: &ReplayShape) -> Result<(), ReplayError> {
    let what = || format!("shape {}", shape.name);
    let mut attrs = String::new();
    match &shape.kind {
        ReplayShapeKind::Sphere { radius } => {
            let _ = writeln!(
                attrs,
                "{indent}    double radius = {}",
                finite(*radius, what)?
            );
        }
        ReplayShapeKind::Cube { extents } => {
            let _ = writeln!(attrs, "{indent}    double size = 1");
            let _ = writeln!(
                attrs,
                "{indent}    double3 xformOp:scale = {}",
                vec3(*extents, what)?
            );
        }
        ReplayShapeKind::Cylinder { radius, height } => {
            let _ = writeln!(
                attrs,
                "{indent}    double radius = {}",
                finite(*radius, what)?
            );
            let _ = writeln!(
                attrs,
                "{indent}    double height = {}",
                finite(*height, what)?
            );
            let _ = writeln!(attrs, "{indent}    uniform token axis = \"Z\"");
        }
        ReplayShapeKind::MeshReference { .. } => {}
        ReplayShapeKind::Mesh {
            points,
            face_vertex_counts,
            face_vertex_indices,
        } => {
            let pts: Vec<String> = points
                .iter()
                .map(|p| vec3(*p, what))
                .collect::<Result<_, _>>()?;
            let _ = writeln!(attrs, "{indent}    point3f[] points = [{}]", pts.join(", "));
            let counts: Vec<String> = face_vertex_counts.iter().map(i32::to_string).collect();
            let _ = writeln!(
                attrs,
                "{indent}    int[] faceVertexCounts = [{}]",
                counts.join(", ")
            );
            let indices: Vec<String> = face_vertex_indices.iter().map(i32::to_string).collect();
            let _ = writeln!(
                attrs,
                "{indent}    int[] faceVertexIndices = [{}]",
                indices.join(", ")
            );
            let _ = writeln!(
                attrs,
                "{indent}    uniform token subdivisionScheme = \"none\""
            );
        }
    }
    let kind = match shape.kind {
        ReplayShapeKind::Sphere { .. } => "Sphere",
        ReplayShapeKind::Cube { .. } => "Cube",
        ReplayShapeKind::Cylinder { .. } => "Cylinder",
        ReplayShapeKind::MeshReference { .. } => "Xform",
        ReplayShapeKind::Mesh { .. } => "Mesh",
    };
    let order = match shape.kind {
        ReplayShapeKind::Cube { .. } => {
            "[\"xformOp:translate\", \"xformOp:orient\", \"xformOp:scale\"]"
        }
        _ => "[\"xformOp:translate\", \"xformOp:orient\"]",
    };
    let purpose = if shape.physics_only {
        "    uniform token purpose = \"guide\"\n"
    } else {
        ""
    };
    let reference = match &shape.kind {
        ReplayShapeKind::MeshReference { path } => {
            format!("{indent}    string robot:meshReference = \"{path}\"\n")
        }
        _ => String::new(),
    };
    let _ = writeln!(out, "{indent}def {kind} \"{}\"\n{indent}{{", shape.name);
    out.push_str(&attrs);
    out.push_str(&reference);
    let _ = writeln!(
        out,
        "{indent}    double3 xformOp:translate = {}",
        vec3(shape.translation, what)?
    );
    let _ = writeln!(
        out,
        "{indent}    quatd xformOp:orient = {}",
        quat_text(shape.orientation, what)?
    );
    let _ = writeln!(out, "{indent}    uniform token[] xformOpOrder = {order}");
    out.push_str(purpose);
    let _ = writeln!(out, "{indent}}}");
    Ok(())
}

/// Refuses a repeated prim name inside one scope. USD would compose two specs
/// of one name into a single prim, so a duplicate silently loses a track
/// instead of producing a second one.
fn check_unique<'a>(
    entity: Option<&str>,
    kind: &'static str,
    names: impl Iterator<Item = &'a str>,
) -> Result<(), ReplayError> {
    let mut seen: Vec<&str> = Vec::new();
    for name in names {
        if seen.contains(&name) {
            return Err(ReplayError::DuplicateTrack {
                entity: entity.map(str::to_owned),
                kind,
                name: name.to_owned(),
            });
        }
        seen.push(name);
    }
    Ok(())
}

/// Writes the `links` scope at `indent`, one time-sampled `Xform` per link.
fn write_links(out: &mut String, indent: &str, links: &[ReplayLink]) -> Result<(), ReplayError> {
    let _ = writeln!(out, "{indent}def Scope \"links\"");
    let _ = writeln!(out, "{indent}{{");
    for link in links {
        let what = || format!("link {}", link.name);
        let _ = writeln!(out, "{indent}    def Xform \"{}\"", link.name);
        let _ = writeln!(out, "{indent}    {{");
        let t = link
            .translation
            .iter()
            .map(|v| vec3(*v, what))
            .collect::<Result<Vec<_>, _>>()?;
        let q = link
            .orientation
            .iter()
            .map(|v| quat_text(*v, what))
            .collect::<Result<Vec<_>, _>>()?;
        let _ = writeln!(
            out,
            "{indent}        double3 xformOp:translate.timeSamples = {}",
            samples(t.into_iter())
        );
        let _ = writeln!(
            out,
            "{indent}        quatd xformOp:orient.timeSamples = {}",
            samples(q.into_iter())
        );
        let _ = writeln!(
            out,
            "{indent}        uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:orient\"]"
        );
        for shape in &link.shapes {
            write_shape(out, &format!("{indent}        "), shape)?;
        }
        let _ = writeln!(out, "{indent}    }}");
    }
    let _ = writeln!(out, "{indent}}}");
    Ok(())
}

/// Writes the `joints` scope at `indent`, one time-sampled `Xform` per joint.
fn write_joints(
    out: &mut String,
    indent: &str,
    joints: &[ReplayJoint],
    frames: usize,
) -> Result<(), ReplayError> {
    let _ = writeln!(out, "{indent}def Scope \"joints\"");
    let _ = writeln!(out, "{indent}{{");
    for joint in joints {
        let what = || format!("joint {}", joint.name);
        let mut pos = Vec::new();
        let mut vel = Vec::new();
        let mut tau = Vec::new();
        let mut limit_tau = Vec::new();
        for frame in 0..frames {
            pos.push(number(finite(joint.position[frame].to_degrees(), what)?));
            vel.push(number(finite(joint.velocity[frame].to_degrees(), what)?));
            tau.push(number(finite(joint.applied_torque[frame], what)?));
            limit_tau.push(number(finite(joint.limit_torque[frame], what)?));
        }
        let _ = writeln!(out, "{indent}    def Xform \"{}\"", joint.name);
        let _ = writeln!(out, "{indent}    {{");
        let _ = writeln!(
            out,
            "{indent}        double state:angular:physics:position.timeSamples = {}",
            samples(pos.into_iter())
        );
        let _ = writeln!(
            out,
            "{indent}        double state:angular:physics:velocity.timeSamples = {}",
            samples(vel.into_iter())
        );
        let _ = writeln!(
            out,
            "{indent}        double robot:appliedTorque.timeSamples = {}",
            samples(tau.into_iter())
        );
        let _ = writeln!(
            out,
            "{indent}        double robot:limitTorque.timeSamples = {}",
            samples(limit_tau.into_iter())
        );
        if let Some(fraction) = &joint.limit_fraction {
            let mut frac = Vec::new();
            let mut near = Vec::new();
            for &f in fraction.iter().take(frames) {
                frac.push(number(finite(f, what)?));
                let proximity = f <= PROXIMITY_LOWER || f >= PROXIMITY_UPPER;
                near.push(if proximity { "1" } else { "0" }.to_owned());
            }
            let _ = writeln!(
                out,
                "{indent}        double robot:limitFraction.timeSamples = {}",
                samples(frac.into_iter())
            );
            let _ = writeln!(
                out,
                "{indent}        double robot:limitProximity.timeSamples = {}",
                samples(near.into_iter())
            );
        }
        let _ = writeln!(out, "{indent}    }}");
    }
    let _ = writeln!(out, "{indent}}}");
    Ok(())
}

/// Writes `replay` as a USDA layer.
///
/// A [`ReplayTracks::Flat`] replay writes the ADR 0015 layout byte for byte; a
/// [`ReplayTracks::Entities`] replay writes one `Xform` per entity above the
/// `links` and `joints` scopes (`SPECS.md` 9.8.1 item 7).
///
/// # Errors
///
/// Returns [`ReplayError::NotFinite`] for any NaN or infinite value,
/// [`ReplayError::FrameCount`] for a track whose length differs from the
/// replay's, [`ReplayError::DuplicateEntity`] for two entities of one name and
/// [`ReplayError::DuplicateTrack`] for two links or two joints of one name in
/// the same scope. Nothing is returned partially written.
pub fn write_replay_usda(replay: &Replay) -> Result<String, ReplayError> {
    if let ReplayTracks::Entities(entities) = &replay.tracks {
        let mut seen: Vec<&str> = Vec::new();
        for entity in entities {
            if seen.contains(&entity.name.as_str()) {
                return Err(ReplayError::DuplicateEntity {
                    name: entity.name.clone(),
                });
            }
            seen.push(&entity.name);
        }
    }
    let groups = replay.tracks.groups();
    for (entity, links, joints) in &groups {
        check_unique(*entity, "link", links.iter().map(|l| l.name.as_str()))?;
        check_unique(*entity, "joint", joints.iter().map(|j| j.name.as_str()))?;
    }
    let frames = groups
        .iter()
        .find_map(|(_, links, joints)| {
            links
                .first()
                .map(|l| l.translation.len())
                .or_else(|| joints.first().map(|j| j.position.len()))
        })
        .unwrap_or(0);
    for (_, links, joints) in &groups {
        for link in *links {
            check_frames(&link.name, frames, link.translation.len())?;
            check_frames(&link.name, frames, link.orientation.len())?;
        }
        for joint in *joints {
            check_frames(&joint.name, frames, joint.position.len())?;
            check_frames(&joint.name, frames, joint.velocity.len())?;
            check_frames(&joint.name, frames, joint.applied_torque.len())?;
            check_frames(&joint.name, frames, joint.limit_torque.len())?;
            if let Some(fraction) = &joint.limit_fraction {
                check_frames(&joint.name, frames, fraction.len())?;
            }
        }
    }
    let last = frames.saturating_sub(1);
    let mut out = String::new();
    let _ = writeln!(out, "#usda 1.0");
    let _ = writeln!(out, "(");
    let _ = writeln!(out, "    defaultPrim = \"replay\"");
    let _ = writeln!(out, "    metersPerUnit = 1");
    let _ = writeln!(out, "    upAxis = \"Z\"");
    let _ = writeln!(out, "    timeCodesPerSecond = {}", replay.frames_per_second);
    let _ = writeln!(out, "    startTimeCode = 0");
    let _ = writeln!(out, "    endTimeCode = {last}");
    let _ = writeln!(
        out,
        "    doc = \"Replay of a recorded robot-sim run (ADR 0015). Time codes are frame indices.\""
    );
    let _ = writeln!(out, ")");
    let _ = writeln!(out, "def Xform \"replay\" (kind = \"assembly\")");
    let _ = writeln!(out, "{{");
    match &replay.tracks {
        ReplayTracks::Flat { links, joints } => {
            write_links(&mut out, "    ", links)?;
            write_joints(&mut out, "    ", joints, frames)?;
        }
        ReplayTracks::Entities(entities) => {
            for entity in entities {
                let _ = writeln!(out, "    def Xform \"{}\"", entity.name);
                let _ = writeln!(out, "    {{");
                write_links(&mut out, "        ", &entity.links)?;
                write_joints(&mut out, "        ", &entity.joints, frames)?;
                let _ = writeln!(out, "    }}");
            }
        }
    }
    if let Some(ground) = replay.ground {
        let what = || "ground".to_owned();
        let _ = writeln!(out, "    def Plane \"ground\" (");
        let _ = writeln!(out, "        apiSchemas = [\"PhysicsCollisionAPI\"]");
        let _ = writeln!(out, "    )");
        let _ = writeln!(out, "    {{");
        let _ = writeln!(out, "        uniform token axis = \"Z\"");
        let _ = writeln!(
            out,
            "        double3 xformOp:translate = {}",
            vec3([0.0, 0.0, finite(ground.height, what)?], what)?
        );
        let _ = writeln!(
            out,
            "        uniform token[] xformOpOrder = [\"xformOp:translate\"]"
        );
        let _ = writeln!(
            out,
            "        float physics:dynamicFriction = {}",
            number(finite(ground.friction, what)?)
        );
        let _ = writeln!(
            out,
            "        double sim:contactStiffness = {}",
            number(finite(ground.stiffness, what)?)
        );
        let _ = writeln!(
            out,
            "        double sim:contactDamping = {}",
            number(finite(ground.normal_damping, what)?)
        );
        let _ = writeln!(
            out,
            "        uniform token[] sim:tags = [\"environment\", \"collider\"]"
        );
        let _ = writeln!(out, "    }}");
    }
    let _ = writeln!(out, "}}");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::usda::parse_stage;
    use crate::value::Value;

    /// The bytes the flat layout wrote before the entity dimension existed,
    /// taken from the writer at commit `152a8b1` for the [`tiny`] fixture. The
    /// acceptance condition of `specs/13-multi-entity-worlds.md` "Done when"
    /// item 5 is that a one-entity replay still writes exactly these bytes, so
    /// they are pinned here rather than described.
    const PRE_ENTITY_FLAT_BYTES: &str = r#"#usda 1.0
(
    defaultPrim = "replay"
    metersPerUnit = 1
    upAxis = "Z"
    timeCodesPerSecond = 1000
    startTimeCode = 0
    endTimeCode = 1
    doc = "Replay of a recorded robot-sim run (ADR 0015). Time codes are frame indices."
)
def Xform "replay" (kind = "assembly")
{
    def Scope "links"
    {
        def Xform "pelvis"
        {
            double3 xformOp:translate.timeSamples = { 0: (0, 0, 0.79), 1: (0, 0, 0.78) }
            quatd xformOp:orient.timeSamples = { 0: (1, 0, 0, 0), 1: (1, 0, 0, 0) }
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]
            def Sphere "contact_0"
            {
                double radius = 0.005
                double3 xformOp:translate = (0.1, 0, -0.03)
                quatd xformOp:orient = (1, 0, 0, 0)
                uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]
    uniform token purpose = "guide"
            }
        }
    }
    def Scope "joints"
    {
        def Xform "left_hip_pitch_joint"
        {
            double state:angular:physics:position.timeSamples = { 0: 0, 1: 90 }
            double state:angular:physics:velocity.timeSamples = { 0: 0, 1: 57.29577951308232 }
            double robot:appliedTorque.timeSamples = { 0: 0, 1: -2.5 }
            double robot:limitTorque.timeSamples = { 0: 0, 1: 0 }
            double robot:limitFraction.timeSamples = { 0: 0.02, 1: 0.5 }
            double robot:limitProximity.timeSamples = { 0: 1, 1: 0 }
        }
    }
    def Plane "ground" (
        apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        uniform token axis = "Z"
        double3 xformOp:translate = (0, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        float physics:dynamicFriction = 0.8
        double sim:contactStiffness = 100000
        double sim:contactDamping = 300
        uniform token[] sim:tags = ["environment", "collider"]
    }
}
"#;

    fn pelvis(z0: f64, z1: f64) -> ReplayLink {
        ReplayLink {
            name: "pelvis".to_owned(),
            translation: vec![[0.0, 0.0, z0], [0.0, 0.0, z1]],
            orientation: vec![[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]],
            shapes: vec![ReplayShape {
                name: "contact_0".to_owned(),
                kind: ReplayShapeKind::Sphere { radius: 0.005 },
                translation: [0.1, 0.0, -0.03],
                orientation: [0.0, 0.0, 0.0, 1.0],
                physics_only: true,
            }],
        }
    }

    fn hip(position: [f64; 2]) -> ReplayJoint {
        ReplayJoint {
            name: "left_hip_pitch_joint".to_owned(),
            position: position.to_vec(),
            velocity: vec![0.0, 1.0],
            applied_torque: vec![0.0, -2.5],
            limit_fraction: Some(vec![0.02, 0.5]),
            limit_torque: vec![0.0, 0.0],
        }
    }

    fn tiny() -> Replay {
        Replay {
            frames_per_second: 1000.0,
            ground: Some(ReplayGround {
                height: 0.0,
                stiffness: 1e5,
                normal_damping: 300.0,
                friction: 0.8,
            }),
            tracks: ReplayTracks::Flat {
                links: vec![pelvis(0.79, 0.78)],
                joints: vec![hip([0.0, core::f64::consts::FRAC_PI_2])],
            },
        }
    }

    /// Two entities instanced from one source layer: identical link and joint
    /// names, different trajectories.
    fn two_entities() -> Replay {
        Replay {
            frames_per_second: 1000.0,
            ground: None,
            tracks: ReplayTracks::Entities(vec![
                ReplayEntity {
                    name: "red".to_owned(),
                    links: vec![pelvis(0.79, 0.78)],
                    joints: vec![hip([0.0, 0.25])],
                },
                ReplayEntity {
                    name: "blue".to_owned(),
                    links: vec![pelvis(0.69, 0.68)],
                    joints: vec![hip([0.0, -0.25])],
                },
            ]),
        }
    }

    #[test]
    fn writes_time_samples_with_frame_codes_and_usd_quaternion_order() {
        let text = write_replay_usda(&tiny()).unwrap();
        assert!(text.starts_with("#usda 1.0"));
        assert!(text.contains("timeCodesPerSecond = 1000"));
        assert!(text.contains("endTimeCode = 1"));
        assert!(text.contains(
            "double3 xformOp:translate.timeSamples = { 0: (0, 0, 0.79), 1: (0, 0, 0.78) }"
        ));
        // Storage order (x, y, z, w) = (0, 0, 0, 1) is written as (w, x, y, z) = (1, 0, 0, 0).
        assert!(text
            .contains("quatd xformOp:orient.timeSamples = { 0: (1, 0, 0, 0), 1: (1, 0, 0, 0) }"));
    }

    #[test]
    fn joint_states_are_written_in_the_usd_physics_units() {
        let text = write_replay_usda(&tiny()).unwrap();
        // Position is radians in the replay and degrees in the layer.
        assert!(
            text.contains("state:angular:physics:position.timeSamples = { 0: 0, 1: 90 }"),
            "{text}"
        );
        assert!(text.contains("robot:appliedTorque.timeSamples = { 0: 0, 1: -2.5 }"));
    }

    #[test]
    fn physics_only_shapes_are_marked_as_guides() {
        let text = write_replay_usda(&tiny()).unwrap();
        assert!(text.contains("def Sphere \"contact_0\""));
        assert!(text.contains("uniform token purpose = \"guide\""));
    }

    #[test]
    fn a_non_finite_value_is_refused_before_any_text_is_returned() {
        let mut bad = tiny();
        let ReplayTracks::Flat { joints, .. } = &mut bad.tracks else {
            unreachable!("the fixture is flat");
        };
        joints[0].applied_torque[1] = f64::NAN;
        assert!(matches!(
            write_replay_usda(&bad),
            Err(ReplayError::NotFinite { .. })
        ));
    }

    #[test]
    fn a_track_with_the_wrong_frame_count_is_refused() {
        let mut bad = tiny();
        let ReplayTracks::Flat { joints, .. } = &mut bad.tracks else {
            unreachable!("the fixture is flat");
        };
        joints[0].velocity.pop();
        assert!(matches!(
            write_replay_usda(&bad),
            Err(ReplayError::FrameCount { .. })
        ));
    }

    #[test]
    fn the_flat_layout_writes_the_bytes_it_wrote_before_the_entity_dimension() {
        assert_eq!(write_replay_usda(&tiny()).unwrap(), PRE_ENTITY_FLAT_BYTES);
    }

    #[test]
    fn each_entity_is_its_own_prim_above_its_own_links_and_joints_scopes() {
        let text = write_replay_usda(&two_entities()).unwrap();
        assert!(text.contains("    def Xform \"red\"\n"), "{text}");
        assert!(text.contains("    def Xform \"blue\"\n"), "{text}");
        // One `pelvis` prim per entity, not two specs of one prim.
        assert_eq!(text.matches("def Xform \"pelvis\"").count(), 2);
        assert_eq!(text.matches("def Scope \"links\"").count(), 2);
        assert_eq!(text.matches("def Scope \"joints\"").count(), 2);
    }

    #[test]
    fn two_entities_of_one_name_are_refused_by_name() {
        let mut bad = two_entities();
        let ReplayTracks::Entities(entities) = &mut bad.tracks else {
            unreachable!("the fixture is entity-grouped");
        };
        entities[1].name = "red".to_owned();
        assert_eq!(
            write_replay_usda(&bad),
            Err(ReplayError::DuplicateEntity {
                name: "red".to_owned()
            })
        );
    }

    #[test]
    fn two_links_of_one_entity_with_the_same_name_are_refused_by_name() {
        let mut bad = two_entities();
        let ReplayTracks::Entities(entities) = &mut bad.tracks else {
            unreachable!("the fixture is entity-grouped");
        };
        entities[0].links.push(pelvis(0.5, 0.5));
        assert_eq!(
            write_replay_usda(&bad),
            Err(ReplayError::DuplicateTrack {
                entity: Some("red".to_owned()),
                kind: "link",
                name: "pelvis".to_owned(),
            })
        );
    }

    #[test]
    fn two_joints_of_one_entity_with_the_same_name_are_refused_by_name() {
        let mut bad = two_entities();
        let ReplayTracks::Entities(entities) = &mut bad.tracks else {
            unreachable!("the fixture is entity-grouped");
        };
        entities[1].joints.push(hip([0.0, 0.0]));
        assert_eq!(
            write_replay_usda(&bad),
            Err(ReplayError::DuplicateTrack {
                entity: Some("blue".to_owned()),
                kind: "joint",
                name: "left_hip_pitch_joint".to_owned(),
            })
        );
    }

    #[test]
    fn a_flat_replay_with_two_links_of_one_name_is_refused_by_name() {
        let mut bad = tiny();
        let ReplayTracks::Flat { links, .. } = &mut bad.tracks else {
            unreachable!("the fixture is flat");
        };
        links.push(pelvis(0.79, 0.78));
        assert_eq!(
            write_replay_usda(&bad),
            Err(ReplayError::DuplicateTrack {
                entity: None,
                kind: "link",
                name: "pelvis".to_owned(),
            })
        );
    }

    #[test]
    fn two_entities_that_share_link_names_are_accepted_because_they_are_instances() {
        // 13.3 item 2: two entities built from one source layer compile to
        // identical bodies, so identical link names are correct input.
        assert!(write_replay_usda(&two_entities()).is_ok());
    }

    /// The time samples of one attribute of `/replay/<entity>/<scope>/<prim>`.
    fn read_samples(stage: &crate::stage::Stage, path: &[&str], attr: &str) -> Vec<(f64, Value)> {
        let mut prim = stage
            .prims
            .iter()
            .find(|p| p.name == "replay")
            .expect("the replay prim");
        for name in path {
            prim = prim.child(name).unwrap_or_else(|| panic!("child {name}"));
        }
        prim.property(attr)
            .unwrap_or_else(|| panic!("attribute {attr}"))
            .time_samples
            .clone()
            .unwrap_or_else(|| panic!("time samples of {attr}"))
    }

    #[test]
    fn a_two_entity_replay_round_trips_through_the_usda_reader_per_entity() {
        let replay = two_entities();
        let stage = parse_stage(&write_replay_usda(&replay).unwrap()).unwrap();
        let ReplayTracks::Entities(entities) = &replay.tracks else {
            unreachable!("the fixture is entity-grouped");
        };
        for entity in entities {
            for link in &entity.links {
                let t = read_samples(
                    &stage,
                    &[&entity.name, "links", &link.name],
                    "xformOp:translate",
                );
                assert_eq!(t.len(), link.translation.len());
                for (frame, (time, value)) in t.iter().enumerate() {
                    assert_eq!(*time, frame as f64);
                    let Value::Vec3d(read) = value else {
                        panic!("translate sample is not a double3: {value:?}");
                    };
                    assert_eq!(*read, link.translation[frame]);
                }
                let q = read_samples(
                    &stage,
                    &[&entity.name, "links", &link.name],
                    "xformOp:orient",
                );
                for (frame, (_, value)) in q.iter().enumerate() {
                    let Value::Quatd(read) = value else {
                        panic!("orient sample is not a quatd: {value:?}");
                    };
                    // USD text order (w, x, y, z) against replay storage (x, y, z, w).
                    let stored = link.orientation[frame];
                    assert_eq!(*read, [stored[3], stored[0], stored[1], stored[2]]);
                }
            }
            for joint in &entity.joints {
                let p = read_samples(
                    &stage,
                    &[&entity.name, "joints", &joint.name],
                    "state:angular:physics:position",
                );
                assert_eq!(p.len(), joint.position.len());
                for (frame, (_, value)) in p.iter().enumerate() {
                    let Value::Double(read) = value else {
                        panic!("joint position sample is not a double: {value:?}");
                    };
                    // Degrees in the layer, radians in the replay; the round
                    // trip is exact to 1e-12 rad.
                    assert!(
                        (read.to_radians() - joint.position[frame]).abs() < 1e-12,
                        "{read} vs {}",
                        joint.position[frame]
                    );
                }
            }
        }
        // The two entities' trajectories are not the same samples.
        assert_ne!(
            read_samples(&stage, &["red", "links", "pelvis"], "xformOp:translate"),
            read_samples(&stage, &["blue", "links", "pelvis"], "xformOp:translate")
        );
    }

    #[test]
    fn a_duplicate_prim_name_composes_into_one_prim_which_is_why_it_is_refused() {
        // The ground of [`ReplayError::DuplicateTrack`]: two specs of one name
        // are not two prims. USD composes them into one and the weaker
        // opinion is dropped, so a duplicate link name silently loses a
        // track rather than producing a second one.
        let text = concat!(
            "#usda 1.0\n(\n)\n",
            "def Xform \"replay\"\n{\n",
            "    def Xform \"pelvis\"\n    {\n        double a = 1\n    }\n",
            "    def Xform \"pelvis\"\n    {\n        double a = 2\n    }\n",
            "}\n"
        );
        let stage = parse_stage(text).expect("the layer parses");
        let root = &stage.prims[0];
        assert_eq!(root.children.len(), 1);
        assert_eq!(
            root.children[0]
                .property("a")
                .and_then(|p| p.default.clone()),
            Some(Value::Double(1.0)),
            "the second spec's value survived, so the duplicate was two prims after all"
        );
    }
}
