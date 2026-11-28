//! Builds the USD replay of a floating-base run (ADR 0015), one prim per
//! entity (`SPECS.md` Section 9.8.1 item 7).
//!
//! The simulator's state is one vector per step: for each entity, in the
//! compiled model's entity order, the root position and quaternion
//! (`w, x, y, z`), then the hinge positions; the velocity and torque vectors
//! follow the degrees of freedom, each entity's free base first. A one-entity
//! run is the same vector with one span, so it is the general case with one
//! entity rather than a separate path.
//!
//! The link poses are not part of that state, so they are computed here, by
//! forward kinematics on a fixed-base copy of each entity's profile and that
//! entity's own root pose, read from its own `q` span rather than from
//! `q[0..7]`. Shapes come from the USD collision prims of the profile,
//! unchanged.
//!
//! Two entities instanced from one source layer have the same link names;
//! they are separate prims under separate entity prims, which is why the
//! writer takes [`robot_usd::replay::ReplayTracks::Entities`] and not two flat
//! lists (`robot-sim/specs/13-multi-entity-worlds.md` Section 13.1 item 2).

use robot_model::joint::JointKind;
use robot_model::kinematics::forward_kinematics;
use robot_model::link::CollisionGeometry;
use robot_model::pose::RigidPose;
use robot_model::profile::RobotProfile;
use robot_model::usd::VisualMesh;
use robot_types::frames::{Quat, Vec3};
use robot_usd::replay::{
    write_replay_usda, Replay, ReplayEntity, ReplayGround, ReplayJoint, ReplayLink, ReplayShape,
    ReplayShapeKind, ReplayTracks,
};

/// One simulated step as the replay needs it.
///
/// Every vector covers the whole scene: the entity spans are contiguous and in
/// the entities' declaration order, which is the layout of
/// `robot_sim::composite::CompositeModel::entities`.
pub struct CapturedStep {
    /// Positions, in the layout of [`ArticulatedBody`](robot_sim::articulated::ArticulatedBody).
    pub q: Vec<f64>,
    /// Velocities, in degrees of freedom.
    pub qd: Vec<f64>,
    /// Applied torques, in degrees of freedom.
    pub tau: Vec<f64>,
    /// Hard-limit constraint torques, in degrees of freedom.
    pub limit_torque: Vec<f64>,
    /// Position within the range of each actuated joint that has a limit,
    /// in actuated order; `None` for a joint without one.
    pub limit_fraction: Vec<Option<f64>>,
}

/// One entity of a replay: the bodies it is instanced from, the display meshes
/// of its layer, and the prim name it takes.
pub struct CapturedEntity<'a> {
    /// The entity name of the scene declaration, in `robot_model::scene`'s
    /// declaration order, which becomes the entity's prim name. `None` is the
    /// entity-less single-entity replay of ADR 0015, whose tracks are written
    /// flat under `/replay`.
    pub name: Option<String>,
    /// The profile the entity's bodies, joints and collision shapes come from.
    pub profile: &'a RobotProfile,
    /// Display meshes of the entity's USD layer, attached to its links.
    pub visuals: &'a [VisualMesh],
}

/// Where a joint's state sits in the vectors of a step, relative to the start
/// of its own entity's spans.
struct JointSlots {
    name: String,
    position: usize,
    dof: usize,
    actuated: usize,
    bounded: bool,
}

/// One entity's joint layout inside its own spans, and how wide those spans are.
struct EntityScan {
    slots: Vec<JointSlots>,
    /// `q` offset of the free root inside the entity's own `q` span. The root
    /// need not be the entity's first joint, so it is found rather than assumed.
    free_position: usize,
    /// Index in `profile.links` of the world link the free joint hangs from,
    /// which stays at the origin rather than being posed from the root.
    world_link: usize,
    q_width: usize,
    dof_width: usize,
    actuated_width: usize,
}

/// One entity's joint layout together with the offsets of its spans in the
/// whole-scene vectors of a [`CapturedStep`].
struct EntityLayout {
    name: Option<String>,
    scan: EntityScan,
    q_offset: usize,
    dof_offset: usize,
    actuated_offset: usize,
    /// A fixed-base copy of the entity's profile, for forward kinematics: the
    /// free joint is fixed at its origin and the root pose is applied on top.
    /// Built once per entity, not once per frame.
    fixed: RobotProfile,
    /// For each actuated joint of `fixed`, in its order, the slot its value
    /// comes from, or `None` for a joint the replay layout does not carry.
    hinge_slots: Vec<Option<usize>>,
}

/// The fixed-base copy of `profile` and, for each of its actuated joints, the
/// slot of `scan` its value comes from.
fn fixed_copy(profile: &RobotProfile, scan: &EntityScan) -> (RobotProfile, Vec<Option<usize>>) {
    let mut fixed = profile.clone();
    for joint in &mut fixed.joints {
        if joint.kind == JointKind::Free {
            joint.kind = JointKind::Fixed;
            joint.axis = Vec3::ZERO;
        }
    }
    let hinge_slots = fixed
        .actuated_joints()
        .map(|joint| {
            scan.slots
                .iter()
                .position(|s| s.name == joint.name.as_str())
        })
        .collect();
    (fixed, hinge_slots)
}

/// Names `entity` in an error message, or the replay itself when the entity is
/// the unnamed single-entity one.
fn whose(name: Option<&str>) -> String {
    match name {
        Some(name) => format!("entity {name}"),
        None => "the replay".to_owned(),
    }
}

/// Reads one entity's joint layout off its profile.
///
/// # Errors
///
/// Returns a message naming the entity if a joint is not in the layout this
/// module assumes, if the entity has two free roots, or if it has none: a
/// fixed-base entity's root pose is not in `q` at all, so posing it would mean
/// inventing one. This stays a hard refusal per entity, as it was for the whole
/// replay, and matches `robot_sim::composite`'s own `NoFreeRoot`.
fn scan_entity(name: Option<&str>, profile: &RobotProfile) -> Result<EntityScan, String> {
    let mut position = 0usize;
    let mut dof = 0usize;
    let mut slots: Vec<JointSlots> = Vec::new();
    let mut free: Option<(usize, &robot_model::joint::JointSpec)> = None;
    for joint in profile.actuated_joints() {
        let width = match joint.kind {
            JointKind::Free => 7,
            JointKind::Revolute | JointKind::Continuous | JointKind::Prismatic => 1,
            other => {
                return Err(format!(
                    "joint {} of kind {other:?} is not in the replay layout",
                    joint.name
                ))
            }
        };
        if joint.kind == JointKind::Free {
            if let Some((_, first)) = free {
                return Err(format!(
                    "{} has two free roots, {} and {}, and the replay layout has one",
                    whose(name),
                    first.name,
                    joint.name
                ));
            }
            free = Some((position, joint));
        } else {
            slots.push(JointSlots {
                name: joint.name.to_string(),
                position,
                dof,
                actuated: slots.len(),
                bounded: joint.limits.position.is_some(),
            });
        }
        position += width;
        dof += joint.kind.dof_count();
    }
    let Some((free_position, free)) = free else {
        return Err(match name {
            Some(name) => format!("entity {name} has no floating base for the replay to pose from"),
            None => "the replay needs a floating base".to_owned(),
        });
    };
    let world_link = profile
        .links
        .iter()
        .position(|l| l.id == free.parent)
        .ok_or_else(|| format!("the free joint of {} has no parent link", whose(name)))?;
    let actuated_width = slots.len();
    Ok(EntityScan {
        slots,
        free_position,
        world_link,
        q_width: position,
        dof_width: dof,
        actuated_width,
    })
}

/// Lays every entity's spans out end to end, in the given order.
fn layouts(entities: &[CapturedEntity<'_>]) -> Result<Vec<EntityLayout>, String> {
    let mut out = Vec::with_capacity(entities.len());
    let (mut q_offset, mut dof_offset, mut actuated_offset) = (0usize, 0usize, 0usize);
    for entity in entities {
        let scan = scan_entity(entity.name.as_deref(), entity.profile)?;
        let (q_width, dof_width, actuated_width) =
            (scan.q_width, scan.dof_width, scan.actuated_width);
        let (fixed, hinge_slots) = fixed_copy(entity.profile, &scan);
        out.push(EntityLayout {
            name: entity.name.clone(),
            scan,
            q_offset,
            dof_offset,
            actuated_offset,
            fixed,
            hinge_slots,
        });
        q_offset += q_width;
        dof_offset += dof_width;
        actuated_offset += actuated_width;
    }
    Ok(out)
}

/// Refuses a step whose vectors are too short for the spans the layout indexes,
/// rather than panicking on the slice.
fn check_widths(
    step: usize,
    captured: &CapturedStep,
    layout: &[EntityLayout],
) -> Result<(), String> {
    let needed_q = layout.iter().map(|l| l.scan.q_width).sum::<usize>();
    let needed_dof = layout.iter().map(|l| l.scan.dof_width).sum::<usize>();
    let needed_actuated = layout.iter().map(|l| l.scan.actuated_width).sum::<usize>();
    for (what, found, needed) in [
        ("positions", captured.q.len(), needed_q),
        ("velocities", captured.qd.len(), needed_dof),
        ("applied torques", captured.tau.len(), needed_dof),
        ("limit torques", captured.limit_torque.len(), needed_dof),
        (
            "limit fractions",
            captured.limit_fraction.len(),
            needed_actuated,
        ),
    ] {
        if found < needed {
            return Err(format!(
                "step {step} has {found} {what}, the replay layout of {} entities needs {needed}",
                layout.len()
            ));
        }
    }
    Ok(())
}

/// Builds one entity's empty link and joint tracks, with its shapes attached.
fn empty_tracks(
    entity: &CapturedEntity<'_>,
    scan: &EntityScan,
    frames: usize,
) -> (Vec<ReplayLink>, Vec<ReplayJoint>) {
    let links = entity
        .profile
        .links
        .iter()
        .map(|link| {
            let name = link.name.to_string();
            let mut shapes: Vec<ReplayShape> = link
                .collision
                .iter()
                .enumerate()
                .map(|(i, shape)| replay_shape(i, shape))
                .collect();
            shapes.extend(
                entity
                    .visuals
                    .iter()
                    .filter(|v| v.link == name)
                    .enumerate()
                    .map(|(i, v)| replay_visual(i, v)),
            );
            ReplayLink {
                name,
                translation: Vec::with_capacity(frames),
                orientation: Vec::with_capacity(frames),
                shapes,
            }
        })
        .collect();
    let joints = scan
        .slots
        .iter()
        .map(|s| ReplayJoint {
            name: s.name.clone(),
            position: Vec::with_capacity(frames),
            velocity: Vec::with_capacity(frames),
            applied_torque: Vec::with_capacity(frames),
            limit_fraction: if s.bounded {
                Some(Vec::with_capacity(frames))
            } else {
                None
            },
            limit_torque: Vec::with_capacity(frames),
        })
        .collect();
    (links, joints)
}

/// Builds the replay of `steps`, one frame per entry, written at
/// `frames_per_second` time codes per second.
///
/// `entities` are the scene's entities in the order their spans occupy the
/// vectors of a [`CapturedStep`]. One entity with no name writes the flat,
/// entity-less layout of ADR 0015; anything else writes one prim per entity
/// (`SPECS.md` Section 9.8.1 item 7).
///
/// # Errors
///
/// Returns a message if there are no entities, if a named and an unnamed entity
/// are mixed, if an entity has no free root to take its root pose from (see
/// [`scan_entity`]), if a joint is not a hinge in the layout this module
/// assumes, or if a step's vectors are shorter than the spans the layout needs.
pub fn build(
    entities: &[CapturedEntity<'_>],
    steps: &[CapturedStep],
    frames_per_second: f64,
    ground: Option<ReplayGround>,
) -> Result<Replay, String> {
    let flat = match entities {
        [] => return Err("a replay needs at least one entity".to_owned()),
        [only] => only.name.is_none(),
        _ => {
            if let Some(unnamed) = entities.iter().position(|e| e.name.is_none()) {
                return Err(format!(
                    "entity {unnamed} of {} has no name, and a multi-entity replay names every entity",
                    entities.len()
                ));
            }
            false
        }
    };
    let layout = layouts(entities)?;
    for (index, step) in steps.iter().enumerate() {
        check_widths(index, step, &layout)?;
    }

    let mut tracks: Vec<(Vec<ReplayLink>, Vec<ReplayJoint>)> = entities
        .iter()
        .zip(&layout)
        .map(|(entity, l)| empty_tracks(entity, &l.scan, steps.len()))
        .collect();

    for step in steps {
        for (l, (link_tracks, joint_tracks)) in layout.iter().zip(&mut tracks) {
            append_frame(l, step, link_tracks, joint_tracks)?;
        }
    }

    let tracks = if flat {
        let (links, joints) = tracks.pop().unwrap_or_default();
        ReplayTracks::Flat { links, joints }
    } else {
        ReplayTracks::Entities(
            layout
                .iter()
                .zip(tracks)
                .map(|(l, (links, joints))| ReplayEntity {
                    name: l.name.clone().unwrap_or_default(),
                    links,
                    joints,
                })
                .collect(),
        )
    };
    Ok(Replay {
        ground,
        frames_per_second,
        tracks,
    })
}

/// Appends one entity's frame to its tracks, posed from that entity's own `q`
/// span and its own free root.
fn append_frame(
    layout: &EntityLayout,
    step: &CapturedStep,
    link_tracks: &mut [ReplayLink],
    joint_tracks: &mut [ReplayJoint],
) -> Result<(), String> {
    let root = layout.q_offset + layout.scan.free_position;
    let base = RigidPose::new(
        Vec3::new(step.q[root], step.q[root + 1], step.q[root + 2]),
        Quat {
            w: step.q[root + 3],
            x: step.q[root + 4],
            y: step.q[root + 5],
            z: step.q[root + 6],
        },
    );

    let hinge_values: Vec<f64> = layout
        .hinge_slots
        .iter()
        .map(|slot| match slot {
            Some(slot) => step.q[layout.q_offset + layout.scan.slots[*slot].position],
            None => 0.0,
        })
        .collect();
    let poses = forward_kinematics(&layout.fixed, &hinge_values).map_err(|e| e.to_string())?;
    let poses = poses.as_slice();
    if poses.len() != link_tracks.len() {
        return Err(format!(
            "{} has {} links and forward kinematics returned {} poses",
            whose(layout.name.as_deref()),
            link_tracks.len(),
            poses.len()
        ));
    }
    for (index, track) in link_tracks.iter_mut().enumerate() {
        let pose = if index == layout.scan.world_link {
            RigidPose::IDENTITY
        } else {
            base.compose(&poses[index])
        };
        track
            .translation
            .push([pose.translation.x, pose.translation.y, pose.translation.z]);
        track.orientation.push([
            pose.rotation.x,
            pose.rotation.y,
            pose.rotation.z,
            pose.rotation.w,
        ]);
    }
    for (track, slot) in joint_tracks.iter_mut().zip(&layout.scan.slots) {
        track.position.push(step.q[layout.q_offset + slot.position]);
        track.velocity.push(step.qd[layout.dof_offset + slot.dof]);
        track
            .applied_torque
            .push(step.tau[layout.dof_offset + slot.dof]);
        track
            .limit_torque
            .push(step.limit_torque[layout.dof_offset + slot.dof]);
        if let Some(fractions) = &mut track.limit_fraction {
            fractions
                .push(step.limit_fraction[layout.actuated_offset + slot.actuated].unwrap_or(0.5));
        }
    }
    Ok(())
}

/// The largest distance, in radians, by which any bounded joint of `steps`
/// lies outside its range, and the number of steps in which one did. Zero for a
/// run that respects its limits. Measured from the captured positions and the
/// profile's limits, so it does not depend on the solver.
///
/// This is the single-entity diagnostic: `steps` must hold `profile`'s own `q`
/// span at offset zero. The per-entity diagnostics of a multi-entity run are
/// `robot_sim::world::World::limit_fractions_of`, not this.
#[must_use]
pub fn limit_excursion(profile: &RobotProfile, steps: &[CapturedStep]) -> (f64, usize) {
    let mut position = 0usize;
    let mut worst = 0.0_f64;
    let mut outside_steps = 0usize;
    let mut bounded: Vec<(usize, f64, f64)> = Vec::new();
    for joint in profile.actuated_joints() {
        if let (Some(range), JointKind::Revolute | JointKind::Prismatic) =
            (joint.limits.position, joint.kind)
        {
            bounded.push((position, range.lo.value(), range.hi.value()));
        }
        position += if joint.kind == JointKind::Free { 7 } else { 1 };
    }
    for step in steps {
        let mut outside = false;
        for &(slot, lo, hi) in &bounded {
            let x = step.q[slot];
            let excess = (lo - x).max(x - hi).max(0.0);
            if excess > 0.0 {
                outside = true;
                worst = worst.max(excess);
            }
        }
        if outside {
            outside_steps += 1;
        }
    }
    (worst, outside_steps)
}

/// Writes the replay of `steps` for one floating-base `profile` as USDA text,
/// in the flat, entity-less layout of ADR 0015. `visuals` are the display
/// meshes of the USD layer, attached to their links.
///
/// This is the one-entity case of [`build`]: one entity with no name.
///
/// # Errors
///
/// Returns the message of the first failure, from [`build`] or the writer.
pub fn usda(
    profile: &RobotProfile,
    steps: &[CapturedStep],
    frames_per_second: f64,
    visuals: &[VisualMesh],
    ground: Option<ReplayGround>,
) -> Result<String, String> {
    let entities = [CapturedEntity {
        name: None,
        profile,
        visuals,
    }];
    let replay = build(&entities, steps, frames_per_second, ground)?;
    write_replay_usda(&replay).map_err(|e| e.to_string())
}

/// A display mesh, with its geometry and pose in the link frame.
fn replay_visual(index: usize, visual: &VisualMesh) -> ReplayShape {
    ReplayShape {
        name: format!("visual_{index}_{}", visual.name),
        kind: ReplayShapeKind::Mesh {
            points: visual.points.clone(),
            face_vertex_counts: visual.face_vertex_counts.clone(),
            face_vertex_indices: visual.face_vertex_indices.clone(),
        },
        translation: [
            visual.pose.translation.x,
            visual.pose.translation.y,
            visual.pose.translation.z,
        ],
        orientation: [
            visual.pose.rotation.x,
            visual.pose.rotation.y,
            visual.pose.rotation.z,
            visual.pose.rotation.w,
        ],
        physics_only: false,
    }
}

fn replay_shape(index: usize, shape: &robot_model::link::CollisionShape) -> ReplayShape {
    let (kind, name) = match &shape.geometry {
        CollisionGeometry::Sphere { radius } => (
            ReplayShapeKind::Sphere { radius: *radius },
            format!("sphere_{index}"),
        ),
        CollisionGeometry::Box { half_extents } => (
            ReplayShapeKind::Cube {
                extents: [
                    2.0 * half_extents.x,
                    2.0 * half_extents.y,
                    2.0 * half_extents.z,
                ],
            },
            format!("box_{index}"),
        ),
        CollisionGeometry::Cylinder { radius, length } => (
            ReplayShapeKind::Cylinder {
                radius: *radius,
                height: *length,
            },
            format!("cylinder_{index}"),
        ),
        // A reduced hull is written as a reference to the mesh it came from,
        // so the replay shows the asset's own geometry. The hull's vertices are
        // what the simulation contacted, and they are a subset of that mesh's,
        // so the reference is accurate about provenance without claiming the
        // replay renders the exact collision shape.
        CollisionGeometry::ConvexHull { source, .. } => (
            ReplayShapeKind::MeshReference {
                path: source.clone(),
            },
            format!("hull_{index}"),
        ),
        CollisionGeometry::Mesh { content_id, .. } => (
            ReplayShapeKind::MeshReference {
                path: content_id.clone(),
            },
            format!("mesh_{index}"),
        ),
    };
    ReplayShape {
        name,
        kind,
        translation: [
            shape.pose.translation.x,
            shape.pose.translation.y,
            shape.pose.translation.z,
        ],
        orientation: [
            shape.pose.rotation.x,
            shape.pose.rotation.y,
            shape.pose.rotation.z,
            shape.pose.rotation.w,
        ],
        physics_only: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use robot_usd::replay::write_replay_usda;
    use robot_usd::usda::parse_stage;
    use robot_usd::value::Value;

    /// Widths of one G1 floating-base entity: 7 + 29 positions, 6 + 29
    /// velocities, 29 actuated hinges.
    const Q_WIDTH: usize = 36;
    const DOF_WIDTH: usize = 35;
    const ACTUATED_WIDTH: usize = 29;

    fn g1() -> RobotProfile {
        robot_model::fixtures::unitree_g1_29dof_floating_base().expect("the G1 fixture")
    }

    /// One entity's own span of a step: a root at `x`, every hinge at `hinge`.
    fn span(x: f64, hinge: f64) -> (Vec<f64>, Vec<f64>) {
        let mut q = vec![x, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0];
        q.extend(std::iter::repeat_n(hinge, ACTUATED_WIDTH));
        let qd = vec![0.0; DOF_WIDTH];
        (q, qd)
    }

    /// A two-entity step: the spans concatenated in entity order.
    fn two_entity_step(xs: [f64; 2], hinges: [f64; 2]) -> CapturedStep {
        let mut q = Vec::new();
        let mut qd = Vec::new();
        for (x, hinge) in xs.into_iter().zip(hinges) {
            let (one_q, one_qd) = span(x, hinge);
            q.extend(one_q);
            qd.extend(one_qd);
        }
        CapturedStep {
            tau: vec![0.0; qd.len()],
            limit_torque: vec![0.0; qd.len()],
            limit_fraction: vec![Some(0.5); 2 * ACTUATED_WIDTH],
            q,
            qd,
        }
    }

    fn entities<'a>(profile: &'a RobotProfile, names: [&str; 2]) -> Vec<CapturedEntity<'a>> {
        names
            .into_iter()
            .map(|name| CapturedEntity {
                name: Some(name.to_owned()),
                profile,
                visuals: &[],
            })
            .collect()
    }

    fn pelvis_track<'a>(replay: &'a Replay, entity: &str) -> &'a ReplayLink {
        let ReplayTracks::Entities(list) = &replay.tracks else {
            panic!("expected the entity-grouped layout");
        };
        list.iter()
            .find(|e| e.name == entity)
            .unwrap_or_else(|| panic!("entity {entity}"))
            .links
            .iter()
            .find(|l| l.name == "pelvis")
            .expect("the pelvis track")
    }

    #[test]
    fn one_unnamed_entity_keeps_the_flat_entity_less_layout_of_adr_0015() {
        let profile = g1();
        let step = two_entity_step([0.0, 0.0], [0.0, 0.0]);
        let one = CapturedStep {
            q: step.q[..Q_WIDTH].to_vec(),
            qd: step.qd[..DOF_WIDTH].to_vec(),
            tau: vec![0.0; DOF_WIDTH],
            limit_torque: vec![0.0; DOF_WIDTH],
            limit_fraction: vec![Some(0.5); ACTUATED_WIDTH],
        };
        let replay = build(
            &[CapturedEntity {
                name: None,
                profile: &profile,
                visuals: &[],
            }],
            &[one],
            100.0,
            None,
        )
        .expect("the one-entity replay builds");
        assert!(matches!(replay.tracks, ReplayTracks::Flat { .. }));
    }

    #[test]
    fn each_entity_is_posed_from_its_own_root_span_not_from_entity_zeros() {
        let profile = g1();
        let steps = vec![
            two_entity_step([0.0, 1.5], [0.0, 0.0]),
            two_entity_step([0.1, 1.6], [0.0, 0.0]),
        ];
        let replay = build(&entities(&profile, ["red", "blue"]), &steps, 100.0, None)
            .expect("the two-entity replay builds");
        // The red pelvis follows the first span, the blue pelvis the second.
        // Before the entity dimension both read `q[0..7]`, so blue sat on red.
        assert_eq!(
            pelvis_track(&replay, "red")
                .translation
                .iter()
                .map(|t| t[0])
                .collect::<Vec<_>>(),
            vec![0.0, 0.1]
        );
        assert_eq!(
            pelvis_track(&replay, "blue")
                .translation
                .iter()
                .map(|t| t[0])
                .collect::<Vec<_>>(),
            vec![1.5, 1.6]
        );
    }

    #[test]
    fn each_entity_reads_its_own_hinge_values() {
        let profile = g1();
        let steps = vec![two_entity_step([0.0, 1.5], [0.2, -0.3])];
        let replay = build(&entities(&profile, ["red", "blue"]), &steps, 100.0, None)
            .expect("the two-entity replay builds");
        let ReplayTracks::Entities(list) = &replay.tracks else {
            panic!("expected the entity-grouped layout");
        };
        assert_eq!(list[0].joints[0].position, vec![0.2]);
        assert_eq!(list[1].joints[0].position, vec![-0.3]);
    }

    #[test]
    fn the_root_pose_comes_from_the_free_joints_own_offset_not_from_the_first_joint() {
        // The fixture puts the free joint first. A scene need not, so move it
        // behind one hinge and check the root pose follows it.
        let mut profile = g1();
        let free = profile.joints.remove(0);
        // Behind the first *actuated* joint: a fixed joint takes no `q` slot,
        // so moving the root behind one would not shift its offset at all.
        let after = profile
            .joints
            .iter()
            .position(|j| j.kind.is_actuated())
            .expect("the G1 has an actuated joint")
            + 1;
        profile.joints.insert(after, free);
        let mut step = two_entity_step([0.0, 0.0], [0.0, 0.0]);
        // Entity 0's span is now [hinge, root(7), hinge * 28]; put the root at
        // x = 2.0 at its real offset and leave q[0] a hinge value.
        step.q[0] = 0.4;
        step.q[1] = 2.0;
        step.q[2] = 0.0;
        step.q[3] = 0.8;
        step.q[4] = 1.0;
        step.q[5] = 0.0;
        step.q[6] = 0.0;
        step.q[7] = 0.0;
        let replay = build(&entities(&profile, ["red", "blue"]), &[step], 100.0, None)
            .expect("the replay builds with a non-leading free joint");
        assert_eq!(pelvis_track(&replay, "red").translation[0][0], 2.0);
    }

    #[test]
    fn an_entity_without_a_floating_base_is_refused_by_its_name() {
        let fixed = robot_model::fixtures::unitree_g1_29dof().expect("the fixed-base G1");
        let floating = g1();
        let list = vec![
            CapturedEntity {
                name: Some("red".to_owned()),
                profile: &floating,
                visuals: &[],
            },
            CapturedEntity {
                name: Some("blue".to_owned()),
                profile: &fixed,
                visuals: &[],
            },
        ];
        let error = build(&list, &[], 100.0, None).expect_err("a fixed base is refused");
        assert_eq!(
            error,
            "entity blue has no floating base for the replay to pose from"
        );
    }

    #[test]
    fn a_replay_with_no_entities_is_refused() {
        assert_eq!(
            build(&[], &[], 100.0, None).expect_err("no entities is refused"),
            "a replay needs at least one entity"
        );
    }

    #[test]
    fn an_unnamed_entity_among_several_is_refused_rather_than_written_flat() {
        let profile = g1();
        let list = vec![
            CapturedEntity {
                name: Some("red".to_owned()),
                profile: &profile,
                visuals: &[],
            },
            CapturedEntity {
                name: None,
                profile: &profile,
                visuals: &[],
            },
        ];
        assert_eq!(
            build(&list, &[], 100.0, None).expect_err("an unnamed entity is refused"),
            "entity 1 of 2 has no name, and a multi-entity replay names every entity"
        );
    }

    #[test]
    fn a_step_too_short_for_the_entity_spans_is_refused_rather_than_indexed() {
        let profile = g1();
        let mut step = two_entity_step([0.0, 1.5], [0.0, 0.0]);
        step.q.truncate(Q_WIDTH + 3);
        let error = build(&entities(&profile, ["red", "blue"]), &[step], 100.0, None)
            .expect_err("a short q is refused");
        assert_eq!(
            error,
            format!(
                "step 0 has {} positions, the replay layout of 2 entities needs {}",
                Q_WIDTH + 3,
                2 * Q_WIDTH
            )
        );
    }

    #[test]
    fn a_two_entity_replay_round_trips_each_entitys_own_time_samples() {
        let profile = g1();
        let steps = vec![
            two_entity_step([0.0, 1.5], [0.1, -0.1]),
            two_entity_step([0.1, 1.6], [0.2, -0.2]),
        ];
        let replay = build(&entities(&profile, ["red", "blue"]), &steps, 100.0, None)
            .expect("the two-entity replay builds");
        let text = write_replay_usda(&replay).expect("the layer writes");
        let stage = parse_stage(&text).expect("the layer parses back");
        let root = stage
            .prims
            .iter()
            .find(|p| p.name == "replay")
            .expect("the replay prim");
        let ReplayTracks::Entities(list) = &replay.tracks else {
            panic!("expected the entity-grouped layout");
        };
        for entity in list {
            let prim = root.child(&entity.name).expect("the entity prim");
            let links = prim.child("links").expect("the links scope");
            assert_eq!(links.children.len(), entity.links.len());
            for link in &entity.links {
                let samples = links
                    .child(&link.name)
                    .expect("the link prim")
                    .property("xformOp:translate")
                    .expect("the translate attribute")
                    .time_samples
                    .as_ref()
                    .expect("its time samples");
                assert_eq!(samples.len(), link.translation.len());
                for (frame, (time, value)) in samples.iter().enumerate() {
                    assert_eq!(*time, frame as f64);
                    let Value::Vec3d(read) = value else {
                        panic!("a translate sample is not a double3: {value:?}");
                    };
                    // Display is shortest round-trip, so metres come back exactly.
                    assert_eq!(*read, link.translation[frame]);
                }
            }
            let joints = prim.child("joints").expect("the joints scope");
            for joint in &entity.joints {
                let samples = joints
                    .child(&joint.name)
                    .expect("the joint prim")
                    .property("state:angular:physics:position")
                    .expect("the joint position attribute")
                    .time_samples
                    .as_ref()
                    .expect("its time samples");
                for (frame, (_, value)) in samples.iter().enumerate() {
                    let Value::Double(read) = value else {
                        panic!("a joint sample is not a double: {value:?}");
                    };
                    // Radians in the replay, degrees in the layer: 1e-12 rad.
                    assert!(
                        (read.to_radians() - joint.position[frame]).abs() < 1e-12,
                        "{read} deg vs {} rad",
                        joint.position[frame]
                    );
                }
            }
        }
        // The two entities hold different trajectories, not one shared one.
        assert_ne!(
            pelvis_track(&replay, "red").translation,
            pelvis_track(&replay, "blue").translation
        );
    }
}
