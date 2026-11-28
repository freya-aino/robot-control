//! Interaction volumes: named regions that produce signals and never forces.
//!
//! SPECS.md Section 9.8.4, and `robot-sim`'s
//! `specs/13-multi-entity-worlds.md` section 13.4 for the physics side. A
//! volume is geometry the simulator *asks questions of* — is this point
//! inside, did this body enter, which surface was struck — and is not part of
//! the dynamics. It reuses [`CollisionGeometry`] and [`RigidPose`] deliberately
//! rather than introducing a second geometry vocabulary: a scoring zone over a
//! robot's torso is the same shape language as the collider on that torso, so
//! an author describes one thing in one way.
//!
//! What a volume cannot do is the whole point, and it is why this type carries
//! no mass, no inertia, no contact parameters and no force of any kind:
//!
//! * Section 9.8.4 item 4 — evaluation is a pure query over the post-step
//!   state and MUST NOT alter position, velocity, an applied force or the
//!   solver's constraint set. The acceptance row (A-59) is bitwise equality
//!   between a run with volumes declared and the same run without them.
//! * Section 9.8.5 item 2 — a volume may *label* the surface a contact struck,
//!   but attribution comes from the solver's own impulses. Overlap without an
//!   impulse is a geometric coincidence and is not a hit.
//!
//! If a behavior needs a volume to influence dynamics, it is a collider or a
//! constraint and is declared as one.
//!
//! # What is here and what is not
//!
//! This module holds the *declaration* — the kinds, the attachment, the
//! validation, and the one query that needs nothing but arithmetic
//! ([`InteractionVolume::contains_point`] for the three bounded primitives).
//! The hull and mesh cases, entry/exit over time, and volume-against-collider
//! overlap belong to `robot-sim`'s proximity machinery, which this crate sits
//! below; [`InteractionVolume::contains_point`] returns `None` for them rather
//! than guessing, and step 13 section 13.4 item 3 is the requirement that they
//! reuse the existing queries instead of growing new ones (`TODO(ME-23)`).

use core::fmt;

use robot_types::frames::Vec3;
use robot_types::ids::{LinkId, Name};

use crate::link::CollisionGeometry;
use crate::pose::RigidPose;

/// What a volume means. SPECS.md Section 9.8.4 item 3: the kind fixes the
/// interpretation, and nothing else interprets it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VolumeKind {
    /// Reports occupancy, and entry and exit, for a tested point, body or
    /// collider. The general case: a trigger region in a scene, a reach
    /// envelope, a keep-out area used as a signal rather than a wall.
    Region,
    /// Labels a part of an entity's surface, so that a contact which happened
    /// there can be named. A zone scores nothing by itself (Section 9.8.5
    /// item 2).
    Zone,
    /// Reports an entity leaving or entering a declared area of the scene —
    /// the ring boundary of Section 9.8.5 item 3, as a signal the rule set
    /// reads.
    Boundary,
}

impl VolumeKind {
    /// The canonical identifier used in records and declarations.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Region => "region",
            Self::Zone => "zone",
            Self::Boundary => "boundary",
        }
    }
}

impl fmt::Display for VolumeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.id())
    }
}

/// What frame a volume's pose is relative to.
///
/// SPECS.md Section 9.8.4 item 2: a volume attached to a link moves with that
/// link, "transformed by exactly the kinematics that transforms that link's
/// colliders"; a volume attached to the scene is static.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VolumeAttachment {
    /// Moves with a link of the owning entity's profile.
    Link(LinkId),
    /// Fixed in the scene's world frame.
    Scene,
}

/// One declared interaction volume.
#[derive(Clone, PartialEq, Debug)]
pub struct InteractionVolume {
    /// Stable name, unique within its [`VolumeSet`]. The name is what a rule
    /// set, a report or an observation field refers to.
    pub name: Name,
    /// What it means.
    pub kind: VolumeKind,
    /// Its geometry, in the same vocabulary as a collider.
    pub geometry: CollisionGeometry,
    /// Pose of the volume's frame relative to its attachment's frame.
    pub pose: RigidPose,
    /// Where it is attached.
    pub attachment: VolumeAttachment,
}

/// Why a volume or a set of volumes was refused.
#[derive(Clone, PartialEq, Debug)]
pub enum VolumeError {
    /// The geometry's own parameters are invalid.
    InvalidGeometry {
        /// The volume.
        volume: Name,
    },
    /// The pose is not finite.
    InvalidPose {
        /// The volume.
        volume: Name,
    },
    /// A zone was attached to the scene rather than to a link.
    ///
    /// A zone labels part of an *entity's* surface (Section 9.8.4 item 3), so
    /// a scene-attached zone would label nothing and could never be struck.
    SceneAttachedZone {
        /// The volume.
        volume: Name,
    },
    /// A volume names a link the profile does not have.
    UnknownLink {
        /// The volume.
        volume: Name,
        /// The link it named.
        link: LinkId,
    },
    /// Two volumes in one set share a name.
    DuplicateName {
        /// The repeated name.
        name: Name,
    },
}

impl fmt::Display for VolumeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidGeometry { volume } => {
                write!(f, "volume {volume} has invalid geometry parameters")
            }
            Self::InvalidPose { volume } => write!(f, "volume {volume} has a non-finite pose"),
            Self::SceneAttachedZone { volume } => write!(
                f,
                "volume {volume} is a zone attached to the scene; a zone labels an entity's surface"
            ),
            Self::UnknownLink { volume, link } => {
                write!(f, "volume {volume} names {link}, which the profile has not")
            }
            Self::DuplicateName { name } => write!(f, "two volumes are named {name}"),
        }
    }
}

impl core::error::Error for VolumeError {}

impl InteractionVolume {
    /// Checks this volume's internal consistency, independent of any profile.
    ///
    /// # Errors
    ///
    /// [`VolumeError`], naming the volume.
    pub fn validate(&self) -> Result<(), VolumeError> {
        if !self.geometry.is_valid() {
            return Err(VolumeError::InvalidGeometry {
                volume: self.name.clone(),
            });
        }
        if !self.pose.is_finite() {
            return Err(VolumeError::InvalidPose {
                volume: self.name.clone(),
            });
        }
        if self.kind == VolumeKind::Zone && self.attachment == VolumeAttachment::Scene {
            return Err(VolumeError::SceneAttachedZone {
                volume: self.name.clone(),
            });
        }
        Ok(())
    }

    /// The link this volume moves with, if it is attached to one.
    #[must_use]
    pub const fn link(&self) -> Option<LinkId> {
        match self.attachment {
            VolumeAttachment::Link(id) => Some(id),
            VolumeAttachment::Scene => None,
        }
    }

    /// Whether `point`, given in the volume's *own* frame, is inside the
    /// volume.
    ///
    /// `None` means "this shape needs the collision pipeline": a convex hull
    /// or an unreduced mesh is answered by `robot-sim`'s proximity queries
    /// (step 13 section 13.4 item 3), not by arithmetic here. Returning `None`
    /// rather than a bounding-box approximation is deliberate — a zone that
    /// silently became its bounding box would attribute hits to surfaces that
    /// were never struck.
    ///
    /// The boundary counts as inside, so a point exactly on a sphere's surface
    /// is occupancy. Entry and exit are a function of two states and are not
    /// this query's business.
    #[must_use]
    pub fn contains_point(&self, point: Vec3) -> Option<bool> {
        match &self.geometry {
            CollisionGeometry::Sphere { radius } => Some(point.norm() <= *radius),
            CollisionGeometry::Box { half_extents } => Some(
                point.x.abs() <= half_extents.x
                    && point.y.abs() <= half_extents.y
                    && point.z.abs() <= half_extents.z,
            ),
            // A cylinder is Z-aligned about its own frame's origin, the same
            // convention `link::CollisionGeometry::Cylinder` carries for a
            // collider.
            CollisionGeometry::Cylinder { radius, length } => {
                let radial = (point.x * point.x + point.y * point.y).sqrt();
                Some(radial <= *radius && point.z.abs() <= length / 2.0)
            }
            CollisionGeometry::ConvexHull { .. } | CollisionGeometry::Mesh { .. } => None,
        }
    }

    /// Whether a point given in the volume's *attachment* frame is inside.
    ///
    /// The attachment frame is the link's frame for a link-attached volume and
    /// the world frame for a scene-attached one, so this is the query a caller
    /// that has already placed the link performs. `None` as in
    /// [`InteractionVolume::contains_point`].
    #[must_use]
    pub fn contains_point_in_attachment_frame(&self, point: Vec3) -> Option<bool> {
        self.contains_point(self.pose.inverse().apply(point))
    }
}

/// Every volume of one entity or scene, validated as a whole.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct VolumeSet {
    volumes: Vec<InteractionVolume>,
}

impl VolumeSet {
    /// Validates and takes ownership of a set of volumes.
    ///
    /// Names must be unique, because a name is what a rule set and an
    /// observation field refer to. An empty set is valid: most scenes declare
    /// no volumes, and Section 9.8.4 adds a capability rather than an
    /// obligation.
    ///
    /// # Errors
    ///
    /// [`VolumeError`], naming the volume at fault.
    pub fn new(volumes: Vec<InteractionVolume>) -> Result<Self, VolumeError> {
        for (i, v) in volumes.iter().enumerate() {
            v.validate()?;
            if volumes[..i].iter().any(|other| other.name == v.name) {
                return Err(VolumeError::DuplicateName {
                    name: v.name.clone(),
                });
            }
        }
        Ok(Self { volumes })
    }

    /// Checks every link-attached volume against the links a profile declares.
    ///
    /// Kept separate from [`VolumeSet::new`] so a scene's volumes can be read
    /// and validated before any entity is placed in it, which is what
    /// Section 9.8.1 item 3's interchangeability needs.
    ///
    /// # Errors
    ///
    /// [`VolumeError::UnknownLink`], naming the volume and the link.
    pub fn check_links(&self, link_count: usize) -> Result<(), VolumeError> {
        for v in &self.volumes {
            if let Some(link) = v.link() {
                if link.as_usize() >= link_count {
                    return Err(VolumeError::UnknownLink {
                        volume: v.name.clone(),
                        link,
                    });
                }
            }
        }
        Ok(())
    }

    /// The volumes, in declaration order.
    #[must_use]
    pub fn volumes(&self) -> &[InteractionVolume] {
        &self.volumes
    }

    /// Whether the set is empty, which is the ordinary case.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.volumes.is_empty()
    }

    /// How many volumes there are.
    #[must_use]
    pub fn len(&self) -> usize {
        self.volumes.len()
    }

    /// The volume with this name.
    #[must_use]
    pub fn by_name(&self, name: &str) -> Option<&InteractionVolume> {
        self.volumes.iter().find(|v| v.name.as_str() == name)
    }

    /// Every volume of one kind, in declaration order.
    #[must_use]
    pub fn of_kind(&self, kind: VolumeKind) -> Vec<&InteractionVolume> {
        self.volumes.iter().filter(|v| v.kind == kind).collect()
    }

    /// Every volume attached to one link, in declaration order.
    #[must_use]
    pub fn on_link(&self, link: LinkId) -> Vec<&InteractionVolume> {
        self.volumes
            .iter()
            .filter(|v| v.link() == Some(link))
            .collect()
    }

    /// Whether any volume needs the collision pipeline to be evaluated, i.e.
    /// carries a hull or an unreduced mesh.
    ///
    /// A caller that cannot answer those shapes — anything below `robot-sim` —
    /// uses this to refuse by name instead of silently reporting no occupancy.
    #[must_use]
    pub fn needs_proximity_queries(&self) -> bool {
        self.volumes.iter().any(|v| {
            matches!(
                v.geometry,
                CollisionGeometry::ConvexHull { .. } | CollisionGeometry::Mesh { .. }
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use robot_types::frames::Quat;

    fn name(s: &str) -> Name {
        Name::new(s).unwrap()
    }

    fn sphere(
        n: &str,
        radius: f64,
        kind: VolumeKind,
        attachment: VolumeAttachment,
    ) -> InteractionVolume {
        InteractionVolume {
            name: name(n),
            kind,
            geometry: CollisionGeometry::Sphere { radius },
            pose: RigidPose::IDENTITY,
            attachment,
        }
    }

    #[test]
    fn a_volume_reuses_the_collider_vocabulary_and_validates() {
        let v = sphere(
            "head_zone",
            0.12,
            VolumeKind::Zone,
            VolumeAttachment::Link(LinkId::new(3)),
        );
        v.validate().unwrap();
        assert_eq!(v.link(), Some(LinkId::new(3)));
        assert_eq!(v.kind.to_string(), "zone");
    }

    #[test]
    fn occupancy_is_arithmetic_for_the_bounded_primitives() {
        let s = sphere("r", 1.0, VolumeKind::Region, VolumeAttachment::Scene);
        assert_eq!(s.contains_point(Vec3::new(0.5, 0.5, 0.5)), Some(true));
        assert_eq!(s.contains_point(Vec3::new(1.0, 0.0, 0.0)), Some(true)); // the surface is inside
        assert_eq!(s.contains_point(Vec3::new(1.001, 0.0, 0.0)), Some(false));

        let mut b = s.clone();
        b.geometry = CollisionGeometry::Box {
            half_extents: Vec3::new(1.0, 2.0, 3.0),
        };
        assert_eq!(b.contains_point(Vec3::new(-0.9, 1.9, 2.9)), Some(true));
        assert_eq!(b.contains_point(Vec3::new(-0.9, 2.1, 0.0)), Some(false));

        let mut c = s.clone();
        c.geometry = CollisionGeometry::Cylinder {
            radius: 1.0,
            length: 2.0,
        };
        assert_eq!(c.contains_point(Vec3::new(0.7, 0.7, 0.9)), Some(true));
        assert_eq!(c.contains_point(Vec3::new(0.8, 0.8, 0.0)), Some(false)); // radial 1.13
        assert_eq!(c.contains_point(Vec3::new(0.0, 0.0, 1.1)), Some(false)); // past the cap
    }

    #[test]
    fn a_hull_or_mesh_volume_declines_to_guess() {
        let mut v = sphere(
            "torso",
            1.0,
            VolumeKind::Zone,
            VolumeAttachment::Link(LinkId::new(0)),
        );
        v.geometry = CollisionGeometry::ConvexHull {
            points: vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
            ],
            source: "sha256:0".to_owned(),
        };
        // Inside the tetrahedron by any reading, and still `None`: this crate
        // does not own the query, and a bounding-box guess would attribute a
        // hit to a surface that was never struck.
        assert_eq!(v.contains_point(Vec3::new(0.1, 0.1, 0.1)), None);
        let set = VolumeSet::new(vec![v]).unwrap();
        assert!(set.needs_proximity_queries());
    }

    #[test]
    fn the_pose_places_the_volume_in_its_attachment_frame() {
        let mut v = sphere("pad", 0.1, VolumeKind::Region, VolumeAttachment::Scene);
        v.pose = RigidPose::new(Vec3::new(1.0, 0.0, 0.0), Quat::IDENTITY);
        // The volume's own frame is centred on (1, 0, 0) of the attachment.
        assert_eq!(
            v.contains_point_in_attachment_frame(Vec3::new(1.05, 0.0, 0.0)),
            Some(true)
        );
        assert_eq!(
            v.contains_point_in_attachment_frame(Vec3::new(0.0, 0.0, 0.0)),
            Some(false)
        );
    }

    #[test]
    fn a_degenerate_or_misattached_volume_is_refused_by_name() {
        let mut bad = sphere("z", 0.0, VolumeKind::Region, VolumeAttachment::Scene);
        assert_eq!(
            bad.validate(),
            Err(VolumeError::InvalidGeometry { volume: name("z") })
        );
        bad.geometry = CollisionGeometry::Sphere { radius: 0.1 };
        bad.pose = RigidPose::new(Vec3::new(f64::NAN, 0.0, 0.0), Quat::IDENTITY);
        assert_eq!(
            bad.validate(),
            Err(VolumeError::InvalidPose { volume: name("z") })
        );
        // A zone must label an entity's surface.
        let zone = sphere("ring", 1.0, VolumeKind::Zone, VolumeAttachment::Scene);
        assert_eq!(
            zone.validate(),
            Err(VolumeError::SceneAttachedZone {
                volume: name("ring")
            })
        );
        // A boundary, by contrast, belongs to the scene and is fine there.
        sphere("edge", 3.0, VolumeKind::Boundary, VolumeAttachment::Scene)
            .validate()
            .unwrap();
    }

    #[test]
    fn a_set_refuses_duplicate_names_and_unknown_links() {
        let a = sphere("pad", 0.1, VolumeKind::Region, VolumeAttachment::Scene);
        let b = sphere("pad", 0.2, VolumeKind::Region, VolumeAttachment::Scene);
        assert_eq!(
            VolumeSet::new(vec![a.clone(), b]).unwrap_err(),
            VolumeError::DuplicateName { name: name("pad") }
        );

        let far = sphere(
            "glove",
            0.1,
            VolumeKind::Zone,
            VolumeAttachment::Link(LinkId::new(99)),
        );
        let set = VolumeSet::new(vec![a, far]).unwrap();
        assert_eq!(set.len(), 2);
        assert!(set.check_links(100).is_ok());
        assert_eq!(
            set.check_links(30).unwrap_err(),
            VolumeError::UnknownLink {
                volume: name("glove"),
                link: LinkId::new(99),
            }
        );
    }

    #[test]
    fn a_set_indexes_by_name_kind_and_link() {
        let set = VolumeSet::new(vec![
            sphere(
                "head",
                0.1,
                VolumeKind::Zone,
                VolumeAttachment::Link(LinkId::new(1)),
            ),
            sphere(
                "glove_l",
                0.05,
                VolumeKind::Zone,
                VolumeAttachment::Link(LinkId::new(2)),
            ),
            sphere("ring", 3.0, VolumeKind::Boundary, VolumeAttachment::Scene),
        ])
        .unwrap();
        assert_eq!(set.of_kind(VolumeKind::Zone).len(), 2);
        assert_eq!(set.of_kind(VolumeKind::Boundary).len(), 1);
        assert_eq!(set.on_link(LinkId::new(2)).len(), 1);
        assert_eq!(
            set.by_name("ring").map(|v| v.kind),
            Some(VolumeKind::Boundary)
        );
        assert!(set.by_name("absent").is_none());
        assert!(!set.needs_proximity_queries());
        assert!(VolumeSet::default().is_empty());
    }
}
