//! Scene composition: the entities a simulated scene declares, and where each
//! one starts.
//!
//! SPECS.md Section 9.8.1, and `robot-sim`'s
//! `specs/13-multi-entity-worlds.md` sections 13.1 and 13.3 for the physics
//! side. Section 9.8.1 item 5 accepts either a multi-root [`RobotProfile`] or
//! "an explicit composition type above `RobotProfile`"; the choice was C-31,
//! resolved 2026-11-28 in favour of an explicit composition above the profile
//! (`docs/decisions/0029-entity-composition-above-the-profile.md`), and this
//! module is that composition. [`RobotProfile`] is untouched: it still
//! declares one `root_link` and its validation still rejects any link not
//! reachable from it, and the second tree is composed *above* it rather than
//! by relaxing that check.
//!
//! Item 5 as a whole is still unsatisfied, so `TODO(ME-05)` stays — but what
//! is unsatisfied is no longer the question this module answers. The compiled
//! model carries the per-entity spans, and the world state, the sensors and
//! the replay writers take an entity index (`World::from_profiles`,
//! `SensorSuite::new_for_entity`, `ReplayTracks::Entities`). What remains is
//! the clause's **observation extractors**: nothing in `robot-learn`,
//! `robot_sim::batch` or `robot_sim::backend` takes an entity index. The
//! per-entity diagnostics have not been audited clause by clause and are
//! claimed neither way here.
//!
//! The shape of the decision follows from the clauses:
//!
//! * Section 9.8.1 item 3 — "an entity is a named instance of a robot profile
//!   with a root placement and nothing else. The scene supplies the placement;
//!   the entity supplies the body." So [`SceneComposition`] owns the
//!   placements and the profile it names stays exactly as it was imported: the
//!   same [`RobotProfile`] value placed twice gives two entities differing
//!   only in identity and placement.
//! * Section 9.8.1 item 3, second half — "a scene MUST be usable with any set
//!   of entities whose placements it can satisfy, so that an environment is
//!   interchangeable between entity sets and an entity set is interchangeable
//!   between environments." That is expressed by *absence* of coupling: no
//!   field of a profile refers to a scene, and no [`RootPlacement`] refers to
//!   a profile. Nothing here can be written that would make a profile scene-
//!   dependent.
//! * Section 9.8.1 item 4 — a placement is a declared starting pose for the
//!   entity's root body, "optionally named so a rule set or curriculum can
//!   refer to it (for example two facing placements at a declared
//!   separation)". The name is part of the declaration, so it round-trips
//!   unchanged.
//! * Section 9.8.1 item 5 — a stable entity order "recorded in the compiled
//!   model". Declaration order *is* the entity order and
//!   [`robot_types::ids::EntityId`] is the index into it; the one-entity case
//!   remains available as [`SceneComposition::single`], which is the present
//!   single-entity path with nothing added.
//!
//! # What is here and what is not
//!
//! The declaration, and its refusals. Applying a placement is not this
//! crate's work: it enters a simulation as the root body's initial `q`
//! (`robot-sim` spec 13.1 item 3), so nothing here composes a placement with
//! kinematics, compiles a model, or partitions a state vector. Reading a
//! multi-entity scene *out of USD* is also a later unit;
//! [`crate::usd::import_fixed_base_at`] and [`crate::usd::articulation_roots`]
//! already supply the per-prim-path profiles a reader would assemble into a
//! [`SceneComposition`].
//!
//! The whole of Section 9.8 must be removable (Section 9.8.6 item 3), so this
//! module sits behind the default-on `multi-entity` feature: deleting it
//! leaves the single-entity crate unchanged.

use core::fmt;

use robot_types::ids::{EntityId, Name};

use crate::pose::RigidPose;
use crate::profile::{ProfileError, RobotProfile};

/// A declared starting pose for one entity's root body.
///
/// SPECS.md Section 9.8.1 item 4. The pose is in the scene's world frame,
/// under the conventions of Appendix A.3, and it is a *declaration*: a
/// randomized placement draws from a declared distribution recorded in the
/// run record (Section 9.2), which is the sampler's job and not this type's.
#[derive(Clone, PartialEq, Debug)]
pub struct RootPlacement {
    /// An optional name for the placement itself, so a rule set or a
    /// curriculum can refer to it — "the red corner", "the facing pair at
    /// 1.2 m" — without hard-coding an entity index.
    pub name: Option<Name>,
    /// The starting pose of the root body.
    pub pose: RigidPose,
}

impl RootPlacement {
    /// An unnamed placement at `pose`.
    #[must_use]
    pub const fn at(pose: RigidPose) -> Self {
        Self { name: None, pose }
    }

    /// A named placement at `pose`.
    #[must_use]
    pub const fn named(name: Name, pose: RigidPose) -> Self {
        Self {
            name: Some(name),
            pose,
        }
    }
}

/// One named instance of a robot profile with a root placement, and nothing
/// else.
///
/// SPECS.md Section 9.8.1 item 3, which is the whole definition of an entity:
/// "the scene supplies the placement; the entity supplies the body". There is
/// deliberately no third field — no per-entity override of the profile, no
/// scene back-reference — because either would make a profile depend on the
/// scene it is placed in, which the same clause forbids.
#[derive(Clone, PartialEq, Debug)]
pub struct EntityDecl {
    /// The entity's name, unique within its [`SceneComposition`]. This is the
    /// identity an agent binds to (Section 9.8.2) and what a record names;
    /// it is *not* the profile's name, because two entities of a symmetric
    /// bout share one profile.
    pub name: Name,
    /// The body. Carried unchanged from import: two entities built from one
    /// source layer differ only in identity and placement (Section 9.8.1
    /// item 2, `robot-sim` spec 13.3 item 2).
    pub profile: RobotProfile,
    /// Where its root body starts.
    pub placement: RootPlacement,
}

impl EntityDecl {
    /// An entity from its three parts.
    ///
    /// Validation happens in [`SceneComposition::new`], which is the only
    /// place that can also check the composition-wide rules (uniqueness, a
    /// non-empty scene) and so is the single refusal point.
    #[must_use]
    pub const fn new(name: Name, profile: RobotProfile, placement: RootPlacement) -> Self {
        Self {
            name,
            profile,
            placement,
        }
    }
}

/// Why a scene composition was refused.
///
/// One variant per refusal, each naming the entity it is about: SPECS.md
/// Section 7.1's "rejected explicitly rather than silently dropped", applied
/// to the composition layer. Nothing here is normalised — a non-finite
/// placement is not clamped, a duplicate name is not suffixed.
#[derive(Clone, PartialEq, Debug)]
pub enum CompositionError {
    /// The entity list was empty.
    ///
    /// A scene with no entity has no state to partition and no entity order
    /// to record (Section 9.8.1 item 5). Static scenery is `import_environment`
    /// in `robot-sim`, not an entity set.
    NoEntities,
    /// Two entities share a name.
    DuplicateEntityName {
        /// The repeated name.
        name: Name,
        /// The index of the later entity.
        index: usize,
    },
    /// An entity's profile failed [`RobotProfile::validate`].
    ///
    /// The composition layer adds no validation of its own to a profile and
    /// weakens none: the single-root reachability check is reported here
    /// verbatim, attributed to the entity that carried it.
    InvalidProfile {
        /// The entity.
        entity: Name,
        /// Its index in the declared order.
        index: usize,
        /// What the profile's own validation said.
        source: ProfileError,
    },
    /// A placement's pose is not finite.
    NonFinitePlacement {
        /// The entity.
        entity: Name,
        /// Its index in the declared order.
        index: usize,
        /// The placement's own name, if it was named.
        placement: Option<Name>,
    },
}

impl fmt::Display for CompositionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoEntities => f.write_str("a scene composition declares no entity"),
            Self::DuplicateEntityName { name, index } => {
                write!(f, "entity {index} repeats the entity name {name}")
            }
            Self::InvalidProfile {
                entity,
                index,
                source,
            } => write!(
                f,
                "entity {entity} (index {index}) has an invalid profile: {source}"
            ),
            Self::NonFinitePlacement {
                entity,
                index,
                placement,
            } => match placement {
                Some(p) => write!(
                    f,
                    "entity {entity} (index {index}) has a non-finite root placement {p}"
                ),
                None => write!(
                    f,
                    "entity {entity} (index {index}) has a non-finite root placement"
                ),
            },
        }
    }
}

impl core::error::Error for CompositionError {}

/// A scene's entities, in a stable declared order.
///
/// SPECS.md Section 9.8.1 item 5: "a stable entity order recorded in the
/// compiled model". The order is the declaration order, and
/// [`EntityId`] is the index into it — which is why the `Vec` is private.
/// Reordering or extending a composition after construction would silently
/// invalidate every `EntityId`, every per-entity state span and every
/// agent-to-entity binding derived from it, so there is no mutator: a
/// different entity set is a different [`SceneComposition`].
#[derive(Clone, PartialEq, Debug)]
pub struct SceneComposition {
    entities: Vec<EntityDecl>,
}

impl SceneComposition {
    /// Validates and takes ownership of a declared entity set.
    ///
    /// Declaration order is preserved exactly: this constructor never sorts,
    /// deduplicates or renames.
    ///
    /// # Errors
    ///
    /// [`CompositionError`], naming the entity at fault: [`CompositionError::NoEntities`]
    /// for an empty list, [`CompositionError::DuplicateEntityName`],
    /// [`CompositionError::InvalidProfile`] carrying the profile's own
    /// [`ProfileError`], and [`CompositionError::NonFinitePlacement`].
    pub fn new(entities: Vec<EntityDecl>) -> Result<Self, CompositionError> {
        if entities.is_empty() {
            return Err(CompositionError::NoEntities);
        }
        for (index, e) in entities.iter().enumerate() {
            if entities[..index].iter().any(|other| other.name == e.name) {
                return Err(CompositionError::DuplicateEntityName {
                    name: e.name.clone(),
                    index,
                });
            }
            if let Err(source) = e.profile.validate() {
                return Err(CompositionError::InvalidProfile {
                    entity: e.name.clone(),
                    index,
                    source,
                });
            }
            if !e.placement.pose.is_finite() {
                return Err(CompositionError::NonFinitePlacement {
                    entity: e.name.clone(),
                    index,
                    placement: e.placement.name.clone(),
                });
            }
        }
        Ok(Self { entities })
    }

    /// The one-entity case: SPECS.md Section 9.8.1 item 5's requirement that
    /// "the single-entity signature MUST remain available as the one-entity
    /// case".
    ///
    /// The resulting composition holds exactly the profile it was given,
    /// unchanged, at exactly the placement it was given.
    ///
    /// # Errors
    ///
    /// As [`SceneComposition::new`], minus the two refusals a single entity
    /// cannot trigger.
    pub fn single(
        name: Name,
        profile: RobotProfile,
        placement: RootPlacement,
    ) -> Result<Self, CompositionError> {
        Self::new(vec![EntityDecl::new(name, profile, placement)])
    }

    /// The entities, in declared order. The index of each is its [`EntityId`].
    #[must_use]
    pub fn entities(&self) -> &[EntityDecl] {
        &self.entities
    }

    /// The entity with this ID, or `None` if the ID is out of range.
    ///
    /// `None` rather than a panic because an `EntityId` can be built from any
    /// `u32` (`robot-types`' typed IDs do not validate existence), so an
    /// out-of-range ID is bad input to refuse, not a bug to abort on.
    #[must_use]
    pub fn entity(&self, id: EntityId) -> Option<&EntityDecl> {
        self.entities.get(id.as_usize())
    }

    /// How many entities the scene declares. At least one.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entities.len()
    }

    /// Always `false`: an empty composition is refused at construction with
    /// [`CompositionError::NoEntities`].
    ///
    /// Present because a `len` without an `is_empty` is a trap for a caller
    /// that writes the usual pair, and because the answer being a constant is
    /// itself the useful fact.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entities.is_empty()
    }

    /// The entity with this name, and its ID.
    ///
    /// Names are unique within a composition, so this is unambiguous. A
    /// linear scan: an entity set is a handful of entries built once before a
    /// run, and Section 9.3's registry clause forbids a lookup like this on a
    /// control tick regardless.
    #[must_use]
    pub fn by_name(&self, name: &str) -> Option<(EntityId, &EntityDecl)> {
        self.entities
            .iter()
            .enumerate()
            .find(|(_, e)| e.name.as_str() == name)
            .map(|(i, e)| (EntityId::new(i as u32), e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::link::{LinkSpec, MassProperties};
    use crate::profile::{FirmwareContract, PROFILE_SCHEMA_VERSION};
    use robot_types::frames::{FrameId, GravityConvention, Quat, Vec3};
    use robot_types::ids::LinkId;
    use robot_types::schema::ExtensionTable;
    use robot_types::time::Duration;
    use robot_types::units::Kilograms;

    fn name(s: &str) -> Name {
        Name::new(s).unwrap()
    }

    /// The smallest profile `validate` accepts: one massive root link, no
    /// joints. Deliberately not a fixture import — this module's subject is
    /// the composition, and a single-link body keeps the refusals legible.
    fn stub_profile(profile_name: &str) -> RobotProfile {
        let mut mass = MassProperties::MASSLESS;
        mass.mass = Kilograms(1.0);
        RobotProfile {
            schema_version: PROFILE_SCHEMA_VERSION,
            name: name(profile_name),
            profile_version: "1.0".to_owned(),
            joints: Vec::new(),
            links: vec![LinkSpec {
                id: LinkId::new(0),
                name: name("base"),
                mass,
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
                allowed_modes: vec![robot_types::mode::OperatingMode::HwShadow],
            },
            extensions: ExtensionTable::new(),
        }
    }

    fn facing_pair() -> SceneComposition {
        let profile = stub_profile("g1-29dof");
        SceneComposition::new(vec![
            EntityDecl::new(
                name("red"),
                profile.clone(),
                RootPlacement::named(
                    name("red_corner"),
                    RigidPose::from_translation(Vec3::new(-0.6, 0.0, 0.8)),
                ),
            ),
            EntityDecl::new(
                name("blue"),
                profile,
                RootPlacement::named(
                    name("blue_corner"),
                    RigidPose::new(Vec3::new(0.6, 0.0, 0.8), Quat::IDENTITY),
                ),
            ),
        ])
        .unwrap()
    }

    #[test]
    fn one_profile_placed_twice_gives_two_entities_differing_only_in_identity_and_placement() {
        // SPECS.md Section 9.8.1 item 3: the scene supplies the placement, the
        // entity supplies the body. Also item 2's symmetric-bout requirement,
        // at the composition layer: a difference between the two sides is a
        // defect, not a configuration.
        let source = stub_profile("g1-29dof");
        let scene = facing_pair();
        let red = &scene.entities()[0];
        let blue = &scene.entities()[1];

        assert_eq!(red.profile, source);
        assert_eq!(blue.profile, source);
        assert_eq!(red.profile, blue.profile);
        assert_ne!(red.name, blue.name);
        assert_ne!(red.placement, blue.placement);
        // The declared separation a rule set or curriculum refers to.
        assert_eq!(
            blue.placement.pose.translation.x - red.placement.pose.translation.x,
            1.2
        );
    }

    #[test]
    fn a_placement_name_is_part_of_the_declaration_and_round_trips() {
        // Section 9.8.1 item 4: "optionally named so a rule set or curriculum
        // can refer to it".
        let scene = facing_pair();
        assert_eq!(
            scene.entities()[0]
                .placement
                .name
                .as_ref()
                .map(Name::as_str),
            Some("red_corner")
        );
        let unnamed = SceneComposition::single(
            name("solo"),
            stub_profile("arm"),
            RootPlacement::at(RigidPose::IDENTITY),
        )
        .unwrap();
        assert_eq!(unnamed.entities()[0].placement.name, None);
    }

    #[test]
    fn declaration_order_is_the_entity_order_and_entity_ids_index_it() {
        // Section 9.8.1 item 5: a stable entity order.
        let scene = facing_pair();
        assert_eq!(scene.len(), 2);
        assert!(!scene.is_empty());
        assert_eq!(
            scene.entity(EntityId::new(0)).map(|e| e.name.as_str()),
            Some("red")
        );
        assert_eq!(
            scene.entity(EntityId::new(1)).map(|e| e.name.as_str()),
            Some("blue")
        );
        assert!(scene.entity(EntityId::new(2)).is_none());
        let (id, blue) = scene.by_name("blue").unwrap();
        assert_eq!(id, EntityId::new(1));
        assert_eq!(blue.placement.pose.translation.x, 0.6);
        assert!(scene.by_name("green").is_none());
        // Declared order is preserved exactly: no sorting, so the
        // alphabetically later name stays first.
        let names: Vec<&str> = scene.entities().iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, vec!["red", "blue"]);
    }

    #[test]
    fn a_one_entity_composition_is_the_present_single_entity_case() {
        // Section 9.8.1 item 5: "the single-entity signature MUST remain
        // available as the one-entity case".
        let profile = stub_profile("g1-29dof");
        let scene = SceneComposition::single(
            name("robot"),
            profile.clone(),
            RootPlacement::at(RigidPose::IDENTITY),
        )
        .unwrap();
        assert_eq!(scene.len(), 1);
        assert_eq!(scene.entities().len(), 1);
        // The profile is unchanged — the composition added nothing to it.
        assert_eq!(scene.entities()[0].profile, profile);
        assert_eq!(scene.entities()[0].placement.pose, RigidPose::IDENTITY);
    }

    #[test]
    fn a_scene_with_no_entity_is_refused_by_name() {
        assert_eq!(
            SceneComposition::new(Vec::new()).unwrap_err(),
            CompositionError::NoEntities
        );
    }

    #[test]
    fn two_entities_with_one_name_are_refused_by_name() {
        let err = SceneComposition::new(vec![
            EntityDecl::new(
                name("red"),
                stub_profile("g1"),
                RootPlacement::at(RigidPose::IDENTITY),
            ),
            EntityDecl::new(
                name("red"),
                stub_profile("g1"),
                RootPlacement::at(RigidPose::IDENTITY),
            ),
        ])
        .unwrap_err();
        assert_eq!(
            err,
            CompositionError::DuplicateEntityName {
                name: name("red"),
                index: 1,
            }
        );
    }

    #[test]
    fn an_entity_whose_profile_fails_validation_is_refused_with_the_profile_error() {
        // The composition weakens no profile check: the single-root
        // reachability rule reports verbatim, attributed to the entity.
        let mut broken = stub_profile("g1");
        broken.root_link = LinkId::new(7);
        let err = SceneComposition::new(vec![
            EntityDecl::new(
                name("red"),
                stub_profile("g1"),
                RootPlacement::at(RigidPose::IDENTITY),
            ),
            EntityDecl::new(name("blue"), broken, RootPlacement::at(RigidPose::IDENTITY)),
        ])
        .unwrap_err();
        assert_eq!(
            err,
            CompositionError::InvalidProfile {
                entity: name("blue"),
                index: 1,
                source: ProfileError::UnknownRootLink {
                    link: LinkId::new(7)
                },
            }
        );
        assert!(err.to_string().contains("entity blue"));
    }

    #[test]
    fn a_non_finite_placement_is_refused_by_name_and_not_normalised() {
        let err = SceneComposition::single(
            name("red"),
            stub_profile("g1"),
            RootPlacement::named(
                name("red_corner"),
                RigidPose::new(Vec3::new(f64::NAN, 0.0, 0.0), Quat::IDENTITY),
            ),
        )
        .unwrap_err();
        assert_eq!(
            err,
            CompositionError::NonFinitePlacement {
                entity: name("red"),
                index: 0,
                placement: Some(name("red_corner")),
            }
        );
        // An unnamed placement refuses the same way, with no placement name.
        let err = SceneComposition::single(
            name("red"),
            stub_profile("g1"),
            // A non-finite *rotation*, to cover the other half of
            // `RigidPose::is_finite`.
            RootPlacement::at(RigidPose::new(
                Vec3::ZERO,
                Quat {
                    w: f64::INFINITY,
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                },
            )),
        )
        .unwrap_err();
        assert_eq!(
            err,
            CompositionError::NonFinitePlacement {
                entity: name("red"),
                index: 0,
                placement: None,
            }
        );
    }

    #[test]
    fn a_placement_is_interchangeable_between_entity_sets() {
        // Section 9.8.1 item 3, second half: an entity set is interchangeable
        // between environments and a scene between entity sets. The placements
        // are reusable because they refer to no profile; the profiles are
        // reusable because they refer to no scene.
        let scene = facing_pair();
        let placements: Vec<RootPlacement> = scene
            .entities()
            .iter()
            .map(|e| e.placement.clone())
            .collect();
        let other = SceneComposition::new(vec![
            EntityDecl::new(
                name("go2"),
                stub_profile("go2-12dof"),
                placements[0].clone(),
            ),
            EntityDecl::new(name("h1"), stub_profile("h1-19dof"), placements[1].clone()),
        ])
        .unwrap();
        assert_eq!(other.entities()[0].placement, scene.entities()[0].placement);
        assert_eq!(other.entities()[1].placement, scene.entities()[1].placement);
        // And the bodies are not the same body.
        assert_ne!(other.entities()[0].profile, other.entities()[1].profile);
    }

    #[test]
    fn every_refusal_renders_and_is_an_error() {
        fn rendered(e: &CompositionError) -> String {
            let as_error: &dyn core::error::Error = e;
            as_error.to_string()
        }
        assert_eq!(
            rendered(&CompositionError::NoEntities),
            "a scene composition declares no entity"
        );
        assert_eq!(
            rendered(&CompositionError::DuplicateEntityName {
                name: name("red"),
                index: 1
            }),
            "entity 1 repeats the entity name red"
        );
        assert!(rendered(&CompositionError::InvalidProfile {
            entity: name("red"),
            index: 0,
            source: ProfileError::NoIndependentEstop,
        })
        .starts_with("entity red (index 0) has an invalid profile: "));
        assert_eq!(
            rendered(&CompositionError::NonFinitePlacement {
                entity: name("red"),
                index: 0,
                placement: None
            }),
            "entity red (index 0) has a non-finite root placement"
        );
    }
}
