//! Ideal sensors on the simulated robot, the sensor half of
//! `specs/08-model-compilation-and-sensors.md` section 9.
//!
//! Section 9 item 1 asks for the robotics subset of a sensor catalog:
//! joint position and velocity, and an IMU-style accelerometer and gyro.
//! Item 2 asks that the noise injection point be an explicit choice; this
//! module takes Appendix B S-06's stated default: **this module produces
//! noise-free readings, and noise models live in `robot-perception`**
//! (`robot_perception::noise`), applied by the caller at a point it records.
//! A reading here is therefore the ground truth a noise model perturbs, and
//! it carries the simulation time it was sampled at.
//!
//! The IMU sits at a point fixed to any link. Its readings come from that
//! site's world pose at successive samples, by finite differences: angular
//! velocity from the relative rotation of the last two samples, linear
//! acceleration from the last three positions. The accelerometer reports
//! specific force `R' (a - g)` in the site frame, so a resting IMU reads
//! `+g` upward and a free-falling one reads zero. Because the differences
//! are backward, the readings lag the state by up to one sample interval
//! (stated, not hidden), and the first two samples after construction or
//! [`SensorSuite::reset`] carry no IMU reading.

use robot_model::kinematics::forward_kinematics;
use robot_model::pose::RigidPose;
use robot_model::profile::RobotProfile;
use robot_types::frames::{Quat, Vec3};

use crate::world::{State, World};

/// Where the IMU is.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ImuSite {
    /// Index into the fixed-base profile's `links`.
    pub link: usize,
    /// Site position in the link frame.
    pub offset: Vec3,
}

/// One IMU sample.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ImuReading {
    /// Specific force in the site frame, m/s².
    pub specific_force: Vec3,
    /// Angular velocity in the site frame, rad/s.
    pub angular_velocity: Vec3,
}

/// One sample of every sensor.
#[derive(Clone, PartialEq, Debug)]
pub struct SensorReadings {
    /// Simulation time, seconds.
    pub time: f64,
    /// Joint positions, actuated-joint order.
    pub joint_positions: Vec<f64>,
    /// Joint velocities, actuated-joint order.
    pub joint_velocities: Vec<f64>,
    /// The IMU, once three samples exist.
    pub imu: Option<ImuReading>,
}

/// One entity's sensors.
///
/// A suite reads **one** entity of the world it is given
/// (`specs/13-multi-entity-worlds.md` 13.1 item 2: "Every accessor, sensor
/// reader, observation extractor, replay writer and diagnostic that today
/// implies one entity MUST take an entity index"). [`SensorSuite::new`] reads
/// entity 0, which is the whole world when the world holds one entity, so its
/// readings are unchanged; [`SensorSuite::new_for_entity`] names another.
///
/// The suite still refuses a world it does not match, and that refusal is now
/// about the named entity rather than about the world's total width: before an
/// entity index existed, a two-entity world was refused outright by a width
/// check — the best of the three possible outcomes, and the reason these
/// readings were never silently those of two robots added together.
pub struct SensorSuite {
    profile: RobotProfile,
    imu: Option<ImuSite>,
    gravity: Vec3,
    history: Vec<(f64, RigidPose)>,
    entity: usize,
}

impl SensorSuite {
    /// Sensors for entity 0 of a world built from `profile`'s floating-base
    /// version.
    #[must_use]
    pub fn new(profile: RobotProfile, imu: Option<ImuSite>) -> Self {
        Self::new_for_entity(profile, imu, 0)
    }

    /// Sensors for one named entity of a multi-entity world, built from
    /// `profile`'s floating-base version.
    ///
    /// The profile is that entity's own description. Two entities compiled
    /// from one source layer have identical bodies, joints and actuators
    /// (`specs/13` 13.3 item 2), so one profile serves both — but each needs
    /// its own suite, because the IMU history is per entity.
    #[must_use]
    pub fn new_for_entity(profile: RobotProfile, imu: Option<ImuSite>, entity: usize) -> Self {
        let gravity = profile.gravity.acceleration();
        Self {
            profile,
            imu,
            gravity,
            history: Vec::with_capacity(3),
            entity,
        }
    }

    /// Which entity of the world this suite reads.
    #[must_use]
    pub fn entity(&self) -> usize {
        self.entity
    }

    /// Forgets the IMU history (after a reset of the world).
    pub fn reset(&mut self) {
        self.history.clear();
    }

    /// Samples every sensor of this suite's entity at `state`, time `time`
    /// seconds.
    ///
    /// # Errors
    ///
    /// A named refusal when the world has no such entity, or when that
    /// entity's state is not the floating-base version of this suite's
    /// profile.
    pub fn read(
        &mut self,
        world: &World,
        state: &State,
        time: f64,
    ) -> Result<SensorReadings, String> {
        let q = world
            .q_external_of(self.entity, &state.q)
            .map_err(|e| e.to_string())?;
        let qd = world
            .qd_external_of(self.entity, &state.qd)
            .map_err(|e| e.to_string())?;
        let dof = self.profile.dof();
        if q.len() != 7 + dof || qd.len() != 6 + dof {
            return Err(format!(
                "entity {} of the world is not the floating-base version of this profile",
                self.entity
            ));
        }
        let joints = q[7..].to_vec();
        let imu = match self.imu {
            None => None,
            Some(site) => {
                let base = RigidPose {
                    translation: Vec3::new(q[0], q[1], q[2]),
                    rotation: Quat {
                        w: q[3],
                        x: q[4],
                        y: q[5],
                        z: q[6],
                    }
                    .normalized(),
                };
                let poses =
                    forward_kinematics(&self.profile, &joints).map_err(|e| e.to_string())?;
                let link = base.compose(&poses.by_index(site.link).ok_or("IMU link out of range")?);
                let pose = RigidPose {
                    translation: link.apply(site.offset),
                    rotation: link.rotation,
                };
                if self.history.len() == 3 {
                    self.history.remove(0);
                }
                self.history.push((time, pose));
                self.imu_reading()
            }
        };
        Ok(SensorReadings {
            time,
            joint_positions: joints,
            joint_velocities: qd[6..].to_vec(),
            imu,
        })
    }

    fn imu_reading(&self) -> Option<ImuReading> {
        let [(t0, p0), (t1, p1), (t2, p2)] = self.history[..] else {
            return None;
        };
        let (h1, h2) = (t1 - t0, t2 - t1);
        if h1 <= 0.0 || h2 <= 0.0 {
            return None;
        }
        let v1 = (p1.translation - p0.translation) * (1.0 / h1);
        let v2 = (p2.translation - p1.translation) * (1.0 / h2);
        let a = (v2 - v1) * (2.0 / (h1 + h2));
        let r = p2.rotation;
        let omega = (p1.rotation.conjugate() * p2.rotation)
            .normalized()
            .to_rotation_vector()
            * (1.0 / h2);
        Some(ImuReading {
            specific_force: r.conjugate().rotate(a - self.gravity),
            angular_velocity: omega,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::options::SimOptions;
    use robot_model::fixtures::unitree_g1_29dof;
    use robot_model::usd::with_floating_base;

    fn setup() -> (World, RobotProfile) {
        let fixed = unitree_g1_29dof().unwrap();
        let world = World::from_profile(
            &with_floating_base(fixed.clone()).unwrap(),
            SimOptions::default(),
        );
        (world, fixed)
    }

    fn pelvis(p: &RobotProfile) -> usize {
        p.links
            .iter()
            .position(|l| l.name.as_str() == "pelvis")
            .unwrap()
    }

    #[test]
    fn a_resting_imu_reads_gravity_up_and_no_rotation() {
        let (world, p) = setup();
        let mut s = SensorSuite::new(
            p.clone(),
            Some(ImuSite {
                link: pelvis(&p),
                offset: Vec3::ZERO,
            }),
        );
        let state = world.rest_state();
        assert!(s.read(&world, &state, 0.0).unwrap().imu.is_none());
        s.read(&world, &state, 0.01).unwrap();
        let r = s.read(&world, &state, 0.02).unwrap();
        let imu = r.imu.unwrap();
        assert!(
            (imu.specific_force - Vec3::new(0.0, 0.0, 9.80665)).norm() < 1e-9,
            "{imu:?}"
        );
        assert!(imu.angular_velocity.norm() < 1e-12);
        assert_eq!(r.joint_positions.len(), p.dof());
    }

    #[test]
    fn a_free_falling_imu_reads_no_specific_force() {
        let (mut world, p) = setup();
        let mut s = SensorSuite::new(
            p.clone(),
            Some(ImuSite {
                link: pelvis(&p),
                offset: Vec3::ZERO,
            }),
        );
        let mut state = world.rest_state();
        let tau = vec![0.0; world.nv()];
        let dt = world.options().timestep.as_secs_f64();
        let mut last = None;
        for k in 0..30 {
            world.step(&mut state, &tau).unwrap();
            last = s.read(&world, &state, (k + 1) as f64 * dt).unwrap().imu;
        }
        let f = last.unwrap().specific_force;
        assert!(f.norm() < 0.2, "{f:?}");
    }

    #[test]
    fn encoders_report_the_state_and_a_wrong_world_is_refused() {
        let (world, p) = setup();
        let mut s = SensorSuite::new(p.clone(), None);
        let r = s.read(&world, &world.rest_state(), 0.0).unwrap();
        assert!(r.joint_positions.iter().all(|v| *v == 0.0) && r.imu.is_none());
        let fixed_world = World::from_profile(&p, SimOptions::default());
        assert!(s
            .read(&fixed_world, &fixed_world.rest_state(), 0.0)
            .is_err());
    }

    #[test]
    fn a_suite_reads_the_entity_it_was_given_and_refuses_one_the_world_lacks() {
        // `specs/13-multi-entity-worlds.md` 13.1 item 2: a sensor reader takes
        // an entity index. Before it had one, this suite refused a two-entity
        // world outright on a width check -- which was the right answer at the
        // time, and is not what should happen now that an entity can be named.
        // The refusal survives for an entity the world does not hold.
        let fixed = unitree_g1_29dof().unwrap();
        let floating = with_floating_base(fixed.clone()).unwrap();
        let world = World::from_profiles(&[&floating, &floating], SimOptions::default());
        let mut state = world.rest_state();
        // Move entity 1's first actuated joint only, through its own span.
        let joints = fixed.dof();
        let span = *world.entity_span(1).unwrap();
        // The entity's own external index of that coordinate: the world-wide
        // one shifted back by the entity's own offset, which is what
        // `World::q_external_of` returns a slice of.
        let external = world.model().qpos_ext_of_int[span.q_adr + 7] - span.q_adr;
        state.q[span.q_adr + 7] = 0.3;

        let mut zero = SensorSuite::new(fixed.clone(), None);
        let mut one = SensorSuite::new_for_entity(fixed.clone(), None, 1);
        assert_eq!(zero.entity(), 0);
        assert_eq!(one.entity(), 1);
        let r0 = zero.read(&world, &state, 0.0).unwrap();
        let r1 = one.read(&world, &state, 0.0).unwrap();
        assert_eq!(r0.joint_positions.len(), joints);
        assert_eq!(r1.joint_positions.len(), joints);
        assert!(
            r0.joint_positions.iter().all(|v| *v == 0.0),
            "entity 0 has not moved"
        );
        // The moved joint is entity 1's, and only entity 1's.
        let slot = external - 7;
        assert_eq!(r1.joint_positions[slot], 0.3);
        assert_eq!(
            r1.joint_positions.iter().filter(|v| **v != 0.0).count(),
            1,
            "exactly one joint of entity 1 moved"
        );

        // A third entity does not exist, and the refusal names it.
        let mut missing = SensorSuite::new_for_entity(fixed.clone(), None, 2);
        let error = missing.read(&world, &state, 0.0).unwrap_err();
        assert!(error.contains("no entity 2"), "{error}");

        // And an entity that is the wrong shape for this profile is still
        // refused: a fixed-base entity against a floating-base profile.
        let mixed = World::from_profiles(&[&floating, &fixed], SimOptions::default());
        let mut wrong = SensorSuite::new_for_entity(fixed.clone(), None, 1);
        let error = wrong.read(&mixed, &mixed.rest_state(), 0.0).unwrap_err();
        assert!(error.contains("entity 1"), "{error}");
    }

    #[test]
    fn an_imu_on_the_second_entity_reads_that_entitys_own_motion() {
        // The IMU history is per entity, so two suites over one world report
        // two robots. Entity 1 is given a base velocity and entity 0 is not;
        // their gyros and accelerometers must not be each other's.
        let fixed = unitree_g1_29dof().unwrap();
        let floating = with_floating_base(fixed.clone()).unwrap();
        let mut world = World::from_profiles(&[&floating, &floating], SimOptions::default());
        let mut state = world
            .rest_state_at(&[
                [-1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            ])
            .expect("two G1s two metres apart are satisfiable");
        let span = *world.entity_span(1).unwrap();
        // Spin entity 1's base about world +z, which this path stores in the
        // last three slots of the free joint's velocity.
        state.qd[span.v_adr + 5] = 2.0;
        let site = ImuSite {
            link: pelvis(&fixed),
            offset: Vec3::ZERO,
        };
        let mut zero = SensorSuite::new(fixed.clone(), Some(site));
        let mut one = SensorSuite::new_for_entity(fixed.clone(), Some(site), 1);
        let dt = world.options().timestep.as_secs_f64();
        let tau = vec![0.0; world.nv()];
        let mut last = (None, None);
        for k in 0..4 {
            world.step(&mut state, &tau).unwrap();
            let t = (k + 1) as f64 * dt;
            last = (
                zero.read(&world, &state, t).unwrap().imu,
                one.read(&world, &state, t).unwrap().imu,
            );
        }
        let (a, b) = (last.0.unwrap(), last.1.unwrap());
        assert!(
            a.angular_velocity.norm() < 1e-9,
            "entity 0 is not rotating: {a:?}"
        );
        assert!(
            (b.angular_velocity.norm() - 2.0).abs() < 0.1,
            "entity 1 spins at 2 rad/s: {b:?}"
        );
    }
}
