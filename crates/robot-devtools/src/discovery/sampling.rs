//! Simulated workspace sampling, SPECS.md Section 7.7 item 2.
//!
//! "Joint ranges, velocity limits, effort limits and the reachable workspace
//! of each link MUST first be taken from sources (a) and (b). Reachable motion
//! families, such as per-limb workspace and postures held in simulation, MUST
//! be sampled in simulation. Sampling is bounded by the declared limits and by
//! the contact model of Section 9.1. The sampling plan, the seed and the
//! number of samples are recorded."
//!
//! Three deliberate refusals here, each because the alternative would report a
//! number the method cannot support:
//!
//! - A joint the description gives no position limit for is refused by name.
//!   Spanning it over ±pi instead would be sampling outside the declared
//!   limits while claiming to be bounded by them.
//! - A forward-kinematics failure is refused, not skipped. A skipped sample
//!   shrinks the reported workspace silently.
//! - The contact bound of Section 9.1 is *recorded as not applied*
//!   ([`ContactBound`]), because this crate has no simulator: the sampled
//!   envelope is the kinematic one, and a reader must not take it for a
//!   collision-checked one.

use robot_model::kinematics::{forward_kinematics, KinematicsError};
use robot_model::profile::RobotProfile;
use robot_types::frames::Vec3;
use robot_types::rng::{Rng, SeedStream};

use super::capability::{Capability, CapabilityError, CapabilitySet};

/// How configurations are drawn. One named plan today; the report states
/// which, so a second plan cannot be mistaken for this one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SamplingPlanKind {
    /// Each actuated joint drawn independently and uniformly over its
    /// declared position range.
    UniformIndependentJointAngles,
}

impl SamplingPlanKind {
    /// The name used in a report.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::UniformIndependentJointAngles => "uniform-independent-joint-angles",
        }
    }
}

/// Whether the contact model of Section 9.1 bounded the sampling.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ContactBound {
    /// It did not, for this stated reason. The envelope is kinematic only.
    NotApplied {
        /// Why.
        reason: &'static str,
    },
}

/// The recorded sampling plan: everything item 2 requires be written down.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SamplingPlan {
    /// How configurations are drawn.
    pub kind: SamplingPlanKind,
    /// The seed stream drawn from.
    pub seed: SeedStream,
    /// How many configurations.
    pub samples: usize,
    /// Which links' reachable positions are recorded, by profile name.
    pub links: Vec<String>,
    /// Whether the Section 9.1 contact model bounded the sampling.
    pub contact: ContactBound,
}

impl SamplingPlan {
    /// The plan this crate can run: kinematic, uniform, no contact model.
    #[must_use]
    pub fn kinematic(seed: SeedStream, samples: usize, links: &[&str]) -> Self {
        Self {
            kind: SamplingPlanKind::UniformIndependentJointAngles,
            seed,
            samples,
            links: links.iter().map(|l| (*l).to_owned()).collect(),
            contact: ContactBound::NotApplied {
                reason: "robot-devtools carries no simulator; the envelope is kinematic only",
            },
        }
    }
}

/// A sampled reachable region of one link, in the root frame.
#[derive(Clone, PartialEq, Debug)]
pub struct Workspace {
    /// Link name.
    pub link: String,
    /// Componentwise minimum of the sampled positions.
    pub min: Vec3,
    /// Componentwise maximum of the sampled positions.
    pub max: Vec3,
    /// How many samples contributed. Equal to the plan's count or the plan
    /// failed; it is recorded so the two cannot be confused.
    pub samples: usize,
}

/// Why sampling was refused.
#[derive(Clone, PartialEq, Debug)]
pub enum SamplingError {
    /// The capability is feature-gated off or was not requested (item 12).
    Capability(CapabilityError),
    /// The plan asked for no samples, which would report an empty envelope as
    /// a measured one.
    NoSamples,
    /// A named link is not in the profile.
    UnknownLink {
        /// The name the plan used.
        link: String,
    },
    /// An actuated joint has no declared position limit, so sampling it
    /// cannot be bounded by the declared limits.
    NoDeclaredLimit {
        /// The joint.
        joint: String,
    },
    /// A declared limit is not usable as a sampling range.
    UnusableLimit {
        /// The joint.
        joint: String,
        /// Lower bound as declared.
        lower: f64,
        /// Upper bound as declared.
        upper: f64,
    },
    /// Forward kinematics refused a drawn configuration.
    Kinematics {
        /// Which sample.
        sample: usize,
        /// The kinematics error, formatted.
        error: String,
    },
}

impl core::fmt::Display for SamplingError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Capability(error) => write!(f, "{error}"),
            Self::NoSamples => f.write_str(
                "a sampling plan with no samples would report an empty workspace as a sampled one",
            ),
            Self::UnknownLink { link } => {
                write!(f, "the profile has no link named {link:?} to sample")
            }
            Self::NoDeclaredLimit { joint } => write!(
                f,
                "joint {joint:?} declares no position limit, so sampling it cannot be bounded \
                 by the declared limits of SPECS.md Section 7.7 item 2"
            ),
            Self::UnusableLimit {
                joint,
                lower,
                upper,
            } => write!(
                f,
                "joint {joint:?} declares the position range [{lower}, {upper}], which is not a \
                 range to sample in"
            ),
            Self::Kinematics { sample, error } => write!(
                f,
                "forward kinematics refused sample {sample}: {error}; a skipped sample would \
                 shrink the reported workspace"
            ),
        }
    }
}

impl core::error::Error for SamplingError {}

impl From<CapabilityError> for SamplingError {
    fn from(error: CapabilityError) -> Self {
        Self::Capability(error)
    }
}

/// Samples the reachable positions of the plan's links.
///
/// # Errors
///
/// [`SamplingError`], naming the capability, the link, the joint or the sample
/// that stopped it. Nothing is skipped and nothing is defaulted.
pub fn sample_workspace(
    profile: &RobotProfile,
    plan: &SamplingPlan,
    capabilities: &CapabilitySet,
) -> Result<Vec<Workspace>, SamplingError> {
    capabilities.require(Capability::SimulatedSampling)?;
    if plan.samples == 0 {
        return Err(SamplingError::NoSamples);
    }

    let mut ranges = Vec::new();
    for joint in profile.actuated_joints() {
        let Some(range) = joint.limits.position else {
            return Err(SamplingError::NoDeclaredLimit {
                joint: joint.name.to_string(),
            });
        };
        let (lower, upper) = (range.lo.value(), range.hi.value());
        if !lower.is_finite() || !upper.is_finite() || upper <= lower {
            return Err(SamplingError::UnusableLimit {
                joint: joint.name.to_string(),
                lower,
                upper,
            });
        }
        ranges.push((lower, upper));
    }

    let mut indices = Vec::with_capacity(plan.links.len());
    for name in &plan.links {
        let index = profile
            .links
            .iter()
            .position(|link| link.name.as_str() == name)
            .ok_or_else(|| SamplingError::UnknownLink { link: name.clone() })?;
        indices.push(index);
    }

    let mut out: Vec<Workspace> = plan
        .links
        .iter()
        .map(|link| Workspace {
            link: link.clone(),
            min: Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
            max: Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
            samples: plan.samples,
        })
        .collect();

    let mut rng = Rng::new(plan.seed);
    let mut q = vec![0.0; ranges.len()];
    for sample in 0..plan.samples {
        for (value, (lower, upper)) in q.iter_mut().zip(&ranges) {
            *value = rng.uniform(*lower, *upper);
        }
        let poses = forward_kinematics(profile, &q).map_err(|error: KinematicsError| {
            SamplingError::Kinematics {
                sample,
                error: format!("{error:?}"),
            }
        })?;
        for (workspace, &index) in out.iter_mut().zip(&indices) {
            let pose = poses
                .by_index(index)
                .ok_or_else(|| SamplingError::UnknownLink {
                    link: workspace.link.clone(),
                })?;
            let t = pose.translation;
            workspace.min = Vec3::new(
                workspace.min.x.min(t.x),
                workspace.min.y.min(t.y),
                workspace.min.z.min(t.z),
            );
            workspace.max = Vec3::new(
                workspace.max.x.max(t.x),
                workspace.max.y.max(t.y),
                workspace.max.z.max(t.z),
            );
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use robot_model::fixtures::unitree_g1_29dof_usd;

    #[test]
    fn sampling_is_refused_by_name_in_a_default_build() {
        let profile = unitree_g1_29dof_usd().expect("the vendored G1 layer imports");
        let plan = SamplingPlan::kinematic(SeedStream::new(9, 0), 32, &["left_wrist_yaw_link"]);
        let error = sample_workspace(&profile, &plan, &CapabilitySet::offline()).unwrap_err();
        match error {
            SamplingError::Capability(inner) => {
                assert!(inner.to_string().contains("simulated-sampling"));
                assert!(inner.to_string().contains("item 12"));
            }
            other => panic!("expected a capability refusal, got {other:?}"),
        }
    }

    #[test]
    fn the_plan_records_its_seed_count_and_unapplied_contact_bound() {
        let plan = SamplingPlan::kinematic(SeedStream::new(9, 3), 500, &["pelvis"]);
        assert_eq!(plan.samples, 500);
        assert_eq!(plan.seed.seed, 9);
        assert_eq!(plan.seed.stream, 3);
        assert_eq!(plan.kind.name(), "uniform-independent-joint-angles");
        let ContactBound::NotApplied { reason } = plan.contact;
        assert!(reason.contains("no simulator"));
    }

    #[cfg(feature = "discovery-simulated-sampling")]
    mod enabled {
        use super::*;

        fn enabled() -> CapabilitySet {
            let mut set = CapabilitySet::offline();
            set.enable(Capability::SimulatedSampling)
                .expect("the feature is on in this build");
            set
        }

        #[test]
        fn a_sampled_envelope_lies_inside_the_declared_limits_and_repeats_on_the_seed() {
            let profile = unitree_g1_29dof_usd().expect("the vendored G1 layer imports");
            let plan =
                SamplingPlan::kinematic(SeedStream::new(9, 0), 200, &["left_wrist_yaw_link"]);
            let first = sample_workspace(&profile, &plan, &enabled()).expect("sampling runs");
            let second = sample_workspace(&profile, &plan, &enabled()).expect("sampling runs");
            assert_eq!(first, second, "the seed reproduces the envelope exactly");
            let hand = &first[0];
            assert_eq!(hand.samples, 200);
            assert!(hand.max.x > hand.min.x && hand.max.z > hand.min.z);
            // The G1's arm is about 0.7 m long; a kinematic envelope of the
            // hand about the pelvis cannot exceed the robot's own reach.
            let span = (hand.max.x - hand.min.x).max(hand.max.z - hand.min.z);
            assert!(
                span < 2.5,
                "envelope span {span} m is larger than the robot"
            );
        }

        #[test]
        fn a_different_stream_samples_a_different_envelope() {
            let profile = unitree_g1_29dof_usd().expect("the vendored G1 layer imports");
            let a = SamplingPlan::kinematic(SeedStream::new(9, 0), 64, &["left_wrist_yaw_link"]);
            let b = SamplingPlan::kinematic(SeedStream::new(9, 1), 64, &["left_wrist_yaw_link"]);
            assert_ne!(
                sample_workspace(&profile, &a, &enabled()).unwrap(),
                sample_workspace(&profile, &b, &enabled()).unwrap()
            );
        }

        #[test]
        fn an_unknown_link_and_an_empty_plan_are_each_refused_by_name() {
            let profile = unitree_g1_29dof_usd().expect("the vendored G1 layer imports");
            let unknown = SamplingPlan::kinematic(SeedStream::new(1, 0), 8, &["no_such_link"]);
            assert_eq!(
                sample_workspace(&profile, &unknown, &enabled()),
                Err(SamplingError::UnknownLink {
                    link: "no_such_link".to_owned()
                })
            );
            let empty = SamplingPlan::kinematic(SeedStream::new(1, 0), 0, &["pelvis"]);
            assert_eq!(
                sample_workspace(&profile, &empty, &enabled()),
                Err(SamplingError::NoSamples)
            );
        }

        #[test]
        fn a_joint_without_a_declared_limit_is_refused_rather_than_spanned() {
            let profile = robot_model::fixtures::unitree_g1_29dof_usd_floating_base()
                .expect("the vendored G1 layer imports");
            let plan = SamplingPlan::kinematic(SeedStream::new(1, 0), 8, &["pelvis"]);
            let error = sample_workspace(&profile, &plan, &enabled()).unwrap_err();
            assert!(
                matches!(error, SamplingError::NoDeclaredLimit { .. }),
                "the free base joint has no declared range: {error:?}"
            );
        }
    }
}
