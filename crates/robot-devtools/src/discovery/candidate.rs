//! The candidate profile of SPECS.md Section 7.7 item 8, its binding to one
//! description and one firmware version (item 11), and the activation check
//! that always refuses without a human decision record (A-50).
//!
//! Item 8: "The candidate profile MUST pass the schema validation of Section
//! 7.1 and the refusal rules of the importer before it is written. The method
//! MUST NOT activate a profile, change a promotion state, or write to any
//! control-path configuration. Activation is a human decision under Sections
//! 11.1 and 12."
//!
//! That is made structural rather than documented. A [`CandidateProfile`] is
//! **not** a `robot_model::profile::RobotProfile` and cannot become one: it is
//! built *from* a validated profile, copies the facts the report needs, and
//! exposes no accessor that returns the profile, by value or by reference.
//! `RobotProfile::activate` is therefore unreachable from anything this module
//! hands out, and so is every control-path writer that would take a profile.
//! The second half of the structure is the crate: `robot-devtools` is
//! developer tooling that no shipping crate may depend on, which the exclusion
//! gate of Section 2.1 asserts (row A-25) — so this method cannot be called
//! from a control path at all.
//!
//! [`ActivationReadiness`] is the strongest verdict available here and carries
//! no payload: it says a human *may* act, and hands over nothing to act with.

use robot_model::profile::{ProfileError, RobotProfile, PROFILE_SCHEMA_VERSION};
use robot_types::schema::{SchemaVersion, Strictness};

use super::source::{Claim, Source, Unit};

/// The versions a discovery result is bound to (item 11).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Binding {
    /// The robot description version the result was produced from.
    pub description_version: String,
    /// The firmware version the result was produced against.
    pub firmware_version: String,
}

/// Whether a binding still holds.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Staleness {
    /// Both versions are the ones the result was bound to.
    Current,
    /// A version changed, so the result is stale and the method MUST run
    /// again before the result is used (item 11).
    Stale {
        /// `"description"` or `"firmware"`.
        field: &'static str,
        /// The version the result was bound to.
        bound: String,
        /// The version found now.
        found: String,
    },
}

impl Staleness {
    /// Whether the result must be rerun before use.
    #[must_use]
    pub const fn is_stale(&self) -> bool {
        matches!(self, Self::Stale { .. })
    }
}

impl Binding {
    /// Compares this binding with the versions in force now.
    ///
    /// Reports the description before the firmware, so a result bound to a
    /// superseded description does not get explained by a firmware change.
    #[must_use]
    pub fn staleness_against(
        &self,
        description_version: &str,
        firmware_version: &str,
    ) -> Staleness {
        if self.description_version != description_version {
            return Staleness::Stale {
                field: "description",
                bound: self.description_version.clone(),
                found: description_version.to_owned(),
            };
        }
        if self.firmware_version != firmware_version {
            return Staleness::Stale {
                field: "firmware",
                bound: self.firmware_version.clone(),
                found: firmware_version.to_owned(),
            };
        }
        Staleness::Current
    }
}

/// One joint's declared motion facts, from source (a) (item 2).
#[derive(Clone, PartialEq, Debug)]
pub struct JointFacts {
    /// Joint name.
    pub name: String,
    /// Declared position range, radians, if the description bounds it.
    pub position: Option<(f64, f64)>,
    /// Declared velocity limit, rad/s.
    pub velocity: f64,
    /// Declared effort limit, N m.
    pub effort: f64,
}

/// One link's declared inertial facts, from source (a) (item 4).
#[derive(Clone, PartialEq, Debug)]
pub struct LinkFacts {
    /// Link name.
    pub name: String,
    /// Mass, kg.
    pub mass: f64,
    /// Centre of mass in the link frame, m.
    pub center_of_mass: (f64, f64, f64),
    /// Principal moments about the centre of mass, kg m^2.
    pub principal_inertia: (f64, f64, f64),
    /// Products of inertia, kg m^2.
    pub products_of_inertia: (f64, f64, f64),
}

/// Why a candidate profile was refused before being written (item 8).
#[derive(Clone, PartialEq, Debug)]
pub enum CandidateError {
    /// The profile failed the Section 7.1 validation.
    Schema(ProfileError),
    /// The profile is at a schema version this tool does not write.
    SchemaVersion {
        /// What the profile carries.
        found: SchemaVersion,
        /// What this tool writes.
        expected: SchemaVersion,
    },
    /// The profile declares no actuated joint, so there is nothing to
    /// discover about its motion.
    NoActuatedJoints,
}

impl core::fmt::Display for CandidateError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Schema(error) => write!(
                f,
                "the candidate profile fails the schema validation of SPECS.md Section 7.1: \
                 {error:?}"
            ),
            Self::SchemaVersion { found, expected } => write!(
                f,
                "the candidate profile is at schema version {found} and this tool writes \
                 {expected}; Section 7.1 requires an explicit migration"
            ),
            Self::NoActuatedJoints => f.write_str(
                "the candidate profile declares no actuated joint, so there is no motion, \
                 range or effort limit to discover",
            ),
        }
    }
}

impl core::error::Error for CandidateError {}

/// A candidate profile: the facts discovery assembled, in a form that cannot
/// be activated.
///
/// Construction is the gate of item 8 — the source profile must already have
/// come through the importer (whose own refusal rules rejected anything it
/// could not represent) and must pass Section 7.1 validation here.
#[derive(Clone, PartialEq, Debug)]
pub struct CandidateProfile {
    robot: String,
    schema_version: SchemaVersion,
    binding: Binding,
    importer: String,
    import_warnings: Vec<String>,
    joints: Vec<JointFacts>,
    links: Vec<LinkFacts>,
}

impl CandidateProfile {
    /// Builds a candidate from a profile an importer produced.
    ///
    /// `importer` names the import path (for item 9's attribution) and
    /// `import_warnings` carries its non-fatal findings, which Section 7.1
    /// requires be reported rather than dropped.
    ///
    /// # Errors
    ///
    /// [`CandidateError`] when the profile fails Section 7.1 validation, is at
    /// another schema version, or has no actuated joint. The extension table
    /// is checked at [`Strictness::Preserving`], which is the strictness
    /// Section 7.1 gives non-control tooling: unknown namespaced extensions
    /// are preserved rather than interpreted, and only activation — a human
    /// decision elsewhere — applies the stricter rule.
    pub fn from_imported(
        profile: &RobotProfile,
        importer: &str,
        import_warnings: &[String],
    ) -> Result<Self, CandidateError> {
        profile.validate().map_err(CandidateError::Schema)?;
        profile
            .extensions
            .validate(&[], Strictness::Preserving)
            .map_err(|error| CandidateError::Schema(ProfileError::from(error)))?;
        if profile.schema_version != PROFILE_SCHEMA_VERSION {
            return Err(CandidateError::SchemaVersion {
                found: profile.schema_version,
                expected: PROFILE_SCHEMA_VERSION,
            });
        }
        if profile.actuated_joints().next().is_none() {
            return Err(CandidateError::NoActuatedJoints);
        }

        let joints = profile
            .actuated_joints()
            .map(|joint| JointFacts {
                name: joint.name.to_string(),
                position: joint
                    .limits
                    .position
                    .map(|range| (range.lo.value(), range.hi.value())),
                velocity: joint.limits.velocity.value(),
                effort: joint.limits.effort.value(),
            })
            .collect();
        let links = profile
            .links
            .iter()
            .map(|link| {
                let mass = &link.mass;
                LinkFacts {
                    name: link.name.to_string(),
                    mass: mass.mass.value(),
                    center_of_mass: (
                        mass.center_of_mass.x,
                        mass.center_of_mass.y,
                        mass.center_of_mass.z,
                    ),
                    principal_inertia: (mass.inertia.ixx, mass.inertia.iyy, mass.inertia.izz),
                    products_of_inertia: (mass.inertia.ixy, mass.inertia.ixz, mass.inertia.iyz),
                }
            })
            .collect();

        Ok(Self {
            robot: profile.name.to_string(),
            schema_version: profile.schema_version,
            binding: Binding {
                description_version: profile.profile_version.clone(),
                firmware_version: profile.firmware.version.clone(),
            },
            importer: importer.to_owned(),
            import_warnings: import_warnings.to_vec(),
            joints,
            links,
        })
    }

    /// The robot's profile name.
    #[must_use]
    pub fn robot(&self) -> &str {
        &self.robot
    }

    /// The schema version the candidate was validated at.
    #[must_use]
    pub const fn schema_version(&self) -> SchemaVersion {
        self.schema_version
    }

    /// The description and firmware versions this candidate is bound to.
    #[must_use]
    pub const fn binding(&self) -> &Binding {
        &self.binding
    }

    /// The import path that produced it.
    #[must_use]
    pub fn importer(&self) -> &str {
        &self.importer
    }

    /// The importer's non-fatal findings.
    #[must_use]
    pub fn import_warnings(&self) -> &[String] {
        &self.import_warnings
    }

    /// The declared motion facts, in profile order.
    #[must_use]
    pub fn joints(&self) -> &[JointFacts] {
        &self.joints
    }

    /// The declared inertial facts, in profile order.
    #[must_use]
    pub fn links(&self) -> &[LinkFacts] {
        &self.links
    }

    /// Every value source (a) states, as claims: joint ranges, velocity and
    /// effort limits (item 2) and masses, centres of mass and inertias
    /// (item 4).
    #[must_use]
    pub fn description_claims(&self) -> Vec<Claim> {
        let source = Source::Description {
            profile: self.robot.clone(),
            profile_version: self.binding.description_version.clone(),
        };
        let mut claims = Vec::new();
        let mut push = |quantity: String, value: f64, unit: Unit| {
            claims.push(Claim {
                quantity,
                value,
                unit,
                source: source.clone(),
            });
        };
        for joint in &self.joints {
            if let Some((lower, upper)) = joint.position {
                push(
                    format!("joint/{}/position_lower", joint.name),
                    lower,
                    Unit::Radians,
                );
                push(
                    format!("joint/{}/position_upper", joint.name),
                    upper,
                    Unit::Radians,
                );
            }
            push(
                format!("joint/{}/velocity_limit", joint.name),
                joint.velocity,
                Unit::RadiansPerSecond,
            );
            push(
                format!("joint/{}/effort_limit", joint.name),
                joint.effort,
                Unit::NewtonMetres,
            );
        }
        for link in &self.links {
            push(
                format!("link/{}/mass", link.name),
                link.mass,
                Unit::Kilograms,
            );
            for (axis, value) in [
                ("x", link.center_of_mass.0),
                ("y", link.center_of_mass.1),
                ("z", link.center_of_mass.2),
            ] {
                push(
                    format!("link/{}/com_{axis}", link.name),
                    value,
                    Unit::Metres,
                );
            }
            for (name, value) in [
                ("ixx", link.principal_inertia.0),
                ("iyy", link.principal_inertia.1),
                ("izz", link.principal_inertia.2),
                ("ixy", link.products_of_inertia.0),
                ("ixz", link.products_of_inertia.1),
                ("iyz", link.products_of_inertia.2),
            ] {
                push(
                    format!("link/{}/inertia_{name}", link.name),
                    value,
                    Unit::KilogramMetresSquared,
                );
            }
        }
        claims
    }
}

/// A human decision record authorizing activation under Sections 11.1 and 12.
///
/// Parsed from the record's own text rather than asserted by a caller, so
/// "a human decided this" means a document exists that says so, names the
/// robot, and names both versions the decision was made against.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct HumanDecisionRecord {
    /// Where the record lives, e.g. `docs/decisions/0037-....md`.
    pub source: String,
    /// The robot the decision is about.
    pub robot: String,
    /// The description version it was made against.
    pub description_version: String,
    /// The firmware version it was made against.
    pub firmware_version: String,
}

/// Why a document is not a usable decision record.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum DecisionRecordError {
    /// A required field is absent.
    MissingField {
        /// The field's prefix, as the record must write it.
        field: &'static str,
        /// The document.
        source: String,
    },
    /// The record is not accepted, so it decides nothing yet.
    NotAccepted {
        /// The document.
        source: String,
    },
}

impl core::fmt::Display for DecisionRecordError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::MissingField { field, source } => write!(
                f,
                "{source} is not an activation decision record: it has no {field:?} line"
            ),
            Self::NotAccepted { source } => write!(
                f,
                "{source} does not carry \"Status: accepted\", so it authorizes no activation"
            ),
        }
    }
}

impl core::error::Error for DecisionRecordError {}

impl HumanDecisionRecord {
    /// The three field prefixes a record must carry, and the status line.
    const ACTIVATES: &'static str = "- Activates:";
    const DESCRIPTION: &'static str = "- Description version:";
    const FIRMWARE: &'static str = "- Firmware version:";

    /// Parses `text` as the decision record at `source`.
    ///
    /// # Errors
    ///
    /// [`DecisionRecordError`] naming the missing field or the missing
    /// acceptance.
    pub fn parse(source: &str, text: &str) -> Result<Self, DecisionRecordError> {
        let field = |prefix: &'static str| -> Result<String, DecisionRecordError> {
            text.lines()
                .find_map(|line| line.trim().strip_prefix(prefix))
                .map(|value| value.trim().to_owned())
                .filter(|value| !value.is_empty())
                .ok_or_else(|| DecisionRecordError::MissingField {
                    field: prefix,
                    source: source.to_owned(),
                })
        };
        let robot = field(Self::ACTIVATES)?;
        let description_version = field(Self::DESCRIPTION)?;
        let firmware_version = field(Self::FIRMWARE)?;
        if !text
            .lines()
            .any(|line| line.trim().starts_with("Status: accepted"))
        {
            return Err(DecisionRecordError::NotAccepted {
                source: source.to_owned(),
            });
        }
        Ok(Self {
            source: source.to_owned(),
            robot,
            description_version,
            firmware_version,
        })
    }
}

/// Why activation is refused. Every variant is a refusal; there is no
/// variant that activates anything.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ActivationRefusal {
    /// No human decision record was supplied (A-50's standing state).
    NoDecisionRecord {
        /// The candidate's robot.
        robot: String,
    },
    /// A decision record was supplied for a different robot or version.
    RecordDoesNotMatch {
        /// Which field disagrees.
        field: &'static str,
        /// What the candidate says.
        candidate: String,
        /// What the record says.
        record: String,
        /// The record.
        source: String,
    },
    /// Conflicting source values are open (item 7).
    OpenConflicts {
        /// How many quantities disagree.
        count: usize,
        /// The first few quantities, for the message.
        quantities: Vec<String>,
    },
    /// The result is stale (item 11).
    Stale {
        /// The staleness found.
        staleness: Staleness,
    },
    /// The report records a capability as not attempted, so sections of it
    /// are absent; a human activating on it would be acting on a partial
    /// result without being told.
    NotAttempted {
        /// What was not attempted.
        parts: Vec<String>,
    },
}

impl core::fmt::Display for ActivationRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NoDecisionRecord { robot } => write!(
                f,
                "activation of {robot} is refused: Section 7.7 item 8 makes activation a human \
                 decision under Sections 11.1 and 12, and no decision record was supplied"
            ),
            Self::RecordDoesNotMatch {
                field,
                candidate,
                record,
                source,
            } => write!(
                f,
                "activation is refused: the candidate's {field} is {candidate:?} and {source} \
                 decides for {record:?}"
            ),
            Self::OpenConflicts { count, quantities } => write!(
                f,
                "activation is refused: {count} quantities disagree between sources, including \
                 {quantities:?}; Section 7.7 item 7 blocks activation until a human resolves them"
            ),
            Self::Stale { staleness } => match staleness {
                Staleness::Current => f.write_str("activation is refused: the result is stale"),
                Staleness::Stale {
                    field,
                    bound,
                    found,
                } => write!(
                    f,
                    "activation is refused: the result is bound to {field} version {bound:?} and \
                     {found:?} is in force; Section 7.7 item 11 requires another run"
                ),
            },
            Self::NotAttempted { parts } => write!(
                f,
                "activation is refused: {parts:?} were not attempted by this run, so the report \
                 is partial under Section 7.7 item 10"
            ),
        }
    }
}

impl core::error::Error for ActivationRefusal {}

/// The verdict that a human *may* now decide to activate.
///
/// Deliberately empty: it carries no profile, no configuration and no handle.
/// Nothing in this crate turns it into an activation, and a control-path crate
/// cannot obtain one because it may not depend on this crate.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ActivationReadiness {
    _private: (),
}

impl ActivationReadiness {
    /// The only constructor, crate-internal, reachable only through the
    /// activation check.
    pub(super) const fn new() -> Self {
        Self { _private: () }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use robot_model::fixtures::unitree_g1_29dof_usd;

    fn candidate() -> CandidateProfile {
        let profile = unitree_g1_29dof_usd().expect("the vendored G1 layer imports");
        CandidateProfile::from_imported(&profile, "robot_model::usd::import_fixed_base", &[])
            .expect("the vendored G1 passes Section 7.1 validation")
    }

    #[test]
    fn a_candidate_carries_the_declared_limits_and_inertias_of_source_a() {
        let candidate = candidate();
        assert_eq!(
            candidate.joints().len(),
            29,
            "the G1 has 29 actuated joints"
        );
        assert!(candidate.links().len() > 29);
        let knee = candidate
            .joints()
            .iter()
            .find(|joint| joint.name == "left_knee_joint")
            .expect("the G1 has a left knee");
        let (lower, upper) = knee.position.expect("the knee declares a range");
        assert!(lower < upper);
        assert!(knee.velocity > 0.0 && knee.effort > 0.0);
        let pelvis = candidate
            .links()
            .iter()
            .find(|link| link.name == "pelvis")
            .expect("the root is the pelvis");
        assert!(pelvis.mass > 0.0);
        assert!(pelvis.principal_inertia.0 > 0.0);
    }

    #[test]
    fn the_claims_name_every_limit_and_every_inertial_parameter() {
        let claims = candidate().description_claims();
        let has = |quantity: &str| claims.iter().any(|claim| claim.quantity == quantity);
        for quantity in [
            "joint/left_knee_joint/position_lower",
            "joint/left_knee_joint/position_upper",
            "joint/left_knee_joint/velocity_limit",
            "joint/left_knee_joint/effort_limit",
            "link/pelvis/mass",
            "link/pelvis/com_x",
            "link/pelvis/inertia_ixx",
            "link/pelvis/inertia_iyz",
        ] {
            assert!(has(quantity), "no claim for {quantity}");
        }
        assert!(claims
            .iter()
            .all(|claim| matches!(claim.source, Source::Description { .. })));
    }

    #[test]
    fn a_profile_that_fails_section_7_1_validation_cannot_become_a_candidate() {
        let mut profile = unitree_g1_29dof_usd().expect("the vendored G1 layer imports");
        profile.joints.truncate(1);
        let error = CandidateProfile::from_imported(&profile, "test", &[]).unwrap_err();
        assert!(matches!(error, CandidateError::Schema(_)), "{error:?}");
        assert!(error.to_string().contains("Section 7.1"));
    }

    #[test]
    fn a_result_is_bound_to_one_description_and_one_firmware_version() {
        let candidate = candidate();
        let binding = candidate.binding();
        assert_eq!(
            binding.staleness_against(&binding.description_version, &binding.firmware_version),
            Staleness::Current
        );
        let stale = binding.staleness_against("other-revision", &binding.firmware_version);
        assert!(stale.is_stale());
        assert_eq!(
            stale,
            Staleness::Stale {
                field: "description",
                bound: binding.description_version.clone(),
                found: "other-revision".to_owned(),
            }
        );
        assert!(binding
            .staleness_against(&binding.description_version, "fw-2")
            .is_stale());
    }

    #[test]
    fn a_decision_record_must_name_the_robot_both_versions_and_its_acceptance() {
        let full = "- Activates: unitree-g1-29dof-usd\n\
                    - Description version: rev-1\n\
                    - Firmware version: fw-1\n\
                    Status: accepted\n";
        let record = HumanDecisionRecord::parse("docs/decisions/9999-test.md", full)
            .expect("a complete record parses");
        assert_eq!(record.robot, "unitree-g1-29dof-usd");
        assert_eq!(record.description_version, "rev-1");
        assert_eq!(record.firmware_version, "fw-1");

        let no_status = full.replace("Status: accepted\n", "Status: proposed\n");
        assert_eq!(
            HumanDecisionRecord::parse("r.md", &no_status),
            Err(DecisionRecordError::NotAccepted {
                source: "r.md".to_owned()
            })
        );
        let no_firmware = full.replace("- Firmware version: fw-1\n", "");
        assert_eq!(
            HumanDecisionRecord::parse("r.md", &no_firmware),
            Err(DecisionRecordError::MissingField {
                field: HumanDecisionRecord::FIRMWARE,
                source: "r.md".to_owned()
            })
        );
    }

    #[test]
    fn no_committed_decision_record_authorizes_activating_any_robot() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/decisions");
        let mut authorizing = Vec::new();
        for entry in std::fs::read_dir(dir).expect("the decision records are in the repository") {
            let path = entry.expect("a readable directory entry").path();
            let text = std::fs::read_to_string(&path).expect("a readable record");
            if let Ok(record) = HumanDecisionRecord::parse(&path.display().to_string(), &text) {
                authorizing.push(record);
            }
        }
        assert_eq!(
            authorizing,
            Vec::new(),
            "a record now authorizes activation; A-50's standing state has changed and the \
             discovery report's refusal must be re-audited"
        );
    }
}
