//! The four source classes, their fixed ranking and the conflict rules of
//! SPECS.md Section 7.7 items 1 and 7.
//!
//! Item 1: "The method reads four source classes: (a) the versioned robot
//! description of Section 7.1; (b) the robot's own declared interface data
//! [...]; (c) measurements from the probe of item 3 or from logged episodes;
//! (d) manufacturer and third-party documents retrieved from the web. When
//! sources conflict, the ranking is (a), (b), (c), (d). The ranking is
//! declared in every report and is not chosen per value."
//!
//! Item 7: "the report MUST list every value with its source and state which
//! one is used. Values MUST NOT be averaged or merged silently."
//!
//! The ranking therefore lives in [`SourceClass::rank`] and nowhere else:
//! [`resolve`] reads it, and no caller may pass a different one. Two claims
//! about one quantity in different units are a conflict, not a conversion
//! opportunity — the method has no cited authority for a unit it was not
//! given.

use std::fmt::Write as _;

/// A source class of item 1, with the ranking that section fixes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SourceClass {
    /// (a) The versioned robot description of Section 7.1.
    Description,
    /// (b) The robot's own declared interface data, read through the transport
    /// of Section 6 in commissioning mode.
    DeclaredInterface,
    /// (c) Measurements from the probe of item 3 or from logged episodes.
    LoggedMeasurement,
    /// (d) Manufacturer and third-party documents retrieved from the web.
    WebDocument,
}

impl SourceClass {
    /// Every class, highest-ranked first.
    pub const ALL: [Self; 4] = [
        Self::Description,
        Self::DeclaredInterface,
        Self::LoggedMeasurement,
        Self::WebDocument,
    ];

    /// Rank, 0 highest. Fixed by item 1; never chosen per value.
    #[must_use]
    pub const fn rank(self) -> u8 {
        match self {
            Self::Description => 0,
            Self::DeclaredInterface => 1,
            Self::LoggedMeasurement => 2,
            Self::WebDocument => 3,
        }
    }

    /// The letter Section 7.7 item 1 gives the class.
    #[must_use]
    pub const fn letter(self) -> char {
        match self {
            Self::Description => 'a',
            Self::DeclaredInterface => 'b',
            Self::LoggedMeasurement => 'c',
            Self::WebDocument => 'd',
        }
    }

    /// The name used in a report.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Description => "robot description",
            Self::DeclaredInterface => "declared interface data",
            Self::LoggedMeasurement => "logged measurement",
            Self::WebDocument => "web document",
        }
    }

    /// Whether a value from this class is a proposal rather than evidence
    /// (item 6: a web-sourced value "MUST NOT close an acceptance row or
    /// control a hazard of Section 12.2").
    #[must_use]
    pub const fn is_proposal_only(self) -> bool {
        matches!(self, Self::WebDocument)
    }

    /// The ranking line every report declares (item 1).
    #[must_use]
    pub fn declared_ranking() -> String {
        let mut line = String::from("source ranking (SPECS.md Section 7.7 item 1):");
        for class in Self::ALL {
            let _ = write!(line, " ({}) {}", class.letter(), class.name());
        }
        line
    }
}

impl core::fmt::Display for SourceClass {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "({}) {}", self.letter(), self.name())
    }
}

/// A retrieved web document, with everything item 6 requires of it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct WebDocument {
    /// The URL it came from.
    pub url: String,
    /// Retrieval date, ISO 8601.
    pub retrieved: String,
    /// Document version as the document states it.
    pub document_version: String,
    /// Content hash of the retrieved bytes.
    pub content_hash: String,
    /// The robot model the document claims to apply to.
    pub robot_model: String,
    /// The firmware version it claims to apply to.
    pub firmware_version: String,
    /// The query that found it.
    pub query: String,
}

/// One concrete source, with the provenance its class requires.
#[derive(Clone, PartialEq, Debug)]
pub enum Source {
    /// (a) A versioned robot description.
    Description {
        /// Profile name.
        profile: String,
        /// Profile version.
        profile_version: String,
    },
    /// (b) Interface data the robot declared over the transport.
    DeclaredInterface {
        /// Firmware version the device reported.
        firmware_version: String,
        /// Which interface field carried it.
        field: String,
    },
    /// (c) A measurement from a logged episode or a probe run.
    LoggedMeasurement {
        /// The run or episode the measurement came from.
        run: String,
        /// The excitation signal, per item 4.
        excitation: String,
        /// The fit residual.
        residual: f64,
        /// The uncertainty of the value, per item 4.
        uncertainty: f64,
    },
    /// (d) A claim extracted from a retrieved document.
    WebDocument(WebDocument),
}

impl Source {
    /// Which class this source belongs to.
    #[must_use]
    pub const fn class(&self) -> SourceClass {
        match self {
            Self::Description { .. } => SourceClass::Description,
            Self::DeclaredInterface { .. } => SourceClass::DeclaredInterface,
            Self::LoggedMeasurement { .. } => SourceClass::LoggedMeasurement,
            Self::WebDocument(_) => SourceClass::WebDocument,
        }
    }

    /// A single-line label naming the source precisely enough to find it
    /// again, which is what item 7's "every value with its source" needs.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Description {
                profile,
                profile_version,
            } => format!("(a) description {profile}@{profile_version}"),
            Self::DeclaredInterface {
                firmware_version,
                field,
            } => format!("(b) interface {field} at firmware {firmware_version}"),
            Self::LoggedMeasurement {
                run,
                excitation,
                residual,
                uncertainty,
            } => format!(
                "(c) measurement {run} excitation {excitation} residual {residual:.6} \
                 uncertainty {uncertainty:.6}"
            ),
            Self::WebDocument(doc) => format!(
                "(d) web {} retrieved {} version {} hash {} applies to {} firmware {} query {:?}",
                doc.url,
                doc.retrieved,
                doc.document_version,
                doc.content_hash,
                doc.robot_model,
                doc.firmware_version,
                doc.query
            ),
        }
    }
}

/// The unit a claimed value is in. Two claims in different units disagree;
/// nothing here converts between them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Unit {
    /// Joint position, radians.
    Radians,
    /// Joint velocity, radians per second.
    RadiansPerSecond,
    /// Joint effort, newton metres.
    NewtonMetres,
    /// Mass, kilograms.
    Kilograms,
    /// Length, metres.
    Metres,
    /// Inertia, kilogram metres squared.
    KilogramMetresSquared,
    /// A ratio or count.
    Dimensionless,
}

impl Unit {
    /// The symbol used in a report.
    #[must_use]
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Radians => "rad",
            Self::RadiansPerSecond => "rad/s",
            Self::NewtonMetres => "N.m",
            Self::Kilograms => "kg",
            Self::Metres => "m",
            Self::KilogramMetresSquared => "kg.m^2",
            Self::Dimensionless => "1",
        }
    }
}

impl core::fmt::Display for Unit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.symbol())
    }
}

/// How closely two descriptions of one robot must agree before the
/// difference is a disagreement rather than storage precision.
///
/// The four numbers are SPECS.md Section 7.1's agreement contract (ADR 0035),
/// which derives each from how the vendored files store the quantity and says
/// explicitly that none is a measured residual. A quantity whose unit the
/// contract does not cover — mass, inertia, a ratio — has no stated tolerance,
/// so this type requires exact equality for it rather than inventing one: an
/// invented tolerance would decide a conflict silently, which item 7 forbids.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct AgreementTolerances {
    /// Joint position limits, radians.
    pub position: f64,
    /// Joint velocity limits, radians per second.
    pub velocity: f64,
    /// Drive effort limits, newton metres.
    pub effort: f64,
    /// Link positions, metres.
    pub length: f64,
}

impl AgreementTolerances {
    /// The contract of SPECS.md Section 7.1: 1e-5 rad, 1e-4 rad s^-1,
    /// 1e-3 N m and 1e-6 m.
    pub const DECLARED: Self = Self {
        position: 1e-5,
        velocity: 1e-4,
        effort: 1e-3,
        length: 1e-6,
    };

    /// The tolerance for `unit`, or exactly zero where Section 7.1 states
    /// none.
    #[must_use]
    pub const fn for_unit(&self, unit: Unit) -> f64 {
        match unit {
            Unit::Radians => self.position,
            Unit::RadiansPerSecond => self.velocity,
            Unit::NewtonMetres => self.effort,
            Unit::Metres => self.length,
            Unit::Kilograms | Unit::KilogramMetresSquared | Unit::Dimensionless => 0.0,
        }
    }
}

/// One value of one quantity from one source.
#[derive(Clone, PartialEq, Debug)]
pub struct Claim {
    /// The quantity, e.g. `joint/left_knee_joint/position_upper`.
    pub quantity: String,
    /// The claimed value.
    pub value: f64,
    /// The unit the value is in.
    pub unit: Unit,
    /// Where it came from.
    pub source: Source,
}

/// Why the values of one quantity disagree.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Disagreement {
    /// The numbers differ by more than the declared tolerance.
    Value,
    /// The units differ, so the numbers are not comparable at all.
    Unit,
}

impl core::fmt::Display for Disagreement {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Value => f.write_str("value"),
            Self::Unit => f.write_str("unit"),
        }
    }
}

/// Disagreeing claims about one quantity. An open item under item 7: it
/// blocks activation until a human resolves it.
#[derive(Clone, PartialEq, Debug)]
pub struct Conflict {
    /// The quantity.
    pub quantity: String,
    /// What disagrees.
    pub disagreement: Disagreement,
    /// Every claimed value with its unit and source label, highest-ranked
    /// source first. Nothing is dropped and nothing is averaged.
    pub values: Vec<(f64, Unit, String)>,
    /// The value the report uses meanwhile: the highest-ranked one.
    pub used: f64,
    /// The unit of the used value.
    pub used_unit: Unit,
}

/// The value used for one quantity, with its source.
#[derive(Clone, PartialEq, Debug)]
pub struct Resolved {
    /// The quantity.
    pub quantity: String,
    /// The value.
    pub value: f64,
    /// Its unit.
    pub unit: Unit,
    /// The class it came from.
    pub class: SourceClass,
    /// Its full source label.
    pub source: String,
    /// Only a web document supplied it: a proposal at secondary-source
    /// evidence level, never evidence for an acceptance row or a hazard
    /// control (item 6).
    pub proposal: bool,
}

/// Resolves claims by the fixed ranking of item 1.
///
/// Returns the used value for every quantity and one [`Conflict`] per
/// quantity whose claims disagree — by more than `tolerances` allows for the
/// quantity's unit, or in unit at all. The output is ordered by quantity
/// name, so two runs over the same claims produce the same report (item 9).
#[must_use]
pub fn resolve(
    claims: &[Claim],
    tolerances: &AgreementTolerances,
) -> (Vec<Resolved>, Vec<Conflict>) {
    let mut quantities: Vec<&str> = claims.iter().map(|c| c.quantity.as_str()).collect();
    quantities.sort_unstable();
    quantities.dedup();

    let mut used = Vec::with_capacity(quantities.len());
    let mut conflicts = Vec::new();
    for quantity in quantities {
        let mut these: Vec<&Claim> = claims.iter().filter(|c| c.quantity == quantity).collect();
        // Stable sort: claims of equal rank keep the order the caller built
        // them in, so the chosen value does not depend on sort internals.
        these.sort_by_key(|c| c.source.class().rank());
        let best = these[0];
        let class = best.source.class();
        used.push(Resolved {
            quantity: quantity.to_owned(),
            value: best.value,
            unit: best.unit,
            class,
            source: best.source.label(),
            proposal: class.is_proposal_only(),
        });

        let unit_clash = these.iter().any(|c| c.unit != best.unit);
        let value_clash = these.iter().any(|c| {
            c.unit == best.unit && !within(c.value, best.value, tolerances.for_unit(best.unit))
        });
        if unit_clash || value_clash {
            conflicts.push(Conflict {
                quantity: quantity.to_owned(),
                disagreement: if unit_clash {
                    Disagreement::Unit
                } else {
                    Disagreement::Value
                },
                values: these
                    .iter()
                    .map(|c| (c.value, c.unit, c.source.label()))
                    .collect(),
                used: best.value,
                used_unit: best.unit,
            });
        }
    }
    (used, conflicts)
}

/// Whether two claimed numbers agree. A non-finite value never agrees with
/// anything, including itself: a NaN limit is a defect in the source, not a
/// match.
fn within(a: f64, b: f64, tolerance: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= tolerance
}

#[cfg(test)]
mod tests {
    use super::*;

    fn description(value: f64) -> Claim {
        Claim {
            quantity: "joint/knee/position_upper".to_owned(),
            value,
            unit: Unit::Radians,
            source: Source::Description {
                profile: "unitree-g1-29dof-usd".to_owned(),
                profile_version: "1.0".to_owned(),
            },
        }
    }

    fn web(value: f64, unit: Unit) -> Claim {
        Claim {
            quantity: "joint/knee/position_upper".to_owned(),
            value,
            unit,
            source: Source::WebDocument(WebDocument {
                url: "https://example.org/g1-manual.pdf".to_owned(),
                retrieved: "2026-11-29".to_owned(),
                document_version: "1.2".to_owned(),
                content_hash: "sha256:00".to_owned(),
                robot_model: "G1 29dof".to_owned(),
                firmware_version: "1.0".to_owned(),
                query: "unitree g1 knee range".to_owned(),
            }),
        }
    }

    #[test]
    fn the_ranking_is_the_one_item_one_fixes_and_is_declared_in_full() {
        let ranks: Vec<u8> = SourceClass::ALL.iter().map(|c| c.rank()).collect();
        assert_eq!(ranks, vec![0, 1, 2, 3]);
        let line = SourceClass::declared_ranking();
        for class in SourceClass::ALL {
            assert!(line.contains(class.name()), "{line} omits {class}");
        }
    }

    #[test]
    fn the_highest_ranked_source_supplies_the_value_and_is_never_averaged() {
        let claims = [web(3.0, Unit::Radians), description(2.0)];
        let (used, conflicts) = resolve(&claims, &AgreementTolerances::DECLARED);
        assert_eq!(used.len(), 1);
        assert_eq!(used[0].value, 2.0, "the description outranks the web");
        assert_eq!(used[0].class, SourceClass::Description);
        assert!(!used[0].proposal);
        assert_eq!(conflicts.len(), 1);
        assert_eq!(conflicts[0].disagreement, Disagreement::Value);
        assert_eq!(conflicts[0].values.len(), 2, "both values are listed");
        assert_eq!(conflicts[0].used, 2.0);
        assert!(
            conflicts[0].values.iter().all(|(v, _, _)| *v != 2.5),
            "no mean of 2.0 and 3.0 appears anywhere"
        );
    }

    #[test]
    fn a_value_only_a_web_document_supplies_is_marked_a_proposal() {
        let (used, conflicts) = resolve(&[web(3.0, Unit::Radians)], &AgreementTolerances::DECLARED);
        assert!(
            conflicts.is_empty(),
            "one source cannot disagree with itself"
        );
        assert!(used[0].proposal);
        assert!(used[0].source.contains("query"));
        assert!(used[0].source.contains("sha256:00"));
    }

    #[test]
    fn claims_in_different_units_are_a_conflict_rather_than_a_conversion() {
        let claims = [description(2.0), web(114.59, Unit::Dimensionless)];
        let (used, conflicts) = resolve(&claims, &AgreementTolerances::DECLARED);
        assert_eq!(used[0].unit, Unit::Radians);
        assert_eq!(conflicts.len(), 1);
        assert_eq!(conflicts[0].disagreement, Disagreement::Unit);
    }

    #[test]
    fn agreeing_sources_produce_no_conflict() {
        let mut agreeing = description(2.0);
        agreeing.source = Source::DeclaredInterface {
            firmware_version: "1.0".to_owned(),
            field: "joint_limit_upper".to_owned(),
        };
        let (used, conflicts) = resolve(
            &[description(2.0), agreeing],
            &AgreementTolerances::DECLARED,
        );
        assert_eq!(used.len(), 1);
        assert!(conflicts.is_empty());
        assert_eq!(used[0].class, SourceClass::Description);
    }

    #[test]
    fn agreement_is_judged_at_the_tolerance_section_7_1_states_for_the_unit() {
        let interface = |value: f64| Claim {
            source: Source::DeclaredInterface {
                firmware_version: "1.0".to_owned(),
                field: "joint_limit_upper".to_owned(),
            },
            ..description(value)
        };
        let (_, inside) = resolve(
            &[description(2.0), interface(2.0 + 5e-6)],
            &AgreementTolerances::DECLARED,
        );
        assert!(
            inside.is_empty(),
            "5e-6 rad is inside the stated 1e-5 rad, so it is storage precision"
        );
        let (_, outside) = resolve(
            &[description(2.0), interface(2.0 + 5e-4)],
            &AgreementTolerances::DECLARED,
        );
        assert_eq!(
            outside.len(),
            1,
            "5e-4 rad is two descriptions stating different limits"
        );
    }

    #[test]
    fn a_unit_with_no_stated_tolerance_requires_exact_agreement() {
        assert_eq!(
            AgreementTolerances::DECLARED.for_unit(Unit::Kilograms),
            0.0,
            "Section 7.1 states no mass tolerance, so none is invented"
        );
        let mass = |value: f64, source: Source| Claim {
            quantity: "link/pelvis/mass".to_owned(),
            value,
            unit: Unit::Kilograms,
            source,
        };
        let (_, conflicts) = resolve(
            &[
                mass(
                    7.5,
                    Source::Description {
                        profile: "g1".to_owned(),
                        profile_version: "1.0".to_owned(),
                    },
                ),
                mass(7.500_000_1, web(0.0, Unit::Kilograms).source),
            ],
            &AgreementTolerances::DECLARED,
        );
        assert_eq!(conflicts.len(), 1);
    }

    #[test]
    fn a_non_finite_claim_never_counts_as_agreement() {
        let (_, conflicts) = resolve(
            &[description(f64::NAN), web(2.0, Unit::Radians)],
            &AgreementTolerances::DECLARED,
        );
        assert_eq!(conflicts.len(), 1, "a NaN limit is a defect, not a match");
    }

    #[test]
    fn resolution_is_ordered_by_quantity_so_two_runs_agree() {
        let mut second = description(1.0);
        second.quantity = "aaa/first".to_owned();
        let forwards = resolve(
            &[description(2.0), second.clone()],
            &AgreementTolerances::DECLARED,
        )
        .0;
        let backwards = resolve(&[second, description(2.0)], &AgreementTolerances::DECLARED).0;
        assert_eq!(forwards, backwards);
        assert_eq!(forwards[0].quantity, "aaa/first");
    }
}
