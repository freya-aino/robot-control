//! The check that keeps `docs/multi-agent-integration.md` in step with the
//! extension points of SPECS.md Section 9.3.
//!
//! That guide designates nine classes of integration work and says which units
//! each is cut into. One class — adding a provider at a Section 9.3 extension
//! point — enumerates the seams by name, and an enumeration in prose rots:
//! Section 9.8 added three seams in one change, and nothing would have noticed
//! if the guide had kept listing eleven. The guide's own maintenance clause
//! therefore promises that this is enforced rather than requested, and this
//! module is that enforcement.
//!
//! The rule is the same one SPECS.md Section 14 lives under, applied to a
//! different table: the specification is the authority, the document that
//! mirrors it is checked against it line by line, and a mismatch names what is
//! missing on which side.

/// A disagreement between the specification's table and the guide's list.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Mismatch {
    /// The specification declares a seam the guide does not list.
    MissingFromGuide {
        /// The seam's name, as Section 9.3 writes it.
        name: String,
    },
    /// The guide lists a seam the specification does not declare.
    UnknownInSpecification {
        /// The name the guide used.
        name: String,
    },
    /// Both list the same seams, in different orders. The guide follows the
    /// specification's order, so a reader comparing them does not have to
    /// search.
    OutOfOrder {
        /// Position in the specification's table.
        position: usize,
        /// What the specification has there.
        specification: String,
        /// What the guide has there.
        guide: String,
    },
}

impl core::fmt::Display for Mismatch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::MissingFromGuide { name } => write!(
                f,
                "SPECS.md Section 9.3 declares the {name:?} extension point and \
                 docs/multi-agent-integration.md does not list it"
            ),
            Self::UnknownInSpecification { name } => write!(
                f,
                "docs/multi-agent-integration.md lists {name:?}, which is not an \
                 extension point of SPECS.md Section 9.3"
            ),
            Self::OutOfOrder {
                position,
                specification,
                guide,
            } => write!(
                f,
                "at position {position} the specification has {specification:?} and the \
                 guide has {guide:?}; the guide follows the specification's order"
            ),
        }
    }
}

impl core::error::Error for Mismatch {}

/// The extension-point names of SPECS.md Section 9.3, in table order.
///
/// Reads the first cell of every row of the one table in that section,
/// skipping its header and rule. Returns an empty vector if the section is not
/// found, which the caller treats as a mismatch rather than as agreement.
#[must_use]
pub fn declared_in_specification(spec: &str) -> Vec<String> {
    let Some(start) = spec.find("### 9.3 Algorithm interface") else {
        return Vec::new();
    };
    let rest = &spec[start..];
    let end = rest.find("### 9.4").unwrap_or(rest.len());
    rest[..end]
        .lines()
        .filter(|l| l.starts_with("| "))
        .filter(|l| !l.starts_with("| ---") && !l.starts_with("| Extension point"))
        .filter_map(|l| l.split('|').nth(1))
        .map(|cell| cell.trim().to_owned())
        .filter(|cell| !cell.is_empty())
        .collect()
}

/// The extension-point names listed by the guide's provider class, in order.
///
/// The list is the bullet list that follows the sentence naming this module,
/// so the guide says where its own authority comes from and the parser does
/// not have to guess which of its many bullet lists is the one.
#[must_use]
pub fn listed_in_guide(guide: &str) -> Vec<String> {
    let Some(start) = guide.find("`robot_devtools::extension_points`") else {
        return Vec::new();
    };
    guide[start..]
        .lines()
        .skip_while(|l| !l.starts_with("- "))
        .take_while(|l| l.starts_with("- "))
        .filter_map(|l| l.strip_prefix("- "))
        .map(|name| name.trim().to_owned())
        .collect()
}

/// Compares the two, reporting every disagreement rather than the first.
#[must_use]
pub fn compare(spec: &str, guide: &str) -> Vec<Mismatch> {
    let declared = declared_in_specification(spec);
    let listed = listed_in_guide(guide);
    let mut out = Vec::new();
    for name in &declared {
        if !listed.contains(name) {
            out.push(Mismatch::MissingFromGuide { name: name.clone() });
        }
    }
    for name in &listed {
        if !declared.contains(name) {
            out.push(Mismatch::UnknownInSpecification { name: name.clone() });
        }
    }
    if out.is_empty() {
        for (i, (d, l)) in declared.iter().zip(&listed).enumerate() {
            if d != l {
                out.push(Mismatch::OutOfOrder {
                    position: i,
                    specification: d.clone(),
                    guide: l.clone(),
                });
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPEC: &str = include_str!("../../../SPECS.md");
    const GUIDE: &str = include_str!("../../../docs/multi-agent-integration.md");

    #[test]
    fn the_guide_lists_every_extension_point_the_specification_declares() {
        let found = compare(SPEC, GUIDE);
        assert!(
            found.is_empty(),
            "{}",
            found
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; ")
        );
    }

    #[test]
    fn the_specification_still_declares_the_table_this_check_reads() {
        // A section rename or a table removed outright would otherwise make
        // this check pass by finding nothing on either side.
        let declared = declared_in_specification(SPEC);
        assert!(
            declared.len() >= 14,
            "Section 9.3 declared {} extension points; the check expects the \
             table it has carried since 0.10.0-draft",
            declared.len()
        );
        assert_eq!(declared[0], "Algorithm / learner");
        assert_eq!(listed_in_guide(GUIDE).len(), declared.len());
    }

    #[test]
    fn a_seam_missing_from_the_guide_is_named() {
        let spec = "### 9.3 Algorithm interface

| Extension point | Contract boundary | Dispatch and scope |
| --- | --- | --- |
| Algorithm / learner | x | y |
| Opponent and population provider | x | y |

### 9.4 Next";
        let guide = "see `robot_devtools::extension_points`:

- Algorithm / learner
";
        assert_eq!(
            compare(spec, guide),
            vec![Mismatch::MissingFromGuide {
                name: "Opponent and population provider".to_owned()
            }]
        );
        assert!(compare(spec, guide)[0]
            .to_string()
            .contains("does not list it"));
    }

    #[test]
    fn an_invented_seam_and_a_reordering_are_named_separately() {
        let spec = "### 9.3 Algorithm interface

| Extension point | Contract boundary | Dispatch and scope |
| --- | --- | --- |
| Algorithm / learner | x | y |
| Export path | x | y |

### 9.4 Next";
        let invented = "`robot_devtools::extension_points`

- Algorithm / learner
- Export path
- Vibe provider
";
        assert_eq!(
            compare(spec, invented),
            vec![Mismatch::UnknownInSpecification {
                name: "Vibe provider".to_owned()
            }]
        );

        let swapped = "`robot_devtools::extension_points`

- Export path
- Algorithm / learner
";
        assert_eq!(
            compare(spec, swapped),
            vec![
                Mismatch::OutOfOrder {
                    position: 0,
                    specification: "Algorithm / learner".to_owned(),
                    guide: "Export path".to_owned(),
                },
                Mismatch::OutOfOrder {
                    position: 1,
                    specification: "Export path".to_owned(),
                    guide: "Algorithm / learner".to_owned(),
                },
            ]
        );
    }

    #[test]
    fn a_renamed_section_or_a_missing_list_does_not_pass_as_agreement() {
        assert!(declared_in_specification("### 9.3 Something else\n\n| A | b | c |").is_empty());
        assert!(listed_in_guide("no mention of the module at all\n\n- A\n").is_empty());
        // One side empty and the other not is reported, never silently equal.
        let spec = "### 9.3 Algorithm interface

| Extension point | Contract boundary | Dispatch and scope |
| --- | --- | --- |
| Algorithm / learner | x | y |

### 9.4 Next";
        assert_eq!(
            compare(spec, "nothing here"),
            vec![Mismatch::MissingFromGuide {
                name: "Algorithm / learner".to_owned()
            }]
        );
    }
}
