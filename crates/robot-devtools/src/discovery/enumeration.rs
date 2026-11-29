//! Test enumeration, SPECS.md Section 7.7 item 5.
//!
//! "The method MUST enumerate the tests that apply to the robot, from the
//! acceptance rows of Section 14 and the fidelity checks of Section 9.1. Each
//! test is classified as runnable in simulation, runnable on hardware under
//! item 3, or manual. [...] A test the method cannot run is listed as not run.
//! A test is reported as passed only when its run produced an artifact in the
//! evidence ledger."
//!
//! Item 10 adds that this "MUST work without a model", so enumeration here is
//! a parse of the specification text and nothing else: no profile, no network
//! and no model service. The classification is an authored table of sections
//! ([`SECTION_CLASSES`]), not a keyword search over the criterion prose — a
//! keyword search would silently reclassify a row when its wording changed,
//! and every entry reports which section decided it. A row citing a section
//! the table does not carry is reported as [`Finding::UnclassifiedSection`]
//! and enumerated as not classified, rather than defaulted into a class.

use std::fmt::Write as _;

/// How a test can be run (item 5's three classes).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TestClass {
    /// Runnable in simulation on a developer host.
    Simulation,
    /// Runnable only on hardware, under the commissioning probe of item 3.
    Hardware,
    /// Closed by a person: a review, an audit, a procedure.
    Manual,
}

impl TestClass {
    /// The name used in a report.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Simulation => "runnable-in-simulation",
            Self::Hardware => "runnable-on-hardware",
            Self::Manual => "manual",
        }
    }
}

impl core::fmt::Display for TestClass {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.name())
    }
}

/// Whether an enumerated test was run, and on what evidence.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum TestStatus {
    /// Not run, with the reason it was not.
    NotRun {
        /// Why: this method enumerates, it does not run; or the class cannot
        /// be run at all under the current gates.
        reason: String,
    },
    /// Run, and its run produced this evidence-ledger artifact. The only way
    /// item 5 permits "passed".
    Passed {
        /// The artifact the run produced, as the evidence ledger names it.
        artifact: String,
    },
}

/// One enumerated test.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct TestEntry {
    /// Row or check identity, e.g. `A-43` or `9.1/pendulum`.
    pub id: String,
    /// What the specification calls it.
    pub title: String,
    /// The sections it cites, in the order it cites them.
    pub cited_sections: Vec<String>,
    /// Its class, or `None` when no cited section is in the authored table.
    pub class: Option<TestClass>,
    /// The section that decided the class, so the classification is auditable.
    pub basis: String,
    /// Whether it was run.
    pub status: TestStatus,
}

impl TestEntry {
    /// Marks the entry passed on an evidence-ledger artifact.
    ///
    /// This is the only constructor of [`TestStatus::Passed`]: item 5 admits
    /// "passed" only for a run that produced an artifact, so there is no path
    /// that sets it from a bare boolean.
    #[must_use]
    pub fn passed(mut self, artifact: &str) -> Self {
        self.status = TestStatus::Passed {
            artifact: artifact.to_owned(),
        };
        self
    }
}

/// Something the enumeration could not do, reported rather than guessed.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Finding {
    /// A section was not found in the text handed to the parser.
    SectionMissing {
        /// The heading looked for.
        heading: &'static str,
    },
    /// An acceptance row cites a section the authored class table does not
    /// carry, so the row cannot be classified.
    UnclassifiedSection {
        /// The row.
        row: String,
        /// The token that is not in the table.
        section: String,
    },
}

impl core::fmt::Display for Finding {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::SectionMissing { heading } => write!(
                f,
                "the specification text has no {heading:?} section, so no test could be \
                 enumerated from it"
            ),
            Self::UnclassifiedSection { row, section } => write!(
                f,
                "acceptance row {row} cites section {section}, which \
                 robot_devtools::discovery::enumeration::SECTION_CLASSES does not classify"
            ),
        }
    }
}

impl core::error::Error for Finding {}

/// Which class a test inherits from a section it cites, and why.
///
/// Authored, reviewable and ordered longest-token-first for lookup. The rule
/// behind the three groups: a section is **hardware** when closing a row
/// under it requires the robot to move or to be powered; **manual** when it
/// is a process, review or licensing section a person closes; and
/// **simulation** when the row can be closed by code on a developer host.
pub const SECTION_CLASSES: &[(&str, TestClass, &str)] = &[
    // Hardware: the robot itself is the instrument.
    ("4", TestClass::Hardware, "operating modes on the robot"),
    (
        "10.3",
        TestClass::Hardware,
        "deadlines on designated hardware",
    ),
    ("11.3", TestClass::Hardware, "learning from real sessions"),
    ("12", TestClass::Hardware, "the safety case on the robot"),
    (
        "12.1",
        TestClass::Hardware,
        "supervisor isolation and e-stop",
    ),
    ("12.2", TestClass::Hardware, "hazard controls"),
    // Manual: a person closes it by review, audit or procedure.
    ("1", TestClass::Manual, "project scope and intent"),
    (
        "2",
        TestClass::Manual,
        "technology constraints and dependency policy",
    ),
    ("2.1", TestClass::Manual, "dependency exclusion review"),
    ("2.2", TestClass::Manual, "environment procedure"),
    ("2.3", TestClass::Manual, "model-service qualification"),
    ("2.3.1", TestClass::Manual, "agent-layer admissibility"),
    ("2.4", TestClass::Manual, "service registration review"),
    ("3", TestClass::Manual, "evidence promotion"),
    ("13.1", TestClass::Manual, "knowledge-base curation"),
    ("15", TestClass::Manual, "non-goals"),
    ("B", TestClass::Manual, "dependency qualification"),
    // Simulation: code on a developer host closes it.
    ("5", TestClass::Simulation, "control runtime"),
    ("6", TestClass::Simulation, "bridge and transport code"),
    ("7", TestClass::Simulation, "record and profile schemas"),
    (
        "8",
        TestClass::Simulation,
        "motion acquisition and retargeting",
    ),
    ("9", TestClass::Simulation, "simulation and learning"),
    ("10", TestClass::Simulation, "retrieval and tiers"),
    ("11.1", TestClass::Simulation, "promotion machinery"),
    ("11.2", TestClass::Simulation, "perception estimates"),
    ("12.5", TestClass::Simulation, "expressive variation code"),
    ("12.6", TestClass::Simulation, "offline degradation code"),
    ("13", TestClass::Simulation, "input validation code"),
    ("14", TestClass::Simulation, "the matrix itself"),
];

/// The class `section` carries, falling back to its parent section — `9.8.3`
/// to `9.8` to `9` — so the table stays small without guessing.
#[must_use]
pub fn class_of_section(section: &str) -> Option<(TestClass, &'static str)> {
    let mut token = section;
    loop {
        if let Some(&(_, class, why)) = SECTION_CLASSES.iter().find(|(t, _, _)| *t == token) {
            return Some((class, why));
        }
        token = &token[..token.rfind('.')?];
    }
}

/// The acceptance rows of SPECS.md Section 14, classified.
///
/// Reads the one table of that section: the first cell is the row ID, the
/// second its title, the third the sections it cites. The criterion text is
/// not interpreted.
#[must_use]
pub fn acceptance_rows(spec: &str) -> (Vec<TestEntry>, Vec<Finding>) {
    const HEADING: &str = "## 14. Acceptance and evaluation matrix";
    let Some(start) = spec.find(HEADING) else {
        return (
            Vec::new(),
            vec![Finding::SectionMissing { heading: HEADING }],
        );
    };
    let section = &spec[start..];
    let end = section[HEADING.len()..]
        .find("\n## ")
        .map_or(section.len(), |n| n + HEADING.len());
    let mut entries = Vec::new();
    let mut findings = Vec::new();
    for line in section[..end].lines() {
        if !line.starts_with("| A-") {
            continue;
        }
        let cells: Vec<&str> = line.split('|').map(str::trim).collect();
        // A split on '|' of "| a | b | c | d |" yields empty outer cells.
        let (Some(id), Some(title), Some(cited)) = (cells.get(1), cells.get(2), cells.get(3))
        else {
            continue;
        };
        let sections = section_tokens(cited);
        let mut class = None;
        let mut basis = String::from("no cited section is classified");
        for token in &sections {
            match class_of_section(token) {
                Some((candidate, why)) => {
                    // Hardware wins over simulation, which wins over manual:
                    // a row that needs the robot for any of its clauses
                    // cannot be closed without it.
                    let better = match (class, candidate) {
                        (None, _) => true,
                        (Some(TestClass::Hardware), _) => false,
                        (Some(_), TestClass::Hardware) => true,
                        (Some(TestClass::Manual), TestClass::Simulation) => true,
                        (Some(_), _) => false,
                    };
                    if better {
                        class = Some(candidate);
                        basis = format!("§{token} ({why})");
                    }
                }
                None => findings.push(Finding::UnclassifiedSection {
                    row: (*id).to_owned(),
                    section: token.clone(),
                }),
            }
        }
        entries.push(TestEntry {
            id: (*id).to_owned(),
            title: (*title).to_owned(),
            cited_sections: sections,
            class,
            basis,
            status: TestStatus::NotRun {
                reason: "enumerated by discovery; this method runs no test".to_owned(),
            },
        });
    }
    if entries.is_empty() {
        findings.push(Finding::SectionMissing { heading: HEADING });
    }
    (entries, findings)
}

/// The simulator qualification benchmarks of SPECS.md Section 9.1.
///
/// "Qualify the Rust backend on pendulum, actuator step response, static
/// standing, foot slip, push recovery and controlled impact benchmarks." The
/// list is read from that sentence rather than copied, so a benchmark added
/// to the specification appears here without an edit.
#[must_use]
pub fn fidelity_checks(spec: &str) -> (Vec<TestEntry>, Vec<Finding>) {
    const LEAD: &str = "Qualify the Rust backend on ";
    let Some(start) = spec.find(LEAD) else {
        return (
            Vec::new(),
            vec![Finding::SectionMissing {
                heading: "SPECS.md Section 9.1 simulator qualification benchmarks",
            }],
        );
    };
    let rest = &spec[start + LEAD.len()..];
    let Some(end) = rest.find(" benchmarks") else {
        return (
            Vec::new(),
            vec![Finding::SectionMissing {
                heading: "SPECS.md Section 9.1 simulator qualification benchmarks",
            }],
        );
    };
    let names = rest[..end]
        .split(", ")
        .flat_map(|part| part.split(" and "))
        .map(str::trim)
        .filter(|part| !part.is_empty());
    let entries = names
        .map(|name| TestEntry {
            id: format!("9.1/{}", name.replace(' ', "-")),
            title: format!("{name} benchmark"),
            cited_sections: vec!["9.1".to_owned()],
            class: Some(TestClass::Simulation),
            basis: "§9.1 (simulator qualification benchmark)".to_owned(),
            status: TestStatus::NotRun {
                reason: "enumerated by discovery; this method runs no test".to_owned(),
            },
        })
        .collect();
    (entries, Vec::new())
}

/// Both enumerations, acceptance rows first, with every finding.
#[must_use]
pub fn enumerate_tests(spec: &str) -> (Vec<TestEntry>, Vec<Finding>) {
    let (mut entries, mut findings) = acceptance_rows(spec);
    let (checks, check_findings) = fidelity_checks(spec);
    entries.extend(checks);
    findings.extend(check_findings);
    (entries, findings)
}

/// One line per test, for a report.
#[must_use]
pub fn render(entries: &[TestEntry]) -> String {
    let mut text = String::new();
    for entry in entries {
        let class = entry
            .class
            .map_or("not-classified", |class: TestClass| class.name());
        let status = match &entry.status {
            TestStatus::NotRun { reason } => format!("not run ({reason})"),
            TestStatus::Passed { artifact } => format!("passed, artifact {artifact}"),
        };
        let _ = writeln!(
            text,
            "test {} [{class}] {} — basis {} — {status}",
            entry.id, entry.title, entry.basis
        );
    }
    text
}

/// The `§x.y` and `B.x` tokens of a cited-sections cell, in order, without
/// duplicates.
///
/// Only a token introduced by `§` — or a `B.` appendix token, which the
/// matrix writes without one — counts. A bare number is not a section: the
/// cells say "§9.8.1 item 6" and "§9.8.5 items 3, 5 and 6", and reading the
/// item numbers as sections would classify a row against §6 and §3.
fn section_tokens(cell: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut push = |token: &str| {
        let token = token.trim_end_matches('.');
        if !token.is_empty() && !out.iter().any(|seen| seen == token) {
            out.push(token.to_owned());
        }
    };
    let mut rest = cell;
    while let Some(marker) = rest.find('§') {
        let after = &rest[marker + '§'.len_utf8()..];
        let end = after
            .find(|c: char| !c.is_ascii_digit() && c != '.')
            .unwrap_or(after.len());
        push(&after[..end]);
        rest = &after[end..];
    }
    for word in cell.split([' ', ',', '`']) {
        if word.starts_with("B.") {
            push(word);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> String {
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../SPECS.md"))
            .expect("the specification is in the repository")
    }

    #[test]
    fn every_acceptance_row_of_the_committed_specification_is_classified() {
        let (entries, findings) = acceptance_rows(&spec());
        assert!(
            entries.len() >= 58,
            "Section 14 had 58 rows at 0.8.9-draft; found {}",
            entries.len()
        );
        assert_eq!(findings, Vec::new(), "every cited section must classify");
        assert!(entries.iter().all(|e| e.class.is_some()));
        assert!(entries.iter().all(|e| !e.basis.is_empty()));
    }

    #[test]
    fn the_four_discovery_rows_are_enumerated_with_the_class_they_need() {
        let (entries, _) = acceptance_rows(&spec());
        let row = |id: &str| {
            entries
                .iter()
                .find(|e| e.id == id)
                .unwrap_or_else(|| panic!("row {id} is missing"))
                .clone()
        };
        assert_eq!(row("A-47").class, Some(TestClass::Simulation));
        assert_eq!(row("A-48").class, Some(TestClass::Simulation));
        assert_eq!(row("A-49").class, Some(TestClass::Simulation));
        // A-50 cites §7.7 item 8 and §2.3.1: the §7.7 half is closed by a
        // test, so the row is runnable in simulation rather than manual.
        assert_eq!(row("A-50").class, Some(TestClass::Simulation));
        assert_eq!(row("A-19").class, Some(TestClass::Hardware));
        assert_eq!(row("A-20").class, Some(TestClass::Hardware));
    }

    #[test]
    fn enumeration_needs_no_model_no_profile_and_no_network() {
        // The only input is text. A caller with a partial specification
        // excerpt still gets the rows that excerpt contains.
        let excerpt = "## 14. Acceptance and evaluation matrix\n\n\
             | Row | Area | Sections | Criterion |\n| --- | --- | --- | --- |\n\
             | A-01 | Something | §9.1 | runs |\n";
        let (entries, findings) = acceptance_rows(excerpt);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].class, Some(TestClass::Simulation));
        assert!(findings.is_empty());
    }

    #[test]
    fn the_fidelity_checks_come_from_the_section_9_1_sentence() {
        let (checks, findings) = fidelity_checks(&spec());
        assert!(findings.is_empty());
        let ids: Vec<&str> = checks.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(
            ids,
            vec![
                "9.1/pendulum",
                "9.1/actuator-step-response",
                "9.1/static-standing",
                "9.1/foot-slip",
                "9.1/push-recovery",
                "9.1/controlled-impact",
            ]
        );
        assert!(checks
            .iter()
            .all(|c| c.class == Some(TestClass::Simulation)));
    }

    #[test]
    fn a_missing_section_is_a_finding_rather_than_an_empty_pass() {
        let (entries, findings) = enumerate_tests("nothing here");
        assert!(entries.is_empty());
        assert_eq!(findings.len(), 2, "both halves report their absence");
        assert!(findings
            .iter()
            .all(|f| matches!(f, Finding::SectionMissing { .. })));
    }

    #[test]
    fn an_unknown_cited_section_is_reported_not_defaulted() {
        let excerpt = "## 14. Acceptance and evaluation matrix\n\n\
             | A-99 | Something | §99.4 | runs |\n";
        let (entries, findings) = acceptance_rows(excerpt);
        assert_eq!(entries[0].class, None);
        assert_eq!(
            findings,
            vec![Finding::UnclassifiedSection {
                row: "A-99".to_owned(),
                section: "99.4".to_owned(),
            }]
        );
        assert!(render(&entries).contains("not-classified"));
    }

    #[test]
    fn a_test_is_passed_only_with_an_evidence_ledger_artifact() {
        let (entries, _) = acceptance_rows(&spec());
        let entry = entries[0].clone();
        assert!(matches!(entry.status, TestStatus::NotRun { .. }));
        let passed = entry.passed("M-12");
        assert_eq!(
            passed.status,
            TestStatus::Passed {
                artifact: "M-12".to_owned()
            }
        );
        assert!(render(&[passed]).contains("passed, artifact M-12"));
    }

    #[test]
    fn a_subsection_falls_back_to_its_parent_section() {
        assert_eq!(
            class_of_section("9.8.3").map(|c| c.0),
            Some(TestClass::Simulation)
        );
        assert_eq!(
            class_of_section("12.2").map(|c| c.0),
            Some(TestClass::Hardware)
        );
        assert_eq!(
            class_of_section("B.2.12").map(|c| c.0),
            Some(TestClass::Manual)
        );
        assert_eq!(class_of_section("99"), None);
    }
}
