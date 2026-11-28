//! The excluded-runtime and tooling-isolation gate of SPECS.md Section 2.1
//! item 4 and Section 6 (row A-25), as pure text checks.
//!
//! SPECS.md Section 2.1 item 4: "The default build MUST fail if an excluded
//! runtime appears in its dependency closure, and CI MUST enforce it."
//! Section 2.2 item 6 forbids branching or parsing in the devenv scripts,
//! so the logic lives here, in Rust, and `devenv.nix` only invokes the
//! `exclusion-gate` binary of this crate. Three checks are made:
//!
//! 1. [`excluded_names_in_lock`]: no package in `Cargo.lock`, under any
//!    feature, is one of the excluded runtimes of Section 2 and Section 1.1
//!    (Python bindings, PyTorch, JAX, MuJoCo, CycloneDDS). A feature-gated
//!    exception such as `cubecl` (ADR 0012) is allowed to appear in the
//!    lockfile; an excluded runtime is not, because Section 2 admits no
//!    exception for them at all.
//! 2. [`foreign_packages_in_tree`]: the default (feature-off, normal
//!    dependency) closure printed by `cargo tree` contains only workspace
//!    path packages, which is ADR 0003's standing claim.
//! 3. [`devtools_dependents`]: no crate reaches `robot-devtools` through a
//!    normal or build dependency, which is the row A-25 assertion that the
//!    development-time automation of Section 2.3.1 ships in nothing.
//!
//! Every function here takes text and returns the violations it found; the
//! binary gathers the text and exits non-zero on any violation.

use std::fmt;
use std::path::Path;

/// Exact package names that are excluded runtimes or their bindings.
pub const EXCLUDED_NAMES: &[&str] = &[
    "pyo3",
    "cpython",
    "rust-cpython",
    "python3-sys",
    "inline-python",
    "numpy",
    "tch",
    "torch-sys",
    "mujoco",
    "mujoco-rs",
    "mujoco-rust",
    "mujoco-sys",
    "cyclonedds",
    "cyclonedds-rs",
    "cyclonedds-sys",
    "jax",
];

/// Name prefixes that denote a crate family of an excluded runtime.
pub const EXCLUDED_PREFIXES: &[&str] = &["pyo3-", "mujoco-", "cyclonedds-", "torch-", "tch-"];

/// One reason the gate fails.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Violation {
    /// An excluded runtime is in the lockfile.
    ExcludedRuntime {
        /// The lockfile package name.
        package: String,
    },
    /// A package in the default closure is not a workspace path package.
    ForeignPackage {
        /// The `cargo tree` line, trimmed.
        entry: String,
    },
    /// A crate other than `robot-devtools` depends on it outside
    /// `[dev-dependencies]`.
    DevtoolsDependent {
        /// The depending crate.
        krate: String,
        /// The manifest section the dependency appears in.
        section: String,
    },
    /// A deadline-critical control-path crate depends on an offline or
    /// training crate outside `[dev-dependencies]`.
    OfflineInControlPath {
        /// The control-path crate.
        krate: String,
        /// The offline crate it reaches.
        offline: String,
        /// The manifest section the dependency appears in.
        section: String,
    },
}

impl fmt::Display for Violation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ExcludedRuntime { package } => write!(
                f,
                "excluded runtime `{package}` is in Cargo.lock (SPECS.md Section 2.1 item 4)"
            ),
            Self::ForeignPackage { entry } => write!(
                f,
                "default closure contains a non-workspace package: {entry} (ADR 0003)"
            ),
            Self::OfflineInControlPath {
                krate,
                offline,
                section,
            } => write!(
                f,
                "control-path crate `{krate}` depends on offline crate `{offline}` in [{section}]: \
                 SPECS.md Section 7.6 item 6 (training interfaces \"MUST NOT be reachable from the \
                 deadline-critical control path\") and Section 10.6 (R0 corpus retrieval runs \
                 offline and is never present in a deployed bundle)"
            ),
            Self::DevtoolsDependent { krate, section } => write!(
                f,
                "`{krate}` depends on robot-devtools in `{section}` (SPECS.md Section 6, row A-25)"
            ),
        }
    }
}

/// Whether a lockfile package name is an excluded runtime.
#[must_use]
pub fn is_excluded_name(name: &str) -> bool {
    EXCLUDED_NAMES.contains(&name) || EXCLUDED_PREFIXES.iter().any(|p| name.starts_with(p))
}

/// Every `name = "..."` entry of a `Cargo.lock` text that names an excluded
/// runtime, in file order, without duplicates.
#[must_use]
pub fn excluded_names_in_lock(lock: &str) -> Vec<Violation> {
    let mut found: Vec<Violation> = Vec::new();
    for line in lock.lines() {
        let Some(rest) = line.trim().strip_prefix("name = ") else {
            continue;
        };
        let name = rest.trim().trim_matches('"');
        if is_excluded_name(name) {
            let violation = Violation::ExcludedRuntime {
                package: name.to_owned(),
            };
            if !found.contains(&violation) {
                found.push(violation);
            }
        }
    }
    found
}

/// Every line of a `cargo tree --prefix none` listing that does not name a
/// package whose manifest directory lies under `workspace_root`.
///
/// `cargo tree` prints a path package as `name vX.Y.Z (/abs/path)` and a
/// registry package without a path. A `(*)` de-duplication marker and a
/// `(proc-macro)` marker are ignored.
#[must_use]
pub fn foreign_packages_in_tree(tree: &str, workspace_root: &Path) -> Vec<Violation> {
    let mut found: Vec<Violation> = Vec::new();
    for raw in tree.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let in_workspace = parenthesised(line)
            .filter(|inner| inner.starts_with('/'))
            .any(|inner| Path::new(inner).starts_with(workspace_root));
        if !in_workspace {
            let violation = Violation::ForeignPackage {
                entry: line.to_owned(),
            };
            if !found.contains(&violation) {
                found.push(violation);
            }
        }
    }
    found
}

/// Every crate whose manifest declares `robot-devtools` under a normal,
/// build or target-specific (non-dev) dependency table.
///
/// `manifests` pairs a crate name with its `Cargo.toml` text. The crate
/// named `robot-devtools` itself is skipped.
#[must_use]
pub fn devtools_dependents(manifests: &[(String, String)]) -> Vec<Violation> {
    let mut found = Vec::new();
    for (krate, text) in manifests {
        if krate == "robot-devtools" {
            continue;
        }
        let mut section = String::new();
        for raw in text.lines() {
            let line = raw.trim();
            if line.starts_with('[') {
                section = line.trim_matches(|c| c == '[' || c == ']').to_owned();
                continue;
            }
            if !names_devtools(line) {
                continue;
            }
            if is_shipping_dependency_table(&section) {
                found.push(Violation::DevtoolsDependent {
                    krate: krate.clone(),
                    section: section.clone(),
                });
            }
        }
    }
    found
}

/// The crates on the deadline-critical control path of SPECS.md Section 5.
///
/// A dependency added here is a claim that the crate runs inside the control
/// process under a deadline, which is what makes reaching an offline
/// interface from it a defect rather than a layering preference.
pub const CONTROL_PATH_CRATES: &[&str] = &["robot-control", "robot-supervisor", "robot-hardware"];

/// The offline and training crates that must stay out of that closure.
///
/// `robot-learn` owns the experience stores, the samplers and the R0 corpus
/// track of Section 9.7; `robot-eval` is the offline evaluation harness;
/// the `motion-*` crates process captures on a developer host. None of them
/// may be reachable from a crate that runs under a control deadline, and
/// none may be carried into a deployed bundle through one.
pub const OFFLINE_CRATES: &[&str] = &[
    "robot-learn",
    "robot-eval",
    "robot-adapt",
    "motion-io",
    "motion-process",
    "motion-retarget",
    "motion-validate",
];

/// Section 7.6 item 6 and Section 10.6, as a check rather than a
/// convention: no control-path crate may reach an offline or training crate
/// outside `[dev-dependencies]`.
///
/// Section 10.6's R0 row requires corpus retrieval to run "offline, on a
/// developer or CI host" and to be "never present in a deployed bundle".
/// R0 itself does not exist yet, so the half of that clause about its own
/// behaviour is vacuous; what *can* be enforced today is the containment
/// that keeps it vacuous — the crate that will own R0 (`robot-learn`,
/// which already owns the stores and samplers it would draw on) must not
/// be reachable from the control path, so no future corpus retrieval can
/// arrive there by inheriting a dependency.
///
/// `[dev-dependencies]` are exempt deliberately: a control-path crate's
/// own tests may build a rollout buffer or an evaluation fixture, and that
/// is not a shipping dependency. The same exemption `devtools_dependents`
/// already relies on.
#[must_use]
pub fn offline_in_control_path(manifests: &[(String, String)]) -> Vec<Violation> {
    let mut found = Vec::new();
    for (krate, text) in manifests {
        if !CONTROL_PATH_CRATES.contains(&krate.as_str()) {
            continue;
        }
        let mut section = String::new();
        for raw in text.lines() {
            let line = raw.trim();
            if line.starts_with('[') {
                section = line.trim_matches(|c| c == '[' || c == ']').to_owned();
                // `[dependencies.robot-learn]` names the crate in the
                // header itself, with no `key = value` line to match.
                if is_shipping_dependency_table(&section) {
                    let named = section.rsplit('.').next().unwrap_or("");
                    if OFFLINE_CRATES.contains(&named) {
                        found.push(Violation::OfflineInControlPath {
                            krate: krate.clone(),
                            offline: named.to_owned(),
                            section: section.clone(),
                        });
                    }
                }
                continue;
            }
            if !is_shipping_dependency_table(&section) {
                continue;
            }
            for offline in OFFLINE_CRATES {
                if names_crate(line, offline) {
                    found.push(Violation::OfflineInControlPath {
                        krate: krate.clone(),
                        offline: (*offline).to_owned(),
                        section: section.clone(),
                    });
                }
            }
        }
    }
    found
}

/// Whether `line` declares a dependency on `name`.
///
/// The same shape as [`names_devtools`]: a key, then a delimiter, so
/// `robot-learn-extras = ...` is not mistaken for `robot-learn`. A section
/// header such as `[dependencies.robot-learn]` is handled by the caller,
/// which tracks the section and asks about its last segment.
fn names_crate(line: &str, name: &str) -> bool {
    let Some(rest) = line.strip_prefix(name) else {
        return false;
    };
    rest.trim_start().starts_with(['=', '.', ']']) || rest.is_empty()
}

fn names_devtools(line: &str) -> bool {
    let Some(rest) = line.strip_prefix("robot-devtools") else {
        return false;
    };
    rest.trim_start().starts_with('=') || rest.trim_start().starts_with('.')
}

fn is_shipping_dependency_table(section: &str) -> bool {
    let last = section.rsplit('.').next().unwrap_or(section);
    matches!(last, "dependencies" | "build-dependencies")
        || section.starts_with("dependencies.")
        || section.starts_with("build-dependencies.")
}

fn parenthesised(line: &str) -> impl Iterator<Item = &str> {
    line.match_indices('(').filter_map(move |(start, _)| {
        let rest = &line[start + 1..];
        rest.find(')').map(|end| &rest[..end])
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest(krate: &str, body: &str) -> Vec<(String, String)> {
        vec![(krate.to_owned(), body.to_owned())]
    }

    #[test]
    fn a_control_path_crate_reaching_an_offline_crate_is_reported() {
        // The check exists so that R0 corpus retrieval cannot arrive on the
        // control path by inheriting a dependency, which is why a gate that
        // only ever passes would be worthless: this is the failing case.
        let found = offline_in_control_path(&manifest(
            "robot-control",
            "[dependencies]\nrobot-types = { path = \"../robot-types\" }\n\
             robot-learn = { path = \"../robot-learn\" }\n",
        ));
        assert_eq!(
            found,
            vec![Violation::OfflineInControlPath {
                krate: "robot-control".to_owned(),
                offline: "robot-learn".to_owned(),
                section: "dependencies".to_owned(),
            }]
        );
        // The message names the clause, not just the crates.
        let text = found[0].to_string();
        assert!(text.contains("Section 7.6 item 6"), "{text}");
        assert!(text.contains("R0 corpus retrieval"), "{text}");
    }

    #[test]
    fn the_dependency_table_header_form_is_caught_too() {
        // `[dependencies.robot-eval]` names the crate in the header, with no
        // `key = value` line to match.
        let found = offline_in_control_path(&manifest(
            "robot-supervisor",
            "[dependencies.robot-eval]\npath = \"../robot-eval\"\n",
        ));
        assert_eq!(
            found,
            vec![Violation::OfflineInControlPath {
                krate: "robot-supervisor".to_owned(),
                offline: "robot-eval".to_owned(),
                section: "dependencies.robot-eval".to_owned(),
            }]
        );
    }

    #[test]
    fn a_dev_dependency_on_an_offline_crate_is_allowed() {
        // A control-path crate's own tests may build a rollout buffer or an
        // evaluation fixture; that is not a shipping dependency. The same
        // exemption `devtools_dependents` relies on.
        assert!(offline_in_control_path(&manifest(
            "robot-control",
            "[dev-dependencies]\nrobot-learn = { path = \"../robot-learn\" }\n\
             motion-io = { path = \"../motion-io\" }\n",
        ))
        .is_empty());
        assert!(offline_in_control_path(&manifest(
            "robot-hardware",
            "[dev-dependencies.motion-validate]\npath = \"../motion-validate\"\n",
        ))
        .is_empty());
    }

    #[test]
    fn a_non_control_path_crate_may_depend_on_offline_crates() {
        // `robot-cli` and `robot-tasks` are not on the deadline path and are
        // expected to reach the training stack.
        assert!(offline_in_control_path(&manifest(
            "robot-cli",
            "[dependencies]\nrobot-learn = { path = \"../robot-learn\" }\n",
        ))
        .is_empty());
    }

    #[test]
    fn a_crate_whose_name_merely_starts_with_an_offline_name_is_not_a_match() {
        // `robot-learner` is not `robot-learn`. The key must be followed by a
        // delimiter, the same rule `names_devtools` applies.
        assert!(offline_in_control_path(&manifest(
            "robot-control",
            "[dependencies]\nrobot-learner = { path = \"../robot-learner\" }\n",
        ))
        .is_empty());
        assert!(offline_in_control_path(&manifest(
            "robot-control",
            "[dependencies.motion-io-extras]\npath = \"../x\"\n",
        ))
        .is_empty());
    }

    #[test]
    fn the_committed_control_path_manifests_are_clean() {
        // The property the gate asserts about this repository, read from the
        // real manifests rather than a fixture.
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut manifests = Vec::new();
        for krate in CONTROL_PATH_CRATES {
            let path = root.join("crates").join(krate).join("Cargo.toml");
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("{} is readable: {e}", path.display()));
            manifests.push(((*krate).to_owned(), text));
        }
        assert_eq!(offline_in_control_path(&manifests), Vec::new());
        // And the lists themselves are disjoint, or the check would be
        // self-contradictory.
        for krate in CONTROL_PATH_CRATES {
            assert!(
                !OFFLINE_CRATES.contains(krate),
                "{krate} is listed as both control-path and offline"
            );
        }
    }

    #[test]
    fn an_excluded_runtime_in_the_lockfile_is_reported_once() {
        let lock = "[[package]]\nname = \"serde\"\nversion = \"1.0.0\"\n\n[[package]]\nname = \"pyo3\"\nversion = \"0.21.0\"\n\n[[package]]\nname = \"pyo3\"\nversion = \"0.22.0\"\n\n[[package]]\nname = \"mujoco-sys\"\nversion = \"0.1.0\"\n";
        let found = excluded_names_in_lock(lock);
        assert_eq!(
            found,
            vec![
                Violation::ExcludedRuntime {
                    package: "pyo3".to_owned()
                },
                Violation::ExcludedRuntime {
                    package: "mujoco-sys".to_owned()
                },
            ]
        );
    }

    #[test]
    fn allowed_names_that_share_letters_with_excluded_ones_pass() {
        for name in [
            "cubecl",
            "wgpu",
            "tchannel",
            "jaxb",
            "python-like",
            "numpy-ish",
        ] {
            assert!(!is_excluded_name(name), "{name}");
        }
        for name in ["pyo3-ffi", "tch", "torch-sys", "cyclonedds-rs", "jax"] {
            assert!(is_excluded_name(name), "{name}");
        }
    }

    #[test]
    fn only_workspace_path_packages_pass_the_tree_check() {
        let root = Path::new("/work/robot-control");
        let tree = "\
robot-cli v0.1.0 (/work/robot-control/crates/robot-cli)
robot-types v0.1.0 (/work/robot-control/crates/robot-types) (*)

robot-macros v0.1.0 (/work/robot-control/crates/robot-macros) (proc-macro)
";
        assert!(foreign_packages_in_tree(tree, root).is_empty());

        let bad = "robot-cli v0.1.0 (/work/robot-control/crates/robot-cli)\nserde v1.0.0\nlocal v0.1.0 (/elsewhere/local)\n";
        let found = foreign_packages_in_tree(bad, root);
        assert_eq!(found.len(), 2);
        assert!(
            matches!(&found[0], Violation::ForeignPackage { entry } if entry == "serde v1.0.0")
        );
        assert!(
            matches!(&found[1], Violation::ForeignPackage { entry } if entry == "local v0.1.0 (/elsewhere/local)")
        );
    }

    #[test]
    fn a_normal_or_build_dependency_on_devtools_fails_and_a_dev_dependency_passes() {
        let manifests = vec![
            (
                "robot-control".to_owned(),
                "[package]\nname = \"robot-control\"\n\n[dependencies]\nrobot-types = { path = \"../robot-types\" }\nrobot-devtools = { path = \"../robot-devtools\" }\n".to_owned(),
            ),
            (
                "robot-eval".to_owned(),
                "[dev-dependencies]\nrobot-devtools = { path = \"../robot-devtools\" }\n".to_owned(),
            ),
            (
                "robot-model".to_owned(),
                "[build-dependencies]\nrobot-devtools.path = \"../robot-devtools\"\n".to_owned(),
            ),
            (
                "robot-devtools".to_owned(),
                "[dependencies]\nrobot-devtools = { path = \".\" }\n".to_owned(),
            ),
        ];
        let found = devtools_dependents(&manifests);
        assert_eq!(
            found,
            vec![
                Violation::DevtoolsDependent {
                    krate: "robot-control".to_owned(),
                    section: "dependencies".to_owned()
                },
                Violation::DevtoolsDependent {
                    krate: "robot-model".to_owned(),
                    section: "build-dependencies".to_owned()
                },
            ]
        );
    }

    #[test]
    fn violations_name_the_governing_clause() {
        let text = Violation::ExcludedRuntime {
            package: "tch".to_owned(),
        }
        .to_string();
        assert!(text.contains("Section 2.1 item 4"), "{text}");
    }
}
