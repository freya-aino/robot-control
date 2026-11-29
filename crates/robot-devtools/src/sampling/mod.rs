//! Assisted sampling in policy design: the U2 producer and the record that
//! governs it, per SPECS.md Section 9.5 and Section 2.3.1.
//!
//! Section 9.5 item 1: assisted sampling "MAY propose candidate priors,
//! curricula, randomization ranges, scenario and opponent variations,
//! reward-term candidates and expressive style variations. It MUST NOT select
//! among them, score them, weight them or tune a threshold." Section 2.3.1's
//! U2 row says the same in the negative: U2 may never "select, score or tune
//! anything itself" or "replace the measurement that decides whether a
//! proposal is kept".
//!
//! # Why it lives in this crate
//!
//! SPECS.md Section 6: "assisted sampling (U2) is an offline producer of
//! configurations consumed by `robot-learn`, `robot-tasks` and
//! `robot-persona`, with no reverse dependency; … A dependency edge from
//! `robot-control`, `robot-hardware`, `robot-skills` or any bundle-producing
//! crate to any of the three is a policy violation, detectable by the
//! exclusion gate of Section 2.1 and asserted by row A-25."
//!
//! `robot-devtools` is the only crate in this workspace that **no** other
//! crate may depend on at all: [`crate::exclusion_gate::devtools_dependents`]
//! fails the build when any crate lists it under `[dependencies]` or
//! `[build-dependencies]`, and the `exclusion-gate` binary runs on every
//! commit. So the containment Section 9.5 item 5 asks for ("Nothing in the
//! deployed bundle of Section 7.4 may call it") is structural here and
//! checked crate by crate, not promised in prose.
//!
//! A module inside a crate the control path depends on would **not** be
//! containment. `robot_model::discovery` was exactly that mistake — three
//! control-path crates depend on `robot-model`, and the exclusion gate
//! compares crate edges, not modules, so it could not see it. The module
//! moved here on 2026-11-29 for that reason, and this one starts here.
//!
//! U1, U2 and U3 share this crate and must not share anything else: Section
//! 2.3.1 says the three "MUST NOT be conflated in a decision record, a
//! feature flag or a dependency line". This module therefore has its own
//! Cargo feature ([`ASSISTED_SAMPLING_FEATURE`], absent from `default`) and
//! its own origin and tool types rather than reusing
//! [`crate::discovery::report::ToolIdentity`] and `ModelIdentity`, which are
//! U1's record of a discovery run. [`admission::admit`] refuses a consuming
//! method whose own feature gate is this feature, which is the conflation
//! made checkable.
//!
//! # What makes a score unexpressible
//!
//! Not a comment. Three structures:
//!
//! - [`proposal::Proposal`] has no numeric field at all. Its parameters are
//!   text pairs, so there is nothing a consumer could order a set by without
//!   first parsing a string the producer was never asked to write.
//! - Neither [`proposal::Proposal`] nor [`proposal::ProposalSet`] implements
//!   `PartialOrd`, `Ord` or any comparison, and
//!   `a_proposal_implements_no_ordering` asserts that with a compile-time
//!   probe rather than trusting the derive list.
//! - A parameter or subject whose name reads as a score, rank, weight,
//!   preference or selection is refused by name
//!   ([`proposal::ProposalError::ScoreLikeName`]), and the producer's
//!   insertion order is discarded: [`proposal::ProposalSet`] stores its
//!   members in a canonical order fixed by kind and subject, so "first in the
//!   file" carries no meaning either.
//!
//! # What this module does not do
//!
//! It calls no model, and nothing in this workspace does. A proposal arrives
//! from a file or a test fixture ([`fixture`]), and its origin record states
//! what produced it — including, in the honest case,
//! [`origin::ModelIdentity::NotAModel`] with the reason. Nothing here
//! measures a proposal, compares two, or claims that a model-generated
//! proposal has been evaluated: that measurement is Sections 9.2, 9.4, 10.5
//! and 14, and under `docs/multi-agent-integration.md` class C it is a
//! different unit with a different owner. [`admission::AblationPlan`]
//! declares the comparison that must be run; it carries no result and has no
//! field one could be written into.

pub mod admission;
pub mod fixture;
pub mod origin;
pub mod proposal;

pub use admission::{admit, AblationPlan, AdmissionRefusal, AdmittedProposal};
pub use fixture::{parse_proposal_set, read_proposal_set, FixtureError, ProposalFixture};
pub use origin::{
    ModelIdentity, OriginError, ProposalOrigin, RecordedDate, RequestParameters, Snapshot,
    ToolIdentity,
};
pub use proposal::{Proposal, ProposalError, ProposalKind, ProposalSet};

/// The Cargo feature of this crate that makes assisted sampling available.
///
/// SPECS.md Section 9.5 item 2 requires "a separate feature flag", Section 9.6
/// item 3 requires that "each optional algorithm or methodology MUST have its
/// own feature flag" with "the default feature set … the qualified baseline",
/// and Section 2.3 item 1 requires the feature to be "absent from `default`
/// features and from the default CI job". It is absent from `default`, which
/// `the_assisted_sampling_feature_is_not_in_the_default_feature_set` reads out
/// of this crate's own `Cargo.toml`.
pub const ASSISTED_SAMPLING_FEATURE: &str = "assisted-sampling";

/// Whether this build carries assisted sampling at all.
///
/// Same two-gate shape as [`crate::discovery::capability`]: the code behind
/// the feature is always compiled, so the workspace clippy and test gates
/// check it, and the feature decides whether the capability is *available*.
/// [`admission::admit`] is the only entry point and it asks this first, so a
/// default build admits nothing — the ablation of Section 9.5 item 2 is the
/// default build, not an extra configuration.
#[must_use]
pub fn compiled_in() -> bool {
    cfg!(feature = "assisted-sampling")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `[features]` table of this crate's own `Cargo.toml`, read at
    /// compile time, as `robot_learn::capability`'s test does it. No crate
    /// here can read another's manifest and this one does not shell out for
    /// its own.
    fn cargo_feature_lines() -> Vec<(String, String)> {
        let manifest = include_str!("../../Cargo.toml");
        let mut features = Vec::new();
        let mut inside = false;
        for line in manifest.lines() {
            let line = line.trim();
            if line.starts_with('[') {
                inside = line == "[features]";
                continue;
            }
            if !inside || line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some((key, value)) = line.split_once('=') {
                features.push((
                    key.trim().trim_matches('"').to_owned(),
                    value.trim().to_owned(),
                ));
            }
        }
        features
    }

    #[test]
    fn the_assisted_sampling_feature_is_declared_by_this_crate() {
        let declared = cargo_feature_lines();
        assert!(
            declared
                .iter()
                .any(|(key, _)| key == ASSISTED_SAMPLING_FEATURE),
            "this crate declares no {ASSISTED_SAMPLING_FEATURE:?} feature; declared: {declared:?}"
        );
    }

    #[test]
    fn the_assisted_sampling_feature_is_not_in_the_default_feature_set() {
        let declared = cargo_feature_lines();
        let (_, default) = declared
            .iter()
            .find(|(key, _)| key == "default")
            .expect("this crate declares a default feature set");
        assert!(
            !default.contains(ASSISTED_SAMPLING_FEATURE),
            "SPECS.md Section 2.3 item 1 keeps this feature out of `default`; found {default:?}"
        );
    }

    #[test]
    fn no_other_feature_of_this_crate_enables_assisted_sampling() {
        for (key, value) in cargo_feature_lines() {
            if key == ASSISTED_SAMPLING_FEATURE {
                continue;
            }
            assert!(
                !value.contains(ASSISTED_SAMPLING_FEATURE),
                "feature {key:?} enables {ASSISTED_SAMPLING_FEATURE:?}; SPECS.md Section 2.3.1 \
                 item 3 decides each use separately, so no other gate may turn U2 on"
            );
        }
    }

    #[test]
    fn no_consumer_of_a_proposal_has_a_dependency_edge_back_to_this_crate() {
        // SPECS.md Section 9.5 item 2's ablation and Section 9.6 item 3's
        // "disabling an extension MUST leave the baseline buildable", checked
        // rather than asserted: the baseline is every build that does not
        // enable this feature, and the proposal path is removable because the
        // crate holding it is one no other crate may depend on.
        let crates_dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/.."));
        let mut manifests = Vec::new();
        for entry in std::fs::read_dir(crates_dir).expect("the crates directory is readable") {
            let path = entry.expect("a readable directory entry").path();
            let manifest = path.join("Cargo.toml");
            if !manifest.is_file() {
                continue;
            }
            let name = path
                .file_name()
                .expect("a crate directory has a name")
                .to_string_lossy()
                .into_owned();
            manifests.push((
                name,
                std::fs::read_to_string(&manifest).expect("a readable manifest"),
            ));
        }
        assert!(manifests.len() > 20, "found {} manifests", manifests.len());
        assert_eq!(
            crate::exclusion_gate::devtools_dependents(&manifests),
            Vec::new(),
            "a shipping crate now depends on robot-devtools, so the U2 producer of \
             SPECS.md Section 9.5 is reachable from it"
        );
        // Section 6 names U2's three consumers and says the edge runs one way
        // only: "an offline producer of configurations consumed by
        // `robot-learn`, `robot-tasks` and `robot-persona`, with no reverse
        // dependency". `devtools_dependents` exempts `[dev-dependencies]`,
        // which U1 permits; U2's clause does not, so the three are checked for
        // any mention at all.
        for consumer in ["robot-learn", "robot-tasks", "robot-persona"] {
            let (_, text) = manifests
                .iter()
                .find(|(name, _)| name == consumer)
                .unwrap_or_else(|| panic!("{consumer} has a manifest"));
            assert!(
                !text.contains("robot-devtools"),
                "{consumer} names robot-devtools; SPECS.md Section 6 gives U2 no reverse \
                 dependency, in any dependency table"
            );
        }
    }

    #[cfg(not(feature = "assisted-sampling"))]
    #[test]
    fn the_default_build_carries_no_assisted_sampling() {
        assert!(
            !compiled_in(),
            "the default build reports assisted sampling as available"
        );
    }

    #[cfg(feature = "assisted-sampling")]
    #[test]
    fn a_build_with_the_feature_carries_assisted_sampling() {
        assert!(compiled_in());
    }
}
