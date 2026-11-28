//! Fault records, per SPECS.md Section 13 item 17 and acceptance row A-27.
//!
//! "Fault records link symptom, measurement, resolution, dependency version
//! and episode records", and A-27 requires that "closed hardware faults have
//! fault records linked to their episode records".
//!
//! Before this module no fault-record type existed. `robot-supervisor`
//! records what it *detected* on a tick ([`robot_supervisor::fault::Fault`]
//! carries the measurement and the limit), and an episode record carries a
//! fault identifier string, but nothing joined the two across time: there
//! was no artifact saying what the symptom was, what was measured, what
//! resolved it, against which dependency version, and in which episodes it
//! appeared. A fault that cannot be joined to its episodes cannot be shown
//! to have been fixed, only asserted to have been.
//!
//! Two rules are typed rather than left to review, in the style of this
//! crate's [`crate::knowledge_base`]:
//!
//! 1. [`FaultRecord::close`] refuses a closure that has no measurement, no
//!    resolution text, or no episode reference. A closed fault with no
//!    episode behind it is unfalsifiable.
//! 2. [`FaultRecord::update_dependency_version`] reopens a closed record.
//!    The closure was evidence about one version; a version change does not
//!    carry it forward, exactly as a knowledge-base entry is marked stale
//!    by a version change rather than silently kept.
//!
//! This crate is developer and CI tooling (SPECS.md Section 2.3.1 uses U1
//! and U3); no shipping crate depends on it, and nothing here is reachable
//! from the control path.

use crate::knowledge_base::Citation;
use core::fmt;

/// The dependency, firmware or hardware revision a fault was observed
/// against.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DependencyVersion {
    /// What it is: a crate, a firmware image, a robot revision.
    pub name: String,
    /// The version observed at the time.
    pub version: String,
}

/// Where a fault stands.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Resolution {
    /// Seen, not yet resolved.
    Open,
    /// Resolved, with what resolved it.
    Closed {
        /// What was changed, replaced or reconfigured.
        resolution: String,
        /// The date of the closure.
        date: String,
    },
    /// Was closed, and the closure no longer applies because the
    /// dependency version it was evidence about changed.
    Reopened {
        /// The resolution that no longer applies.
        previous_resolution: String,
        /// The version it was evidence about.
        previous_version: String,
    },
}

impl Resolution {
    /// The canonical identifier used in records.
    #[must_use]
    pub const fn id(&self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::Closed { .. } => "closed",
            Self::Reopened { .. } => "reopened",
        }
    }
}

/// Why a closure was refused.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NotCloseable {
    /// The record has no measurement, so there is nothing to show the
    /// fault was real or that it stopped.
    NoMeasurement,
    /// The closure named no resolution.
    NoResolution,
    /// The record links no episode record. A-27 requires a closed fault to
    /// be linked to the episodes it was seen in.
    NoEpisode,
}

impl fmt::Display for NotCloseable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoMeasurement => f.write_str(
                "a fault record cannot be closed without a measurement (SPECS.md \u{a7}13 item 17)",
            ),
            Self::NoResolution => f.write_str("a closure must name what resolved the fault"),
            Self::NoEpisode => f.write_str(
                "a closed fault must link at least one episode record (acceptance row A-27)",
            ),
        }
    }
}

impl core::error::Error for NotCloseable {}

/// One fault record.
#[derive(Clone, Debug)]
pub struct FaultRecord {
    /// The identifier an episode record carries for this fault, so the two
    /// can be joined. The same string an episode's completion reason holds.
    pub id: String,
    /// What was observed, in plain words.
    pub symptom: String,
    /// What was measured: the quantity, its value and its units, or the
    /// name of the artifact holding them. Empty until something was
    /// measured, which is what blocks closure.
    pub measurement: String,
    /// Where the fault stands.
    pub resolution: Resolution,
    /// The version it was observed against.
    pub dependency: DependencyVersion,
    /// Episode records in which it appeared, by identifier.
    pub episodes: Vec<String>,
    /// Who recorded it, and from where.
    pub citation: Citation,
}

impl FaultRecord {
    /// Opens a record for a newly seen fault.
    pub fn open(
        id: impl Into<String>,
        symptom: impl Into<String>,
        dependency: DependencyVersion,
        citation: Citation,
    ) -> Self {
        Self {
            id: id.into(),
            symptom: symptom.into(),
            measurement: String::new(),
            resolution: Resolution::Open,
            dependency,
            episodes: Vec::new(),
            citation,
        }
    }

    /// Links an episode record this fault appeared in. Linking the same
    /// episode twice is not an error and does not duplicate it.
    pub fn link_episode(&mut self, episode: impl Into<String>) {
        let episode = episode.into();
        if !self.episodes.contains(&episode) {
            self.episodes.push(episode);
        }
    }

    /// Whether this record is joined to `episode`.
    #[must_use]
    pub fn links_episode(&self, episode: &str) -> bool {
        self.episodes.iter().any(|e| e == episode)
    }

    /// Records what was measured.
    pub fn measured(&mut self, measurement: impl Into<String>) {
        self.measurement = measurement.into();
    }

    /// Closes the record, refusing a closure that cannot be checked.
    pub fn close(
        &mut self,
        resolution: impl Into<String>,
        date: impl Into<String>,
    ) -> Result<&Resolution, NotCloseable> {
        let resolution = resolution.into();
        if self.measurement.trim().is_empty() {
            return Err(NotCloseable::NoMeasurement);
        }
        if resolution.trim().is_empty() {
            return Err(NotCloseable::NoResolution);
        }
        if self.episodes.is_empty() {
            return Err(NotCloseable::NoEpisode);
        }
        self.resolution = Resolution::Closed {
            resolution,
            date: date.into(),
        };
        Ok(&self.resolution)
    }

    /// Records a new dependency version, reopening a closed record.
    ///
    /// The only way the version changes. A closure is evidence about the
    /// version it was made against and does not transfer to another, the
    /// same rule SPECS.md Section 3 applies to every other claim.
    pub fn update_dependency_version(&mut self, version: impl Into<String>) {
        let version = version.into();
        if version == self.dependency.version {
            return;
        }
        if let Resolution::Closed { resolution, .. } = &self.resolution {
            self.resolution = Resolution::Reopened {
                previous_resolution: resolution.clone(),
                previous_version: self.dependency.version.clone(),
            };
        }
        self.dependency.version = version;
    }

    /// Whether this record is closed, as A-27 means it.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        matches!(self.resolution, Resolution::Closed { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn citation() -> Citation {
        Citation {
            source: "bench log 2026-11-28".to_owned(),
            source_version: "1".to_owned(),
            date: "2026-11-28".to_owned(),
            added_by: "role:integration-engineer".to_owned(),
        }
    }

    fn dependency() -> DependencyVersion {
        DependencyVersion {
            name: "unitree-g1-firmware".to_owned(),
            version: "1.0.3".to_owned(),
        }
    }

    fn record() -> FaultRecord {
        FaultRecord::open(
            "left-knee-thermal-trip",
            "the left knee actuator stopped responding after about 40 s of stance",
            dependency(),
            citation(),
        )
    }

    #[test]
    fn a_new_record_is_open_with_no_measurement_and_no_episode() {
        let r = record();
        assert_eq!(r.resolution, Resolution::Open);
        assert!(r.measurement.is_empty());
        assert!(r.episodes.is_empty());
        assert!(!r.is_closed());
    }

    #[test]
    fn a_closure_without_a_measurement_an_episode_or_a_resolution_is_refused() {
        let mut r = record();
        assert_eq!(
            r.close("replaced the actuator", "2026-11-28"),
            Err(NotCloseable::NoMeasurement)
        );

        r.measured("winding temperature reached 94 C against an 85 C limit");
        assert_eq!(r.close("  ", "2026-11-28"), Err(NotCloseable::NoResolution));
        assert_eq!(
            r.close("replaced the actuator", "2026-11-28"),
            Err(NotCloseable::NoEpisode)
        );

        r.link_episode("episode-2026-11-20-014");
        assert!(r.close("replaced the actuator", "2026-11-28").is_ok());
        assert!(r.is_closed());
    }

    #[test]
    fn episodes_are_linked_once_and_are_queryable() {
        let mut r = record();
        r.link_episode("episode-a");
        r.link_episode("episode-a");
        r.link_episode("episode-b");
        assert_eq!(r.episodes, ["episode-a", "episode-b"]);
        assert!(r.links_episode("episode-b"));
        assert!(!r.links_episode("episode-c"));
    }

    #[test]
    fn a_dependency_version_change_reopens_a_closed_record() {
        let mut r = record();
        r.measured("winding temperature reached 94 C against an 85 C limit");
        r.link_episode("episode-2026-11-20-014");
        r.close("replaced the actuator", "2026-11-28").unwrap();

        r.update_dependency_version("1.0.4");
        assert_eq!(
            r.resolution,
            Resolution::Reopened {
                previous_resolution: "replaced the actuator".to_owned(),
                previous_version: "1.0.3".to_owned(),
            }
        );
        assert_eq!(r.dependency.version, "1.0.4");
        assert!(
            !r.is_closed(),
            "a closure is evidence about one version only"
        );
    }

    #[test]
    fn re_recording_the_same_version_changes_nothing() {
        let mut r = record();
        r.measured("m");
        r.link_episode("e");
        r.close("fixed", "2026-11-28").unwrap();
        r.update_dependency_version("1.0.3");
        assert!(r.is_closed());
    }
}
