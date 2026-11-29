//! The per-capability feature gates of SPECS.md Section 7.7 item 12.
//!
//! "Each capability of the method, namely simulated sampling, hardware probe,
//! web research and model-assisted extraction, MUST be separately
//! feature-gated, disabled by default, and separately decided under Section
//! 2.3.1 item 3."
//!
//! Two gates, not one, because the two sentences ask for different things. The
//! cargo feature decides whether a capability is *available in this build* —
//! that is the compile-time half, and all four features are absent from
//! `default`. [`CapabilitySet`] decides whether an available capability was
//! *requested by this run* — that is the "disabled by default" half, since
//! [`CapabilitySet::offline`] requests nothing. Asking for a capability the
//! build does not carry is refused by name rather than silently downgraded,
//! because a run that believed it sampled and did not would report an empty
//! workspace as a measured one.

/// One capability of the discovery method, separately gated.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Capability {
    /// Workspace and posture sampling in simulation (item 2).
    SimulatedSampling,
    /// The commissioning probe (item 3), not admissible until C-29 is
    /// decided; no motion path exists behind this gate.
    HardwareProbe,
    /// Retrieval of manufacturer and third-party documents (item 6).
    WebResearch,
    /// Model-assisted extraction from those documents (item 6).
    ModelAssistedExtraction,
}

impl Capability {
    /// Every capability, in the order Section 7.7 item 12 names them.
    pub const ALL: [Self; 4] = [
        Self::SimulatedSampling,
        Self::HardwareProbe,
        Self::WebResearch,
        Self::ModelAssistedExtraction,
    ];

    /// The name used in a report.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::SimulatedSampling => "simulated-sampling",
            Self::HardwareProbe => "hardware-probe",
            Self::WebResearch => "web-research",
            Self::ModelAssistedExtraction => "model-assisted-extraction",
        }
    }

    /// The cargo feature that makes this capability available.
    #[must_use]
    pub const fn feature(self) -> &'static str {
        match self {
            Self::SimulatedSampling => "discovery-simulated-sampling",
            Self::HardwareProbe => "discovery-hardware-probe",
            Self::WebResearch => "discovery-web-research",
            Self::ModelAssistedExtraction => "discovery-model-extraction",
        }
    }

    /// Whether this build carries the capability at all.
    #[must_use]
    pub fn compiled_in(self) -> bool {
        match self {
            Self::SimulatedSampling => cfg!(feature = "discovery-simulated-sampling"),
            Self::HardwareProbe => cfg!(feature = "discovery-hardware-probe"),
            Self::WebResearch => cfg!(feature = "discovery-web-research"),
            Self::ModelAssistedExtraction => cfg!(feature = "discovery-model-extraction"),
        }
    }
}

impl core::fmt::Display for Capability {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.name())
    }
}

/// Why a capability could not be used.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CapabilityError {
    /// The build does not carry the capability: its feature is off.
    NotCompiledIn {
        /// The capability asked for.
        capability: Capability,
        /// The cargo feature that would carry it.
        feature: &'static str,
    },
    /// The build carries it, but this run did not request it.
    NotRequested {
        /// The capability asked for.
        capability: Capability,
    },
}

impl core::fmt::Display for CapabilityError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NotCompiledIn {
                capability,
                feature,
            } => write!(
                f,
                "the {capability} capability of SPECS.md Section 7.7 is not in this build; \
                 it needs the {feature:?} feature, which is off by default under item 12"
            ),
            Self::NotRequested { capability } => write!(
                f,
                "the {capability} capability of SPECS.md Section 7.7 was not requested \
                 by this run; it is disabled by default under item 12"
            ),
        }
    }
}

impl core::error::Error for CapabilityError {}

/// The capabilities one discovery run requested.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct CapabilitySet {
    requested: Vec<Capability>,
}

impl CapabilitySet {
    /// The default: nothing requested, which is the offline run of item 10.
    #[must_use]
    pub const fn offline() -> Self {
        Self {
            requested: Vec::new(),
        }
    }

    /// Requests `capability`.
    ///
    /// # Errors
    ///
    /// [`CapabilityError::NotCompiledIn`] if this build does not carry it.
    pub fn enable(&mut self, capability: Capability) -> Result<(), CapabilityError> {
        if !capability.compiled_in() {
            return Err(CapabilityError::NotCompiledIn {
                capability,
                feature: capability.feature(),
            });
        }
        if !self.requested.contains(&capability) {
            self.requested.push(capability);
        }
        Ok(())
    }

    /// Whether `capability` was requested and is available.
    #[must_use]
    pub fn is_enabled(&self, capability: Capability) -> bool {
        self.requested.contains(&capability) && capability.compiled_in()
    }

    /// The check a capability's own code performs before doing any work.
    ///
    /// # Errors
    ///
    /// [`CapabilityError::NotCompiledIn`] or [`CapabilityError::NotRequested`],
    /// naming the capability either way.
    pub fn require(&self, capability: Capability) -> Result<(), CapabilityError> {
        if !capability.compiled_in() {
            return Err(CapabilityError::NotCompiledIn {
                capability,
                feature: capability.feature(),
            });
        }
        if !self.requested.contains(&capability) {
            return Err(CapabilityError::NotRequested { capability });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_capability_is_disabled_in_a_default_run() {
        let set = CapabilitySet::offline();
        for capability in Capability::ALL {
            assert!(
                !set.is_enabled(capability),
                "{capability} is enabled in an offline run"
            );
            assert!(set.require(capability).is_err());
        }
    }

    #[test]
    fn the_four_capabilities_have_four_distinct_features() {
        let mut features: Vec<&str> = Capability::ALL.iter().map(|c| c.feature()).collect();
        features.sort_unstable();
        features.dedup();
        assert_eq!(
            features.len(),
            4,
            "item 12 asks for one gate per capability"
        );
    }

    #[test]
    fn a_capability_this_build_lacks_is_refused_by_name() {
        let mut set = CapabilitySet::offline();
        for capability in Capability::ALL {
            if capability.compiled_in() {
                assert_eq!(set.enable(capability), Ok(()));
                assert!(set.is_enabled(capability));
                continue;
            }
            let err = set.enable(capability).unwrap_err();
            assert_eq!(
                err,
                CapabilityError::NotCompiledIn {
                    capability,
                    feature: capability.feature(),
                }
            );
            assert!(err.to_string().contains(capability.feature()));
        }
    }

    #[cfg(not(any(
        feature = "discovery-simulated-sampling",
        feature = "discovery-hardware-probe",
        feature = "discovery-web-research",
        feature = "discovery-model-extraction"
    )))]
    #[test]
    fn the_default_build_carries_no_capability_at_all() {
        for capability in Capability::ALL {
            assert!(!capability.compiled_in(), "{capability} is compiled in");
        }
    }
}
