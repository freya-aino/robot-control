//! `robot sim qualify` and `robot sim multibody` — PLAN.md §4's proposed
//! `robot sim qualify` command, plus a second one this revision adds for
//! the multi-body engine in `robot_sim::world`.
//!
//! `qualify` is SPECS.md §9.1's "analytic pendulum" energy-conservation
//! check (Appendix B.4 item 2). `multibody` runs the vendored Unitree G1's
//! USD description through the composite-frame dynamics, exact collision
//! manifolds and Newton constraint solver of `World`. Without `--floating`
//! the pelvis is bolted to the world. With `--floating` it is a free base on
//! the scene's ground plane (ADR 0015), held by the model's declared drives
//! (`--actuation`), or by zero torque with `--zero-torque`. Neither is a
//! standing or walking claim. The floating verdict is only whether the pelvis stays
//! above the plane. A full qualification run (actuator step response, foot
//! slip, push recovery, controlled impact) is not implemented here.

use super::{EXIT_FAILURE, EXIT_USAGE};
use robot_artifacts::hash::ContentId;
use robot_artifacts::manifest::{
    ArtifactKind, ArtifactManifest, Environment, Lineage, SourceRevision, MANIFEST_SCHEMA_VERSION,
};
use robot_artifacts::store::write_immutable;
use robot_model::joint::JointKind;
use robot_model::profile::RobotProfile;
use robot_sim::contact::GroundContact;
use robot_sim::options::Integrator;
use robot_sim::pendulum::{Pendulum, PendulumParams, PendulumState};
use robot_sim::world::ActuationMode;
use robot_types::evidence::EvidenceState;
use robot_types::schema::SchemaVersion;
use robot_types::time::{ClockId, Duration, Timestamp};
use robot_viewer::pose::{FrameDump, PoseFrame};
use std::path::Path;

/// Relative energy drift this benchmark tolerates before reporting failure.
/// Loose enough to pass on any reasonable step count while still catching
/// a broken integrator (e.g. plain explicit Euler on this system drifts by
/// orders of magnitude more over the same run).
const MAX_RELATIVE_ENERGY_DRIFT: f64 = 0.05;

/// Runs the undamped pendulum for `steps` steps of `dt_seconds` each, with
/// zero actuator torque, and reports the worst relative energy drift from
/// the initial value. Returns the process exit code.
pub fn qualify(steps: u32, dt_seconds: f64) -> i32 {
    if let Err(message) = check_timing(steps, dt_seconds) {
        eprintln!("error: {message}");
        return EXIT_USAGE;
    }
    let params = PendulumParams {
        length: 1.0,
        mass: 1.0,
        gravity: 9.81,
        damping: 0.0,
    };
    let mut pendulum = Pendulum::new(
        params,
        PendulumState {
            theta: 1.0,
            omega: 0.0,
        },
    );
    let initial_energy = pendulum.energy();
    let dt = Duration::from_secs_f64(dt_seconds);

    let mut worst_drift = 0.0_f64;
    for step in 0..steps {
        if let Err(e) = pendulum.step(0.0, dt) {
            eprintln!("error: step {step}: {e}");
            return EXIT_FAILURE;
        }
        let drift = ((pendulum.energy() - initial_energy) / initial_energy).abs();
        worst_drift = worst_drift.max(drift);
    }

    println!("pendulum qualification: {steps} steps at {dt_seconds} s");
    println!("  initial energy:          {initial_energy:.6} J");
    println!("  final energy:            {:.6} J", pendulum.energy());
    println!("  worst relative drift:    {worst_drift:.6}");
    println!("  tolerance:               {MAX_RELATIVE_ENERGY_DRIFT:.6}");

    if worst_drift <= MAX_RELATIVE_ENERGY_DRIFT {
        println!("  result:                  PASS");
        0
    } else {
        println!("  result:                  FAIL (energy drift exceeds tolerance)");
        EXIT_FAILURE
    }
}

/// The scene the floating-base run takes its ground from (ADR 0015). The ground
/// collider and its contact parameters are read from its `Plane` prim.
const GROUND_SCENE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../assets/scenes/g1_ground.usda"
);

/// Regularisation of the friction law (`robot_sim::contact`). Solver setting,
/// not a property of the scene.
const FRICTION_REGULARIZATION: f64 = 1e-3;

/// PD gains for the `multibody --floating` stance: a hold toward the zero
/// posture with the torque clamped to each joint's effort limit. This is a
/// supported-stance qualification, not balance control: there is no feedback
/// on the pelvis or the centre of mass. `STANCE_KD` is an upper bound; each
/// joint's damping is further capped by its inertia (see
/// `ArticulatedBody::stable_damping`).
const STANCE_KP: f64 = 300.0;
const STANCE_KD: f64 = 30.0;
/// Clearance (m) between the lowest contact sphere's bottom and the plane at
/// t = 0. The pelvis height is derived from this, not hard-coded.
const STANCE_CLEARANCE: f64 = 0.005;

/// Everything one `robot sim multibody` run needs.
///
/// A struct rather than eight positional parameters: the run grew an actuation
/// mode and a contact-path selector, and at that width a caller cannot tell
/// `floating` from `zero_torque` at the call site.
pub struct MultibodyRun<'a> {
    /// Steps to simulate.
    pub steps: u32,
    /// Timestep in seconds.
    pub dt_seconds: f64,
    /// Whether the base is free.
    pub floating: bool,
    /// Whether to apply no actuator torque at all, the collapse reference.
    pub zero_torque: bool,
    /// Directory for the frame dump and the USD replays.
    pub out: Option<&'a Path>,
    /// Scene layer to read the environment from.
    pub scene: Option<&'a Path>,
    /// How the model's declared actuators are driven.
    pub actuation: ActuationMode,
    /// Joint-limit margin in the joint's own unit: a limit row is created once
    /// the joint comes within this distance of a bound rather than only after
    /// crossing it.
    pub limit_margin: f64,
    /// Which integrator advances the state.
    pub integrator: Integrator,
}

/// Duration (s) that the floating-base verdict covers. `robot sim multibody`
/// defaults its step count to this divided by `dt`.
pub const QUALIFICATION_SECONDS: f64 = 2.0;
/// Time (s) allowed for the stance to settle before the energy bound applies.
const SETTLE_SECONDS: f64 = 0.5;
/// Largest allowed drop (m) of the pelvis below its start height.
const PELVIS_DROP_TOLERANCE: f64 = 0.02;
/// Deepest allowed penetration (m) of the lowest contact sphere.
const CONTACT_PENETRATION_TOLERANCE: f64 = 0.01;
/// Largest allowed kinetic energy (J) after `SETTLE_SECONDS`.
const SETTLED_KINETIC_ENERGY_BOUND: f64 = 0.5;
/// Exit code for a floating run too short to judge.
const EXIT_INCONCLUSIVE: i32 = 3;
/// Largest step count the CLI accepts, given or derived from `dt`. A run at
/// this count takes minutes of wall time, so anything above it is a usage error.
pub const MAX_STEPS: u32 = 10_000_000;

/// Checks a timestep: finite and greater than zero, and representable as a
/// nanosecond `Duration` to within 0.1 %. `Duration::from_secs_f64` rounds and
/// saturates, so without this check `1e-12` would silently become a zero step.
pub fn validate_dt(dt_seconds: f64) -> Result<f64, String> {
    if !dt_seconds.is_finite() || dt_seconds <= 0.0 {
        return Err(format!(
            "invalid dt {dt_seconds}: expected a finite number of seconds greater than zero"
        ));
    }
    let quantized = Duration::from_secs_f64(dt_seconds).as_secs_f64();
    if (quantized - dt_seconds).abs() > dt_seconds * 1e-3 {
        return Err(format!(
            "invalid dt {dt_seconds}: not representable at nanosecond resolution"
        ));
    }
    Ok(dt_seconds)
}

/// Checks a step count: at least one and at most [`MAX_STEPS`].
pub fn validate_steps(steps: u32) -> Result<u32, String> {
    if steps == 0 {
        return Err("invalid steps 0: expected at least one step".to_owned());
    }
    if steps > MAX_STEPS {
        return Err(format!(
            "invalid steps {steps}: above the cap of {MAX_STEPS}"
        ));
    }
    Ok(steps)
}

/// Checks a timestep and a step count together before a run starts.
pub fn check_timing(steps: u32, dt_seconds: f64) -> Result<(), String> {
    validate_dt(dt_seconds)?;
    validate_steps(steps)?;
    Ok(())
}

/// Step count that covers `QUALIFICATION_SECONDS` at `dt_seconds`, rounded up
/// so the run is never shorter than the qualification duration. The count is
/// checked before it is converted to `u32`, so a tiny timestep is an error
/// rather than a saturated count.
pub fn default_steps(dt_seconds: f64) -> Result<u32, String> {
    let dt = validate_dt(dt_seconds)?;
    let steps = (QUALIFICATION_SECONDS / dt).ceil();
    if steps > f64::from(MAX_STEPS) {
        return Err(format!(
            "{QUALIFICATION_SECONDS} s at dt {dt} s needs {steps} steps, above the cap of {MAX_STEPS}; use a larger dt or pass --steps"
        ));
    }
    Ok((steps as u32).max(1))
}

/// File name of the run manifest, written beside the report it describes.
pub const RUN_MANIFEST_FILE: &str = "manifest.toml";

/// Reason recorded when no `--source-revision` was supplied.
///
/// SPECS.md §13 requires every run to record its source revision, and nothing
/// in this workspace determines one: ADR 0003's dependency closure admits no
/// process launch for `git` and `robot_artifacts::manifest` reads no
/// environment variable or lockfile. So the revision arrives from the operator
/// or the run says, in these words, that it has none —
/// `SourceRevision::NotRecorded` rather than the `"unknown"` placeholder that
/// used to stand for this and for two other things.
pub const NO_REVISION_SUPPLIED: &str =
    "no --source-revision was supplied to `robot sim fidelity`; this build determines none";

/// The run record an operator supplies for a manifest, per SPECS.md §13:
/// "Every run records source revision, compiler/toolchain, the `devenv.lock`
/// revision that supplied it, dependency lock …".
///
/// Every field but `source_revision` is required, because
/// `robot_artifacts::manifest::Environment` refuses a blank one and a run whose
/// environment cannot be named is not reproducible. None of them is discovered:
/// this command invents no provenance, so each arrives from the command line.
pub struct RunRecord<'a> {
    /// Identifier of this run, recorded as the manifest's lineage `run_id`.
    pub run_id: &'a str,
    /// The source revision, when the operator stated one. `None` records
    /// [`NO_REVISION_SUPPLIED`] as a stated absence.
    pub source_revision: Option<&'a str>,
    /// Rust toolchain identity.
    pub toolchain: &'a str,
    /// Host platform triple.
    pub host: &'a str,
    /// `devenv.lock` revision (SPECS.md §2.2 item 1).
    pub environment_lock: &'a str,
    /// Dependency lock digest.
    pub dependency_lock: &'a str,
}

/// Builds the `ArtifactManifest` for a report already written to `dir`, checks
/// it reads back, and writes it as `dir/manifest.toml`.
///
/// SPECS.md §13: the report is the artifact, the manifest is the record of the
/// run that produced it. The manifest is written through
/// `robot_artifacts::store::write_immutable`, like the report itself: rewriting
/// the same bytes succeeds and different bytes at the same path are refused.
///
/// `source_revision` is built by [`revision_of`] before the battery runs, so a
/// revision the manifest cannot carry refuses the invocation rather than a
/// finished run. The evidence state is the battery's own verdict: a passing run is
/// `ReproducedInSim` (our implementation reached the stated behaviour on
/// declared fixtures, for the analytic subset only), a failing one is
/// `Unverified`, because a failed battery licenses no claim.
fn write_run_manifest(
    dir: &Path,
    report: &robot_sim::fidelity::FidelityReport,
    content: &ContentId,
    record: &RunRecord<'_>,
    source_revision: &SourceRevision,
) -> Result<std::path::PathBuf, String> {
    let report_path = dir.join(robot_sim::fidelity::REPORT_FILE);
    let bytes = std::fs::metadata(&report_path)
        .map_err(|e| format!("could not size {}: {e}", report_path.display()))?
        .len();
    // The report's own schema version (ADR 0008), not this manifest's, and read
    // from the constant so a bump to the report format moves with it.
    let content_major = u16::try_from(robot_sim::fidelity::SCHEMA_VERSION).map_err(|_| {
        format!(
            "fidelity report schema version {} does not fit a schema version",
            robot_sim::fidelity::SCHEMA_VERSION
        )
    })?;
    let manifest = ArtifactManifest {
        schema_version: MANIFEST_SCHEMA_VERSION,
        kind: ArtifactKind::EvaluationReport,
        content: content.clone(),
        bytes,
        content_schema_version: SchemaVersion::new(content_major, 0),
        lineage: Lineage {
            // The analytic battery derives from no stored artifact and reads no
            // configuration file: its tiers are `declared_tiers()` in code.
            inputs: Vec::new(),
            config: None,
            run_id: record.run_id.to_owned(),
            held_out: Vec::new(),
        },
        environment: Environment {
            source_revision: source_revision.clone(),
            environment_lock: record.environment_lock.to_owned(),
            toolchain: record.toolchain.to_owned(),
            host: record.host.to_owned(),
            dependency_lock: record.dependency_lock.to_owned(),
        },
        evidence: if report.production_pass() {
            EvidenceState::ReproducedInSim
        } else {
            EvidenceState::Unverified
        },
        // Namespaced with a hyphen, not a dot, because the hyphen is in the
        // rule and the dot is not: an admissible annotation key is a bare key
        // (`robot_artifacts::manifest::is_bare_annotation_key` —
        // `[A-Za-z0-9_-]+`), while a dot is that TOML subset's separator
        // between the keys of a dotted path, so `robot-sim.battery` would name
        // a table rather than one key. Hyphens therefore read as the namespace
        // they are meant to be and survive the round trip unchanged; a dotted
        // key is refused by `to_toml` below rather than written.
        annotations: vec![
            (
                "robot-sim-battery".to_owned(),
                robot_sim::fidelity::BATTERY.to_owned(),
            ),
            (
                "robot-sim-scope".to_owned(),
                robot_sim::fidelity::SCOPE.to_owned(),
            ),
            // `TierSet::as_str` is private to `robot_sim::fidelity`, so the two
            // identifiers the report writes are matched here rather than read.
            (
                "robot-sim-tier-set".to_owned(),
                match report.tier_set {
                    robot_sim::fidelity::TierSet::Declared => "declared",
                    robot_sim::fidelity::TierSet::Experimental => "experimental",
                }
                .to_owned(),
            ),
            (
                "robot-sim-production-pass".to_owned(),
                report.production_pass().to_string(),
            ),
        ],
    };
    write_verified_manifest(dir, &manifest)
}

/// Writes `manifest` as `dir/manifest.toml`, or refuses without creating it.
///
/// Both refusals happen before the file exists, because a manifest this build
/// cannot read back is not a run record (SPECS.md §13, with §7.5's validation
/// before access): `to_toml` refuses a manifest it could not write readably —
/// an annotation key that is not a bare key — and the `from_toml` after it
/// refuses anything else this build could not read. The caller reports either
/// as `EXIT_FAILURE`, not `EXIT_USAGE`: every annotation key here is a literal
/// in this file, so a refusal is a defect in this command rather than
/// something the operator typed, and the run it was meant to record is a run
/// that failed to record itself.
fn write_verified_manifest(
    dir: &Path,
    manifest: &ArtifactManifest,
) -> Result<std::path::PathBuf, String> {
    let text = manifest
        .to_toml()
        .map_err(|e| format!("run manifest cannot be written: {e}"))?;
    ArtifactManifest::from_toml(&text)
        .map_err(|e| format!("run manifest does not read back: {e}"))?;
    let path = dir.join(RUN_MANIFEST_FILE);
    write_immutable(&path, text.as_bytes()).map_err(|e| e.to_string())?;
    Ok(path)
}

/// The revision state a run record implies.
///
/// A supplied revision is [`SourceRevision::Determined`], and no supplied
/// revision is [`SourceRevision::NotRecorded`] carrying
/// [`NO_REVISION_SUPPLIED`] — never [`SourceRevision::Absent`], which would say
/// this command forgot to populate the field, and never the `"unknown"`
/// placeholder, which `SourceRevision::determined` refuses even when it is
/// typed on the command line (SPECS.md §13).
fn revision_of(record: &RunRecord<'_>) -> Result<SourceRevision, String> {
    match record.source_revision {
        Some(text) => SourceRevision::determined(text).map_err(|e| e.to_string()),
        None => SourceRevision::not_recorded(NO_REVISION_SUPPLIED).map_err(|e| e.to_string()),
    }
}

/// Runs the archival analytic fidelity battery (`robot_sim::fidelity`, at that
/// module's `SCHEMA_VERSION`) at every declared measurement tier and, with `out`, writes the
/// `fidelity.toml` report there through the library's own writer.
///
/// This is the command the root README used to note did not exist ("only
/// the tests call it, so no command currently produces the file"). Exit 0
/// means every check passed at every tier (`production_pass`); exit 1 is a
/// failed check or a setup error. The G1 zero-torque probe row and the
/// per-tier contact-applicability rows are printed but, as the schema
/// defines, do not change the verdict.
///
/// With `record`, a `robot_artifacts::manifest::ArtifactManifest` is written
/// beside the report as `manifest.toml`, so the report carries the record of
/// the run that produced it (SPECS.md §13). `record` is `None` when the
/// operator did not ask for one, and the fields it carries are supplied rather
/// than discovered — see [`RunRecord`].
pub fn fidelity(out: Option<&Path>, record: Option<&RunRecord<'_>>) -> i32 {
    // Before the battery: a revision the manifest cannot carry — `"unknown"`,
    // or blank text — is a malformed invocation, and the operator hears about
    // it now rather than after the run it was meant to record.
    if record.is_some() && out.is_none() {
        eprintln!(
            "error: a run record needs an output directory: the manifest is written beside the \
             report it records"
        );
        return EXIT_USAGE;
    }
    let revision = match record.map(revision_of) {
        Some(Ok(revision)) => Some(revision),
        Some(Err(message)) => {
            eprintln!("error: {message}");
            return EXIT_USAGE;
        }
        None => None,
    };
    let tiers = robot_sim::fidelity::declared_tiers();
    let report = match robot_sim::fidelity::run_battery(&tiers) {
        Ok(report) => report,
        Err(error) => {
            eprintln!("error: {error}");
            return EXIT_FAILURE;
        }
    };
    for tier in &report.tiers {
        let (passed, failed): (Vec<_>, Vec<_>) = report
            .checks
            .iter()
            .filter(|c| c.tier == tier.name)
            .partition(|c| c.check.pass);
        println!(
            "  tier {}: {} checks pass, {} fail",
            tier.name,
            passed.len(),
            failed.len()
        );
        for f in failed {
            println!(
                "    FAIL {}: measured {} against tolerance {}",
                f.check.name, f.check.measured, f.check.tolerance
            );
        }
    }
    for c in &report.contact {
        println!("  contact {} at tier {}: {:?}", c.system, c.tier, c.status);
    }
    for p in &report.probe {
        println!("  probe {}: {:?}", p.scenario, p.status);
    }
    if let Some(dir) = out {
        let content = match robot_sim::fidelity::write_report_with_id(dir, &report) {
            Ok((path, content)) => {
                println!("  report: {}", path.display());
                content
            }
            Err(error) => {
                eprintln!("error: {error}");
                return EXIT_FAILURE;
            }
        };
        if let (Some(record), Some(revision)) = (record, revision.as_ref()) {
            match write_run_manifest(dir, &report, &content, record, revision) {
                Ok(path) => {
                    println!("  run manifest: {}", path.display());
                    println!("  source revision: {revision}");
                }
                Err(message) => {
                    eprintln!("error: {message}");
                    return EXIT_FAILURE;
                }
            }
        }
    }
    if report.production_pass() {
        println!("  result: PASS (analytic battery; no G1 contact claim)");
        0
    } else {
        println!("  result: FAIL");
        EXIT_FAILURE
    }
}

/// Runs the vendored Unitree G1 through `robot_sim::articulated`'s
/// Articulated-Body Algorithm for `steps` steps of `dt_seconds` each, printing
/// a progress trace. Returns the process exit code.
///
/// `floating = false` bolts the pelvis to world (fixed base, no ground
/// contact). That path is unchanged and reports PASS when every state is
/// finite. `floating = true` uses the floating-base G1 with sphere ground
/// contact and is judged by `judge_stance`. The default is a clamped PD stance
/// hold (see `ArticulatedBody::stance_torques`). `zero_torque = true` applies
/// no torque, as the collapse reference. Neither is a balance claim. A
/// floating run shorter than `QUALIFICATION_SECONDS` is INCONCLUSIVE.
///
/// `out = Some(dir)` writes one pose frame per step to `dir` (ADR 0009). It is
/// only valid with `floating = true`. The dump takes the directory's lock and
/// checks its output paths before any step runs. A run that fails before
/// `finish` leaves the directory's earlier committed run intact.
#[cfg(test)]
fn multibody(steps: u32, dt_seconds: f64, floating: bool, zero_torque: bool) -> i32 {
    multibody_scene_to(MultibodyRun {
        steps,
        dt_seconds,
        floating,
        zero_torque,
        out: None,
        scene: None,
        actuation: ActuationMode::Drives,
        limit_margin: 0.0,
        integrator: Integrator::SemiImplicitEuler,
    })
}

/// [`multibody`] with an optional frame directory.
#[cfg(test)]
pub fn multibody_to(
    steps: u32,
    dt_seconds: f64,
    floating: bool,
    zero_torque: bool,
    out: Option<&Path>,
) -> i32 {
    multibody_scene_to(MultibodyRun {
        steps,
        dt_seconds,
        floating,
        zero_torque,
        out,
        scene: None,
        actuation: ActuationMode::Drives,
        limit_margin: 0.0,
        integrator: Integrator::SemiImplicitEuler,
    })
}

/// As [`multibody_to`], with the environment read from `scene` (a USD layer)
/// instead of the default G1 ground scene. Every environment collider of the
/// scene is simulated, or the run is refused.
///
/// `actuation` chooses how the model's declared actuators are driven; see
/// [`ActuationMode`]. There is one simulation path -- composite-frame dynamics,
/// exact collision manifolds and the primal Newton constraint solver -- because
/// the example's specifications are MUST and the legacy penalty contact is a
/// formulation they replace rather than a fidelity option.
pub fn multibody_scene_to(run: MultibodyRun<'_>) -> i32 {
    let MultibodyRun {
        steps,
        dt_seconds,
        floating,
        zero_torque,
        out,
        scene,
        actuation,
        limit_margin,
        integrator,
    } = run;
    let scene_path: std::path::PathBuf =
        scene.map_or_else(|| std::path::PathBuf::from(GROUND_SCENE), Path::to_path_buf);
    if out.is_some_and(|dir| dir.as_os_str().is_empty()) {
        eprintln!("error: --out needs a directory path, not an empty string");
        return EXIT_USAGE;
    }
    if out.is_some() && !floating {
        eprintln!("error: --out needs --floating: a fixed base has no pelvis pose to record");
        return EXIT_USAGE;
    }
    if let Err(message) = check_timing(steps, dt_seconds) {
        eprintln!("error: {message}");
        return EXIT_USAGE;
    }
    if out.is_some() && u64::from(steps) > robot_viewer::pose::MAX_FRAME_STEPS {
        eprintln!(
            "error: --out holds at most {} steps (six-digit SVG names), got {steps}",
            robot_viewer::pose::MAX_FRAME_STEPS
        );
        return EXIT_USAGE;
    }
    if out.is_some() {
        let dt = Duration::from_secs_f64(dt_seconds);
        let dt_nanos = dt.nanos();
        if let Some(total_time) = dt_nanos.checked_mul(i64::from(steps)) {
            if total_time > robot_viewer::pose::MAX_TIMESTAMP_NS {
                eprintln!(
                    "error: run time {total_time} ns exceeds maximum allowed {} ns",
                    robot_viewer::pose::MAX_TIMESTAMP_NS
                );
                return EXIT_USAGE;
            }
        } else {
            eprintln!("error: run time overflow");
            return EXIT_USAGE;
        }
    }
    // The G1 is the official OpenUSD description (ADR 0015): link masses,
    // joint frames and limits, drives, and collision shapes all come from it.
    let (fixed, _report, warnings) = match robot_model::usd::import_fixed_base_with_warnings(
        Path::new(robot_model::fixtures::UNITREE_G1_29DOF_USD_ROOT),
    ) {
        Ok(imported) => imported,
        Err(e) => {
            eprintln!("error: could not import the G1 USD model: {e}");
            return EXIT_FAILURE;
        }
    };
    // Non-fatal: the layer references Omniverse-only materials. Loading continues.
    for warning in &warnings {
        eprintln!("warning: {}: {}", warning.path, warning.message);
    }
    let profile = if floating {
        match robot_model::usd::with_floating_base(fixed) {
            Ok(p) => Ok(p),
            Err(e) => Err(e.to_string()),
        }
    } else {
        Ok(fixed)
    };
    let profile = match profile {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: could not build the vendored G1 fixture: {e}");
            return EXIT_FAILURE;
        }
    };
    let dt = Duration::from_secs_f64(dt_seconds);
    let dt_nanos = dt.nanos();
    // Every environment collider of the scene is simulated, or the run is refused:
    // the simulator has one contact law, for planes. Other tagged shapes are named.
    let environment = match robot_model::usd::import_environment(&scene_path) {
        Ok(e) => e,
        Err(e) => {
            eprintln!(
                "error: could not read the environment of {}: {e}",
                scene_path.display()
            );
            return EXIT_FAILURE;
        }
    };
    if !environment.unsupported.is_empty() {
        for path in &environment.unsupported {
            eprintln!("error: {path} is tagged environment and collider, but this simulator cannot contact that shape yet");
        }
        return EXIT_FAILURE;
    }
    let scene_ground = match environment.planes.as_slice() {
        [one] => *one,
        [] => {
            eprintln!("error: the scene has no environment plane to stand on");
            return EXIT_FAILURE;
        }
        _ => {
            eprintln!(
                "error: the scene has several environment planes; the simulator supports one"
            );
            return EXIT_FAILURE;
        }
    };
    let ground = GroundContact {
        stiffness: scene_ground.stiffness,
        normal_damping: scene_ground.normal_damping,
        friction: scene_ground.friction,
        friction_regularization: FRICTION_REGULARIZATION,
        ground_height: scene_ground.height,
    };
    // A small displacement from the zero posture, not a claim about any
    // real G1 standing pose: this is a demonstration of the solver, not
    // a balance controller. The floating base starts at an identity
    // quaternion at the origin.
    let mut sim = super::stepper::Stepper::new(
        &profile,
        ground,
        dt_seconds,
        floating,
        actuation,
        limit_margin,
        integrator,
    );
    if floating {
        // Place the pelvis so the lowest contact point sits STANCE_CLEARANCE
        // above the plane. The height is measured from the model, not assumed.
        if let Err(message) = sim.place_above_plane(ground.ground_height, STANCE_CLEARANCE) {
            eprintln!("error: {message}");
            return EXIT_FAILURE;
        }
    }
    // The frame dump needs the position width, which the stepper knows and the
    // two paths disagree about, so it is opened once the stepper exists.
    let mut frames = match out {
        Some(dir) => match open_frames(dir, &profile, sim.position_width()) {
            Ok(opened) => Some(opened),
            Err(message) => {
                eprintln!("error: {message}");
                return EXIT_FAILURE;
            }
        },
        None => None,
    };
    let out_dir = out.map(Path::to_path_buf);
    if let Err(message) = sim.prepare_stance(STANCE_KD, dt_seconds) {
        eprintln!("error: {message}");
        return EXIT_FAILURE;
    }
    let start_pelvis = sim.pelvis_height();

    let mode = match (floating, zero_torque) {
        (true, false) => "floating base, PD stance hold, ground contact",
        (true, true) => "floating base, zero torque (collapse reference), ground contact",
        _ => "fixed base, no ground contact",
    };
    println!("G1 multibody simulation ({mode}): {steps} steps at {dt_seconds} s");
    println!("  path:                    {}", sim.describe());
    println!("  integrator:              {integrator:?}");
    println!("  degrees of freedom:      {}", sim.dof());
    if !zero_torque {
        println!("  actuation:               {}", sim.actuation());
    }
    if floating {
        let (modelled, unmodelled) = sim.shape_counts();
        println!("  contact shapes:          {modelled} modelled, {unmodelled} not modelled");
        // Said plainly rather than left to be inferred from unchanged output:
        // the constraint formulation derives a contact force from an impedance,
        // so a stiffness and a damping per plane have nowhere to go.
        // Appendix D M-09 is the entry.
        println!(
            "  scene stiffness:         not used (impedance replaces it); height {:.3} m and friction {:.2} are used",
            ground.ground_height, ground.friction
        );
    }

    let report_every = (steps / 10).max(1);
    let mut captured: Vec<super::usd_replay::CapturedStep> = Vec::new();
    let mut min_pelvis = f64::INFINITY;
    let mut min_pelvis_time = 0.0;
    let mut min_contact = f64::INFINITY;
    let mut max_settled_energy: Option<f64> = None;
    for step in 0..steps {
        let limit_torque = match sim.step(STANCE_KP, zero_torque || !floating) {
            Ok(t) => t,
            Err(message) => {
                eprintln!("error: step {step}: {message}");
                return EXIT_FAILURE;
            }
        };
        // The replay and the pose dump both read the external ordering, so
        // the corrected path converts here rather than at every use.
        let (q_out, qd_out) = match (sim.q_external(), sim.qd_external()) {
            (Ok(q), Ok(qd)) => (q, qd),
            (Err(message), _) | (_, Err(message)) => {
                eprintln!("error: step {step}: {message}");
                return EXIT_FAILURE;
            }
        };
        if out.is_some() {
            let limit_fraction = match sim.limit_fractions() {
                Ok(f) => f,
                Err(message) => {
                    eprintln!("error: step {step}: {message}");
                    return EXIT_FAILURE;
                }
            };
            captured.push(super::usd_replay::CapturedStep {
                q: q_out.clone(),
                qd: qd_out,
                tau: sim.applied_torque().to_vec(),
                limit_torque,
                limit_fraction,
            });
        }
        if let Some((dump, layout)) = frames.as_mut() {
            let time_ns = dt_nanos * (i64::from(step) + 1);
            let frame = pose_frame(u64::from(step) + 1, time_ns, &q_out, layout);
            if let Err(e) = dump.push(&frame) {
                eprintln!("error: step {step}: {e}");
                return EXIT_FAILURE;
            }
        }
        if floating {
            let t = (step + 1) as f64 * dt_seconds;
            let pelvis = sim.pelvis_height();
            if pelvis < min_pelvis {
                min_pelvis = pelvis;
                min_pelvis_time = t;
            }
            match sim.lowest_contact_height() {
                Ok(Some(h)) => min_contact = min_contact.min(h),
                Ok(None) => {}
                Err(message) => {
                    eprintln!("error: step {step}: {message}");
                    return EXIT_FAILURE;
                }
            }
            if t >= SETTLE_SECONDS {
                match sim.kinetic_energy() {
                    Ok(e) => max_settled_energy = Some(max_settled_energy.map_or(e, |m| m.max(e))),
                    Err(message) => {
                        eprintln!("error: step {step}: {message}");
                        return EXIT_FAILURE;
                    }
                }
            }
        }
        if step % report_every == 0 || step + 1 == steps {
            let energy = match sim.kinetic_energy() {
                Ok(e) => e,
                Err(message) => {
                    eprintln!("error: step {step}: {message}");
                    return EXIT_FAILURE;
                }
            };
            let t = (step + 1) as f64 * dt_seconds;
            if floating {
                println!(
                    "  t={t:>7.3}s  kinetic_energy={energy:>10.4} J  pelvis_height={:.4} m",
                    sim.pelvis_height()
                );
            } else {
                println!(
                    "  t={t:>7.3}s  kinetic_energy={energy:>10.4} J  max|q|={:.4} rad",
                    sim.max_abs_position()
                );
            }
        }
    }

    if !sim.is_finite() {
        println!("  result:                  FAIL (non-finite state)");
        return EXIT_FAILURE;
    }
    if !floating {
        println!("  result:                  PASS (ran to completion, finite throughout)");
        return 0;
    }
    if let (Some((dump, _)), Some(dir)) = (frames.take(), out_dir) {
        let written = match dump.finish() {
            Ok(written) => written,
            Err(e) => {
                eprintln!("error: {e}");
                return EXIT_FAILURE;
            }
        };
        println!(
            "  frames:                  {written} steps committed to {}",
            dir.display()
        );
        // Two replays of the same run. The full one has a time code per step.
        // Blender plays time codes as frames at its own rate (24 fps by default),
        // so the playback one has a time code per 1/100 s instead.
        let visuals = match robot_model::usd::import_visual_meshes(std::path::Path::new(
            robot_model::fixtures::UNITREE_G1_29DOF_USD_ROOT,
        )) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("error: could not read the visual meshes: {e}");
                return EXIT_FAILURE;
            }
        };
        let stride = ((0.01 / dt_seconds).round() as usize).max(1);
        let playback: Vec<super::usd_replay::CapturedStep> = captured
            .iter()
            .step_by(stride)
            .map(|c| super::usd_replay::CapturedStep {
                q: c.q.clone(),
                qd: c.qd.clone(),
                tau: c.tau.clone(),
                limit_torque: c.limit_torque.clone(),
                limit_fraction: c.limit_fraction.clone(),
            })
            .collect();
        let full_rate = 1.0 / dt_seconds;
        let playback_rate = full_rate / stride as f64;
        for (name, steps, rate) in [
            ("replay.usda", &captured, full_rate),
            ("replay_playback.usda", &playback, playback_rate),
        ] {
            let replay_ground = robot_usd::replay::ReplayGround {
                height: scene_ground.height,
                stiffness: scene_ground.stiffness,
                normal_damping: scene_ground.normal_damping,
                friction: scene_ground.friction,
            };
            let usd =
                match super::usd_replay::usda(&profile, steps, rate, &visuals, Some(replay_ground))
                {
                    Ok(text) => text,
                    Err(message) => {
                        eprintln!("error: could not build {name}: {message}");
                        return EXIT_FAILURE;
                    }
                };
            let path = dir.join(name);
            if let Err(e) = std::fs::write(&path, usd) {
                eprintln!("error: could not write {}: {e}", path.display());
                return EXIT_FAILURE;
            }
            println!(
                "  usd replay:              {} ({} frames at {rate} per second)",
                path.display(),
                steps.len()
            );
        }
    }
    if out.is_some() {
        let (excess, steps_outside) = super::usd_replay::limit_excursion(&profile, &captured);
        println!(
            "  joint limits:            worst excursion {excess:.3e} rad, {steps_outside} steps outside a range"
        );
    }
    judge_stance(&StanceTrace {
        duration: steps as f64 * dt_seconds,
        start_pelvis,
        min_pelvis,
        min_pelvis_time,
        min_contact,
        max_settled_energy,
        ground_height: ground.ground_height,
    })
}

/// Where the floating base and each single-DOF joint sit in `q`, in the
/// order `ArticulatedBody::from_profile` lays them out.
struct FrameLayout {
    joint_names: Vec<String>,
    joint_slots: Vec<usize>,
}

/// Works out which `q` slots a frame reads. The floating base must be the
/// first slot, so the pelvis pose is `q[0..7]` (three translation, then
/// `w, x, y, z`). Every other actuated joint is single-DOF and contributes one
/// angle. The total width must equal the body's, so a mismatch is an error
/// before any step runs.
fn frame_layout(profile: &RobotProfile, position_width: usize) -> Result<FrameLayout, String> {
    let mut offset = 0;
    let mut has_base = false;
    let mut joint_names = Vec::new();
    let mut joint_slots = Vec::new();
    for joint in profile.actuated_joints() {
        match joint.kind {
            JointKind::Free => {
                if offset != 0 {
                    return Err("the floating base must be the first position slot".to_owned());
                }
                has_base = true;
                offset += 7;
            }
            JointKind::Revolute | JointKind::Continuous | JointKind::Prismatic => {
                joint_names.push(joint.name.as_str().to_owned());
                joint_slots.push(offset);
                offset += 1;
            }
            JointKind::Fixed => {}
        }
    }
    if !has_base {
        return Err("--out needs a floating base, and this profile has none".to_owned());
    }
    if offset != position_width {
        return Err(format!(
            "joint layout is {offset} wide, the body expects {position_width}"
        ));
    }
    Ok(FrameLayout {
        joint_names,
        joint_slots,
    })
}

/// Opens the frame dump and its layout. This runs before any step, so an
/// unwritable `--out` directory fails before the simulation starts.
fn open_frames(
    dir: &Path,
    profile: &RobotProfile,
    position_width: usize,
) -> Result<(FrameDump, FrameLayout), String> {
    let layout = frame_layout(profile, position_width)?;
    let dump = FrameDump::create(dir, &layout.joint_names).map_err(|e| e.to_string())?;
    Ok((dump, layout))
}

/// The frame for step `step` (1-based), stamped `time_ns`, read from `q`.
fn pose_frame(step: u64, time_ns: i64, q: &[f64], layout: &FrameLayout) -> PoseFrame {
    PoseFrame {
        step,
        timestamp: Timestamp::sampling(time_ns, ClockId::Simulation),
        pelvis_position: [q[0], q[1], q[2]],
        pelvis_quaternion: [q[3], q[4], q[5], q[6]],
        joint_angles: layout.joint_slots.iter().map(|&slot| q[slot]).collect(),
    }
}

/// What a floating-base run measured, judged by [`judge_stance`].
struct StanceTrace {
    duration: f64,
    start_pelvis: f64,
    min_pelvis: f64,
    min_pelvis_time: f64,
    min_contact: f64,
    max_settled_energy: Option<f64>,
    ground_height: f64,
}

/// Prints the floating-base checks and returns the exit code. A supported
/// stance passes only if the pelvis drop, the contact penetration and the
/// settled kinetic energy are all within their tolerances.
fn judge_stance(trace: &StanceTrace) -> i32 {
    println!(
        "  duration:                {:.6} s (qualification duration {QUALIFICATION_SECONDS:.1} s)",
        trace.duration
    );
    println!("  pelvis start height:     {:.4} m", trace.start_pelvis);
    println!(
        "  pelvis height minimum:   {:.4} m at t={:.3} s",
        trace.min_pelvis, trace.min_pelvis_time
    );
    println!("  lowest contact minimum:  {:.4} m", trace.min_contact);
    match trace.max_settled_energy {
        Some(energy) => println!("  max kinetic energy after {SETTLE_SECONDS:.1} s: {energy:.4} J"),
        None => println!("  max kinetic energy after {SETTLE_SECONDS:.1} s: n/a (no samples)"),
    }
    if trace.duration + 1e-9 < QUALIFICATION_SECONDS {
        println!("  result:                  INCONCLUSIVE (run is shorter than the qualification duration)");
        return EXIT_INCONCLUSIVE;
    }
    let pelvis_held = trace.min_pelvis >= trace.start_pelvis - PELVIS_DROP_TOLERANCE;
    let contact_held = trace.min_contact >= -CONTACT_PENETRATION_TOLERANCE;
    let energy_bounded = trace
        .max_settled_energy
        .is_some_and(|e| e <= SETTLED_KINETIC_ENERGY_BOUND);
    println!(
        "  check pelvis drop <= {PELVIS_DROP_TOLERANCE:.3} m:        {}",
        word(pelvis_held)
    );
    println!(
        "  check penetration <= {CONTACT_PENETRATION_TOLERANCE:.3} m:      {}",
        word(contact_held)
    );
    println!(
        "  check settled energy <= {SETTLED_KINETIC_ENERGY_BOUND:.2} J: {}",
        word(energy_bounded)
    );
    if pelvis_held && contact_held && energy_bounded {
        println!("  result:                  PASS (supported stance within tolerances; no balance claim)");
        0
    } else if trace.min_pelvis < trace.ground_height {
        println!("  result:                  FAIL (pelvis fell below the ground plane)");
        EXIT_FAILURE
    } else {
        println!("  result:                  FAIL (stance not held within tolerances)");
        EXIT_FAILURE
    }
}

fn word(ok: bool) -> &'static str {
    if ok {
        "PASS"
    } else {
        "FAIL"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use robot_viewer::pose;

    #[test]
    fn a_reasonable_step_count_and_timestep_passes() {
        assert_eq!(qualify(2_000, 0.001), 0);
    }

    #[test]
    fn a_wildly_large_timestep_can_fail() {
        assert_eq!(qualify(2_000, 0.5), EXIT_FAILURE);
    }

    #[test]
    fn multibody_runs_the_real_g1_without_diverging() {
        assert_eq!(multibody(200, 0.0005, false, false), 0);
    }

    #[test]
    fn multibody_with_a_floating_base_short_run_is_inconclusive() {
        assert_eq!(multibody(200, 0.0001, true, false), EXIT_INCONCLUSIVE);
    }

    fn trace(min_pelvis: f64, min_contact: f64, energy: Option<f64>, duration: f64) -> StanceTrace {
        StanceTrace {
            duration,
            start_pelvis: 0.8,
            min_pelvis,
            min_pelvis_time: 0.06,
            ground_height: 0.0,
            min_contact,
            max_settled_energy: energy,
        }
    }

    #[test]
    fn a_held_stance_over_the_qualification_duration_passes() {
        assert_eq!(judge_stance(&trace(0.79, -0.005, Some(0.1), 2.0)), 0);
    }

    #[test]
    fn a_run_shorter_than_the_qualification_duration_is_inconclusive_not_a_pass() {
        assert_eq!(
            judge_stance(&trace(0.79, -0.005, Some(0.1), 0.2)),
            EXIT_INCONCLUSIVE
        );
    }

    #[test]
    fn a_pelvis_below_the_plane_fails_with_the_collapse_verdict() {
        assert_eq!(
            judge_stance(&trace(-0.77, -0.04, Some(300.0), 2.0)),
            EXIT_FAILURE
        );
    }

    #[test]
    fn a_pelvis_drop_past_tolerance_fails_even_above_the_plane() {
        assert_eq!(
            judge_stance(&trace(0.70, -0.005, Some(0.1), 2.0)),
            EXIT_FAILURE
        );
    }

    #[test]
    fn unbounded_settled_energy_fails_even_when_the_pelvis_is_held() {
        assert_eq!(
            judge_stance(&trace(0.79, -0.005, Some(8.0), 2.0)),
            EXIT_FAILURE
        );
    }

    #[test]
    fn a_missing_settled_energy_sample_fails_rather_than_passing_silently() {
        assert_eq!(judge_stance(&trace(0.79, -0.005, None, 2.0)), EXIT_FAILURE);
    }

    #[test]
    fn a_fine_timestep_derives_the_full_two_second_step_count() {
        assert_eq!(default_steps(0.0001), Ok(20000));
        assert_eq!(default_steps(0.00015), Ok(13334));
    }

    #[test]
    fn default_steps_rejects_timesteps_that_are_not_finite_and_positive() {
        assert!(default_steps(0.0).is_err());
        assert!(default_steps(-0.001).is_err());
        assert!(default_steps(f64::NAN).is_err());
        assert!(default_steps(f64::INFINITY).is_err());
    }

    #[test]
    fn default_steps_rejects_a_count_above_the_cap_instead_of_saturating() {
        assert!(default_steps(1e-7).is_err());
        assert!(default_steps(1e-12).is_err());
        assert!(default_steps(1e-300).is_err());
    }

    #[test]
    fn validate_dt_rejects_a_timestep_that_rounds_to_zero_nanoseconds() {
        assert!(validate_dt(4e-10).is_err());
        assert!(validate_dt(1e-9).is_ok());
    }

    #[test]
    fn validate_steps_rejects_zero_and_counts_above_the_cap() {
        assert!(validate_steps(0).is_err());
        assert_eq!(validate_steps(MAX_STEPS), Ok(MAX_STEPS));
        assert!(validate_steps(MAX_STEPS + 1).is_err());
    }

    #[test]
    fn qualify_and_multibody_refuse_invalid_timing_before_simulating() {
        assert_eq!(qualify(0, 0.001), EXIT_USAGE);
        assert_eq!(qualify(2_000, -1.0), EXIT_USAGE);
        assert_eq!(multibody(0, 0.0001, true, false), EXIT_USAGE);
        assert_eq!(multibody(200, f64::NAN, false, false), EXIT_USAGE);
    }

    fn frame_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("robot-cli-sim-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn out_on_a_fixed_base_is_a_usage_error_and_creates_nothing() {
        let dir = frame_dir("fixed-base");
        assert_eq!(
            multibody_to(200, 0.0001, false, false, Some(&dir)),
            EXIT_USAGE
        );
        assert!(!dir.exists());
    }

    #[test]
    fn multibody_refuses_out_of_range_time_before_creating_dir() {
        let dir = frame_dir("too-much-time");
        // 1e16 ns per step * 2 steps exceeds the 2^53 ns timestamp limit.
        assert_eq!(multibody_to(2, 1e7, true, false, Some(&dir)), EXIT_USAGE);
        assert!(!dir.exists());
    }

    #[test]
    fn out_over_the_frame_cap_is_a_usage_error_before_creating_dir() {
        let dir = frame_dir("over-frame-cap");
        assert_eq!(
            multibody_to(1_000_000, 0.0001, true, false, Some(&dir)),
            EXIT_USAGE
        );
        assert!(!dir.exists());
    }

    #[test]
    fn an_empty_out_path_is_a_usage_error_and_writes_nothing() {
        assert_eq!(
            multibody_to(200, 0.0001, true, false, Some(Path::new(""))),
            EXIT_USAGE
        );
    }

    #[test]
    fn out_writes_one_frame_per_step_and_reads_them_back_even_when_inconclusive() {
        let dir = frame_dir("one-per-step");
        // A 200-step floating run is shorter than the qualification duration,
        // so it reports INCONCLUSIVE, but the frames are still written.
        assert_eq!(
            multibody_to(200, 0.0001, true, false, Some(&dir)),
            EXIT_INCONCLUSIVE
        );
        let log = robot_viewer::csv::read_file(&dir.join(pose::CSV_FILE)).unwrap();
        assert_eq!(log.frames.len(), 200);
        assert_eq!(log.frames.last().unwrap().step, 200);
        assert_eq!(log.frames.last().unwrap().timestamp.nanos(), 200 * 100_000);
        assert_eq!(
            std::fs::read_dir(dir.join(pose::SVG_DIR)).unwrap().count(),
            200
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_repeated_run_with_the_same_settings_is_byte_identical() {
        let a = frame_dir("repeat-a");
        let b = frame_dir("repeat-b");
        multibody_to(200, 0.0001, true, false, Some(&a));
        multibody_to(200, 0.0001, true, false, Some(&b));
        for file in [pose::CSV_FILE, pose::JSONL_FILE] {
            assert_eq!(
                std::fs::read(a.join(file)).unwrap(),
                std::fs::read(b.join(file)).unwrap(),
                "{file} differs between identical runs"
            );
        }
        let _ = std::fs::remove_dir_all(&a);
        let _ = std::fs::remove_dir_all(&b);
    }

    /// The run record a test supplies, standing in for what an operator types.
    /// Nothing here is discovered: that is the point (SPECS.md §13).
    fn run_record<'a>(run_id: &'a str, source_revision: Option<&'a str>) -> RunRecord<'a> {
        RunRecord {
            run_id,
            source_revision,
            toolchain: "rustc 1.99.1 (58cf8f9c3 2026-10-13)",
            host: "x86_64-unknown-linux-gnu",
            environment_lock: "devenv.lock nixpkgs rev 6af962f6",
            dependency_lock: "sha256:6ef1bed8 (Cargo.lock)",
        }
    }

    fn read_manifest(dir: &Path) -> robot_artifacts::manifest::ArtifactManifest {
        let text = std::fs::read_to_string(dir.join(RUN_MANIFEST_FILE)).unwrap();
        ArtifactManifest::from_toml(&text).unwrap()
    }

    #[test]
    fn a_fidelity_run_writes_a_manifest_naming_the_report_it_records() {
        let dir = frame_dir("fidelity-manifest");
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(
            fidelity(Some(&dir), Some(&run_record("run-fidelity-1", None))),
            0
        );

        let manifest = read_manifest(&dir);
        let report_bytes = std::fs::read(dir.join(robot_sim::fidelity::REPORT_FILE)).unwrap();
        assert_eq!(manifest.schema_version, MANIFEST_SCHEMA_VERSION);
        assert_eq!(manifest.kind, ArtifactKind::EvaluationReport);
        assert_eq!(manifest.content, ContentId::of(&report_bytes));
        assert_eq!(manifest.bytes, report_bytes.len() as u64);
        // Derived from the report's own constant, not written out: the fidelity
        // schema moved twice on 2026-11-29 (v8 to v9 to v10), and the claim here
        // is that the manifest records *the report's* schema, not that the
        // report is at any particular one.
        assert_eq!(
            manifest.content_schema_version,
            SchemaVersion::new(
                u16::try_from(robot_sim::fidelity::SCHEMA_VERSION).unwrap(),
                0
            )
        );
        assert_eq!(manifest.lineage.run_id, "run-fidelity-1");
        assert!(manifest.lineage.inputs.is_empty());
        assert_eq!(manifest.lineage.config, None);
        assert_eq!(
            manifest.environment.toolchain,
            "rustc 1.99.1 (58cf8f9c3 2026-10-13)"
        );
        assert_eq!(manifest.environment.host, "x86_64-unknown-linux-gnu");
        assert_eq!(
            manifest.environment.environment_lock,
            "devenv.lock nixpkgs rev 6af962f6"
        );
        assert_eq!(
            manifest.environment.dependency_lock,
            "sha256:6ef1bed8 (Cargo.lock)"
        );
        // The battery passed, so the report licenses simulation claims inside
        // the analytic subset it names, and nothing more.
        assert_eq!(manifest.evidence, EvidenceState::ReproducedInSim);
        // Read back from the file, so an annotation key the TOML subset cannot
        // round-trip fails here rather than vanishing quietly.
        assert_eq!(
            manifest.annotations,
            vec![
                (
                    "robot-sim-battery".to_owned(),
                    robot_sim::fidelity::BATTERY.to_owned()
                ),
                (
                    "robot-sim-scope".to_owned(),
                    robot_sim::fidelity::SCOPE.to_owned()
                ),
                ("robot-sim-tier-set".to_owned(), "declared".to_owned()),
                ("robot-sim-production-pass".to_owned(), "true".to_owned()),
            ]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_manifest_with_an_unwritable_annotation_key_leaves_the_directory_empty() {
        // Nothing an operator types can reach this: every annotation key this
        // command writes is a literal in `write_run_manifest`. The guard is
        // therefore exercised at the function that writes, and what it
        // guarantees is the absence of a file — a manifest `from_toml` would
        // refuse must never be published beside the report (SPECS.md §13).
        // The caller reports the `Err` as `EXIT_FAILURE`, which is what the
        // run-manifest arm of `fidelity` does for every message from here.
        let dir = frame_dir("fidelity-manifest-unwritable");
        std::fs::create_dir_all(&dir).unwrap();
        let mut manifest = ArtifactManifest {
            schema_version: MANIFEST_SCHEMA_VERSION,
            kind: ArtifactKind::EvaluationReport,
            content: ContentId::of(b"report bytes"),
            bytes: 12,
            content_schema_version: SchemaVersion::new(1, 0),
            lineage: Lineage {
                inputs: Vec::new(),
                config: None,
                run_id: "run-unwritable".to_owned(),
                held_out: Vec::new(),
            },
            environment: Environment {
                source_revision: SourceRevision::determined("git:b4fe9bc").unwrap(),
                environment_lock: "devenv.lock nixpkgs rev 6af962f6".to_owned(),
                toolchain: "rustc 1.99.1 (58cf8f9c3 2026-10-13)".to_owned(),
                host: "x86_64-unknown-linux-gnu".to_owned(),
                dependency_lock: "sha256:6ef1bed8 (Cargo.lock)".to_owned(),
            },
            evidence: EvidenceState::ReproducedInSim,
            annotations: vec![("robot-sim.battery".to_owned(), "analytic".to_owned())],
        };
        // The message is the library's refusal by variant, not a sentence this
        // command invented, so the key it names is the key that was refused.
        assert_eq!(
            write_verified_manifest(&dir, &manifest),
            Err(format!(
                "run manifest cannot be written: {}",
                robot_artifacts::manifest::ManifestError::UnwritableAnnotationKey {
                    key: "robot-sim.battery".to_owned()
                }
            ))
        );
        assert!(
            !dir.join(RUN_MANIFEST_FILE).exists(),
            "a manifest that cannot be read back leaves no file behind"
        );

        // And the hyphen namespacing this command does use is admissible: the
        // same manifest writes once the dot is a hyphen.
        manifest.annotations = vec![("robot-sim-battery".to_owned(), "analytic".to_owned())];
        assert_eq!(
            write_verified_manifest(&dir, &manifest),
            Ok(dir.join(RUN_MANIFEST_FILE))
        );
        assert!(dir.join(RUN_MANIFEST_FILE).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_run_with_no_revision_records_the_absence_and_its_reason() {
        let dir = frame_dir("fidelity-manifest-no-revision");
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(
            fidelity(Some(&dir), Some(&run_record("run-fidelity-2", None))),
            0
        );

        let manifest = read_manifest(&dir);
        // The exact state, not merely a non-empty field: a reader of this
        // manifest can conclude the run is not reproducible from its revision,
        // and why, and that promotion will refuse it.
        assert_eq!(
            manifest.environment.source_revision,
            SourceRevision::not_recorded(NO_REVISION_SUPPLIED).unwrap()
        );
        assert_eq!(manifest.environment.source_revision.state(), "not-recorded");
        assert_eq!(
            manifest.environment.unnamed_field(),
            Some("source_revision")
        );
        let text = std::fs::read_to_string(dir.join(RUN_MANIFEST_FILE)).unwrap();
        assert!(
            !text.contains("source_revision = "),
            "no key may hold a placeholder revision:\n{text}"
        );
        let mut ledger = robot_artifacts::manifest::PromotionLedger::new();
        assert!(ledger
            .promote(
                &manifest,
                manifest.manifest_id().unwrap(),
                None,
                true,
                EvidenceState::ReproducedInSim,
                "attempt",
            )
            .is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_supplied_revision_is_recorded_as_determined_and_names_the_environment() {
        let dir = frame_dir("fidelity-manifest-revision");
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(
            fidelity(
                Some(&dir),
                Some(&run_record("run-fidelity-3", Some("git:b4fe9bc")))
            ),
            0
        );

        let manifest = read_manifest(&dir);
        assert_eq!(
            manifest.environment.source_revision,
            SourceRevision::Determined("git:b4fe9bc".to_owned())
        );
        assert!(manifest.environment.is_named());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_unknown_placeholder_is_refused_before_the_battery_runs() {
        let dir = frame_dir("fidelity-manifest-placeholder");
        std::fs::create_dir_all(&dir).unwrap();
        for text in ["unknown", "UNKNOWN", "  "] {
            assert_eq!(
                fidelity(Some(&dir), Some(&run_record("run-fidelity-4", Some(text)))),
                EXIT_USAGE,
                "{text:?} is not a revision"
            );
        }
        // Refused before the run, so neither the report nor the manifest exists.
        assert!(!dir.join(robot_sim::fidelity::REPORT_FILE).exists());
        assert!(!dir.join(RUN_MANIFEST_FILE).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_run_record_without_an_output_directory_is_a_usage_error() {
        assert_eq!(
            fidelity(None, Some(&run_record("run-fidelity-5", None))),
            EXIT_USAGE
        );
    }

    #[test]
    fn repeating_a_run_rewrites_the_same_manifest_and_a_changed_one_is_refused() {
        let dir = frame_dir("fidelity-manifest-immutable");
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(
            fidelity(Some(&dir), Some(&run_record("run-fidelity-6", None))),
            0
        );
        let first = std::fs::read(dir.join(RUN_MANIFEST_FILE)).unwrap();
        // The same run record writes the same bytes.
        assert_eq!(
            fidelity(Some(&dir), Some(&run_record("run-fidelity-6", None))),
            0
        );
        assert_eq!(std::fs::read(dir.join(RUN_MANIFEST_FILE)).unwrap(), first);
        // A different run record at the same path is refused, not overwritten:
        // the manifest records which run produced the report beside it.
        assert_eq!(
            fidelity(Some(&dir), Some(&run_record("run-fidelity-7", None))),
            EXIT_FAILURE
        );
        assert_eq!(std::fs::read(dir.join(RUN_MANIFEST_FILE)).unwrap(), first);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_unwritable_out_directory_fails_before_any_step() {
        let blocker = frame_dir("blocker");
        std::fs::create_dir_all(&blocker).unwrap();
        let file_in_the_way = blocker.join("not-a-dir");
        std::fs::write(&file_in_the_way, b"x").unwrap();
        assert_eq!(
            multibody_to(200, 0.0001, true, false, Some(&file_in_the_way.join("out"))),
            EXIT_FAILURE
        );
        assert!(!file_in_the_way.join("out").exists());
        let _ = std::fs::remove_dir_all(&blocker);
    }
}
