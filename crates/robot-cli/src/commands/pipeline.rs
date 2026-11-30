//! The PLAN.md §4 commands built on the motion, evaluation, adaptation,
//! learning and viewer crates:
//!
//! - `robot data import <source> --store <dir> [--license <id>] [--training]`
//! - `robot motion retarget <bvh> --map <file> [--robot g1|g1-usd] --out <csv>`
//! - `robot motion validate <bvh> --reference <csv> --map <file> [--robot ...]`
//! - `robot eval run --profile <toml> --results <csv>`
//! - `robot adapt identify <csv> [--dead-band <rad/s>]`
//! - `robot train [--iterations N] [--seed S] --out <dir>`
//! - `robot replay <run-dir>`
//!
//! Every one reports what it did and exits 0, or names what failed and
//! exits with the code the refusal's kind carries: [`EXIT_USAGE`] for a
//! malformed invocation (a missing argument, a flag value this build has no
//! meaning for) and [`EXIT_FAILURE`] for a well-formed invocation that ran
//! and found a real problem in the data, the file system or the verdict.
//! [`Refusal`] is where the two are told apart, once, so a reader of a call
//! site sees which one it is. Thresholds the commands need and the user does
//! not give are printed with their values, never applied silently, and an
//! optional numeric flag the operator *did* give is either understood or
//! refused by name — never replaced by its default (see [`numeric_flag`]).

use std::fmt::Write as _;
use std::path::Path;

use motion_io::import::{import, inspect_imported, UpAxis};
use motion_process::condition::{convert_axes, AxisConversion};
use motion_process::contact::{estimate_contacts, estimate_ground_plane, ContactConfig, FootSite};
use motion_retarget::retarget::retarget;
use motion_validate::contact::ContactTolerances;
use motion_validate::package::{manifest, reference_id, CurationEntry};
use motion_validate::report::AcceptanceThresholds;
use motion_validate::validate::{validate, ValidationConfig};
use robot_artifacts::store::{BlobStore, StoreQuota};
use robot_model::profile::RobotProfile;
use robot_types::frames::{FrameId, Quat, Transform, Vec3};
use robot_types::motion::{
    Channel, HumanSkeleton, JointValue, MotionFrame, MotionRecord, RobotReference, SourceLicense,
    Validity,
};
use robot_types::time::{Duration, Timestamp};

use super::{EXIT_FAILURE, EXIT_USAGE};

/// A refusal carrying the exit code the crate's discipline gives it.
///
/// The two kinds are the distinction `super::EXIT_USAGE` and
/// [`EXIT_FAILURE`] are documented to make: was the *invocation* wrong, or
/// was the invocation right and the thing it was pointed at wrong? Every
/// refusal in this module is built through one of the two constructors, so
/// the code cannot be chosen by accident at the call site.
#[derive(Debug)]
struct Refusal {
    /// The process exit code: [`EXIT_USAGE`] or [`EXIT_FAILURE`].
    code: i32,
    /// What was wrong, named, as it is printed.
    message: String,
}

impl Refusal {
    /// A malformed invocation: a required argument missing, or a flag value
    /// this build has no defined meaning for. Exits [`EXIT_USAGE`].
    fn usage(message: impl std::fmt::Display) -> Self {
        Self {
            code: EXIT_USAGE,
            message: message.to_string(),
        }
    }

    /// A well-formed invocation whose data, file system or verdict is the
    /// problem. Exits [`EXIT_FAILURE`].
    fn problem(message: impl std::fmt::Display) -> Self {
        Self {
            code: EXIT_FAILURE,
            message: message.to_string(),
        }
    }
}

fn fail(refusal: Refusal) -> i32 {
    eprintln!("error: {}", refusal.message);
    refusal.code
}

/// A string-valued flag's value: `Ok(None)` when the flag is absent,
/// `Ok(Some(v))` when it was typed with a value, and `Err` when it was typed
/// with none.
///
/// The three states and the wording are [`crate::parse_flag`]'s contract,
/// here for the flags whose value this module borrows as a `&str` rather
/// than parses. Collapsing the third state into the first is what let
/// `--out` with no value read as an absent output and `--robot` with no
/// value silently pick the G1: a flag the operator typed and left empty is
/// a malformed invocation, never an absent flag and never a default.
fn flag<'a>(args: &'a [String], name: &str) -> Result<Option<&'a str>, Refusal> {
    let Some(index) = args.iter().position(|a| a == name) else {
        return Ok(None);
    };
    let Some(raw) = args.get(index + 1) else {
        return Err(Refusal::usage(format!("{name} needs a value")));
    };
    Ok(Some(raw.as_str()))
}

/// An optional numeric flag's value, or `default` when the flag is absent.
///
/// The parse is `main.rs`'s [`crate::parse_flag`], which already draws the
/// line this module needs: an absent flag legitimately takes the documented
/// default, while a flag the operator *did* type whose value is missing or
/// unparsable is a malformed invocation, "never a silent default". Reporting
/// it as [`Refusal::usage`] is what keeps the default from standing in for a
/// value that was asked for and not understood — `--iterations foo` used to
/// run a different training job than the one requested and report success.
fn numeric_flag<T: std::str::FromStr>(
    args: &[String],
    name: &str,
    default: T,
) -> Result<T, Refusal> {
    crate::parse_flag(args, name)
        .map(|value| value.unwrap_or(default))
        .map_err(Refusal::usage)
}

/// [`crate::refuse_unknown_flags`] in this module's error vocabulary: an
/// argument shaped like a flag that the command reads no meaning from is a
/// malformed invocation, never an argument to drop.
///
/// Each command names its own flags here because [`flag`] and
/// [`numeric_flag`] find a flag by equality and so cannot tell an absent flag
/// from a misspelled one or from one fused to its value in a single argv word
/// (`"--iterations 200"`). The check runs before anything is read, stored or
/// written, like the valueless-flag refusals it sits beside.
fn known_flags(args: &[String], valued: &[&str], boolean: &[&str]) -> Result<(), Refusal> {
    crate::refuse_unknown_flags(args, valued, boolean).map_err(Refusal::usage)
}

/// The flags of the two paths that share [`prepare`]: `motion retarget` and
/// `motion validate --reference`. `--out` is the retargeted CSV and
/// `--reference` the one to validate against, so each path lists its own and
/// they share the rest.
const PREPARE_FLAGS: [&str; 4] = ["--map", "--robot", "--unit", "--up"];

/// What `--training` puts behind a stored `training_permitted = true`:
/// the operator's word, and nothing else.
///
/// SPECS.md Section 8.1 requires "commercial/training permissions, and
/// redistribution rules" to be *confirmed* before ingestion, and its
/// license-checked corpus register is not something this build can consult
/// — open question C-07 ("Which corpora are licensed for our training and
/// redistribution?") is unresolved, and its interim position is that no
/// corpus is assumed usable. So the flag cannot produce a verified
/// permission. It records an assertion, labelled as one in the licence's
/// Section 7.5 `source_reference` field ("where the terms were read from"),
/// so a later reader can tell an operator's claim from an audit. Resolving
/// C-07 is what would add a third, register-verified state here.
const TRAINING_ASSERTED: &str = "operator-asserted: --training on the robot data import command \
     line; no corpus register consulted and no licence audited (C-07 open)";

/// The licence a stored or parsed record carries: `--license <id>` when it
/// is given, a path-derived identifier when it is absent.
///
/// `--training` is a boolean flag — present or absent, never a value — so it
/// is read by presence and is not affected by [`flag`]'s three states. The
/// identifier is: `--license` with nothing after it would otherwise have
/// stored the path-derived identifier under an operator who named one.
fn license(args: &[String], source: &Path) -> Result<SourceLicense, Refusal> {
    let id = flag(args, "--license")?
        .map_or_else(|| format!("cli-import:{}", source.display()), str::to_owned);
    let mut l = SourceLicense::unaudited(id);
    if args.iter().any(|a| a == "--training") {
        l.training_permitted = true;
        l.source_reference = TRAINING_ASSERTED.to_owned();
    }
    Ok(l)
}

/// The profile named by `--robot`, defaulting to the G1.
///
/// A `--robot` value this build has no fixture for is a malformed
/// invocation; a fixture that exists and fails to load is a real problem in
/// the vendored model, not in the command line.
fn robot(args: &[String]) -> Result<RobotProfile, Refusal> {
    match flag(args, "--robot")?.unwrap_or("g1") {
        "g1" => robot_model::fixtures::unitree_g1_29dof().map_err(Refusal::problem),
        "g1-usd" => robot_model::fixtures::unitree_g1_29dof_usd().map_err(Refusal::problem),
        other => Err(Refusal::usage(format!(
            "unknown robot {other:?}; known: g1, g1-usd"
        ))),
    }
}

/// `robot data import`.
pub fn data_import(source: &Path, args: &[String]) -> i32 {
    if let Err(e) = known_flags(args, &["--store", "--license"], &["--training"]) {
        return fail(e);
    }
    let store_dir = match flag(args, "--store") {
        Ok(Some(dir)) => dir,
        Ok(None) => return fail(Refusal::usage("data import needs --store <dir>")),
        Err(e) => return fail(e),
    };
    // The licence is resolved before anything is read or opened: `--license`
    // with no value after it is a malformed invocation, and the store must
    // not have been touched when it is refused.
    let license = match license(args, source) {
        Ok(l) => l,
        Err(e) => return fail(e),
    };
    let bytes = match std::fs::read(source) {
        Ok(b) => b,
        Err(e) => {
            return fail(Refusal::problem(format!(
                "cannot read {}: {e}",
                source.display()
            )))
        }
    };
    let store = match BlobStore::open(store_dir, StoreQuota::default()) {
        Ok(s) => s,
        Err(e) => {
            return fail(Refusal::problem(format!(
                "cannot open store {store_dir}: {e}"
            )))
        }
    };
    let terms = license.source_reference.clone();
    match import(&store, &bytes, license) {
        Ok((id, imported)) => {
            let i = inspect_imported(&imported);
            println!("{}: stored original as {id}", source.display());
            println!("  frames:          {}", i.frames);
            println!("  channels:        {}", i.channels);
            println!(
                "  rate:            {}",
                i.rate.map_or("undefined".into(), |r| format!("{r:.3} Hz"))
            );
            println!("  valid fraction:  {:.4}", i.valid_fraction);
            println!(
                "  licence:         {} (training {})",
                i.license,
                if i.training_permitted {
                    "permitted"
                } else {
                    "not permitted"
                }
            );
            // The permission and what stands behind it are printed from the
            // same licence that was stored, so the line cannot claim an
            // audit the record does not carry (SPECS.md Section 7.5).
            println!("  terms read from: {terms}");
            println!("  up axis (guess): {:?}", i.up_axis_guess);
            println!(
                "  unit (guess):    {}",
                i.length_unit_guess.unwrap_or("unknown")
            );
            0
        }
        Err(e) => fail(Refusal::problem(e)),
    }
}

fn load_bvh(path: &Path, args: &[String]) -> Result<MotionRecord<HumanSkeleton>, Refusal> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| Refusal::problem(format!("cannot read {}: {e}", path.display())))?;
    let hash = robot_artifacts::hash::ContentId::of(text.as_bytes()).to_string();
    let mut r = motion_io::bvh::parse(&text, &hash, license(args, path)?)
        .map_err(|e| Refusal::problem(e.to_string()))?;
    let i = motion_io::import::inspect(&r);
    let stated_unit = flag(args, "--unit")?;
    let scale = match stated_unit.or(i.length_unit_guess) {
        Some("m") => 1.0,
        Some("mm") => 0.001,
        Some("cm") => 0.01,
        other => {
            // Two refusals share one message because they share one cause
            // — nothing names a scale — but not one code: a `--unit` the
            // operator stated and this build has no scale for is a
            // malformed invocation, while an absent flag over a file the
            // importer could not guess from is the file's problem.
            let message = format!("cannot tell the length unit ({other:?}); pass --unit m|cm|mm");
            return Err(if stated_unit.is_some() {
                Refusal::usage(message)
            } else {
                Refusal::problem(message)
            });
        }
    };
    let (up, origin) = resolve_up(flag(args, "--up")?, i.up_axis_guess)?;
    let conversion = up.conversion().with_scale(scale);
    eprintln!("{}", conversion_note(up, origin, &conversion));
    convert_axes(&mut r, conversion).map_err(Refusal::problem)?;
    Ok(r)
}

/// An up axis this command has a defined conversion from.
///
/// [`UpAxis`] also has an `X` variant, which [`resolve_up`] refuses rather
/// than maps, so a value of this type cannot name an axis whose conversion
/// to the canonical world would have to be invented.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SourceUp {
    /// BVH's usual convention.
    Y,
    /// Already the canonical Z-up of ADR 0022.
    Z,
}

impl SourceUp {
    /// The conversion to ADR 0022's canonical Z-up right-handed world.
    fn conversion(self) -> AxisConversion {
        match self {
            Self::Y => AxisConversion::y_up_to_z_up(),
            Self::Z => AxisConversion {
                basis: Quat::IDENTITY,
                scale: 1.0,
                name: "z_up_identity",
            },
        }
    }

    /// What [`Self::conversion`] does to the axes, in words. Written next to
    /// the conversion it describes so the printed note and the applied
    /// transform cannot drift apart.
    const fn rotation_claim(self) -> &'static str {
        match self {
            Self::Y => "a +90 degree rotation about x, taking +y to +z",
            Self::Z => "no rotation; the source is already z-up",
        }
    }

    const fn axis_name(self) -> &'static str {
        match self {
            Self::Y => "y",
            Self::Z => "z",
        }
    }
}

/// Where the up axis came from.
///
/// `motion_io::import::inspect` labels `up_axis_guess` a heuristic, and BVH
/// declares neither an up axis nor a length unit, so a guess is reported as
/// a guess. SPECS.md Section 8.2 item 1 asks for coordinate conventions to
/// be *inspected*; item 3 converts them. Stating which of the two produced
/// the axis is the difference between a reported guess and a silent one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum UpOrigin {
    /// `--up` said so.
    Stated,
    /// `motion-io`'s heuristic read it off the figure's translations.
    Guessed,
    /// The heuristic had nothing to judge from, so BVH's usual Y-up stands
    /// in, and says so.
    AssumedBvhDefault,
}

impl UpOrigin {
    const fn describe(self) -> &'static str {
        match self {
            Self::Stated => "stated with --up",
            Self::Guessed => "guessed by motion-io's heuristic, not declared by the file",
            Self::AssumedBvhDefault => "nothing to guess from; assuming BVH's usual y-up",
        }
    }
}

/// Resolves the source's up axis from `--up`, else from the importer's
/// labelled guess.
///
/// A guessed `x` is refused by name instead of being mapped: the rotation
/// taking +x to the canonical +z (ADR 0022) leaves the roll about the new
/// up axis undetermined, and no X-up source convention fixes it the way
/// BVH's documented Y-up fixes `y_up_to_z_up`. Choosing one would silently
/// rotate the figure's facing direction. A guess of `x` is also the shape
/// the heuristic takes when it has read a figure *translating* along x
/// rather than standing along it.
fn resolve_up(
    stated: Option<&str>,
    guess: Option<UpAxis>,
) -> Result<(SourceUp, UpOrigin), Refusal> {
    match stated {
        Some("y") => Ok((SourceUp::Y, UpOrigin::Stated)),
        Some("z") => Ok((SourceUp::Z, UpOrigin::Stated)),
        // A `--up` value that is not an axis this build converts from is a
        // malformed invocation: the operator typed it, nothing was read.
        Some(o) => Err(Refusal::usage(format!("--up must be y or z, not {o:?}"))),
        None => match guess {
            Some(UpAxis::Y) => Ok((SourceUp::Y, UpOrigin::Guessed)),
            Some(UpAxis::Z) => Ok((SourceUp::Z, UpOrigin::Guessed)),
            // The guessed-x refusal is the other kind: the invocation is
            // well-formed and the problem is in the data, so it is a real
            // problem found, not a usage error.
            Some(UpAxis::X) => Err(Refusal::problem(
                "the up axis was guessed as x, and there is no x-up \
                 conversion: the rotation taking +x to the canonical +z leaves the roll about it \
                 undetermined, so applying one would invent the figure's facing direction. The \
                 guess is a heuristic, not a declaration; state the axis with --up y|z",
            )),
            None => Ok((SourceUp::Y, UpOrigin::AssumedBvhDefault)),
        },
    }
}

/// The one line printed about the conversion, built from the conversion
/// that is about to be applied rather than from the axis that was asked
/// for. SPECS.md Section 8.2 item 3 ("correct axes/units") is announced
/// here with its real transform, scale and the provenance name
/// `convert_axes` will record.
fn conversion_note(up: SourceUp, origin: UpOrigin, conversion: &AxisConversion) -> String {
    format!(
        "note: {}-up source ({}): applying {} ({}) and {} m per source unit, to the canonical \
         z-up metre world (ADR 0022)",
        up.axis_name(),
        origin.describe(),
        conversion.name,
        up.rotation_claim(),
        conversion.scale
    )
}

fn label_contacts(
    record: &mut MotionRecord<HumanSkeleton>,
    config: &motion_retarget::retarget::RetargetConfig,
) -> Result<(), Refusal> {
    if config.map.feet.is_empty() {
        return Ok(());
    }
    let feet: Vec<usize> = config.map.feet.iter().map(|f| f.human).collect();
    let plane =
        estimate_ground_plane(record, &feet, Vec3::unit_z(), 0.15).map_err(Refusal::problem)?;
    let contact = ContactConfig {
        height_threshold: 0.06,
        height_scale: 0.01,
        speed_threshold: 0.3,
        speed_scale: 0.05,
        enter: 0.6,
        exit: 0.4,
        min_duration: Duration::from_millis(60),
    };
    eprintln!(
        "note: contact model (unvalidated defaults): sole height < 0.06 m, foot speed < 0.3 m/s; ground plane residual {:.4} m",
        plane.residual_std
    );
    let sites: Vec<FootSite> = config
        .map
        .feet
        .iter()
        .map(|f| FootSite {
            channel: f.human,
            site: f.site,
            sole_offset: 0.0,
        })
        .collect();
    estimate_contacts(record, &plane, &sites, &contact).map_err(Refusal::problem)?;
    Ok(())
}

fn prepare(
    source: &Path,
    args: &[String],
) -> Result<
    (
        MotionRecord<HumanSkeleton>,
        RobotProfile,
        motion_retarget::retarget::RetargetConfig,
    ),
    Refusal,
> {
    let Some(map) = flag(args, "--map")? else {
        return Err(Refusal::usage("needs --map <retarget-map/1 file>"));
    };
    let profile = robot(args)?;
    let mut human = load_bvh(source, args)?;
    let map_text = std::fs::read_to_string(map)
        .map_err(|e| Refusal::problem(format!("cannot read {map}: {e}")))?;
    let config =
        motion_retarget::config::parse(&map_text, &human, &profile).map_err(Refusal::problem)?;
    label_contacts(&mut human, &config)?;
    Ok((human, profile, config))
}

/// `robot motion retarget`.
pub fn motion_retarget(source: &Path, args: &[String]) -> i32 {
    let mut valued = vec!["--out"];
    valued.extend(PREPARE_FLAGS);
    if let Err(e) = known_flags(args, &valued, &[]) {
        return fail(e);
    }
    let out = match flag(args, "--out") {
        Ok(Some(out)) => out,
        Ok(None) => return fail(Refusal::usage("motion retarget needs --out <csv>")),
        Err(e) => return fail(e),
    };
    let (human, profile, config) = match prepare(source, args) {
        Ok(x) => x,
        Err(e) => return fail(e),
    };
    let result = match retarget(&human, &profile, &config) {
        Ok(r) => r,
        Err(e) => return fail(Refusal::problem(e)),
    };
    if let Err(e) = std::fs::write(out, write_reference_csv(&result.reference)) {
        return fail(Refusal::problem(format!("cannot write {out}: {e}")));
    }
    let worst = result
        .frames
        .iter()
        .map(|f| f.max_position_error)
        .fold(0.0, f64::max);
    let slip = result
        .frames
        .iter()
        .flat_map(|f| f.planted.iter().map(|p| p.1))
        .fold(0.0, f64::max);
    println!("{}: retargeted onto {}", source.display(), profile.name);
    println!("  frames:              {}", result.reference.frame_count());
    println!("  reference id:        {}", reference_id(&result.reference));
    println!("  worst task error:    {worst:.4} m");
    println!("  worst planted slip:  {slip:.4} m");
    println!(
        "  unfinished frames:   {}",
        result.unfinished_frames().len()
    );
    println!("  velocity excess:     {}", result.velocity_excess.len());
    println!("  written:             {out}");
    0
}

/// The `robot-reference/1` CSV: a header line naming the profile and the
/// joints, then one row per frame of `t_ns, px, py, pz, qw, qx, qy, qz,
/// joints...` at full `f64` precision.
#[must_use]
pub fn write_reference_csv(r: &MotionRecord<RobotReference>) -> String {
    let mut s = format!("# robot-reference/1 {}\n", r.skeleton_hash);
    let names: Vec<String> = r.channels.iter().map(|c| c.name.to_string()).collect();
    let _ = writeln!(s, "t_ns,px,py,pz,qw,qx,qy,qz,{}", names.join(","));
    for f in &r.frames {
        let (t, q) = (f.root.translation, f.root.rotation);
        let mut row = vec![
            f.timestamp.nanos().to_string(),
            format!("{:e}", t.x),
            format!("{:e}", t.y),
            format!("{:e}", t.z),
            format!("{:e}", q.w),
            format!("{:e}", q.x),
            format!("{:e}", q.y),
            format!("{:e}", q.z),
        ];
        for v in &f.values {
            if let JointValue::Scalar { value, .. } = v {
                row.push(format!("{value:e}"));
            }
        }
        let _ = writeln!(s, "{}", row.join(","));
    }
    s
}

/// Reads a `robot-reference/1` CSV against `profile`'s joints.
pub fn read_reference_csv(
    text: &str,
    profile: &RobotProfile,
    source: &MotionRecord<HumanSkeleton>,
) -> Result<MotionRecord<RobotReference>, String> {
    let mut lines = text.lines();
    let head = lines.next().ok_or("empty reference")?;
    let skeleton = head
        .strip_prefix("# robot-reference/1 ")
        .ok_or("not a robot-reference/1 file")?
        .to_owned();
    let cols: Vec<&str> = lines.next().ok_or("no column line")?.split(',').collect();
    let joints: Vec<_> = profile.actuated_joints().collect();
    if cols.len() != 8 + joints.len()
        || cols[8..]
            .iter()
            .zip(&joints)
            .any(|(c, j)| *c != j.name.as_str())
    {
        return Err("reference columns do not match the robot's joints".into());
    }
    let mut frames = Vec::new();
    for (k, line) in lines.enumerate() {
        let v: Vec<f64> = line
            .split(',')
            .map(|x| {
                x.trim()
                    .parse()
                    .map_err(|_| format!("row {k}: bad number {x:?}"))
            })
            .collect::<Result<_, _>>()?;
        if v.len() != cols.len() {
            return Err(format!(
                "row {k}: {} values, expected {}",
                v.len(),
                cols.len()
            ));
        }
        frames.push(MotionFrame {
            timestamp: Timestamp::sampling(v[0] as i64, source.clock),
            root: Transform::new(
                FrameId::WORLD,
                source.reference_frame,
                Quat {
                    w: v[4],
                    x: v[5],
                    y: v[6],
                    z: v[7],
                }
                .normalized(),
                Vec3::new(v[1], v[2], v[3]),
            ),
            values: v[8..]
                .iter()
                .map(|x| JointValue::Scalar {
                    value: *x,
                    unit: "rad",
                })
                .collect(),
            validity: vec![Validity::Valid; joints.len()],
            contacts: source
                .frames
                .get(k)
                .map(|f| f.contacts.clone())
                .unwrap_or_default(),
        });
    }
    let channels = joints
        .iter()
        .map(|j| Channel {
            name: j.name.clone(),
            parent: None,
            offset: Vec3::ZERO,
        })
        .collect();
    MotionRecord::new(
        RobotReference,
        source.source_hash.clone(),
        source.source_license.clone(),
        source.session_id.clone(),
        skeleton,
        source.reference_frame,
        source.clock,
        channels,
        frames,
    )
    .map_err(|e| e.to_string())
}

/// `robot motion validate <bvh> --reference <csv> --map <file>`.
pub fn motion_validate_reference(source: &Path, args: &[String]) -> i32 {
    let mut valued = vec!["--reference"];
    valued.extend(PREPARE_FLAGS);
    if let Err(e) = known_flags(args, &valued, &[]) {
        return fail(e);
    }
    let reference_path = match flag(args, "--reference") {
        Ok(Some(path)) => path,
        Ok(None) => return fail(Refusal::usage("needs --reference <csv>")),
        Err(e) => return fail(e),
    };
    let (human, profile, config) = match prepare(source, args) {
        Ok(x) => x,
        Err(e) => return fail(e),
    };
    let text = match std::fs::read_to_string(reference_path) {
        Ok(t) => t,
        Err(e) => {
            return fail(Refusal::problem(format!(
                "cannot read {reference_path}: {e}"
            )))
        }
    };
    let reference = match read_reference_csv(&text, &profile, &human) {
        Ok(r) => r,
        Err(e) => return fail(Refusal::problem(e)),
    };
    let vc = ValidationConfig {
        map: config.map.clone(),
        body_size: 1.3,
        contact: ContactTolerances {
            ground_height: 0.0,
            sole_height: 0.0,
            height_tolerance: 0.05,
            force_tolerance: 20.0,
            friction: 0.8,
            contact_confidence: config.contact_confidence,
        },
        moment_length: 0.1,
        tracking: None,
        feedforward: false,
    };
    let thresholds = AcceptanceThresholds {
        max_normalized_endpoint_error: 0.05,
        max_planted_foot_slip: 0.03,
        max_root_drift: 0.25,
        allow_limit_violations: false,
        allow_torque_violations: false,
        allow_contact_inconsistency: false,
        max_tracking_rms: 0.1,
        require_tracking: false,
        // CoP inside the support polygon whenever it is checkable; a foot
        // whose declared geometry cannot be projected reports rather than
        // rejects, since this command runs on arbitrary imported robots.
        min_cop_margin: 0.0,
        allow_unchecked_cop: true,
        // Acceleration and jerk bounds derived from the profile's own
        // declared effort limits, effective inertias and command latencies
        // (never invented numbers); a joint declaring no basis gets an
        // unbounded slot that never rejects.
        motion_limits: match motion_validate::dynamics::derived_motion_limits(&profile) {
            Ok(limits) => Some(limits),
            Err(e) => return fail(Refusal::problem(e)),
        },
    };
    eprintln!("note: thresholds (unvalidated defaults): endpoint 0.05 of 1.3 m body size, slip 0.03 m, drift 0.25 m, CoP margin 0 m where checkable, accel/jerk from the profile's declared envelopes");
    let report = match validate(&human, &reference, &profile, &vc) {
        Ok(r) => r,
        Err(e) => return fail(Refusal::problem(e)),
    };
    let verdict = report.evaluate(&thresholds);
    let entry = CurationEntry {
        reference: reference_id(&reference),
        source_hash: human.source_hash.clone(),
        session: human.session_id.clone(),
        verdict: verdict.clone(),
    };
    println!("{}", manifest(&[entry]));
    match verdict {
        motion_validate::report::Verdict::Accepted => 0,
        motion_validate::report::Verdict::Rejected(_) => EXIT_FAILURE,
    }
}

/// `robot eval run --profile <toml> --results <csv>`, the results CSV being
/// `seed,metric,value` rows.
pub fn eval_run(args: &[String]) -> i32 {
    if let Err(e) = known_flags(args, &["--profile", "--results"], &[]) {
        return fail(e);
    }
    let (profile_path, results_path) = match (flag(args, "--profile"), flag(args, "--results")) {
        (Ok(Some(profile)), Ok(Some(results))) => (profile, results),
        (Err(e), _) | (_, Err(e)) => return fail(e),
        _ => {
            return fail(Refusal::usage(
                "eval run needs --profile <toml> and --results <csv>",
            ))
        }
    };
    let read = |p: &str| std::fs::read_to_string(p).map_err(|e| format!("cannot read {p}: {e}"));
    let (profile_text, results_text) = match (read(profile_path), read(results_path)) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => return fail(Refusal::problem(e)),
    };
    let mut profile = match robot_eval::acceptance::AcceptanceProfile::from_toml(&profile_text) {
        Ok(p) => p,
        Err(e) => return fail(Refusal::problem(e)),
    };
    let mut results: Vec<robot_eval::evaluate::SeedResult> = Vec::new();
    for (k, line) in results_text
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty() && !l.starts_with('#'))
    {
        let f: Vec<&str> = line.split(',').map(str::trim).collect();
        let (Some(seed), Some(metric), Some(value)) = (
            f.first().and_then(|s| s.parse::<u64>().ok()),
            f.get(1),
            f.get(2).and_then(|v| v.parse::<f64>().ok()),
        ) else {
            return fail(Refusal::problem(format!(
                "results line {}: expected seed,metric,value",
                k + 1
            )));
        };
        match results.iter_mut().find(|r| r.seed == seed) {
            Some(r) => r.metrics.push(((*metric).to_owned(), value)),
            None => results.push(robot_eval::evaluate::SeedResult {
                seed,
                metrics: vec![((*metric).to_owned(), value)],
            }),
        }
    }
    let record = robot_eval::evaluate::evaluate(&mut profile, &results);
    println!(
        "profile {} v{} ({})",
        record.profile, record.version, record.profile_id
    );
    for o in &record.outcomes {
        let stats = o.stats.map_or("fewer than two seeds".to_owned(), |s| {
            format!(
                "mean {:.6} ± {:.6} (t95)",
                s.mean, s.t_confidence_95_halfwidth
            )
        });
        println!(
            "  {:<24} {:?} vs {} {:?}: {stats}",
            o.threshold.metric, o.outcome, o.threshold.threshold, o.threshold.direction
        );
    }
    if !record.missing_seeds.is_empty() {
        println!("  missing seeds: {:?}", record.missing_seeds);
    }
    if !record.unlisted_seeds.is_empty() {
        println!("  excluded unlisted seeds: {:?}", record.unlisted_seeds);
    }
    println!("  accepted: {}", record.accepted());
    if record.accepted() {
        0
    } else {
        EXIT_FAILURE
    }
}

/// The velocity dead band the fit excludes samples inside, in rad/s:
/// `--dead-band`, or the 0.05 the command prints next to its sample count.
fn dead_band(args: &[String]) -> Result<f64, Refusal> {
    numeric_flag(args, "--dead-band", 0.05)
}

/// The `t_s,position_rad,torque_nm` rows of an `adapt identify` CSV.
///
/// Blank and `#` lines are skipped; every other line is exactly three
/// numbers or the file is refused by line number. Every field is counted and
/// then parsed, in that order: dropping the unparsable fields
/// (`filter_map(|x| x.parse().ok())`) before the width check made the check
/// unfalsifiable from the right, so a row with a junk fourth column counted
/// three numbers and was fitted as if the column were not there — `sed
/// 's/$/,oops/'` over a well-formed file reported the same fit and the same
/// exit 0. The file, not the command line, is what is wrong here, so the
/// refusal is [`Refusal::problem`]; the shape is `eval_run`'s `results line
/// N: expected seed,metric,value`.
fn joint_rows(text: &str) -> Result<Vec<[f64; 3]>, Refusal> {
    let mut rows: Vec<[f64; 3]> = Vec::new();
    for (k, line) in text
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty() && !l.starts_with('#'))
    {
        let fields: Vec<&str> = line.split(',').map(str::trim).collect();
        if fields.len() != 3 {
            return Err(Refusal::problem(format!(
                "line {}: expected t_s,position_rad,torque_nm",
                k + 1
            )));
        }
        let mut row = [0.0; 3];
        for (slot, raw) in row.iter_mut().zip(&fields) {
            *slot = raw.parse().map_err(|_| {
                Refusal::problem(format!(
                    "line {}: expected t_s,position_rad,torque_nm, and {raw:?} is not a number",
                    k + 1
                ))
            })?;
        }
        rows.push(row);
    }
    Ok(rows)
}

/// `robot adapt identify <csv>`: columns `t_s,position_rad,torque_nm`.
pub fn adapt_identify(path: &Path, args: &[String]) -> i32 {
    // `main.rs` hands this command `args[3..]` whole, and `--dead-band` is
    // the only flag in it, so a flag-shaped word that is not `--dead-band`
    // — a misspelling, or `"--dead-band 0.2"` fused into one argv word —
    // was dropped and the fit ran at the printed 0.05 default. Refusing it
    // changes nothing this command accepted: a positional word is still
    // left alone.
    if let Err(e) = known_flags(args, &["--dead-band"], &[]) {
        return fail(e);
    }
    // Read before the CSV is: a `--dead-band` this build cannot parse is a
    // malformed invocation, and refusing it before anything is read is what
    // keeps it one.
    let dead_band = match dead_band(args) {
        Ok(d) => d,
        Err(e) => return fail(e),
    };
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => {
            return fail(Refusal::problem(format!(
                "cannot read {}: {e}",
                path.display()
            )))
        }
    };
    let rows = match joint_rows(&text) {
        Ok(r) => r,
        Err(e) => return fail(e),
    };
    if rows.len() < 5 {
        return fail(Refusal::problem("need at least five samples"));
    }
    let samples: Vec<robot_adapt::sysid::JointSample> = (1..rows.len() - 1)
        .map(|i| {
            let (a, b, c) = (rows[i - 1], rows[i], rows[i + 1]);
            let (h1, h2) = (b[0] - a[0], c[0] - b[0]);
            let v = (c[1] - a[1]) / (h1 + h2);
            let acc = 2.0 * ((c[1] - b[1]) / h2 - (b[1] - a[1]) / h1) / (h1 + h2);
            robot_adapt::sysid::JointSample {
                velocity: v,
                acceleration: acc,
                torque: b[2],
            }
        })
        .collect();
    match robot_adapt::sysid::identify_joint(&samples, dead_band, 0.0) {
        Ok(j) => {
            let se = &j.fit.standard_errors;
            println!(
                "{}: {} samples (dead band {dead_band} rad/s)",
                path.display(),
                samples.len()
            );
            println!("  inertia  {:.6} ± {:.6} kg m^2", j.inertia, se[0]);
            println!("  viscous  {:.6} ± {:.6} N m s/rad", j.viscous, se[1]);
            println!("  coulomb  {:.6} ± {:.6} N m", j.coulomb, se[2]);
            println!("  offset   {:.6} ± {:.6} N m", j.offset, se[3]);
            println!(
                "  rms residual {:.6} N m, condition ratio {:.3e}",
                j.fit.rms_residual,
                j.fit.condition_ratio()
            );
            0
        }
        Err(e) => fail(Refusal::problem(e)),
    }
}

/// The iteration count and seed `train` runs with: `--iterations` and
/// `--seed`, or the 20 iterations and seed 42 of the command's synopsis.
fn train_options(args: &[String]) -> Result<(u32, u64), Refusal> {
    Ok((
        numeric_flag(args, "--iterations", 20)?,
        numeric_flag(args, "--seed", 42)?,
    ))
}

/// `robot train`: PPO on the pendulum balance reference task (SPECS.md
/// Section 9.2: "PPO solves small reference tasks ... before humanoid
/// results are trusted"), checkpointed through `robot-learn`.
pub fn train(args: &[String]) -> i32 {
    use robot_learn::gaussian_policy::GaussianPolicy;
    use robot_learn::ppo::{PpoAgent, PpoConfig, RolloutContext};
    use robot_learn::rollout::RolloutBuffer;
    use robot_nn::init::initialize;
    use robot_nn::layer::Activation;
    use robot_sim::env::PendulumEnv;
    use robot_sim::pendulum::PendulumParams;
    use robot_tasks::balance::{BalanceTask, BalanceTaskConfig};
    use robot_types::ids::EnvId;
    use robot_types::rng::{Rng, SeedStream};

    if let Err(e) = known_flags(args, &["--out", "--iterations", "--seed"], &[]) {
        return fail(e);
    }
    let out = match flag(args, "--out") {
        Ok(Some(out)) => out,
        Ok(None) => return fail(Refusal::usage("train needs --out <dir>")),
        Err(e) => return fail(e),
    };
    // Both are read before the run starts and before the output directory is
    // touched: an unparsable count or seed would otherwise train a different
    // job than the one asked for, and report success.
    let (iterations, seed) = match train_options(args) {
        Ok(o) => o,
        Err(e) => return fail(e),
    };
    let mut rng = Rng::new(SeedStream::new(seed, 1));
    let (Ok(policy), Ok(value)) = (
        initialize(
            &[2, 16, 1],
            vec![Activation::Tanh, Activation::Identity],
            &mut rng,
        ),
        initialize(
            &[2, 16, 1],
            vec![Activation::Tanh, Activation::Identity],
            &mut rng,
        ),
    ) else {
        return fail(Refusal::problem("network initialization failed"));
    };
    let mut agent = PpoAgent::new(
        GaussianPolicy::new(policy, -1.0),
        value,
        PpoConfig::default(),
        2,
    );
    let params = PendulumParams {
        length: 1.0,
        mass: 1.0,
        gravity: 9.80665,
        damping: 0.05,
    };
    let pi = core::f64::consts::PI;
    let mut env = PendulumEnv::with_reset_range(
        params,
        4.0,
        (pi - 0.3, pi + 0.3),
        (-0.3, 0.3),
        SeedStream::new(seed, 7),
    );
    let task = BalanceTask::new(BalanceTaskConfig {
        max_steps: 100,
        fall_angle: 1.0,
        ..BalanceTaskConfig::default()
    });
    let task_fn =
        |o: &[f64], a: &[f64], n: &[f64], step: u32, fail: bool| task.evaluate(o, a, n, step, fail);
    let mut buffer = RolloutBuffer::new(agent.transition_schema("pendulum-fixture/1.0"), 2000);
    let mut rollout_rng = Rng::new(SeedStream::new(seed, 5));
    for i in 0..iterations {
        buffer.clear();
        agent.collect_rollout(
            &mut env,
            &task_fn,
            &mut buffer,
            2000,
            RolloutContext {
                env_id: EnvId::new(0),
                robot_profile: "pendulum-fixture/1.0",
                episode_seed_base: 9000 + u64::from(i),
            },
            &mut rollout_rng,
        );
        let mean_reward = buffer
            .as_slice()
            .iter()
            .map(|t| t.reward.total())
            .sum::<f64>()
            / buffer.len().max(1) as f64;
        agent.update(&buffer);
        println!("iteration {:>4}: mean step reward {mean_reward:.4}", i + 1);
    }
    match robot_learn::checkpoint::save(Path::new(out), &agent, &rollout_rng) {
        Ok(()) => {
            println!(
                "checkpoint written to {out} (generation {:?})",
                agent.generation()
            );
            0
        }
        Err(e) => fail(Refusal::problem(e)),
    }
}

/// `robot replay <run-dir>`: reads a `robot sim multibody --out` frame dump
/// back through `robot-viewer` and checks its timeline.
///
/// Nothing is drawn. The project has no renderer; a run is looked at in
/// external USD tooling, through the time-sampled `replay.usda` layer that
/// `robot sim multibody --floating --out <dir>` writes beside this dump.
pub fn replay(dir: &Path) -> i32 {
    let log = match robot_viewer::pose::load_committed(dir) {
        Ok(l) => l,
        Err(e) => return fail(Refusal::problem(e)),
    };
    match log.into_timeline() {
        Ok(t) => {
            println!("{}: {} frames, timeline valid", dir.display(), t.len());
            0
        }
        Err(e) => fail(Refusal::problem(e)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EXIT_OK;

    fn write_temp(name: &str, text: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("robot-cli-pipeline-test-{name}.bvh"));
        std::fs::write(&path, text).unwrap();
        path
    }

    /// A one-joint BVH whose root sits at `translation` in every frame, and
    /// whose single end site is offset 10 units along +y.
    fn bvh_with_root(translation: (f64, f64, f64)) -> String {
        let (x, y, z) = translation;
        format!(
            "HIERARCHY\nROOT Hips\n{{\n  OFFSET 0 0 0\n  CHANNELS 6 Xposition Yposition \
             Zposition Zrotation Xrotation Yrotation\n  End Site\n  {{\n    OFFSET 0 10 0\n  \
             }}\n}}\nMOTION\nFrames: 2\nFrame Time: 0.02\n{x} {y} {z} 0 0 0\n{x} {y} {z} 0 0 0\n"
        )
    }

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    /// SPECS.md Section 8.2 items 1 and 3: the conversion that is announced
    /// has to be the conversion that is applied. The guessed-`x` path used
    /// to print "converting X-up" and apply the identity.
    #[test]
    fn the_conversion_note_describes_the_rotation_that_is_actually_applied() {
        for (up, rotates) in [(SourceUp::Y, true), (SourceUp::Z, false)] {
            let conversion = up.conversion().with_scale(0.01);
            let note = conversion_note(up, UpOrigin::Stated, &conversion);
            assert_eq!(
                conversion.basis != Quat::IDENTITY,
                rotates,
                "{up:?} basis vs note {note:?}"
            );
            assert_eq!(note.contains("no rotation"), !rotates, "note {note:?}");
            assert!(note.contains(conversion.name), "note {note:?}");
            assert!(note.contains("0.01 m per source unit"), "note {note:?}");
        }
        let y = SourceUp::Y.conversion();
        let turned = y.basis.rotate(Vec3::unit_y());
        assert!(
            (turned - Vec3::unit_z()).norm() < 1e-12,
            "y_up_to_z_up sent +y to {turned:?}, and the note claims +z"
        );
    }

    #[test]
    fn a_stated_up_axis_is_reported_as_stated_and_a_guessed_one_as_a_guess() {
        assert_eq!(
            resolve_up(Some("z"), Some(UpAxis::Y)).unwrap(),
            (SourceUp::Z, UpOrigin::Stated)
        );
        assert_eq!(
            resolve_up(None, Some(UpAxis::Y)).unwrap(),
            (SourceUp::Y, UpOrigin::Guessed)
        );
        assert_eq!(
            resolve_up(None, None).unwrap(),
            (SourceUp::Y, UpOrigin::AssumedBvhDefault)
        );
        assert!(resolve_up(None, None)
            .unwrap()
            .1
            .describe()
            .contains("assuming"));
        let bad = resolve_up(Some("q"), None).unwrap_err();
        assert!(bad.message.contains("--up must be y or z"), "{bad:?}");
    }

    /// A guessed `x` up axis has no defined conversion to ADR 0022's Z-up
    /// world, so the command refuses by name rather than applying the
    /// identity under an X-up message.
    #[test]
    fn an_x_up_guess_is_refused_by_name_instead_of_converted_as_the_identity() {
        let message = resolve_up(None, Some(UpAxis::X)).unwrap_err();
        assert!(message.message.contains("guessed as x"), "{message:?}");
        assert!(message.message.contains("--up y|z"), "{message:?}");

        // The same refusal through the real import path: a figure whose root
        // sits far along +x makes motion-io's heuristic guess x.
        let path = write_temp("x-up", &bvh_with_root((100.0, 0.0, 0.0)));
        let error = load_bvh(&path, &args(&["--unit", "m"])).unwrap_err();
        std::fs::remove_file(&path).unwrap();
        assert!(error.message.contains("guessed as x"), "{error:?}");
        assert!(error.message.contains("--up y|z"), "{error:?}");
    }

    /// `--up z` must leave the geometry alone and `--up y` must turn +y into
    /// +z: the assertion is on the converted record, not on an exit code.
    #[test]
    fn stating_an_up_axis_applies_exactly_the_conversion_the_note_names() {
        let path = write_temp("stated-up", &bvh_with_root((0.0, 90.0, 0.0)));
        let kept = load_bvh(&path, &args(&["--unit", "m", "--up", "z"])).unwrap();
        let turned = load_bvh(&path, &args(&["--unit", "m", "--up", "y"])).unwrap();
        std::fs::remove_file(&path).unwrap();

        let root = |r: &MotionRecord<HumanSkeleton>| r.frames[0].root.translation;
        assert!(
            (root(&kept) - Vec3::new(0.0, 90.0, 0.0)).norm() < 1e-12,
            "a z-up source was moved to {:?}",
            root(&kept)
        );
        assert!(
            (root(&turned) - Vec3::new(0.0, 0.0, 90.0)).norm() < 1e-12,
            "a y-up root went to {:?}, and the note claims +y becomes +z",
            root(&turned)
        );
        let named = |r: &MotionRecord<HumanSkeleton>| {
            r.provenance
                .iter()
                .filter(|s| s.operation == "convert_axes")
                .flat_map(|s| s.parameters.clone())
                .find(|(k, _)| k == "conversion")
                .map(|(_, v)| v)
                .unwrap()
        };
        assert_eq!(named(&kept), "z_up_identity");
        assert_eq!(named(&turned), "y_up_to_z_up");
    }

    /// SPECS.md Section 8.1 wants training permissions *confirmed* before
    /// ingestion, and C-07 is open with no register for this command to
    /// consult, so `--training` may assert but not verify.
    #[test]
    fn the_training_flag_records_an_operator_assertion_not_a_verified_permission() {
        let path = Path::new("corpus.bvh");
        let plain = license(&args(&["--license", "cmu"]), path).unwrap();
        assert!(!plain.permits_training());
        assert_eq!(plain.source_reference, "unaudited");

        let asserted = license(&args(&["--license", "cmu", "--training"]), path).unwrap();
        assert!(asserted.permits_training());
        assert_ne!(
            asserted.source_reference, plain.source_reference,
            "an asserted permission must be distinguishable from an unaudited one"
        );
        assert!(
            asserted.source_reference.contains("operator-asserted"),
            "{}",
            asserted.source_reference
        );
        assert!(
            asserted
                .source_reference
                .contains("command line; no corpus register consulted"),
            "{}",
            asserted.source_reference
        );
        assert!(
            asserted.source_reference.contains("C-07"),
            "{}",
            asserted.source_reference
        );
        assert!(
            !asserted.source_reference.contains("verified"),
            "{}",
            asserted.source_reference
        );
    }

    #[test]
    fn a_reference_csv_round_trips() {
        let profile = robot_model::fixtures::unitree_g1_29dof().unwrap();
        let human_text = "HIERARCHY\nROOT Hips\n{\n  OFFSET 0 0 0\n  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n  End Site\n  {\n    OFFSET 0 10 0\n  }\n}\nMOTION\nFrames: 2\nFrame Time: 0.02\n0 90 0 0 0 0\n0 90 0 0 0 0\n";
        let human = motion_io::bvh::parse(human_text, "x", SourceLicense::unaudited("t")).unwrap();
        let channels = profile
            .actuated_joints()
            .map(|j| Channel {
                name: j.name.clone(),
                parent: None,
                offset: Vec3::ZERO,
            })
            .collect();
        let frames = (0..2)
            .map(|i| MotionFrame {
                timestamp: Timestamp::sampling(i * 20_000_000, human.clock),
                root: Transform::new(
                    FrameId::WORLD,
                    FrameId::WORLD,
                    Quat::IDENTITY,
                    Vec3::new(0.1, 0.0, 0.7),
                ),
                values: (0..profile.dof())
                    .map(|k| JointValue::Scalar {
                        value: 0.01 * k as f64,
                        unit: "rad",
                    })
                    .collect(),
                validity: vec![Validity::Valid; profile.dof()],
                contacts: Vec::new(),
            })
            .collect();
        let r = MotionRecord::new(
            RobotReference,
            "x",
            SourceLicense::unaudited("t"),
            "s",
            "g1",
            FrameId::WORLD,
            human.clock,
            channels,
            frames,
        )
        .unwrap();
        let back = read_reference_csv(&write_reference_csv(&r), &profile, &human).unwrap();
        assert_eq!(reference_id(&back), reference_id(&r));
    }

    /// A path no fixture writes, used where a command must refuse before
    /// it would have read anything.
    fn absent() -> &'static Path {
        Path::new("robot-cli-pipeline-test-absent.bvh")
    }

    /// A temp path for an output a refused command must not write.
    fn unwritten(name: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("robot-cli-pipeline-test-{name}.csv"));
        let _ = std::fs::remove_file(&path);
        path
    }

    /// An argument the command needs and the invocation does not carry is a
    /// malformed invocation: code 64, the same code `main.rs` and `eval.rs`
    /// already give one. Every one of these exited 1 before this change.
    #[test]
    fn a_missing_required_argument_is_a_usage_error_in_each_command_that_needs_one() {
        assert_eq!(data_import(absent(), &args(&[])), EXIT_USAGE);
        assert_eq!(
            motion_retarget(absent(), &args(&["--map", "unread.toml"])),
            EXIT_USAGE
        );
        // `main.rs` only routes here when `--reference` is present, so the
        // refusal this reaches is the flag without its value.
        assert_eq!(
            motion_validate_reference(absent(), &args(&["--reference"])),
            EXIT_USAGE
        );
        assert_eq!(eval_run(&args(&[])), EXIT_USAGE);
        assert_eq!(eval_run(&args(&["--profile", "unread.toml"])), EXIT_USAGE);
        assert_eq!(eval_run(&args(&["--results", "unread.csv"])), EXIT_USAGE);
        assert_eq!(train(&args(&["--iterations", "1"])), EXIT_USAGE);
    }

    /// `--map` is read in `prepare`, which the retarget and the
    /// reference-validate paths share, so its absence is a usage error for
    /// both — and neither writes its output on the way out.
    #[test]
    fn a_command_missing_its_retarget_map_is_a_usage_error() {
        let out = unwritten("no-map-out");
        let out = out.to_str().unwrap();
        assert_eq!(
            motion_retarget(absent(), &args(&["--out", out])),
            EXIT_USAGE
        );
        assert_eq!(
            motion_validate_reference(absent(), &args(&["--reference", "unread.csv"])),
            EXIT_USAGE
        );
        assert!(!Path::new(out).exists(), "a refused retarget wrote {out}");
    }

    /// A flag *value* this build has no meaning for is a malformed
    /// invocation, not a problem found in the data: nothing had been read
    /// when it was refused. `--up q` exited 1 until this change.
    #[test]
    fn an_up_axis_value_that_is_not_an_axis_is_a_usage_error() {
        let bad = resolve_up(Some("q"), None).unwrap_err();
        assert_eq!(bad.code, EXIT_USAGE, "{bad:?}");

        let path = write_temp("bad-up-value", &bvh_with_root((0.0, 90.0, 0.0)));
        let error = load_bvh(&path, &args(&["--unit", "m", "--up", "q"])).unwrap_err();
        assert_eq!(error.code, EXIT_USAGE, "{error:?}");
        let out = unwritten("bad-up-out");
        let out = out.to_str().unwrap();
        assert_eq!(
            motion_retarget(
                &path,
                &args(&[
                    "--out",
                    out,
                    "--map",
                    "unread.toml",
                    "--unit",
                    "m",
                    "--up",
                    "q"
                ])
            ),
            EXIT_USAGE
        );
        std::fs::remove_file(&path).unwrap();
    }

    /// The guessed-X refusal stays a real problem found (1): the invocation
    /// is well-formed and the up axis came from the file, not from the
    /// command line. It is the counterpart of `--up q`, and the two codes
    /// are what tell them apart.
    #[test]
    fn an_x_up_guess_is_a_problem_found_and_not_a_usage_error() {
        let guessed = resolve_up(None, Some(UpAxis::X)).unwrap_err();
        assert_eq!(guessed.code, EXIT_FAILURE, "{guessed:?}");

        let path = write_temp("x-up-code", &bvh_with_root((100.0, 0.0, 0.0)));
        let error = load_bvh(&path, &args(&["--unit", "m"])).unwrap_err();
        assert_eq!(error.code, EXIT_FAILURE, "{error:?}");
        let out = unwritten("x-up-out");
        let out = out.to_str().unwrap();
        assert_eq!(
            motion_retarget(
                &path,
                &args(&["--out", out, "--map", "unread.toml", "--unit", "m"])
            ),
            EXIT_FAILURE
        );
        std::fs::remove_file(&path).unwrap();
    }

    /// `--robot` naming a robot this build has no fixture for is refused
    /// before any file is read: a usage error, where a fixture that exists
    /// and fails to load would be a problem found.
    #[test]
    fn an_unknown_robot_name_is_a_usage_error() {
        let unknown = robot(&args(&["--robot", "atlas"])).unwrap_err();
        assert_eq!(unknown.code, EXIT_USAGE, "{unknown:?}");
        assert!(unknown.message.contains("known: g1, g1-usd"), "{unknown:?}");
        let out = unwritten("unknown-robot-out");
        let out = out.to_str().unwrap();
        assert_eq!(
            motion_retarget(
                absent(),
                &args(&["--out", out, "--map", "unread.toml", "--robot", "atlas"])
            ),
            EXIT_USAGE
        );
    }

    /// One message, two codes: a `--unit` the operator stated and this
    /// build has no scale for is a malformed invocation, while the same
    /// failure over a file whose unit the importer could not guess is the
    /// file's problem — nothing on that command line was wrong.
    #[test]
    fn a_stated_length_unit_is_a_usage_error_and_an_unguessable_one_is_a_problem_found() {
        let path = write_temp("unit-code", &bvh_with_root((0.0, 90.0, 0.0)));
        let stated = load_bvh(&path, &args(&["--unit", "furlong"])).unwrap_err();
        let unguessable = load_bvh(&path, &args(&[])).unwrap_err();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(stated.code, EXIT_USAGE, "{stated:?}");
        assert_eq!(unguessable.code, EXIT_FAILURE, "{unguessable:?}");
        for refusal in [&stated, &unguessable] {
            assert!(
                refusal.message.contains("cannot tell the length unit"),
                "{refusal:?}"
            );
        }
    }

    /// A temp directory a refused command must not create.
    fn uncreated(name: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("robot-cli-pipeline-test-{name}"));
        let _ = std::fs::remove_dir_all(&path);
        path
    }

    /// An absent optional flag still takes the default the synopsis and the
    /// README document. Refusing an unparsable value must not have moved
    /// these four numbers.
    #[test]
    fn an_absent_dead_band_still_takes_its_documented_default() {
        assert_eq!(dead_band(&args(&[])).unwrap(), 0.05);
        assert_eq!(dead_band(&args(&["--dead-band", "0.2"])).unwrap(), 0.2);
    }

    #[test]
    fn an_absent_iteration_count_still_takes_its_documented_default() {
        assert_eq!(train_options(&args(&[])).unwrap().0, 20);
        assert_eq!(train_options(&args(&["--iterations", "3"])).unwrap().0, 3);
    }

    #[test]
    fn an_absent_seed_still_takes_its_documented_default() {
        assert_eq!(train_options(&args(&[])).unwrap().1, 42);
        assert_eq!(train_options(&args(&["--seed", "7"])).unwrap().1, 7);
    }

    /// `--dead-band` with a value this build cannot parse used to run the fit
    /// at 0.05 and print 0.05, as if that were what was asked for. It is a
    /// malformed invocation (64), and it is refused before the CSV is read —
    /// which is why pointing it at a missing file still gives 64 and not the
    /// `1` that reading would have given.
    #[test]
    fn an_unparsable_dead_band_is_a_usage_error_and_identifies_nothing() {
        let missing = Path::new("robot-cli-pipeline-test-absent.csv");
        for value in [vec!["--dead-band", "foo"], vec!["--dead-band"]] {
            let refusal = dead_band(&args(&value)).unwrap_err();
            assert_eq!(refusal.code, EXIT_USAGE, "{refusal:?}");
            assert!(refusal.message.contains("--dead-band"), "{refusal:?}");
            assert_eq!(adapt_identify(missing, &args(&value)), EXIT_USAGE);
        }
    }

    /// The last command whose flag slice was passed through unchecked: the
    /// dispatcher hands `adapt identify` its `args[3..]`, so a misspelled
    /// `--dead-bnad 0.1` or a `"--dead-band 0.1"` fused into one argv word
    /// matched no flag, and the fit ran at 0.05 and printed 0.05 over a
    /// well-formed file — exit 0 for a dead band the operator believes they
    /// set. What the command *accepts* is unchanged: `--dead-band 0.2` as two
    /// words still identifies the joint, and a positional word is still left
    /// alone.
    #[test]
    fn a_fused_or_misspelled_dead_band_is_refused_rather_than_fitted_at_the_default() {
        let refusal =
            known_flags(&args(&["--dead-bnad", "0.1"]), &["--dead-band"], &[]).unwrap_err();
        assert_eq!(refusal.code, EXIT_USAGE, "{refusal:?}");
        assert!(refusal.message.contains("--dead-bnad"), "{refusal:?}");

        let path = write_csv("fused-dead-band", &joint_csv());
        for word in ["--dead-band 0.1", "--dead-band=0.1", "--dead-bnad"] {
            assert_eq!(
                adapt_identify(&path, &args(&[word])),
                EXIT_USAGE,
                "adapt identify {word:?}"
            );
        }
        assert_eq!(
            adapt_identify(&path, &args(&["--dead-band", "0.2"])),
            EXIT_OK,
            "the flag the command does read still works"
        );
        std::fs::remove_file(&path).unwrap();
    }

    /// `--iterations foo` ran 20 iterations, wrote a checkpoint and exited 0:
    /// a different training job than the one requested, reported as success.
    #[test]
    fn an_unparsable_iteration_count_is_a_usage_error_and_writes_no_run_directory() {
        let out = uncreated("bad-iterations");
        let out = out.to_str().unwrap();
        for value in [vec!["--iterations", "foo"], vec!["--iterations"]] {
            let refusal = train_options(&args(&value)).unwrap_err();
            assert_eq!(refusal.code, EXIT_USAGE, "{refusal:?}");
            assert!(refusal.message.contains("--iterations"), "{refusal:?}");
            let mut invocation = args(&["--out", out]);
            invocation.extend(args(&value));
            assert_eq!(train(&invocation), EXIT_USAGE);
            assert!(!Path::new(out).exists(), "a refused train wrote {out}");
        }
    }

    /// The seed is the other half of what makes a run reproducible, so a
    /// seed that was typed and not understood is refused rather than
    /// replaced by 42.
    #[test]
    fn an_unparsable_seed_is_a_usage_error_and_writes_no_run_directory() {
        let out = uncreated("bad-seed");
        let out = out.to_str().unwrap();
        for value in [vec!["--seed", "forty-two"], vec!["--seed"]] {
            let refusal = train_options(&args(&value)).unwrap_err();
            assert_eq!(refusal.code, EXIT_USAGE, "{refusal:?}");
            assert!(refusal.message.contains("--seed"), "{refusal:?}");
            let mut invocation = args(&["--out", out]);
            invocation.extend(args(&value));
            assert_eq!(train(&invocation), EXIT_USAGE);
            assert!(!Path::new(out).exists(), "a refused train wrote {out}");
        }
    }

    /// `flag` has three states, and the third is the defect this change
    /// closes: a flag typed with nothing after it is neither absent nor a
    /// value. The shape is `main.rs`'s
    /// `parse_flag_distinguishes_absent_from_malformed`, for the flags whose
    /// value is borrowed rather than parsed.
    #[test]
    fn a_flag_typed_with_no_value_is_told_apart_from_an_absent_one() {
        let given = args(&["--out", "out.csv"]);
        assert_eq!(flag(&given, "--out").unwrap(), Some("out.csv"));
        assert_eq!(flag(&given, "--robot").unwrap(), None);
        let valueless = args(&["--out"]);
        let refusal = flag(&valueless, "--out").unwrap_err();
        assert_eq!(refusal.code, EXIT_USAGE, "{refusal:?}");
        assert_eq!(refusal.message, "--out needs a value");
    }

    /// `--robot` with no value resolved to `unwrap_or("g1")`: the command ran
    /// against the G1 while the operator was naming something else.
    #[test]
    fn a_valueless_robot_is_a_usage_error_instead_of_silently_the_g1() {
        for invocation in [args(&["--robot"]), args(&["--out", "o.csv", "--robot"])] {
            let refusal = robot(&invocation).unwrap_err();
            assert_eq!(refusal.code, EXIT_USAGE, "{refusal:?}");
            assert_eq!(refusal.message, "--robot needs a value");
        }
        let out = unwritten("valueless-robot-out");
        let out = out.to_str().unwrap();
        assert_eq!(
            motion_retarget(
                absent(),
                &args(&["--out", out, "--map", "unread.toml", "--robot"])
            ),
            EXIT_USAGE
        );
        assert!(!Path::new(out).exists(), "a refused command wrote {out}");
    }

    /// The absent case the README documents is unchanged: no `--robot` is
    /// the G1 on the pipeline commands, and `robot replay <dir>` reads the
    /// dump and checks its timeline (which is why a missing directory is the
    /// dump's `1`, not a usage error).
    #[test]
    fn an_absent_robot_still_behaves_as_documented() {
        assert_eq!(
            robot(&args(&[])).unwrap().name,
            robot_model::fixtures::unitree_g1_29dof().unwrap().name
        );
        assert_eq!(
            replay(Path::new("robot-cli-pipeline-test-absent-run")),
            EXIT_FAILURE
        );
    }

    /// `--license` with nothing after it stored the path-derived identifier
    /// under an operator who was naming one, and `data import` reported the
    /// stored blob as a success. `--training`, which takes no value, keeps
    /// its present/absent reading either way.
    #[test]
    fn a_valueless_license_is_a_usage_error_and_imports_nothing() {
        let store = uncreated("valueless-license-store");
        let store = store.to_str().unwrap();
        for invocation in [
            args(&["--store", "s", "--license"]),
            args(&["--store", "s", "--training", "--license"]),
        ] {
            let refusal = license(&invocation, absent()).unwrap_err();
            assert_eq!(refusal.code, EXIT_USAGE, "{refusal:?}");
            assert_eq!(refusal.message, "--license needs a value");
        }
        let mut invocation = args(&["--store", store]);
        invocation.extend(args(&["--license"]));
        assert_eq!(data_import(absent(), &invocation), EXIT_USAGE);
        assert!(
            !Path::new(store).exists(),
            "a refused import opened the store at {store}"
        );
    }

    /// The absent case is the documented one: a path-derived identifier, and
    /// `--training` still read by presence alone.
    #[test]
    fn an_absent_license_still_takes_its_path_derived_identifier() {
        let plain = license(&args(&[]), Path::new("corpus.bvh")).unwrap();
        assert_eq!(plain.identifier, "cli-import:corpus.bvh");
        assert!(!plain.permits_training());
        let asserted = license(&args(&["--training"]), Path::new("corpus.bvh")).unwrap();
        assert_eq!(asserted.identifier, "cli-import:corpus.bvh");
        assert!(asserted.permits_training());
    }

    /// A `--unit` or `--up` typed with no value fell through to the
    /// importer's guess, so the run silently used a scale or an axis the
    /// operator was in the middle of overriding. Both are refused before the
    /// conversion is announced.
    #[test]
    fn a_valueless_unit_or_up_axis_is_a_usage_error_instead_of_a_guess() {
        let path = write_temp("valueless-unit", &bvh_with_root((0.0, 90.0, 0.0)));
        for (invocation, named) in [
            (args(&["--unit"]), "--unit"),
            (args(&["--unit", "m", "--up"]), "--up"),
        ] {
            let refusal = load_bvh(&path, &invocation).unwrap_err();
            assert_eq!(refusal.code, EXIT_USAGE, "{refusal:?}");
            assert_eq!(refusal.message, format!("{named} needs a value"));
        }
        std::fs::remove_file(&path).unwrap();
    }

    /// The flags a command cannot run without said it twice: `--store` with
    /// nothing after it reported the flag as missing. Same code, but the
    /// refusal now names what it was — and the absent case keeps the message
    /// the README documents, so the two are distinguishable in a log.
    #[test]
    fn a_valueless_required_flag_is_refused_by_name_and_not_reported_as_absent() {
        let out = unwritten("valueless-required-out");
        let out = out.to_str().unwrap();
        let cases: &[(&str, Vec<String>, i32)] = &[
            ("--store", args(&["--store"]), EXIT_USAGE),
            (
                "--map",
                args(&["--out", "unwritten.csv", "--map"]),
                EXIT_USAGE,
            ),
            (
                "--out",
                args(&["--map", "unread.toml", "--out"]),
                EXIT_USAGE,
            ),
            ("--profile", args(&["--profile"]), EXIT_USAGE),
            (
                "--results",
                args(&["--profile", "p.toml", "--results"]),
                EXIT_USAGE,
            ),
            ("--reference", args(&["--reference"]), EXIT_USAGE),
        ];
        for (named, invocation, code) in cases {
            let refusal = flag(invocation, named).unwrap_err();
            assert_eq!(refusal.code, *code, "{refusal:?}");
            assert_eq!(refusal.message, format!("{named} needs a value"));
        }
        assert_eq!(data_import(absent(), &args(&["--store"])), EXIT_USAGE);
        assert_eq!(
            motion_retarget(absent(), &args(&["--out", out, "--map"])),
            EXIT_USAGE
        );
        assert_eq!(
            motion_retarget(absent(), &args(&["--map", "unread.toml", "--out"])),
            EXIT_USAGE
        );
        assert_eq!(
            motion_validate_reference(absent(), &args(&["--reference"])),
            EXIT_USAGE
        );
        assert_eq!(eval_run(&args(&["--profile"])), EXIT_USAGE);
        assert_eq!(
            eval_run(&args(&["--profile", "p.toml", "--results"])),
            EXIT_USAGE
        );
        assert_eq!(train(&args(&["--out"])), EXIT_USAGE);
        assert!(!Path::new(out).exists(), "a refused command wrote {out}");
    }

    /// Every flag here is found by equality, so a word that is not exactly a
    /// flag — a misspelling, or a flag fused to its value in one argv word as
    /// `"--iterations 200"` — matched nothing and was dropped, and the
    /// command ran with the default the operator believes they replaced.
    /// (`robot sim multibody "--limit-margin 0.2"` is the case that was
    /// found: default-margin numbers, exit 0, no warning.) Both shapes are
    /// malformed invocations, refused by name before anything is read,
    /// stored or written.
    #[test]
    fn a_fused_or_unrecognized_flag_is_refused_by_name_not_silently_ignored() {
        let refusal =
            known_flags(&args(&["--iterations 200"]), &["--iterations"], &[]).unwrap_err();
        assert_eq!(refusal.code, EXIT_USAGE, "{refusal:?}");
        assert!(refusal.message.contains("--iterations 200"), "{refusal:?}");

        let out = unwritten("fused-flag-out");
        let out = out.to_str().unwrap();
        let run_dir = std::env::temp_dir().join("robot-cli-pipeline-test-fused-flag-run");
        let _ = std::fs::remove_dir_all(&run_dir);
        let run_dir = run_dir.to_str().unwrap();
        let store = std::env::temp_dir().join("robot-cli-pipeline-test-fused-flag-store");
        let _ = std::fs::remove_dir_all(&store);
        let store = store.to_str().unwrap();
        for word in ["--license=mit", "--licence", "--store /tmp/x"] {
            assert_eq!(
                data_import(absent(), &args(&["--store", store, word])),
                EXIT_USAGE,
                "data import {word:?}"
            );
        }
        for word in ["--up=z", "--unit cm", "--rbot", "--every"] {
            assert_eq!(
                motion_retarget(
                    absent(),
                    &args(&["--out", out, "--map", "unread.toml", word])
                ),
                EXIT_USAGE,
                "motion retarget {word:?}"
            );
            assert_eq!(
                motion_validate_reference(
                    absent(),
                    &args(&["--reference", "unread.csv", "--map", "unread.toml", word])
                ),
                EXIT_USAGE,
                "motion validate --reference {word:?}"
            );
        }
        assert_eq!(
            eval_run(&args(&["--profile p.toml", "--results", "r.csv"])),
            EXIT_USAGE
        );
        assert_eq!(
            eval_run(&args(&[
                "--profile",
                "p.toml",
                "--results",
                "r.csv",
                "--seeds",
                "3"
            ])),
            EXIT_USAGE
        );
        for word in ["--iterations 1", "--seed=7", "--iteration"] {
            assert_eq!(
                train(&args(&["--out", run_dir, word])),
                EXIT_USAGE,
                "train {word:?}"
            );
        }
        assert!(!Path::new(out).exists(), "a refused command wrote {out}");
        assert!(
            !Path::new(run_dir).exists(),
            "a refused train wrote {run_dir}"
        );
        assert!(!Path::new(store).exists(), "a refused import wrote {store}");
    }

    /// A joint CSV from a known model: `tau = I a + b v + c sgn(v) + tau_0`
    /// sampled at 100 Hz, enough samples outside the dead band to fit.
    fn joint_csv() -> String {
        let mut text = String::from("# t_s,position_rad,torque_nm\n");
        for k in 0..60 {
            let t = f64::from(k) * 0.01;
            let (q, v, a) = (
                0.5 * (5.0 * t).sin(),
                2.5 * (5.0 * t).cos(),
                -12.5 * (5.0 * t).sin(),
            );
            let torque = 0.2 * a + 0.1 * v + 0.05 * v.signum() + 0.3;
            let _ = writeln!(text, "{t:.6},{q:.9},{torque:.9}");
        }
        text
    }

    fn write_csv(name: &str, text: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("robot-cli-pipeline-test-{name}.csv"));
        std::fs::write(&path, text).unwrap();
        path
    }

    /// A field that is not a number was dropped before the row width was
    /// checked, so a junk *extra* column passed the check and was fitted as
    /// if it were not there: `sed 's/$/,oops/' joint.csv` printed the same
    /// 58 samples, the same fit and exit 0. The file is what is wrong, so it
    /// is refused at `1`, naming the line.
    #[test]
    fn a_csv_row_with_a_field_that_is_not_a_number_is_refused_and_not_dropped() {
        let clean = joint_csv();
        let junk_column: String = clean
            .lines()
            .map(|l| {
                if l.starts_with('#') {
                    format!("{l}\n")
                } else {
                    format!("{l},oops\n")
                }
            })
            .collect();
        let refusal = joint_rows(&junk_column).unwrap_err();
        assert_eq!(refusal.code, EXIT_FAILURE, "{refusal:?}");
        assert!(refusal.message.starts_with("line 2:"), "{refusal:?}");

        // The same defect from the other side: three fields, one of them not
        // a number, which the drop turned into a two-field row.
        let in_place = "0.00,0.0,0.3\n0.01,oops,0.4\n";
        let refusal = joint_rows(in_place).unwrap_err();
        assert_eq!(refusal.code, EXIT_FAILURE, "{refusal:?}");
        assert!(refusal.message.starts_with("line 2:"), "{refusal:?}");
        assert!(refusal.message.contains("\"oops\""), "{refusal:?}");

        let path = write_csv("junk-column", &junk_column);
        assert_eq!(adapt_identify(&path, &args(&[])), EXIT_FAILURE);
        std::fs::remove_file(&path).unwrap();
    }

    /// The other half: a well-formed file still parses every row and fits.
    #[test]
    fn a_well_formed_joint_csv_still_fits_every_row_it_carries() {
        let clean = joint_csv();
        let rows = joint_rows(&clean).unwrap();
        assert_eq!(rows.len(), 60, "comment line counted or a row dropped");
        let path = write_csv("well-formed-joint", &clean);
        assert_eq!(adapt_identify(&path, &args(&[])), EXIT_OK);
        std::fs::remove_file(&path).unwrap();
    }

    /// The other half of the classification: a well-formed invocation whose
    /// file is missing, empty or malformed is a problem found, and stays 1.
    /// Re-routing these to 64 would blame the operator for the data.
    #[test]
    fn a_well_formed_invocation_over_data_that_is_not_there_still_exits_one() {
        let store = std::env::temp_dir().join("robot-cli-pipeline-test-store");
        let store = store.to_str().unwrap();
        assert_eq!(
            data_import(absent(), &args(&["--store", store])),
            EXIT_FAILURE
        );
        assert_eq!(
            eval_run(&args(&[
                "--profile",
                "unread.toml",
                "--results",
                "unread.csv"
            ])),
            EXIT_FAILURE
        );
        assert_eq!(
            adapt_identify(Path::new("robot-cli-pipeline-test-absent.csv"), &args(&[])),
            EXIT_FAILURE
        );
        assert_eq!(
            replay(Path::new("robot-cli-pipeline-test-absent-run")),
            EXIT_FAILURE
        );
    }
}
