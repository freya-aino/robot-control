//! The `robot` command, per PLAN.md §4.
//!
//! PLAN.md states its own proposed CLI surface is a set of "interface
//! requirements, not currently implemented tools." This binary wires a
//! subset of that surface to real crate code — `data inspect`, `sim
//! qualify`, `sim multibody`, `eval summarize`, `motion validate` — and reports every
//! other named command as not yet implemented, with the specific reason,
//! rather than omitting it silently.

mod commands;

use commands::{EXIT_NOT_IMPLEMENTED, EXIT_OK, EXIT_USAGE};
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    std::process::exit(run(&args));
}

/// Usage line per command path, the single place each command's synopsis
/// lives: `print_usage` promises "see each command's `--help`", so the
/// promise and the text are one table rather than two.
const USAGE: &[(&str, &str)] = &[
    ("data", "robot data <inspect|import> ..."),
    ("data inspect", "robot data inspect <path>"),
    (
        "data import",
        "robot data import <source> --store <dir> [--license <id>] [--training]",
    ),
    ("motion", "robot motion <validate|retarget> ..."),
    (
        "motion validate",
        "robot motion validate <bvh> [--reference <csv> --map <file> [--robot g1]]",
    ),
    (
        "motion retarget",
        "robot motion retarget <bvh> --map <file> --out <csv> [--robot g1|g1-usd] [--unit m|cm|mm] [--up y|z]",
    ),
    (
        "sim",
        "robot sim <qualify|multibody|fidelity> [--steps N] [--dt SECONDS] [--floating] [--zero-torque] [--out DIR] [--scene FILE] [--actuation drives|damping|zero] [--limit-margin RAD] [--integrator euler|implicitfast|implicit|rk4] [--tier rollout|reference|acceptance]",
    ),
    (
        "sim qualify",
        "robot sim qualify [--steps N] [--dt SECONDS]",
    ),
    (
        "sim multibody",
        "robot sim multibody [--steps N] [--dt SECONDS] [--floating] [--zero-torque] [--out DIR] [--scene FILE] [--actuation drives|damping|zero] [--limit-margin RAD] [--integrator euler|implicitfast|implicit|rk4] [--tier rollout|reference|acceptance]",
    ),
    (
        "sim fidelity",
        "robot sim fidelity [--out DIR] [--manifest --run-id ID --toolchain T --host TRIPLE --environment-lock REV --dependency-lock DIGEST [--source-revision REV]]",
    ),
    (
        "eval",
        "robot eval <summarize|run|--bundle> ...",
    ),
    ("eval summarize", "robot eval summarize <values...>"),
    (
        "eval run",
        "robot eval run --profile <toml> --results <csv>",
    ),
    (
        "eval --bundle",
        "robot eval --bundle <dir> --robot <g1-usd|go2-usd|h1-usd>",
    ),
    (
        "train",
        "robot train --out <dir> [--iterations N] [--seed N]",
    ),
    (
        "replay",
        "robot replay <run-dir>",
    ),
    ("adapt", "robot adapt identify <csv> [--dead-band RAD_PER_S]"),
    (
        "adapt identify",
        "robot adapt identify <csv> [--dead-band RAD_PER_S]",
    ),
    (
        "skills",
        "robot skills <list|search> --manifest <skill-manifest.toml> [query...]",
    ),
];

/// Position of the first `--help`/`-h` in `args`, which is a request for
/// help on the command path that precedes it.
fn help_at(args: &[String]) -> Option<usize> {
    args.iter().position(|a| a == "--help" || a == "-h")
}

/// Prints the usage of the longest command path in `args` that the table
/// knows, or the whole surface when it knows none.
fn print_help(path: &[String]) -> i32 {
    let joined: Vec<&str> = path.iter().map(String::as_str).collect();
    for take in (1..=joined.len()).rev() {
        let key = joined[..take].join(" ");
        if let Some((_, usage)) = USAGE.iter().find(|(name, _)| *name == key) {
            println!("usage: {usage}");
            return EXIT_OK;
        }
    }
    print_usage_to_stdout();
    EXIT_OK
}

fn run(args: &[String]) -> i32 {
    // `--help` anywhere is a request for help on what precedes it, answered
    // before any argument is interpreted: `robot train --help` must print
    // train's synopsis, not "train needs --out <dir>". A command this
    // build does not implement still answers its own `--help` through the
    // not-implemented path below, which states the reason, so help is only
    // taken over for commands the table knows.
    if let Some(i) = help_at(args) {
        let path = &args[..i];
        if path.is_empty() || first_is_known(path) {
            return print_help(path);
        }
    }
    match args.first().map(String::as_str) {
        Some("data") => run_data(&args[1..]),
        Some("motion") => run_motion(&args[1..]),
        Some("sim") => run_sim(&args[1..]),
        Some("eval") => run_eval(&args[1..]),
        Some("train") => commands::pipeline::train(&args[1..]),
        Some("replay") => match (args.get(1), args.get(2)) {
            (Some(dir), None) => commands::pipeline::replay(&PathBuf::from(dir)),
            (Some(_), Some(extra)) => extra_argument(extra, "robot replay <run-dir>"),
            (None, _) => usage_error("robot replay <run-dir>"),
        },
        Some("adapt") => match (args.get(1).map(String::as_str), args.get(2)) {
            (Some("identify"), Some(csv)) => commands::pipeline::adapt_identify(&PathBuf::from(csv), &args[3..]),
            _ => usage_error("robot adapt identify <csv> [--dead-band RAD_PER_S]"),
        },
        Some("deploy") => not_implemented(
            "deploy",
            Some("no hardware target is chosen (C-02); a verified robot-bundle/1 directory (`robot eval --bundle`) and robot_hardware::link::WireAdapter are the pieces it will wire"),
        ),
        Some("deps") => not_implemented(
            "deps",
            Some("the dependency knowledge base is developer tooling and this binary deliberately does not link robot-devtools; run `cargo run -p robot-devtools --bin devtools -- kb-sweep|kb-search|ledger-diff`"),
        ),
        Some("skills") => commands::bundle::skills(&args[1..]),
        Some(other) => {
            eprintln!("error: unknown command {other:?}");
            print_usage();
            EXIT_USAGE
        }
        None => {
            print_usage();
            EXIT_USAGE
        }
    }
}

fn run_data(args: &[String]) -> i32 {
    match args.first().map(String::as_str) {
        Some("inspect") => match args.get(1) {
            Some(path) => commands::data::inspect(&PathBuf::from(path)),
            None => usage_error("robot data inspect <path>"),
        },
        Some("import") => match args.get(1) {
            Some(path) => commands::pipeline::data_import(&PathBuf::from(path), &args[2..]),
            None => usage_error(
                "robot data import <source> --store <dir> [--license <id>] [--training]",
            ),
        },
        Some(other) => unknown_subcommand("data", other),
        None => usage_error("robot data <inspect|import> ..."),
    }
}

fn run_motion(args: &[String]) -> i32 {
    match args.first().map(String::as_str) {
        Some("validate") => match args.get(1) {
            Some(path) if args.iter().any(|a| a == "--reference") => {
                commands::pipeline::motion_validate_reference(&PathBuf::from(path), &args[2..])
            }
            // Without `--reference` this path reads nothing but the BVH, so
            // it has no flags at all: `--map`, `--unit` or a `--reference`
            // fused to its value ("--reference=r.csv", which the equality
            // test above does not see) used to be dropped here, validating
            // the source alone and reporting success for a comparison that
            // never ran.
            Some(path) => match refuse_unknown_flags(&args[2..], &[], &[]) {
                Ok(()) => commands::motion::validate(&PathBuf::from(path)),
                Err(message) => invalid_flag(&message),
            },
            None => usage_error("robot motion validate <bvh> [--reference <csv> --map <file> [--robot g1]]"),
        },
        Some("retarget") => match args.get(1) {
            Some(path) => commands::pipeline::motion_retarget(&PathBuf::from(path), &args[2..]),
            None => usage_error("robot motion retarget <bvh> --map <file> --out <csv> [--robot g1|g1-usd] [--unit m|cm|mm] [--up y|z]"),
        },
        Some(other) => unknown_subcommand("motion", other),
        None => usage_error("robot motion <validate|retarget> ..."),
    }
}

fn run_sim(args: &[String]) -> i32 {
    match args.first().map(String::as_str) {
        Some("qualify") => run_qualify(&args[1..]),
        Some("multibody") => run_multibody(&args[1..]),
        Some("fidelity") => run_fidelity(&args[1..]),
        Some(other) => unknown_subcommand("sim", other),
        None => usage_error(
            "robot sim <qualify|multibody|fidelity> [--steps N] [--dt SECONDS] [--floating] [--zero-torque] [--out DIR] [--scene FILE] [--actuation drives|damping|zero] [--limit-margin RAD] [--integrator euler|implicitfast|implicit|rk4] [--tier rollout|reference|acceptance]",
        ),
    }
}

const QUALIFY_DEFAULT_STEPS: u32 = 2_000;
const QUALIFY_DEFAULT_DT: f64 = 0.001;
const MULTIBODY_DEFAULT_DT: f64 = 0.0001;
/// Fixed-base runs keep their short default; floating runs cover the full
/// qualification duration (see `commands::sim::default_steps`).
const MULTIBODY_FIXED_BASE_STEPS: u32 = 2_000;

fn run_qualify(flags: &[String]) -> i32 {
    if let Err(message) = refuse_unknown_flags(flags, &["--steps", "--dt"], &[]) {
        return invalid_flag(&message);
    }
    let steps = match parse_flag::<u32>(flags, "--steps") {
        Ok(steps) => steps.unwrap_or(QUALIFY_DEFAULT_STEPS),
        Err(message) => return invalid_flag(&message),
    };
    let dt_seconds = match parse_flag::<f64>(flags, "--dt") {
        Ok(dt) => dt.unwrap_or(QUALIFY_DEFAULT_DT),
        Err(message) => return invalid_flag(&message),
    };
    commands::sim::qualify(steps, dt_seconds)
}

/// The environment flags a run manifest needs, in the order they are reported
/// missing. SPECS.md §13 requires each of them of every run, and nothing in
/// this build determines any of them (ADR 0003), so each is supplied on the
/// command line or there is no manifest to write.
const RUN_RECORD_FLAGS: [&str; 5] = [
    "--run-id",
    "--toolchain",
    "--host",
    "--environment-lock",
    "--dependency-lock",
];

fn run_fidelity(flags: &[String]) -> i32 {
    let mut valued = vec!["--out", "--source-revision"];
    valued.extend(RUN_RECORD_FLAGS);
    if let Err(message) = refuse_unknown_flags(flags, &valued, &["--manifest"]) {
        return invalid_flag(&message);
    }
    let out = match parse_flag::<PathBuf>(flags, "--out") {
        Ok(out) => out,
        Err(message) => return invalid_flag(&message),
    };
    let wants_manifest = flags.iter().any(|a| a == "--manifest");
    // Each flag is read before anything is decided, so a valueless one is
    // refused by name whether or not `--manifest` was asked for.
    let mut values: Vec<Option<String>> = Vec::with_capacity(RUN_RECORD_FLAGS.len());
    for flag in RUN_RECORD_FLAGS {
        match parse_flag::<String>(flags, flag) {
            Ok(value) => values.push(value),
            Err(message) => return invalid_flag(&message),
        }
    }
    let source_revision = match parse_flag::<String>(flags, "--source-revision") {
        Ok(value) => value,
        Err(message) => return invalid_flag(&message),
    };
    if !wants_manifest {
        // Not ignored: a run record half-given and silently dropped is how a
        // run ends up with no manifest and an operator who thinks it has one.
        if let Some((flag, _)) = RUN_RECORD_FLAGS
            .iter()
            .zip(&values)
            .find(|(_, value)| value.is_some())
        {
            return invalid_flag(&format!(
                "{flag} needs --manifest, which writes the run record"
            ));
        }
        if source_revision.is_some() {
            return invalid_flag("--source-revision needs --manifest, which writes the run record");
        }
        return commands::sim::fidelity(out.as_deref(), None);
    }
    let Some(dir) = out.as_deref() else {
        return invalid_flag(
            "--manifest needs --out DIR: the run manifest is written beside the report it records",
        );
    };
    // A flag given with blank text names nothing, so it counts as missing.
    let missing: Vec<&str> = RUN_RECORD_FLAGS
        .iter()
        .zip(&values)
        .filter(|(_, value)| !value.as_ref().is_some_and(|v| !v.trim().is_empty()))
        .map(|(flag, _)| *flag)
        .collect();
    if !missing.is_empty() {
        return invalid_flag(&format!(
            "--manifest needs {}: SPECS.md Section 13 requires each of them, and this build \
             determines no provenance",
            missing.join(", ")
        ));
    }
    let named: Vec<&str> = values.iter().filter_map(Option::as_deref).collect();
    // The width is matched rather than indexed: the five flags above and the
    // five fields below are the same five, or this refuses instead of guessing.
    let [run_id, toolchain, host, environment_lock, dependency_lock] = named.as_slice() else {
        return invalid_flag(&format!(
            "the run record needs {} values, {} were named",
            RUN_RECORD_FLAGS.len(),
            named.len()
        ));
    };
    commands::sim::fidelity(
        Some(dir),
        Some(&commands::sim::RunRecord {
            run_id,
            source_revision: source_revision.as_deref(),
            toolchain,
            host,
            environment_lock,
            dependency_lock,
        }),
    )
}

/// `sim multibody`'s flags, for [`refuse_unknown_flags`]. `--contact` is
/// listed so that the removal below, which names the formulation it selected,
/// is what refuses it rather than the scan's "unrecognized flag".
const MULTIBODY_VALUED_FLAGS: [&str; 9] = [
    "--tier",
    "--dt",
    "--steps",
    "--out",
    "--scene",
    "--limit-margin",
    "--integrator",
    "--actuation",
    "--contact",
];

fn run_multibody(flags: &[String]) -> i32 {
    // `--contact penalty|impedance` selected a legacy contact formulation that
    // the example's specifications replace, so it no longer exists. Rejecting
    // it explicitly rather than ignoring it: an old invocation that silently
    // ran a different simulation than it asked for would be worse than one
    // that fails.
    if flags.iter().any(|a| a == "--contact") {
        return invalid_flag(
            "--contact was removed: the per-point penalty contact it selected is a formulation \
             the example's specifications replace, not a fidelity option. There is one \
             simulation path. Use --actuation to choose how the model's declared drives are \
             applied",
        );
    }
    if let Err(message) = refuse_unknown_flags(
        flags,
        &MULTIBODY_VALUED_FLAGS,
        &["--floating", "--zero-torque"],
    ) {
        return invalid_flag(&message);
    }
    let floating = flags.iter().any(|a| a == "--floating");
    let zero_torque = flags.iter().any(|a| a == "--zero-torque");
    // `specs/09` section 12.2: a named tier is a bundle of knobs a run starts
    // from, and any explicit knob overrides it. `--tier rollout --dt 5e-4` is
    // therefore the rollout tier at a finer timestep, exactly as the section's
    // closing requirement asks.
    let tier = match flags
        .iter()
        .position(|a| a == "--tier")
        .map(|i| flags.get(i + 1))
    {
        None => None,
        Some(Some(v)) => match robot_sim::options::Tier::from_name(v) {
            Some(t) => Some(t),
            None => return invalid_flag("--tier expects rollout, reference or acceptance"),
        },
        Some(None) => return invalid_flag("--tier needs a value"),
    };
    let tier_options = tier.map(robot_sim::options::Tier::options);
    let dt_seconds = match parse_flag::<f64>(flags, "--dt") {
        Ok(dt) => dt.unwrap_or_else(|| {
            tier_options
                .as_ref()
                .map_or(MULTIBODY_DEFAULT_DT, |o| o.timestep.as_secs_f64())
        }),
        Err(message) => return invalid_flag(&message),
    };
    let steps = match parse_flag::<u32>(flags, "--steps") {
        Ok(Some(steps)) => steps,
        Ok(None) if floating => match commands::sim::default_steps(dt_seconds) {
            Ok(steps) => steps,
            Err(message) => return invalid_flag(&message),
        },
        Ok(None) => MULTIBODY_FIXED_BASE_STEPS,
        Err(message) => return invalid_flag(&message),
    };
    let out = match parse_flag::<PathBuf>(flags, "--out") {
        Ok(out) => out,
        Err(message) => return invalid_flag(&message),
    };
    let scene = match parse_flag::<PathBuf>(flags, "--scene") {
        Ok(scene) => scene,
        Err(message) => return invalid_flag(&message),
    };
    // `specs/09` section 12.1 makes every fidelity knob a per-run parameter.
    // `limit_margin` was reachable only from `SimOptions`, and the zero-torque
    // collapse is why it matters: with no margin a joint-limit row appears only
    // after the joint has crossed its stop, so 17 of the G1's 29 joints leave
    // their range under collapse loads, by up to 0.31 rad.
    let limit_margin = match parse_flag::<f64>(flags, "--limit-margin") {
        Ok(v) => v.unwrap_or(0.0),
        Err(message) => return invalid_flag(&message),
    };
    if !limit_margin.is_finite() || limit_margin < 0.0 {
        return invalid_flag("--limit-margin must be finite and non-negative");
    }
    // `specs/09` item 1: the integrator is a per-run knob.
    let integrator = match flags
        .iter()
        .position(|a| a == "--integrator")
        .map(|i| flags.get(i + 1))
    {
        None => tier_options
            .as_ref()
            .map_or(robot_sim::options::Integrator::SemiImplicitEuler, |o| {
                o.integrator
            }),
        Some(Some(v)) if v == "euler" => robot_sim::options::Integrator::SemiImplicitEuler,
        Some(Some(v)) if v == "implicitfast" => robot_sim::options::Integrator::ImplicitFast,
        Some(Some(v)) if v == "implicit" => robot_sim::options::Integrator::Implicit,
        Some(Some(v)) if v == "rk4" => robot_sim::options::Integrator::Rk4,
        Some(_) => {
            return invalid_flag("--integrator expects euler, implicitfast, implicit or rk4");
        }
    };
    let actuation = match flags
        .iter()
        .position(|a| a == "--actuation")
        .map(|i| flags.get(i + 1))
    {
        None => robot_sim::world::ActuationMode::Drives,
        Some(Some(v)) if v == "drives" => robot_sim::world::ActuationMode::Drives,
        Some(Some(v)) if v == "damping" => robot_sim::world::ActuationMode::Damping,
        Some(Some(v)) if v == "zero" => robot_sim::world::ActuationMode::Zero,
        Some(_) => {
            return invalid_flag("--actuation expects drives, damping or zero");
        }
    };
    commands::sim::multibody_scene_to(commands::sim::MultibodyRun {
        steps,
        dt_seconds,
        floating,
        zero_torque,
        out: out.as_deref(),
        scene: scene.as_deref(),
        actuation,
        limit_margin,
        integrator,
    })
}

fn run_eval(args: &[String]) -> i32 {
    match args.first().map(String::as_str) {
        Some("summarize") => commands::eval::summarize_cli(&args[1..]),
        Some("run") => commands::pipeline::eval_run(&args[1..]),
        Some("--bundle") => commands::bundle::eval_bundle(&args[1..]),
        Some(other) => unknown_subcommand("eval", other),
        None => usage_error("robot eval summarize <values...>"),
    }
}

/// Reads `flag`'s value. `Ok(None)` means the flag is absent, so a default may
/// apply. A present flag with a missing or unparsable value is an error, never a
/// silent default.
fn parse_flag<T: std::str::FromStr>(args: &[String], flag: &str) -> Result<Option<T>, String> {
    let Some(index) = args.iter().position(|a| a == flag) else {
        return Ok(None);
    };
    let Some(raw) = args.get(index + 1) else {
        return Err(format!("{flag} needs a value"));
    };
    raw.parse::<T>()
        .map(Some)
        .map_err(|_| format!("invalid {flag} value {raw:?}"))
}

/// Refuses the first flag-shaped argument in `args` that the calling command
/// reads no meaning from, naming it.
///
/// Every flag in this binary is found by equality — `position(|a| a == flag)`,
/// [`parse_flag`], `commands::pipeline`'s `flag` — so an argv word that is not
/// *exactly* a flag matched nothing and was dropped. Two words do that:
/// a misspelled or deleted flag, and a recognized flag fused to its value in
/// one word, as a shell quoting the two together or a script concatenating
/// strings produces. `robot sim multibody "--limit-margin 0.2"` therefore ran
/// at the **default** margin and reported a worst joint excursion of
/// 4.306e-1 rad over 18914 steps where the requested margin gives 1.092e-1
/// over 393 — plausible numbers from a setting the operator believes they
/// changed, printed with no error and no warning, and in that instance the
/// silently altered result of a measurement someone was taking. It is the
/// same silent success [`extra_argument`] closed for `robot replay <dir>
/// --svg out.svg`, and it is the reader's hole rather than one command's, so
/// every command whose arguments are flags checks them through here.
///
/// `valued` flags take the next argv word as their value, which is skipped
/// whatever it looks like, so a value may itself be flag-shaped;
/// `boolean` flags are read by presence alone. A word that is not
/// flag-shaped is left to the command: these slices also carry positional
/// arguments (`robot skills search <query...>`), and refusing those is a
/// different question from refusing a flag.
fn refuse_unknown_flags(args: &[String], valued: &[&str], boolean: &[&str]) -> Result<(), String> {
    let mut i = 0;
    while let Some(arg) = args.get(i).map(String::as_str) {
        if valued.contains(&arg) {
            i += 2;
        } else if boolean.contains(&arg) || !arg.starts_with("--") {
            i += 1;
        } else if let Some(fused) = fused_flag(arg, valued) {
            return Err(format!(
                "{fused} and its value are one argv word {arg:?}; pass them as two arguments"
            ));
        } else {
            return Err(format!("unrecognized flag {arg:?}"));
        }
    }
    Ok(())
}

/// The flag `arg` fuses to a value, when `arg` is a `valued` flag followed by
/// `=` or whitespace rather than the end of the word.
fn fused_flag<'a>(arg: &str, valued: &'a [&'a str]) -> Option<&'a str> {
    valued.iter().copied().find(|flag| {
        arg.strip_prefix(flag)
            .and_then(|rest| rest.chars().next())
            .is_some_and(|c| c == '=' || c.is_whitespace())
    })
}

fn invalid_flag(message: &str) -> i32 {
    eprintln!("error: {message}");
    EXIT_USAGE
}

fn not_implemented(command: &str, reason: Option<&str>) -> i32 {
    eprint!("`robot {command}` is not implemented in this revision");
    match reason {
        Some(r) => eprintln!(": {r}."),
        None => eprintln!("."),
    }
    EXIT_NOT_IMPLEMENTED
}

fn unknown_subcommand(group: &str, sub: &str) -> i32 {
    eprintln!("error: unknown {group} subcommand {sub:?}");
    EXIT_USAGE
}

fn usage_error(usage: &str) -> i32 {
    eprintln!("usage: {usage}");
    EXIT_USAGE
}

/// Refuses an argument past the last one a command takes, naming it.
///
/// `robot replay` reads `args[1]` as the run directory, and the arguments
/// after it used to be dropped. While the command had flags that was only
/// lax; once `--svg`, `--robot` and `--every` were deleted with the renderer
/// it became silent success: `robot replay <dir> --svg out.svg`, the
/// invocation a script written against the old command still carries, read
/// the dump, printed "timeline valid" and exited 0 without writing the file
/// it was asked for. An argument this build has no meaning for is a
/// malformed invocation, the same reading [`parse_flag`] gives a flag typed
/// with no value.
fn extra_argument(argument: &str, usage: &str) -> i32 {
    eprintln!("error: unexpected argument {argument:?}");
    usage_error(usage)
}

/// True when `path` starts at a command the usage table covers, so its
/// `--help` is answered from the table rather than by the command.
fn first_is_known(path: &[String]) -> bool {
    USAGE
        .iter()
        .any(|(name, _)| *name == path[0].as_str() || name.starts_with(&format!("{} ", path[0])))
}

/// The whole surface, one string so that the usage error on stderr and the
/// answer to `robot --help` on stdout cannot drift apart.
fn usage_text() -> String {
    let mut out = String::from("usage: robot <command> ...\n\nimplemented:\n");
    for (name, usage) in USAGE {
        // Group lines (`data`, `sim`, ...) are the `<a|b>` summaries; the
        // per-command lines below them carry the flags.
        if name.contains(' ')
            || !USAGE
                .iter()
                .any(|(n, _)| n.starts_with(&format!("{name} ")))
        {
            out.push_str("  ");
            out.push_str(usage);
            out.push('\n');
        }
    }
    out.push_str("\nany command path above also answers --help (or -h).\n");
    out.push_str("\nnamed in PLAN.md but not implemented yet (each refuses with its reason):\n");
    out.push_str("  robot deps, robot deploy\n");
    out
}

fn print_usage() {
    eprint!("{}", usage_text());
}

fn print_usage_to_stdout() {
    print!("{}", usage_text());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argv(words: &[&str]) -> Vec<String> {
        words.iter().map(|w| (*w).to_owned()).collect()
    }

    #[test]
    fn every_command_path_answers_its_own_help() {
        // The usage text promises "see each command's --help"; measured
        // before this existed, `robot --help` was `error: unknown command
        // "--help"` with exit 64, `robot train --help` was "train needs
        // --out <dir>", and `robot replay --help` tried to read `--help` as
        // a run directory. Help is an answer, so it exits 0.
        assert_eq!(run(&argv(&["--help"])), EXIT_OK);
        assert_eq!(run(&argv(&["-h"])), EXIT_OK);
        for (name, _) in USAGE {
            let path = argv(&name.split(' ').collect::<Vec<_>>());
            let mut with_help = path.clone();
            with_help.push("--help".to_owned());
            assert_eq!(run(&with_help), EXIT_OK, "robot {name} --help");
            let mut with_short = path;
            with_short.push("-h".to_owned());
            assert_eq!(run(&with_short), EXIT_OK, "robot {name} -h");
        }
    }

    #[test]
    fn help_does_not_hide_a_commands_own_refusal() {
        // A command this build does not implement answers with its reason,
        // which is more informative than a synopsis it cannot honour.
        assert_eq!(run(&argv(&["deploy", "--help"])), EXIT_NOT_IMPLEMENTED);
        assert_eq!(run(&argv(&["deps", "--help"])), EXIT_NOT_IMPLEMENTED);
        // And an unknown command is still unknown, not helped.
        assert_eq!(run(&argv(&["frobnicate", "--help"])), EXIT_USAGE);
    }

    #[test]
    fn the_usage_table_covers_every_dispatched_command() {
        // The table is what `--help` answers from, so a command missing
        // from it would promise help it cannot give.
        for command in [
            "data", "motion", "sim", "eval", "train", "replay", "adapt", "skills",
        ] {
            assert!(
                first_is_known(&argv(&[command])),
                "`robot {command}` has no usage entry"
            );
        }
        let text = usage_text();
        assert!(text.contains("robot train --out"), "{text}");
        assert!(text.contains("--help"), "{text}");
    }

    #[test]
    fn no_arguments_is_a_usage_error() {
        assert_eq!(run(&[]), EXIT_USAGE);
    }

    #[test]
    fn an_unknown_top_level_command_is_a_usage_error() {
        assert_eq!(run(&["frobnicate".to_owned()]), EXIT_USAGE);
    }

    #[test]
    fn a_named_but_unbuilt_command_reports_not_implemented_not_unknown() {
        assert_eq!(run(&["skills".to_owned()]), EXIT_USAGE);
        assert_eq!(run(&["deploy".to_owned()]), EXIT_NOT_IMPLEMENTED);
        assert_eq!(
            run(&["deps".to_owned(), "inventory".to_owned()]),
            EXIT_NOT_IMPLEMENTED
        );
    }

    #[test]
    fn data_inspect_without_a_path_is_a_usage_error() {
        assert_eq!(run(&["data".to_owned(), "inspect".to_owned()]), EXIT_USAGE);
    }

    #[test]
    fn sim_qualify_with_default_flags_runs() {
        assert_eq!(run(&["sim".to_owned(), "qualify".to_owned()]), 0);
    }

    fn sim(args: &[&str]) -> i32 {
        let mut full = vec!["sim".to_owned()];
        full.extend(args.iter().map(|s| (*s).to_owned()));
        run(&full)
    }

    #[test]
    fn sim_fidelity_runs_the_declared_battery_and_passes() {
        assert_eq!(sim(&["fidelity"]), 0);
    }

    /// A directory the fidelity manifest tests point `--out` at. Nothing is
    /// written to it: every case below is refused before the battery runs.
    fn unused_out_dir(name: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("robot-cli-fidelity-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn a_run_manifest_needs_an_out_directory_to_be_written_beside() {
        assert_eq!(
            sim(&[
                "fidelity",
                "--manifest",
                "--run-id",
                "r",
                "--toolchain",
                "t",
                "--host",
                "h",
                "--environment-lock",
                "l",
                "--dependency-lock",
                "d",
            ]),
            EXIT_USAGE
        );
    }

    #[test]
    fn a_run_manifest_refuses_to_be_written_with_a_field_it_was_not_given() {
        let dir = unused_out_dir("missing-fields");
        let path = dir.display().to_string();
        // Each of the five is required of every run by SPECS.md Section 13, and
        // this build determines none of them, so each absent one is refused by
        // name rather than filled in.
        assert_eq!(sim(&["fidelity", "--out", &path, "--manifest"]), EXIT_USAGE);
        // Given, but blank: a flag that names nothing counts as missing.
        assert_eq!(
            sim(&[
                "fidelity",
                "--out",
                &path,
                "--manifest",
                "--run-id",
                "r",
                "--toolchain",
                "   ",
                "--host",
                "h",
                "--environment-lock",
                "l",
                "--dependency-lock",
                "d",
            ]),
            EXIT_USAGE
        );
        // Typed with nothing after it, refused by name like every other flag.
        assert_eq!(
            sim(&["fidelity", "--out", &path, "--manifest", "--toolchain"]),
            EXIT_USAGE
        );
        assert!(!dir.exists(), "nothing is written by a refused invocation");
    }

    #[test]
    fn a_run_record_flag_without_the_manifest_flag_is_refused_not_ignored() {
        let dir = unused_out_dir("record-without-manifest");
        let path = dir.display().to_string();
        for flag in [
            "--run-id",
            "--toolchain",
            "--host",
            "--environment-lock",
            "--dependency-lock",
            "--source-revision",
        ] {
            assert_eq!(
                sim(&["fidelity", "--out", &path, flag, "value"]),
                EXIT_USAGE,
                "{flag} without --manifest"
            );
        }
        assert!(!dir.exists());
    }

    #[test]
    fn multibody_rejects_an_unknown_tier_and_a_missing_tier_value() {
        assert_eq!(sim(&["multibody", "--tier", "coarse"]), EXIT_USAGE);
        assert_eq!(sim(&["multibody", "--tier"]), EXIT_USAGE);
    }

    #[test]
    fn multibody_rejects_a_dt_that_is_not_finite_and_positive() {
        for dt in ["0", "-0.001", "NaN", "inf", "abc"] {
            assert_eq!(sim(&["multibody", "--dt", dt]), EXIT_USAGE, "dt {dt}");
        }
    }

    #[test]
    fn multibody_rejects_an_unparsable_or_zero_or_negative_steps() {
        for steps in ["0", "-5", "abc"] {
            assert_eq!(
                sim(&["multibody", "--steps", steps, "--dt", "0.0001"]),
                EXIT_USAGE,
                "steps {steps}"
            );
        }
    }

    #[test]
    fn multibody_rejects_a_flag_with_no_value() {
        assert_eq!(sim(&["multibody", "--dt"]), EXIT_USAGE);
        assert_eq!(sim(&["multibody", "--steps"]), EXIT_USAGE);
    }

    #[test]
    fn multibody_rejects_a_timestep_that_quantizes_to_zero_nanoseconds() {
        assert_eq!(
            sim(&["multibody", "--floating", "--dt", "1e-12"]),
            EXIT_USAGE
        );
        assert_eq!(
            sim(&["multibody", "--floating", "--dt", "1e-300"]),
            EXIT_USAGE
        );
    }

    #[test]
    fn multibody_rejects_a_floating_step_count_above_the_cap() {
        assert_eq!(
            sim(&["multibody", "--floating", "--dt", "1e-7"]),
            EXIT_USAGE
        );
    }

    #[test]
    fn qualify_rejects_invalid_flags_before_simulating() {
        assert_eq!(sim(&["qualify", "--dt", "0"]), EXIT_USAGE);
        assert_eq!(sim(&["qualify", "--steps", "-5"]), EXIT_USAGE);
        assert_eq!(sim(&["qualify", "--steps", "0"]), EXIT_USAGE);
    }

    #[test]
    fn parse_flag_distinguishes_absent_from_malformed() {
        let args: Vec<String> = ["--dt", "0.5", "--steps", "x"]
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        assert_eq!(parse_flag::<f64>(&args, "--dt"), Ok(Some(0.5)));
        assert_eq!(parse_flag::<f64>(&args, "--other"), Ok(None));
        assert!(parse_flag::<u32>(&args, "--steps").is_err());
    }

    /// Deleting a flag must turn its invocation into an error, not into an
    /// ignored argument: `robot replay <dir> --svg out.svg` exited 0 and
    /// wrote nothing. The refusal names the argument, and it comes before the
    /// run directory is read — which is why a missing directory alone is
    /// still the dump's `1` and not a usage error.
    #[test]
    fn an_argument_past_a_commands_last_one_is_refused_by_name_not_ignored() {
        let absent = "robot-cli-main-test-absent-run";
        let out = std::env::temp_dir().join("robot-cli-main-test-unwritten.svg");
        let out = out.to_str().unwrap();
        let _ = std::fs::remove_file(out);
        for extra in [
            vec!["--svg", out],
            vec!["--every", "10"],
            vec!["--robot", "g1-usd"],
            vec!["stray"],
        ] {
            let mut invocation = argv(&["replay", absent]);
            invocation.extend(argv(&extra));
            assert_eq!(run(&invocation), EXIT_USAGE, "robot replay {extra:?}");
        }
        assert!(
            !std::path::Path::new(out).exists(),
            "a refused replay wrote {out}"
        );
        assert_eq!(
            run(&argv(&["replay", absent])),
            commands::EXIT_FAILURE,
            "the run directory alone is still read"
        );
    }

    /// The reader's half of the refusal: which words are flags of a command,
    /// which are their values, and what each refusal says. A value is taken
    /// whatever it looks like, so a flag-shaped value is not an unknown flag.
    #[test]
    fn refuse_unknown_flags_tells_a_fused_flag_from_an_unknown_one_and_names_both() {
        let valued = ["--limit-margin", "--steps"];
        let boolean = ["--floating"];
        let ok = |words: &[&str]| refuse_unknown_flags(&argv(words), &valued, &boolean);
        assert_eq!(ok(&["--floating", "--steps", "3"]), Ok(()));
        assert_eq!(ok(&["--steps", "-3", "scene.usda"]), Ok(()));
        assert_eq!(ok(&["--limit-margin", "--floating"]), Ok(()));
        assert_eq!(
            ok(&["--steps"]),
            Ok(()),
            "a valueless flag is `flag needs a value`"
        );

        let fused = ok(&["--limit-margin 0.2"]).unwrap_err();
        assert!(
            fused.contains("--limit-margin 0.2") && fused.contains("two arguments"),
            "{fused}"
        );
        let equals = ok(&["--limit-margin=0.2"]).unwrap_err();
        assert!(equals.contains("--limit-margin=0.2"), "{equals}");
        let unknown = ok(&["--margin", "0.2"]).unwrap_err();
        assert!(
            unknown.contains("unrecognized flag") && unknown.contains("--margin"),
            "{unknown}"
        );
    }

    /// A flag fused to its value in one argv word is what a shell quoting the
    /// two together, or a script building the argument list by concatenation,
    /// hands over — and every flag here is found by equality, so it matched
    /// nothing and was dropped. `robot sim multibody "--limit-margin 0.2"`
    /// ran at the *default* margin (worst excursion 4.306e-1 rad over 18914
    /// steps against the asked-for margin's 1.092e-1 over 393), printed no
    /// error and no warning, and exited 0: the silently altered result of a
    /// measurement someone was taking. Both that shape and a flag-shaped
    /// argument this build does not read are now refused by name, before the
    /// model is loaded or the output directory is created.
    #[test]
    fn a_fused_or_unrecognized_flag_is_refused_by_name_not_silently_ignored() {
        let dir = std::env::temp_dir().join("robot-cli-main-test-fused-flag-out");
        let _ = std::fs::remove_dir_all(&dir);
        let out = dir.to_str().unwrap();
        for word in [
            "--limit-margin 0.2",
            "--limit-margin=0.2",
            "--steps 393",
            "--limit-margn",
            "--svg",
        ] {
            assert_eq!(
                sim(&[
                    "multibody",
                    word,
                    "--floating",
                    "--dt",
                    "0.001",
                    "--steps",
                    "2",
                    "--out",
                    out
                ]),
                EXIT_USAGE,
                "robot sim multibody {word:?}"
            );
            assert!(
                !dir.exists(),
                "a refused run wrote {} for {word:?}",
                dir.display()
            );
        }
        // Same reader, the other two `sim` subcommands.
        assert_eq!(sim(&["qualify", "--steps 10"]), EXIT_USAGE);
        assert_eq!(sim(&["qualify", "--tier", "rollout"]), EXIT_USAGE);
        assert_eq!(sim(&["fidelity", "--out=/dev/null"]), EXIT_USAGE);
        assert_eq!(sim(&["fidelity", "--manifest=yes"]), EXIT_USAGE);
        // And the no-flag `motion validate` path, which the dispatcher reaches
        // only when no argument is exactly `--reference`.
        assert_eq!(
            run(&argv(&[
                "motion",
                "validate",
                "robot-cli-main-test-absent.bvh",
                "--reference=r.csv"
            ])),
            EXIT_USAGE
        );
        // The flags each command does read are untouched: `--contact` keeps
        // the refusal that names the formulation it selected, rather than
        // becoming an unrecognized flag.
        assert_eq!(sim(&["multibody", "--contact", "penalty"]), EXIT_USAGE);
    }

    #[test]
    fn eval_summarize_runs_end_to_end() {
        let args = [
            "eval".to_owned(),
            "summarize".to_owned(),
            "1.0".to_owned(),
            "2.0".to_owned(),
        ];
        assert_eq!(run(&args), 0);
    }
}
