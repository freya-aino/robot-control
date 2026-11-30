//! Round-trip and transactional-publication tests for the pose frame dump.
//!
//! The dump is two files and a commit manifest: `frames.csv`, `frames.jsonl`
//! and `run.commit`. Nothing here renders — the project has no renderer, and
//! the golden-file test that pinned the deleted SVG output went with it.

use robot_types::time::{ClockId, Timestamp};
use robot_viewer::pose::{self, FrameDump, PoseError, PoseFrame};
use robot_viewer::{csv, jsonl};
use std::fs;
use std::path::{Path, PathBuf};

fn joints() -> Vec<String> {
    vec![
        "left_hip_pitch_joint".to_owned(),
        "left_knee_joint".to_owned(),
        "left_ankle_pitch_joint".to_owned(),
    ]
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "robot-viewer-pose-tests-{}-{name}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    dir
}

fn frame_at(step: u64) -> PoseFrame {
    PoseFrame {
        step,
        timestamp: Timestamp::sampling(step as i64 * 100_000, ClockId::Simulation),
        pelvis_position: [0.001 * step as f64, 0.0, 0.79],
        pelvis_quaternion: [1.0, 0.0, 0.0, 0.0],
        joint_angles: vec![0.01 * step as f64, -0.02, 0.5],
    }
}

fn write_run(dir: &Path, steps: u64) -> Result<u64, PoseError> {
    let mut dump = FrameDump::create(dir, &joints())?;
    for step in 1..=steps {
        dump.push(&frame_at(step))?;
    }
    dump.finish()
}

#[test]
fn a_repeated_run_writes_byte_identical_files() {
    let a = scratch("repeat-a");
    let b = scratch("repeat-b");
    write_run(&a, 25).unwrap();
    write_run(&b, 25).unwrap();
    for file in [pose::CSV_FILE, pose::JSONL_FILE] {
        assert_eq!(
            fs::read(a.join(file)).unwrap(),
            fs::read(b.join(file)).unwrap(),
            "{file} differs between identical runs"
        );
    }
    let _ = fs::remove_dir_all(&a);
    let _ = fs::remove_dir_all(&b);
}

#[test]
fn csv_and_jsonl_read_back_to_the_same_frames() {
    let dir = scratch("readback");
    write_run(&dir, 12).unwrap();
    let from_csv = csv::read_file(&dir.join(pose::CSV_FILE)).unwrap();
    let from_jsonl = jsonl::read_file(&dir.join(pose::JSONL_FILE)).unwrap();
    assert_eq!(from_csv.frames.len(), 12);
    assert_eq!(from_csv.frames, from_jsonl.frames);
    assert_eq!(from_csv.joints, joints());
    let timeline = from_jsonl.into_timeline().unwrap();
    assert_eq!(timeline.len(), 12);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn an_output_path_that_is_a_file_fails_before_any_step() {
    let dir = scratch("not-a-directory");
    // A regular file where the output directory must go makes the create fail,
    // before the output lock is taken and before any step is written.
    fs::write(&dir, b"not a directory").unwrap();
    let result = FrameDump::create(&dir, &joints());
    assert!(matches!(result, Err(PoseError::Io { .. })));
    let _ = fs::remove_file(&dir);
}

#[test]
fn a_dropped_dump_removes_its_partial_output() {
    let dir = scratch("drop-cleanup");
    {
        let mut dump = FrameDump::create(&dir, &joints()).unwrap();
        dump.push(&frame_at(1)).unwrap();
        dump.push(&frame_at(2)).unwrap();
        // No finish(): simulates an early error return from the caller.
    }
    assert!(!dir.join(pose::CSV_FILE).exists());
    assert!(!dir.join(pose::JSONL_FILE).exists());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_truncated_jsonl_file_is_rejected_with_no_partial_load() {
    let dir = scratch("truncated");
    write_run(&dir, 6).unwrap();
    let path = dir.join(pose::JSONL_FILE);
    let text = fs::read_to_string(&path).unwrap();
    let cut = &text[..text.len() - 9];
    fs::write(&path, cut).unwrap();
    assert!(jsonl::read_file(&path).is_err());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_line_boundary_truncated_jsonl_file_is_rejected_with_no_partial_load() {
    let dir = scratch("line-truncated-jsonl");
    write_run(&dir, 6).unwrap();
    let path = dir.join(pose::JSONL_FILE);
    let text = fs::read_to_string(&path).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    // Drop the footer line
    let cut = lines[..lines.len() - 1].join("\n") + "\n";
    fs::write(&path, cut).unwrap();
    assert!(jsonl::read_file(&path).is_err());

    // Drop last 2 frames and footer
    let cut_shorter = lines[..lines.len() - 3].join("\n") + "\n";
    fs::write(&path, cut_shorter).unwrap();
    assert!(jsonl::read_file(&path).is_err());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_corrupt_csv_file_is_rejected_with_no_partial_load() {
    let dir = scratch("corrupt-csv");
    write_run(&dir, 6).unwrap();
    let path = dir.join(pose::CSV_FILE);
    let text = fs::read_to_string(&path).unwrap();
    let corrupt = text.replacen("0.79", "NaN", 1);
    fs::write(&path, corrupt).unwrap();
    assert!(csv::read_file(&path).is_err());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_line_boundary_truncated_csv_file_is_rejected_with_no_partial_load() {
    let dir = scratch("line-truncated-csv");
    write_run(&dir, 6).unwrap();
    let path = dir.join(pose::CSV_FILE);
    let text = fs::read_to_string(&path).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    // Drop the footer line
    let cut = lines[..lines.len() - 1].join("\n") + "\n";
    fs::write(&path, cut).unwrap();
    assert!(csv::read_file(&path).is_err());

    // Drop last 2 frames and footer
    let cut_shorter = lines[..lines.len() - 3].join("\n") + "\n";
    fs::write(&path, cut_shorter).unwrap();
    assert!(csv::read_file(&path).is_err());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_csv_file_with_wrong_schema_marker_is_rejected() {
    let dir = scratch("wrong-marker-csv");
    write_run(&dir, 4).unwrap();
    let path = dir.join(pose::CSV_FILE);
    let text = fs::read_to_string(&path).unwrap();
    let corrupt = text.replacen(csv::SCHEMA_MARKER, "# robot-viewer.pose-frames v2", 1);
    fs::write(&path, corrupt).unwrap();
    assert!(csv::read_file(&path).is_err());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn wrong_footer_step_counts_are_rejected() {
    let dir = scratch("wrong-footer");
    write_run(&dir, 4).unwrap();

    let jsonl_path = dir.join(pose::JSONL_FILE);
    let jsonl_text = fs::read_to_string(&jsonl_path).unwrap();
    fs::write(
        &jsonl_path,
        jsonl_text.replace("\"steps\":4", "\"steps\":5"),
    )
    .unwrap();
    assert!(jsonl::read_file(&jsonl_path).is_err());

    let csv_path = dir.join(pose::CSV_FILE);
    let csv_text = fs::read_to_string(&csv_path).unwrap();
    fs::write(
        &csv_path,
        csv_text.replace("# end steps=4", "# end steps=5"),
    )
    .unwrap();
    assert!(csv::read_file(&csv_path).is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn an_empty_output_path_is_rejected_before_anything_is_written() {
    let result = FrameDump::create(Path::new(""), &joints());
    assert!(matches!(result, Err(PoseError::EmptyDirectory)));
}

#[test]
fn a_committed_run_loads_back_through_the_manifest() {
    let dir = scratch("committed-load");
    write_run(&dir, 5).unwrap();
    assert!(dir.join(pose::COMMIT_FILE).is_file());
    let log = pose::load_committed(&dir).unwrap();
    assert_eq!(log.frames.len(), 5);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn an_uncommitted_dump_is_not_loadable_and_leaves_no_staging_behind() {
    let dir = scratch("uncommitted");
    {
        let mut dump = FrameDump::create(&dir, &joints()).unwrap();
        dump.push(&frame_at(1)).unwrap();
    }
    assert!(!dir.join(pose::COMMIT_FILE).exists());
    assert!(matches!(
        pose::load_committed(&dir),
        Err(PoseError::NotCommitted { .. })
    ));
    assert!(
        !dir.join(".pose-staging").exists(),
        "staging directory was not removed on drop"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_dropped_dump_leaves_an_earlier_committed_run_untouched() {
    let dir = scratch("drop-keeps-committed");
    write_run(&dir, 4).unwrap();
    let before = fs::read(dir.join(pose::CSV_FILE)).unwrap();
    {
        let mut dump = FrameDump::create(&dir, &joints()).unwrap();
        dump.push(&frame_at(1)).unwrap();
        dump.push(&frame_at(2)).unwrap();
    }
    assert_eq!(fs::read(dir.join(pose::CSV_FILE)).unwrap(), before);
    let log = pose::load_committed(&dir).unwrap();
    assert_eq!(log.frames.len(), 4);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_rejected_create_leaves_an_earlier_committed_run_untouched() {
    let dir = scratch("bad-create-keeps-committed");
    write_run(&dir, 3).unwrap();
    let bad_joints = vec!["bad name\n".to_owned()];
    assert!(matches!(
        FrameDump::create(&dir, &bad_joints),
        Err(PoseError::InvalidJointName { .. })
    ));
    let log = pose::load_committed(&dir).unwrap();
    assert_eq!(log.frames.len(), 3);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_committed_run_without_its_manifest_is_not_loadable() {
    let dir = scratch("no-manifest");
    write_run(&dir, 3).unwrap();
    fs::remove_file(dir.join(pose::COMMIT_FILE)).unwrap();
    assert!(matches!(
        pose::load_committed(&dir),
        Err(PoseError::NotCommitted { .. })
    ));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_commit_manifest_with_a_wrong_marker_or_count_is_rejected() {
    let dir = scratch("bad-manifest");
    write_run(&dir, 3).unwrap();
    let manifest = dir.join(pose::COMMIT_FILE);
    let good = fs::read_to_string(&manifest).unwrap();

    fs::write(&manifest, good.replacen("v1", "v2", 1)).unwrap();
    assert!(pose::load_committed(&dir).is_err());

    fs::write(&manifest, good.replace("steps 3", "steps 4")).unwrap();
    assert!(pose::load_committed(&dir).is_err());

    fs::write(&manifest, good.replace("steps 3\n", "steps 3")).unwrap();
    assert!(pose::load_committed(&dir).is_err());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_second_commit_replaces_the_first_run_completely() {
    let dir = scratch("recommit");
    write_run(&dir, 6).unwrap();
    write_run(&dir, 2).unwrap();
    let log = pose::load_committed(&dir).unwrap();
    assert_eq!(log.frames.len(), 2);
    let _ = fs::remove_dir_all(&dir);
}

fn committed_bytes(dir: &Path) -> Vec<(String, Vec<u8>)> {
    let mut files = Vec::new();
    for name in [pose::CSV_FILE, pose::JSONL_FILE, pose::COMMIT_FILE] {
        files.push((name.to_owned(), fs::read(dir.join(name)).unwrap()));
    }
    files
}

#[test]
fn a_second_create_is_rejected_while_the_first_holds_the_directory() {
    let dir = scratch("exclusive");
    let first = FrameDump::create(&dir, &joints()).unwrap();
    let second = FrameDump::create(&dir, &joints());
    assert!(matches!(second, Err(PoseError::Locked { .. })));
    drop(first);
    assert!(!dir.join(".pose-staging").exists());
    FrameDump::create(&dir, &joints()).unwrap();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_rejected_second_create_does_not_remove_the_live_lock() {
    let dir = scratch("exclusive-keeps-lock");
    let mut first = FrameDump::create(&dir, &joints()).unwrap();
    assert!(FrameDump::create(&dir, &joints()).is_err());
    assert!(dir.join(".pose-staging").is_dir());
    first.push(&frame_at(1)).unwrap();
    assert_eq!(first.finish().unwrap(), 1);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_new_writers_staging_survives_after_the_previous_finish() {
    let dir = scratch("finished-drop-keeps-next-stage");
    let mut first = FrameDump::create(&dir, &joints()).unwrap();
    first.push(&frame_at(1)).unwrap();
    assert_eq!(first.finish().unwrap(), 1);

    let mut second = FrameDump::create(&dir, &joints()).unwrap();
    let mut second_frame = frame_at(1);
    second_frame.pelvis_position[0] = 9.0;
    second.push(&second_frame).unwrap();

    let staging = dir.join(".pose-staging");
    assert!(staging.is_dir());
    assert!(staging.join(pose::CSV_FILE).is_file());
    assert!(staging.join(pose::JSONL_FILE).is_file());
    assert!(staging.join("owner").is_file());
    assert_eq!(second.finish().unwrap(), 1);

    let committed = pose::load_committed(&dir).unwrap();
    assert_eq!(committed.frames.len(), 1);
    assert_eq!(committed.frames[0].pelvis_position[0], 9.0);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn concurrent_create_and_finish_only_refuses_contenders_as_locked() {
    use std::sync::{Arc, Barrier};
    use std::thread;

    const THREADS: usize = 3;
    const ITERATIONS: usize = 200;

    let dir = Arc::new(scratch("concurrent-finish"));
    let barrier = Arc::new(Barrier::new(THREADS));
    let mut workers = Vec::new();

    for _ in 0..THREADS {
        let dir = Arc::clone(&dir);
        let barrier = Arc::clone(&barrier);
        workers.push(thread::spawn(move || {
            barrier.wait();
            let mut committed = 0;
            for _ in 0..ITERATIONS {
                match FrameDump::create(&dir, &joints()) {
                    Ok(mut dump) => {
                        dump.push(&frame_at(1)).unwrap();
                        assert_eq!(dump.finish().unwrap(), 1);
                        committed += 1;
                    }
                    Err(PoseError::Locked { .. }) => {}
                    Err(error) => panic!("unexpected create error under contention: {error}"),
                }
            }
            committed
        }));
    }

    let committed = workers
        .into_iter()
        .map(|worker| worker.join().expect("writer thread panicked"))
        .sum::<usize>();
    assert!(committed > 0, "no writer committed a run");

    let log = pose::load_committed(&dir).unwrap();
    assert_eq!(log.frames.len(), 1);
    assert_eq!(log.frames[0].step, 1);
    let _ = fs::remove_dir_all(&*dir);
}

/// The commit's preflight must run *before* the earlier manifest is removed.
/// The blocker is a directory at `frames.csv`, a slot the commit renames onto
/// and the test does not have to take apart to produce: with the preflight,
/// `finish` fails with `run.commit` and both frame files still as committed;
/// without it, the manifest is removed, the rename onto the directory fails
/// anyway, and what is left is a directory `load_committed` can never accept
/// again. So the assertion that distinguishes the two is the surviving
/// manifest, taken before anything is restored — not `finish().is_err()`,
/// which both orders satisfy, and not a snapshot the fixture has repaired.
#[test]
fn a_failed_finish_keeps_the_committed_run_and_releases_the_lock() {
    let dir = scratch("failed-finish");
    write_run(&dir, 1).unwrap();
    let snapshot = |dir: &Path| -> Vec<(String, Vec<u8>)> {
        [pose::CSV_FILE, pose::JSONL_FILE, pose::COMMIT_FILE]
            .iter()
            .map(|name| ((*name).to_owned(), fs::read(dir.join(name)).unwrap()))
            .collect()
    };
    let before = snapshot(&dir);
    let mut dump = FrameDump::create(&dir, &joints()).unwrap();
    dump.push(&frame_at(1)).unwrap();
    dump.push(&frame_at(2)).unwrap();
    let blocker = dir.join(pose::CSV_FILE);
    let csv_bytes = fs::read(&blocker).unwrap();
    fs::remove_file(&blocker).unwrap();
    fs::create_dir(&blocker).unwrap();
    assert!(dump.finish().is_err());
    assert!(
        dir.join(pose::COMMIT_FILE).is_file(),
        "the failed commit removed the earlier run's manifest"
    );
    assert_eq!(
        fs::read(dir.join(pose::JSONL_FILE)).unwrap(),
        before[1].1,
        "the failed commit published a frame file"
    );
    assert!(!dir.join(".pose-staging").exists());
    fs::remove_dir(&blocker).unwrap();
    fs::write(&blocker, csv_bytes).unwrap();
    assert_eq!(snapshot(&dir), before);
    FrameDump::create(&dir, &joints()).unwrap();
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(target_os = "linux")]
fn owner_record(pid: u32, boot: &str) -> String {
    let namespace = fs::read_link("/proc/self/ns/pid").unwrap();
    format!(
        "pid {pid}\nnamespace {}\nboot {boot}\n",
        namespace.display()
    )
}

#[cfg(target_os = "linux")]
fn current_boot() -> String {
    fs::read_to_string("/proc/sys/kernel/random/boot_id")
        .unwrap()
        .trim()
        .to_owned()
}

#[test]
#[cfg(target_os = "linux")]
fn a_stale_staging_directory_of_a_dead_run_is_reclaimed() {
    let dir = scratch("stale-reclaim");
    let stale = dir.join(".pose-staging");
    fs::create_dir_all(&stale).unwrap();
    fs::write(
        stale.join("owner"),
        owner_record(2147483646, &current_boot()),
    )
    .unwrap();
    fs::write(stale.join(pose::CSV_FILE), "left over\n").unwrap();
    let mut dump = FrameDump::create(&dir, &joints()).unwrap();
    dump.push(&frame_at(1)).unwrap();
    assert_eq!(dump.finish().unwrap(), 1);
    assert!(!dir.join(".pose-staging").exists());
    assert_eq!(pose::load_committed(&dir).unwrap().frames.len(), 1);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[cfg(target_os = "linux")]
fn a_stale_owner_from_another_boot_is_refused_and_kept() {
    let dir = scratch("other-boot");
    let staging = dir.join(".pose-staging");
    fs::create_dir_all(&staging).unwrap();
    fs::write(
        staging.join("owner"),
        owner_record(2147483646, "00000000-0000-0000-0000-000000000000"),
    )
    .unwrap();
    fs::write(staging.join(pose::CSV_FILE), "kept\n").unwrap();
    let result = FrameDump::create(&dir, &joints());
    assert!(matches!(result, Err(PoseError::Locked { .. })));
    assert_eq!(
        fs::read_to_string(staging.join(pose::CSV_FILE)).unwrap(),
        "kept\n"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_bare_pid_owner_without_namespace_is_refused_and_kept() {
    let dir = scratch("bare-pid");
    let staging = dir.join(".pose-staging");
    fs::create_dir_all(&staging).unwrap();
    fs::write(staging.join("owner"), "pid 2147483646\n").unwrap();
    let result = FrameDump::create(&dir, &joints());
    assert!(matches!(result, Err(PoseError::Locked { .. })));
    assert!(staging.join("owner").is_file());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_staging_directory_with_a_live_owner_is_refused_and_kept() {
    let dir = scratch("live-owner");
    let staging = dir.join(".pose-staging");
    fs::create_dir_all(&staging).unwrap();
    fs::write(staging.join("owner"), "pid 1\n").unwrap();
    fs::write(staging.join(pose::CSV_FILE), "in progress\n").unwrap();
    let result = FrameDump::create(&dir, &joints());
    assert!(matches!(result, Err(PoseError::Locked { .. })));
    assert_eq!(
        fs::read_to_string(staging.join(pose::CSV_FILE)).unwrap(),
        "in progress\n"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_staging_directory_without_an_owner_is_refused_and_kept() {
    let dir = scratch("no-owner");
    let staging = dir.join(".pose-staging");
    fs::create_dir_all(&staging).unwrap();
    assert!(matches!(
        FrameDump::create(&dir, &joints()),
        Err(PoseError::Locked { .. })
    ));
    assert!(staging.is_dir());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_directory_at_frames_csv_stops_create_and_keeps_the_commit() {
    let dir = scratch("csv-dir-preflight");
    write_run(&dir, 3).unwrap();
    let before = committed_bytes(&dir);
    let csv = dir.join(pose::CSV_FILE);
    fs::remove_file(&csv).unwrap();
    fs::create_dir(&csv).unwrap();
    assert!(FrameDump::create(&dir, &joints()).is_err());
    fs::remove_dir(&csv).unwrap();
    fs::write(&csv, &before[0].1).unwrap();
    assert_eq!(committed_bytes(&dir), before);
    let _ = fs::remove_dir_all(&dir);
}

/// `prepare` proves the output directory accepts a new file before any frame
/// is written, by creating and removing `.pose-probe-<pid>`. A directory
/// already sitting at that exact path is the one way to reach that probe and
/// fail it from outside: the output lock is taken first, so anything that
/// makes `dir` reject a new file in general (see the read-only case below)
/// fails earlier, at the staging directory, and never reaches `prepare`.
/// The probe's name is this crate's own and not public, so if it changes this
/// test fails loudly rather than quietly stopping to test anything.
#[test]
fn a_write_probe_that_cannot_be_created_fails_create_and_keeps_the_commit() {
    let dir = scratch("probe-blocked");
    write_run(&dir, 3).unwrap();
    let before = committed_bytes(&dir);
    let probe = dir.join(format!(".pose-probe-{}", std::process::id()));
    fs::create_dir(&probe).unwrap();
    assert!(matches!(
        FrameDump::create(&dir, &joints()),
        Err(PoseError::Io { .. })
    ));
    fs::remove_dir(&probe).unwrap();
    assert_eq!(committed_bytes(&dir), before);
    assert!(!dir.join(".pose-staging").exists());
    // With the probe path clear again the same create succeeds, so it was the
    // probe that refused and not the committed run or the lock.
    FrameDump::create(&dir, &joints()).unwrap();
    let _ = fs::remove_dir_all(&dir);
}

/// A read-only output directory is refused, and the committed run is left as
/// it was. This is refused at the output lock (`fs::create_dir` of the staging
/// directory), not by the write probe — the probe's own coverage is the test
/// above. The previous version of this test made only the deleted `svg/`
/// subdirectory read-only, which is why it used to reach the probe.
#[cfg(unix)]
#[test]
fn an_unwritable_output_directory_fails_create_and_keeps_the_commit() {
    use std::os::unix::fs::PermissionsExt;
    let dir = scratch("readonly-dir");
    write_run(&dir, 3).unwrap();
    let before = committed_bytes(&dir);
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o555)).unwrap();
    let probe = dir.join(".write-check");
    let writable = fs::File::create(&probe).is_ok();
    let _ = fs::remove_file(&probe);
    let result = FrameDump::create(&dir, &joints());
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
    if writable {
        // Running as root: permission bits do not restrict writes, so there is
        // nothing to refuse. The committed run must still be untouched.
        drop(result);
    } else {
        assert!(result.is_err());
    }
    assert_eq!(committed_bytes(&dir), before);
    assert!(!dir.join(".pose-staging").exists());
    let _ = fs::remove_dir_all(&dir);
}
