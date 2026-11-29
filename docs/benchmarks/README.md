# Benchmarks

Recorded measurement runs. Each file is one run on one host: SPECS.md
Section 3 does not let a measurement transfer to another machine, another
fixture or another version, so every file names what it ran on and what it
does *not* establish.

A file here is evidence for a claim only to the extent that its own
"what this does not show" section allows. None of these is a hard-real-time
guarantee; SPECS.md Section 5 says so explicitly about scheduling
measurements.

| File | What it measures | Admits |
| --- | --- | --- |
| `runtime-timing-2026-11-28.toml` | Control-loop tick timing on the host clock, unloaded | Nothing yet — the load is not representative (see the file) |
| `batch-throughput-2026-11-29.toml` | Environment steps per second for the CPU batch runner, on the pendulum and on the vendored G1 standing, physics alone and through a PPO collection phase | Nothing yet — the host is undesignated (open question C-08), so no runtime target is met or missed (see the file) |

Reports are produced by `robot_control::qualification`, whose
`TimingCollector` and `TimingReport` render the bounded TOML of
`robot-artifacts`. The run that produced the current file is the
`a_host_clock_run_measures_the_three_quantities_and_resolves_p999` test in
`crates/robot-control/src/qualification.rs`:

```
HOSTNAME=$(hostname) cargo test -p robot-control a_host_clock_run -- --nocapture
```

The throughput record is produced by `robot_learn::throughput`, whose
`ThroughputRun::to_table` renders the same `robot-artifacts` TOML, from the
two measurement tests in `crates/robot-learn/tests/batch_throughput_run.rs`:

```
HOSTNAME=$(hostname) \
ROBOT_BENCH_PENDULUM_INSTANCES=16 ROBOT_BENCH_PENDULUM_TIMESTEPS=2000 \
ROBOT_BENCH_G1_INSTANCES=4 ROBOT_BENCH_G1_TIMESTEPS=200 \
cargo test -p robot-learn --release --test batch_throughput_run \
    -- --nocapture --test-threads=1
```

Those sizes are overrides; the workspace gate runs the same tests at smaller
defaults, and the record carries both under `[gate]` so the two are never
confused. `the_recorded_throughput_artifact_is_the_arithmetic_of_its_own_run`
in the same file reads the committed record back and recomputes every rate
from the step count and elapsed time beside it, so a hand-edited figure
fails the gate.

A test is not an operator command, which is the honest limitation of this
directory today: the `robot runtime qualify` CLI surface that would make
this an operator-run artifact with a run manifest is not implemented.
