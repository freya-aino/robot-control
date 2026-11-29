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
| `exact-search-2026-11-29.toml` | `ExactIndex::nearest_into` query latency over 16–65536 descriptors at embedding widths 16, 64 and 256 | That exact search has now been benchmarked at all (SPECS.md Appendix B.2.5, checklist 10.1.4) — not the crossover decision to approximate indexing, which waits on the C-08 host and a real skill corpus |
| `batch-throughput-2026-11-29.toml` | Environment steps per second for the CPU batch runner, on the pendulum and on the vendored G1 standing, physics alone and through a PPO collection phase | Nothing yet — the host is undesignated (open question C-08), so no runtime target is met or missed (see the file) |
| `dispatch-static-vs-dyn-2026-11-29.toml` | The generic, monomorphized control path against a trait-object formulation of the same work: per-forward-pass and per-tick cost with tails, and the monomorphization cost in symbol bytes | That the comparison has now been made at all (SPECS.md Appendix D.1, checklist D.1-c) — and it is a null result: the forward-pass difference changes sign between repetitions, the per-tick difference is about 1 ns whose sign is opposite between two builds that differ only in a formatting helper, and the two `tick` bodies are byte-identical — so no size or speed benefit may be claimed from the dispatch choice either way |

Reports are rendered through the bounded TOML of `robot-artifacts` and
produced by a test, because the default dependency closure admits no bench
harness (`docs/decisions/0003-std-only-default-closure.md`). The
control-loop file comes from `robot_control::qualification`'s
`TimingCollector` and `TimingReport`, via the
`a_host_clock_run_measures_the_three_quantities_and_resolves_p999` test in
`crates/robot-control/src/qualification.rs`:

```
HOSTNAME=$(hostname) cargo test -p robot-control a_host_clock_run -- --nocapture
```

The exact-search file comes from
`crates/robot-skills/tests/exact_search_benchmark.rs`:

```
cargo test -p robot-skills --release --test exact_search_benchmark -- --nocapture \
    the_exact_search_sweep_reports_tails_against_the_budget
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

The dispatch record comes from `crates/robot-control/tests/dispatch_benchmark.rs`:

```
HOSTNAME=$(hostname) cargo test -p robot-control --release \
    --test dispatch_benchmark -- --nocapture --test-threads=1
```

Its `[size]` table is the one figure in this directory a test did not
produce: a running test cannot inspect its own monomorphizations, so those
counts are read off the compiled binaries with `nm` by the commands the
record states, and
`the_recorded_dispatch_artifact_is_the_arithmetic_of_its_own_run`
recomputes every byte figure derived from them.

A test is not an operator command, which is the honest limitation of this
directory today: the `robot runtime qualify` CLI surface that would make
this an operator-run artifact with a run manifest is not implemented.
