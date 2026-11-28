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

Reports are produced by `robot_control::qualification`, whose
`TimingCollector` and `TimingReport` render the bounded TOML of
`robot-artifacts`. The run that produced the current file is the
`a_host_clock_run_measures_the_three_quantities_and_resolves_p999` test in
`crates/robot-control/src/qualification.rs`:

```
HOSTNAME=$(hostname) cargo test -p robot-control a_host_clock_run -- --nocapture
```

A test is not an operator command, which is the honest limitation of this
directory today: the `robot runtime qualify` CLI surface that would make
this an operator-run artifact with a run manifest is not implemented.
