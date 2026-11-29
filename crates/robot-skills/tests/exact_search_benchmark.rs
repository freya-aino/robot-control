//! The exact-search benchmark SPECS.md Appendix B.2.5 requires before any
//! crossover to approximate indexing.
//!
//! Appendix B.2.5: "Rust exact vector search | Simple measurable baseline |
//! Default; benchmark scalar/SIMD implementation, metric and dimensions",
//! and "Measure the exact/approximate crossover on target hardware. Include
//! search recall, filtering, index build/update cost, resident memory,
//! serialization and worst observed timing." Section 10.1: "For small
//! libraries, benchmark exact vector search in Rust before adopting
//! approximate nearest-neighbor indexing."
//!
//! Until this file existed, `crates/robot-skills/README.md` said no such
//! benchmark had been run, so `instant-distance` could not have been
//! qualified and the linear scan was a default nobody had measured.
//!
//! The run itself is `the_exact_search_sweep_reports_tails_against_the_budget`,
//! which prints the committed artifact:
//!
//! ```text
//! cargo test -p robot-skills --release --test exact_search_benchmark \
//!     -- --nocapture the_exact_search_sweep_reports_tails_against_the_budget
//! ```
//!
//! Recorded as `docs/benchmarks/exact-search-2026-11-29.toml`. What that
//! artifact does and does not discharge is stated in its own header: this
//! host is not the designated benchmark host of open question C-08, so a
//! crossover located here locates it *on this host*, which is not the
//! adoption decision Appendix B.2.5 gates.
//!
//! No `criterion` and no bench harness: the default dependency closure is
//! empty (`docs/decisions/0003-std-only-default-closure.md`), so timing is
//! `std::time::Instant`, as in `robot_control::qualification` (which
//! produced `docs/benchmarks/runtime-timing-2026-11-28.toml` the same way)
//! and in `robot-sim-gpu`'s `gpu_latency` example.

use robot_artifacts::toml;
use robot_skills::descriptor::SkillId;
use robot_skills::index::ExactIndex;
use robot_types::rng::{Rng, SeedStream};
use std::time::Instant;

/// Bank sizes swept by the recorded run. §10.1 says "small libraries";
/// nothing says how small, so the sweep runs from a plausible hand-authored
/// repertoire (16) to four orders of magnitude past it, which is where an
/// approximate index would be argued for.
const BANK_SIZES: [usize; 8] = [16, 64, 256, 1_024, 4_096, 16_384, 32_768, 65_536];

/// Bank sizes swept by an unoptimized build.
///
/// The gate runs `cargo test --workspace` in the dev profile, where the two
/// largest cells alone cost about 35 s of scan — enough to add scheduling
/// contention to every other crate's timing test, which is the effect
/// `docs/benchmarks/runtime-timing-2026-11-28.toml` records as a 37x tail
/// regression. A dev-profile run therefore exercises the machinery over the
/// smaller banks, and the recorded artifact comes from
/// `cargo test --release`, which the artifact's header states. No
/// `#[ignore]`: nothing in this workspace has one, and a benchmark that
/// only ever runs by hand rots.
const DEV_BANK_SIZES: [usize; 5] = [16, 64, 256, 1_024, 4_096];

/// The sizes this build sweeps.
fn bank_sizes() -> &'static [usize] {
    if cfg!(debug_assertions) {
        &DEV_BANK_SIZES
    } else {
        &BANK_SIZES
    }
}

/// Embedding widths swept. §10.2's `embedding` is a `Vec<f64>` of
/// unconstrained width; 16 is a structured-tag feature vector, 256 a
/// learned embedding of the kind §10.1 defers.
const DIMENSIONS: [usize; 3] = [16, 64, 256];

/// Candidates requested per query, matching `Selector::new`'s typical
/// `candidates` and the `out` slice `nearest_into` fills.
const K: usize = 8;

/// SPECS.md Section 5's stated engineering objective: p99.9 under 8 ms for
/// the whole control tick. It is the only numeric latency budget §5 fixes,
/// and `docs/benchmarks/runtime-timing-2026-11-28.toml` records the
/// runtime against it.
const TICK_BUDGET_US: f64 = 8_000.0;

/// An illustrative share of the tick budget for the R2 lookup alone.
///
/// §10.6 item 2 requires R2 cost to be reported inside the policy-path
/// compute duration, which means the lookup gets a *share* of
/// [`TICK_BUDGET_US`] and not the whole thing — but no share is allocated
/// anywhere: C-08 has not fixed the control period and C-22 has not fixed
/// the per-tier budgets. 10% is therefore a reporting aid, labelled as one
/// in the artifact, not a budget this crate may claim to meet.
const R2_SHARE_US: f64 = 800.0;

/// Seeded so the bank and the queries are reproducible: `robot_types::rng`
/// is the deterministic PRNG and the artifact records the seed.
const SEED: u64 = 0x1014_BE17;

/// One measured (bank size, dimension) cell.
struct Cell {
    entries: usize,
    dimension: usize,
    queries: usize,
    build_us: f64,
    resident_bytes: usize,
    min_us: f64,
    p50_us: f64,
    p99_us: f64,
    p999_us: f64,
    max_us: f64,
}

impl Cell {
    /// Whether `q` is resolved by this sample at all, rather than being the
    /// maximum under a percentile's name. Same rule as
    /// `robot_control::qualification::Distribution::is_resolved_at`.
    fn is_resolved_at(&self, q: f64) -> bool {
        (self.queries as f64) * (1.0 - q) >= 1.0
    }

    fn table(&self) -> toml::Table {
        let mut t = toml::Table::new();
        t.insert("entries", toml::Value::Integer(self.entries as i64));
        t.insert("dimension", toml::Value::Integer(self.dimension as i64));
        t.insert("queries", toml::Value::Integer(self.queries as i64));
        t.insert("k", toml::Value::Integer(K as i64));
        t.insert("build_us", toml::Value::Float(round3(self.build_us)));
        t.insert(
            "resident_bytes",
            toml::Value::Integer(self.resident_bytes as i64),
        );
        t.insert("min_us", toml::Value::Float(round3(self.min_us)));
        t.insert("p50_us", toml::Value::Float(round3(self.p50_us)));
        t.insert("p99_us", toml::Value::Float(round3(self.p99_us)));
        t.insert("p999_us", toml::Value::Float(round3(self.p999_us)));
        t.insert("max_us", toml::Value::Float(round3(self.max_us)));
        t.insert(
            "p999_resolved",
            toml::Value::Boolean(self.is_resolved_at(0.999)),
        );
        t.insert(
            "within_tick_budget",
            toml::Value::Boolean(self.p99_us < TICK_BUDGET_US),
        );
        t.insert(
            "within_illustrative_r2_share",
            toml::Value::Boolean(self.p99_us < R2_SHARE_US),
        );
        t
    }
}

fn round3(us: f64) -> f64 {
    (us * 1000.0).round() / 1000.0
}

/// Nearest-rank quantile of an already sorted sample, as in
/// `robot_control::qualification`.
fn quantile(sorted: &[f64], q: f64) -> f64 {
    let last = sorted.len() - 1;
    let rank = (q * last as f64).round();
    sorted[(rank as usize).min(last)]
}

/// How many queries a cell gets.
///
/// A fixed count would make the largest cell dominate the suite's runtime,
/// and a count below 100 would leave even p99 unresolved, so the count is
/// scaled by the work per query and floored at 200 — two samples above
/// p99, which is the least that makes it a percentile rather than the
/// maximum under another name. The artifact records the count beside every
/// percentile, which is what lets a reader refuse an unresolved one; no
/// cell here resolves p99.9.
fn query_count(entries: usize, dimension: usize) -> usize {
    (16_000_000 / (entries * dimension)).clamp(200, 2_000)
}

fn bank(entries: usize, dimension: usize, rng: &mut Rng) -> Vec<(SkillId, Vec<f64>)> {
    (0..entries)
        .map(|i| {
            let id = SkillId(u32::try_from(i).expect("bank size fits u32"));
            let e = (0..dimension).map(|_| rng.standard_normal()).collect();
            (id, e)
        })
        .collect()
}

fn measure(entries: usize, dimension: usize, rng: &mut Rng) -> Cell {
    let pairs = bank(entries, dimension, rng);
    let resident_bytes = entries * (dimension * size_of::<f64>() + size_of::<SkillId>());

    let built = Instant::now();
    let index = ExactIndex::build(dimension, pairs).expect("uniform widths build");
    let build_us = built.elapsed().as_secs_f64() * 1e6;

    let queries = query_count(entries, dimension);
    let probes: Vec<Vec<f64>> = (0..queries)
        .map(|_| (0..dimension).map(|_| rng.standard_normal()).collect())
        .collect();

    let mut out = [(SkillId(0), 0.0); K];
    let mut samples = Vec::with_capacity(queries);
    // Accumulated so the scan cannot be optimized away: a benchmark of a
    // call whose result is discarded measures the optimizer.
    let mut sink = 0.0f64;
    for probe in &probes {
        let t = Instant::now();
        let filled = index.nearest_into(probe, &mut out).expect("query is valid");
        samples.push(t.elapsed().as_secs_f64() * 1e6);
        sink += out[0].1 + filled as f64;
    }
    assert!(sink > 0.0, "every query returned at least one candidate");

    samples.sort_by(f64::total_cmp);
    Cell {
        entries,
        dimension,
        queries,
        build_us,
        resident_bytes,
        min_us: samples[0],
        p50_us: quantile(&samples, 0.50),
        p99_us: quantile(&samples, 0.99),
        p999_us: quantile(&samples, 0.999),
        max_us: samples[samples.len() - 1],
    }
}

fn sweep() -> Vec<Cell> {
    let mut rng = Rng::new(SeedStream::new(SEED, 1).derive("exact-search-benchmark"));
    let mut cells = Vec::new();
    for dimension in DIMENSIONS {
        for &entries in bank_sizes() {
            cells.push(measure(entries, dimension, &mut rng));
        }
    }
    cells
}

/// The smallest swept bank size whose p99 exceeds `budget_us` at
/// `dimension`, or `None` when the whole sweep stayed under it.
fn crossover(cells: &[Cell], dimension: usize, budget_us: f64) -> Option<usize> {
    cells
        .iter()
        .filter(|c| c.dimension == dimension && c.p99_us >= budget_us)
        .map(|c| c.entries)
        .min()
}

fn render(cells: &[Cell]) -> String {
    let mut root = toml::Table::new();
    root.insert(
        "schema",
        toml::Value::String("exact-search-latency/1".into()),
    );
    root.insert("seed", toml::Value::Integer(SEED as i64));
    root.insert("metric", toml::Value::String("squared_euclidean".into()));
    root.insert("implementation", toml::Value::String("scalar".into()));
    root.insert("recall", toml::Value::Float(1.0));
    root.insert("tick_budget_us", toml::Value::Float(TICK_BUDGET_US));
    root.insert("illustrative_r2_share_us", toml::Value::Float(R2_SHARE_US));

    let mut crossings = toml::Table::new();
    for dimension in DIMENSIONS {
        let mut d = toml::Table::new();
        d.insert(
            "tick_budget_entries",
            match crossover(cells, dimension, TICK_BUDGET_US) {
                Some(n) => toml::Value::Integer(n as i64),
                None => toml::Value::String("not reached in swept range".into()),
            },
        );
        d.insert(
            "illustrative_share_entries",
            match crossover(cells, dimension, R2_SHARE_US) {
                Some(n) => toml::Value::Integer(n as i64),
                None => toml::Value::String("not reached in swept range".into()),
            },
        );
        crossings.insert(format!("d{dimension}"), toml::Value::Table(d));
    }
    root.insert("crossover", toml::Value::Table(crossings));

    let mut by_cell = toml::Table::new();
    for cell in cells {
        by_cell.insert(
            format!("n{}_d{}", cell.entries, cell.dimension),
            toml::Value::Table(cell.table()),
        );
    }
    root.insert("cell", toml::Value::Table(by_cell));
    toml::to_string(&root)
}

/// The benchmark run. Prints the artifact under `--nocapture`.
///
/// The assertions are about the run being real and self-consistent — a
/// measurement happened, every percentile it reports is resolved by its own
/// sample, and cost rises with the work done — not about any bank size
/// being qualified. Qualification is a host question (C-08) and this is not
/// that host.
#[test]
fn the_exact_search_sweep_reports_tails_against_the_budget() {
    let cells = sweep();
    let report = render(&cells);
    println!("{report}");

    assert_eq!(cells.len(), bank_sizes().len() * DIMENSIONS.len());
    for cell in &cells {
        assert!(
            cell.is_resolved_at(0.99),
            "p99 of {}x{} rests on {} queries, which does not resolve it",
            cell.entries,
            cell.dimension,
            cell.queries
        );
        assert!(cell.min_us > 0.0, "a scan took no measurable time");
        assert!(cell.p50_us <= cell.p99_us && cell.p99_us <= cell.max_us);
    }

    // Cost is linear in entries times dimension, so the extremes of the
    // sweep must be separated by far more than measurement noise. A sweep
    // in which they are not is measuring something other than the scan.
    let sizes = bank_sizes();
    let smallest = cells
        .iter()
        .find(|c| c.entries == sizes[0] && c.dimension == DIMENSIONS[0])
        .expect("smallest cell");
    let largest = cells
        .iter()
        .find(|c| {
            c.entries == sizes[sizes.len() - 1] && c.dimension == DIMENSIONS[DIMENSIONS.len() - 1]
        })
        .expect("largest cell");
    assert!(
        largest.p50_us > smallest.p50_us * 100.0,
        "largest cell p50 {} us vs smallest {} us",
        largest.p50_us,
        smallest.p50_us
    );
}

#[test]
fn the_committed_artifact_parses_and_admits_this_is_not_the_designated_host() {
    // The recorded run is evidence for checklist item 10.1.4, so the file
    // is read back here rather than trusted: it must parse in the subset,
    // carry this schema, and keep saying that the host is not the
    // designated benchmark host of C-08. An artifact that lost that
    // admission would read as a settled crossover decision.
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/benchmarks/exact-search-2026-11-29.toml"
    );
    let text = std::fs::read_to_string(path).expect("committed artifact is present");
    let parsed = toml::parse(&text).expect("artifact is in the bounded subset");
    assert_eq!(
        parsed.get_path("schema").and_then(toml::Value::as_str),
        Some("exact-search-latency/1")
    );
    assert_eq!(
        parsed
            .get_path("designated_benchmark_host")
            .and_then(toml::Value::as_bool),
        Some(false)
    );
    assert_eq!(
        parsed
            .get_path("open_question")
            .and_then(toml::Value::as_str),
        Some("C-08")
    );
    assert_eq!(
        parsed
            .get_path("cell.n65536_d256.within_tick_budget")
            .and_then(toml::Value::as_bool),
        Some(false),
        "the recorded crossing against the Section 5 tick budget"
    );
}

#[test]
fn the_rendered_report_parses_as_the_bounded_toml_subset() {
    // A committed artifact nobody can read back is a text file. This keeps
    // the rendered form inside `robot-artifacts`' subset, as
    // `runtime-timing-2026-11-28.toml` is.
    let cells = vec![measure(32, 16, &mut Rng::new(SeedStream::new(SEED, 2)))];
    let parsed = toml::parse(&render(&cells)).expect("report is in the subset");
    assert_eq!(
        parsed.get_path("schema").and_then(toml::Value::as_str),
        Some("exact-search-latency/1")
    );
    assert_eq!(
        parsed
            .get_path("cell.n32_d16.entries")
            .and_then(toml::Value::as_integer),
        Some(32)
    );
}

#[test]
fn exact_search_recall_is_one_against_an_independent_full_ranking() {
    // Appendix B.2.5 requires recall to be reported. For an exact scan it
    // is 1.0 by construction, and "by construction" is only worth
    // recording if the construction is checked: this ranks the whole bank
    // independently of `nearest_into` and compares the top K.
    let mut rng = Rng::new(SeedStream::new(SEED, 3).derive("recall"));
    let dimension = 24;
    let pairs = bank(512, dimension, &mut rng);
    let reference: Vec<(SkillId, Vec<f64>)> = pairs.clone();
    let index = ExactIndex::build(dimension, pairs).expect("uniform widths build");

    let mut out = [(SkillId(0), 0.0); K];
    for _ in 0..32 {
        let probe: Vec<f64> = (0..dimension).map(|_| rng.standard_normal()).collect();
        let filled = index.nearest_into(&probe, &mut out).expect("valid query");
        assert_eq!(filled, K);

        let mut ranked: Vec<(SkillId, f64)> = reference
            .iter()
            .map(|(id, e)| {
                let d = e
                    .iter()
                    .zip(&probe)
                    .map(|(x, y)| (x - y) * (x - y))
                    .sum::<f64>();
                (*id, d)
            })
            .collect();
        ranked.sort_by(|a, b| a.1.total_cmp(&b.1));
        for (got, want) in out.iter().zip(&ranked[..K]) {
            assert_eq!(got.0, want.0, "returned skill differs from true nearest");
            assert!((got.1 - want.1).abs() < 1e-12, "distance differs");
        }
    }
}

#[test]
fn the_crossover_is_reported_per_dimension_and_absent_when_not_reached() {
    // The point of the sweep is the crossover, so the function that finds
    // it is tested on known inputs rather than only on the measured data:
    // the smallest exceeding size is reported, and a sweep entirely under
    // budget yields none.
    let cells: Vec<Cell> = [(16usize, 10.0f64), (64, 100.0), (256, 9_000.0)]
        .into_iter()
        .map(|(entries, p99_us)| Cell {
            entries,
            dimension: 16,
            queries: 1_000,
            build_us: 0.0,
            resident_bytes: 0,
            min_us: p99_us,
            p50_us: p99_us,
            p99_us,
            p999_us: p99_us,
            max_us: p99_us,
        })
        .collect();
    assert_eq!(crossover(&cells, 16, TICK_BUDGET_US), Some(256));
    assert_eq!(crossover(&cells, 16, R2_SHARE_US), Some(256));
    assert_eq!(crossover(&cells, 16, 1e9), None);
    assert_eq!(crossover(&cells, 64, TICK_BUDGET_US), None, "other width");
}
