# robot-skills

Skill descriptors, exact retrieval, and the R1 and R2 tiers of SPECS.md
§10.6. **R0 is not here**: offline corpus retrieval for training data
(§9.7) belongs to `robot-learn`'s offline track, and the exclusion gate
enforces that no control-path crate can reach it.
Depends on `robot-types` and `robot-artifacts` (the bounded TOML subset, and
`manifest::load_from_blob` loading a skill library from a content-addressed,
checksum-verified blob).

## What's here

| Module | Contents |
| --- | --- |
| `descriptor` | `SkillDescriptor`: the typed, authoritative record of §10.2 |
| `manifest` | The `skill-manifest/1` TOML format (ADR 0016): a skill library's typed descriptors on disk, round-tripping exactly; unknown keys, duplicates and invalid fields refused by name. `load_from_blob` reads one from a content-addressed `BlobStore` blob, checksum-verified by the store, with the failing layer named (`Store`, `NotText`, `Manifest`) |
| `index` | `ExactIndex<K = SkillId>`: brute-force nearest-neighbor search, with a zero-allocation `nearest_into` for the R2 path. The key defaults to `SkillId`, so every caller here and in `robot-control` is unchanged |
| `tiers` | `WorkingSet` (R1, generation-tagged, immutable) and `Router` (R2, resident, stale-generation-rejecting). `try_install`/`try_switch_to` name the refusal (`RoutingRejection`), and every install, query and switch is tallied by outcome and by reason in `RouterCounts`. `try_install_at` records the R1-to-R2 decision age and refuses a working set already past its freshness limit; `decision_age` is the R2 reading |
| `selection` | `Selector`, the R2 decision. Recovery or the protective response comes first when falling, preempting dwell. Then nearest resident candidates, an out-of-distribution distance, a confidence margin, and `GuardTable` feasibility over `FeasibilityState` (stance, joint speed, support, actuator health, opponent distance), where an unknown guard fails closed. Then transition contracts, minimum dwell and hysteresis. A switch carries a `RecurrentAction::Reset` contract. Accepted proposals expire. Rejections are counted by reason and switches by skill in fixed arrays. Guards return a three-valued `GuardVerdict`, so a guard that cannot see its signal is refused as `MissingSignal` rather than counted as measured infeasibility, and ten built-in fail-closed guards (`selection::guards`) cover §10.1's seven signals. A protective decision takes the displaced skill *out* of control — `state.current` cleared, its standing proposal revoked, the identity kept in `state.displaced` as a record — so that skill returns only as a `Switch` that passed the out-of-distribution gate, the confidence margin and its own guards on the state as it is then, carrying the `Reset` contract; `stats.displacements` and `stats.rearms` count the two halves, separately from `fallbacks` |
| `cache` | `ExpertCache`: activation checks (schema, checksum, normalizer, memory budget) in §10.3's order, admission and eviction, and an optional explicit expiry — `with_expiry` makes every admission carry a timestamp, `expire` evicts the stale, `age_of` reports a resident expert's age. `Stager` validates off the control thread with non-blocking `poll` |
| `catalog` | §10.1's optional Markdown catalog: TF-IDF lexical search with no model call. `compose` can only reorder numerical candidates, never add one. `disagreements` flags prose that contradicts the typed contact assumption |

## Why exact search, and why it's zero-allocation on R2

SPECS.md §10.1: "For small libraries, benchmark exact vector search in Rust
before adopting approximate nearest-neighbor indexing." That benchmark has
now been run — `tests/exact_search_benchmark.rs`, recorded as
`docs/benchmarks/exact-search-2026-11-29.toml` — and `ExactIndex` stays a
plain linear scan on the strength of it rather than as an unexamined
default. The sweep runs 16 to 65536 descriptors at embedding widths 16, 64
and 256, k = 8, with `std::time::Instant` (no `criterion`: ADR 0003). In
the regime §10.1 describes, exact search is not close to a deadline: 256
descriptors of width 64 cost a p50 of 6.5 us and a p99 of 7.8 us per
query, against §5's 8 ms tick budget. A lookup's p99 first crosses that
budget at 65536 descriptors of width 256 (p50 9579 us, p99 10401 us); at
width 64 the largest swept bank is still at a p99 of 2157 us, and at width
16 at 532 us.

What the run does **not** do is settle the crossover to approximate
indexing, and the artifact says so in its own header. It ran on a developer
laptop, not the designated benchmark host of open question C-08; the bank
is seeded Gaussian noise, because no skill corpus exists in this
repository; nothing measured `instant-distance` or any other approximate
candidate, so no recall loss is on record to trade the exact scan's latency
against; and §10.6 item 2 gives R2 a *share* of the tick that C-22 has not
allocated, so the artifact's 800 us column is labelled illustrative. The
`[~]` on checklist item 10.1.4 is that residue.

§10.6 item 1 is stricter for the R2 tier specifically: "An R2 lookup MUST... NOT read a
file, query a database, compute an embedding, allocate, or block."
`ExactIndex::nearest_into` writes into a caller-supplied fixed buffer and
is the only query path `tiers::Router` calls.

### One scan, two callers, still two mechanisms

`ExactIndex` is now generic in its key, defaulting to `SkillId`. The reason is
SPECS.md §9.7.2 item 7, which makes exact search the default implementation
for the *offline* experience retrieval of §9.7 as well: `robot_learn::retrieval`
keys this same benchmarked scan by its own `FragmentKey` rather than adding a
second index with a second latency profile to measure. Nothing about the R0/R1/R2
path changed — no caller was edited, no test was edited, and the ranking is
asserted to be identical under either key by
`the_same_scan_ranks_a_non_skill_key_identically`.

Sharing the code is not sharing the claim. §9.7's opening paragraph forbids
describing retrieval that produces training data and retrieval that produces a
runtime decision as one mechanism or sharing a measurement between them, so the
benchmark artifact above remains a statement about the R2 tier only; the offline
retriever's cost has not been measured and is not in it.

## Decisions worth knowing

**R2 allocates nothing.** The selector's candidate buffer, descriptor
table, guard table and counters are sized at R1. A decision reads only
resident data (§10.6 item 1).

**The router says why, not just no.** §10.2 requires rejection reasons and
routing frequency to be logged. The selector has always counted its own
reasons and switches in fixed arrays (`RoutingStats`), but the router's
`install` and `switch_to` returned a bare `bool`, so a caller could see
that routing had failed without learning whether R1 had never published a
working set, had published a stale one, or had published one that did not
hold the candidate. `Router::try_install` and `Router::try_switch_to` now
return `RoutingRejection`, and `Router::counts()` reports installs, queries
and switches split into accepted and refused, plus refusals by reason.

Three details worth knowing. The stale-generation case reuses
`robot_types::tier::CrossingRejection::StaleGeneration` rather than
restating it, because installing a working set *is* an R1-to-R2 crossing.
An empty query result stays `Ok(0)` — §10.6 item 6 requires R2 to retain
the current controller rather than fail — but it now records *why* it was
empty. And the selector maps the router's reason into its own log, so
`Rejection::NoWorkingSet` (a pipeline failure) is no longer counted as
`Rejection::NotResident` (a working-set composition failure); the two were
previously indistinguishable in the counters.

Counting costs nothing on the deadline path: the counters are `Cell<u64>`
in a fixed-size struct, written through `&self` so the `&self` query path
needs no mutable borrow, saturating rather than wrapping so a long run
cannot make a taken path look untaken. `install` and `switch_to` are
retained in `bool` form for existing callers and delegate to the checked
forms, so neither skips the counters.

**Decision age is measured, and an unmeasurable one is refused.** §10.6
item 2 requires R2's compute duration to be reported "separately from
decision age", and item 5 permits a cache "only with an explicit expiry and
a recorded decision age", because "a cache without an expiry is a stale
decision with better latency, which is not an improvement". Nothing here
could measure an age at all, so: `WorkingSet::published_at` records when R1
produced the set, `Router::try_install_at` performs the crossing and
returns *and* records the age, refusing one already older than the caller's
limit as `CrossingRejection::Expired`, and `Router::decision_age(now)` is
the R2 reading, which keeps growing while the same working set stays
installed. A working set with no publication time, or one whose clock
disagrees with the control process's, is refused by name
(`RoutingRejection::NoPublicationTime`, `CrossingRejection::ClockMismatch`)
rather than reported as age zero — a zero that means "unknown" is the
stale-decision hazard wearing a number.

The same applies to `ExpertCache`, which is §10.3's artifact staging cache
rather than a retrieval cache, but carries the identical hazard: a resident
expert that has aged out is a stale decision with better latency.
`with_expiry` declares one; a cache that declares an expiry then *refuses*
the timestampless `admit` with `StageError::ExpiryRequired`, because an
entry nobody can age is an entry nobody can expire. An entry whose clock
disagrees with `now` counts as stale, since an age that cannot be computed
is not evidence of freshness.

**No retrieval-result cache exists, and none was invented.** Item 5 is
permissive: it governs "caching a previous retrieval result", and neither
R1 nor R2 caches one — every R2 query runs against the resident index. The
clause is therefore satisfied by not caching, not by machinery. If a
retrieval cache is ever added it must carry both an expiry and a recorded
age, and the pieces above are what it would use.

**A missing signal is refused, and refused *distinguishably*.** §10.1
lists seven physical signals, and the filter now carries all of them —
`contact_mode` and `reach_fraction` were the two it lacked. More
importantly, `Guard` returns `GuardVerdict::{Pass, Fail, Unavailable}`
rather than a bool, so the three ways a candidate can be unacceptable stay
apart: a guard measured its signal and refused (`Rejection::Infeasible`), a
guard could not see its signal (`Rejection::MissingSignal`), or the
descriptor named a guard nobody implements (also `Infeasible` — a check
nobody wrote is not a check that passed). The first is physics; the second
is a perception or wiring defect; a stack that logs them in one slot cannot
tell a blind robot from a constrained one.

Fail-closed is a property of shipped code here, not advice to callers:
`GuardTable::builtin()` wires ten guards that each return `Unavailable` for
an absent or non-finite reading, `ContactMode::default()` is `Unknown`, and
`FeasibilityState::default()` is the maximally unknown state — a test
asserts no built-in guard passes on it. A caller may still register its own
guards; these are the ones this crate tests.

**The out-of-distribution gate binds the candidate that gets committed.**
It used to examine only the nearest candidate, which meant a skill far
outside the calibrated range could be selected whenever the nearer ones
were rejected for other reasons — in the test fixture, the recovery skill
at squared distance 2401 under a limit of 4. The gate is now applied per
candidate inside the selection loop; the nearest-candidate check remains as
an early exit, which is sound because the buffer is distance-sorted. What
is *not* claimed: `ood_distance` and `min_margin` are per-deployment
configuration, and no calibration record exists for either.

**An in-control skill is retained across both gates, and tenure is not a
credential.** §10.2 clause 2: a skill in control "MUST NOT be unseated
solely because the out-of-distribution distance of this tick's query, or
the separation of this tick's two best candidates, crosses a declared
threshold"; what unseats it is a falling or emergency-override state,
another candidate that passes every check, a withdrawal under §5.1 item 8,
or a fault or supervisor decision. Clause 3: once control is interrupted
the way back is a fresh decision re-running every check the first
commitment faced, with no grace period. That is what `Selector::decide`
does, in all three of its retention paths — the nearest-candidate early
exit, the `Keep` answered for an incumbent further down the buffer before
that candidate's own threshold test, and the confidence margin skipped
when the incumbent is one of the two compared — but it did so by statement
order and nothing pinned it, so a refactor could have inverted the policy
with every test still green (ADR 0033, whose first implementable unit this
was). One test now holds both clauses in one fixture: retention asserted
by `Decision` *and* by the counters, so a hoisted gate that answered
`Keep` by refusing the incumbent is a failure, and the same skill, once
displaced, asserted to return only as a full `Switch { recurrent: Reset }`.
Hoisting the per-candidate gate above the `current` arm fails it on the
counter (`OutOfDistribution` 2 against 0) with the other 47 tests passing.
No threshold value is asserted to be correct by it.

**Unknown guards fail closed.** A descriptor naming an initiation guard no
code implements is not feasible. Prose or a name is not a check.

**Falling is not a guard-posture problem.** §10.4: "Guard posture is not a
universal fallback when already falling." When falling, the configured
recovery skill is taken if its own guards pass, preempting dwell.
Otherwise the selector returns `Protective`, the robot-specific response
the caller runs.

**The catalog cannot widen the choice.** §10.1: the Markdown descriptor
"MUST NOT replace [numerical retrieval] or relax any feasibility check".
`compose` reorders the numerical candidates and nothing else, and
feasibility runs afterwards.

## What is not here

- **Learned embeddings.** §10.1 adds them "only when they improve a
  measured outcome", and no such measurement exists.
- **A re-arming delay.** A skill displaced by a protective decision is
  held back by the checks, not by a timer: there is no cool-off period
  before it may be selected again, because a duration would be a
  calibration value and no calibration record exists for one (the same
  reason `ood_distance` and `min_margin` carry none). The consequence is
  deliberate: re-arming happens on the first tick the skill re-qualifies,
  and never on a tick it does not.
- **The §10.5 design comparison.** It needs trained experts at equal
  budgets. The counters it reports from (routing frequency, rejections,
  fallbacks) are here.

## Testing

`cargo test -p robot-skills`: 54 tests (measured 2026-11-29 in this worktree: 49 passed, 0 failed in the lib unit tests, plus 5 in `tests/exact_search_benchmark.rs`; the 49th is `index.rs`'s new key-generality test. Previously 53 at c03c8b0 with `cargo test -p robot-skills --offline`: 48 passed, 0 failed in the lib unit tests, plus 5 passed, 0 failed in `tests/exact_search_benchmark.rs`; 0 doc tests; working tree carried the benchmark edits), including the manifest round trip
through a content-addressed blob and the refusal cases naming the layer
that saw them (missing blob, non-text blob, wrong format). The tests are distributed over the source files as below, counted 2026-11-29 with `grep -c '#\[test\]' crates/robot-skills/src/*.rs crates/robot-skills/tests/*.rs` at c03c8b0 (working tree dirty, so the revision alone does not identify the code counted); the counts sum to 54 (11+16+8+5+5+3+1+5), matching the measured total. The earlier "8 are the original ones" split was removed: it could not be checked against the code, and the file already had 18 tests by its second commit (7ed2390), so it did not describe any state the file can be compared with.
- `tiers.rs`: 11 (router outcome counting, decision age and expiry, generation rejection, empty working set, non-resident switch);
- `selection.rs`: 16 (guards and missing signals, switching with a reset contract, dwell, out-of-distribution and unknown-guard rejections, recovery and the protective response, displaced-skill return, retention of an in-control skill across both gates);
- `cache.rs`: 8 (expiry at admission and eviction, the memory budget, each activation check, off-thread staging);
- `manifest.rs`: 5;
- `index.rs`: 5 (nearest-neighbor ordering, dimension validation, empty-index report, and identical ranking under a non-`SkillId` key);
- `catalog.rs`: 3 (TF-IDF ranking, composition that never adds a candidate, prose/typed disagreement);
- `descriptor.rs`: 1;
- `tests/exact_search_benchmark.rs`: 5 (the recorded sweep, exact recall against an independent full ranking, the crossover reported per dimension and absent when not reached, the rendered report parsing in the bounded TOML subset, and the committed artifact read back from disk still admitting it is not the designated benchmark host). The sweep runs in every `cargo test`: a dev-profile build sweeps to 4096 descriptors so it cannot contend with other crates' timing tests, and the recorded artifact comes from the `--release` run named in the file's module docs.
