# robot-devtools

Development-time automation, the evidence ledger and the dependency
knowledge base, per SPECS.md §§2.3.1 and 13.1, plus the offline part of
attached-agent robot discovery (§7.7) and the assisted-sampling discipline
of §9.5 (U2). Depends on `robot-types`,
`robot-artifacts` — the latter for what it was reserved for: publishing
knowledge-base snapshots as content-addressed artifacts (`publish`,
`devtools kb-publish`), and for hashing a discovery run's inputs — and
`robot-model`, which is where the robot description, its importers and the
vendored fixtures live.

This crate is developer/CI-only tooling: nothing under `robot-control` or
any other shipping crate depends on it.

## What's here

| Module | Contents |
| --- | --- |
| `knowledge_base` | `KnowledgeBaseEntry`, `Citation`, `require_citation`, `update_version`/`refresh` |
| `fault_record` | `FaultRecord`, `Resolution`, `DependencyVersion`: §13 item 17's fault records, joining symptom, measurement, resolution, dependency version and episode records. `close` refuses a closure with no measurement, no resolution or no linked episode (row A-27); `update_dependency_version` reopens a closed record, because a closure is evidence about the one version it was made against |
| `exclusion_gate` | `excluded_names_in_lock`, `foreign_packages_in_tree`, `devtools_dependents`: the text checks behind the `exclusion-gate` binary |
| `services_gate` | `check_record`, `check_services`: the §2.4 `robot-service/1` checks over `services/*/service.toml` (rows A-51 and A-52; ADR 0017), run by the same `exclusion-gate` binary |
| `sources_gate` | The `data-source/1` half of the same registry (ADR 0021): datasets as records — class `dataset`, scope locked to `motion-only`, content pinned by `content_digest` under the same evidence rule as an image digest; the gate binary routes each `services/*/service.toml` by its `format` line |
| `inventory` | `lock_inventory` (Cargo.lock as the §13.1 primary key), the `kb-store/1` `Store` (entries with kind and dependencies, fault records), `orphans`, `sweep` (version change marks an entry and its dependents stale, transitively), local `search`, `ledger_cites_kb` |
| `ledger` | Evidence-ledger rows from every table with a `State` column, and `diff`: added, removed and changed rows, promotions classed by Section 3's order, and promotions with no admitting artifact flagged as unsupported |
| `extension_points` | `declared_in_specification`, `listed_in_guide`, `compare`: the extension-point table of SPECS.md §9.3 against the list `docs/multi-agent-integration.md` carries for its provider class, compared name by name and in order. Every disagreement is reported, not the first, and a renamed section or a missing list is a mismatch rather than silent agreement — §9.8 added three seams in one change, which is the drift this exists to catch |
| `discovery` | The offline, simulated and web-representable part of §7.7's attached-agent discovery method: `source` (the four classes, their fixed ranking, `resolve` with every disagreement listed and nothing averaged), `candidate` (a `CandidateProfile` that is validated under §7.1 and cannot become a `RobotProfile`, its binding to one description and one firmware version, and the activation check), `enumeration` (tests parsed out of §14 and §9.1 and classified), `sampling` (seeded kinematic workspace sampling inside the declared limits), `probe` (item 3's refusal gate and quarantine, with no motion path), `report` (attribution, input hashes, seeds, not-attempted sections) and `capability` (one feature gate per capability, all off). Run it with `devtools discover` |
| `sampling` | §9.5's assisted sampling: `proposal` (the seven kinds of item 1, a `Proposal` with no numeric field and no ordering, and a score-shaped name refused by name), `origin` (tool, model identity and version, request parameters, date — each absence a state with a reason), `admission` (`admit`, the only producer of an `AdmittedProposal`: the §9.3 capability manifest, the ablation plan and the separate feature flag) and `fixture` (the `proposal-set/1` record a producer is driven from). Availability is behind the `assisted-sampling` feature, off by default |
| `publish` | `publish_knowledge_base`: snapshots `docs/kb/knowledge-base.toml` byte-for-byte into a `robot_artifacts::BlobStore` and returns the `ContentId`, so a ledger row or automation-log entry can cite one exact knowledge-base state by identity. The snapshot is data about tooling, never evidence; `ledger_cites_kb` still refuses a ledger row citing the base |

The `devtools` binary runs them: `kb-sweep [--write]`, `kb-search
<words>`, `kb-publish <store-dir>`, `ledger-diff <old> <new>` and
`discover`. It exits 1 on a finding: stale
entries left unwritten, orphans, the ledger citing the base, or an
unsupported promotion. `docs/kb/knowledge-base.toml` is the store. It has
no entries, because the default build has no third-party crate and no
hardware has been commissioned, so there is nothing cited to record.

## The exclusion gate (SPECS.md §2.1 item 4, row A-25; ADR 0013)

`cargo run -q -p robot-devtools --bin exclusion-gate` exits 1 if any of
these holds, printing each violation: an excluded runtime (Python
bindings, PyTorch, JAX, the reference simulator, CycloneDDS crate names or prefixes) is in
`Cargo.lock` under any feature; the feature-off default closure reported
by `cargo tree --workspace -e normal` contains a package that is not a
workspace path package; or a crate other than this one lists
`robot-devtools` under `[dependencies]` or `[build-dependencies]`
(`[dev-dependencies]` is allowed, because it ships in nothing). The same
binary also runs the §2.4 services gate: every directory under
`services/` must hold a `service.toml` that is a valid `robot-service/1`
record — unknown keys, a class other than `development-tool`, a pinned
image digest below `code_inspected`, or a qualified record without its
`Containerfile` are each refused by name (row A-51). An absent or empty
`services/` directory passes: the class is admissible, not mandatory.
Exit 2 means the inputs could not be gathered. `devenv test` runs it
before the test suite, and `devenv.nix` declares it as a git hook on
`Cargo.*`, `devenv.*` and `services/` changes, so §2.2 item 6's "no
branching or parsing in a Nix script" holds: the Nix side is a one-line
alias.

## Attached-agent discovery (SPECS.md §7.7, rows A-47 to A-50)

`discovery` is the part of §7.7 that needs no hardware, no network and no
model. `devtools discover` runs it on the vendored G1: it imports the
OpenUSD layers, builds a candidate profile, resolves every claimed value
against the fixed source ranking, enumerates the applicable tests out of
§14 and §9.1, records the tool, the hash of every input and the seeds, and
exits 1 because activation is blocked — which is the standing state.

**Why it lives here.** §7.7: the offline, simulated and web parts "are
development tooling under U1 of Section 2.3.1", and "no part of the method
runs in the control path, in the supervisor of Section 12.1, or on a robot
host". §2.3 puts U1 in this crate and makes an edge to it from
`robot-control`, `robot-hardware` or `robot-skills` a policy violation. The
module was in `robot-model` until 2026-11-29, and `robot-control`,
`robot-hardware` and `robot-supervisor` all depend on `robot-model`, so it
was reachable from the control path. Here it is not, and the exclusion gate
asserts it crate by crate (row A-25) — which is also what makes row A-50's
"no write path to an activated profile" structural rather than a promise.

**Three structures, not three sentences.**

- A `CandidateProfile` is built *from* a validated `RobotProfile` and copies
  what the report needs. It exposes no accessor returning a `RobotProfile`,
  so `RobotProfile::activate` and every control-path writer that takes a
  profile are unreachable from anything discovery hands out. The best
  `activation_check` can return is `ActivationReadiness`, which carries no
  payload at all.
- `probe::request_probe` has **no outcome that permits a probe**: both
  variants of `ProbeOutcome` are refusals, and the three that mean the
  request itself was unsafe (wrong width, no dry run, past a declared limit
  or its margin) consume the candidate into a `QuarantinedCandidate` that
  has no accessor giving it back. Item 3's motion path does not exist and is
  not admissible until C-29 is decided.
- Item 12's four capabilities are four cargo features, none in `default`.
  The code behind them is always compiled — so the workspace clippy and test
  gates check it — and the feature decides availability while a
  `CapabilitySet` decides what one run requested. Asking for a capability
  this build lacks is refused by name, never silently downgraded, because a
  run that believed it sampled and did not would report an empty workspace
  as a measured one.

**What it refuses rather than guesses.** A joint with no declared position
limit cannot be sampled (spanning it over ±pi would be sampling outside the
declared limits while claiming to be bounded by them); a forward-kinematics
failure stops the run rather than shrinking the envelope; two sources in
different units conflict rather than being converted; a unit §7.1 states no
agreement tolerance for (mass, inertia) requires exact agreement rather than
an invented one; a web claim supplied while web research is not enabled is
refused, because carrying it would contradict the report's own
"not attempted"; and a claim filed under the wrong source class is refused,
because item 1 ranks by class.

**What is not implemented.** Item 3's probe (motion path — C-29). Item 6's
retrieval: `Source::WebDocument` is representable with everything item 6
requires recorded, and nothing fetches one. Source class (b): representable,
and there is no commissioning transport here. Item 5 enumerates tests and
runs none, so every entry is "not run" and no entry can be "passed" without
an evidence-ledger artifact. The Section 9.1 contact bound on sampling is
recorded as `ContactBound::NotApplied`: this crate has no simulator, so the
sampled envelope is the kinematic one.

**A-47 to A-50 are not closed by this.** Closing a row needs an artifact in
`docs/ledger/evidence-ledger.md`. What a future row could cite: the two
reproducibility tests, the `devtools discover` output on the vendored G1,
and the test counts below.

## Assisted sampling (SPECS.md §9.5, §2.3.1 U2)

`sampling` is the U2 half of §2.3.1 — "offline design and sampling
assistance" — and it is a discipline plus a record, not a model client. **No
model is called anywhere in this workspace and none should be.** What exists
is: what a proposal may be, how it enters, what is recorded about where it
came from, and a producer driven from a file or a test fixture. Nothing here
claims that a model-generated proposal has been evaluated, and nothing here
measures one.

**Why it lives here.** §6: "assisted sampling (U2) is an offline producer of
configurations consumed by `robot-learn`, `robot-tasks` and `robot-persona`,
with no reverse dependency", and an edge to it from `robot-control`,
`robot-hardware`, `robot-skills` or any bundle-producing crate "is a policy
violation, detectable by the exclusion gate of §2.1 and asserted by row
A-25". This is the one crate in the workspace that *no* crate may depend on:
`exclusion_gate::devtools_dependents` fails the build on any
`[dependencies]` or `[build-dependencies]` edge to it, and the gate runs on
every commit. Containment is therefore structural and visible to a gate that
compares crate edges. A module inside a crate the control path depends on
would not have been containment — that is exactly the
`robot_model::discovery` defect found and fixed this week — and §9.5 item 5
("nothing in the deployed bundle of §7.4 may call it") needs no promise.
`no_consumer_of_a_proposal_has_a_dependency_edge_back_to_this_crate` reads
the committed manifests and additionally refuses *any* mention of this crate
in the three consumers, since §6 gives U2 no reverse dependency at all where
U1's clause exempts `[dev-dependencies]`.

U1, U2 and U3 share this crate and share nothing else: §2.3.1 forbids
conflating the three "in a decision record, a feature flag or a dependency
line", so `sampling` has its own `assisted-sampling` feature and its own
`ToolIdentity`/`ModelIdentity` rather than reusing `discovery::report`'s, and
`admit` refuses a consuming method whose own feature gate *is* this crate's
U2 feature (`AdmissionRefusal::ConflatedFeatureGate`).

**What makes a score unexpressible (item 1).** Four structures, not a
sentence:

- A `Proposal` has no numeric field. Its parameters are `(Name, String)`
  pairs holding the text a configuration would carry, and a numeric value in
  a record is refused (`FixtureError::NonTextValue`) rather than coerced, so
  there is nothing to order a set by.
- Neither `Proposal` nor `ProposalSet` nor `ProposalKind` implements
  `PartialOrd`, and `a_proposal_implements_no_ordering` asserts that with a
  compile-time probe — a later `#[derive(PartialOrd)]` fails a test instead
  of quietly admitting a ranking.
- A parameter key or subject using a whole token from `SCORE_LIKE_TOKENS`
  (`score`, `weight`, `rank`, `best`, `preferred`, `confidence`, … 29 of
  them) is `ProposalError::ScoreLikeName`, naming the key and the token. The
  record parser applies the same check first, so a refusal names the key as
  the file spells it. Whole-token matching keeps `scoreboard_zone` usable.
- `ProposalSet::new` discards the order it was given and stores its members
  by kind and subject, so neither file order nor call order can smuggle a
  preference past the first three.

`Proposal::note` is prose, recorded and never parsed; prose can say anything
and nothing branches on it. What is prevented is a *machine-readable*
preference.

**How a proposal enters (item 2).** `admit` is the only producer of an
`AdmittedProposal` and requires all four things §9.5 item 2 names: a
`robot_types::capability::CapabilityManifest` for the consuming method,
validated against that crate's own declared Cargo features; an `AblationPlan`
naming the baseline, the configuration carrying the proposal, the metric and
the equal budget; this crate's separate `assisted-sampling` feature; and the
expected claim, which `CapabilityManifest::validate` refuses blank. A method
declaring `FeatureGate::Baseline` is refused (`UngatedMethod`): §9.6 item 3
keeps the default feature set the qualified baseline, so a proposal cannot
enter as part of it. An `AdmittedProposal`'s `evidence_state()` is
`unverified`, is not a field and has no setter — "an imported idea whose only
support is that a model suggested it … licenses nothing".

**How the ablation is checked.** Two halves, and only one of them is ours.
The removability half is checked, not asserted: `assisted-sampling` is absent
from `default` (read out of this crate's own `Cargo.toml` by
`the_assisted_sampling_feature_is_not_in_the_default_feature_set`, the
pattern `robot-learn`'s manifest test uses), no other feature enables it, and
no crate may depend on this one — so the default workspace build *is* the run
with the proposal path removed, and
`the_default_build_refuses_to_admit_a_well_formed_proposal` asserts that a
proposal well formed in every other respect is still refused by name. The
private `admissibility` check is tested in the default build too, so the
ablation removes the path's availability rather than its tests. The measured
half — baseline against variant — is a measurement this crate does not make:
`AblationPlan` carries no result and has no field one could be written into,
and under `docs/multi-agent-integration.md` class C the agent proposing a
training distribution (C5) is not the agent measuring it (C7).

**What the origin record refuses (item 4).** `ProposalOrigin` carries tool,
model identity and version, request parameters and date, and nothing in it is
discovered: no clock, no environment variable, no revision lookup, per ADR
0036 — a test scans the module's own source for those constructs. Refused by
name: a blank model identity (`MissingModelIdentity`; there is no
`"unknown"` model), a model with no version (`MissingModelVersion` — "a
hosted model is not reproducible by recording its name", §13), "no model"
with no reason (`UnexplainedModelAbsence`), a named model with no request
parameters (`ModelWithoutRequestParameters`), a named model with neither a
pinned snapshot nor a reason for the absence of one, an empty
request-parameter list offered as an absence state, a blank tool or tool
version, and a malformed or impossible date (`2023-02-29` included). A record
that both names a model and declares none is refused rather than read with
one half winning. The origin is emitted as bare-key annotations that
round-trip through an `robot_artifacts::ArtifactManifest`, which is §13's run
record that item 4 asks the origin to be written into.

**What is not implemented here.** No model client, no scheduler and no
`devtools` subcommand: U2 is admissible and idle under C-15/C-18, and nothing
in this repository enables it. §9.5 item 3 (the held-out set is defined
independently of any proposer) is not enforced here — admission does not
inspect a proposal against a held-out set, because the held-out structures
live in `robot-tasks`, `robot-artifacts` and `robot-types` and this crate
must not depend on the first of those. §9.5 item 6 (negative results are
retained) has no store here: an ablation that produced no improvement is an
evidence-ledger row, and `AblationPlan` deliberately cannot hold the outcome.
Admission does not check that the consuming method's crate matches
`ProposalKind::consumer`; that mapping is a record of §6's reading, not a
rule §9.5 states.

## Why an uncited entry can't be used

SPECS.md §13.1: "Every entry MUST be cited and attributed... An uncited
entry is a note, and a note MUST NOT be read as a specification."
`KnowledgeBaseEntry::require_citation` is the only way to read an entry as
usable, and it refuses an entry with `citation: None` — there is no second
path (e.g. trusting `claim` directly) that skips the check.

## Why staleness can't be forgotten

SPECS.md §13.1: "A firmware, driver, crate or robot-profile change marks
every dependent entry stale, exactly as it demotes a claim under Section
3. A stale entry is visibly stale, not silently wrong." `update_version` is
the only method that changes an entry's `version` field, and it
unconditionally sets `stale = true` in the same call — there is no code
path that changes the version without also flagging staleness.
`require_citation` also refuses a stale entry even if it still has a
citation from before the version change, so staleness can't be bypassed by
reusing an old citation; only `refresh` (which requires a new `Citation`)
clears it.

## What's not implemented

- **Hosted CI.** The gate and the `devtools` commands run wherever
  `devenv test` or a developer runs them. No hosted CI exists.
- **Generated ledgers.** The ledger and the automation log are still
  written by hand. `ledger-diff` checks a change to them; it does not
  author one.

## Testing

`cargo test -p robot-devtools` — 143 tests, 46 of them in `discovery` and 47
in `sampling`; `--features assisted-sampling` is 144 (two admission tests
that need the capability available, less the default-build refusal test), and
`--all-features` is 148, the further four being the discovery
workspace-sampling tests (a seeded envelope that repeats, a different stream
that does not, an unknown link and an empty plan, and the floating base's
limitless free joint). Fault records: a new record is
open with no measurement and no episode; a closure without a measurement,
an episode or a resolution is refused; episodes are linked once and are
queryable; a dependency version change reopens a closed record; and
re-recording the same version changes nothing. Publishing: a snapshot
round-trips byte-identically under its own content hash and deduplicates
on republish, a missing input is refused naming its path, and the
committed base publishes. Exclusion gate: an excluded
runtime in a lockfile reported once, look-alike names pass, only workspace
path packages pass the tree check, a normal or build dependency on this
crate fails while a dev-dependency passes, and violations name their
clause. Knowledge base: an uncited entry refused, a
cited fresh entry accepted, a version change both marking an entry stale
and causing `require_citation` to refuse it even with its old citation
still attached, and `refresh` restoring usability with a new citation and
version.

The ledger and knowledge-base tooling adds tests for:
- reading the lockfile inventory with its origin;
- staleness propagating to dependents and surviving a round trip;
- orphans, search, and ledger citations of the base;
- ledger rows and an unsupported promotion;
- a demotion needing no artifact.

`ledger-diff` run on the committed ledger against the working copy reports
one renamed row and no unsupported promotion.

Discovery adds tests for: the fixed ranking and its declaration; the
highest-ranked source supplying the value with no mean of the two appearing
anywhere; a web-only value marked a proposal; different units conflicting
instead of converting; §7.1's stated tolerance separating storage precision
from disagreement; a unit with no stated tolerance requiring exact
agreement; a NaN claim never agreeing; quantity-ordered output so two runs
agree; every §14 row of the committed specification classifying with no
findings; A-47 to A-50 and A-19/A-20 getting the class they need; an unknown
cited section reported rather than defaulted; a missing section being a
finding rather than an empty pass; the §9.1 benchmark list read out of its
sentence; "passed" needing an artifact; the G1 candidate carrying 29 joints'
limits and every link's mass, centre of mass and inertia; a profile that
fails §7.1 validation not becoming a candidate; the binding going stale on
either version; a decision record needing the robot, both versions and its
acceptance; no committed decision record authorizing any activation; the
four probe refusals and their quarantine; the two reproducibility runs; the
not-attempted sections; a misfiled claim; a web claim refused while the
capability is off; and no shipping crate reaching this crate.

Assisted sampling adds tests for: a proposal implementing no ordering (with
the probe itself checked against `u8`); eight score-shaped parameter names
and a score-shaped subject refused by name; `scoreboard_zone` kept; a
proposal with no parameters, a blank value, a blank note and a duplicated
parameter each refused; a set discarding the order it was given; an empty set
and a repeated subject refused; all seven kinds of item 1 parsing and naming
a consumer; the token list lowercase, duplicate-free and case-insensitive on
input; a model identity with no name and with no version refused; an absence
with no reason refused; a named model with no request parameters refused; an
unpinned provider making the origin not replayable; every item-4 field
present as a bare annotation key a run record writes back; an origin
surviving a round trip through an `ArtifactManifest`'s TOML; eight malformed or
impossible dates; the module's own source carrying no clock, environment or
process call; request parameters held in key order with duplicates and an
empty list refused; a hand-written record parsing with its absences stated; a
record round-tripping through its own text; a scored record refused naming
the key in the file; a numeric parameter refused rather than coerced; unknown
keys in `[origin]` and in `[[proposal]]`; an unknown kind; an origin silent
about the model, about a snapshot and one that both names a model and denies
it; a model record's request parameters, replayability and round trip; a
model record with no version; a record read from a file and a missing one
refused by path; another `format`; two proposals for one subject; a baseline
feature gate and this crate's own U2 gate refused at admission; a manifest
whose gate the consuming crate does not declare; an incomplete and a
self-comparing ablation plan; `AblationPlan` having no field a result could
occupy; the feature declared, absent from `default` and enabled by no other
feature; the default build carrying nothing; and no consumer crate naming
this one. With `--features assisted-sampling`: an admitted proposal is
`unverified` and carries its whole origin, and an ungated method is still
refused.

## R0 containment (SPECS.md §10.6, §7.6 item 6)

`exclusion_gate::offline_in_control_path` refuses a shipping dependency from
a deadline-critical control-path crate (`robot-control`,
`robot-supervisor`, `robot-hardware`) onto an offline or training crate
(`robot-learn`, `robot-eval`, `robot-adapt`, the four `motion-*` crates).
`[dev-dependencies]` are exempt: a control-path crate's own tests may build
a rollout buffer or an evaluation fixture, which is not a shipping
dependency.

This is §10.6's R0 row made checkable. R0 — offline corpus retrieval for
training data — does not exist yet, so the clause's requirements *about R0's
own behaviour* ("offline, on a developer or CI host", "never present in a
deployed bundle") are vacuous today. What can be enforced now is the
containment that keeps them vacuous: the crate that will own R0 is
`robot-learn`, which already owns the stores and samplers it would draw on,
and it must stay unreachable from the control path so no future corpus
retrieval arrives there by inheriting a dependency. Six tests cover the
failing case, the `[dependencies.<crate>]` header form, the dev-dependency
exemption, a non-control-path crate, a near-miss name (`robot-learner` is
not `robot-learn`), and the committed manifests themselves.
