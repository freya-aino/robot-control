# robot-types

Units, frames, time, typed identifiers and the versioned record schemas every
other crate in this workspace agrees on. This is the bottom of the dependency
graph: it has no third-party dependencies (see
[`docs/decisions/0003-std-only-default-closure.md`](../../docs/decisions/0003-std-only-default-closure.md))
and everything else in the workspace depends on it, directly or transitively.

## What's here

| Module | SPECS.md anchor | Contents |
| --- | --- | --- |
| `units` | Appendix A.3 | SI newtypes (`Metres`, `Radians`, `Hertz`, …), dimensioned arithmetic, `Range<T>` |
| `time` | §5 | Monotonic `Duration`/`Timestamp`, the sampling-instant-vs-arrival-time distinction, `ClockId` |
| `frames` | §7.2, Appendix A.3 | `Vec3`, named-component `Quat` (no bare `[f64;4]`), `EulerOrder`, `Transform` that names the frames it maps between |
| `ids` | §7.1 | Typed, non-interchangeable `JointId`/`LinkId`/`ActuatorId`/`SensorId`/…, `Name`, namespaced `ExtensionKey` |
| `schema` | §7.1 | `SchemaVersion` compatibility, `Strictness` (activating vs. preserving), `ExtensionTable`, `Migration` |
| `evidence` | §3 | The five ordered evidence states, promotion/demotion, "evidence does not transfer between artifacts" |
| `mode` | §4 | `OperatingMode`, actuation authority, interlocks, entry preconditions |
| `tier` | §5.1 | `Tier`, `TierAssignment`, `TierSchedule` validation (non-increasing rates, declared-tier-or-no-activation), `TierOutput` freshness |
| `rng` | §7.6 item 4 | Authored PCG-XSH-RR, `SeedStream` derivation, `Reservoir` sampling |
| `math` | Appendix B.2.1 | Authored dense `Matrix`: LU solve, symmetric eigendecomposition, damped least squares for IK |
| `obs` | §9.2, §6 | `ObservationSpec` with the privileged-input audit, `ActionSpec`/`ActionSemantics`, the shared `Normalizer` |
| `motion` | §7.2 | The canonical motion record, kept distinct by kind (`HumanSkeleton` / `RobotReference` / `BodyModelParameters`) |
| `episode` | §7.3 | The robot episode record: raw vs. applied commands, torque provenance, supervisor interventions |
| `transition` | §7.6, §9.8.2 | The shared on-policy/off-policy transition schema, latent-vs-joint-space rejection, `Termination`; and the multi-entity identity of §9.8.2 — the producing agent, the entity it acted through, and each opposing side's origin with its snapshot identity, which `TransitionSchema::accepts` refuses when it is unnamed, self-opposing or repeated |
| `agent` | §9.8.2 | `AgentBinding` and `BindingSet`: which agent drives which actuators of which entity, at which rate, in which action space. Several agents may share an entity when their actuator sets are disjoint; two agents writing one actuator with no declared resolution are refused at binding time rather than reconciled per step |
| `capability` | §9.3, §9.6 | `CapabilityManifest`: the manifest every algorithm supplies — `MethodId`, implementation version, the Section 9.3 capabilities it actually has, observation/action `VectorSchema`s, `RequiredData`, `FeatureGate`, `DeterminismLimits` and artifact compatibility — plus `validate_unique`, the uniqueness check §9.6 item 2 requires before a run starts. Schema `1.1` added the one optional field, `retrieval` |
| `retrieval` | §9.7.1 | `RetrievalDeclaration`: what a retrieval-augmented method declares — corpora with revision, licence and embodiment provenance, the query and the fields it may legally read, the retrieval unit as a view over the `transition` record, the similarity function *and its version*, the admission filter and the mixing rule. Nothing is defaulted; `CorpusClass` keeps a set's claim at its weakest member's provenance |
| `bundle` | §7.4 | The policy bundle manifest and `check_activatable`, which is the "wrong artifact deployed" hazard control of §12.2 |

### What the capability manifest deliberately does not do

It does not serialize. §9.6 item 2's "machine-readable" manifest on disk is a
serialization of this type and belongs with the other stored records in
`robot-artifacts`; nothing needs it written yet, and a format written before a
reader exists is a format nobody has read back. It also does not dispatch,
register or load: a name-keyed registry over manifests is built once before an
offline run (§9.6 item 4) and is never consulted from a control tick. And it
cannot read another crate's `Cargo.toml` — §2.1's dependency closure admits no
build script or process launch for it — so `validate` takes the declaring
crate's feature list from the caller, exactly as a source revision arrives from
the caller under ADR 0036. `robot-learn`'s
`the_declared_feature_list_matches_this_crates_cargo_manifest` is the pattern
for keeping such a list equal to the file.

## Why no dependencies

Appendix B.6 admits no third-party crate until its qualification gates pass,
and Appendix B.1 starts every surveyed candidate — including nalgebra, the
Appendix B.2.1 shortlist for linear algebra — at `unverified`. Rather than
block on that qualification, this crate authors the narrow slice of linear
algebra, hashing-adjacent randomness and dense-matrix work the platform
actually needs, each with an analytic or property test. This is a decision
record, not an oversight: see `docs/decisions/0003-std-only-default-closure.md`.

## Design rules this crate enforces

- **No project-wide frame convention.** C-04 is open. `Transform` carries its
  `from`/`to` `FrameId`s and refuses to compose across a mismatch.
- **No bare quaternion arrays.** `Quat`'s fields are named; there is no
  `[f64; 4]` constructor.
- **Sampling instant vs. arrival time is a type, not a comment.** `Timestamp`
  carries a `StampKind` and an uncertainty bound.
- **A component with no declared tier cannot be activated.** `TierAssignment`
  requires a measured compute duration as a condition of construction, and
  `TierSchedule::validate` enforces the Section 5.1 invariants mechanically.
- **Evidence does not transfer between artifacts.** `Claim::promote` takes the
  admitting artifact's own subject and rejects a mismatch.
- **A determinism limit nothing tested is not a determinism limit.**
  `capability::DeterminismEvidence` separates a claim a named test asserts from
  one its implementor merely declared from one the method does not claim at
  all, and `DeterminismClaim::new` refuses the combinations that contradict
  themselves. A manifest declares all six `DeterminismScope`s or it is refused:
  an omitted scope would be read as whichever answer suited the claim.
- **A corpus whose provenance or licence is unknown is not usable as if it
  were known.** `retrieval::CorpusProvenance` has no `Unknown` variant — a
  corpus nobody can place is not declarable — and `CorpusClass` is two
  independent axes (fidelity, embodiment relation) rather than one invented
  total order, with the set taking its weakest member's class on each. A
  licence that permits nothing is *declarable* and refused at admission, which
  is C-07's position ("no corpus is assumed usable") rather than a silent
  pass. This is `robot_adapt::mismatch::EvidenceClass`'s pattern applied to
  §9.7's corpus admission.
- **An absence is a state with a reason.** Per ADR 0036,
  `capability::StoredData::None` carries why a method reads no dataset and
  `DeclaredWidth::FromEnvironment` says a width is not the method's to declare,
  so neither reads as an unfilled field.

## Testing

`cargo test -p robot-types` — unit and property-style tests per module,
no integration tests (nothing to integrate with yet). Every numeric routine
in `math` and `rng` is checked against an analytic or statistical reference
rather than against its own output.
