# 0039. Visualization is the USD export, and the project has no renderer

- Date: 2026-11-29
- Tracks: no open question. Written on explicit project-owner direction:
  intermediate training states are to be visualized by exporting time-sampled
  USD (`.usda`) layers and opening them in external USD tooling, and **every
  reference to a renderer is to be removed from the specification**. The USD
  export path is retained and is the visualization answer. Closes and removes
  open question **C-28** ("which test-purpose render format comes first"),
  whose subject no longer exists; opens none.
- Touches: `SPECS.md` Sections 2.2 item 5, the Section 2 candidate list, the
  Section 6 crate table, Section 7.3, Section 14 rows A-39 and A-41, the
  glossary, Appendix B.1 correction 2, Appendix B.2.7, Appendix B.3 and
  Appendix C (document version 0.10.7-draft); `PLAN.md` (status snapshot and
  sequencing, decision list item 16, Phase 1 and Phase 2 work items, the
  test-suite table, the risk register, the first backlog). Supersedes
  `docs/decisions/0019-bevy-viewer-rendering-candidate.md` and
  `docs/decisions/0024-bevy-b6-qualification.md` in full, and the render half
  of `docs/decisions/0009-test-render-format.md`; back-references are written
  into all three and their bodies are left intact. Also annotated, not
  superseded: `docs/decisions/0027-ci-executes-the-devenv-gate.md`, whose
  Decision item 2 reproduces a `robot-viewer-app --features bevy` clippy line
  that the removal took out of `devenv.nix`, with item 2's reasoning left
  standing; and `crates/robot-sim/specs` (index version 0.2.5-draft), where
  `00`'s rendering non-goal and `08`'s static-body-fusing rationale cited the
  removed tool — that set specializes `SPECS.md` Section 9.1 and does not amend
  it, and no requirement in it changes.
  No crate source, `Cargo.toml`, `devenv.nix`, README or checklist is modified
  by this record, and `crates/robot-eval/src/matrix.rs` is deliberately unchanged (see
  the A-39 decision below). No acceptance row is added, inserted, renumbered or
  closed; the `| A-` count is 63 before and after. No `TODO` marker is
  introduced or removed; `ME` remains the only marker series. No evidence state
  is promoted and neither ledger is written.
- Status: accepted (direction).

## Context

Two visualization paths had accumulated, and the specification licensed both.

The first is a renderer. ADR 0009 specified a per-frame std-only SVG beside the
frame dump; ADR 0019 designated Bevy as the viewer rendering candidate and named
Rerun, egui and `urdf-viz` as surveyed alternatives; ADR 0024 then took Bevy
through the Appendix B.6 gate for an offline replay viewer and recorded what it
costs — a **336-crate** enabled closure (the lockfile growing from 473 to 712
packages), all 336 manifests permissively licensed, a 117 s clean build, and an
X11-only windowing path because the devenv deliberately carries no
`wayland-client`. A windowed run on the development host still needs a display
and a Vulkan loader, and the first interactive run had not been performed. In
`SPECS.md` the same path appeared as Appendix B.2.7's four survey rows, the
Appendix B.3 viewer row, the Section 2.2 development-service mention, acceptance
row A-39's rendering clause and open question C-28.

The second is the USD export. Section 7.3 already requires a simulated run that
is recorded for inspection to be written as an OpenUSD layer with time samples
(ADR 0015): link world poses per step, joint position, velocity and applied
torque per step, and every collision and primitive shape with its link-frame
pose. `robot sim multibody --floating --out <dir>` writes `replay.usda` and
`replay_playback.usda` today, and row A-41 checks the layer against OpenUSD's
own `usdchecker`.

The owner has decided the second path is the answer. The consequence for the
first is not a reprioritization — it is that the specification should stop
describing a renderer it does not have and will not build.

## Decision

### 1. Visualization is the USD export, read by external tooling

An intermediate training or simulation state is looked at by exporting the
time-sampled USD layer of Section 7.3 and opening it in external USD tooling.
That tooling is outside the dependency policy of Section 2 in the same way
`usdchecker` is: it reads a committed artifact, it is in no build and no control
path, and a run MUST remain readable without it. The specification therefore
requires no picture to be produced, and no acceptance row is closed by one —
which is why row A-41 checks the layer's validity and its link animation against
the simulator output rather than its appearance in any application.

### 2. The project has no renderer

There is no renderer, no viewer application and no viewer-rendering dependency
candidate in the specification. Appendix B.2.7, renamed "Storage and data
processing", holds no visualization, rendering or GUI library; the Appendix B.3
viewer row names the std-only data layer and nothing else; `egui` is gone from
the Section 2 candidate list and the viewer from the Section 2.2
development-service list; the `RRD` glossary entry is gone and correction 2 no
longer corrects a claim about a visualization tool this register does not carry.

### 3. What is withdrawn, and what the withdrawal does not touch

Withdrawn: the candidate designation of ADR 0019, the licence that ADR 0024's
passed gate conferred, and the SVG render half of ADR 0009 — which means the
per-frame SVG files, their golden-file tests and the "any std-only rendering is
checked by golden-file tests" clause of row A-39 are no longer required or
licensed by the specification. The three records are **superseded, not deleted**,
following ADR 0036 and the withdrawn ADR 0014: ADR 0024's body in particular is
kept intact, because its 336-crate closure, its license sweep over all 336
manifests and its build measurements are exactly what a future rendering
proposal would otherwise have to re-measure.

Not touched: the frame-dump half of ADR 0009, and ADR 0031's entity-dimensioned
`schema_version` 2 on top of it. A per-step CSV and JSON Lines dump of pelvis
pose and joint angles is episode data under Section 7.3, not a picture, and it
is consumed by things the renderer decision has no business reaching — the
`Timeline` reader, the content-addressed `viewer-frames/1` store manifest and
`robot replay`. That format identifier keeps its historical name; it names no
renderer.

### 4. Row A-39 is narrowed, not removed

The owner's instruction was to remove row A-39. It is narrowed instead, and the
reason is the row's own content: it bundles a per-step frame dump with std-only
SVG rendering. The SVG half is a renderer and is struck. The frame-dump half is
implemented, is a data capability, and is cited by the artifact contracts above,
so deleting the row would delete a non-render capability that other clauses
depend on — which the owner's instruction explicitly excludes. The row keeps its
id, title and requirement source, and its condition is restated as data capture:
round-trip in both formats and through content-addressed storage, with malformed,
truncated and wrongly versioned dumps refused by name.

Keeping the id is also what keeps Section 14 and the code in step.
`robot_eval::matrix::ROWS` carries A-39 as `("A-39", "Test-purpose frame
output", "§5, §14")`, and `matrix::tests::the_rows_match_the_specification`
reads `SPECS.md` and compares its `| A-` ids with that array in order, while
`the_real_ledger_parses` requires the evidence ledger to carry one row per
entry. Removing A-39 would therefore have required editing a crate and the
ledger — neither of which this change owns — and would have renumbered nothing
but broken both. Narrowing it leaves `ROWS` untouched at length 63 and the
ledger untouched.

### 5. Artifact independence survives, restated

Appendix B.2.7 previously closed with "preserve canonical episode artifacts
independently of viewer-specific recordings. Playback and training must not
depend on the continued availability of a GUI application." The GUI framing goes
and the principle is kept, restated against USD export: a USD replay layer is a
derived artifact — written from the episode record, never read back into
training — so training, replay and acceptance evaluation must stay runnable from
the canonical records alone, with no external application, no renderer and no
visualization format in the path. An artifact that can only be read by one
application is not a record.

### 6. What this does not decide

It does not decide that a renderer may never exist; it decides that the
specification does not describe one, and that any future one needs a fresh
direction decision rather than ADR 0019's designation or ADR 0024's gate. It
decides nothing about the code, and modifies none. `robot-viewer`'s SVG and
skeleton writers and the `robot-viewer-app` crate behind its off-by-default
`bevy` feature are removed from the workspace by a separate change with its own
README and gate consequences, which has since landed in the same working tree:
`svg.rs`, `skeleton.rs`, their two golden files and all four
`robot-viewer-app` files are deleted, `lib.rs` declares neither module,
`pose.rs` contains no occurrence of SVG at all and the `svg/` directory is gone
from a committed dump, while `csv`, `jsonl`, `pose`, `timeline` and `artifact`'s
`viewer-frames/1` are intact. Section 7.3 still records the renderer's removal
as a change outside this document rather than asserting a state of the tree,
because the document had to stay true whichever order the two landed in.

## Consequences

### What this makes possible

One visualization answer, with one acceptance row behind it (A-41) and one
external checker (`usdchecker`) that can close it. A reader asking how to look
at a training state gets a file format and an external tool, not a shortlist of
four unqualified libraries and an open question about which to try first.

### What this forbids

Any rendering dependency in the default closure, any clause that requires a
picture, and any appeal to ADR 0019 or ADR 0024 as licence for viewer work. A
measured, passed B.6 gate for Bevy now licenses nothing: tenure in the register
is not a credential (ADR 0033), and neither is a gate for a capability the
project has stopped specifying.

### The first implementable unit

None is required by this record; it removes requirements rather than adding
them. The code unit that matches it — deleting `crates/robot-viewer-app` and
`robot-viewer`'s `svg` and `skeleton` modules with their golden files, dropping
the crate from the workspace members and from the CI clippy invocation of ADR
0027, and updating `README.md`, `crates/robot-viewer/README.md` and
`crates/robot-cli/README.md`, including the `robot replay --svg` CLI surface —
has landed in a concurrent change and touches no clause of `SPECS.md`, which is
why this record could be written first and independently of it. What it left
behind is documentation, and is closed here: ADR 0009's Section 8 commit
protocol and Section 3 file list named `svg/` slots that no longer exist, and
ADR 0027's Decision item 2 reproduced a clippy line `devenv.nix` no longer has.
Both are annotated in place rather than rewritten.
