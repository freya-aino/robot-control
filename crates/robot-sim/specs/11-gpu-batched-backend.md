# Step 11 — GPU-batched execution architecture

[Index](README.md) · [Appendix A](appendix-a-citations.md) · [Appendix B](appendix-b-open-questions.md)

**Status**: Partial, and the CPU prerequisite it was waiting on has landed. The
primal Newton solver of
[example 08](../../../docs/example-system-specs/08_solvers_islands.md) section 6
now exists on the CPU (`robot_sim::newton`), which is the algorithm this step
needs: old Section 5 item 5 and Appendix A entry 12 both record that the
example's own batched backend drops projected Gauss-Seidel because a strictly
sequential per-row update does not vectorise. That argument is now also an
accuracy argument on the CPU — Gauss-Seidel needs 1011 sweeps on sixteen
pyramidal rows where Newton needs one — so the batched path inherits a solver
chosen for two independent reasons rather than one.

What the batched path still needs beyond porting it: a **sparse** Hessian
(`newton` forms a dense `nv x nv` and refactorises each iteration) and the
sparse degree-of-freedom-tree factorization of
[example 12](../../../docs/example-system-specs/12_linear_algebra_sparse_numerics.md)
section 7.2, whose reverse elimination order produces no fill for a
tree-structured `M`. Appendix D M-22 remains open on its own terms: `MAX_DOF = 6`
against the G1's 35, and `cond(M) ~ 1e5` against f32.

The feature-gated, unpublished crate `crates/robot-sim-gpu` (CubeCL, `cubecl` feature, ADR 0012) implements single-dispatch kernels: semi-implicit Euler, implicit-damping Euler, equality-only `solve_equality` (reference formulation `engine_core_constraint.c`: `getsolparam`, `getimpedance`, `mj_makeImpedance`, `mj_referenceConstraint`, `mj_makeARNumeric`; exact diagonal as `mjENBL_DIAGEXACT`), joint spring/damper and affine actuator forces, joint-equality residual/Jacobian, `solimp` impedance with its derivative `impP` (asserted against CPU on both sides of the midpoint, for p = 2 and 3), and plane-sphere contact. Also implemented: a named pendulum RK4 kernel (acceleration `-(g/L) sin(theta)`, the same tableau as `robot_sim::integrators::rk4_step`), asserted over 4097 environments and 1000 steps. The general closure-based `rk4_step` is not ported and has no CPU fallback on the GPU path. The two dense kernels use one thread per environment, row-major `n_env × nv` state and `n_env × nv × nv` mass, with `1 ≤ nv ≤ 6`; equality additionally has `1 ≤ nrow ≤ 6` and row-major `n_env × nrow × nv` Jacobians. Equality-only margins are zero; non-SPD environments are reported by status with outputs unchanged. Other kernels are flat elementwise arrays. Not implemented: the contact-slot budget/exhaustion reporting, the general RK4 closure, any full contact/friction/limit solver, batched G1/ABA dynamics, or dense solves above six DOF/rows. Launches use `ceil(n / 256)` workgroups and are checked before device work against hard-coded limits of 65535 workgroups and 128 MiB per storage buffer (wgpu defaults, not queried). Batch tolerances for the RK4, impedance, implicit-damping and equality scenarios are recorded in `crates/robot-sim-gpu/tolerances.toml`; the hand-derived unit tolerances remain in ADR 0012. A 4097-environment equality batch exercises the partial workgroup tail. Timing (gate 3) is measured for the RK4 and equality batches only, as dev-build medians over 3 warm trials on Lavapipe and Intel. Resources are count-only formulas: RK4 65,552 B per dispatch, re-allocated each step; equality 573,580 B per dispatch, 688,296 B including readback. Determinism (gate 4) is measured within one process on one device for RK4 and equality, and is not cross-device. No throughput claim is made.

**Goal**: Specify the batching strategy (one thread per environment), the static contact-slot budget and its exhaustion reporting, the Rust-native GPU path (CubeCL primary, `wgpu` fallback) and its risks. Covers old §11.1, §11.2 and §11.3 in full.

**Depends on**: [10](10-cpu-reference-backend.md) (CPU reference backend and the narrow backend trait).

**Reference formulation**: JAX-based batched backend and batched backend-Warp architecture, `mjx/reference/mjx/_src/{types,collision_driver,solver}.py` at tag `3.17.0` (Appendix A, entry 12). The CUDA/Warp batching rationale is `secondary` (Appendix A, entry 14). CubeCL and `wgpu` capability claims are `code_inspected` (Appendix A, entries 13/16). CubeCL and `wgpu` suitability for a tree-recursive, physics-shaped workload is `unverified`, because no precedent was found (old §2 and §11.3 item 2). The implemented equality kernel cites the reference formulation, `engine_core_constraint.c` functions listed in the status line, for its formulas, not for a claim of measured parity.

**Purity contract**: The GPU kernels implement the same pure-math formulas as the CPU backend (FR-6). The backend-specific sizing parameter (the contact-slot budget) is a named, documented field, not part of a generic config (Section 13.3 item 2).

**Inputs/outputs**: Input: batched environment state and actions. Output: batched state and observations, plus the contact-exhaustion counter.

**Done when**: The one-thread-per-environment kernel runs the same ABA/RNE structure as the CPU backend. The contact-slot budget is queryable and reports every step on which real contacts exceeded it. A throughput comparison against the per-tree-level strategy has been run (S-01, not yet a claim).

**Open questions**: Appendix B S-01 (strategy (b) against strategy (a) on our fixtures) and S-02 (CubeCL control-flow maturity for an iterative solver), both [Appendix B](appendix-b-open-questions.md) items that block this step's "Done when".

**Challenges**: [Appendix D](appendix-d-mathematical-challenges.md) M-22 (**gap**) supplies the first two concrete numbers against S-01, measured on the vendored G1 fixture rather than argued.

*Size.* `ArticulatedBody::from_profile` on `fixtures::unitree_g1_29dof_floating_base` gives `dof = 35`, `nq = 36`. The dense GPU kernels are capped at `MAX_DOF = 6` because each thread holds its Cholesky workspace in a per-thread 36-float local array. One thread per environment at 35 degrees of freedom needs a `35 x 35` workspace — 1225 floats, 4.9 KiB per thread against the present 144 bytes. Raising `MAX_DOF` is therefore not the change: either the factorisation becomes sparse over the kinematic tree, as the example's `qLD` does (`02` §2.10–§2.11), or the work assignment stops being one-thread-per-environment. That is the substance of S-01, and this is a measured argument that strategy (b) does not reach the real fixture in its current form.

*Conditioning.* Measured on the same fixture: link diagonal inertias span 1.00e-7 to 5.91e-2 kg m^2 (ratio 5.9e5) and link masses 1.00e-3 to 6.78 kg (ratio 6.8e3), both coming from the vendored Unitree URDF itself and not from any importer clamp. Through `inverse_inertia_diagonal` at the home configuration, `(M^-1)_jj` spans 3.30e-2 to 3.16e3, so `cond(M) >~ 1e5`. `f32` carries about 1.2e-7 relative precision and a Cholesky solve loses roughly `cond(M)`, leaving on the order of two significant digits before any accumulation over a rollout. A dense `f32` factorisation of this robot's mass matrix is therefore not merely less accurate than the `f64` CPU path but structurally unsuitable, which is a sizing input to this step rather than a tolerance question for [12](12-cpu-gpu-agreement.md).

Scope reminder, not a new challenge: what the backend implements today is elementwise and small-dense kernels (semi-implicit Euler, implicit-damping Euler, an equality-only dense solve, spring/damper and affine actuator forces, a pendulum-specific RK4, plane-sphere contact). No ABA, no RNE, no collision pipeline, no contact solver — so [00](00-target-and-constraints.md) section 1.2's "primary execution mode" is not yet reachable for any articulated model.

---

## 11. GPU-batched execution architecture

### 11.1 Batching strategy

Two materially different, both real-world-validated architectures exist for batching a parent-before-child tree recursion like CRBA/RNE/ABA across thousands of environment copies [batched backend §14]:

- **(a) Vectorize each tree-level operation across the environment axis**, keeping the recursion itself as a trace-time (not run-time) loop over tree depth. This is JAX-based batched backend's actual approach: every environment runs the identical operation sequence every step, varying only in data, never in control flow — which is exactly why JAX-based batched backend must make contact counts static per environment (11.2) rather than variable.
- **(b) One thread (or kernel invocation) per environment**, each running an ordinary, unmodified sequential recursion — branches and all — relying on the GPU's own SIMT hardware to run many such threads concurrently. This is the CUDA/Warp-style model, and the reference's own team built a second implementation (batched backend-Warp) specifically because JAX-based batched backend's branching/contact-count limits became the throughput bottleneck on complex scenes [batched backend §12, §14] — real-world evidence that (a) has a real ceiling (b) does not share.

**Decision**: `robot-sim`'s GPU-batched backend MUST target strategy (b), one thread per environment running `robot_sim::articulated`'s existing recursive ABA/RNE structure largely unchanged, rather than restructuring it into per-tree-level batched tensor operations. Rationale: (b) requires reusing the dynamics algorithm already built and validated this session rather than rewriting it into a different shape; (b) is the better-scaling of the two per the reference's own documented reason for building batched backend-Warp at all; and (b) is the model CubeCL's kernel-launch abstraction (`Unit`/`Plane`/`Cube`/`Hypercube`, Section 11.3) is actually built around — a `Cube` (thread-block) per environment, or a `Unit` (thread) per environment for small models, is a direct, idiomatic fit for CubeCL's programming model, whereas strategy (a) would require restructuring every operation in `robot_sim::spatial`/`articulated` into explicitly-batched array operations the way JAX's `vmap` does automatically and CubeCL does not. This is a `reproduced_in_sim`-track decision, not a `validated_on_hardware` one: Appendix B records it as open until a working prototype measures real throughput against strategy (a) on our own fixtures, since research found **no existing precedent, in Rust or otherwise, of strategy (b) applied to a tree-recursive rigid-body solver specifically** [Rust-GPU §16] — the closest found precedent (an N-body simulation in a Bevy compute shader) is embarrassingly parallel, not tree-recursive, and is weaker evidence than either of batched backend's two production implementations.

### 11.2 Static contact budgets are a fidelity cost, not a free technique

Whichever batching strategy is used, variable per-environment active-contact counts MUST be handled the way batched backend itself handles them: a fixed, model-level maximum contact-slot count, computed once (not per step, not per environment), with every step evaluating the full fixed set and masking/excluding inactive slots downstream via the ordinary margin mechanism. This is REQUIRED to state explicitly, because research found it is not merely a padding technique: when the real candidate-contact count exceeds the configured budget, batched backend silently drops the least-penetrating real contacts via a top-k selection to fit the fixed slot count [batched backend §12] — a genuine behavioral divergence from an unbounded CPU reference under contact-dense scenes. `robot-sim` MUST report, not silently absorb, every step on which the real contact count exceeded the configured budget (a counter, at minimum, following the same "bounded capacity with exhaustion reporting, never silent overwrite" pattern `SPECS.md` §7.6 already requires of experience storage). The contact-slot budget MUST be a per-run, queryable fidelity/sizing parameter (Section 12), sized against the planned environment count the way batched backend's own documentation explicitly warns callers to do [batched backend §12].

### 11.3 Rust-native GPU compute path

1. **CubeCL is the primary candidate** for authoring the GPU-batched dynamics/contact kernels directly in Rust. Research confirmed it has genuine SIMT-shaped control flow — runtime loops, conditionals, `switch`/`match`, and barrier/synchronization primitives (`sync_cube`/`sync_plane`) — not merely elementwise/matmul operations, across CUDA, ROCm, Metal and WebGPU/Vulkan backends, including a real CPU (LLVM) backend usable without a GPU present [Rust-GPU §16]. It reaches CUDA natively (via `cubecl-cuda`), which matters if training hardware is NVIDIA and a CUDA-backed neural-net policy (via Burn) needs to share a GPU context with the physics kernels.
2. This recommendation carries a named, unresolved risk that MUST stay open in Appendix B rather than be glossed over: research found **zero examples**, in CubeCL's own repository, issue tracker, or anywhere else searched, of anyone using its control-flow primitives for a non-neural-network, physics-shaped, or iterative-constraint-solve workload [Rust-GPU §16]. Every example and tutorial found is NN-primitive-shaped (activation functions, normalization, reduction-as-a-teaching-exercise). The language's documented capability and the ecosystem's actual exercised use are two different things, and this document does not conflate them. Concrete, currently-open maturity issues were also found and MUST be tracked before committing further engineering to this path: a WebGPU validation failure that silently returns wrong data rather than erroring (a specifically bad failure mode for a physics engine), a Vulkan/SPIR-V thread-local-array size limit, and backend-specific driver/toolchain issues on recent CUDA and ROCm releases [Rust-GPU §16].
3. **`wgpu` with hand-written WGSL compute shaders is the fallback**, used directly (bypassing CubeCL/Burn) for any kernel CubeCL cannot express or cannot yet express reliably. `wgpu` has real, if narrower, non-rendering-compute precedent in the wild via the Bevy ecosystem (a compute-shader cellular-automaton example, a GPU-readback example matching exactly the buffer-readback pattern a physics step needs to return state to the CPU/RL side, and at least one GPU N-body simulation) — but every precedent found is embarrassingly parallel (grids, independent pairwise sums), never tree-recursive with a parent-before-child dependency, which is a materially harder pattern than anything found actually implemented in `wgpu` [Rust-GPU §16]. `wgpu` has **no CUDA backend at all** (Vulkan/Metal/DX12/WebGPU/OpenGL only) — on NVIDIA hardware it reaches the GPU only through Vulkan, which is a real architectural cost if a CUDA-backed policy network needs to interoperate with it (cross-API memory sharing between Vulkan and CUDA is possible but nontrivial, not the zero-cost case a shared CUDA context would be).
4. **Candle's custom-kernel path (`cutile`) is not recommended** for this use. It is CUDA-only (no AMD, no Apple, no CPU fallback), requires GPU compute capability `sm_80`+ (Ampere or newer) and a heavier native toolchain (CUDA 13.2+, `clang`, NVIDIA's own `tileiras` compiler) at kernel-build time, and is structurally scoped to implementing one custom tensor operation inside Candle's existing op-graph — a narrower, newer, more hardware-constrained path than CubeCL's, with no found precedent beyond Candle's own introductory guide [Rust-GPU §16].
5. **No existing Rust-native GPU-batched rigid-body physics engine was found to build on or benchmark against** — a credible-looking "RapierGPU" project surfaced in search was a single-day, one-star, eight-months-abandoned experiment, and no other candidate repository was found at all [Rust-GPU §16]. This document records that whatever gets built under this section is, as far as research could determine, close to first-of-its-kind in the Rust ecosystem specifically — a materially different risk profile than this project's other "author a scoped interim, validated independently" decisions have had (the IK solver, the linear algebra, the URDF importer, this session's own CPU ABA/RNE — every one of those had an established non-Rust reference implementation to validate numerical correctness against; a Rust-native GPU-batched contact solver does not, beyond the CPU reference backend this project builds for itself in 11.4).
6. A C/CUDA-authored kernel, or a binding to an existing foreign GPU physics library, remains available only through the `SPECS.md` Section 2.1 foreign-dependency exception procedure. This document does not request that exception and does not assume it will be granted; Sections 11.3 items 1-5 are the default path pending that procedure, not a placeholder for it.

## Multi-entity note

Two G1 entities in one environment roughly double the degrees of freedom and add
a dense cross-entity contact block, so every argument in this step's *Size* and
*Conditioning* notes, and in Appendix D M-22, gets worse rather than better: the
per-thread dense Cholesky workspace one-thread-per-environment needs grows with
the square of the combined degree-of-freedom count, and the conditioning of the
combined mass matrix is no better than the worse of its blocks. `SPECS.md`
Section 9.8.3 item 3 therefore forbids resting any multi-entity throughput claim
on this path, and item 4 turns the strategy choice into a measurement on a
two-entity G1 fixture — one thread per environment against per-tree-level
vectorization, reporting per-thread working-set size and solver iteration counts
alongside any timing. That measurement is [Appendix B](appendix-b-open-questions.md)
S-13, which extends S-01 rather than replacing it; S-01's own question is
unchanged. Nothing here is scheduled: the interim position is CPU only, and the
AMD/NVIDIA target of `docs/decisions/0020-gpu-compute-targets-amd-nvidia.md`
still postpones this work until those systems exist. Platform requirement:
`SPECS.md` Section 9.8.3 (`TODO(ME-16)`, `TODO(ME-17)`, `TODO(ME-19)`).
