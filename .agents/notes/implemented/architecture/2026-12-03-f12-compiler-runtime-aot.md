# Decision: Generalized Runtime-Shape TensorIR AOT Lowering for F12 Methods

Status: implemented
Date: 2026-12-03

## Problem

Implementing the F12 focal-point epic (`#3197`, children `#3198`–`#3202`) requires
production-ready analytic energies and exact reverse-mode gradients (orbital
Fock, density-fitting, metric, and amplitude pullbacks) across HF+CABS singles
(`#3199`), restricted and unrestricted MP2-F12/3C(FIX) (`#3200`), virtual-bounded
CCSD-F12b (`#3201`), and `(T+)` / explicit-triples stationary response (`#3202`).

A reference prototype branch (`Vibsteamer/generativeqc:focal-analysis-f12-and-corrections`,
commit `da1dfac31`) addressed this by adding ~1.65 MB of Python production
orchestration and ~1.5 MB of hand-written reverse-mode CUDA backpropagation
files (`f12_mp2_pair_response_cuda.cu`, `f12_pair_pullback_cuda.cu`,
`f12_ext_fock_cuda.cu`, `f12_cc_fixed_sources_cuda.cu`, etc.). Importing that
hand-written derivative layer would duplicate algebraic differentiation that
`generativeqc_compiler.tensor` already performs, violate the repository's
zero-Python-orchestration / zero-runtime-JIT AOT architecture, and conflict
with the concurrent `#2227` runtime/SCF/response/CLI migration.

## Decision

1. **Generalized runtime-shape TensorIR AOT emitter (`tensor/runtime_aot.py`)**:
   - Build a single compiler lowering backend that consumes any audited
     TensorIR `Program` (primal, `linearize` JVP, or `transpose_program` VJP)
     built on small distinct representative extents, together with a declarative
     `RuntimeShapeSpec` (`SpacePartition` for block-partitioned extended RI
     spaces `occ + vir + cabs = ri`, plus simple named dimensions).
   - Reuse existing compiler passes exclusively: `prepare_for_backend`,
     `gemm_contract`, `plan_symbolic_arena`, and `emit_scaled_bilinear`.
   - Lower binary contractions to transpose-aware row-major GEMM callbacks
     (`HostGemmFn`) on CPU and `cublasDgemm` / `cublasDgemmStridedBatched` on
     CUDA.
   - Support contiguous `slice`, its reverse-mode adjoint `scatter_add`,
     `indexed_gather`, runtime Kronecker-delta `identity` constants (from
     diagonal trace VJPs), `power`, and `scaled_bilinear` with checked runtime
     arena queries (`*_arena_elements`) and exact work counts
     (`*_contraction_work`).
2. **Compiler-owned F12 algebra + automatic differentiation across `#3199`–`#3206`**:
   - `#3199`: `mp2/f12_cabs_singles.py`, `tensor/robust_density_fit.py`,
     `method/canonical_frame_response.py`, `mp2/f12_frame_response.py`, and
     `mp2/f12_density_fitting.py` (variational CABS singles Lagrangian,
     canonical solve, automatic stationary `dE/dF` VJP, extended DF-Fock
     primal + VJP, full-rank/kernel CABS projector metric pullbacks, AO→MO
     F12 transforms + VJP, and Coulomb-metric implicit fit response).
   - `#3200`: `common/f12_spin.py`, `mp2/f12_pairs.py`, `mp2/f12_molecular_pair.py`,
     `mp2/f12_unrestricted.py`, `mp2/f12_opposite_spin.py`,
     `mp2/f12_occupied_pair_overlap.py`, `mp2/f12_unrestricted_reference.py`,
     and `mp2/f12_unrestricted_force.py` (symbolic `slice` + `scatter_add`
     replacing static compile-time masks; multi-occupied V/X + VJP; coupled
     DF-UHF orbital Hessian action and transposed symmetric nuclear AO weights).
   - `#3201`: `cc/f12_residual.py`, `cc/f12_geminal_energy.py`,
     `cc/f12_factor_response.py`, `cc/uccsd_f12_sources.py`,
     `cc/uccsd_f12_quadratic.py`, `cc/uccsd_coulomb_blocks.py`,
     `cc/uccsd_df_virtual_ladder.py`, `cc/uccsd_rhf_virtual_pairs.py`, and
     `cc/uccsd_uhf_virtual_panels.py` (RHF/UHF pair-tiled CCSD-F12b sources,
     batched OBS W projection, symbolic-slice strong-orthogonality quadratic
     B/X + VJP, and virtual-bounded DF virtual ladders/panels with
     `assert_virtual_bounded` enforcing `<= 2` virtual indices on every
     prepared primal and VJP intermediate).
   - `#3202`: `cc/tplus.py` (Kállay `(T+)` Eq. 12–13 using `scaled_bilinear`),
     `cc/explicit_triples_stationary.py` (full 5-action stationary bundle),
     and `cc/explicit_triples_spin.py` (spin-conserving exterior-product
     coordinates for 0..3 complementary CABS legs).
   - `#3205`: `mp2/ordinary_df_factors.py` (dynamic `frozen` / CV-active
     ordinary DF factors + VJP) and `mp2/unrestricted_df_response.py`
     (zero-JIT AOT spin-resolved DF-UMP2/RMP2 ΔCV energy, pair partition, and
     moving-frame force cotangents).
   - `#3206`: `method/f12_focal_extrapolation.py` (componentwise exponential
     HF+CABS & power-law correlation weights, 4th-order Richardson force check,
     same-root CABS-rank/subspace admission guard, and AOT linear energy/force
     combiner).
3. **Strict `#2227` non-conflict boundary**:
   - All work lives exclusively in additive compiler modules, tests, fixtures,
     and notes. Shared runtime, SCF, response solver, calculator, CLI, and
     top-level `CMakeLists.txt` files are untouched until `#2227` lands.

## Rejected alternatives

- **Porting hand-written `.cu` reverse-mode kernels from the reference fork**:
  Rejected because ~1.5 MB of manual backpropagation code is brittle, duplicates
  TensorIR AD, lacks automatic arena/work-count proofs, and doubles maintenance
  for every algebraic update.
- **Shape-specialized runtime JIT compilation per molecule**:
  Rejected because built-in methods in GenerativeQC must execute via build-time
  AOT native kernels with zero runtime compilation latency and no compiler
  toolchain requirement at execution time.
- **Implementing a second F12-specific symbolic IR**:
  Rejected to avoid fragmenting optimization, AD, arena planning, and precision
  auditing passes.

## Invariants

- Existing Coulomb, range-separated, CCSD, and UCCSD compiler passes and
  generated outputs must remain untouched.
- Compiler package layering (`tools/check_compiler_structure.py`) must remain
  strictly acyclic (`tensor` imports only `tensor`/`common`; `mp2` and `cc`
  depend on `tensor`/`common`).
- Every prepared CCSD-F12b primal and VJP node must satisfy
  `assert_virtual_bounded` (`<= 2` virtual axes).
- Every generated C++/CUDA function must expose `*_arena_elements` and
  `*_contraction_work`, reject insufficient arenas or null pointers, and never
  perform hidden heap allocation or runtime JIT.
- Representative extents used during build-time AOT emission must be pairwise
  distinct across independent runtime dimensions so symbolic dimension inference
  remains unambiguous.

## Evidence

- Independent Psi4 1.11 numerical parity (`< 1e-12 Eh` on CABS singles `he`,
  `h2`, `h2_df`, `water_df`; restricted MP2-F12 pairs; H₂ molecular DF pair;
  UHF triplet H₂; UHF open-shell NH₂ opposite-spin; and Dunlap robust DF on
  H₂ and H₂O `aux=198, ri=158` to `< 1e-13`).
- Two-step $O(h^2)$ central finite-difference verification (`~4x` step-halving
  convergence) across all compiled CPU AOT VJPs: CABS singles stationary `dE/dF`,
  extended DF-Fock VJP, 4-source simultaneous H₂ molecular DF VJP, UHF
  same-spin & opposite-spin $S_{\alpha\beta}$ VJPs, robust DF VJP, CCSD-F12b V
  tile & back-coupling VJPs, `(T+)` 3-source cotangents (plus extreme
  `1e-180`/`1e180` `scaled_bilinear` stability test), and coupled 8-parameter
  explicit-triples stationary total derivatives.
- All generated CUDA/cuBLAS headers (`runtime_aot`, CABS singles, extended
  DF-Fock, MP2-F12 RHF/UHF/DF, CCSD-F12b, `(T+)`, and explicit-triples
  stationary) compile cleanly with `nvcc 12.4.99` via `sccache`.
- Real-GPU execution verified on `node3` (NVIDIA GeForce RTX 5090, `cc 12.0`,
  driver `580.95.05`, Slurm `srun --partition=main --gres=gpu:5090:1`,
  `nvcc 12.4.99 -arch=compute_90` PTX JIT):
  - `#3198` full CUDA integral suites (`test_f12_radial_integrals.py`,
    `test_f12_df_integrals.py`, `test_f12_contracted_integrals.py`, including
    all 108 primitive rows through `ggh` and all 72 contracted shell rows
    through pure `g`): `23 passed` (`cuda-fp64`).
  - `#3199`–`#3206` real-GPU cuBLAS execution parity
    (`test_f12_cuda_gpu_parity.py`, `2 passed`, `device_nonfinite_flag == 0`):
    CABS singles + stationary `dE/dF` VJP on Psi4 1.11 `water_df`
    (`< 1e-12 Eh`), MP2-F12/3C(FIX) H₂ molecular DF primal + 4-source GPU FD
    (`< 1e-12 Eh`), Dunlap robust DF on Psi4 1.11 Water (`aux=198, ri=158`,
    `< 1e-13`), DF-UHF nuclear direction/weights transpose identity (`< 1e-12`),
    CCSD-F12b V tile primal + VJP (`< 1e-12`), virtual-bounded DF virtual
    ladder primal + tau VJP vs explicit 4-virtual ERI (`< 1e-12`), `(T+)`
    including extreme `1e-180`/`1e180` `scaled_bilinear` device arithmetic
    (`< 1e-14`), `#3205` ordinary DF-UMP2 ΔCV response + GPU FD (`< 1e-13` /
    `< 1e-8`), and `#3206` focal linear energy & force combiner (`< 1e-14`).

## Consequences

- Eliminates ~1.5 MB of hand-written reverse-mode CUDA code in favor of a
  single reusable ~1.7k-line AOT lowering backend that benefits future
  TensorIR methods as well.
- When `#2227` completes, C++ native runtime integration (`src/methods/`,
  `CMakeLists.txt`) reduces to invoking the build-time codegen entry points
  and wiring host/device buffers and cuBLAS handles into the generated headers.

## Revisit when

- A future TensorIR formulation requires dynamic sparse/block-indexed gathers
  beyond contiguous symbolic slices (extend `runtime_aot.py` op coverage).
- `#2227` lands and native C++ focal-point orchestration (`#3203`–`#3206`) is
  ready to bind these AOT headers into `CMakeLists.txt` and `src/methods/`.

## References

- Epic `jinzhezenggroup/generativeqc#3197`, children `#3198`–`#3202`
- Non-conflict boundary: `jinzhezenggroup/generativeqc#2227`
- Companion integral primitives note (worktree `#3198`):
  `.agents/notes/implemented/architecture/2026-12-02-f12-geminal-compiler-primitives.md`
