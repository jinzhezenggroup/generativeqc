# Decision: Post-reassociation CSE and consumer-aware materialization in production RCCSD/Lambda lowering

Status: implemented
Date: 2026-12-03

## Problem

Auditing GenerativeQC's scientific compiler (#3472) revealed two middle-end gaps
preventing existing TensorIR passes from delivering full value in production
post-HF code generation:

1. `tensor.optimize.optimize(..., reassociate_contractions=True)` invoked
   `reassociate_einsums(baseline)` **after** the `PassManager` (`exact_cse` and
   `dead_nodes`) with no follow-up value numbering pass. Binary sub-contractions
   synthesized independently across multi-root graphs therefore remained
   duplicated: RCCSD `iteration` kept 16 duplicate contractions/GEMMs,
   `lambda_transpose` kept 51 duplicate contractions/GEMMs, and `param_ovov`
   kept 16 duplicate contractions.
2. `tensor.materialization.plan_materializations` had zero production consumers
   and two structural barriers on realistic graphs:
   - `_contexts()` enumerated all degree-≥4 nodes in topological order, so
     opaque inputs, retained outputs, and shared values exhausted the default
     `max_candidates=32` budget before reaching internal rewriteable
     `einsum`/`add` producers (for example, `W_abef` sat at index 40 in RCCSD
     `iteration` and index 41 in `lambda_transpose`).
   - Symbolic runtime-shape code generators (`tools/generate_rccsd_native.py`)
     build one representative TensorIR graph at tiny sentinel extents
     `REPRESENTATIVE = (2, 3)` where `v = 3 < o^2 = 4`. Pricing concrete work at
     `(2, 3)` rejected distributing `W_abef * tau` as a `work-regression`,
     retaining four simultaneous `O(V^4)` arena buffers (`7.62 GB` at `(20, 120)`).

## Decision

1. **Post-reassociation exact CSE (`python/generativeqc_compiler/tensor/optimize.py`):**
   When `reassociate_contractions=True` changes the graph and diagnostic
   bisection (`disabled_passes` / `stop_after`) is inactive, run exact
   value numbering (`_value_number`) plus `dead_nodes` cleanup on the
   reassociated graph without altering reduction order, and record
   `post_cse_changed` in `complexity_diagnostics["reassociation"]`.
2. **Actionable context ordering and explicit symbolic costing (`tensor/materialization.py`, `tensor/complexity.py`):**
   - Order single-consumer internal `einsum`/`add` producers ahead of opaque
     inputs, retained outputs, and shared values in `_contexts()`, preserving
     deterministic order within each tier.
   - Add opt-in `evaluation_extents: Mapping[str, int] | None = None` to
     `materialization_footprint` and `plan_materializations` (and internal
     `_reassociate_node`) so symbolic runtime-shape generators can price
     work/storage legality at explicit representative ratios without mutating
     `TensorSpec` shapes or weakening concrete-shape tests.
3. **Production RCCSD/Lambda wiring (`tools/generate_rccsd_native.py`):**
   Wire `plan_materializations(..., allow_reassociation=True, evaluation_extents={"occupied": 4, "virtual": 16})`
   into `_prepare_production` for non-strict graphs (preserving strict
   `preserve_reduction_order=True` expanded replay/audit oracles untouched).
4. **Ledger update (`manifests/maintenance/compiler_optimization_ledger.json`):**
   Advance `multi-output-fusion` `CCSD(T)` (`cpu` and `cuda`) from
   `represented` to `production` and update `data-residency-lifetime`
   `CCSD(T)` (`cpu` and `cuda`) notes to document active materialization
   elimination.

## Rejected alternatives

- **Enabling `plan_materializations` unconditionally inside `prepare_for_backend`:**
  Rejected because algebraic distribution (`distribute-add-einsum`) changes
  floating-point reduction order and requires explicit consumer admission and
  representative extent policy when lowering symbolic runtime-shape fixtures.
- **Changing `REPRESENTATIVE = (2, 3)` in `tools/generate_rccsd_native.py`:**
  Rejected because full-frame orbital index slices and existing fixture tests
  depend on the `(2, 3)` representative sentinel; explicit `evaluation_extents`
  solves symbolic costing cleanly without disturbing index-slice contracts.
- **Claiming `benchmark-qualified` in the ledger from synthetic tensor timings:**
  Rejected because `benchmark-qualified` requires complete end-to-end molecular
  endpoint evidence retained under `benchmarks/results/` with explicit
  regression budgets.

## Invariants

- Default `optimize(program)` (`reassociate_contractions=False`) preserves its
  exact 8-stage `PassManager` pass list, `rewrites` list, and `optimizer_identity`.
- `plan_materializations` with `evaluation_extents=None` preserves exact
  concrete-shape acceptance/refusal behavior (including rejecting losing
  lower-memory candidates such as `(2, 4)` concrete `D05_vv_ladder`).
- CPU and CUDA RCCSD preparation produce identical `Program.logical_hash` and
  identical `SymbolicArenaPlan` / `IterationReusePlan` layouts.
- Strict expanded replay (`replay_strict`, `lambda_independent_transpose_strict`)
  remains un-rewritten as the independent numerical reference.
- `tools/generate_rccsd_native.py` remains site-package independent (`python -S`,
  zero NumPy imports).

## Evidence

- **Symbolic graph counts & arena memory (`cross_size_arena=True`):**
  - RCCSD `iteration`: nodes `192 -> 177`, cuBLAS GEMM calls `220 -> 180` (-18.2%);
    arena at `(10, 40)` drops `13,687,406 -> 3,287,406` elements (-76.0%);
    arena at `(20, 120)` drops `952,518,406 -> 114,427,606` elements
    (`7.62 GB -> 0.92 GB`, -87.9%).
  - RCCSD `lambda_transpose`: nodes `402 -> 352`, einsums `249 -> 198` (-51);
    arena at `(10, 40)` drops `15,307,700 -> 10,187,700` elements (-33.4%);
    arena at `(20, 120)` drops `-40.8%`.
- **Real RTX 5090 (`sm_120`, CUDA 12.9.86, `sccache 0.16.0`) A/B measurements**
  (median of 8 timed runs after 2 warmups, `bench_rccsd_rtx5090.cu` linked
  directly against `generated_rccsd_cuda.cu.o`):
  - Parity vs independent expanded CUDA replay & Lambda transpose:
    - `(2, 5)`: `max_abs_diff <= 2.78e-17`
    - `(4, 16)`: `max_abs_diff <= 2.43e-16`
  - Latency & device arena memory (baseline `9916b99f7` -> Track 3):
    - `(4, 16)`: `iter_arena 2.669 -> 0.657 MB` (-75.4%), `iter_ms 1.601 -> 1.555 ms` (-2.9%), `iter_prep_ms 2.147 -> 2.062 ms` (-4.0%), `lam_ms 3.758 -> 3.442 ms` (-8.4%)
    - `(8, 32)`: `iter_arena 42.294 -> 10.149 MB` (-76.0%), `iter_ms 9.944 -> 9.738 ms` (-2.1%), `iter_prep_ms 10.645 -> 10.370 ms` (-2.6%), `lam_ms 25.190 -> 24.868 ms` (-1.3%)
    - `(10, 40)`: `iter_arena 103.136 -> 24.675 MB` (-76.1%), `iter_ms 20.434 -> 19.066 ms` (-6.7%), `iter_prep_ms 20.540 -> 19.855 ms` (-3.3%), `lam_ms 45.950 -> 45.854 ms` (-0.2%)
    - `(12, 48)`: `iter_arena 213.727 -> 51.049 MB` (-76.1%), `iter_ms 41.280 -> 40.343 ms` (-2.3%), `iter_prep_ms 39.122 -> 38.122 ms` (-2.6%), `lam_ms 86.271 -> 84.927 ms` (-1.6%)
- **Automated test suites:**
  - `test_tensor_materialization.py`, `test_materialization_rule_contracts.py`,
    `test_tensor_complexity.py`, `test_compiler_pass_manager.py`,
    `test_production_tensor_preparation.py`, `test_tensor_canonicalization.py`,
    `test_tensor_cse_shared_depth.py`, `test_compiler_optimization_ledger.py`,
    `test_optimization_adoption_boundaries.py`: all passed.
  - All 10 compiled RCCSD host test suites (39 tests, including determinant and
    TensorIR oracles, Lambda, Hamiltonian, iteration reuse, numeric capacity,
    independent schedule, no-NumPy codegen): 39 passed.

## Consequences

- For shapes with `v < o^2` (such as `(10, 40)` and `(12, 48)`), distributing
  `W_abef * tau` trades `+8%` scalar summands (`2 O^3 V^3` vs `2 O V^4`) for a
  `4x–8x` reduction in `O(V^4)` arena storage and memory bandwidth; on RTX 5090
  this yields a net `2%–7%` latency speedup in addition to the memory savings.
- `cmake/GenerativeQCGeneratedSources.cmake` now lists `complexity.py`,
  `materialization.py`, and `optimize.py` in `GENERATIVEQC_RCCSD_GENERATOR_INPUTS`
  so incremental builds regenerate RCCSD outputs whenever these passes change.

## Revisit when

- Complete molecular CCSD(T) endpoint benchmarks are retained under
  `benchmarks/results/`, enabling promotion from `production` to
  `benchmark-qualified`.
- Future DF/UCCSD/MP2 consumers wire `plan_materializations` or add runtime
  shape-switched dispatch if extreme `o >> v` workloads ever exhibit CPU work
  regression.

## References

- Issue #3472
- `python/generativeqc_compiler/tensor/optimize.py`
- `python/generativeqc_compiler/tensor/materialization.py`
- `python/generativeqc_compiler/tensor/complexity.py`
- `tools/generate_rccsd_native.py`
- `manifests/maintenance/compiler_optimization_ledger.json`
