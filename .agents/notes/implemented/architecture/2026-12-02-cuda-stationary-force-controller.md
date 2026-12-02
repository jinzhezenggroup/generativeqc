# Decision: Keep Public CUDA Stationary Forces in the Prepared Native Owner

- **Status**: Implemented
- **Refs**: `#2227` (`R1.3`, `R1.4`, `R6.5`)
- **Date**: 2026-12-02

## Problem

After `#3431` retired the CPU stationary Python compatibility force controller (`R1.2`), `PreparedBatch.execute` still retained a CUDA compatibility detour (`cuda_compatibility` -> `_public_dft_cuda_force` / `_stationary_cuda_compiler`) whenever a CUDA item reported `native_dft_forces == False`. In addition, ordinary `precision="auto"` (without an application precision budget) was excluded from `native_cuda_stationary_binding` even though CUDA `AUTO` SCF always completes strict FP64 refinement before publishing a converged final state, and unqualified CUDA batch items threw batch-wide instead of per-slot `STATUS_NOT_IMPLEMENTED`.

## Decision

1. **Admit strict-FP64-refined CUDA `precision="auto"` in the native stationary owner (`src/methods/dft_method.cpp`)**:
   - `native_cuda_stationary_binding` admits ordinary `GENERATIVEQC_PRECISION_AUTO` (when `application_precision_budget[0] <= 0.0`, preserving `automatic_program` strict-FP64-only and existing `application_precision_budget` gates).
   - `native_cuda_stationary_gradient_once` verifies `expected.strict_physical_fock || expected.relaxed_stationarity` before borrowing device state and fails closed with `GENERATIVEQC_STATUS_NUMERICAL_FAILURE` otherwise.
2. **Per-slot native refusal for unqualified CUDA force items (`src/methods/dft_method.cpp`)**:
   - Generalized per-slot `STATUS_NOT_IMPLEMENTED` refusal to both CPU and CUDA batches before rebuilding an item's plan or launching SCF, isolating admitted neighbors and preserving warm state for energy-only replay, while keeping the batch-wide refusal for explicit energy-only DF capacity promises.
3. **Retire public CUDA Python compatibility force dispatch (`python/generativeqc/batch.py`)**:
   - Public `PreparedBatch.execute` on both CPU and CUDA now dispatches directly to the prepared native runtime without invoking `_public_dft_cuda_force`, `_stationary_cuda_compiler`, `SnapshotGridCache`, `_ResidentNonlocalForceOwner`, `_resident_ao_maps`, or `NativeKsDispersion.compatibility_owner()`.
   - `_public_dft_cuda_force` remains private for explicit diagnostic/policy unit tests (mirroring `_public_dft_cpu_force` in `#3431`) and is never used as a public fallback.

## Verification

- Real RTX 5090 via Slurm `srun`:
  - `tests/python/test_cuda_stationary_public_route.py`: 10/10 passed (`precision="auto"` native CUDA forces across `lda-rks`, `pbe-rks`, `pbe-uks`, `pbe0-rks`, `pbe0-uks`, `b3lyp-rks`, `r2scan-rks`, `wb97m-v-rks` against strict FP64 and independent PySCF analytic gradients with zero extra D2H matrix export and `_public_dft_cuda_force`/`_stationary_cuda_compiler`/`StationaryKsState.from_native` forbidden; plus mixed-batch per-slot refusal/neighbor isolation and all-refused energy replay).
  - `tests/python/test_public_native_cuda_forces.py`, `tests/python/test_wb97mv_spherical_f_direct_cuda.py`, and `tests/python/test_mixed_rsh_df_forces.py` (`cuda-native` cases): passed with zero failures.
- CPU routing, shard ownership, user-XC, and error-isolation suites: `test_batch_force_errors.py`, `test_cpu_stationary_public_route.py`, `test_dft_mixed_native_forces.py`, `test_mixed_rsh_df_forces.py`, `test_ci_shard_ownership.py`, `test_xc_user_expression_scf.py`, `test_stationary_aot_no_compiler.py`, `test_stationary_composite_cuda_routing.py`, `test_ecp_cuda_public_boundary.py`, `test_public_stationary_policy_forwarding.py`: all passed.
