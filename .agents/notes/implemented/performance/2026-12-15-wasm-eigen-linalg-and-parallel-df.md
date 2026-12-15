# Decision: Wire WASM Eigen LP64 into `cpu_linalg`, replace DFT/HF O(N^4) Jacobi with LAPACK/Eigen, and parallelize low-rank DF-J/K

Status: implemented
Date: 2026-12-15

## Problem

Three related linear-algebra and density-fitting bottlenecks dominated CPU and WebAssembly SCF workloads:

1. **Unwired Eigen LP64 on WebAssembly**: `examples/web/CMakeLists.txt` statically links `generativeqc_web_eigen` (Eigen 5.0.1 SIMD128 CBLAS/LAPACKE wrappers) and defines `GENERATIVEQC_WEB_EIGEN_LP64` on `src/tensor/cpu/lp64_provider.cpp`, but Web builds configure `-DGENERATIVEQC_CPU_LINALG_PROVIDER=scalar`. As a result, `src/tensor/cpu_linalg.cpp` never dispatched to Eigen — leaving every GEMM, GEMV, SYRK, TRSM, Cholesky, and symmetric eigensolve (including `factor_density_fitting_metric`) on scalar loops and Jacobi.
2. **O(N^4) classical max-pivot Jacobi in DFT/HF SCF**: `src/dft/rks.cpp`, `src/dft/uks.cpp`, `src/dft/cosx_scf.cpp`, and primary CPU HF setup/residuals called `scf::reference::generalized_eigen`, `scf::reference::symmetric_orthogonalizer`, and `scf::reference::commutator_residual`, running naive triple-loop `reference::multiply()` and classical max-pivot Jacobi even on native CPU builds with OpenBLAS/LAPACKE linked and on WASM builds with Eigen linked.
3. **Single-threaded AO-density `O(N_aux N_bf^3)` DF**: `src/scf/density_fitting.cpp` gated dense BLAS/Q-major caching strictly on `tensor::cpu_openblas_built()` (false on WASM), ran DF-J, DF-K, metric transforms, and gradient contractions single-threaded, and computed DF-K via `O(N_aux N_bf^3)` AO-density products instead of `O(N_aux N_occ N_bf^2)` occupied-orbital contractions.

## Decision

1. **Runtime-bound WASM Eigen LP64 in `src/tensor/cpu_linalg.cpp`**:
   - Added `tensor::cpu_dense_provider_available()` (`cpu_openblas_built()` natively; cached `tensor::cpu::prepare_lp64_runtime_backend()` readiness under `#ifdef __EMSCRIPTEN__`).
   - Dispatched `cpu_gemm` (`m*n*k >= 256`), `cpu_gemv` (`m*n >= 256`), `cpu_syrk` (`n >= 16`), `cpu_trsm` (square non-unit `n >= 16`), `cpu_cholesky_lower` (`n >= 16`, preserving strict upper triangle untouched), and `cpu_symmetric_eigen` (`n >= 16` with `absolute_off_diagonal_tolerance == 0.0`) to the linked Eigen LP64 backend via `lp64_provider.hpp` bindings, with bounded `std::bad_alloc` and small-matrix scalar fallbacks.
   - Kept native CPU `cpu_linalg.cpp` dispatch behavior unchanged.
2. **LAPACK/Eigen SCF diagonalization, orthogonalization, and commutator residual**:
   - In `src/scf/solver/cpu_target_eigen.cpp`: routed `cpu_target_eigen` (`n >= 16`) and `cpu_preliminary_eigen` to OpenBLAS/LAPACKE (native) or Eigen SIMD128 (WASM), passed provider-backed `cpu_gemm` validation products into `validate_eigen_frame` while keeping identical physical residual/orthogonality acceptance gates, and added `cpu_symmetric_orthogonalizer` and `cpu_commutator_residual`.
   - Migrated `src/dft/rks.cpp`, `src/dft/uks.cpp`, `src/dft/cosx_scf.cpp`, and primary CPU HF (`n >= 16` in `src/scf/solver/mean_field_driver.cpp`) to these helpers while keeping `scf::reference::symmetric_eigen` / `run_cpu_reference_fock_strategy` untouched for independent reference-oracle isolation and small-basis (`n < 16`) tests.
3. **Parallel low-rank / occupied-MO DF in `src/scf/density_fitting.cpp`**:
   - Enabled dense BLAS/Eigen dispatch and Q-major caching whenever `tensor::cpu_dense_provider_available()` holds.
   - Multi-threaded `validate_three_center` (32x32 cache-blocked), `orthonormalize_density_fitting_three_center`, `build_coulomb`, `build_exchange`, and DF reverse-weight gradient contractions with `runtime::web_threads::run_parallel` (using `task_parallel` single-threaded BLAS per worker when local thread control or reentrant Eigen is available, and deterministic `tid = 0..active-1` reductions).
   - Added `O(N_aux N_occ N_bf^2)` Q-batched factorized DF-K via both optional explicit `DensityFittingOccupiedFactor` (verified against `D` to `1e-12`) and automatic self-verifying complete-pivoting Cholesky (`D = L L^T` checked to `||D - L L^T||_max <= 1e-13 * max(1, ||D||_max)`), with exact AO-density DF-K fallback for asymmetric, indefinite, high-rank, or OOM cases.

## Rejected alternatives

- **Hard-linking `cblas_dgemm`/`LAPACKE_dsyevd_work` directly in `cpu_linalg.cpp`**: Rejected because standalone Emscripten builds/tests without `generativeqc_web_eigen` would fail to link; binding through `tensor::cpu::prepare_lp64_runtime_backend` preserves a zero-dependency scalar fallback.
- **Replacing `scf::reference::symmetric_eigen` in place**: Rejected because reference-oracle isolation tests (`test_cpu_oracle_bridge`, `test_uhf_final_state`) and physical-reference exports require an independent reference eigensolver.
- **Unverified `C_occ` passthrough for DF-K**: Rejected because mixed, damped, warm, or hook-modified densities violate `D = s C_occ C_occ^T`; self-verifying pivoted Cholesky and witness-checked explicit factors guarantee `< 1e-12` parity across all callers without fragile caller-side bookkeeping.

## Invariants

- Every `cpu_target_eigen` / `cpu_preliminary_eigen` solve still passes `validate_eigen_frame` physical residual and metric orthogonality gates.
- Native `n < 16` scalar target-eigen contracts (`test_cpu_target_eigen`, `test_cpu_linked_eigen_profile`, `test_cpu_oracle_bridge`, `test_uhf_final_state`) and reference-oracle observation counts remain unchanged.
- `build_density_fitting_rhf_jk` / `build_density_fitting_uhf_jk` remain exact (`< 1e-12` vs four-center RI oracle) for nonsymmetric `B`, asymmetric/indefinite/zero densities, and stale Q-major caches.
- All parallel reductions use deterministic thread-index order and bounded `std::bad_alloc` fallback to single-threaded execution.

## Evidence

- **Native C++ tests**: 20/20 CTests passed (including new unit tests in `tests/native/test_density_fitting.cpp` and `tests/native/test_cpu_target_eigen.cpp`); 229/229 Python tests passed in `test_scf_structure.py`, `test_cpu_lp64_provider.py`, `test_generalized_eigen.py`.
- **WebAssembly tests**: `wasm-smoke.mjs` passed on both WASM ST (1T, 19,532,950 B) and WASM MT (6T, 19,930,676 B, +0.30% vs 19,871,449 B baseline); `vibration-smoke.mjs` passed on WASM MT (6T).
- **WASM MT Benzene (`def2-SVP`, `def2-svp-rifit`, 6T) before -> after**:
  - RHF (DF): `16.812s -> 3.906s` (**4.30x**, 11 iters, `|ΔE| = 2e-10 Ha`)
  - PBE-RKS (DF, E): `18.845s -> 9.403s` (**2.00x**, 18->14 iters, 24->16 fock, `|ΔE| = 4e-10 Ha`)
  - PBE-RKS (DF, E+F): `25.542s -> 15.535s` (**1.64x**, 18->15 iters, 17 fock)
  - B3LYP-RKS (DF, E): `26.092s -> 11.366s` (**2.30x**; `bench_wasm.mjs`: `28.229s -> 10.932s`, **2.58x**, `|ΔE| = 3e-10 Ha`)
  - PBE-RKS (Direct, E): `13.938s -> 10.335s` (**1.35x**)
  - B3LYP-RKS (Direct, E): `17.948s -> 11.905s` (**1.51x**)
- **Native CPU Benzene (`def2-SVP`, `def2-svp-rifit`) before -> after**:
  - RHF (DF): `2.260s -> 1.042s` (**2.17x**, 11 iters)

## Consequences

- `.wasm` binary size increases by ~59 KiB (+0.30%) for the Eigen dispatch adapters and parallel low-rank DF-K loops.
- Remaining time in Benzene PBE/B3LYP/r2SCAN-3c is now dominated by 3-center/4-center integral evaluation and DFT XC quadrature rather than linear algebra or DF contraction.

## Revisit when

- `src/integrals/density_fitting_metric.cpp` adopts LAPACK `dsyevd` on native CPU (further accelerating native DF setup at large `naux`).
- WebGPU dense linear algebra or packed symmetric DF-K storage is introduced for Web builds.
