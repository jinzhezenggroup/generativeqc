# Decision: Multi-Threaded WASM-MT Dense BLAS (`cpu_gemm`, SIMD128 `cpu_sgemm`) and Single-Session Parallel Large-Matrix Symmetric Eigensolver

Status: implemented
Date: 2026-12-17

## Problem

On large molecules in browser WebAssembly with pthreads (`nao = 573..950`, `naux = 927..1500`), the linked Eigen 5.0.1 LP64 SIMD128 backend (`xtbloom-linalg-eigen.cpp`) executes `cblas_dgemm` and `SelfAdjointEigenSolver` (`dsyevd`) strictly single-threaded because Emscripten builds without OpenMP. A single `950x950` Fock/metric `dsyevd` took `888 ms` and a `950x950` `dgemm` took `217 ms` on one core while 11 WASM workers sat idle. In addition, GenerativeQC lacked a public single-precision `cpu_sgemm` entry point to exploit WASM SIMD128 `f32x4` (2x lane width and 2x lower memory bandwidth than `f64x2`) and native OpenBLAS `cblas_sgemm`.

## Decision

1. **Multi-Threaded Strided `cpu_gemm` on WASM-MT (`__EMSCRIPTEN_PTHREADS__`)**:
   - In `src/tensor/cpu_linalg.cpp`, route `emscripten_gemm` through `emscripten_gemm_parallel` which partitions the larger output dimension (`m >= n` row stripes, else column stripes) across `runtime::web_threads::run_parallel` calling strided Eigen SIMD128 `cblas_dgemm` directly on disjoint sub-blocks of `C` (zero extra copies/allocations).
   - Guard parallelism strictly with `plan.thread_ownership != CpuLinalgThreadOwnership::task_parallel`, `!runtime::web_threads::in_parallel_region`, `!runtime::web_threads::PersistentPool::is_busy()`, `max(m, n) >= 32`, and `m * n * k >= 20e6` (calibrated to exceed Node/browser WASM pthread condvar wakeup latency of ~3-4 ms).
   - In `src/scf/solver/cpu_target_eigen.cpp`, use `CpuLinalgThreadOwnership::provider_parallel` under `#ifdef __EMSCRIPTEN__` (preserving `task_parallel` 100% unchanged on native CPU) so top-level SCF orthogonalization, diagonalization, commutator residual, and preliminary density GEMMs utilize the WASM-MT pool while nested calls stay serial.

2. **Public `cpu_sgemm` (`float` GEMM) with OpenBLAS and WASM SIMD128 `f32x4`**:
   - Added `cpu_sgemm` to `src/tensor/cpu_linalg.{hpp,cpp}` mirroring `cpu_gemm`.
   - Native CPU dispatches to OpenBLAS `cblas_sgemm` / `scipy_cblas_sgemm` under `#if GENERATIVEQC_HAS_OPENBLAS && (defined(CBLAS_H) || defined(CBLAS_ENUM_DEFINED_H))` (keeping minimal test stub `cblas.h` fixtures compiling cleanly).
   - Emscripten and scalar builds use a BLIS-style L1/L2 cache-blocked `4x8` (`MC=64, NC=128, KC=128`) microkernel with explicit WASM SIMD128 `f32x4` intrinsics (`<wasm_simd128.h>`, 2x k-unrolled, zero-padded edge packing) and WASM-MT row/column striping above `m * n * k >= 32e6` when outside a parallel region and permitted by thread ownership.

3. **Single-Session Parallel Blocked WY + Gu-Eisenstat D&C Symmetric Eigensolver (`n >= 192`) on WASM-MT**:
   - For `n >= 192` on `__EMSCRIPTEN_PTHREADS__` when `absolute_off_diagonal_tolerance == 0.0` and outside any parallel region, `cpu_symmetric_eigen` executes all three phases inside a **single** `runtime::web_threads::run_parallel` session synchronized by a lock-free atomic `SpinBarrier`:
     - **Phase 1 (`dsytrd`, `nb = 32`)**: Blocked WY Householder tridiagonalization using an explicit WASM SIMD128 `f64x2` 4-row symmetric matvec and parallel Eigen SIMD128 trailing GEMM `B = V_trail * W_trail^T` followed by symmetric update `A_trail -= B + B^T`.
     - **Phase 2 (`dstedc`)**: Non-recursive bottom-up iterative Gu-Eisenstat divide-and-conquer tridiagonal eigensolver (`tql2` leaves `m <= 48` solved in parallel, exact `dlaed2` deflation, shifted-pole 2-pole rational secular solver anchored at the nearer pole with bracket tolerance relative to `|tau|` alone, `frexp`/`ldexp`-scaled Gu-Eisenstat `z_hat` reconstruction, and 3-bucket `[left, mixed, right]` block-sparse Eigen GEMM merge).
     - **Phase 3 (`dormtr`, `nb = 32`)**: Blocked WY Householder back-transformation `Q := H_0 ... H_{n-3} Q` where each worker independently transforms its disjoint column stripe `[c0, c1)` across all panels.
   - Any `std::bad_alloc` or secular/leaf non-convergence leaves the input `matrix` untouched and falls back cleanly to Eigen's single-threaded `dsyevd`.

## Rejected alternatives

- **Per-column / per-panel `run_parallel` calls inside `dsytrd`/`dstedc`/`dormtr`**: Measured `2920 ms` at `N = 950` (vs `888 ms` single-threaded) because `PersistentPool::run` wakes all spawned workers via `std::condition_variable::notify_all()` (~3.5 ms per call in Node/V8 WASM pthreads); 822 per-column matvec calls spent ~2.7 s in condvar wakeup overhead alone. Fusing all three phases into one `run_parallel` session with a lock-free `SpinBarrier` cut `N = 950` `syevd` from `2920 ms` to `142.9 ms` (`6.22x` faster than Eigen).
- **Partial worker throttling (`nt = 2..6`) for medium GEMMs**: Because `PersistentPool::run` calls `cv_start_.notify_all()`, waking 2 workers incurs the same full-pool wakeup cost as waking 12 workers. Using full concurrency above the breakeven FLOP threshold (`20e6` for FP64, `32e6` for FP32) avoids regression on `N <= 256` while maximizing scaling at `N = 573..950`.
- **Stopping secular iteration on `hi - lo <= 2*eps*(|tau| + |origin|)`**: Adding `|origin|` prematurely terminated roots close to a pole (`tau ~ 1e-10`, `origin ~ 1`), degrading eigen residual from `1e-15` to `6e-10`. Checking `width <= 4*eps*|tau|` preserves all 53 bits of shifted precision and yields `~2e-15` residual.
- **Calling `Eigen::MatrixXf` from `cpu_linalg.cpp`**: `xtbloom-linalg-eigen.cpp` is pinned by SHA-256 and does not export `cblas_sgemm`, and `cpu_linalg.cpp` does not include Eigen headers. The self-contained `4x8` SIMD128 `f32x4` kernel reaches `180 GFLOP/s` (12T) with zero external dependency changes.

## Invariants

- Native CPU thread ownership (`task_parallel` in `cpu_target_eigen.cpp`) and OpenBLAS/LAPACKE contracts remain unchanged.
- Nested calls to `cpu_gemm`, `cpu_sgemm`, and `cpu_symmetric_eigen` from inside any `web_threads::run_parallel` region never deadlock and fall back cleanly to serial execution.
- `cpu_symmetric_eigen` preserves ascending eigenvalue ordering, `||A Q - Q diag(w)||_F / ||A||_F < 1e-13`, `||Q^T Q - I||_F < 1e-13`, extreme-scale invariance (`1e±120`), degenerate/Wilkinson stability, and block-diagonal symmetry preservation in `cpu_target_eigen`.
- Single-threaded Emscripten (`build-web`, without `-pthread`) compiles cleanly with zero pthread header dependencies.

## Evidence

Measured on 12-thread Node v22.22.0 WASM-MT (`build-web-mt`, Emscripten 4.0.21, `-O3 -pthread -msimd128`):

| Size | Operation | Before (`758f7b0ecf`) | After | Speedup | Accuracy |
|------|-----------|-----------------------|-------|---------|----------|
| `N = 256` | `cpu_gemm` (FP64) | 5.45 ms (6.15 GF/s) | 6.03 ms (5.57 GF/s, 1T) | ~0.90x (below MT wakeup) | `err = 7.1e-14` |
| `N = 256` | `cpu_sgemm` (FP32) | N/A | 2.58 ms (13.01 GF/s, 1T) | 2.11x vs FP64 | `err = 1.2e-05` |
| `N = 256` | `cpu_symmetric_eigen` | 19.49 ms (`4.64e-15`) | 19.58 ms (`1.82e-15`) | 1.00x | `orth = 3.91e-14` |
| `N = 573` | `cpu_gemm` (FP64) | 47.73 ms (7.88 GF/s) | 7.65 ms (49.19 GF/s) | **6.24x** | `err = 1.5e-13` |
| `N = 573` | `cpu_sgemm` (FP32) | N/A | 4.94 ms (76.22 GF/s) | **9.66x vs FP64** | `err = 1.5e-05` |
| `N = 573` | `cpu_symmetric_eigen` | 201.44 ms (`6.71e-15`) | 49.98 ms (`2.42e-15`) | **4.03x** | `orth = 7.38e-14` |
| `N = 950` | `cpu_gemm` (FP64) | 216.55 ms (7.92 GF/s) | 22.91 ms (74.86 GF/s) | **9.45x** | `err = 1.8e-13` |
| `N = 950` | `cpu_sgemm` (FP32) | N/A | 9.52 ms (180.06 GF/s) | **22.7x vs FP64** | `err = 4.3e-05` |
| `N = 950` | `cpu_symmetric_eigen` | 888.35 ms (`9.07e-15`) | 142.90 ms (`2.82e-15`) | **6.22x** | `orth = 1.10e-13` |

- `.wasm` bundle size: `19,985,506 bytes` -> `20,032,177 bytes` (`+46.6 KiB`, `+0.23%`).
- Adversarial WASM-MT stress suite passed (`rel_res <= 2.61e-15`, `orth <= 3.37e-14`): zero, identity, duplicate diagonal, rank-1 (199-fold degenerate), clustered degenerate (50+50 identical + `1e-12` split), Wilkinson `W_201`, block-diagonal `256`, extreme scales `1e±120`, 4-transpose MT/ST `cpu_gemm`/`cpu_sgemm` parity, and nested-parallel deadlock safety.
- Native CTests passed: `generativeqc_cpu_linalg_tests`, `generativeqc_cpu_target_eigen_tests`, `generativeqc_density_fitting_tests`, `generativeqc_dft_api_tests` (4/4).
- Native Python suite passed: `test_cpu_lp64_provider.py`, `test_cpu_ks_final_closure.py`, `test_dft_scf.py`, `test_analytic_ecp_uks_hessian.py` (81 passed, 22 CUDA-only skipped).
- WASM-MT `wasm-smoke.mjs` (94 DFT force selectors + optimization + cube/MT) and `vibration-smoke.mjs` passed on 12T; WASM-ST (`-pthread` omitted) compilation check passed cleanly.

## Consequences

- Adds ~1,000 lines of self-contained parallel BLAS/eigensolver code in `src/tensor/cpu_linalg.cpp`, guarded strictly to `__EMSCRIPTEN_PTHREADS__` (except `cpu_sgemm`, which is available on all platforms).
- Peak temporary workspace during parallel `cpu_symmetric_eigen` is ~`3 * n^2 * 8` bytes (~22 MiB at `n = 950`), with `std::bad_alloc` fallback to Eigen `dsyevd`.

## Revisit when

- `PersistentPool` adds a spin-wait or low-latency futex wake path that drops pool wakeup latency below ~0.5 ms (allowing lower MT FLOP thresholds for `N = 128..256`).
- Emscripten ships first-class multi-threaded WASM BLAS/LAPACK or relaxed-SIMD FMA (`f32x4.relaxed_madd` / `f64x2.relaxed_madd`) becomes baseline across all target browsers.

## References

- `src/tensor/cpu_linalg.hpp`, `src/tensor/cpu_linalg.cpp`
- `src/scf/solver/cpu_target_eigen.cpp`
- `tests/native/test_cpu_linalg.cpp`, `tests/native/test_cpu_target_eigen.cpp`
- `examples/web/wasm-smoke.mjs`, `examples/web/vibration-smoke.mjs`
