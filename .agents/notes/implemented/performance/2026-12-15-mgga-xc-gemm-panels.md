# Decision: Host Thread-Pool & Single-Panel GEMM Contraction for mGGA, GGA, UKS, and Stationary XC Gradients

Status: implemented
Date: 2026-12-15

## Problem

Host DFT semilocal XC quadrature in `src/dft/xc.cpp` dominated native CPU and WebAssembly DFT runtime due to four compounding gaps:

1. `#include "runtime/web_threads.hpp"` was nested inside `#ifdef __EMSCRIPTEN__`, leaving `GENERATIVEQC_HAS_HOST_THREAD_POOL` undefined (`0`) on native CPU builds. Consequently, `integrate_semilocal_rks`, `integrate_semilocal_uks`, `integrate_pbe_rks_incremental_exact`, and `stationary_gga_xc_derivative` all executed single-threaded on native multi-core hosts.
2. Meta-GGA (`ingredient_mask == 15U`, `need_tau == true` — r2SCAN, r2SCAN-3c, omegaB97M-V, M06-2X) disabled GEMM panel contraction in both `integrate_semilocal_rks` and `integrate_semilocal_uks`, falling back to scalar $O(N_{\text{bf}}^2)$ loops for both feature projection (`rks_features`) and potential assembly at every grid point.
3. `integrate_semilocal_uks` gated GEMM panels on OpenBLAS only (excluding Emscripten's Eigen SIMD128 LP64 provider via `RksGgaGemm`) and forced `uks_threads = 1` whenever GEMM panels were active.
4. `integrate_pbe_rks_impl`, `integrate_lda_xc_pw_rks`, and `integrate_spin_xc` only routed through `integrate_semilocal_rks` / `integrate_semilocal_uks` on Emscripten, leaving native CPU PBE/PBE0/LDA on single-threaded scalar $O(N_{\text{bf}}^2)$ loops; and `stationary_gga_xc_derivative` computed both `rks_features` and `D * phi`, `D * grad(phi)` via scalar $O(N_{\text{bf}}^2)$ loops per point.

## Decision

1. **Unconditional host thread-pool inclusion and bounded scratch scaling**:
   - Include `"runtime/web_threads.hpp"` unconditionally in `src/dft/xc.cpp`.
   - Use a platform-appropriate per-call parallel scratch cap (`24 MiB` on `__EMSCRIPTEN__`, `256 MiB` on native CPU) and a minimum work threshold (`points * nao >= 4096`) so tiny unit-test grids avoid worker-wakeup overhead and preserve exact single-tile capacity diagnostics.
   - Continue to honor `runtime::resource_cpu_worker_limit()` via `web_threads::worker_count` so strict host-memory-budgeted calculations serialize cleanly.
2. **Single-panel GEMM contraction for LDA (`1U`), GGA (`7U`), and mGGA (`15U`) in both RKS and UKS**:
   - Reuse a single `max_points x nao` panel buffer (`gga_panel_bytes(n, max_points, 1)`) sequentially across:
     - feature projection: `Phi * D` for $\rho$ and $\nabla\rho$, plus `d_k Phi * D` ($k=0,1,2$) for $\tau = \frac{1}{2}\sum_k (\nabla_k \phi) \cdot ((\nabla_k \phi) D)$ when `need_tau`;
     - potential assembly: `Phi^T W0` with $W_0 = \frac{1}{2} w v_\rho \phi + \sum_k w v_{\nabla_k\rho} \nabla_k \phi$, plus `(d_k Phi)^T W_k` with $W_k = \frac{1}{2} w v_{\text{kin}} \nabla_k \phi$ when `need_tau`, followed by `finish_gga_potential` ($V \leftarrow V + V^T$).
   - Apply the same single-panel sequential contraction across alpha and beta spin channels in `integrate_semilocal_uks` using `RksGgaGemm` (binding OpenBLAS on native CPU and Eigen SIMD128 LP64 on Emscripten) and allow full multi-threading alongside panel GEMM.
   - Preserve exact cancellation/sign safety via per-point roundoff guards on both $\rho$ (`64 * eps * n * ||D|| * ||phi||^2`) and $\tau$ (`32 * eps * n * ||D|| * ||grad phi||^2`), falling back point-by-point to exact `rks_features` when triggered.
   - Gate LDA (`1U`) panel allocation on `!runtime::cpu_resource_observation.active` because `ks_host_resources.hpp` reserves `gga_panel_bytes` only when `first_ao_derivatives == true`.
   - Preserve `std::bad_alloc` retry fallbacks to `allow_panel = false` on both RKS and UKS.
3. **Unified PBE/LDA entry points**:
   - Route `integrate_lda_xc_pw_rks`, `integrate_spin_xc`, and `integrate_pbe_rks_impl` (both `allow_tail=true` and `allow_tail=false`) through `integrate_semilocal_rks` / `integrate_semilocal_uks` on all hosts, preserving the interior-v1 domain check and `ingredient_mask = 3U` diagnostic for PBE.
4. **GEMM-projected stationary nuclear XC gradients (`stationary_gga_xc_derivative`)**:
   - Compute `P_j = (d_j Phi) * D` ($j \in \{0, x, y, z\}$) via 4 GEMMs per spin per tile (bounded at 16 MiB per thread, disabled under `cpu_resource_observation.active` to preserve exact `cpu_stationary_xc_workspace_bytes` accounting, and with `std::bad_alloc` fallback to scalar), serving both nonlinear feature projection and the linear `D*phi` / `D*grad(phi)` gradient contractions.
   - Precompute validated AO centers once per call and fuse the RKS duplicate spin summation.

## Rejected alternatives

- **Allocating 4 simultaneous `count x n` panels (`P0..P3`) for mGGA SCF**: Would quadruple panel memory (`4 * gga_panel_bytes`), exceeding the existing `ks_host_resources.hpp` reservation (`gga_panel_bytes(n, tile, spins)`) and reducing thread counts under the 24 MiB WASM scratch cap for negligible packing savings.
- **Using `dsyrk` for the kinetic potential term**: $v_\tau$ has mixed sign across grid points, so `dsyrk` cannot be applied directly without splitting positive/negative points into separate buffers. `dgemm` with `0.5 * w * kinetic_coeff` handles arbitrary signs and reuses the single panel cleanly.

## Invariants

- Exact numerical parity (`< 5e-12`) against scalar `rks_features` / scalar potential / scalar nuclear gradient quadrature for RKS & UKS LDA, PBE, B3LYP, r2SCAN, and omegaB97M-V, including near-symmetric densities and `OccupiedOrbitals` factor routes.
- `ks_host_resources.hpp` and `cpu_stationary_xc_workspace_bytes` remain exact upper bounds under strict host-resource observation.
- Every GEMM-panel path retains an explicit bounded fallback to scalar quadrature on `nao < 32`, `points < 16`, missing BLAS, near-symmetric densities, or `std::bad_alloc`.

## Evidence

Measured on 16-core native CPU (OpenBLAS LP64, Release) and 6-thread Node.js WebAssembly (`build-web-mt`, Eigen 5.0.1 SIMD128, Release):

| Workload | Before | After | Speedup | Energy Parity |
| :--- | ---: | ---: | ---: | :--- |
| Native Ethanol B3LYP/def2-svp (`cpu_rks_semilocal_xc`, 15 calls) | 8.167 s (10.049 s tot) | 0.850 s (2.721 s tot) | 9.6x XC (3.7x tot) | `-154.9274060251` exact |
| Native Ethanol PBE/def2-svp (`rks_physical_evaluation`, 16 calls) | 25.513 s (27.086 s tot) | 0.566 s (2.114 s tot) | 45.1x eval (12.8x tot) | `-154.7261347415` exact |
| Native Ethanol r2SCAN-3c (`cpu_rks_semilocal_xc`, 16 calls) | 58.495 s (62.669 s tot) | 1.244 s (5.386 s tot) | 47.0x XC (11.6x tot) | `-154.9995086469` exact |
| Native Ethanol B3LYP/def2-svp (E+F, 19 builds + forces) | 15.482 s | 3.995 s | 3.9x tot | `-154.9274060251` exact |
| Native Ethanol+ B3LYP/def2-svp UKS (`uks_semilocal_xc`, 23 calls) | 14.865 s (17.868 s tot) | 1.702 s (4.826 s tot) | 8.7x XC (3.7x tot) | `-154.5466457745` exact |
| Native Benzene r2SCAN-3c (`cpu_rks_semilocal_xc`, 13 calls, nao=216) | >150 s | 2.217 s | >65x XC | `-232.1781420562` exact |
| WASM MT H2O/def2-svp PBE Direct (E+F) | 0.8906 s | 0.5806 s | 1.53x | `-76.273713199` exact |
| WASM MT C6H6 r2SCAN-3c (E, direct ERI + 18 builds) | 220.65 s | 196.10 s | -24.55 s (~185 s is direct ERI) | `-232.1781420562` exact |
| WASM MT `.wasm` size | 19,871,449 B | 19,855,604 B | -15.8 KiB | — |

Verification:
- `ctest --test-dir build --output-on-failure -R "dft|xc|ks|r2scan|wb97"`: 28/28 passed (including new `tiled_mgga_and_stationary_panels()` in `tests/native/test_dft.cpp` checking RKS/UKS LDA/PBE/r2SCAN/wB97M-V and PBE/B3LYP/r2SCAN stationary nuclear gradients on `nao = 38`).
- `pytest tests/python/test_dft_scf.py tests/python/test_xc_user_expression_scf.py tests/python/test_r2scan* tests/python/test_ks_dense_force_resources.py`: 146 passed, 80 skipped (CUDA-only), 0 failed.
- `node examples/web/wasm-smoke.mjs` on both `build-web` (1T) and `build-web-mt` (6T): all 94 DFT method/spin analytic force selectors passed.

## Consequences

- Eliminates the native/WASM scalar mGGA and UKS XC bottlenecks and removes ~200 lines of duplicated legacy scalar loops in `src/dft/xc.cpp`.
- Remaining Benzene r2SCAN-3c wall time on both native CPU (`18.1 s` prepare vs `2.2 s` XC) and WASM MT (`~185 s` direct ERI vs `~11 s` XC) is now dominated by direct 4-center ERI evaluation for `mTZVPP` `f`-shells when no density-fitting auxiliary basis is attached.

## Revisit when

- `RksAoCache` support is extended in `src/dft/rks.cpp` to B3LYP and meta-GGA functionals (which will further eliminate repeated `basis.evaluate` work across SCF iterations).
- `ks_host_resources.hpp` explicitly budgets panel scratch for LDA or stationary XC gradients under strict resource observation.

## References

- `src/dft/xc.cpp`
- `tests/native/test_dft.cpp` (`tiled_mgga_and_stationary_panels`)
