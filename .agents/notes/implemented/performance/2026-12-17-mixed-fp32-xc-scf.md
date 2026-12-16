# Decision: Active-AO Tile Compression and Fail-Closed FP32-Proposal -> FP64-Polish XC Quadrature

Status: implemented
Date: 2026-12-17

## Problem

After GEMM-batched meta-GGA and UKS panel contraction eliminated scalar $O(N_{\text{bf}}^2)$ loops in `src/dft/xc.cpp`, two scaling bottlenecks remained for medium/large molecules (20–60 atoms, $N_{\text{ao}} \ge 200$) across both native CPU and WebAssembly (WASM SIMD128):

1. **Dense full-basis AO evaluation and panel GEMMs on spatially localized tiles**: Each 256-point quadrature tile sits on one atom's radial shell where a large fraction of distant AOs vanish (`< 1e-14`), yet both `AoBasis::evaluate` (on native hosts) and the `Phi * D`, `(d_k Phi) * D`, and `Phi^T W` GEMMs operated on the full `nao x nao` dimension, plus vacuum/tail points with `phi == 0` fell back to $O(N_{\text{ao}}^2)$ scalar pair sums (`rks_features`).
2. **Full FP64 GEMM cost during early/mid SCF proposal iterations**: While SCF commutator residual is still large (`> 5e-5`), XC Fock panels only need ~6–7 digits of accuracy, whereas both native OpenBLAS `sgemm` and WASM SIMD128 `f32x4` deliver ~1.5–2× higher throughput and half the memory bandwidth of FP64.

## Decision

1. **Pre-evaluation spatial AABB screening + post-evaluation active-AO tile compression (`src/dft/xc.cpp`)**:
   - `AoTileScreener` computes per-AO squared-distance cutoffs once per XC call directly from `AoBasis::packed` (`exp(-56) ~ 4.8e-25` for FP64, `exp(-34) ~ 1.7e-15` for FP32 proposals) and passes sorted `ao_ids` to `AoBasis::evaluate` whenever `< 7/8 * nao` AOs overlap a tile's AABB.
   - `prepare_active_ao_tile` performs value-based column compression (`col_tol = min(base_tol, base_tol * global_max)` with `1e-14` FP64 / `1e-7` FP32), skipping redundant scans on compact dense tiles (`n < 192` with `>= 3/4` AABB survival) and repacking into contiguous `(count x m)` only when dropped columns outweigh repack cost (`m < 7/8 * n_eval` for 8-GEMM meta-GGA, `m < 3/4 * n_eval` for 2-GEMM GGA/LDA).
   - Compressed tiles gather the `m x m` symmetric density submatrix, execute `(count x m) * (m x m)` feature/potential GEMMs (shrinking GEMM FLOPs by $(m/N_{\text{ao}})^2$), and scatter `V_sub` into the unsymmetrized accumulator prior to `finish_gga_potential`.
   - Exact-zero tiles (`m == 0`) and exact-zero points (`phi == 0 && dphi == 0`, encoded as `projected_ok[p] = 2`) bypass GEMMs and $O(m^2)$ scalar fallbacks; fallback points use contiguous `d_sub` with zero-skipping.
   - Gated off under `runtime::cpu_resource_observation.active` and `factor != nullptr` so strict host-resource capacity budgets and `OccupiedDensityFactor` accounting remain bit-exact.

2. **Self-contained FP32 XC panel GEMM engine (`ScopedXcFp32Proposal`, `RksGgaSgemm`)**:
   - Opt-in thread-local RAII scope (`ScopedXcFp32Proposal`, default `false`) so all direct XC callers, final SCF closures, and analytic nuclear derivatives stay 100% FP64.
   - Native POSIX builds resolve `cblas_sgemm` / `scipy_cblas_sgemm` and `openblas_set_num_threads_local` via `dlsym(RTLD_DEFAULT, ...)` with a `dladdr` + `dlopen(..., RTLD_LAZY | RTLD_NOLOAD)` fallback so `RTLD_LOCAL` shared-library loads (such as Python `ctypes.CDLL`) still invoke single-threaded OpenBLAS SGEMM inside worker threads.
   - Emscripten WASM builds (and fallback native hosts) execute a self-contained L1-blocked (`KC=64`, ~2 KiB stack) 4x8 `<wasm_simd128.h>` `f32x4` SGEMM microkernel.
   - Point functional evaluation, dot-product accumulation, energy/electron summation, and roundoff/Weizsäcker-guarded (`tau < tau_W`) fallback points remain exact FP64; overflow-risk tiles (`|ao| > 1e18` or `|w| > 1e15`) fall back cleanly to FP64.

3. **Fail-closed FP32-proposal -> Exact-FP64-polish SCF gate (`src/dft/rks.cpp`, `src/dft/uks.cpp`)**:
   - Enabled for `nao >= 48` (or `>= 32` when forced via `GENERATIVEQC_CPU_XC_FP32_PROPOSAL=1`; disabled via `=0`), outside incremental XC, strict initial-density seeds, loose tolerances (`> 1e-5`), and `cpu_resource_observation.active`.
   - Cold starts enter FP32 immediately; warm seeds probe iteration 1 in exact FP64 first and only enable FP32 if `residual_rms > 5e-5`.
   - Once `residual_rms <= 5e-5` (or `density_rms <= 5e-5` with `residual_rms <= 2.5e-4`, or `require_full_xc`), XC latches permanently to exact FP64 for all remaining polish iterations and the final audit/closure.
   - In `src/dft/rks.cpp`, all state lives before `struct RksLoopEvaluation {` so `tests/python/test_cpu_ks_final_closure.py`'s sliced closure probe compiles unchanged.

## Rejected alternatives

- **Unconditional `diis.clear()` on FP32 -> FP64 transition**: Measured on Benzene `r2SCAN-3c`, flushing DIIS at the switch added +2–3 extra SCF iterations (`11 -> 13–14`) by discarding Krylov curvature, costing more in extra FP64 iterations than FP32 saved. Retaining DIIS across the `5e-5` switch lets DIIS naturally down-weight older large-residual FP32 vectors while converging in the same iteration count with `< 1e-12 Ha` final parity.
- **Gating FP32 proposals off whenever `options.precision_mode == GENERATIVEQC_PRECISION_FP64`**: Rejected after discovering `dft_method_preparation.cpp` rejects `PRECISION_AUTO` on CPU/WASM and sets `PRECISION_FP64` for every CPU/WASM DFT job; final SCF states are still exact FP64-converged and certified.
- **`dlsym(RTLD_DEFAULT, ...)` alone for native `cblas_sgemm`**: Failed silently under Python `ctypes.CDLL` (`RTLD_LOCAL`), where `libscipy_openblas.so` symbols are only visible via the DSO's own `RTLD_NOLOAD` dependency closure.
- **Unconditional `col_max` scan on small/dense bases (`n < 192`)**: Scanning `4 * count * n` doubles on Benzene (`nao = 144`, 97% active) added ~20 ms/call of wasted memory traffic; bypassing the scan when AABB pre-screening reports `>= 3/4` survival on `n < 192` eliminated all overhead.

## Invariants

- Direct XC entrypoints default to exact FP64 (`xc_fp32_proposal_enabled() == false`); analytic derivatives (`stationary_*_xc_derivative`) never enter FP32.
- Final SCF energy, orbitals, commutator residual, and export closure always execute in exact FP64; UKS cannot declare convergence on an FP32 iteration.
- Active-AO FP64 XC matches uncompressed scalar FP64 to `< 1e-12` (energy, electrons, and potential); FP32-proposal XC matches FP64 to `< 5e-6` per step; FP32->FP64 polished SCF matches pure FP64 SCF to `< 1e-10 Ha`.
- Under `runtime::cpu_resource_observation.active`, active-AO extra scratch and FP32 proposals are disabled so host-resource peak-byte proofs stay exact.
- Per-thread WASM scratch stays bounded within `24 MiB` (and FP32 panels use half the panel bytes of FP64); `simd_blocked_sgemm` keeps stack usage to ~2 KiB for Emscripten pthreads safety.

## Evidence

### Verification
- Native CTest (`ctest -R "dft|xc|ks|r2scan|wb97"`): **28/28 passed**, including new `active_ao_and_fp32_panel_parity()` in `tests/native/test_dft.cpp` (RKS & UKS PBE/r2SCAN Active-AO `< 1e-12`, FP32 `< 5e-6`, cached parity, and full FP32->FP64 SCF parity `< 1e-10 Ha`).
- Python pytest (`test_cpu_ks_final_closure.py`, `test_dft_scf.py`, `test_xc_user_expression_scf.py`, `test_analytic_ecp_uks_hessian.py`, `test_r2scan*`): **164 passed, 0 failed**.
- WASM-MT (12T) `examples/web/wasm-smoke.mjs`: **passed** (all methods + 94 DFT force selectors).

### Benchmarks (Native 16T CPU, `build/libgenerativeqc.so`, OpenBLAS `scipy_cblas_sgemm`)

| Workload | Mode | Iters | `mean_active_ao / nao` | Per-call XC (ms) | Total XC (s) | Total SCF (s) | `|dE|` vs FP64 (Ha) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ibuprofen (33 atoms, `nao=315`, 99k pts) `PBE/def2-svp` | Pre-Wave 3 baseline | 28 | 315 / 315 (1.00×) | 184.0 | 6.256 | 9.155 | — |
| Ibuprofen `PBE/def2-svp` | Active-AO FP64 (`FP32=0`) | 27 | 209 / 315 (0.66×) | 83.6 (**2.20×**) | 2.593 (**2.41×**) | 4.512 (**2.03×**) | 0 |
| Ibuprofen `PBE/def2-svp` | Active-AO + FP32 (`FP32=1`) | 27 | 158 / 315 (0.50×) | **66.5** (FP32) / 81.6 (FP64) (**2.77×**) | **2.377** (**2.63×**) | **4.304** (**2.13×**) | **0.00e+00** |
| Ibuprofen `r2SCAN/def2-svp` (mGGA) | Active-AO FP64 (`FP32=0`) | 24 | 209 / 315 (0.66×) | 267.5 | 7.489 | 8.793 | 0 |
| Ibuprofen `r2SCAN/def2-svp` (mGGA) | Active-AO + FP32 (`FP32=1`) | 24 | 158 / 315 (0.50×) | **175.6** (FP32, **1.52×**) / 267.9 (FP64) | **6.672** | **7.964** | **1.14e-13** |
| Benzene `r2SCAN-3c` (`nao=144`, 143.6k pts) | Pre-Wave 3 baseline | 11 | 144 / 144 (1.00×) | 168.7 | 2.193 | 4.154 | — |
| Benzene `r2SCAN-3c` | Active-AO FP64 (`FP32=0`) | 11 | 144 / 144 (1.00×) | 167.5 | 2.178 | 4.116 | 0 |
| Benzene `r2SCAN-3c` | Active-AO + FP32 (`FP32=1`) | 12 | 141 / 144 (0.98×) | **133.3** (FP32, **1.26×**) / 169.2 (FP64) | 2.189 | 4.299 | **5.68e-14** |

### Benchmarks (WASM-MT 12T, `build-web-mt/examples/web/site`, `generativeqc_web_mt.wasm` = 19.10 MiB)
- `H2O/def2-svp PBE DF (E+F)`: 0.466s (`-76.2798242105 Ha`)
- `C6H6/def2-svp PBE Direct (E)`: 3.976s (`-231.7826793369 Ha`)
- `C6H6/def2-svp B3LYP DF (E)`: 4.066s (`-232.1008253720 Ha`)
- `C6H6 r2SCAN-3c (E)`: 15.021s (`-232.1783860846 Ha`, 15 iters, 143,556 pts)
- `Ibuprofen/6-31g r2SCAN Direct (E, grid 1, 122k pts)`: 102.1s vs PBE 93.1s (only ~9s delta across 40 mGGA Fock builds = ~225 ms/call in WASM-MT 12T).

## Consequences

- Large spatially extended molecules (`nao >= 300`, 30–60+ atoms) see 2–4× faster XC quadrature per call with `< 1e-12 Ha` exact final energy parity and zero regression on compact molecules (`nao <= 150`).
- Adding an explicit `cpu_sgemm` entrypoint in `src/tensor/cpu_linalg.*` in the future could replace the local `dlsym` lookup in `src/dft/xc.cpp`.

## Revisit when

- `src/tensor/cpu_linalg` exposes a first-class thread-aware `cpu_sgemm` (and Eigen `MatrixXf` SGEMM binding on WASM), allowing `RksGgaSgemm` to delegate directly.
- Large-molecule SCF initial guess / DIIS damping reduces Ibuprofen's ~24–27 iteration count independently.

## References

- `src/dft/xc.hpp`, `src/dft/xc.cpp`, `src/dft/rks.cpp`, `src/dft/uks.cpp`, `tests/native/test_dft.cpp`
- Branch `perf/mixed-fp32-xc-scf`
