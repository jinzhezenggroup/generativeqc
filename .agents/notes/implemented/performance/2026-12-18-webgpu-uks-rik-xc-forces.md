# Decision: WebGPU Open-Shell UKS XC, Streamed RI-JK / Sharded WebGPU RI-K, and GPU DFT XC Analytic Forces

Status: implemented
Date: 2026-12-18

## Problem
Following Wave 4–6 (`#3743`, `#3765`), WebGPU accelerated closed-shell RKS DFT XC and pure-Coulomb RI-J, leaving three major browser bottlenecks and one live mobile OOM crash:
1. **Hybrid DFT (`B3LYP / 6-31G(d) + def2-universal-jkfit`) OOM on iOS Safari**: `src/scf/fock_prepared.cpp` only enabled streamed DF when `!strategy.spec.exchange.present`, forcing full dense FP64 3-center tensors (`raw.three_center` + `three_center.values` + `auxiliary_major_values`, ~1.78 GiB for 33-atom Ibuprofen) into wasm32 linear memory and crashing with `std::bad_alloc`.
2. **Open-shell UKS DFT XC**: `integrate_semilocal_uks()` ran 100% on WASM CPU even when hardware WebGPU was active.
3. **DFT Analytic XC Forces**: `stationary_gga_xc_derivative()` ran order-2 AO evaluation, `P_j = (d_j Phi) * D` GEMMs, and force contractions on WASM CPU (`8.91 s` on 12T Ibuprofen `r2SCAN-3c` grid 1).

## Decision
Keep all C++ hooks strictly `#ifdef __EMSCRIPTEN__` (zero native Linux/CUDA behavior change) and extend the existing WebGPU worker/SAB/VRAM infrastructure with zero new `.mjs` shell files:

1. **Open-Shell UKS WebGPU XC (`src/dft/xc.{hpp,cpp}`, `examples/web/bridge.cpp`)**:
   - Added `ExternalFp32UksXcCallback` and `ExternalUksXcAnchorCapture` in `integrate_semilocal_uks()`.
   - Reuses `WebGpuResidentXcEngine` (`pass_a`/`pass_b` and `pass_a_ds`/`pass_b_ds`) for alpha and beta spin densities, evaluating exact 12T WASM FP64 spin-polarized point XC (`rho[2], grad[2][3], tau[2]`) on CPU.
   - Supports both Desktop Dekker DS + Delta-FP32 (`gpu-uks-ds-delta`) and Mobile/Apple Silicon CPU FP64 anchor capture + GPU Delta-FP32 (`gpu-uks-fp64-anchor-delta`) with geometric shrinking re-anchors (`kXcShrinkRatio = 0.1`, `kXcMinAnchorDist = 1e-7`).
   - Confirmed UKS also reuses WebGPU RI-J via total density `D_a + D_b` (`rijGpuCalls = 83/83` on 33-atom Ibuprofen+ radical).

2. **Memory-Bounded Streamed RI-JK + Sharded WebGPU RI-K (`src/scf/{density_fitting,fock_prepared,fock_provider}.*`, `examples/web/{webgpu-rij.mjs,webgpu-xc-worker.mjs,bridge.cpp}`)**:
   - Enabled streamed matrix-free full-range RI-JK (`supports_exchange = true`) under `#ifdef __EMSCRIPTEN__` whenever `!materialize_df_derivatives && strategy.spec.derivative_order == 0` and dense 3-center storage exceeds `32 MiB`, with on-demand weighted DF gradient fallback if forces are later requested.
   - Added bounded-RAM exact FP64 CPU streamed RI-K (`eval_cpu_streamed_k`, `W_raw`/`W_ortho <= 32 MiB`, `kColTile = 64` per-thread GEMM stripes) serving as both CPU fallback and exact FP64 anchor.
   - Added chunked `R` staging (`rijRootStart`/`rijRootChunk`) in `webgpu-xc-worker.mjs` so `naux > 1448` (e.g. `1,453` aux functions in Ibuprofen `def2-universal-jkfit`) streams cleanly over 8–16 MiB `SharedArrayBuffer`s.
   - Reused the exact same sharded FP32 `B_slabs` (`<= 128 MiB` slabs for Safari Metal) in `WebGpuResidentRijEngine` via `enableExchange()` + `evalExchangeSigned()` (`RIK_UNPACK_SLAB_Q_BATCH_F32_WGSL` + `GEMM_64X64_F32_WGSL` + `RIK_TRANSPOSE_W_F32_WGSL`, bounded `Q_batch <= 16 MiB` mobile / `<= 32 MiB` desktop, 2-slot spin-aware anchor cache in `bridge.cpp` for RKS/UKS without thrashing).

3. **WebGPU DFT Analytic XC Forces (`examples/web/webgpu-xc.mjs`, `src/dft/xc.{hpp,cpp}`, `examples/web/bridge.cpp`)**:
   - Added `AO_EVAL_ORDER2_TILE_WGSL` (6 storage bufs, 0 B workgroup), `XC_FORCE_POINT_SUM_WGSL` (6 storage bufs, Knuth DS), and `XC_FORCE_AO_REDUCE_WGSL` (6 storage bufs, 1.5 KiB workgroup, Knuth DS) in `WebGpuResidentXcEngine.evaluateXcForces()`.
   - Reuses converged SCF density anchors + Delta-FP32 Pass A (or DS Pass A) and exact 12T WASM FP64 point XC derivatives, offloads order-2 AO + 4x `P_j = (d_j Phi) * D` GEMMs + Knuth DS force contractions to WebGPU (`<= 24 MiB` temporary VRAM destroyed in `finally`), and leaves exact FP64 CPU Becke partition weight derivatives (`grid.contract_weight_derivative`) untouched.

## Rejected alternatives
- **Dense FP64 `B` cache in WASM linear memory for RI-K**: OOMs on iOS Safari (`~1.78 GiB` for Ibuprofen `B3LYP / 6-31G(d)`).
- **Duplicate VRAM tensor for RI-K separate from RI-J**: doubles GPU VRAM (`~320 MiB` vs `~160 MiB`), exceeding iOS Safari's `<= 320 MiB` mobile RI-J budget. Sharing `B_slabs` adds only `1.8–2.1 ms` (`rikGpuPrepMs`) and `0` extra `B` bytes.
- **Exporting `HEAPU32` in `CMakeLists.txt`**: unnecessary ABI churn; `Int32Array` over `wasm.HEAP32` transfers identical 32-bit unsigned bit patterns into `dataSab` with zero CMake edits.

## Invariants
- All `src/` hooks are strictly `#ifdef __EMSCRIPTEN__`; native Linux/CUDA builds and tests are untouched.
- All 36 WGSL compute shaders stay strictly `<= 8` storage buffers per shader stage and `<= 16 KiB` workgroup storage (WebGPU 1.0 core limits).
- Every WebGPU path fails closed cleanly to exact FP64 WASM CPU on capacity/limit/device-lost errors without aborting or leaking VRAM.
- `webgpu-xc-worker.mjs` uses only exported runtime heap views (`HEAPU8`, `HEAP32`, `HEAPF32`, `HEAPF64` — never `HEAPU32`).

## Evidence
Measured on real **NVIDIA RTX 5090 (Blackwell)** via Slurm (`--cpus-per-task=12`, Chromium 151 Dawn/Vulkan, WASM-MT 12T, `validationError: null`, `isFallbackAdapter: false`):

| Benchmark | Profile | CPU 12T | WebGPU 12T | Speedup | GPU Calls | Parity |
|---|---|---:|---:|---:|---|---|
| Phenoxy radical (12a, mult=2) `r2SCAN-3c-UKS` (grid 1, E) | Desktop | 22.14 s | **11.33 s** | **1.95×** | UKS XC 50/50 (0 cpuFb) | `\|ΔE\| = 9.66e-13 Ha` |
| Phenoxy radical (12a, mult=2) `r2SCAN-3c-UKS` (grid 1, E) | Sim-Mobile (128 MiB) | 22.05 s | **10.10 s** | **2.18×** | UKS XC 45+5 anchors | `\|ΔE\| = 1.65e-12 Ha` |
| Ibuprofen+ radical (33a, mult=2) `r2SCAN-3c-UKS` (grid 1, E) | Desktop | > 810 s | **66.10 s** | **> 12×** | UKS XC 83/83, RI-J 83/83 | converged (71 iters, 483 MiB heap) |
| `C6H6` `B3LYP / def2-TZVP` (RI-JK, grid 1, E) | Desktop | 11.93 s | **5.15 s** | **2.32×** | RI-K 18/18, RI-J 18/18, XC 18/18 | `\|ΔE\| = 7.74e-11 Ha` |
| Ibuprofen (33a) `B3LYP / def2-SVP` (RI-JK, grid 1, E) | Desktop | 328.04 s | **42.32 s** | **7.75×** (`rikBuild` 9.39×) | RI-K 40/40, RI-J 40/40, XC 40/40 | `\|ΔE\| = 1.17e-11 Ha` |
| Ibuprofen (33a) `B3LYP / 6-31G*` (RI-JK, grid 1, E) | Desktop | 243.36 s (was OOM) | **34.24 s** | **7.11×** (`rikBuild` 9.14×) | RI-K 39/39, RI-J 39/39, XC 39/39 | `\|ΔE\| = 7.27e-10 Ha` (1.1e-12 rel) |
| Ibuprofen (33a) `B3LYP / 6-31G*` (RI-JK, grid 1, E) | Sim-Mobile (128 MiB, 8 MiB SAB) | 243.36 s (was OOM) | **52.42 s** | **4.64×** | RI-K 31/31, RI-J 31/31, XC 26+5 | `\|ΔE\| = 1.30e-10 Ha` vs CPU |
| `C6H6` `r2SCAN-3c` (grid 3, E+F) | Desktop | 13.34 s (`xcForce` 0.82 s) | **8.58 s** (`xcForce` 0.65 s) | **1.56×** | `xcForceGpu=1` | `\|ΔE\|=8.53e-14`, `max\|ΔF\|=7.54e-8`, `\|ΣF\|=9.91e-14` |
| `C6H6` `r2SCAN-3c` (grid 3, E+F) | Sim-Mobile (128 MiB) | 13.43 s (`xcForce` 0.85 s) | **7.58 s** (`xcForce` 0.48 s) | **1.77×** | `xcForceGpu=1` | `\|ΔE\|=2.84e-14`, `max\|ΔF\|=7.55e-8`, `\|ΣF\|=1.12e-13` |
| Ibuprofen (33a) `r2SCAN-3c` (grid 1, E+F) | Desktop | 287.32 s (`xcForce` 8.91 s) | **96.15 s** (`xcForce` **0.92 s**) | **2.99×** (`xcForce` **9.66×**, AO+GEMM **21.7×**) | `xcForceGpu=1`, RI-J 41/41, XC 41/41 | `\|ΔE\|=1.81e-11`, `max\|ΔF\|=2.64e-7`, `\|ΣF\|=3.84e-13` |

Remaining force hotspot identified by `phaseProfile` on Ibuprofen `r2SCAN-3c` E+F (`96.15 s`): `xcForce` is now `0.92 s` (`0.55 s` Becke + `0.37 s` GPU AO+GEMM) and `dfForce` is `1.11 s`; **`~76.3 s`** is now in CPU `contract_weighted_one_electron_derivative` (`src/integrals/s_integrals_derivatives.cpp`, 99-element forward Jets across separate Hcore + Pulay passes).

Additional verification:
- `node examples/web/webgpu-unit-test.mjs build-web-mt/examples/web/site`: all 36 WGSL kernels, signed RI-K mock parity, and live WASM FP64 order-2 AO Hessian parity (`H2O/cc-pVTZ` f-shells, `d2Phi relErr = 9.36e-7`) passed.
- Native C++ (`sccache`): `generativeqc_dft_tests` and `generativeqc_uhf_tests` passed 100%.

## Consequences
- Hybrid DFT (`B3LYP`, `PBE0`, `HF` with RI-JK) no longer OOMs on large molecules in wasm32 and achieves `6.5–7.8×` end-to-end speedup on Desktop WebGPU (`4.6×` on Simulated Mobile 128 MiB Safari).
- Open-shell UKS and DFT analytic XC forces now execute on WebGPU on both Desktop and Mobile profiles.
- Note on `Ibuprofen B3LYP / 6-31G*` `|ΔE| = 7.27e-10 Ha`: at default `1e-6` SCF density tolerance, Cartesian `6-31G(d)` + spherical `def2-universal-jkfit` exhibits a `1.05e-9 Ha` pure-CPU FP64 summation-order shift (`kMaxWBytes` 48 vs 32 MiB), whereas spherical `def2-SVP` achieves `1.17e-11 Ha`.

## Revisit when
- Optimizing `contract_weighted_one_electron_derivative` (now ~79% of Ibuprofen `r2SCAN-3c` E+F wall time after WebGPU XC + RI-J + XC Force acceleration).
- Extending streamed RI-JK to range-separated long-range DF exchange (`ωB97M-V`, `CAM-B3LYP`) with `range_omega > 0`.

## References
- Prior notes: `2026-12-17-webgpu-resident-xc-scf.md`, `2026-12-17-webgpu-rij-and-seed-validation-profile.md`
- Benchmark harness: `examples/web/webgpu-xc-bench.mjs`
- Unit suite: `examples/web/webgpu-unit-test.mjs`
