# Decision: Resident-VRAM Metric-Orthonormalized 1-RT WebGPU RI-J & WASM Seed-Validation Linear-Algebra Fix

Status: implemented
Date: 2026-12-17

## Problem

After Wave 5A (`5d7fcf9365`) moved 100% of browser RKS DFT/XC iterations onto WebGPU (Dekker Double-Single anchor + Delta-FP32 iterative polish), XC dropped from `~161 s -> 8.65 s` on 33-atom Ibuprofen (`nao=385, naux=933`) and `~150 s -> 10.41 s` on 56-atom `C18H38` (`nao=532, naux=1300`), yet end-to-end `r2SCAN-3c (grid 1)` SCF wall time remained `66.22 s` (Ibuprofen) and `177.41 s` (`C18H38`).

Phase profiling (`src/runtime/web_phase_profile.hpp`, Emscripten-only) exposed two distinct remaining bottlenecks:

1. **Unvectorized Scalar Jacobi in `validate_seed()` / `invalid_proposal()` (`src/scf/solver/proposal_control.cpp`)**:
   - Accounted for **`40.4 s` (56.3%)** on Ibuprofen and **`152.2 s` (84.8%)** on `C18H38`!
   - When callers did not inject explicit `eigen`/`products` callbacks, `validate_seed()` and `invalid_proposal()` executed four single-threaded scalar Jacobi eigensolves (`reference::symmetric_eigen`, `~38 s` each at `N=532` in WASM32) plus six scalar triple-loop matrix multiplies.
2. **Streamed CPU MARI-J (`src/scf/density_fitting.cpp`)**:
   - Once `validate_seed()` was fixed, CPU streamed MARI-J (`10.84 s` across 41 calls on Ibuprofen; `6.54 s` across 24 calls on `C18H38`) became the largest non-XC SCF phase (`39%` of Ibuprofen SCF).
   - Meanwhile, SCF dense eigensolves (`1.35–1.60 s` total, `30–54 ms/call`) and dense GEMMs (`0.97–1.35 s` total, `2.1–5.7 ms/call`) on 12-thread WASM SIMD128 Eigen were already faster than a synchronous `SharedArrayBuffer` + `mapAsync` WebGPU round-trip (`~6–11 ms/call`).

## Decision

1. **Emscripten-Only Dense Linear-Algebra Dispatch in `validate_seed()` / `invalid_proposal()` (`src/scf/solver/proposal_control.cpp`)**:
   - Under `#ifdef __EMSCRIPTEN__`, when no explicit `eigen` / `products` callback is supplied and `n >= 16` (after preserving the exact `1e-12` symmetry check and physical eigenframe/positive-definiteness validation gates), dispatch to `cpu_preliminary_eigen` and `tensor::cpu_gemm`.
   - Zero changes to native Linux/CUDA paths or validation tolerances.
2. **Resident-VRAM Metric-Orthonormalized Screened FP32 Incremental RI-J (`examples/web/webgpu-rij.mjs`, `src/integrals/s_integrals_df.cpp`, `src/scf/density_fitting.{hpp,cpp}`, `examples/web/bridge.cpp`, `examples/web/webgpu-xc-worker.mjs`)**:
   - **Chunked Screened 3-Center Streaming (`stream_screened_df_three_center_ds`)**: Under `#ifdef __EMSCRIPTEN__`, build the Cauchy-Schwarz-screened upper-triangular public AO pairs (`pair_tol=1e-10`, `triple_tol=1e-11`, `57,342` pairs on Ibuprofen, `70,069` pairs on `C18H38`) ONCE per geometry in 12-thread bounded Dekker double-single `[hi, lo]` chunks (`<= 12 MiB` per chunk, zero WASM32 heap spike).
   - **In-GPU Metric Orthonormalization (`RIJ_ORTHO_CHUNK_DS_WGSL`)**: Upload the Coulomb metric inverse square root `R = M^(-1/2)` (`naux × naux`) once as Dekker DS (`vec2<f32>`), and compute `B[pairOffset + r, c] = f32(sum_p A_ds[r, p] * R_ds[p, c])` via a 32×32×16 register-blocked Dekker DS GEMM (`3` storage buffers, `8 KiB` workgroup storage) directly into persistent VRAM `bBuf`, then immediately release temporary `A_chunk_ds` and `R_ds` staging buffers in `finishUpload()`.
   - **Single-Round-Trip Incremental Contraction (`evalContract`)**: On every non-anchor SCF iteration, pack `ΔD_pair / s_d` (where `s_d = max|D - D_ref|`) and execute a single GPU command buffer (`RIJ_GAMMA_F32_WGSL` → `RIJ_REDUCE_STRIPES_F32_WGSL` with Knuth `two_sum` → `RIJ_POT_F32_WGSL` using a 2D workgroup grid for `nPairs > 65535`), reading back only `j_pair_f32` (`~229 KB`) in **1 `queue.submit` + 1 `mapAsync` (`~6–10 ms/call`)** with zero CPU metric solve!
   - **Geometric Shrinking Exact FP64 Anchors**: Refresh the exact FP64 CPU MARI-J anchor on iteration 1 and whenever `step_d <= 0.05 * s_d && s_d > 5e-6` (`~3–4` anchors across an entire 18–31 iteration SCF). Since orthonormalized `B` has FP32 contraction error `~3e-7 * s_d`, the error relative to the active DIIS step stays `<= 6e-6 * step_d` (zero extra SCF iterations) and drops below `1e-12 Ha` at convergence.
   - **Desktop vs Mobile/iOS VRAM Guard**: `detectWebGpuXcProfile()` sets `maxRijVramBytes = 0` on mobile/iOS and `min(512 MiB, 0.5 * maxBufferSize)` on desktop GPUs (`webgpu-xc-worker.mjs` requests up to `512 MiB` storage binding / `1 GiB` buffer clamped to adapter limits). Capacity is checked BEFORE evaluating any three-center integrals; overflow fails closed cleanly to CPU streaming MARI-J.

## Rejected alternatives

1. **Storing Raw `A = (μν|P)` in FP32 and Solving `M^{-1}` on CPU (2-RT GPU RI-J)**:
   - Tested on real RTX 5090: storing raw `A` in FP32 amplified rounding noise (`~1e-7`) by the `def2-universal-jfit` metric condition number `κ(M) ~ 10^5–10^6`, giving `max|ΔJ_err| = 1.71e-5` at `s_d = 1.59` (`~1.1e-5 * s_d`) and stalling DIIS (`94` iterations on Ibuprofen vs `31`, non-convergence on `C18H38`), while costing 2 GPU round-trips per iteration (`23 ms/call` vs `6–10 ms/call`).
   - Metric orthonormalization `B = f32(A_ds * R_ds)` reduced FP32 error by `> 30×`, eliminated the per-iteration CPU metric solve, cut GPU round-trips in half, and restored exact 31/18-iteration convergence.
2. **WebGPU Offload of SCF Dense GEMMs (`X^T F X`, `FDS - SDF`) and Eigensolve (`N <= 532`)**:
   - Measured on 12-thread WASM-MT SIMD128 Eigen: `gemmMs = 2.1–5.7 ms/call` (`0.97–1.35 s` total) and `eigMs = 30–54 ms/call` (`1.35–1.60 s` total). Because Chromium Dawn `postMessage + writeBuffer + submit + mapAsync` adds `~6–11 ms` per synchronous round-trip, offloading small/medium dense GEMMs would regress wall time. Revisit only for `N >= 1024`.

## Invariants

- All C++ hooks in `src/` (`web_phase_profile.hpp`, `proposal_control.cpp`, `s_integrals.{hpp,df.cpp}`, `density_fitting.{hpp,cpp}`) remain strictly guarded by `#ifdef __EMSCRIPTEN__` so native Linux/CUDA builds and tests have zero behavior change.
- Every WebGPU RI-J shader strictly obeys WebGPU 1.0 baseline limits: `<= 3` storage buffers per stage (`<= 8`), `<= 8 KiB` workgroup storage (`<= 16 KiB`), 2D workgroup dispatch for `nPairs > 65535`, and zero validation errors (`validationError: null`).
- Mobile/iOS browsers (`maxRijVramBytes = 0`) never allocate resident RI-J VRAM and fail closed cleanly to CPU streaming MARI-J before running integral construction.
- Final converged browser SCF energy parity remains `< 1e-10 Ha` vs 12T CPU FP64, with analytic forces unchanged in exact FP64 (`|ΣF| < 1e-12`, `max|ΔF| < 5e-10 Ha/Bohr`).

## Evidence

Measured in headless Chromium 151 + NVIDIA RTX 5090 (Blackwell, Dawn/Vulkan) via Slurm (`srun --partition=main --gres=gpu:5090:1`), 12-thread WASM-MT (`generativeqc_web_mt.wasm` = `19,865,006 B`), `validationError: null`, `cpuFallbackCalls: 0`:

| System (`r2SCAN-3c` / `PBE`) | Wave 4 CPU (12T) | Wave 5A GPU (XC only) | Wave 6E CPU (12T, seed fix) | **Wave 6E GPU (XC + 1-RT RI-J)** | Speedup vs Wave 4 CPU | Speedup vs Wave 6E CPU | Iters (CPU / GPU) | `|ΔE|` (Ha) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `C6H6 / PBE / def2-svp (g3, E)` | — | — | `3.12 s` | **`2.95 s`** | — | `1.06×` | `16 / 15` | `1.42e-13` |
| `C6H6 / r2SCAN-3c (g3, E)` | — | — | `10.43 s` | **`6.93 s`** | — | `1.50×` | `15 / 16` | `1.99e-13` |
| **`Ibuprofen (33a) / r2SCAN-3c (g1, E)`** | `218.95 s` | `66.22 s` | `176.65 s` | **`19.17 s`** | **`11.42×`** | **`9.21×`** | `31 / 31` | **`3.91e-11`** |
| **`Ibuprofen (33a) / r2SCAN-3c (g1, E+F)`** | `312.32 s` | `152.08 s` | `280.98 s` | **`102.78 s`** | **`3.04×`** | **`2.73×`** | `31 / 31` | **`1.73e-11`** |
| **`C18H38 (56a) / r2SCAN-3c (g1, E)`** | `316.84 s` | `177.41 s` | `166.65 s` | **`26.13 s`** | **`12.12×`** | **`6.38×`** | `18 / 18` | **`4.43e-12`** |

- Ibuprofen E+F analytic forces: `|ΣF| = 4.75e-13`, `max|ΔF| = 2.23e-10 Ha/Bohr`.
- Ibuprofen E phase breakdown (`19.17 s`): `xcTotalMs = 9.55 s` (`41` calls), `rijBuildMs = 3.47 s` (`2.48 s` warm on E+F; down from `10.84 s` CPU MARI-J; `rijGpuPrepMs = 2.33 s` cold / `1.36 s` warm, exact anchors `0.90 s`, all `~36` GPU 1-RT contractions `0.22 s`), `prepMs = 2.35 s`, `eigMs = 1.35 s`, `gemmMs = 0.97 s`.
- `C18H38` E phase breakdown (`26.13 s`): `xcTotalMs = 11.48 s` (`24` calls), `rijBuildMs = 3.67 s` (down from `6.54 s` CPU MARI-J; `rijGpuPrepMs = 2.41 s`, exact anchors `1.04 s`, all `~21` GPU 1-RT contractions `0.22 s`), `prepMs = 6.64 s`, `eigMs = 1.60 s`, `gemmMs = 1.35 s`.
- Verification suites: `webgpu-unit-test.mjs` (29 WGSL kernels + mock 1-RT RI-J + live WASM parity), all 10 web JS unit tests, 12T `wasm-smoke.mjs` (94 DFT force selectors), Playwright `browser-smoke.mjs`, native `ctest -R generativeqc_dft_tests`, and `pytest tests/python/test_cpu_ks_final_closure.py tests/python/test_r2scan3c_cpu_rij.py` (32 passed) all passed.

## Consequences

- Browser SCF on medium-to-large organic molecules (`33–56` atoms, `r2SCAN-3c`) drops from `3.5–5.3 minutes` to `19–26 seconds` (`11–12×` total speedup) with `< 4e-11 Ha` accuracy.
- The dominant remaining times are now WebGPU XC (`9.5–11.5 s`, mostly CPU FP64 point-XC evaluation + `mapAsync`) and analytic force assembly (`~83 s` on Ibuprofen E+F, still on CPU FP64).

## Revisit when

- Desktop WebGPU adds native `shader-f64` across Safari/Chrome/Firefox, allowing single-precision/DS split paths to simplify.
- Browser workloads target `nao >= 1024` (where dense symmetric eigensolve / `GEMM` crosses over `~10 ms` WebGPU IPC overhead) or WebGPU analytic force acceleration (`dV_xc`, `dJ`) becomes the next priority.

## References

- `examples/web/webgpu-rij.mjs`, `examples/web/webgpu-xc-worker.mjs`, `examples/web/bridge.cpp`
- `src/scf/solver/proposal_control.cpp`, `src/integrals/s_integrals_df.cpp`, `src/scf/density_fitting.cpp`, `src/runtime/web_phase_profile.hpp`
- Reproduction: `srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 --time=00:15:00 bash -lc 'VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json node examples/web/webgpu-xc-bench.mjs build-web-mt/examples/web/site --e2e-scf'`
