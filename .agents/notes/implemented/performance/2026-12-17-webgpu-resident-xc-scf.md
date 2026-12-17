# Decision: Resident-VRAM WebGPU DFT/XC engine (zero `Phi` PCIe upload) and Chromium Dawn verification

Status: implemented
Date: 2026-12-17

Extends: `.agents/notes/implemented/performance/2026-12-15-webgpu-e2e-rtx5090-verification-and-scf-crossover.md`

## Problem

In PR #3721 on real RTX 5090 Chromium, offloading per-tile DFT contractions from WASM CPU to WebGPU failed to beat 6-thread WASM-MT because uploading CPU-evaluated `Phi[npts, nao]` (`16–67 MiB`) every SCF iteration overwhelmed GPU compute. Yet on larger molecules in 12-thread WASM-MT (`build-web-mt`), DFT XC quadrature dominates SCF wall time:
- `C6H6 / r2SCAN-3c` (grid 3, `nao=144, npts=143,556`): **`628.4 ms/iter`** (point-wise `r2SCAN` itself is only `47.9 ms`).
- `Ibuprofen (33 atoms) / r2SCAN-3c` (grid 1, `nao=385, npts=122,196`): **`11,262.0 ms/iter`** (point-wise `r2SCAN` is only `76.8 ms` = `0.68%`).
- `Ibuprofen (33 atoms) / r2SCAN-3c` (grid 3, `nao=385, npts=388,242`): **`29,919.1 ms/iter`** (point-wise `r2SCAN` is only `161.2 ms` = `0.54%`).
- `C18H38 (56 atoms) / r2SCAN-3c` (grid 1, `nao=532, npts=187,176`): **`36,921.8 ms/iter`** (point-wise `r2SCAN` is only `99.8 ms` = `0.27%`).

More than **99%** of large-molecule mGGA XC wall time on WASM CPU is spent in AO+gradient evaluation and dense `Phi * D` / `Phi^T * W` / `dPhi^T * W_k` contractions.

## Decision

Implement a **Resident-VRAM WebGPU DFT/XC Engine** (`examples/web/webgpu-xc.mjs`) paired with minimal additive WASM bridge exports (`examples/web/bridge.cpp`):

1. **Zero `Phi` PCIe Upload — Upload Basis & Grid ONCE per Geometry**:
   - `prepareGeometry()` uploads only the compact normalized `AoBasis` descriptor (`centers`, `primitives`, `shells`, `aos`: ~20–60 KB) and quadrature grid points+weights (`npts * vec4<f32>`: ~1.6 MB for 100k points).
   - `AO_EVAL_TILE_WGSL` evaluates both $\Phi(\mathbf{r})$ and $\nabla\Phi(\mathbf{r})$ through $f$-shells ($l \le 3$, spherical solid harmonics and Cartesian Gaussians via `AoBasis::packed` expansion terms) directly inside GPU VRAM using 2D `(ceil(B/64), nshell)` workgroups (zero warp divergence per shell).
   - All 4 AO jets (`Phi, dPhi_x, dPhi_y, dPhi_z`) are packed into a single jet-major storage buffer `ao_jets`, keeping every shader at **`<= 6` storage bindings** (strictly within WebGPU 1.0's universal guaranteed minimum `maxStorageBuffersPerShaderStage = 8` — caught and fixed via real Chromium Dawn validation!).
   - Automatically caches full-grid AO jets in VRAM when `4 * npts * nao * 4 B <= 192 MiB`; otherwise streams `B = 2048`-point tiles inside VRAM (`~15–65 MB`) with zero CPU readback of `Phi` or `dPhi`.

2. **High-Throughput Register-Blocked GEMM & Algebraic Factorizations**:
   - `GEMM_64X64_F32_WGSL`: 4×4 register-blocked `64×64×16` shared-memory tiled FP32 GEMM (`8 KiB` workgroup storage, 16 FMAs per 8 shared-memory loads, zero-copy `offset_a`/`offset_b`, `transA`/`transB`, `beta=1` in-place accumulation).
   - Exploits $D = D^T$ so GGA density gradients require only **1 GEMM** (`P0 = Phi * D`), and GGA potential contraction requires only **1 GEMM + symmetrize** (`W0 = 0.5*w_rho*Phi + sum_k w_gk*dPhi_k`, `M = Phi^T W0`, `V_xc = M + M^T`).
   - Supports low-rank occupied orbital factor mode `B_occ` (`[nao, nocc]`), reducing mGGA feature GEMMs by `nao / nocc` (~7–10×) while guaranteeing exact $\rho \ge 0$ and von Weizsäcker $\tau \ge |\nabla\rho|^2/(8\rho)$ in FP32.

3. **Two Verified Execution Modes**:
   - **Mode 1 (`evaluateInGpuLdaPbe`) — 1 Round-Trip Per SCF Iteration**: Evaluates unpolarized LDA (PW92) and GGA (PBE) directly in WGSL (`XC_EVAL_LDA_PBE_WGSL` + `XC_REDUCE_SCALARS_WGSL`), running AO eval (once per tile!), features, point XC, potential weighting, GEMM accumulation, symmetrization, and `(E_xc, N)` reduction in **1 `device.queue.submit()`** (`D` in → `V_xc` + `[E_xc, N]` out).
   - **Mode 2 (`evaluateHybrid` / `evaluateHybridPassA` + `evaluateHybridPassB`) — 100% Functional Coverage (`LDA`, `PBE`, `B3LYP`, `r2SCAN`, `r2SCAN-3c`, `wB97M-V`, all LibXC)**: Reads back only compact `[npts * 5]` features (`~2 MB` for 100k pts), runs exact FP64 GenerativeQC live point XC across 12 WASM-MT threads, uploads `[npts * 5]` weighted derivatives, and contracts `V_xc` in GPU VRAM.

4. **Live Browser SCF Wiring (`#ifdef __EMSCRIPTEN__` + Sibling Worker + iOS Metal Safety)**:
   - **Emscripten-only C++ hook (`src/dft/xc.hpp`, `src/dft/xc.cpp`, `examples/web/bridge.cpp`)**: Strictly guarded inside `#ifdef __EMSCRIPTEN__` (zero changes to native Linux/CUDA paths; `src/dft/rks.cpp` untouched). Fires inside `integrate_semilocal_rks()` ONLY when `xc_fp32_proposal_enabled()` is `true`, `!cpu_resource_observation.active`, `nao >= 64`, `npts >= 8192`, `ingredient_mask` in `{1, 7, 15}`, and all basis shells satisfy $l \le 3$. Because `#3734`'s fail-closed FP32-proposal → exact-FP64-final-polish gate latches permanently to FP64 once commutator residual $\le 5\times 10^{-5}$ (and for final closure and analytic forces), converged SCF energies stay within `< 1e-10 Ha` and forces stay exact FP64 (`|sumF| < 1e-12`).
   - **Sibling Top-Level Dedicated Worker + Safari Fallback (`examples/web/webgpu-xc-worker.mjs`, `examples/web/worker.mjs`, `examples/web/app.mjs`)**: `app.mjs` spawns `webgpu-xc-worker.mjs` as a sibling top-level Dedicated Worker (NO nested WebGPU worker, safe on iOS Safari) wired to `worker.mjs` via `MessageChannel` + `SharedArrayBuffer` (`ctrlSab` = 64 B, `dataSab` = 8 MiB mobile / 16 MiB desktop; `Atomics.wait` with 30 s finite timeout in `worker.mjs`, `Atomics.notify` in `webgpu-xc-worker.mjs`). If a Safari/WebKit build exposes `navigator.gpu` only on `window`, `app.mjs` hosts the identical async `createWebGpuXcResponder` on the main thread without blocking UI. Software fallback adapters (`isFallbackAdapter === true`, e.g. SwiftShader) are rejected by default (`allowFallbackAdapter: false`) so systems without hardware GPUs fail closed to WASM CPU.
   - **iOS 26+ Safari / Apple Metal Tuning (`detectWebGpuXcProfile`)**: On iOS/iPadOS/Android or adapters with `maxBufferSize <= 256 MiB`, caps resident AO VRAM cache to **48 MiB** (vs 192 MiB desktop) to stay safely under iOS Safari's ~1.5 GiB tab memory limit, splits streaming tile dispatches into bounded **4-tile (`8,192`-point) `queue.submit()` batches** (~10–30 ms per command buffer, guarding iOS Metal's 2–5 s GPU watchdog), and defers temporary uniform buffer `.destroy()` until after GPU readback completion.
   - **Web UI Controls & PWA Assets (`examples/web/{index.html,app.mjs,i18n.mjs,style.css,sw.js,CMakeLists.txt}`)**: Added `#webgpu-accel-toggle` (persisted in `localStorage["gqc.webgpuAccel"]`, default ON when hardware WebGPU is detected), `#webgpu-status` badge in `#engine-dialog`, `WASM-MT (NT) + WebGPU / FP64` in `#engine-tag`, and offline PWA caching of `webgpu-xc.mjs` and `webgpu-xc-worker.mjs`.

## Invariants

- Every compute shader in `examples/web/webgpu-xc.mjs` must stay within WebGPU 1.0's universal `<= 8` storage buffers per shader stage (currently `<= 6`) and `<= 16 KiB` shared workgroup storage (currently `<= 8 KiB`).
- When wired into iterative SCF, GPU FP32 XC is permitted only for early/mid proposal iterations (`density_rms > 5e-4`); the final 2–3 iterations and final energy/force closure must always execute in exact WASM FP64 (`< 1e-10 Ha` parity).
- Automatic fail-closed fallback to WASM CPU when WebGPU is unavailable, device is lost, or buffer size exceeds device limits.

## Evidence

### 1. Real Chromium 151 Dawn/Vulkan WGSL Compilation & Numerical Parity vs Live 12-Thread WASM-MT FP64

Zero WebGPU validation errors (`validationError: null`) across all 10 new WGSL kernels:

| System | Mode | `nao` | `npts` | `Phi` relErr | `gradPhi` relErr | `E_xc` err (Ha) | `V_xc` relErr |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `H2O / def2-svp` (grid 1, PBE) | VRAM-cached, Hybrid | 25 | 10,124 | `8.79e-8` | `7.19e-7` | `1.23e-6` | `4.03e-6` |
| `H2O / def2-svp` (grid 1, PBE) | VRAM-cached, 1-RT GPU PBE | 25 | 10,124 | `8.79e-8` | `7.19e-7` | `1.50e-6` | `3.95e-6` |
| `C6H6 / def2-svp` (grid 1, PBE) | VRAM-cached, Hybrid | 120 | 45,912 | `7.61e-7` | `8.93e-6` | `4.04e-6` | `6.67e-7` |
| `C6H6 / def2-svp` (grid 1, PBE) | VRAM-cached, 1-RT GPU PBE | 120 | 45,912 | `7.61e-7` | `8.93e-6` | `5.17e-6` | `8.78e-7` |
| `C6H6 / r2SCAN-3c` (grid 1, mGGA+$f$) | VRAM-cached, Hybrid `r2SCAN` | 144 | 45,912 | `8.54e-7` | `2.98e-5` | `8.33e-6` | `1.31e-6` |
| `C6H6 / r2SCAN-3c` (grid 1, PBE+$f$) | VRAM-cached, 1-RT GPU PBE | 144 | 45,912 | `8.54e-7` | `2.98e-5` | `9.51e-6` | `9.61e-7` |
| `H2O / r2SCAN-3c` (grid 1, mGGA+$f$) | **Streaming 5 tiles**, Hybrid `r2SCAN` | 58 | 10,124 | — | — | `2.62e-7` | `1.70e-6` |
| `H2O / r2SCAN-3c` (grid 1, PBE+$f$) | **Streaming 5 tiles**, 1-RT GPU PBE | 58 | 10,124 | — | — | `1.97e-6` | `1.77e-6` |

### 2. Real RTX 5090 (Blackwell) Chromium 151 Per-XC Benchmarks (`webgpu-xc-bench.mjs`)

Zero WebGPU validation errors (`validationError: null`), `isFallbackAdapter: false`, `12T` WASM-MT CPU FP64 baseline:

| System | `nao` | `npts` | VRAM AO | 12T CPU `r2SCAN` | RTX 5090 Hybrid `r2SCAN` | Speedup (`r2SCAN`) | 12T CPU `PBE` | RTX 5090 1-RT `PBE` | Speedup (`PBE`) | `V_xc` relErr |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C6H6 / r2SCAN-3c` (grid 3) | 144 | 143,556 | `4.5 MB` | `468.6 ms` | `143.3 ms` | **`3.3×`** | `150.6 ms` | `32.1 ms` | **`4.7×`** | `9.54e-7` |
| `Ibuprofen (33a) / r2SCAN-3c` (grid 1) | 385 | 122,196 | `12.0 MB` | `6,883.9 ms` | `202.1 ms` | **`34.1×`** | `1,877.2 ms` | `46.1 ms` | **`40.7×`** | `1.70e-6` |
| `C18H38 (56a) / r2SCAN-3c` (grid 1) | 532 | 187,176 | `16.6 MB` | `27,060.2 ms` | `273.2 ms` | **`99.0×`** | `7,141.3 ms` | `60.1 ms` | **`118.8×`** | `1.13e-6` |

### 3. Real RTX 5090 End-to-End Converged Browser SCF (`webgpu-xc-bench.mjs --e2e-scf`)

Full end-to-end execution through live `worker.mjs` + sibling `webgpu-xc-worker.mjs` + `SharedArrayBuffer` (`12T` WASM-MT, `Nvidia · blackwell`, live `index.html` `#webgpu-status` & `#engine-tag` verified):

| System | CPU 12T Wall | GPU+WASM Wall | Saved | Iters (CPU/GPU) | WebGPU Calls | WebGPU XC Total (`ms/call`) | Mode | `\|ΔE\|` (Ha) | `\|ΣF\|` / `max\|ΔF\|` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C6H6 / PBE / def2-svp` (grid 3, E) | `3,311.1 ms` | `2,892.7 ms` | `0.42 s` (`1.14×`) | 16 / 15 | 5 | `222.7 ms` (`44.5 ms/call`) | `gpu-1rt-lda-pbe` | `0.00e+0` | — |
| `C6H6 / r2SCAN-3c` (grid 3, E) | `11,219.2 ms` | `10,346.2 ms` | `0.87 s` (`1.08×`) | 15 / 16 | 5 | `1,198.9 ms` (`239.8 ms/call`) | `gpu-hybrid-density` | `1.71e-13` | — |
| `Ibuprofen (33a) / r2SCAN-3c` (grid 1, E) | `217,680.5 ms` | `199,176.1 ms` | `18.50 s` (`1.09×`) | 31 / 31 | 10 | `1,816.7 ms` (`181.7 ms/call`) | `gpu-hybrid-density` | `3.55e-11` | — |
| `Ibuprofen (33a) / r2SCAN-3c` (grid 1, E+F) | `310,399.0 ms` | `283,694.4 ms` | `26.70 s` (`1.09×`) | 31 / 31 | 10 | `1,708.2 ms` (`170.8 ms/call`) | `gpu-hybrid-density` | `2.27e-12` | `3.03e-13` / `9.17e-11` |
| `C18H38 (56a) / r2SCAN-3c` (grid 1, E) | `322,605.5 ms` | `301,427.4 ms` | `21.18 s` (`1.07×`) | 18 / 18 | 5 | `1,520.0 ms` (`304.0 ms/call`) | `gpu-hybrid-density` | `1.33e-11` | — |

Key observation: live end-to-end WebGPU XC calls run in **`170.8–304.0 ms/call`** (**`11–16×`** faster than CPU FP32-panel XC and **`38–89×`** faster than CPU FP64 XC) with `< 3.6e-11 Ha` final energy parity and `9.17e-11 Ha/Bohr` force parity. End-to-end wall-time speedup is currently bounded to `1.07–1.14×` because `src/dft/rks.cpp`'s `#3734` FP32-proposal gate latches permanently to CPU FP64 once commutator residual reaches `5.0e-5` (so 13/18 iterations on `C18H38` and 21/31 iterations on Ibuprofen still run CPU FP64 XC).

## Revisit when

- Tightening `rks.cpp`'s FP32-proposal handoff threshold (e.g., running FP32 WebGPU proposals down to commutator residual `5e-6` with 2–3 FP64 polish iterations) or adding Dekker double-single (`vec2<f32>`) precision to `WebGpuResidentXcEngine` so all mid/late polish iterations also execute on GPU — which will convert the measured `34–119×` per-XC speedup into a multi-fold end-to-end SCF wall-time win on large molecules.
- Extending the `#ifdef __EMSCRIPTEN__` callback to UKS (`integrate_semilocal_uks`) for open-shell radicals.

## References

- `src/dft/xc.hpp`, `src/dft/xc.cpp` (`ExternalFp32RksXcCallback`, `set_external_fp32_rks_xc_callback`, `#ifdef __EMSCRIPTEN__`)
- `examples/web/bridge.cpp` (`gqc_web_set_webgpu_xc_enabled`, `webgpu_rks_xc_callback`, `em_webgpu_xc_*`)
- `examples/web/webgpu.mjs`, `examples/web/webgpu-xc.mjs`, `examples/web/webgpu-xc-worker.mjs`
- `examples/web/worker.mjs`, `examples/web/app.mjs`, `examples/web/index.html`, `examples/web/i18n.mjs`, `examples/web/style.css`, `examples/web/sw.js`, `examples/web/CMakeLists.txt`
- `examples/web/webgpu-xc-bench.mjs`, `examples/web/webgpu-unit-test.mjs`
