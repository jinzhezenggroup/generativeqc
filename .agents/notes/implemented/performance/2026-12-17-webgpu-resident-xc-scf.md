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
   - **Mode 2 (`evaluateHybrid`) — 100% Functional Coverage (`LDA`, `PBE`, `B3LYP`, `r2SCAN`, `r2SCAN-3c`, `wB97M-V`)**: Reads back only compact `[npts * 5]` features (`~2 MB` for 100k pts), runs exact FP64 GenerativeQC point XC across 12 WASM-MT threads (`_gqc_web_xc_eval_points`), uploads `[npts * 5]` weighted derivatives, and contracts `V_xc` in GPU VRAM.

4. **Deferred End-to-End `worker.mjs` SCF Hook Pending Unblocked RTX 5090 Hardware Run**:
   - During verification, `node3`'s single Slurm RTX 5090 was continuously occupied by an external 6-hour Slurm job (`13851`). Per repository performance invariants, we did **not** wire an unbenchmarked `SharedArrayBuffer + Atomics.wait` SCF hook into `worker.mjs` without real RTX 5090 wall-time confirmation.
   - All 10 WGSL kernels, both VRAM-cached and multi-tile streaming modes, and exact numerical parity against live 12-thread WASM-MT FP64 are verified in real Chromium 151 Dawn/Vulkan (SwiftShader), and `examples/web/webgpu-xc-bench.mjs` is ready to run directly on RTX 5090 as soon as `node3` becomes idle.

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

### 2. Measured 12-Thread WASM-MT CPU XC Baselines (`build-web-mt`, Emscripten 4.0.21 `-O3`)

| System | `nao` | `nocc` | Shells | `npts` | 12T WASM `r2SCAN` | 12T WASM `PBE` | 12T WASM Point-Only `r2SCAN` | Point-Only Share |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C6H6 / r2SCAN-3c` (grid 3) | 144 | 21 | 72 | 143,556 | `628.4 ms` | `176.7 ms` | `47.9 ms` | `7.6%` |
| `Ibuprofen (33a) / r2SCAN-3c` (grid 1) | 385 | 56 | 191 | 122,196 | `11,262.0 ms` | `2,448.8 ms` | `76.8 ms` | `0.68%` |
| `Ibuprofen (33a) / r2SCAN-3c` (grid 3) | 385 | 56 | 191 | 388,242 | `29,919.1 ms` | `8,129.3 ms` | `161.2 ms` | `0.54%` |
| `C18H38 (56a) / r2SCAN-3c` (grid 1) | 532 | 73 | 276 | 187,176 | `36,921.8 ms` | `9,479.2 ms` | `99.8 ms` | `0.27%` |

## Revisit when

- `node3` RTX 5090 is free on Slurm: run `srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 --time=00:10:00 bash -lc 'node examples/web/webgpu-xc-bench.mjs build-web-mt/examples/web/site'` to capture exact RTX 5090 speedups across all 5 systems and establish the exact `nao * npts` crossover for wiring `SharedArrayBuffer + Atomics.wait` into iterative SCF.

## References

- `examples/web/webgpu-xc.mjs`
- `examples/web/webgpu-xc-bench.mjs`
- `examples/web/webgpu-unit-test.mjs`
- `examples/web/bridge.cpp` (`gqc_web_xc_prepare`, `gqc_web_xc_eval_points`, `gqc_web_xc_eval_cpu_reference`)
- `examples/web/CMakeLists.txt`
