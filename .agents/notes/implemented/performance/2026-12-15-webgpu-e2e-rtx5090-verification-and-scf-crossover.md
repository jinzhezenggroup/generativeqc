# Decision: Real-GPU WebGPU verification (RTX 5090), NVVM Dekker barrier fix, end-to-end orbital wiring, and SCF compute crossover

Status: implemented
Date: 2026-12-15

Supersedes/extends evidence in: `.agents/notes/implemented/performance/2026-12-15-webgpu-compute-and-hybrid-precision.md`

## Problem

PR #3711 shipped the WebGPU modules (`webgpu.mjs`, `webgpu-orbitals.mjs`, `webgpu-compute.mjs`, `orbital-sampler.mjs`) with mock-GPU and pure-JS verification, but:
1. None of `worker.mjs` or `app.mjs` imported or called `orbital-sampler.mjs`, leaving WebGPU unused in the browser workbench.
2. None of the 7 WGSL compute shaders had been compiled or numerically verified on a real Chromium Dawn/Vulkan GPU driver.

## Real-hardware discoveries & fixes (NVIDIA GeForce RTX 5090 Blackwell, Chromium 151 Dawn/Vulkan)

Running our CDP harness (`examples/web/webgpu-browser-verify.mjs`) against real NVIDIA Blackwell hardware (`vendor: "nvidia", architecture: "blackwell", isFallbackAdapter: false`) surfaced **three real-driver bugs** that pure-JS/mock tests could not catch:

1. **NVVM / SPIR-V algebraic reassociation silently destroyed Dekker double-single**:
   - Without an optimization barrier, NVIDIA's Vulkan SPIR-V compiler algebraically reassociated Knuth's `two_sum` (`(a + b) - a -> b`, `(a - (s - v)) + (b - v) -> 0.0`) and collapsed Dekker `vec2<f32>` arithmetic back to plain `f32` bit-for-bit (`cond=3e2` dot relErr `1.78e-6`, `cond=3e7` relErr `0.236`, `cond=1e6` `A*A^-1` maxErr `3.91e-3`).
   - **Fix (`examples/web/webgpu-compute.mjs`)**: Introduce `fp_barrier(x, z) = bitcast<f32>(bitcast<u32>(x) ^ z)` using a runtime uniform `zero_mask: u32 = 0u` across all error-free transformation steps, and use WGSL's mandatory single-rounded `fma(a, b, -p)` for `two_prod(a, b, z)`. Crossing the `f32 -> u32 -> XOR(uniform) -> f32` boundary preserves every IEEE-754 bit pattern identically while blocking SPIR-V/NVVM/MSL/DXC algebraic reassociation.
   - **Verified on real RTX 5090**: `cond=3e2` dot relErr dropped from `1.78e-6` to **`1.61e-13`**; `cond=3e7` dot relErr dropped from `0.236` to **`7.68e-9`**; `cond=1e6` `A*A^-1` maxErr dropped from `3.91e-3` to **`1.09e-10`** (`3.5e7×` better than FP32); non-multiple-of-16 GEMM relErr **`7.63e-15`**; DFT `rho` relErr **`4.38e-15`**; DFT `V_xc` relErr **`1.90e-14`** (symmetry **`2.27e-13`**).

2. **1D workgroup overflow in `AO_GRID_WEIGHT_ROWS_{F32,DS}_WGSL` on large DFT grids**:
   - At `npoint = 65536, nao = 128`, 1D dispatch `ceil((npoint * nao) / 64) = 131072` exceeded `maxComputeWorkgroupsPerDimension = 65535`.
   - **Fix (`examples/web/webgpu-compute.mjs`)**: Switch `ao_grid_weight_rows_{f32,ds}` to 2D `@workgroup_size(16, 16, 1)` (`mu = gid.x, g = gid.y`), keeping workgroups `(8, 4096, 1)` far below `65535` with stride-1 coalesced access along `nao`.

3. **WebGPU `requestDevice()` default `128 MiB` binding cap vs working-set ceiling**:
   - Calling `adapter.requestDevice()` without `requiredLimits` capped `device.limits.maxStorageBufferBindingSize` at `128 MiB` even when the RTX 5090 exposes `2 GiB`, and `WebGpuComputeEngine` conflated per-buffer `maxBindingBytes` with total working-set `maxMemoryBytes`.
   - **Fix (`examples/web/webgpu.mjs`, `examples/web/webgpu-compute.mjs`)**: Request up to `256 MiB` `maxStorageBufferBindingSize` / `maxBufferSize` (clamped to adapter limits) in `acquireWebGpuDevice()`, record `info.isFallbackAdapter`, and enforce `maxBindingBytes` per buffer separately from total working-set `maxMemoryBytes`.

## Decision

1. **Wire WebGPU orbital sampling end-to-end into the live web workbench (`examples/web/worker.mjs`, `examples/web/app.mjs`, `examples/web/i18n.mjs`)**:
   - Dedicated Worker WebGPU (`self.navigator.gpu`) is verified on real Chromium + RTX 5090. `worker.mjs` now routes orbital sampling through `createOrbitalSampler(module)` (`WebGPU` primary, automatic fail-closed WASM FP64 fallback), invalidating cached GPU basis buffers on every new SCF job.
   - `#orbital-status` exposes `data-backend="webgpu" | "wasm-fp64"` and displays the active backend and elapsed ms (`WebGPU (3.6 ms)` vs `WASM FP64 (30.3 ms)`).
   - `#download-cube` requests `exactFp64: true` from the Worker whenever the active preview came from WebGPU FP32, preserving exact WASM FP64 values in exported `.cube` files.

2. **Do NOT wire `WebGpuComputeEngine` into synchronous per-tile WASM-MT SCF at this time (data-driven crossover)**:
   - On real RTX 5090 hardware, end-to-end Dekker DS GEMM (`splitFloat64ToDs` + `writeBuffer` + Vulkan dispatch + `mapAsync` + `combineDsToFloat64`) takes `0.81 ms` (`N=64`), `1.32 ms` (`N=128`), `4.96 ms` (`N=256`), and `13.59 ms` (`N=512`).
   - End-to-end Dekker DS DFT contractions (`rho` + `V_xc`) take `9.3 ms` at `4096×64`, `67.4 ms` at `16384×128`, and `227.7 ms` at `65536×128` — dominated by per-call `Float64 -> vec2<f32>` host conversion and PCIe upload/readback (`16–67 MiB` of `Phi`).
   - Meanwhile, WASM-MT DFT (`src/dft/xc.cpp`) processes `256`-point tiles in-cache across 6 SIMD128 pthreads without host-device transfers, and for RHF/RKS browser molecules (`nao = 25..190`, e.g. `C10H8/def2-svp` RHF = `187.7 s`), `>99%` of wall time is 4-center ERI evaluation rather than `190×190` dense GEMMs (`< 50 ms` total across the whole SCF).
   - Therefore, bridging synchronous C++ `dgemm` or 256-point XC tiles via `SharedArrayBuffer` + `Atomics.wait` + `mapAsync` would add complexity and net slowdown on realistic browser molecules. `WebGpuComputeEngine` remains verified on real RTX 5090 hardware as the foundation for future **GPU-resident** DF-SCF / GPU-evaluated AO-grid pipelines (`nao >= 256` without per-iteration host `Phi` uploads).

## Evidence (real NVIDIA RTX 5090 Blackwell, Chromium 151, WASM-MT 6 threads)

### Orbital sampling: Real RTX 5090 WebGPU vs 6-thread WASM-MT CPU

| System | `nao` | Shells | Grid (`npts`) | WASM-MT (6T) | RTX 5090 Cold | RTX 5090 Warm | Warm Speedup | Max Abs Err vs FP64 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `H2O / def2-svp` (RHF, d-cart) | 25 | 12 | `46×40×37` (68,080) | 31.28 ms | 15.02 ms | **3.23 ms** | **9.7×** | `1.03e-6` |
| `H2O / 6-31G(d,p)` (RHF, d-cart) | 25 | 12 | `46×40×37` (68,080) | 16.70 ms | 4.81 ms | **2.89 ms** | **5.8×** | `1.01e-6` |
| `H2O / cc-pVTZ` (RHF, sph d+f) | 58 | 22 | `46×40×37` (68,080) | 52.16 ms | 9.50 ms | **3.72 ms** | **14.0×** | `1.04e-6` |
| `OH / cc-pVDZ` (UHF, α+β) | 19 | 9 | `42×37×37` (57,498) | 14.20 ms | 2.86 ms | **1.17 ms** | **12.1×** | `1.76e-6` |
| `C6H6 / def2-svp` (RHF) | 120 | 54 | `64×61×36` (140,544) | 100.59 ms | 18.69 ms | **4.59 ms** | **21.9×** | `3.07e-7` |
| `C10H8 / def2-svp` (RHF) | 190 | 84 | `64×56×31` (111,104) | 113.66 ms | 31.11 ms | **3.05 ms** | **37.3×** | `2.29e-7` |

### Live Web App E2E (`index.html` in Chromium 151)

- **RTX 5090 Vulkan WebGPU**: Water PBE-RKS `HOMO` `132.0 ms` (lazy GPU init + WGSL compile), cached `LUMO` **`3.6 ms`**, `#download-cube` exact FP64 export clean, OH radical `β LUMO` **`3.8 ms`** (`data-backend="webgpu"`).
- **CPU-only `--disable-gpu` fallback**: Water PBE-RKS `HOMO` fell back transparently to **`WASM FP64 (30.3 ms)`** (`data-backend="wasm-fp64"`).

## Invariants

- All Dekker double-single WGSL error-free transformations MUST retain `fp_barrier(x, zero_mask)` with a runtime uniform `0u` and be qualified on real GPU hardware (mock/JS checks cannot detect SPIR-V/NVVM fast-math collapse).
- Interactive orbital preview uses WebGPU when available and fails closed to WASM FP64; exported `.cube` files remain exact WASM FP64 (`exactFp64: true`).
- `worker.mjs` MUST invalidate `orbitalSampler` whenever a new job starts so stale GPU basis buffers are never sampled for a different geometry/basis.

## Revisit when

- AO grid evaluation itself (`AoBasis::evaluate` through `order=1` for GGA) is ported to WGSL so `Phi` stays GPU-resident across SCF iterations without per-iteration `Float64 -> DS` PCIe uploads.
- GPU-resident density-fitting 3-center tensors `B_{P,mu,nu}` enable end-to-end WebGPU DF-J/K for `nao >= 256` without round-tripping through WASM CPU every iteration.

## References

- `examples/web/webgpu.mjs`
- `examples/web/webgpu-compute.mjs`
- `examples/web/webgpu-orbitals.mjs`
- `examples/web/orbital-sampler.mjs`
- `examples/web/worker.mjs`
- `examples/web/app.mjs`
- `examples/web/i18n.mjs`
- `examples/web/webgpu-browser-verify.mjs`
- `.agents/notes/implemented/performance/2026-12-15-webgpu-compute-and-hybrid-precision.md`
