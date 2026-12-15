# Decision: WebGPU compute acceleration layer, orbital GPU sampling, and Dekker double-single precision

Status: implemented
Date: 2026-12-15

## Problem

1. **Interactive orbital visualization latency on WASM CPU**: Clicking any canonical MO in the browser workbench evaluates up to `64 x 64 x 64 = 262,144` grid points across all AO shells on the WASM CPU (`gqc_web_sample_orbital`). Even for water at `cc-pVTZ` (`nao = 58`, `68,080` preview points), each click takes `206.7 ms` in single-threaded WASM, scaling into seconds for larger organic molecules.
2. **Lack of native FP64 in WebGPU 1.0**: Standard WebGPU 1.0 does not guarantee `shader-f64` on consumer GPUs (WebKit/Metal, Dawn/Vulkan/D3D12, wgpu). Plain FP32 (~24-bit significand, machine epsilon `1.19e-7`) cannot meet quantum chemistry SCF convergence gates (`1e-8`–`1e-10` Ha) or survive ill-conditioned diffuse overlap matrices (`cond(S) ~ 1e6–1e8`).
3. **Heterogeneous browser/headless availability**: Headless Linux environments, older browsers, Node.js test runners, and GPU driver resets (`device.lost`) must never break calculations or orbital visualization.

## Decision

Introduce a modular, fail-closed WebGPU compute stack under `examples/web/` with guaranteed WASM FP64 fallback:

1. **Device discovery & fail-closed lifecycle (`examples/web/webgpu.mjs`)**:
   - `probeWebGpu()` and `acquireWebGpuDevice()` check `navigator.gpu`, `requestAdapter({powerPreference: "high-performance"})`, `requestDevice()`, and conservative compute floors (`WEBGPU_MIN_LIMITS`: `>= 16 MiB` storage binding, `>= 256` workgroups/dim, `>= 64` invocations/workgroup, `>= 4 KiB` workgroup storage).
   - Tracks `device.lost` and clears the shared handle (`getSharedWebGpuDevice`) so subsequent requests recover automatically or fail closed to `null`.
   - `withWebGpuFallback()` guarantees every WebGPU operation falls back cleanly to the WASM FP64 path.

2. **Single-dispatch WebGPU orbital volume sampling (`examples/web/webgpu-orbitals.mjs`, `examples/web/orbital-sampler.mjs`, additive `_gqc_web_orbital_basis_json()` in `examples/web/bridge.cpp`)**:
   - `_gqc_web_orbital_basis_json()` exports the already-normalized `AoBasis::packed` centers, primitives, shell slices, Cartesian/spherical flag, AO expansion terms (through `l <= 3`), and canonical MO vectors from `last_orbitals` without duplicating normalization or solid-harmonic ordering tables.
   - On the host, `contractMoShellCoefficients()` pre-contracts `C_mu * w_{mu,t}` in **FP64** into each shell's 1/3/6/10 CCA Cartesian monomial slots before casting to `f32`. This is algebraically exact for both spherical solid harmonics and Cartesian Gaussians through `f` shells, preserves cancellation accuracy in the spherical transformation, and allows static `centers`, `primitives`, and `shells` GPU buffers to be uploaded **once per calculation** while each MO click uploads only a compact `shell_coeffs` array (28–260 bytes for H2O STO-3G through cc-pVTZ).
   - `ORBITAL_SAMPLE_WGSL` (`@workgroup_size(64, 1, 1)`) evaluates all grid points in parallel with an FP32 exponential underflow guard (`arg > -87.0`) and zero-radial shell skip.
   - `createOrbitalSampler()` wraps `WebGpuOrbitalSampler` with automatic WASM FP64 fallback (`engine.mjs::sampleOrbital`) and an explicit `exactFp64: true` bypass (e.g., for downloadable FP64 Cube export).

3. **Dense GEMM (FP32 + Dekker double-single `vec2<f32>`) & DFT grid contractions (`examples/web/webgpu-compute.mjs`)**:
   - `GEMM_F32_WGSL`: 16×16 shared-memory tiled FP32 GEMM (`C = alpha * op(A) * op(B) + beta * C`) with `transA`/`transB` flags.
   - `GEMM_DS_WGSL`: 16×16 shared-memory tiled **Dekker/Knuth double-single (`vec2<f32>`) GEMM** using exact error-free transformations (Knuth `two_sum`, `quick_two_sum`, and Veltkamp binary32 `split = 4097.0` + Dekker `two_prod`). Delivers ~48 bits of significand (~`1e-14` relative accuracy) while requiring only `2 * 256 * 8 = 4 KiB` of workgroup shared memory per tile (well within WebGPU's 16 KiB minimum).
   - `AO_GRID_ROW_DOT_{F32,DS}_WGSL` and `AO_GRID_WEIGHT_ROWS_{F32,DS}_WGSL`: compose with tiled GEMM to evaluate DFT grid electron density (`X = Phi * D`, `rho_g = sum_mu X_{g,mu} Phi_{g,mu}`) and XC potential assembly (`V_xc = Phi^T * diag(w_vxc) * Phi`) on-device without intermediate host readbacks.
   - `WebGpuComputeEngine` provides WGSL pipeline caching, power-of-2 bucketed GPU buffer pooling, and explicit memory/workgroup ceiling checks raising `WebGpuCapacityError`.

## Rejected alternatives

- **Duplicating spherical solid-harmonic and primitive normalization math in JS/WGSL**: Rejected because `AoBasis::packed` already owns the exact libcint/PySCF normalization and Cartesian-to-spherical expansion tables; exporting those weights directly eliminates ordering/sign drift across spherical and Cartesian bases.
- **Plain FP32 GEMM for quantum chemistry contractions**: Rejected for SCF/DFT accuracy. On a `cond = 1e6` matrix product (`A * A^-1`), plain FP32 yields `7.02e-4` error (vs `2.91e-11` for Dekker DS); on a `cond = 3e7` cancellation dot product, plain FP32 suffers `23.6%` error (vs `7.68e-9` for Dekker DS, sub-ULP for 48-bit arithmetic).
- **Requiring optional WebGPU `shader-f64`**: Rejected because mainstream browsers and Apple Silicon/Metal WebGPU implementations do not expose `shader-f64`.
- **Direct edit of `examples/web/worker.mjs` in this change**: Deferred to a tiny follow-up integration hook via `examples/web/orbital-sampler.mjs` to avoid merge conflicts with concurrent worker startup/threading work while shipping a complete, drop-in async sampler API.

## Invariants

- All WGSL shaders must remain valid WebGPU 1.0 WGSL (no `f64`, workgroup invocations `<= 256`, shared memory `<= 16 KiB`, paired `workgroupBarrier()` in tiled loops).
- Orbital shell pre-contraction (FP64 mirror) must match live WASM `gqc_web_sample_orbital` within `1e-12` max abs error across `s`, `p`, `d` (both spherical and Cartesian), and `f` shells; the FP32 WGSL mirror must match within `1e-5` max abs error.
- Dekker double-single `twoSumF32` and `twoProdF32` must be exact error-free transformations in FP64 (`s + e === a + b`, `p + e === a * b`).
- Dekker DS GEMM and DFT grid contractions must match FP64 within `1e-13` relative error on well-conditioned problems and preserve `V_xc` symmetry (`|V_xc[i,j] - V_xc[j,i]| < 1e-12`).
- Any WebGPU unavailability, limit exceedance, non-finite output, or `device.lost` event must fall back cleanly to WASM FP64 without throwing user-visible errors or poisoning subsequent jobs.

## Evidence

Verified on Emscripten 4.0.21 WASM ST build (`build-web/examples/web/site/generativeqc_web.wasm`, `19,517,113` bytes) via `node examples/web/webgpu-unit-test.mjs build-web/examples/web/site`:

- **WGSL validation**: 7 compute kernels (`ORBITAL_SAMPLE_WGSL`, `GEMM_F32_WGSL`, `GEMM_DS_WGSL`, `AO_GRID_ROW_DOT_{F32,DS}_WGSL`, `AO_GRID_WEIGHT_ROWS_{F32,DS}_WGSL`) and CCA `l <= 3` index bijections passed.
- **Dekker double-single parity vs FP64**:
  - 1,000 random EFT trials: exact `0` error for `twoSumF32`, `quickTwoSumF32`, `veltkampSplitF32`, `twoProdF32`.
  - Cancellation dot (`cond = 3e2`): FP32 relErr `1.78e-6` vs Dekker DS `1.61e-13`.
  - Extreme cancellation dot (`cond = 3e7`): FP32 relErr `2.36e-1` vs Dekker DS `7.68e-9` (within theoretical `cond * 2^-48`).
  - Ill-conditioned `A * A^-1` (`cond = 1e6`): FP32 maxErr `7.02e-4` vs Dekker DS `2.91e-11`.
  - DFT grid contractions (`96 x 29`): `rho` relErr `7.72e-15`, `V_xc` relErr `1.47e-14`, symmetry error `7.11e-14`.
- **Live WASM orbital sampling parity (`gqc_web_sample_orbital` vs JS FP64 & FP32 WGSL mirrors)**:
  - `H2O / STO-3G` (RHF, `s+p`, `nao=7`): `maxAbsErr(F64) = 1.11e-16`, `maxAbsErr(F32) = 2.03e-7`.
  - `H2O / def2-SVP` (PBE-RKS, built-in `s+p+d`, `nao=25`): `maxAbsErr(F64) = 1.80e-16`, `maxAbsErr(F32) = 2.10e-7`.
  - `H2O / cc-pVDZ` (RHF, spherical `d`, `nao=24`): `maxAbsErr(F64) = 2.22e-16`, `maxAbsErr(F32) = 2.53e-7`.
  - `H2O / 6-31G(d,p)` (RHF, Cartesian `d`, `nao=25`): `maxAbsErr(F64) = 2.22e-16`, `maxAbsErr(F32) = 2.49e-7`.
  - `H2O / cc-pVTZ` (RHF, spherical `d+f`, `nao=58`): `maxAbsErr(F64) = 4.44e-16`, `maxAbsErr(F32) = 1.32e-7`.
  - `OH radical / cc-pVDZ` (UHF, spherical alpha+beta, `nao=19`): `maxAbsErr(F64) = 2.22e-16`, `maxAbsErr(F32) = 2.86e-7`.
- **Baseline WASM CPU preview timings vs per-MO GPU upload size (`46 x 40 x 37 = 68,080` pts)**:
  - `H2O / STO-3G`: WASM CPU `37.3 ms`, one-time basis export `0.20 ms`, per-MO GPU upload `28 B` (`0.01 ms`).
  - `H2O / def2-SVP`: WASM CPU `57.5 ms`, one-time basis export `1.03 ms`, per-MO GPU upload `100 B` (`0.01 ms`).
  - `H2O / cc-pVTZ`: WASM CPU `206.7 ms`, one-time basis export `4.33 ms`, per-MO GPU upload `260 B` (`0.03 ms`).

## Consequences

- Adds one small additive C/WASM export (`_gqc_web_orbital_basis_json`) and 5 modular `.mjs` files with zero external npm dependencies.
- Preserves existing WASM FP64 semantics and adds no overhead when orbital sampling or WebGPU is unused.

## Roadmap for full WebGPU SCF pre-convergence

1. **Worker wiring**: Swap `sampleOrbital(...)` in `examples/web/worker.mjs` to `createOrbitalSampler(module).sample(...)` (keeping `exactFp64: true` for Cube download) and surface the active orbital backend in the UI.
2. **Real-browser WebGPU qualification**: Run Chromium Playwright verification with Dawn/Vulkan or SwiftShader WebGPU adapter on real `GPUDevice` hardware to verify Tint WGSL compilation and end-to-end GPU timing.
3. **Batched DFT grid XC offload**: Connect `WebGpuComputeEngine.contractGridDensity` / `contractXcPotential` (Dekker DS) to an async JS-WASM DFT tile callback for large grids (`npoint >= 4096`), keeping XC kernel evaluation and total energy checks in WASM FP64.
4. **Hybrid WebGPU SCF pre-convergence**: Execute DF-J/K and DIIS matrix contractions in Dekker DS on WebGPU until `||[F, D]|| < 1e-6`, then perform 1–2 final WASM FP64 Fock/diagonalization polish iterations so final energies, orbitals, and analytic forces retain full FP64 parity.

## Revisit when

- WebGPU browsers widely ship `shader-f64` (at which point native `f64` GEMM/contraction kernels can supersede Dekker `vec2<f32>` where supported).
- WebGPU subgroup matrix operations (`chromium-experimental-subgroup-matrix` / cooperative matrices) standardize across browsers for higher GEMM throughput.
- Browser Tint/Naga/WebKit WGSL compilers are benchmarked on `fma(a, b, -p)` vs Veltkamp `two_prod` across GPU vendors.

## References

- `examples/web/webgpu.mjs`
- `examples/web/webgpu-orbitals.mjs`
- `examples/web/webgpu-compute.mjs`
- `examples/web/orbital-sampler.mjs`
- `examples/web/webgpu-unit-test.mjs`
- `examples/web/bridge.cpp` (`gqc_web_orbital_basis_json`, `gqc_web_sample_orbital`)
- `src/dft/ao_grid.cpp` (`AoBasis`)
- `src/molecule/basis.cpp` (`cartesian_components`, `ao_expansions`)
