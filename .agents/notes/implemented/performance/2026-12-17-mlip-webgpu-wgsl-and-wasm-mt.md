# Decision: TensorIR WebGPU 1.0 WGSL Emitter and WASM-MT Backend for Browser MLIPs

Status: implemented
Date: 2026-12-17

## Problem

External-weight browser MLIPs exported via `ArrayApiTracer -> TensorIR -> cpu_resident_dynamic_emit` previously executed only on single-threaded WASM32 SIMD128 (`manifest.wasm`). On realistic organic systems (33-atom Ibuprofen with ~700 edges, 56-atom `C18H38` with ~1,270 edges) and DPA4-Nano-scale message-passing graphs (~0.53M parameters, 52 GEMMs and 16 scatter-add reductions per forward+backward energy+forces pass), single-threaded WASM takes `188–336 ms/eval` (`5.8–8.9 s` for a 30-step L-BFGS geometry optimization), limiting interactive browser optimizations, conformational scans, and harmonic frequency jobs.

## Decision

Add two additive, backward-compatible compilation and runtime backends that share the exact same external `weights.bin` shards and `gqc-mlip-wasm-v1` manifest schema:

1. **Multi-threaded WASM-MT backend (`manifest.wasm_mt`, `src/tensor/cpu_resident_runtime.hpp`, `cpu_resident_dynamic_emit.py`, `dpa4_wasm.py`)**:
   - Compile optional `<model_id>_mt.mjs` + `<model_id>_mt.wasm` with `-pthread -DGENERATIVEQC_CPU_RESIDENT_THREADS -sUSE_PTHREADS=1 -sSHARED_MEMORY=1`.
   - Use a persistent `ResidentThreadPool` (up to 8 threads, lazy singleton, generation-based condvar barrier, `in_worker_` reentrancy guard) to parallelize row/batch slices of `gemm_rowmajor_ptrs` and general materialized TensorIR loops (`run_indexed_loop`).
   - Gate parallel dispatch on work thresholds (`macs >= 524288` for single-batch GEMM, `macs >= 131072` for batched GEMM, `grain = 16384` for elementwise loops) so small molecules (e.g., 3-atom `H2O`) do not regress from Emscripten pthread futex wakeup latency.
   - Keep `mainScriptUrlOrBlob` glue URL alive until `runtime.destroy()` and terminate pthreads via `mod.PThread?.terminateAllThreads?.()`.

2. **WebGPU 1.0 WGSL TensorIR backend (`manifest.webgpu`, `python/generativeqc_compiler/tensor/webgpu_emit.py`, `examples/web/mlip-webgpu.mjs`)**:
   - Compile dynamic-extent `(N, E)` TensorIR forward + reverse-mode AD graphs into portable WebGPU 1.0 WGSL (`kernels.wgsl`) + compact execution schedule (`webgpu_plan.json`).
   - **Dual-arena binding layout**: Bind only 1 dynamic uniform buffer (`StepParams`, 256-byte stride) and **3 storage buffers** (`weights_arena`, `work_arena`, `slot_meta`) across all shaders—strictly obeying WebGPU 1.0's `<= 8` storage buffers per shader stage regardless of graph fan-in.
   - **Shared tiled GEMM & atomic scatter**: Emit one shared 2×2 register-blocked 32×32×16 tiled `gqc_gemm_f32` (`4 KiB` workgroup storage `<= 16 KiB` WebGPU 1.0 limit) for all direct GEMMs, and split `runtime_indexed_scatter_add`/`runtime_indexed_max` into a separate `atomic` WGSL module binding the exact same `work_arena` buffer as `array<atomic<u32>>` with portable CAS float atomics (zero extensions required).
   - **Dekker Double-Single (`vec2<f32>`) for `float64` slots**: Preserve `float64` atomic bias energies (`~-10^3` to `-10^4 eV`) and total energy sums to ~48-bit precision without requiring `shader-f64`.
   - **Single-submit execution & mobile safety**: Upload `weights.bin` (supporting `float32` and IEEE-754 `float16` decompression) ONCE on model load. Per evaluation, build neighbor edges on CPU (`< 0.5 ms`), pack lifetime-reused `work_arena` slots, submit all dispatches in ONE `device.queue.submit()` on desktop (or bounded 32-dispatch chunks on mobile/iOS Metal to respect the GPU watchdog, with a 48 MiB VRAM cap), and read back ONLY scalar `energy` + `forces[3 * N]`.
   - **Fail-closed priority chain (`examples/web/mlip-loader.mjs`)**: `WebGPU -> WASM-MT -> WASM-ST`. Reject software fallback adapters (`isFallbackAdapter === true`), ignore missing optional accelerator files (while still aborting on any SHA-256 mismatch), and fall back seamlessly to WASM-MT (when `crossOriginIsolated && SharedArrayBuffer && Worker`) or WASM-ST.

## Rejected alternatives

- **Per-op CPU readback or per-tensor storage bindings**: Rejected because WebGPU 1.0 caps storage buffers per stage at 8 (multi-input fused steps and backward graphs exceed 8 tensors) and per-op `mapAsync` round-trips add ~0.5–1 ms per dispatch (hundreds of milliseconds across ~250 steps).
- **Duplicating `weights.bin` for WebGPU**: Rejected to keep Hugging Face / ModelScope bundles compact; `webgpu_plan.json` records exact byte offsets (`weights_copies`) into the existing CPU/WASM `weights.bin` shards.
- **Requiring `shader-f64` or `shader-f16` WebGPU extensions**: Rejected because consumer GPUs (including Apple Metal / iPhone Safari and Vulkan drivers without `shader-f64`) lack `f64` in WGSL; Dekker Double-Single `vec2<f32>` is 100% portable WebGPU 1.0 core.

## Invariants

- Compiler boundary (`python/generativeqc_compiler/AGENTS.md`): `webgpu_emit.py` must not import `generativeqc`, `torch`, `pyscf`, `cupy`, or perform GPU probing (`python tools/check_compiler_structure.py` must report 0 errors).
- WebGPU 1.0 core limits: `max_storage_buffers <= 8` (currently 3) and `max_workgroup_bytes <= 16384` (currently 4096); zero Dawn/Tint validation errors (`validationError === null`).
- Backward compatibility: `manifest.wasm_mt` and `manifest.webgpu` are strictly optional; legacy `gqc-mlip-wasm-v1` bundles without them must validate, fetch, and execute identically with zero extra network requests.
- Scientific parity: GPU energy and analytic force outputs must agree with the native FP64/TensorIR reference (`max|ΔF| < 1e-4 eV/Å`, translational force conservation `|ΣF| < 1e-4 eV/Å`).

## Evidence

Measured on real **NVIDIA GeForce RTX 5090** (Slurm `node3`, headless Chromium 151, Vulkan Dawn, `crossOriginIsolated: true`, `validationError: null`, `isFallbackAdapter: false`) via `examples/web/mlip-webgpu-bench.mjs` on a 4-layer, `hidden_dim=160`, `0.53M`-parameter DPA4-scale message-passing MLIP (`249` WGSL shaders, `52` tiled GEMMs, `16` atomic scatters; WASM-ST `147.6 KB`, WASM-MT `433.5 KB` / 8 threads, Eigen 5.0.1 SIMD128):

| System | Single Eval ST | Single Eval MT (8T) | Single Eval WebGPU | GPU vs ST / MT | `\|ΔE_gpu\|` (eV) | `max\|ΔF_gpu\|` (eV/Å) | `\|ΣF_gpu\|` (eV/Å) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `H2O` (3a, 6 edges) | `9.75 ms` | `10.81 ms` | **`6.55 ms`** | `1.49×` / `1.65×` | `3.64e-12` | `5.59e-8` | `0.00e+0` |
| `Ibuprofen` (33a, 694 edges) | `187.80 ms` | `89.36 ms` (`2.10×`) | **`7.42 ms`** | **`25.33×`** / `12.05×` | `7.75e-7` | `1.64e-7` | `6.15e-8` |
| `C18H38` (56a, 1272 edges) | `335.95 ms` | `117.83 ms` (`2.85×`) | **`7.11 ms`** | **`47.25×`** / `16.57×` | `1.16e-5` | `1.19e-7` | `2.77e-8` |

30-step L-BFGS geometry optimization (`31` energy+force evaluations end-to-end via `runMlipJob`):

| System | WASM-ST | WASM-MT (8T) | RTX 5090 WebGPU | GPU vs ST / MT |
| :--- | ---: | ---: | ---: | ---: |
| `Ibuprofen` (33a) | `5,797 ms` (`187.0 ms/eval`) | `3,123 ms` (`100.7 ms/eval`, `1.86×`) | **`238 ms` (`7.69 ms/eval`)** | **`24.31×`** / `13.10×` |
| `C18H38` (56a) | `8,882 ms` (`286.5 ms/eval`) | `3,311 ms` (`106.8 ms/eval`, `2.68×`) | **`261 ms` (`8.43 ms/eval`)** | **`33.99×`** / `12.67×` |

Unit/compiler checks: `pytest -q tests/python/test_mlip_array_api_trace.py tests/python/test_mlip_webgpu_wasm_mt.py` (9 passed), `python tools/check_compiler_structure.py` (698 modules, 0 errors), `ruff check`, `ty==0.0.82 check`, `clang-format --dry-run --Werror`, and all 19 `examples/web/*-unit-test.mjs` suites passed.

## Consequences

- Browser MLIP optimizations on WebGPU-capable desktops drop from multi-second runs to ~250 ms, and non-WebGPU isolated browsers gain `2.1–2.9×` via WASM-MT while preserving exact WASM-ST fallback.
- `runMlipJob` is now `async` so `worker.mjs` and callers can uniformly await WebGPU or WASM runtimes.

## Revisit when

- WebGPU adds widely deployed subgroup matrix / cooperative matrix or `shader-f16` tensor-core support across desktop and mobile browsers, which could accelerate `gqc_gemm_f32` further for very large MLIPs (`> 200` atoms).
- Upstream `DPA4-OMol-WASM` bundles are re-exported with `--threads --webgpu` to populate `manifest.wasm_mt` and `manifest.webgpu` in published model repos.

## References

- `python/generativeqc_compiler/tensor/webgpu_emit.py`
- `src/tensor/cpu_resident_runtime.hpp`
- `python/generativeqc/mlip/dpa4_wasm.py`
- `examples/web/mlip-webgpu.mjs`, `examples/web/mlip-loader.mjs`, `examples/web/mlip-webgpu-bench.mjs`
- `tests/python/test_mlip_webgpu_wasm_mt.py`
