# Decision: Compile Array-API MLIPs (DPA4-OMol) to Dynamic-Extent Resident WASM with External Weights

Status: implemented
Date: 2026-12-17

## Problem

Large Atomistic Models (such as DeepModeling's `DPA4-OMol` family trained on Meta FAIR's OMol25 dataset for H–Og with charge/spin conditioning) are multi-megabyte neural potentials whose graph sizes `(N atoms, E neighbor edges)` vary per molecular geometry. Embedding checkpoints directly into the main GenerativeQC browser WASM binary would bloat initial page load and require hand-written per-model C++ kernels and gradients, violating the compiler-first architecture.

## Decision

1. **Extend the generic TensorIR CPU resident AOT compiler (`generativeqc_compiler.tensor`)** with two model-agnostic capabilities:
   - **Dynamic symbolic-extent lowering (`cpu_resident_dynamic_emit.py` + `DynamicResidentContext` in `src/tensor/cpu_resident_runtime.hpp`)**: propagates symbolic extents `(N, E)` across TensorIR ops, emits one compiled C++/Eigen SIMD128 operator graph with deterministic 16-byte-aligned first-fit lifetime-packed dynamic scratch arenas (`prepare_dynamic_arena`, zero steady-state heap allocations), and supports `E = 0` isolated atoms cleanly.
   - **Selectable external weight storage precision (`weight_storage_dtype = "float32" | "float16"`)**: allows `weights.bin` to be stored as IEEE-754 half-precision (`BlobCopyEx` + `fp16_to_fp32` on load) while keeping internal runtime execution in FP32, halving network download size when desired without altering the compiled operator graph.
2. **Trace Array-API models into TensorIR and derive conservative forces by reverse-mode AD (`python/generativeqc/mlip/`)**:
   - `ArrayApiTracer` exposes a standard Array API 2025.12 symbolic namespace (via `SymbolicArray.__array_namespace__`) so third-party `array_api_compat` implementations (such as DeePMD-kit's `dpmodel` backend) trace directly into TensorIR with externalized weight blobs.
   - Conservative atomic forces `F = -dE/dR` are generated strictly by `transpose_program` (zero hand-written model gradients or residuals).
   - `tools/export_mlip_wasm.py` compiles a standalone Emscripten WASM32 SIMD + Eigen operator module (~656 KB for DPA4-Nano) separated from sharded `weights.bin` + SHA-256 `manifest.json` (`gqc-mlip-wasm-v1`).
3. **Lazy-load MLIP bundles in the browser workbench (`examples/web/mlip-loader.mjs`)**:
   - Zero external network requests occur on page load (preserving the strict same-origin privacy gate).
   - Users fetch weights on demand from Hugging Face Hub, ModelScope (automatic cross-mirror fallback with content-addressed `generativeqc-mlip-v1` Cache API), a custom HTTPS URL, or 100% offline local bundle import, with mandatory SHA-256 verification before instantiation.

## Rejected alternatives

- **Embedding ONNX Runtime Web / PyTorch WASM**: adds tens of megabytes of generic interpreter overhead, does not integrate with GenerativeQC's Array API / TensorIR compiler, and lacks compiler-derived reverse-mode AD through custom neighbor-graph scatter/gather ops.
- **Hand-writing C++ DPA4 inference + backward kernels**: duplicates model math, violates the repository's compiler-first rule, and would require separate hand maintenance for every model family or architecture revision.
- **Fixed-shape padded AOT compilation**: wastes `O(N_max + E_max)` compute on small molecules while failing on molecules larger than the hard-coded cap.
- **Bundling `.pt` or `weights.bin` into the main Git repository or Pages WASM**: bloats repository history and static-site initial download, and conflates GPL-3.0-or-later workbench code with CC-BY-NC-4.0 OMol25 model weights.

## Invariants

- `generativeqc_compiler` must remain completely generic and must never import `generativeqc`, `torch`, `deepmd`, or MLIP-specific modules (enforced by `tools/check_compiler_structure.py`).
- Emscripten WASM builds linking Eigen GEMMs must pass `-sSTACK_SIZE=1048576 -DEIGEN_STACK_ALLOCATION_LIMIT=32768`; Emscripten's default 64 KB stack overflows under Eigen 5.0.1 `EIGEN_ALLOCA` GEMM panels and silently corrupts linear memory.
- `DynamicResidentContext` must allocate with `std::nothrow` (no C++ exceptions) so `-fno-exceptions` Emscripten builds compile cleanly.
- No external MLIP network request may occur on workbench page load or during non-MLIP calculations.

## Evidence

- Compiler & tracer unit suites: `tests/python/test_tensor_cpu_resident.py` (FP16 roundtrip + dynamic `(N, E)` GNN with reverse AD & `E = 0`) and `tests/python/test_mlip_array_api_trace.py` (full Array API MLIP + C bridge FD force check, charge/spin conditioning, `E = 0`, unsupported-element guard, multi-shard SHA-256).
- Real `DPA4-Nano-OMol25` (`509,874` params, H–Og, charge/spin) compiled to Emscripten WASM32 SIMD (`656.5 KB` `.wasm`, `2.03 MB` FP32 / `1.06 MB` FP16 `weights.bin`), verified in Node.js against the independent PyTorch `deepmd.pt` oracle (`charge_spin=`):
  - FP32 weights across H₂O (`0/1`), OH· (`0/2`), NH₄⁺ (`+1/1`), ethanol (`0/1`), benzene (`0/1`), and isolated O atom (`0/3`, `E = 0`): `|dE| <= 3.34e-6 eV`, `max|dF| <= 7.01e-6 eV/Å`.
  - FP16 weights: `|dE| = 0.15–3.5 meV`, `max|dF| = 6.7e-3–3.0e-2 eV/Å`.
- Web loader unit tests (`examples/web/mlip-loader-unit-test.mjs`) and Playwright Chromium smoke tests (`examples/web/browser-smoke.mjs`).

## Consequences

- Any Array-API-compatible neural potential (not just DPA4) can reuse the dynamic-extent TensorIR → WASM compiler pipeline and browser bundle contract.
- Model weight hosting remains decoupled from the static workbench deployment; curators publish exported `gqc-mlip-wasm-v1` bundles to Hugging Face / ModelScope or distribute them offline.

## Revisit when

- WebGPU compute shaders become universally available across mobile/desktop browsers and warrant an optional GPU backend for larger (>10M param) MLIP models.
- Emscripten adds native FP16 SIMD128 dot-product instructions (`wasm-relaxed-simd` / `f16` matmul) enabling direct FP16 GEMM without load-time FP32 expansion.

## References

- `python/generativeqc_compiler/tensor/cpu_resident_dynamic_emit.py`
- `python/generativeqc/mlip/array_api_trace.py`
- `python/generativeqc/mlip/dpa4_wasm.py`
- `tools/export_mlip_wasm.py`
- `examples/web/mlip-loader.mjs`
- `docs/user/web_workbench.md`
