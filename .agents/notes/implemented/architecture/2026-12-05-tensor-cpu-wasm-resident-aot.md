# Decision: Resident CPU/WebAssembly AOT emitter with external weight blobs

Status: implemented
Date: 2026-12-05

## Problem

The existing CPU TensorIR backend (`python/generativeqc_compiler/tensor/cpu.py`)
is a materializing FP64-only correctness emitter that allocates a fresh arena on
every call, stages all inputs on every call, and expands `einsum` contractions
into scalar nested loops. Running parameterized AOT TensorIR workloads (such as
reverse-mode neural potentials or multi-step iterative kernels) on native CPUs
or inside WebAssembly browsers requires:

1. Mixed `float32`/`float64`/`bool`/`int64` execution including `cast` and
   runtime-indexed scatter/select/max primitives.
2. Lifetime-based arena slot reuse allocated once per context (zero heap
   allocations per evaluation step).
3. Direct row-major GEMM lowering to SIMD-vectorized Eigen (when available,
   including Emscripten `-msimd128`) with a portable C++17 fallback.
4. Decoupling compiled operator code from large parameter arrays via an external
   `weights.bin` + `manifest.json` resident ABI (recording the SHA-256 digest in
   `manifest.json` for external verification while the C runtime checks exact
   byte length on load) instead of embedding parameter literals into C++ source
   files.

## Decision

1. **Native runtime header (`src/tensor/cpu_resident_runtime.hpp`)**:
   - Owns 16-byte-aligned persistent arena storage (`ResidentContext`), fast
     bitwise IEEE-754 finiteness checks, `safe_quotient`, 6-operand range-safe
     `scaled_bilinear`, `gemm_rowmajor` (Eigen SIMD under
     `GENERATIVEQC_CPU_RESIDENT_USE_EIGEN`, scalar fallback otherwise), input
     span validators, and binary blob loader (`load_blob`).
   - Packaged in `pyproject.toml` alongside `src/tensor/cpu_runtime.hpp` so
     installed wheels and source checkouts stay identical.
2. **Compiler emitter (`python/generativeqc_compiler/tensor/cpu_resident_emit.py`)**:
   - Consumes any pure-CPU SSA `TensorPlan` from `plan_cuda` (reusing lifetime
     arena compaction, bounded `expr_cost <= 16` view/elementwise fusion, and
     `direct-*` / `direct-swap-*` GEMM classification without touching a GPU).
   - Automatically selects `std::int32_t` index arithmetic when all tensor and
     reduction extents fit in signed 32-bit integers (avoiding slow 64-bit
     integer division on `wasm32`) and falls back to `std::int64_t` otherwise.
   - Emits a clean `extern "C"` resident ABI (`<prefix>model_create`,
     `model_destroy`, `model_arena_bytes`, `model_weights_bytes`,
     `model_arena_ptr`, `model_load_weights`, `model_run`) plus optional
     caller-supplied C++ bridge code (`extra_cpp`).
   - `pack_cpu_resident_bundle` serializes static constants, index tables, and
     validated persistent weight feeds into a single binary blob and JSON
     manifest recording its SHA-256 digest for external verification (while
     `model_load_weights` validates the exact byte length at runtime).

## Rejected alternatives

- **Embedding pretrained weights as C++ `static const` arrays**: Rejected
  because tens of thousands to millions of parameters inflate generated C++
  source size, slow down Emscripten/Clang compilation, bloat `.wasm` binaries,
  and force recompilation whenever parameters change.
- **Modifying `cpu.py`'s existing stateless `run()` / `run_typed()` ABI**:
  Rejected to preserve existing CPU stationary/response ABI compatibility while
  keeping resident arena ownership and external blob loading explicit and
  self-contained.

## Invariants

- Every generated resident context validates dynamic `float32`/`float64`
  finiteness and canonical `bool` (`0`/`1`) bytes before executing steps, and
  preserves division-by-zero (`[-n, -1]`), transcendental domain (`[-2n, -n-1]`),
  and out-of-bounds runtime index (`< -2n`) diagnostics.
- `model_run` refuses execution (`-2`) until `model_load_weights` succeeds when
  the plan requires any static data or persistent weights; `model_load_weights`
  rejects mismatched byte sizes (`-1`).
- `cpu_resident_emit.py` keeps NumPy lazy inside `pack_cpu_resident_bundle` so
  source generation stays dependency-light.

## Evidence

- `tests/python/test_tensor_cpu_resident.py`: compiles generated C++17 with
  host GCC/Clang and verifies numerical parity vs `execute()`, batched direct &
  direct-swap GEMMs + reverse-mode AD vs central finite differences, external
  `weights.bin` SHA-256 lifecycle, and all runtime error codes.
- Verified Emscripten 4.0.21 (`-O3 -msimd128 -DGENERATIVEQC_CPU_RESIDENT_USE_EIGEN`
  with Eigen 5.0.1) compilation and Node.js v22 execution on a 59,712-parameter
  reverse-mode ML potential (`369.5 KB` `.wasm`, `265.8 KB` `weights.bin`,
  `5.24 MB` arena, `10 ms` cold load, `rel|dF| < 6e-7` vs PyTorch).

## Consequences

- Callers targeting WASM or native CPU share one plan representation and one
  C++17 runtime header without adding any framework dependencies.

## Revisit when

- If dynamic symbolic dimensions (e.g., runtime `N` / `E` without padding) are
  added to the shared planner, `cpu_resident_emit.py` can lower symbolic loops
  alongside static channel/layer dimensions to eliminate padding work.

## References

- `src/tensor/cpu_resident_runtime.hpp`
- `python/generativeqc_compiler/tensor/cpu_resident_emit.py`
- `tests/python/test_tensor_cpu_resident.py`
- `pyproject.toml`
