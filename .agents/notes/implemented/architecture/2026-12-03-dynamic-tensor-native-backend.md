# Decision: Extract dynamic-shape TensorIR CPU/CUDA lowering into `generativeqc_compiler.tensor.native_dynamic`

Status: implemented
Date: 2026-12-03

## Problem
The runtime-shape (dynamic-extent) TensorIR native CPU/CUDA emitter (~1,900 lines covering symbolic extent mapping, checked capacity queries, symbolic arena binding, packed GEMM/batched-GEMM recognition, kernel pooling, ordered batch accumulation, and CPU/CUDA node emission) lived inside `tools/generate_rccsd_native.py`. Ten other build-time generator scripts (`generate_df_occupied_triples.py`, `generate_df_lambda.py`, `generate_uccsd_native.py`, `generate_df_cc_source.py`, `generate_df_ao_native.py`, `generate_rhf_frame_response.py`, `generate_df_ccsd_core.py`, `generate_df_ccsd_hoisted.py`, `generate_df_ccsd_native.py`, and `generate_df_ccsd_spectator_pairs.py`) imported private underscore helpers across `tools/`, creating an ownership inversion where compiler lowering lived in an RCCSD script and CMake had to track cross-script dependencies on `tools/generate_rccsd_native.py`.

## Decision
Promote the shared runtime-shape TensorIR lowering backend into canonical compiler package modules while keeping generated C++/CUDA output byte-identical:
- `python/generativeqc_compiler/tensor/native_dynamic_common.py`: symbolic extent mapping, checked size/work/admission queries, cross-size arena selection context, GEMM/batched-GEMM recognition, and output-field resolution;
- `python/generativeqc_compiler/tensor/native_dynamic_cpu.py`: runtime-shape CPU node/function/independent emission;
- `python/generativeqc_compiler/tensor/native_dynamic_cuda.py`: `CudaKernelPool`, ordered batch accumulation, parallel scalar reductions, and runtime-shape CUDA kernel/program emission;
- `python/generativeqc_compiler/tensor/native_dynamic.py`: canonical public re-export surface;
- `python/generativeqc_compiler/cc/native_support.py`: shared CC-domain iteration/Jacobi/reuse-plan/pair-coordinate helpers;
- `python/generativeqc_compiler/method/cc_denominators.py`: canonical denominator C++/CUDA codegen (`canonical_denominators_cpp`), keeping `cc` independent of `method` under `common/structure.py`.

All 11 generator scripts, `cmake/GenerativeQCGeneratedSources.cmake`, and repository tests were migrated directly to these canonical owners with no forwarding aliases left behind in `tools/generate_rccsd_native.py`.

## Rejected alternatives
- **Retain forwarding aliases in `tools/generate_rccsd_native.py`:** Rejected by `AGENTS.md` and `python/generativeqc_compiler/AGENTS.md`, which require migrating callers directly before the first release rather than keeping compatibility shims.
- **Move `canonical_denominators_cpp` into `generativeqc_compiler.cc`:** Rejected because `cc` is intentionally disallowed from importing `method` in `common/structure.py`; keeping `canonical_denominators_cpp` in `method/cc_denominators.py` preserves strict layered import directions.
- **Rewrite generated C++/CUDA spelling during the ownership move:** Rejected because package/ownership moves must not silently alter generated mathematics or artifact identities (`python/generativeqc_compiler/AGENTS.md`).

## Invariants
- All `tensor/native_dynamic*.py` and `cc/native_support.py` modules remain strictly stdlib + `generativeqc_compiler.tensor`/`common` with zero NumPy or runtime imports so CMake `python -S` codegen continues to work.
- `tools/check_compiler_structure.py` must pass with 0 errors, and `test_generators_consume_canonical_dynamic_tensor_backend_not_rccsd_script` prevents reintroducing `tools.generate_rccsd_native` imports in `tools/generate_*.py`.
- All 34 generated CPU/CUDA outputs across the 11 migrated generators remain byte-identical across the move.

## Evidence
- `python3 tools/check_compiler_structure.py`: 632 compiler modules, 0 dependency errors.
- `python3 tools/report_cuda_ownership.py --check`: 452 files checked, 0 errors.
- Byte-for-byte SHA-256 comparison across all 34 outputs emitted under `python3 -S` by the 11 generators: 34/34 byte-identical before vs after.
- 22 core CC/TensorIR/structure Python test modules (233 passed, 0 failed) plus CMake + Ninja + `sccache 0.16.0` build of all migrated codegen targets and `generativeqc_host_posthf_cc`.

## Consequences
- `tools/generate_rccsd_native.py` drops from 2,920 lines to ~853 lines of RCCSD/triples orchestration.
- Future dynamic-shape TensorIR optimizations (e.g., unifying `cuda_affine`/`host_affine` or wiring middle-end materialization passes) have a single canonical compiler owner under `generativeqc_compiler.tensor`.

## Revisit when
- Revisit if `tensor/cuda_affine.py` and `tensor/host_affine.py` are merged with `tensor/native_dynamic` into a single unified dynamic-shape planner/emitter.

## References
- Issue #3472 (Track 2)
- `docs/developer/compiler_architecture.md`
- `docs/developer/iteration_reuse.md`
