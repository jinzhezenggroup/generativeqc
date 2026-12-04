# Decision: Direct-swap GEMM lowering, direct-GEMM view preservation, bijective-view fusion, and FP32/resident CUDA Graph replay

Status: implemented
Date: 2026-12-05

## Problem

Profiling general batched contraction and reverse-mode autodiff (`value_and_grad`)
TensorIR CUDA programs on Blackwell (`sm_120`, RTX PRO 6000 Workstation Edition)
exposed three general compiler bottlenecks:

1. **Swapped-output binary contractions fell back to host-loop `packed` GEMM.**
   `direct_gemm_kind` only recognized outputs in canonical `(batch, m, n)` order
   where `m` comes from operand 0 and `n` comes from operand 1. Reverse-mode
   contraction VJPs produced by `transpose_program` (such as
   `einsum("ngc,ngd->ndc", dY, A)`) and transposed four-index contractions (such
   as `einsum("abef,ijef->ijab", A, B)`) place operand 1's free axes before
   operand 0's free axes (`(batch, n, m)`). They fell back to `packed`, issuing
   per-batch `pack`/`gemm`/`scatter` kernel triplets in a host loop.
2. **Enabling `TensorSchedule(views=True)` demoted direct GEMMs to `packed`, and
   `fuse=True` stopped at bijective views and `concat`.**
   Virtualizing a `slice` or batched `broadcast` operand feeding a direct-eligible
   GEMM removed its physical `DenseLayout`, forcing the consumer contraction onto
   `packed` (a 21x library-time regression on sliced batched contractions). At the
   same time, elementwise chains separated by `reshape`/`transpose` or feeding a
   single-occurrence `concat` materialized unnecessary intermediate kernels.
3. **CUDA Graph capture excluded qualified FP32/mixed plans and had no resident
   replay entry point.**
   `tensor_capture_contract` hardcoded `precision == "fp64"` even though
   `GraphContext` and the emitted launch sequence are precision-agnostic. In
   addition, `PreparedResident` inherited `GraphContext` ownership from
   `PreparedCuda` but only exposed `resident_run` without graph capture/replay,
   leaving launch-heavy resident graphs exposed to per-kernel host launch gaps.

## Decision

1. **Swapped-operand direct GEMM lowering (`cuda_gemm.py`, `cuda_emit.py`,
   `cuda_layout.py`).**
   Extend `direct_gemm_kind` to recognize `(batch, n, m)` physical output order
   and return `direct-swap-{NN,NT,TN,TT}` when operands match the swapped matrix
   orientations. Canonical `(batch, m, n)` is checked first so all existing
   `direct-{NN,NT,TN,TT}` plans (including singleton `m=1`/`n=1` cases) remain
   unchanged. In `cuda_emit._launch`, `direct-swap-*` swaps operand pointers and
   `(m, n) = (g.n, g.m)` in the single `gemm(...)` call. `select_layouts` also
   considers the swapped output order when `layouts=True`.
2. **Preserve direct-GEMM view operands and extend exact single-read fusion
   (`cuda_plan.py`).**
   When `views=True` and `direct_gemm=True`, view operands whose default
   C-contiguous layout enables `direct_gemm_kind` on an eligible consumer
   contraction remain materialized. Under `fuse=True`, allow single-user
   `ELEMENTWISE` producers to fuse into `ELEMENTWISE`, `BIJECTIVE_VIEWS`
   (`reshape`/`transpose`, walking through virtual bijective hops while rejecting
   any path ending at `slice`/`broadcast`), and single-occurrence `concat`
   operands (`operands.count(i) == 1`).
3. **Admit qualified FP32/mixed precision in CUDA Graph contracts and add
   `resident_run_graph` (`cuda_execute.py`, `cuda_resident_emit.py`,
   `cuda_resident.py`).**
   Admit `ADMITTED_CAPTURE_PRECISIONS = {"fp32", "fp64", "typed-fp32-fp64"}` in
   `tensor_capture_contract`, binding each plan's exact precision label in both
   workload facts and its `GuardPredicate` so FP32 is never relabeled as FP64 and
   unqualified modes still fail closed. Emit `resident_run_graph` wrapping
   `cudaMemsetAsync`, input validation kernels, and planned launches inside
   `GraphContext::submit_region`, and expose `execution_mode="cuda-graph"` on
   `PreparedResident`.

## Rejected alternatives

- **Rewriting `einsum` operand order in `transpose_program` or `optimize.py`.**
  This would only cover specific AD-generated patterns and could alter equation
  identities across non-CUDA backends. Handling swapped output order at
  `direct_gemm_kind` covers both AD VJPs and user-written contractions without
  mutating logical TensorIR equations.
- **Fusing `ELEMENTWISE` producers into `broadcast` or `slice`.**
  Rejected because `slice` can drop overflow or divide-by-zero checks (changing
  error semantics) and `broadcast` duplicates arithmetic work.
- **Replacing `resident_run` in place with `GraphContext*` casts.**
  Rejected because existing host-fixture ABI tests (`ordinary=False`) construct
  a plain `Context` owner for `resident_run`. Keeping `resident_run` intact and
  adding `resident_run_graph` preserves ABI v1 compatibility.

## Invariants

- Existing canonical `(batch, m, n)` contractions retain identical
  `direct-{NN,NT,TN,TT}` plans and generated code.
- `views=True` still virtualizes non-direct view operands (including interleaved
  batch views such as `ibk,bkj->bij`), preserving layout-planner contracts.
- `fuse=True` never drops finite/domain checks across `slice` or duplicates
  arithmetic across `broadcast` or repeated `concat` operands.
- `tensor_capture_contract` preserves exact precision identity (`fp32`, `fp64`,
  `typed-fp32-fp64`); tampering with the precision fact fails the guard, and
  unqualified precision strings remain ineligible.
- Resident CUDA Graph replay keeps fixed device arena offsets, validates updated
  inputs on-device inside the captured region, and copies the 4-byte arithmetic
  error status outside capture.

## Evidence

- **CPU unit & structure suite (435 passed, 0 failed):**
  `test_tensor_cuda_gemm.py`, `test_tensor_cuda_plan.py`, `test_tensor_layout.py`,
  `test_cuda_graph_region.py`, `test_tensor_cuda_resident.py`,
  `test_tensor_cuda_search.py`, `test_tensor_transcendentals.py`,
  `test_array_api_native_cuda.py`, `test_tensor_cuda_fp32.py`,
  `test_tensor_cuda_shared_reduction.py`, `test_lowering_provider.py`, plus
  `tools/check_compiler_structure.py` (677 modules, 0 dependency errors) and
  `ruff check`.
- **Real-device qualification on `node2` (NVIDIA RTX PRO 6000 Blackwell, `sm_120`,
  CUDA 12.9.1 via `srun`):**
  - All 10 `direct-swap-{NN,NT,TN,TT}` and batched `bki,bkj->bji` cases in FP32
    and FP64 passed numerical parity against `np.einsum` (`<= 1e-5` FP32,
    `<= 1e-12` FP64) under `PreparedResident(execution_mode="cuda-graph")`,
    verifying `warmup -> captured -> replay` and exact updated outputs after
    changing numeric inputs via `upload()`.
  - End-to-end batched contraction + activation + `value_and_grad` workloads
    (FP32 strict, median device latency over 60 repeats, zero panel bytes,
    bit-exact graph parity `0.00e+00`):
    - Block-diagonal batched `matmul` + gated activation forward (`E=512`):
      `0.2657 ms` -> `0.0589 ms` (**4.5x**, `mat=20/41`).
    - Block-diagonal batched `matmul` + gated activation forward (`E=4096`):
      `0.2962 ms` -> `0.1325 ms` (**2.2x**).
    - Batched projection + quadratic nonlinearity forward (`N=64` / `N=512`):
      `0.3707 ms` -> `0.0711 ms` (**5.2x**) and `0.3634 ms` -> `0.1965 ms`
      (**1.85x**).
    - Batched projection + quadratic nonlinearity `value_and_grad` (`N=512`):
      `54.1448 ms` (`packed: 3`) -> `0.4252 ms` (`direct-swap-TN: 3`,
      **127.3x**).
    - Block-diagonal batched `matmul` + gated activation `value_and_grad`
      (`E=512`): `4.4365 ms` -> `0.3259 ms` (**13.6x**).

## Consequences

- Reverse-mode contraction VJPs and transposed multi-index contractions avoid
  host-loop panel packing without requiring opt-in FP64 layout permutation.
- `TensorSchedule(views=True, fuse=True, stream_reductions=True)` is now safe to
  combine with `direct_gemm=True` on sliced/batched workloads.
- `PreparedResident` gains `execution_mode="cuda-graph"` across FP32, FP64, and
  mixed `typed-fp32-fp64` plans with no change to the default `"ordinary"` mode.

## Revisit when

- Affine strided-view direct GEMM lowering (avoiding the slice copy kernel via
  `ld`/`stride` descriptors on non-contiguous slices or zero-stride batch
  broadcasts) is qualified.
- `resource_plan` accounting covers CUDA Graph retained device storage so
  budgeted capture contracts can also be admitted.

## References

- `python/generativeqc_compiler/tensor/cuda_gemm.py`
- `python/generativeqc_compiler/tensor/cuda_emit.py`
- `python/generativeqc_compiler/tensor/cuda_layout.py`
- `python/generativeqc_compiler/tensor/cuda_plan.py`
- `python/generativeqc_compiler/tensor/cuda_execute.py`
- `python/generativeqc_compiler/tensor/cuda_resident_emit.py`
- `python/generativeqc_compiler/tensor/cuda_resident.py`
