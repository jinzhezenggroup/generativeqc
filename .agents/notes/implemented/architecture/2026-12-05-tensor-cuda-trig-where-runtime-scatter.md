# Decision: Expand TensorIR and CUDA lowering with trig/atan2, Boolean logic and `where` AD, `stop_gradient`, and runtime indexed scatter primitives

Status: implemented
Date: 2026-12-05

## Problem

TensorIR and its experimental Array API frontend lacked several general-purpose primitives required to compile differentiable scientific and graph-structured workloads end-to-end on native CPU and CUDA:

1. Elementary trigonometric and hyperbolic functions (`sin`, `cos`, `tanh`, `atan2`) were absent from TensorIR, preventing compilation of angular/spherical features and smooth activations.
2. Boolean logical operations (`logical_and`, `logical_or`, `logical_not`), CUDA storage/lowering for `bool` tensors, comparisons, and `where`, and FP32/CUDA first-order masked `where` AD were unsupported.
3. `runtime_indexed_scatter_add` existed in TensorIR and autodiff (as the reverse-mode adjoint of `runtime_indexed_select`) but had no native CPU or CUDA emitter, there was no segmented `runtime_indexed_max` or `stop_gradient` boundary primitive, and the Array API frontend could not accept read-only `int64` runtime index feeds for dynamic `take`, `scatter_add`, and `scatter_max`.

## Decision

Implement three decoupled, general-purpose compiler capabilities across TensorIR, AD, CPU, CUDA, scalar C++, and the Array API frontend while preserving all existing safety and fail-closed contracts:

1. **Trig / hyperbolic / binary transcendental primitives**: Add `sin`, `cos`, `tanh` to `TRANSCENDENTALS` and `atan2` as `BINARY_TRANSCENDENTALS` with exact analytical JVP/VJP rules (rejecting `(0, 0)` in `atan2` derivatives while keeping forward `atan2(0, 0) == 0.0` finite) across interpreter, runtime AD, demand-driven `ad_program`, CPU, CUDA, scalar C++, and Array API.
2. **Boolean logic and CUDA `bool`/`where` forward + first-order AD**:
   - Add non-differentiable `LOGICAL_OPS` (`logical_and`, `logical_or`, `logical_not`) and `VibeArray` `&`, `|`, `~` operators.
   - Admit `bool` storage (`unsigned char`), `COMPARISONS`, `LOGICAL_OPS`, and `where` in `plan_cuda` / `emit_cuda` / `cuda_execute` / `cuda_resident_emit` via explicit opt-in flags `allow_cuda_boolean` / `allow_cuda_where` on `prepare_for_backend` (leaving un-opted `prepare_for_backend(..., "cuda")` fail-closed).
   - Evaluate both branches of CUDA `where` into local temporaries before selection so fusion can never turn unselected-branch finiteness or domain checks lazy.
   - Generalize generated first-order `allow_external_mask_where` / `allow_comparison_where` JVP and VJP to FP32 and FP64 on `reference`, `cpu` (FP64), and `cuda` (FP32/FP64), casting scalar domain-validation guards to match each output dtype.
3. **`stop_gradient`, runtime indexed scatter ops, and Array API `int64` indexing**:
   - Add `stop_gradient(value)` (forward identity, zero JVP/VJP, stopping AD reachability traversal so non-differentiable real ops like `runtime_indexed_max` inside `stop_gradient` never block differentiation of enclosing expressions).
   - Implement `runtime_indexed_scatter_add` and add `runtime_indexed_max(init, source, selections)` across TensorIR, interpreter, CPU, and CUDA (`cudaMemsetAsync`/init-copy + atomic `atomic_add_real`/`atomic_max_real` with per-element OOB bounds checks + `check_finite` output verification).
   - Admit read-only `int64` control inputs in `CompiledFunction` and expose runtime-indexed `take` (and `x[idx]`), `scatter_add`, `scatter_max`, `stop_gradient`, and bounded static `arange`/`eye` capture in the Array API frontend.
   - Resolve `CppCompilerAdapter` dynamically through the `cpp_adapter` module in `cpu.py` and `native_runtime.py` so monkeypatching `cpp_adapter.CppCompilerAdapter` in unit tests before first import cannot poison subsequent `isinstance` checks.

## Rejected alternatives

- **Lazy branch evaluation in CUDA `where`**: Faster when unselected branches are expensive, but breaks TensorIR's eager finiteness and domain-error contract (e.g., unselected `log(-1.0)` must still fail closed). Eager evaluation before `cond ? left : right` preserves exact parity with the CPU interpreter and native CPU backend.
- **Unconditionally enabling `bool`/`where` in `prepare_for_backend("cuda")`**: Would weaken the explicit opt-in boundary already established for `allow_cpu_boolean` / `allow_cpu_where`. Using parallel `allow_cuda_boolean` / `allow_cuda_where` flags passed by `plan_cuda` and `_Executor._build` keeps raw `prepare_for_backend` fail-closed.
- **Allowing `int64` arithmetic or differentiability**: Kept `int64` strictly as read-only non-differentiable control inputs; any arithmetic or differentiation request on `int64` fails closed.

## Invariants

- All live TensorIR floating values remain strictly finite-checked, including both branches of `where` and accumulated outputs of `runtime_indexed_scatter_add` and `runtime_indexed_max`.
- Out-of-bounds `int64` runtime indices fail closed in interpreter, native CPU, and CUDA (`error < -2n` diagnostic channel).
- `stop_gradient` preserves forward values identically and blocks all forward/reverse derivative flow without modifying primal domain validation.
- Higher-order AD through `allow_external_mask_where` / `allow_comparison_where` remains rejected.
- `VibeArray` retains its documented boundary without `__array_namespace__`.

## Evidence

- Local CPU test suite: 297 targeted tests in `test_tensor_trig_where_scatter.py` (13 new tests), `test_array_api_*`, and `test_tensor_*` passed, plus full `test_array_api_*` and `test_tensor_*` regression sweep (3,570+ passed, 0 regressions).
- `tools/check_compiler_structure.py`: 677 compiler modules, 0 dependency errors.
- `ruff check` and `ruff format --check`: clean.
- Real-device CUDA qualification on `node2` (`NVIDIA RTX PRO 6000 Blackwell Workstation Edition`, `sm_120`, CUDA 12.9.1 via `srun --partition=main --gres=gpu:pro6000:1 --nodes=1 --ntasks=1 --time=00:10:00`):
  - `sin`/`cos`/`tanh`/`atan2` `value_and_grad` (FP32 & FP64) verified against analytical derivatives.
  - CUDA `bool`/comparisons/`logical_*`/`where` `value_and_grad` + `PreparedResident` (FP32 & FP64) and unselected-branch `log(-1)` fail-closed check passed.
  - Segmented softmax (`take` + `scatter_max` + `stop_gradient` + `exp` + `scatter_add` + `where`) `value_and_grad` (FP32 & FP64) verified against NumPy oracle and central finite differences, plus OOB `int64` rejection on GPU.

## Consequences

- Broadens TensorIR's general compiled CPU/CUDA surface to handle angular geometry, masked elementwise control flow, and graph/segmented scatter reductions with first-order reverse-mode AD.
- `runtime_indexed_scatter_add` and `runtime_indexed_max` use CUDA atomics; floating-point accumulation order across colliding target slots is non-deterministic at the ULP level, matching standard GPU atomic scatter semantics.

## Revisit when

- Deterministic segmented scatter-add/max reductions (e.g., sorted/CSR segment schedules) are needed for bit-exact FP32/FP64 reproducibility across thread schedules.
- Integer arithmetic or multi-dimensional runtime `int64` indexing (beyond 1-D axis indexing) is required in TensorIR.

## References

- `tests/python/test_tensor_trig_where_scatter.py`
- `python/generativeqc_compiler/tensor/ir.py`
- `python/generativeqc_compiler/tensor/cuda_emit.py`
- `python/generativeqc_compiler/tensor/cpu.py`
- `python/generativeqc_compiler/tensor/ad_program.py`
- `python/generativeqc_compiler/array_api/namespace.py`
