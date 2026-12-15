# Decision: First-class ragged/block-sparse domain IR and algebraically closed runtime-domain TensorIR primitives

Status: implemented
Date: 2026-12-15

## Problem
Irregular, molecule-dependent domains (DLPNO/Smooth-PNO variable-size pair domains, Schwarz-screened DF shell-pair domains, and active AO-grid DFT blocks) previously lacked first-class TensorIR domain descriptors and runtime-CSR contraction/reduction primitives. Static `segment_sum` froze compile-time offsets into node attributes, preventing reuse of compiled kernels across different molecules or screening masks, and requiring hand-written per-method dispatch loops.

## Decision
Add first-class ragged/block-sparse domain descriptors and three algebraically closed runtime-domain primitives across the entire TensorIR stack:

1. **Domain descriptors & adapters (`tensor/domain_ir.py`)**:
   - `RaggedAxisSpec` (CSR variable-length segments) and `BlockSparseSpec` (2D block-sparse / screened pair domains) with strict validation and canonical SHA-256 identity.
   - Pure-data adapters bridging existing compiler surfaces without violating layer boundaries (`tensor -> dft` avoided via a structural protocol): `block_sparse_from_ao_grid_layout`, `ragged_axis_from_segment_sizes`, `block_sparse_from_screened_pairs`, and `csr_offsets_from_sorted_groups`.
2. **Algebraically closed runtime-domain primitives (`tensor/ir.py`, `interpreter.py`, `complexity.py`, `autodiff.py`, `ad_program.py`)**:
   - `runtime_segment_sum(value, offsets, axis, index)`: reduces contiguous half-open segments `[offsets[g], offsets[g+1])` given a runtime rank-one `int64` CSR offsets tensor of length `G + 1`.
   - `runtime_segment_broadcast(value, offsets, axis, index)`: exact algebraic transpose (VJP) of `runtime_segment_sum`, broadcasting `value[..., g, ...]` onto `[offsets[g], offsets[g+1])` with exact zero outside covered spans.
   - `grouped_einsum(equation, lhs, rhs, offsets, index, coefficient=1)`: contracts two leading-ragged-axis tensors per element and accumulates over variable-size runtime CSR groups. Its symbolic VJP composes `runtime_segment_broadcast` with `_vjp_einsum`, inheriting all diagonal/omitted-axis/rational-coefficient VJP rules without duplicating AD algebra.
3. **Compiled CPU and CUDA AOT lowering (`tensor/runtime_aot.py`)**:
   - Typed `const std::int64_t*` input struct fields and CUDA kernel parameters for `int64` runtime control tensors across all four CPU/CUDA AOT emitters.
   - Fail-closed runtime bounds/monotonicity validation for `offsets` (`0 <= offsets[g] <= offsets[g+1] <= extent`) on both CPU (throws `std::invalid_argument`) and CUDA (writes `NAN` caught by the finite-output audit), with race-free, atomic-free GPU kernels.

## Rejected alternatives
- **Keeping compile-time-only `segment_sum`**: Cannot amortize AOT compilation across varying molecules or geometry-dependent screening masks.
- **Returning Python-only VJP for `grouped_einsum`**: Would prevent compiling reverse-mode gradients of ragged/screened methods to native CPU/CUDA AOT.

## Invariants
- `offsets` are strictly non-differentiable `int64` runtime controls validated fail-closed on every execution.
- `vjp(runtime_segment_sum) == runtime_segment_broadcast` and `vjp(runtime_segment_broadcast) == runtime_segment_sum`, keeping symbolic AD (`linearize`, `transpose_program`) closed for arbitrary derivative order.
- `tensor/` never imports `dft/` or runtime libraries (`tools/check_compiler_structure.py` passes with 0 errors).

## Evidence
- `tools/check_compiler_structure.py`: 691 compiler modules, 0 dependency errors.
- `ruff check`, `ruff format --check`, `ty check`: 0 errors.
- `tests/python/test_tensor_domain_ir_and_grouped_ops.py`: validates domain specs/adapters, interpreter vs manual reference (including empty segments and unused tail elements), fail-closed offset rejection, runtime `dot_test` + symbolic `linearize`/`transpose_program` parity (`< 1e-12`), complexity analysis, compiled C++17 CPU AOT primal + VJP at non-representative runtime shapes (`< 1e-12`) + fail-closed C++ offset checks, and `nvcc` CUDA AOT primal + VJP compilation.
- Existing TensorIR suites (`test_tensor_ir.py`, `test_tensor_autodiff.py`, `test_tensor_ad_program.py`, `test_tensor_complexity.py`, `test_tensor_runtime_aot.py`): 169 passed.

## Consequences
- Variable-size pair domains (DLPNO/Smooth-PNO), screened shell-pair batches, and active AO-grid blocks can now be expressed directly in TensorIR, differentiated symbolically, and compiled to dynamic-shape CPU/CUDA AOT kernels.

## Revisit when
- Batched warp-cooperative or cuBLAS/CUTLASS grouped-GEMM dispatch becomes profitable for large per-group matrix dimensions inside `grouped_einsum`.

## References
- `python/generativeqc_compiler/tensor/domain_ir.py`
- `python/generativeqc_compiler/tensor/ir.py`
- `python/generativeqc_compiler/tensor/autodiff.py`
- `python/generativeqc_compiler/tensor/ad_program.py`
- `python/generativeqc_compiler/tensor/runtime_aot.py`
