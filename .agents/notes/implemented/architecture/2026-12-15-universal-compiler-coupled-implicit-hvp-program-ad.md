# Decision: Unified coupled multi-block implicit AD/HVP synthesis and ProgramIR-level reverse-mode AD

Status: implemented
Date: 2026-12-15

## Problem
Implicit differentiation in the compiler previously stopped at single flat Euclidean states (`method/implicit.py`) and 1st-order `SolverRegion` rules (`common/solver_region.py`), with no compiler pass to:

1. Automatically synthesize Lagrangians `L(x, lambda, q) = E(x, q) + sum_a <lambda_a, R_a(x, q)>` for coupled multi-block nonlinear stationarity systems (such as `(T1, T2)` in CCSD or `(C, Z)` in CPHF/CPKS).
2. Automatically generate 2nd-order Hessian-Vector Products (`(d^2 E / dq^2) dq`) via JVP-over-VJP in pure TensorIR without hand-deriving second derivatives.
3. Differentiate multi-call `ProgramIR` pipelines containing bounded `SolverRegion` stages without unrolling solver iterations.

## Decision
Implement three clean, composable, runtime-free components:

1. **Coupled multi-block implicit AD & HVP (`tensor/implicit_ad.py`)**:
   - `CoupledImplicitSpec` pairs arbitrary multi-block states `(x_1, ..., x_k)` with residual blocks `(R_1, ..., R_k)`, scalar energy `E(x, q)`, parameters `(q_1, ..., q_m)`, and optional declared index-permutation symmetries.
   - `synthesize_lagrangian` builds pure TensorIR `L(x, lambda, q) = E(x, q) + sum_a <lambda_a, R_a(x, q)>` unifying shared input nodes.
   - `compile_implicit_first_order` emits pure TensorIR `Program`s for `lagrangian`, `state_gradient` (`-dE/dx`), `residual_jvp` (`R_x v`), `residual_vjp` (`R_x^T lambda`), and `total_gradient` (`dL/dq`).
   - `compile_implicit_second_order` synthesizes exact 2nd-order HVP programs via forward-over-reverse (JVP-over-VJP) differentiation of `R(x*, q) = 0` and `L_x(x*, lambda*, q) = 0`: `response_rhs` (`-R_q dq`), `adjoint_response_rhs` (`-(L_xx dx + L_xq dq)`), and `total_hvp` (`L_qq dq + L_qx dx + L_q_lambda dlambda`).
2. **2nd-order `SolverRegion` derivative registration (`common/solver_region.py`)**:
   - Extends `_DERIVATIVE_MODES` with `"implicit_hvp"` and `"stationary_hvp"` at `order == 2` while preserving exact schema-v1 serialization and identity for all existing order-1 regions, and failing closed on mismatched `(mode, order)`.
3. **`ProgramIR`-level reverse-mode AD (`common/program_ad.py`)**:
   - `differentiate_program_ir` traces reverse-mode dependencies through serial `ProgramIR` call chains, emits explicit SSA `ad.accumulate` calls for multi-consumer branches, dispatches `SolverRegion` calls to their registered custom derivative rule via `SolverRegionAdjointBinding` (never unrolling solver loops), fails closed on any active call lacking a rule or any `unsupported` region policy, and returns an SSA-valid `ProgramIR` composable with `cleanup_program_ir` and `ProgramStoragePlan`.

## Rejected alternatives
- **Unrolling `SolverRegion` iterations into a reverse tape**: Violates bounded-memory invariants and breaks convergence/mixing semantics.
- **Hand-coding per-method 2nd derivatives**: Duplicates error-prone algebra across SCF, DFT, MP2, and CC methods instead of synthesizing exact JVP-over-VJP TensorIR graphs automatically.

## Invariants
- All synthesized implicit 1st- and 2nd-order stages are pure, immutable TensorIR `Program`s lowerable to CPU/CUDA AOT.
- Existing order-1 `SolverRegion` payload format and canonical `identity` are strictly preserved.
- `differentiate_program_ir` never silently drops active calls or unrolls solver loops; missing rules fail closed.

## Evidence
- `tools/check_compiler_structure.py`: 689 compiler modules, 0 dependency errors.
- `ruff check`, `ruff format --check`, `ty check`: 0 errors across all Phase 3 files.
- `tests/python/test_coupled_implicit_hvp.py`: verifies 1st-order total gradients and 2nd-order HVPs on a nonlinear, non-variational, non-symmetric 2-block coupled system against central finite differences (`< 1e-10`), Hessian symmetry `u^T H v == v^T H u` (`< 1e-12`), and direct C++17 AOT lowering of `total_hvp`.
- `tests/python/test_program_ad.py` + `tests/python/test_solver_region.py` + `tests/python/test_implicit_vjp.py`: 89 passed in 3.64s.

## Consequences
- Any coupled nonlinear chemistry method expressed in TensorIR can obtain 1st-order gradients and 2nd-order Hessian-Vector Products automatically without writing manual adjoint/Hessian code.

## Revisit when
- Forward-mode `ProgramIR` JVP or nested 2nd-order `ProgramIR` differentiation across multiple `SolverRegion` stages is required for polarizability/hyperpolarizability pipelines.

## References
- `python/generativeqc_compiler/tensor/implicit_ad.py`
- `python/generativeqc_compiler/common/solver_region.py`
- `python/generativeqc_compiler/common/program_ad.py`
