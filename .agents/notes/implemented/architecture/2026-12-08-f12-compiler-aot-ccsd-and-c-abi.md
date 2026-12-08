# Decision: Compiler-Owned AOT Lowering for DF-CCSD-F12b, DF-UMP2, and Versioned F12 C ABI

Status: implemented
Date: 2026-12-08

## Problem

Earlier F12 native implementations in `src/posthf/f12_ccsd.cpp`,
`src/posthf/f12_ccsd_uhf.cpp`, and `src/posthf/f12_corrections{,_cuda}.{cpp,cu}`
maintained thousands of lines of hand-written coupled-cluster / F12b / DF-UMP2
residual loops and manually differentiated reverse-mode VJPs. Hand-maintained
equations drifted from the canonical Knizia Eqs. (4.123)-(4.127) CCSD-F12b
definition (missing linear-in-$T_1$ doubles terms and disconnected $T_1 T_1$
vs. connected $T_2$ energy-coupling distinctions), lacked frozen-core support,
and violated the repository boundary that `python/generativeqc_compiler` owns
algebra, differentiation, and AOT lowering. In addition, the `v1` C ABI could
not express UHF, frozen cores, separate JKFit, or layered focal requests, and
CUDA force paths silently fell back to CPU while reporting `BACKEND_CUDA`.

## Decision

1. **Compiler-owned CC/F12/triples/robust-DF/DF-UMP2 residuals and adjoints**:
   - **General `runtime_aot.py` CPU/CUDA codegen**: emits division-free nested
     CPU loops (zero `flat % /`), exception-free SIMD-vectorizable elementwise
     arithmetic with pre-loop domain and post-loop finiteness checks, and
     BLAS/cuBLAS lowering for both GEMM and GEMV (`m=1`/`n=1`).
   - **Dunlap robust-DF pair matrices**: `python/generativeqc_compiler/tensor/robust_density_fit.py`
     emits dynamic-shape `generated_f12_robust_df_pair_{cpu.hpp,cuda.cuh}`
     (`robust_df_pair_{primal,vjp}`) consumed by both `f12_ccsd.cpp` and
     `f12_ccsd_uhf.cpp` (with compensated `tensor::cpu_gemm_compensated`
     dispatched automatically under inverse-Cholesky metrics).
   - **RHF DF-CCSD-F12b & `(T)`/`(T+)`**: `python/generativeqc_compiler/cc/df_lambda.py`
     emits dynamic-shape BLAS-backed `generated_f12_df_rccsd_core_cpu.hpp`
     (`primal`, `rhs`, `transpose`, all 8 retained `parameter_*` VJPs, plus
     BLAS-backed `df_rccsd_virtual_{primal,amplitude_vjp,factor_vjp}` lowered
     from `df_equations.build_df_virtual_response_programs` with zero `O(V^4)`
     intermediates), composed with `generated_f12_ccsd_pair_cpu.hpp`
     (`f12_pair_res_{diag,offdiag}{,_vjp}`, `f12b_back_coupling{,_vjp}`) and
     S3-symmetric BLAS-backed RHF `(T)` per-triple
     `generated_f12_rhf_triples_{cpu.hpp,cuda.cuh}` (`f12_triples_aot.py`).
     In `src/posthf/f12_ccsd.cpp`, each auxiliary slice runs one BLAS-backed
     virtual kernel using a single required per-slice scratch arena (instead of
     the legacy scalar-loop `generated_df_ccsd_cpu.hpp` multi-auxiliary batching
     path and its optional batch-buffer allocation fallback; the `aux_tile`
     parameter therefore no longer alters virtual-ladder evaluation). Because
     all 168 matrix contractions across primal and VJPs now lower to BLAS
     `dgemm` via `runtime_aot.py`, per-slice runtime improves by 14.9x at
     `(o=5, v=24)` and 13.8x at `(o=8, v=40)` while matching the legacy scalar
     output to `<= 3.1e-20` and preserving full PySCF/FD endpoint parity (`H2O`
     DF-RCCSD vs PySCF `4.86e-12 Ha`, all-9-coord focal FD `4.997e-10 Eh/bohr`).
   - **UHF DF-CCSD-F12b & `(T)`/`(T+)`**: `python/generativeqc_compiler/cc/uccsd_df_core.py`
     derives memory-bounded DF-UCCSD core equations from
     `uccsd_equations._SpinLowering` (omitting bare `gvvvv` ladder, folding
     `1/4 tau * goovv` into `Woooo`, and reassociating `1/2 tau * (t1 * govvv)`
     through `Xooov`, binding canonical 17 spin-blocks via exact antisymmetry
     transposes so `transpose_program` folds cotangents automatically).
     `python/generativeqc_compiler/cc/uccsd_f12_residual.py` lowers UHF
     same-spin (`aa`/`bb`) and opposite-spin (`ab`) F12b residuals, energy
     couplings, and VJPs to CPU and CUDA AOT headers, and
     `python/generativeqc_compiler/cc/f12_triples_aot.py` lowers UHF spin-blocked
     same-spin (`aaa`/`bbb`) and mixed-spin (`aab`, plus `abb` by exact
     alpha/beta spin-flip) `(T)`/`(T+)` primal + VJP kernels to CPU and CUDA AOT.
   - **RHF/UHF DF-MP2 corrections**: `src/posthf/f12_corrections.cpp` and
     `src/posthf/f12_corrections_cuda.cu` both execute compiler-emitted
     `df_ump2_same_aot` and `df_ump2_opp_aot` (`mp2/unrestricted_df_response.py`).
2. **Unitary packed symmetric RHF Lambda subspace**:
   - `df_rccsd_core_transpose` enforces `Symmetry((1, 0, 3, 2))` on `bar_t2`,
     creating an exact antisymmetric zero-eigenvalue nullspace if GMRES runs
     in unpacked `oo * vv` space. `f12_ccsd.cpp` solves RHF Lambda in the
     unitary packed simultaneous-pair-symmetric subspace
     (`ov + (oo * vv + ov) / 2`, weights `1` on diagonal and `sqrt(2)` on
     off-diagonal), matching `src/cc/lambda_response.cpp`.
3. **Arena lifetime hygiene**:
   - AOT outputs point into the caller-supplied `arena`. Callers MUST copy
     retained tensors (such as `dout.c_direct` / `oout.c_direct`) out of
     `pair_arena` before invoking a subsequent VJP kernel that reuses the same
     arena.
4. **Versioned C ABI & honest per-stage CUDA backend reporting**:
   - Added C11-clean `generativeqc_df_mp2_f12_{energy,forces}_v2` and
     `generativeqc_f12_focal_execute_v1` in `include/generativeqc/f12.h`,
     `combine_focal_components_cuda_device` (`generated_f12_focal_combine_cuda.cuh`),
     full open-shell frozen-core UHF CUDA MP2-F12 energies and forces, and
     `F12ExecutionBackends` (`overall_backend`, `energy_backend`,
     `response_backend`, `force_backend`), fixing `v1` to report
     `GENERATIVEQC_BACKEND_HYBRID_CUDA` when GPU pair kernels pair with host
     CPHF response.

## Rejected alternatives

- **Keeping hand-written C++ residual/VJP loops and patching missing F12b terms**:
  Rejected because manual adjoints are error-prone, duplicate compiler-owned
  algebra, and drift across RHF/UHF and CPU/CUDA backends.
- **Runtime JIT compilation of TensorIR graphs during production calls**:
  Rejected because production F12 runs require zero cold-run compilation
  overhead and deterministic precompiled AOT artifacts.
- **Unpacked `oo * vv` RHF Lambda GMRES with symmetrized transpose operator**:
  Rejected because floating-point asymmetry (~1e-16) in the RHS lies in the
  exact antisymmetric nullspace and stalls GMRES.

## Invariants

- Every residual, energy coupling, Lambda-transpose, and parameter/factor VJP
  in `f12_ccsd.cpp`, `f12_ccsd_uhf.cpp`, and `f12_corrections{,_cuda}` must be
  generated from `python/generativeqc_compiler` TensorIR + `transpose_program`.
- Compiler modules must pass `python3 tools/check_compiler_structure.py` and
  run under `python3 -S` without importing runtime/PySCF/Torch/CuPy.
- No generated DF-RCCSD core or CC-F12 pair node may materialize a 4-virtual
  tensor (`virtual` rank `<= 2`; `<= 3` for `govvv` input in DF-UCCSD core).
- Public CUDA entry points must never silently report `BACKEND_CUDA` when a
  stage executes on CPU.

## Evidence

- `tests/python/test_f12_ccsd_aot_core.py`: `build_df_uccsd_core_program(2,3,5,4)`
  matches `uccsd_equations.build_program(2,3,5,4)` (`gvvvv=0`) to `<= 1.8e-15`;
  DF-UCCSD core and UHF F12b same/opposite-spin VJPs match central FD to `< 1e-8`;
  `python3 -S` standalone compiler import passes.
- `generativeqc_f12_3588_part1_tests`, `part2_triples_tests`,
  `part4_focal_tests`, `part5_c_abi_cuda_tests`, and `f12_3529_tests`: RHF/UHF
  dense spin-orbital oracle parity (`1.28e-14 Ha` on oriented H2), PySCF 2.14.0
  frozen-core oracles (`< 1e-10 Ha`), and two-step Richardson FD forces across
  RHF/UHF CCSD-F12b, `(T)`, `(T+)`, and layered focal requests.
- `cc -std=c11 -Wall -Wextra -Werror -pedantic -fsyntax-only include/generativeqc/f12.h`
  passes cleanly.

## Consequences

- Removed ~2,700 lines of hand-written C++ residual/VJP loops across
  `f12_ccsd.cpp` and `f12_ccsd_uhf.cpp`.
- Updating `python/generativeqc_compiler/cc/df_lambda.py` triggers codegen for
  both F12 CPU AOT and `df_lambda_cuda.cu`; keep edits to `df_lambda.py`
  minimal to preserve `sccache` hit rates.

## Revisit when

- Adding full CUDA device-resident DF-CCSD-F12b or CUDA `(T)`/`(T+)`
  contractions to upgrade hybrid CUDA focal stages to full GPU execution.

## References

- Issue #3588; PRs #3589, #3590, #3592, #3594, #3597.
- `docs/developer/f12.md`, `docs/reference/native_api.md`.
