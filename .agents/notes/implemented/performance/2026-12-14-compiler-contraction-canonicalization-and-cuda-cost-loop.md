# Decision: Closed-Loop Compiler Optimization (Contraction Canonicalization, StaticCudaCost Screening, ProgramIR DCE, and IR-Level Auditing)

Status: implemented
Date: 2026-12-14

## Problem

An audit of GenerativeQC's compiler and static-analysis stack identified four
structural gaps where compiler analyses were built cleanly but not closed into
production optimization and tuning loops:

1. **Open-loop CUDA cost modeling**: `common.cuda_cost_model.static_cuda_cost`
   was tested in isolation while `integral/tuning`, `integral/df_tuning`,
   `tensor/cuda_tune`, and `tensor/affine_passes` either duplicated partial SM
   occupancy arithmetic (missing `maximum_registers_per_thread` and
   `shared_memory_per_block_optin` caps) or omitted pre/post-compile PTXAS
   occupancy and spill screening.
2. **Untapped algebraic sharing in TensorIR**: `tensor.optimize` only performed
   syntactic hash CSE (`exact_cse`) after `algebraic_canonicalization`, missing
   duplicate contractions that differed only by pure transpose views, declared
   `TensorSpec.symmetries`, exact binary operand commutativity, or liftable
   rational scalar coefficients.
3. **Unwired `ProgramIR` cleanup on DFT/XC paths**: `common.program_optimize`
   had `effect_aware_gvn` without `effect_aware_dce`, and neither
   `xc/program_ir.py` nor `dft/xc_program.py` ran `cleanup_program_ir` with
   explicit purity contracts.
4. **Regex-only native complexity auditing**: `tools/audit_native_complexity.py`
   only scanned C++ loop syntax with regular expressions, rather than surfacing
   exact compiler IR contraction and elimination diagnostics.

## Decision

1. **Close the CUDA `StaticCudaCost` + PTXAS loop**:
   - Delegate `integral/tuning/resources.py:estimate_kernel_occupancy` to
     `static_cuda_cost`, removing duplicate SM occupancy math.
   - Attach `static_cost` payloads and fail closed on zero SM residency
     (`resident_blocks_per_sm_upper_bound == 0`) in `integral/tuning/driver.py`
     and `integral/df_tuning/batch.py`.
   - Use target-aware `static_cuda_cost` inside `tensor/cuda_tune.py` for
     pre-compile shortlisting (`_static_compile_shortlist`) and post-compile
     PTXAS verification (`_compiled_cuda_cost`, failing closed on zero
     residency or `spill_bytes > 0`).
   - Wire `AffineTargetConfig.for_cuda_target(target)` and `static_cuda_cost`
     register-residency clamping into `tensor/affine_passes.py`.
2. **Add demand-driven, GEMM-preserving `contraction_canonicalization` to `tensor/optimize.py`**:
   - Eliminate symmetry-identity transposes (`(axes, +1)` in the bounded BFS
     closure of declared `TensorSpec.symmetries`, `rank <= 8`, `|G| <= 64`,
     fail-closed on contradictory signs).
   - Fold multi-einsum-consumer pure transposes (`>= 2` einsum consumers) ONLY
     when doing so preserves packed-GEMM eligibility for every packed-GEMM
     consumer.
   - Canonicalize `einsum` nodes modulo unwrapped transpose operands, declared
     operand symmetries (never inferred from shape), exact binary commutativity,
     and liftable nonzero rational coefficients into `add`/`einsum`/linear-view
     consumers — ONLY for multi-member (`>= 2`) equivalence classes, leaving
     singleton contractions untouched.
   - When selecting a canonical representative for an equivalence class, prefer
     directly GEMM-packable label orders (`_is_packed_gemm_labels`) and never
     degrade a packed-GEMM einsum into a non-packed scalar contraction.
   - Re-run `contraction_canonicalization` immediately before post-reassociation
     exact value numbering.
3. **Add `effect_aware_dce` to `common/program_optimize.py` and wire DFT/XC purity contracts**:
   - Run `_eliminate_dead_calls` after `effect_aware_gvn` in `cleanup_program_ir`
     to remove unused pure `CallStmt` nodes whose outputs are unreferenced.
   - Declare `FIXED_DENSITY_XC_EFFECTS` / `cleanup_fixed_density_tile_program` in
     `xc/program_ir.py` and `NATIVE_KS_XC_EFFECTS` in `dft/xc_program.py`,
     running `cleanup_program_ir` in `select_native_ks_xc_region_program`.
4. **Promote IR-level auditing and freeze C++ regex heuristics**:
   - Add `audit_tensor_ir_contractions()` and `--include-tensor-ir` to
     `tools/audit_native_complexity.py` and codify the IR-first static-analysis
     boundary in `docs/maintainer/source_work_audit.md`.

## Rejected alternatives

- **Unconditional canonicalization of singleton `einsum`s**: Swapping operand
  order `(A, B) -> (B, A)` or folding single-consumer non-symmetric transposes
  on unique contractions gained zero sharing while breaking downstream
  `cuda_layout` packing elimination, `direct-swap-NT` GEMM layout contracts,
  and `plan_materializations` schedules (24 test failures before switching to
  demand-driven `>= 2`-member equivalence classes).
- **Ignoring packed-GEMM layout during post-packing `optimize()`**:
  `cc/df_gemm.py:pack_df_contractions` intentionally inserts packing transposes
  and then calls `optimize()`. Unfolding those transposes or canonicalizing
  packed GEMMs into `N+M` output order degraded 22 GEMMs in `audit_core` into
  scalar loops and dropped `staged_core` packed GEMMs from `120` to `91`.
  Adding `_is_packed_gemm_labels` protection and GEMM-preferring representative
  selection eliminated `-29` (`staged_core`) and `-23` (`audit_core`) einsums
  while increasing GEMM coverage (`74.1% -> 74.4%` and `87.5% -> 87.9%`) and
  reducing both GEMM and scalar loop counts.
- **Collapsing 1-operand `add(x, coefficients=(1,)) -> x` or folding `add(x, x)`
  in `algebraic_canonicalization` / `exact_cse`**: Violates IEEE signed-zero
  semantics (`+0.0 + 1.0 * (-0.0) == +0.0 != -0.0`) and `exact_cse` logical-hash
  invariants. Left untouched.
- **Expanding C++ regex complexity scanning**: Lexical loop counting cannot
  distinguish semantic work reductions, BLAS lowering, or register spills; new
  diagnostics belong in TensorIR, ProgramIR, `StaticCudaCost`, and runtime
  semantic counters.

## Invariants

- TensorIR `einsum` dummy integer labels must always be normalized by first
  occurrence across `labels` (`0, 1, 2, ...`), never output-first.
- `contraction_canonicalization` must never infer tensor symmetry from shape
  equality, mutate nodes carrying `precision_execution` contracts, or degrade a
  `_is_packed_gemm` einsum into a non-packed scalar loop.
- `StaticCudaCost` remains a compile-time/pre-compile screening bound (fail-closed
  on zero SM residency or register spills in `cuda_tune`), never a standalone
  runtime or speedup claim; real-device qualification remains required for
  promotion.
- `effect_aware_dce` may only remove `CallStmt` nodes whose callee is explicitly
  declared `EffectKind.PURE` and whose defined variables have zero live uses.

## Evidence

- Exact TensorIR semantic work counts (`benchmarks/results/compiler-closed-loop-20261214/evidence.json.xz`):
  **59** duplicate contractions eliminated across 6 canonical programs (`rccsd`
  `50->48`, `lambda_primal` `120->108`, `lambda_residual_vjp` `198->189`,
  `lambda_residual_jvp` `212->193`, `df_lambda_transpose` `165->155`, `uccsd`
  `250->243`), translating to **-205** compiled CUDA `<<<` kernel launches
  (`generated_rccsd_cuda.cu` `-80`, `generated_df_lambda_cuda.cu` `-101`,
  `generated_uccsd_cuda.cu` `-24`).
- Real hardware verification:
  - Native CPU suite: `151 passed, 0 failed` (`test_program_ir_xc`,
    `test_rccsd_public`, `test_cc_lambda`, `test_cc_complete_gradient`,
    `test_uccsd_public`, `test_cpu_df_rccsdt`).
  - Real RTX 5090 (`sm_120`) CUDA suite: `31 passed, 0 failed, 0 skipped`
    (`test_cc_cuda`, `test_cc_lambda_cuda`, `test_df_lambda_resident_cuda`) plus
    real-hardware `tune_cuda` PTXAS screening (`benchmarks/results/compiler-closed-loop-20261214/evidence.json.xz`).
  - Matched baseline (`origin/master` `8ef145b367`) vs candidate complete-endpoint
    benchmarks (`benchmarks/results/compiler-closed-loop-20261214/`):
    - RTX 5090 (`SLURM_JOB_ID=13798`): CC `iteration_seconds` improved by
      `-19.30%` (RCCSD), `-11.34%` (DF-CCSD(T)), and `-4.83%` (UCCSD); complete
      endpoints `-0.37%`, `+0.09%`, `-0.05%` (within `5.0%` budget; `E_diff <= 1.42e-14`,
      `F_diff <= 6.63e-15`).
    - CPU: complete endpoints `-0.27%`, `+3.38%`, `+0.21%` (within `5.0%` budget;
      `E_diff = 0.0`, `F_diff <= 1.07e-14`).

## Consequences

- `tensor.optimize` pass manager version bumped to `5` (`contraction_canonicalization`
  in `PASSES`) and `common.program_optimize` cleanup version bumped to `2`
  (`effect_aware_dce`), cleanly invalidating cached lowered artifacts.
- `manifests/maintenance/compiler_optimization_ledger.json` truthfully promotes
  `multi-output-fusion` for `CCSD(T)` (`cpu` and `cuda`) to
  `benchmark-qualified` with `max_regression_percent: 5.0` and retained evidence.

## Revisit when

- Larger multi-tenant/alkane DF-CCSD(T) GPU workloads or a general multi-output
  DF contraction scheduler motivate sharing across non-identical output
  transposes (`transpose(rep)` insertion under explicit arena-budget accounting).
- `tensor/cuda_tune.py` adds multi-kernel launch-budget or tensor-core
  instruction-throughput models beyond SM register/shared-memory occupancy bounds.

## References

- `benchmarks/results/compiler-closed-loop-20261214/README.md`
- `manifests/maintenance/compiler_optimization_ledger.json`
- `docs/maintainer/source_work_audit.md`
