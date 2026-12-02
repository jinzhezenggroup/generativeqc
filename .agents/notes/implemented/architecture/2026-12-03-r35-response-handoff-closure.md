# Decision: Close R3.5 supported response and derivative handoff across Python, SDK, and native CLI

Status: implemented
Date: 2026-12-03

## Problem
Tracking issue #2227 item **R3.5** requires verifying that all supported public
response, HVP, and Hessian production paths across Python API, installed C/C++
SDK, and native CLI dispatch to generation-bound native owners with shared
resource budgets, true physical residual acceptance, symmetry/source-closure
guarantees, cold/warm/moved lifecycle checks, and fail-closed capacity refusal,
and that every remaining Python response path is either retired or explicitly
classified.

## Decision
1. **Retire dead `python/generativeqc/hessian_cli.py`:**
   - The native CLI (`src/cli/hessian.cpp`, `src/cli/saddle.cpp`,
     `src/cli/resources.cpp`) executes both CPU and CUDA Hessian/HVP directly
     in C++/CUDA without spawning Python subprocesses (`PATH=/nonexistent`,
     `PYTHONHOME=/nonexistent`, `PYTHONPATH=/nonexistent`).
   - `python/generativeqc/hessian_cli.py` had zero references across `src/`,
     `python/`, `tests/`, and `docs/` and is deleted.
2. **Fix stale CLI error assertion in `tests/python/test_wb97mv_hessian_cli_cuda.py`:**
   - Align `test_auto_scf_hessian_rejects_unqualified_model` with the current
     CLI refusal message (`AUTO-qualified electronic method and provider`).
3. **Classify all supported public second-order and response paths:**
   - **CUDA second-order (`Calculator.hessian` / `Calculator.hessian_vector_product` / CLI `hessian`/`hvp`):**
     Routes exclusively to `_native_hessian.run_native_cuda` (`generativeqc_ks_hessian_cuda_v2`)
     and `src/cli/hessian.cpp`. Covers canonical LDA/PBE/PBE0/B3LYP/wB97M-V/r2SCAN/r2SCAN+rVV10/r2SCAN-3c/range-PBE/split-hybrid/PBE-D4,
     Direct & DF, RKS & UKS, scalar ECP, FP64 and qualified `precision="auto"`,
     `response_cache_precision="fp32-proposal"`, and shared `ResourceBudget`
     (with native overlapped device capacity from #3447). Never invokes
     `composite_rks_hessian` or `rks_hessian`.
   - **CPU native second-order (`Calculator.hessian` / `Calculator.hessian_vector_product` / `Calculator.hessian_vector_products` / CLI `hessian`/`hvp`/`saddle`):**
     Routes exclusively to `_native_cpu_hessian.run_native_cpu` (`generativeqc_ks_hessian_cpu_*_v1`,
     `generativeqc_ks_hvp_cpu_batch_v1`) and `src/cli/hessian.cpp`. Covers canonical
     LDA/PBE RKS/UKS (scalar, recycled 2..4, sequential, single & batched HVP
     panels), PBE0 RKS/UKS, B3LYP RKS/UKS (including scalar ECP), bare and named
     D3(BJ) via linked native AOT `generativeqc_d3_second_order_hvp_v1` (#3449),
     and compiled user XC (`response_order == 2`). Legacy Python `rks_hessian`
     fallback was retired from `Calculator` in #3469.
   - **Correlated response (MP2/UMP2/RCCSD/RCCSD(T)/UCCSD(T)/DF-RCCSD(T)/CBS):**
     Owned natively per R3.4 (`src/methods/*_method.cpp`, `src/methods/df_ccsdt_force.cu`,
     `src/api/c_api_cbs.cpp`).
   - **Explicit bounded compatibility/specialized Python exceptions (intentionally retained):**
     1. CPU `composite_rks_hessian` (`Calculator._composite_rks_second_order` on
        `device="cpu"` only): bounded CPU-only compatibility path for CPU
        `wb97m-v` (whose native AOT second-order owner is CUDA-only) and
        non-canonical custom full-range hybrids outside the linked AOT catalog.
        Explicitly forbidden on CUDA (`calculator.py:4280`).
     2. Explicit opt-in CPU `Calculator.stable_singlepoint` (`_spin_root_workflow.py`):
        explicit stability certification workflow reusing native SCF, J/K, XC,
        and shared coupled response actions.

## Rejected alternatives
- **Adding a native CPU AOT `wb97m-v` Hessian before closing R3.5:**
  Out of scope per #2227 ("Close only after live supported controllers are
  retired or explicitly classified, not universal Hessian support").

## Invariants
- Public CUDA Hessian/HVP never falls back to Python or runtime JIT compilation.
- Public CPU canonical LDA/PBE/PBE0/B3LYP/D3(BJ) Hessian/HVP never falls back
  to `rks_hessian.py` or runtime D3 codegen.
- Native CLI `hessian`/`hvp`/`saddle` executes without Python (`PYTHONHOME=/nonexistent`).
- Shared `ResourceBudget` enforces exact/1-byte-short capacity admission before
  response execution and publishes nothing on failure.

## Evidence
- **CPU (`n3`, `bb066dfaf`, `sccache 0.16.0`):**
  - `test_native_cpu_hessian.py`, `test_native_cpu_semilocal_hessian.py`,
    `test_d3_public_second_order.py`, `test_rks_hessian_production_owner.py`,
    `test_response_production_owner.py`, `test_native_response_recycled_sequence.py`:
    **110 passed, 11 skipped, 0 failed**.
  - `test_native_hessian_frontend.py`, `test_rks_hessian_production_owner.py`,
    `test_response_production_owner.py` (after retiring `hessian_cli.py`):
    **125 passed, 0 failed**.
- **Real Slurm NVIDIA GeForce RTX 5090 (`n4`, complete factorized orbital-f/auxiliary-g Hessian AOT build):**
  - `test_semilocal_cartesian_hessian_cuda.py` (7/7), `test_wb97mv_hessian_cli_cuda.py`
    focused CLI + Python + `ResourceBudget` + `AUTO` SCF + `r2scan-3c` +
    `wb97m-v` Direct/DF/ECP/UKS + `fp32-proposal` audit: **60 passed, 0 failed**
    (note: budgeted intrinsic `pbe-d4-rks` CUDA `NativeKsDispersion` receipt
    fix is covered by open PR #3462).

## Consequences
- Every supported CPU and CUDA response/HVP/Hessian path is now natively owned,
  verified on real hardware, and cross-frontend consistent across Python, C/C++
  SDK (#3471), and native CLI.
- R3.5 is complete once this PR merges.

## Revisit when
- If native CPU `wb97m-v` second-order AOT is later implemented as feature work,
  retire the CPU `composite_rks_hessian` `wb97m-v` compatibility branch.

## References
- Tracking issues: #2227 (R3.5), #932, #933
- Prior PRs: #3436 (R3.2), #3437 (R3.3), #3447 (R2.6), #3449 (R3.3/R6.5 linked AOT D3), #3455 (R3.2), #3469 (R3.3 retire `rks_hessian` fallback), #3471 (R5.4 installed SDK/CLI/Python parity)
