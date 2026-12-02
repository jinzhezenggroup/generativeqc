# Native Precision Singlepoint & Cold-Batch Suspended-Recipe Auditors

- **Status**: Implemented
- **Refs**: `#2227` (`R4.3`)
- **Date**: 2026-12-02

## Context

After `#3454` (`R4.2`) generalized native independent strict FP64 auditors (`generativeqc_internal_precision_seed_history_prepare_auditor_v1`) across CPU/CUDA KS and HF, two production precision paths still reconstructed a fresh Python `Calculator(**options, precision="fp64")` via `PrecisionCalculator._reference(...)` for audits and fallback verifications:

1. **Cold prepared precision batches (`warm_start=False`)**: `candidate_replay_bytes`, `suspend_precision_seed_batch`, `KsPreparedBatch::audit_eligible`, and `HfPreparedBatch::replay_input_bytes` required `GENERATIVEQC_BATCH_ENABLE_WARM_STARTS` even when zero warm seeds needed to be captured.
2. **Audited `PrecisionCalculator.singlepoint(...)` calls**: `PrecisionCalculator.singlepoint` always passed `reference_factory=None` (defaulting to `self._reference`) instead of suspending the native candidate owner and preparing the independent strict FP64 audit/verification batches from the frozen native recipe.

## Decision

1. **Cold native recipe suspension and resume (`src/api/c_api_warm_seed.cpp`, `src/methods/dft_method.cpp`, `src/methods/hf_method.cpp`)**:
   - `candidate_replay_bytes`, `KsPreparedBatch::audit_eligible`, and `HfPreparedBatch::replay_input_bytes` no longer require `GENERATIVEQC_BATCH_ENABLE_WARM_STARTS`.
   - `suspend_precision_seed_batch` with `replay_envelope > 0` freezes the native replay/auditor recipe, collects KS transport diagnostics, destroys the candidate batch, and drops slot 0 with a zero-seed receipt (`present=0, identity_matches=0, numeric_bytes=0`) when warm starts are disabled; pure warm-seed suspension (`replay_envelope == 0`) still requires warm starts.
   - `generativeqc_internal_precision_seed_history_resume_v1` rebuilds cold batches from `replay.prepare()` while rejecting `expected_present != 0`.
   - `stage_replay().prepare_auditor` propagates the candidate's `warm` / `flags` state so cold batches stay cold on auditor execution.
2. **Unified native frozen-recipe auditor in `PreparedPrecisionBatch` and `PrecisionCalculator.singlepoint` (`python/generativeqc/_precision_seed_history.py`, `python/generativeqc/_precision_batch.py`, `python/generativeqc/precision_policy.py`)**:
   - `_native_suspend_admitted` admits both warm and cold `PreparedBatch` owners while restricting `suspend_audit` strictly to warm auditors (`owner._warm_state.enabled`).
   - `PrecisionCalculator.singlepoint` on real `Calculator` owners with audited/targeted policies executes through a single-item cold `PreparedBatch`, atomically suspends it before audit/verification (releasing candidate residency and freezing the native recipe), and—when native replay functions are available, headroom/admission checks pass, and suspension succeeds—prepares `fp64_audit` and `fp64_fallback_verification` directly via `prepare_auditor` without Python `Calculator` reconstruction, verifying native controls against `facade_controls`. When replay functions are unavailable, native admission or headroom checks decline, or recoverable suspension allocation fails (`MemoryError`/`NotImplementedError`), the reference factory falls back to `self._reference` (retaining standalone reconstruction), while protocol errors during suspension propagate. Unaudited scalar profiles (`standard`/`fast` when qualified without auditing) keep their retained scalar lifetime, and unit-test mocks (`Calculator` or instance/subclass `_reference` overrides) keep their test boundary.

## Verification

- CPU CTests (`ctest -R "warm_seed|precision"`): 9/9 passed.
- CPU Python precision suites (`test_precision_batch_native_suspend.py`, `test_precision_batch.py`, `test_precision_policy.py` `-k "not cuda"`): 363/363 passed, including cold `warm_start=False` KS/D3/r2SCAN-3c/HF batches, `singlepoint` audit and tighter fallback verification with `_reference` and `Calculator.__init__` forbidden.
- CPU regression suites (`test_ci_shard_ownership.py`, `test_production_default_compare.py`): 794/794 passed; `tools/check_native_api_contracts.py` passed (`199 c-function, 7 c-callback, 13 cpp-type, 71 cpp-operation`).
- CUDA target (`build/cuda/libgenerativeqc.so`): compiled cleanly with `sccache`; real-device CUDA tests (`test_singlepoint_and_cold_batch_native_auditor_on_cuda`) will be verified on RTX 5090 once the Slurm GPU node is free.
