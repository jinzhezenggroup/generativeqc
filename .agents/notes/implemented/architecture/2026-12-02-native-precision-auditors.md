# Native Independent Strict Precision Auditors Across CPU/CUDA, Fitted, ECP, Corrected, and HF Domains (R4.2)

- **Date:** 2026-12-02
- **Status:** Implemented
- **Tracking:** Refs #2227 R4.2

## Context

PR #3394 introduced the native suspended-recipe auditor transaction
(`generativeqc_internal_precision_seed_history_prepare_auditor_v1`), but both
`KsPreparedBatch::audit_eligible` and
`_precision_batch.py::_prepare_native_auditor` restricted admission to a narrow
all-electron CPU Direct FP64 LDA/PBE force-only lane (with D3 without ATM).
CPU fitted KS, scalar ECP, hybrids/meta-GGAs/RSH/VV10, D3+ATM/D4/r2SCAN-3c,
energy-only requests, `precision="auto"` candidates, HF (`RHF`/`UHF`), and CUDA
candidates still fell back to Python `Calculator.prepare_batch` to build their
independent strict FP64 audit batches.

## Decision

1. **Generalize native KS auditor recipe admission (`src/methods/dft_method.cpp`):**
   - Replaced the narrow CPU-Direct-LDA/PBE-only filter in
     `KsPreparedBatch::audit_eligible` with safety/ownership predicates only
     (CPU or CUDA backend, warm starts enabled, resolved Fock build, no raw
     pointer `nonlocal_grid`/hooks/provider-initialization, valid FP64/AUTO
     precision mode, energy capability, positive electron count).
   - Updated `stage_replay().prepare_auditor(...)` to:
     - move `auxiliary` atom coordinates alongside `system` coordinates when an
       explicit DF auxiliary basis is present;
     - freeze per-item `density_fitted_range_exchange` admission so range-split
       hybrids never substitute operators between candidate and auditor;
     - force strict `GENERATIVEQC_PRECISION_FP64`, clear candidate
       `application_precision_budget` and incremental Direct-JK flags, and
       propagate tightened `screening_tolerance` and `FockPrecision::Float64`
       into `resolved_fock_build`; and
     - preserve `auxiliary`, `packed_bytes`, `cold`, `streamed`, and `shell_eri`
       inputs without re-entering Python.
2. **Add native HF replay and strict FP64 auditor recipes
   (`src/methods/hf_method.{hpp,cpp}`, `src/api/c_api_warm_seed.cpp`):**
   - Implemented `HfPreparedBatch::replay_input_bytes()` and `stage_replay()`
     (with both candidate replay and strict FP64 `prepare_auditor`) for CPU and
     CUDA RHF/UHF (Direct, fitted with optional moved auxiliary, scalar ECP,
     FP64 and AUTO candidates).
   - Updated `generativeqc_internal_precision_seed_history_prepare_auditor_v1`
     to check property preservation (`ENERGY` + any candidate-supported
     properties) instead of hardcoding `GENERATIVEQC_PROPERTY_FORCES`, admitting
     both energy-only and energy+forces audits.
3. **Expand Python auditor dispatch (`python/generativeqc/_precision_batch.py`):**
   - Admitted CPU and CUDA `NativeKsDispersion` transport receipts (D3, D3+ATM,
     D4, r2SCAN-3c D4+gCP, CHG) in `_native_suspend_admitted` and
     `_prepare_native_auditor`.
   - Admitted CPU/CUDA, FP64/AUTO, energy-only/forces, and budgeted
     KS/HF/correction resource plans while enforcing both host and device
     headroom before auditor construction and keeping `_native_dft_force_eligible`
     mandatory for DFT force audits.

## Retained Compatibility Boundary

External/compatibility Python sidecar owners (`_dispersion_batch`,
`_snapshot_grid_cache`, `_stationary_cuda_execution`), non-warm batches,
unbudgeted custom resource requests, and candidate batches whose
`maximum_seed_bytes` cannot hold the replay recipe gracefully retain the
existing bounded Python `_reference()` preparation path.

## Verification

- Native C++ (`generativeqc_precision_execution_tests`,
  `generativeqc_warm_seed_snapshot_tests`): passed on both CPU and CUDA builds.
- Python CPU suites: `test_precision_batch_native_suspend.py` (covering CPU
  RHF/UHF, Direct & fitted KS with explicit moved auxiliary, scalar ECP KS,
  PBE0, PBE-D4, r2SCAN-3c, energy-only, with `Calculator.prepare_batch`
  forbidden), `test_precision_batch.py`, `test_native_precision_execution.py`,
  `test_native_precision_controls.py`, `test_precision_policy.py`, and
  `test_native_warm_seed_snapshot.py`.
- Real RTX 5090 CUDA qualification via Slurm (`srun --partition=main
  --gres=gpu:5090:1 ...`): verified CUDA Direct PBE (`fp64` forces and
  `audit_auto` energy), fitted PBE, PBE0 (`fp64` forces and `audit_auto`
  energy), r2SCAN-3c, and RHF (`audit_auto` forces) native auditors with
  `Calculator.prepare_batch` forbidden, plus `test_precision_batch_cuda.py`.
