# Decision: Close R6.2 prepared lifetime ownership and admit CUDA `precision="auto"` native named dispersion (R6.3)

Status: implemented
Date: 2026-12-03

## Problem
After PR #3431 (R1.2) and PR #3467 (R1.3/R1.4/R6.5) retired both CPU and CUDA
Python stationary compatibility force controllers from public `PreparedBatch.execute`,
two closely related runtime-retirement items remained in #2227:

1. **R6.2 (prepared snapshot/grid/AO/nonlocal lifetime):** Confirm that no live
   public production runtime path constructs Python `SnapshotGridCache`,
   `_resident_ao_maps`, `_ResidentNonlocalForceOwner`, or
   `PreparedStationaryCudaExecution`, and record the precise boundary for the
   retained private diagnostic/qualification hooks.
2. **R6.3 (CUDA `precision="auto"` dispersion composition):** Unbudgeted CUDA
   `precision="auto"` dispersion methods (`pbe-d3(bj)-rks`, `pbe0-d3(bj)-rks`,
   `b3lyp-d3(bj)-rks`, `pbe-d4(bj-eeq-atm)-uks`, `pbe0-d4(bj-eeq-atm)-rks`,
   `b3lyp-d4(bj-eeq-atm)-rks`, `r2scan-3c`, `r2scan-3c-uks`,
   `r2scan-d4(bj-eeq-atm)-rks`) were blocked from selecting the native named KS
   program by two `PRECISION_FP64`-only gates (`python/generativeqc/batch.py`
   and `src/methods/dft_method.cpp`), causing `PreparedBatch` to spawn separate
   Python-orchestrated `D3CorrectionBatch` / `D4CorrectionBatch` /
   `R2SCAN3CCorrectionBatch` instances instead of using the unified native
   `NativeKsDispersion` owner.

## Decision
1. **R6.3 native CUDA `precision="auto"` dispersion:**
   - Admit `GENERATIVEQC_PRECISION_AUTO` on `GENERATIVEQC_BACKEND_CUDA` for
     named dispersion programs in `src/methods/dft_method.cpp`. Additive
     D3/D4/gCP corrections always evaluate in strict FP64; CUDA
     `precision="auto"` governs only the electronic SCF preconvergence path and
     preserves strict FP64 physical closure. CPU `precision="auto"` remains
     fail-closed.
   - Allow unbudgeted CUDA `precision="auto"` batches in
     `python/generativeqc/batch.py` to select the catalog-backed native KS
     program (`select_named_program`) and bind `NativeKsDispersion`, eliminating
     the separate Python correction batch on those routes.
2. **R6.2 prepared lifetime closure:**
   - Public `PreparedBatch.execute` on both CPU and CUDA now relies exclusively
     on generation-bound native prepared storage for grids, AO data, nonlocal
     state, and dispersion.
   - `_public_dft_cuda_force` (mirroring `_public_dft_cpu_force` from #3431) is
     retained solely as an explicit private diagnostic/qualification hook for
     offline `tools/dft_mp_v1/qualify_capacity.py` and
     `tools/cuda_schedule_trials.py` harnesses, and is never invoked by public
     `PreparedBatch.execute`.

## Rejected alternatives
- **Deleting `_public_dft_cuda_force` and `_snapshot_grid_cache.py` outright:**
  Rejected because offline qualification and schedule-tuning tools
  (`tools/dft_mp_v1/qualify_capacity.py`, `tools/cuda_schedule_trials.py`, and
  their regression tests) explicitly inspect or invoke those private harnesses,
  consistent with the #2227 goal of retaining explicit compiler/tuning/oracle
  harnesses while retiring live production controllers.
- **Evaluating dispersion in reduced precision under `precision="auto"`:**
  Rejected because D3/D4/gCP evaluation is negligible relative to SCF and must
  preserve exact strict-FP64 energy and gradient semantics.

## Invariants
- Public `PreparedBatch.execute` never constructs `SnapshotGridCache`,
  `PreparedStationaryCudaExecution`, `_resident_ao_maps`, or
  `_ResidentNonlocalForceOwner`, and never calls `_public_dft_cpu_force` or
  `_public_dft_cuda_force`.
- Named D3/D4/gCP dispersion inside `DftMethod` always evaluates in strict FP64
  regardless of CUDA `precision="auto"` electronic SCF preconvergence.
- CPU `precision="auto"` continues to fail closed.

## Evidence
- `tests/python/test_cuda_auto_dispersion_and_lifetime.py` (CPU + real Slurm
  NVIDIA GeForce RTX 5090 on `n4`):
  - All 9 CUDA `precision="auto"` dispersion methods (`pbe-d3(bj)-rks`,
    `pbe0-d3(bj)-rks`, `b3lyp-d3(bj)-rks`, `pbe-d4(bj-eeq-atm)-uks`,
    `pbe0-d4(bj-eeq-atm)-rks`, `b3lyp-d4(bj-eeq-atm)-rks`, `r2scan-3c`,
    `r2scan-3c-uks`, `r2scan-d4(bj-eeq-atm)-rks`) bind `NativeKsDispersion`
    (`_dispersion_batch is None`, `_snapshot_grid_cache is None`,
    `_stationary_cuda_execution is None`) and match strict FP64 on both cold and
    moved geometries (`|dE| <= 1.42e-13 Ha`, `|dF| <= 3.86e-10 Ha/Bohr`,
    `|dDispE| = 0.0`, `|dDispG| = 0.0`).
  - Public CPU E/F batches (`pbe-rks`, `pbe-d3(bj)-rks`, `r2scan-3c`) never
    invoke Python compatibility force or snapshot-grid cache hooks across cold
    and moved geometries.

## Consequences
- Unbudgeted CUDA `precision="auto"` dispersion methods share the exact same
  native named KS preparation and dispersion lifecycle as strict FP64.
- R6.2 and the CUDA `precision="auto"` dispersion remainder of R6.3 are closed.

## Revisit when
- If the offline `dft_mp_v1` / `cuda_schedule_trials` qualification harnesses
  are migrated away from `_public_dft_cuda_force`, the private diagnostic method
  and `_snapshot_grid_cache.py` can be deleted in a dedicated cleanup PR.

## References
- Tracking issue: #2227 (R6.2, R6.3)
- Prior PRs: #3431 (R1.2), #3448 (R6.3 `R2SCAN3CCorrectionBatch`), #3462 (R2.2/R6.3 intrinsic PBE-D4), #3467 (R1.3/R1.4/R6.5 CUDA stationary force controller retirement)
