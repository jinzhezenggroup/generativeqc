# Decision: Execute r2SCAN-3c D4+gCP composite batches natively

Status: implemented
Date: 2026-12-02

## Problem

`R2SCAN3CCorrectionBatch.execute` in `python/generativeqc/dispersion.py` executed
D4 natively via `D4CorrectionBatch`, then looped over each system in Python to
call `_evaluate_gcp_result` and summed D4 and gCP energies and gradients in Python.
This left a live Python composition loop on both standalone `R2SCAN3CCorrectionBatch`
and compatibility callers in `batch.py` and `_named_ks.py`.

## Decision

Expose a private composite batch transaction
`generativeqc_r2scan3c_correction_batch_execute_v1` in `src/api/c_api_d4.cpp`
(declared in `src/api/ks_dispersion.hpp`) operating on an r2SCAN-3c prepared
`generativeqc_d4_batch*`. The native entry point evaluates the ragged D4 batch
once, evaluates canonical r2SCAN-3c gCP for each valid system in C++, checks
finiteness, sums energies and requested gradients natively with per-item failure
isolation, and rejects non-r2SCAN-3c D4 batches with `NOT_IMPLEMENTED`.
`R2SCAN3CCorrectionBatch` now requires this symbol on the D4 batch's loaded
library (failing closed without a Python loop fallback) and marshals one native
batch call per `execute`.

## Rejected alternatives

- Keeping the per-item Python gCP loop and Python E/F addition: retains Python
  production composition under #2227 R6.3.
- Introducing a duplicate D4 owner handle solely for composite batches: the
  existing `generativeqc_d4_batch` already owns the prepared ragged coordinates,
  atomic numbers, total charges, and backend/device resources; verifying
  `D4EEQProfile::r2scan3c` avoids duplicating handle lifecycle and memory accounting.

## Invariants

- Standalone `evaluate_r2scan3c_gcp` and `D4CorrectionBatch` APIs remain unchanged.
- Per-item failure isolation is preserved: coincident atoms or malformed input
  in one item produce `NaN` energy without mutating combined gradient buffers,
  while healthy peers publish exact D4+gCP sums.
- Non-r2SCAN-3c prepared D4 batches are rejected with `GENERATIVEQC_STATUS_NOT_IMPLEMENTED`.
- `R2SCAN3CCorrectionBatch` never invokes `_evaluate_gcp_result` or performs
  energy/gradient summation in Python.

## Evidence

- Native C++ tests in `tests/native/test_d4_production.cpp` (`r2scan3c_composite_batch_c_api`)
  executed on both CPU and RTX 5090 CUDA.
- Python tests in `tests/python/test_r2scan3c_execution.py` and
  `tests/python/test_r2scan3c_cpu_composition.py` verifying zero Python gCP loop
  calls, ragged partial replay, energy-only vs gradient modes, and failure isolation.

## Revisit when

Standalone `R2SCAN3CCorrectionBatch` needs resident GPU gCP batching with its
own shared device resource ledger alongside CUDA D4.

## References

- #2227 R6.3; `src/api/c_api_d4.cpp`; `src/api/ks_dispersion.hpp`;
  `python/generativeqc/dispersion.py`; `tests/native/test_d4_production.cpp`;
  `tests/python/test_r2scan3c_execution.py`.
