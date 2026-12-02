# Native Block-Arnoldi and Caller-Owned Recycled Response Controllers (R3.2)

- **Date:** 2026-12-02
- **Status:** Implemented
- **Tracking:** Refs #2227 R3.2

## Context

PR #3436 moved automatic call-local CPU recycled multi-RHS scheduling (`recycle=None`)
into `generativeqc_response_recycled_sequence_solve_v1`, but two CPU host multi-RHS
controllers still ran in Python inside `python/generativeqc/response_solver.py`:

1. `strategy="blocked"` (`_block_solve`, lines 1464–1700), including block-Arnoldi
   basis construction, thin-QR/SVD range factorization, small least-squares solves,
   and true-residual acceptance; and
2. `strategy="recycled"` with a caller-supplied host `KrylovRecycleSpace` (`recycle`
   non-None, lines 1843–1939), which still looped through Python `solve()`.

## Decision

1. **Native Block-Arnoldi Controller (`src/response/block_gmres.hpp`, `src/api/c_api_response.cpp`):**
   - Implemented `prepare_block_gmres` and `solve_block_gmres`, exposed via
     `generativeqc_response_block_workspace_v1` and
     `generativeqc_response_block_solve_v1`.
   - Uses a self-contained, scale-safe one-sided Jacobi thin SVD (`compute_thin_svd`)
     for both thin-QR range factorization and projected least squares
     (`rcond = eps * max(m, n) * sigma_0`), avoiding LAPACK/BLAS provider drift and
     handling indefinite, rank-deficient, subnormal (`1e-200`), and huge (`1e200`)
     inputs without underflow or overflow.
   - Reuses the last exact true-residual checkpoint on exit without duplicate
     operator applications and enforces allocation-free `WORKSPACE_LIMIT` refusal
     before calling physics callbacks.
   - Shares one contiguous basis buffer across column publications to avoid
     duplicating `N x q` basis storage per RHS.
2. **Caller-Owned Host Recycle Sequence (`src/response/recycled_sequence.hpp`, `src/api/response_recycle_internal.hpp`, `src/api/c_api_response.cpp`):**
   - Generalized `prepare_recycled_response_sequence` and
     `solve_recycled_response_sequence` to accept an optional borrowed
     `ResponseRecycleSpace*` handle (`generativeqc_response_recycled_sequence_solve_v2`),
     validating `expected_generation` and dimension up front, charging existing
     retained recycle bytes in `rank_workspace_bytes`, updating the caller handle
     in place on each converged solve, and returning `final_recycle_generation`.
   - Synchronized Python `KrylovRecycleSpace.generation` in a `finally` block so
     prefix updates remain consistent even if a later callback fails.
3. **Retained Boundaries:**
   - Explicit resident/device vector engines (`_krylov_engine` / CUDA resident
     CPKS), `solution_consumers`, general non-diagonal preconditioners,
     non-FP64/unaligned/transported-Python-vector compatibility inputs, and older
     native libraries retain their existing bounded compatibility paths.

## Verification

- C++ SDK & GMRES suites (`generativeqc_response_sdk_tests`,
  `generativeqc_native_gmres_tests`) including new `recycled_sequence_v2_contract`
  and `block_solve_contract` gates (exact nonsymmetric solutions, stale-generation
  refusal, 1-byte-below workspace refusal, preconditioned block rejection).
- Python response suites (`test_response_krylov.py`,
  `test_native_response_recycled_sequence.py`, `test_native_response_sequence.py`,
  `test_native_response_solver.py`, `test_native_response_recycle.py`,
  `test_response_cpks.py`, `test_response_native_rks.py`,
  `test_response_production_owner.py`) with Python `solve` and `_block_solve`
  forbidden on admitted host paths.
- `tools/check_native_api_contracts.py` manifest and symbol reference checks.
