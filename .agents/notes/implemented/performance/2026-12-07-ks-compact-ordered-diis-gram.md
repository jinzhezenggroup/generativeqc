# Decision: Widen Staged Ordered Incremental DIIS Gram to Compact KS Bases (>= 32 AOs)

Status: implemented
Date: 2026-12-07

## Problem

In `src/dft/cuda_ks_diis_policy.hpp` and `src/scf/cuda/scf_diis_kernels.cu`, automatic ordered incremental DIIS Gram caching (`pending_ordered_ring_gram` + `update_diis_kernel<false, true, false, true>` with 256 threads) was gated at `aos >= 512`. Below 512 AOs, KS fell back to single-warp (`32` threads on 1 SM) full-history Gram recomputation inside `update_diis_kernel`. On `C6H12O/rxn5941:9` (`nbf = 122`, `vector_size = 14,884`) on RTX 5090, `update_diis_kernel` consumed `38.0 ms` across 14 SCF iterations (`2.71 ms` per call) while caching the `8 x 8` Gram matrix requires only `512` bytes.

## Decision

Lowered the KS automatic admission threshold in `cuda_ks_incremental_diis_gram_requested` and the staged wide-CTA dispatch threshold in `launch_update_diis_cached_gram` from `512` AOs to `32` AOs (`vector_size >= 1024`).

## Rejected alternatives

- **Using the cooperative reassociated dot reducer by default**: rejected because `pending_ordered_ring_gram` preserves bit-exact scalar FP64 left-to-right dot order (`generated::ordered_history_dot`) while already eliminating >90% of DIIS time.

## Invariants

- Bit-identical DIIS coefficients, effective Fock matrix, history ring state, and retirement behavior compared to serial `update_diis_kernel` (verified by `std::memcmp` in `tests/native/test_cuda_diis_cached_gram.cpp`).
- Explicit `GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM=0` rollback and `GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM_REDUCTION` overrides keep their existing behavior.
- Public resource reservations (`generativeqc_resource_ks_cuda_v1`) charge the exact `8 * history * history` bytes for `aos >= 32` (tested in `tests/python/test_ks_point_batch_resources.py`).

## Evidence

- `tests/python/test_ks_point_batch_resources.py`: verifies exact `8 * history * history` reservation for `aos >= 32` and serial retention for `aos < 32`.
- `tests/native/test_cuda_diis_cached_gram.cpp`: bit-identity (`std::memcmp`) against legacy `launch_update_diis_kernel` across wraparound, reset, and dependent-history retirement.
- Source-matched cold alternating RTX 5090 benchmark vs `origin/master` recorded in the PR body.

## Consequences

- Reduces DIIS update time by ~10x (`38 ms -> ~3 ms` on `nbf = 122`) at a cost of `512 B` of device memory (`history = 8`), with zero numerical drift.

## Revisit when

- If a future tiny-basis (`aos < 32`) batched KS path requires further DIIS optimization.

## References

- `src/dft/cuda_ks_diis_policy.hpp`
- `src/scf/cuda/scf_diis_kernels.cu`
- `tests/python/test_ks_point_batch_resources.py`
- `tests/native/test_cuda_diis_cached_gram.cpp`
