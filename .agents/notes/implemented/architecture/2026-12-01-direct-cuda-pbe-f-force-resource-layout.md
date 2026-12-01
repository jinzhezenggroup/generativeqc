# Decision: Carry AO layout in Direct CUDA PBE f-shell force capacity

Status: implemented
Date: 2026-12-01

## Problem

The native through-f PBE-RKS force binding needs spherical AO layout. The
legacy capacity wire only carries extents, which do not prove layout. The
shared host-budgeted endpoint independently rejected f shells even when the
force binding itself could select the linked owner.

## Decision

Reuse the linked Direct first-derivative source and PBE stationary profile;
the shell contraction does not depend on the semilocal XC weight. Do not
raise the generic Direct angular limit. Provide a native capacity query
carrying representation and element numbers.
The planner uses this query for the layout-bound Direct PBE case. Host lease
preflight provides the representation from the actual system to the same
binding. Retain the existing force arena, host AO-map/output accounting and
serialized rebind lifetime. Recheck the planner's device receipt against the
prepared item before applying the per-item force cap.

## Invariants

- Unknown representation does not imply spherical. Neither a size quote nor a
  host lease replaces the prepared item's scientific admission or final token.
- The extension is only for all-electron spherical strict-FP64 Direct PBE-RKS
  E/F under the existing grid and force binding. It does not qualify new
  energy-only, fitted, hybrid, unrestricted, Cartesian or ECP host leases.
- Missing layout-aware quoting does not cause a retry against a shape-only
  query. Compatibility outside selected host E/F remains separate.

## Evidence

- `tests/python/test_native_cuda_force_resources.py` exercises layout, elements,
  and refusal without shape-only retry.
- `tests/python/test_native_pbe_f_stationary_cuda.py` guards against Python
  force assembly and compares cold, warm and displaced native endpoints
  with independent PySCF moving-grid derivatives. Slurm job 2428 exercised
  this evidence on the prior integrated source tree `02399bf7`.
- `tests/python/test_native_direct_cuda_ks_host_pool.py` covers the native
  shared pool at its exact modeled cap, rejection one byte below it with no
  device allocation, and cold/warm/displaced parity with the unpooled route.
  This is a modeled-capacity check, not measured allocator memory.

## References

#2227 (R1/R2); `src/api/ks_cuda_host_budget.hpp`; `src/methods/dft_method.cpp`.
