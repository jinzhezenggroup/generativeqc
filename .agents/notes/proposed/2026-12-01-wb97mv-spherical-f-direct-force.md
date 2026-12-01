# Decision: Qualify spherical f-shell WB97M-V Direct forces

Status: proposed
Date: 2026-12-01

## Problem

The native prepared CUDA stationary-force selector limits strict exact Direct
profiles to d shells. A small confirmed WB97M-V case uses spherical f shells,
but widening the generic Direct limit would admit unrelated methods, AO
representations, and force policies without a matching complete-endpoint
qualification.

## Decision

Admit through-f only when the prepared context is all-electron WB97M-V RKS or
UKS, has an actual spherical basis with maximum angular momentum three, exact
Direct density fitting mode, FP64 precision, DeviceFused XC, the complete
WB97M-V RSH+VV10 model, and the existing three-iteration partition. Let the
existing native profile registry and Direct provider determine whether the
linked executable actually owns the complete endpoint. Do not add or replace
integral derivative mathematics in this change.

All other exact Direct force profiles keep their d-shell ceiling. Cartesian or
unknown representation, ECP, g shells, alternate WB97M-V coefficients,
automatic precision, fitted exchange, and host-unfused execution do not enter
the new f-shell exception.

## Rejected alternatives

- Raising the generic exact Direct ceiling to f would expand unsupported method
  and representation domains.
- Recomputing f-shell derivatives through the Python compatibility force
  scheduler would duplicate existing native integral owners and bypass native
  prepared-state ownership.
- Skipping existing def2-TZVP regressions would hide rather than qualify the
  newly admitted case.

## Invariants

- The prepared item must match an already linked native stationary profile.
- The same retained CUDA Direct owner supplies full-range and RSH derivatives;
  the existing bounded through-f shell fallback remains responsible for
  f-containing integral classes.
- The through-f one-electron derivative family and public spherical AO layout
  remain unchanged.
- Python compatibility force execution is forbidden in the focused endpoint
  test; moved replay must refresh the native force result before the owner is
  closed.

## Evidence

- Existing CUDA provider coverage includes through-f full-range and RSH shell
  derivatives, spherical/cartesian one-electron derivatives, and CPU
  derivative-source comparisons in `tests/native/test_cuda_fock_provider.cpp`.
- The focused admission probe now checks both RKS/UKS profile selection and
  refusal for non-spherical/g-shell, ECP, non-FP64, non-DeviceFused, fitted,
  altered-exchange, D4, and non-WB97M-V f-shell contexts.
- Host admission test: `tests/python/test_native_stationary_graph_inventory.py::test_prepared_admission_retains_graph_and_capacity` (fresh local run passed).
- Real CUDA complete endpoint and existing through-f provider regression remain
  pending qualification on a source-matched library under finite Slurm.

## Revisit when

Expand the exception only after a separate profile and integral-provider
inventory plus cold/warm/moved energy-force, independent reference, and
resource-lifetime qualification demonstrate the wider domain.
