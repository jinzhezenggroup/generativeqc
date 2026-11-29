# Decision: Shared leases for Direct CPU KS batches

Status: implemented
Date: 2026-11-29

## Problem

Prepared batches could share modeled host capacity for CPU DF-J, named CPU
Hessian workspaces, and selected CUDA paths, but not ordinary Direct CPU KS
energy/force plans. Reusing the Hessian reservation would conflate unrelated
workspaces and could claim derivative bytes that the Direct SCF inventory did
not reserve.

## Decision

Add a private named-KS preparation bridge for strict-FP64, all-electron Direct
CPU LDA/PBE RKS/UKS. Native admission recomputes each system's capacity with the
shared `CpuKsHostFleetResources` inventory, reserves retained bytes plus the
largest preparation/replay workspace through `HostResourceLease`, and holds
the ledger's workspace lock during setup and replay. Hessian capacity remains
separate. Force requests are admitted only when the prepared plan reports
analytic force support for every item; the admitted property mask prevents an
energy-only lease from being upgraded on replay.

The native identity allowlist is authoritative, not a display label or carrier
method. Some catalog entries such as `libxc:pbe` alias the canonical PBE graph
identity, so admission qualifies the identity and spin rather than requiring
the selected catalog entry to be the canonical pointer. Python rejects a
missing private bridge instead of falling back to an unleased preparation.

## Rejected alternatives

- Do not borrow the CPU Hessian derivative reservation for Direct SCF: the
  primal and analytic-force workspaces have distinct inventories.
- Do not admit based on method display names or transport carriers: they do
  not prove a catalog-bound LDA/PBE graph.
- Do not route an admitted force through the Python compatibility consumer or
  promote an energy-only lease to force execution.

## Invariants

- The local resource-plan host cap and shared ledger cap are both enforced
  before the prepared owner is returned; failed setup releases any reservation.
- Live owners add retained bytes and share the maximum workspace under the
  ledger's serialization lock.
- Fitted/packed ERIs, ECPs, hybrids/range exchange, nonlocal/dispersion
  corrections, preliminary guesses, incremental Direct J/K, and missing
  prepared force capability remain fail-closed.
- This is a modeled allocation contract, not a process-RSS limit.

## Evidence

- `tests/python/test_native_direct_cpu_ks_host_pool.py`: 11 passed, covering
  all four RKS/UKS LDA/PBE programs, energy and force plans, exact and short
  limits, energy-only replay rejection, repeated replay, lease composition,
  cleanup, unsupported methods, missing bridge, and finite-difference force
  checks.
- `tests/python/test_dft_df_public.py::test_cpu_df_shared_host_leases` and
  `tests/python/test_native_cpu_semilocal_hessian.py::test_prepared_hvp_shared_host_lease_exact_and_rollback`:
  3 passed, preserving adjacent CPU DF and Hessian lease behavior.
- A CPU-only Release native library was built with `sccache 0.16.0`; CUDA
  runtime tests were not run in this build.

## Consequences

Ordinary Direct CPU prepared batches can now participate in a shared modeled
host budget without changing their numerical path or the existing DF,
Hessian, or CUDA admission contracts. The native inventory must evolve with
Direct KS primal/force storage; the Python resource plan alone is not trusted
as the native lease receipt.

## Revisit when

Revisit the whitelist or capacity shape when additional named CPU programs,
providers, or Direct force domains are qualified. Any extension must preserve
the identity gate, prepared capability check, and separate Hessian accounting.

## References

- Issue #2227, independent Direct CPU shared-host admission follow-up.
- Base commit `28961b5b5f44dd8b40b0d7d0049596ec1449db9f`.
