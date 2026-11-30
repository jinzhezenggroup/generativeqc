# Decision: use the standard Direct value lease for cold Hessian reference SCF

Status: implemented
Date: 2026-11-30

## Problem and decision

The [scoped cold reference](../../proposed/2026-11-28-wide-water-r2scan-hessian.md)
limited the managed ERI cache to 3 GiB in addition to the standard Direct
value policy. Near the top of the supported AO domain, a canonical value
set can exceed 3 GiB while fitting both the standard policy and the exact
ledger allowance. Let the usual Direct policy and planner decide instead.

## Invariants

The existing cold restricted all-electron s/p/Direct r²SCAN scope, exact
ERI identities, work selection, caller ceiling, capacity reserves, and
incumbent Direct fallback are unchanged. The optional cache may use only
unpromised device memory after the complete reference inventory. The
source is audited and retired before Hessian response; no persistent or
ordinary energy/force/cache eligibility is expanded. Large-device
qualification is manual and adds no tests to default CI.

## Evidence

On a Slurm RTX 5090, both capacity arms planned 3,825,913,960 value
bytes on the 252-AO water fixture (forced residency and near-zero screening
to exercise the boundary). The old 3-GiB lease refused before building any
values. With the normal source allowance, the same planner completed all
478,239,245 canonical FP64 values. This deliberately short probe measures
admission, not converged SCF or full Hessian time.

The existing manual 224-AO lifecycle regression compared converged cached,
insufficient-capacity and ordinary Direct references at its existing `1e-9 Eh`
gate and checked that the cold cache left no retained bytes in the frame.
