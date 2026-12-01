# Decision: Require native inventory for selected CUDA plans

Status: implemented
Date: 2026-12-01

## Problem

When a selected CUDA library lacked the KS host- or device-fleet composition
ABI, the public estimator could still combine native leaves with Python
per-item inventory and peak arithmetic. Active ECP terms also fell back to
portable Python workspace arithmetic when the selected runtime lacked its
scalar ECP inventory. This made capacity authority depend on a second planner,
even though native rejection and malformed native publications were already
fail-closed.

## Decision

A selected CUDA library must provide `generativeqc_resource_ks_cuda_host_fleet_v1`
and the matching device composition ABI: `generativeqc_resource_ks_cuda_fleet_v1`,
or v2 when the request has a prepared Fock owner. If one is absent, planning
returns typed `unsupported` before entering Python per-item host/device
composition. A library-free helper may still return no native inventory; the
public CUDA estimator selects a library and does not treat its missing symbol
as an offline estimate.

When CUDA topology includes ECP terms, the selected library must also provide
`generativeqc_resource_ecp_workspace_v1`. The portable ECP arithmetic remains
available to library-free metadata helpers, but cannot silently stand in for
the selected runtime's scalar workspace authority.

The native leaves remain separate from composition: Direct/fitted Fock
capacity, CUDA state/XC/Coulomb, setup peaks and matrix-provider retention are
not substituted for one another. Existing library-free CPU estimates and
explicitly bounded inventory alternatives remain unchanged.

## Invariants

- Native refusal, missing selected-runtime composition or ECP inventory, and
  inconsistent publication never retry Python capacity arithmetic.
- Host and device budgets remain independent; opaque provider allowances stay
  visible in the device ledger.
- No whole-process RSS or unobservable vendor allocation is implied by these
  numeric estimates.
- The named KS catalog selection and manifest binding remain unchanged.

## Evidence

The candidate Python sources on master `1cb7b1637bbf0fefb2f3a617ce9112468c1135`
passed 63 focused ECP tests and 130 host/device/fleet/Direct lease tests with
8 device-only skips, using the retained #3413 native product SHA-256
`6cb42338427bbb7c2051deffc276eb24ac60a38ca6285bef718d98136d16ed4a`. This is
targeted Python-overlay evidence, not a newly linked integrated product.
The fitted PBE quote regression checks separate fitted-Fock host, device
Coulomb, and matrix-provider reservations plus exact and one-byte-short host
and device budgets. Selected-library-missing-host/device regressions forbid the
legacy per-item sizing helpers; the selected-library-missing-ECP regression
forbids portable workspace arithmetic. Library-free helper behavior remains
covered separately.

The Direct PBE0 admission test was compiled and run as a single translation
unit against that retained product, exit 0. This verifies the overlaid native
admission predicate, not a newly linked #3413+#3416 product. Existing Slurm
12971 receipts separately cover the prior PBE0 Direct host-lease candidate;
no new GPU run or integrated-product claim is made here.

## Revisit when

An explicitly supported compatibility ABI provides native fleet composition
for the same selected runtime. Do not restore Python per-item composition as
an implicit version fallback.

## References

- #2227 R2.3–R2.5; #933 prepared resource and lease contract.
- `python/generativeqc/resources_ks.py`.
- `docs/maintainer/resource_planning.md`.
- `tests/python/test_ks_cuda_host_resources.py`.
- `tests/python/test_ks_device_fleet_resources.py`.
