# Decision: Generalize Direct CPU KS native host leases across D3, D4, packed ERIs, scalar ECP, and preliminary guesses

Status: implemented
Date: 2026-12-02

## Problem

Under #2227 (R2.2), `CpuKsDirectHostAdmission` (`src/api/ks_cpu_direct_host_budget.hpp`) previously admitted only all-electron, seed-free, unpacked semilocal, full-range hybrid, D4, and r2SCAN-3c Direct CPU KS fleets. Direct CPU KS D3 (`pbe-d3(bj/0)`, `pbe0-d3(bj)`, `b3lyp-d3(bj)`), packed spherical ERIs, uncorrected scalar ECP, and admitted preliminary initial guesses (`minao`, `huckel`, `auto`, `hf`, `lda`) remained outside the shared native `HostResources` lease in C/C++, CLI, and Python, leaving `resources_d3.py` charging a duplicate standalone compatibility gradient peer (`478` bytes on H2) and leaving private `ResourceBudget(host_bytes=...)` calls outside the live host lease. In addition, intrinsic `METHOD_PBE_D4_RKS` batches without a `resource_plan` did not attach `NativeKsDispersion`, causing Python to spawn a redundant `D4CorrectionBatch` and double-subtract the D4 gradient when native analytic forces were enabled.

## Decision

1. **Extend `CpuKsDirectHostAdmission` (`src/api/ks_cpu_direct_host_budget.hpp`)** as the single native host admission owner for all qualified named Direct CPU KS fleets:
   - Native D3 (`pbe-d3(bj/0)-rks/uks`, `pbe0-d3(bj)-rks/uks`, `b3lyp-d3(bj)-rks/uks`) using `dft::dispersion::ks_d3_resource_usage` and the independent equal-share `dispersion_maximum_bytes` cap.
   - Admitted packed spherical ERIs (`cpu_packed_eri_maximum_bytes` on spherical `l <= 3`, excluding `r2scan-3c` and hybrid D4), charging `cpu_ks_packed_value_bytes` into retained storage and enforcing the independent packed ERI cap alongside `cpu_ks_host_execution(packed_cap_ != 0, forces())`.
   - Uncorrected scalar ECP systems, charging two-grid workspace via `generativeqc_resource_ecp_workspace_v1` while continuing to refuse corrected ECP leases.
   - Admitted preliminary guesses (`cpu_direct_preliminary_inventory`), composing `seed_bytes` into retained storage and `max(workspace_bytes)` into workspace (including `hf`/`lda` guesses for KS force leases, because KS runs SCF with `compute_forces=false` before computing stationary forces).
2. **Wire live `HostResources` leases across CLI and Python**:
   - `src/cli/resources.cpp` (`admit_cpu_host_budget`) and `src/cli/main.cpp` (`execute_leased_direct_ks`) route all admitted Direct CPU KS programs (including packed ERIs and preliminary guesses) through `generativeqc_batch_prepare_named_ks_with_direct_host_resources_v1` and emit `"owner": "native-direct-cpu-ks-host-lease-v1"`.
   - `python/generativeqc/batch.py` binds `self._cpu_direct_host_plan` for explicit `host_resources`, bound Direct r2SCAN-3c, and private `ResourceBudget(host_bytes=...)`, and attaches `NativeKsDispersion` for intrinsic `METHOD_PBE_D4_RKS` batches so native analytic forces are never double-subtracted by a redundant Python `D4CorrectionBatch`.
   - `python/generativeqc/resources_d3.py` adds `_cpu_native_only` (mirroring `resources_d4.py`) so complete native Direct CPU KS D3 quotes forbid the standalone compatibility force peer and match C++/CLI byte-for-byte while preserving compatibility-peer reservation when `_allow_native_dense_forces=False`.

## Rejected alternatives

- **Keeping separate Python/CLI quote-only checks for D3, packed ERIs, scalar ECP, and preliminary guesses**: leaves drift between quotes and live allocation leases and forces callers to maintain duplicate host accounting.
- **Blocking `HF`/`LDA` preliminary guesses on Direct CPU KS force leases**: unlike RHF, KS runs preliminary SCF with `compute_forces=false` before stationary force evaluation, so rejecting them would regress existing `test_ks_dense_force_resources.py` and CLI coverage.

## Consequences and revisit conditions

- Any new Direct CPU KS dispersion correction or packed ERI domain must extend `CpuKsDirectHostAdmission` and `admit_cpu_host_budget` together so C/C++, CLI, and Python retain identical byte quotes and live lease enforcement.
- Revisit if corrected scalar ECP or range-separated / nonlocal Direct CPU KS host leases are added in follow-up #2227 items.
