# Extended CUDA KS Shared Host Leases (r2SCAN, Nonlocal, Range-Separated, Scalar ECP, and Cold Guesses)

- **Date**: 2026-12-03
- **Tracking**: Refs #2227 R2.3, R2.4
- **Scope**: `src/api/ks_cuda_host_budget.hpp`, `src/methods/dft_method_preparation.{hpp,cpp}`, `src/methods/dft_method.cpp`, `python/generativeqc/resources_ks.py`, `python/generativeqc/calculator.py`

## Decision

Extend `CudaKsHostInventory` and `cuda_ks_fitted_host_eligible` beyond LDA/PBE/PBE0/B3LYP all-electron seed-free FP64 CUDA KS to cover the remaining admitted FP64 DeviceFused CUDA KS families under the same authoritative host-lease contract:

1. **Meta-GGA `r2scan-rks` / `r2scan-uks`** (Direct and fitted DF-J, energy and forces), including Direct output-aware energy planning (`_cuda_energy_only`) in `Calculator` and `direct_semilocal_host_fock` in `resources_ks.py`.
2. **Nonlocal correlation (`r2scan+rvv10-rks`/`uks`, `wb97m-v`/`wb97m-v-uks`)** across Direct and fitted DF (shared and separate `nonlocal_grid_spec`), validating `Vv10Plan::resource_usage` against `plan_.nonlocal_maximum_bytes` and reserving both `vv10.host_workspace_bytes` and any separate retained nonlocal grid (`36 * nonlocal_points`).
3. **Range-separated models (`wb97m-v`, `range_pbe`) and Direct `r2scan+rvv10`** via `cuda_ks_radial_fock_host_capacity`, matching `generativeqc_resource_ks_cuda_radial_fock_v1` across Exact, Fitted, and Automatic LR exchange policies.
4. **Scalar ECP** on orbital systems (`system.ecp_terms` / `atom.ecp_core`), charging host ECP workspace via `generativeqc_resource_ecp_workspace_v1` in both `KsHostFleetResources` and Fock host envelopes, passing `(ecp_terms, ecp_core_sum)` to `dft_cuda_stationary_capacity`, and keeping fitted auxiliary bases strictly ECP-free.
5. **Explicit cold guesses** (`Huckel` on Direct/fitted restricted all-electron H-Ar endpoints; `MINAO` on Direct restricted all-electron H-Ar endpoints), validated by `validate_preliminary_target` and sized via `cpu_direct_preliminary_inventory` (`seed_bytes` retained, `workspace_bytes` serialized transient).

## Rationale and Boundaries

- **Single capacity authority**: Every added host term reuses the exact native sizing functions already consulted by the planner (`generativeqc_resource_ecp_workspace_v1`, `Vv10Plan::resource_usage`, `prepared_df_fock_host_capacity`, `cuda_ks_direct_fock_host_capacity`, `cpu_direct_preliminary_inventory`, `dft_cuda_stationary_capacity`).
- **Fail-closed boundaries retained**: Non-FP64, non-DeviceFused, COSX-v1, automatic/split-hybrid programs, dispersion-corrected CUDA batches (D3/D4/`r2scan-3c`), ECP auxiliary bases, fitted MINAO, and unrestricted preliminary guesses remain explicitly rejected.

## Revisit Conditions

- When CUDA D3/D4/`r2scan-3c` dispersion leases or COSX-v1 host leases are added to `batch.py::_cuda_ks_host_plan`, extend `CudaKsHostInventory` with their corresponding native correction/COSX host inventories rather than relaxing fail-closed checks.
