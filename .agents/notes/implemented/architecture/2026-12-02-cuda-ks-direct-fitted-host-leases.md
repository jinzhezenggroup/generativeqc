# Decision: Generalize CUDA KS shared host leases across Direct global hybrids and fitted UKS/DF-JK

Status: implemented
Date: 2026-12-02

## Problem

Under #2227 (R2.3 and R2.4), `CudaKsHostInventory` (`src/api/ks_cuda_host_budget.hpp`) previously admitted only Direct FP64 CUDA LDA/PBE RKS/UKS, Direct FP64 PBE0 RKS, and fitted FP64 LDA/PBE RKS (`cuda_ks_fitted_df_j_host_eligible`), even though native CUDA SCF, `cuda_ks_fitted_fock_host_capacity`, `native_cuda_stationary_binding`, and `resources_ks.py` already supported Direct `pbe0-uks`, `b3lyp-rks`, `b3lyp-uks` and fitted `lda-uks`, `pbe-uks`, `pbe0-rks/uks`, `b3lyp-rks/uks`.

## Decision

1. **Generalize `cuda_ks_fitted_host_eligible` (`src/methods/dft_method_preparation.cpp`)** to admit both fitted semilocal DF-J (`lda-rks/uks`, `pbe-rks/uks`) and fitted global hybrid DF-JK (`pbe0-rks/uks`, `b3lyp-rks/uks`) under strict FP64 DeviceFused without preliminary seeds, authenticating exact spin and `cuda_global_hybrid_jk_match` against the resolved Fock build.
2. **Generalize `CudaKsHostInventory` (`src/api/ks_cuda_host_budget.hpp`)** to admit:
   - Direct FP64 CUDA `lda/pbe/pbe0/b3lyp` RKS/UKS (through-d for global hybrids; representation-aware through-f preserved for semilocal Direct E/F), using `global_hybrid_coefficients_match` for exact-exchange composition and `first_derivatives_ = (plan.semilocal_family != Lda)`.
   - Fitted FP64 CUDA `lda/pbe/pbe0/b3lyp` RKS/UKS (through-d orbital, ECP-free auxiliary through-g), charging `cuda_ks_fitted_fock_host_capacity` (including one-electron derivative staging when `forces_` is true).
3. **Include Direct global hybrids in `direct_semilocal_host_fock` (`python/generativeqc/resources_ks.py`)** so force plans explicitly include `"all KS Direct Fock host envelopes"` alongside energy-only plans.

## Rejected alternatives

- **Splitting Direct global hybrids and fitted DF-JK into separate host-lease ABIs**: both use the same `HostResources` + `DeviceResourceLedger` transactional preparation entry (`generativeqc_internal_ks_batch_prepare_with_host_device_v2`) and share the same host topology/state/stationary capacity model.

## Consequences and revisit conditions

- Real-GPU qualification on RTX 5090 via Slurm `srun` passed 32/32 tests across all 8 Direct and 8 fitted LDA/PBE/PBE0/B3LYP RKS/UKS energy and force compositions (exact cap, 1-byte-short atomic rollback with zero device allocations, energy-only force fences, moved warm replay, monkeypatched Python force guards, and independent 4-point PySCF DF finite differences).
- Revisit to extend `CudaKsHostInventory` to CUDA meta-GGA (`r2SCAN`), range-separated/nonlocal (`WB97M-V`, `r2SCAN+rVV10`), dispersion-corrected (D3/D4/r2SCAN-3c), scalar-ECP, and preliminary-seeded CUDA KS fleets.
