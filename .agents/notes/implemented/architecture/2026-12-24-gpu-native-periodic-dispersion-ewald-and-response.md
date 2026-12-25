# Decision: GPU-Native Periodic Dispersion, Ion-Ion Ewald Derivatives, and Linear-Response Kernels

Status: implemented
Date: 2026-12-24

## Problem

After periodic Gaussian DFT SCF (`periodic_rks_cuda.cu`), periodic classical dispersion (`periodic_dispersion.cpp`), and periodic CPKS/DFPT linear response (`periodic_response.cpp`) landed, three production hot paths under `device="cuda"` still executed on the CPU host:

1. Periodic D3(BJ), D3(0), and D4-EEQ energy, analytic forces, and analytic Cauchy stress ran on CPU inside `PeriodicDftMethod::execute_periodic_impl` even when `backend_ == GENERATIVEQC_BACKEND_CUDA`.
2. Periodic ion-ion Ewald nuclear force and Cauchy strain derivatives ran on CPU inside `periodic_rks_cuda.cu`.
3. Periodic CPKS HVP and primitive-cell $q$-point DFPT linear response ran all Sternheimer PCG Coulomb ($J$) and $f_{\mathrm{xc}}$ kernel contractions on CPU and hardcoded `periodic_backend="cpu"`.

## Decision

1. **GPU-native periodic dispersion (`src/dft/dispersion/periodic_dispersion_cuda.cu`)**:
   - Implement `evaluate_periodic_dispersion_cuda` reusing the shared host/device D3/D4/EEQ point evaluators (`d3_bj.hpp`, `d3_zero.hpp`, `d3_atm.hpp`, `d4_eeq.hpp`, `d4_math.hpp`, `generated_dispersion_scalar.hpp`) over CSR periodic neighbor lists and reciprocal Ewald vectors on device, honoring `maximum_bytes` across both host staging and `runtime::resource_cuda_malloc` device allocations.
   - Dispatch directly from `PeriodicDftMethod::execute_periodic_impl` and the periodic CPKS dispersion path whenever `backend_ == GENERATIVEQC_BACKEND_CUDA`.
2. **GPU-native periodic ion-ion Ewald derivatives (`src/integrals/periodic_gaussian_cuda.cu`)**:
   - Implement `evaluate_periodic_ion_ewald_derivatives_cuda` executing direct-space Ewald pair forces/virial and reciprocal-space $G$-vector structure factors, nuclear forces, and strain virial on GPU, and dispatch from all Gamma and $k$-point RKS/UKS derivative paths in `src/dft/periodic_rks_cuda.cu`.
3. **GPU-resident periodic CPKS/DFPT kernel engine (`src/dft/periodic_response_cuda.cu`)**:
   - Implement `PeriodicResponseCudaEngine` accelerating both Sternheimer PCG operators on GPU with portable pure-CUDA kernels (using `make_z64` and zero vendor cuBLAS calls, keeping `check_vendor_boundaries.py`, NVIDIA wheel host ABI closure, and Apple CuMetal compatibility clean):
     - Linearized RS-GDF Coulomb $J$ response via `q_gdf_contract_kernel`/`q_gdf_scatter_kernel` (single-$q$ DFPT `L_kq`) and `pack_hermitian_k0_density_kernel`/`k0_gdf_contract_kernel`/`k0_gdf_scatter_kernel`/`unpack_hermitian_k0_j_kernel` ($q = 0$ CPKS `L_k`).
     - Linearized periodic $f_{\mathrm{xc}}$ kernel contraction via fused `xc_t_contract_kernel` ($T = D^H \phi_{\mathrm{ket}}$) and `xc_v_accum_kernel` ($\delta V_{\mathrm{xc}} = \sum W \phi_{\mathrm{bra}}^H$) around a fused pointwise 5x5 XC Hessian kernel, retaining full Bloch AO tables on GPU when cached and streaming bounded tiles otherwise.
   - Report `periodic_backend=self._periodic_backend` (`"cuda"` on CUDA `PeriodicState`, `"cpu"` on CPU `PeriodicState`) across `cpks_hvp`, `dfpt_qpoint`, and `dfpt_phonons`.
4. **Honest CUDA ownership & contract documentation**:
   - Register all three new `.cu` files under `manifests/cuda_ownership/files/` and update `docs/reference/python_execution_contracts.md` to reflect exactly which periodic stages run on CUDA versus host setup.

## Rejected alternatives

- **Duplicating D3/D4/EEQ dispersion math inside a separate periodic CUDA implementation**: Rejected because the existing `d3_bj.hpp`, `d3_zero.hpp`, `d3_atm.hpp`, `d4_eeq.hpp`, and `generated_dispersion_scalar.hpp` headers already carry host/device point evaluators with verified parity.
- **Calling `cublasZgemv`/`cublasZgemm`/`cublasDgemv` directly inside `periodic_response_cuda.cu`**: Rejected because `cublasZgemv`/`cublasZgemm` are outside the minimal NVIDIA wheel host ABI and vendor-boundary inventory, and `make_cuDoubleComplex` is unavailable on Apple CuMetal; fused pure-CUDA contraction kernels (`xc_t_contract_kernel`, `xc_v_accum_kernel`, `q_gdf_*`, `k0_gdf_*`) avoid atomic contention, keep vendor boundaries clean, and compile identically on both NVIDIA CUDA and CuMetal.

## Invariants

- All device allocations in periodic CUDA dispersion, Ewald, and response engines route through `runtime::resource_cuda_malloc` / `runtime::resource_cuda_free` and synchronize nonblocking streams before releasing staging buffers.
- Every new `.cu` file is classified in `manifests/cuda_ownership/files/` (`tools/report_cuda_ownership.py --check`).
- CUDA periodic dispersion, Ewald derivatives, CPKS HVP, and primitive-cell DFPT maintain tight numerical parity with the CPU reference paths on real GPU hardware.

## Evidence

Verified on Slurm RTX 5090 (`node3`, `--gres=gpu:5090:1`, `sccache 0.16.0`):
- `tools/report_cuda_ownership.py --check`: passed (491 files).
- `tests/python/test_periodic_cpks_dfpt.py -k cuda`: 1/1 passed (`pbe-rks`, `r2scan-rks`, `pbe0-rks`, `pbe-d4-rks` CPKS HVP and `pbe-rks`, `r2scan-rks` nonzero-$q$ DFPT on CUDA with `periodic_backend == "cuda"`).
- `tests/python/test_periodic_ecp_dispersion_xc.py -k cuda`: 7/7 passed (`pbe-d3(bj)-rks`, `pbe-d4-rks`, ECP, BLYP, SCAN, B3LYP RKS/UKS).
- `tests/python/test_periodic_hse06.py -k cuda`: 3/3 passed (HSE06 RKS, UKS, smeared metal).

## Consequences

- Periodic CUDA SCF, forces, stress, dispersion, ion-ion Ewald derivatives, and CPKS/DFPT linear response kernels all execute on GPU; one-electron/RS-GDF/ECP integral setup and non-Ewald/non-XC integral skeleton derivative assembly remain on host and are documented explicitly in `docs/reference/python_execution_contracts.md`.

## Revisit when

- Periodic one-electron, RS-GDF 3-center, and ECP integral setup/skeleton derivative builders are also moved onto CUDA for large supercells.

## References

- Issue #805 (`[Tracking] Periodic/materials roadmap: Cell/PBC, Gamma-point DFT, k-points, stress, hybrids, and phonons`)
- `src/dft/dispersion/periodic_dispersion_cuda.cu`
- `src/integrals/periodic_gaussian_cuda.cu`
- `src/dft/periodic_response_cuda.cu`
