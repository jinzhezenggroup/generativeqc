# Decision: Compiler-Generated CHG Dispersion (1st/2nd Order), Unified CUDA Host-Range DF Forces, and Orthogonal Version-4 Grids

Status: implemented
Date: 2027-01-02

## Problem

An architectural audit of the Kohn–Sham DFT stack exposed four orthogonal gaps where the execution layer lagged behind the compiler/MethodIR design:

1. **Asymmetric CHG dispersion backend**: Original ωB97X-D CHG dispersion was kept as a handwritten CPU-only header (`src/dft/dispersion/chg_pair.hpp`), blocking CUDA execution of `wb97x-d-rks`/`wb97x-d-uks` and omitting analytic second derivatives, while D3/D4/gCP already ran on both CPU and CUDA.
2. **CUDA host-range DF force silo**: `cuda_stationary_controller.cpp` already supported complete RI-J/K and mixed DF + Direct LR analytic forces across RKS/UKS, spherical/Cartesian bases, and orbital shells through `f`, yet admission gates in `dft_method.cpp`, `_calculator_execution.py`, and `resources_ks.py` restricted fitted host-range forces to spherical `wb97x-rks` through `d`.
3. **Version-4 quadrature rigidity**: Version-4 Treutler/Lebedev grids exposed only NWChem-pruned levels `0..9`, leaving callers unable to prescribe unpruned `(nr, na)` Treutler/Lebedev grids (such as `(75, 302)` used by PySCF/GPU4PySCF) without abandoning version-4 Bragg-adjusted Becke partitions.
4. **Silent build-audit ledger drift**: `tools/report_cuda_ownership.py --check` only detected duplicate generated-output claims when `--build <dir>` was passed, allowing two families to claim the same output path silently until a materialized build audit ran.

## Decision

1. **Compiler-owned CHG dispersion (PR #4060 + second-order AD)**:
   - Move CHG parameter tables (Grimme D2 H–Xe), bounded dimensionless-ratio `Graph` equations (`u = r/R0` for short range and `u = R0/r` for long range), first- and second-order `Graph.differentiate` AD (`g(r) = (dE/dr)/r`, `h(r) = (dg/dr)/r`), and CUDA `__global__` pair/Hessian-action/reduction kernels into `python/generativeqc_compiler/geometry/chg_dispersion.py`.
   - Keep `src/dft/dispersion/chg_cuda.{hpp,cu}` as a pure runtime owner (zero handwritten scientific CUDA lines; backend-neutral `.hpp` header) mirroring `GcpCudaPlan` with `execute`, `apply_hessian`, and `launch_hessian_device`.
2. **Unified CUDA host-range DF forces (PR #4063)**:
   - Generalize CUDA stationary force binding, primary DF derivative preparation, response validation, and Python capability/resource planning from `wb97x-rks` to all CUDA host-range catalog recipes across RKS/UKS, spherical/Cartesian, and all-electron orbital shells through `f` with auxiliary through `g`.
   - Preserve `wb97x-rks`'s existing `GENERATIVEQC_DF_RANGE_EXCHANGE`-independent schedule and initial metric-response refusal contract while letting all other CUDA host-range recipes honor `auto|df|direct` for both energy and forces.
3. **Unpruned Treutler/Lebedev version-4 grids**:
   - Extend version-4 without breaking C ABI layout: `angular_polar == 0` preserves NWChem-pruned levels `0..9`, while `angular_polar > 0` with `angular_azimuth == 0` encodes unpruned `radial_points in [1, 512]` and any pinned Lebedev angular count (`6..5810`), exposed in Python as `GridSpec.treutler_unpruned(radial_points=75, angular_points=302)`.
   - Reuse the existing CPU `MolecularGrid`, CUDA `MolecularGrid::from_cuda`, and moving-grid analytic force topology paths while keeping COSX-v1 and periodic DFT fail-closed to pruned levels.
4. **Static generated-output uniqueness in CUDA ownership ledger (PR #4062)**:
   - Enforce cross-family output-pattern uniqueness in `tools/report_cuda_ownership.py` even when `--build` is omitted, and remove duplicate claims (`ao_axis.json` vs `ao_grid_policy.json`, and stale `rccsdt_triples.json` vs `native_rccsdt.json`).

## Rejected alternatives

- **Handwriting a standalone CUDA CHG kernel in `src/dft/dispersion/chg_cuda.cu`**: Rejected because it would add handwritten scientific CUDA lines against the compiler-ownership ratchet and duplicate radial differentiation across CPU and CUDA.
- **Adding a Version-5 grid ABI struct for unpruned Treutler/Lebedev**: Rejected because `generativeqc_ks_options` already carries `radial_points`, `angular_polar`, and `angular_azimuth`, with `angular_polar == 0` unused in version 4; reusing version 4 preserves ABI stability and automatically enables CUDA quadrature and moving-grid forces.
- **Changing `wb97x-rks` to read `GENERATIVEQC_DF_RANGE_EXCHANGE`**: Rejected because existing qualification tests (`test_wb97x_df_cuda_forces.py`, `test_wb97x_lr_response_fallback.py`) pin that contract for `wb97x-rks`.

## Invariants

- Both CHG distance branches remain parameterized in `u in (0, 1]` before `lower_rational_powers` so no high power of `r` or `1/r` overflows or underflows at any interatomic separation.
- `ChgCudaPlan` keeps zero handwritten scientific CUDA lines and keeps `chg_cuda.hpp` free of `<cuda_runtime_api.h>`.
- CUDA host-range DF energy and forces always execute the same prepared Hamiltonian (both metrics validated before stationary force admission).
- Version-4 unpruned `(nr, na)` grids use identical pinned Treutler M4 nodes, Lebedev orbits, and Bragg partition radii on Python, CPU, and CUDA.

## Evidence

- PR #4060: RTX 5090 `wb97x-d-rks`/`wb97x-d-uks` CUDA CHG energy & forces match CPU to `< 1e-13` (dispersion) and central FD to `< 2e-6 Eh/Bohr`; full CI green.
- PR #4062: `tools/report_cuda_ownership.py --build build/cuda-dev-fast --check` passes cleanly; 31 ownership tests pass.
- PR #4063: RTX 5090 CUDA DF analytic forces match central FD across `wb97x-uks` (`df` and `direct`), `wb97x-rks` (Cartesian), `cam-b3lyp-rks/uks`, and `f`-orbital/`g`-auxiliary bases (7/7 tests passed).
- Unpruned v4 grid: RTX 5090 `wb97x-uks` CUDA DF unpruned `(75, 302)` on methyl acetate doublet cation matches PySCF DF-UKS unpruned `(75, 302)` to `1.97e-9 Eh`; CPU and CUDA moving-grid analytic forces match central FD to `< 2e-7 Eh/Bohr`.

## Consequences

- `WB97X-D`, `WB97X-UKS`, `CAM-B3LYP`, and other host-range RSHs now have symmetric CPU/CUDA energy and DF force paths, and CHG has compiler-AD first and second derivatives ready for molecular Hessian composition.
- No new ABI fields or handwritten scientific CUDA kernels were introduced.

## Revisit when

- Molecular Hessian composition wires `ChgCudaPlan::launch_hessian_device` into `wb97x-d` second-order vibrational endpoints.
- Periodic Gaussian DFT or COSX-v1 adds explicit support for unpruned version-4 grids.

## References

- PR #4057, PR #4060, PR #4062, PR #4063, Issue #4056
- `python/generativeqc_compiler/geometry/chg_dispersion.py`
- `src/dft/dispersion/chg_cuda.hpp`, `src/dft/dispersion/chg_cuda.cu`
- `docs/user/dft_density_fitting.md`, `docs/reference/ks_grid.md`
