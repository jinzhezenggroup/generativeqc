# Decision: External Point-Charge & Periodic Mulliken Electrostatic Embedding for QM/MM

Status: implemented
Date: 2026-12-20

## Problem
External molecular-mechanics drivers (such as LAMMPS QM/MM plugins) require electrostatic-embedding DFT/HF energies, QM nuclear forces, external MM point-charge forces (`-dE/dR_mm`), and self-consistent Mulliken charges for both open-boundary point-charge environments and periodic reciprocal-space (PPPM/Ewald) coupling of the form
`E_per = q^T b + 1/2 q^T A q`, where `q_I` are Mulliken atomic charges, `b_I` is the external long-range potential shift, and `A_IJ` is the symmetric periodic image-response matrix.

## Decision
1. **Public C API boundary (`v1`)**:
   - Attach external electrostatics directly to `core::System` via `generativeqc_system_set_external_electrostatics_v1` (`point_xyz_bohr`, `point_charges`, optional `periodic_mm_shift_hartree`, optional symmetric `periodic_image_response_hartree`; `NULL` clears).
   - Retrieve post-SCF external point-charge forces (`-dE/dR_mm`, Hartree/Bohr) and Mulliken charges via `generativeqc_calculation_get_qmmm_result_v1` (with size-only query support when output buffers are `NULL`).
   - Include `external_electrostatics` in `same_system` (`src/scf/fock_prepared.cpp`) so cached Fock plans invalidate whenever external charges or periodic matrices change.
2. **Real-space point-charge integrals and gradients (CPU & CUDA)**:
   - Inject external point-charge nuclear attraction `V_ext` and QM-MM nuclear-point repulsion into the Cartesian one-electron builder *before* spherical transformation (`src/integrals/s_integrals.cpp`, `src/scf/cuda/one_electron_export.cpp`) without modifying `hcore_derivative`, avoiding double counting in standard nuclear gradients.
   - Implement dedicated FP64 CPU (`src/integrals/external_electrostatics.cpp`) and CUDA (`src/integrals/external_electrostatics_cuda.cu`) evaluators for `V_ext` and exact gradients (`F_qm` and `F_mm`). On CUDA, Cartesian AO pairs are bucketed by total angular momentum `total_l = 0..6` and dispatched to specialized `MaxL` / `MaxL+1` template kernels (one 128-thread block per pair, `__shared__` Hermite tables computed once per primitive pair, threads strided across MM point charges). Differentiating the ket angular momentum (`b + 1 <= 4 < kHermiteJDimension = 6`) alongside `-R_{0,t+1,u,v}` and translational invariance `dI/dA = -(dI/dB + dI/dC)` supports all `l <= 3` (`s/p/d/f`) within existing Hermite buffer limits without spilling high-`l` `CoulombAuxiliary` scratch onto low-`l` pairs, with transparent CPU fallback for `l > 3`.
3. **Self-consistent periodic Mulliken coupling (CPU & CUDA)**:
   - Add `dF_{mu,nu} = -1/2 (V_{atom(mu)} + V_{atom(nu)}) S_{mu,nu}` with `V_I = b_I + (A q)_I` inside SCF Fock builds and add `E_per` to total energy.
   - Because `V_I` is variational with respect to the density matrix at SCF convergence, the exact fixed-density nuclear gradient contribution of `E_per` reduces to `-sum_{mu,nu} 1/2 (V_{atom(mu)} + V_{atom(nu)}) D_{mu,nu} dS_{mu,nu}/dR`, evaluated by reusing `contract_weighted_one_electron_derivative` with no new integral derivative kernels.
   - On CUDA KS (`src/dft/cuda_ks.cpp`, `src/dft/cuda_ks_kernels.cu`), `PeriodicMullikenDeviceState` is allocated only when `has_periodic_mulliken()` is true (disabling device-chunk graph capture while active), and `dft_method.cpp` only reads back the converged density when `external_electrostatics.active()`, keeping non-QM/MM CUDA paths and transport-byte diagnostics completely untouched.
4. **Explicit CUDA HF boundary**:
   - CPU RHF/UHF and both CPU and CUDA RKS/UKS/named-KS support full external electrostatic embedding. CUDA Hartree-Fock explicitly rejects active external electrostatics with `GENERATIVEQC_STATUS_NOT_IMPLEMENTED` in `prepare_hf_calculation` / `prepare_hf_batch` rather than silently ignoring external terms.

## Rejected alternatives
- **Separating periodic Mulliken coupling into a post-SCF perturbation**: breaks self-consistent QM polarization under periodic boundary conditions and violates exact Hellmann-Feynman force consistency (`dE/db_I == q_I`).
- **Adding external point-charge derivatives inside `hcore_derivative`**: couples QM-only one-electron derivative caches to large changing MM environments and risks double-counting between internal nuclear gradients and external point-charge forces.
- **Evaluating MM forces via numerical differentiation or host-only transfer on CUDA**: prohibitive for hundreds to thousands of MM point charges per MD step.

## Invariants
- Non-QM/MM calculations (`!system.external_electrostatics.active()`) incur zero extra device allocations, zero extra host-device transfers, and bit-identical behavior.
- `dE/db_I == q_I (Mulliken)` holds to SCF convergence tolerance (`< 1e-6`), and total Mulliken charge equals `system.charge` (`< 1e-10`).
- Translational invariance (`sum F_qm + sum F_mm == 0`) holds to `< 1e-6 Eh/bohr` when periodic `b`/`A` are absent.
- `generativeqc_system_set_external_electrostatics_v1` rejects coincident QM-MM coordinates, non-finite values, asymmetric `A`, and auxiliary-basis handles.

## Evidence
- Native probe (`tests/native/qmmm_embedding_probe.cpp`):
  - CPU central finite-difference forces and `dE/db == q` across RHF, UHF, PBE-RKS, PBE-UKS, r2SCAN-RKS, PBE-D4-RKS, Cartesian (`sto-3g`, `6-31g*`) and spherical (`def2-svp`, `def2-tzvp` with `f` shells): `max_dF_qm <= 1.9e-9 Eh/bohr`, `max_dF_mm <= 7.0e-10 Eh/bohr`, `max_dq_b <= 6.4e-9`.
  - CUDA vs CPU parity on sm_120 across point-charge, periodic+point-charge, `PBE-D4`, `def2-tzvp` (`f`-shell), 512-MM point-charge cloud, `r2SCAN`, and `PBE-UKS`: `dE < 5e-13 Eh`, `dF_qm < 1e-10 Eh/bohr`, `dF_mm < 1e-12 Eh/bohr`, `dq < 2e-10`.
  - CUDA central finite-difference forces on sm_120 for `PBE/def2-svp` and `PBE/def2-tzvp` (`f`-shell): `max_dF_qm <= 2.3e-9 Eh/bohr`, `max_dF_mm <= 8.7e-10 Eh/bohr`, `max_dq_b <= 5.4e-9`.
  - `compute-sanitizer --tool memcheck` across all 7 CUDA parity cases: `0 errors`.
  - Bucketed shared-Hermite CUDA external electrostatics reduced 300-MM point-charge `V_ext` + gradient overhead on sm_120 from ~2.7 s to < 6 ms (>400x speedup vs single-kernel unbucketed `MaxL=7` dispatch).
  - Non-QM/MM CPU regression suites (`fock_api`, `dft_api`, `cartesian_integrals`, `uhf`, `uks`, `native_api_inputs`) pass with zero regressions.

## Consequences
- Enables standalone periodic and non-periodic DFT QM/MM MD drivers (such as LAMMPS plugins) to link purely against the public GenerativeQC C ABI.
- Adds small, localized maintenance surface in `src/integrals/external_electrostatics*` and the periodic Mulliken Fock hook.

## Revisit when
- CUDA RHF/UHF needs native external electrostatic embedding (wire `PeriodicMullikenDeviceState` and post-SCF external force evaluation into the CUDA HF solver and remove the `NOT_IMPLEMENTED` guard).
- External embedding requires higher-order multipoles, Gaussian-smeared MM charges, or `l > 3` (`g`-shell) CUDA external-charge derivatives.

## References
- Public headers: `include/generativeqc/c_api/types.h`, `include/generativeqc/c_api/system_hf.h`, `include/generativeqc/c_api/calculation_batch.h`
- Implementation: `src/integrals/external_electrostatics.{hpp,cpp}`, `src/integrals/external_electrostatics_cuda.cu`, `src/dft/cuda_ks_kernels.cu`, `src/dft/cuda_ks.cpp`
- Test target: `generativeqc_qmmm_embedding_probe` (CPU and `--cuda`)
