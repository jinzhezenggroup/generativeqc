# Decision: Expand compiled user XC to full CPU/CUDA DF-J and spherical CUDA through-f forces

Status: implemented
Date: 2026-12-04

## Problem

Under #3423, the initial two slices admitted explicit CPU RKS Cartesian DF-J
(#3434) and Cartesian through-d CUDA Direct stationary forces (#3438). The
remaining qualified native owners already supported UKS and spherical DF-J on
CPU, full-range Coulomb DF-J on CUDA, spherical through-d CUDA Direct forces,
and strict-FP64 spherical through-f CUDA Direct forces (#3523), while compiled
user expressions remained blocked at host admission and final-state
authentication.

## Decision

Expand compiled user XC host admission and final-state authentication without
adding new scientific CUDA kernels, duplicate solvers, or runtime compilation
during preparation/execution:

1. **CPU DF-J (`density_fitting="cpu"`)**: admit both RKS and UKS with explicit
   all-electron Cartesian or spherical orbital and auxiliary bases. Second-order
   molecular HVP/Hessian remains restricted to Direct CPU FP64 RKS.
2. **CUDA DF-J (`density_fitting="cuda"`)**: admit both RKS and UKS with
   explicit all-electron Cartesian or spherical orbital (through `f`) and
   auxiliary bases. Retain the prepared CUDA DF derivative owner only when a
   packaged staged stationary consumer is linked (`execution_plan_.user_stationary`),
   so energy-only builds avoid unused derivative storage and fail closed on
   force requests. Require `fock_.density_fitting_response_valid()` in
   `admitted_cuda_stationary_binding()` so threshold-boundary metrics still
   converge for energy-only requests while failing closed for analytic forces.
3. **CUDA Direct higher angular momentum**: widen `execution_plan.user_point`
   in `native_cuda_stationary_binding()` to admit both Cartesian and spherical
   `s/p/d` plus spherical `f` (`exact_spherical_user_xc_f`), reusing the linked
   strict-FP64 Rys through-f direct force engine and `grid_cuda` through-f AO
   jets. Keep Cartesian `f` Direct forces and named automatic Libxc programs
   unchanged and fail-closed.
4. **Final-state authentication**: update `src/dft/ks_final_state.cpp` to
   authenticate `FockApproximation::DensityFitted` for `user_xc` on both CPU and
   CUDA and both spin channels while preserving exact expression-identity,
   no-exchange, no-range, and no-nonlocal checks.

## Rejected alternatives

- **Admitting Cartesian `f` Direct CUDA forces**: rejected because
  `ks_provider_bytes` (`retain_through_f`) and the qualified through-f Direct
  force domain are spherical-only. Cartesian `f` Direct remains fail-closed,
  while Cartesian `f` is admitted under CUDA DF-J where the fitted derivative
  owner handles both representations.
- **Statically advertising `"forces"` in `Calculator._capabilities` for DF user
  XC**: rejected so force availability remains strictly owned by the prepared
  native context after checking the linked staged consumer and fixed-cutoff
  metric response validity.
- **Widening named automatic Libxc CUDA programs**: rejected; named automatic
  programs retain their existing Direct `s/p` contract.

## Invariants

- The immutable compiled XC point module remains an XC energy-density and
  feature-derivative producer only; Coulomb and nuclear/metric/three-center
  derivatives come exclusively from the shared native prepared Fock and
  stationary consumers.
- No automatic density fitting (`density_fitting="auto"`), missing auxiliary
  basis, ECP orbital/auxiliary basis, mixed precision, preliminary SCF, resource
  budget override, or CPU fallback for CUDA force refusals is admitted.
- `ks_final_state.cpp` continues to distinguish Direct from fitted Coulomb and
  rejects built-in/custom identity mismatches or exchange/range/nonlocal terms.

## Evidence

- **CPU qualification** (`build/cpu/libgenerativeqc.so`, verified `sccache 0.16.0`):
  - `tests/python/test_xc_user_expression_scf.py`: 55 passed (Direct + CPU DF-J
    RKS/UKS, Cartesian and spherical including spherical `s/p/d` orbital +
    `s/p/d/f` auxiliary against independent PySCF/libcint spherical integrals,
    hand-evaluated quadrature, physical Fock/density, moved geometry,
    reconverged central-difference forces, translational check, and refusals).
  - `tests/python/test_cuda_ks_exchange_model.py -k user_expression`: 18 passed.
  - `tests/python/test_native_stationary_graph_inventory.py -k admission`: passed.
  - `tests/python/test_libxc_cuda_ks_resources.py` and
    `tests/python/test_dft_mp_v1_hybrid_route.py`: 390 passed.
  - Related XC/Hessian and documentation tests: 127 + 82 passed.
- **CUDA qualification** (`build/cuda-user-xc/libgenerativeqc.so` with
  `GENERATIVEQC_ENABLE_AUTOMATIC_XC_CUDA_AOT=ON`,
  `GENERATIVEQC_AUTOMATIC_XC_CUDA_FUNCTIONALS="LDA_C_VWN;GGA_X_PBE;MGGA_X_R2SCAN"`,
  `CMAKE_CUDA_ARCHITECTURES=120`, verified `sccache 0.16.0`; Slurm job `13330`,
  `node3`, NVIDIA GeForce RTX 5090, driver `580.95.05`, CUDA `12.9.86`):
  - `tests/python/test_xc_user_expression_scf.py -k cuda`: 31 passed (18
    existing `s/p` Direct cases, 3 Cartesian `s/p/d` Direct cases + `sm_90`
    mismatch and Cartesian `f` refusal, 6 spherical `s/p/d` and `s/p/d/f`
    Direct cases, and 4 CUDA DF-J cases spanning Cartesian/spherical, RKS/UKS
    including empty-spin `H2+`, orbital through `f` and auxiliary through `g`,
    plus threshold-boundary metric fail-closed force refusal).
- No performance claim is made.

## Consequences

- Compiled user XC now achieves parity with the qualified native strict-FP64
  all-electron Direct and DF-J E+F owners across both CPU and CUDA without
  duplicating any scientific kernel code.

## Revisit when

- Extending compiled user XC to mixed precision, scalar ECP, hybrid/range-separated
  exchange, nonlocal correlation, additional GPU architectures, or fitted/CUDA
  second-order response.

## References

- Issue #3423
- Prior slices: PR #3434 (`.agents/notes/implemented/architecture/2026-12-02-compiled-xc-cpu-df-j.md`),
  PR #3438 (`.agents/notes/implemented/architecture/2026-12-02-cuda-user-xc-cartesian-d-forces.md`)
- Current contract: `docs/developer/custom_xc_expressions.md`
