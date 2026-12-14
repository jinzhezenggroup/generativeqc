# Decision: Unify Cartesian f-shell CUDA Direct forces, ECP+D4 dispersion forces, and scaled full-range PBE CPU ECP forces

Status: implemented
Date: 2026-12-14
Supersedes in part: [2026-12-13-orthogonal-dft-functional-capabilities.md](2026-12-13-orthogonal-dft-functional-capabilities.md)

## Problem

After the initial DFT orthogonalization recorded in
[2026-12-13-orthogonal-dft-functional-capabilities.md](2026-12-13-orthogonal-dft-functional-capabilities.md),
three remaining capability gates still rejected valid requests whose underlying
native kernels already supported the full physical domain:

1. **Cartesian f-shell (`l = 3`) CUDA Direct forces** were blocked by
   spherical-only predicates (`exact_f`, `automatic_f_direct`) even though the
   Direct J/K derivative kernels and AO grid evaluators support Cartesian `l <= 3`.
2. **Scalar ECP + additive D4 dispersion forces** were blocked by stale
   `!execution_plan_.d4_correction` exclusions on ECP Direct and DF paths even
   though D4 depends only on atomic numbers, nuclear coordinates, and total
   charge, and `Calculator.capabilities` omitted `"forces"` for DF `pbe-d4-rks`.
3. **Arbitrary finite non-negative scaled full-range PBE hybrids (e.g., PBE37)**
   were rejected by CPU stationary force admission despite matching the same
   native PBE + full-range HF derivative kernels used by PBE and PBE0.

## Decision

1. **Admit Cartesian and spherical `l <= 3` all-electron CUDA Direct forces**
   for automatic Libxc, curated semilocal/global-hybrid, split-hybrid
   variational, and user point programs (`src/methods/dft_method.cpp`,
   `src/dft/cuda_ks.cpp`), extending through-f derivative headroom protection in
   `src/scf/cuda/direct_jk.cpp` to Cartesian `l = 3` as well as spherical `l = 3`.
2. **Lift stale `d4_correction` exclusions on ECP Direct and DF force admission**
   across CPU and CUDA (`src/methods/dft_method.cpp`, `python/generativeqc/ks.py`,
   `python/generativeqc/_calculator_execution.py`), and promote DF force
   capability discovery for FP64 `METHOD_PBE_D4_RKS` in
   `_density_fitted_composite_force_eligible()`.
3. **Admit arbitrary finite non-negative native-scale full-range hybrids** for
   families with `stationary_ecp_gradient && component_coefficients_are_native_scales`
   on both all-electron and scalar-ECP CPU stationary force paths.

## Rejected alternatives

- **Removing the catalog range/VV10 recipe angular cap without qualifying
  higher-l range/nonlocal force paths**: rejected. Catalog range/VV10 recipes
  (such as `WB97X-D3` and `WB97M-V`) retain their explicit catalog angular cap
  (`l <= 1`, or spherical `l <= 2` for `WB97X` RKS, in
  `src/methods/dft_method.cpp:454-463`) until those recipes are independently
  qualified at `l = 3`.
- **Admitting range-separated hybrids on CPU Direct/DF stationary forces without
  a native CPU range-derivative owner**: rejected; range-separated hybrids
  (`omega > 0`) remain energy-only on CPU stationary force routes.

## Invariants

- All-electron CUDA Direct forces cover both Cartesian and spherical shells
  through `l = 3` for curated semilocal/global-hybrid, variational split-hybrid,
  automatic Libxc, and user point programs; catalog range/VV10 recipes retain
  their explicit `catalog_angular_limit` (`l <= 1`, or spherical `l <= 2` for
  `WB97X` RKS, in `src/methods/dft_method.cpp:454-463`), and shells with
  `l >= 4` remain rejected.
- ECP density fitting still requires an explicit ECP-free auxiliary basis;
  nonlocal VV10/rVV10 models remain excluded from the non-nonlocal `>96` AO
  wide-grid layout; non-FP64 CPU requests remain rejected (`precision="auto"` is
  CUDA-only).
- Scientific identity remains bound to exact resolved MethodIR and point-domain
  versions, never to display names.

## Evidence

- Central finite-difference verification across Cartesian/spherical f-shell CUDA
  Direct forces and CPU/CUDA ECP+D4 Direct & DF forces (with unconditional
  `Calculator.capabilities` discovery) in
  `tests/python/test_unified_direct_f_and_ecp_forces.py`.
- Native force admission, convergence, and finite-force execution coverage for
  scaled full-range PBE37 hybrids across Direct/DF UKS and scalar-ECP CPU routes
  (`tests/python/test_native_uks_forces.py`, `tests/python/test_ecp_public_cpu.py`).
- Native CPU batch negative-control verification for energy-only range-separated
  PBE graphs (`tests/native/test_dft_integral_sources.cpp`).

## Consequences

- Closes the remaining artificial capability mismatches between `Calculator`
  discovery, prepared-batch force eligibility, and native force execution while
  preserving every explicit numerical and angular-momentum boundary.

## Revisit when

- Catalog range/VV10 CUDA Direct force recipes are qualified for `l = 3` shells,
  or native CPU range-separated exchange derivatives are introduced.

## References

- PR #3683 (`refactor/unify-remaining-dft-gaps`)
- `.agents/notes/implemented/architecture/2026-12-13-orthogonal-dft-functional-capabilities.md`
- `src/methods/dft_method.cpp`, `src/dft/cuda_ks.cpp`, `src/scf/cuda/direct_jk.cpp`
- `python/generativeqc/_calculator_execution.py`, `python/generativeqc/ks.py`
