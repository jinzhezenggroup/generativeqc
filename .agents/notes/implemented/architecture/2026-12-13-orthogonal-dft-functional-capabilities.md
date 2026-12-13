# Decision: Orthogonalize DFT functional capability admission across execution tiers

Status: implemented
Date: 2026-12-13

## Problem

DFT functional capabilities on `master` had diverged across four execution tiers
(five curated `SemilocalFamily` codes, the `split_hybrid` registry for M06-2X/MN15,
automatic Libxc registrations, and custom XC expressions) and across over 160
per-functional dispatch/whitelist sites. As a result, structurally identical
calculations behaved inconsistently:

- CUDA Direct spherical f-shell analytic forces were gated by three separate
  functional whitelists (`exact_spherical_pbe_rks_f`, `exact_spherical_wb97mv_f`,
  `exact_spherical_automatic_f`), blocking LDA, PBE UKS, PBE0, B3LYP, M06-2X,
  MN15, and dispersion-bearing variants even though they share the same linked
  through-f Direct derivative source and stationary pullback.
- Scalar ECP Direct/DF forces were blocked for R2SCAN (`stationary_ecp_gradient=false`),
  M06-2X/MN15, and automatic Libxc, and CPU/CUDA ECP density fitting maintained
  functional whitelists despite ECP living purely in the one-electron Hamiltonian.
- `COSX-v1` (CUDA RI-J + seminumerical K) hardcoded `Pbe || B3lyp` and rejected
  all other full-range global hybrids (`M06-2X`, `MN15`, `r2SCAN0`, `B3PW91`, etc.),
  and `validate_split_hybrid_descriptor()` rejected strict-FP64 CPU execution for
  M06-2X/MN15 even though host `SemilocalPointProgram` evaluators already existed.
- Standalone `r2SCAN+rVV10` CUDA forces were blocked by Python capability checks
  even though `NATIVE_RVV10_PROFILES` and `CudaStationaryController` already linked
  and handled `Vv10Variant::rvv10`.
- >96 AO wide-grid CUDA Hessian and `wide_action` iterative CPKS whitelisted
  `LDA`/`PBE`/`B3LYP`/`R2SCAN` while excluding enabled variational 5-axis mGGA
  split hybrids (`M06-2X`, `MN15`) that share the exact same 10-feature stationary
  action contract as `R2SCAN`.

## Decision

Decompose KS-DFT capability admission orthogonally by mathematical operator and
verified runtime contract rather than by functional name:

1. **Direct spherical f-shell forces & ECP Direct/DF forces**:
   - Use one structural predicate (`exact_spherical_f`) for all-electron,
     device-fused, strict-FP64 (or strict-closing AUTO on non-automatic models)
     spherical l=3 Direct forces, and pass basis representation via
     `generativeqc_resource_ks_stationary_cuda_v3` for every Direct l=3 model.
   - Enable `stationary_ecp_gradient` for R2SCAN and admit scalar ECP Direct/DF
     forces orthogonally across curated, split-hybrid, and automatic Libxc
     full-range models when supplied with an explicit ECP-free auxiliary basis.
2. **COSX-v1 & CPU split hybrids**:
   - Generalize `cosx_ks_fock_matches`, `run_program_cosx_{rks,uks}`, and COSX
     force assembly to any full-range global hybrid with a host XC evaluator
     (curated PBE0/B3LYP, host split-hybrid M06-2X/MN15, and automatic Libxc
     global hybrids).
   - Admit strict-FP64 CPU Direct/DF execution for M06-2X and MN15 via their
     existing host stationary point programs in `validate_split_hybrid_descriptor`.
3. **Standalone r2SCAN+rVV10 forces & additive dispersion**:
   - Expose standalone Direct/DF CUDA forces for canonical `r2SCAN+rVV10` and
     admit catalog-backed additive D3/D4 dispersion orthogonally across all
     qualified CUDA Hessian electronic models.
4. **>96 AO wide-grid CUDA Hessian / `wide_action` CPKS**:
   - Generalize `supports_wide_cartesian_grid()`, `transition_axes()`,
     `can_seed_direct_operator()`, and `correct_stationary_transition_tile<domain>`
     to cover every non-VV10 canonical semilocal/global-hybrid and enabled
     variational split-hybrid point model (`LDA`, `PBE`/`PBE0`, `B3LYP`,
     `R2SCAN`, `M06-2X`, `MN15`), while keeping nonlocal VV10/rVV10 excluded.

## Rejected alternatives

- **Blindly enabling mixed precision (`AUTO`/FP32), incremental XC, or automatic
  Libxc second derivatives without $C^2$/precision qualification**: rejected.
  Highly nonlinear mGGAs can lose SCF/force accuracy under mixed precision, and
  arbitrary Libxc formulas may have non-smooth or singular second derivatives at
  vacuum/full-spin boundaries. Mechanisms are unified, while numerical domain
  and precision qualification remain explicit fail-closed gates.
- **Per-functional copy-paste wiring for each newly requested functional**:
  rejected because it duplicates maintenance across 15+ files per functional.

## Invariants

- Explicitly enforced invariants remain: ECP density fitting requires an
  explicit ECP-free auxiliary basis; nonlocal VV10/rVV10 models remain excluded
  from the non-nonlocal >96 AO wide-grid layout; non-FP64 CPU requests remain
  rejected (`precision="auto"` is CUDA-only); and unimplemented higher-l Direct
  shells (`l >= 4`) remain rejected.
- Cartesian f-shell CUDA Direct forces, scalar-ECP + D4 dispersion forces, and
  arbitrary scaled full-range PBE hybrids on CPU ECP were subsequently unified
  so all-electron Direct forces cover both Cartesian and spherical shells
  through f across all linked functionals.
- Scientific identity remains bound to exact resolved MethodIR and point-domain
  versions, never to user-facing display names.

## Evidence

- Static boundary and contract suites (`check_compiler_structure.py`,
  `check_native_api_boundaries.py`, `check_native_api_contracts.py`,
  `report_cuda_ownership.py --check`, `check_electronic_structure_boundaries.py`,
  `check_provider_selection_boundaries.py`, `check_scf_structure.py`).
- Independent central finite-difference and PySCF/Libxc oracles across CPU and
  Slurm-allocated RTX 5090 GPUs (`test_unified_direct_f_and_ecp_forces.py`,
  `test_unified_cosx_and_split_hybrid_cpu.py`,
  `test_unified_rvv10_and_dispersion.py`,
  `test_wide_hessian_split_hybrids_cuda.py`, and native C++ probes).

## Consequences

- Eliminates functional-name whitelists across Direct f-shell forces, ECP
  Direct/DF forces, COSX-v1 global hybrids, CPU split hybrids, r2SCAN+rVV10
  standalone forces, and >96 AO wide-grid CUDA Hessians.
- Future functionals added to the automatic Libxc or variational stationary
  registries inherit these orthogonal capabilities automatically once their
  point evaluator and domain contract are satisfied.

## Revisit when

- Laplacian-dependent meta-GGA ingredients (`lapl`) or a generic runtime-compiled
  $C^2$ CUDA Hessian point ABI for arbitrary Libxc registrations are introduced.
- Additional nonlocal VV10/rVV10 pair schedules support >96 AO wide-grid layouts.

## References

- PR series: `refactor/unify-direct-f-and-ecp-forces`,
  `refactor/unify-cosx-and-split-hybrid-cpu`,
  `refactor/unify-rvv10-forces-and-dispersion`,
  `refactor/unify-wide-grid-cuda-hessian`.
- `docs/user/libxc.md`, `docs/user/dft_density_fitting.md`, `docs/user/hessians.md`.
