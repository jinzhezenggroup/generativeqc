# Decision: Inverse-Cholesky RI Whitening Retry and Unified Z <= 13 Shallow Semi-Core Policy

Status: implemented
Date: 2026-12-04

## Problem

Large-scale F12 focal qualification (#3529, tracked in #3532) surfaced four coupled numerical and admission failures:
1. Small-core Br (`ECP10MDF`) and I (`ECP28MDF`) spherical `g`-shell (`l = 4`) and singlet `("uhf", 1)` DF-UHF solves were rejected despite scalar MDF ECPs being spin-independent one-electron operators.
2. Unsegmented general-contraction heavy-halide bases padded with exact-zero coefficients caused ~300x CPU ERI blowup in single-atom Hückel initial-guess setup (`huckel.cpp`).
3. Ill-conditioned full-rank core-valence RI metrics (notably `Al` `aug-cc-pwCVTZ-RIFIT`, `cond(J) ~ 2–4e10`) either fell below `metric_relative_threshold = 1e-10` or exceeded the `2e-7` whitening residual guard under symmetric eigendecomposition `J^{-1/2}`.
4. Freezing `Al 2s2p` and applying additive DF-MP2 `ΔCV` systematically overcorrected `Al` thermochemistry by ~1–2 kcal/mol relative to correlating `2s2p` in the main valence space.

## Decision

1. Widen ECP quadrature AO jet codegen (`ecp.py`, `ecp_grid.py`, `ecp_projector.py`) and host/CUDA AO expansion buffers (`ecp_grid_cpu.hpp`, `ecp_cuda.cu`) through `g` (`l <= 4`, radix `5`, 6 Cartesian terms) while keeping `ECP_MAX_ORBITAL_ANGULAR = 3` in the Gaussian ECP IR unchanged. Admit spherical `g` and `("uhf", 1)` / `("uhf", 2)` strictly for qualified small-core Br/I scalar MDF ECPs in `src/scf/cuda/df_spin_domain.hpp` and `python/generativeqc/ecp.py`, keeping Cartesian, incomplete, non-Br/I, and higher-multiplicity ECPs fail-closed.
2. Prune `primitive.coefficient == 0.0` entries inside `atomic_problem()` (`src/scf/initial_guess/huckel.cpp`), preserving `NaN`/`Inf` and non-empty fallback.
3. Add `factor_density_fitting_metric_ri_whitener()`, `density_fitting_full_rank_inverse_response()`, and `density_fitting_ri_whitener_response()` in `src/integrals/density_fitting_metric.{hpp,cpp}` and wire them across `src/posthf/f12_corrections.cpp`, `src/posthf/f12_corrections_cuda.cu`, `src/posthf/f12_molecular.cpp`, `src/posthf/f12_molecular_uhf.cpp`, and `src/solver/orbital_stability.cpp`: in the full-rank RI regime (`metric_relative_threshold <= 1e-10`), try symmetric `J^{-1/2}` at `metric_relative_threshold` first; on ill-conditioned full-rank SPD metrics (`min_ev > max(1e-15, retry_relative_threshold * max_ev)`, default `retry_relative_threshold = 1e-12`), retry with inverse Cholesky `W = L^{-1}` under a strict `||W J W^T - I||_max <= 2e-7` guard and fail closed on truly rank-deficient metrics; when callers pass `metric_relative_threshold > 1e-10`, preserve explicit spectral truncation across all listed paths. Apply `J^{-1} = W^T W` in factored form `W^T (W x)` and pull back `B = W A^T` derivatives via exact `bar_A = W^T Y_B` and `bar_J = W^T K W` (`K = -sym(tril_{1/2}(Y_B B^T))`).
4. Add `F12FrozenCorePolicy` (`kF12FrozenCoreDefinitionVersion = 3`) in `src/posthf/f12_corrections.{hpp,cpp}` unifying `Na/Mg/Al` (`Z <= 13`) to freeze `1s` only (`1` orbital) so `ΔCV` vanishes identically on pure `Na/Mg/Al` systems, and short-circuit `n_frozen_cv == n_frozen_valence` in `compute_delta_cv_df_mp2_cpu`.

## Rejected alternatives

- Raising `ECP_MAX_ORBITAL_ANGULAR` globally in `ir.py`: rejected because the analytic Gaussian ECP lowering and public `resolve_ecp` contract for non-Br/I ECPs (such as `Na`) intentionally remain `l <= 3`.
- Lowering the symmetric eigendecomposition cutoff to `1e-12` without inverse Cholesky: rejected because symmetric `J^{-1/2}` loses FP64 accuracy (`~1e-6` residual) at `cond(J) ~ 3e10` and fails the `2e-7` whitening guard.
- Dropping small auxiliary modes silently on `Al` RI metrics: rejected because mode dropping changes the RI Hamiltonian and breaks derivative continuity near the cutoff.

## Invariants

- Truly rank-deficient RI metrics (`min_ev <= max(1e-15, retry_relative_threshold * max_ev)`) and failed whitening residual checks (`> 2e-7`) must remain fail-closed.
- Cartesian `g`, incomplete ECP (`ecp_core != 0` with empty `ecp_terms`), non-Br/I ECP `g`, and `multiplicity > 2` ECP `g` must remain fail-closed.
- `f12_frozen_core_orbitals_for_atom` must keep `Na`, `Mg`, and `Al` at `1` frozen spatial orbital across `ValenceFrozenCore`, `ValenceFrozenCoreSpd`, and `CoreValenceActive`.

## Evidence

- `generativeqc_f12_3529_tests`:
  - HBr `ECP10MDF` spherical-`g` ECP integral `d/dR` FD max error `4.81e-10`.
  - Hückel 15-zero-padded vs segmented density parity `0.0` (exact).
  - Ill-conditioned `AlH3`, `AlF3`, `AlCl3`, `Al2F6` (`cond(J) = 8.7e9 .. 1.9e10`): inverse-Cholesky residual `3.7e-8 .. 1.7e-7 <= 2e-7`, PySCF 2.14.0 oracle energy parity `2.56e-12 .. 1.80e-9 Eh`, two-step Richardson FD force parity `1.07e-9 .. 5.21e-9 Eh/bohr <= 1e-8`.
  - `AlH3` unified `Z <= 13` `ΔCV = 0.0` and `l = 5` (`h`-shell) auxiliary DF-MP2 / DF-MP2-F12 verified end-to-end.
- `generativeqc_df_spin_admission_tests` (CPU + CUDA `sm_120` build) and Python suites (`test_ecp_ir.py`, `test_ecp_validation.py`, `test_df_uhf_error_details.py`, `test_huckel_initial_guess.py`, `test_huckel_df.py`): 132 passed.

## Consequences

- All F12 RI panels (`f12_corrections.cpp`, `f12_corrections_cuda.cu`, `f12_molecular.cpp`, `f12_molecular_uhf.cpp`, and `orbital_stability.cpp`) now share the single `density_fitting_metric.{hpp,cpp}` inverse-Cholesky retry and whitener/inverse pullback implementation.
- `generated_ecp_ao.cuh` grows modestly to cover `l = 4` Cartesian AO jets (radix 5).

## Revisit when

- Additional heavy elements beyond Br/I are qualified for small-core spherical `g` ECP DF-UHF.
- Auxiliary `i`-shell (`l = 6`) CUDA kernels are ever required for new basis families.

## References

- Issues #3529, #3532, #3197, #3204, #3205
- `src/integrals/density_fitting_metric.{hpp,cpp}`, `src/posthf/f12_corrections.{hpp,cpp}`, `src/scf/cuda/df_spin_domain.hpp`, `src/scf/initial_guess/huckel.cpp`, `tests/native/test_f12_3529.cpp`
