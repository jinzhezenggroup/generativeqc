# Closed-Shell RHF Stability, Dense Davidson Seeding, Cross-Basis Warm-Start, and Scale-Aware Reference Tolerances (#3528)

## Context

Tracking issue `#3532` (child `#3528`) addresses four numerical robustness gaps uncovered across ~1,400 main-group and heavy-halide F12 focal calculations (`ha-[D,T,Q]-F12`):

1. Closed-shell `DF-RHF` without `RHF->RHF` internal stability verification and downhill saddle restarts silently converged to excited closed-shell saddles (10–300 kcal/mol errors).
2. Unit-seed-only Davidson stability search (`max_subspace_directions = 60`) had a 61+D orthogonal negative-curvature blind spot when negative modes sat behind high orbital-energy-gap diagonals or rotated pairs.
3. Independent cold SCF solves per focal slot allowed single-cardinal root jumps (`D -> T -> Q`, `CCSD(T)`, `ΔCV`, `ΔSR`) and lacked zero-iteration multireference/monotonicity diagnostics.
4. Fixed `1e-8` AO tolerances in `validate_physical_reference()`, `preserve_fock_symmetry()`, and extended DF Fock validation rejected valid diffuse (`cond(S) ~ 1e7`) references whose invariant MO-space Pulay projection held to `<= 1e-10`.

## Decisions & Invariants

- **Internal `RHF->RHF` stability without UHF switching (`src/solver/orbital_stability.{hpp,cpp}`)**:
  - Implemented `apply_df_rhf_stability_hessian` (singlet `A+B`, Coulomb `+4`, exchange `-1`) and read-only `apply_df_rhf_external_stability_hessian` (triplet `RHF->UHF`, Coulomb `0`, exchange `-1`).
  - `run_df_rhf_with_stability_cpu` searches multi-angle orthogonal rotations `{±0.05, ±0.15, ±0.35, ±0.7, ±1.1}` and applies a damped Fock mixing warmup when unconstrained DIIS snaps back onto an unstable saddle, up to 6 restarts, while keeping the reference strictly closed-shell RHF.
  - `f12_molecular.cpp` delegates closed-shell DF-RHF to `run_df_rhf_with_stability_cpu` rather than maintaining a duplicate SCF loop.

- **Dense multi-sign Davidson seeding + orthogonal-complement probe (`check_internal_stability_operator`)**:
  - Kept the exact `#3203` 60D full-space certification boundary (`complete_space_limit = 60`) and `InconclusiveSubspaceLimit` contract whenever `basis.size() < n` and all Ritz values are positive.
  - Raised default `max_subspace_directions = 96`, added 4 deterministic inverse-diagonal-weighted multi-sign dense seeds, tracked up to 3 lowest Ritz roots, and added an 8-iteration orthogonal-complement confirmation probe when an incomplete search converges to a positive Ritz value.

- **Cross-basis occupied-subspace warm-start & zero-reference gates (`src/posthf/f12_focal.{hpp,cpp}`, `f12_ccsd.{hpp,cpp}`)**:
  - `project_occupied_subspace_density_cpu` projects `C_occ_src` into `obs_dst` via `integrals::cross_overlap`, inverts `S_dst` in its linearly independent eigenspace, Löwdin-orthonormalizes in the `S_dst` metric, and produces an idempotent AO spin-orbital density `D_dst = C_occ_dst C_occ_dst^T` (`tr(D_dst S_dst) = n_occ`).
  - `execute_f12_focal_cpu` cascades the projected primary-slot density to `high_cardinal_slot`, `ccsd_slot`, `delta_cv_slot`, and `delta_sr_slot` with safe fallback to cold start on convergence failure.
  - Exported zero-iteration Lee-Taylor `T1 = ||t1_spatial||_F / sqrt(n_occ)`, Janssen-Nielsen `D1 = sigma_max(t1_spatial)`, `max|t1|`, `max|t2|`, `homo_energy`, `lumo_energy`, `<S²>`, and size-intensive sanity gates A/B/C/D (including soft `hf_unbound_anion` when `charge < 0 && homo_energy > 0`).

- **MO-space Pulay & scale-relative AO guards (`src/scf/rhf.cpp`, `src/scf/fock_symmetry.hpp`, `src/posthf/f12_molecular.cpp`)**:
  - `validate_physical_reference()` bounds both the invariant MO-space Pulay projection `(SC)^T (W - W_expected) (SC)` (`<= 1e-8 * max_occ_eps`) and scale-relative AO error (`<= 1e-8 + 1e-9 * max|W_expected|`).
  - `preserve_fock_symmetry()` uses `max(1e-12 * max|F|, 1e-12 * max(1, |F_ij|, |F_ji|))`.
  - `validate_and_symmetrize_extended_df_fock_cpu()` uses `fock_tol = 2e-8 + 2e-10 * max(1, max|eps_obs|)` for symmetry/virtuals while holding occupied-row reproduction at `<= 2e-8`.

## Conditions for Revisiting

- If future UHF F12 focal workflows (`#3530`) extend `execute_f12_focal_cpu` to open-shell `multiplicity > 1`, `project_occupied_subspace_density_cpu` and `F12FocalDiagnostics` should be paired with per-spin (`alpha`/`beta`) projection and exact `<S²>` / `Δ<S²>` reporting from `run_df_uhf_with_stability_cpu`.
