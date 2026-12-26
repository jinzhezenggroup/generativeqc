# Decision: Closed-form SR moments recurrence, periodic RS-GDF 3c-SR caching/screening, and periodic Becke spatial pre-filtering

Status: implemented
Date: 2026-12-25

## Problem
Dense periodic solid-state KS-DFT calculations (and CI shards `python (core-a)` / `python (core-f)`) spent the majority of wall-clock time in three hot loops:
1. Per-quadrature-point Gauss-Legendre integration inside `range_moments_erfc` (`src/integrals/range_moments.hpp`) for every short-range (SR) three-center Boys/erfc auxiliary integral.
2. Repeated inner-loop evaluation of auxiliary primitive cutoffs, `search_erfc_cutoff`, and unscreened orbital-pair lattice translations in periodic RS-GDF 3-center SR assembly and gradients (`src/integrals/periodic_gaussian.cpp`).
3. Dense `O(N_pts * N_atoms^2)` all-pairs Becke fuzzy-cell partitioning over distant periodic image centers (`src/dft/periodic_rks.cpp`).

## Decision
1. **SR moments (`src/integrals/range_moments.hpp`)**:
   - Evaluate `range_moments_erfc` via the exact Boys-difference / upward-downward recurrence `G_n(T, tau) = F_n(T) - theta^(2n+1) F_n(theta^2 T)` when `T` and `theta` are in the stable regime, with an explicit numerical guard falling back to adaptive Gauss-Legendre quadrature when catastrophic cancellation or high-order upward instability could erode double-precision accuracy (`< 1e-13`).
2. **Periodic RS-GDF 3c-SR (`src/integrals/periodic_gaussian.cpp`)**:
   - Pre-screen orbital-pair lattice translations using a conservative radius bound `prim_tr_b_break_sq = (sqrt(prim_ab_cut_sq) + half_diag)^2` on sorted translations so inner loops exit early without discarding any image within cutoff.
   - Hoist per-auxiliary-primitive `pcut_sq`, `inv_eff_w2`, `tr_c_break_sq`, and `pre_factor` out of the `tr_b`/`tr_c` lattice loops, and skip only primitives whose `max|aux_h_contracted| * |cp| <= 1e-22` (including `|cp|` so tight high-L normalized primitives whose bare Hermite entries scale as `(2*gp)^(-l)` are never falsely discarded).
3. **Periodic Becke partitioning (`src/dft/periodic_rks.cpp`)**:
   - Pre-filter candidate periodic image centers by distance before the inner `O(M^2)` pairwise Becke product while preserving exact atomic partition weights on dense periodic grids.

## Rejected alternatives
- **Unconditional upward recurrence for all `(T, theta, n)`**: rejected because `F_n(T) - theta^(2n+1) F_n(theta^2 T)` suffers catastrophic cancellation when `theta -> 1` or small `T`, and upward recurrence loses digits at small `T` for high `n`.
- **Screening auxiliary primitives on bare `max|aux_h_contracted| > 1e-18` without `|cp|`**: rejected because tight high-angular-momentum auxiliary primitives have small bare Hermite entries (`~ (2*gp)^(-l)`) compensated by large normalization coefficients `cp`.

## Invariants
- `range_moments_erfc` must match independent adaptive quadrature to double precision across all `(T, theta, n)` regimes (`tests/python/test_range_moments_native.py`).
- Periodic RS-GDF energy, forces, and stress must agree with independent finite differences and PySCF RS-GDF references within established tolerances.
- Periodic Becke quadrature electron counts and XC energies/gradients must remain invariant under image pre-filtering.

## Evidence
- `tests/python/test_range_moments_native.py`: exact parity across recurrence and quadrature fallback regimes.
- GitHub Actions CI endpoint timings on PR #3848: `python (core-f)` reduced from `27m44s` to `11m08s`; `python (core-a)` reduced from `21m06s` to `13m41s`, with all 41 checks passing.

## Consequences
- Adds modest precomputed per-primitive scratch arrays and explicit regime thresholds in `range_moments.hpp` and `periodic_gaussian.cpp` in exchange for a 5x–7x speedup on dense periodic solids.

## Revisit when
- Higher angular momentum (`l > 6`) or extended-precision periodic integral paths are introduced, which may require tightening or recalibrating the recurrence/quadrature handoff thresholds.

## References
- PR #3848 (`perf/periodic-sr-moments-rsgdf-becke`)
- `src/integrals/range_moments.hpp`
- `src/integrals/periodic_gaussian.cpp`
- `src/dft/periodic_rks.cpp`
- `tests/python/test_range_moments_native.py`
