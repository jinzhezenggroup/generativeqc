# Independent F12 Reference Fixtures (#3197–#3200)

This directory stores pinned independent scientific reference fixtures (Libint2
and Psi4 1.11) used exclusively as offline oracles in unit, AOT, and GPU parity
tests. Production compiler emitters and generated native kernels have zero
runtime dependence on Libint2, Psi4, or these files.

## Geminal Integral & Nuclear Derivative Fixtures (#3198)

- `psi4_geminal_coefficients.json`: six-Gaussian Slater-type geminal fit
  exponents (bohr⁻²) and signed coefficients from Psi4 1.11
  `MintsHelper.f12_cgtg(beta)` for β = 0.9, 1.4, and 2.2 bohr⁻¹.
- `libint_df_primitives.json`: independent unnormalized Cartesian two- and
  three-center geminal integrals and center derivatives evaluated with Libint2
  across nine component signatures through orbital `g` and auxiliary `h`
  (including `ggh`), covering `f`, `f/r₁₂`, `f²`, and `∇₁f·∇₁f`.
- `libint_contracted_full_shells.json`: contracted normalized shell-level
  projections (including pure `d`/`g` spherical transformations and dense
  external weights) and center derivatives evaluated with Libint2 using
  `cc-pVDZ-F12` and `aug-cc-pVTZ-RI` basis records.

## Electronic & Density-Fitting Fixtures (#3199–#3200)

- `psi4_cabs_singles.npz`: Canonical HF+CABS singles Fock blocks, amplitudes,
  and energies for `he`, `h2`, `h2_df`, and `water_df`.
- `psi4_restricted_pairs.npz`: Restricted closed-shell MP2-F12/3C(FIX) `V`,
  `X`, `B`, `C`, and pair energies for reference diagonal/off-diagonal pairs.
- `psi4_h2_molecular_pair.npz`: Molecular density-fitted H₂ (`occ=1, obs=18,
  ri=62, aux=92`) MP2-F12/3C(FIX) pair data and intermediates.
- `psi4_h2_triplet_projected.npz`: Unrestricted same-spin triplet MP2-F12/3C(FIX)
  projected H₂ reference pair data.
- `psi4_nh2_uhf_mixed_pair.npz`: Unrestricted open-shell NH₂ opposite-spin
  MP2-F12/3C(FIX) mixed-spin pair data (including cross-spin overlap $S_{\alpha\beta}$).
- `psi4_h2_robust_df.npz`: Dunlap robust density-fitting reference intermediates
  (`f12`, `f12_squared`, `f12_over_coulomb`, `v`, `x`, `g`) for H₂ (`aux=92, ri=62`).
- `psi4_water_robust_df.npz`: Dunlap robust density-fitting reference
  intermediates (`f12`, `f12_squared`, `f12_over_coulomb`, `v`, `x`, `g`) for
  H₂O (`occ=5, obs=48, ri=158, aux=198`, HOMO `orb=4`).
