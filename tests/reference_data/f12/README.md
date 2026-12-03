# Independent F12 geminal integral reference fixtures (#3198)

This directory stores pinned independent reference fixtures for two- and
three-center explicitly correlated F12 geminal integrals and their analytic
first nuclear derivatives:

- `psi4_geminal_coefficients.json`: six-Gaussian Slater-type geminal fit
  exponents (bohr⁻²) and signed coefficients from Psi4 1.11
  `MintsHelper.f12_cgtg(beta)` for β = 0.9, 1.4, and 2.2 bohr⁻¹. Used by
  `tests/python/test_f12_radial_integrals.py` to integrate the fitted radial
  functions directly in real space without reusing native fit constants.
- `libint_df_primitives.json`: independent unnormalized Cartesian two- and
  three-center geminal integrals and center derivatives evaluated with
  Libint2 across nine component signatures through orbital `g` and auxiliary
  `h` (including `ggh`), covering `f`, `f/r₁₂`, `f²`, and `∇₁f·∇₁f` for all
  three Slater ranges.
- `libint_contracted_full_shells.json`: contracted normalized shell-level
  projections (including pure `d`/`g` spherical transformations and dense
  external weights on full Cartesian shells) and center derivatives evaluated
  with Libint2 using `cc-pVDZ-F12` and `aug-cc-pVTZ-RI` basis records.

## Running verification

```sh
PYTHONPATH=python:. pytest -q \
  tests/python/test_f12_radial_integrals.py \
  tests/python/test_f12_df_integrals.py \
  tests/python/test_f12_contracted_integrals.py
```

For real-GPU qualification (run via Slurm `srun` on an allocated GPU):

```sh
GENERATIVEQC_TEST_CUDA=1 PYTHONPATH=python:. pytest -q \
  tests/python/test_f12_radial_integrals.py \
  tests/python/test_f12_df_integrals.py \
  tests/python/test_f12_contracted_integrals.py
```
