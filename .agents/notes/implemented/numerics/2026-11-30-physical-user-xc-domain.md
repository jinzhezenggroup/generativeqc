# Decision: Prove the physical domain of custom scalar XC before molecular admission

Status: implemented
Date: 2026-11-30

## Problem

The bounded polynomial endpoint did not express common physical exchange
potentials or validate native feature Hessians for sigma/tau. The generated
Libxc CUDA path also excludes empty spin: its projected work variables cannot
certify the derivative of the original energy under an empty-spin birth.

## Decision

Keep the polynomial serialization and its semantic hashes. The optional v4
language lowers a small set of statically recognized scalar Array API expressions
to Graph. It opts into conservative sign proofs instead of assuming a derived
range is valid; checks on syntax precede simplification, so multiplication by
zero cannot hide a mathematically undefined operation. Generated programs check
finite reachable intermediates before publishing, since a reciprocal of an
overflowed value can otherwise produce a seemingly valid zero.

Require the energy and first derivatives on the full admissible mathematical
feature domain, including zero spin, before compiling molecular artifacts.
For example, a fractional Slater power has a finite first derivative at zero
but a singular feature Hessian. Keep that distinction: standalone order-two
programs do not confer a nuclear Hessian capability, and evaluating a singular
point fails without clipping or partial publication. The CPU point ABI accepts
the same ordered sigma and tau fields, and validates the signed sigma Gram bound.

Unlike the Libxc work-domain provider, the user point ABI differentiates the
unprojected features. Apply empty-spin CUDA admission only to that provider;
leave the built-in guard intact. Keep the force and SCF consumers unchanged.

## Qualification

- A/B: round-trip v2/v3/v4 source identity; reject dynamic Python and undefined
  division even if discarded; compare native gradients/Hessians to hand
  derivatives; separate finite first derivatives from singular second derivatives.
- C/D/E: qualify directly integrated LDA/GGA/meta-GGA energies, physical Fock,
  density and complete forces by libcint, NumPy, Libxc and reconverged central
  differences. The Slater and PBE exchange controls use the same quadrature
  with a separately converged reference. The PBE formula explicitly shifts rho
  by `1e-24 bohr^-3`, so it is not an exact statement about the vacuum limit or
  a qualification of correlation. The empty-spin physical birth Fock of the
  exchange controls is independently `H + J`, not Libxc's projected potential.
- F: CPU/CUDA force and energy, force differences on moved geometry, physical
  empty-spin Fock for coupled custom formulas, device workspace and stationary
  point work; record endpoint time, process high-water RSS and transfer counts
  in optional JUnit output (not a performance improvement claim).
- G: executable API and per-backend boundaries in
  `docs/developer/custom_xc_expressions.md`.

```sh
python -m pytest -q tests/python/test_xc_user_expression{,_program,_scf}.py \
  tests/python/test_ks_options.py tests/python/test_ks_diagnostics.py
python tools/check_compiler_structure.py
# Configure the staged CUDA inventory and compiler variables in the linked guide.
srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 --time=00:10:00 \
  python -m pytest -q tests/python/test_xc_user_expression_scf.py -k cuda_native \
  -o junit_family=xunit1 --junitxml=/tmp/user-xc-cuda.xml
```

## Revisit when

Derive a new admissible domain explicitly before adding operations that need
piecewise continuation or a different tail policy. Do not admit native molecular
second derivatives by substituting finite-difference or Libxc work derivatives.
