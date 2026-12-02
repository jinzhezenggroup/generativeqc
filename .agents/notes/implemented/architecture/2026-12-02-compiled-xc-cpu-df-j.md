# Decision: Bind CPU DF-J independently of the compiled XC point module

Status: implemented
Date: 2026-12-02

The explicitly compiled expression still supplies only the energy density and
feature derivatives. The prepared native KS owner admits strict-FP64 CPU RKS
with explicit all-electron Cartesian orbital/auxiliary bases and reuses its
existing fitted Coulomb and analytic stationary derivative providers. Neither
the named hybrid capability path nor a Python DF/SCF/force fallback applies.
The final-state identity authenticates both the original expression and the
actual fitted rather than exact Fock provider. Automatic fitting, fitted UKS,
spherical DF and CUDA DF are not admitted here.

The targeted suite uses independent libcint AO, three-center and metric
integrals plus a NumPy spectral inverse and hand-evaluated semilocal quadrature.
It checks H2 and water, LDA/GGA/meta-GGA, original and moved geometries, physical
Fock/density, reconverged energy differences, and force translation. Each
accepted fixture is observably different from exact Coulomb at the same density.
All six molecular cases and three boundary cases passed against the locally
built CPU library; no new GPU qualification or performance claim is made.
