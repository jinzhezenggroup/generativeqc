# Spherical d-shell Direct forces for WB97X RKS

The exact WB97X RKS Libxc recipe reuses the stationary point, moving-grid and
Pulay pullbacks, and the existing Direct full-range and long-range derivative
providers. The native d-shell selector requires the authenticated recipe,
strict FP64, an all-electron spherical basis, and fused order-3 XC grids. The
geometry and integral owners enforce their own capacity limits.

A shape-only stationary resource quote cannot distinguish five spherical d
components from six Cartesian ones. Spherical WB97X RKS d-shell force planning
requires the representation-aware stationary resource ABI and uses the same
native binding selection as preparation.

The opt-in CUDA test in `tests/python/test_libxc_range_cuda.py` uses spherical
6-31G(d) on water and exercises capped cold and warm native execution. Its
oracles are the PySCF moving-grid gradient and a centered difference of
independently reconverged energies. It also rejects Cartesian WB97X RKS and
spherical WB97X UKS d-shell force requests.

On one H100, five 4–23 atom structures at Treutler levels 3 and 5 agreed
with tight PySCF to `4.72e-12 Eh` and `1.62e-10 Eh/Bohr` across all force
components. In formaldehyde, all Cartesian components agreed with fresh
reconverged central differences to `8.38e-8 Eh/Bohr` at a `4e-4 Bohr` step
and `2.08e-8 Eh/Bohr` at a `2e-4 Bohr` step across both levels.

See issue #3444 and PR #3420.
