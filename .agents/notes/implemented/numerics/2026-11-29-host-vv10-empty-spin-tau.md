# Decision: Continue the host meta-GGA energy at empty-spin tau

Status: implemented
Date: 2026-11-29

The direct B97M-V and GAS22 points can give a very large kinetic-density
tangent when a spin is exactly vacant. Such a tangent can fail SCF
eigenframe validation even while the occupied density remains physical.
Use a smooth continuation at the Libxc 7.0 work tau threshold of 1e-20,
before differentiating the energy. The continuation is the identity away
from the threshold; the empty-spin limit has no spurious tau tangent.
No SCF residual check, functional coefficient or force precision changes.

Qualification: H2+ energies and analytic forces against PySCF at matched
grids, LiH/LiH+ regression, and H2/H2+ WASM reconverged force comparisons.
