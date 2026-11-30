# Decision: Project fitted Coulomb symmetry on AO matrices, not fitting panels

Status: implemented
Date: 2026-11-30

The AO symmetry projector is self-adjoint and commutes with contraction over
the auxiliary index. Charge formation applies it to the spin-summed AO
density (and its tangent) before contracting with the raw source. Fock
formation applies it after contracting the auxiliary charge. In particular,
this does not assume that the accepted source and density are bitwise symmetric
or that the accepted whitening is itself symmetric.

The same compiler graphs supply launch schedules and work admission. The
256-AO/1216-auxiliary RKS reference falls from 962,611,586 to 485,050,754
affine visits without changing the 2^29 cap. Independent derivative and arena
limits remain; reference admission alone is not a full Hessian certificate.
The retained fitted charge and the raw-source cotangent convention do not
change. Hybrid and generic exchange graphs keep their existing schedule.
