# Decision: Lower directly registered Libxc CAM points through named MethodIR

Status: implemented
Date: 2026-11-29

The bulk inventory intentionally does not expose hybrid XC callbacks as whole
functionals. Named ωB97 and ωB97X compile the pinned copy-CAM registration's
semilocal expression separately from the authenticating MethodIR exchange
terms. C field order owns the coefficient array; the trailing alpha, beta and
omega are not copied into it. D4 continues to use its own independent owner.

Compare against PySCF/Libxc on the same Treutler/Lebedev level and pruning
policy. Even at matching basis and geometry, comparing adjacent grid levels
changed the LiH forces by up to 7.2e-5 Hartree/bohr, while same-grid differences
for the inspected range cases were near 1e-8 Hartree/bohr. The regression also
requires agreement with independently reconverged displacements and isolated
D4 energy and force contributions for both spin layouts.
