# Decision: Borrow compiled user LDA second derivatives from the native KS owner

Status: implemented
Date: 2026-12-02

## Decision

For #3424, a CPU RKS expression explicitly compiled for order two exports a
six-value polarized rho jet from the same Graph and binary as the order-one
Fock point. The native owner authenticates the original expression identity and
borrows that leaf under the same generation checks as its geometry, grid and
physical determinant. No process-global registry, Python CPKS, named XC
substitution or finite-difference production fallback is needed (#932/#933).

Both the fixed-grid induced Fock and the moving-grid XC rules use
`rho_a = rho_b = rho_total/2`. The RKS potential is `(Ea + Eb)/2`, and its
density derivative is `(Eaa + 2 Eab + Ebb)/4`. Moving-grid consumers apply
the same quadrature product rule as the existing physical-point domains.
Dense Hessians reuse the same stationary column assembly as the HVP.

## Invariants

The integral maps are selected independently of the user's XC identity. The
generic inventory default can contain exact exchange and is not a J-only
substitute. Build-time metadata identifies an already linked RKS Coulomb-only
map; no extra method graph is introduced. The live model must be the original
unscaled all-electron Direct CPU RKS FP64 expression, with no correction. The
optional leaf cannot widen first-order admission or enable UKS, gradients of
sigma/tau features, or CUDA second order.

## Evidence

The expression SCF tests compare the native rho jet with hand derivatives at
vacuum, empty alpha and empty beta, and at unequal positive spin densities.
They refuse singular or unqualified expressions and verify failure-atomic
point output. At two asymmetric HeH+ geometries, the HVP is compared to
central differences of independently reconverged first-order analytic forces.
The raw dense matrix must agree with the HVP, be symmetric, annihilate rigid
translations and meet the native CPKS residual threshold. The moved case also
replays the derivative on a reused prepared batch after a geometry change.
