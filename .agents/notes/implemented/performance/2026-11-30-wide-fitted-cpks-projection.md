# Decision: bound wide fitted CPKS projections by their panels and arithmetic

Status: implemented
Date: 2026-11-30

The wide semilocal Hessian grid can admit more than 256 AOs (#3291), but the
fitted transition seed and its overlap-density RHS still refused that order.
Without the complete seed, the larger resident operator is not available,
and the physical iterative path may fail to publish the matrix.

Bound the fitted AO-to-MO transform and XC Gram work together. Separately
charge the fitted AO gather, both AO-to-OV contractions, whitening, and
Coulomb Gram update. The existing device lease continues to govern live panel
and operator bytes. Retain signed BLAS argument limits and use size-sized
pointer offsets. The auxiliary-function extension in #3295 is separate.

For the optional r²SCAN overlap-density RHS, charge the full frozen-overlap
audit and all four GEMMs. Quote its entire typed arena before allocating the
atom-offset table or any device storage. Offsets still require atom-contiguous
Cartesian s/p columns, and bytes alone never enable a different shell topology.
Keep the ordinary physical induced action when allocation or optional
projection refuses; the final physical residual remains mandatory. Do not
widen the distinct exact-Direct Coulomb certificate or its source residency.

## Qualification

On RTX 5090, compose the wide-grid change with each response arm. Use 26 H in
13 dimers (1.42 Bohr bonds, 5.8×5.4 Bohr center lattice with a 0.08 Bohr z shift
per dimer), each with the contracted H cc-pVDZ s shell and p exponents 0.34,
1.16, and 3.95; fit with two H def2-universal-JKFIT s shells and one p exponent
0.75 per atom. A `24 × 4 × 8` quadrature gives 19,968 points with 260 orbital
and 130 auxiliary functions. Both arms use the same native FP64 tolerances and
bounded leases.

The candidate completed 78 directions in 24.11 s, with 78 physical residual
checks and 156 induced Focks. It used the projected metric RHS and retained no
numerical host fallback. Two fourth-order differences of independently
reconverged SCF energies agreed with the unsymmetrized Hessian curvatures to
`6.29e-8` and `1.55e-7` Ha/Bohr²; the raw symmetry gate was `2e-8`. The control
did not publish a Hessian, so this is not an endpoint speedup ratio. The
molecular run is manual; the existing host budget fixture covers exact budget
edges without allocating a large arena.
