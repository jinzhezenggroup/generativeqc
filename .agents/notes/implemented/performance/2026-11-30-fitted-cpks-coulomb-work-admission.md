# Decision: bound the fitted CPKS Coulomb seed by work rather than auxiliary count

Status: implemented
Date: 2026-11-30

The complete fitted CPKS seed refused more than 512 auxiliary functions
even when the occupied–virtual projection and its temporary panels fit.
The seed visits one AO matrix per auxiliary function, transforms it to the
occupied–virtual space, whitens the auxiliary axis, then forms a Gram
matrix. Count the gather visits and the scalar products of all four GEMMs.
The 160 Gi work-unit budget covers the previous domain at the existing
256-AO boundary, without permitting an unlimited quadratic auxiliary axis.

Keep BLAS extents representable, compute panel offsets at native width,
and retain the existing aggregate device, transition workspace, XC replay,
stream authentication, and final independent physical-residual checks.
None of the ordinary fitted source or nuclear derivative budgets changes.

On RTX 5090, a 26-H r²SCAN demonstration used 104 orbital AOs, 520 fitting
functions, and an atom-major 24×4×8 grid. The orbital basis used the
contracted s and polarization p shells of H cc-pVDZ. Each fitting center
used the two H def2-universal-JKFIT s shells and p exponents 0.10, 0.27,
0.75, 2.1, 5.9, and 16.5. Dimers used 1.42 Bohr bond lengths and a
5.8×5.4 Bohr center lattice, with a 0.08 Bohr z shift per dimer.

The candidate completed 78 Cartesian directions in 13.26 s from fresh
SCF, including 78 strict physical checks and 156 induced Fock actions.
Two centered, fourth-order finite differences of independently reconverged
SCF energies agreed with Hessian directional curvatures to 5.99e-8 and
7.45e-8 Ha/Bohr²; the unsymmetrized result also passed a 2e-8 symmetry
gate. The old dense route did not publish a Hessian for this fixture,
so this evidence establishes admission and correctness, not a speedup
ratio. The fixture was manually exercised and is not default CI work.
