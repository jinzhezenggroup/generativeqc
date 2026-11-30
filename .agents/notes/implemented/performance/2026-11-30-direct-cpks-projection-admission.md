# Decision: Charge complete CPKS transition workspaces to their lease

Status: implemented
Date: 2026-11-30

The complete pure-Coulomb RKS projection refused a transition workspace over
512 MiB, even when the authenticated dense Hessian transaction had more memory
left. For example, at 260 AOs and 13 occupied orbitals the direct pair-by-rotation
intermediate alone requires about 831 MiB, before adding transform scratch.
The complete fitted projection also used a fixed allowance: 128 MiB above
128 AOs, and the ordinary 24 MiB allowance at smaller AO counts in the wide
owner. A 128-AO, 32-occupied, 608-auxiliary shape needs 30,048,256 bytes for its
transition workspace while fitting the affine, grid and fitted Coulomb work
budgets. The old allowance could reject the projection even with free memory.

Keep the grid, transform, and repeated-gather work bounds. For either complete
projection, charge the exact
transition workspace after the mandatory buffers, dense CPKS matrix, and
resident integral rows have been funded. The enclosing lease and the response
owner both still bound the allocation. If the rows or workspace are unavailable,
or the projected operator fails its independent physical residual audits, keep
the existing bounded physical response path. The ordinary, incomplete
transition builder still uses its separate, smaller allowance.

The dense-J producer and its admission are separate. In particular, this does
not change the Direct ERI replay budget or extend the domain of the old compact
producer's error certificate; see #3301 for the windowed resident pair producer
and its separate AO admission. Full molecular Hessians remain local
qualification, not a default CI workload.
