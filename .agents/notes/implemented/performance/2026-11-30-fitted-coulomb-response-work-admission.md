# Decision: Admit fitted Coulomb response by the work of the selected provider

Status: implemented
Date: 2026-11-30

The wide restricted pure-Coulomb response already uses a symmetric AO panel
and four BLAS matrix-vector products. Preparation nevertheless had to admit
the unused generated map's whole affine schedule first. A 256-AO, 1216-auxiliary
shape was refused at that gate, although the library path fits its own
existing affine and product budgets.

Quote the two symmetry passes and four products against the existing caps,
including the shared assembly work. The generated fallback keeps its original
limit and has its own layout. If the generated path does not fit, the owner
requires the bounded, bound-stream BLAS provider before it audits the reference
Fock or publishes a response action. Neither the kernel arithmetic nor the
strict physical residual validation changes.
