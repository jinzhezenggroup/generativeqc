# Decision: Admit split fitted nuclear actions without the combined map

Status: implemented
Date: 2026-11-30

The dense pure-Coulomb Hessian can request the fitted Fock direction and
source-weight direction independently. It previously required a budget for
the combined derivative even when neither consumer requested it. For a
200-AO, 950-auxiliary full-rank fit, reference preparation and both independent
actions fit the existing wide Hessian affine cap; the combined action does
not.

The opt-in split consumer can now admit the two compiler-emitted maps against
the original per-action caps and reserve the maximum scratch across the
reference and partitions. Each submitted action still charges its own work.
An explicit combined request is rejected if that map did not fit. The
reference, hybrid, fixed-rank spectral, and default combined-only contracts
remain unchanged.
