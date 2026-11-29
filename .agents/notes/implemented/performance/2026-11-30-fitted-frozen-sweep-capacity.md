# Decision: Admit fitted frozen sweeps by source work and packed keys

Status: implemented
Date: 2026-11-30

The optional CUDA ωB97M-V fitted Hessian sweep previously fell back to raw
nuclear replay at 4096 atoms, orbital shells or auxiliary shells. None of
these extents is a fixed storage dimension of the sweep.

Keep the bounded three-center group policy. Apply the same group allowance
independently to the triangular auxiliary metric traversal: the old auxiliary
shell cap had also bounded that work. Compute these counts before materializing
pairs. Check the uint32 flattened owner key (including its reserved sentinel)
using the largest actual angular pair pool and check the dense output byte
extents before touching caller storage. The scratch budget and pre-submission
fallback remain unchanged. Merely deleting the shape cutoffs would leave
the auxiliary metric work and owner indexing unchecked.

A manual Slurm RTX 5090 probe mapped the same two active shell centers to
atoms 0 and 4096 in a 4097-atom layout. The Hessian, explicit Fock and auxiliary
RHS entries matched the compact layout exactly. The probe also rejected an
overflowing packed key, overflowing output-byte extent and insufficient scratch
without changing a caller sentinel. The existing contracted sweep/libcint
comparison passed. This is a capacity and numerical check, not a large
molecular endpoint timing result. No wide case or extra GPU run is added to CI.
