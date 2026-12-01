# Decision: Admit resident CUDA Krylov slots by the arena budget

Status: implemented
Date: 2026-11-30

The 4096-slot ceiling in resident RHF and UHF could reject a blocked or restarted
response even when its caller's lease covered every vector. Conversely a count
below 4096 never guaranteed a fit: bytes also depend on the orbital-rotation
dimension and the orbital and Fock scratch. The native arena already checks
products, sums, the cuBLAS extents and the complete device budget.

Keep those gates and the `uint32` slot ABI, and reject an out-of-ABI count before
the internal CPKS adapter narrows it. Pass the solver's conservative slot plan
without clamping in Hessian consumers. On the Python side, track only issued
indices so a large device allowance does not allocate a matching list of host
objects before computation. Recycling and release order remain independent of
the number of untouched slots.

This supersedes the slot admission described in the
[resident multi-RHS response note](../numerics/2026-09-20-resident-multirhs-response.md).
