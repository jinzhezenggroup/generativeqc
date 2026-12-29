# Restore simultaneous pair exchange in late restricted CCSD trials

A restricted T2 trial can accumulate an odd component under the simultaneous
exchange (ia) and (jb). In the aluminium difluoride cation test, the last
raw residual was 2.87e-12 with expanded DIIS and 3.87e-12 with twice the
iteration budget. The pair-odd component accounted for 72% and 69% of the
squared norms. Removing it only in the acceptance test would still leave
both above 1e-12 and could mask errors in the residual operator.

After 32 full iterations, average each off-diagonal exchange pair in the
input to the next full evaluation. Preserve the full residual, its RMS,
the energy check, all DIIS data, and the original iteration cap. Exchanging
only one index would change the physical subspace. The unrestricted solver
instead restores separate occupied and virtual antisymmetries in each
same-spin block. The common helper checks dimensions and works in place.
The existing optional diagnostic can report the full-precision certificates
for both solvers. It never switches either projection on or off.

A restricted development calculation returned all energy and force heads
with external instability still flagged. Preserve that flag when reviewing
the electronic state. The native 3530 tests exercise exchange, onset and
idempotence. Recheck full endpoints on both references if the cutoff,
storage layout or mixed-precision iteration policy changes.
