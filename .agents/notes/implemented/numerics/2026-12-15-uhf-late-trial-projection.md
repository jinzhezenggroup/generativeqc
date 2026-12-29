# Restore same-spin antisymmetry in late unrestricted CCSD trials

## Decision

Dense doubles carry four equivalent entries for each same-spin excitation.
After 32 completed FP64 evaluations, enforce both exchange antisymmetries
on each new aa and bb trial before running the full residual graph.
Equal-index entries must be zero. A nonfinite trial must still fail.
Preserve the mixed-precision warm start and the existing DIIS history.

## Evidence and alternatives

For a frozen-core nitrogen molecular cation doublet, the final raw norm
was 1.11e-8 at 128 steps, 3.29e-9 at 256, and 3.00e-9 after widening
the DIIS history. Even omitting all same-spin residuals left the singles
and opposite-spin norm above 2e-9 in the latter two controls. The tested
late intervention preserved 18 warm steps and 32 full evaluations. At
evaluation 33 the amplitude defect was 5.42e-7, compared with a 5.41e-16
defect in the same-spin residuals. The full residual norm fell from
7.32e-7 to 5.67e-7 at that evaluation. Repeating projection as old DIIS
vectors aged out led to a raw norm of 4.42e-11 at evaluation 62.
The ordinary triples basis still needed a reference restart and the
result required review under separate triples diagnostics.

## Invariants and costs

Evaluate all five residual blocks after projection. Keep the original
energy, RMS and L2 gates, iteration budget, response equations and
state checks. Masking residuals could hide errors in other sectors.
The extra linear pass uses no scratch tensor. Short solves incur no
tensor traversal. Revisit the onset or a packed representation with
matched root, full endpoint and cost evidence. The native 3530 test
checks every entry against a dense extended-precision formula.
