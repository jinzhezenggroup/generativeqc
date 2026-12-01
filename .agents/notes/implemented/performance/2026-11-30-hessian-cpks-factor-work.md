# Decision: Admit the dense CPKS factor by work and queried workspace

Status: implemented
Date: 2026-11-30

## Problem

When the complete FP64 CPKS projection fits, a 12,288-order limit can still
prevent a reusable Cholesky initial guess. A separate 512 MiB limit on the
queried solver scratch can reject a factor that fits the remaining lease.

## Decision

Bound the optional dense factorization by the number of Hessian columns that
can reuse it: the leading POTRF work is no greater than 48 dense GEMVs per
column. This is a work ceiling, not a promise of a speedup. Keep the minimum
crossover and library integer domain. Charge the provider allowances, aligned
matrix copy, larger of the queried POTRF and TRSM scratch, and solver status
storage together. The original projection is immutable. Refusal or lack of a
positive definite factor keeps the ordinary audited solve, and a successful
guess still must pass the independent physical residual check.

## Evidence

Manual RTX 5090 A/B (job 12589), with full projection matrix and builder
lease changes (#3323 and #3332) in both arms: FP64 r2SCAN on 21 Ne atoms,
231 AO, 210 auxiliary functions, and 24,192 grid points (24 × 6 × 8 per
atom). Both arms finished 63 columns and used the same 13,230-order,
1,400,263,200-byte operator. The query returned 685,728 bytes of POTRF
scratch; TRSM's 32 MiB allowance remained larger. The factor arm took 38.25 s
versus 40.32 s without it, used 63 versus 2,424 cached actions, and ran the
same 126 induced Fock actions. Both reported zero numerical host fallbacks.
Maximum Hessian difference was 4.25e-11 Ha/Bohr². Independent energy-curvature
finite differences on two normalized displacements agreed within 2.36e-6
Ha/Bohr², below the 4e-5 gate. This qualification is not part of default CI.
