# Decision: Reuse the antisymmetry of UHF Lambda seeds in the DF ladder

Status: implemented
Date: 2026-12-14

## Problem
In a heavy triplet CH2O3 focal force profile, four distinct Lambda problems
called the amplitude VJP 214 times. This took 3,056 of 7,364 seconds on one
L20. The four problems have different orbital spaces and Jacobians.

## Decision
Only the packed Lambda matvec requests the shortcut. For a fixed same-spin
occupied pair, unpacking supplies a skew virtual cotangent Y. With
T_y = Y M, the two singles terms combine as

    -Bov tau T_y^T - Bov tau^T M^T Y = -Bov (tau - tau^T) T_y^T.

Compute the difference in FP64 once per pair before the auxiliary loop.
This removes three GEMMs per pair and auxiliary tile. Finalization is
additive in y in both spin cases, so its cotangent is the incoming seed.
The same-spin scratch formerly used for its copy holds the difference.
The opposite-spin path can omit the buffer. A single virtual gives zero
same-spin seed.

## Invariants
Use the existing large-problem dispatch and workspace fallback. General
cotangents, parameter derivatives and small systems retain the general
path. Do not assume skew symmetry of tau or arbitrary external seeds.
The full precision stopping residual and the electronic model are unchanged.

## Evidence and consequences
The CUDA part of generativeqc_f12_3530_tests compares all five adjoint
blocks against the general path and checks the work reduction. It also
checks integral derivatives, edge dimensions, budget fallback and reuse
of the same engine for non-skew seeds. Work counts do not predict elapsed
speedup. Compare whole requests on the same GPU and check force differences
before selecting this build for production. Revisit the shortcut if the
packed coordinate convention or the ladder finalization map changes.
