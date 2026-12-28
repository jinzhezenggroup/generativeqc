# UHF residual pullback after Lambda convergence

Status: implemented
Date: 2026-12-15

## Problem

The fused and component force paths discard five amplitude adjoints after
solving Lambda. Computing these adjoints includes an entire reverse ladder
and a transfer of the doubles arrays to host memory.

## Decision

For the three final residual contractions request integral cotangents only.
On the hoisted CUDA path omit the core, auxiliary and ladder amplitude
pullbacks and amplitude downloads. Keep the combine and finalize kernels.
Their six cut seeds and the two ladder seeds feed the auxiliary and ladder
factor derivatives. Preserve the original tau, cached intermediates, tiling,
stream order, nonfinite checks on retained paths, and accumulation into
all 23 blocks. A discarded output alone can no longer signal overflow.

## Rejected alternatives and invariants

Inferring the mode from a non-null integral output would break the initial
energy derivative, which also consumes amplitude adjoints. Lambda iterations
still use their original amplitude path. Restrict the shortcut to a zero
energy seed, integral outputs and unpacked storage. The bounded fallback
computes both derivatives then discards amplitude outputs. CPU remains
unchanged. No approximation or new routing based on residual magnitude.

## Evidence and limits

Native test 3530 compares against the joint pullback with nonzero initial
cotangents, general and antisymmetric seeds, a cache change and a Q tail.
It also covers disabled hoisting, empty auxiliary space and invalid modes.
Its work counter measures contracted terms only. Revisit splitting the
shared AOT kernels after profiling complete force calculations.
