# Ordered outer product sums for RHF auxiliary cuts

Implemented 2026-12-22 in the development branch. GPU performance is pending.

## Problem

Three RHF forward auxiliary cuts expand a pair of rank-three inputs into
a shared-Q rank-five product. Two unit copies precede a leading-Q sum.
The extra round trips repeat for each cut and tile. Times accumulated
across concurrent CCSD workers overlap, so they cannot predict wall time.

## Decision

Opt in only the tiled FP64 and FP32 RHF hoisted auxiliary emitters. For
each output coordinate, iterate over Q in order, round each product,
then perform separate rounded additions. This avoids three intermediate
writes and three reads per product element. Across all three cuts at
tile length Q, that removes 18 Q O² V² nominal scalar accesses.
Hardware traffic and the frame speedup require separate measurements.

## Invariants and alternatives

Do not reassociate, use multiply-add contraction, or introduce a parallel
reduction tree. A product rounded before a cancellation can change the
result. Keep the original symbolic arena and equation identities. Reject
fusion for extra consumers, exported intermediates, different labels or
coefficients, or output slots aliasing product inputs. The unfused path
and finite-result checks remain available. A smaller arena would require
a new lifetime analysis. UHF emitters remain unchanged.

## Evidence and follow-up

The planner tests in tests/python/test_ordered_outer_sums.py cover the
pattern and exclusions. The CUDA fixture in tests/native/test_f12_finite_retry.cu
checks all three outputs against an independent scalar oracle for Q=17
and Q=1, including cancellation and a finite retry after overflow. A
host arithmetic check of the six generated kernels matched 5,292 scalars
bitwise. Require the GPU test and complete same-device frame comparisons
before drawing any performance conclusion. Revisit if the serial Q loop
or register pressure dominates those comparisons.
