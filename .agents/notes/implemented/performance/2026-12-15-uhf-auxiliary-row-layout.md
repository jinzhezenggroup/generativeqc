# Pack the auxiliary index into FP64 UHF Lambda rows

Implemented in a development candidate on 2026-12-15. Molecular timing and qualification are pending.

## Decision

For a full 128-function auxiliary tile with at least 128 virtual orbitals
in each spin, form each virtual factor directly in (virtual, Q, virtual)
order. One GEMM can then apply the opposite-spin pair adjoint to every
Q column. The two factors in the tau contraction use the same joint
row ordering, so permuting that reduction leaves the mathematical sum
unchanged. The two singles paths read individual Q slices with a larger
leading dimension. Their output layout stays dense.

## Workspace and alternatives

The pair buffer is unused during factor construction. Each occupied
factor can borrow it on the same stream when oa <= vb and ob <= va.
The beta pitch must also fit the BLAS interface. Otherwise use the
previous path, as for short tiles and general adjoints. Packing two
pairs would need more workspace and a separate rule for odd pair
counts. A three-contraction timing probe favored the single-pair version
as a first experiment with unchanged scratch space.

## Validation

Compare the packed and general adjoints for both rectangular orientations,
including repeated full tiles and a short tail in the same sum. Check
the packed-row profiler event on a wide input. Measure complete gradient
time and memory with factor construction and both singles paths included
before considering production use. A contraction-only timing excludes
some of those costs.
