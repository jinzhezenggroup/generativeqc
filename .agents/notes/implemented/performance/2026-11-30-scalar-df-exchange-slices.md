# Decision: stage one fitted exchange slice on scalar CPU builds

Status: implemented
Date: 2026-11-30

## Problem

The scalar CPU exchange optimization introduced an auxiliary-major copy of
the entire fitted tensor for owners up to 16 MiB. Larger cases reverted to
reading the auxiliary stride in both inner matrix products. Simply lifting
that copy limit would duplicate an arbitrarily large resident tensor.

## Decision

Gather one contiguous matrix per auxiliary index, then reuse the existing
scalar contiguous contraction. Scratch grows with the AO matrix, not with
the number of auxiliary functions. Below the small-matrix crossover, keep
the existing scalar loop. If gathering storage cannot be allocated, keep the
strided fallback; if just the transpose or row cannot be allocated, keep the
contiguous dot-product fallback. Prepared scalar owners no longer retain a
duplicate tensor, but supplied auxiliary-major data and the OpenBLAS policy
remain supported. Each output keeps its original auxiliary and inner-product
reduction order, including nonsymmetric caller-owned tensors.

## Evidence

The existing native density-fitting suite still compares restricted and
unrestricted exchange with a four-center oracle in both layouts and runs 48
weighted derivative finite-difference gates. Replace the large historical
cache-budget fixture with small checks of the new ownership rule; the default
CI suite does not gain a case or a job.

The off-CI scalar Release comparison uses single-threaded RHF/DF energy and
forces on synthetic He clusters with one s and one f orbital shell and six
s fitting shells per site. For eight and sixteen centers the fitted tensors
are 2,973,696 and 23,789,568 bytes, respectively. A separate PySCF/libcint
calculation checks energy and force with gates 1e-6 Eh and 5e-7 Eh/Bohr on both
fixtures; matched-output parity is additionally checked at 1e-10 Eh and
1e-9 Eh/Bohr. Each timed pair includes preparation, SCF and analytic forces.
Three alternating-order pairs give median times of 0.872 -> 0.797 s and
18.084 -> 10.766 s, respectively. All six pairs agree bit for bit and use
six iterations and eight Fock builds in each arm. The largest PySCF
difference is 3.6e-7 Eh and 1.9e-7 Eh/Bohr across both sizes.

## References

- [Original scalar exchange layout](2026-10-16-range-df-scalar-layout.md)
