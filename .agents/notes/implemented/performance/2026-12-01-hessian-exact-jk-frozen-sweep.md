# Dense exact J/K shared primitive workspace and fused local fold

Status: implemented
Date: 2026-12-01

## Problem

On an H100 80 GB at `74545034a`, the HORM 24151 B3LYP/6-31G* spherical
Direct FP64 sweep spent 4.37 s in the multi-right producer and 3.45 s in
projection, local folding and segment reduction. The producer used 255
registers, a 3,264-byte stack frame and 16,512 bytes of reported shared
memory. The wide projection layout submitted 8,763 separate local folds.

## Decision

Split primitive accumulation from Cartesian publication. Sixteen radial
producer lanes use private rows in CTA shared memory. The shared geometry
and 11 Hermite coefficient bins occupy 123 doubles per row. Once consumed,
that storage holds the published fields. The 91-double relative jet has its
own shared slot until publication. Pass the Coulomb jet directly to the
caller's destination and inline the dispatch while retaining bounded generated
leaf calls. Reuse each contracted relative row across its left incidences.
Constant per-lane field indices let ptxas scalarize the radial sums. The 32-thread
launch uses a 128-register target derived from `__launch_bounds__(32,16)`.

Give each segmented projection CTA the local fold of its own group. Small
groups use a 20-by-81 shared field tile even inside large windows. Larger
groups use the existing disjoint arena field and partial slices. Keep the
original partial offsets. Resolve repeated-center masks and AO strides before
summing, then publish one partial per local owner. The separate segment kernel
continues to own table and anchor writes in interval order.

## Invariants

- The source census, mixed admission, window and projection interval boundaries,
  anchors and owner lists keep their established layout and ordering.
- The producer evaluates geometry and Boys moments once per primitive component.
  It keeps the same FP64 Hermite terms, within-chunk radial order and ordered
  merge of chunk sums. Both ordered differentiated legs remain explicit.
- Local Fock folds keep lexicographic rest-AO order. HVP folds keep
  quartet-then-matching-slot order. Segment lanes keep their fixed tree and
  subtract the same increment from the translation anchor.
- A producer lane, a local fold lane and a segment warp each have exclusive
  ownership at their respective stage. The sticky transaction audit still gates
  publication. Semantically counted fields, partials and segments include work
  that is now CTA-local. The separate-fold launch counter remains available.

## H100 evidence

One H100 80GB, B3LYP/6-31G* spherical, Direct FP64, Treutler level 3, explicit
wide lease, warm SCF + Hessian, paired fresh processes in alternating order:

| base | 946 (8 atoms) | 24151 (15 atoms) |
| --- | ---: | ---: |
| master `9d0b83c23` → this change | 12.05–12.28 → 9.88–10.17 s | 30.27–30.86 → 26.23–26.72 s |
| master `74545034a` → this change | 18.75 → 16.62–16.68 s | 51.65–51.70 → 47.34–47.67 s |

- Raw Hessians differ from master by at most `1.7e-13 Eh/bohr^2` (`2.5e-13`
  on the older base). The semantic work counters are identical. The matrices
  are not byte-identical.
- SM90 `cuobjdump`: `factorized_multi_right_kernel` went from 255 registers
  and a 3,264-byte stack to 222–230 registers and a 256-byte stack, with
  13,984 bytes of static shared memory. The estimate of about 128 registers was
  not reached, but the stack frame shrank more than expected.
- Tests passed: the generated lane comparisons, the segmented, multi-right and
  indexed frozen J/K cases with large-capacity coverage, the dense semilocal
  and budget Hessian regressions, and the grid tests. With full-, long- and
  short-range radials, the J/K and AOT suites fail exactly the four tests that
  master fails.

Revisit the shared tile and launch bounds if a later profile attributes
material time to local-memory traffic in this kernel.

## Rejected alternatives

- Independent mixed passes would repeat Hermite or Boys work or require another
  scratch owner. Reuse the single producer’s existing radial row lifetime.
- Combining projection intervals across CTAs would require a different scratch
  layout or a new synchronization mechanism. Fuse only the work whose group
  ownership already agrees.

## References

- [Active-owner segments and local folding](2026-11-29-hessian-exact-jk-frozen-local-fold.md)
- [Multi-right producer and radial order](2026-11-29-hessian-exact-jk-multi-right.md)
