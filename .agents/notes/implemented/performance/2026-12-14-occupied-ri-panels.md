# Decision: Reduce work in occupied RI panels while keeping compensation

Status: implemented
Date: 2026-12-14

## Problem
In an extended orbital and complementary basis the occupied coefficients
have support only in the orbital rows. A square input transfer and a
square contraction in that index spend time on exact structural zeros.
The complementary side of the transform can be severely ill-conditioned.

## Decision
Pass the orbital row count to the occupied three-center projection and
its adjoint. Keep the full complementary side. Limit writes to the
occupied panel in the accumulating adjoint. Keep dense behavior when
no structural requirement is supplied. In the host charge contraction,
vectorize across independent auxiliary columns on AVX2/FMA hosts.
The scalar remainder and the portable implementation use the same
compensated recurrence.

## Invariants
The caller must construct the occupied panel by zero extension. Only the
variable rows contribute to its adjoint. The rest of a shared integral
adjoint may contain charge or other derivatives and must remain intact.
Do not assume the input AO matrix is symmetric. Keep the order of each
charge reduction and both words of the coefficient adjoints.

## Evidence
The charge test in 3531 compares against the scalar recurrence with a
partial vector. The CUDA test in 3529 compares compact and full panels
including ragged tiles. Performance qualification requires full same-card
molecular requests in both orders. Kernel timings alone cannot qualify a
change to the production workflow.
