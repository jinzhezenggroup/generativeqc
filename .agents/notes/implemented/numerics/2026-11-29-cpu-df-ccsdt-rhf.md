# Decision: Use the host spin-block CC response on the physical RHF frame

Status: implemented
Date: 2026-11-29

CPU DF-CCSD(T) keeps exact RHF as its reference and lifts its converged
canonical state into equal occupied alpha/beta spaces. The host spin-block
CCSD, triples, Lambda and orbital response equations already handle this
closed-shell subspace. A separately authenticated three-index source fits
only the correlation interactions; its raw/root cotangents produce the
three-center and metric nuclear response. Reference response retains the
exact four-center interaction. This is not a conventional CCSD(T) fallback
or a fitted-HF reference.

Separate STO-3G and def2-SVP auxiliary sets on LiH validate total/reference/
triples energies against PySCF's DF-RCCSD(T), absolute analytic forces
against independent reconverged displacements, and translation invariance.
CUDA paths and policies are unchanged. The CPU implementation uses strict
FP64 and the existing bounded host spin-block solver, not the CUDA-tuned
rank-three execution schedule.
