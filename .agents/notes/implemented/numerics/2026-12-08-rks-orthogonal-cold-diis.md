# Decision: Use orthonormal Pulay DIIS metric and skip iter-0 cold-seed Fock insertion for strict-FP64 RKS

Status: implemented
Date: 2026-12-08

## Problem

On closed-shell organic geometries whose native cold initial guess (Huckel or
Hcore) starts far from the ground-state density (e.g., ~3.1 Eh above ground
state on Transition1x dev structures `C6H8O/rxn6795:56` and
`C7H12/rxn9584:663`, despite normal closed-shell HOMO-LUMO gaps of 0.31–0.34
Eh), CUDA RKS with default `diis_history=8` could converge to a higher-energy
stationary SCF basin (+0.1604 Eh and +0.2434 Eh above the ground state,
requiring 25–100 iterations).

Diagnosis on NVIDIA GeForce RTX 5090 (`sm_120`, driver `580.95.05`, CUDA
`12.9.86`) against independent GPU4PySCF 1.9.3 and PySCF references showed the
failure was independent of DF vs Direct exchange, packed-single vs dense DF
storage, occupied XC, and `AUTO` vs explicit `fp64`. Two proposal-only factors
combined to trap DIIS:

1. Fitting Pulay DIIS error vectors in the nonorthogonal AO commutator basis
   `FDS - SDF` weights compact heavy-atom core blocks disproportionately over
   valence rotations.
2. Pushing the unrelaxed iteration-0 Fock matrix of a native cold guess into
   the DIIS history ring anchors subsequent extrapolations to an error vector
   orders of magnitude larger than relaxed SCF iterates (standard quantum
   chemistry solvers use `diis_start_cycle = 1`).

## Decision

1. **Orthonormal Pulay metric for strict-FP64 all-electron RKS**: Widen
   `cuda_ks_orthogonal_diis_requested` in `src/dft/cuda_ks_diis_policy.hpp` so
   restricted (`spins == 1`), strict-FP64 (`!budget_fock &&
   !budget_stationarity && !precision_schedule.any_lower_precision()`),
   all-electron CUDA KS solves fit Pulay DIIS in the orthonormalized residual
   `X^T (FDS - SDF) X`, independently of functional identity and DF vs Direct
   route. Mixed-precision and ECP solves retain the prior policy, and the
   existing exact-primary semilocal UKS PBE domain is unchanged.
   On the Standard stopping policy (`physical_orbital_check`), `X^T (FDS - SDF) X`
   is already computed before DIIS, so reusing `tmp2` adds zero extra matrix
   products.
2. **Skip unrelaxed iteration-0 cold-guess Fock insertion into DIIS**: Add
   `cuda_ks_skip_cold_seed_diis(spins, native_cold_seed, warm_start)` so
   restricted native cold-guess solves (`!warm_start && !nonlocal_seed_stage`)
   diagonalize the iteration-0 Fock matrix directly without pushing it into the
   DIIS ring. Warm, imported, and transported densities continue entering DIIS
   immediately at iteration 0.

Physical AO residual evaluation, stopping tolerances, iteration budgets, and
unshifted canonical-density acceptance proofs remain completely unchanged.

## Rejected alternatives

- **Shortening `diis_history` globally (e.g., to 4)**: Avoided the trap on the
  two failing structures, but slows late-stage SCF convergence on larger and
  harder molecules.
- **Changing the default initial guess away from native Huckel**: Unnecessary
  once the unrelaxed iteration-0 Fock is excluded from DIIS and Pulay fits the
  orthonormal orbital-rotation metric.
- **Scoping by functional name (`wb97x`)**: Violates repository policy; both
  mechanisms are generic strict-FP64 RKS SCF proposal improvements.

## Invariants

- Stopping gates, physical residual checks, and final canonical-density proofs
  must never be weakened or bypassed by DIIS proposal changes.
- Warm, imported, and transported densities must keep iteration-0 DIIS entry so
  geometry-step replay convergence is unaffected.
- `PrecisionCalculator` `AUTO` routes that execute strictly in FP64 must receive
  the same strict-FP64 RKS orthonormal DIIS policy as explicit `precision="fp64"`.

## Evidence

Measured on RTX 5090 (`sm_120`, driver `580.95.05`, CUDA `12.9.86`) against
same-base `origin/master` (`950903c8fd`) and independent GPU4PySCF 1.9.3 / CPU
PySCF oracles (`wb97x-rks`, spherical `6-31G(d)`, `def2-universal-JKFIT`,
Treutler L3 and L5):

- `C6H8O/rxn6795:56` (DF L3/L5 & Direct L3/L5): base trapped at `+0.1604 Eh`
  (25 iters) -> PR converges to ground state in 18 iters (`dE = -1.10e-10 Eh`
  vs GPU4PySCF 1.9.3).
- `C7H12/rxn9584:663` (DF L3/L5 & Direct L3/L5): base trapped at `+0.2434 Eh`
  (55–100 iters) -> PR converges to ground state in 20 iters (`dE = +3.3e-10 Eh`
  vs GPU4PySCF 1.9.3).
- All 40/40 production frames of `C6H8O/rxn6795` and `C7H12/rxn9584` on DF L3
  and L5: `max |dE| = 4.47e-10` / `1.65e-9 Eh` (cap `4e-8`), `max |dF| =
  5.77e-6` / `1.12e-5 Eh/Bohr` (cap `5e-5`), 0 cap exceedances; total SCF
  iterations across the 40 frames reduced from 621 to 600.
- Cold-process untraced alternating timing vs `950903c8fd`: neutral-to-faster on
  19-atom `C6H12O/rxn5941:9` (L3 DF `0.956s -> 0.922s`, L5 DF `1.501s ->
  1.487s`, L3 Direct `3.403s -> 3.375s`, L5 Direct `3.956s -> 3.959s`),
  `+0.02–0.03s` (+1 iter) on 8-atom `C2H2N4/rxn0834:0`.

## Consequences

- Strict-FP64 all-electron RKS cold starts eliminate non-ground-state DIIS
  trapping on far-from-ground-state cold guesses with zero extra matrix products
  on Standard policy.
- Very small, easy cold-start molecules may take one extra SCF iteration due to
  `diis_start_cycle = 1`, which is offset by fewer iterations on harder
  geometries.

## Revisit when

- Mixed-precision or ECP RKS workloads are independently qualified for
  orthonormal DIIS, or when UKS cold-start DIIS policy is unified across
  functionals.

## References

- `src/dft/cuda_ks_diis_policy.hpp`
- `src/dft/cuda_ks.cpp`
- `tests/python/test_scf_review_contracts.py`
- `tests/python/test_ks_rks_cold_diis_cuda.py`
