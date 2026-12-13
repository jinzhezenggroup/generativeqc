# Decision: Do not promote public COSX-v1 into AUTO exchange selection

Status: rejected
Date: 2026-12-13

## Problem

Issue #246 asked to measure a source-matched GPU complete-endpoint (energy + analytic
forces) crossover between public seminumerical `cosx-v1` and CUDA density-fitted RI-K
on modern CUDA hardware, and to determine whether `cosx-v1` should be promoted into
automatic (`AUTO`) exchange selection or kept explicit-only.

## Decision

Retain `cosx-v1` strictly as an **explicit opt-in exchange provider** with **no `AUTO`
promotion** and **no silent fallback**. Close #246 with a documented negative
disposition supported by the retained RTX 5090 crossover publication at
`benchmarks/results/cosx-rik-crossover-20261213/`.

## Rejected alternatives

1. **Promote `cosx-v1` into `AUTO` on small `s/p` systems (`<= 64` AOs):**
   Rejected because `cosx-v1` is monotonically **slower** than CUDA RI-K as soon as
   work leaves process startup noise (`26-61` AOs: 1.91x-9.15x slower on `pbe0-rks`,
   2.83x-6.18x slower on `b3lyp-rks`, 1.46x-14.5x slower on `pbe0-uks`), exhibits
   `0.15-0.82 Ha` energy and `0.017-0.035 Ha/Bohr` force approximation deltas relative
   to same-auxiliary-basis RI-K, and fails to converge SCF on 3 of 15 admitted
   method/molecule combinations (`b3lyp-rks` `thf-631g`, `pbe0-uks` `water2-631g`,
   `pbe0-uks` `thf-631g`).
2. **Raise the public `cosx-v1` AO/angular-momentum gate without a new screened
   algorithm:**
   Rejected because `cosx-v1` uses a fixed, unscreened `6x4x8` (192 points/atom)
   quadrature grid with dense `O(N_grid * nao^2)` contractions. Raising the gate
   without shell-pair/grid screening, hierarchical COSX grids, and overlap-fitted
   projection would make wall-clock times worse, not better, relative to CUDA RI-K
   (which completes 96-atom / 768-AO `water32-def2svp` `pbe0-rks` E+F in `19.85 s`
   with 24 GiB budget on RTX 5090).

## Invariants

- Explicit `exchange_provider="cosx-v1"` remains supported within its audited
  all-electron `s/p` admission domain (`<= 16` atoms, `<= 64` orbital AOs,
  `<= 128` auxiliary AOs, `l <= 1`) with matching same-model analytic forces
  (`<= 5e-5 Ha/Bohr` central-FD parity).
- Workloads outside the public `cosx-v1` gate continue to fail closed explicitly
  rather than silently falling back to RI-K or Direct exact exchange.
- `AUTO` exchange selection must never silently substitute an unscreened fixed-grid
  approximation with `O(0.1-1 Ha)` energy differences for exact or density-fitted
  exchange.

## Evidence

- Source revision: `e42ae68dc16e4de5791bd3342f00c7b8f1d6cb9f` (clean checkout,
  `RelWithDebInfo`, `GENERATIVEQC_CUDA_FAST_COMPILE=OFF`, `sm_120`, library SHA-256
  `e77aa602677a2498953613611dd318230da0374fc5dd943f8af5dab492688d4b`).
- Hardware: NVIDIA GeForce RTX 5090 (`32607 MiB`, driver `580.95.05`, CUDA `12.9.86`),
  Slurm jobs `26784` and `26801` on `node1`.
- GPU pytest gate: `GENERATIVEQC_RESOURCE_CUDA_TEST=1 pytest -v tests/python/test_cosx_rik_crossover.py`
  passed 10/10 in 141.04 s.
- Reviewed evidence bundle: `benchmarks/results/cosx-rik-crossover-20261213/`
  (4 ABBA cold-process repeats across `pbe0-rks`, `b3lyp-rks`, `pbe0-uks` admitted
  ladders plus 2-repeat 24 GiB `pbe0-rks` extended ladder up to 768 AOs):
  - `pbe0-rks` RI-K / COSX-v1 speedup: `water1-sto3g` `1.074x` (startup-dominated),
    `water2-631g` `0.524x`, `water4-631g` `0.204x`, `butane-631g` `0.148x`,
    `thf-631g` `0.109x`.
  - `b3lyp-rks` RI-K / COSX-v1 speedup: `water1-sto3g` `0.925x` (inconclusive),
    `water2-631g` `0.353x`, `water4-631g` `0.199x`, `butane-631g` `0.162x`,
    `thf-631g` COSX-v1 SCF non-convergence (0/4) vs RI-K `1.290 s` (4/4).
  - `pbe0-uks` RI-K / COSX-v1 speedup: `water1-sto3g` `0.686x`, `water2-631g`
    COSX-v1 SCF non-convergence (0/4), `water4-631g` `0.080x`, `butane-631g`
    `0.069x`, `thf-631g` COSX-v1 SCF non-convergence (0/4).
  - Same-model central-FD force checks passed `5e-5 Ha/Bohr` on every measured
    RI-K (`4.15e-9` to `8.20e-8 Ha/Bohr`) and COSX-v1 (`1.37e-8` to `6.73e-8 Ha/Bohr`)
    case.

## Consequences

- Zero dead `AUTO` dispatch branches or fragile crossover thresholds are added to
  production selectors.
- Explicit `cosx-v1` remains available and tested for callers that specifically
  request it.

## Revisit when

Reopen only if a **new screened seminumerical COSX algorithm** (for example,
Schwarz/grid-batch screened `cosx-v2` with hierarchical COSX grids, overlap-fitted
projection, `l >= 2` support, and `<= 1e-5 Ha/atom` / `<= 1e-4 Ha/Bohr` agreement
against Direct exact exchange) demonstrates a statistically significant complete-endpoint
E+F speedup over CUDA RI-K on >= 200-AO workloads in paired cold-process benchmarks.

## References

- Issue #246, PR #3669 (`benchmarks/cosx_rik_crossover.py`), PR #3673.
- Reviewed publication: `benchmarks/results/cosx-rik-crossover-20261213/publication.json`.
