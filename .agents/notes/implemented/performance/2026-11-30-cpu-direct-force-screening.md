# Decision: Bound CPU Direct force omissions and batch primitive derivatives

Status: implemented
Date: 2026-11-30

## Decision

Use the CPU/Hessian Coulomb pair envelope for value and first-order tangent
norms, extending only its first-order path through Cartesian d shells. Coulomb
Cauchy–Schwarz and the product rule bound each shell quartet derivative. The
largest actual folded cotangent weights the sum over the AO components. Keep
separate unsigned J and K omission ledgers (each at most `5e-10 Eh/Bohr` per
atom-axis), without taking credit for cancellations. This avoids borrowing the
CUDA Direct force path's value-integral cutoff as if it were a derivative bound.

Allocate pair metadata only inside the workspace already quoted for the
one-electron stage, after releasing that stage's buffers. Unsupported shell
pairs, coefficients and unavailable metadata take the exhaustive path. Do
not alter the SCF, the long-range correction, or the original Hessian domain.

Consolidate s/p/d primitive records in fixed 16-record pages. Canonical binding
and centers are invariant within a component tuple; the radial contraction is
shared by all cotangent channels. Use the same generated recurrence and FP64
throughout. The reassociated reduction can change roundoff, so use the independent
Jet source and complete analytic force fixtures as acceptance gates.

## Evidence

AMD EPYC 7K62, Node 22.22.0, identical Emscripten 4.0.21 CPU WASM pipeline,
PBE0-RKS/Cartesian 6-31G(d,p), grid 3; no download/init or vibration analysis in
the timed endpoint. Single baseline/candidate run per configuration; no claim
about native CPU or other devices' timings. Both configurations had 12 SCF
iterations and 14 Fock builds for each endpoint.

| System | Total before/after (s) | Force before/after (s) | ERI derivative before/after (s) | Shell submissions before/after |
| --- | ---: | ---: | ---: | ---: |
| 120-AO benzene, C/H radii 1.397/2.479 Å | 168.14 / 140.74 | 107.78 / 81.42 | 89.36 / 62.51 | 1,101,843 / 1,101,580 |
| Four waters on a 24 × 23 Å rectangle, 100 AOs | 58.26 / 52.91 | 20.53 / 15.41 | 7.59 / 2.52 | 690,984 / 47,736 |

Primitive evaluations: benzene `144,311,268 → 144,220,236`; separated waters
`8,196,894 → 3,667,746`. The compact case benefits mainly from batching, not
from screening. The benzene maximum force component difference was `5.02e-11
Eh/Bohr` versus the existing WASM engine and `3.99e-8 Eh/Bohr` versus PySCF 2.14.0
analytic forces with quadrature response. The separated waters differed from
the prior WASM engine by `1.78e-15 Eh/Bohr`. Native stationary integral source
tests compare screened Cartesian d-shell UKS against exhaustive replay and
other folded sources against an independent Jet owner; the complete native
DFT integral source tests also pass.
