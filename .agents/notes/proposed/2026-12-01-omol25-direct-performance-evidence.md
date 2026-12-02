# Decision: Keep OMol25-level Direct optimizations experimental

Status: proposed
Date: 2026-12-01

## Problem

The slow 96-atom case is the repository's water-cluster benchmark at
ωB97M-V/def2-TZVPD, not a reproduction of OMol25's ORCA RIJCOSX protocol.
The timings below concern the Direct target. DF-J was used only in the
separate semilocal initial guesses in the last experiment.

## Evidence

The historical isolated experiments used RTX 5090 GPUs, FP64, the full
spherical H/O basis, the unpruned 48 × 16 × 32 atom grid and `1e-12` Direct
target screening. The 96-atom case has 1,856 spherical AOs and 32 `f` shells.
The 96-atom pairs were ordered, same-device diagnostics. Each percentage
is a reduction in elapsed time for the named measurement, not a speedup
estimate for a converged endpoint.

| Experiment | Control → candidate | Physical work | Observed reduction |
| --- | --- | --- | --- |
| Linear p/s ket in lower-order J/K buckets (`node3:12897`) | 671.21 + 817.00 s → 618.43 + 743.42 s of J/K | Two nonconverged builds per arm, same ELF; CUDA matrix gate passed | 8.49% of J/K time |
| Retain selected exact LR integral values through `f` (`node1:22367`) | 2,988.39 s → 2,898.67 s of J/K; 3,300.47 s → 3,236.48 s for the bounded solve | Four nonconverged builds per arm; 9,609,343,936 B retained, 25.85 s to build the retained source | 3.00% of J/K time; 1.94% of bounded solve time including source construction |
| r²SCAN/DF-J instead of LDA/DF-J as the 12-atom seed (`node1:22440`, `node1:22441`) | 106.57 s → 91.73 s for complete cold energy and analytic forces, including the seed | 17 + 28 → 10 + 23 Focks (seed + strict Direct); separate allocations on the same physical GPU | 13.9% in one sample, versus the experimental LDA seed, not stock `master` |

For the 12-atom seed comparison, the independent energy/force audit found
maximum errors across the two arms of `4.50e-12 Eh` and `1.40e-10 Eh/Bohr`,
against gates of `1e-8 Eh` and `1e-7 Eh/Bohr`. The 96-atom r²SCAN seed itself
completed in 18.46 s with nine Focks (`node1:22442`), but the Direct target's
force stage reported that the stationary CUDA byte budget was not
representable. That attempt returned no complete endpoint.

The through-`f` experiment keeps streamed exact J/K as the bounded fallback
when the optional LR source cannot be admitted. The forward-port candidate
on `cd2b4514b` passed its device lease/fallback and screened matrix tests,
then failed the independent CPU matrix comparison in the canonical value
provider (`node3:12938`, per-element gate `3e-12`). The historical timing
receipts do not qualify that port. The separate quadratic `(2,2)` candidate
passed its targeted device matrix gate (`node3:12939`), but its 96-atom
timing pair was interrupted before it returned a candidate result.

The 96-atom strict GPU4PySCF incremental Direct reference (`node1:22433`)
submitted one full-density and 100 incremental Focks, then failed to
converge. It returned no energy and force record. A completed full-density
reference is a separate protocol, not a replacement timing for that arm.
No 96-atom head-to-head ratio is established, and none of these timings
measures RIJCOSX.

### Archived receipt identities

The table transcribes the following archived Slurm receipts; the full
logs and benchmark binaries are not part of this note. The published
[orbital basis fixture](../../../benchmarks/results/omol25-wb97mv-20261001/def2-tzvpd-ho.json)
has SHA-256 `b765184b9a25e4b27a33d1225c90c634d494da0d1f19fd84526ffc298477477e`.

| Slurm job | File | SHA-256 |
| --- | --- | --- |
| `node3:12897` | `pair.json` | `d3e621d623e3af2956fb3d5fecff5f8c50fc105d7957bf9db093f8494ae03789` |
| `node1:22367` | `comparison.json` | `41fe7d424c723d00a6ff4d9628aea452484cd90fcbdd5fe5d1eda35fb347ccd7` |
| `node1:22440` | `audit.json` | `7af242867e22f3101b8bf51b8dd78b6c3e5f0442db68b0e42926993ee7bfa517` |
| `node1:22441` | `audit.json` | `592026af1f8abd8d30d97a38759f815e74791bc767f5efc9cc79652fc1836c73` |

## Revisit When

- For Direct, require the independent matrix gate on the rebased candidate
  before measuring complete cold energy and analytic forces against unchanged
  `master` on the same device. Count source preparation, all Fock builds,
  force work and any streamed fallback. Verify independent observable errors
  before ranking timings.
- For the OMol25 protocol, qualify RI-J and range-separated COSX-K, including
  analytic forces on the complete through-`f` basis, as a separate task. Do
  not carry the Direct timing percentages over to that path.

See the [benchmark scope](../../../benchmarks/results/omol25-wb97mv-20261001/README.md)
and [endpoint qualification rules](../../../docs/maintainer/performance_engineering.md).
