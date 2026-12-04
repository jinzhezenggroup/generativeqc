# H100 rMD17 PBE/def2-SVP energy and force throughput

GenerativeQC and GPU4PySCF each completed 500 quality-controlled energy-and-force labels on the original 50 ordered geometries for each of the ten rMD17 molecules.
The table gives labels per H100 hour and the GenerativeQC/GPU4PySCF ratio. Steady throughput covers structures 2–50. End-to-end throughput covers all 50 from interpreter entry, including imports, construction and the cold first calculation.

| Molecule | GQC steady | GPU4PySCF steady | Ratio | GQC end-to-end | GPU4PySCF end-to-end | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| aspirin | 1,781 | 1,373 | 1.297× | 1,570 | 1,120 | 1.402× |
| azobenzene | 1,618 | 1,385 | 1.168× | 1,536 | 1,222 | 1.257× |
| benzene | 4,484 | 2,933 | 1.529× | 4,153 | 2,165 | 1.918× |
| ethanol | 9,336 | 3,733 | 2.501× | 7,873 | 2,669 | 2.950× |
| malonaldehyde | 6,261 | 3,107 | 2.015× | 5,759 | 2,335 | 2.467× |
| naphthalene | 3,206 | 1,933 | 1.659× | 3,004 | 1,615 | 1.860× |
| paracetamol | 2,522 | 1,509 | 1.671× | 2,425 | 1,299 | 1.867× |
| salicylic | 2,595 | 1,794 | 1.447× | 2,451 | 1,517 | 1.615× |
| toluene | 3,447 | 2,453 | 1.405× | 3,263 | 1,946 | 1.677× |
| uracil | 3,443 | 2,155 | 1.598× | 3,205 | 1,774 | 1.806× |

Weighted by the rMD17 configuration count of each molecule, the whole dataset projects to 1.49× GenerativeQC throughput. See the [dataset projection](https://github.com/jinzhezenggroup/generativeqc/blob/b0b2b9caee6f1df40b73684f32c72c63e4a32237/benchmarks/rmd17_dataset_projection.md) (archived at `b0b2b9cae`).

## Sources and protocol

- Candidate source `867003a4f2526ef653ab5e2cdc71ad94c6ec2670` ran on NVIDIA H100 80GB HBM3, 700.00 W, node `job-1b029612-a4cb-4413-83ba-1e7c1df98cd2-worker-0`. The loaded library has SHA-256 `e2ed2a0d09667c8e545fd187d6adda4f93045845ff73f05274e2583d5cf8531f`.
- Baseline source `f990ad1a7b285d3dd8b76e555cdbcbb659e4d93f` ran on NVIDIA H100 80GB HBM3, 700.00 W, node `job-f91ce59e-a74e-4965-9273-cff02f588d36-worker-0`. The loaded library has SHA-256 `986e80cde1bc0ae9f014d7606d50311cfddbb10ba20371785edc84e34282848c`.
- Parent-control source `f990ad1a7b285d3dd8b76e555cdbcbb659e4d93f` ran on NVIDIA H100 80GB HBM3, 700.00 W, node `gqc-omol25-diag-1129--9eadcf073422-ek3yz4dfqy`. The loaded library has SHA-256 `986e80cde1bc0ae9f014d7606d50311cfddbb10ba20371785edc84e34282848c`.

The candidate uses one H100 for all 20 sequential processes. The parent-source paired run repeats the two original exceptions on a separate H100, with both engines sharing that device. An independent parent-only run covers all 500 geometries for the numerical regression check. The engine order alternates by molecule and each arm starts with an empty kernel cache. Each per-molecule ratio uses its GPU4PySCF arm from the same run. A separately timed repeat of the first geometry follows each stream and is excluded from both throughput measures.

Both engines use PBE RKS, single-threaded host math, spherical BSE def2-SVP v1, def2-universal-JFIT v1, RI-J, Treutler level 5 and forces with grid response. GenerativeQC uses its Standard policy and GPU4PySCF 1.9.0 uses its default `conv_tol=1e-9`. The original runner, quality gates, basis files and ordered measure IDs are hash-checked. The parent and optimized revisions are built in Release mode for SM90. [Pilot protocol and sample manifest](../rmd17-pilot-20261129/README.md) · [Build and run provenance](provenance.json)

## Original exceptions

| Molecule | Parent GQC / GPU4PySCF steady | Optimized GQC / GPU4PySCF steady | Parent GQC peak | Optimized GQC peak | Optimized-run GPU4PySCF peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| aspirin | 1,195 / 1,331 | 1,781 / 1,373 | 2,513 MiB | 6,421 MiB | 4,045 MiB |
| azobenzene | 1,063 / 1,454 | 1,618 / 1,385 | 2,803 MiB | 7,021 MiB | 4,297 MiB |

The historical pilot recorded 22.89 s for aspirin `rmd17:54144`. The same ID took 2.93 s on the current parent and 1.94 s with the optimization, with 19 SCF iterations in all three runs. The cohort also shows a systematic reduction outside this individual timing outlier.

Device memory is the maximum of 200 ms `nvidia-smi` samples per process. The new optional FP64 orbital-value and first-derivative buffer is limited to 6 GiB and one eighth of observed free device memory. It lives for one geometry. A refused allocation uses the existing evaluator.

Traces attribute the original cost to ordered three-center Coulomb integrals and repeated exchange–correlation quadrature. Pair symmetry reduces the number of stored three-center values. The grid uses wider SCF panels and can reuse selected orbital values and first derivatives across densities. Each iteration still evaluates the density and XC potential, and each geometry computes its own forces.

| Instrumented tune geometry | Parent / candidate three-center entries | Parent / candidate SCF XC GPU time | Candidate AO-jet buffer |
| --- | ---: | ---: | ---: |
| aspirin `rmd17:79433` | 35,730,900 / 17,945,925 | 2.282 / 1.330 s | 3.80 GiB |
| azobenzene `rmd17:58049` | 48,170,736 / 24,183,276 | 2.254 / 1.311 s | 4.22 GiB |

On the first four ordered tuning geometries per molecule, the original build, packed Coulomb path, and packed path with 2048-point SCF and 1024-point force panels gave the following mean seconds for structures 2–4.

| Molecule | Original | Packed | Packed and wider panels |
| --- | ---: | ---: | ---: |
| aspirin | 2.977 | 2.450 | 2.306 |
| azobenzene | 3.283 | 2.603 | 2.444 |

The tuning rows use the published pilot source. Instrumented runs are separate from throughput. Raw trace hashes, work counts, elapsed regions and the individual tuning times are recorded in [diagnostics](diagnostics.json.xz).

## Numerical agreement and replay

All 50 structures and the repeated first structure in every arm passed convergence, finite energy and force, net force and net torque checks. The table gives maximum absolute differences across all ten molecules.

| Comparison | Maximum energy (Eh) | Maximum force component (Eh/Bohr) | Preselected limits (energy / force) |
| --- | ---: | ---: | ---: |
| Optimized vs its direct parent | 2.05e-12 | 1.76e-11 | 1e-08 / 1e-06 |
| GenerativeQC vs GPU4PySCF | 2.75e-10 | 8.34e-06 | 1e-08 / 1e-05 |
| First-geometry repeat, both engines | 2.73e-12 | 3.41e-13 | 1e-09 / 1e-07 |
| Optimized vs the historical pilot | 1.17e-10 | 5.97e-06 | 1e-08 / 1e-06 |

The additional comparison to the historical pilot exceeded its preset limit on 54 geometries across 8 molecules. The unmodified parent reproduced every one of those exceptions, with a maximum historical force difference of 5.97e-06 Eh/Bohr. The matched parent control was added after the first aspirin results revealed this difference between releases. It uses the same 1e-8 Eh and 1e-6 Eh/Bohr limits and the same 500 IDs. The original historical check and its failed rows are retained. [Per-geometry historical exceptions and matched parent control](parent-verification.json) · [Original gate report](verification.json)

The retained analyses also report deviations from the original rMD17 labels after unit conversion. The comparison to the published ORCA calculations includes differences between the ORCA and PySCF grids. [Optimized analysis](candidate/analysis.json.xz) · [Parent analysis](baseline/analysis.json.xz) · [Frozen gate outcomes](verification.json)

Use `xz -dc` on the diagnostics or analysis reports to read the original JSON.
The [hash index](streams.json) records the exact stored and decoded report
identities; replay checks both.

To reproduce the per-molecule ratios and numerical maxima, run the following command from the repository root with Python 3.11 or newer and NumPy installed.

```bash
python -I benchmarks/results/rmd17-h100-steady-20261201/replay.py
```

The reader verifies the compressed streams and their per-member hashes, checks the original fixed sample IDs and settings, reruns the pilot analyzer, and compares all candidate energies and force components against the direct parent, GPU4PySCF and the historical pilot. The timed streams contain the computed labels, timings and individual QC results. [Stream hash index](streams.json)
