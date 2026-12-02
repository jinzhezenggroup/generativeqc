# Historical rMD17 v2 Dataset Projection

This post-publication analysis was added on 2026-12-01 and was not
pre-registered. It uses the [historical pre-optimization v2 pilot](results/rmd17-pilot-20261129/README.md)
on GenerativeQC `99443e1d8`, not the later #3414 timing results.
[Replay the projection](rmd17_dataset_projection.py) from the published
manifest and stream bundles. Generate the derived JSON on demand from the
repository root; no new raw measurements or external reference downloads are
required:

```bash
scratch=$(mktemp -d)
python -I benchmarks/rmd17_dataset_projection.py \
  benchmarks/results/rmd17-pilot-20261129 "$scratch/dataset-projection.json"
```

The measure block is stratified by molecule. Within each molecule, `sample.py`
draws 50 IDs uniformly without replacement from every unique configuration.
Each stratum holds 100,000 configurations, except azobenzene with 99,988, so
the nearly proportional allocation is nearly self-weighting. A dataset rate
divides total labels by total time. Averaging per-molecule figures gives the
small, fast molecules too much influence: the ratio of the arithmetic mean
of the rates is 1.57×, and the mean of the per-molecule ratios is 1.41×.

For one process per molecule on one H100, the projected time is the stratum
size times the mean steady time of structures 2–50, plus measured process
overhead. Overhead is end-to-end time minus the steady times. It includes
imports, construction, the cold first structure, and gaps between structures:
17.9–25.0 s for GPU4PySCF and 3.0–7.7 s for GenerativeQC. It contributes less
than 0.02% of each molecule's projected time. Both arms passed 500/500;
the one-sided 95% upper bound on failure rate is 0.60% per arm and 5.8% per
molecule.

| Arm | Projected GPU·h for 999,988 structures | Labels per GPU·h |
| --- | ---: | ---: |
| GenerativeQC | 445.9 | 2243 |
| GPU4PySCF default | 506.3 | 1975 |

The historical pre-optimization v2 streams project **1.14×** GenerativeQC
throughput versus GPU4PySCF (95% CI 1.08–1.17, 10,000 paired stratified
bootstrap resamples). The estimate and interval hold the process overhead,
including the gaps from the 50-label run, fixed; only timed steady evaluations
scale to the full dataset. Aspirin and azobenzene account for 42% of projected
GenerativeQC time.

Each ratio below uses the same 50 IDs for both arms. Confidence intervals
resample matched structures 2–50.

| Molecule | End-to-end, 50 structures | Steady (95% CI) |
| --- | ---: | ---: |
| ethanol | 2.82 | 2.48 (2.45–2.52) |
| malonaldehyde | 2.36 | 1.96 (1.94–1.99) |
| benzene | 1.96 | 1.54 (1.50–1.59) |
| uracil | 1.85 | 1.61 (1.59–1.63) |
| toluene | 1.66 | 1.41 (1.39–1.42) |
| naphthalene | 1.29 | 1.12 (1.08–1.17) |
| salicylic | 1.33 | 1.18 (1.16–1.19) |
| paracetamol | 1.26 | 1.12 (1.10–1.13) |
| aspirin | 0.94 | 0.83 (0.66–0.97) |
| azobenzene | 0.92 | 0.82 (0.79–0.85) |

GPU4PySCF's cold start is larger, so every 50-structure end-to-end ratio
exceeds the steady ratio. In steady state GenerativeQC leads on eight
molecules; GPU4PySCF leads on aspirin by 1.20× and azobenzene by 1.22×.

In the v2 GenerativeQC aspirin stream, `rmd17:54144` took 22.89 s with 19 SCF
iterations, against a stream median of 2.97 s. The same ID took 3.86 s and 30
iterations in v1. It is the only one of the 2,450 steady records in the three
measure runs above twice its stream median; its cause was not identified.
Every primary estimate retains it. Excluding it in the sensitivity analysis
raises the GenerativeQC aspirin rates to 1213 steady and 1180 end-to-end labels
per GPU·h, above GPU4PySCF's 1109 end-to-end rate. The dataset ratio becomes
1.17×, and the original 6% aspirin end-to-end ordering flips.

The projection assumes that the sampled steady times hold throughout a
100,000-structure process. The original processes each ran 51 structures
including the repeat, one process at a time. Other dataset mixes must reweight
the per-molecule times by their own counts rather than reuse the 1.14× ratio.
