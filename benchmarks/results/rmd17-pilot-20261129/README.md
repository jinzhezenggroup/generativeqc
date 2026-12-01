# rMD17 DFT label-production pilot on H100

How closely do GenerativeQC and GPU4PySCF 1.9.0 reproduce the PBE/def2-SVP
energies and forces in rMD17, and how many quality-controlled structures can
each label per H100 hour? The pilot measures 50 fixed-seed structures per
molecule with each engine and reports both label deviations and engine-to-engine
agreement. The two builds report separate cohorts.

## Data and sampling

- Anders S. Christensen and O. Anatole von Lilienfeld published “Revised MD17
  dataset” on 2020-07-23 as Materials Cloud Archive record 2020.82,
  DOI `10.24435/materialscloud:wy-kn`, supplementing
  `10.1088/2632-2153/abba6f`. The compute network received HTTP 403 from
  figshare 12672038, so the pilot used Materials Cloud.
  [Dataset record](https://doi.org/10.24435/materialscloud:wy-kn),
  [paper](https://doi.org/10.1088/2632-2153/abba6f).
- The Materials Cloud records API reports `metadata.rights` as `cc0-1.0`
  (Creative Commons Zero v1.0 Universal, SPDX). The archive lists its metadata
  under CC BY-SA 4.0. Following the sGDML pilot (#3218), the retained dataset
  identifiers are sample IDs and coordinate hashes. The numerical records
  contain the pilot's own computed energies and forces and aggregate
  comparisons. [Records API](https://archive.materialscloud.org/api/records/pfffs-fff86),
  [archive metadata terms](https://archive.materialscloud.org/information).
- The dataset readme gives coordinates in Å, energies in kcal/mol, and forces in kcal/mol/Å. The
  published level is ORCA 4.0.1, PBE/def2-SVP, RI for the Coulomb term,
  VeryTightSCF, Grid7 and NoFinalGrid.
  [Dataset readme](https://archive.materialscloud.org/records/pfffs-fff86/preview/readme.txt).

| Download | MD5 |
| --- | --- |
| `rmd17.tar.bz2` | `cb1a927628d96f2e966025da4fb63d18` |
| `readme.txt` | `29e6f250bb2d1c461363e24955b5be1e` |
| `files_description.md` | `8603705e92178ba3634b22efb73115cf` |

The archive SHA-256 is
`cddeea2ec2c4b22a9de16a9a65a3eeedac5b29da9c99c20bbff0153912bf922b`.
The sanitized [inventory](inventory.json) records file hashes, keys, shapes,
dtypes, counts, uniqueness and finiteness. There are 100,000 configurations
per molecule, except azobenzene with 99,988. The inventory found unique
coordinate sets at 1e-8 Å and finite revised coordinates, energies and forces.

The pool follows each NPZ's row order. For molecule index `k` in alphabetical
order, `sample.py` applies one `PCG64(SeedSequence(20261129, spawn_key=(k,)))`
permutation. The disjoint blocks contain 10 tune, 50 measure and 500 reserved
extension IDs per molecule. Only the tune block informed settings. The
uncompressed `manifest-v1.json` has SHA-256
`80e8285072ee710a02d3f8af89ed66b1faa55204ed2043a5a06254b37d395b7d`.

## Protocol reproduction on the tune block

GPU4PySCF evaluated five combinations of exact or RI-J Coulomb, grid levels and
grid response on the first two tune structures per molecule. With grid response,
RI-J using def2-universal-JFIT (def2/J) gave an offset-removed energy maximum of
about 1.2e-6 Eh at grid level 5 and 1.3e-6 Eh at level 9, compared with 2.4e-5 Eh
for exact J at level 9. The force component maxima for RI-J with grid response
were about 5.0e-5 and 5.1e-5 Eh/Bohr at levels 5 and 9, respectively, with worst
per-molecule RMS about 1.3e-5 Eh/Bohr for both. At level 3 the force maximum was
about 7.0e-5 Eh/Bohr.

The level-5 RI-J implied energy factor was about 627.50959 kcal/mol per Eh
(mean) with standard deviation 6.6e-6, consistent with the thermochemical
calorie. The analyses use the CODATA 2018 conversion, 627.5094740631 kcal/mol
per Eh and 0.529177210903 Å per Bohr. The ORCA Grid7 to Treutler level-5
mapping is approximate. The measured differences against rMD17 include that
grid difference and possible basis, auxiliary basis and RI-J gradient
implementation differences. See [computed protocol records and analysis](protocol/records-v1/).

## Measure protocol

The protocol and the v2 supplement were pre-registered before their
respective runs. The executed scripts and gate file for both runs are
byte-identical to the pre-registered versions.

| File | SHA-256 |
| --- | --- |
| [dft_stream.py](stream/dft_stream.py) | `273dbb5bcfd4918034bca71a2fa364476c89860e9c3cbb9a9a7ff8343aaf7d6a` |
| [run_streams.py](stream/run_streams.py) | `f64a421fb54393dce1d3b658e20806ad5b248fcd0d1032a81c9e235d543fc047` |
| [gates-measure.json](stream/gates-measure.json) | `ac038cc2b88a79d973ffb6a62e689a22bf80f663e2e992c4f12f5964dee83e4c` |

| Setting | GenerativeQC | GPU4PySCF 1.9.0 |
| --- | --- | --- |
| Method | `PrecisionCalculator(method="pbe-rks")`, Standard policy | `gpu4pyscf.dft.rks.RKS(xc="PBE")` |
| Orbital and auxiliary bases | Spherical BSE def2-SVP v1 and def2-universal-JFIT v1 | Same snapshots |
| Coulomb | RI-J (CUDA DF) | RI-J (`density_fit`) |
| Grid | `GridSpec.treutler(5)`, 747,034 points for the first aspirin ID | `grids.level = 5`, 747,264 for that ID |
| Forces | Analytic, with grid response | Analytic, `grid_response=True` |
| Initial guess | Hückel | MINAO |
| Stopping, v1 | Strict AO residual path selected by the explicit grid in `854ffafb5` | Tight `conv_tol=1e-12`, `conv_tol_grad=1e-8`, plus a separate default arm (`conv_tol=1e-9`) |
| Stopping, v2 | Standard uses ΔE < 1e-9 and orbital gradient < √1e-9 on explicit grids in `99443e1d8` | Default arm, with the same stopping thresholds |

Both engines used the same Bohr coordinates, one math thread, and a fresh
process and empty kernel caches for each molecule and arm. The two-engine runs
alternate engine order by molecule. End-to-end starts at interpreter entry
and includes imports, construction and the cold first structure. Steady state
covers structures 2–50. The post-run repeat of the first ID is tracked
separately. The frozen gates require convergence, finite energy and forces,
maximum absolute net-force component ≤ 1e-8 Eh/Bohr, and maximum absolute
torque component about the centroid ≤ 1e-4 Eh. Throughput counts structures
that pass all four gates.

## Achieved convergence on the tune block

The initial [tune run](tune-v1-analysis.json) compared the two defaults on the
v1 build. In the single-structure probes, GPU4PySCF default stopped after
15 cycles with a force component difference of about 3.4e-6 Eh/Bohr from its
tightest attempt. The GenerativeQC probe used 32 iterations and reached a
physical residual maximum of about 3.9e-11. The tight GPU4PySCF settings for
v1 were selected to compare against the more tightly converged GenerativeQC
explicit-grid path. [GPU4PySCF probe](conv-probe-gpu4pyscf.json),
[GenerativeQC probe](conv-probe-gqc.json).

The [convergence analysis](tune-v2-convergence.json) uses 10 tune structures
per molecule per arm. GPU4PySCF residuals were evaluated after the timed call.
The tighter reference uses the first two tune IDs per molecule at
`conv_tol=1e-13` and `conv_tol_grad=1e-9`.

| Arm on the v1 build | Converged | Iterations | Largest final residuals | Max absolute force component difference vs reference (20 IDs), Eh/Bohr |
| --- | ---: | ---: | --- | ---: |
| GenerativeQC Standard, explicit grid | 100/100 | 15–33 | AO residual 8.6e-11 | 2.1e-9 |
| GPU4PySCF tight | 100/100 | 14–47 | AO commutator 2.9e-9, orbital-gradient norm 1.0e-8 | 2.4e-9 |
| GPU4PySCF default | 100/100 | 10–16 | AO commutator 7.6e-6, orbital-gradient norm 3.2e-5 | 3.4e-6 |

The tighter GPU4PySCF reference converged on 3/20 IDs within 50 cycles. Across
all 20, its maximum AO commutator was about 2.2e-9 and its maximum
orbital-gradient norm about 7.1e-9. The table measures agreement with those
recorded final states.

## v1 measure block on `854ffafb5`

The three arms ran on qz notebook `gqc-omol25-diag-1129`, one H100 80GB in
CQ-NexChem. The measured GenerativeQC source was
`854ffafb51784fad59de8d9b69f6eaafd264896d` and the library SHA-256 was
`bf15562a8930170c7d6a7b854cf1ba5def4ca2f22a385772154818026b3bb4c9`.

All 30 processes exited successfully and recorded zero OOMs. The chain
(sampled → returned → converged → QC-passed) was 500 → 500 → 500 → 500 for
GenerativeQC and GPU4PySCF default, and 500 → 500 → 499 → 499 for GPU4PySCF
tight. Aspirin `rmd17:8013` did not converge to 1e-12 within 50 cycles in the
tight arm. The record remains a failed QC sample. It was not recomputed
as a retry.

Each table cell gives steady P50 / P90 seconds, QC-passed labels per GPU·h
end-to-end / steady, and peak MiB from `nvidia-smi`.

| Molecule | GenerativeQC | GPU4PySCF tight | GPU4PySCF default |
| --- | --- | --- | --- |
| ethanol | 0.47 / 0.50 s · 6882 / 7631 · 1627 | 1.11 / 1.25 s · 2419 / 3169 · 2501 | 0.91 / 0.92 s · 2901 / 3964 · 2501 |
| malonaldehyde | 0.74 / 0.80 s · 4555 / 4845 · 1649 | 1.47 / 1.56 s · 1963 / 2398 · 2527 | 1.09 / 1.10 s · 2539 / 3323 · 2527 |
| benzene | 1.09 / 1.14 s · 3172 / 3315 · 1735 | 1.78 / 1.98 s · 1683 / 1998 · 2757 | 1.14 / 1.20 s · 2408 / 3105 · 2525 |
| toluene | 1.39 / 1.45 s · 2490 / 2579 · 1869 | 2.01 / 2.13 s · 1523 / 1777 · 2943 | 1.39 / 1.43 s · 2075 / 2573 · 2591 |
| uracil | 1.47 / 1.54 s · 2395 / 2472 · 1827 | 2.59 / 3.29 s · 1192 / 1334 · 2537 | 1.59 / 1.63 s · 1873 / 2267 · 2537 |
| salicylic | 2.22 / 2.41 s · 1560 / 1594 · 2083 | 2.87 / 3.57 s · 1056 / 1168 · 3139 | 1.88 / 1.98 s · 1612 / 1893 · 2699 |
| naphthalene | 2.23 / 2.38 s · 1563 / 1599 · 2165 | 2.73 / 3.53 s · 1082 / 1203 · 3229 | 1.79 / 1.83 s · 1700 / 2018 · 2961 |
| paracetamol | 2.91 / 2.98 s · 1218 / 1240 · 2335 | 4.12 / 4.76 s · 813 / 875 · 3617 | 2.30 / 2.35 s · 1372 / 1572 · 3627 |
| aspirin | 4.02 / 4.21 s · 880 / 894 · 2513 | 4.78 / 5.70 s · 691 / 745 · 3909 | 2.45 / 2.58 s · 1289 / 1467 · 3725 |
| azobenzene | 4.47 / 4.76 s · 796 / 804 · 2803 | 4.72 / 5.37 s · 704 / 760 · 4367 | 2.49 / 2.53 s · 1272 / 1447 · 4297 |

The median SCF iteration counts across molecules ranged from 16 to 31
(GenerativeQC), 14 to 36 (GPU4PySCF tight), and 10 to 15 (GPU4PySCF default).
Across 499 common QC-passed structures, the largest absolute differences
between GenerativeQC and GPU4PySCF tight were about 1.80e-11 Eh in energy and
4.03e-9 Eh/Bohr in any force component. GenerativeQC delivered 1.13× to 2.85×
the tight arm's end-to-end throughput across all ten molecules. Against
GPU4PySCF default, GenerativeQC delivered higher end-to-end throughput on
ethanol, malonaldehyde, benzene, toluene and uracil. GPU4PySCF default led
on the other five. [Main analysis](measure-v1-main-analysis.json),
[default arm analysis](measure-v1-g4pdefault-analysis.json).

## v2 measure block on `99443e1d8`

After [#3246](https://github.com/jinzhezenggroup/generativeqc/pull/3246),
explicit grids use the same Standard stopping criterion as the default
grid. The v2 supplement changed the GenerativeQC build and paired it with
the GPU4PySCF default arm on the same H100. The sample block, grid, gates and
timing definitions were carried forward from v1.

The two arms ran in qz Job `gqc-rmd17-v2-9944-1129-r2`, one H100 80GB in
CQ-NexChem. The GenerativeQC source was
`99443e1d8cf06f43cf01b93d88e8b03a347ce132` on master and the library SHA-256
was `059e3f7cda8423a4872056612e816693f4a09a8bbe626e84f0309bafdd962588`.
Both arms recorded 500 → 500 → 500 → 500. All 20 processes exited
successfully, with zero OOMs.

| Molecule | GenerativeQC | GPU4PySCF default |
| --- | --- | --- |
| ethanol | 0.38 / 0.40 s · 7844 / 9370 · 1627 | 0.95 / 0.97 s · 2784 / 3771 · 2501 |
| malonaldehyde | 0.57 / 0.60 s · 5795 / 6287 · 1689 | 1.13 / 1.14 s · 2459 / 3202 · 2527 |
| benzene | 0.80 / 0.81 s · 4231 / 4485 · 1733 | 1.19 / 1.26 s · 2157 / 2919 · 2641 |
| uracil | 1.03 / 1.07 s · 3322 / 3479 · 1829 | 1.67 / 1.71 s · 1794 / 2157 · 2789 |
| toluene | 1.04 / 1.07 s · 3307 / 3461 · 1869 | 1.46 / 1.49 s · 1996 / 2460 · 2767 |
| naphthalene | 1.64 / 1.72 s · 2102 / 2164 · 2165 | 1.84 / 1.94 s · 1632 / 1925 · 3229 |
| salicylic | 1.66 / 1.75 s · 2078 / 2148 · 2083 | 1.95 / 2.04 s · 1561 / 1827 · 3139 |
| paracetamol | 2.13 / 2.19 s · 1630 / 1688 · 2335 | 2.38 / 2.45 s · 1296 / 1513 · 3617 |
| aspirin | 2.97 / 3.13 s · 1044 / 1067 · 2513 | 2.67 / 3.44 s · 1109 / 1285 · 3919 |
| azobenzene | 3.36 / 3.57 s · 1041 / 1068 · 2803 | 2.59 / 3.25 s · 1128 / 1304 · 4205 |

Median SCF iterations ranged from 11.5 to 20 for GenerativeQC and 10 to 15
for GPU4PySCF. Over 500 common QC-passed structures, the maximum absolute
differences were about 2.76e-10 Eh and 8.34e-6 Eh/Bohr. GenerativeQC delivered
1.26× (paracetamol) to 2.82× (ethanol) GPU4PySCF's end-to-end throughput on
eight molecules. GPU4PySCF led by 6% and 8% on aspirin and azobenzene,
respectively. [v2 analysis](v2/measure-v2-analysis.json). These end-to-end
rates divide 50 structures by one process's wall time, including its cold
start. The [dataset-scale projection](#dataset-scale-projection) gives the
steady ratios and the whole-dataset rate.

## Dataset-scale projection

This section was added on 2026-12-01, after publication, and was not
pre-registered. [dataset_projection.py](stream/dataset_projection.py) reads
only the published manifest and stream bundles and writes
[dataset-projection.json](v2/dataset-projection.json).

The measure block is a sample stratified by molecule. Within each molecule,
`sample.py` draws 50 IDs uniformly without replacement from every unique
configuration. Each stratum holds 100,000 configurations, except azobenzene
with 99,988, so the equal allocation is also proportional and the pooled
sample is self-weighting. A whole-dataset rate divides total labels by total
time. Averaging per-molecule figures overweights the small molecules: the
arithmetic mean of the steady rates gives a ratio of 1.57×, and the mean of
the per-molecule ratios gives 1.41×.

For one process per molecule on one H100, the projected time for a molecule
is its configuration count times the mean steady time of structures 2–50,
plus that process's measured overhead. The overhead is the end-to-end time
minus the steady times. It covers imports, construction, the cold first
structure and the gaps between structures: 17.9–25.0 s for GPU4PySCF and
3.0–7.7 s for GenerativeQC. At 100,000 structures it is below 0.02% of each
molecule's projected time. Both arms passed 500/500, so the projection counts
every structure as a label. With zero observed failures, the one-sided 95%
upper bound on the failure rate is 0.60% per arm and 5.8% per molecule.

| Arm | Projected GPU·h for 999,988 structures | Labels per GPU·h |
| --- | ---: | ---: |
| GenerativeQC | 445.9 | 2243 |
| GPU4PySCF default | 506.3 | 1975 |

GenerativeQC's projected throughput is 1.14× GPU4PySCF's (95% CI 1.08–1.17,
stratified paired bootstrap with 10,000 resamples and measured process overhead
held fixed). Aspirin and azobenzene account for 42% of the projected
GenerativeQC time.

Each ratio below is GenerativeQC throughput over GPU4PySCF throughput on the
same 50 IDs. The confidence intervals use a paired bootstrap over structures
2–50.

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

GPU4PySCF has the larger cold start, so every 50-structure end-to-end ratio
exceeds the steady ratio. In steady state GenerativeQC leads on the same eight
molecules, by 1.12× to 2.48×. GPU4PySCF's steady throughput is 1.20×
GenerativeQC's on aspirin and 1.22× on azobenzene.

In the v2 GenerativeQC aspirin stream, `rmd17:54144` took 22.89 s with 19 SCF
iterations, against a stream median of 2.97 s. The same ID took 3.86 s and 30
iterations in the v1 GenerativeQC stream. It is the only one of the 2,450
steady records in the three measure runs above twice its stream median, and
its cause was not identified. All rates above include it. Without it,
aspirin's GenerativeQC rates become 1213 labels per GPU·h steady and 1180
end to end, above GPU4PySCF's 1109 end to end, and the dataset ratio becomes
1.17×. The 6% aspirin end-to-end lead reported for GPU4PySCF in v2 rests on
this record.

The projection assumes the sampled per-structure times hold over a
100,000-structure process. Each measured process ran 51 structures, including
the repeat, and the processes ran one at a time. Per-molecule rates carry over to
other mixtures of these molecules after reweighting by their counts. The
1.14× ratio applies to the rMD17 mix.

## Deviations from the published labels

Each arm compares its QC-passed samples with the published labels. The
per-molecule offset is the mean of label minus computed energy. Energy
deviations are measured after removing that offset. Force deviations use
Cartesian components. The table gives the range of per-molecule offsets
and the largest per-molecule statistic in each column, rounded for display.
The analysis files retain the recorded precision.

| Arm | Offset range, Eh | Energy max, Eh | Energy RMS, Eh | Force max, Eh/Bohr | Force RMS, Eh/Bohr |
| --- | --- | ---: | ---: | ---: | ---: |
| GenerativeQC v1 | −1.16e-4 to −2.92e-5 | 4.11e-6 | 1.71e-6 | 4.98e-5 | 1.18e-5 |
| GPU4PySCF tight v1 | −1.16e-4 to −2.92e-5 | 4.05e-6 | 1.67e-6 | 4.98e-5 | 1.18e-5 |
| GPU4PySCF default v1 | −1.16e-4 to −2.92e-5 | 4.11e-6 | 1.71e-6 | 5.32e-5 | 1.20e-5 |
| GenerativeQC v2 | −1.16e-4 to −2.92e-5 | 4.11e-6 | 1.71e-6 | 4.96e-5 | 1.19e-5 |
| GPU4PySCF default v2 | −1.16e-4 to −2.92e-5 | 4.11e-6 | 1.71e-6 | 5.32e-5 | 1.20e-5 |

The largest-magnitude offset occurs on aspirin and the smallest on ethanol.
The label deviations include the differences between the ORCA label protocol
and the measured workflows. The offset-removed maxima apply to individual
structures within a molecule.

## Cost and execution records

| qz resource | Recorded pilot work | Allocation elapsed time and charged GPU·h |
| --- | --- | --- |
| CPU data preparation | Machine name and runtime not recorded | not recorded |
| v1 build job, name not recorded | Build of `854ffafb5`, receipt and AOT audit passed per the pilot log summary, 3577 s for the build | not recorded |
| Notebook `gqc-omol25-diag-1129` | On 2026-11-29 UTC, the tune streams span 07:51:58–08:00:44 and 08:11:27–08:36:06, and the measure streams span 08:40:02–09:43:26. Notebook time for the protocol and single-structure probes is not recorded. | not recorded |
| Job `gqc-rmd17-v2-9944-1129` | First v2 submission failed during target selection before measurement. #3211 bundled the stationary AOT targets. | not recorded |
| Job `gqc-rmd17-v2-9944-1129-r2` | The build stage took 3169.819321549963 s (about 3170 s) and the AOT audit passed. The measure streams span 16:21:00–16:54:06 UTC on 2026-11-29. | not recorded |

The stream windows use the first start and last process end in each
`runs.json`, shown to the second. Those receipts cover subprocess work and
the intervals between subprocesses. The two builds used the #3181 sm_90
flags and stationary AOT profiles `pbe_rks;wb97mv_rks;wb97mv_uks`.
The [v2 build receipt](v2/build-receipts/build.json) records actual stage
times, compiler arguments, device and audit status. Separate
[run status](v2/task-exit.json) and [versions](v2/package-versions.json)
describe the v2 measurement.

## Published files and reproduction

- `prep/inventory.py`, `sample.py`, `make_inputs.py`, the sanitized inventory,
  archive checksums, the compressed sampling manifest, and two BSE basis
  snapshots establish the data and input identities.
- `protocol/` retains the GPU4PySCF runner, analyzer, computed per-structure
  records and variant-level label comparisons. On the two-structure probes,
  publishing the per-molecule offset and centered deviation together would
  expose individual label energies, so the summary keeps only the variant-level
  statistics. `stream/` retains the run, gate, probe, analysis and table
  scripts. `build-scripts/` retains the source-era qz build and staging scripts.
- The seven tune and measure run roots retain `runs.json` and
  `streams.json.xz`. Each compressed JSON object groups the original
  per-molecule/engine summaries and records, including repeat-first records,
  residuals, timings and gate statuses. All numeric values and record order
  are preserved. The top-level [streams.json](streams.json) gives byte counts
  and SHA-256 values before and after compaction, including the extracted
  JSON members and the stored XZ files.
- The 110 raw `nvidia-smi.csv` files were omitted. Every peak matched its
  recorded summary. The 117 process and launcher logs, plus an empty stdout
  file, were omitted. Launcher exit status and wall times are retained in
  `runs.json`. Archive inputs, generated coordinate and label files, and
  build products stay outside the publication.

Run these commands from this directory, using Python 3.10+ with NumPy and an
unpacked copy of the checked Materials Cloud archive. Point `npz_dir` at the
directory containing the ten `rmd17_*.npz` files. The commands replay
analysis from recorded results and write to scratch. The manifest records
NumPy 2.2.6 for byte-identical sampling. `make_inputs.py` verifies each
selected geometry's hash and keeps the exported reference labels in scratch.

```bash
npz_dir=/path/to/extracted/rmd17/npz
scratch=$(mktemp -d)
python -I compact_records.py extract . "$scratch/evidence"
python -I sample.py "$npz_dir" archive-hashes.txt "$scratch/manifest-v1.json"
cmp "$scratch/manifest-v1.json" "$scratch/evidence/manifest-v1.json"
python -I prep/inventory.py "$npz_dir" "$scratch/inventory.json"
cmp "$scratch/inventory.json" inventory.json
python -I make_inputs.py "$npz_dir" "$scratch/evidence/manifest-v1.json" "$scratch/inputs"

xz -dc protocol/records-v1/g4p-v1.jsonl.xz > "$scratch/protocol.jsonl"
python -I protocol/protocol_analyze.py "$scratch/protocol.jsonl" \
  "$scratch/inputs/labels.json" "$scratch/g4p-v1-analysis.json"
python -I stream/tune_convergence.py "$scratch/evidence" "$scratch/tune-v2-convergence.json"
for run in tune-v1 measure-v1-main measure-v1-g4pdefault v2/measure-v2; do
  python -I stream/stream_analyze.py "$scratch/evidence/$run" \
    "$scratch/inputs/labels.json" "$scratch/${run##*/}-analysis.json"
done
python -I stream/measure_table.py "$scratch/measure-v1-main-analysis.json" \
  "$scratch/measure-v1-g4pdefault-analysis.json"
python -I stream/measure_table.py "$scratch/measure-v2-analysis.json"
python -I stream/dataset_projection.py . "$scratch/dataset-projection.json"
cmp "$scratch/dataset-projection.json" v2/dataset-projection.json
```

For replay with only the published files, pass `-` instead of
`labels.json` to `stream_analyze.py`. That computes the results independent of
the published labels. `tune_convergence.py` and the tables from the retained
analyses also run from the published files alone. `dataset_projection.py`
uses only the standard library and reads the published files directly. Its
output was byte-identical on Python 3.9, 3.10, 3.11 and 3.12.

The measurement and build scripts are source-era qz copies. Their paths
under `/inspire/hdd/global_user/` point to qz task directories, datasets,
the Python environment and the build cache. `/opt/generativeqc-reuse/`
points to the qz CUDA toolkit, and `/tmp/rmd17-convergence-probe` is qz node
scratch. Set equivalent paths in the shell wrappers and in a copy of the
[qz campaign config](v2/campaign-config.json) when using a different host.
The qz build scripts expect the matching source checkout and the separate
def2-TZVPD BSE snapshot for their environment preflight. The tune reference
uses the first two entries of each tune ID list with the same geometry export.
Analysis replay uses the retained records and requires no qz software or paths.
