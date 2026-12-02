# Formal measurement: ωB97M-V/6-31G(d) on `9d0b83c23` (2026-12-02)

Protocol: `../PROTOCOL.md`, section "Formal measurement: ωB97M-V", frozen at
local commit `749c65e54` before any measure data existed. Every number below
comes from the files in this directory; the source is named with each table.

## Runs

| | Level 3 | Level 5 |
| --- | --- | --- |
| Job | `t1x-wb97mv-measure-l3` | `t1x-wb97mv-measure-l5` |
| Card | H100 80 GB HBM3, one per Job | same |
| Started, finished (UTC) | 07:15:19, 16:50:15 | 07:16:59, 17:20:05 |
| Steps, exit codes | measure 0; startup-empty 0; startup-warm 0; threads-1 0; threads-8 0 | measure 0 |
| Stream processes | 240 (60 streams × 4 arms), all return code 0 | 240, all return code 0 |

The two Jobs used 19.6 H100 card-hours (`run-l{3,5}-meta/started`,
`finished`). The analysis was run on the qz CPU notebook with
`remote/run_measure_analysis.sh wb97mv {3,5}` from qz `work-v7`. On
2026-12-02 the qz copies of the analysis scripts and of the
`gates-measure-wb97mv-l{3,5}.json` and `caps-measure-wb97mv-l{3,5}.json` files
matched this commit's sha256. The analysis outputs are in
`measure-wb97mv-l{3,5}-9d0b83c/`. The per-structure records are packed with
`../compact_records.py` in `records-l{3,5}/`.

## Throughput

Source: `measure-wb97mv-l{3,5}-9d0b83c/stream_analyze.json`. The estimates are
configuration-weighted over the six bins. Intervals are 95% bootstrap
intervals, with streams resampled within bins and paired across engines.

Every arm at both levels completed the chain sampled → returned → converged →
QC-passed for 1200 of 1200 structures, with no failures.

**Level 3 (primary condition)**

| Arm | s per label | Labels per GPU hour | P50 / P90 steady s | SCF iterations P50 |
| --- | --- | --- | --- | --- |
| GenerativeQC DF | 2.094 [2.043, 2.143] | 1,719 [1,680, 1,762] | 2.01 / 2.75 | 20 |
| GPU4PySCF DF | 2.591 [2.551, 2.631] | 1,390 [1,368, 1,411] | 2.58 / 3.07 | 11 |
| GenerativeQC Direct | 3.279 [3.166, 3.388] | 1,098 [1,063, 1,137] | 3.20 / 4.36 | 17 |
| GPU4PySCF Direct | 9.744 [9.600, 9.887] | 369 [364, 375] | 9.55 / 10.83 | 11 |

**Level 5 (pre-specified second condition)**

| Arm | s per label | Labels per GPU hour | P50 / P90 steady s | SCF iterations P50 |
| --- | --- | --- | --- | --- |
| GenerativeQC DF | 4.274 [4.159, 4.385] | 842 [821, 866] | 4.11 / 5.62 | 21 |
| GPU4PySCF DF | 3.510 [3.448, 3.572] | 1,026 [1,008, 1,044] | 3.46 / 4.26 | 11 |
| GenerativeQC Direct | 5.770 [5.337, 6.450] | 624 [558, 675] | 5.28 / 7.24 | 21 |
| GPU4PySCF Direct | 10.691 [10.533, 10.854] | 337 [332, 342] | 10.55 / 12.04 | 11 |

**Engine ratios.** Each ratio is GenerativeQC labels per GPU hour divided by
GPU4PySCF's, within one arm.

| Level, arm | Ratio | 95% interval | Relative width |
| --- | --- | --- | --- |
| L3 DF | 1.237 | [1.220, 1.255] | 2.9% |
| L3 Direct | 2.972 | [2.894, 3.055] | 5.4% |
| L5 DF | 0.821 | [0.810, 0.833] | 2.8% |
| L5 Direct | 1.853 | [1.669, 1.988] | 17.3% |

**Extension rule.** Every relative width is below 25%, so the extension block
is not run at either level.

The re-tune on the tune block gave these preliminary ratios: L3 1.24 and
2.97, L5 0.82 and 1.78 (`../tune/retune-9d0b83c/`).

**Dataset GPU hours (10,073 reactions, 9.62 M configurations).**

- **Level 3.** Source: `measure-wb97mv-l3-9d0b83c/dataset_hours.json`. Each
  total is the steady term plus the warm-cache start-up term plus the one-time
  compilation term.

  | Arm | Total | Steady | Warm start-up | One-time compilation |
  | --- | --- | --- | --- | --- |
  | GenerativeQC DF | 5,612 | 5,597 | 14.2 | 0.0001 |
  | GPU4PySCF DF | 6,941 | 6,926 | 14.7 | 0.006 |
  | GenerativeQC Direct | 8,783 | 8,765 | 17.8 | 0.0001 |
  | GPU4PySCF Direct | 26,085 | 26,051 | 33.5 | 0.006 |

- **Level 5.** No start-up pair was run at this level, so only the steady
  term is given: GenerativeQC DF 11,426, GPU4PySCF DF 9,384, GenerativeQC
  Direct 15,425 and GPU4PySCF Direct 28,583. The empty-cache start-up of the
  measure streams adds 29, 86, 32 and 105 hours in the same order
  (`stream_analyze.json`).

## Stall at 14:28–14:34 UTC (Level 5 GenerativeQC Direct)

**What happened.** One structure took 346.5 s, `t1x:C6H10O/rxn9898:1736`,
started 14:28:04 UTC. The other 19 structures of that stream took 6.6–7.9 s.
Its work counts were normal: 19 SCF iterations, 16 provisional and 3 target
nonlocal Focks.

**Evidence that this was a host-side stall.**

- **GPU idle.** The stream's 200 ms `nvidia-smi` samples show 100% GPU
  utilisation until 14:28:0x, 0% from 14:28:10 to 14:33:40, and 100% again
  from 14:33:50. Device memory stayed at 19,625 MiB throughout.
- **No JIT work.** The GenerativeQC arm created no kernel-cache directories,
  so this was not a JIT compilation.
- **Both Jobs stalled.** The level-3 Job ran on another node. Its GPU4PySCF
  Direct stream `C5H12O/rxn3042` stopped between two structures from 14:28:13
  to 14:33:50 (a 336.8 s gap; no other gap in either Job exceeds 5 s). That
  stall fell outside the timed call and did not enter its timings.
- **Concurrent shared-disk load.** From 14:27:45 UTC this session ran an
  `rsync` of `runs/ab3461` from the qz shared disk without the `*-cache`
  exclude. That walked the CuPy cache trees of 192 stream runs. It was stopped
  at 14:32:52, and the stall ended at 14:33:50. A second `rsync` with the
  excludes started at 14:33:02, and no further stall occurred.

**Likely cause.** Shared-filesystem metadata load from that unfiltered
`rsync`. This is not proven.

**Frozen result.** The structure passed every gate and stays in the frozen
estimate. The protocol has no exclusion rule.

**Sensitivity (not frozen).** `../stream/stall_sensitivity.py` replaces that
one structure's seconds with the median of the stream's other 19 structures
(6.87 s), and `stream_analyze.py` is then rerun unchanged. Result:
`sensitivity-l5-stall/stream_analyze.json`.

- GenerativeQC Direct: 5.476 s [5.300, 5.648] per label, or 657
  [637, 679] labels per GPU hour.
- L5 Direct ratio: 1.953 [1.907, 2.000], relative width 4.8%.
- Every other arm and ratio is unchanged.

**For the re-measure.** No bulk reads of the qz shared disk while measure Jobs
run. Pulls must use `--exclude='*-cache' --exclude='pytest-cache-*'
--exclude=basis`, or wait until the Jobs finish.

## Engine agreement

Source: `measure-wb97mv-l{3,5}-9d0b83c/engine_agreement.json`, all 1200
structures per J/K treatment. Columns are maximum |ΔE| in Eh, maximum |ΔF|
component in Eh/Bohr, the frozen caps and the exceedances.

| Level, treatment | Max \|ΔE\| | Max \|ΔF\| | Caps (E / F) | Exceedances |
| --- | --- | --- | --- | --- |
| L3 DF | 2.31e-8 | 4.75e-5 | 4e-8 / 5e-5 | 0 |
| L3 Direct | 1.62e-9 | 4.37e-5 | 2e-9 / 4e-5 | 1 (force): `t1x:C5H10O/rxn9468:627` |
| L5 DF | 2.30e-8 | 2.62e-5 | 4e-8 / 5e-5 | 0 |
| L5 Direct | 1.78e-9 | 2.62e-5 | 3e-9 / 5e-5 | 0 |

The exceedance does not change QC status. On the same structure the DF
difference is 4.21e-5. The L3 DF maximum (4.75e-5) is on
`C5H10O/rxn9468:443`, in the same stream.

Net torque maxima over all arms are 4.5e-4 Eh at L3 (gate 1e-3) and 5.8e-5 Eh
at L5 (gate 2e-4). Net force maxima are ≤ 6.1e-12 Eh/Bohr (gate 1e-8).

## Device memory

Source: `measure-wb97mv-l{3,5}-9d0b83c/memory_peaks.json`. Columns are the
largest process value after a structure and the largest device-wide
`nvidia-smi` sample, in MiB.

| Arm | L3 after | L3 sampled | L5 after | L5 sampled |
| --- | --- | --- | --- | --- |
| GenerativeQC DF | 11,646 | 13,569 | 11,646 | 13,505 |
| GPU4PySCF DF | 1,484 | 2,479 | 1,868 | 2,537 |
| GenerativeQC Direct | 19,616 | 20,523 | 19,616 | 20,553 |
| GPU4PySCF Direct | 3,320 | 3,999 | 3,328 | 4,007 |

**GenerativeQC DF memory jump.** In 15 of 60 streams GenerativeQC DF jumped
from 668 MiB to 11,646 MiB and stayed there. The same structures jumped at
both levels:

- `C3H7NO/rxn3582:79`
- `C4H3NO/rxn9431:53`
- `C4H5N3/rxn6769:2544`
- `C4H5NO2/rxn5175:1205`
- `C4H6N2/rxn1009:1218`
- `C4H6O2/rxn9186:1772`
- `C4H6O2/rxn9324:362`
- `C5H11NO/rxn10024:1561`
- `C5H12O2/rxn9646:3594`
- `C5H12O2/rxn9652:1022`
- `C5H7NO/rxn8559:561`
- `C5H8O/rxn4770:374`
- `C5H9NO/rxn5222:1016`
- `C5H9NO/rxn6736:436`
- `C7H14/rxn5889:613`

At level 3 each of these structures takes 1.6–1.8× its stream's median time.
No other arm jumped. The cause was not traced. It is the same behaviour seen
for `C6H12O/rxn5941` on the tune block.

## Start-up and threads (level-3 Job, tune block, 12 streams)

**Start-up.** Source: `measure-wb97mv-l3-9d0b83c/startup_analyze.json`. Mean
start-up overhead per process in seconds; the warm-cache column covers
processes after the first.

| Arm | Empty cache | Warm cache | One-time compilation |
| --- | --- | --- | --- |
| GenerativeQC DF | 5.5 | 5.2 | 0.20 |
| GPU4PySCF DF | 27.2 | 5.3 | 21.9 |
| GenerativeQC Direct | 6.8 | 6.5 | 0.48 |
| GPU4PySCF Direct | 32.9 | 12.0 | 21.0 |

**Threads.** Source: `measure-wb97mv-l3-9d0b83c/compare_runs.json`, 36
structures per arm.

- **Time:** 8 threads against 1 gave 0.997, 0.992, 1.001 and 1.001 (GPU4PySCF
  DF, GPU4PySCF Direct, GenerativeQC DF, GenerativeQC Direct).
- **Work:** iteration counts were identical.
- **Results:** results differed by ≤ 2e-12 Eh and ≤ 8e-9 Eh/Bohr.
