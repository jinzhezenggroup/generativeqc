# Transition1x ωB97M-V label production on one H100: GenerativeQC and GPU4PySCF

This directory holds the timing and agreement measurement for ωB97M-V/6-31G(d) energies and analytic forces on a fixed sample of Transition1x configurations. It compares GenerativeQC with GPU4PySCF on one NVIDIA H100, in two Coulomb/exchange treatments: exact J/K ("Direct") and density-fitted J/K ("DF").

The measured build is GenerativeQC `bb066dfaff93a3b644ece1c64928ef153f2b5048`. The first measurement of the same block, on `9d0b83c2337ebe4a94e4bd3b168e50fe0173980a`, is kept in `first-round-9d0b83c/`.

## Statements

The numbered statements below are fixed. Later edits add new statements and do not reword these.

<a id="s1"></a>**S1. Data.**
- Source: Transition1x (Schreiner, Bhowmik, Vegge, Busk and Winther, *Sci. Data* 9, 779 (2022), DOI `10.1038/s41597-022-01870-w`).
- File: `Transition1x.h5` from figshare record `10.6084/m9.figshare.19614657.v4`.
  - Size: 6,623,929,000 bytes.
  - MD5: `faab0413cf6b042b6d50e6272dea9a8c`, equal to the figshare record.
  - SHA-256: `6a20f8a3f49c50d462270d10d4c44ca102e788072e2096a91d70b5a0f598b629`.
- Licence: MIT, as listed by the figshare API.
- Size of the dataset: 10,073 reactions and 9,624,594 configurations, with 4 to 23 atoms each.

<a id="s2"></a>**S2. Sampling.**
- One stream is one reaction. Reactions are stratified into six atom-count bins: 4–9, 10–11, 12–13, 14–15, 16–17 and 18–23 atoms.
- The measure block has 60 streams, allocated 5, 9, 13, 15, 11 and 7 to the bins.
  - Reactions are drawn by systematic sampling with probability proportional to their number of published configurations.
  - From each drawn reaction, 20 configurations are taken by systematic sampling in published order.
  - This gives 1,200 configurations per arm and grid level.
- The tune block (12 streams), measure block (60 streams) and extension block (48 streams) are disjoint by reaction.
- Seed: 20261201 (NumPy 2.2.6 `PCG64` with `SeedSequence`).
- Each stream first computes one untimed warm-up structure, the relaxed reactant.

<a id="s3"></a>**S3. Common settings.** Both programs receive the same Bohr coordinates and the same Basis Set Exchange snapshots:
- 6-31G(d) in the spherical representation;
- def2-universal-JKFIT for the DF arm.

Both also use:
- Treutler/Becke XC grids of the same level;
- analytic forces with grid response;
- one math thread;
- a fresh process for each stream and arm;
- empty kernel caches.

The VV10 grid is level 3 in both programs at both XC grid levels.

<a id="s4"></a>**S4. Versions.**
- **GenerativeQC.** `bb066dfaff93a3b644ece1c64928ef153f2b5048`, built for sm_90 with CUDA 12.9 and g++-12. Native library SHA-256: `cfc4cf2d1459cc0a00b15001880bdbea67d842d4e0943b21fcc5cd57bb195480`. `build/config-items.md` lists the configure options that differ from the defaults of that revision.
- **GPU4PySCF.** Version 1.9.3, with PySCF 2.15.1, CuPy 14.2.0, gpu4pyscf-libxc 0.9.0 and cutensor-cu12 2.8.1, on CUDA runtime 12.9.
- **Hardware.** Each level ran as one Job on one H100 80 GB HBM3 with 20 CPU cores and 200 GiB of memory.

<a id="s5"></a>**S5. Conditions.** Treutler XC grid level 3 is the registered primary condition. Level 5 is the pre-specified second condition. Both levels are reported in full.

<a id="s6"></a>**S6. Estimator.**
- Dataset estimates weight each atom-count bin by its number of published configurations.
- A ratio between the programs is the ratio of these estimates, not a mean of per-stream ratios.
- Intervals are 95% percentile intervals from 10,000 bootstrap replicates. Each replicate resamples streams within bins, with the same streams for both programs (seed 20261201).
- The extension rule was fixed before the measurement: run the 48-stream extension block if any primary ratio has a 95% interval whose relative width exceeds 25%. It was not triggered; the widest relative width was 5.8%.

<a id="s7"></a>**S7. Quality control.** A label counts only when it passes all four gates:
- G1: the SCF converged;
- G2: the energy and forces are finite;
- G3: the largest absolute net-force component is at most 1e-8 Eh/Bohr;
- G4: the largest absolute net-torque component about the centroid is at most 1e-3 Eh at level 3 and 2e-4 Eh at level 5.

The engine-agreement caps are:

| Treatment | Level 3 energy / force | Level 5 energy / force |
| --- | --- | --- |
| DF | 4e-8 Eh / 5e-5 Eh/Bohr | 4e-8 Eh / 5e-5 Eh/Bohr |
| Direct | 2e-9 Eh / 4e-5 Eh/Bohr | 3e-9 Eh / 5e-5 Eh/Bohr |

Gates and caps were frozen from the tune block on this build before the measure block ran. In every arm at both levels, 1,200 configurations were sampled, 1,200 returned, 1,200 converged and 1,200 passed QC. No configuration exceeded an agreement cap.

<a id="s8"></a>**S8. Direct arm.** In the Direct arm, GPU4PySCF spends most of its time per structure in the exact-exchange build. In the tune-block profile (GPU4PySCF 1.9.0, with B3LYP and ωB97X), that build cost 0.47 to 0.50 s per build for both 8 and 19 atoms. Its cost therefore depends little on molecular size in this range. The Direct ratio is read with this in mind.

<a id="s9"></a>**S9. DF arm.** In the DF arm, GenerativeQC falls back to exact long-range exchange on a few configurations. These routes were classified after the measurement by replaying the same calls with a DF trace.
- **Level 3.** The replay covered all 60 streams and found 16 such configurations in 15 streams.
- **Level 5.** Of the 20 replayed streams, 16 fallback configurations were observed. The other 40 streams are inferred to have none, from two indicators: the level-3 classification of the same configurations, and the absence of a 10,000 MiB memory marker at level 5.
- **Ratios without these configurations.** Removing them from both DF arms gives DF throughput ratios of 1.702 [1.676, 1.728] at level 3 and 1.326 [1.308, 1.345] at level 5. The level-5 value holds under the inference above.

<a id="s10"></a>**S10. Second measurement and concurrent activity.** This is the second measurement of the same measure block. It was taken after #3470, merged as `60dcb8bfc`. The first measurement, on `9d0b83c`, is kept in `first-round-9d0b83c/`.

While the measure Jobs ran, other H100 instances carried known other activity, listed with windows in `windows.txt`:
- the #3503 diagnostics and fix validation;
- the ωB97X build, smoke and tune runs;
- a HORM probe Job from another session.

None of the recorded activity ran on the measure Jobs' physical machines. One duplicate HORM Job never executed its command; its node is unknown. The activity of the user's own Codex sessions and of njzjz-bot on the platform is not known to us.

The in-window/out-of-window checks below are post hoc, and they do not change the main result, which uses all configurations. Two caveats apply to all of them: configurations inside the windows are not a random sample, and the two rounds ran on different physical machines.
- Replacing in-window GenerativeQC and GPU4PySCF attempts with their stream medians moved the throughput ratios by at most 0.10%.
- A control that divides each GPU4PySCF configuration's time in this round by its time in the first round showed in-window configurations slower by 1.5–5% at level 3. At level 5 it showed no difference.
- **Exclusion.** For each window set, every configuration that overlaps a window in any arm was removed from all four arms. This moved the four ratios by at most 1.5%. The largest change was level-3 Direct throughput with the GPU-activity windows: 3.284 [3.189, 3.385], against 3.333. An exclusion that leaves an atom-count bin with fewer than two streams is treated as not estimable and does not enter these bounds. This applies to four empty-bin cases. It also applies to the level-5 build set, which leaves one stream in the 14–15-atom bin; that estimate is kept in the file.
- **Attribution.** If the whole contrast is assigned to GPU4PySCF alone, the four ratios move by at most 1.2%.

`l3/window_check_g4p_rounds.json.xz` and `l5/window_check_g4p_rounds.json.xz` hold these figures under `ratio_sensitivity.summary`.

<a id="s11"></a>**S11. Memory.** On this build, GenerativeQC processes keep CUDA stack backing after certain kernels.
- A Direct process held up to 19,616 MiB after a call.
- A DF process held up to 11,646 MiB after an exact long-range fallback.
- GPU4PySCF processes held at most 3,328 MiB.

Issue #3503 describes the cause. PR #3509, merged after this measurement, releases the backing. The timings here are for `bb066df` and do not include that change.

<a id="s12"></a>**S12. Functional.** ωB97M-V is not the functional of the Transition1x labels, which are ωB97X/6-31G(d) from ORCA 5.0.2. The results compare the two programs with each other and are not compared with the labels.

## Main results

All ratios compare GenerativeQC against GPU4PySCF within each J/K treatment so that values above 1 favor GenerativeQC:
- **Throughput** is GenerativeQC divided by GPU4PySCF (`labels_per_gpu_hour_steady`), with 95% bootstrap intervals from `l{3,5}/stream_analyze.json.xz` (`dataset_estimate.ratios`).
- **Dataset GPU hours (warm-cache protocol)** is GPU4PySCF divided by GenerativeQC (`arms.<arm>.dataset_gpu_hours`) from `l{3,5}/dataset_hours.json.xz`, combining steady time, warm-cache startup overhead, and one-time compilation per `protocol/PROTOCOL.md`.
- **Dataset GPU hours (empty-cache measure-stream)** is GPU4PySCF divided by GenerativeQC from `l{3,5}/stream_analyze.json.xz` (`dataset_estimate.ratios`), which extrapolates empty-cache measure-stream startup overhead with 95% bootstrap intervals.

| Level | Treatment | Throughput (GQC / GPU4PySCF) | Dataset GPU hours, warm-cache protocol (GPU4PySCF / GQC) | Dataset GPU hours, empty-cache measure-stream (GPU4PySCF / GQC) |
| --- | --- | --- | --- | --- |
| 3 | DF | 1.682 [1.655, 1.709] | 1.680 (6,822.9 / 4,060.6 h) | 1.693 [1.666, 1.721] |
| 3 | Direct | 3.333 [3.239, 3.432] | 3.330 (24,396.2 / 7,326.5 h) | 3.335 [3.241, 3.434] |
| 5 | DF | 1.317 [1.298, 1.337] | 1.317 (9,616.2 / 7,302.5 h) | 1.325 [1.306, 1.344] |
| 5 | Direct | 2.485 [2.422, 2.549] | 2.483 (26,200.3 / 10,551.7 h) | 2.487 [2.425, 2.552] |

The first measurement on `9d0b83c` gave these throughput ratios, from `first-round-9d0b83c/l{3,5}/stream_analyze.json.xz`:

| Level | DF | Direct |
| --- | --- | --- |
| 3 | 1.237 [1.220, 1.255] | 2.972 [2.894, 3.055] |
| 5 | 0.821 [0.810, 0.833] | 1.853 [1.669, 1.988] |

`summary.json` gives each headline value with its source file and JSON path.

## Files

- `l3/` and `l5/` hold the frozen-tool outputs for this build, as `.json.xz`:
  - `stream_analyze`, `engine_agreement`, `dataset_hours`, `startup_analyze` and `memory_peaks`;
  - `compare_runs` at level 3 only (one against eight math threads);
  - `route_classify` and `fallback_accounting` (the DF-trace replay);
  - `window_check_gpu_diag`, `window_check_build` and `window_check_shared_disk_io`;
  - `window_check_g4p_rounds`, the GPU4PySCF round control with `ratio_sensitivity`;
  - `records/`, the per-configuration records.
- `first-round-9d0b83c/` holds the same analyses and records for the first measurement. Its routes are inferred from this build's replay.
- `protocol/` holds the frozen protocol, gates and caps. `build/` holds the build receipt, the campaign configuration and the configure options.
- `windows.txt` lists every known window, with its source session.
- `records-manifest.json` gives the path, size and SHA-256 of every record file.
- `prepare.sh` rebuilds this directory from the pinned pilot directory and a local mirror of the named run outputs. It replaces absolute paths with paths relative to the campaign root. Run `sh prepare.sh --help` for its arguments.
- To verify and assemble the record parts of a step in order, read its root record with `tools.generativeqc_validation.record.load_record`.
- `tools/` holds the analysis scripts and the sampling manifest.

Every number in this README can be recomputed from files in this directory.
