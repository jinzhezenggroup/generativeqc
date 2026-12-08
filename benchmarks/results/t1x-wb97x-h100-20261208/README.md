# Transition1x ωB97X label production on one H100: GenerativeQC and GPU4PySCF

This directory holds the timing and agreement measurements for ωB97X/6-31G(d) energies and analytic forces on a fixed sample of Transition1x configurations. It compares GenerativeQC with GPU4PySCF 1.9.3 on one NVIDIA H100, in two Coulomb/exchange treatments: exact J/K ("Direct") and density-fitted J/K ("DF").

Three sets of results are kept apart:
- **Re-measurement (main result).** GenerativeQC build F, `5f8269e5c630855e07bde02e06caedecb14d4ffb`, timed on 2026-12-08 (batch `20261208a`). It covers the 60-stream measure block (`l3/`, `l5/`) and the 48-stream extension block (`extension/`). `combined-108/` pools the two blocks.
- **First measurement.** The same measure block on `589b5c1`, timed on 2026-12-04, is kept in `first-round-589b5c1/`.
- **Post-hoc diagnosis.** `diagnosis-post-hoc/` holds a diagnosis of the one configuration that exceeded an agreement cap. It ran after the re-measurement had ended and changes no measured number.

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

The file identity is in `tools/manifest-v3.json.xz` (`source_file`); the source, licence and label provenance are in `protocol/PROTOCOL.md`.

<a id="s2"></a>**S2. Sampling, and the same measure block as ωB97M-V.**
- One stream is one reaction. Reactions are stratified into six atom-count bins: 4–9, 10–11, 12–13, 14–15, 16–17 and 18–23 atoms.
- The measure block has 60 streams, allocated 5, 9, 13, 15, 11 and 7 to the bins.
  - Reactions are drawn by systematic sampling with probability proportional to their number of published configurations.
  - From each drawn reaction, 20 configurations are taken by systematic sampling in published order.
  - This gives 1,200 configurations per arm and grid level.
- Each stream first computes one untimed warm-up structure, the relaxed reactant. After the stream it recomputes its first configuration once (role `repeat-first`); that call is recorded separately and never counted.
- Seed: 20261201 (NumPy 2.2.6 `PCG64` with `SeedSequence`).
- **This is the measure block of the ωB97M-V measurement** in `../t1x-wb97mv-h100-20261203/`. The evidence is in `summary.json` (`measure_block_vs_wb97mv`):
  - the sampling manifest `tools/manifest-v3.json.xz` is byte-identical to that directory's copy (decompressed SHA-256 `de892a63c93977dfbff1095d31bfa58e0f5c4715aafcf866bd2377d0d249dddf` in both);
  - at both grid levels and in all four arms, the published records of the two directories hold the same 60 streams, the same 1,200 production IDs, the same 60 warm-up IDs and the same 60 `repeat-first` IDs.

<a id="s3"></a>**S3. Extension block.**
- 48 streams, 8 per atom-count bin, 20 configurations each, from the same manifest. Its 960 counted configurations had never been computed for ωB97X or ωB97M-V before this run. This was checked on 2026-12-05 against the campaign's input stream lists, ID lists and geometry files, its run directories and its analysis trees, including compressed files.
- Its registered role was to extend the measure block when an interval was too wide. Here it is an independent check instead. It was measured once, together with the re-measurement, on the same build, with the same four arms, gates, caps and estimator. It is reported separately, and the combined 108-stream estimate is a secondary result. The goal was decided on the 60-stream measure block only.
- Eight of the 48 untimed warm-up structures have the same coordinates as a structure in another block or in the development set, because one reactant can start several reactions. Warm-ups are not timed, and no counted configuration is shared between the measure, tune, extension and development blocks.

<a id="s4"></a>**S4. Common settings.** Both programs receive the same Bohr coordinates and the same Basis Set Exchange snapshots:
- 6-31G(d) in the spherical representation;
- def2-universal-JKFIT for the DF arm.

Both also use:
- restricted ωB97X, which has no VV10 term and no nonlocal grid;
- Treutler/Becke XC grids of the same level;
- analytic forces with grid response;
- each engine's default SCF stopping criteria;
- one math thread;
- a fresh process for each stream and arm, with empty kernel caches and the arm order rotated by stream.

These settings are in `protocol/PROTOCOL-wb97x-measure.md` and `protocol/PROTOCOL.md`.

<a id="s5"></a>**S5. Versions.**
- **GenerativeQC.** Build F, `5f8269e5c630855e07bde02e06caedecb14d4ffb`, built for sm_90 with nvcc 12.9.86, g++-12 12.3.0, sccache 0.16.0 and Python 3.11.16.
  - Native library SHA-256: `61fdb2c2936cf2ff7f23a28e120f142fd41f8effae27966f493dbe93ab32b6e4`.
  - Native source identity: `50b5e8a04e177b0d93a8f0acf7f40d027be0c41ccd84a6689d6b410a7d9607c9`.
  - Timed worker SHA-256: `75930d71ef69cc03e081812f8f733f42d6114d24a24f1ec5e563e522febb44a2`. Campaign configuration SHA-256: `c1bb808a20e4cb23b36350767a2161bab6f558c0c17170bc206d7020928a41a2`.
  - Before timing, every run checked that the library, the native source identity and the campaign configuration agree with the build receipt (`receipts/<run>/frozen-check.txt`, `snapshot-native-readback.json`).
- **ωB97X kernels: compiled ahead of time.** `build/config-items.md` lists every configure option, with paths stripped, and the differences from the ωB97M-V build:
  - the automatic Libxc CUDA XC catalog is on and restricted to `WB97X`;
  - the stationary force profiles are `b3lyp_rks;wb97mv_rks;libxc_262154_rks`, where `libxc_262154_rks` is the ωB97X force profile.

  The AOT audit returned PASS, and no artifact requires driver PTX JIT. The one-time compilation term in `l{3,5}/dataset_hours.json.xz` is 0.0 h for both GenerativeQC arms.
- **GPU4PySCF.** Version 1.9.3, with PySCF 2.15.1, CuPy 14.2.0, Libxc 7.1.2 (CUDA) and NumPy 2.4.6, on CUDA runtime 12.9 (`build/reference-environment.json`). 1.9.3 was the latest release on PyPI and GitHub when checked before the measurement (`build/qualification-F.md`, section 4). The GenerativeQC processes use CuPy 13.6.0.
- **Hardware.** NVIDIA H100 80GB HBM3 at 700 W, driver 595.58.03, with 20 CPU cores per run (`cpu.max` in `receipts/<run>/job-context.txt`).

<a id="s6"></a>**S6. How the runs were hosted.** The re-measurement ran as four runs on four dedicated notebooks, each with one H100 and on a different machine. The four started together: each waited at a shared barrier until all four were ready, which happened at 08:21:13–08:21:22Z (`receipts/<run>/barrier.txt`).

| Run | Notebook | Machine | Timed steps (UTC, 2026-12-08) |
| --- | --- | --- | --- |
| measure, level 3 | `gqc-dft-t1x-wb97x-1208f` | `qb-prod-gpu547` | measure 08:21:13–13:26:59; startup-empty to 13:46:26; startup-warm to 14:01:42; threads-1 to 14:21:12; threads-8 to 14:40:33 |
| measure, level 5 | `gqc-dft-t1x-wb97x-1208d` | `qb-prod-gpu096` | measure 08:21:18–13:51:31; startup-empty to 14:11:55; startup-warm to 14:28:06 |
| extension, level 3 | `gqc-dft-t1x-wb97x-1208e` | `qb-prod-gpu027` | extension 08:21:21–12:33:27 |
| extension, level 5 | `gqc-dft-t1x-wb97x-1207b` | `qb-prod-gpu139` | extension 08:21:22–12:48:34 |

Every step exited 0 (`receipts/<run>/steps.tsv`). The first measurement ran as two platform Jobs, one per level, on `qb-prod-gpu002` (level 3) and `qb-prod-gpu027` (level 5), from 07:32Z to 15:51Z on 2026-12-04 (`first-round-589b5c1/l{3,5}/receipts/`).

<a id="s7"></a>**S7. Conditions.** Treutler XC grid level 3 is the registered primary condition. Level 5 is the pre-specified second condition. Both levels are reported in full.

<a id="s8"></a>**S8. Estimator.**
- Dataset estimates weight each atom-count bin by its number of published configurations.
- A ratio between the programs is the ratio of these estimates, not a mean of per-stream ratios.
- Intervals are 95% percentile intervals from 10,000 bootstrap replicates. Each replicate resamples streams within bins, with the same streams for both programs (seed 20261201).
- The 25% interval-width rule for the extension block was not triggered in either measurement. The widest relative width was 9.2% in the re-measurement and 8.3% in the first measurement.

<a id="s9"></a>**S9. Quality control.** A label counts only when it passes all four gates:
- G1: the SCF converged;
- G2: the energy and forces are finite;
- G3: the largest absolute net-force component is at most 1e-8 Eh/Bohr;
- G4: the largest absolute net-torque component about the centroid is at most 2e-3 Eh at level 3 and 4e-4 Eh at level 5.

The engine-agreement caps are the same at both levels:

| Treatment | Energy | Force component |
| --- | --- | --- |
| DF | 4e-8 Eh | 5e-5 Eh/Bohr |
| Direct | 5e-9 Eh | 5e-5 Eh/Bohr |

Gates and caps were frozen from the tune block of the first build before the first measurement (`protocol/gates-*.json`, `protocol/caps-*.json`), and both measurements use them unchanged. In every arm at both levels, every sampled configuration returned, converged and passed QC: 1,200 per arm in the measure block of both measurements, and 960 per arm in the extension block.

<a id="s10"></a>**S10. The one agreement-cap exceedance.** In the re-measurement, one configuration exceeded the caps: `t1x:C3H3NO3/rxn6966:201`, at level 5 only.
- **What happened.** Both GenerativeQC arms converged and passed every QC gate, but to a state 0.1098 Eh above the GPU4PySCF solution:

  | Arm | Energy (Eh) | SCF iterations |
  | --- | --- | --- |
  | GenerativeQC DF | −396.21321445 | 32 |
  | GenerativeQC Direct | −396.21317554 | 37 |
  | GPU4PySCF DF | −396.32306212 | 15 |
  | GPU4PySCF Direct | −396.32301814 | 15 |

  The largest force-component difference is 0.0749 Eh/Bohr in both treatments.
- **How it was found.** The engine-agreement comparison with GPU4PySCF and the comparison with the Transition1x labels both flag it; the label-free QC gates did not. Without this configuration, the largest level-5 differences are 2.29e-8 Eh (DF) and 5.16e-10 Eh (Direct) in energy, and 1.81e-5 Eh/Bohr in force. Against the labels, the level-5 GenerativeQC energy offset for reaction rxn6966 is −5.72e-3 Eh (DF) and −5.78e-3 Eh (Direct). For every other reaction it lies between −4.35e-4 and −5.7e-5 Eh, and GPU4PySCF's offset for rxn6966 is −2.31e-4 Eh (DF).
- **Where it does not happen.** GenerativeQC reaches the GPU4PySCF state on this configuration at level 3 in the re-measurement (24 iterations), and at both levels in the first measurement (20 iterations at level 5, DF). The extension block has no exceedance.
- **What was done.** The block was not re-measured, and the numbers stand: every ratio in this README includes the configuration. *Post hoc*, removing it from all four arms at level 5 gives throughput ratios of 2.601 [2.509, 2.678] (DF) and 2.539 [2.458, 2.626] (Direct), against 2.601 [2.508, 2.677] and 2.538 [2.457, 2.625] with it (`l5/sensitivity_rxn6966_201.json.xz`).
- **The same configuration on RTX 5090.** The RTX 5090 measurement of the same configuration and build reports the same GenerativeQC energies to 1e-10 Eh, with the same iteration counts (`../t1x-wb97x-rtx5090-20261208/README.md`, #3600).

<a id="s11"></a>**S11. Diagnosis and fix came after the measurement.** The diagnosis in `diagnosis-post-hoc/` is post hoc. It ran from 15:02Z to 15:24Z on 2026-12-08, about 17 GPU-minutes on notebook `gqc-dft-t1x-wb97x-1208e`, after the last timed step had ended at 14:40:33Z.
- It found that from its default cold start, GenerativeQC's strict-FP64 CUDA RKS solver converges here to an aufbau-occupied stationary point that is an internal saddle. The lowest real orbital-Hessian eigenvalue is −0.109 Eh, along the HOMO→LUMO rotation.
- From a MINAO guess, GenerativeQC Direct reaches the ground state.
- The defect is tracked in issue #3606. Any fix comes after this measurement, and none of the timings here include it.

<a id="s12"></a>**S12. DF exact long-range fallback.** In the DF arm, GenerativeQC falls back to exact long-range exchange (`df_exact_erf_fallback`) when the fitted erf metric response is refused.
- **Routes.** For build F the route was read from the timed worker's own untraced execution fields (`l{3,5}/route_counters.json.xz`), so no replay was needed. For `589b5c1` it comes from a replay of the same calls with a trace.
- **Counts.**
  - The measure block has 16 such configurations of 1,200, at both levels and in both measurements, and they are the same 16 IDs.
  - The extension block has 10 of 960 at each level.
  - The tune block has 1 of 275 (`t1x:C6H12O/rxn5941:1941`). The tune block therefore under-samples the fallback (1/275, against 16/1,200 in the measure block), so the entry gate for the re-measurement added a DF check on a 180-stream development set.
- **Cost per fallback configuration** (mean seconds per label, `fallback_accounting.json.xz`, `seconds_per_label`):

  | Measurement | Level | GenerativeQC DF | GPU4PySCF DF |
  | --- | --- | --- | --- |
  | First, `589b5c1` | 3 | 6.161 | 0.902 |
  | First, `589b5c1` | 5 | 6.665 | 1.419 |
  | Re-measurement, F | 3 | 1.774 | 0.892 |
  | Re-measurement, F | 5 | 2.032 | 1.407 |
- **Post hoc: without the fallback configurations.** Removing them from both DF arms gives these DF throughput ratios:

  | Block | Level 3 | Level 5 |
  | --- | --- | --- |
  | Re-measurement, measure | 2.826 [2.713, 2.910] | 2.695 [2.617, 2.755] |
  | Re-measurement, extension | 2.716 [2.590, 2.842] | 2.791 [2.697, 2.884] |
  | First measurement | 1.100 [1.075, 1.127] | 1.085 [1.067, 1.105] |

`fallback_accounting.json.xz` holds these in the schema of `../t1x-wb97mv-h100-20261203/`. It applies the same frozen tool (`tools/stream/fallback_accounting.py`) to the route classification named in its `inputs`. The ωB97M-V file's replay-specific keys are absent here: `memory_marker_membership`, `replay_delta_flags`, `scf_iteration_slow`, `rxn6966_slowest` and `l5_route_coverage`. No replay was needed, because every route is known.

<a id="s13"></a>**S13. First measurement, and why there is a re-measurement.**
- The first measurement, on `589b5c1`, reported every ratio as registered. Its tune-block PASS was the condition for starting it, not a prediction of its result (`protocol/PROTOCOL-wb97x-measure.md`, "Reporting and pre-launch commitments").
- Its DF ratios were close to 1, and its Direct ratios were about 1.25 (see the main results). The 16 exact long-range configurations took 6.16 s each in GenerativeQC at level 3, against 0.90 s in GPU4PySCF.
- On 2026-12-05 the user set a new goal: on a single re-measurement of the same 60-stream measure block, all four throughput ratios should have a 95% lower bound above 1.2. The re-measurement could start only after an entry gate on one build:
  - on the tune block, all four lower bounds above 1.2;
  - on the 180-stream development set, the DF lower bound above 1.2 at both levels;
  - the frozen caps hold.
- Optimization PRs were merged into GenerativeQC, and the entry gate passed on build F (`optimization/README.md`). The measure block was then re-measured once.

The tune block, the development set and the measure block compare as follows (throughput, GenerativeQC over GPU4PySCF):

| Build | Level | Treatment | Tune block (275 configurations) | Development set (3,600) | Measure block (1,200) |
| --- | --- | --- | --- | --- | --- |
| `589b5c1` | 3 | DF | 1.122 [1.071, 1.179] | — | 1.017 [0.977, 1.058] |
| `589b5c1` | 3 | Direct | 1.267 [1.178, 1.374] | — | 1.258 [1.209, 1.313] |
| `589b5c1` | 5 | DF | 1.111 [1.081, 1.143] | — | 1.032 [1.003, 1.060] |
| `589b5c1` | 5 | Direct | 1.202 [1.113, 1.306] | — | 1.247 [1.201, 1.296] |
| F | 3 | DF | 2.868 [2.785, 2.957] | 2.782 [2.730, 2.832] | 2.672 [2.539, 2.786] |
| F | 3 | Direct | 2.774 [2.597, 2.977] | — | 2.687 [2.596, 2.784] |
| F | 5 | DF | 2.758 [2.693, 2.827] | 2.725 [2.689, 2.760] | 2.601 [2.508, 2.677] |
| F | 5 | Direct | 2.701 [2.549, 2.871] | — | 2.538 [2.457, 2.625] |

The tune values for `589b5c1` come from goal round 1 (`optimization/goal-round-1-589b5c1/`). The F tune and development values come from the entry gate (`optimization/entry-gate-F/`).

<a id="s14"></a>**S14. Activity during the re-measurement.** The quiet window ran from 08:21:13Z to 14:40:33Z. Its rule: no GPU work on the run notebooks besides the runs, no builds, and no bulk shared-storage I/O by any session of this project. `activity/activity-wb97x-remeasure-F.json` holds the scan. It found no compute or bulk shared-storage overlap, so no window check was run.
- **Known activity.**
  - No platform GPU Job or HPC job was active at 08:28:07Z or at the end snapshot.
  - Notebook `gqc-dft-t1x-wb97x-1207c`, on `qb-prod-gpu046`, which ran no timed step, was stopped by the idle rule inside the window (08:36–08:50Z). Its GPU stayed at 0% utilization.
  - The measuring session read small files through a CPU notebook: exit-receipt polls every 10 minutes, and copies of 3.4–6.1 MB rate-limited to 2,000 KB/s. It also pushed scripts to GitHub at 12:46:28Z and read platform APIs. All of this is listed in `activity/session-activity-dft-t1x.md`.
  - Early analyses ran on a separate local machine from those copies, while other steps were still timing: extension level 3 at 12:44Z, extension level 5 at 12:54Z, measure level 3 at 13:35Z and measure level 5 at 13:55Z.
  - The paper session made platform-metric reads only.
- **In-container progress checks.** During timing, the measuring session ran commands inside the timed containers through `notebook exec`: `ls`, a line count of the records files, `stat`, and once one `nvidia-smi` query.
  - 09:07–09:08Z, on all four runs, including the `nvidia-smi` query;
  - 11:07Z, on all four runs;
  - 11:42Z, on all four runs, then `stat` on the measure level-3 and extension level-3 runs;
  - 13:07Z, on the two measure runs.

  The protocol allows only polls of small status and exit receipts during timing (`protocol/PROTOCOL-wb97x-measure.md`, "Isolation"), and these checks went beyond that. Their effect on the timings was not measured.
- **Unknown activity:** the user's own Codex sessions, njzjz-bot, other tenants on the four machines, and two CPU notebooks of another project that were running.

<a id="s15"></a>**S15. Memory.** After a call, a GenerativeQC process held at most 747 MiB (DF) and 629 MiB (Direct). This is the larger of the worker's `device_memory_mib_after` and `gpu_memory_used_mib_after`, in either block and at either level. GPU4PySCF processes held at most 1,749 MiB (DF) and 2,995 MiB (Direct) (`device_memory.json.xz`).

<a id="s16"></a>**S16. Labels.** ωB97X/6-31G(d) is the functional and basis of the Transition1x labels, which come from ORCA 5.0.2 (`protocol/PROTOCOL.md`). `label_comparison.json.xz` compares every QC-passed configuration with its label.
- **Offsets.** For each reaction (stream), the offset is the mean of label minus computed energy over its configurations. Energies are compared after removing that offset (`offset_per_stream`, `energy_offset_removed`). Forces are compared per Cartesian component, without an offset.
- **Units.** Energies are in Eh and forces in Eh/Bohr. The labels are converted from eV and eV/Å with the CODATA 2014 constants of `ase.units` 3.22.1: 1 Eh = 27.211386024367243 eV and 1 Bohr = 0.5291772105638411 Å (`label_units`; `tools/stream/stream_analyze.py`).
- **Results.** Over the measure block, the level-3 offset-removed energy RMS is 2.71e-5 Eh (DF) and 2.86e-5 Eh (Direct) for both programs. The force-component RMS is 7.47e-5 Eh/Bohr (DF) and 7.83e-5 Eh/Bohr (Direct). At level 5, configuration rxn6966:201 dominates the GenerativeQC maxima (S10).

<a id="s17"></a>**S17. Direct arm.** The protocol requires that a Direct ratio be quoted with this sentence (`protocol/PROTOCOL.md`, "Engines and arms"):
> In the Direct arm GPU4PySCF 1.9.0 spends 7 to 10 s per structure from 8 to 19 atoms. Phase timers and cProfile on an 8-atom and a 19-atom tune structure, with the GPU to itself, put that time in the exact-exchange build (`gpu4pyscf/scf/jk.py`, `get_k`): 0.47 to 0.50 s per build for both sizes and for B3LYP and ωB97X, against 0.02 to 0.04 s for each Coulomb build and XC integration […]. Eight math threads do not change it.

The omitted source list names the profiling script and its outputs, published here as `protocol/g4p_direct_profile.py` and `protocol/g4p-direct-profile-{B3LYP,HYB_GGA_XC_WB97X}.json`.

## Main results

All ratios compare GenerativeQC against GPU4PySCF within each J/K treatment, so values above 1 favour GenerativeQC:
- **Throughput** is GenerativeQC divided by GPU4PySCF (`labels_per_gpu_hour_steady`), with 95% bootstrap intervals from `stream_analyze.json.xz` (`dataset_estimate.ratios`).
- **Dataset GPU hours (warm-cache protocol)** is GPU4PySCF divided by GenerativeQC (`arms.<arm>.dataset_gpu_hours`) from `l{3,5}/dataset_hours.json.xz`. It combines steady time, warm-cache start-up overhead and one-time compilation per `protocol/PROTOCOL.md`.
- **Dataset GPU hours (empty-cache measure-stream)** is GPU4PySCF divided by GenerativeQC from `stream_analyze.json.xz` (`dataset_estimate.ratios`). It extrapolates the empty-cache start-up overhead of the measure streams, with 95% bootstrap intervals.

**Re-measurement on build F, measure block** (`l3/`, `l5/`):

| Level | Treatment | Throughput (GQC / GPU4PySCF) | Dataset GPU hours, warm-cache protocol (GPU4PySCF / GQC) | Dataset GPU hours, empty-cache measure-stream (GPU4PySCF / GQC) |
| --- | --- | --- | --- | --- |
| 3 | DF | 2.672 [2.539, 2.786] | 2.657 (2,323.6 / 874.6 h) | 2.681 [2.549, 2.793] |
| 3 | Direct | 2.687 [2.596, 2.784] | 2.685 (20,346.5 / 7,578.5 h) | 2.687 [2.596, 2.784] |
| 5 | DF | 2.601 [2.508, 2.677] | 2.591 (3,619.5 / 1,396.7 h) | 2.608 [2.516, 2.684] |
| 5 | Direct | 2.538 [2.457, 2.625] | 2.536 (20,881.7 / 8,232.8 h) | 2.539 [2.458, 2.626] |

**Extension block and the combined 108 streams** (throughput; `extension/l{3,5}/`, `combined-108/l{3,5}/`). The combined estimate pools the measure and extension streams of the re-measurement under the same estimator, with 13, 17, 21, 23, 19 and 15 streams in the bins.

| Block | Level | DF | Direct |
| --- | --- | --- | --- |
| Extension (48 streams) | 3 | 2.629 [2.508, 2.758] | 2.878 [2.764, 2.998] |
| Extension (48 streams) | 5 | 2.733 [2.641, 2.827] | 2.675 [2.563, 2.795] |
| Combined (108 streams) | 3 | 2.645 [2.552, 2.732] | 2.761 [2.682, 2.845] |
| Combined (108 streams) | 5 | 2.648 [2.579, 2.711] | 2.589 [2.518, 2.664] |

Engine agreement: the extension block and the level-3 measure block have no cap exceedance. The largest differences there are 2.29e-8 Eh (DF) and 8.77e-10 Eh (Direct) in energy, and 2.77e-5 Eh/Bohr in force (`engine_agreement.json.xz`). The level-5 measure block has the one exceedance of S10.

**First measurement on `589b5c1`** (throughput; `first-round-589b5c1/l{3,5}/stream_analyze.json.xz`):

| Level | DF | Direct |
| --- | --- | --- |
| 3 | 1.017 [0.977, 1.058] | 1.258 [1.209, 1.313] |
| 5 | 1.032 [1.003, 1.060] | 1.247 [1.201, 1.296] |

`summary.json` gives each headline value with its source file and JSON path.

## Files

- `l3/` and `l5/` hold the frozen-tool outputs of the re-measurement, as `.json.xz`. File names and JSON keys match `../t1x-wb97mv-h100-20261203/` wherever the content corresponds:
  - `stream_analyze`, `engine_agreement`, `dataset_hours`, `startup_analyze` and `memory_peaks`;
  - `compare_runs` at level 3 only, comparing one and eight math threads. The time ratios lie between 0.992 and 1.001;
  - `fallback_accounting` (S12) and `label_comparison` (S16);
  - `estimate`, `check`, `device_memory` and `route_counters`, the re-measurement's own reductions (`tools/remeasure/reduce-remeasure-F.py`);
  - `l5/sensitivity_rxn6966_201`, the post-hoc removal of S10;
  - `records/`, the per-configuration records of every timed step.
- `extension/l{3,5}/` has the same files, except the start-up, thread and dataset-hour analyses, which the measure runs alone carry. In `extension/` and `combined-108/`, the frozen `stream_analyze` writes no `dataset_estimate`. The same function's output (`estimate.json.xz`) was therefore copied under that key, after recomputing it from the published records, so every block is read through the same path.
- `combined-108/l{3,5}/` holds `estimate`, `stream_analyze` and `engine_agreement` for the 108 pooled streams.
- `first-round-589b5c1/` holds the first measurement's analyses, records, Job receipts, activity record and build receipt. Its routes come from the replay (`route_classify`, `route_replay_accounting`).
- `receipts/<run>/` hold each run's context, barrier, identity checks, environment baseline and step times.
- `protocol/` holds the protocols, the addendum for the re-measurement, the frozen gates and caps, and the Direct-arm profile.
- `build/` holds build F's receipt, configure options, AOT audit, toolchain, reference environment and qualification.
- `optimization/` holds the optimization record and the entry gate on F. `diagnosis-post-hoc/` holds the post-hoc diagnosis.
- `activity/` holds the activity record of the re-measurement: platform snapshots, notebook events and lifecycles, and the session log. These files list no user names. The CPU notebook's instance name is replaced by `cpu-notebook`.
- `tools/` holds the analysis scripts, the run launcher and the sampling manifest. `tools/prepare_bundle.py` (run through `prepare.sh`) rebuilds this directory from the pinned pilot checkouts and a local copy of the run archives.
  - It replaces absolute paths with `${R}` (the campaign root on shared storage) or a named local root.
  - It removes trailing whitespace from copied text.
  - `records-manifest.json` lists each changed file with the SHA-256 of its original.
- To verify and assemble the record parts of a step in order, read its root record with `tools.generativeqc_validation.record.load_record`.
- `sha256.txt` gives the SHA-256 of every other file in this directory.

Every number in this README can be recomputed from files in this directory.
