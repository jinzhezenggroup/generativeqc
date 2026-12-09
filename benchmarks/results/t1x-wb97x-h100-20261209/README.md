# Transition1x ωB97X label production on one H100: GenerativeQC build G and GPU4PySCF

This directory repeats the build-F measurement of `../t1x-wb97x-h100-20261208/` on GenerativeQC build G. That measurement times ωB97X/6-31G(d) energies and analytic forces for a fixed sample of Transition1x configurations. It compares GenerativeQC with GPU4PySCF on one NVIDIA H100, with exact J/K ("Direct") and with density-fitted J/K ("DF").

Build G is GenerativeQC `0f79e8c2f80a186ba1d2b0f636bfad522f964796`, timed on 2026-12-09 (batch `20261209a`). It is a master revision that contains PR #3608, the fix for issue #3606. That issue is the converged internal saddle that caused the one agreement-cap exceedance in the build-F measurement.

This directory is compact. It keeps the outputs of the frozen tools, from which every number below can be recomputed. It does not keep the per-configuration records: `provenance.json` gives the SHA-256 of the run archives that hold them.

## Statements

<a id="s1"></a>**S1. The same measurement as build F.**
- **Shared protocol.** Data, sampling, blocks, settings, QC gates, agreement caps, estimator and analyzers are those of `../t1x-wb97x-h100-20261208/`: its statements S1–S4 and S7–S9, its `protocol/` and its `tools/`. `protocol/ADDENDUM23-remeasure-on-G.md` lists the changes: the build, its identity checks and the run labels.
- **Blocks.** The measure block has 60 streams and the extension block 48. Each stream holds 20 configurations, so a block has 1,200 or 960 configurations per arm and grid level. Treutler XC grid level 3 is the primary condition, and level 5 the second.
- **Same IDs as build F.** The sampling manifest is byte-identical to the build-F copy (`summary.json`, `same_records_as_F`). For every arm, role, block and level, the run archives hold the same stream and configuration IDs as the build-F records. `tools/prepare_bundle.py` also checks that the frozen analyzers are byte-identical to the build-F copies before it writes this directory.
- **GPU4PySCF environment.** GPU4PySCF 1.9.3 with PySCF 2.15.1, CuPy 14.2.0, Libxc 7.1.2 (CUDA) and NumPy 2.4.6 (`build/reference-environment.json`), the same environment as for build F.
- **Use of the extension block.** The extension block's 960 counted configurations were first computed in the build-F measurement. No extension configuration was used to choose a setting or to develop or check the fix. PR #3608 reports its checks on:
  - rxn6966:201, the measure-block configuration of the build-F exceedance, and rxn6966:0 of the same reaction;
  - all configurations of the 12 tune-block reactions;
  - two configurations from the development structures of PR #3599, `C6H8O/rxn6795:56` and `C7H12/rxn9584:663`. Neither reaction is in the measure, tune or extension block.

<a id="s2"></a>**S2. Build G.**
- **Identity.** Native library SHA-256 `129a8425b0e60a2470e7c9ae3af9dafdd29a90f327d0588af1b152f9ea81c6f6`. Native source identity `e802b23aa6fd89850887f16cc6a6d15eba1621eaf8aa94f55bf95364b9e56a25`. Campaign configuration SHA-256 `38468ddd9ec1565cb794a6dc78ab215d4c5b16c3968bde9b42dceffbf17da65a`. Before timing, every run checked all three against the build receipt (`receipts/<run>/frozen-check.txt`).
- **Toolchain and AOT.** sm_90, nvcc 12.9.86 and g++-12 12.3.0 (`build/toolchain.txt`). The configure options equal build F's. The AOT audit passed, and no artifact needs driver PTX JIT (`build/config-items.md`).
- **The fix, PR #3608.** After an RKS solve, GenerativeQC's CUDA Kohn–Sham solver evaluates the energy along the canonical HOMO→LUMO rotation of the converged state, at 0.1 rad.
  - If the energy falls by more than 1e-6 Eh, the solver restarts the SCF downhill. It accepts only a lower state whose own probe is not downhill.
  - A stable state keeps its energy and forces. The check costs one extra energy evaluation.
- **Other changes since F.** `src/dft` and `src/methods` change only through #3608, and `src/scf` is unchanged. The addendum lists each commit between F and G with the native areas it touches.
- **Worker.** The timed worker is the build-F worker (SHA-256 `75930d71ef69cc03e081812f8f733f42d6114d24a24f1ec5e563e522febb44a2`). It does not record the fix's new `frontier_*` fields, so S5 and S6 read restarts from the Fock-build and iteration counts.

<a id="s3"></a>**S3. Hosting.** Four runs ran on four notebooks, each with one H100 80GB HBM3. Each GPU used driver 595.58.03 at 700 W, and each run had 20 CPU cores (`receipts/<run>/job-context.txt`). The runs waited at a shared barrier, which released them at 00:47:03–00:47:16Z (`receipts/<run>/barrier.txt`). Every step exited 0 (`receipts/<run>/steps.tsv`).

| Run | Notebook | Machine | Timed steps (UTC, 2026-12-09) |
| --- | --- | --- | --- |
| measure, level 3 | `gqc-dft-t1x-wb97x-1208f` | `qb-prod-gpu483` | measure 00:47:14–05:57:24; start-up and thread steps to 07:08:39 |
| measure, level 5 | `gqc-dft-t1x-wb97x-1208d` | `qb-prod-gpu486` | measure 00:47:14–06:24:06; start-up steps to 07:01:06 |
| extension, level 3 | `gqc-dft-t1x-wb97x-1208e` | `qb-prod-gpu196` | extension 00:47:16–04:57:17 |
| extension, level 5 | `gqc-dft-t1x-wb97x-1207b` | `qb-prod-gpu197` | extension 00:47:03–05:06:15 |

<a id="s4"></a>**S4. Quality control and agreement.**
- In every arm, block and level, every sampled configuration returned, converged and passed QC (`stream_analyze.json.xz`, `arms.<arm>.chain`).
- No configuration exceeds an agreement cap with GPU4PySCF in any of the eight cells (block, level and treatment; `engine_agreement.json.xz`). The caps are 4e-8 Eh (DF) and 5e-9 Eh (Direct) in energy, and 5e-5 Eh/Bohr in force.
- The largest differences from GPU4PySCF are:

  | Block | Energy, DF | Energy, Direct | Force component |
  | --- | --- | --- | --- |
  | Measure | 2.29e-8 Eh | 5.18e-10 Eh | 1.84e-5 Eh/Bohr |
  | Extension | 1.95e-8 Eh | 8.78e-10 Eh | 2.77e-5 Eh/Bohr |

<a id="s5"></a>**S5. Configuration rxn6966:201.** rxn6966:201 at level 5 restarted once in both GenerativeQC arms (Fock builds − iterations = 32 DF, 37 Direct).
- **Build F.** Both GenerativeQC arms ended on a saddle 0.110 Eh above GPU4PySCF, after 32 (DF) and 37 (Direct) iterations.
- **Build G.** The record counts the discarded saddle iterations as Fock builds and reports the 15 iterations of the accepted SCF. Values are from `summary.json` (`restart_evidence.saddle_configuration`):

  | Level | Arm | Energy (Eh) | SCF iterations | Fock builds |
  | --- | --- | --- | --- | --- |
  | 3 | GenerativeQC DF | −396.3230631800 | 24 | 24 |
  | 3 | GPU4PySCF DF | −396.3230631770 | | |
  | 3 | GenerativeQC Direct | −396.3230191954 | 24 | 24 |
  | 3 | GPU4PySCF Direct | −396.3230191955 | | |
  | 5 | GenerativeQC DF | −396.3230621210 | 15 | 47 |
  | 5 | GPU4PySCF DF | −396.3230621180 | | |
  | 5 | GenerativeQC Direct | −396.3230181404 | 15 | 52 |
  | 5 | GPU4PySCF Direct | −396.3230181405 | | |

- **Agreement after the restart.** At level 5, GenerativeQC minus GPU4PySCF is −3.0e-9 Eh (DF) and +1.4e-10 Eh (Direct).
- **No other restart.** `restart_evidence.runs` lists, for every run and GenerativeQC arm, the number of records checked and each record whose Fock-build count differs from its iteration count. The level-5 production record of rxn6966:201 is the only such record in each GenerativeQC arm, over both blocks and levels. Every other GenerativeQC record, warm-up and `repeat-first` included, has as many Fock builds as iterations, and every GenerativeQC record has zero post-SCF Fock builds. The GPU4PySCF records carry no Fock-build count.
- **Pre-launch check.** On the same snapshot (S10), the check reported one restart in both arms at level 5, with 32 and 37 discarded iterations and the same energies within 1e-13 Eh.
- **Route readback.** The route counters (`l5/route_counters.json.xz`) leave this configuration unclassified in both GenerativeQC arms at level 5. The readback requires the executed XC work to match the Fock record, and the discarded iterations break that match. S7 therefore counts its DF route as unknown and keeps the configuration in every ratio.

<a id="s6"></a>**S6. Comparison with build F, record by record** (`comparison-with-F/<run>.json.xz`, `tools/compare-G-vs-F.py`).
- **Pairing.** Every record is paired with the build-F record of the same arm, ID and role. Per arm that is 1,320 records in the measure block (1,200 production, 60 warm-up and 60 `repeat-first`) and 1,056 in the extension block. Every record has a partner and returned on both builds.
- **Two sets per GenerativeQC arm:**
  1. records whose energy differs from F by more than the arm's energy cap;
  2. records whose iteration or Fock-build count differs from F.
- **The two sets are the same.** Each holds one record per GenerativeQC arm, the level-5 production record of `t1x:C3H3NO3/rxn6966:201`:
  - its energy changes by −0.10985 Eh (DF) and −0.10984 Eh (Direct);
  - its iterations change from 32 to 15 (DF) and from 37 to 15 (Direct);
  - its Fock builds change from 32 to 47 (DF) and from 37 to 52 (Direct).
- **All other records** have the same iteration and Fock-build counts as on F. Their GenerativeQC energies differ by at most 6.25e-13 Eh, and their force components by at most 9.15e-10 Eh/Bohr.
- **Control.** The GPU4PySCF arms ran the same code on both dates. Their energies differ by at most 1.25e-10 Eh, and their force components by at most 2.33e-6 Eh/Bohr.

<a id="s7"></a>**S7. DF exact long-range fallback** (`fallback_accounting.json.xz`). GenerativeQC DF falls back to exact long-range exchange for 16 of 1,200 measure configurations at both levels, and for 10 of 960 extension configurations. These are the same IDs as on build F. Mean seconds per label for these configurations (`seconds_per_label`):

| Block | Level | GenerativeQC DF | GPU4PySCF DF |
| --- | --- | --- | --- |
| Measure | 3 | 1.786 | 0.895 |
| Measure | 5 | 2.056 | 1.399 |
| Extension | 3 | 1.540 | 0.891 |
| Extension | 5 | 1.771 | 1.345 |

*Post hoc*, removing them from both DF arms gives these DF throughput ratios:

| Block | Level 3 | Level 5 |
| --- | --- | --- |
| Measure | 2.766 [2.657, 2.849] | 2.637 [2.560, 2.697] |
| Extension | 2.784 [2.659, 2.910] | 2.617 [2.526, 2.707] |

<a id="s8"></a>**S8. Memory** (`device_memory.json.xz`). After a call, a GenerativeQC process held at most 747 MiB (DF) and 629 MiB (Direct), and a GPU4PySCF process at most 1,749 MiB (DF) and 2,995 MiB (Direct). These maxima equal those of the build-F measurement.

<a id="s9"></a>**S9. Activity during the measurement** (`activity/`). During timing, the measuring session ran no command inside a timed container and pushed nothing. It read small receipt files on shared storage through a CPU notebook, and it read platform APIs.
- **Window.** The quiet window ran from 00:47:03Z to 07:08:40Z. The scan (`activity-wb97x-remeasure-G.json`) found no compute or bulk shared-storage overlap.
- **Account.** No GPU Job or HPC job under the account was active at 00:49:59Z or at 07:10:31Z. Besides the four run notebooks, two CPU notebooks were running: the measuring session's and one of another project.
- **Run notebooks.** They had no platform event in the window.
- **Paper session.** It reported no platform activity.
- **Unknown activity:** the user's own sessions, njzjz-bot, other tenants on the four machines, and the CPU notebook of the other project.
- **Sources.** The scan summarizes platform metrics and notebook events, which are not published here. `session-activity-dft-t1x.md` lists the session's actions.

<a id="s10"></a>**S10. Checks on build G before timing** (`prelaunch/`). Both checks ran on the snapshot that the runs then used.
- **Qualification.** The entry gate's 42-call qualification passed 42 of 42 calls. Against the same harness on the build-F library, iterations and Fock builds are identical on all 42 calls, and energies differ by at most 2.84e-13 Eh (`requal-G-vs-F.txt`).
- **Saddle check** (`saddle-check-summary.json.xz`). These calls ran in GenerativeQC DF and Direct at default settings, with the probe on:
  - rxn6966:201 at levels 3–7 restarted once at levels 4 and 5 in both arms (`frontier_outcome` 2) and ended in the ground state. It was stable (outcome 1) at levels 3, 6 and 7.
  - `C6H8O/rxn6795:56` and `C7H12/rxn9584:663` at levels 3 and 5 gave outcome 1.
- **Saddle energy.** At level 5 the check's DF energy for rxn6966:201 is 3.0e-9 Eh below this measurement's GPU4PySCF DF record (`minus_gpu4pyscf`). `PRELAUNCH.md` gives 3.6e-9 Eh, measured against the GPU4PySCF value reported in PR #3608.

<a id="s11"></a>**S11. Labels** (`label_comparison.json.xz`, in the schema of the build-F publication's S16). Over the measure block, the offset-removed energy RMS against the Transition1x labels is the same for both programs:

| Level | Energy, DF | Energy, Direct | Force component, DF | Force component, Direct |
| --- | --- | --- | --- | --- |
| 3 | 2.71e-5 Eh | 2.86e-5 Eh | 7.47e-5 Eh/Bohr | 7.83e-5 Eh/Bohr |
| 5 | 2.97e-5 Eh | 3.13e-5 Eh | 8.07e-5 Eh/Bohr | 8.42e-5 Eh/Bohr |

<a id="s12"></a>**S12. Math threads** (`l3/compare_runs.json.xz`). At level 3, on the same 36 structures, the mean time with eight math threads divided by that with one thread (`b_over_a`) lies between 0.974 and 0.998 in the four arms.

<a id="s13"></a>**S13. Direct arm.** The protocol requires that a Direct ratio be quoted with this sentence (`../t1x-wb97x-h100-20261208/protocol/PROTOCOL.md`, "Engines and arms"):
> In the Direct arm GPU4PySCF 1.9.0 spends 7 to 10 s per structure from 8 to 19 atoms. Phase timers and cProfile on an 8-atom and a 19-atom tune structure, with the GPU to itself, put that time in the exact-exchange build (`gpu4pyscf/scf/jk.py`, `get_k`): 0.47 to 0.50 s per build for both sizes and for B3LYP and ωB97X, against 0.02 to 0.04 s for each Coulomb build and XC integration […]. Eight math threads do not change it.

## Main results

All ratios compare GenerativeQC with GPU4PySCF within one J/K treatment, so values above 1 favour GenerativeQC.
- **Throughput** is GenerativeQC divided by GPU4PySCF (`labels_per_gpu_hour_steady`).
- **Dataset GPU hours** are GPU4PySCF divided by GenerativeQC.
- **Intervals** are 95% paired stream-bootstrap intervals (10,000 replicates, seed 20261201).

**Measure block** (`l3/`, `l5/`):
- Throughput and empty-cache hours are from `estimate.json.xz` (`ratios`).
- Warm-cache hours are from `dataset_hours.json.xz` (`arms.<arm>.dataset_gpu_hours`).

| Level | Treatment | Throughput | Dataset GPU hours, warm-cache protocol | Dataset GPU hours, empty-cache measure-stream |
| --- | --- | --- | --- | --- |
| 3 | DF | 2.619 [2.492, 2.725] | 2.605 (2,324.2 / 892.1 h) | 2.632 [2.506, 2.737] |
| 3 | Direct | 2.603 [2.505, 2.708] | 2.602 (20,595.5 / 7,916.3 h) | 2.604 [2.506, 2.709] |
| 5 | DF | 2.545 [2.456, 2.620] | 2.536 (3,597.3 / 1,418.5 h) | 2.554 [2.465, 2.629] |
| 5 | Direct | 2.528 [2.447, 2.615] | 2.527 (21,608.8 / 8,552.5 h) | 2.529 [2.448, 2.616] |

**Extension block and the combined 108 streams** (throughput; `extension/l{3,5}/`, `combined-108/l{3,5}/`). The combined estimate pools both blocks under the same estimator, with 13, 17, 21, 23, 19 and 15 streams in the six atom-count bins.

| Block | Level | DF | Direct |
| --- | --- | --- | --- |
| Extension (48 streams) | 3 | 2.695 [2.573, 2.820] | 2.753 [2.643, 2.869] |
| Extension (48 streams) | 5 | 2.563 [2.475, 2.652] | 2.408 [2.320, 2.505] |
| Combined (108 streams) | 3 | 2.640 [2.549, 2.726] | 2.662 [2.582, 2.744] |
| Combined (108 streams) | 5 | 2.546 [2.481, 2.606] | 2.477 [2.412, 2.544] |

**Build G against build F** (throughput; F values from `../t1x-wb97x-h100-20261208/`):

| Block | Level | DF, F | DF, G | Direct, F | Direct, G |
| --- | --- | --- | --- | --- | --- |
| Measure | 3 | 2.672 [2.539, 2.786] | 2.619 [2.492, 2.725] | 2.687 [2.596, 2.784] | 2.603 [2.505, 2.708] |
| Measure | 5 | 2.601 [2.508, 2.677] | 2.545 [2.456, 2.620] | 2.538 [2.457, 2.625] | 2.528 [2.447, 2.615] |
| Extension | 3 | 2.629 [2.508, 2.758] | 2.695 [2.573, 2.820] | 2.878 [2.764, 2.998] | 2.753 [2.643, 2.869] |
| Extension | 5 | 2.733 [2.641, 2.827] | 2.563 [2.475, 2.652] | 2.675 [2.563, 2.795] | 2.408 [2.320, 2.505] |
| Combined | 3 | 2.645 [2.552, 2.732] | 2.640 [2.549, 2.726] | 2.761 [2.682, 2.845] | 2.662 [2.582, 2.744] |
| Combined | 5 | 2.648 [2.579, 2.711] | 2.546 [2.481, 2.606] | 2.589 [2.518, 2.664] | 2.477 [2.412, 2.544] |

The next table gives each arm's steady throughput on G relative to F (`estimate.json.xz`, `arms.<arm>.labels_per_gpu_hour_steady`). The GPU4PySCF arms ran the same code on both dates, on different machines.

| Block | Level | GenerativeQC DF | GPU4PySCF DF | GenerativeQC Direct | GPU4PySCF Direct |
| --- | --- | --- | --- | --- | --- |
| Measure | 3 | −2.1% | −0.1% | −4.3% | −1.2% |
| Measure | 5 | −1.5% | +0.6% | −3.7% | −3.4% |
| Extension | 3 | +0.3% | −2.1% | −3.5% | +0.9% |
| Extension | 5 | −1.9% | +4.6% | −3.2% | +7.5% |

`summary.json` gives each headline value with its source file and JSON path.

## Files

- **`l3/`, `l5/`, `extension/l{3,5}/`:** frozen-tool outputs, as `.json.xz`.
  - `check` is the integrity check of the run's archives (identities, return codes, cache modes). It passed in all four runs, and `prepare_bundle.py` publishes nothing from a run whose check did not pass.
  - `stream_analyze` holds the per-stream statistics. The frozen `dataset_estimate`, applied to them and to the manifest, reproduces `estimate`. For the extension block the frozen `stream_analyze` writes no `dataset_estimate`, so the same function's output is copied under that key.
  - `engine_agreement` holds the per-configuration agreement with GPU4PySCF.
  - `fallback_accounting` and `route_counters` (S5, S7), `device_memory` (S8) and `label_comparison` (S11).
  - `startup_analyze` and `dataset_hours` exist for the measure runs only, and `compare_runs` (S12) for level 3 only.
- **`combined-108/l{3,5}/estimate.json.xz`:** the 108-stream estimate. The frozen `dataset_estimate` reproduces it from the two blocks' `stream_analyze`.
- **`comparison-with-F/`:** S6. Each file names the run archives of G and F that it read, with their SHA-256.
- **`prelaunch/`:** S10. `PRELAUNCH.md` names campaign directories that are not published (`nb5-build/`, `requal-G/` and `saddle-check/`). Their results are in `build/`, `requal-G-vs-F.txt` and `saddle-check-summary.json.xz`. The summary gives the SHA-256 of each saddle-check result.
- **`receipts/<run>/`:** each run's context, barrier, identity checks, input checks and step times.
- **`build/`:** build G's receipt, campaign configuration, reference environment, toolchain, source lock and AOT audit.
- **`activity/`:** S9. The CPU notebook's instance name is replaced by `cpu-notebook`.
- **`protocol/ADDENDUM23-remeasure-on-G.md`:** the changes from the build-F protocol. The rest of the protocol is in `../t1x-wb97x-h100-20261208/protocol/`.
- **`tools/`:** build G's run launcher, reduction and analysis driver, and comparison script, with `prepare_bundle.py`.
  - The launcher, reduction and analysis driver are the scripts as run, and they resolve their dependencies in the pilot layout (`stream/` three levels above them). The launcher's original SHA-256 in `provenance.json` equals the one each run recorded in `receipts/<run>/job-context.txt`.
  - The analyzers, the route report, the input check and the sampling manifest are the byte-identical copies in `../t1x-wb97x-h100-20261208/tools/`.
  - `prepare.sh` runs `prepare_bundle.py`, which rebuilds this directory from the pilot checkout, a local copy of the run archives and the build-F publication.
- **`provenance.json`:** the SHA-256 of every run archive read. It also gives the original SHA-256 of every copied file whose absolute paths were replaced by `${R}` (the campaign root on shared storage) or by a named local root.
- **`sha256.txt`:** the SHA-256 of every other file in this directory.

Every number in this README can be recomputed from files in this directory. The exceptions are the build-F values, which come from `../t1x-wb97x-h100-20261208/`.
