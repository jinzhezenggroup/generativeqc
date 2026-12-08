# Transition1x ωB97X/6-31G(d) label production on RTX 5090: GenerativeQC and GPU4PySCF

This directory records the independent NVIDIA GeForce RTX 5090 (`sm_120`) optimization, entry-gate, and formal measurement campaign comparing GenerativeQC against GPU4PySCF on Transition1x ωB97X/6-31G(d) energy + analytic forces (with grid response), across all four registered conditions: density-fitted J/K (`DF`) and exact J/K (`Direct`), each on Treutler/Becke grid levels L3 and L5.

**Hardware separation:** All runs in this campaign executed exclusively on NVIDIA GeForce RTX 5090 GPUs on one host (`node1`) in identical software environments, with both engines paired within every reaction stream on the same exclusive Slurm-assigned RTX 5090 GPU. No H100 records are mixed with this dataset.

## Goal and Headline Results

**Goal:** On the single formal execution of the 60-stream `measure` block (1,200 production configurations), achieve a 95% confidence interval lower bound **> 1.2×** (GenerativeQC / GPU4PySCF steady throughput) across all four conditions (DF L3, DF L5, Direct L3, Direct L5).

**Outcome:** Met across all four conditions on the primary 60-stream `measure` block, independently confirmed across all four conditions on the disjoint 48-stream `extension` block (960 production configurations), and confirmed on the secondary 108-stream combined estimate (2,160 production configurations).

### Primary Formal Measurement: 60-Stream `measure` Block (1,200 Production Configurations, Executed Once)

| Grid | Route | Throughput Ratio (GQC / GPU4PySCF) | 95% CI | Lower Bound (> 1.2) | GQC Labels / GPU-h | GPU4PySCF Labels / GPU-h | Dataset GPU-h Ratio (G4P / GQC) | Max `\|ΔE\|` (Eh) | Max `\|ΔF\|` (Eh/Bohr) | Cap Exceedances |
| :--- | :--- | ---: | :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: |
| L3 | **DF** | **1.5579×** | `[1.4526×, 1.6712×]` | **1.4526× (PASS)** | 3,785.6 | 2,429.9 | 1.5622× `[1.4579, 1.6743]` | `2.29e-8` (≤ `4e-8`) | `1.84e-5` (≤ `5e-5`) | **0 / 1,200** |
| L5 | **DF** | **1.6363×** | `[1.5971×, 1.6699×]` | **1.5971× (PASS)** | 2,812.4 | 1,718.8 | 1.6390× `[1.6000, 1.6726]` | `2.29e-8`\* (1,199/1,200) | `1.81e-5`\* (1,199/1,200) | **1 / 1,200**\* |
| L3 | **Direct** | **4.1436×** | `[3.9984×, 4.2987×]` | **3.9984× (PASS)** | 1,202.2 | 290.1 | 4.1380× `[3.9935, 4.2927]` | `5.14e-10` (≤ `5e-9`) | `1.84e-5` (≤ `5e-5`) | **0 / 1,200** |
| L5 | **Direct** | **3.8681×** | `[3.7502×, 3.9923×]` | **3.7502× (PASS)** | 1,091.7 | 282.2 | 3.8633× `[3.7457, 3.9870]` | `5.17e-10`\* (1,199/1,200) | `1.81e-5`\* (1,199/1,200) | **1 / 1,200**\* |

\* **Transparent disclosure (`measure-l5`, 1 / 1,200):** On `t1x:C3H3NO3/rxn6966:201` at grid level L5, both GenerativeQC DF (`-396.2132144506 Eh`, 32 iters, all QC gates passed) and Direct (`-396.2131755395 Eh`, 37 iters, all QC gates passed) converged to a `+0.1098 Eh` distinct stationary SCF root while GPU4PySCF 1.9.3 converged to the lower ground state (`-396.3230621180 Eh` DF / `-396.3230181405 Eh` Direct; published Transition1x label `-396.3232931110 Eh`). On L3, both engines matched on this exact structure to `3.0e-9 Eh` (DF) and `1.0e-10 Eh` (Direct). Per frozen protocol, the `measure` block is executed once only and never re-run. Removing `t1x:C3H3NO3/rxn6966:201` symmetrically from both engines (**post hoc** sensitivity) moves L5 ratios by +0.02% / +0.01%: DF L5 `1.6367× [1.5975×, 1.6703×]`, Direct L5 `3.8687× [3.7507×, 3.9929×]`. Including the single structure, `measure-l5` raw maxima are `0.109848 Eh` / `0.074918 Eh/Bohr` (DF) and `0.109843 Eh` / `0.074914 Eh/Bohr` (Direct); across the other 1,199/1,200 structures, maxima are `2.29e-8 Eh` (DF), `5.17e-10 Eh` (Direct), and `1.81e-5 Eh/Bohr`.

### Independent Check: 48-Stream `extension` Block (960 Production Configurations, Executed Once)

| Grid | Route | Throughput Ratio (GQC / GPU4PySCF) | 95% CI | Lower Bound (> 1.2) | GQC Labels / GPU-h | GPU4PySCF Labels / GPU-h | Dataset GPU-h Ratio (G4P / GQC) | Max `\|ΔE\|` (Eh) | Max `\|ΔF\|` (Eh/Bohr) | Cap Exceedances |
| :--- | :--- | ---: | :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: |
| L3 | **DF** | **1.4635×** | `[1.4130×, 1.5149×]` | **1.4130× (PASS)** | 4,005.4 | 2,736.8 | 1.4703× `[1.4200, 1.5214]` | `1.95e-8` (≤ `4e-8`) | `2.76e-5` (≤ `5e-5`) | **0 / 960** |
| L5 | **DF** | **1.6584×** | `[1.6150×, 1.7016×]` | **1.6150× (PASS)** | 2,844.3 | 1,715.1 | 1.6617× `[1.6184, 1.7048]` | `1.95e-8` (≤ `4e-8`) | `2.72e-5` (≤ `5e-5`) | **0 / 960** |
| L3 | **Direct** | **4.2663×** | `[4.0824×, 4.4566×]` | **4.0824× (PASS)** | 1,261.7 | 295.7 | 4.2583× `[4.0755, 4.4477]` | `7.53e-10` (≤ `5e-9`) | `2.77e-5` (≤ `5e-5`) | **0 / 960** |
| L5 | **Direct** | **3.9319×** | `[3.7788×, 4.0945×]` | **3.7788× (PASS)** | 1,120.5 | 285.0 | 3.9260× `[3.7737, 4.0878]` | `8.76e-10` (≤ `5e-9`) | `2.74e-5` (≤ `5e-5`) | **0 / 960** |

### Secondary Combined 108-Stream Estimate (`measure` + `extension`, 2,160 Production Configurations)

| Grid | Route | Throughput Ratio (GQC / GPU4PySCF) | 95% CI | Dataset GPU-h Ratio (G4P / GQC) | Cap Exceedances |
| :--- | :--- | ---: | :--- | :--- | ---: |
| L3 | **DF** | **1.5167×** | `[1.4466×, 1.5971×]` | 1.5221× `[1.4527, 1.6016]` | **0 / 2,160** |
| L5 | **DF** | **1.6412×** | `[1.6113×, 1.6699×]` | 1.6442× `[1.6145, 1.6730]` | 1 / 2,160\* |
| L3 | **Direct** | **4.1896×** | `[4.0692×, 4.3181×]` | 4.1830× `[4.0633, 4.3110]` | **0 / 2,160** |
| L5 | **Direct** | **3.8894×** | `[3.7907×, 3.9917×]` | 3.8842× `[3.7860, 3.9860]` | 1 / 2,160\* |

## Protocol, Hardware, and Software Provenance

- **Protocol source:** `jinzhezenggroup/generativeqc`, branch `pilot/dft-t1x-20261201`, directory `benchmarks/results/t1x-dft-pilot-20261201/`.
  - Basis snapshots: spherical `bse-6-31g_st_-v1.json.xz`, auxiliary `bse-def2-universal-jkfit-v1.json.xz`.
  - Grids: Treutler/Becke L3 and L5; analytic forces with grid response; `THREADS=1`; fresh process and empty kernel caches per `(stream, arm)`; `GENERATIVEQC_PROFILE=off` (no tracing); `G4P_CONV=default`.
  - Entry gate runs: no `WARMUP` (`RESIDUALS=1` on `tune`, `gates-tune.json` on `tune`, `gates-measure-wb97x-l{3,5}-589b5c1.json` on `dev`).
  - Formal `measure` and `extension` runs: `WARMUP=1`, `THREADS=1`, `gates-measure-wb97x-l{3,5}-589b5c1.json`, launched through `launch_streams_checked.py` with per-job baseline capture, preflight config check, and child environment audit receipts.
  - Timing worker: `stream/dft_stream.py`, SHA-256 `75930d71ef69cc03e081812f8f733f42d6114d24a24f1ec5e563e522febb44a2`.
  - Estimator: `stream/stream_analyze.py` + `stream/preliminary_estimate.py` (`dataset_estimate`, configuration-weighted across the 6 atom-count bins, 10,000 paired within-bin bootstrap draws, seed `20261201`).
  - Frozen QC gates: G1 converged, G2 finite, G3 `net_force <= 1e-8 Eh/Bohr`, G4 `net_torque <= 2e-3 Eh` (L3) / `4e-4 Eh` (L5). **100.0% QC pass rate** across every arm in Entry Gate Round 2, `measure` (1,200/1,200 × 4 × 2), and `extension` (960/960 × 4 × 2).
  - Frozen engine-agreement caps: DF energy `4e-8 Eh`, Direct energy `5e-9 Eh`, forces `5e-5 Eh/Bohr`.
  - Pre-measurement PyPI check confirmed `gpu4pyscf-cuda12x 1.9.3` remains the latest release.
- **Hardware:** `node1` — 8× **NVIDIA GeForce RTX 5090** (`sm_120`, 32 GB GDDR7), NVIDIA Driver **`580.95.05`**, CUDA Toolkit **`12.9.1` (`nvcc V12.9.86`)**, AMD EPYC 9354 (128 threads), Ubuntu 24.04 (`Linux-6.8.0-90-generic-x86_64-with-glibc2.39`). Every Slurm job received 1 exclusive GPU via `sbatch --partition=main --gres=gpu:5090:1` with finite wall-time limits and unmodified `CUDA_VISIBLE_DEVICES`. Streams were sharded modulo 4 across 4 exclusive RTX 5090 GPUs per grid level, keeping all 4 arms of every stream paired back-to-back on the same physical GPU.
- **Software versions:**
  - **GenerativeQC:** `origin/master` commit `a9a55cf95764500daa072a9be146f58181fb4dac`
    - `native_source_identity`: `671b3fb28386dd0824fb8390b760deaedb578d76982015ce9e48d3c1aebef1cf`
    - `library_sha256` (`libgenerativeqc.so.0.1.0`): `a34531c089bbcff6a1ea086b68a839d1388e954447315fd51fa98ab403afcbe8`
    - Built for `sm_120` with `g++-12`, `nvcc 12.9.86`, `sccache 0.16.0` (before/after stats archived in `build/sccache-stats.txt`), zero extra env overrides in `build/campaign-config.json`.
    - `tools/audit_stationary_aot_package.py` (`sm_120`, `--require-native-cubin`, `libxc_262154_rks`): **PASS** (`driver_ptx_jit_required: false`, archived in `build/aot-audit.json.xz`).
  - **Reference stack (same Python venv):** Python `3.11.14`, GPU4PySCF `1.9.3`, PySCF `2.15.1`, CuPy `14.2.0`, NumPy `2.4.6`, SciPy `1.17.1`, h5py `3.16.0`.

## Merged Optimization & Convergence PRs (RTX 5090 Campaign)

All 7 PRs below were developed strictly on `tune`, `dev`, and synthetic inputs, verified against independent oracles and same-base cold alternating endpoints, audited by `njzjz-bot` and CodeRabbit, passed `Pass CI checks`, `CUDA runtime tests (CuMetal / Apple GPU)`, and `pre-commit.ci - pr`, and merged into `origin/master` via the squash merge queue:

1. **PR #3581** (`2d8e0b5960`): `perf(cuda-xc): parallelize compensated XC totals and add split-K tiled Vxc` — parallel warp/block compensated reduction for XC energy/density totals and split-K tiled FP64 `Vxc` for compact AO panels with large point tiles.
2. **PR #3583** (`670cc909bf`): `perf(cuda-df): enlarge spectral occupied response panels and batch occupied contractions` — batched occupied contractions and larger spectral occupied response panels for fitted DF forces.
3. **PR #3584** (`b53bd946da`): `perf(cuda-xc): retain single-tile 4-jet FP64 AO panels and enlarge low-FP64 XC tiles` — retains single-tile 4-jet FP64 AO panels and raises automatic SCF/force XC tiles up to 16,384 points on low-FP64-ratio GPUs (`fp32_fp64_ratio > 2`, `nao <= 256`, `65,536 <= points <= 1,048,576`, subject to 1 GiB headroom).
4. **PR #3585** (`423ef31524`): `perf(cuda-df): add compact split-K occupied DF Gram schedule for low-FP64 GPUs` — compact split-K occupied DF Gram schedule scoped to low-FP64 GPUs.
5. **PR #3586** (`60b7dbeab0`): `perf(cuda-scf): widen staged ordered incremental DIIS Gram to compact KS bases` — lowers automatic ordered incremental DIIS Gram threshold to `aos >= 32` while preserving exact scalar FP64 reduction order.
6. **PR #3587** (`7189b4ac51`): `perf(cuda-direct): retain exact combined full/LR canonical exchange on low-FP64 GPUs` — retains exact combined full-range and long-range canonical Direct exchange on low-FP64 GPUs.
7. **PR #3599** (`a9a55cf957`): `fix(cuda-ks): use orthonormal Pulay DIIS and skip iter-0 cold-seed Fock for strict-FP64 RKS` — widens orthonormal Pulay metric `X^T(FDS-SDF)X` to strict-FP64 all-electron RKS (zero extra matmuls on Standard policy) and skips inserting unrelaxed iter-0 native cold-guess Fock into DIIS (`diis_start_cycle = 1`), resolving the 2/3,600 dev-set non-ground-state SCF basin traps observed in Entry Gate Round 1.

Additionally, upstream commits `#3582` (`524e423b66`, populates `selection.force_tile_points`), `#3595` (`7ec5f4c878`, 2×2 register-blocked compact XC kernels), and `#3596` (`83b76aa995`, exact FP64 bra-overlap screening & zero-column whitening compaction) were already merged on `origin/master` prior to `#3599` and are part of the measured `a9a55cf957` build.

## Entry Gate History and Pass Record

- **Round 1 (`2d8e0b5960`, archived in `entry-gate/round1-2d8e0b5960-gate-result.json.xz`):** All 6 throughput ratios passed (`tune-l3` DF `1.6159× [1.5326, 1.7115]`, Direct `3.7870× [3.5397, 4.0672]`; `tune-l5` DF `1.8047× [1.7178, 1.9019]`, Direct `3.5834× [3.3663, 3.8338]`; `dev-l3` DF `1.5453× [1.5178, 1.5725]`; `dev-l5` DF `1.7101× [1.6880, 1.7324]`), but failed entry on 2 blockers: (a) `unavailable_execution_selections = 8,708` because `force_tile_points` was not yet populated (resolved by `#3582`), and (b) 2/3,600 dev-set SCF excited-basin exceedances (`C6H8O/rxn6795:56`, `C7H12/rxn9584:663`; resolved by PR `#3599`).
- **Round 2 (`a9a55cf957`, archived in `entry-gate/round2-a9a55cf957-gate-result.json.xz`):** **ALL 5 ENTRY GATE CRITERIA PASSED (`"pass": true`):**

| Entry Gate Round 2 Block | Structures | Point Ratio | 95% CI | Max `\|ΔE\|` (Eh) | Max `\|ΔF\|` (Eh/Bohr) | Cap Exceedances |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: |
| `tune-l3` DF | 275 | **1.6282×** | `[1.5717×, 1.6900×]` | `1.68e-8` | `1.46e-5` | **0** |
| `tune-l3` Direct | 275 | **3.8502×** | `[3.5899×, 4.1365×]` | `1.90e-9` | `1.46e-5` | **0** |
| `tune-l5` DF | 275 | **1.7427×** | `[1.6810×, 1.8097×]` | `1.68e-8` | `1.45e-5` | **0** |
| `tune-l5` Direct | 275 | **3.5920×** | `[3.4138×, 3.7969×]` | `1.88e-9` | `1.44e-5` | **0** |
| `dev-l3` DF (180 streams) | 3,600 | **1.5538×** | `[1.5347×, 1.5732×]` | `2.41e-8` | `1.73e-5` | **0** |
| `dev-l5` DF (180 streams) | 3,600 | **1.7030×** | `[1.6858×, 1.7200×]` | `2.41e-8` | `1.42e-5` | **0** |

Entry Gate Round 2 diagnostic totals across all 8,708 untraced `gqc` records: `missing_stage_fock_builds = 0`, `missing_fock_builds = 0`, `diagnostic_errors = 0`, `unavailable_execution_selections = 0` (`require_shared_gate=True`), `env_clean = true` across all 8 jobs.

## Untraced Route Engagement & Diagnostic Accounting (Formal Measurement)

All counts below come directly from untraced worker records (`GENERATIVEQC_PROFILE=off`) decoded with frozen `stream/ks_execution_readback.py::execution_observation(..., require_shared_gate=True)`.

- **Diagnostic failure counts across all 9,504 `gqc` formal records (`5,280 measure + 4,224 extension`, production + warmup):**
  - `missing_stage_fock_builds = 0`
  - `missing_fock_builds = 0`
  - `diagnostic_errors = 0`
  - `unavailable_execution_selections = 0`
  - `env_all_clean = true` across all 16 `launch_streams_checked.py` environment receipts (8 `measure` + 8 `extension`, zero unexpected env vars).

### Production Configuration Engagement Counts (Engaged / Not Engaged)

| Path / Selection (Production Configs) | `measure` L3 DF (1,200) | `measure` L5 DF (1,200) | `measure` L3/L5 Direct (1,200 each) | `extension` L3 DF (960) | `extension` L5 DF (960) | `extension` L3/L5 Direct (960 each) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Low-FP64 enlarged XC tile (`scf=16384, force=16384`, #3584) | **1,200 / 0** | **1,200 / 0** | **1,200 / 0** | **960 / 0** | **960 / 0** | **960 / 0** |
| `shared_gate_eligible` (`compact_range_df_eligible`) | 1,180 / 20 | 1,180 / 20 | 0 / 1,200 | 880 / 80 | 880 / 80 | 0 / 960 |
| `full_range_packed_single` / `a_full_range_selected` | 1,180 / 20 | 1,180 / 20 | 0 / 1,200 | 880 / 80 | 880 / 80 | 0 / 960 |
| `erf_packed_single` / `a_erf_selected` | 1,166 / 34 | 1,166 / 34 | 0 / 1,200 | 872 / 88 | 872 / 88 | 0 / 960 |
| `df_exact_erf_fallback` / `df_erf_response_refused` / `df_retained_exact_erf` | 16 / 1,184 | 16 / 1,184 | 0 / 1,200 | 10 / 950 | 10 / 950 | 0 / 960 |
| Full-rate-FP64-only paths (`b_capacity_sized_panel`, `c_compact_eligible`, `c_indexed_vxc`, `direct_geometry_rys`) | 0 / 1,200 | 0 / 1,200 | 0 / 1,200 | 0 / 960 | 0 / 960 | 0 / 960 |

Note: On RTX 5090 (`fp32_fp64_ratio = 64 > 2`), the low-FP64 policies (`scf=16384, force=16384` tiles, split-K occupied DF Gram, combined full/LR canonical Direct exchange, ordered incremental DIIS Gram for `aos >= 32`, orthonormal strict-FP64 RKS Pulay DIIS + iter-0 cold-seed skip) engage across the workload while full-rate-FP64-only H100 rules (`c_compact_eligible`, `c_indexed_vxc`, `direct_geometry_rys`) cleanly remain disengaged (`0 / N`). Note that `df_exact_erf_fallback` occurred on `16 / 1,200` configs in `measure` and `10 / 960` configs in `extension`, all 100% handled by `df_retained_exact_erf`.

## Peak GPU Memory Summary (Post-Call Process Footprint)

| Block & Level | `gqc-df` max after (MiB) | `gpu4pyscf-df` max after (MiB) | `gqc-direct` max after (MiB) | `gpu4pyscf-direct` max after (MiB) |
| :--- | ---: | ---: | ---: | ---: |
| `measure` L3 | 770 | 1,044 | 638 | 2,160 |
| `measure` L5 | 770 | 1,324 | 638 | 2,454 |
| `extension` L3 | 770 | 1,044 | 638 | 2,122 |
| `extension` L5 | 770 | 1,342 | 638 | 2,498 |

## Archive Contents

All JSON analysis outputs and receipts are archived compressed (`.json.xz`) with SHA-256 verification in `sha256.txt`:

- `build/`: `build-identity.json`, `campaign-config.json`, `aot-audit.json.xz`, `sccache-stats.txt`
- `entry-gate/`: `round1-2d8e0b5960-gate-result.json.xz`, `round2-a9a55cf957-gate-result.json.xz`
- `measure/l{3,5}/`: `stream_analyze.json.xz`, `estimate.json.xz`, `engine_agreement.json.xz`, `memory_peaks.json.xz`
- `extension/l{3,5}/`: `stream_analyze.json.xz`, `estimate.json.xz`, `engine_agreement.json.xz`, `memory_peaks.json.xz`
- `combined-108/l{3,5}/`: `estimate.json.xz`, `engine_agreement.json.xz`
- `receipts/`: `formal-complete-summary.json.xz`, `environment-receipts-summary.json`
