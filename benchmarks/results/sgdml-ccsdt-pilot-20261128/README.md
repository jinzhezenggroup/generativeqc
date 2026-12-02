# sGDML CCSD(T) label-production pilot

Can GenerativeQC DF-CCSD(T) analytic forces produce high-accuracy labels at
production throughput? Tested on the public sGDML CCSD(T) datasets (benzene,
toluene, malonaldehyde, ethanol). Measured with GenerativeQC at
`d623be0f226e1d72836630e1c138963650e99b1d` (one prebuilt SM90 library, identity
below). The published files, what was left out, and how to reproduce are listed
under [Published files and reproduction](#published-files-and-reproduction).

Summary (measure block, 50 structures per molecule, 1× H100 80GB):

- Both DF models (full DF and correlation-only DF, reported separately; shared
  cc-pVXZ-JKFIT auxiliary) return and pass the label-free QC gates for all 400
  GPU structures; no failures, no OOM.
- Same level of theory on both sides: GenerativeQC full DF agrees with Psi4
  1.10.2 DFOCC to ≤ 6.0e-10 Eh and ≤ 6.6e-10 Eh/Bohr on all 200 structures.
- DF fitting error against the conventional labels: force max 3.1e-5 to
  1.11e-4 Eh/Bohr, configuration-energy error max ≤ 2.9e-5 Eh (Step 3).
- Throughput: 194 / 98 / 39 / 93 QC-passed full-DF labels per GPU·h end to end
  for malonaldehyde / benzene / toluene / ethanol cc-pVTZ (Step 4).

Code version. The build measured is `d623be0f2`. This directory is added on
top of `28961b5b5`; the five intervening commits (#3141, #3208, #3209, #3210,
#3212) were checked by diff, not by rerunning:

- No file under `src/cc/`, `src/posthf/`, `src/solver/`, nor
  `src/methods/rccsd_method.*`, `src/methods/df_ccsdt_force.cu`,
  `src/scf/cuda_rhf.cpp`, `src/scf/cuda_hf_entry.cpp`,
  `src/scf/cuda/rhf_source_handoff.cpp` or the DF-SCF validation files
  changes: CCSD, Lambda, (T), the DF-RHF reference and the conventional RHF
  reference used by correlation-only DF are untouched.
- #3141 changes `src/scf/cuda/direct_jk*`: existing functions keep their
  behaviour unless a caller passes the new `certified_norms` argument or uses
  the new pair-row API, and the only such caller is the DFT ωB97M-V Hessian
  response (`src/dft/cuda_ks_wb97mv_response.cu`). The changed one-electron and
  DF nuclear-response integral files are included only by DFT code.
  `src/tensor/cuda_square_linalg.hpp` adds a `beta` argument whose default
  keeps the overwrite.
- #3209 changes `calculator.py` and the batch C API only for Direct CUDA
  LDA/PBE energy batches (new guarded branches; the standard batch path is
  unchanged). The changes in `batch.py`, `resources_ks.py` and
  `src/api/c_api_resources.cpp` concern prepared KS batches and KS resource
  plans; `Calculator.singlepoint` uses `PreparedBatch` only for DFT and
  dispersion methods, not for CCSD(T).
- The six changed `python/generativeqc_compiler/` modules generate DFT
  Hessian and stationary-DFT kernels. Their consumers are the Hessian AOT
  CMake modules, `src/dft/`, the DFT Hessian Python modules
  (`df_hessian.py`, `_cuda_hessian_integrals.py`), Hessian/ECP-response
  compiler modules and generator/audit tools; none is in the CCSD(T) path.

Questions, answered separately:

1. Can the public labels' protocol be reproduced at the original level?
2. How large is the DF fitting error (correlation-only DF and full DF, reported
   separately) relative to the conventional labels?
3. Same-level throughput: GenerativeQC DF-CCSD(T) on H100 vs Psi4 DFOCC on CPU.

## Step 1 — data (no compute)

Source: sgdml.org dataset table (`CCSD(T) [Psi4, cc-pVDZ]`: benzene, malonaldehyde,
toluene, 1,500 each; `CCSD(T) [Psi4, cc-pVTZ]`: ethanol, 2,000). Units on the
page: geometries in Å, energies in kcal/mol, forces in kcal/mol/Å. Paper
(Chmiela et al., Nat. Commun. 2018, PMC6155327, Methods): "all-electron
CCSD(T)", cc-pVTZ for ethanol, cc-pVDZ for toluene and malonaldehyde; Psi4,
citing the Psi4 1.1 paper (the actual version used is not stated). Benzene is
not named in the Methods text; its basis comes from the npz `theory` field and
the web table.

Downloads (2026-11-28, `https://sgdml.org/secure_proxy.php?file=data/npz/<name>.zip`),
kept outside the repository (the site states no license, so neither the label
arrays nor the coordinates are copied here):

| archive | sha256 |
| --- | --- |
| benzene_ccsd_t.zip | 53af387b9da79255d15c6131bd3b5597c4e0e6b00cea33db3c253e5fbf83c5cd |
| toluene_ccsd_t.zip | 569f1c57d8073e671314dac02193da47977023cefab7efce1282a51edc56dd7e |
| malonaldehyde_ccsd_t.zip | 0e0a503668d9e5aadfc84baaabcd6d7a99236a73d62db51e1ee09a187d85c187 |
| ethanol_ccsd_t.zip | 4ff89296445da20566d64a7e041d861fe87e435a59187b90b822004dac103d45 |

Per-npz sha256 values are in `manifest.json`. The sGDML md5 fingerprint stored
in each npz (md5 over md5(z), md5(R), md5(E), md5(F)) was recomputed and
matches for all 8 files.

| molecule | train + test | unique geometries | npz `theory` |
| --- | ---: | ---: | --- |
| benzene | 1000 + 500 | 1497 | `Psi4: CCSD(T), cc-pVDZ` |
| toluene | 1000 + 501 | 1498 | empty |
| malonaldehyde | 1000 + 500 | 1500 | `Psi4: CCSD(T), cc-pVDZ` |
| ethanol | 1000 + 1000 | 2000 → 1998 | `Psi4: CCSD(T), cc-pVTZ` |

Observations from the files:

- Toluene has 1,501 points (the web table says 1,500) and an empty `theory` field.
- Duplicate geometries (bit-identical coordinates): benzene 3 (2 across
  train/test), toluene 3, ethanol 2. Benzene/toluene duplicate labels differ
  by ~1e-13 Eh in energy and exactly 1e-12 Eh/Bohr-equivalent in force
  (1.185e-9 kcal/mol/Å), i.e. independent recomputations whose forces were
  parsed at 12-decimal Eh/Bohr print precision. Ethanol duplicates are
  identical.
- Net force / net torque of the labels: ~1e-4 kcal/mol/Å (~1e-7 Eh/Bohr) for
  benzene, toluene and malonaldehyde; ~4e-7 for ethanol (about 300× smaller).
  The ethanol labels are either more tightly converged or projected.

## Sampling (`sample.py` → `manifest.json`)

Pool = published train split followed by test split, in file order; exact
duplicates removed (first occurrence kept). One permutation per molecule from
`numpy.random.PCG64(SeedSequence(20261128, spawn_key=(k,)))`, k = 0..3 for
benzene, toluene, malonaldehyde, ethanol. Disjoint blocks of that permutation:

- `tune` (10): protocol reproduction, settings/memory tuning, warm-up;
- `measure` (50): DF accuracy and throughput — never used for tuning;
- `extension` (500): reserved for scaling up.

The manifest stores sample IDs (`train:i` / `test:i`) and a sha256 of each
float64 coordinate block, not labels.

## Step 2 — protocol reproduction

Engine: Psi4 1.10.2 (#3167 `cpu-env-v3`) on the resident qz CPU notebook
(Intel Xeon Gold 6530, 8 threads for energies, 16 for gradients), Psi4's
bundled basis sets, C1, `no_com`/`no_reorient`, coordinates exactly as stored
(Å). Tight convergence (SCF 1e-10/1e-10, CC residual 1e-9). Drivers:
`protocol/psi4_protocol.py` (energy variants), `protocol/psi4_gradient.py`
(all-electron PK conventional analytic gradient). Records: `protocol/records-v1/`,
`protocol/grad-v1/`. Comparisons: `protocol/compare_protocol.py`,
`protocol/compare_forces.py` (labels read from the verified npz at run time).
Samples: the first two `tune` IDs per molecule.

**Unit convention of the labels.** The labels use the International Steam
Table calorie (4.1868 J): 1 Eh = 2625.499639/4.1868 = 627.0898154 kcal/mol, and
forces 627.0898154/0.52917721067 = 1185.028007 (kcal/mol/Å)/(Eh/Bohr). With the
thermochemical calorie (627.509474 kcal/mol, the usual Psi4/ASE constant) every
label is off by a factor 1 − 6.688e-4, which appears as ~0.15–0.18 Eh in total
energy and up to 4.5e-5 Eh/Bohr in force — larger than DF fitting errors.
All comparisons below convert labels with the IT-calorie factors.

Energy variants vs labels (Eh, label/627.0898154 − Psi4):

| molecule (basis) | all-electron, PK RHF, conv. CC | all-electron, DF-RHF, conv. CC | frozen core, PK RHF |
| --- | --- | --- | --- |
| benzene (cc-pVDZ) | −1.4e-7, −1.6e-7 | −1.2e-4, −1.1e-4 | −1.4e-2, −1.5e-2 |
| toluene (cc-pVDZ) | −9.5e-8, −1.6e-7 | −1.4e-4, −1.3e-4 | −1.7e-2, −1.7e-2 |
| malonaldehyde (cc-pVDZ) | −2.1e-7, −2.1e-7 | −1.1e-4, −1.0e-4 | −1.1e-2, −1.1e-2 |
| ethanol (cc-pVTZ) | −1.6e-7, −1.6e-7 | −7.5e-5, −7.6e-5 | −4.5e-2, −4.6e-2 |

Pair (relative) energies, all-electron PK: label − Psi4 within 7e-8 Eh
(toluene 6.8e-8, benzene 1.8e-8, ethanol 4.2e-9, malonaldehyde 1.2e-9) over
pair separations of 1.1–8.2 kcal/mol; frozen core misses by 9e-5 to 1.2e-3 Eh.

Forces, all-electron PK conventional CCSD(T) analytic gradient vs labels
(Eh/Bohr):

| sample | max abs diff | RMS diff | thermochemical-cal max diff | wall / peak RSS |
| --- | ---: | ---: | ---: | --- |
| malonaldehyde test:142 | 8.1e-8 | 3.4e-8 | 4.5e-5 | 492 s / 20.7 GiB (16 threads) |
| malonaldehyde train:710 | 9.2e-8 | 4.1e-8 | 3.1e-5 | 481 s / 20.7 GiB |
| benzene train:360 | 7.7e-8 | 3.6e-8 | 2.5e-5 | 1519 s / 61.2 GiB (24 threads) |

Conclusion (energies: 4 molecules × 2 samples; forces: malonaldehyde × 2,
benzene × 1): the public **energy** labels of all four molecules are
all-electron RHF-CCSD(T) with conventional (PK) RHF and conventional
CCSD(T), Psi4, cc-pVDZ (benzene, toluene, malonaldehyde) and cc-pVTZ
(ethanol), converted with the IT-calorie factor (implied factor matches
4.1868 J/cal to ~7e-10) — including toluene, whose npz `theory` field is
empty. The **force** convention (same protocol, IT-calorie factor) is
verified on malonaldehyde and benzene; toluene and ethanol forces are not
checked against a conventional gradient. Ethanol's force labels have a different
net-force signature, so its force convention is not assumed: step 3 fits,
per molecule, the least-squares slope of label force against computed force
(a wrong calorie gives 1 − 6.7e-4; fitting error is not proportional to F).
Result (step 3, 50 measure structures per molecule): slope − 1 within ±1.1e-4
for all four molecules, so the IT-calorie force convention also holds for
toluene and ethanol.
Label noise floor: ~2e-7 Eh in absolute energy (near-constant offset),
<1e-7 Eh in relative energy, ~1e-7 Eh/Bohr in force (malonaldehyde, benzene),
consistent with Psi4 default gradient convergence. Errors are reported in
Eh and Eh/Bohr; any kcal value in this directory uses the thermochemical
calorie unless stated otherwise. The Psi4 version used for the labels cannot be
determined from the data. Psi4 1.10.2 bundled and PySCF 2.11.0 basis
decimals for cc-pVDZ, cc-pVTZ, cc-pVDZ-JKFIT and cc-pVTZ-JKFIT (H, C, O)
agree exactly (exponents to 1e-10, coefficients to 1e-8).

## Steps 3–5 — method

Files:

- `inputs/make_inputs.py` → `inputs/geometries.json` (coordinates only, tune +
  measure blocks; regenerated from the downloads, not retained here), ordered ID files `inputs/<molecule>-{tune,measure}.txt`
  (manifest order, i.e. random rather than trajectory order), and GenerativeQC
  basis snapshots `inputs/basis/` from the PySCF 2.11.0 library. The cc-pVDZ and
  cc-pVDZ-JKFIT snapshots are element-identical to the #3167 snapshots;
  cc-pVTZ and cc-pVTZ-JKFIT (H, C, O; JKFIT has g on C/O) are new.
- `gpu/gqc_stream.py`: one fresh process and one Calculator per (molecule,
  mode). `full_df` = `density_fitting="full_cuda"` (DF-RHF + DF correlation);
  `corr_df` = `density_fitting="cuda"` (conventional all-electron RHF +
  correlation-only DF). Both use the shared cc-pVXZ-JKFIT auxiliary, so these
  are JKFIT-fitted correlation errors, not RI-basis errors. Convergence
  settings are those pinned in #3167. End-to-end clock from interpreter entry;
  per-structure `singlepoint` wall; steady state over structures 2..N;
  nvidia-smi memory sampling; label-free gates G1–G4; failures recorded,
  never retried with other settings; `--repeat-first` same-process
  consistency check.
- `cpu/psi4_dfocc_stream.py`: Psi4 1.10.2 DISK_DF RHF + DFOCC CCSD(T)
  gradients, `df_basis_scf = df_basis_cc` = cc-pVXZ-JKFIT, #3167 convergence,
  structures computed consecutively in one process, CPU-model check before
  work, BLAS libraries recorded from `ldd` of `psi4/core.so`.

Plan (approved before any paid job; executed as written):

- GPU job A (build reuse or build, then tune block): both DF models on the two
  tune IDs with Psi4 conventional references (checks the reference semantics:
  `corr_df` reference energy should equal Psi4 PK SCF energy, `full_df` should
  differ by ~1e-4 Eh), memory budget (start 32 GiB, the #3167 plan), ethanol
  cc-pVTZ probe.
- GPU job B (measure block, 50 × 4 molecules): `full_df` stream first, then
  `corr_df`; settings frozen from job A; fresh empty runtime-cache
  directories.
- CPU: Psi4 DFOCC on the same measure IDs, on the CPU model used for the
  #3167 heptane number (Xeon CPU Max 9462).
- Analysis: DF − label and DF − Psi4-conventional (tune IDs) in Eh and
  Eh/Bohr; per-molecule least-squares slope of label force vs computed force.

## Execution log

Library (reused, read-only): the OMol25 pilot's d623be0f2 SM90 build,
`/inspire/.../GenerativeQC/omol25-smoke-d623/build/libgenerativeqc.so`,
sha256 `a59d559c864d482afb7efe5597e756878cd17400ba1afda77faa9e3b9e53d557`,
native source identity `8dfa36b019a0f51eba6daf578876a914a9d525a80f607dbf10b8a9311aafa257`
(checked inside each job), receipt `BUILD_PASS`, source archive sha256
`d6f628b4741438a0b49935188f030dec4e2796b257d5e5f43adc43cfa1c9a2d8` (same bytes as
this pilot's own `git archive`). CMake differs from the #3167 launcher only in
`GENERATIVEQC_ENABLE_STATIONARY_FORCE_AOT=ON` and
`GENERATIVEQC_STATIONARY_AOT_PROFILES=wb97mv_rks;wb97mv_uks` (DFT stationary-force
AOT); Hessian AOT leaves are OFF. Image `generativeqc-science-py311-cuda129:20261015`.

GPU job A `sgdml-gpu-tune-d623-1128` (CQ-NexChem, 开发区-H100-cuda13.2版本-183核,
1×H100 80GB, quota 1,20,200, requested priority 4, effective NORMAL 20),
2026-11-28 13:13–13:35 UTC, 22 min. Received: `gpu/received/tune-v1/`,
analysis `analysis-tune.json`. Two tune IDs per molecule, budget
32 GiB, `--repeat-first`:

| molecule | full_df s/structure | corr_df s/structure | peak GPU memory (nvidia-smi) full / corr |
| --- | ---: | ---: | --- |
| malonaldehyde | 18.5 | 21.2 | 5.2 / 24.0 GB |
| benzene | 36.8 | 41.1 | 9.9 / 28.6 GB |
| toluene | 93.1 | 104.0 | 19.7 / 38.2 GB |
| ethanol (cc-pVTZ) | 40.1 | 76.7 | 11.1 / 29.5 GB |

All 16 production structures and 8 repeats returned and passed G1–G4. Repeat of
the first structure in the same process: energy difference 0.0, max force
difference ≤ 2.3e-13 Eh/Bohr. Reference semantics: `corr_df` reference energy −
Psi4 PK SCF energy within 5e-13 Eh; `full_df` reference differs by 3e-5 to 4.5e-4 Eh.
`full_df` vs Psi4 DFOCC (same IDs, cpu tune chunks): energy ≤ 3.8e-10 Eh, force
≤ 2.2e-10 Eh/Bohr. DF − label on tune IDs: max force error 3–9e-5 Eh/Bohr,
relative-energy error ≤ 1.2e-5 Eh, force-slope − 1 within −1.5e-4..+2.9e-4 for all
four molecules (a calorie mismatch would give 6.7e-4).

GPU job B `sgdml-gpu-measure-d623-1128`: same placement, max 8 h, submitted after
job A with settings frozen (budget 32 GiB); estimate from job A ≈ 6.0 GPU·h.

CPU arm: 15 HPC jobs `sgdml-cpu-*` (CQ-NexChem, HPC-可上网区资源-2, quota 0,20,100,
image slurm-gromacs:0.1.1-alpha.1, requested 10, effective HIGH 35), each one
8-thread Psi4 stream on Xeon CPU Max 9462, 24 GiB, MKL (`libmkl_rt.so.2`).
Tune chunks: malonaldehyde ~131–135 s, ethanol cc-pVTZ ~604–614 s per structure.

CPU arm finished 2026-11-28 16:02 UTC: all 15 chunks `EXIT 0`; measure block
50/50/50/50 returned and QC-passed, no failures. Each HPC allocation was a
20-CPU cgroup (`cpu.max 2000000 100000`, `SLURM_CPUS_PER_TASK=20`) on a 64-core
node; Psi4 ran 8 threads inside it; peak RSS 6.6–6.7 GiB. Received:
`cpu/received/out/`. Per-chunk spread (toluene chunks 1128–1356 s mean,
malonaldehyde P90 172 s vs P50 126 s) is larger than on the GPU; the nodes are
shared, so CPU times carry that variation.

`analyze.py` fix (before any measure-block number was read): Psi4 records were
keyed by sample ID alone, but IDs repeat across molecules; they are now keyed
by (molecule, ID). Re-running it on the tune block reproduces
`analysis-tune.json` exactly (the tune IDs do not collide).
`tabulate.py` builds the step-4 throughput tables from the summaries and
records (labels/GPU·h counts QC-passed structures only; CPU steady state drops
the first structure of every chunk).

## Step 4 — same-level throughput (full DF on both sides)

Job B `full_df` stream finished 2026-11-28 16:14:38 UTC (13:38:31 → 16:14:38 for
the four molecules; `corr_df` followed in the same job, see Step 3). Received:
`gpu/received/measure-v1/<molecule>-full_df/`; analysis
`analysis-measure.json`, tables `throughput-measure.json`.

Same 50 measure IDs per molecule, same orbital/auxiliary basis files
(cc-pVXZ / cc-pVXZ-JKFIT as JSON in `inputs/basis/`), all-electron RHF,
#3167 convergence. GPU: one GenerativeQC process per molecule on 1× H100 80GB
(qz 开发区-H100), fp64 (FP64 throughout for these `full_df` runs, no FP32
warmup), fresh empty runtime/JIT caches, budget 32 GiB. CPU:
Psi4 1.10.2 DFOCC (`scf_type disk_df`, `cc_type df`), 8 threads on Intel Xeon
CPU Max 9462 inside a 20-CPU allocation, MKL `libmkl_rt.so.2`, 24 GiB.

Denominator chain, both sides, every molecule: sampled 50 → supported 50
(orbital ≤ f, auxiliary ≤ g for all basis files) → converged 50 → QC-passed 50.
No failures, no OOM.

| molecule (basis) | GPU s/structure P50 / P90 | QC-passed labels/GPU·h end-to-end / steady | peak GPU memory (nvidia-smi) | Psi4 DFOCC s/structure P50 / P90 (8 threads) | Psi4 peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| malonaldehyde (DZ) | 18.5 / 18.7 | 194.0 / 195.4 | 5209 MiB | 126.0 / 172.2 | 6.7 GiB |
| benzene (DZ) | 36.6 / 37.0 | 98.2 / 98.4 | 9911 MiB | 408.8 / 417.2 | 6.6 GiB |
| toluene (DZ) | 93.6 / 94.2 | 38.6 / 38.6 | 19713 MiB | 1173.3 / 1377.6 | 6.7 GiB |
| ethanol (TZ) | 38.6 / 39.3 | 92.9 / 93.1 | 11081 MiB | 626.9 / 683.8 | 6.7 GiB |

End-to-end = QC-passed count / (interpreter entry → last structure) of the
molecule's process, so it includes import, Calculator construction and the
cold first structure (first structure 19.2 / 37.5 / 94.4 / 39.4 s); it excludes
platform queueing and container start (job start → first process: 4 s).
Steady = structures 2..50. Every structure is a distinct configuration; no
repeated calls are counted.

Same-level agreement on all 200 structures, Psi4 DFOCC − GenerativeQC
`full_df`: max |ΔE| 2.4e-10 / 3.45e-10 / 6.0e-10 / 2.3e-10 Eh, max |ΔF| 4.9e-10 /
6.3e-10 / 6.6e-10 / 4.7e-10 Eh/Bohr (malonaldehyde / benzene / toluene / ethanol).

## Step 3 — DF fitting error against the conventional labels (measure block)

Job B finished 2026-11-28 19:36:33 UTC (`EXIT 0`, platform status SUCCEEDED).
Received (cache excluded, 4.5K): `gpu/received/measure-v1/`; analysis
`analysis-measure.json`, tables `throughput-measure.json`. An interim analysis
of the `full_df` half was made when it finished; its entries are identical to
the `full_df` entries of these files, and the `full_df` records fetched at the
end are byte-identical to those fetched then, so the interim files are not
retained. Library sha256 and native source
identity re-checked inside the job (`library-sha256.txt`,
`library-identity.txt`; both runs match the shared receipts below).

Reference = the published conventional all-electron CCSD(T) labels, converted
with the IT calorie. Step 2 puts their noise at ~2e-7 Eh (energy) and <1e-7
Eh/Bohr (force), so everything below is DF fitting error with the shared
cc-pVXZ-JKFIT auxiliary, not label noise. Sign: label − GenerativeQC; "Erel" =
error minus its per-(molecule, model) mean, i.e. the error in configuration
energy differences. 50 structures per row, all QC-passed.

| molecule | model | E mean | Erel max / RMS | F max / RMS (Eh/Bohr) | label-force slope − 1 |
| --- | --- | ---: | ---: | ---: | ---: |
| malonaldehyde (DZ) | full DF | −1.45e-4 | 2.9e-5 / 1.2e-5 | 1.11e-4 / 3.6e-5 | +4.2e-5 |
| | correlation-only DF | +4.06e-4 | 1.7e-5 / 5.7e-6 | 4.1e-5 / 1.2e-5 | +9.3e-5 |
| benzene (DZ) | full DF | −2.38e-4 | 2.2e-5 / 6.1e-6 | 4.2e-5 / 1.7e-5 | +6.1e-5 |
| | correlation-only DF | +3.03e-4 | 6.7e-6 / 2.6e-6 | 3.1e-5 / 1.0e-5 | −1.07e-4 |
| toluene (DZ) | full DF | −2.47e-4 | 2.7e-5 / 1.1e-5 | 4.8e-5 / 1.7e-5 | +4.5e-5 |
| | correlation-only DF | +3.43e-4 | 1.1e-5 / 5.0e-6 | 5.4e-5 / 1.1e-5 | −5.7e-5 |
| ethanol (TZ) | full DF | +7.23e-4 | 1.9e-5 / 7.1e-6 | 3.9e-5 / 1.9e-5 | −2.8e-5 |
| | correlation-only DF | +8.31e-4 | 2.2e-5 / 7.3e-6 | 6.2e-5 / 1.8e-5 | +3.9e-5 |

- Correlation-only DF: its reference is the conventional RHF (tune block:
  reference − Psi4 PK SCF ≤ 5e-13 Eh), so its error is the JKFIT fit of the
  correlation part alone. On the three DZ molecules it has the smaller Erel
  (max and RMS) and the smaller force RMS. On ethanol TZ the two models tie on
  force RMS (1.84e-5 vs 1.85e-5) and Erel RMS (7.3e-6 vs 7.1e-6). Its force max
  is larger than full DF's on toluene (5.4e-5 vs 4.8e-5) and ethanol (6.2e-5 vs
  3.9e-5). Its absolute offset is +3.0e-4 to +8.3e-4 Eh, constant to within
  the Erel column.
- Full DF: absolute offset −1.5e-4 to −2.5e-4 Eh for DZ (opposite sign to
  correlation-only DF) and +7.2e-4 Eh for ethanol TZ; its force RMS is the
  larger of the two on the DZ molecules. Interpretation, not measured
  separately: the difference between the two models is the DF-SCF fitting
  error (tune block: full-DF reference − PK SCF = 3e-5 to 4.5e-4 Eh).
- All 8 slopes are within ±1.1e-4, below the 6.7e-4 a calorie mismatch would
  produce: the IT-calorie conversion holds for all four label sets.
- Tune block against Psi4 conventional (step-2 geometries, 2 per molecule) is
  consistent: `analysis-tune.json`.

Arithmetic: the library's default (`preconvergence="auto"`) admitted bounded
FP32 auxiliary DF-CCSD warmup **only for ethanol correlation-only DF** (12–14
warmup evaluations per structure, then FP64 iterations with cleared DIIS and an
independent FP64 replay; final residual ≤ 1.2e-11, replay equal). That row was
not rerun FP64-only, so its 6.2e-5 force max is not separated from the warmup
by a direct comparison; the converged FP64 final state is the published
evidence. Every other run, including all `full_df` runs compared with Psi4, was
FP64 throughout (`ccsd_fp32_requested=false`). Lambda, (T) and force response
were FP64 in all runs. Final CCSD residuals ≤ 9.6e-11 (replay equal) for every
structure.

## Step 4 addendum — correlation-only DF throughput (GPU only)

Psi4 has no matching correlation-only DF gradient run in this pilot, so these
rows have no CPU column.

| molecule | GPU s/structure P50 / P90 | QC-passed labels/GPU·h end-to-end / steady | peak GPU memory (nvidia-smi) |
| --- | ---: | ---: | ---: |
| malonaldehyde (DZ) | 21.0 / 21.3 | 170.9 / 171.3 | 23993 MiB |
| benzene (DZ) | 41.0 / 41.5 | 87.5 / 87.6 | 28579 MiB |
| toluene (DZ) | 104.7 / 105.4 | 34.5 / 34.5 | 38211 MiB |
| ethanol (TZ) | 75.5 / 76.3 | 47.7 / 47.7 | 29549 MiB |

The ethanol row is the only run with the library-default FP32 CCSD warmup (see
Step 3, Arithmetic).

Chain 50 → 50 → 50 → 50 for every molecule, no failures, no OOM.
`--budget-gib 32` sets `correlation_memory_budget_bytes`, the correlated
workspace budget only; the process peak seen by nvidia-smi also includes the
reference, CUDA context and pools, and for toluene correlation-only DF it is
37.3 GiB.

## Step 5 — ethanol cc-pVTZ (174 basis functions, 417 JKFIT functions)

1× H100 80GB, 50 structures each, all QC-passed:

- full DF: 38.6 s per structure (P90 39.3), peak 11081 MiB (nvidia-smi);
  92.9 / 93.1 labels/GPU·h end-to-end / steady.
- correlation-only DF: 75.5 s (P90 76.3), peak 29549 MiB; 47.7 / 47.7
  labels/GPU·h.
- Psi4 DFOCC on the same structures (8 threads, Xeon CPU Max 9462): 626.9 s
  P50, 683.8 s P90, peak RSS 6.7 GiB.

Where the extra time of correlation-only DF goes (median `cc_performance`
timers, structures 2..50): `reference_seconds` 10.1 vs 0.2 s and
`orbital_seconds` 25.0 vs 0.1 s (the RHF reference solve and the
orbital-response phase of the force; with correlation-only DF the reference is
the conventional RHF); CCSD solver 10.1 vs 8.4 s, (T) 6.3 vs 6.3 s, Lambda 21.9
vs 21.7 s. For benzene DZ the same two timers are 2.0 and 2.5 s, which is why
the two models differ much less there.

Both models fit on one 80 GB card at cc-pVTZ for this 9-atom molecule. The
peak memory figures are at the 32 GiB correlation budget chosen in job A, not a
minimum: a smaller budget was not tried.

## Cost

| job | created → finished (platform) | GPU·h (upper bound) |
| --- | --- | ---: |
| `sgdml-gpu-tune-d623-1128` (A) | 22 min 48 s | ≤ 0.38 |
| `sgdml-gpu-measure-d623-1128` (B) | 5 h 59 min 3 s | ≤ 5.98 |

Total ≤ 6.36 H100·h (created → finished includes queueing and container
start; the charged points were not read from the platform). Within the
approved plan; B's 8 h limit was not reached. The 15 CPU HPC jobs ran on a
0-point CPU quota. The temporary qz working directory
(`/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/sgdml-ccsdt-pilot-20261128/`)
is not needed to reproduce anything here.

## Published files and reproduction

Retained here (compact, reviewed evidence):

- `README.md`; scripts `sample.py`, `inputs/make_inputs.py`, `gpu/job.sh`,
  `gpu/gqc_stream.py`, `cpu/psi4_dfocc_stream.py`, `cpu/cpu-run.sh`,
  `protocol/*.py` (including `basis_compare.py`, the Psi4-vs-PySCF basis
  decimal check behind the Step 2 statement), `protocol/run_protocol.sh` and
  `protocol/run_gradient.sh` (the Step 2 runners; they read
  `geometries-tune2.json`, the first two tune IDs of `inputs/geometries.json`
  with identical coordinates), `analyze.py`, `tabulate.py`,
  `compact_records.py`.
- `manifest.json` (sample IDs and coordinate SHA-256 for all three blocks, no
  coordinates or labels); ordered ID files `inputs/<molecule>-{tune,measure}.txt`,
  `cpu/ids/`, `gpu/received/tune-v1/<molecule>-tune2.txt`; basis snapshots
  `inputs/basis/`.
- Step 2: Psi4 conventional energies and gradients, `protocol/records-v1/`,
  `protocol/grad-v1/` (the notebook host name in their `host` field is replaced
  by `qz-cpu-notebook (redacted)`; nothing else changed).
- Steps 3–5: every GenerativeQC structure record (`gpu/received/<run>/<molecule>-<mode>/records.jsonl.xz`,
  `summary.json`), every Psi4 DFOCC record (`cpu/received/out/<chunk>/`),
  and the derived `analysis-tune.json`, `analysis-measure.json`,
  `throughput-measure.json`. The [GPU provenance](gpu/received/provenance/)
  retains one copy of the identical library receipts, shared hardware and
  driver facts, and separate PCI IDs and original snapshot hashes per job.

The GenerativeQC records are the original streams with the native telemetry
inside `correlation` and `cc_performance` reduced to the fields listed in
`compact_records.py` (energies, convergence, arithmetic flags, phase timers);
all top-level fields, energies and forces keep their original float64 values
and order. XZ is only a storage encoding; it also preserves every byte of the
previously published Psi4 journals. `streams.json` gives the byte count and
SHA-256 of the acquired, decoded publication, and stored files. Stage the
verified journals and summaries in scratch before replaying the analysis.

Not retained (transient, kept outside Git): job/stream logs, Psi4 stdout,
200 ms nvidia-smi samples (their maxima are in each `summary.json`),
scheduler submit receipts, the coordinate files `inputs/geometries.json`,
`cpu/geometries.json` and `protocol/geometries-tune2.json`, and the sGDML
archives.

Reproduce the inputs and the analysis:

```bash
# 1. Download the four archives listed in Step 1 and check their SHA-256; unzip
#    each into <npz-root>/<molecule>_ccsd_t/.
# 2. Sampling (rewrites manifest.json; must be byte-identical):
python -I sample.py <npz-root> <archive-sha256.txt> manifest.json
# 3. Coordinates and ID files (make_inputs.py checks each coordinate block
#    against the manifest SHA-256):
PYTHONPATH=<repo>/python:<repo>/tools python inputs/make_inputs.py <npz-root> manifest.json inputs
# 4. Analysis and tables (use an empty, ignored scratch directory):
scratch=$(mktemp -d)
python -I compact_records.py --stage . "$scratch"
python -I analyze.py <npz-root> "$scratch/gpu/received/tune-v1" --cpu "$scratch/cpu/received/out"
python -I analyze.py <npz-root> "$scratch/gpu/received/measure-v1" --cpu "$scratch/cpu/received/out"
python -I tabulate.py "$scratch/gpu/received/measure-v1" "$scratch/cpu/received/out"
```

The GPU and CPU runs themselves use `gpu/job.sh` and `cpu/cpu-run.sh` on qz
with the library and Psi4 environment named in the execution log; they read
`inputs/geometries.json` (step 3), and the Step-2 drivers take the same file.
