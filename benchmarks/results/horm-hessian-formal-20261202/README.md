# HORM Hessian formal rerun on one H100 (2026-12-02)

GenerativeQC CUDA analytic Hessians (SCF + full analytic Hessian) against GPU4PySCF on 16 HORM reaction-path
structures (Transition1x validation split). B3LYP/6-31G\* spherical, Direct FP64, Treutler level 3. The protocol (`PROTOCOL.md`) was frozen before
submission and is byte-identical to the file whose SHA-256 the Job recorded. Its last sentence states the rule that applied
before these results were reported; they were published after the decision to use them in the paper.

## Run identity

- GenerativeQC `bb066dfaff93a3b644ece1c64928ef153f2b5048` (tree `d797647de8140eceebe2669d5a53ed5f9a9e2c0d`), after #3445,
  #3446, #3450, #3458 and #3459.
  - Unmodified `git archive`, sha256 `01cbc4d7486e5852b93ed934d472e670f51b4f81b1137a6ac370abdb4deccce9`.
  - Native source identity `637e0dc09e25fa4dee121c55f02381a7250c9881e659ef9a9bec5aec21a57f21`.
  - Built inside the Job in 3,858 s. Library sha256 `ebd83d3f7ccf5c57ad340aa71b35c856cc5605d0beb47713c11993f75afe9a65`.
- Build: Release, CUDA 12.9 `nvcc`, host `g++-12`, SM90, sccache. Options that differ from the `bb066dfaf` defaults
  (full argv and CMake cache in `task-receipt.json.xz`):
  - `GENERATIVEQC_ENABLE_HESSIAN_AOT_LEAVES=ON` (default OFF, `CMakeLists.txt` L77–78). The Hessian needs it.
  - `GENERATIVEQC_HESSIAN_AOT_INVENTORY` set to the output of `tools/complete_hessian_aot_inventory.py --inventory
    manifests/hessian_aot_development.json --families overlap kinetic nuclear_attraction eri three_center_eri
    coulomb_metric --max-angular 2 --max-auxiliary-angular 3 --integral-schedule factorized --radials full_range`
    (default: empty, the complete orbital-f/auxiliary-g closure). It covers 6-31G\* and cc-pVDZ-JKFIT.
  - `GENERATIVEQC_STATIONARY_AOT_PROFILES=b3lyp_rks;pbe0_rks` (default `auto`) and `GENERATIVEQC_AOT_PROFILE=portable_cuda`
    (default `auto`).
  - `GENERATIVEQC_CPU_LINALG_PROVIDER=openblas` (default `auto`).
  - Build scope only: `GENERATIVEQC_ENABLE_STATIONARY_CPU_FORCE_AOT=OFF`, `GENERATIVEQC_BUILD_TESTS=OFF`,
    `GENERATIVEQC_BUILD_CLI=OFF` (defaults ON), and the job limits `GENERATIVEQC_CUDA_COMPILE_JOBS=4`,
    `GENERATIVEQC_AOT_COMPILE_JOBS=4`.
- Job `gqc-horm-hess-formal-bb066df-a` on qz: 分布式训练空间, 开发区-H100-cuda13.2版本-183核, 1 GPU / 20 CPU / 200 GiB,
  image `generativeqc-science-py311-cuda129:20261015`. Ran 17:51:40–19:38:27 UTC; not preempted.
  - Submitted with `--priority 4`, the highest value this fair-share workspace accepts; the platform reports it as
    `priority 20`, `priority_level NORMAL`.
  - A claim-exclusive duplicate (`-b`) started after `-a` had claimed the run, executed nothing and was deleted.
- Hardware: H100 80GB HBM3, driver 595.58.03, Intel Xeon Platinum 8558. Before each process `nvidia-smi` listed no
  other compute application. A 250 ms sampler read at most 4 MiB used and 0% utilization during the build.

## Gate

On the first GenerativeQC process, all 17 calls succeeded. All 16 molecules agreed with the stored GPU4PySCF 1.9.0
matched-setting Hessians of the 2026-11-29 pilot to 1.94e-6 Eh/bohr² (limit 1e-5). They agreed with the pre-merge
development measurement of the same changes (master `453056a33` with the #3458 and #3459 heads) to 2.8e-13. Both
references are stored on qz and are not part of this directory. Passed.

## Results

Each arm ran in three fresh processes in Latin-square order. Every process ran 946 twice, then the other 15 molecules,
with 8 OpenMP/OpenBLAS threads.
- GenerativeQC used an explicit resource lease: `ResourceBudget` device 64 GiB, Hessian grid 32 GiB, integrals 16 GiB.
- GPU4PySCF used matched derivative settings: primary-grid CPHF, grid response, `conv_tol_cpscf` 1e-10.
- Time is one public call (SCF + full analytic Hessian), in seconds.
  - Warm values are the median of the three processes, with their range in parentheses. For 946 the warm call is the second.
  - GenerativeQC times `Calculator.hessian(atoms, ...)`, which builds the molecule internally.
  - GPU4PySCF's interval starts before `gto.M` and `rks.RKS(...)`, the per-geometry molecule and method construction.
    It covers `mf.kernel()` and `mf.Hessian().kernel()` with device synchronization. It ends after the host copy and
    the `.npy` save; that end part adds 2–7 ms (<0.05%). Molecule and method construction were not timed separately.
    No gradient is computed (`--no-grad`).
- Ratio = GenerativeQC / GPU4PySCF.
- The max |ΔH| column covers all process pairs against both versions.

| HORM id | atoms | AOs | GenerativeQC | GPU4PySCF 1.9.3 | GPU4PySCF 1.9.0 | ratio vs 1.9.3 | ratio vs 1.9.0 | max \|ΔH\| |
|---|---|---|---|---|---|---|---|---|
| 946 | 8 | 76 | 6.42 (6.39–6.43) | 15.21 (15.15–15.52) | 15.74 (15.73–16.30) | 0.42 | 0.41 | 1.9e-6 |
| 36160 | 12 | 72 | 7.69 (7.64–7.72) | 16.90 (16.44–20.41) | 17.29 (17.21–19.95) | 0.46 | 0.45 | 1.7e-7 |
| 13661 | 9 | 78 | 7.21 (7.17–7.23) | 15.52 (15.49–15.97) | 16.23 (16.01–16.26) | 0.46 | 0.44 | 1.4e-6 |
| 15585 | 9 | 78 | 7.32 (7.31–7.38) | 16.03 (16.00–16.41) | 16.71 (16.48–16.75) | 0.46 | 0.44 | 8.1e-7 |
| 12819 | 10 | 80 | 8.94 (8.90–8.96) | 16.69 (16.64–17.11) | 17.53 (17.22–17.65) | 0.54 | 0.51 | 6.8e-7 |
| 17773 | 11 | 82 | 8.97 (8.96–8.97) | 16.57 (16.56–17.30) | 17.39 (17.20–17.51) | 0.54 | 0.52 | 3.5e-7 |
| 13400 | 12 | 84 | 10.30 (10.28–10.40) | 18.16 (18.07–19.22) | 19.09 (18.72–19.14) | 0.57 | 0.54 | 4.2e-7 |
| 36298 | 13 | 86 | 11.31 (11.30–11.32) | 18.06 (17.99–18.71) | 18.95 (18.74–19.18) | 0.63 | 0.60 | 8.9e-7 |
| 24151 | 15 | 90 | 14.51 (14.49–14.54) | 18.55 (18.47–18.92) | 19.60 (19.45–19.78) | 0.78 | 0.74 | 1.8e-7 |
| 6836 | 10 | 92 | 11.50 (11.49–11.55) | 17.29 (17.22–17.58) | 18.06 (17.85–18.23) | 0.67 | 0.64 | 1.1e-6 |
| 14529 | 10 | 92 | 11.95 (11.93–12.00) | 18.59 (18.46–18.91) | 19.47 (19.04–19.55) | 0.64 | 0.61 | 3.2e-7 |
| 37370 | 11 | 94 | 12.96 (12.93–12.98) | 18.35 (17.98–18.36) | 19.14 (18.79–19.74) | 0.71 | 0.68 | 1.2e-6 |
| 29472 | 11 | 94 | 12.77 (12.73–12.79) | 18.38 (18.08–18.82) | 19.46 (18.80–20.11) | 0.69 | 0.66 | 5.3e-7 |
| 47464 | 12 | 96 | 14.30 (14.30–14.32) | 18.82 (18.52–18.94) | 19.36 (19.17–20.00) | 0.76 | 0.74 | 3.3e-7 |
| 10055 | 12 | 96 | 14.43 (14.43–14.49) | 18.66 (18.64–18.96) | 19.52 (19.36–19.56) | 0.77 | 0.74 | 3.6e-7 |
| 6482 | 12 | 96 | 14.76 (14.72–14.77) | 20.00 (19.58–20.42) | 20.53 (20.51–20.61) | 0.74 | 0.72 | 1.7e-7 |

**Speed.** GenerativeQC is faster on all 16 molecules: 0.42–0.78 of GPU4PySCF 1.9.3's time and 0.41–0.74 of 1.9.0's.
All 153 calls succeeded, with no retries. All 102 GPU4PySCF SCFs report `converged=True`.

**Accuracy (Eh/bohr²).**
- GenerativeQC differs from both GPU4PySCF versions by at most 1.65e-7–1.94e-6 per molecule.
- The two GPU4PySCF versions agree to 1.7e-11.
- Raw GenerativeQC Hessians, not symmetrized, over all 51 calls including the cold ones:
  - asymmetry ≤ 3.7e-13;
  - translation residual ≤ 4.4e-13;
  - process-to-process difference ≤ 3.0e-13.
- The cold 946 Hessians differ from the warm 946 call of the same process by ≤ 1.9e-13, and from GPU4PySCF by 1.94e-6.

**Work counts** (`analysis.json`, `molecules.<id>.work`).
- GPU4PySCF used 99,584–168,704 grid points.
- GenerativeQC completed 3N response directions with 6N induced Fock actions. The primitive-integral and
  grid-contraction counts are listed per molecule.
- Every GenerativeQC call reports:
  - compiler-AD derivatives;
  - device-resident execution;
  - no runtime compilation;
  - no host numerical fallback;
  - no displaced SCF evaluations;
  - no post-hoc symmetrization.
- Not recorded: GenerativeQC's grid point count, either engine's SCF iteration count, and GPU4PySCF's CPHF iteration
  count.

**Coupled-perturbed solve** (code at `bb066dfaf`).
- GenerativeQC built the complete FP64 CPKS operator for every call. Its order is n_occ·n_vir = 896–1679 (6–22 MiB).
  - Admission and allocation: `src/dft/cuda_ks_wb97mv_hessian.cu` L2061–2110.
- It factorized the operator by Cholesky; the triangular solve seeds restarted GMRES on the same operator.
  - Cholesky admission: L441–499. Factorization and solve: L501–551.
  - Seeding and the GMRES call: `src/response/cuda_cpks.cu` L814–819 and L861.
- In all 51 calls every seed already met the GMRES tolerance, so GMRES ran zero iterations. In effect this is a direct
  solve.
- A direction is accepted only if its true residual is within the tolerance. The residual is rebuilt from a physical
  induced-Fock evaluation (`cuda_cpks.cu` L420–431, L901 and L937).
  - The tolerance is max(1e-12, 1e-10·‖b‖).
  - The recorded residuals, from the last direction of each call, are 1.8e-15–1.2e-14, at most 1.5e-4 of the tolerance.
- GPU4PySCF solves CPHF iteratively with `conv_tol_cpscf` 1e-10.
- The dense operator and its Cholesky seed have their own byte and work bounds, not the 96-AO grid limit; the seed
  requires CPKS dimension − 1 < 288 × 3N. Under the explicit lease, all 16 molecules used them. Other sizes and leases
  were not measured.

**Cold calls and whole processes.**
- First call of each process (946):
  - GenerativeQC 7.85–7.89 s.
  - GPU4PySCF 1.9.3: 45.8 s in its first process (empty CuPy kernel cache), then 16.5–16.9 s.
  - GPU4PySCF 1.9.0: 45.5 s, then 20.2–20.4 s.
- Whole process (interpreter start, import, construction and 17 calls): GenerativeQC 185–187 s, GPU4PySCF 1.9.3
  300–352 s, 1.9.0 316–364 s.
- GenerativeQC `Calculator` construction: 0.75–0.94 s.

## Scope

- 16 HORM ts1x-val structures with 8–15 atoms (C, H, N, O) and 72–96 spherical AOs; `samples.json` says how they were chosen.
- One functional and basis, Direct only. This is not the ωB97X level of the HORM labels.
- GenerativeQC ran only with the explicit lease above; the default lease was not measured. GPU4PySCF's matched settings are not
  its HORM-production defaults.
- Above 96 spherical AOs the CUDA B3LYP Hessian has no grid-response layout.
  - At `bb066dfaf`, the wide Cartesian layout admits only PBE and r²SCAN (`src/dft/cuda_wb97mv_grid.hpp` L68–71).
  - The fallback for more than 96 AOs uses it only for those functionals (`src/dft/cuda_ks_wb97mv_hessian.cu` L1498–1520).
  - Larger B3LYP systems therefore stop at the admission check at L1522.
  - The 2026-11-29 pilot build (`28961b5b5` with local admission patches) refused all 37 HORM pilot samples with
    98–176 AOs, with `RuntimeError('GENERATIVEQC error 1: stationary Hessian XC/VV10 workspace admission: invalid
    argument')`. That refusal was not re-measured at `bb066dfaf`.

## Data for tables

`analysis.json` holds every value above. `analyze_formal.py` reproduces it byte for byte from this directory, and
also from the raw task directory.
- Per molecule (`molecules.<id>`):
  - `natoms`, `nao`, `formula`, `work`;
  - warm `times.<arm>.{median,min,max,n}` for the arms `gqc`, `g4p193` and `g4p190`;
  - `ratio.<version>`;
  - `accuracy.{dH_g4p193,dH_g4p190,asym,transl,gqc_rep,g4p193_rep,g4p190_rep,g4p193_vs_190}`.
- Top level:
  - `cold.<arm>` (946 first calls, r1–r3);
  - `process_seconds.<arm>` (r1–r3);
  - `construct_seconds_gqc`;
  - `scf_converged`, `calls`, `failures`, `ratio_range_*`;
  - `gqc_every_call` (raw checks over all 51 calls), `gqc_cold_946`, `gqc_flags`.

The descriptive fields, and the rules that count missing calls and unconverged SCFs as failures, were added after the
run. Every statistic the protocol fixed is unchanged.

```bash
D=benchmarks/results/horm-hessian-formal-20261202
python $D/analyze_formal.py $D --json analysis.json   # from this directory, accuracy included
python $D/analyze_formal.py <raw task dir> --inputs <raw task dir>/inputs/speed-ts1x.npz,<raw task dir>/inputs/tuning-ts1x.npz \
  --json analysis.json
```

All 153 raw Hessians are in `hessians/`, unsymmetrized, as the Job wrote them.
- There is one file per molecule, 16 in all and 415,672 bytes. Each is an XZ-compressed float64 NPY of shape
  (k, 3N, 3N).
- `hessians.json.xz` maps every row to its original file and that file's SHA-256.
- `pack_hessians.py` wrote both and checked each row against the original array bytes.

## Files

| File | Role |
|---|---|
| `PROTOCOL.md` | frozen protocol |
| `run_task.py`, `gqc_hessian.py`, `g4p_hessian.py`, `stage_remote.py` | Job driver, per-engine drivers, staging; byte-identical to the hashes in `source.json` and the receipt |
| `prepare.sh` | fetch, archive, stage and submit; local checkout paths replaced by `REPO`/`HERE` |
| `analyze_formal.py` | the protocol's analysis plus the descriptive fields |
| `pack_hessians.py` | packs the raw Hessians into `hessians/` |
| `analysis.json` | its output |
| `records.json.xz` | every record line of the nine processes; re-serializing reproduces each original `records.jsonl` (sizes and SHA-256 inside) |
| `task-receipt.json.xz` | Job receipt: stages, build argv, CMake cache, gate, hardware |
| `source.json`, `staged.json` | source archive, script and input hashes; native source identity |
| `samples.json` | HORM source, sample ids, formulas and geometry hashes (no coordinates) |
| `hessians/` | the 153 raw Hessians, one XZ-compressed NPY per molecule |
| `hessians.json.xz` | row index of `hessians/` with each original file's SHA-256 |
