# HORM Hessian formal rerun protocol (frozen 2026-12-02, before submission)

Purpose: measure the GenerativeQC CUDA analytic Hessian on merged master against GPU4PySCF on the 16 HORM
structures of the 2026-11-29 pilot. The run happens once, after #3458 and #3459 merged. This file is frozen
before submission; `run_task.py` records its SHA-256.

## Source and hardware

- GenerativeQC: `git archive` of `origin/master`, fetched right before submission. `source.json` records the revision,
  tree and archive SHA-256. The archive is built inside the Job: Release, SM90, CUDA 12.9, g++-12, AOT profiles
  `b3lyp_rks;pbe0_rks`, Hessian AOT leaves from `tools/complete_hessian_aot_inventory.py`, the same configuration as
  the 2026-11-29 master Job and the development builds.
- One H100 80GB Job in 分布式训练空间 (开发区-H100-cuda13.2版本-183核, 1 GPU / 20 CPU / 200 GiB, priority 4), image
  `generativeqc-science-py311-cuda129:20261015`. Nothing else runs on the GPU; `nvidia-smi` compute apps are recorded
  before each process, and a 250 ms memory/utilization sampler runs throughout.

## Arms

| arm | software | settings |
|---|---|---|
| `gqc` | GenerativeQC, pinned master | `Calculator(method="b3lyp-rks", device="cuda", precision="fp64")`, Direct, spherical 6-31G\* (PySCF 2.7.0 basis data), Treutler level 3, `energy_tolerance=1e-10`, `ResourceBudget(device_bytes=64 GiB)`, Hessian grid 32 GiB / integral 16 GiB / output 1 GiB, GMRES rtol 1e-10 atol 1e-12 |
| `g4p193` (headline) | GPU4PySCF 1.9.3, PySCF 2.15.1, CuPy 14.2.0, libxc 0.9.0 (the install used for the Transition1x measurement) | matched: `rks.RKS(xc="b3lyp")`, 6-31g\* `cart=False`, `grids.level=3`, `conv_tol=1e-10`, `cphf_grids=grids`, `conv_tol_cpscf=1e-10`, Hessian `grid_response=True`, Direct (no density fitting), no gradient |
| `g4p190` (continuity) | GPU4PySCF 1.9.0 (the reference of the 2026-11-29 pilot and of the paper's README64 H100 cohort) | same matched settings |

- The headline version is 1.9.3, the latest release and the one used for the Transition1x section. 1.9.0 runs in the same Job so
  the earlier pilot numbers and the paper's other sections can be bridged.
- Threads: `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=8` in all arms, as in the earlier HORM pilot. The Transition1x measurement uses
  one thread; that difference is stated wherever both appear.
- Coordinates: HORM float32 Angstrom divided by 0.52917721092, passed in Bohr to both engines.

## Samples and order

- Ordered list per process: `946` (first call), `946` (second call), then the 15 frozen speed-set samples
  `36160,13661,15585,12819,17773,13400,36298,24151,6836,14529,37370,29472,47464,10055,6482`. With 946 the 16 molecules
  have 8–15 atoms and 72–96 spherical AOs.
- Three fresh processes per arm, nine in all, rotated as a Latin square:
  rep 1 `gqc, g4p193, g4p190`; rep 2 `g4p193, g4p190, gqc`; rep 3 `g4p190, gqc, g4p193`.
- Each call is one public endpoint: GenerativeQC `Calculator.hessian` (SCF + full analytic Hessian) and GPU4PySCF
  `mf.kernel()` + `mf.Hessian().kernel()` with device synchronization. The timed interval is the whole call.

## Statistics (fixed before any data)

- Warm time per molecule and arm: the median over the three processes. For 946 the warm call is the second one.
  The range across processes is reported beside it.
- Cold: only the first call in each process (946). It includes per-process first use (GenerativeQC module/kernel loading,
  GPU4PySCF/CuPy kernel compilation; CuPy's kernel cache persists between processes of the same arm within the Job). It is
  reported separately and never mixed into warm medians. Process wall time, including import and construction, is recorded.
- Ratio per molecule: GenerativeQC warm median divided by GPU4PySCF warm median, for each GPU4PySCF version.
- Accuracy: max |ΔH| (Eh/bohr²) between GenerativeQC and each GPU4PySCF version per molecule; raw asymmetry max |H − Hᵀ| and
  translation residual max |Σ_j H_ij| for every GenerativeQC call; max |ΔH| between GenerativeQC processes; and GenerativeQC
  against the campaign29 development run (master 453056a33 + #3458 + #3459).
- Failed calls count in the denominator and are reported; none are retried.

## Gate (fail fast)

After the first GenerativeQC process, every one of its 17 calls must succeed and all 16 molecules must agree with the
stored 2026-11-29 GPU4PySCF 1.9.0 matched reference within 1e-5 Eh/bohr² (the pilot range is 1.65e-7–1.94e-6). Otherwise
the Job stops with `GATE_FAILED`, and nothing is rerun with changed settings before the user and the paper session are told.
The difference to campaign29 is recorded but not gated.

## Outputs

Remote task directory with `task-receipt.json`, `logs/`, `stages/<arm>-r<rep>/records.jsonl` and `H-*.npy`, `gpu-samples.csv`.
Results stay local, with no ratios in public PRs or issues, until the user decides how they are used in the paper.
