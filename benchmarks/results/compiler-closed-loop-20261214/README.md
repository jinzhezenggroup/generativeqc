# Compiler Closed-Loop Optimization Evidence (2026-12-14)

Matched qualification of `feat/compiler-closed-loop-opt` vs `origin/master`
(`8ef145b367`). Full structured records, sample timings, binary SHA-256 digests,
and `tune_cuda` PTXAS outputs are retained in `evidence.json.xz`.

## Build and Hardware Conditions

- Toolchain: `Ninja`, `Release`, `GENERATIVEQC_ENABLE_CUDA=ON`,
  `GENERATIVEQC_CUDA_COMPILE_ARCHITECTURES=120`, `GENERATIVEQC_AOT_PROFILE=sm_120`,
  `GENERATIVEQC_CUDA_FAST_COMPILE=ON`, `sccache 0.16.0`, `nvcc 12.9.86`, `GCC 11.4.0`.
- GPU: `NVIDIA GeForce RTX 5090` (`sm_120`, driver `580.95.05`, `575 W`),
  finite Slurm job `13798`, fresh subprocesses in alternating forward/reverse order.

## Semantic Work Counts & Compiled Codegen Deltas

Per-program TensorIR counts are a candidate pass ablation
(`python3 tools/audit_native_complexity.py --include-tensor-ir --format json`,
comparing candidate graphs with `contraction_canonicalization` disabled vs
enabled, not against `8ef145b367`):

| Canonical TensorIR Program | Without -> With canonicalization | Delta | Max Work Degree |
| :--- | ---: | ---: | ---: |
| `rccsd` | `50 -> 48` | `-2` | 5 |
| `lambda_primal` | `120 -> 108` | `-12` | 6 |
| `lambda_residual_vjp` | `198 -> 189` | `-9` | 6 |
| `lambda_residual_jvp` | `212 -> 193` | `-19` | 6 |
| `df_lambda_transpose` | `165 -> 155` | `-10` | 6 |
| `uccsd` | `250 -> 243` | `-7` | 6 |
| **Total** | **`995 -> 936`** | **`-59`** | — |

Compiled AOT CUDA `<<<` kernel launches (`8ef145b367` -> candidate):
`generated_rccsd_cuda.cu` `3120 -> 3040` (`-80`),
`generated_df_lambda_cuda.cu` `3916 -> 3815` (`-101`),
`generated_uccsd_cuda.cu` `4700 -> 4676` (`-24`), totaling **`-205`** launches.

## Matched Complete Endpoints (Regression Budget: `5.0%`)

### CPU (3 interleaved repetitions)

| Case | Base | Cand | Endpoint | `iteration_s` | `E_diff` | `F_diff` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rccsd_h2o_ccpvdz_ef` | 17.849 s | 17.801 s | `-0.27%` | `-0.70%` | `0.00e+00` | `3.78e-15` |
| `df_ccsdt_h2o_ccpvdz_ef` | 34.014 s | 35.165 s | `+3.38%` | `-0.43%` | `0.00e+00` | `1.07e-14` |
| `uccsd_oh_ccpvdz_e` | 13.302 s | 13.330 s | `+0.21%` | `+2.08%` | `0.00e+00` | — |

### CUDA RTX 5090 (2 interleaved repetitions, `SLURM_JOB_ID=13798`)

| Case | Base | Cand | Endpoint | `solver_s` | `iteration_s` | `E_diff` | `F_diff` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rccsd_h2o_ccpvdz_ef` | 89.997 s | 89.665 s | `-0.37%` | `-17.61%` | `-19.30%` | `0.00e+00` | `6.63e-15` |
| `df_ccsdt_h2o_ccpvdz_ef` | 127.489 s | 127.597 s | `+0.09%` | `-6.71%` | `-11.34%` | `0.00e+00` | `6.22e-15` |
| `uccsd_oh_sto3g_e` | 11.127 s | 11.122 s | `-0.05%` | `-4.75%` | `-4.83%` | `1.42e-14` | — |

On these small/medium molecules, cold process wall time is dominated by runtime
init, SCF, integral setup, and response assembly; these records establish
complete-endpoint non-regression (`<= 5.0%`) and machine-precision parity, not a
headline wall-time speedup.

## Real-Hardware `tune_cuda` PTXAS Screening (`sm_120`)

Pre-compile `_static_compile_shortlist` pruned `threads=128`; post-compile
`_compiled_cuda_cost` recorded `registers_per_thread=32`, `spill_bytes=0`,
`occupancy_upper_bound=1.0`, `resident_blocks_per_sm_upper_bound=6` (`256`
threads) and `3` (`512` threads), `limiting_resources=["threads"]`.
