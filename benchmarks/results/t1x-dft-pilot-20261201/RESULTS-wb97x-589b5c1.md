# Transition1x ωB97X build, smoke and tune

ωB97X goal round 1 used one pinned build on `gqc-dft-t1x-wb97x-1203`. The checks and estimator ran on the tune block.

## Goal and window totals

**PASS** under `GOAL-wb97x.md` at `5c69b57cb`.
The L3 DF 95% lower bound is **1.07097**, above 1.
The L3 DIRECT 95% lower bound is **1.17761**, above 1.


| Grid | J/K | Steady throughput ratio [95% CI] | Dataset GPU-hours ratio [95% CI] |
| --- | --- | --- | --- |
| L3 | DF | 1.12201 [1.07097, 1.17889] | 1.12651 [1.07555, 1.1834] |
| L3 | DIRECT | 1.2675 [1.17761, 1.37391] | 1.26931 [1.17937, 1.3758] |
| L5 | DF | 1.11104 [1.08121, 1.1426] | 1.11481 [1.08523, 1.14637] |
| L5 | DIRECT | 1.20155 [1.11291, 1.30584] | 1.20338 [1.11468, 1.30772] |

Throughput is GenerativeQC divided by GPU4PySCF. Dataset GPU-hours is GPU4PySCF divided by GenerativeQC. Both use the frozen paired estimator.


| Grid | Arm | Sampled | Returned | Converged | QC |
| --- | --- | --- | --- | --- | --- |
| L3 | gqc-df | 275 | 275 | 275 | 275 |
| L3 | gpu4pyscf-df | 275 | 275 | 275 | 275 |
| L3 | gqc-direct | 275 | 275 | 275 | 275 |
| L3 | gpu4pyscf-direct | 275 | 275 | 275 | 275 |
| L5 | gqc-df | 275 | 275 | 275 | 275 |
| L5 | gpu4pyscf-df | 275 | 275 | 275 | 275 |
| L5 | gqc-direct | 275 | 275 | 275 | 275 |
| L5 | gpu4pyscf-direct | 275 | 275 | 275 | 275 |

Recorded H100 windows totaled **22134 s (6.1483 card-h)**. Source `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/wb97x-20261203/windows.txt`, prefix `goal-round-1-`.

## Source and build

`git fetch origin master` resolved `589b5c13e5328cdb108712a7b17f0d97cde2325e` at 2026-12-04T00:45:01Z. Source tree `96485bd9a33113d80b39eef8a4274aa93a4dee79`. Archive SHA-256 `d5ff9cc082fb96e0ab009195e60184c17741ddfe4a589000954f98d0e48d9984`. Source: `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/build-589b5c1/source.json`.

Compilation receipt **BUILD_PASS_SCIENCE_NOT_RUN**. Original legacy audit **FAILED: aot-audit failed**. Device `NVIDIA H100 80GB HBM3, GPU-fc06260c-f16c-c6d6-6eeb-b27a8d753525, 9.0, 595.58.03, 700.00 W`. Source: `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/build-589b5c1/build-receipts/build.json`.

- `library_sha256` = `b70a24a65d62a04e2f431a44292282e366978bd10384281b4341e1d20b164ca0`
- `native_source_identity` = `1bf369e615b82c964bd94e0edb919e7fba01b80a8b50fd1ffb653906b10518c4`
- Compiler commands: `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/build-589b5c1/build-receipts/compiler-commands.txt`.


| Build stage | Status | Exit | Seconds |
| --- | --- | --- | --- |
| cache-before | PASS | 0 | 0.007926 |
| configure | PASS | 0 | 7.875 |
| build | PASS | 0 | 3285 |
| aot-audit | FAIL | 1 | 1.016 |
| cache-after | PASS | 0 | 0.008042 |

### Replacement build acceptance

Acceptance **PASS** from `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/build-589b5c1/build-receipts/build-acceptance.json`. The original audit and build receipt are retained.

- Legacy A, **PASS**, audited `b3lyp_rks` and `wb97mv_rks` with required sm90 cubins (`/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/build-589b5c1/build-receipts/aot-legacy-acceptance.json`).
- Native B, **PASS**, verified the linked `libxc_262154_rks` binding and stationary and automatic-XC sm90 ELF entries (`/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/build-589b5c1/build-receipts/acceptance-B.log`).
- accept-df, **PASS**. Window and log are recorded in the acceptance receipt.
- accept-range, **PASS**. Window and log are recorded in the acceptance receipt.
  - Slurm-gated skips `test_native_range_cuda_force_matches_reconverged_energy[wb97x-rks-0-False]`, `test_native_range_cuda_force_matches_reconverged_energy[wb97x-uks-1-False]`, `test_native_range_cuda_force_matches_reconverged_energy[libxc-rks:HYB_GGA_XC_WB97-0-False]`, `test_native_range_cuda_force_matches_reconverged_energy[libxc-uks:HYB_GGA_XC_LC_QTP-1-False]`, `test_native_range_cuda_force_matches_reconverged_energy[libxc-rks:HYB_GGA_XC_WB97X_V-0-True]`, `test_native_range_cuda_force_matches_reconverged_energy[libxc-uks:MGGA_XC_B97M_V-1-True]`.
- accept-capability, **PASS**. Window and log are recorded in the acceptance receipt.

### Configure comparison with bb066df and 7f27810

The ωB97X and ωB97M-V results come from two differently configured builds. The 7f27810 and 589b5c1 ωB97X builds use identical explicit CMake definitions. The full argv and the `-D` comparison are in `build-receipts/config-argv-comparison.txt`.

| Item | bb066df | ωB97X build |
| --- | --- | --- |
| Explicit stationary force AOT profiles | `b3lyp_rks;wb97mv_rks` | `b3lyp_rks;wb97mv_rks;libxc_262154_rks` |
| `GENERATIVEQC_ENABLE_AUTOMATIC_XC_CUDA_AOT` | Omitted and defaulted to OFF | Explicit ON. Default ON when the effective CUDA backend is enabled, OFF otherwise. |
| `GENERATIVEQC_AUTOMATIC_XC_CUDA_FUNCTIONALS` | Omitted, no catalog built | Explicit `WB97X`. Empty defaults to the full catalog when enabled. |
| `GENERATIVEQC_SHARE_AUTOMATIC_XC_CUDA_PARAMETERS` | Effective default OFF | Effective default ON with CUDA and automatic AOT enabled. |
| AOT audit | Legacy audit covers `b3lyp_rks` and `wb97mv_rks` | Replacement acceptance A covers both legacy profiles with sm90 cubins. B and C cover the native-registry `libxc_262154_rks`. [#3512](https://github.com/jinzhezenggroup/generativeqc/issues/3512) tracks the legacy audit coverage gap. |
| CMake `-S` | Shared source | `/tmp/gqc-wb97x/R/build-589b5c1/source` |
| CMake `-B` | Shared build | `/tmp/gqc-wb97x/R/build-589b5c1/build` |
| Compiler cache storage | Existing shared sccache | New, initially empty local `/tmp/gqc-wb97x/R/build-589b5c1/sccache`, using sccache 0.16.0 and a private local socket |
| Remaining explicit CMake settings | Release/Ninja, g++-12, CUDA 12.9, sm90, OpenBLAS, portable_cuda, CUDA/AOT each limited to four jobs, eight shards, both launchers pinned to sccache | Same arguments as bb066df. The receipt records the full argv. |

The GenerativeQC switches were verified against the pinned source's CMake declarations. The CUDA-dependent options are in `CMakeLists.txt` and the stationary profile selection is in `cmake/GenerativeQCStationaryProfiles.cmake`.

`/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/build-589b5c1/build-receipts/cache-before.log`

```text
Compile requests                      0
Compile requests executed             0
Cache hits                            0
Cache misses                          0
Cache hits rate                       -
Cache read errors                     0
Cache write errors                    0
Cache errors                          0
Non-cacheable compilations            0
Non-cacheable calls                   0
Cache location                  Local disk: "/tmp/gqc-wb97x/R/build-589b5c1/sccache"
Max cache size                       10 GiB
```

`/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/build-589b5c1/build-receipts/cache-after.log`

```text
Compile requests                          545
Compile requests executed                1697
Cache hits                                 41
Cache hits (CUBIN)                         41
Cache misses                             1368
Cache misses (C/C++)                      257
Cache misses (CUBIN)                      247
Cache misses (CUDA)                       288
Cache misses (CUDA (Device code))         288
Cache misses (PTX)                        288
Cache hits rate                          2.91 %
Cache hits rate (C/C++)                  0.00 %
Cache hits rate (CUBIN)                 14.24 %
Cache hits rate (CUDA)                   0.00 %
Cache hits rate (CUDA (Device code))     0.00 %
Cache hits rate (PTX)                    0.00 %
Cache read errors                           0
Cache write errors                          0
Cache errors                                0
Non-cacheable compilations                288
Non-cacheable calls                         0
Cache location                       Local disk: "/tmp/gqc-wb97x/R/build-589b5c1/sccache"
Cache size                                854 MiB
Max cache size                             10 GiB
```

### Original legacy audit

`FileNotFoundError: missing packaged stationary CUDA artifact for libxc_262154_rks`

The original audit receipt and stderr are in `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/build-589b5c1/build-receipts`. Replacement acceptance covers the linked WB97X stationary profile.

Acceptance item C verified the two unmodified test files against `git show 7f27810b9:<path>`. It used the baseline selectors, pytest flags, `GENERATIVEQC_LIBXC_RANGE_FORCE_CUDA=1` and the same notebook Slurm collection gate. The receipt retains all outcomes and full transcripts.

## H100 windows


| Step | UTC start | UTC end | Node | Seconds | Exit |
| --- | --- | --- | --- | --- | --- |
| goal-round-1-build | 2026-12-04T00:47:01Z | 2026-12-04T01:42:33Z | qb-prod-gpu013 | 3332 | 0 |
| goal-round-1-acceptance | 2026-12-04T01:43:09Z | 2026-12-04T01:43:45Z | qb-prod-gpu013 | 36 | 0 |
| goal-round-1-smoke | 2026-12-04T01:44:03Z | 2026-12-04T01:47:33Z | qb-prod-gpu013 | 210 | 0 |
| goal-round-1-stack | 2026-12-04T01:48:09Z | 2026-12-04T01:48:35Z | qb-prod-gpu013 | 26 | 0 |
| goal-round-1-repaired-frame | 2026-12-04T01:49:07Z | 2026-12-04T01:49:17Z | qb-prod-gpu013 | 10 | 0 |
| goal-round-1-l3 | 2026-12-04T01:49:57Z | 2026-12-04T05:08:31Z | qb-prod-gpu013 | 11914 | 0 |
| goal-round-1-l5 | 2026-12-04T05:08:45Z | 2026-12-04T06:49:01Z | qb-prod-gpu013 | 6016 | 0 |
| goal-round-1-route-replay | 2026-12-04T06:50:06Z | 2026-12-04T06:59:56Z | qb-prod-gpu013 | 590 | 0 |

## Smoke and stack diagnostic

Smoke gate **PASS**. Each row uses the production calls. Source: `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/build-589b5c1/goal-round-1/smoke-report.json`, with the raw record path for each arm.


| Level | Arm | Exit | Sampled | Energy | Forces | G1 | QC | Energy returned, forces missing | Force errors without returned energy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | gqc-df | 0 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| 3 | gpu4pyscf-df | 0 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| 3 | gqc-direct | 0 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| 3 | gpu4pyscf-direct | 0 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| 5 | gqc-df | 0 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| 5 | gpu4pyscf-df | 0 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| 5 | gqc-direct | 0 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |
| 5 | gpu4pyscf-direct | 0 | 3 | 3 | 3 | 3 | 3 | 0 | 0 |

Per-call memory comes from the raw endpoint records. A blank process field means the PID did not yield a process-memory observation. Device-wide usage is shown alongside it.


| Level | Arm | Structure ID | Role | Process MiB | Device used MiB | QC |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | gqc-df | t1x:C2H2N4/rxn0834:0 | production | 718 | 727 | yes |
| 3 | gqc-df | t1x:C2H2N4/rxn0834:9 | production | 718 | 727 | yes |
| 3 | gqc-df | t1x:C2H2N4/rxn0834:31 | production | 718 | 727 | yes |
| 3 | gqc-df | t1x:C2H2N4/rxn0834:0 | repeat-first | 718 | 727 | yes |
| 3 | gpu4pyscf-df | t1x:C2H2N4/rxn0834:0 | production | 1064 | 1201 | yes |
| 3 | gpu4pyscf-df | t1x:C2H2N4/rxn0834:9 | production | 1028 | 1165 | yes |
| 3 | gpu4pyscf-df | t1x:C2H2N4/rxn0834:31 | production | 1050 | 1187 | yes |
| 3 | gpu4pyscf-df | t1x:C2H2N4/rxn0834:0 | repeat-first | 1058 | 1195 | yes |
| 3 | gqc-direct | t1x:C2H2N4/rxn0834:0 | production | 626 | 635 | yes |
| 3 | gqc-direct | t1x:C2H2N4/rxn0834:9 | production | 626 | 635 | yes |
| 3 | gqc-direct | t1x:C2H2N4/rxn0834:31 | production | 626 | 635 | yes |
| 3 | gqc-direct | t1x:C2H2N4/rxn0834:0 | repeat-first | 626 | 635 | yes |
| 3 | gpu4pyscf-direct | t1x:C2H2N4/rxn0834:0 | production | 2348 | 2485 | yes |
| 3 | gpu4pyscf-direct | t1x:C2H2N4/rxn0834:9 | production | 2348 | 2485 | yes |
| 3 | gpu4pyscf-direct | t1x:C2H2N4/rxn0834:31 | production | 2348 | 2485 | yes |
| 3 | gpu4pyscf-direct | t1x:C2H2N4/rxn0834:0 | repeat-first | 2348 | 2485 | yes |
| 5 | gqc-df | t1x:C2H2N4/rxn0834:0 | production | 718 | 727 | yes |
| 5 | gqc-df | t1x:C2H2N4/rxn0834:9 | production | 718 | 727 | yes |
| 5 | gqc-df | t1x:C2H2N4/rxn0834:31 | production | 718 | 727 | yes |
| 5 | gqc-df | t1x:C2H2N4/rxn0834:0 | repeat-first | 718 | 727 | yes |
| 5 | gpu4pyscf-df | t1x:C2H2N4/rxn0834:0 | production | 1042 | 1179 | yes |
| 5 | gpu4pyscf-df | t1x:C2H2N4/rxn0834:9 | production | 1054 | 1191 | yes |
| 5 | gpu4pyscf-df | t1x:C2H2N4/rxn0834:31 | production | 1054 | 1191 | yes |
| 5 | gpu4pyscf-df | t1x:C2H2N4/rxn0834:0 | repeat-first | 1070 | 1207 | yes |
| 5 | gqc-direct | t1x:C2H2N4/rxn0834:0 | production | 628 | 637 | yes |
| 5 | gqc-direct | t1x:C2H2N4/rxn0834:9 | production | 628 | 637 | yes |
| 5 | gqc-direct | t1x:C2H2N4/rxn0834:31 | production | 628 | 637 | yes |
| 5 | gqc-direct | t1x:C2H2N4/rxn0834:0 | repeat-first | 628 | 637 | yes |
| 5 | gpu4pyscf-direct | t1x:C2H2N4/rxn0834:0 | production | 2378 | 2515 | yes |
| 5 | gpu4pyscf-direct | t1x:C2H2N4/rxn0834:9 | production | 2378 | 2515 | yes |
| 5 | gpu4pyscf-direct | t1x:C2H2N4/rxn0834:31 | production | 2378 | 2515 | yes |
| 5 | gpu4pyscf-direct | t1x:C2H2N4/rxn0834:0 | repeat-first | 2378 | 2515 | yes |

At L3, gqc-direct reported a CUDA stack limit of 1136 bytes and process memory 626–626 MiB after the sampled calls (`/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/build-589b5c1/goal-round-1/stack/stack.jsonl`).

At L3, gqc-df reported a CUDA stack limit of 1664 bytes and process memory 718–718 MiB after the sampled calls (`/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/build-589b5c1/goal-round-1/stack/stack.jsonl`).


| Arm | Structure ID | Role | CUDA status | CUDA stack bytes | Process MiB | Device used MiB |
| --- | --- | --- | --- | --- | --- | --- |
| gqc-direct | t1x:C2H2N4/rxn0834:0 | production | 0 | 1136 | 626 | 635 |
| gqc-direct | t1x:C2H2N4/rxn0834:9 | production | 0 | 1136 | 626 | 635 |
| gqc-direct | t1x:C2H2N4/rxn0834:31 | production | 0 | 1136 | 626 | 635 |
| gqc-direct | t1x:C2H2N4/rxn0834:0 | repeat-first | 0 | 1136 | 626 | 635 |
| gqc-df | t1x:C2H2N4/rxn0834:0 | production | 0 | 1664 | 718 | 727 |
| gqc-df | t1x:C2H2N4/rxn0834:9 | production | 0 | 1664 | 718 | 727 |
| gqc-df | t1x:C2H2N4/rxn0834:31 | production | 0 | 1664 | 718 | 727 |
| gqc-df | t1x:C2H2N4/rxn0834:0 | repeat-first | 0 | 1664 | 718 | 727 |

### Repaired frame


| Structure | Properties | Native LR | Converged | Energy (Eh) | Iterations | Fock builds | Process MiB | Stack bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| t1x:C6H12O/rxn5941:1941 | E+F | exact | yes | -310.917941928024 | 12 | 12 | 600 | 1136 |

The L3 diagnostic returned finite analytic forces. Net force max `8.87346e-14` Eh/Bohr and net torque max `0.000474322` Eh. Source `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/build-589b5c1/goal-round-1/repaired-frame.json`.

The timed run used frozen script snapshot `b43d35d060208b7fed4277afaf926a8d910fe794` verified against `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/work-wb97x-589b5c1/SHA256SUMS`, GPU4PySCF 1.9.3, one math thread, cold per-arm caches and the same accepted native library for both levels.

## Tune

Step UTC and exit sources are `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/runs/retune-wb97x-589b5c1/<step>.{started,finished,exit}`.


| Step | UTC start | UTC end | Seconds | Exit |
| --- | --- | --- | --- | --- |
| l3 | 2026-12-04T01:49:58Z | 2026-12-04T05:08:31Z | 11913 | 0 |
| l5 | 2026-12-04T05:08:46Z | 2026-12-04T06:49:01Z | 6015 | 0 |
| protocol-default | 2026-12-04T04:29:46Z | 2026-12-04T05:08:31Z | 2325 | 0 |
| protocol-gpu4pyscf-df-tight | 2026-12-04T03:20:24Z | 2026-12-04T03:26:22Z | 358 | 0 |
| protocol-gpu4pyscf-direct-tight | 2026-12-04T03:29:35Z | 2026-12-04T04:09:54Z | 2419 | 0 |
| protocol-gqc-df-tight | 2026-12-04T03:26:22Z | 2026-12-04T03:29:35Z | 193 | 0 |
| protocol-gqc-direct-tight | 2026-12-04T04:09:54Z | 2026-12-04T04:29:46Z | 1192 | 0 |
| tune-l3 | 2026-12-04T01:49:58Z | 2026-12-04T03:20:24Z | 5426 | 0 |
| tune-l5 | 2026-12-04T05:08:46Z | 2026-12-04T06:49:01Z | 6015 | 0 |

### L3

Arm times and chains: `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/analysis/retune-wb97x-589b5c1/tune-l3-analysis.json`. Bin-weighted estimates and paired 95% percentile intervals: `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/analysis/retune-wb97x-589b5c1/tune-l3-estimate.json`.


| Arm | Sampled / returned / G1 / QC | End-to-end s | Steady p50 s | Weighted s/attempt | Steady labels/H100-h | G1 | G2 | Frozen G3 | Frozen G4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gqc-df | 275 / 275 / 275 / 275 | 297.5 | 0.7627 | 0.7925 | 4543 | 275 | 275 | 275 | 275 |
| gpu4pyscf-df | 275 / 275 / 275 / 275 | 528.4 | 0.875 | 0.8892 | 4049 | 275 | 275 | 275 | 275 |
| gqc-direct | 275 / 275 / 275 / 275 | 1790 | 6.197 | 6.294 | 571.9 | 275 | 275 | 275 | 275 |
| gpu4pyscf-direct | 275 / 275 / 275 / 275 | 2570 | 7.945 | 7.978 | 451.2 | 275 | 275 | 275 | 275 |


| Ratio | Estimate | 95% CI low | 95% CI high |
| --- | --- | --- | --- |
| gqc-df labels per GPU hour divided by gpu4pyscf-df | 1.122 | 1.071 | 1.179 |
| gpu4pyscf-df dataset GPU hours divided by gqc-df | 1.127 | 1.076 | 1.183 |
| gqc-direct labels per GPU hour divided by gpu4pyscf-direct | 1.267 | 1.178 | 1.374 |
| gpu4pyscf-direct dataset GPU hours divided by gqc-direct | 1.269 | 1.179 | 1.376 |

Frozen G3 limit 1e-08 Eh/Bohr and G4 limit 0.002 Eh. The maximum net torque was 0.00095115 Eh. Sources: `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/work-wb97x-589b5c1/stream/gates-measure-wb97x-l3-589b5c1.json` and `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/work-wb97x-589b5c1/stream/caps-measure-wb97x-l3-589b5c1.json`.


| J/K | Energy cap (Eh) | Force-component cap (Eh/Bohr) | Exceedance IDs |
| --- | --- | --- | --- |
| df | 4e-08 | 5e-05 | None |
| direct | 5e-09 | 5e-05 | None |

Published labels and paired arm comparisons: `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/analysis/retune-wb97x-589b5c1/label-deltas-l3.json`. Per-stream offsets, RMS/max, matched IDs and coverage are in that file. Label input: `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/inputs/t1x-v3/labels.json`.


| Cohort | Comparison | N | Stream offset range (Eh) | Energy RMS (Eh) | Energy max (Eh) | Force RMS (Eh/Bohr) | Force max (Eh/Bohr) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| protocol-95 | Label − gqc-df | 95 | -0.0002683 to -0.0001182 | 2.912e-05 | 0.0001033 | 7.522e-05 | 0.0004021 |
| protocol-95 | Label − gpu4pyscf-df | 95 | -0.0002683 to -0.0001182 | 2.912e-05 | 0.0001033 | 7.524e-05 | 0.0004021 |
| protocol-95 | Label − gqc-direct | 95 | -0.0003213 to -0.000182 | 3.245e-05 | 0.0001047 | 7.924e-05 | 0.0003976 |
| protocol-95 | Label − gpu4pyscf-direct | 95 | -0.0003213 to -0.000182 | 3.245e-05 | 0.0001047 | 7.926e-05 | 0.0003977 |
| protocol-95 | gqc-df minus gpu4pyscf-df | 95 | -5.208e-09 to +2.625e-10 | 9.939e-10 | 5.033e-09 | 1.108e-06 | 2.084e-05 |
| protocol-95 | gqc-direct minus gpu4pyscf-direct | 95 | -1.035e-10 to +4.918e-11 | 2.783e-10 | 2.193e-09 | 1.109e-06 | 2.083e-05 |
| protocol-95 | gqc-direct minus gqc-df | 95 | +3.9e-05 to +0.0001335 | 6.433e-06 | 1.949e-05 | 1.257e-05 | 5.481e-05 |
| protocol-95 | gpu4pyscf-direct minus gpu4pyscf-df | 95 | +3.899e-05 to +0.0001335 | 6.433e-06 | 1.949e-05 | 1.257e-05 | 5.481e-05 |
| tune-production | Label − gqc-df | 275 | -0.0002788 to -0.000111 | 3.159e-05 | 9.479e-05 | 7.5e-05 | 0.0004074 |
| tune-production | Label − gpu4pyscf-df | 275 | -0.0002788 to -0.000111 | 3.159e-05 | 9.478e-05 | 7.498e-05 | 0.0004084 |
| tune-production | Label − gqc-direct | 275 | -0.0003348 to -0.0002007 | 3.477e-05 | 0.0001066 | 7.907e-05 | 0.0004151 |
| tune-production | Label − gpu4pyscf-direct | 275 | -0.0003348 to -0.0002007 | 3.476e-05 | 0.0001066 | 7.906e-05 | 0.000416 |
| tune-production | gqc-df minus gpu4pyscf-df | 275 | -5.061e-09 to +1.802e-10 | 1.399e-09 | 1.627e-08 | 9.478e-07 | 2.084e-05 |
| tune-production | gqc-direct minus gpu4pyscf-direct | 275 | -1.252e-10 to +3.902e-11 | 1.775e-10 | 2.248e-09 | 9.512e-07 | 2.083e-05 |
| tune-production | gqc-direct minus gqc-df | 275 | +4.028e-05 to +0.0001344 | 6.859e-06 | 2.041e-05 | 1.252e-05 | 5.525e-05 |
| tune-production | gpu4pyscf-direct minus gpu4pyscf-df | 275 | +4.028e-05 to +0.0001344 | 6.86e-06 | 2.041e-05 | 1.252e-05 | 5.525e-05 |

### L5

Arm times and chains: `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/analysis/retune-wb97x-589b5c1/tune-l5-analysis.json`. Bin-weighted estimates and paired 95% percentile intervals: `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/analysis/retune-wb97x-589b5c1/tune-l5-estimate.json`.


| Arm | Sampled / returned / G1 / QC | End-to-end s | Steady p50 s | Weighted s/attempt | Steady labels/H100-h | G1 | G2 | Frozen G3 | Frozen G4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gqc-df | 275 / 275 / 275 / 275 | 426.9 | 1.224 | 1.26 | 2857 | 275 | 275 | 275 | 275 |
| gpu4pyscf-df | 275 / 275 / 275 / 275 | 672.3 | 1.381 | 1.4 | 2571 | 275 | 275 | 275 | 275 |
| gqc-direct | 275 / 275 / 275 / 275 | 1968 | 6.813 | 6.95 | 518 | 275 | 275 | 275 | 275 |
| gpu4pyscf-direct | 275 / 275 / 275 / 275 | 2688 | 8.317 | 8.351 | 431.1 | 275 | 275 | 275 | 275 |


| Ratio | Estimate | 95% CI low | 95% CI high |
| --- | --- | --- | --- |
| gqc-df labels per GPU hour divided by gpu4pyscf-df | 1.111 | 1.081 | 1.143 |
| gpu4pyscf-df dataset GPU hours divided by gqc-df | 1.115 | 1.085 | 1.146 |
| gqc-direct labels per GPU hour divided by gpu4pyscf-direct | 1.202 | 1.113 | 1.306 |
| gpu4pyscf-direct dataset GPU hours divided by gqc-direct | 1.203 | 1.115 | 1.308 |

Frozen G3 limit 1e-08 Eh/Bohr and G4 limit 0.0004 Eh. The maximum net torque was 0.000177238 Eh. Sources: `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/work-wb97x-589b5c1/stream/gates-measure-wb97x-l5-589b5c1.json` and `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/work-wb97x-589b5c1/stream/caps-measure-wb97x-l5-589b5c1.json`.


| J/K | Energy cap (Eh) | Force-component cap (Eh/Bohr) | Exceedance IDs |
| --- | --- | --- | --- |
| df | 4e-08 | 5e-05 | None |
| direct | 5e-09 | 5e-05 | None |

Published labels and paired arm comparisons: `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/analysis/retune-wb97x-589b5c1/label-deltas-l5.json`. Per-stream offsets, RMS/max, matched IDs and coverage are in that file. Label input: `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/inputs/t1x-v3/labels.json`.


| Cohort | Comparison | N | Stream offset range (Eh) | Energy RMS (Eh) | Energy max (Eh) | Force RMS (Eh/Bohr) | Force max (Eh/Bohr) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| protocol-95 | Label − gqc-df | 95 | -0.0002706 to -0.0001244 | 3.217e-05 | 8.985e-05 | 8.503e-05 | 0.0006624 |
| protocol-95 | Label − gpu4pyscf-df | 95 | -0.0002706 to -0.0001244 | 3.217e-05 | 8.985e-05 | 8.504e-05 | 0.0006628 |
| protocol-95 | Label − gqc-direct | 95 | -0.0003235 to -0.0001876 | 3.566e-05 | 9.128e-05 | 8.866e-05 | 0.0006526 |
| protocol-95 | Label − gpu4pyscf-direct | 95 | -0.0003235 to -0.0001876 | 3.566e-05 | 9.128e-05 | 8.867e-05 | 0.0006529 |
| protocol-95 | gqc-df minus gpu4pyscf-df | 95 | -5.208e-09 to +2.615e-10 | 1.002e-09 | 5.032e-09 | 1.074e-06 | 2.081e-05 |
| protocol-95 | gqc-direct minus gpu4pyscf-direct | 95 | -3.01e-10 to +5.348e-11 | 3.013e-10 | 1.919e-09 | 1.082e-06 | 2.08e-05 |
| protocol-95 | gqc-direct minus gqc-df | 95 | +3.9e-05 to +0.0001335 | 6.431e-06 | 1.949e-05 | 1.257e-05 | 5.482e-05 |
| protocol-95 | gpu4pyscf-direct minus gpu4pyscf-df | 95 | +3.899e-05 to +0.0001335 | 6.432e-06 | 1.949e-05 | 1.257e-05 | 5.481e-05 |
| tune-production | Label − gqc-df | 275 | -0.0002809 to -0.0001207 | 3.408e-05 | 0.0001008 | 8.58e-05 | 0.000815 |
| tune-production | Label − gpu4pyscf-df | 275 | -0.0002809 to -0.0001207 | 3.408e-05 | 0.0001008 | 8.578e-05 | 0.0008152 |
| tune-production | Label − gqc-direct | 275 | -0.0003443 to -0.0002027 | 3.704e-05 | 0.0001053 | 8.95e-05 | 0.0007939 |
| tune-production | Label − gpu4pyscf-direct | 275 | -0.0003443 to -0.0002027 | 3.704e-05 | 0.0001053 | 8.948e-05 | 0.0007941 |
| tune-production | gqc-df minus gpu4pyscf-df | 275 | -5.061e-09 to +1.801e-10 | 1.402e-09 | 1.628e-08 | 9.334e-07 | 2.081e-05 |
| tune-production | gqc-direct minus gpu4pyscf-direct | 275 | -1.207e-10 to +3.904e-11 | 1.981e-10 | 2.16e-09 | 9.305e-07 | 2.08e-05 |
| tune-production | gqc-direct minus gqc-df | 275 | +4.028e-05 to +0.0001344 | 6.859e-06 | 2.041e-05 | 1.252e-05 | 5.529e-05 |
| tune-production | gpu4pyscf-direct minus gpu4pyscf-df | 275 | +4.028e-05 to +0.0001344 | 6.859e-06 | 2.041e-05 | 1.252e-05 | 5.529e-05 |

### L3 convergence comparison

Default and tight arm coverage and paired deltas are from `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/analysis/retune-wb97x-589b5c1/resid-*.json`.


| Source | Compared arm | Compared G1 | Tight reference | Reference G1 | Paired G1 | Energy max (Eh) | Force max (Eh/Bohr) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| resid-default-vs-g4p-df-tight.json | gpu4pyscf-df | 95 | gpu4pyscf-df | 93 | 93 | 1.232e-09 | 1.077e-05 |
| resid-default-vs-g4p-df-tight.json | gqc-df | 95 | gpu4pyscf-df | 93 | 93 | 1.023e-08 | 1.644e-05 |
| resid-default-vs-g4p-direct-tight.json | gpu4pyscf-direct | 95 | gpu4pyscf-direct | 68 | 68 | 1.265e-09 | 7.09e-06 |
| resid-default-vs-g4p-direct-tight.json | gqc-direct | 95 | gpu4pyscf-direct | 68 | 68 | 1.769e-09 | 1.663e-05 |
| resid-gqc-df-tight-vs-g4p-df-tight.json | gqc-df | 95 | gpu4pyscf-df | 93 | 93 | 1.025e-08 | 1.503e-08 |
| resid-gqc-direct-tight-vs-g4p-direct-tight.json | gqc-direct | 95 | gpu4pyscf-direct | 68 | 68 | 2.417e-10 | 1.587e-08 |

Refusal incidence and exact error records are from `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/analysis/retune-wb97x-589b5c1/tune-outcomes.json`. Counts below use production structures, with the L3 protocol passes shown by step.


| Step | Arm | Attempts | Energy returned, forces missing | Force errors without returned energy |
| --- | --- | --- | --- | --- |
| protocol-default | gqc-df | 95 | None | None |
| protocol-default | gpu4pyscf-df | 95 | None | None |
| protocol-default | gqc-direct | 95 | None | None |
| protocol-default | gpu4pyscf-direct | 95 | None | None |
| protocol-gpu4pyscf-df-tight | gpu4pyscf-df | 95 | None | None |
| protocol-gpu4pyscf-direct-tight | gpu4pyscf-direct | 95 | None | None |
| protocol-gqc-df-tight | gqc-df | 95 | None | None |
| protocol-gqc-direct-tight | gqc-direct | 95 | None | None |
| tune-l3 | gqc-df | 275 | None | None |
| tune-l3 | gpu4pyscf-df | 275 | None | None |
| tune-l3 | gqc-direct | 275 | None | None |
| tune-l3 | gpu4pyscf-direct | 275 | None | None |
| tune-l5 | gqc-df | 275 | None | None |
| tune-l5 | gpu4pyscf-df | 275 | None | None |
| tune-l5 | gqc-direct | 275 | None | None |
| tune-l5 | gpu4pyscf-direct | 275 | None | None |

### Prior GPU4PySCF 1.9.0 protocol subset

Spherical d, published Transition1x ωB97X labels and the prior 95-structure comparison from `protocol/records-v1/g4p-all-analysis.json` and `PROTOCOL-wb97x-draft.md`.


| Cohort | Comparison | N | Stream offset range (Eh) | Energy RMS (Eh) | Energy max (Eh) | Force RMS (Eh/Bohr) | Force max (Eh/Bohr) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| protocol-95 | Label − Exact J/K, L3 | 95 | -0.0003213 to -0.000182 | 3.245e-05 | 0.0001047 | 7.927e-05 | 0.0003977 |
| protocol-95 | Label − Fitted J/K, L3 | 95 | -0.0002683 to -0.0001182 | 2.912e-05 | 0.0001033 | 7.526e-05 | 0.0004021 |
| protocol-95 | Label − Exact J/K, L5 | 95 | -0.0003235 to -0.0001876 | 3.566e-05 | 9.128e-05 | 8.869e-05 | 0.0006526 |

### Exact long-range routes and frozen agreement

At L3, the separate tune replay covers all 275 timed production IDs. The timed worker does not expose the native route. The E+F route sidecar is keyed by ID and role, with max replay differences 1.13687e-13 Eh and 4.01013e-13 Eh/Bohr. Exact LR observations were `t1x:C6H12O/rxn5941:1941` (production). Source `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/build-589b5c1/goal-round-1/routes-l3.jsonl`.

At L5, the separate tune replay covers all 275 timed production IDs. The timed worker does not expose the native route. The E+F route sidecar is keyed by ID and role, with max replay differences 1.7053e-13 Eh and 1.1342e-12 Eh/Bohr. Exact LR observations were `t1x:C6H12O/rxn5941:1941` (production). Source `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/build-589b5c1/goal-round-1/routes-l5.jsonl`.


| Grid | J/K | Max abs ΔE (Eh) | Frozen E cap (Eh) | Max abs ΔF (Eh/Bohr) | Frozen F cap (Eh/Bohr) | E exceedance IDs | F exceedance IDs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L3 | df | 1.687e-08 | 4e-08 | 2.084e-05 | 5e-05 | None | None |
| L3 | direct | 2.244e-09 | 5e-09 | 2.083e-05 | 5e-05 | None | None |
| L5 | df | 1.687e-08 | 4e-08 | 2.081e-05 | 5e-05 | None | None |
| L5 | direct | 2.22e-09 | 5e-09 | 2.08e-05 | 5e-05 | None | None |

See `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/analysis/retune-wb97x-589b5c1/frozen-sha256.txt` for the four thresholds published under `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/work-wb97x-589b5c1/stream`.

## Output transfers


| Phase | Files archived | Tarball bytes | SHA-256 | Receipt |
| --- | --- | --- | --- | --- |
| l3 | 465 | 2030545 | 707c227d039ee5c159d4f16cffd966d2c1c11146a11dc6cfe14d333cbcbe3ea6 | /inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/build-589b5c1/goal-round-1/l3-attempt-1-outputs.json |
| l5 | 3104 | 6049092 | 58aca3c9385b59b38847c41de4476ce5522d07fdd21ba1fd5cd7e1abb7eb8997 | /inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/build-589b5c1/goal-round-1/l5-attempt-1-outputs.json |
| smoke | 514 | 841472 | d8a9e559d4166f93034d17ca5286ac06ca2cff7a62507980dc793675b0af9d5a | /inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/build-589b5c1/goal-round-1/smoke-attempt-1-outputs.json |
| stack | 15 | 10989 | 19fc1504f51bf47566a1ba057dbd671e737d012f13a78534eab3327353d78f0e | /inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/build-589b5c1/goal-round-1/stack-attempt-1-outputs.json |
