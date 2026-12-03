# Transition1x ωB97X build, smoke and tune

Replacement build acceptance, smoke, the stack diagnostic and both tune
levels passed their execution gates. GQC DF returned 274 of 275 production
labels at each level. The same geometry failed force admission in both runs.
The CPU timing, convergence and label analyses completed. The strict freeze
exited 2 and published zero gate or cap files. The threshold calculations
below are provisional. Job submissions were zero.

The qz root `R` is `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201`. The dedicated notebook was `gqc-dft-t1x-wb97x-1203`.

## Source and build

`git fetch origin master` resolved `7f27810b9c08e23a198e4f23d63168b587846641` at 2026-12-03T10:32:52Z. Source tree `b91ff52fbe1bb1a46213dc0a17e8329642cd79aa`. Archive SHA-256 `9855d119df5edb04a3c73c301a5a7893387be93eb1bb36dc6f2b899130aa73bf`. See `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/build-7f27810/source.json`.

Compilation receipt **BUILD_PASS_SCIENCE_NOT_RUN**. Original legacy audit **FAILED: aot-audit failed**. Device `NVIDIA H100 80GB HBM3, GPU-7bacc79c-fbc4-a0fe-1c84-c5fc3f79c3f7, 9.0, 595.58.03, 700.00 W`. See `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/build-7f27810/build-receipts/build.json`.

- `library_sha256` = `02fd5e4b73eefa0cb0a12e94a837984bf415c7fbdd1c4ca6d0ae6fc030ade45e`
- `native_source_identity` = `153fe305acf819ed7fa6ce0a0b844abd66ec7ff2c944bc6e92e3613a6e57fd8b`
- Compiler commands are in `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/build-7f27810/build-receipts/compiler-commands.txt`.

| Build stage | Status | Exit | Seconds |
| --- | --- | --- | --- |
| cache-before | PASS | 0 | 0.008066 |
| configure | PASS | 0 | 8.228 |
| build | PASS | 0 | 2817 |
| aot-audit | FAIL | 1 | 0.9657 |
| cache-after | PASS | 0 | 0.008392 |

### Replacement build acceptance

Acceptance **PASS** from `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/build-7f27810/build-receipts/build-acceptance.json`. The original audit and build receipt are retained. See the [acceptance receipt](build-7f27810/build-acceptance.json).

- Legacy A, **PASS**, audited `b3lyp_rks` and `wb97mv_rks` with required sm90 cubins (`/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/build-7f27810/build-receipts/aot-legacy-acceptance.json`).
- Native B, **PASS**, verified the linked `libxc_262154_rks` binding and stationary and automatic-XC sm90 ELF entries (`/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/build-7f27810/build-receipts/acceptance-B.log`).
- accept-df, **PASS**. Window and log are recorded in the acceptance receipt.
- accept-range, **PASS**. Window and log are recorded in the acceptance receipt.
  - Slurm-gated skips `test_native_range_cuda_force_matches_reconverged_energy[wb97x-rks-0-False]`, `test_native_range_cuda_force_matches_reconverged_energy[wb97x-uks-1-False]`, `test_native_range_cuda_force_matches_reconverged_energy[libxc-rks:HYB_GGA_XC_WB97-0-False]`, `test_native_range_cuda_force_matches_reconverged_energy[libxc-uks:HYB_GGA_XC_LC_QTP-1-False]`, `test_native_range_cuda_force_matches_reconverged_energy[libxc-rks:HYB_GGA_XC_WB97X_V-0-True]`, `test_native_range_cuda_force_matches_reconverged_energy[libxc-uks:MGGA_XC_B97M_V-1-True]`.
- accept-capability, **PASS**. Window and log are recorded in the acceptance receipt.

Acceptance item C used the unmodified repository test files. The notebook copies
matched SHA-256 from `git show 7f27810b9:<path>` for both
`tests/python/test_wb97x_df_cuda_forces.py` and
`tests/python/test_libxc_range_cuda.py`. The receipt records the hashes,
`GENERATIVEQC_LIBXC_RANGE_FORCE_CUDA=1`, the exact pytest flags and node
selectors, and the notebook collection plugin that marked the six Slurm-only
cases skipped. The original full transcripts are retained for
[DF](build-7f27810/accept-df-attempt-1.out) and
[Direct range](build-7f27810/accept-range-attempt-1.out). No `-k` or `-m` filter was used.

### Configure comparison with bb066df

The ωB97X and ωB97M-V results come from two differently configured builds.
The ωB97X build selects WB97X only for static automatic XC and uses automatic
CUDA parameter sharing. The build revision and explicit stationary profile
list also differ.

| Item | bb066df | ωB97X build |
| --- | --- | --- |
| Explicit stationary force AOT profiles | `b3lyp_rks;wb97mv_rks` | `b3lyp_rks;wb97mv_rks;libxc_262154_rks` |
| `GENERATIVEQC_ENABLE_AUTOMATIC_XC_CUDA_AOT` | Omitted and defaulted to OFF | Explicit ON. Default ON when the effective CUDA backend is enabled, OFF otherwise. |
| `GENERATIVEQC_AUTOMATIC_XC_CUDA_FUNCTIONALS` | Omitted, no catalog built | Explicit `WB97X`. Empty defaults to the full catalog when enabled. |
| `GENERATIVEQC_SHARE_AUTOMATIC_XC_CUDA_PARAMETERS` | Effective default OFF | Effective default ON with CUDA and automatic AOT enabled. |
| AOT audit | Legacy audit PASS for `b3lyp_rks` and `wb97mv_rks` | Legacy audit PASS for `b3lyp_rks` and `wb97mv_rks`. `libxc_262154_rks` is a native-registry profile outside the legacy bundle by design, accepted by B and C in `build-acceptance.json`. [#3512](https://github.com/jinzhezenggroup/generativeqc/issues/3512) tracks the audit's missing coverage of native-only `libxc_*` profiles. |
| CMake `-S` | Shared source | `/tmp/gqc-wb97x/R/build-7f27810/source` |
| CMake `-B` | Shared build | `/tmp/gqc-wb97x/R/build-7f27810/build` |
| Compiler cache storage | Existing shared sccache | New, initially empty local `/tmp/gqc-wb97x/R/build-7f27810/sccache`, using sccache 0.16.0 and a private local socket |
| Remaining explicit CMake settings | Release/Ninja, g++-12, CUDA 12.9, sm90, OpenBLAS, portable_cuda, CUDA/AOT each limited to four jobs, eight shards, both launchers pinned to sccache | Same arguments as bb066df. The receipt records the full argv. |

The GenerativeQC switches were verified against the pinned source's CMake declarations. The CUDA-dependent options are in `CMakeLists.txt` and the stationary profile selection is in `cmake/GenerativeQCStationaryProfiles.cmake`.

The original legacy audit failure is preserved in `build.json`. The campaign verifier reads the derived `build-accepted.json`, backed by `build-acceptance.json` and the unchanged raw receipt SHA-256.

`/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/build-7f27810/build-receipts/cache-before.log`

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
Cache location                  Local disk: "/tmp/gqc-wb97x/R/build-7f27810/sccache"
Max cache size                       10 GiB
```

`/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/build-7f27810/build-receipts/cache-after.log`

```text
Compile requests                          538
Compile requests executed                1682
Cache hits                                 41
Cache hits (CUBIN)                         41
Cache misses                             1355
Cache misses (C/C++)                      252
Cache misses (CUBIN)                      245
Cache misses (CUDA)                       286
Cache misses (CUDA (Device code))         286
Cache misses (PTX)                        286
Cache hits rate                          2.94 %
Cache hits rate (C/C++)                  0.00 %
Cache hits rate (CUBIN)                 14.34 %
Cache hits rate (CUDA)                   0.00 %
Cache hits rate (CUDA (Device code))     0.00 %
Cache hits rate (PTX)                    0.00 %
Cache read errors                           0
Cache write errors                          0
Cache errors                                0
Non-cacheable compilations                286
Non-cacheable calls                         0
Cache location                       Local disk: "/tmp/gqc-wb97x/R/build-7f27810/sccache"
Cache size                                836 MiB
Max cache size                             10 GiB
```

### Original audit failure and recovery

The initial audit command exited 1. Its full argv and stderr are in
`R/build-7f27810/build-receipts/build.json` and `aot-audit.log`.

```sh
/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/h100-portability/20261027-fd06/env/bin/python \
  /tmp/gqc-wb97x/R/build-7f27810/source/tools/audit_stationary_aot_package.py \
  --directory /tmp/gqc-wb97x/R/build-7f27810/build \
  --architecture sm_90 \
  --native-library /tmp/gqc-wb97x/R/build-7f27810/build/libgenerativeqc.so \
  --require-native-cubin \
  --output /tmp/gqc-wb97x/R/build-7f27810/build-receipts/aot-audit.json \
  --profile b3lyp_rks --profile wb97mv_rks --profile libxc_262154_rks
```

```text
FileNotFoundError: missing packaged stationary CUDA artifact for libxc_262154_rks
```

At the pinned revision, `cmake/GenerativeQCCuda.cmake:417–423` filters
`^libxc_` out of the legacy Python bundle. That bundle's manifest targets
use the filtered list at lines 707–751. The audit loads a legacy manifest
for each requested profile through `tools/audit_stationary_aot_package.py:131–148`.
The read-only build inventory shows the generated native registry entry
`native_stationary_profile_libxc_262154_rks()` and the absence of both
legacy WB97X manifests. The error comes from applying the legacy manifest
audit to a profile generated for the native registry. The replacement device tests qualified the existing binary.
The inventory is in `R/wb97x-20261203/build-inventory.txt`.

The native binary was reused for the replacement acceptance. The raw
`build.json` SHA-256 remains
`b7ec9930abe30a0dbcc067bc575a2cec72606d0d2836dff79eab916a96fafa6f`
and its original audit field remains `FAILED: aot-audit failed`.
The legacy auditor checked both s/p and s/p/d manifests. The native CLI
checker requires a monolithic CLI, so the equivalent shared-library
checks followed the generated WB97X registry entry into the shared
geometry-force binding and the `0x4000a` point provider. Defined host
symbols were checked with `nm --demangle --defined-only`. The SHA-matched
local copy was checked with `cuobjdump --gpu-architecture sm_90 --list-elf`
and `--dump-elf-symbols`. The two real-GPU force tests passed, and the DF
and Direct capability probes both listed `energy` and `forces` for
spherical 6-31G(d). Six range-force cases were Slurm-gated skips, recorded
in the JUnit log. The campaign generator uses the build-generated config.
The WB97X verifier uses `build-accepted.json` and verifies its acceptance
reference, raw receipt hash, library hash and native source identity.
All replacement records are under `R/build-7f27810/build-receipts/`.

The initial `df -Pk /tmp` probe reported 2,360,595,156 KiB available.
At build start it reported 2,360,595,000 KiB available and 727,542,287
free inodes. The continuation preflight reported 2,356,736,832 KiB
available on the same local overlay. The first two reads are recorded
in the coordinator report and `R/wb97x-20261203/build-attempt-1.out`.

## H100 windows

| Step | UTC start | UTC end | Node | Seconds | Exit |
| --- | --- | --- | --- | --- | --- |
| notebook-start | 2026-12-03T10:30:17Z | 2026-12-03T10:30:17Z | qb-prod-gpu114 | 0 | — |
| build | 2026-12-03T10:35:28Z | 2026-12-03T11:23:21Z | qb-prod-gpu114 | 2873 | 1 |
| accept-df | 2026-12-03T11:33:54Z | 2026-12-03T11:34:04Z | qb-prod-gpu114 | 10 | 0 |
| accept-range | 2026-12-03T11:34:43Z | 2026-12-03T11:34:58Z | qb-prod-gpu114 | 15 | 0 |
| accept-capability | 2026-12-03T11:36:50Z | 2026-12-03T11:36:55Z | qb-prod-gpu114 | 5 | 0 |
| smoke | 2026-12-03T11:37:24Z | 2026-12-03T11:40:57Z | qb-prod-gpu114 | 213 | 0 |
| stack | 2026-12-03T11:41:40Z | 2026-12-03T11:42:06Z | qb-prod-gpu114 | 26 | 0 |
| l3 | 2026-12-03T11:43:54Z | 2026-12-03T14:54:51Z | qb-prod-gpu114 | 11457 | 0 |
| l5 | 2026-12-03T14:55:24Z | 2026-12-03T16:38:31Z | qb-prod-gpu114 | 6187 | 0 |

Total recorded H100 allocation during the steps was **20786 s (5.7739 card-h)**. See `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/wb97x-20261203/windows.txt`. The stack window contains only diagnostic calls.

## Smoke and stack diagnostic

The stream was `C2H2N4/rxn0834` from `t1x-v3-short`. All four arms used
one thread, default controls, fresh caches and the requested XC grid
level. The smoke gate passed all three production structures in every
arm and level.

Smoke gate **PASS**. Each row uses the production calls. See `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/wb97x-20261203/smoke-attempt-1-report.json`, with the raw record path for each arm.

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
| 3 | gqc-direct | t1x:C2H2N4/rxn0834:0 | production | 19606 | 19615 | yes |
| 3 | gqc-direct | t1x:C2H2N4/rxn0834:9 | production | 19606 | 19615 | yes |
| 3 | gqc-direct | t1x:C2H2N4/rxn0834:31 | production | 19606 | 19615 | yes |
| 3 | gqc-direct | t1x:C2H2N4/rxn0834:0 | repeat-first | 19606 | 19615 | yes |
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
| 5 | gqc-direct | t1x:C2H2N4/rxn0834:0 | production | 19606 | 19615 | yes |
| 5 | gqc-direct | t1x:C2H2N4/rxn0834:9 | production | 19606 | 19615 | yes |
| 5 | gqc-direct | t1x:C2H2N4/rxn0834:31 | production | 19606 | 19615 | yes |
| 5 | gqc-direct | t1x:C2H2N4/rxn0834:0 | repeat-first | 19606 | 19615 | yes |
| 5 | gpu4pyscf-direct | t1x:C2H2N4/rxn0834:0 | production | 2378 | 2515 | yes |
| 5 | gpu4pyscf-direct | t1x:C2H2N4/rxn0834:9 | production | 2378 | 2515 | yes |
| 5 | gpu4pyscf-direct | t1x:C2H2N4/rxn0834:31 | production | 2378 | 2515 | yes |
| 5 | gpu4pyscf-direct | t1x:C2H2N4/rxn0834:0 | repeat-first | 2378 | 2515 | yes |

At L3, GQC Direct recorded a **74,800-byte CUDA stack limit and 19,606 MiB of process memory after each sampled call** (`/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/wb97x-20261203/stack-attempt-1/stack.jsonl`).

At L3, GQC DF recorded a 1,664-byte stack limit and 718 MiB of process memory after each sampled call (`/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/wb97x-20261203/stack-attempt-1/stack.jsonl`).

| Arm | Structure ID | Role | CUDA status | CUDA stack bytes | Process MiB | Device used MiB |
| --- | --- | --- | --- | --- | --- | --- |
| gqc-direct | t1x:C2H2N4/rxn0834:0 | production | 0 | 74800 | 19606 | 19615 |
| gqc-direct | t1x:C2H2N4/rxn0834:9 | production | 0 | 74800 | 19606 | 19615 |
| gqc-direct | t1x:C2H2N4/rxn0834:31 | production | 0 | 74800 | 19606 | 19615 |
| gqc-direct | t1x:C2H2N4/rxn0834:0 | repeat-first | 0 | 74800 | 19606 | 19615 |
| gqc-df | t1x:C2H2N4/rxn0834:0 | production | 0 | 1664 | 718 | 727 |
| gqc-df | t1x:C2H2N4/rxn0834:9 | production | 0 | 1664 | 718 | 727 |
| gqc-df | t1x:C2H2N4/rxn0834:31 | production | 0 | 1664 | 718 | 727 |
| gqc-df | t1x:C2H2N4/rxn0834:0 | repeat-first | 0 | 1664 | 718 | 727 |

## Tune

The worker executed the pinned `run_h100_retune_v2.sh` at L3 and L5 on
`qb-prod-gpu114`. The setup verified every file in the locally staged
`b43d35d060208b7fed4277afaf926a8d910fe794` script snapshot. The per-file
hashes are in `R/work-wb97x-7f27810/SHA256SUMS`. The five-file diff
against `work-v8` is in `R/wb97x-20261203/work-v8.diff`. The tune gates
are method-agnostic and byte-identical to the baseline. Both levels used
GPU4PySCF 1.9.3 and the same accepted native library.

Step UTC and exit sources are `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/runs/retune-wb97x-7f27810/<step>.{started,finished,exit}`.

| Step | UTC start | UTC end | Seconds | Exit |
| --- | --- | --- | --- | --- |
| l3 | 2026-12-03T11:43:54Z | 2026-12-03T14:54:51Z | 11457 | 0 |
| l5 | 2026-12-03T14:55:24Z | 2026-12-03T16:38:31Z | 6187 | 0 |
| protocol-default | 2026-12-03T14:17:10Z | 2026-12-03T14:54:51Z | 2261 | 0 |
| protocol-gpu4pyscf-df-tight | 2026-12-03T13:11:14Z | 2026-12-03T13:16:53Z | 339 | 0 |
| protocol-gpu4pyscf-direct-tight | 2026-12-03T13:20:23Z | 2026-12-03T13:57:24Z | 2221 | 0 |
| protocol-gqc-df-tight | 2026-12-03T13:16:53Z | 2026-12-03T13:20:23Z | 210 | 0 |
| protocol-gqc-direct-tight | 2026-12-03T13:57:24Z | 2026-12-03T14:17:10Z | 1186 | 0 |
| tune-l3 | 2026-12-03T11:43:54Z | 2026-12-03T13:11:14Z | 5240 | 0 |
| tune-l5 | 2026-12-03T14:55:24Z | 2026-12-03T16:38:31Z | 6187 | 0 |

### L3

Arm times and chains are in `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/analysis/retune-wb97x-7f27810/tune-l3-analysis.json`. Bin-weighted estimates and paired 95% percentile intervals are in `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/analysis/retune-wb97x-7f27810/tune-l3-estimate.json`.

| Arm | Sampled / returned / G1 / QC | End-to-end s | Steady p50 s | Weighted s/attempt | Steady labels/H100-h | G1 | G2 | G3 at draft limit | Frozen G4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gqc-df | 275 / 274 / 274 / 274 | 308 | 0.857 | 0.8719 | 4121 | 274 | 274 | 274 | — |
| gpu4pyscf-df | 275 / 275 / 275 / 275 | 499.1 | 0.8478 | 0.8618 | 4177 | 275 | 275 | 275 | — |
| gqc-direct | 275 / 275 / 275 / 275 | 1773 | 6.118 | 6.246 | 576.4 | 275 | 275 | 275 | — |
| gpu4pyscf-direct | 275 / 275 / 275 / 275 | 2431 | 7.439 | 7.584 | 474.7 | 275 | 275 | 275 | — |

| Ratio | Estimate | 95% CI low | 95% CI high |
| --- | --- | --- | --- |
| gqc-df labels per GPU hour divided by gpu4pyscf-df | 0.9866 | 0.9506 | 1.026 |
| gpu4pyscf-df dataset GPU hours divided by gqc-df | 0.9927 | 0.9575 | 1.031 |
| gqc-direct labels per GPU hour divided by gpu4pyscf-direct | 1.214 | 1.121 | 1.325 |
| gpu4pyscf-direct dataset GPU hours divided by gqc-direct | 1.216 | 1.122 | 1.327 |

The freeze published no thresholds. On available L3 observations, candidate G3 is 1e-08 Eh/Bohr and G4 is 0.002 Eh. The maximum net torque was 0.000951152 Eh. These calculations are recorded in `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/analysis/retune-wb97x-7f27810/tune-l3-provisional-thresholds.json`.

| Arm | Sampled | G3 satisfied | Candidate G4 satisfied | Unavailable torque IDs |
| --- | --- | --- | --- | --- |
| gqc-df | 275 | 274 | 274 | t1x:C6H12O/rxn5941:1941 |
| gqc-direct | 275 | 275 | 275 | None |
| gpu4pyscf-df | 275 | 275 | 275 | None |
| gpu4pyscf-direct | 275 | 275 | 275 | None |

| J/K | Finite pairs | Candidate energy cap (Eh) | Candidate force cap (Eh/Bohr) | Unavailable pair IDs | Exceedance IDs |
| --- | --- | --- | --- | --- | --- |
| df | 274 | 3e-08 | 5e-05 | t1x:C6H12O/rxn5941:1941 | None |
| direct | 275 | 5e-09 | 5e-05 | None | None |

- L3 gqc-df G3 nonpasses include `t1x:C6H12O/rxn5941:1941`
Published labels and paired arm comparisons are in `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/analysis/retune-wb97x-7f27810/label-deltas-l3.json`. Per-stream offsets, RMS/max, matched IDs and coverage are in that file. The label input is `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/inputs/t1x-v3/labels.json`.

| Cohort | Comparison | N | Stream offset range (Eh) | Energy RMS (Eh) | Energy max (Eh) | Force RMS (Eh/Bohr) | Force max (Eh/Bohr) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| protocol-95 | Label − gqc-df | 95 | -0.0002683 to -0.0001182 | 2.912e-05 | 0.0001033 | 7.522e-05 | 0.0004021 |
| protocol-95 | Label − gpu4pyscf-df | 95 | -0.0002683 to -0.0001182 | 2.912e-05 | 0.0001033 | 7.524e-05 | 0.0004021 |
| protocol-95 | Label − gqc-direct | 95 | -0.0003213 to -0.000182 | 3.245e-05 | 0.0001047 | 7.924e-05 | 0.0003976 |
| protocol-95 | Label − gpu4pyscf-direct | 95 | -0.0003213 to -0.000182 | 3.245e-05 | 0.0001047 | 7.925e-05 | 0.0003977 |
| protocol-95 | gqc-df minus gpu4pyscf-df | 95 | -5.208e-09 to +2.624e-10 | 9.939e-10 | 5.033e-09 | 1.108e-06 | 2.084e-05 |
| protocol-95 | gqc-direct minus gpu4pyscf-direct | 95 | -1.187e-10 to +4.903e-11 | 2.716e-10 | 2.124e-09 | 1.115e-06 | 2.083e-05 |
| protocol-95 | gqc-direct minus gqc-df | 95 | +3.9e-05 to +0.0001335 | 6.433e-06 | 1.949e-05 | 1.257e-05 | 5.481e-05 |
| protocol-95 | gpu4pyscf-direct minus gpu4pyscf-df | 95 | +3.899e-05 to +0.0001335 | 6.433e-06 | 1.949e-05 | 1.257e-05 | 5.481e-05 |
| tune-production | Label − gqc-df | 274 | -0.0002788 to -0.0001119 | 3.162e-05 | 9.479e-05 | 7.507e-05 | 0.0004074 |
| tune-production | Label − gpu4pyscf-df | 275 | -0.0002788 to -0.000111 | 3.159e-05 | 9.478e-05 | 7.498e-05 | 0.0004084 |
| tune-production | Label − gqc-direct | 275 | -0.0003348 to -0.0002007 | 3.477e-05 | 0.0001066 | 7.907e-05 | 0.0004151 |
| tune-production | Label − gpu4pyscf-direct | 275 | -0.0003348 to -0.0002007 | 3.476e-05 | 0.0001066 | 7.906e-05 | 0.000416 |
| tune-production | gqc-df minus gpu4pyscf-df | 274 | -5.061e-09 to +1.803e-10 | 9.77e-10 | 6.209e-09 | 9.501e-07 | 2.084e-05 |
| tune-production | gqc-direct minus gpu4pyscf-direct | 275 | -1.252e-10 to +3.922e-11 | 1.775e-10 | 2.247e-09 | 9.512e-07 | 2.083e-05 |
| tune-production | gqc-direct minus gqc-df | 274 | +4.028e-05 to +0.0001344 | 6.866e-06 | 2.041e-05 | 1.252e-05 | 5.525e-05 |
| tune-production | gpu4pyscf-direct minus gpu4pyscf-df | 275 | +4.028e-05 to +0.0001344 | 6.86e-06 | 2.041e-05 | 1.252e-05 | 5.525e-05 |

### L5

Arm times and chains are in `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/analysis/retune-wb97x-7f27810/tune-l5-analysis.json`. Bin-weighted estimates and paired 95% percentile intervals are in `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/analysis/retune-wb97x-7f27810/tune-l5-estimate.json`.

| Arm | Sampled / returned / G1 / QC | End-to-end s | Steady p50 s | Weighted s/attempt | Steady labels/H100-h | G1 | G2 | G3 at draft limit | Frozen G4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gqc-df | 275 / 274 / 274 / 274 | 503.2 | 1.542 | 1.581 | 2273 | 274 | 274 | 274 | — |
| gpu4pyscf-df | 275 / 275 / 275 / 275 | 698.2 | 1.413 | 1.455 | 2474 | 275 | 275 | 275 | — |
| gqc-direct | 275 / 275 / 275 / 275 | 1956 | 6.753 | 6.905 | 521.3 | 275 | 275 | 275 | — |
| gpu4pyscf-direct | 275 / 275 / 275 / 275 | 2757 | 8.446 | 8.632 | 417 | 275 | 275 | 275 | — |

| Ratio | Estimate | 95% CI low | 95% CI high |
| --- | --- | --- | --- |
| gqc-df labels per GPU hour divided by gpu4pyscf-df | 0.919 | 0.9024 | 0.9357 |
| gpu4pyscf-df dataset GPU hours divided by gqc-df | 0.9243 | 0.9089 | 0.9403 |
| gqc-direct labels per GPU hour divided by gpu4pyscf-direct | 1.25 | 1.141 | 1.379 |
| gpu4pyscf-direct dataset GPU hours divided by gqc-direct | 1.252 | 1.143 | 1.381 |

The freeze published no thresholds. On available L5 observations, candidate G3 is 1e-08 Eh/Bohr and G4 is 0.0004 Eh. The maximum net torque was 0.000177238 Eh. These calculations are recorded in `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/analysis/retune-wb97x-7f27810/tune-l5-provisional-thresholds.json`.

| Arm | Sampled | G3 satisfied | Candidate G4 satisfied | Unavailable torque IDs |
| --- | --- | --- | --- | --- |
| gqc-df | 275 | 274 | 274 | t1x:C6H12O/rxn5941:1941 |
| gqc-direct | 275 | 275 | 275 | None |
| gpu4pyscf-df | 275 | 275 | 275 | None |
| gpu4pyscf-direct | 275 | 275 | 275 | None |

| J/K | Finite pairs | Candidate energy cap (Eh) | Candidate force cap (Eh/Bohr) | Unavailable pair IDs | Exceedance IDs |
| --- | --- | --- | --- | --- | --- |
| df | 274 | 3e-08 | 5e-05 | t1x:C6H12O/rxn5941:1941 | None |
| direct | 275 | 5e-09 | 5e-05 | None | None |

- L5 gqc-df G3 nonpasses include `t1x:C6H12O/rxn5941:1941`
Published labels and paired arm comparisons are in `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/analysis/retune-wb97x-7f27810/label-deltas-l5.json`. Per-stream offsets, RMS/max, matched IDs and coverage are in that file. The label input is `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/inputs/t1x-v3/labels.json`.

| Cohort | Comparison | N | Stream offset range (Eh) | Energy RMS (Eh) | Energy max (Eh) | Force RMS (Eh/Bohr) | Force max (Eh/Bohr) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| protocol-95 | Label − gqc-df | 95 | -0.0002706 to -0.0001244 | 3.217e-05 | 8.985e-05 | 8.503e-05 | 0.0006624 |
| protocol-95 | Label − gpu4pyscf-df | 95 | -0.0002706 to -0.0001244 | 3.217e-05 | 8.985e-05 | 8.504e-05 | 0.0006628 |
| protocol-95 | Label − gqc-direct | 95 | -0.0003235 to -0.0001876 | 3.566e-05 | 9.128e-05 | 8.866e-05 | 0.0006526 |
| protocol-95 | Label − gpu4pyscf-direct | 95 | -0.0003235 to -0.0001876 | 3.566e-05 | 9.128e-05 | 8.867e-05 | 0.0006529 |
| protocol-95 | gqc-df minus gpu4pyscf-df | 95 | -5.208e-09 to +2.617e-10 | 1.002e-09 | 5.032e-09 | 1.074e-06 | 2.081e-05 |
| protocol-95 | gqc-direct minus gpu4pyscf-direct | 95 | -3.012e-10 to +5.387e-11 | 3.014e-10 | 1.919e-09 | 1.082e-06 | 2.08e-05 |
| protocol-95 | gqc-direct minus gqc-df | 95 | +3.9e-05 to +0.0001335 | 6.431e-06 | 1.949e-05 | 1.257e-05 | 5.482e-05 |
| protocol-95 | gpu4pyscf-direct minus gpu4pyscf-df | 95 | +3.899e-05 to +0.0001335 | 6.432e-06 | 1.949e-05 | 1.257e-05 | 5.481e-05 |
| tune-production | Label − gqc-df | 274 | -0.0002809 to -0.0001222 | 3.409e-05 | 0.0001008 | 8.587e-05 | 0.000815 |
| tune-production | Label − gpu4pyscf-df | 275 | -0.0002809 to -0.0001207 | 3.408e-05 | 0.0001008 | 8.578e-05 | 0.0008152 |
| tune-production | Label − gqc-direct | 275 | -0.0003443 to -0.0002027 | 3.704e-05 | 0.0001053 | 8.95e-05 | 0.0007939 |
| tune-production | Label − gpu4pyscf-direct | 275 | -0.0003443 to -0.0002027 | 3.704e-05 | 0.0001053 | 8.948e-05 | 0.0007941 |
| tune-production | gqc-df minus gpu4pyscf-df | 274 | -5.061e-09 to +1.8e-10 | 9.812e-10 | 6.21e-09 | 9.356e-07 | 2.081e-05 |
| tune-production | gqc-direct minus gpu4pyscf-direct | 275 | -1.205e-10 to +3.928e-11 | 1.981e-10 | 2.161e-09 | 9.305e-07 | 2.08e-05 |
| tune-production | gqc-direct minus gqc-df | 274 | +4.028e-05 to +0.0001344 | 6.865e-06 | 2.041e-05 | 1.252e-05 | 5.529e-05 |
| tune-production | gpu4pyscf-direct minus gpu4pyscf-df | 275 | +4.028e-05 to +0.0001344 | 6.859e-06 | 2.041e-05 | 1.252e-05 | 5.529e-05 |

### Force admission and freeze

The GQC DF production attempt `t1x:C6H12O/rxn5941:1941` failed at both
levels with the following error.

```text
NotImplementedError: automatic CUDA forces require a packaged native stationary profile and an admitted all-electron FP64 basis/context for every item
```

The worker recorded a force-admission failure and no returned energy for
the structure at either level. Both attempts remain in the sampled
denominator and the attempted-label time. The raw records are at
`R/runs/retune-wb97x-7f27810/tune-l{3,5}/C6H12O__rxn5941--gqc-df/records.jsonl`.

The official CPU command `sh "$W/remote/freeze_v2.sh" 7f27810 wb97x`,
with `W=R/work-wb97x-7f27810`, exited 2 with the following message.

```text
freeze_thresholds.py: error: gqc-df/C6H12O/rxn5941: failed or unconverged structure t1x:C6H12O/rxn5941:1941 (production)
```

The freeze contract requires all structures to return and converge.
The unpublished candidate files in `R/analysis/retune-wb97x-7f27810`
apply the same rounding rule to available data and identify every
unavailable pair. No available pair exceeded either candidate cap.
See `freeze.log`, `tune-l{3,5}-provisional-thresholds.json` and the four
`{gates,caps}-measure-wb97x-l{3,5}-7f27810-candidate.json` files in that
analysis directory.

### L3 convergence comparison

Default and tight arm coverage and paired deltas are from `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/analysis/retune-wb97x-7f27810/resid-*.json`.

| Source | Compared arm | Compared G1 | Tight reference | Reference G1 | Paired G1 | Energy max (Eh) | Force max (Eh/Bohr) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| resid-default-vs-g4p-df-tight.json | gpu4pyscf-df | 95 | gpu4pyscf-df | 93 | 93 | 1.23e-09 | 1.077e-05 |
| resid-default-vs-g4p-df-tight.json | gqc-df | 95 | gpu4pyscf-df | 93 | 93 | 1.023e-08 | 1.644e-05 |
| resid-default-vs-g4p-direct-tight.json | gpu4pyscf-direct | 95 | gpu4pyscf-direct | 72 | 72 | 4.509e-10 | 6.922e-06 |
| resid-default-vs-g4p-direct-tight.json | gqc-direct | 95 | gpu4pyscf-direct | 72 | 72 | 5.516e-10 | 1.662e-05 |
| resid-gqc-df-tight-vs-g4p-df-tight.json | gqc-df | 95 | gpu4pyscf-df | 93 | 93 | 1.025e-08 | 1.551e-08 |
| resid-gqc-direct-tight-vs-g4p-direct-tight.json | gqc-direct | 95 | gpu4pyscf-direct | 72 | 72 | 2.411e-10 | 1.469e-08 |

Refusal incidence and exact error records are from `/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/analysis/retune-wb97x-7f27810/tune-outcomes.json`. Counts below use production structures, with the L3 protocol passes shown by step.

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
| tune-l3 | gqc-df | 275 | None | t1x:C6H12O/rxn5941:1941 |
| tune-l3 | gpu4pyscf-df | 275 | None | None |
| tune-l3 | gqc-direct | 275 | None | None |
| tune-l3 | gpu4pyscf-direct | 275 | None | None |
| tune-l5 | gqc-df | 275 | None | t1x:C6H12O/rxn5941:1941 |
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

## Output transfers

| Phase | Attempt | Local bytes | Local files | Archived files | Reduced | Tarball | Size and SHA-256 receipt |
| --- | --- | --- | --- | --- | --- | --- | --- |
| l3 | 1 | 66867391 | 9321 | 465 | yes | /inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/wb97x-20261203/l3-attempt-1-outputs.tar.gz | /inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/wb97x-20261203/l3-attempt-1-outputs.json |
| l5 | 1 | 23681070 | 3104 | 3104 | no | /inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/wb97x-20261203/l5-attempt-1-outputs.tar.gz | /inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/wb97x-20261203/l5-attempt-1-outputs.json |
| smoke | 1 | 3394088 | 514 | 514 | no | /inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/wb97x-20261203/smoke-attempt-1-outputs.tar.gz | /inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/wb97x-20261203/smoke-attempt-1-outputs.json |
| stack | 1 | 42529 | 15 | 15 | no | /inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/wb97x-20261203/stack-attempt-1-outputs.tar.gz | /inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201/wb97x-20261203/stack-attempt-1-outputs.json |
