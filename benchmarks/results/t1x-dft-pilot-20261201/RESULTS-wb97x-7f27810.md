# Transition1x ωB97X build and audit

Ninja linked the sm90 library, but the required AOT audit exited 1. The
workflow stopped at build acceptance. Smoke, the CUDA stack diagnostic,
both tune levels, label comparisons and the gate and cap freeze have no
results for this build. Job submissions were zero.

## Source and identity

- `git fetch origin master` completed at **2026-12-03T10:32:52Z** and selected
  `7f27810b9c08e23a198e4f23d63168b587846641`. Required ancestors
  `4a988f0eb`, `fe737dc77`, `75338fa44` and `9ef9807aa` all passed.
  The source path check passed before archiving.
- Git tree `b91ff52fbe1bb1a46213dc0a17e8329642cd79aa` and archive SHA-256
  `9855d119df5edb04a3c73c301a5a7893387be93eb1bb36dc6f2b899130aa73bf`.
- The native library reported source identity
  `153fe305acf819ed7fa6ce0a0b844abd66ec7ff2c944bc6e92e3613a6e57fd8b`.
  Library SHA-256
  `02fd5e4b73eefa0cb0a12e94a837984bf415c7fbdd1c4ca6d0ae6fc030ade45e`.
  The build receipt's `BUILD_PASS_SCIENCE_NOT_RUN` field records the completed
  compilation. Its `aot_audit` field records the failed acceptance gate.

The qz root `R` is
`/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201`.
Source and library identities come from `R/build-7f27810/source.json` and
`R/build-7f27810/build-receipts/build.json`. The library, source and compiler
cache are on container-local `/tmp/gqc-wb97x/R/build-7f27810`.

## Configuration against bb066df

| Item | bb066df | 7f27810 |
| --- | --- | --- |
| Explicit stationary force profiles | `b3lyp_rks;wb97mv_rks` | `b3lyp_rks;wb97mv_rks;libxc_262154_rks` |
| Automatic Libxc CUDA AOT | Omitted, default OFF | Explicit ON, also the default when CUDA is enabled |
| Static functional selection | Omitted | Explicit `WB97X`. An empty selection with automatic AOT enabled selects the full catalog. |
| Automatic CUDA parameter sharing | Effective default OFF | Effective default ON with CUDA and automatic AOT enabled |
| AOT audit | `b3lyp_rks` and `wb97mv_rks`, PASS | Both legacy profiles plus `libxc_262154_rks`, with native sm90 cubins required. Audit exit 1 at the WB97X profile. |
| CMake `-S` | Shared source directory | `/tmp/gqc-wb97x/R/build-7f27810/source` |
| CMake `-B` | Shared build directory | `/tmp/gqc-wb97x/R/build-7f27810/build` |
| Compiler cache storage | Existing shared sccache | New empty local cache and private socket |
| Other explicit configure arguments | Release/Ninja, g++-12, CUDA 12.9, OpenBLAS, sm90, `portable_cuda`, four CUDA and four AOT compile slots, eight shards, pinned sccache 0.16.0 for C++ and CUDA | Same arguments as bb066df |

The effective CMake options and complete commands are in
`R/build-7f27810/build-receipts/cmake-effective-options.txt`,
`build.json` and `compiler-commands.txt` in the same directory. CMake and
Ninja exited 0. Ninja took **2,816.617 s** according to `build.json`.

| sccache 0.16.0 counter | Before | After |
| --- | ---: | ---: |
| Compile requests | 0 | 538 |
| Compile requests executed | 0 | 1,682 |
| Cache hits | 0 | 41 |
| Cache misses | 0 | 1,355 |
| Cache errors | 0 | 0 |
| Compilation failures | 0 | 0 |

The reported hit rate was **2.94%**, with all 41 hits in the CUBIN
counter. The cache remained on local disk and reached 836 MiB. See
`R/build-7f27810/build-receipts/cache-before.log` and `cache-after.log`.

## Audit failure

The following command exited 1. Its full argv and stderr are in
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
audit to a profile generated for the native registry. This records
packaging evidence. Runtime WB97X energies and forces remain untested.
The inventory is in `R/wb97x-20261203/build-inventory.txt`.

The inherited build task handled the audit exception, captured the
post-build cache counters and exited 0. The mandatory receipt check then
saw `aot_audit = FAILED: aot-audit failed` and exited 1. Both events are
recorded in `R/wb97x-20261203/build-attempt-1.out`. The audit aborted before
writing `aot-audit.json`. The required continuation condition is a
coordinator-approved audit of the native WB97X package.

## H100 windows and input records

| Step | Start UTC | End UTC | Node | Elapsed | Exit |
| --- | --- | --- | --- | ---: | ---: |
| Notebook start | 2026-12-03 10:30:17 | 2026-12-03 10:30:17 | `qb-prod-gpu114` | — | — |
| Build and audit | 2026-12-03 10:35:28 | 2026-12-03 11:23:21 | `qb-prod-gpu114` | 2,873 s | 1 |

Total recorded H100 time was **47m 53s (0.7981 card-h)**, all in the
build window. The initial `df -Pk /tmp` check showed **2,360,595,156 KiB**
available on overlayfs. The build's own check showed **2,360,595,000 KiB**
available and **727,542,287 free inodes**. Read
`R/wb97x-20261203/windows.txt` and `build-attempt-1.out` in the same
directory. The dedicated notebook remained running with the task worker
idle after evidence collection.

The WB97X script patch was committed locally as
`b43d35d060208b7fed4277afaf926a8d910fe794`. The checked copy is in
`R/work-wb97x-7f27810` with `SHA256SUMS` and `SCRIPT_COMMIT`. The
five-file diff against `work-v8` is in `R/wb97x-20261203/work-v8.diff`.
`gates-tune.json` is method-agnostic and byte-identical to the baseline.
The local inputs and GPU4PySCF 1.9.3 site symlinks were prepared. Campaign
configuration and the local work copy awaited build acceptance.

CPU preflight confirmed 12 streams, 275 tune production IDs and 95
protocol IDs in the existing label export `R/inputs/t1x-v3/labels.json`.
See `R/wb97x-20261203/wb97x-precheck.log`. The historical GPU4PySCF 1.9.0
comparison below is reproduced from `PROTOCOL-wb97x-draft.md` and
`protocol/records-v1/g4p-all-analysis.json`.

| Prior variant, spherical d | Energy offset per reaction (Eh) | Offset-removed energy RMS / max (Eh) | Force RMS / max (Eh/Bohr) |
| --- | --- | --- | --- |
| Exact J/K, level 3 | −3.2e-4 to −1.8e-4 | 3.2e-5 / 1.05e-4 | 7.9e-5 / 4.0e-4 |
| Fitted J/K, level 3 | −2.7e-4 to −1.2e-4 | 2.9e-5 / 1.03e-4 | 7.5e-5 / 4.0e-4 |
| Exact J/K, level 5 | −3.2e-4 to −1.9e-4 | 3.6e-5 / 9.1e-5 | 8.9e-5 / 6.5e-4 |
