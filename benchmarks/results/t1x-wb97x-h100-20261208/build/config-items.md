# Build F configuration

Build F is GenerativeQC `5f8269e5c630855e07bde02e06caedecb14d4ffb`. The options below are the configure step of
[build.json](build.json), with local paths reduced to the tool name (`<path>/`).

```text
-DCMAKE_BUILD_TYPE=Release
-DCMAKE_CXX_COMPILER=<path>/g++-12
-DCMAKE_CUDA_COMPILER=<path>/nvcc
-DCMAKE_CUDA_HOST_COMPILER=<path>/g++-12
-DCMAKE_CXX_COMPILER_LAUNCHER=<path>/sccache
-DCMAKE_CUDA_COMPILER_LAUNCHER=<path>/sccache
-DPython3_EXECUTABLE=<path>/python
-DOpenBLAS_DIR=<path>/openblas
-DGENERATIVEQC_CPU_LINALG_PROVIDER=openblas
-DCMAKE_CUDA_ARCHITECTURES=90
-DGENERATIVEQC_CUDA_ARCHITECTURES=90
-DGENERATIVEQC_ENABLE_CUDA=ON
-DGENERATIVEQC_ENABLE_AOT_SHELLS=ON
-DGENERATIVEQC_AOT_PROFILE=portable_cuda
-DGENERATIVEQC_ENABLE_STATIONARY_FORCE_AOT=ON
-DGENERATIVEQC_ENABLE_NATIVE_STATIONARY_CUDA=ON
-DGENERATIVEQC_ENABLE_AUTOMATIC_XC_CUDA_AOT=ON
-DGENERATIVEQC_AUTOMATIC_XC_CUDA_FUNCTIONALS=WB97X
-DGENERATIVEQC_STATIONARY_AOT_PROFILES=b3lyp_rks;wb97mv_rks;libxc_262154_rks
-DGENERATIVEQC_ENABLE_STATIONARY_CPU_FORCE_AOT=OFF
-DGENERATIVEQC_BUILD_TESTS=OFF
-DGENERATIVEQC_BUILD_CLI=OFF
-DGENERATIVEQC_CUDA_DIRECT_DEVICE_LINK=ON
-DGENERATIVEQC_CUDA_COMPILE_JOBS=4
-DGENERATIVEQC_AOT_COMPILE_JOBS=4
-DGENERATIVEQC_AOT_SHARDS=8
```

## Differences from the ωB97M-V build `bb066df` (`../../t1x-wb97mv-h100-20261203/build/build.json`)

- added: `-DGENERATIVEQC_ENABLE_AUTOMATIC_XC_CUDA_AOT=ON`
- added: `-DGENERATIVEQC_AUTOMATIC_XC_CUDA_FUNCTIONALS=WB97X`
- changed: `-DGENERATIVEQC_STATIONARY_AOT_PROFILES=b3lyp_rks;wb97mv_rks` → `-DGENERATIVEQC_STATIONARY_AOT_PROFILES=b3lyp_rks;wb97mv_rks;libxc_262154_rks`

Defaults of these options at revision `5f8269e5c` (read from the source, not measured):
- `GENERATIVEQC_ENABLE_AUTOMATIC_XC_CUDA_AOT` defaults to `ON` when CUDA is enabled (`CMakeLists.txt`, lines 367–368).
- `GENERATIVEQC_AUTOMATIC_XC_CUDA_FUNCTIONALS` defaults to empty, which selects the full automatic catalog (`CMakeLists.txt`, lines 44–45). Build F selects `WB97X` only.
- `GENERATIVEQC_STATIONARY_AOT_PROFILES` defaults to `auto` (`cmake/GenerativeQCStationaryProfiles.cmake`, line 9). Build F gives an explicit list.

## Ahead-of-time artifacts

The AOT audit ([aot-audit.json](aot-audit.json)) returned `PASS` for `sm_90`:

| Profile | Functional code | Where | Driver PTX JIT required |
| --- | --- | --- | --- |
| `b3lyp_rks` | 3 | stationary force library | false |
| `wb97mv_rks` | 4 | stationary force library | false |
| `b3lyp_rks_spd` | 3 | stationary force library | false |
| `wb97mv_rks_spd` | 4 | stationary force library | false |
| `libxc_262154_rks` | 262154 | native library (`library_sha256`) | false |

The campaign's build protocol ([PROTOCOL-wb97x-build.md](../protocol/PROTOCOL-wb97x-build.md)) names `libxc_262154_rks` as the ωB97X force profile.
