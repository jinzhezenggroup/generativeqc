# Build and campaign configuration

The compiler definitions below come from the configure step in [build.json](build.json).

```text
-DCMAKE_BUILD_TYPE=Release
-DCMAKE_CXX_COMPILER=/usr/bin/g++-12
-DCMAKE_CUDA_COMPILER=/opt/generativeqc-reuse/cuda-12.9/bin/nvcc
-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12
-DCMAKE_CXX_COMPILER_LAUNCHER=${R}/../h100-portability/20261027-fd06/env/bin/sccache
-DCMAKE_CUDA_COMPILER_LAUNCHER=${R}/../h100-portability/20261027-fd06/env/bin/sccache
-DPython3_EXECUTABLE=${R}/../h100-portability/20261027-fd06/env/bin/python
-DOpenBLAS_DIR=${R}/../h100-portability/20261027-fd06/env/lib/python3.11/site-packages/scipy_openblas32/lib/cmake/openblas
-DGENERATIVEQC_CPU_LINALG_PROVIDER=openblas
-DCMAKE_CUDA_ARCHITECTURES=90
-DGENERATIVEQC_CUDA_ARCHITECTURES=90
-DGENERATIVEQC_ENABLE_CUDA=ON
-DGENERATIVEQC_ENABLE_AOT_SHELLS=ON
-DGENERATIVEQC_AOT_PROFILE=portable_cuda
-DGENERATIVEQC_ENABLE_STATIONARY_FORCE_AOT=ON
-DGENERATIVEQC_ENABLE_NATIVE_STATIONARY_CUDA=ON
-DGENERATIVEQC_STATIONARY_AOT_PROFILES=b3lyp_rks;wb97mv_rks
-DGENERATIVEQC_ENABLE_STATIONARY_CPU_FORCE_AOT=OFF
-DGENERATIVEQC_BUILD_TESTS=OFF
-DGENERATIVEQC_BUILD_CLI=OFF
-DGENERATIVEQC_CUDA_DIRECT_DEVICE_LINK=ON
-DGENERATIVEQC_CUDA_COMPILE_JOBS=4
-DGENERATIVEQC_AOT_COMPILE_JOBS=4
-DGENERATIVEQC_AOT_SHARDS=8
```

Native library SHA-256 is `cfc4cf2d1459cc0a00b15001880bdbea67d842d4e0943b21fcc5cd57bb195480`. Native source identity is `637e0dc09e25fa4dee121c55f02381a7250c9881e659ef9a9bec5aec21a57f21`. The stationary-force AOT audit returned `PASS`.

The GPU4PySCF site is `${R}/g4p-latest-20261202/site`. The [campaign configuration](campaign-config.json) records the engine-specific interpreters and environment. The relative paths use the original campaign root `${R}`.
