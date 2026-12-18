# Decision: PyPI `generativeqc[cuda]` single-arch backend loader, PEP 503 wheel index, and opt-in selective cold-path CUDA fatbin compression

Status: implemented
Date: 2026-12-17

## Problem

PyPI enforces a hard 100 MiB default wheel size limit, whereas GenerativeQC's
multi-architecture CUDA 12.9 wheel (`v0.1.0+cu129`, targeting `80;90-real;120-real`
with `compute_80` PTX) is **1,159.48 MiB** compressed (**2,633.20 MiB**
uncompressed across 1,763 files). A byte-level autopsy of the published
`generativeqc-0.1.0+cu129-py3-none-manylinux_2_28_x86_64.whl` showed:

- `generativeqc/lib/libgenerativeqc.so`: **1,007.24 MiB** compressed
  (**2,370.60 MiB** uncompressed, 86.9% of wheel).
- `generativeqc/lib/libgenerativeqc_stationary_force.so`: **135.24 MiB**
  compressed (**184.08 MiB** uncompressed, 11.7% of wheel).
- All remaining 1,761 Python/header/data/CLI files combined: **16.7 MiB** (1.4%).

Inspecting a local single-arch `CMAKE_CUDA_ARCHITECTURES=120` build
(`libgenerativeqc.so.0.1.0`, 769.97 MiB uncompressed) further showed:

- `.nv_fatbin`: **558.92 MiB** (SASS + PTX device code across AOT direct J/K
  and force variants ~377 MiB, DF 3-center `df_shells`/sources/derivatives
  ~272 MiB, stationary force ~120 MiB, 4-center AOT ~59 MiB, post-HF + grid
  policy ~60 MiB; LibXC CUDA was only **1.37 MiB**).
- `__nv_relfatbin`: **148.15 MiB** (74 relocatable PTX entries retained because
  `120` included `120-virtual` PTX in addition to `120-real` cubins).
- Host `.text`: **42.99 MiB**.

Users therefore could not install GPU-enabled GenerativeQC through standard
`pip install "generativeqc[cuda]"` from PyPI, and every GPU user had to
download >1.15 GiB of multi-architecture fatbins even when running on a single
GPU architecture (for example RTX 5090 `sm_120`).

## Decision

1. **Keep the PyPI wheel lightweight CPU-only (`~36.6 MiB`) and add the
   `[project.optional-dependencies] cuda` extra**:
   - `pyproject.toml` declares `cuda = [...]` in exact sync with
     `[tool.generativeqc.packaging].cuda-dependencies` (`nvidia-cublas-cu12`,
     `nvidia-cusolver-cu12`, `nvidia-cusparse-cu12`, `nvidia-cuda-runtime-cu12`,
     `nvidia-nvjitlink-cu12` gated to Linux `x86_64`/`aarch64`).
   - Plain `pip install generativeqc` retains zero `nvidia-*` base dependencies
     and passes `tools/verify_wheel_payload.py --variant cpu --max-bytes 104857600`.
2. **Transparent, integrity-verified single-arch CUDA backend resolution
   (`python/generativeqc/cuda_backend.py`, `python/generativeqc/cuda_cli.py`)**:
   - Added `generativeqc-cuda` console script (`status`, `install`, `clear-cache`).
   - In `_native.load_library(device="cuda", device_id=...)` when
     `GENERATIVEQC_LIBRARY` is unset:
     - First inspects ELF64 section headers (`.nv_fatbin` / `__nv_relfatbin` /
       `.nvFatBinSegment`) in pure Python without `dlopen` or CUDA context
       creation (<0.05 ms). Bundled CUDA wheels and local CUDA builds short-circuit
       immediately with **zero overhead**.
     - On a CPU-only PyPI installation, resolves in strict order:
       1. `GENERATIVEQC_CUDA_BACKEND_DIR`
       2. `generativeqc.cuda_backends` Python entry-point plugins
       3. Verified XDG cache (`~/.cache/generativeqc/cuda-backends/<version>/cu129-<arch>/`)
       4. Optional multi-mirror fetch from GitHub Releases with automatic
          fastest-mirror racing across direct GitHub Releases and GitHub release
          mirrors (`ghfast.top`, `gh-proxy.com`, or custom
          `GENERATIVEQC_CUDA_MIRRORS`), keeping model hubs (Hugging Face,
          ModelScope) reserved for ML models and failing closed when
          `GENERATIVEQC_CUDA_AUTO_FETCH=0`.
     - Host GPU detection queries `libcuda.so.1` (rejecting toolkit `/stubs/`)
       or preloaded `libcudart.so.12`, always honoring `CUDA_VISIBLE_DEVICES`.
     - Every backend install verifies archive SHA-256 against
       `cuda-backends-manifest.json`, extracts under an exclusive `fcntl.flock`
       lock rejecting path traversal and symlinks, verifies every payload file's
       SHA-256 against `backend.json`, and atomically swaps via `os.replace`.
3. **Packaging and PEP 503 wheel index tooling**:
   - `tools/package_cuda_backend.py`: strips staged copies of
     `libgenerativeqc.so` and `libgenerativeqc_stationary_force.so` with
     `strip --strip-unneeded`, resynchronizes `binary_sha256` inside every
     staged `generativeqc_stationary_*.json` manifest so stationary-force AOT
     integrity checks pass verbatim, verifies ELF `.nv_fatbin` and provider-free
     `DT_NEEDED`, and emits `.tar.gz`/`.tar.zst` + `backend.json` +
     `cuda-backends-manifest.json`.
   - `tools/generate_pep503_index.py`: generates a static PEP 503 Simple
     Repository HTML index (`#sha256=...`, `data-requires-python`) pointing to
     immutable release wheel assets; wired into `.github/workflows/wheels.yml`
     as a build artifact alongside a `generativeqc-cuda` CPU-wheel smoke test.
4. **Opt-in selective cold-path CUDA fatbin compression
   (`GENERATIVEQC_COMPRESS_COLD_CUDA_FATBINS`, default `OFF`)**:
   - Compresses only cold/secondary CUDA targets and TUs (`generativeqc_hessian_aot`,
     `generativeqc_native_stationary`, `generativeqc_stationary_force` owner,
     high-angular-momentum `df_shells` with `l_a >= 3` or `l_c >= 4`, and
     post-HF CC/lambda/triples CUDA TUs) using `-Xfatbin=--compress-mode=<mode>`
     while keeping all hot SCF/DF/Direct-Fock kernels uncompressed.
   - Kept `OFF` by default to preserve zero cold-start penalty on `def2-tzvp`
     (`f`-shell DF) and keep CI `ccache` hits identical to `master`.

## Rejected alternatives

- **Enabling global `GENERATIVEQC_COMPRESS_CUDA_FATBINS=ON` by default**:
  Rejected per prior note
  `.agents/notes/implemented/performance/2026-10-28-cuda-image-storage.md`
  because compressing hot SCF/DF kernels adds first-load decompression overhead
  on cold endpoints.
- **Enabling `GENERATIVEQC_COMPRESS_COLD_CUDA_FATBINS=ON` by default**:
  Kept opt-in because real RTX 5090 measurements showed `def2-tzvp` DF-RHF
  (which touches `l_a=3` `f` shells) was `1.0238×` cold (+30 ms), slightly above
  the `1.02×` conservative cold gate, even though `def2-svp` DF-PBE-RKS,
  Direct-RHF, and DF-RI-MP2 were `0.9948×–0.9984×` cold and all warm timings
  were `0.9997×–1.0075×`.
- **Re-uploading multi-arch CUDA wheels directly to PyPI**:
  Blocked by PyPI's 100 MiB default file size limit and unnecessary when
  single-arch `120-real` `.tar.zst` archives are 5.94×–6.49× smaller.
- **Replacing AOT kernels with runtime NVRTC/NVCC JIT**:
  Rejected because runtime compilation destroys GenerativeQC's sub-second cold
  startup advantage on RTX 5090 and H100.

## Invariants

- Plain `pip install generativeqc` MUST remain CPU-only, `< 100 MiB`, with plain
  `X.Y.Z` PEP 440 versioning and zero `nvidia-*` base dependencies.
- `[project.optional-dependencies].cuda` MUST remain identical to
  `[tool.generativeqc.packaging].cuda-dependencies` (enforced by unit test).
- `load_library(device="cpu")` and `load_library(device=None)` MUST never probe
  a GPU, touch the CUDA backend cache, or perform network requests.
- `GENERATIVEQC_LIBRARY` MUST always take precedence over `cuda_backend`
  resolution.
- Bundled CUDA libraries MUST bypass backend cache/network lookup via
  sub-millisecond ELF section detection with zero performance impact.
- `libcuda.so.1` MUST only come from the host kernel driver, never toolkit
  `/stubs/` or bundled Python packages, and GPU detection MUST always honor
  `CUDA_VISIBLE_DEVICES`.
- `tools/package_cuda_backend.py` MUST update `binary_sha256` in all packaged
  `generativeqc_stationary_*.json` files after stripping
  `libgenerativeqc_stationary_force.so`.

## Evidence

### Binary & Archive Sizes (single-arch `sm_120`, `sccache 0.16.0`, CUDA 12.9.1)

| Artifact | `libgenerativeqc.so` | `libgenerativeqc_stationary_force.so` | Stripped `.tar.gz` | Stripped `.tar.zst` | Download vs `v0.1.0+cu129` wheel (`1,159.48 MiB`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Published multi-arch wheel (`80;90-real;120-real`) | 2,370.60 MiB | 184.08 MiB | 1,159.48 MiB (`.whl`) | — | 1.00× |
| Single-arch `120-real` (uncompressed) | 853.10 MiB | 51.49 MiB | 331.38 MiB | **195.15 MiB** | **3.50× / 5.94× smaller** |
| Single-arch `120-real` + `COMPRESS_COLD_CUDA_FATBINS=ON` | 699.23 MiB | 15.80 MiB | 256.28 MiB | **178.69 MiB** | **4.52× / 6.49× smaller** |
| CPU-only (`GENERATIVEQC_ENABLE_CUDA=OFF`) | 52.72 MiB | — | — | — | — |

### Real NVIDIA GeForce RTX 5090 (`sm_120`, driver `580.95.05`, Slurm `node3`, `CUDA_VISIBLE_DEVICES=0`)

Medians across 3 fresh Python subprocesses (cold) and 3 steady-state calls per
process (warm) on benzene (`C6H6`, 12 atoms):

| Workload | `sm120_real` cold / warm | `sm120_coldzstd` cold / warm | Cold / Warm ratio | `\|ΔE\|` (Ha) | `max\|ΔF\|` (Ha/Bohr) |
| --- | ---: | ---: | ---: | ---: | ---: |
| DF-RHF `def2-tzvp` (E+F, 186 AO) | 1.2834 s / 0.4885 s | 1.3140 s / 0.4884 s | 1.0238× / 0.9997× | 0.0 | 2.34e-13 |
| DF-PBE-RKS `def2-svp` (E+F, 114 AO, stationary AOT) | 1.5406 s / 0.3939 s | 1.5326 s / 0.3948 s | 0.9948× / 1.0024× | 1.99e-13 | 1.74e-12 |
| Direct-RHF `6-31g*` (E+F, 102 AO) | 1.9474 s / 0.8250 s | 1.9398 s / 0.8312 s | 0.9961× / 1.0075× | 0.0 | 2.95e-14 |
| DF-RI-MP2 `def2-svp` (E, 114 AO) | 5.2891 s / 4.5495 s | 5.2808 s / 4.5496 s | 0.9984× / 1.0000× | 0.0 | — |

### End-to-End `CPU wheel → generativeqc-cuda install → Calculator(device="cuda")`

Starting from CPU-only `build-cpu/libgenerativeqc.so` with `GENERATIVEQC_LIBRARY`
unset on RTX 5090 (`node3`):
- `generativeqc-cuda install --arch auto` detected `NVIDIA GeForce RTX 5090`
  (`sm_120`), SHA-256 verified the packaged `sm120_real` archive, and installed
  atomically into the backend cache.
- `Calculator(method="pbe-rks", basis="def2-svp", device="cuda", density_fitting="cuda")`
  and `Calculator(method="rhf", basis="def2-tzvp", device="cuda", density_fitting="cuda")`
  transparently loaded the cached CUDA backend + stripped stationary-force AOT
  DSO (`executed_backend == "cuda"`), matching direct `sm120_real` energies to
  `1.99e-13 Ha` (`pbe-rks`) and `0.0 Ha` (`rhf`).

### Compiler Cache Provenance

All local qualification builds (`build-cpu`, `build-sm120-real`,
`build-sm120-real-coldzstd`) ran through `sccache 0.16.0` (verified in
`build.ninja`, 5,587 executed requests, 694 hits, 0 errors/failures).

### Automated Unit Coverage

- `tests/python/test_cuda_backend.py`: architecture selection matrix, ELF64
  `.nv_fatbin` detection, local manifest install + cache reuse, SHA-256 tamper
  rejection, path-traversal/symlink rejection, 5-tier resolution order,
  `pyproject.toml` `cuda` extra sync, and `generativeqc-cuda` CLI.
- `tests/python/test_cuda_packaging_tools.py`: `package_cuda_backend.py`
  round-trip + stationary `binary_sha256` resync, `generate_pep503_index.py`
  HTML/anchor verification, and `GenerativeQCCudaCompression.cmake` flag tests.

## Consequences

- Users on Linux NVIDIA GPUs gain a clean PyPI-native workflow
  (`pip install "generativeqc[cuda]"` + `generativeqc-cuda`) without breaking
  the lightweight CPU-only PyPI wheel or monolithic GitHub Release CUDA wheels.
- Future release automation can publish single-arch `sm_80`/`sm_90`/`sm_120`
  `.tar.zst`/`.tar.gz` backends alongside `cuda-backends-manifest.json` on
  GitHub Releases (automatically accelerated by release mirrors with zero
  separate hub uploads), as well as host a static PEP 503 index pointing
  directly to release wheels.

## Revisit when

- If `l_a >= 3` DF shells are excluded from `GENERATIVEQC_DF_HIGH_L_SHELL_SOURCES`
  (restricting cold DF compression to `l_c >= 4` or `l_a >= 4`), re-benchmark
  `def2-tzvp` DF-RHF cold ratio to evaluate making `GENERATIVEQC_COMPRESS_COLD_CUDA_FATBINS`
  default `ON` for release backends.
- When CUDA 13.x or a new SM generation (`sm_130+`) is adopted, extend
  `SUPPORTED_BACKEND_ARCHES` and `CUDA_LOCAL_VERSION`.

## References

- `.agents/notes/implemented/performance/2026-10-28-cuda-image-storage.md`
- `.agents/notes/implemented/performance/2026-12-04-cuda-fatbin-zstd-mode-and-cli-strip.md`
- `.agents/notes/implemented/compatibility/2026-09-18-provider-free-cuda-wheels.md`
- `docs/user/installation.md`
- `python/generativeqc/cuda_backend.py`
- `python/generativeqc/cuda_cli.py`
- `tools/package_cuda_backend.py`
- `tools/generate_pep503_index.py`
