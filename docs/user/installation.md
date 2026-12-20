# Installation

## Prebuilt packages

For CPU-only installations from PyPI (prebuilt wheels cover Linux `x86_64`,
Linux `aarch64`, macOS Apple Silicon `arm64`, and Windows `amd64`):

```bash
pip install generativeqc
```

PyPI distributes lightweight CPU-only wheels (`X.Y.Z`, `< 100 MiB`, without
NVIDIA CUDA runtime dependencies). On Linux and macOS the wheel also ships the
native `generativeqc` C++ CLI; on Windows `pip install generativeqc` provides
the full Python API plus `generativeqc-serve`, `generativeqc-tune`, and
`generativeqc-cuda`.

### PyPI installation with CUDA (`generativeqc[cuda]`)

To install the lightweight PyPI wheel together with the Linux CUDA 12.9
user-space runtime providers (`nvidia-*-cu12`):

```bash
pip install "generativeqc[cuda]"
generativeqc-cuda status
```

When `device="cuda"` is requested on a CPU-only wheel installation (and
`GENERATIVEQC_LIBRARY` is unset), GenerativeQC detects your visible NVIDIA GPU
architecture (honoring `CUDA_VISIBLE_DEVICES`) and resolves a verified
single-architecture CUDA backend (`sm_80`, `sm_90`, or `sm_120`) in order:

1. Explicit `GENERATIVEQC_CUDA_BACKEND_DIR` directory.
2. Installed `generativeqc.cuda_backends` Python entry-point plugins.
3. Verified per-user cache (`~/.cache/generativeqc/cuda-backends/<version>/cu129-<arch>/`).
4. Optional verified auto-fetch from GitHub Releases with automatic
   fastest-mirror selection across direct GitHub Releases and GitHub release
   mirrors (`ghfast.top`, `gh-proxy.com`, or custom `GENERATIVEQC_CUDA_MIRRORS`),
   disabled on offline/HPC nodes by setting `GENERATIVEQC_CUDA_AUTO_FETCH=0`.

You can pre-populate or manage the cache explicitly with `generativeqc-cuda`:

```bash
# Auto-detect GPU architecture and install the default energy/forces backend
generativeqc-cuda install

# Opt in to the prebuilt slim CUDA Hessian AOT backend (max-angular=2 / aux-angular=3;
# covers s/p/d basis sets such as def2-SVP on CHNO/S/P/halogens across sm_80/sm_90/sm_120)
generativeqc-cuda install --variant hessian-slim
# Shorthand:
generativeqc-cuda install --hessian

# Offline / cluster installation from a local manifest or archive
generativeqc-cuda install --arch sm_120 --manifest /path/to/cuda-backends-manifest.json
generativeqc-cuda install --arch sm_120 --variant hessian-slim --manifest /path/to/cuda-backends-manifest.json

# Clear cached backends
generativeqc-cuda clear-cache
```

#### Opt-in slim CUDA Hessian AOT backend (`hessian-slim`)

Default CUDA wheels and `standard` single-architecture backends disable
build-time CUDA Hessian AOT leaves (`GENERATIVEQC_ENABLE_HESSIAN_AOT_LEAVES=OFF`)
to keep energy/force-only installations lean. For analytic CUDA DFT Hessians
and Hessian-vector products without building from source, install the opt-in
`hessian-slim` variant for `sm_80`, `sm_90`, or `sm_120`. It packages the
factorized `GENERATIVEQC_HESSIAN_AOT_PROFILE=slim` closure (`max-angular=2`,
`max-auxiliary-angular=3`, full-range and `erf` density fitting, with
`GENERATIVEQC_COMPRESS_COLD_CUDA_FATBINS=ON`), covering `s/p/d` orbital basis
sets such as `def2-SVP` on organic CHNO/S/P/halogen systems across core
functionals (`PBE0`, `B3LYP`, `wB97M-V`, etc.).

- On a `generativeqc[cuda]` PyPI installation, once a verified `hessian-slim`
  backend is cached under `~/.cache/generativeqc/cuda-backends/<version>/cu129-<arch>-hessian-slim/`,
  `device="cuda"` selects it automatically.
- Set `GENERATIVEQC_CUDA_BACKEND_VARIANT=hessian-slim` to require (and
  auto-fetch when allowed) the `hessian-slim` backend—including overriding a
  bundled monolithic CUDA wheel that lacks linked CUDA Hessian AOT—or set
  `GENERATIVEQC_CUDA_BACKEND_VARIANT=standard` to force the lean backend.
- Run `generativeqc-cuda status` to verify that the active backend reports
  `hessian_aot=v2/slim`.

### Monolithic CUDA wheels from GitHub Releases

For Linux x86_64 CUDA 12.9 wheels (`X.Y.Z+cu129`, multi-architecture
`sm_80`/`sm_90`/`sm_120` + `compute_80` PTX) and the standalone C++ CUDA CLI
archive, download the release assets from
[GitHub Releases](https://github.com/jinzhezenggroup/generativeqc/releases)
and verify their `.sha256` / `SHA256SUMS` checksums:

```bash
pip install https://github.com/jinzhezenggroup/generativeqc/releases/download/v0.1.0/generativeqc-0.1.0%2Bcu129-py3-none-manylinux_2_28_x86_64.whl
```

The CUDA wheel declares the required `nvidia-*-cu12` runtime packages as Linux
dependencies rather than bundling CUDA DSOs inside the wheel. When the bundled
`libgenerativeqc.so` already embeds CUDA device images, `device="cuda"` loads
it directly with zero extra lookup or network activity. Maintainers can also
generate a static PEP 503 Simple Repository index with
`tools/generate_pep503_index.py` and package single-architecture backend
archives with `tools/package_cuda_backend.py`.

## Building from source

Source builds require CMake 3.24+, a C++20 compiler, and Python 3.10+. CUDA
builds also require NVCC from a supported toolkit. To run on CUDA, install
a compatible NVIDIA driver and CUDA runtime libraries. The
[developer build guide](../developer/build.md#requirements) records the
toolchain used for production builds.

## Get the source

Clone the repository and create a virtual environment from the checkout root:

```bash
git clone https://github.com/jinzhezenggroup/generativeqc.git
cd generativeqc
python -m venv .venv
source .venv/bin/activate
```

If you already have a checkout, start from its root. The activation example
uses a POSIX shell.

## Choose a build

For a CPU-only Python installation:

```bash
GENERATIVEQC_ENABLE_CUDA=OFF python -m pip install .
```

For a CUDA installation, point `CUDACXX` to NVCC and select the compute
capability of the target GPU. This example targets Ada (8.9):

```bash
CUDACXX=/path/to/cuda/bin/nvcc \
GENERATIVEQC_CUDA_ARCHITECTURES=89 \
python -m pip install .
```

Use `80` for A100, `90` for H100, or `120` for RTX 5090. For CMake presets,
AOT profiles and multi-architecture builds, see
[CUDA build profiles](../developer/build.md#cuda-build-profiles).

For relocated CUDA runtimes, set `CUDA_HOME`, `CUDA_PATH`, or `CUDAToolkit_ROOT`
to the toolkit prefix, or supply library directories through `LD_LIBRARY_PATH`.
Provider discovery also checks the active Python environment's `lib` directory
and NVIDIA's separately installed Python packages.

## Optional Python extras

Install optional extras from `pyproject.toml` when you need them, for example
`python -m pip install '.[stability,torch]'`:

| Extra | Installs | Use case |
| --- | --- | --- |
| `cuda` | `nvidia-cublas-cu12`, `nvidia-cusolver-cu12`, `nvidia-cusparse-cu12`, `nvidia-cuda-runtime-cu12`, `nvidia-nvjitlink-cu12` (Linux x86_64/aarch64) | Pair the PyPI wheel with a verified single-architecture CUDA backend (`generativeqc-cuda`) |
| `stability` | `scipy>=1.10` | Wavefunction stability analysis |
| `torch` | `torch>=2` | Differentiable PyTorch integration (`generativeqc.torch`) |
| `autotune` | `pyscf>=2.8` | Independent reference oracle for `generativeqc-tune` |
| `cuda-hessian` | `cupy-cuda12x>=13.6,<14` | Low-level CUDA Hessian development owner (not required for public native-AOT CUDA Hessians or the native CLI) |
| `test` | `pytest`, `pytest-cov`, `pytest-xdist`, `matplotlib`, `defusedxml`, `cibuildwheel` | Repository test suite |
| `reference-test` | `scipy`, `pyscf==2.14.0`, `mpmath`, `threadpoolctl`, `array-api-strict` | Independent scientific oracle comparisons |

## Native CLI prerequisites

Building the native C++ CLI (`GENERATIVEQC_BUILD_CLI=ON`, enabled by default in
Python wheels and native CLI presets) requires `nlohmann-json` 3.7+, OpenSSL
Crypto, and `libarchive` (on Debian/Ubuntu: `nlohmann-json3-dev`, `libssl-dev`,
`libarchive-dev`; on macOS with Homebrew: `nlohmann-json`, `openssl@3`,
`libarchive`). Wheel builds resolve `nlohmann_json` via PEP 517 build
requirements, while system OpenSSL Crypto and `libarchive` development headers
must be available.

## Verify the installation

Linux and macOS Python installations provide the native `generativeqc`
executable alongside the `generativeqc-cuda` backend manager and
`generativeqc-tune` console entry point for
[local CUDA autotuning](local_autotuning.md). Check that the installed CLI can
load its method registry:

```bash
generativeqc methods
generativeqc-cuda status
generativeqc-tune --help
```

Windows CPU wheels ship the Python API (`GENERATIVEQC_BUILD_CLI=OFF`, without
the native `generativeqc` CLI executable) together with `generativeqc-cuda` and
`generativeqc-tune`. On Windows (or any platform), verify the Python package
directly:

```bash
python -c "import generativeqc; print(len(generativeqc.methods()))"
generativeqc-cuda status
generativeqc-tune --help
```

Run the [quick start](quickstart.md) with the installed backend to check energy
and force evaluation. For a Python-free installation, see the
[standalone CLI guide](native_cli.md) and [native SDK guide](native_cpp.md).
