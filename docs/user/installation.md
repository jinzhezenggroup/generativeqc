# Installation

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

## Verify the installation

Check that the installed CLI can load its method registry:

```bash
generativeqc methods
```

Run the [quick start](quickstart.md) with the installed backend to check energy
and force evaluation. For a Python-free installation, see the
[standalone CLI guide](native_cli.md) and [native SDK guide](native_cpp.md).
