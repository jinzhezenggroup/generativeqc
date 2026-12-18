<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/generativeqc-logo-dark.svg">
    <img src="assets/generativeqc-logo.svg" width="640" alt="GenerativeQC">
  </picture>
</p>

<h1 align="center">GenerativeQC</h1>

<p align="center">
  <a href="https://codecov.io/gh/jinzhezenggroup/generativeqc"><img src="https://codecov.io/gh/jinzhezenggroup/generativeqc/graph/badge.svg" alt="Codecov"></a>
</p>

GenerativeQC is a GPU-accelerated quantum chemistry program. Its
[scientific compiler](docs/developer/compiler_architecture.md) turns
declarative method definitions into specialized CPU and CUDA kernels. One
native library serves Python, C, C++, the standalone CLI, and a
[browser WebAssembly workbench](docs/user/web_workbench.md).

## Highlights

- **Analytic forces through CCSD(T)/CBS.** Compute energies and forces with HF,
  DFT, and [DF-CCSD(T)/CBS](docs/user/ccsdt_cbs.md). Selected DFT methods also
  support analytic [Hessians and Hessian-vector products](docs/user/hessians.md).
- **Custom exchange–correlation functionals.** Compile
  [semilocal expressions](docs/developer/custom_xc_expressions.md#capability-boundary)
  for self-consistent DFT and analytic forces on supported CPU and CUDA paths.
- **Reusable batches.** [Prepare a batch](docs/user/batched_hf.md) once, reuse
  calculation plans, and warm-start from compatible densities.

For 64 HF/DFT energy-and-force cases (3–96 atoms), GenerativeQC had a lower
median runtime than GPU4PySCF in every case on both GPUs, cold and warm.

| GPU | Median cold speedup | Median warm speedup |
| --- | ---: | ---: |
| NVIDIA H100 | 3.16× | 2.93× |
| NVIDIA RTX 5090 | 2.16× | 2.62× |

On the RTX 5090, the 96-atom Direct ωB97M-V case took 12.65 s warm versus
119.13 s in GPU4PySCF (**9.42× speedup**). [Benchmark details](#benchmarks).

## Install

Install the lightweight CPU wheel from PyPI (Linux `x86_64`/`aarch64`, macOS
Apple Silicon `arm64`, Windows `amd64`), or add the `cuda` extra for Linux
NVIDIA GPUs (Ampere `sm_80` or newer):

```bash
# CPU-only from PyPI
pip install generativeqc

# PyPI + Linux CUDA 12.9 runtime providers (with generativeqc-cuda backend manager)
pip install "generativeqc[cuda]"
generativeqc-cuda status
```

To build from source from the repository root, choose a CPU or CUDA build:

**CPU**

```bash
GENERATIVEQC_ENABLE_CUDA=OFF python -m pip install .
```

**CUDA** (RTX 5090 example)

```bash
CUDACXX=/path/to/cuda/bin/nvcc \
GENERATIVEQC_CUDA_ARCHITECTURES=120-real \
python -m pip install .
```

Use `90-real` for H100, `89-real` for Ada GPUs, or `80` for A100 + PTX80
portability. The [installation guide](docs/user/installation.md) covers
prebuilt CUDA wheels, `generativeqc-cuda`, prerequisites, and environment setup;
the [CMake build guide](docs/developer/build.md) covers the standalone CLI and
native SDK.

## Python quick start

Calculate the energy and analytic forces of H₂. Coordinates are in Bohr,
energy is in Hartree, and forces are in Hartree/Bohr. Use `device="cuda"`
to run the same example with a CUDA build.

```python
from generativeqc import Calculator

calc = Calculator(method="rhf", basis="sto-3g", device="cpu")
result = calc.singlepoint([
    ("H", (0.0, 0.0, -0.7)),
    ("H", (0.0, 0.0, 0.7)),
], properties=("energy", "forces"))

print(result.energy)
print(result.forces)
```

The [quick start](docs/user/quickstart.md) explains charge, spin, and property
requests.

## Benchmarks

The matrix covers eight HF/DFT methods, Direct and density-fitted execution,
and both cold and warm energy-and-force calls. Each table entry is the median
of 64 per-case speedup ratios. Each GPU used its own recorded source revision,
with three fresh processes per engine and case. Cold timings include setup;
warm timings reuse prepared state at the same geometry.

[![RTX 5090: cold and warm times for HF/DFT energies and analytic forces](assets/paper-hfdft-cold3-rtx5090.svg)](assets/paper-hfdft-cold3-rtx5090.svg)

The RTX 5090 and H100 benchmark plots ([H100 plot](assets/paper-hfdft-cold3-20261120-h100.svg))
summarize recorded cold and warm HF/DFT energy-and-force comparisons,
including cases that missed the accuracy thresholds.

## Methods

GenerativeQC includes HF, Kohn–Sham DFT, MP2, CCSD, CCSD(T), and GFN2-xTB.
Run `generativeqc methods` or browse the [method guide](docs/user/methods.md) to
pick a selector. Use `Calculator.capabilities` to check the properties available
for the chosen method, basis, and backend.

## Documentation

- [Learn quantum chemistry](docs/learn/index.md): charge, spin, basis sets, and derivatives.
- [User Guide](docs/user/index.md): installation and calculation workflows.
- [Reference](docs/reference/index.md): API signatures, units, and method catalogs.
- [Developer and maintainer guides](docs/index.md): implementation, validation, and repository workflows.

## Citation

If you use GenerativeQC in your research, please cite:

Xu, S.; Shen, L.; Zhai, W.; Zhu, T.; Zeng, J. **[GenerativeQC: A Generative, GPU-Accelerated Quantum Chemistry Program](https://arxiv.org/abs/2611.24744)**.
*arXiv* **2026**, 2611.24744. [BibTeX file](CITATION.bib).

<details>
<summary>BibTeX</summary>

```bibtex
@misc{xu2026generativeqc,
  title = {{GenerativeQC}: A Generative, {GPU}-Accelerated Quantum Chemistry Program},
  author = {Xu, Shengrui and Shen, Longhan and Zhai, Wenxi and Zhu, Tong and Zeng, Jinzhe},
  year = {2026},
  eprint = {2611.24744},
  archivePrefix = {arXiv},
  primaryClass = {physics.chem-ph},
  url = {https://arxiv.org/abs/2611.24744}
}
```

</details>

## License

GenerativeQC is licensed under [GPL-3.0-or-later](LICENSE).
