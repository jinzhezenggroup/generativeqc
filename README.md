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

GenerativeQC calculates molecular energies and analytic derivatives on CPUs
and GPUs. The same native library serves Python, C, C++, and a standalone CLI.

## Highlights

- **Compiler-generated CPU and CUDA kernels.** The
  [scientific compiler](docs/developer/compiler_architecture.md) turns declarative
  method definitions into execution programs and specialized kernels.
- **Analytic derivatives through CCSD(T)/CBS.** Compute forces with supported
  HF, DFT, and [DF-CCSD(T)/CBS](docs/user/ccsdt_cbs.md) workflows, and
  [Hessians and Hessian-vector products](docs/user/hessians.md) for selected DFT methods.
- **Custom exchange–correlation functionals.** Compile a
  [semilocal expression](docs/developer/custom_xc_expressions.md#native-cpu-self-consistent-energy-and-forces)
  for self-consistent DFT and analytic forces.

## Benchmarks

GenerativeQC had a lower median runtime than GPU4PySCF in **all 64 cases** on
each GPU, both cold and warm. The matrix covers eight HF/DFT methods, direct
and density-fitted calculations, and systems of 3 to 96 atoms. Every call
returned energy and analytic forces.

| GPU | Median cold speedup | Median warm speedup | Data and plots |
| --- | ---: | ---: | --- |
| NVIDIA H100 | 3.16× | 2.93× | [Run data](benchmarks/results/paper-hfdft-cold3-20261120/README.md) · [Plot](assets/paper-hfdft-cold3-20261120-h100.svg) |
| NVIDIA RTX 5090 | 2.16× | 2.62× | [Run data](benchmarks/results/paper-hfdft-cold3-20261115/README.md) |

For **direct ωB97M-V on 96 atoms** on the RTX 5090, GenerativeQC took **12.65 s
warm versus 119.13 s** for GPU4PySCF (**9.42×**). The cold calls took 166.53 s
versus 369.12 s (2.22×), with 16 versus 11 Fock or effective-potential builds.

[![RTX 5090: cold and warm wall times for complete HF/DFT energy and analytic-force calculations in GenerativeQC and GPU4PySCF](assets/paper-hfdft-cold3-rtx5090.svg)](assets/paper-hfdft-cold3-rtx5090.svg)

The table takes the median of the 64 per-case speedups. Cold calls include
setup; warm calls reuse prepared state at the same geometry. Each GPU result
uses its own recorded source revision and three fresh processes per engine and
case. The linked reports include independent energy and force checks, including
failed accuracy cases. See the [benchmark archive](benchmarks/results/README.md)
for other workloads, including the
[DF-CCSD(T)/CBS alkane series](benchmarks/results/cbs-routine-standard-20261025/README.md).

## Install

From a source checkout, use the following command for a CPU-only installation:

```bash
GENERATIVEQC_ENABLE_CUDA=OFF python -m pip install .
```

The [installation guide](docs/user/installation.md) covers prerequisites and
CUDA builds. For a standalone CLI or native SDK, see the
[CMake build guide](docs/developer/build.md).

## Python quick start

Calculate the energy and analytic forces of H₂. Coordinates are in Bohr,
energy is in Hartree, and forces are in Hartree/Bohr. Use `device="cuda"`
with a CUDA installation.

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
*arXiv* **2026**, 2611.24744. [BibTeX](CITATION.bib).

## License

GenerativeQC is licensed under [GPL-3.0-or-later](LICENSE).
