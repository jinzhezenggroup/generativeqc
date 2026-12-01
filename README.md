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
and GPUs. Declarative method definitions drive the generation of execution
programs and specialized kernels. The native library serves Python, C, C++,
and the standalone command-line interface.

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
requests. See [prepared HF batches](docs/user/batched_hf.md) to reuse calculation
plans and compatible densities across calls.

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

## Benchmarks

The [benchmark archive](benchmarks/results/README.md) holds complete
energy-and-force timings, measured source revisions, and comparison conditions.
Start with the [HF/DFT paper figures and timing tables](benchmarks/results/paper-hfdft-cold3-20261115/README.md)
for H100 and RTX 5090, or the [DF-CCSD(T)/CBS alkane series](benchmarks/results/cbs-routine-standard-20261025/README.md)
for RTX 5090.

## Citation

If you use GenerativeQC in your research, please cite:

Xu, S.; Shen, L.; Zhai, W.; Zhu, T.; Zeng, J. **[GenerativeQC: A Generative, GPU-Accelerated Quantum Chemistry Program](https://arxiv.org/abs/2611.24744)**.
*arXiv* **2026**, 2611.24744. [BibTeX](CITATION.bib).

## License

GenerativeQC is licensed under [GPL-3.0-or-later](LICENSE).
