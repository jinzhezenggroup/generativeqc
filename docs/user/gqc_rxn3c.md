# GQC-Rxn-3c

The Python selectors `gqc-rxn-3c`, `gqc-rxn-3c-rks`, and `gqc-rxn-3c-uks`
implement the frozen **GQC-Rxn-3c (v1.3)** composite range-separated hybrid
meta-GGA functional (Shen, Zhu, and Zeng, *Human–AI design of a force-supervised
16-parameter reaction density functional*, 2026, `arXiv:submit/8555232`).

It combines:

- **Exact-rational bounded meta-GGA XC** ($i + j \le 2$ in B97M coordinates
  with exact UEG limits $c_{x,00} = 9/10$ and $c_{\mathrm{os},00} = 1$),
- **Range-separated Hartree–Fock exchange** ($\omega = 3/10$,
  $c_{x,\mathrm{SR}} = 1/10$, $c_{x,\mathrm{LR}} = 1$),
- **DFT-D4(BJ-EEQ-ATM) dispersion** ($s_6 = 1$, $s_8 = 217/771$, $s_9 = 1$,
  $a_1 = 9/20$, $a_2 = 9/2$), and
- **Valence-count single-scale 1-SRB pairwise correction**
  ($\eta = 9/2$, $s_1 = 5171/523000$, $z_{\mathrm{exp}} = 1$,
  $Q_A = Z_{\mathrm{val},A}$).

For supported calculations, the total energy and analytic nuclear forces include
all three components automatically:

```text
E = E(B97M-RSH) + E(D4) + E(1-SRB)
F = F(B97M-RSH) - dE(D4)/dR - dE(1-SRB)/dR
```

## Element scope and bound defining basis

GQC-Rxn-3c is a **basis-bound composite method** (mirroring `r2SCAN-3c`): its
defining spherical basis **`ma-def2-SVP-pol`** (`def2-SVP` on H, `ma-def2-SVP`
on $Z \ge 2$, plus Karlsruhe `def2-ECP` scalar ECPs on $Z \ge 37$) is built
into the native library and loaded automatically whenever `basis` is omitted.
Supplying a different orbital basis is rejected to protect method identity.

The built-in basis covers all **72 Karlsruhe `def2` elements**: `H–La`
($Z = 1\text{--}57$) and `Hf–Rn` ($Z = 72\text{--}86$). 4f lanthanides
`Ce–Lu` ($Z = 58\text{--}71$) and elements with $Z > 86$ are explicitly
rejected before SCF to prevent silent all-electron fallback without lanthanide
ECPs. For density fitting, pair `gqc-rxn-3c` with an ECP-free auxiliary basis
such as `def2-universal-jkfit` (or `def2-svp-rifit` for $Z > 36$).

## Quick start

```python
from generativeqc import Calculator

# The defining ma-def2-SVP-pol (+ def2-ECP) basis is loaded automatically.
calc = Calculator(
    method="gqc-rxn-3c",
    auxiliary_basis="def2-universal-jkfit",
    density_fitting="auto",
    device="cuda",  # or "cpu"
)
water = [
    ("O", (0.0, 0.0, 0.2216648744)),
    ("H", (0.0, 1.4309006215, -0.8866594976)),
    ("H", (0.0, -1.4309006215, -0.8866594976)),
]
result = calc.singlepoint(water, properties=("energy", "forces"))
print(result.energy, result.forces)  # Hartree and Hartree/Bohr
```

To inspect the pinned basis snapshot directly, call `load_gqc_rxn3c_basis()`.
Use `method="gqc-rxn-3c-uks"` with the appropriate `multiplicity` for
open-shell systems, or `gqc-rxn-3c-elec-rks` / `gqc-rxn-3c-elec-uks` if you
specifically need the unbound electronic functional without D4, 1-SRB, or the
fixed `ma-def2-SVP-pol` basis.

## Supported calculations

| Calculation | Energy | Analytic forces | Prepared batches |
| --- | --- | --- | --- |
| CPU RKS/UKS, direct | Yes | Yes | Yes |
| CPU RKS/UKS, density-fitted | Yes | Yes | Yes |
| CUDA RKS/UKS, direct | Yes | Yes | Yes |
| CUDA RKS/UKS, density-fitted | Yes | Yes | Yes |

Query `Calculator.capabilities` for the resolved execution context. The
[method table](../public_methods.md) lists all registered selectors.
