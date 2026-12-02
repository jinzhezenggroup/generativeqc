# Quick start

After [installation](installation.md), calculate the energy and analytic forces
of H₂ with restricted Hartree–Fock and the STO-3G basis.

## Calculate energy and forces

The bond length is 1.4 Bohr. Convert geometries in ångströms to Bohr before
passing them to Python; see [units](../reference/units.md). Set `device="cuda"`
to run the same example on a CUDA installation.

```python
from generativeqc import Calculator

atoms = [
    ("H", (0.0, 0.0, -0.7)),
    ("H", (0.0, 0.0,  0.7)),
]
calc = Calculator(method="rhf", basis="sto-3g", device="cpu")
result = calc.singlepoint(
    atoms,
    charge=0,
    multiplicity=1,
    properties=("energy", "forces"),
)

print(result.energy)  # scalar, Hartree
print(result.forces)  # shape (2, 3), Hartree/Bohr, in input atom order
```

`charge=0` and `multiplicity=1` specify a neutral singlet. For open-shell
systems, choose a compatible unrestricted method and electron state; see
[charge and spin](../learn/molecules-charge-spin.md).

Forces are the negative energy gradient. `singlepoint` raises an exception
if the calculation fails or does not converge.
The [calculation contracts](../reference/python_execution_contracts.md)
define units, failures and result ownership.

## Request only what you need

To skip force evaluation, use:

```python
energy_result = calc.singlepoint(atoms, properties=("energy",))
print(energy_result.energy)
assert energy_result.forces is None
```

Property defaults vary by method and execution context. Listing the properties
explicitly keeps the request the same when you change methods.

## Choose a method and workflow

Use the [methods guide](methods.md) to pick a selector and check what the
chosen calculation can return.

- Repeated HF calculations or several molecules: [prepared batches](batched_hf.md).
- Geometry changes and saved state: [checkpoint/restart](checkpoint.md).
- Dipoles, atomic charges and density/Cube export: [electronic properties](electronic_properties.md).
- A Python-free interface: [native CLI](native_cli.md).
- Exact Python signatures and options: [API reference](../reference/api.md).
