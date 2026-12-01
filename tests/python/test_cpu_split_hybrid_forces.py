"""All-electron stationary host Minnesota hybrids against Libxc and displaced SCF."""

from __future__ import annotations

import numpy as np
import pytest
from generativeqc import Calculator, GridSpec, KsOptions


@pytest.mark.parametrize("functional", ("m06-2x", "mn15"))
@pytest.mark.parametrize("charge", (0, 1), ids=("rks", "uks"))
def test_cpu_split_global_hybrid(functional: str, charge: int) -> None:
    """LiH and LiH+ exercise nonzero tau and distinct spin polarizations."""
    pyscf = pytest.importorskip("pyscf")
    dft = pytest.importorskip("pyscf.dft")
    pyscf.lib.num_threads(1)
    atoms = (("Li", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 3.05)))
    molecule = pyscf.gto.M(
        atom=atoms, basis="sto-3g", charge=charge, spin=charge, unit="bohr", verbose=0
    )
    method = dft.UKS(molecule) if charge else dft.RKS(molecule)
    method.xc = functional
    method.grids.level = 6
    method.conv_tol = 1.0e-12
    reference = method.kernel()
    assert method.converged

    selector = f"{functional}-{'uks' if charge else 'rks'}"
    calculator = Calculator(
        method=selector,
        basis="sto-3g",
        device="cpu",
        ks_options=KsOptions(grid=GridSpec.treutler(5)),
    )
    result = calculator.singlepoint(
        atoms, charge=charge, multiplicity=charge + 1, properties=("energy", "forces")
    )
    assert result.energy == pytest.approx(reference, abs=2.0e-5, rel=0)
    assert result.forces is not None
    np.testing.assert_allclose(
        result.forces, -method.nuc_grad_method().kernel(), atol=4.0e-5, rtol=0
    )

    step = 2.0e-4
    energies = [
        calculator.singlepoint(
            (atoms[0], ("H", (0.0, 0.0, 3.05 + sign * step))),
            charge=charge,
            multiplicity=charge + 1,
            properties=("energy",),
        ).energy
        for sign in (-1.0, 1.0)
    ]
    assert result.forces[1, 2] == pytest.approx(
        -(energies[1] - energies[0]) / (2 * step), abs=3.0e-5, rel=0
    )
