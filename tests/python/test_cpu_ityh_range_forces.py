"""Compare complete host CAM/QTP range hybrids with independent Libxc and libcint."""

from __future__ import annotations

import numpy as np
import pytest
from generativeqc import Calculator, GridSpec, KsOptions, evaluate_d4_correction


@pytest.mark.parametrize(
    ("functional", "libxc_id"),
    (
        ("cam-b3lyp", 433),
        ("cam-qtp-00", 490),
        ("cam-qtp-01", 482),
        ("cam-qtp-02", 491),
        ("camh-b3lyp", 614),
        ("lc-qtp", 492),
        ("mcam-b3lyp", 640),
        ("rcam-b3lyp", 610),
        ("tuned-cam-b3lyp", 434),
    ),
)
@pytest.mark.parametrize("charge", (0, 1), ids=("rks", "uks"))
def test_cpu_ityh_range_force(functional: str, libxc_id: int, charge: int) -> None:
    """Use a nonstationary bond, a populated minority spin and exact J/K."""
    pyscf = pytest.importorskip("pyscf")
    dft = pytest.importorskip("pyscf.dft")
    pyscf.lib.num_threads(1)
    distance = 3.05
    atoms = (("Li", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, distance)))
    molecule = pyscf.gto.M(
        atom=atoms, basis="sto-3g", charge=charge, spin=charge, unit="bohr", verbose=0
    )
    reference = dft.UKS(molecule) if charge else dft.RKS(molecule)
    reference.xc = str(libxc_id)
    reference.grids.level = 5
    reference.conv_tol = 1.0e-12
    reference.kernel()
    assert reference.converged

    suffix = "uks" if charge else "rks"
    options = KsOptions(grid=GridSpec.treutler(4))
    calculation = Calculator(
        method=f"{functional}-{suffix}",
        basis="sto-3g",
        device="cpu",
        ks_options=options,
    )
    result = calculation.singlepoint(
        atoms, charge=charge, multiplicity=charge + 1, properties=("energy", "forces")
    )
    assert result.energy == pytest.approx(reference.e_tot, abs=2.0e-5, rel=0)
    assert result.forces is not None
    reference_gradient = reference.nuc_grad_method()
    reference_gradient.grid_response = True
    np.testing.assert_allclose(
        result.forces, -reference_gradient.kernel(), atol=4.0e-5, rtol=0
    )
    step = 2.0e-4
    energies = [
        calculation.singlepoint(
            (atoms[0], ("H", (0.0, 0.0, distance + sign * step))),
            charge=charge,
            multiplicity=charge + 1,
            properties=("energy",),
        ).energy
        for sign in (-1, 1)
    ]
    assert result.forces[1, 2] == pytest.approx(
        -(energies[1] - energies[0]) / (2 * step), abs=3.0e-5, rel=0
    )

    if functional == "cam-b3lyp":
        correction = evaluate_d4_correction(
            "CAM-B3LYP-D4(BJ-EEQ-ATM)",
            np.array([3, 1], dtype=np.int32),
            np.array([atom[1] for atom in atoms]),
            total_charge=charge,
            device="cpu",
        )
        corrected = Calculator(
            method=f"cam-b3lyp-d4-{suffix}",
            basis="sto-3g",
            device="cpu",
            ks_options=options,
        ).singlepoint(
            atoms,
            charge=charge,
            multiplicity=charge + 1,
            properties=("energy", "forces"),
        )
        assert corrected.energy - result.energy == pytest.approx(
            correction.energy, abs=2e-11
        )
        assert corrected.forces is not None and correction.gradient is not None
        np.testing.assert_allclose(
            corrected.forces - result.forces, -correction.gradient, atol=2e-11, rtol=0
        )
