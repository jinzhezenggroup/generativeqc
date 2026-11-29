"""Compare complete host range hybrids with independent Libxc and libcint."""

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
        ("wb97", 463),
        ("wb97x", 464),
        ("wb97x-v", 466),
        ("b97m-v", 254),
        ("gas22", 658),
        ("wb97x-d3", 399),
        ("wb97x-d", 471),
    ),
)
@pytest.mark.parametrize("charge", (0, 1), ids=("rks", "uks"))
def test_cpu_range_hybrid_force(functional: str, libxc_id: int, charge: int) -> None:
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
    # The pruned grids agree at the same level; comparing across levels
    # would conflate finite-grid effects with derivative or coefficient errors.
    level = 4
    reference.grids.level = level
    nlc_grid = None
    if reference.do_nlc():
        # VV10 is an independent quadrature; keep the direct pair oracle small.
        reference.nlcgrids.level = 1
        nlc_grid = GridSpec.treutler(1)
    reference.conv_tol = 1.0e-12
    reference.kernel()
    assert reference.converged

    suffix = "uks" if charge else "rks"
    options = KsOptions(grid=GridSpec.treutler(level), nonlocal_grid=nlc_grid)
    calculation = Calculator(
        method=f"{functional}-{suffix}",
        basis="sto-3g",
        device="cpu",
        ks_options=options,
    )
    result = calculation.singlepoint(
        atoms, charge=charge, multiplicity=charge + 1, properties=("energy", "forces")
    )
    reference_gradient = reference.nuc_grad_method()
    reference_gradient.grid_response = True
    expected_energy = reference.e_tot
    expected_gradient = reference_gradient.kernel()
    if functional == "wb97x-d":
        # Independent transcription of the Psi4 CHG pair expression. Use the
        # tabulated Li/H values in atomic units and differentiate in R directly.
        radius = 1.55902394092500 + 1.89161571498900
        c6 = np.sqrt(2.7925856845186000e1 * 2.4283353778422600)
        base = 6.0 * (radius / distance) ** 12
        expected_energy -= c6 / distance**6 / (1 + base)
        radial = 6 * c6 / distance**7 * (1 - base) / (1 + base) ** 2
        expected_gradient[:, 2] += [-radial, radial]
        assert result.dispersion is not None
        assert result.dispersion.two_body_energy == pytest.approx(
            -c6 / distance**6 / (1 + base), abs=2e-13, rel=0
        )
    elif functional == "wb97x-d3":
        dftd3 = pytest.importorskip("dftd3.interface")
        correction = dftd3.DispersionModel(
            np.array([3, 1], dtype=np.int32), np.array([atom[1] for atom in atoms])
        ).get_dispersion(
            dftd3.ZeroDampingParam(s6=1, s8=1, rs6=1.281, rs8=1.094, alp=14, s9=0),
            grad=True,
        )
        expected_energy += float(correction["energy"])
        expected_gradient += correction["gradient"]
    assert result.energy == pytest.approx(expected_energy, abs=2.0e-6, rel=0)
    assert result.forces is not None
    np.testing.assert_allclose(result.forces, -expected_gradient, atol=4.0e-6, rtol=0)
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

    if functional in ("cam-b3lyp", "wb97", "wb97x"):
        correction = evaluate_d4_correction(
            f"{functional.upper()}-D4(BJ-EEQ-ATM)",
            np.array([3, 1], dtype=np.int32),
            np.array([atom[1] for atom in atoms]),
            total_charge=charge,
            device="cpu",
        )
        corrected = Calculator(
            method=f"{functional}-d4-{suffix}",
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
