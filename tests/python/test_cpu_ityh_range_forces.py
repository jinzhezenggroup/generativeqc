"""Compare host range and nonlocal XC forces with independent Libxc and libcint."""

from __future__ import annotations

import numpy as np
import pytest
from generativeqc import Calculator, GridSpec, KsOptions
from generativeqc.dispersion import evaluate_d4_correction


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
    # At the shorter bond the D3 term is smaller than the total E/F tolerances.
    distance = 4.5 if functional == "wb97x-d3" else 3.05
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
        correction_gradient = np.array([[0.0, 0.0, -radial], [0.0, 0.0, radial]])
        expected_gradient += correction_gradient
        assert result.dispersion is not None
        assert result.dispersion.variant_identity == "chg-wb97x-d-v1"
        assert result.dispersion.two_body_energy == pytest.approx(
            -c6 / distance**6 / (1 + base), abs=2e-13, rel=0
        )
        np.testing.assert_allclose(
            result.dispersion.gradient, correction_gradient, atol=2e-12, rtol=0
        )
    elif functional == "wb97x-d3":
        # Independent simple-dftd3 1.6.0 at Li(0,0,0), H(0,0,4.5) bohr:
        # ZeroDampingParam(s6=1, s8=1, rs6=1.281, rs8=1.094, alp=14, s9=0).
        # Keep this oracle available in CPU CI without the optional wheel.
        correction_energy = -2.1424479976657757e-05
        radial_gradient = 3.990377001167854e-05
        correction_gradient = np.array(
            [[0.0, 0.0, radial_gradient], [0.0, 0.0, -radial_gradient]]
        )
        expected_energy += correction_energy
        expected_gradient += correction_gradient
        assert result.dispersion is not None
        assert result.dispersion.energy == pytest.approx(
            correction_energy, abs=2e-13, rel=0
        )
        assert result.dispersion.gradient is not None
        np.testing.assert_allclose(
            result.dispersion.gradient, correction_gradient, atol=2e-13, rtol=0
        )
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


@pytest.mark.parametrize("charge", (0, 1), ids=("rks", "uks"))
def test_cpu_b97mv_nonlocal_only_df_force(charge: int) -> None:
    """Explicit CPU DF-J retains both auxiliary basis and independent VV10 response."""
    pyscf = pytest.importorskip("pyscf")
    dft = pytest.importorskip("pyscf.dft")
    pyscf.lib.num_threads(1)
    distance = 3.05

    def geometry(bond: float) -> tuple[tuple[str, tuple[float, float, float]], ...]:
        return (("Li", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, bond)))

    atoms = geometry(distance)
    molecule = pyscf.gto.M(
        atom=atoms, basis="sto-3g", charge=charge, spin=charge, unit="bohr", verbose=0
    )
    reference = (dft.UKS(molecule) if charge else dft.RKS(molecule)).density_fit(
        auxbasis="def2-svp", only_dfj=True
    )
    reference.xc = "254"  # Libxc MGGA_XC_B97M_V
    assert reference.do_nlc()
    reference.grids.level = 2
    reference.nlcgrids.level = 1
    reference.conv_tol = 1.0e-12
    reference.kernel()
    assert reference.converged
    reference_gradient = reference.nuc_grad_method()
    reference_gradient.grid_response = True
    reference_gradient.auxbasis_response = True

    suffix = "uks" if charge else "rks"
    calculation = Calculator(
        method=f"b97m-v-{suffix}",
        basis="sto-3g",
        auxiliary_basis="def2-svp",
        device="cpu",
        density_fitting="cpu",
        ks_options=KsOptions(
            grid=GridSpec.treutler(2), nonlocal_grid=GridSpec.treutler(1)
        ),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-13,
    )
    with calculation.prepare_batch(
        [atoms], charges=[charge], multiplicities=[charge + 1], warm_start=False
    ) as batch:
        assert batch._native_dft_force_eligible(0)
        result = batch.execute(strict=True, properties=("energy", "forces")).items[0]
    assert result.energy == pytest.approx(reference.e_tot, abs=2.0e-6, rel=0)
    assert result.forces is not None
    np.testing.assert_allclose(
        result.forces, -reference_gradient.kernel(), atol=4.0e-6, rtol=0
    )
    step = 2.0e-4
    energies = [
        calculation.singlepoint(
            geometry(distance + sign * step),
            charge=charge,
            multiplicity=charge + 1,
            properties=("energy",),
        ).energy
        for sign in (-1, 1)
    ]
    assert result.forces[1, 2] == pytest.approx(
        -(energies[1] - energies[0]) / (2 * step), abs=3.0e-5, rel=0
    )


@pytest.mark.parametrize(("functional", "libxc_id"), (("b97m-v", 254), ("gas22", 658)))
def test_cpu_vv10_empty_minority_spin_force(functional: str, libxc_id: int) -> None:
    """An empty spin must not create a divergent tau derivative in the UKS solve."""
    pyscf = pytest.importorskip("pyscf")
    dft = pytest.importorskip("pyscf.dft")
    pyscf.lib.num_threads(1)
    distance = 1.4
    atoms = (("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, distance)))
    molecule = pyscf.gto.M(
        atom=atoms, basis="sto-3g", charge=1, spin=1, unit="bohr", verbose=0
    )
    reference = dft.UKS(molecule)
    reference.xc = str(libxc_id)
    reference.grids.level = 2
    reference.nlcgrids.level = 0
    reference.kernel()
    assert reference.converged
    reference_gradient = reference.nuc_grad_method()
    reference_gradient.grid_response = True
    result = Calculator(
        method=f"{functional}-uks",
        basis="sto-3g",
        device="cpu",
        ks_options=KsOptions(
            grid=GridSpec.treutler(2), nonlocal_grid=GridSpec.treutler(0)
        ),
    ).singlepoint(atoms, charge=1, multiplicity=2, properties=("energy", "forces"))
    assert result.energy == pytest.approx(reference.e_tot, abs=2e-6, rel=0)
    np.testing.assert_allclose(
        result.forces, -reference_gradient.kernel(), atol=4e-6, rtol=0
    )
