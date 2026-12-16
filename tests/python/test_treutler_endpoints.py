"""Opt-in complete default-grid KS endpoints against independent PySCF grids."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pytest
from generativeqc import Atom, Calculator, GridSpec, KsOptions
from generativeqc.host_resources import HostResources

WATER = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, -1.43233673, 1.10715266)),
    ("H", (0.0, 1.43233673, 1.10715266)),
]


def reference(
    calculator: Calculator,
    *,
    fitted: bool,
    functional: str,
    spin: int = 0,
    nonlocal_level: int | None = None,
    forces: bool = True,
    atom_values: list | None = None,
    grid_level: int | None = None,
    final_states: list[Any] | None = None,
    fitted_range: bool = False,
) -> tuple[float, np.ndarray | None]:
    """Share basis input only; PySCF owns quadrature, SCF and analytic gradients."""
    pyscf = pytest.importorskip("pyscf")
    from pyscf import dft, gto

    pyscf.lib.num_threads(1)
    atom_values = WATER if atom_values is None else atom_values
    atoms = tuple(Atom.from_value(a) for a in atom_values)
    labels = [f"{symbol}{i}" for i, (symbol, _) in enumerate(atom_values)]

    def basis_dict(selected: Any) -> dict:
        basis = {label: [] for label in labels}
        for shell in calculator._shells_for_atoms(atoms, selected):
            basis[labels[shell.atom_index]].append(
                [
                    shell.angular_momentum,
                    *[(p.exponent, p.coefficient) for p in shell.primitives],
                ]
            )
        return basis

    mol = gto.M(
        atom=list(zip(labels, [a.position for a in atoms], strict=True)),
        basis=basis_dict(calculator._basis),
        unit="Bohr",
        cart=False,
        charge=spin,
        spin=spin,
        verbose=0,
    )
    mf = dft.UKS(mol) if spin else dft.RKS(mol)
    direct = mf
    if fitted:
        mf = mf.density_fit(auxbasis=basis_dict(calculator._auxiliary_basis))
    mf.xc = functional
    mf.small_rho_cutoff = 0
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-10
    mf.direct_scf_tol, mf.max_cycle = 1e-14, 100
    if grid_level is not None:
        mf.grids.level = grid_level
    if nonlocal_level is not None:
        mf.nlcgrids.level = nonlocal_level
    if fitted and functional == "WB97M_V" and not fitted_range:
        # The existing native DF contract fits full-range J/K and retains
        # exact long-range K. PySCF normally fits both: select its independent
        # direct LR provider for both SCF and gradients, including zero LR
        # auxiliary response. Quadrature is still owned entirely by PySCF.
        fitted_k = mf.get_k

        def mixed_k(
            mol: Any = None, dm: Any = None, hermi: int = 1, omega: Any = None
        ) -> Any:
            provider = direct.get_k if omega else fitted_k
            return provider(mol, dm, hermi=hermi, omega=omega)

        mf.get_k = mixed_k
    # Default-grid callers leave both prescriptions untouched. Larger schedule
    # gates may explicitly select levels while retaining the reference family.
    energy = mf.kernel()
    if not mf.converged:
        # A moved open-shell hybrid can stall in DIIS at a strict threshold.
        # Independent Newton refinement keeps the same functional/grid/model.
        mf = mf.newton()
        energy = mf.kernel()
    assert mf.converged
    if final_states is not None:
        final_states.append(mf)
    if not forces:
        return float(energy), None
    gradient = mf.nuc_grad_method()
    gradient.grid_response = True
    if fitted:
        gradient.auxbasis_response = True
        if functional == "WB97M_V" and not fitted_range:
            fitted_gradient_k = gradient.get_k
            direct_gradient = direct.nuc_grad_method()

            def mixed_gradient_k(
                mol: Any = None, dm: Any = None, hermi: int = 0, omega: Any = None
            ) -> Any:
                if not omega:
                    return fitted_gradient_k(mol, dm, hermi=hermi, omega=omega)
                dm = mf.make_rdm1() if dm is None else dm
                selected_mol = mf.mol if mol is None else mol
                result = direct_gradient.get_k(
                    selected_mol, dm, hermi=hermi, omega=omega
                )
                spins = 1 if np.ndim(dm) == 2 else len(dm)
                return pyscf.lib.tag_array(
                    result, aux=np.zeros((spins, spins, selected_mol.natm, 3))
                )

            gradient.get_k = mixed_gradient_k
    return float(energy), -np.asarray(gradient.kernel())


def require_endpoint(device: str) -> None:
    if not os.environ.get("GENERATIVEQC_LIBRARY"):
        pytest.skip("requires a source-matched native library")
    if device == "cuda" and not (
        os.environ.get("SLURM_JOB_ID")
        and os.environ.get("GENERATIVEQC_RESOURCE_CUDA_TEST") == "1"
    ):
        pytest.skip("requires an explicitly allocated Slurm GPU")


@pytest.mark.parametrize(
    "method,functional,spin",
    (
        ("pbe0-rks", "PBE0", 0),
        ("pbe0-uks", "PBE0", 1),
        ("b3lyp-rks", "B3LYP", 0),
        ("b3lyp-uks", "B3LYP", 1),
    ),
)
def test_direct_cpu_hybrid_host_lease_against_pyscf(
    method: str,
    functional: str,
    spin: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check budgeted native energy and forces against independent PySCF."""
    require_endpoint("cpu")
    calculator = Calculator(
        method=method,
        basis="sto-3g",
        basis_representation="spherical",
        device="cpu",
        density_fitting="none",
        initial_guess=None,
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-13,
        max_iterations=100,
    )
    properties = ("energy", "forces")
    electronic_state = {"charges": [spin], "multiplicities": [spin + 1]}
    plan = calculator.estimate_resources(
        [WATER], properties=properties, **electronic_state
    ).require_feasible()

    def forbidden(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail(
            "budgeted native hybrid forces used the Python compatibility controller"
        )

    with HostResources(plan.peak_bytes["host"]) as pool:
        with calculator.prepare_batch(
            [WATER], resource_plan=plan, host_resources=pool, **electronic_state
        ) as batch:
            monkeypatch.setattr(batch, "_public_dft_cpu_force", forbidden)
            assert batch._native_dft_force_eligible()
            actual = batch.execute(properties=properties, strict=True).items[0]
        assert pool.snapshot().owner_count == 0

    expected_energy, expected_forces = reference(
        calculator, fitted=False, functional=functional, spin=spin
    )
    assert actual.converged
    assert actual.energy == pytest.approx(expected_energy, abs=2e-8)
    np.testing.assert_allclose(actual.forces, expected_forces, atol=3e-7, rtol=0)


@pytest.mark.parametrize("functional", ("PBE", "PBE0", "B3LYP"))
@pytest.mark.parametrize("spin", (0, 1))
def test_direct_cpu_d4_host_lease_against_separate_oracles(
    functional: str, spin: int
) -> None:
    """Independent PySCF and dftd4 own the electronic and correction references."""
    require_endpoint("cpu")
    dftd4 = pytest.importorskip("dftd4.interface")
    calculator = Calculator(
        method=f"{functional.lower()}-d4-{'uks' if spin else 'rks'}",
        basis="sto-3g",
        basis_representation="spherical",
        device="cpu",
        density_fitting="none",
        initial_guess=None,
        max_iterations=100,
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-13,
    )
    properties = ("energy", "forces")
    controls = {"charges": [spin], "multiplicities": [spin + 1]}
    plan = calculator.estimate_resources(
        [WATER], properties=properties, **controls
    ).require_feasible()
    with (
        HostResources(plan.peak_bytes["host"]) as pool,
        calculator.prepare_batch(
            [WATER], resource_plan=plan, host_resources=pool, **controls
        ) as batch,
    ):
        actual = batch.execute(properties=properties, strict=True).items[0]

    electronic_energy, electronic_force = reference(
        calculator, fitted=False, functional=functional, spin=spin
    )
    numbers = np.array([8, 1, 1], dtype=np.int32)
    positions = np.array([position for _, position in WATER])
    correction = dftd4.DispersionModel(numbers, positions, charge=float(spin))
    damping = dftd4.DampingParam(method=functional.lower(), atm=True)
    expected = correction.get_dispersion(damping, grad=True)
    assert actual.converged
    assert actual.dispersion is not None
    assert actual.dispersion.energy == pytest.approx(expected["energy"], abs=2e-12)
    np.testing.assert_allclose(
        actual.dispersion.gradient, expected["gradient"], atol=3e-11, rtol=0
    )
    assert actual.energy == pytest.approx(
        electronic_energy + expected["energy"], abs=2e-8
    )
    np.testing.assert_allclose(
        actual.forces, electronic_force - expected["gradient"], atol=3e-7, rtol=0
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("fitted", [False, True])
@pytest.mark.parametrize(
    "method,functional",
    [
        ("pbe-rks", "PBE"),
        ("pbe0-rks", "PBE0"),
        ("r2scan-rks", "r2SCAN"),
        pytest.param("wb97m-v-rks", "WB97M_V", marks=pytest.mark.ci_nightly),
    ],
)
def test_default_grid_energy_and_analytic_forces(
    device: str,
    fitted: bool,
    method: str,
    functional: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_endpoint(device)
    if fitted and functional == "WB97M_V":
        # Compare grid defaults under the oracle's fixed mixed exact-LR model.
        monkeypatch.setenv("GENERATIVEQC_DF_RANGE_EXCHANGE", "direct")
    calculator = Calculator(
        method=method,
        basis="sto-3g",
        basis_representation="spherical",
        device=device,
        density_fitting=device if fitted else "none",
        auxiliary_basis="def2-svp" if fitted else None,
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-13,
        max_iterations=100,
    )
    assert calculator.ks_options.grid == GridSpec.treutler(3)
    # Public CPU meta-GGA force admission is independent of this grid change;
    # CUDA exercises complete forces for every family, CPU PBE/PBE0 do too.
    forces = device == "cuda" or method in ("pbe-rks", "pbe0-rks")
    actual = calculator.singlepoint(
        WATER, properties=("energy", "forces") if forces else ("energy",)
    )
    expected_energy, expected_forces = reference(
        calculator, fitted=fitted, functional=functional, forces=forces
    )
    assert actual.energy == pytest.approx(expected_energy, abs=2e-8)
    if forces:
        np.testing.assert_allclose(actual.forces, expected_forces, atol=3e-7, rtol=0)
        np.testing.assert_allclose(np.sum(actual.forces, axis=0), 0, atol=2e-10)


@pytest.mark.parametrize("fitted", [False, True])
def test_adjusted_spin_and_independent_vv10_grids(
    fitted: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    require_endpoint("cuda")
    if fitted:
        monkeypatch.setenv("GENERATIVEQC_DF_RANGE_EXCHANGE", "direct")
    calculator = Calculator(
        method="wb97m-v-uks",
        basis="sto-3g",
        basis_representation="spherical",
        device="cuda",
        density_fitting="cuda" if fitted else "none",
        auxiliary_basis="def2-svp" if fitted else None,
        ks_options=KsOptions(nonlocal_grid=GridSpec.treutler(1)),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-13,
        max_iterations=100,
    )
    actual = calculator.singlepoint(
        WATER, charge=1, multiplicity=2, properties=("energy", "forces")
    )
    energy, forces = reference(
        calculator, fitted=fitted, functional="WB97M_V", spin=1, nonlocal_level=1
    )
    assert actual.energy == pytest.approx(energy, abs=2e-8)
    np.testing.assert_allclose(actual.forces, forces, atol=3e-7, rtol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("fitted", [False, True])
def test_tight_xc_keeps_default_vv10_level_three(
    device: str, fitted: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compare grid defaults with independent SCF under a fixed radial model."""
    require_endpoint(device)
    if fitted:
        monkeypatch.setenv("GENERATIVEQC_DF_RANGE_EXCHANGE", "direct")
    calculator = Calculator(
        method="wb97m-v-rks",
        basis="sto-3g",
        basis_representation="spherical",
        device=device,
        density_fitting=device if fitted else "none",
        auxiliary_basis="def2-svp" if fitted else None,
        ks_options=KsOptions(grid_accuracy="tight"),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-13,
        max_iterations=100,
    )
    assert calculator.ks_options.grid == GridSpec.treutler(4)
    assert calculator.ks_options.nonlocal_grid == GridSpec.treutler(3)
    assert calculator.ks_options.has_separate_nonlocal_grid

    # Public CPU meta-GGA forces remain unsupported; the CUDA check exercises
    # the full analytic force including XC and VV10 moving-grid responses.
    forces = device == "cuda"
    actual = calculator.singlepoint(
        WATER, properties=("energy", "forces") if forces else ("energy",)
    )
    reference_energy, reference_forces = reference(
        calculator,
        fitted=fitted,
        functional="WB97M_V",
        grid_level=4,
        nonlocal_level=3,
        forces=forces,
    )
    assert actual.energy == pytest.approx(reference_energy, abs=2e-8)
    if forces:
        np.testing.assert_allclose(actual.forces, reference_forces, atol=3e-7, rtol=0)
        np.testing.assert_allclose(np.sum(actual.forces, axis=0), 0, atol=2e-10)
