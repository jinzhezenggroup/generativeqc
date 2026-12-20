"""Mean-field spin-squared expectation value (<S^2>) on Result and PreparedBatch.

Compares native single-point and prepared-batch ``spin_squared`` values against
independent PySCF ``mf.spin_square()[0]`` oracles across open-shell UHF/UKS
systems (including broken-symmetry spin-contaminated states), closed-shell
RHF/RKS, unconverged solves, non-mean-field methods, and C API contracts.
"""

from __future__ import annotations

import ctypes
import json
import os
import typing

import numpy as np
import pytest
from generativeqc import Atom, Calculator, GridSpec, KsOptions, _native
from generativeqc_compiler.dft.grid import MolecularGrid

# Geometries in Bohr.
H2O = (
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, -1.43233673, 1.10715266)),
    ("H", (0.0, 1.43233673, 1.10715266)),
)
OH_RADICAL = (("O", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.832)))
CH3_RADICAL = (
    ("C", (0.0, 0.0, 0.0)),
    ("H", (2.039, 0.0, 0.0)),
    ("H", (-1.0195, 1.765826, 0.0)),
    ("H", (-1.0195, -1.765826, 0.0)),
)
O2_TRIPLET = (("O", (0.0, 0.0, 0.0)), ("O", (0.0, 0.0, 2.282)))
STRETCHED_H2 = (("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 4.0)))

# Compact deterministic grid shared by native KS and the independent PySCF oracle.
KS_GRID = GridSpec(radial_points=25, angular_polar=6, angular_azimuth=12)


def _pyscf_mol(
    calculator: Calculator,
    atoms: typing.Sequence[tuple[str, tuple[float, float, float]]],
    *,
    charge: int = 0,
    multiplicity: int = 1,
) -> typing.Any:
    """Build a PySCF Mole with the exact normalized shells of ``calculator``."""
    pyscf = pytest.importorskip("pyscf")
    from pyscf import gto

    pyscf.lib.num_threads(1)
    native_atoms = tuple(Atom.from_value(atom) for atom in atoms)
    labels = [f"{el}{idx}" for idx, (el, _) in enumerate(atoms)]
    shells: dict[str, list[typing.Any]] = {label: [] for label in labels}
    for shell in calculator._shells_for_atoms(native_atoms):
        shells[labels[shell.atom_index]].append(
            [
                shell.angular_momentum,
                *[(p.exponent, p.coefficient) for p in shell.primitives],
            ]
        )
    return gto.M(
        atom=[
            (label, atom.position)
            for label, atom in zip(labels, native_atoms, strict=True)
        ],
        basis=shells,
        charge=charge,
        spin=multiplicity - 1,
        cart=calculator._basis_representation == "cartesian",
        unit="Bohr",
        verbose=0,
    )


def _pyscf_spin_square(
    calculator: Calculator,
    method: str,
    atoms: typing.Sequence[tuple[str, tuple[float, float, float]]],
    *,
    charge: int = 0,
    multiplicity: int = 1,
    dm0: np.ndarray | None = None,
) -> tuple[float, float]:
    """Run an independent PySCF UHF/UKS oracle and return (energy, <S^2>)."""
    mol = _pyscf_mol(calculator, atoms, charge=charge, multiplicity=multiplicity)
    from pyscf import dft, scf

    if method == "uhf":
        mf = scf.UHF(mol)
    elif method in ("pbe-uks", "pbe0-d3(bj)-uks"):
        mf = dft.UKS(mol)
        mf.xc = "PBE" if method == "pbe-uks" else "PBE0"
        native_atoms = tuple(Atom.from_value(atom) for atom in atoms)
        grid = MolecularGrid(
            native_atoms,
            spec=calculator.ks_options.grid,
            charge=charge,
            multiplicity=multiplicity,
        ).explicit()
        mf.grids.coords = np.array(grid.points)
        mf.grids.weights = np.array(grid.weights)
        mf.small_rho_cutoff = 0
    else:
        raise ValueError(f"unsupported oracle method {method!r}")
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 200
    mf.kernel(dm0=dm0)
    assert mf.converged
    s2, _ = mf.spin_square()
    return float(mf.e_tot), float(s2)


def _make_calculator(
    method: str,
    *,
    basis: str = "def2-svp",
    device: str = "cpu",
    max_iterations: int = 150,
    density_fitting: str = "none",
) -> Calculator:
    ks_options = KsOptions(grid=KS_GRID) if method.endswith(("-rks", "-uks")) else None
    return Calculator(
        method=method,
        basis=basis,
        basis_representation="spherical",
        density_fitting=density_fitting,
        device=device,
        ks_options=ks_options,
        max_iterations=max_iterations,
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        initial_guess=None,
    )


@pytest.mark.parametrize(
    ("name", "atoms", "multiplicity", "method"),
    [
        ("OH-uhf", OH_RADICAL, 2, "uhf"),
        ("OH-pbe-uks", OH_RADICAL, 2, "pbe-uks"),
        ("OH-pbe0-d3bj-uks", OH_RADICAL, 2, "pbe0-d3(bj)-uks"),
        ("CH3-uhf", CH3_RADICAL, 2, "uhf"),
        ("CH3-pbe-uks", CH3_RADICAL, 2, "pbe-uks"),
        ("CH3-pbe0-d3bj-uks", CH3_RADICAL, 2, "pbe0-d3(bj)-uks"),
        ("O2-uhf", O2_TRIPLET, 3, "uhf"),
        ("O2-pbe-uks", O2_TRIPLET, 3, "pbe-uks"),
        ("O2-pbe0-d3bj-uks", O2_TRIPLET, 3, "pbe0-d3(bj)-uks"),
    ],
)
def test_open_shell_spin_squared_matches_pyscf_oracle(
    name: str,
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
    multiplicity: int,
    method: str,
) -> None:
    """Open-shell UHF/UKS single-point <S^2> matches PySCF mf.spin_square()[0] < 1e-8."""
    calc = _make_calculator(method, basis="def2-svp", device="cpu")
    result = calc.singlepoint(
        atoms, charge=0, multiplicity=multiplicity, properties=("energy", "density")
    )
    assert result.converged, f"{name} did not converge"
    assert result.spin_squared is not None
    assert isinstance(result.spin_squared, float)

    # Seed PySCF with the converged density so degenerate open-shell states
    # (such as OH pi^3 and O2 pi_g^2) evaluate the exact same stationary root.
    assert result.density is not None and result.density.spin_matrix is not None
    da = 0.5 * (result.density.matrix + result.density.spin_matrix)
    db = 0.5 * (result.density.matrix - result.density.spin_matrix)
    _, oracle_s2 = _pyscf_spin_square(
        calc,
        method,
        atoms,
        charge=0,
        multiplicity=multiplicity,
        dm0=np.stack([da, db], axis=0),
    )

    s_exact = 0.5 * (multiplicity - 1)
    assert result.spin_squared >= s_exact * (s_exact + 1.0) - 1e-10
    np.testing.assert_allclose(result.spin_squared, oracle_s2, rtol=0.0, atol=1e-8)

    if result.ks_diagnostic is not None:
        assert result.ks_diagnostic.spin_squared == result.spin_squared
        payload = result.ks_diagnostic.to_payload()
        assert payload["spin_squared"] == result.spin_squared
        json.dumps(payload, allow_nan=False)


@pytest.mark.parametrize("method", ("uhf", "pbe-uks"))
def test_broken_symmetry_stretched_h2_spin_contamination_matches_pyscf(
    method: str,
) -> None:
    """Broken-symmetry stretched H2 (singlet) exhibits strong spin contamination matching PySCF."""
    calc = _make_calculator(method, basis="sto-3g", device="cpu")
    root = calc.stable_singlepoint(STRETCHED_H2, charge=0, multiplicity=1)
    assert root.result.converged
    # Stretched H2 at R=4.0 Bohr has broken-symmetry singlet <S^2> near 0.9-1.0.
    assert 0.8 < root.spin_squared < 1.05
    # Verify _NativeSpinModel.result() forwards spin_squared onto root.result.
    assert root.result.spin_squared is not None
    np.testing.assert_allclose(
        root.result.spin_squared, root.spin_squared, rtol=0.0, atol=1e-12
    )

    # Replay the broken-symmetry state directly through PreparedBatch and check
    # BatchItemResult.spin_squared (and KsDiagnostic.spin_squared for UKS).
    broken_density = np.ascontiguousarray(root.reference.density, dtype=np.float64)
    coordinates = np.ascontiguousarray(
        [pos for _, pos in STRETCHED_H2], dtype=np.float64
    )
    with calc.prepare_batch([STRETCHED_H2], multiplicities=[1]) as batch:
        states = (_native.HfWarmState * 1)(
            _native.HfWarmState(
                struct_size=ctypes.sizeof(_native.HfWarmState),
                abi_version=_native.ABI_VERSION,
            )
        )
        states[0].density = broken_density.ctypes.data_as(
            ctypes.POINTER(ctypes.c_double)
        )
        states[0].density_count = broken_density.size
        states[0].coordinates = coordinates.ctypes.data_as(
            ctypes.POINTER(ctypes.c_double)
        )
        states[0].coordinate_count = coordinates.size
        states[0].energy = float(root.energy)
        states[0].energy_change = 0.0
        states[0].density_rms = 0.0
        states[0].iterations = 0
        states[0].present = 1
        _native.check(
            batch._library,
            batch._library.generativeqc_batch_restore_hf_warm_states(
                batch._batch, states, 1
            ),
        )
        item = batch.execute(properties=("energy",), strict=True).items[0]
        assert item.succeeded and item.converged
        assert item.spin_squared is not None
        assert 0.8 < item.spin_squared < 1.05
        np.testing.assert_allclose(
            item.spin_squared, root.spin_squared, rtol=0.0, atol=1e-10
        )
        if item.ks_diagnostic is not None:
            assert item.ks_diagnostic.spin_squared == item.spin_squared

    _, oracle_s2 = _pyscf_spin_square(
        calc,
        method,
        STRETCHED_H2,
        charge=0,
        multiplicity=1,
        dm0=broken_density,
    )
    np.testing.assert_allclose(item.spin_squared, oracle_s2, rtol=0.0, atol=1e-8)


@pytest.mark.parametrize("method", ("rhf", "pbe-rks"))
def test_closed_shell_spin_squared_is_exact_zero(method: str) -> None:
    """Converged restricted RHF/RKS calculations report exact spin_squared == 0.0."""
    calc = _make_calculator(method, basis="sto-3g", device="cpu")
    result = calc.singlepoint(H2O, charge=0, multiplicity=1, properties=("energy",))
    assert result.converged
    assert result.spin_squared == 0.0
    if result.ks_diagnostic is not None:
        assert result.ks_diagnostic.spin_squared == 0.0


@pytest.mark.parametrize(
    ("method", "systems", "multiplicities"),
    [
        ("rhf", [H2O, STRETCHED_H2], [1, 1]),
        ("pbe-rks", [H2O, STRETCHED_H2], [1, 1]),
        ("uhf", [OH_RADICAL, O2_TRIPLET], [2, 3]),
        ("pbe-uks", [OH_RADICAL, O2_TRIPLET], [2, 3]),
        ("pbe0-d3(bj)-uks", [OH_RADICAL, O2_TRIPLET], [2, 3]),
    ],
)
def test_prepared_batch_spin_squared_matches_singlepoint(
    method: str,
    systems: list[tuple[tuple[str, tuple[float, float, float]], ...]],
    multiplicities: list[int],
) -> None:
    """PreparedBatch item results populate spin_squared identically to Calculator.singlepoint()."""
    calc = _make_calculator(method, basis="sto-3g", device="cpu")
    expected = [
        calc.singlepoint(
            atoms, charge=0, multiplicity=mult, properties=("energy",)
        ).spin_squared
        for atoms, mult in zip(systems, multiplicities, strict=True)
    ]
    with calc.prepare_batch(systems, multiplicities=multiplicities) as batch:
        # Before execution, native C getter reports NOT_IMPLEMENTED and leaves output untouched.
        getter = batch._library.generativeqc_batch_get_spin_squared_v1
        sentinel = ctypes.c_double(-99.5)
        assert (
            getter(batch._batch, 0, ctypes.byref(sentinel))
            == _native.STATUS_NOT_IMPLEMENTED
        )
        assert sentinel.value == -99.5
        assert getter(batch._batch, 0, None) == _native.STATUS_NOT_IMPLEMENTED
        assert (
            getter(batch._batch, len(systems), ctypes.byref(sentinel))
            == _native.STATUS_INVALID_ARGUMENT
        )
        assert (
            getter(None, 0, ctypes.byref(sentinel)) == _native.STATUS_INVALID_ARGUMENT
        )

        batch_result = batch.execute(properties=("energy",), strict=True)
        for idx, (item, ref_s2) in enumerate(
            zip(batch_result.items, expected, strict=True)
        ):
            assert item.succeeded and item.converged
            assert item.spin_squared is not None
            assert ref_s2 is not None
            np.testing.assert_allclose(item.spin_squared, ref_s2, rtol=0.0, atol=1e-12)
            assert getter(batch._batch, idx, None) == _native.STATUS_SUCCESS
            out = ctypes.c_double(-1.0)
            assert (
                getter(batch._batch, idx, ctypes.byref(out)) == _native.STATUS_SUCCESS
            )
            assert out.value == item.spin_squared
            if item.ks_diagnostic is not None:
                assert item.ks_diagnostic.spin_squared == item.spin_squared


@pytest.mark.parametrize("method", ("uhf", "pbe-uks", "rhf", "pbe-rks"))
def test_unconverged_scf_leaves_spin_squared_none(method: str) -> None:
    """Unconverged SCF calculations never publish partial/unconverged <S^2>."""
    unrestricted = method in ("uhf", "pbe-uks")
    atoms = O2_TRIPLET if unrestricted else H2O
    multiplicity = 3 if unrestricted else 1
    calc = _make_calculator(method, basis="sto-3g", device="cpu", max_iterations=1)
    with calc.prepare_batch([atoms], multiplicities=[multiplicity]) as batch:
        batch_result = batch.execute(properties=("energy",), strict=False)
        item = batch_result.items[0]
        assert not item.converged
        assert not item.succeeded
        assert item.spin_squared is None
        if item.ks_diagnostic is not None:
            assert item.ks_diagnostic.spin_squared is None
        getter = batch._library.generativeqc_batch_get_spin_squared_v1
        sentinel = ctypes.c_double(-42.0)
        assert (
            getter(batch._batch, 0, ctypes.byref(sentinel))
            == _native.STATUS_NOT_IMPLEMENTED
        )
        assert sentinel.value == -42.0


def test_calculation_c_api_spin_squared_contract() -> None:
    """Verify generativeqc_calculation_get_spin_squared_v1 status and NULL-probe contracts."""
    calc = _make_calculator("uhf", basis="sto-3g", device="cpu")
    library = calc._library
    getter = library.generativeqc_calculation_get_spin_squared_v1
    sentinel = ctypes.c_double(-123.0)
    assert getter(None, ctypes.byref(sentinel)) == _native.STATUS_INVALID_ARGUMENT
    assert sentinel.value == -123.0

    # Non-mean-field methods (e.g. GFN2-xTB and MP2) leave spin_squared as None.
    xtb_res = Calculator(method="gfn2-xtb", device="cpu").singlepoint(
        H2O, properties=("energy",)
    )
    assert xtb_res.converged
    assert xtb_res.spin_squared is None

    mp2_res = Calculator(
        method="mp2", basis="sto-3g", device="cpu", initial_guess=None
    ).singlepoint(H2O, properties=("energy",))
    assert mp2_res.converged
    assert mp2_res.spin_squared is None


def test_precision_calculator_forwards_spin_squared() -> None:
    """Target-backed PrecisionCalculator preserves Result.spin_squared from native items."""
    from generativeqc import PrecisionCalculator, PrecisionPolicy
    from generativeqc.accuracy import ObservableTarget, TargetAccuracy

    reference = _make_calculator("uhf", basis="sto-3g", device="cpu").singlepoint(
        OH_RADICAL, charge=0, multiplicity=2, properties=("energy",)
    )
    assert reference.converged and reference.spin_squared is not None

    policy = PrecisionPolicy(
        "balanced",
        target=TargetAccuracy(
            (ObservableTarget("energy", "absolute", "Eh", absolute=1e-6),)
        ),
    )
    precision_calc = PrecisionCalculator(
        method="uhf",
        basis="sto-3g",
        basis_representation="spherical",
        device="cpu",
        policy=policy,
        initial_guess=None,
    )
    result = precision_calc.singlepoint(
        OH_RADICAL, charge=0, multiplicity=2, properties=("energy",)
    )
    assert result.converged
    assert result.spin_squared is not None
    np.testing.assert_allclose(
        result.spin_squared, reference.spin_squared, rtol=0.0, atol=1e-8
    )


@pytest.mark.parametrize(
    ("method", "atoms", "multiplicity"),
    [
        ("b2plyp-rks", H2O, 1),
        ("b2plyp-d3(bj)-uks", OH_RADICAL, 2),
    ],
)
def test_double_hybrid_pt2_leaves_spin_squared_none(
    method: str,
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
    multiplicity: int,
) -> None:
    """PT2-correlated double-hybrid KS calculations expose spin_squared as None."""
    calc = _make_calculator(method, basis="sto-3g", device="cpu")
    result = calc.singlepoint(
        atoms, charge=0, multiplicity=multiplicity, properties=("energy",)
    )
    assert result.converged
    assert result.spin_squared is None
    if result.ks_diagnostic is not None:
        assert result.ks_diagnostic.spin_squared is None


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_RESOURCE_CUDA_TEST") != "1",
    reason="requires an explicitly Slurm-allocated GPU",
)
@pytest.mark.parametrize(
    ("method", "atoms", "multiplicity"),
    [
        ("rhf", H2O, 1),
        ("pbe-rks", H2O, 1),
        ("uhf", OH_RADICAL, 2),
        ("uhf", O2_TRIPLET, 3),
        ("pbe-uks", OH_RADICAL, 2),
        ("pbe-uks", O2_TRIPLET, 3),
        ("pbe0-d3(bj)-uks", OH_RADICAL, 2),
    ],
)
def test_cuda_spin_squared_matches_cpu_and_pyscf(
    method: str,
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
    multiplicity: int,
) -> None:
    """CUDA single-point and PreparedBatch <S^2> match CPU and PySCF."""
    cuda_calc = _make_calculator(method, basis="def2-svp", device="cuda")
    cpu_calc = _make_calculator(method, basis="def2-svp", device="cpu")

    cuda_sp = cuda_calc.singlepoint(
        atoms, charge=0, multiplicity=multiplicity, properties=("energy",)
    )
    assert cuda_sp.converged and cuda_sp.executed_backend == "cuda"
    assert cuda_sp.spin_squared is not None

    cpu_sp = cpu_calc.singlepoint(
        atoms, charge=0, multiplicity=multiplicity, properties=("energy",)
    )
    assert cpu_sp.converged and cpu_sp.spin_squared is not None
    np.testing.assert_allclose(
        cuda_sp.spin_squared, cpu_sp.spin_squared, rtol=0.0, atol=1e-8
    )

    with cuda_calc.prepare_batch([atoms], multiplicities=[multiplicity]) as batch:
        batch_item = batch.execute(properties=("energy",), strict=True).items[0]
        assert batch_item.succeeded and batch_item.converged
        assert batch_item.spin_squared is not None
        np.testing.assert_allclose(
            batch_item.spin_squared, cuda_sp.spin_squared, rtol=0.0, atol=1e-10
        )
