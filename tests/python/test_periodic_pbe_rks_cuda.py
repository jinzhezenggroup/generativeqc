"""Native CUDA Gamma-point periodic all-electron RKS PBE energy, forces, and stress qualification (Issue #805 P2.2/P3.3)."""

from __future__ import annotations

import dataclasses
import json
import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generativeqc import (
    Atom,
    Calculator,
    Cell,
    PrecisionCalculator,
)
from generativeqc.basis import BasisProvenance, BasisSet, BasisShell, ElementBasis
from generativeqc.periodic import KPointSampling, OccupationMetadata, StressConvention

if TYPE_CHECKING:
    from collections.abc import Callable

ANGSTROM_TO_BOHR = 1.0 / 0.529177210903


def _cuda_available() -> bool:
    """Probe CUDA runtime availability independently of periodic PBE admission."""
    try:
        calc = Calculator("rhf", basis="sto-3g", device="cuda")
        calc.singlepoint(
            [Atom("H", (0.0, 0.0, 0.0)), Atom("H", (0.0, 0.0, 1.4))],
            properties=("energy",),
        )
        return True
    except (RuntimeError, OSError, NotImplementedError, ValueError):
        return False


CUDA_AVAILABLE = _cuda_available()
pytestmark = pytest.mark.skipif(
    not CUDA_AVAILABLE, reason="CUDA runtime/device not available"
)


def _h2_cubic_cell(box_bohr: float = 8.0) -> Cell:
    return Cell(
        atoms=[Atom("H", (0.0, 0.0, 0.0)), Atom("H", (0.0, 0.0, 1.4))],
        lattice=np.eye(3) * box_bohr,
        pbc=(True, True, True),
    )


def _lih_cubic_cell(box_bohr: float = 8.0) -> Cell:
    return Cell(
        atoms=[Atom("Li", (0.0, 0.0, 0.0)), Atom("H", (0.0, 0.0, 3.0))],
        lattice=np.eye(3) * box_bohr,
        pbc=(True, True, True),
    )


def _triclinic_h2o_cell() -> Cell:
    return Cell(
        atoms=[
            Atom("O", (1.0, 1.0, 1.0)),
            Atom("H", (2.43, 2.11, 1.0)),
            Atom("H", (-0.43, 2.11, 1.0)),
        ],
        lattice=np.array(
            [
                [9.0, 0.5, 0.2],
                [0.3, 8.5, 0.4],
                [0.1, 0.2, 9.2],
            ],
            dtype=np.float64,
        ),
        pbc=(True, True, True),
    )


def _diamond_primitive_cell() -> Cell:
    a = 3.5668 * ANGSTROM_TO_BOHR
    return Cell(
        atoms=[
            Atom("C", (0.0, 0.0, 0.0)),
            Atom("C", (0.25 * a, 0.25 * a, 0.25 * a)),
        ],
        lattice=np.array(
            [
                [0.0, 0.5 * a, 0.5 * a],
                [0.5 * a, 0.0, 0.5 * a],
                [0.5 * a, 0.5 * a, 0.0],
            ],
            dtype=np.float64,
        ),
        pbc=(True, True, True),
    )


def _distorted_diamond_cell() -> Cell:
    a = 3.5668 * ANGSTROM_TO_BOHR
    return Cell(
        atoms=[
            Atom("C", (0.0, 0.0, 0.0)),
            Atom("C", (0.27 * a, 0.23 * a, 0.25 * a)),
        ],
        lattice=np.array(
            [
                [0.0, 0.5 * a, 0.5 * a],
                [0.5 * a, 0.0, 0.5 * a],
                [0.5 * a, 0.5 * a, 0.0],
            ],
            dtype=np.float64,
        ),
        pbc=(True, True, True),
    )


def test_periodic_pbe_cuda_capabilities_and_metadata_contract() -> None:
    calc = Calculator("pbe-rks", basis="sto-3g", device="cuda")
    pcaps = calc.capabilities.periodic
    assert pcaps.supported is True
    assert pcaps.supported_dimensionalities == frozenset({3})
    assert pcaps.supported_properties == frozenset({"energy", "forces", "stress"})
    assert pcaps.supported_backends == frozenset({"cuda"})
    assert pcaps.supports_gamma_only is True
    assert pcaps.supports_kpoints is False
    assert pcaps.supports_metallic_occupations is False
    assert pcaps.supports_exact_exchange is False

    cell = _h2_cubic_cell()
    res = calc.singlepoint(cell, properties=("energy",))
    assert res.converged is True
    assert res.executed_backend == "cuda"
    assert res.forces is None
    assert res.stress is None
    assert res.periodic is not None
    assert res.periodic.cell_identity == cell.cell_identity
    assert res.periodic.kpoints == KPointSampling.gamma()
    assert res.periodic.occupations == OccupationMetadata(
        scheme="fixed",
        electronic_temperature_k=0.0,
        objective="internal_energy",
    )
    assert res.periodic.periodic_backend == "cuda"
    assert res.periodic.stress_convention is None
    assert math.isclose(
        res.periodic.volume_bohr3, cell.volume, rel_tol=0.0, abs_tol=1e-12
    )

    res_all = calc.singlepoint(cell, properties=("energy", "forces", "stress"))
    assert res_all.converged is True
    assert res_all.executed_backend == "cuda"
    assert res_all.forces is not None
    assert res_all.forces.shape == (2, 3)
    assert res_all.stress is not None
    assert res_all.stress.shape == (3, 3)
    assert res_all.periodic is not None
    assert res_all.periodic.stress_convention == StressConvention()
    assert np.allclose(res_all.stress, res_all.stress.T, atol=1e-12)
    assert np.max(np.abs(np.sum(res_all.forces, axis=0))) < 1e-11


@pytest.mark.parametrize(
    ("name", "cell_fn", "basis", "aux"),
    [
        ("h2_sto3g_etb", _h2_cubic_cell, "sto-3g", None),
        ("h2_sto3g_jkfit", _h2_cubic_cell, "sto-3g", "def2-universal-jkfit"),
        ("h2_def2_svp_jkfit", _h2_cubic_cell, "def2-svp", "def2-universal-jkfit"),
        ("triclinic_h2o_etb", _triclinic_h2o_cell, "sto-3g", None),
        ("triclinic_h2o_jkfit", _triclinic_h2o_cell, "sto-3g", "def2-universal-jkfit"),
        ("lih_sto3g_jkfit", _lih_cubic_cell, "sto-3g", "def2-universal-jkfit"),
        ("diamond_c_jkfit", _diamond_primitive_cell, "sto-3g", "def2-universal-jkfit"),
        (
            "distorted_diamond_c_jkfit",
            _distorted_diamond_cell,
            "sto-3g",
            "def2-universal-jkfit",
        ),
    ],
)
def test_periodic_pbe_cuda_cpu_parity(
    name: str,
    cell_fn: Callable[[], Cell],
    basis: str,
    aux: str | None,
) -> None:
    cell = cell_fn()
    df_mode = "auto" if aux is not None else "none"
    cpu_calc = Calculator(
        "pbe-rks",
        basis=basis,
        device="cpu",
        density_fitting=df_mode,
        auxiliary_basis=aux,
    )
    cuda_calc = Calculator(
        "pbe-rks",
        basis=basis,
        device="cuda",
        density_fitting=df_mode,
        auxiliary_basis=aux,
    )
    cpu_res = cpu_calc.singlepoint(cell, properties=("energy", "forces", "stress"))
    cuda_res = cuda_calc.singlepoint(cell, properties=("energy", "forces", "stress"))
    assert cpu_res.converged is True
    assert cuda_res.converged is True
    assert cuda_res.executed_backend == "cuda"
    assert cpu_res.forces is not None
    assert cuda_res.forces is not None
    assert cpu_res.stress is not None
    assert cuda_res.stress is not None
    assert abs(cuda_res.energy - cpu_res.energy) < 1.0e-9, (
        f"{name}: CUDA={cuda_res.energy:.12f} vs CPU={cpu_res.energy:.12f} "
        f"(diff={cuda_res.energy - cpu_res.energy:+.2e})"
    )
    max_force_diff = float(np.max(np.abs(cuda_res.forces - cpu_res.forces)))
    assert max_force_diff < 1.0e-8, (
        f"{name}: max|F_cuda - F_cpu| = {max_force_diff:.2e} Ha/Bohr"
    )
    max_stress_diff = float(np.max(np.abs(cuda_res.stress - cpu_res.stress)))
    assert max_stress_diff < 1.0e-9, (
        f"{name}: max|S_cuda - S_cpu| = {max_stress_diff:.2e} Ha/Bohr^3"
    )
    assert np.max(np.abs(np.sum(cuda_res.forces, axis=0))) < 1.0e-11
    assert np.allclose(cuda_res.stress, cuda_res.stress.T, atol=1.0e-12)


@pytest.mark.parametrize(
    ("name", "cell_fn", "aux"),
    [
        ("h2_sto3g_jkfit", _h2_cubic_cell, "def2-universal-jkfit"),
        ("triclinic_h2o_etb", _triclinic_h2o_cell, None),
    ],
)
def test_periodic_pbe_cuda_forces_and_stress_match_fd(
    name: str,
    cell_fn: Callable[[], Cell],
    aux: str | None,
) -> None:
    cell = cell_fn()
    df_mode = "auto" if aux is not None else "none"
    calc = Calculator(
        "pbe-rks",
        basis="sto-3g",
        device="cuda",
        density_fitting=df_mode,
        auxiliary_basis=aux,
    )
    res = calc.singlepoint(cell, properties=("energy", "forces", "stress"))
    assert res.forces is not None
    assert res.stress is not None

    # Centered finite-difference nuclear forces on atom 0.
    h_pos = 1.0e-4
    fd_force_0 = np.zeros(3, dtype=np.float64)
    for axis in range(3):
        pos_p = cell.positions.copy()
        pos_m = cell.positions.copy()
        pos_p[0, axis] += h_pos
        pos_m[0, axis] -= h_pos
        ep = calc.singlepoint(cell.with_positions(pos_p), properties=("energy",)).energy
        em = calc.singlepoint(cell.with_positions(pos_m), properties=("energy",)).energy
        fd_force_0[axis] = -(ep - em) / (2.0 * h_pos)
    force_err = float(np.max(np.abs(res.forces[0] - fd_force_0)))
    assert force_err < 1.5e-5, (
        f"{name}: CUDA analytic vs FD force error = {force_err:.2e} Ha/Bohr"
    )

    # Centered finite-strain Cauchy stress (xx and xz components).
    h_eps = 1.0e-5
    lat = cell.lattice_matrix
    pos = cell.positions
    vol = cell.volume
    for a, b in ((0, 0), (0, 2)):
        eps = np.zeros((3, 3), dtype=np.float64)
        if a == b:
            eps[a, a] = h_eps
        else:
            eps[a, b] = 0.5 * h_eps
            eps[b, a] = 0.5 * h_eps
        fp = np.eye(3) + eps
        fm = np.eye(3) - eps
        cp = cell.with_lattice(lat @ fp.T).with_positions(pos @ fp.T)
        cm = cell.with_lattice(lat @ fm.T).with_positions(pos @ fm.T)
        ep = calc.singlepoint(cp, properties=("energy",)).energy
        em = calc.singlepoint(cm, properties=("energy",)).energy
        s_fd = (ep - em) / (2.0 * h_eps * vol)
        stress_err = abs(float(res.stress[a, b]) - s_fd)
        assert stress_err < 1.0e-7, (
            f"{name}: CUDA analytic vs FD stress[{a},{b}] error = {stress_err:.2e} Ha/Bohr^3"
        )


def test_periodic_pbe_cuda_spherical_aux_and_symmetries() -> None:
    h2o = _triclinic_h2o_cell()
    base = Calculator(
        "pbe-rks",
        basis="sto-3g",
        device="cuda",
        density_fitting="auto",
        auxiliary_basis="def2-universal-jkfit",
    )
    sph_aux = dataclasses.replace(base._auxiliary_basis, representation="spherical")
    cuda_sph = Calculator(
        "pbe-rks",
        basis="sto-3g",
        device="cuda",
        density_fitting="auto",
        auxiliary_basis=sph_aux,
    )
    e_ref = cuda_sph.singlepoint(h2o, properties=("energy",)).energy
    assert abs(e_ref - (-75.2247977146)) < 5.0e-6

    # Rigid translation + integer lattice wrapping + unimodular lattice transform.
    translated = h2o.with_positions(h2o.positions + np.array([1.7, -2.3, 0.9]))
    e_trans = cuda_sph.singlepoint(translated, properties=("energy",)).energy
    assert abs(e_trans - e_ref) < 1.0e-7

    lat = h2o.lattice_matrix
    wrapped_pos = h2o.positions.copy()
    wrapped_pos[0] += lat[0] - 2.0 * lat[1]
    e_wrap = cuda_sph.singlepoint(
        h2o.with_positions(wrapped_pos), properties=("energy",)
    ).energy
    assert abs(e_wrap - e_ref) < 1.0e-7

    u = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    e_uni = cuda_sph.singlepoint(
        h2o.with_lattice(u @ lat), properties=("energy",)
    ).energy
    assert abs(e_uni - e_ref) < 1.0e-6


def test_periodic_pbe_cuda_fail_closed_guards() -> None:
    cell = _h2_cubic_cell()
    calc = Calculator("pbe-rks", basis="sto-3g", device="cuda")

    with pytest.raises(NotImplementedError):
        calc.prepare_batch([cell])
    with pytest.raises(NotImplementedError):
        calc.singlepoint_components(cell)
    with pytest.raises(NotImplementedError):
        calc.check_stability(cell)

    charged_cell = Cell(
        atoms=[Atom("H", (0.0, 0.0, 0.0)), Atom("H", (0.0, 0.0, 1.4))],
        lattice=np.eye(3) * 8.0,
        charge=1,
        multiplicity=2,
    )
    with pytest.raises(NotImplementedError, match="neutral"):
        calc.singlepoint(charged_cell, properties=("energy",))

    triplet_cell = Cell(
        atoms=[Atom("H", (0.0, 0.0, 0.0)), Atom("H", (0.0, 0.0, 1.4))],
        lattice=np.eye(3) * 8.0,
        charge=0,
        multiplicity=3,
    )
    with pytest.raises(NotImplementedError, match="singlet"):
        calc.singlepoint(triplet_cell, properties=("energy",))

    for method in ("b3lyp-rks", "pbe0-rks", "r2scan-rks", "pbe-d4-rks"):
        other = Calculator(method, basis="sto-3g", device="cuda")
        assert other.capabilities.periodic.supported is False
        with pytest.raises(NotImplementedError):
            other.singlepoint(cell, properties=("energy",))

    mixed_calc = Calculator("pbe-rks", basis="sto-3g", device="cuda", precision="auto")
    assert mixed_calc.capabilities.periodic.supported is False
    with pytest.raises(NotImplementedError):
        mixed_calc.singlepoint(cell, properties=("energy",))

    prec = PrecisionCalculator(method="pbe-rks", basis="sto-3g", device="cuda")
    assert prec.capabilities.periodic.supported is False
    with pytest.raises(NotImplementedError):
        prec.singlepoint(cell)  # type: ignore[arg-type]

    ecp_basis = BasisSet(
        "synthetic-periodic-ecp-cuda",
        (
            ElementBasis(
                4,
                (BasisShell(0, ("0.7",), (("1.0",),)),),
                ecp_core_electrons=2,
                ecp_data=json.dumps(
                    [
                        {
                            "ecp_type": "scalar_ecp",
                            "angular_momentum": [0],
                            "r_exponents": [2],
                            "gaussian_exponents": ["0.8"],
                            "coefficients": [["-2.0"]],
                        }
                    ]
                ),
            ),
        ),
        BasisProvenance("synthetic test", "1", "CC0", "0" * 64),
    )
    ecp_cell = Cell(
        atoms=[Atom("Be", (0.0, 0.0, 0.0))],
        lattice=np.eye(3) * 10.0,
    )
    ecp_calc = Calculator("pbe-rks", basis=ecp_basis, device="cuda")
    with pytest.raises(NotImplementedError, match="effective core potentials"):
        ecp_calc.singlepoint(ecp_cell, properties=("energy",))
