"""Native CPU and CUDA Gamma-point periodic all-electron RKS r2SCAN energy, forces, and stress qualification (Issue #805 P3.4)."""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generativeqc import Atom, Calculator, Cell
from generativeqc.periodic import KPointSampling, OccupationMetadata, StressConvention

if TYPE_CHECKING:
    from collections.abc import Callable

ANGSTROM_TO_BOHR = 1.0 / 0.529177210903


def _cuda_available() -> bool:
    try:
        probe = Calculator("rhf", basis="sto-3g", device="cuda")
        res = probe.singlepoint(
            [Atom("H", (0.0, 0.0, 0.0)), Atom("H", (0.0, 0.0, 1.4))],
            properties=("energy",),
        )
        return res.executed_backend == "cuda"
    except (RuntimeError, OSError, NotImplementedError, ValueError):
        return False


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


def test_periodic_r2scan_capabilities_and_metadata_contract() -> None:
    calc = Calculator("r2scan-rks", basis="sto-3g", device="cpu")
    pcaps = calc.capabilities.periodic
    assert pcaps.supported is True
    assert pcaps.supported_dimensionalities == frozenset({3})
    assert pcaps.supported_properties == frozenset({"energy", "forces", "stress"})
    assert pcaps.supported_backends == frozenset({"cpu"})
    assert pcaps.supports_gamma_only is True
    assert pcaps.supports_kpoints is True
    assert pcaps.supports_metallic_occupations is True
    assert pcaps.supports_exact_exchange is False

    cell = _h2_cubic_cell()
    res = calc.singlepoint(cell, properties=("energy", "forces", "stress"))
    assert res.converged is True
    assert res.executed_backend == "cpu"
    assert res.forces is not None and res.forces.shape == (2, 3)
    assert res.stress is not None and res.stress.shape == (3, 3)
    assert res.periodic is not None
    assert res.periodic.cell_identity == cell.cell_identity
    assert res.periodic.kpoints == KPointSampling.gamma()
    assert res.periodic.occupations == OccupationMetadata(
        scheme="fixed",
        electronic_temperature_k=0.0,
        objective="internal_energy",
    )
    assert res.periodic.periodic_backend == "cpu"
    assert res.periodic.stress_convention == StressConvention()
    assert math.isclose(
        res.periodic.volume_bohr3, cell.volume, rel_tol=0.0, abs_tol=1e-12
    )
    assert np.max(np.abs(np.sum(res.forces, axis=0))) < 1e-11
    np.testing.assert_allclose(res.stress, res.stress.T, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize(
    ("name", "cell_fn", "basis", "pyscf_energy", "tol"),
    [
        ("h2_sto3g_jkfit", _h2_cubic_cell, "sto-3g", -1.165806246211, 5.0e-6),
        ("h2_def2svp_jkfit", _h2_cubic_cell, "def2-svp", -1.176322319769, 1.0e-5),
        (
            "triclinic_h2o_jkfit",
            _triclinic_h2o_cell,
            "sto-3g",
            -75.286131933034,
            2.0e-5,
        ),
        ("lih_sto3g_jkfit", _lih_cubic_cell, "sto-3g", -8.016383950698, 5.0e-5),
        (
            "diamond_c_jkfit",
            _diamond_primitive_cell,
            "sto-3g",
            -74.088053563123,
            5.0e-5,
        ),
    ],
)
def test_periodic_r2scan_cpu_matches_pyscf_pbc_oracle(
    name: str,
    cell_fn: Callable[[], Cell],
    basis: str,
    pyscf_energy: float,
    tol: float,
) -> None:
    cell = cell_fn()
    base = Calculator(
        "r2scan-rks",
        basis=basis,
        device="cpu",
        density_fitting="auto",
        auxiliary_basis="def2-universal-jkfit",
    )
    assert base._auxiliary_basis is not None
    sph_aux = dataclasses.replace(base._auxiliary_basis, representation="spherical")
    calc = Calculator(
        "r2scan-rks",
        basis=basis,
        device="cpu",
        density_fitting="auto",
        auxiliary_basis=sph_aux,
    )
    res = calc.singlepoint(cell, properties=("energy",))
    assert res.converged is True
    err = abs(res.energy - pyscf_energy)
    assert err < tol, (
        f"{name}: GenerativeQC={res.energy:.12f} vs PySCF={pyscf_energy:.12f} "
        f"(diff={res.energy - pyscf_energy:+.2e} Ha)"
    )


@pytest.mark.parametrize(
    ("name", "cell_fn", "basis", "aux", "force_tol", "stress_tol"),
    [
        # Place the heaviest FD cases first so pytest-xdist worksteal launches
        # them immediately on dedicated workers instead of tail-queuing them.
        (
            # Dense covalent distorted diamond uses full-rank ETB auxiliary
            # fitting for strict finite-strain FD verification; diffuse
            # def2-universal-jkfit modes cross the RS-GDF metric rank cutoff
            # under strain in this 76 Bohr^3 cell and are covered separately by
            # the PySCF energy and CUDA-vs-CPU analytic parity tests.
            "distorted_diamond_c_etb",
            _distorted_diamond_cell,
            "sto-3g",
            None,
            3.0e-5,
            2.0e-7,
        ),
        (
            "lih_sto3g_jkfit",
            _lih_cubic_cell,
            "sto-3g",
            "def2-universal-jkfit",
            2.5e-5,
            5.0e-7,
        ),
        ("h2_sto3g_etb", _h2_cubic_cell, "sto-3g", None, 1.5e-5, 1.0e-7),
        (
            "h2_sto3g_jkfit",
            _h2_cubic_cell,
            "sto-3g",
            "def2-universal-jkfit",
            1.5e-5,
            1.0e-7,
        ),
        (
            "h2_def2svp_jkfit",
            _h2_cubic_cell,
            "def2-svp",
            "def2-universal-jkfit",
            1.5e-5,
            1.0e-7,
        ),
        (
            "triclinic_h2o_etb",
            _triclinic_h2o_cell,
            "sto-3g",
            None,
            2.0e-5,
            2.0e-7,
        ),
        (
            "triclinic_h2o_jkfit",
            _triclinic_h2o_cell,
            "sto-3g",
            "def2-universal-jkfit",
            2.0e-5,
            2.0e-7,
        ),
    ],
)
def test_periodic_r2scan_cpu_forces_and_stress_match_fd(
    name: str,
    cell_fn: Callable[[], Cell],
    basis: str,
    aux: str | None,
    force_tol: float,
    stress_tol: float,
) -> None:
    cell = cell_fn()
    df_mode = "auto" if aux is not None else "none"
    calc = Calculator(
        "r2scan-rks",
        basis=basis,
        device="cpu",
        density_fitting=df_mode,
        auxiliary_basis=aux,
    )
    res = calc.singlepoint(cell, properties=("energy", "forces", "stress"))
    assert res.converged is True
    assert res.forces is not None
    assert res.stress is not None
    assert np.max(np.abs(np.sum(res.forces, axis=0))) < 1.0e-11
    np.testing.assert_allclose(res.stress, res.stress.T, rtol=0.0, atol=1.0e-12)

    # Centered FD forces on atom 0.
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
    assert force_err < force_tol, (
        f"{name}: analytic vs FD force error = {force_err:.2e} Ha/Bohr"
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
        ep = calc.singlepoint(
            cell.with_lattice(lat @ fp.T).with_positions(pos @ fp.T),
            properties=("energy",),
        ).energy
        em = calc.singlepoint(
            cell.with_lattice(lat @ fm.T).with_positions(pos @ fm.T),
            properties=("energy",),
        ).energy
        s_fd = (ep - em) / (2.0 * h_eps * vol)
        stress_err = abs(float(res.stress[a, b]) - s_fd)
        assert stress_err < stress_tol, (
            f"{name}: analytic vs FD stress[{a},{b}] error = {stress_err:.2e} Ha/Bohr^3 "
            f"(ana={res.stress[a, b]:.10f}, fd={s_fd:.10f})"
        )


def test_periodic_r2scan_cpu_physical_symmetries() -> None:
    cell = _triclinic_h2o_cell()
    calc = Calculator(
        "r2scan-rks",
        basis="sto-3g",
        device="cpu",
        density_fitting="auto",
        auxiliary_basis="def2-universal-jkfit",
    )
    base = calc.singlepoint(cell, properties=("energy", "forces", "stress"))
    assert base.forces is not None and base.stress is not None

    # 1. Rigid translation invariance.
    res_t = calc.singlepoint(
        cell.with_positions(cell.positions + np.array([1.7, -2.3, 0.9])),
        properties=("energy", "forces", "stress"),
    )
    assert res_t.forces is not None and res_t.stress is not None
    assert abs(res_t.energy - base.energy) < 1.0e-6
    np.testing.assert_allclose(res_t.forces, base.forces, rtol=0.0, atol=2.0e-5)
    np.testing.assert_allclose(res_t.stress, base.stress, rtol=0.0, atol=2.0e-6)

    # 2. Lattice-image wrapping invariance.
    wrapped = cell.positions.copy()
    wrapped[0] += cell.lattice_matrix[0] - 2.0 * cell.lattice_matrix[1]
    res_w = calc.singlepoint(
        cell.with_positions(wrapped),
        properties=("energy", "forces", "stress"),
    )
    assert res_w.forces is not None and res_w.stress is not None
    assert abs(res_w.energy - base.energy) < 1.0e-6
    np.testing.assert_allclose(res_w.forces, base.forces, rtol=0.0, atol=2.0e-5)
    np.testing.assert_allclose(res_w.stress, base.stress, rtol=0.0, atol=2.0e-6)

    # 3. 3-D rotation equivariance.
    theta = 0.57
    phi = -0.39
    rz = np.array(
        [
            [math.cos(theta), -math.sin(theta), 0.0],
            [math.sin(theta), math.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(phi), -math.sin(phi)],
            [0.0, math.sin(phi), math.cos(phi)],
        ],
        dtype=np.float64,
    )
    rot = rz @ rx
    rotated = cell.with_lattice(cell.lattice_matrix @ rot.T).with_positions(
        cell.positions @ rot.T
    )
    res_r = calc.singlepoint(rotated, properties=("energy", "forces", "stress"))
    assert res_r.forces is not None and res_r.stress is not None
    assert abs(res_r.energy - base.energy) < 5.0e-6
    np.testing.assert_allclose(res_r.forces, base.forces @ rot.T, rtol=0.0, atol=5.0e-5)
    np.testing.assert_allclose(
        res_r.stress, rot @ base.stress @ rot.T, rtol=0.0, atol=5.0e-6
    )


@pytest.mark.skipif(not _cuda_available(), reason="CUDA runtime/device not available")
@pytest.mark.parametrize(
    ("name", "cell_fn", "basis", "aux"),
    [
        ("h2_sto3g_etb", _h2_cubic_cell, "sto-3g", None),
        ("h2_sto3g_jkfit", _h2_cubic_cell, "sto-3g", "def2-universal-jkfit"),
        ("h2_def2svp_jkfit", _h2_cubic_cell, "def2-svp", "def2-universal-jkfit"),
        ("triclinic_h2o_etb", _triclinic_h2o_cell, "sto-3g", None),
        ("triclinic_h2o_jkfit", _triclinic_h2o_cell, "sto-3g", "def2-universal-jkfit"),
        ("lih_sto3g_jkfit", _lih_cubic_cell, "sto-3g", "def2-universal-jkfit"),
        (
            "distorted_diamond_c_jkfit",
            _distorted_diamond_cell,
            "sto-3g",
            "def2-universal-jkfit",
        ),
    ],
)
def test_periodic_r2scan_cuda_cpu_parity(
    name: str,
    cell_fn: Callable[[], Cell],
    basis: str,
    aux: str | None,
) -> None:
    cell = cell_fn()
    df_mode = "auto" if aux is not None else "none"
    cpu_calc = Calculator(
        "r2scan-rks",
        basis=basis,
        device="cpu",
        density_fitting=df_mode,
        auxiliary_basis=aux,
    )
    cuda_calc = Calculator(
        "r2scan-rks",
        basis=basis,
        device="cuda",
        density_fitting=df_mode,
        auxiliary_basis=aux,
    )
    assert cuda_calc.capabilities.periodic.supported_properties == frozenset(
        {"energy", "forces", "stress"}
    )
    cpu_res = cpu_calc.singlepoint(cell, properties=("energy", "forces", "stress"))
    cuda_res = cuda_calc.singlepoint(cell, properties=("energy", "forces", "stress"))
    assert cpu_res.converged is True
    assert cuda_res.converged is True
    assert cuda_res.executed_backend == "cuda"
    assert cpu_res.forces is not None and cuda_res.forces is not None
    assert cpu_res.stress is not None and cuda_res.stress is not None
    assert abs(cuda_res.energy - cpu_res.energy) < 1.0e-8, (
        f"{name}: CUDA={cuda_res.energy:.12f} vs CPU={cpu_res.energy:.12f} "
        f"(diff={cuda_res.energy - cpu_res.energy:+.2e})"
    )
    force_diff = float(np.max(np.abs(cuda_res.forces - cpu_res.forces)))
    assert force_diff < 1.0e-7, (
        f"{name}: max|F_cuda - F_cpu| = {force_diff:.2e} Ha/Bohr"
    )
    stress_diff = float(np.max(np.abs(cuda_res.stress - cpu_res.stress)))
    assert stress_diff < 1.0e-8, (
        f"{name}: max|S_cuda - S_cpu| = {stress_diff:.2e} Ha/Bohr^3"
    )
    assert np.max(np.abs(np.sum(cuda_res.forces, axis=0))) < 1.0e-11
    np.testing.assert_allclose(
        cuda_res.stress, cuda_res.stress.T, rtol=0.0, atol=1.0e-12
    )


def test_periodic_r2scan_rejects_triplet_before_native_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Open-shell periodic r2SCAN cells must fail closed before native context creation."""
    calc = Calculator("r2scan-rks", basis="sto-3g", device="cpu")
    triplet_cell = Cell(
        atoms=[Atom("H", (0.0, 0.0, 0.0)), Atom("H", (0.0, 0.0, 1.4))],
        lattice=np.eye(3) * 8.0,
        charge=0,
        multiplicity=3,
    )

    def _forbid_native(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("native allocation should not run on invalid spin")

    monkeypatch.setattr(calc, "_create_native_system", _forbid_native)
    monkeypatch.setattr(calc._library, "generativeqc_context_create", _forbid_native)
    with pytest.raises(NotImplementedError, match="closed-shell"):
        calc.singlepoint(triplet_cell, properties=("energy",))
