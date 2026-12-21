"""Real-GPU CUDA qualification for native periodic GFN2-xTB energy, forces, and stress (P1.4)."""

from __future__ import annotations

import numpy as np
import pytest
from generativeqc import Calculator, Cell
from generativeqc.periodic import StressConvention


def _cuda_gfn2_available() -> bool:
    try:
        calc = Calculator("gfn2-xtb", device="cuda")
        return (
            calc.capabilities.periodic.supported
            and "cuda" in calc.capabilities.periodic.supported_backends
        )
    except (NotImplementedError, RuntimeError):
        return False


pytestmark = pytest.mark.skipif(
    not _cuda_gfn2_available(),
    reason="CUDA periodic GFN2-xTB requires a CUDA-enabled build and live NVIDIA GPU",
)


def _distorted_lif_cell() -> Cell:
    a = 7.60
    lattice = np.array(
        [
            [0.0, 0.5 * a, 0.5 * a],
            [0.5 * a, 0.0, 0.5 * a],
            [0.5 * a, 0.5 * a, 0.0],
        ],
        dtype=np.float64,
    )
    return Cell(
        atoms=[
            ("Li", (0.05, -0.08, 0.03)),
            ("F", (0.5 * a - 0.07, 0.5 * a + 0.06, 0.5 * a - 0.04)),
        ],
        lattice=lattice,
    )


def _distorted_diamond_c_cell() -> Cell:
    a = 6.74
    lattice = np.array(
        [
            [0.0, 0.5 * a, 0.5 * a],
            [0.5 * a, 0.0, 0.5 * a],
            [0.5 * a, 0.5 * a, 0.0],
        ],
        dtype=np.float64,
    )
    return Cell(
        atoms=[
            ("C", (0.04, -0.03, 0.05)),
            ("C", (0.25 * a - 0.06, 0.25 * a + 0.07, 0.25 * a - 0.02)),
        ],
        lattice=lattice,
    )


def _triclinic_h2o_cell() -> Cell:
    lattice = np.array(
        [
            [9.40, 0.65, -0.30],
            [0.45, 8.90, 0.55],
            [-0.35, 0.40, 9.75],
        ],
        dtype=np.float64,
    )
    return Cell(
        atoms=[
            ("O", (1.10, 0.85, 0.90)),
            ("H", (1.22, 2.31, 1.98)),
            ("H", (1.03, -0.52, 2.07)),
        ],
        lattice=lattice,
    )


def _wigner_seitz_boundary_cell() -> Cell:
    lattice = np.diag([8.20, 8.40, 8.60]).astype(np.float64)
    return Cell(
        atoms=[
            ("Li", (0.0, 0.0, 0.0)),
            ("F", (4.09, 0.15, -0.10)),
        ],
        lattice=lattice,
    )


def _single_atom_sc_ne_cell() -> Cell:
    lattice = np.array(
        [
            [5.80, 0.25, -0.10],
            [0.15, 6.10, 0.20],
            [-0.12, 0.18, 5.95],
        ],
        dtype=np.float64,
    )
    return Cell(atoms=[("Ne", (0.3, -0.2, 0.5))], lattice=lattice)


@pytest.mark.parametrize(
    ("fixture_name", "cell"),
    [
        ("ionic_distorted_LiF", _distorted_lif_cell()),
        ("covalent_distorted_diamond_C", _distorted_diamond_c_cell()),
        ("triclinic_polar_H2O", _triclinic_h2o_cell()),
        ("wigner_seitz_boundary_LiF", _wigner_seitz_boundary_cell()),
        ("single_atom_self_image_Ne", _single_atom_sc_ne_cell()),
    ],
)
def test_periodic_gfn2_cuda_matches_cpu_energy_forces_and_stress(
    fixture_name: str, cell: Cell
) -> None:
    cpu = Calculator(
        "gfn2-xtb",
        device="cpu",
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-10,
    )
    cuda = Calculator(
        "gfn2-xtb",
        device="cuda",
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-10,
    )
    ref = cpu.singlepoint(cell, properties=("energy", "forces", "stress"))
    got = cuda.singlepoint(cell, properties=("energy", "forces", "stress"))

    assert got.converged
    assert got.executed_backend == "cuda"
    assert got.periodic is not None
    assert got.periodic.periodic_backend == "cuda"
    assert got.periodic.stress_convention == StressConvention()
    assert ref.forces is not None and got.forces is not None
    assert ref.stress is not None and got.stress is not None

    np.testing.assert_allclose(
        got.energy, ref.energy, atol=1.0e-10, rtol=0.0, err_msg=fixture_name
    )
    np.testing.assert_allclose(
        got.forces, ref.forces, atol=1.0e-9, rtol=0.0, err_msg=fixture_name
    )
    np.testing.assert_allclose(
        got.stress, ref.stress, atol=1.0e-9, rtol=0.0, err_msg=fixture_name
    )
    np.testing.assert_allclose(
        got.stress, got.stress.T, atol=1.0e-11, rtol=0.0, err_msg=fixture_name
    )

    assert ref.periodic is not None
    assert ref.periodic.energy_components is not None
    assert got.periodic.energy_components is not None
    for key in (
        "core",
        "es2",
        "es3",
        "aes2",
        "d4_two_body",
        "d4_atm",
        "repulsion",
        "entropy",
        "internal",
        "total",
    ):
        np.testing.assert_allclose(
            got.periodic.energy_components[key],
            ref.periodic.energy_components[key],
            atol=1.0e-10,
            rtol=0.0,
            err_msg=f"{fixture_name} component {key}",
        )


def test_periodic_gfn2_cuda_batch_and_warm_start_parity() -> None:
    cpu = Calculator(
        "gfn2-xtb",
        device="cpu",
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-10,
    )
    cuda = Calculator(
        "gfn2-xtb",
        device="cuda",
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-10,
    )
    cells = [_distorted_lif_cell(), _triclinic_h2o_cell()]
    refs = [
        cpu.singlepoint(c, properties=("energy", "forces", "stress")) for c in cells
    ]

    with cuda.prepare_batch(cells, warm_start=True) as batch:
        cold = batch.execute(properties=("energy", "forces", "stress"))
        for item, ref in zip(cold.items, refs, strict=True):
            assert item.succeeded
            assert item.converged
            assert item.executed_backend == "cuda"
            assert item.periodic is not None
            assert item.periodic.periodic_backend == "cuda"
            assert item.periodic.stress_convention == StressConvention()
            assert item.forces is not None and ref.forces is not None
            assert item.stress is not None and ref.stress is not None
            np.testing.assert_allclose(item.energy, ref.energy, atol=1.0e-10, rtol=0.0)
            np.testing.assert_allclose(item.forces, ref.forces, atol=1.0e-9, rtol=0.0)
            np.testing.assert_allclose(item.stress, ref.stress, atol=1.0e-9, rtol=0.0)

        # Displaced coordinates at fixed lattice reuse device warm checkpoint.
        disp_coords = [c.positions + np.array([[0.03, -0.02, 0.01]]) for c in cells]
        warm = batch.execute(
            coordinates=disp_coords, properties=("energy", "forces", "stress")
        )
        for idx, item in enumerate(warm.items):
            assert item.succeeded
            assert item.warm_start_used
            ref_disp = cpu.singlepoint(
                cells[idx].with_positions(disp_coords[idx]),
                properties=("energy", "forces", "stress"),
            )
            assert item.forces is not None and ref_disp.forces is not None
            assert item.stress is not None and ref_disp.stress is not None
            np.testing.assert_allclose(
                item.energy, ref_disp.energy, atol=1.0e-10, rtol=0.0
            )
            np.testing.assert_allclose(
                item.forces, ref_disp.forces, atol=1.0e-9, rtol=0.0
            )
            np.testing.assert_allclose(
                item.stress, ref_disp.stress, atol=1.0e-9, rtol=0.0
            )


def test_periodic_gfn2_cuda_independent_finite_difference_forces_and_stress() -> None:
    """Verify CUDA analytic forces and Cauchy stress against CUDA centered finite differences."""
    cuda = Calculator(
        "gfn2-xtb",
        device="cuda",
        energy_tolerance=1.0e-12,
        density_tolerance=1.0e-10,
    )
    cell = _triclinic_h2o_cell()
    analytic = cuda.singlepoint(cell, properties=("energy", "forces", "stress"))
    assert analytic.converged
    assert analytic.forces is not None
    assert analytic.stress is not None

    # Centered coordinate finite-difference forces.
    h_pos = 1.0e-4
    base_pos = cell.positions
    fd_forces = np.zeros_like(base_pos)
    for atom_idx in range(base_pos.shape[0]):
        for axis in range(3):
            pos_p = base_pos.copy()
            pos_m = base_pos.copy()
            pos_p[atom_idx, axis] += h_pos
            pos_m[atom_idx, axis] -= h_pos
            ep = cuda.singlepoint(
                cell.with_positions(pos_p), properties=("energy",)
            ).energy
            em = cuda.singlepoint(
                cell.with_positions(pos_m), properties=("energy",)
            ).energy
            fd_forces[atom_idx, axis] = -(ep - em) / (2.0 * h_pos)
    np.testing.assert_allclose(analytic.forces, fd_forces, atol=1.0e-6, rtol=0.0)

    # Centered homogeneous finite-strain Cauchy stress under A' = A @ (I + eps^T), r' = r @ (I + eps^T).
    h_eps = 1.0e-5
    base_lat = cell.lattice_matrix
    vol = abs(float(np.linalg.det(base_lat)))
    fd_stress = np.zeros((3, 3), dtype=np.float64)
    for alpha in range(3):
        for beta in range(3):
            eps_p = np.zeros((3, 3), dtype=np.float64)
            eps_p[alpha, beta] = h_eps
            fp = np.eye(3, dtype=np.float64) + eps_p.T
            fm = np.eye(3, dtype=np.float64) - eps_p.T
            cell_p = Cell(
                atoms=[
                    (atom.atomic_number, tuple(pos))
                    for atom, pos in zip(cell.atoms, base_pos @ fp, strict=True)
                ],
                lattice=base_lat @ fp,
            )
            cell_m = Cell(
                atoms=[
                    (atom.atomic_number, tuple(pos))
                    for atom, pos in zip(cell.atoms, base_pos @ fm, strict=True)
                ],
                lattice=base_lat @ fm,
            )
            ep = cuda.singlepoint(cell_p, properties=("energy",)).energy
            em = cuda.singlepoint(cell_m, properties=("energy",)).energy
            fd_stress[alpha, beta] = (ep - em) / (2.0 * h_eps * vol)
    np.testing.assert_allclose(analytic.stress, fd_stress, atol=1.0e-6, rtol=0.0)
    np.testing.assert_allclose(
        analytic.stress, analytic.stress.T, atol=1.0e-11, rtol=0.0
    )


def test_periodic_gfn2_cuda_fail_closed_contracts() -> None:
    """CUDA periodic GFN2 must preserve fail-closed neutral-cell and molecular-stress guards."""
    cuda = Calculator("gfn2-xtb", device="cuda")
    charged = Cell(
        atoms=[("Li", (0.0, 0.0, 0.0)), ("F", (3.8, 3.8, 3.8))],
        lattice=np.diag([7.6, 7.6, 7.6]),
        charge=1,
    )
    with pytest.raises(NotImplementedError):
        cuda.singlepoint(charged)
    with pytest.raises(NotImplementedError):
        cuda.prepare_batch([charged])
    with pytest.raises(ValueError, match="does not support properties: 'stress'"):
        cuda.singlepoint(
            [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.4))],
            properties=("energy", "stress"),
        )
