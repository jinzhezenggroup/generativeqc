"""Tests for CPU general Brillouin-zone k-point periodic RKS (PBE and r2SCAN).

Verifies:
1. ``KPointSampling`` mesh/explicit constructors and fail-closed validation.
2. Independent PySCF 2.14.0 PBC ``KRKS`` RS-GDF energy parity across crystals
   and k-meshes for both ``pbe-rks`` and ``r2scan-rks``.
3. Exact Bloch supercell-folding equivalence between a 2x1x1 k-point mesh on a
   primitive cell and a Gamma-only calculation on the 2x1x1 supercell (energy,
   analytic forces, and analytic Cauchy stress).
4. Exact Gamma-limit parity, reciprocal-lattice shift invariance (k -> k + G),
   and time-reversal symmetry (k -> -k).
5. Analytic atomic forces and analytic Cauchy stress against centered finite
   differences at general complex k-points for both PBE and r2SCAN.
6. Fail-closed guards on finite molecules, invalid types, and non-admitted
   periodic methods.
"""

from __future__ import annotations

import numpy as np
import pytest
from generativeqc import Atom, Calculator, Cell
from generativeqc.periodic import KPointSampling

BOHR_PER_ANGSTROM = 1.0 / 0.529177210903


def _h2_cubic_cell(a: float = 6.0, *, distorted: bool = False) -> Cell:
    if distorted:
        return Cell(
            atoms=(("H", (0.12, -0.08, 0.05)), ("H", (0.27, 0.14, 1.48))),
            lattice=np.array(
                [
                    [a, 0.35, -0.20],
                    [0.25, a + 0.30, 0.15],
                    [-0.15, 0.22, a - 0.25],
                ],
                dtype=np.float64,
            ),
            pbc=(True, True, True),
        )
    return Cell(
        atoms=(("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.4))),
        lattice=np.diag([a, a, a]),
        pbc=(True, True, True),
    )


def _h2o_triclinic_cell() -> Cell:
    return Cell(
        atoms=(
            ("O", (1.0, 1.0, 1.0)),
            ("H", (2.43, 2.11, 1.0)),
            ("H", (-0.43, 2.11, 1.0)),
        ),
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


def _diamond_c_cell() -> Cell:
    a = 3.5668 * BOHR_PER_ANGSTROM
    lattice = np.array(
        [
            [0.0, 0.5 * a, 0.5 * a],
            [0.5 * a, 0.0, 0.5 * a],
            [0.5 * a, 0.5 * a, 0.0],
        ],
        dtype=np.float64,
    )
    return Cell(
        atoms=(
            ("C", (0.0, 0.0, 0.0)),
            ("C", (0.25 * a, 0.25 * a, 0.25 * a)),
        ),
        lattice=lattice,
        pbc=(True, True, True),
    )


def test_kpoint_sampling_constructors_and_validation() -> None:
    gc = KPointSampling.gamma_centered((2, 2, 1))
    assert gc.mode == "gamma_centered"
    assert gc.mesh == (2, 2, 1)
    assert gc.shift == (0.0, 0.0, 0.0)
    assert gc.kpoints_fractional == (
        (0.0, 0.0, 0.0),
        (0.0, 0.5, 0.0),
        (0.5, 0.0, 0.0),
        (0.5, 0.5, 0.0),
    )
    assert gc.weights == (0.25, 0.25, 0.25, 0.25)

    mp2 = KPointSampling.monkhorst_pack((2, 1, 1))
    assert mp2.mode == "monkhorst_pack"
    assert mp2.mesh == (2, 1, 1)
    assert mp2.kpoints_fractional == ((-0.25, 0.0, 0.0), (0.25, 0.0, 0.0))
    assert mp2.weights == (0.5, 0.5)

    mp3 = KPointSampling.monkhorst_pack((3, 1, 1))
    np.testing.assert_allclose(
        mp3.kpoints_fractional,
        [[-1.0 / 3.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0 / 3.0, 0.0, 0.0]],
        atol=1e-15,
        rtol=0.0,
    )

    exp_uniform = KPointSampling.explicit(
        [(0.25, 0.125, -0.375), (-0.25, -0.125, 0.375)]
    )
    assert exp_uniform.mode == "explicit"
    assert exp_uniform.mesh is None
    assert exp_uniform.weights == (0.5, 0.5)

    exp_weighted = KPointSampling.explicit(
        [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)], weights=[0.25, 0.75]
    )
    assert exp_weighted.weights == (0.25, 0.75)

    with pytest.raises(ValueError, match="three positive ints"):
        KPointSampling.gamma_centered((2, 2))
    with pytest.raises(ValueError, match=">= 1"):
        KPointSampling.monkhorst_pack((2, 0, 1))
    with pytest.raises(ValueError, match="non-empty"):
        KPointSampling.explicit([])
    with pytest.raises(ValueError, match="sum to 1.0"):
        KPointSampling.explicit([(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)], weights=[0.4, 0.4])


# Independent PySCF 2.14.0 PBC KRKS RS-GDF reference energies (grids.level=3,
# spherical def2-universal-jkfit, Hartree per primitive unit cell). For the
# compact a=6.0 Bohr H2 cell, exact PySCF FFTDF gives -1.1995025839 Ha (2x1x1)
# and -1.1507056119 Ha (2x2x2); GenerativeQC RS-GDF sits between PySCF RS-GDF
# and exact FFTDF (within 2e-5 Ha of FFTDF and 3.5e-5 Ha of PySCF RS-GDF).
@pytest.mark.parametrize(
    ("method", "cell_fn", "mesh", "pyscf_energy_ha", "tol_ha"),
    [
        ("pbe-rks", _h2_cubic_cell, (2, 1, 1), -1.199549452934, 5.0e-5),
        ("pbe-rks", _h2_cubic_cell, (2, 2, 2), -1.150748908262, 5.0e-5),
        ("pbe-rks", _diamond_c_cell, (2, 2, 2), -75.133088666920, 5.0e-5),
        ("r2scan-rks", _diamond_c_cell, (2, 2, 2), -75.187008535954, 5.0e-5),
    ],
)
def test_periodic_kpoints_pyscf_krks_parity(
    method: str,
    cell_fn: object,
    mesh: tuple[int, int, int],
    pyscf_energy_ha: float,
    tol_ha: float,
) -> None:
    cell = cell_fn()
    kpts = KPointSampling.gamma_centered(mesh)
    calc = Calculator(
        method,
        basis="sto-3g",
        auxiliary_basis="def2-universal-jkfit",
        density_fitting="cpu",
        device="cpu",
        precision="fp64",
    )
    assert calc.capabilities.periodic.supports_kpoints is True
    res = calc.singlepoint(cell, properties=("energy",), kpoints=kpts)
    assert res.converged is True
    assert res.executed_backend == "cpu"
    assert res.periodic is not None
    assert res.periodic.kpoints == kpts
    assert abs(res.energy - pyscf_energy_ha) < tol_ha


@pytest.mark.parametrize("method", ["pbe-rks", "r2scan-rks"])
def test_supercell_folding_equivalence(method: str) -> None:
    """2x1x1 k-point mesh on a primitive cell matches Gamma on the 2x1x1 supercell."""
    a = 6.0
    prim_atoms = (("H", (0.15, -0.05, 0.08)), ("H", (0.31, 0.11, 1.49)))
    prim_cell = Cell(
        atoms=prim_atoms,
        lattice=np.diag([a, a, a]),
        pbc=(True, True, True),
    )
    super_atoms = prim_atoms + tuple(
        (el, (pos[0] + a, pos[1], pos[2])) for el, pos in prim_atoms
    )
    super_cell = Cell(
        atoms=super_atoms,
        lattice=np.diag([2.0 * a, a, a]),
        pbc=(True, True, True),
    )

    calc = Calculator(
        method,
        basis="sto-3g",
        auxiliary_basis="def2-universal-jkfit",
        density_fitting="cpu",
        device="cpu",
        precision="fp64",
    )
    kpts = KPointSampling.gamma_centered((2, 1, 1))
    prim_res = calc.singlepoint(
        prim_cell, properties=("energy", "forces", "stress"), kpoints=kpts
    )
    super_res = calc.singlepoint(
        super_cell,
        properties=("energy", "forces", "stress"),
        kpoints=KPointSampling.gamma(),
    )
    assert prim_res.converged and super_res.converged
    assert prim_res.forces is not None and super_res.forces is not None
    assert prim_res.stress is not None and super_res.stress is not None

    assert abs(super_res.energy - 2.0 * prim_res.energy) < 1.0e-5
    np.testing.assert_allclose(
        super_res.forces[:2], prim_res.forces, atol=2.0e-5, rtol=0.0
    )
    np.testing.assert_allclose(
        super_res.forces[2:], prim_res.forces, atol=2.0e-5, rtol=0.0
    )
    np.testing.assert_allclose(super_res.stress, prim_res.stress, atol=2.0e-6, rtol=0.0)


def test_kpoint_symmetries_and_gamma_limit() -> None:
    cell = _h2_cubic_cell(distorted=True)
    calc = Calculator("pbe-rks", basis="sto-3g", device="cpu", precision="fp64")

    res_gamma = calc.singlepoint(
        cell, properties=("energy", "forces", "stress"), kpoints=KPointSampling.gamma()
    )
    res_explicit_gamma = calc.singlepoint(
        cell,
        properties=("energy", "forces", "stress"),
        kpoints=KPointSampling.explicit([(0.0, 0.0, 0.0)]),
    )
    assert res_explicit_gamma.periodic is not None
    assert res_explicit_gamma.periodic.kpoints.mode == "explicit"
    assert abs(res_gamma.energy - res_explicit_gamma.energy) < 1.0e-12
    np.testing.assert_allclose(
        res_gamma.forces, res_explicit_gamma.forces, atol=1.0e-12, rtol=0.0
    )
    np.testing.assert_allclose(
        res_gamma.stress, res_explicit_gamma.stress, atol=1.0e-12, rtol=0.0
    )

    k_base = KPointSampling.explicit([(0.25, 0.125, -0.375)])
    k_gshift = KPointSampling.explicit([(1.25, -0.875, 1.625)])
    k_neg = KPointSampling.explicit([(-0.25, -0.125, 0.375)])

    r_base = calc.singlepoint(
        cell, properties=("energy", "forces", "stress"), kpoints=k_base
    )
    r_gshift = calc.singlepoint(
        cell, properties=("energy", "forces", "stress"), kpoints=k_gshift
    )
    r_neg = calc.singlepoint(
        cell, properties=("energy", "forces", "stress"), kpoints=k_neg
    )

    for other in (r_gshift, r_neg):
        assert abs(r_base.energy - other.energy) < 1.0e-11
        np.testing.assert_allclose(r_base.forces, other.forces, atol=1.0e-10, rtol=0.0)
        np.testing.assert_allclose(r_base.stress, other.stress, atol=1.0e-10, rtol=0.0)


@pytest.mark.parametrize(
    ("method", "cell_fn", "kpoints", "force_tol", "stress_tol"),
    [
        (
            "pbe-rks",
            lambda: _h2_cubic_cell(a=6.8, distorted=True),
            KPointSampling.monkhorst_pack((2, 2, 1)),
            1.5e-5,
            5.0e-7,
        ),
        (
            "r2scan-rks",
            lambda: _h2_cubic_cell(a=6.8, distorted=True),
            KPointSampling.monkhorst_pack((2, 2, 1)),
            2.5e-5,
            1.0e-6,
        ),
        (
            "pbe-rks",
            _h2o_triclinic_cell,
            KPointSampling.explicit([(0.25, 0.125, -0.375), (-0.25, -0.125, 0.375)]),
            2.0e-5,
            1.0e-6,
        ),
        (
            "r2scan-rks",
            lambda: _h2_cubic_cell(a=6.8, distorted=True),
            KPointSampling.explicit([(0.25, 0.125, -0.375)]),
            2.5e-5,
            1.0e-6,
        ),
    ],
)
def test_kpoint_analytic_forces_and_stress_against_finite_differences(
    method: str,
    cell_fn: object,
    kpoints: KPointSampling,
    force_tol: float,
    stress_tol: float,
) -> None:
    cell = cell_fn()
    calc = Calculator(
        method,
        basis="sto-3g",
        device="cpu",
        precision="fp64",
        energy_tolerance=1e-11,
        density_tolerance=1e-9,
    )
    res = calc.singlepoint(
        cell, properties=("energy", "forces", "stress"), kpoints=kpoints
    )
    assert res.converged is True
    assert res.forces is not None
    assert res.stress is not None

    # Net force conservation and Cauchy stress symmetry.
    np.testing.assert_allclose(res.forces.sum(axis=0), 0.0, atol=1.0e-10, rtol=0.0)
    np.testing.assert_allclose(res.stress, res.stress.T, atol=1.0e-12, rtol=0.0)

    # Centered finite-difference forces on atom 0 (all 3 axes).
    h = 1.0e-4
    pos = cell.positions
    fd_force = np.zeros(3, dtype=np.float64)
    for axis in range(3):
        pos_p = pos.copy()
        pos_m = pos.copy()
        pos_p[0, axis] += h
        pos_m[0, axis] -= h
        ep = calc.singlepoint(
            cell.with_positions(pos_p), properties=("energy",), kpoints=kpoints
        ).energy
        em = calc.singlepoint(
            cell.with_positions(pos_m), properties=("energy",), kpoints=kpoints
        ).energy
        fd_force[axis] = -(ep - em) / (2.0 * h)
    np.testing.assert_allclose(res.forces[0], fd_force, atol=force_tol, rtol=0.0)

    # Centered finite-strain Cauchy stress for one axial (xx) and one shear (xy) component.
    eps = 1.0e-4
    lat = cell.lattice_matrix
    vol = cell.volume
    for a_idx, b_idx in ((0, 0), (0, 1)):
        strain = np.zeros((3, 3), dtype=np.float64)
        strain[a_idx, b_idx] = 1.0
        if a_idx != b_idx:
            strain[b_idx, a_idx] = 1.0
            factor = 2.0
        else:
            factor = 1.0
        fp = np.eye(3) + eps * strain
        fm = np.eye(3) - eps * strain
        cell_p = cell.with_lattice(lat @ fp.T).with_positions(pos @ fp.T)
        cell_m = cell.with_lattice(lat @ fm.T).with_positions(pos @ fm.T)
        ep = calc.singlepoint(cell_p, properties=("energy",), kpoints=kpoints).energy
        em = calc.singlepoint(cell_m, properties=("energy",), kpoints=kpoints).energy
        s_fd = (ep - em) / (2.0 * eps * factor * vol)
        assert abs(res.stress[a_idx, b_idx] - s_fd) < stress_tol


def test_kpoint_fail_closed_guards() -> None:
    calc_pbe = Calculator("pbe-rks", basis="sto-3g", device="cpu", precision="fp64")
    kpts = KPointSampling.gamma_centered((2, 1, 1))

    with pytest.raises(ValueError, match="periodic Cell"):
        calc_pbe.singlepoint(
            [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.4))],
            properties=("energy",),
            kpoints=kpts,
        )

    cell = _h2_cubic_cell()
    with pytest.raises(TypeError, match="KPointSampling"):
        calc_pbe.singlepoint(cell, properties=("energy",), kpoints=(2, 1, 1))  # type: ignore[arg-type]

    calc_gfn2 = Calculator("gfn2-xtb", device="cpu")
    assert calc_gfn2.capabilities.periodic.supports_kpoints is False
    with pytest.raises(NotImplementedError, match="general k-point"):
        calc_gfn2.singlepoint(cell, properties=("energy",), kpoints=kpts)


def _cuda_kpoints_available() -> bool:
    """Check CUDA runtime availability via an independent non-periodic probe."""
    try:
        calc = Calculator("rhf", basis="sto-3g", device="cuda", precision="fp64")
        mol = [Atom("H", (0.0, 0.0, 0.0)), Atom("H", (0.0, 0.0, 1.4))]
        res = calc.singlepoint(mol, properties=("energy",))
        return res.converged and res.executed_backend == "cuda"
    except (NotImplementedError, RuntimeError):
        return False


@pytest.mark.parametrize(
    ("method", "cell_fn", "kpoints", "aux_kwargs"),
    [
        (
            "pbe-rks",
            lambda: _h2_cubic_cell(a=6.8, distorted=True),
            KPointSampling.monkhorst_pack((2, 2, 1)),
            {},
        ),
        (
            "r2scan-rks",
            lambda: _h2_cubic_cell(a=6.8, distorted=True),
            KPointSampling.monkhorst_pack((2, 2, 1)),
            {},
        ),
        (
            "pbe-rks",
            _h2o_triclinic_cell,
            KPointSampling.explicit([(0.25, 0.125, -0.375), (-0.25, -0.125, 0.375)]),
            {},
        ),
        (
            "r2scan-rks",
            _h2o_triclinic_cell,
            KPointSampling.explicit([(0.25, 0.125, -0.375)]),
            {},
        ),
        (
            "pbe-rks",
            _diamond_c_cell,
            KPointSampling.gamma_centered((2, 2, 2)),
            {"auxiliary_basis": "def2-universal-jkfit", "density_fitting": "cuda"},
        ),
        (
            "r2scan-rks",
            _diamond_c_cell,
            KPointSampling.gamma_centered((2, 2, 2)),
            {"auxiliary_basis": "def2-universal-jkfit", "density_fitting": "cuda"},
        ),
    ],
)
def test_periodic_kpoints_cuda_matches_cpu_energy_forces_and_stress(
    method: str,
    cell_fn: object,
    kpoints: KPointSampling,
    aux_kwargs: dict[str, object],
) -> None:
    if not _cuda_kpoints_available():
        pytest.skip(
            "CUDA periodic k-point RKS requires a CUDA build and live NVIDIA GPU"
        )
    cell = cell_fn()
    cpu_aux = dict(aux_kwargs)
    if cpu_aux.get("density_fitting") == "cuda":
        cpu_aux["density_fitting"] = "cpu"
    cpu = Calculator(
        method,
        basis="sto-3g",
        device="cpu",
        precision="fp64",
        energy_tolerance=1e-11,
        density_tolerance=1e-9,
        **cpu_aux,
    )
    cuda = Calculator(
        method,
        basis="sto-3g",
        device="cuda",
        precision="fp64",
        energy_tolerance=1e-11,
        density_tolerance=1e-9,
        **aux_kwargs,
    )
    assert cuda.capabilities.periodic.supports_kpoints is True
    ref = cpu.singlepoint(
        cell, properties=("energy", "forces", "stress"), kpoints=kpoints
    )
    got = cuda.singlepoint(
        cell, properties=("energy", "forces", "stress"), kpoints=kpoints
    )
    assert got.converged is True
    assert got.executed_backend == "cuda"
    assert got.periodic is not None
    assert got.periodic.periodic_backend == "cuda"
    assert got.periodic.kpoints == kpoints
    assert ref.forces is not None and got.forces is not None
    assert ref.stress is not None and got.stress is not None

    e_tol = 1.0e-8 if method == "r2scan-rks" else 1.0e-9
    f_tol = 1.0e-7 if method == "r2scan-rks" else 1.0e-8
    s_tol = 1.0e-8 if method == "r2scan-rks" else 1.0e-9
    assert abs(got.energy - ref.energy) < e_tol
    np.testing.assert_allclose(got.forces, ref.forces, atol=f_tol, rtol=0.0)
    np.testing.assert_allclose(got.stress, ref.stress, atol=s_tol, rtol=0.0)
    np.testing.assert_allclose(got.stress, got.stress.T, atol=1.0e-12, rtol=0.0)


@pytest.mark.parametrize("method", ["pbe-rks", "r2scan-rks"])
def test_periodic_kpoints_cuda_direct_finite_difference_forces_and_stress(
    method: str,
) -> None:
    if not _cuda_kpoints_available():
        pytest.skip(
            "CUDA periodic k-point RKS requires a CUDA build and live NVIDIA GPU"
        )
    cell = _h2_cubic_cell(a=6.8, distorted=True)
    kpoints = KPointSampling.explicit([(0.25, 0.125, -0.375)])
    cuda = Calculator(
        method,
        basis="sto-3g",
        device="cuda",
        precision="fp64",
        energy_tolerance=1e-11,
        density_tolerance=1e-9,
    )
    res = cuda.singlepoint(
        cell, properties=("energy", "forces", "stress"), kpoints=kpoints
    )
    assert res.converged is True and res.executed_backend == "cuda"
    assert res.forces is not None and res.stress is not None

    h = 1.0e-4
    pos = cell.positions
    fd_force = np.zeros(3, dtype=np.float64)
    for axis in range(3):
        pos_p = pos.copy()
        pos_m = pos.copy()
        pos_p[0, axis] += h
        pos_m[0, axis] -= h
        ep = cuda.singlepoint(
            cell.with_positions(pos_p), properties=("energy",), kpoints=kpoints
        ).energy
        em = cuda.singlepoint(
            cell.with_positions(pos_m), properties=("energy",), kpoints=kpoints
        ).energy
        fd_force[axis] = -(ep - em) / (2.0 * h)
    np.testing.assert_allclose(res.forces[0], fd_force, atol=2.5e-5, rtol=0.0)

    eps = 1.0e-4
    lat = cell.lattice_matrix
    vol = cell.volume
    for a_idx, b_idx in ((0, 0), (0, 1)):
        strain = np.zeros((3, 3), dtype=np.float64)
        strain[a_idx, b_idx] = 1.0
        if a_idx != b_idx:
            strain[b_idx, a_idx] = 1.0
            factor = 2.0
        else:
            factor = 1.0
        fp = np.eye(3) + eps * strain
        fm = np.eye(3) - eps * strain
        cell_p = cell.with_lattice(lat @ fp.T).with_positions(pos @ fp.T)
        cell_m = cell.with_lattice(lat @ fm.T).with_positions(pos @ fm.T)
        ep = cuda.singlepoint(cell_p, properties=("energy",), kpoints=kpoints).energy
        em = cuda.singlepoint(cell_m, properties=("energy",), kpoints=kpoints).energy
        s_fd = (ep - em) / (2.0 * eps * factor * vol)
        assert abs(res.stress[a_idx, b_idx] - s_fd) < 1.0e-6
