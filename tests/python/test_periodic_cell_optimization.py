"""Qualification tests for Phase P3.4 periodic fixed-cell and variable-cell optimization.

Verifies:
1. Exact analytic packed enthalpy gradient (reference-cell atomic coordinates
   plus scaled symmetric Voigt strain) against centered finite differences at
   finite non-zero strain across unrestricted triclinic, hydrostatic,
   constant-volume, and Voigt ``strain_mask`` constraint modes.
2. Fixed-cell periodic atomic relaxation via ``optimize_geometry(calc, cell)``
   (both unconstrained and with internal constraints, and with general k-points).
3. Joint atomic + lattice enthalpy optimization via ``optimize_cell(calc, cell)``
   across ``gfn2-xtb`` and ``pbe-rks``, including nonzero external pressure
   (internal pressure equilibrating to ``P_ext``), constant-volume shape
   relaxation, and Voigt slab ``strain_mask`` constraints.
4. Fail-closed validation for unadmitted methods, charged cells, conflicting
   charge/multiplicity, invalid options, and non-convergent runs.
5. Real-GPU CUDA <-> CPU parity for both ``optimize_geometry`` and
   ``optimize_cell`` on ``gfn2-xtb`` and ``pbe-rks``.
"""

from __future__ import annotations

import ctypes

import numpy as np
import pytest
from generativeqc import Atom, Calculator, Cell
from generativeqc.geometry import (
    CellOptimizationOptions,
    CellOptimizationResult,
    DistanceConstraint,
    GeometryOptimizationResult,
    OptimizationOptions,
    _cell_deformation_from_voigt,
    _cell_gradient_in_packed_coords,
    _minimize_cell,
    optimize_cell,
    optimize_geometry,
)
from generativeqc.periodic import KPointSampling


def _cuda_available() -> bool:
    try:
        cudart = ctypes.CDLL("libcudart.so")
        count = ctypes.c_int(0)
        rc = cudart.cudaGetDeviceCount(ctypes.byref(count))
        return rc == 0 and count.value > 0
    except OSError:
        return False


def _h2_triclinic_cell(*, scale: float = 1.0, bond_z: float = 1.65) -> Cell:
    lattice = (
        (6.4 * scale, 0.25 * scale, 0.0),
        (0.15 * scale, 6.2 * scale, 0.2 * scale),
        (0.0, 0.1 * scale, 6.5 * scale),
    )
    atoms = (
        Atom("H", (0.1, -0.05, 0.0)),
        Atom("H", (0.15, 0.02, bond_z)),
    )
    return Cell(atoms=atoms, lattice=lattice)


def _h2_cubic_cell(a: float = 6.2, bond_z: float = 1.42) -> Cell:
    return Cell(
        atoms=(Atom("H", (0.0, 0.0, 0.0)), Atom("H", (0.0, 0.0, bond_z))),
        lattice=((a, 0.0, 0.0), (0.0, a, 0.0), (0.0, 0.0, a)),
    )


@pytest.mark.parametrize(
    "opts",
    [
        CellOptimizationOptions(external_pressure_eh_bohr3=2.0e-4),
        CellOptimizationOptions(
            hydrostatic_strain=True, external_pressure_eh_bohr3=2.0e-4
        ),
        CellOptimizationOptions(constant_volume=True),
        CellOptimizationOptions(
            strain_mask=(True, True, False, False, False, True),
            external_pressure_eh_bohr3=1.5e-4,
        ),
    ],
    ids=["triclinic_pressure", "hydrostatic", "constant_volume", "slab_mask"],
)
def test_cell_enthalpy_gradient_matches_centered_fd(
    opts: CellOptimizationOptions,
) -> None:
    """Verify exact packed enthalpy gradient at finite non-zero deformation E != 0."""
    cell0 = _h2_triclinic_cell()
    calc = Calculator("gfn2-xtb", device="cpu")
    nat = len(cell0.atoms)
    n_atom_dof = 3 * nat
    lat0 = cell0.lattice_matrix
    pos0 = cell0.positions
    vol0 = float(cell0.volume)
    cell_scale = (vol0 ** (1.0 / 3.0)) * np.sqrt(float(nat))

    # Choose a nontrivial finite strain respecting the active constraint subspace.
    if opts.hydrostatic_strain:
        e_voigt0 = np.array([0.04, 0.04, 0.04, 0.0, 0.0, 0.0], dtype=np.float64)
    else:
        mask = np.asarray(opts.strain_mask, dtype=np.float64)
        e_voigt0 = (
            np.array([0.03, -0.02, 0.025, 0.015, -0.01, 0.02], dtype=np.float64) * mask
        )
    z0 = np.concatenate((pos0.reshape(-1), e_voigt0 * cell_scale))

    def _eval_z(z: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, Cell]:
        x_a = z[:n_atom_dof].reshape(nat, 3)
        e_v = z[n_atom_dof:] / cell_scale
        f_raw, f_phys, _ = _cell_deformation_from_voigt(e_v, opts)
        c = cell0.with_lattice(lat0 @ f_phys.T).with_positions(x_a @ f_phys.T)
        sp = calc.singlepoint(c, properties=("energy", "forces", "stress"))
        assert sp.converged and sp.forces is not None and sp.stress is not None
        h = float(sp.energy) + opts.external_pressure_eh_bohr3 * float(c.volume)
        g, _, _ = _cell_gradient_in_packed_coords(
            np.asarray(sp.forces, dtype=np.float64),
            np.asarray(sp.stress, dtype=np.float64),
            volume=float(c.volume),
            f_raw=f_raw,
            f_phys=f_phys,
            cell_scale=cell_scale,
            opts=opts,
        )
        return h, g, f_phys, c

    _, grad_ana, _, c0 = _eval_z(z0)
    if opts.constant_volume:
        assert abs(c0.volume - vol0) < 1e-11

    step = 1.0e-5
    if opts.hydrostatic_strain:
        # Directional derivative along the isotropic strain direction (1, 1, 1, 0, 0, 0).
        iso_dir = np.zeros_like(z0)
        iso_dir[n_atom_dof : n_atom_dof + 3] = 1.0
        hp, _, _, _ = _eval_z(z0 + step * iso_dir)
        hm, _, _, _ = _eval_z(z0 - step * iso_dir)
        fd_iso = (hp - hm) / (2.0 * step)
        ana_iso = float(np.dot(grad_ana, iso_dir))
        assert abs(ana_iso - fd_iso) < 2.0e-6
    else:
        grad_fd = np.zeros_like(z0)
        for idx in range(z0.size):
            if idx >= n_atom_dof and not opts.strain_mask[idx - n_atom_dof]:
                assert grad_ana[idx] == 0.0
                continue
            dz = np.zeros_like(z0)
            dz[idx] = step
            hp, _, _, _ = _eval_z(z0 + dz)
            hm, _, _, _ = _eval_z(z0 - dz)
            grad_fd[idx] = (hp - hm) / (2.0 * step)
        np.testing.assert_allclose(grad_ana, grad_fd, rtol=0.0, atol=2.0e-6)


def test_periodic_fixed_cell_optimize_geometry_gfn2_and_pbe() -> None:
    """Verify fixed-cell periodic atomic relaxation (unconstrained, constrained, k-points)."""
    cell = _h2_triclinic_cell(bond_z=1.75)
    gfn2 = Calculator("gfn2-xtb", device="cpu")
    e0 = float(gfn2.singlepoint(cell, properties=("energy",)).energy)

    res = optimize_geometry(
        gfn2,
        cell,
        options=OptimizationOptions(max_steps=40, force_tolerance=2e-4),
    )
    assert isinstance(res, GeometryOptimizationResult)
    assert res.converged is True
    assert res.status == "converged"
    assert res.cell is not None
    assert res.energy is not None and res.energy < e0
    assert res.max_force is not None and res.max_force <= 2e-4
    np.testing.assert_allclose(
        res.cell.lattice_matrix, cell.lattice_matrix, rtol=0.0, atol=1e-14
    )

    # Constrained fixed-cell relaxation preserves target H-H bond distance.
    target_bohr = 1.50
    res_c = optimize_geometry(
        gfn2,
        cell,
        constraints=(DistanceConstraint(0, 1, target_bohr=target_bohr),),
        options=OptimizationOptions(
            max_steps=40, force_tolerance=3e-4, constraint_tolerance=1e-6
        ),
    )
    assert res_c.converged is True
    assert res_c.cell is not None
    assert res_c.max_constraint_residual <= 1e-6
    dist = float(np.linalg.norm(res_c.cell.positions[1] - res_c.cell.positions[0]))
    assert abs(dist - target_bohr) < 1e-6

    # Periodic DFT fixed-cell relaxation with 2x1x1 k-point mesh.
    pbe = Calculator("pbe-rks", basis="sto-3g", device="cpu")
    kpts = KPointSampling.gamma_centered((2, 1, 1))
    cell_dft = _h2_cubic_cell(a=6.0, bond_z=1.55)
    e0_dft = float(
        pbe.singlepoint(cell_dft, properties=("energy",), kpoints=kpts).energy
    )
    res_dft = optimize_geometry(
        pbe,
        cell_dft,
        kpoints=kpts,
        options=OptimizationOptions(max_steps=20, force_tolerance=5e-4),
    )
    assert res_dft.converged is True
    assert res_dft.cell is not None
    assert res_dft.energy is not None and res_dft.energy < e0_dft
    assert res_dft.max_force is not None and res_dft.max_force <= 5e-4


def test_periodic_variable_cell_optimize_cell_modes_gfn2_and_pbe() -> None:
    """Verify full triclinic, hydrostatic+pressure, constant-volume, slab-mask, and DFT cell opt."""
    gfn2 = Calculator("gfn2-xtb", device="cpu")

    # 1. Full triclinic joint atomic + lattice relaxation.
    cell0 = _h2_triclinic_cell(scale=0.92, bond_z=1.60)
    sp0 = gfn2.singlepoint(cell0, properties=("energy", "forces", "stress"))
    res_full = optimize_cell(
        gfn2,
        cell0,
        options=CellOptimizationOptions(
            max_steps=60, force_tolerance=3e-4, stress_tolerance=3e-5
        ),
    )
    assert isinstance(res_full, CellOptimizationResult)
    assert res_full.converged is True
    assert res_full.status == "converged"
    assert res_full.energy is not None and res_full.energy < float(sp0.energy)
    assert res_full.max_force is not None and res_full.max_force <= 3e-4
    assert (
        res_full.projected_max_stress is not None
        and res_full.projected_max_stress <= 3e-5
    )
    assert res_full.forces is not None and not res_full.forces.flags.writeable
    assert res_full.stress is not None and not res_full.stress.flags.writeable
    assert (
        res_full.to_payload()["schema"] == "generativeqc.periodic-cell-optimization.v1"
    )

    # 2. Hydrostatic pressure comparison: P_ext > 0 yields smaller equilibrium volume.
    cubic = _h2_cubic_cell(a=5.6, bond_z=1.42)
    res_p0 = optimize_cell(
        gfn2,
        cubic,
        options=CellOptimizationOptions(
            max_steps=40,
            hydrostatic_strain=True,
            force_tolerance=3e-4,
            stress_tolerance=2e-5,
            external_pressure_eh_bohr3=0.0,
        ),
    )
    p_ext = 1.5e-4
    res_p1 = optimize_cell(
        gfn2,
        cubic,
        options=CellOptimizationOptions(
            max_steps=40,
            hydrostatic_strain=True,
            force_tolerance=3e-4,
            stress_tolerance=2e-5,
            external_pressure_eh_bohr3=p_ext,
        ),
    )
    assert res_p0.converged is True and res_p1.converged is True
    assert res_p1.volume < res_p0.volume
    assert res_p1.stress is not None
    internal_pressure = -float(np.trace(res_p1.stress)) / 3.0
    assert abs(internal_pressure - p_ext) <= 2e-5
    # Hydrostatic scaling preserves cubic orthogonality.
    lat_p1 = res_p1.cell.lattice_matrix
    off_diag = lat_p1 - np.diag(np.diag(lat_p1))
    np.testing.assert_allclose(off_diag, 0.0, rtol=0.0, atol=1e-12)

    # 3. Constant-volume shape relaxation of sheared covalent Diamond C keeps V == V_0 identically.
    a_c = 6.74
    sheared_diamond = Cell(
        atoms=(
            Atom("C", (0.0, 0.0, 0.0)),
            Atom("C", (0.25 * a_c + 0.05, 0.25 * a_c, 0.25 * a_c)),
        ),
        lattice=(
            (0.05, 0.52 * a_c, 0.48 * a_c),
            (0.49 * a_c, 0.0, 0.51 * a_c),
            (0.51 * a_c, 0.49 * a_c, 0.02),
        ),
    )
    res_cv = optimize_cell(
        gfn2,
        sheared_diamond,
        options=CellOptimizationOptions(
            max_steps=40,
            constant_volume=True,
            force_tolerance=3e-4,
            stress_tolerance=3e-5,
        ),
    )
    assert res_cv.converged is True
    assert abs(res_cv.volume - sheared_diamond.volume) < 1e-11
    assert (
        res_cv.projected_max_stress is not None and res_cv.projected_max_stress <= 3e-5
    )

    # 4. Slab mask (xx, yy, xy active; z vacuum axis fixed) on a 2-D slab cell.
    slab_cell = Cell(
        atoms=(
            Atom("C", (0.0, 0.0, 0.0)),
            Atom("C", (2.6, 1.4, 0.0)),
        ),
        lattice=((4.8, 0.2, 0.0), (2.2, 4.1, 0.0), (0.0, 0.0, 12.0)),
    )
    res_slab = optimize_cell(
        gfn2,
        slab_cell,
        options=CellOptimizationOptions(
            max_steps=40,
            strain_mask=(True, True, False, False, False, True),
            force_tolerance=3e-4,
            stress_tolerance=3e-5,
        ),
    )
    assert res_slab.converged is True
    np.testing.assert_allclose(
        res_slab.cell.lattice_matrix[2],
        slab_cell.lattice_matrix[2],
        rtol=0.0,
        atol=1e-13,
    )

    # 5. Periodic DFT variable-cell hydrostatic optimization (pbe-rks, MP 2x2x2 He crystal).
    pbe = Calculator("pbe-rks", basis="sto-3g", device="cpu")
    he_kpts = KPointSampling.monkhorst_pack((2, 2, 2))
    he_cell = Cell(
        atoms=(Atom("He", (0.0, 0.0, 0.0)),),
        lattice=((3.08, 0.0, 0.0), (0.0, 3.08, 0.0), (0.0, 0.0, 3.08)),
    )
    p_he = 2.0e-4
    sp0_dft = pbe.singlepoint(he_cell, properties=("energy",), kpoints=he_kpts)
    h0_dft = float(sp0_dft.energy) + p_he * float(he_cell.volume)
    res_dft = optimize_cell(
        pbe,
        he_cell,
        kpoints=he_kpts,
        options=CellOptimizationOptions(
            max_steps=15,
            hydrostatic_strain=True,
            external_pressure_eh_bohr3=p_he,
            force_tolerance=5e-4,
            stress_tolerance=2e-5,
        ),
    )
    assert res_dft.converged is True
    assert res_dft.enthalpy is not None and res_dft.enthalpy < h0_dft
    assert (
        res_dft.projected_max_stress is not None
        and res_dft.projected_max_stress <= 2e-5
    )


def test_periodic_cell_optimization_validation_and_fail_closed() -> None:
    """Verify strict option validation, admission guards, and fail-closed statuses."""
    cell = _h2_cubic_cell()
    gfn2 = Calculator("gfn2-xtb", device="cpu")
    rhf = Calculator("rhf", basis="sto-3g", device="cpu")

    # Option validation.
    with pytest.raises(ValueError, match="hydrostatic_strain"):
        CellOptimizationOptions(hydrostatic_strain=True, constant_volume=True)
    with pytest.raises(ValueError, match="unrestricted strain_mask"):
        CellOptimizationOptions(
            hydrostatic_strain=True,
            strain_mask=(True, True, False, False, False, False),
        )
    with pytest.raises(ValueError, match="at least one"):
        CellOptimizationOptions(
            relax_atoms=False,
            strain_mask=(False, False, False, False, False, False),
        )
    with pytest.raises(ValueError, match="strain_mask"):
        CellOptimizationOptions(strain_mask=(1, 1, 1, 1, 1, 1))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="relax_atoms"):
        CellOptimizationOptions(relax_atoms=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="force_tolerance"):
        CellOptimizationOptions(force_tolerance=True)  # type: ignore[arg-type]

    # Endpoint admission guards.
    with pytest.raises(TypeError, match="Cell"):
        optimize_cell(gfn2, [("H", (0.0, 0.0, 0.0))])  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError):
        optimize_cell(rhf, cell)
    with pytest.raises(NotImplementedError):
        optimize_geometry(rhf, cell)
    with pytest.raises(ValueError, match="kpoints"):
        optimize_geometry(
            rhf,
            [Atom("H", (0.0, 0.0, 0.0)), Atom("H", (0.0, 0.0, 1.4))],
            kpoints=KPointSampling.gamma(),
        )
    with pytest.raises(ValueError, match="charge"):
        optimize_cell(gfn2, cell, charge=1)
    with pytest.raises(ValueError, match="multiplicity"):
        optimize_geometry(gfn2, cell, multiplicity=3)
    charged = Cell(
        atoms=cell.atoms, lattice=cell.lattice_matrix, charge=1, multiplicity=2
    )
    with pytest.raises(NotImplementedError, match="neutral"):
        optimize_cell(gfn2, charged)

    # Evaluation failure fails closed without raising uncaught corruption.
    def _broken_eval(_c: Cell) -> tuple[float, np.ndarray, np.ndarray]:
        raise RuntimeError("synthetic SCF divergence")

    failed = _minimize_cell(cell, _broken_eval)
    assert failed.converged is False
    assert failed.status == "evaluation_failed"
    assert failed.has_valid_state is False

    # Overflowing external_pressure * volume fails closed with evaluation_failed.
    def _zero_eval(_c: Cell) -> tuple[float, np.ndarray, np.ndarray]:
        return (
            0.0,
            np.zeros((2, 3), dtype=np.float64),
            np.zeros((3, 3), dtype=np.float64),
        )

    overflowed = _minimize_cell(
        cell,
        _zero_eval,
        options=CellOptimizationOptions(
            external_pressure_eh_bohr3=1e308,
            strain_mask=(False, False, False, False, False, False),
        ),
    )
    assert overflowed.converged is False
    assert overflowed.status == "evaluation_failed"
    assert overflowed.has_valid_state is False


@pytest.mark.parametrize("method", ["gfn2-xtb", "pbe-rks"])
def test_periodic_cell_optimization_cuda_matches_cpu(method: str) -> None:
    """Verify real-GPU CUDA <-> CPU parity for optimize_geometry and optimize_cell."""
    if not _cuda_available():
        pytest.skip("CUDA device unavailable")
    kwargs = {"basis": "sto-3g"} if method == "pbe-rks" else {}
    cpu_calc = Calculator(method, device="cpu", **kwargs)
    cuda_calc = Calculator(method, device="cuda", **kwargs)

    cell = _h2_cubic_cell(a=5.5, bond_z=1.55)
    opt_g = OptimizationOptions(max_steps=15, force_tolerance=5e-4)
    cpu_g = optimize_geometry(cpu_calc, cell, options=opt_g)
    cuda_g = optimize_geometry(cuda_calc, cell, options=opt_g)
    assert cpu_g.converged is True and cuda_g.converged is True
    assert cpu_g.cell is not None and cuda_g.cell is not None
    assert abs(float(cpu_g.energy) - float(cuda_g.energy)) < 1e-7
    np.testing.assert_allclose(
        cuda_g.cell.positions, cpu_g.cell.positions, rtol=0.0, atol=1e-5
    )

    if method == "pbe-rks":
        cell_opt_in = Cell(
            atoms=(Atom("He", (0.0, 0.0, 0.0)),),
            lattice=((3.08, 0.0, 0.0), (0.0, 3.08, 0.0), (0.0, 0.0, 3.08)),
        )
        kpts_opt = KPointSampling.monkhorst_pack((2, 2, 2))
        opt_c = CellOptimizationOptions(
            max_steps=15,
            hydrostatic_strain=True,
            external_pressure_eh_bohr3=2.0e-4,
            force_tolerance=5e-4,
            stress_tolerance=2e-5,
        )
    else:
        cell_opt_in = cell
        kpts_opt = None
        opt_c = CellOptimizationOptions(
            max_steps=15,
            hydrostatic_strain=True,
            force_tolerance=5e-4,
            stress_tolerance=1e-4,
        )
    cpu_c = optimize_cell(cpu_calc, cell_opt_in, kpoints=kpts_opt, options=opt_c)
    cuda_c = optimize_cell(cuda_calc, cell_opt_in, kpoints=kpts_opt, options=opt_c)
    assert cpu_c.converged is True and cuda_c.converged is True
    assert cuda_c.periodic_backend == "cuda"
    assert abs(float(cpu_c.energy) - float(cuda_c.energy)) < 1e-7
    assert abs(cpu_c.volume - cuda_c.volume) < 1e-4
    np.testing.assert_allclose(
        cuda_c.cell.lattice_matrix, cpu_c.cell.lattice_matrix, rtol=0.0, atol=1e-4
    )
