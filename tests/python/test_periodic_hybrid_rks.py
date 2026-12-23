"""Periodic global hybrid DFT (`pbe0-rks`) qualification on CPU and CUDA (Issue #805 P6)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from generativeqc import Atom, Calculator, Cell
from generativeqc.periodic import KPointSampling, OccupationMetadata

if TYPE_CHECKING:
    from collections.abc import Callable


def _cuda_available() -> bool:
    """Probe CUDA runtime availability independently of periodic PBE0 admission."""
    try:
        calc = Calculator("rhf", basis="sto-3g", device="cuda")
        calc.singlepoint(
            [Atom("H", (0.0, 0.0, 0.0)), Atom("H", (0.0, 0.0, 1.4))],
            properties=("energy",),
        )
        return True
    except (RuntimeError, OSError, NotImplementedError, ValueError):
        return False


def _h2_triclinic_cell() -> Cell:
    return Cell(
        atoms=[Atom("H", (2.0, 2.2, 1.8)), Atom("H", (2.25, 2.1, 3.35))],
        lattice=np.array([[6.0, 0.3, 0.0], [0.1, 6.2, 0.2], [0.0, 0.1, 5.8]]),
        pbc=(True, True, True),
    )


def _h2o_triclinic_cell() -> Cell:
    return Cell(
        atoms=[
            Atom("O", (0.0, 0.0, 0.0)),
            Atom("H", (1.43, 1.11, 0.0)),
            Atom("H", (-1.43, 1.11, 0.0)),
        ],
        lattice=np.array([[7.5, 0.4, 0.0], [0.2, 7.2, 0.3], [0.0, 0.1, 7.8]]),
        pbc=(True, True, True),
    )


def _diamond_primitive_cell() -> Cell:
    a = 6.740652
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
            ]
        ),
        pbc=(True, True, True),
    )


def test_periodic_pbe0_capabilities_and_fail_closed_nonuniform_kpoints() -> None:
    calc = Calculator("pbe0-rks", basis="sto-3g", device="cpu")
    pcaps = calc.capabilities.periodic
    assert pcaps.supported is True
    assert pcaps.supported_dimensionalities == frozenset({3})
    assert pcaps.supported_properties == frozenset({"energy", "forces", "stress"})
    assert pcaps.supports_gamma_only is True
    assert pcaps.supports_kpoints is True
    assert pcaps.supports_metallic_occupations is True
    assert pcaps.supports_exact_exchange is True

    # Non-uniform explicit k-point sets must fail closed before native allocation/SCF.
    non_uniform = KPointSampling.explicit(
        kpoints_fractional=[(0.0, 0.0, 0.0), (0.3, 0.0, 0.0)],
        weights=[0.5, 0.5],
    )
    with pytest.raises(NotImplementedError, match="uniform"):
        calc.singlepoint(
            _h2_triclinic_cell(), properties=("energy",), kpoints=non_uniform
        )

    # Custom full-range global hybrid MethodIR is admitted by general compiled
    # periodic hybrids, while non-HSE06 long-range-separated hybrids stay rejected.
    from fractions import Fraction

    from generativeqc_compiler.method.spec import (
        ExactExchangePrimitive,
        FunctionalSpec,
        MethodIR,
        SemilocalXCPrimitive,
    )

    custom_global_hybrid = MethodIR(
        identifier="PBE50",
        spin="unpolarized",
        primitives=(
            SemilocalXCPrimitive(
                FunctionalSpec(
                    identifier="method-ir-semilocal",
                    components=(
                        ("GGA_C_PBE", Fraction(1, 1)),
                        ("GGA_X_PBE", Fraction(1, 2)),
                    ),
                    spin="unpolarized",
                )
            ),
            ExactExchangePrimitive(coefficient=Fraction(1, 2)),
        ),
    )
    custom_calc = Calculator(custom_global_hybrid, basis="sto-3g", device="cpu")
    assert custom_calc.capabilities.periodic.supported is True
    assert custom_calc.capabilities.periodic.supports_exact_exchange is True

    rsh_calc = Calculator("cam-b3lyp-rks", basis="sto-3g", device="cpu")
    assert rsh_calc.capabilities.periodic.supported is False
    assert rsh_calc.capabilities.periodic.supports_exact_exchange is False

    # Huge equivalent fractional k-point coordinates (e.g. 1e308 == 0 mod 1) must
    # reduce identically to the reference 2x1x1 uniform mesh before q = k_n - k_m.
    ref_2x1x1 = KPointSampling.explicit(
        kpoints_fractional=[(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)],
        weights=[0.5, 0.5],
    )
    huge_2x1x1 = KPointSampling.explicit(
        kpoints_fractional=[(1.0e308, 0.0, 0.0), (0.5, 0.0, 0.0)],
        weights=[0.5, 0.5],
    )
    cell = _h2_triclinic_cell()
    e_ref = calc.singlepoint(cell, properties=("energy",), kpoints=ref_2x1x1).energy
    e_huge = calc.singlepoint(cell, properties=("energy",), kpoints=huge_2x1x1).energy
    assert abs(e_huge - e_ref) < 1.0e-12


@pytest.mark.parametrize(
    ("label", "cell_fn", "mesh", "pyscf_energy"),
    [
        # Independent PySCF 2.14.0 PBC KRKS PBE0 (RSGDF, def2-universal-jkfit,
        # grids.level=3, exxdiv='ewald') references:
        (
            "H2_gamma",
            lambda: Cell(
                [Atom("H", (0.0, 0.0, 0.0)), Atom("H", (0.0, 0.0, 1.4))],
                np.eye(3) * 6.0,
                pbc=(True, True, True),
            ),
            (1, 1, 1),
            -1.2358241557,
        ),
        (
            "H2_2x1x1",
            lambda: Cell(
                [Atom("H", (0.0, 0.0, 0.0)), Atom("H", (0.0, 0.0, 1.4))],
                np.eye(3) * 6.0,
                pbc=(True, True, True),
            ),
            (2, 1, 1),
            -1.2091749792,
        ),
        (
            "H2_2x2x2",
            lambda: Cell(
                [Atom("H", (0.0, 0.0, 0.0)), Atom("H", (0.0, 0.0, 1.4))],
                np.eye(3) * 6.0,
                pbc=(True, True, True),
            ),
            (2, 2, 2),
            -1.1543397147,
        ),
        ("H2O_triclinic", _h2o_triclinic_cell, (1, 1, 1), -75.2454412780),
        ("Diamond_gamma", _diamond_primitive_cell, (1, 1, 1), -74.1740117470),
    ],
)
def test_periodic_pbe0_pyscf_energy_parity_cpu(
    label: str,
    cell_fn: Callable[[], Cell],
    mesh: tuple[int, int, int],
    pyscf_energy: float,
) -> None:
    calc = Calculator(
        "pbe0-rks",
        basis="sto-3g",
        density_fitting=True,
        auxiliary_basis="def2-universal-jkfit",
        device="cpu",
    )
    kp = KPointSampling.gamma_centered(mesh)
    res = calc.singlepoint(cell_fn(), properties=("energy",), kpoints=kp)
    assert abs(res.energy - pyscf_energy) < 6.0e-5, (
        f"{label}: energy {res.energy:.9f} vs PySCF {pyscf_energy:.9f}"
    )


_PBE0_FD_REF_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def _pbe0_fd_reference(
    label: str,
    kpoints: KPointSampling | None,
    occupations: OccupationMetadata | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute and cache analytic PBE0 forces/stress once per xdist worker."""
    cached = _PBE0_FD_REF_CACHE.get(label)
    if cached is not None:
        return cached
    calc = Calculator(
        "pbe0-rks",
        basis="sto-3g",
        device="cpu",
        energy_tolerance=1e-11,
        density_tolerance=1e-9,
    )
    r0 = calc.singlepoint(
        _h2_triclinic_cell(),
        properties=("energy", "forces", "stress"),
        kpoints=kpoints,
        occupations=occupations,
    )
    f_ana = np.asarray(r0.forces, dtype=float)
    s_ana = np.asarray(r0.stress, dtype=float)
    assert np.allclose(s_ana, s_ana.T, atol=1e-12)
    assert np.allclose(np.sum(f_ana, axis=0), 0.0, atol=1e-8)
    _PBE0_FD_REF_CACHE[label] = (f_ana, s_ana)
    return f_ana, s_ana


@pytest.mark.parametrize(
    ("label", "kpoints", "occupations"),
    [
        ("gamma_fixed", None, None),
        ("mp_2x1x1_fixed", KPointSampling.monkhorst_pack((2, 1, 1)), None),
        (
            "mp_2x1x1_fermi",
            KPointSampling.monkhorst_pack((2, 1, 1)),
            OccupationMetadata.fermi_dirac(smearing_width_eh=0.05),
        ),
    ],
)
@pytest.mark.parametrize(
    "component",
    ["forces_atom0", "forces_atom1", "stress_diag", "stress_shear"],
)
def test_periodic_pbe0_analytic_forces_and_stress_match_fd_cpu(
    label: str,
    kpoints: KPointSampling | None,
    occupations: OccupationMetadata | None,
    component: str,
) -> None:
    calc = Calculator(
        "pbe0-rks",
        basis="sto-3g",
        device="cpu",
        energy_tolerance=1e-11,
        density_tolerance=1e-9,
    )
    cell0 = _h2_triclinic_cell()
    atoms = list(cell0.atoms)
    lattice = np.asarray(cell0.lattice, dtype=float)
    vol = abs(float(np.linalg.det(lattice)))
    f_ana, s_ana = _pbe0_fd_reference(label, kpoints, occupations)

    if component.startswith("forces_atom"):
        atom_idx = int(component.removeprefix("forces_atom"))
        h_r = 2.0e-4
        f_fd = np.zeros(3, dtype=float)
        for a in range(3):
            delta = np.zeros(3)
            delta[a] = h_r
            ap = [
                Atom(
                    at.atomic_number,
                    tuple(np.asarray(at.position) + (delta if j == atom_idx else 0.0)),
                )
                for j, at in enumerate(atoms)
            ]
            am = [
                Atom(
                    at.atomic_number,
                    tuple(np.asarray(at.position) - (delta if j == atom_idx else 0.0)),
                )
                for j, at in enumerate(atoms)
            ]
            ep = calc.singlepoint(
                Cell(ap, lattice, pbc=(True, True, True)),
                properties=("energy",),
                kpoints=kpoints,
                occupations=occupations,
            ).energy
            em = calc.singlepoint(
                Cell(am, lattice, pbc=(True, True, True)),
                properties=("energy",),
                kpoints=kpoints,
                occupations=occupations,
            ).energy
            f_fd[a] = -(ep - em) / (2.0 * h_r)
        assert np.max(np.abs(f_ana[atom_idx] - f_fd)) < 2.0e-5, (
            f"{label} {component} force FD mismatch"
        )
        return

    pairs = (
        [(0, 0), (1, 1), (2, 2)]
        if component == "stress_diag"
        else [(0, 1), (0, 2), (1, 2)]
    )
    h_eps = 2.0e-4
    for a, b in pairs:
        eps = np.zeros((3, 3))
        if a == b:
            eps[a, a] = h_eps
        else:
            eps[a, b] = eps[b, a] = 0.5 * h_eps

        def _eval(sign: float, strain: np.ndarray = eps) -> float:
            deform = np.eye(3) + sign * strain
            lat_d = lattice @ deform.T
            at_d = [
                Atom(at.atomic_number, tuple(deform @ np.asarray(at.position)))
                for at in atoms
            ]
            return calc.singlepoint(
                Cell(at_d, lat_d, pbc=(True, True, True)),
                properties=("energy",),
                kpoints=kpoints,
                occupations=occupations,
            ).energy

        s_fd_ab = (_eval(+1.0) - _eval(-1.0)) / (2.0 * h_eps * vol)
        assert abs(s_ana[a, b] - s_fd_ab) < 2.0e-6, (
            f"{label} {component} ({a},{b}) stress FD mismatch"
        )


@pytest.mark.parametrize(
    ("label", "cell_fn", "kpoints", "occupations"),
    [
        ("H2_gamma_fixed", _h2_triclinic_cell, None, None),
        (
            "H2_gamma_fermi",
            _h2_triclinic_cell,
            None,
            OccupationMetadata.fermi_dirac(smearing_width_eh=0.05),
        ),
        (
            "H2_2x1x1_MP",
            _h2_triclinic_cell,
            KPointSampling.monkhorst_pack((2, 1, 1)),
            None,
        ),
        (
            "H2_2x2x2_G",
            _h2_triclinic_cell,
            KPointSampling.gamma_centered((2, 2, 2)),
            None,
        ),
        (
            "H2_2x1x1_fermi",
            _h2_triclinic_cell,
            KPointSampling.monkhorst_pack((2, 1, 1)),
            OccupationMetadata.fermi_dirac(smearing_width_eh=0.05),
        ),
        ("H2O_tri_gamma", _h2o_triclinic_cell, None, None),
    ],
)
def test_periodic_pbe0_cuda_cpu_parity(
    label: str,
    cell_fn: Callable[[], Cell],
    kpoints: KPointSampling | None,
    occupations: OccupationMetadata | None,
) -> None:
    if not _cuda_available():
        pytest.skip("CUDA runtime/device not available")
    c_cpu = Calculator(
        "pbe0-rks",
        basis="sto-3g",
        device="cpu",
        energy_tolerance=1e-11,
        density_tolerance=1e-9,
    )
    c_gpu = Calculator(
        "pbe0-rks",
        basis="sto-3g",
        device="cuda",
        energy_tolerance=1e-11,
        density_tolerance=1e-9,
    )
    assert c_gpu.capabilities.periodic.supported is True
    assert c_gpu.capabilities.periodic.supports_exact_exchange is True

    cell = cell_fn()
    rc = c_cpu.singlepoint(
        cell,
        properties=("energy", "forces", "stress"),
        kpoints=kpoints,
        occupations=occupations,
    )
    rg = c_gpu.singlepoint(
        cell,
        properties=("energy", "forces", "stress"),
        kpoints=kpoints,
        occupations=occupations,
    )
    assert abs(rc.energy - rg.energy) < 1.0e-8, f"{label} energy mismatch"
    assert np.max(np.abs(np.asarray(rc.forces) - np.asarray(rg.forces))) < 1.0e-7, (
        f"{label} force mismatch"
    )
    assert np.max(np.abs(np.asarray(rc.stress) - np.asarray(rg.stress))) < 1.0e-8, (
        f"{label} stress mismatch"
    )
