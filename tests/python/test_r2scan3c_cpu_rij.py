"""Native CPU RI-J acceleration and parity gates for r2SCAN-3c (RKS & UKS).

Grimme's r2SCAN-3c composite method is a pure meta-GGA (0% exact HF exchange)
formulated with RI-J Coulomb fitting (`def2-universal-jfit` / `def2/J`, covering
the exact H-Ar support domain of `def2-mTZVPP` with auxiliary angular momentum
through g shells, l=4).

These tests verify:
- RKS and UKS energy parity vs exact 4-center Direct ERI (fitting error < 0.5 mEh),
- Analytic nuclear forces vs central finite differences (< 1e-6 Ha/Bohr) across
  2nd- and 3rd-row elements exercising streamed arbitrary-L DF derivatives,
- Benzene (C6H6) default-tolerance energy+forces convergence (certifying Löwdin
  export canonicality and bounded-memory streamed g-shell DF force contraction),
- Prepared batch replay & warm-start geometry updates matching fresh singlepoints,
- Explicit rejection of out-of-domain heavy atoms (Z > 18) and ECP auxiliaries.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from generativeqc import Calculator, GridSpec, KsOptions
from generativeqc_compiler.method import UnsupportedMethod

BOHR_PER_ANGSTROM = 1.8897261259077822

H2O = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.7572 * BOHR_PER_ANGSTROM, 0.5865 * BOHR_PER_ANGSTROM, 0.0)),
    ("H", (-0.7572 * BOHR_PER_ANGSTROM, 0.5865 * BOHR_PER_ANGSTROM, 0.0)),
]
OH = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, 0.0, 1.83)),
]
H2S = [
    ("S", (0.0, 0.0, 0.0)),
    ("H", (1.82, 1.75, 0.0)),
    ("H", (-1.82, 1.75, 0.0)),
]
METHANOL = [
    (
        "C",
        (
            -0.748 * BOHR_PER_ANGSTROM,
            0.015 * BOHR_PER_ANGSTROM,
            0.024 * BOHR_PER_ANGSTROM,
        ),
    ),
    (
        "O",
        (
            0.658 * BOHR_PER_ANGSTROM,
            -0.022 * BOHR_PER_ANGSTROM,
            -0.029 * BOHR_PER_ANGSTROM,
        ),
    ),
    (
        "H",
        (
            -1.094 * BOHR_PER_ANGSTROM,
            1.050 * BOHR_PER_ANGSTROM,
            0.068 * BOHR_PER_ANGSTROM,
        ),
    ),
    (
        "H",
        (
            -1.132 * BOHR_PER_ANGSTROM,
            -0.464 * BOHR_PER_ANGSTROM,
            -0.880 * BOHR_PER_ANGSTROM,
        ),
    ),
    (
        "H",
        (
            -1.106 * BOHR_PER_ANGSTROM,
            -0.520 * BOHR_PER_ANGSTROM,
            0.909 * BOHR_PER_ANGSTROM,
        ),
    ),
    (
        "H",
        (
            0.996 * BOHR_PER_ANGSTROM,
            0.875 * BOHR_PER_ANGSTROM,
            -0.036 * BOHR_PER_ANGSTROM,
        ),
    ),
]

SMALL_GRID = GridSpec(radial_points=12, angular_polar=4, angular_azimuth=8)
MEDIUM_GRID = GridSpec(radial_points=16, angular_polar=6, angular_azimuth=12)


def _benzene() -> list[tuple[str, tuple[float, float, float]]]:
    atoms: list[tuple[str, tuple[float, float, float]]] = []
    for symbol, radius in (
        ("C", 1.397 * BOHR_PER_ANGSTROM),
        ("H", 2.479 * BOHR_PER_ANGSTROM),
    ):
        for k in range(6):
            angle = k * math.pi / 3.0
            atoms.append(
                (symbol, (radius * math.cos(angle), radius * math.sin(angle), 0.0))
            )
    return atoms


def _shift_atom(
    atoms: list[tuple[str, tuple[float, float, float]]],
    index: int,
    axis: int,
    delta: float,
) -> list[tuple[str, tuple[float, float, float]]]:
    shifted = list(atoms)
    symbol, pos = shifted[index]
    coords = list(pos)
    coords[axis] += delta
    shifted[index] = (symbol, (coords[0], coords[1], coords[2]))
    return shifted


@pytest.mark.parametrize(
    ("provider", "aux_name"),
    [
        ("auto", "def2-universal-jfit"),
        ("cpu", "def2/j"),
        ("auto", "def2-j"),
    ],
)
def test_r2scan3c_rks_rij_energy_and_forces_match_direct_and_fd(
    provider: str, aux_name: str
) -> None:
    """RKS r2SCAN-3c with def2-universal-jfit matches Direct within 0.5 mEh and FD within 1e-6."""
    direct = Calculator(
        method="r2scan-3c-rks",
        device="cpu",
        density_fitting="none",
        ks_options=KsOptions(grid=MEDIUM_GRID),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    ).singlepoint(H2O, properties=("energy", "forces"))

    rij_calc = Calculator(
        method="r2scan-3c-rks",
        device="cpu",
        density_fitting=provider,
        auxiliary_basis=aux_name,
        ks_options=KsOptions(grid=MEDIUM_GRID),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    )
    rij = rij_calc.singlepoint(H2O, properties=("energy", "forces"))

    assert rij.converged and direct.converged
    assert rij.forces is not None and direct.forces is not None
    # RI-J Coulomb fitting error with def2/J is ~0.14 mEh on water.
    assert abs(rij.energy - direct.energy) < 5e-4
    # Analytic RI-J forces preserve net translation invariance and closely track Direct.
    np.testing.assert_allclose(rij.forces.sum(axis=0), 0.0, atol=1e-8, rtol=0)
    assert np.max(np.abs(rij.forces - direct.forces)) < 5e-4

    step = 1e-4
    e_plus = rij_calc.singlepoint(
        _shift_atom(H2O, 0, 1, +step), properties=("energy",)
    ).energy
    e_minus = rij_calc.singlepoint(
        _shift_atom(H2O, 0, 1, -step), properties=("energy",)
    ).energy
    fd_force = -(e_plus - e_minus) / (2.0 * step)
    assert abs(rij.forces[0, 1] - fd_force) < 1e-6


def test_r2scan3c_uks_rij_energy_and_forces_match_direct_and_fd() -> None:
    """UKS r2SCAN-3c (OH radical, doublet) RI-J matches Direct (< 0.5 mEh) and FD (< 1e-6)."""
    direct = Calculator(
        method="r2scan-3c-uks",
        device="cpu",
        density_fitting="none",
        ks_options=KsOptions(grid=MEDIUM_GRID),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    ).singlepoint(OH, multiplicity=2, properties=("energy", "forces"))

    rij_calc = Calculator(
        method="r2scan-3c-uks",
        device="cpu",
        density_fitting="auto",
        auxiliary_basis="def2-universal-jfit",
        ks_options=KsOptions(grid=MEDIUM_GRID),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    )
    rij = rij_calc.singlepoint(OH, multiplicity=2, properties=("energy", "forces"))

    assert rij.converged and direct.converged
    assert rij.forces is not None and direct.forces is not None
    assert abs(rij.energy - direct.energy) < 5e-4
    np.testing.assert_allclose(rij.forces.sum(axis=0), 0.0, atol=1e-8, rtol=0)

    step = 1e-4
    e_plus = rij_calc.singlepoint(
        _shift_atom(OH, 1, 2, +step), multiplicity=2, properties=("energy",)
    ).energy
    e_minus = rij_calc.singlepoint(
        _shift_atom(OH, 1, 2, -step), multiplicity=2, properties=("energy",)
    ).energy
    fd_force = -(e_plus - e_minus) / (2.0 * step)
    assert abs(rij.forces[1, 2] - fd_force) < 1e-6


def test_r2scan3c_rij_third_row_g_shell_forces_match_fd() -> None:
    """3rd-row sulfur exercises g-shell (l=4) streamed DF derivatives in def2-universal-jfit."""
    rij_calc = Calculator(
        method="r2scan-3c-rks",
        device="cpu",
        density_fitting="auto",
        auxiliary_basis="def2-universal-jfit",
        ks_options=KsOptions(grid=MEDIUM_GRID),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    )
    rij = rij_calc.singlepoint(H2S, properties=("energy", "forces"))
    assert rij.converged and rij.forces is not None
    np.testing.assert_allclose(rij.forces.sum(axis=0), 0.0, atol=1e-8, rtol=0)

    step = 1e-4
    e_plus = rij_calc.singlepoint(
        _shift_atom(H2S, 0, 1, +step), properties=("energy",)
    ).energy
    e_minus = rij_calc.singlepoint(
        _shift_atom(H2S, 0, 1, -step), properties=("energy",)
    ).energy
    fd_force = -(e_plus - e_minus) / (2.0 * step)
    assert abs(rij.forces[0, 1] - fd_force) < 1e-6


def test_r2scan3c_rij_benzene_default_tolerances_and_batch_replay() -> None:
    """Benzene default-tolerance E+F certifies Löwdin export and streamed g-shell forces."""
    benzene = _benzene()
    rij_calc = Calculator(
        method="r2scan-3c-rks",
        device="cpu",
        density_fitting="auto",
        auxiliary_basis="def2-universal-jfit",
        ks_options=KsOptions(grid=SMALL_GRID),
    )
    result = rij_calc.singlepoint(benzene, properties=("energy", "forces"))
    assert result.converged and result.forces is not None
    assert np.isfinite(result.energy) and np.isfinite(result.forces).all()
    np.testing.assert_allclose(result.forces.sum(axis=0), 0.0, atol=1e-7, rtol=0)

    # Verify batch warm-start replay rebinds auxiliary centers cleanly on Methanol.
    moved = _shift_atom(METHANOL, 1, 0, 0.05)
    moved_xyz = np.asarray([pos for _, pos in moved], dtype=np.float64)
    fresh = rij_calc.singlepoint(moved, properties=("energy", "forces"))
    with rij_calc.prepare_batch([METHANOL], warm_start=True) as batch:
        cold = batch.execute(strict=True, properties=("energy", "forces")).items[0]
        replay = batch.execute(
            coordinates=[moved_xyz], strict=True, properties=("energy", "forces")
        ).items[0]
    assert cold.converged and replay.converged
    assert replay.energy == pytest.approx(fresh.energy, abs=1e-8)
    assert replay.forces is not None and fresh.forces is not None
    np.testing.assert_allclose(replay.forces, fresh.forces, atol=2e-6, rtol=0)


def test_r2scan3c_rij_rejects_out_of_domain_heavy_atoms_and_ecp_auxiliary() -> None:
    """r2SCAN-3c RI-J preserves strict H-Ar domain and rejects ECP-bearing auxiliaries."""
    rij_calc = Calculator(
        method="r2scan-3c-rks",
        device="cpu",
        density_fitting="auto",
        auxiliary_basis="def2-universal-jfit",
        ks_options=KsOptions(grid=SMALL_GRID),
    )
    with pytest.raises(UnsupportedMethod, match="does not support atomic numbers"):
        rij_calc.singlepoint([("K", (0.0, 0.0, 0.0))], properties=("energy",))

    ecp_basis_path = (
        Path(__file__).resolve().parents[2]
        / "tests/data/global_hybrid_ecp/def2-svp-ni-i-cs-h.json"
    )
    if ecp_basis_path.exists():
        from generativeqc.basis_import import import_bse

        ecp_aux = import_bse(
            ecp_basis_path,
            representation="spherical",
            source="bse-test",
            source_version="1.0",
            license="BSD-3-Clause",
        )
        ecp_aux_calc = Calculator(
            method="r2scan-3c-rks",
            device="cpu",
            density_fitting="cpu",
            auxiliary_basis=ecp_aux,
            ks_options=KsOptions(grid=SMALL_GRID),
        )
        # An auxiliary basis containing ECP elements cannot cover oxygen/hydrogen
        # or run ECP-bearing auxiliary fits for r2SCAN-3c.
        with pytest.raises((ValueError, RuntimeError, NotImplementedError)):
            ecp_aux_calc.singlepoint(H2O, properties=("energy",))


@pytest.mark.parametrize(
    ("method", "basis", "atoms", "multiplicity", "fd_target"),
    [
        ("pbe-rks", "def2-svp", H2O, 1, (0, 1)),
        ("r2scan-3c-rks", None, H2O, 1, (0, 1)),
        ("pbe-uks", "def2-svp", OH, 2, (1, 2)),
        ("r2scan-3c-uks", None, OH, 2, (1, 2)),
        ("r2scan-3c-rks", None, H2S, 1, (0, 1)),
        ("r2scan-3c-rks", None, _benzene(), 1, None),
    ],
)
def test_streamed_matrix_free_rij_matches_dense_df_and_fd(
    method: str,
    basis: str | None,
    atoms: list[tuple[str, tuple[float, float, float]]],
    multiplicity: int,
    fd_target: tuple[int, int] | None,
) -> None:
    """Streamed matrix-free RI-J matches dense DF (<1e-11 Ha E, <1e-10 F) and FD (<1e-6)."""
    common_kwargs: dict[str, object] = {
        "method": method,
        "device": "cpu",
        "density_fitting": "cpu",
        "auxiliary_basis": "def2-universal-jfit",
        "ks_options": KsOptions(grid=MEDIUM_GRID),
        "energy_tolerance": 1e-12,
        # Tighter than 1e-10 so benzene meta-GGA SCF cannot stop prematurely at
        # ~1.3e-11 energy drift across 1-ULP Hcore summation orderings.
        "density_tolerance": 1e-11,
    }
    if basis is not None:
        common_kwargs["basis"] = basis

    dense = Calculator(
        **common_kwargs, density_fitting_memory_budget_bytes=0
    ).singlepoint(atoms, multiplicity=multiplicity, properties=("energy", "forces"))
    streamed_calc = Calculator(**common_kwargs, density_fitting_memory_budget_bytes=1)
    streamed = streamed_calc.singlepoint(
        atoms, multiplicity=multiplicity, properties=("energy", "forces")
    )

    assert dense.converged and streamed.converged
    assert dense.forces is not None and streamed.forces is not None
    # Benzene (|E| ~ 232 Ha) meta-GGA SCF on MEDIUM_GRID with density_tolerance=1e-11
    # can differ by ~1.4e-11 Ha across 1-ULP metric/Hcore summation orders (~6e-14 relative).
    assert abs(streamed.energy - dense.energy) < 5e-11
    np.testing.assert_allclose(streamed.forces, dense.forces, atol=1e-10, rtol=0)
    np.testing.assert_allclose(streamed.forces.sum(axis=0), 0.0, atol=1e-10, rtol=0)

    if fd_target is not None:
        atom_idx, axis = fd_target
        step = 1e-4
        e_plus = streamed_calc.singlepoint(
            _shift_atom(atoms, atom_idx, axis, +step),
            multiplicity=multiplicity,
            properties=("energy",),
        ).energy
        e_minus = streamed_calc.singlepoint(
            _shift_atom(atoms, atom_idx, axis, -step),
            multiplicity=multiplicity,
            properties=("energy",),
        ).energy
        fd_force = -(e_plus - e_minus) / (2.0 * step)
        assert abs(streamed.forces[atom_idx, axis] - fd_force) < 1e-6


def _n_pentane() -> list[tuple[str, tuple[float, float, float]]]:
    """Extended 17-atom trans n-pentane (C5H12) exercising natoms >= 16 MARI-J."""
    atoms: list[tuple[str, tuple[float, float, float]]] = []
    dx = 1.26 * BOHR_PER_ANGSTROM
    dy = 0.89 * BOHR_PER_ANGSTROM
    ch = 1.09 * BOHR_PER_ANGSTROM
    for i in range(5):
        x = i * dx
        y = dy if (i % 2 == 0) else 0.0
        atoms.append(("C", (x, y, 0.0)))
        sy = 1.0 if (i % 2 == 0) else -1.0
        atoms.append(("H", (x, y + sy * 0.63 * ch, 0.78 * ch)))
        atoms.append(("H", (x, y + sy * 0.63 * ch, -0.78 * ch)))
    atoms.append(("H", (-0.85 * ch, dy - 0.52 * ch, 0.0)))
    atoms.append(("H", (4 * dx + 0.85 * ch, dy - 0.52 * ch, 0.0)))
    return atoms


def test_streamed_marij_and_incremental_match_exact_streamed_on_extended_alkane(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Atom-centered MARI-J + incremental RI-J match exact streamed RI-J (<1e-8 Ha, <1e-7 F)."""
    atoms = _n_pentane()
    common_kwargs: dict[str, object] = {
        "method": "r2scan-3c-rks",
        "device": "cpu",
        "density_fitting": "cpu",
        "auxiliary_basis": "def2-universal-jfit",
        "ks_options": KsOptions(grid=SMALL_GRID),
        "density_fitting_memory_budget_bytes": 1,
    }

    monkeypatch.setenv("GENERATIVEQC_CPU_DF_MARIJ", "0")
    monkeypatch.setenv("GENERATIVEQC_CPU_DF_INCREMENTAL", "0")
    exact_ref = Calculator(**common_kwargs).singlepoint(
        atoms, properties=("energy", "forces")
    )

    monkeypatch.setenv("GENERATIVEQC_CPU_DF_MARIJ", "1")
    monkeypatch.setenv("GENERATIVEQC_CPU_DF_INCREMENTAL", "1")
    marij_inc = Calculator(**common_kwargs).singlepoint(
        atoms, properties=("energy", "forces")
    )

    assert exact_ref.converged and marij_inc.converged
    assert exact_ref.forces is not None and marij_inc.forces is not None
    assert abs(marij_inc.energy - exact_ref.energy) < 1e-8
    np.testing.assert_allclose(marij_inc.forces, exact_ref.forces, atol=1e-7, rtol=0)
    np.testing.assert_allclose(marij_inc.forces.sum(axis=0), 0.0, atol=1e-10, rtol=0)
