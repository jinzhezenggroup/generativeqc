"""Tests for native CPU multi-threading, unblocked CPU analytic forces, and UX parity."""

from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from generativeqc import Atom, Calculator, GridSpec, KsOptions

WATER_ATOMS = (
    ("O", (0.0, 0.0, 0.11)),
    ("H", (0.0, 0.76, -0.46)),
    ("H", (0.0, -0.76, -0.46)),
)
OH_ATOMS = (
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, 0.0, 0.97)),
)
COMPACT_GRID = GridSpec(radial_points=12, angular_polar=4, angular_azimuth=8)


def _to_atoms(spec: tuple[tuple[str, tuple[float, float, float]], ...]) -> list[Atom]:
    return [Atom(symbol, position) for symbol, position in spec]


def _central_fd_forces(
    calc: Calculator,
    spec: tuple[tuple[str, tuple[float, float, float]], ...],
    *,
    charge: int = 0,
    multiplicity: int = 1,
    step: float = 1e-4,
) -> np.ndarray:
    """Compute central finite-difference forces (Hartree / Bohr) for oracle verification."""
    fd = np.zeros((len(spec), 3), dtype=float)
    for atom_idx in range(len(spec)):
        for coord_idx in range(3):
            plus = [
                Atom(
                    s,
                    tuple(
                        p[k] + (step if (i == atom_idx and k == coord_idx) else 0.0)
                        for k in range(3)
                    ),
                )
                for i, (s, p) in enumerate(spec)
            ]
            minus = [
                Atom(
                    s,
                    tuple(
                        p[k] - (step if (i == atom_idx and k == coord_idx) else 0.0)
                        for k in range(3)
                    ),
                )
                for i, (s, p) in enumerate(spec)
            ]
            e_plus = calc.singlepoint(
                plus,
                charge=charge,
                multiplicity=multiplicity,
                properties=["energy"],
            ).energy
            e_minus = calc.singlepoint(
                minus,
                charge=charge,
                multiplicity=multiplicity,
                properties=["energy"],
            ).energy
            fd[atom_idx, coord_idx] = -(e_plus - e_minus) / (2.0 * step)
    return fd


def test_direct_cpu_semilocal_returns_default_forces_and_fock_builds() -> None:
    """Unbudgeted Direct CPU semilocal KS returns forces by default and reports fock_builds."""
    water = _to_atoms(WATER_ATOMS)
    for method in ("lda-rks", "pbe-rks"):
        calc = Calculator(
            method,
            basis="def2-svp",
            device="cpu",
            ks_options=KsOptions(grid=COMPACT_GRID),
        )
        res = calc.singlepoint(water)
        assert res.forces is not None
        assert res.forces.shape == (3, 3)
        assert np.all(np.isfinite(res.forces))
        assert res.fock_builds is not None
        assert res.fock_builds >= 1

    # Also verify non-batch / explicit properties path and UKS.
    calc_uks = Calculator(
        "pbe-uks",
        basis="def2-svp",
        device="cpu",
        ks_options=KsOptions(grid=COMPACT_GRID),
    )
    res_uks = calc_uks.singlepoint(_to_atoms(OH_ATOMS), charge=0, multiplicity=2)
    assert res_uks.forces is not None
    assert res_uks.fock_builds is not None
    assert res_uks.fock_builds >= 1


def test_native_cpu_multithread_matches_single_thread() -> None:
    """Native host thread pool produces identical energies and forces across thread counts."""
    probe = (
        "import json; "
        "from generativeqc import Atom, Calculator, GridSpec, KsOptions; "
        "atoms = [Atom('O', (0.0, 0.0, 0.11)), Atom('H', (0.0, 0.76, -0.46)), Atom('H', (0.0, -0.76, -0.46))]; "
        "calc = Calculator('pbe-rks', basis='def2-svp', device='cpu', "
        "ks_options=KsOptions(grid=GridSpec(radial_points=12, angular_polar=4, angular_azimuth=8))); "
        "res = calc.singlepoint(atoms, properties=['energy', 'forces']); "
        "print(json.dumps({'energy': res.energy, 'forces': res.forces.tolist(), 'fock_builds': res.fock_builds}))"
    )
    outputs = {}
    for threads in ("1", "4"):
        env = dict(os.environ)
        env["GENERATIVEQC_NUM_THREADS"] = threads
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        import json

        outputs[threads] = json.loads(proc.stdout.strip().splitlines()[-1])

    assert abs(outputs["1"]["energy"] - outputs["4"]["energy"]) < 1e-11
    f1 = np.asarray(outputs["1"]["forces"], dtype=float)
    f4 = np.asarray(outputs["4"]["forces"], dtype=float)
    assert float(np.max(np.abs(f1 - f4))) < 1e-10
    assert outputs["1"]["fock_builds"] == outputs["4"]["fock_builds"]


def test_native_cpu_pool_safe_under_concurrent_outer_threads() -> None:
    """Concurrent outer Python callers serialize pool ownership cleanly without races or deadlocks."""
    water = _to_atoms(WATER_ATOMS)
    ref = Calculator(
        "pbe-rks",
        basis="def2-svp",
        device="cpu",
        ks_options=KsOptions(grid=COMPACT_GRID),
    ).singlepoint(water, properties=["energy", "forces"])

    def _run_once(_: int) -> tuple[float, np.ndarray]:
        calc = Calculator(
            "pbe-rks",
            basis="def2-svp",
            device="cpu",
            ks_options=KsOptions(grid=COMPACT_GRID),
        )
        r = calc.singlepoint(water, properties=["energy", "forces"])
        assert r.forces is not None
        return r.energy, r.forces

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(_run_once, range(4)))

    for energy, forces in results:
        assert abs(energy - ref.energy) < 1e-11
        assert float(np.max(np.abs(forces - ref.forces))) < 1e-10


@pytest.mark.parametrize(
    ("method", "density_fitting", "spec", "charge", "multiplicity"),
    [
        ("wb97m-v-rks", "none", WATER_ATOMS, 0, 1),
        ("wb97x-rks", "none", WATER_ATOMS, 0, 1),
        ("wb97x-rks", "auto", WATER_ATOMS, 0, 1),
        ("cam-b3lyp-rks", "none", WATER_ATOMS, 0, 1),
        ("r2scan+rvv10-rks", "none", WATER_ATOMS, 0, 1),
        ("r2scan+rvv10-rks", "auto", WATER_ATOMS, 0, 1),
        ("r2scan+rvv10-uks", "none", OH_ATOMS, 0, 2),
        ("r2scan+rvv10-uks", "auto", OH_ATOMS, 0, 2),
    ],
)
def test_unblocked_cpu_analytic_forces_match_finite_difference(
    method: str,
    density_fitting: str,
    spec: tuple[tuple[str, tuple[float, float, float]], ...],
    charge: int,
    multiplicity: int,
) -> None:
    """Verify newly unblocked CPU Direct and DF forces on def2-svp against central finite differences."""
    calc = Calculator(
        method,
        basis="def2-svp",
        device="cpu",
        density_fitting=density_fitting,
        ks_options=KsOptions(grid=COMPACT_GRID),
    )
    res = calc.singlepoint(
        _to_atoms(spec),
        charge=charge,
        multiplicity=multiplicity,
        properties=["energy", "forces"],
    )
    assert res.forces is not None
    assert res.fock_builds is not None and res.fock_builds >= 1
    fd = _central_fd_forces(calc, spec, charge=charge, multiplicity=multiplicity)
    assert float(np.max(np.abs(res.forces - fd))) < 5e-6
