"""Explicit CPU PBE0 RKS/UKS DF-JK shared native host leases across SDK, CLI, and Python."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from generativeqc import (
    Atom,
    BasisProvenance,
    BasisSet,
    BasisShell,
    Calculator,
    ElementBasis,
    GridSpec,
    KsOptions,
)
from generativeqc.host_resources import HostResources
from test_dft_df_public import pyscf_energy

H2 = (Atom(1, (0.0, 0.0, -0.7)), Atom(1, (0.0, 0.0, 0.7)))
HEH = (Atom(2, (0.0, 0.0, -0.7)), Atom(1, (0.0, 0.0, 0.7)))
NAH = (Atom(11, (0.0, 0.0, 0.0)), Atom(1, (0.0, 0.0, 3.5)))
SMALL_GRID = GridSpec(radial_points=12, angular_polar=6, angular_azimuth=12)


def _resolve_cli(calculator: Calculator) -> Path | None:
    env = os.environ.get("GENERATIVEQC_CLI")
    if env:
        candidate = Path(env)
        if candidate.is_file():
            return candidate
    lib_path = getattr(calculator._library, "_name", None)
    if lib_path:
        candidate = Path(lib_path).resolve().parent / "generativeqc"
        if candidate.is_file():
            return candidate
    return None


def _nah_ecp_basis_and_json(tmp_path: Path) -> tuple[BasisSet, Path]:
    """Minimal scalar-ECP NaH orbital basis (10-electron Na core) with JSON copy for CLI."""
    potential = [
        {
            "ecp_type": "scalar_ecp",
            "angular_momentum": [0],
            "r_exponents": [2],
            "gaussian_exponents": ["0.8"],
            "coefficients": [["-2.0"]],
        }
    ]
    na = ElementBasis(
        11,
        (
            BasisShell(0, ("0.7", "0.25"), (("0.6", "0.4"),)),
            BasisShell(1, ("0.35",), (("1.0",),)),
        ),
        ecp_core_electrons=10,
        ecp_data=json.dumps(potential),
    )
    hydrogen = ElementBasis(
        1,
        (BasisShell(0, ("1.2", "0.3"), (("0.5", "0.5"),)),),
    )
    basis = BasisSet(
        "synthetic-nah-ecp-df-jk",
        (na, hydrogen),
        BasisProvenance("synthetic test", "1", "CC0", "0" * 64),
        "spherical",
    )

    def _canonical(value: object) -> str:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)

    payload: dict[str, Any] = {
        "schema": "generativeqc.basis",
        "schema_version": 1,
        "name": "synthetic-nah-ecp-df-jk",
        "representation": "spherical",
        "exponent_units": "bohr^-2",
        "normalization": "normalized-primitives; native-normalized-contractions",
        "ordering": "CCA-cartesian; libcint-real-spherical",
        "provenance": {
            "source": "synthetic",
            "version": "1",
            "license": "CC0",
            "checksum": "c" * 64,
        },
        "elements": [
            {
                "atomic_number": 11,
                "nuclear_charge": 11,
                "ecp_core_electrons": 10,
                "ecp_data": _canonical(potential),
                "shells": [
                    {
                        "angular_momentum": 0,
                        "source_group": 0,
                        "exponents": ["0.7", "0.25"],
                        "coefficients": [["0.6", "0.4"]],
                    },
                    {
                        "angular_momentum": 1,
                        "source_group": 1,
                        "exponents": ["0.35"],
                        "coefficients": [["1.0"]],
                    },
                ],
            },
            {
                "atomic_number": 1,
                "nuclear_charge": 1,
                "ecp_core_electrons": 0,
                "ecp_data": None,
                "shells": [
                    {
                        "angular_momentum": 0,
                        "source_group": 0,
                        "exponents": ["1.2", "0.3"],
                        "coefficients": [["0.5", "0.5"]],
                    }
                ],
            },
        ],
    }
    payload["checksum"] = hashlib.sha256(_canonical(payload).encode()).hexdigest()
    path = tmp_path / "nah_ecp.json"
    path.write_text(_canonical(payload), encoding="utf-8")
    return basis, path


@pytest.mark.parametrize(
    ("method", "atoms", "multiplicity"),
    [
        ("pbe0-rks", H2, 1),
        ("pbe0-uks", HEH, 2),
    ],
)
def test_explicit_cpu_pbe0_df_jk_host_lease_and_cli_parity(
    method: str,
    atoms: tuple[Atom, ...],
    multiplicity: int,
    tmp_path: Path,
) -> None:
    """Explicit CPU PBE0 DF-JK uses its distinct inventory, exact lease, and CLI parity."""
    calc = Calculator(
        method=method,
        basis="sto-3g",
        auxiliary_basis="def2-svp",
        device="cpu",
        density_fitting="cpu",
        initial_guess=None,
        ks_options=KsOptions(grid=SMALL_GRID),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-14,
    )
    inputs: dict[str, Any] = {"multiplicities": [multiplicity]}

    # density_fitting="auto" selects Direct on CPU PBE0; it must never silently
    # reuse the DF-JK lease or substitute DF-J.
    auto_calc = Calculator(
        method=method,
        basis="sto-3g",
        auxiliary_basis="def2-svp",
        device="cpu",
        density_fitting="auto",
        initial_guess=None,
        ks_options=KsOptions(grid=SMALL_GRID),
    )
    with pytest.raises(NotImplementedError, match="CPU DF KS host resource plans"):
        auto_calc.estimate_resources([atoms], properties=("energy",), **inputs)

    energy_plan = calc.estimate_resources(
        [atoms], properties=("energy",), **inputs
    ).require_feasible()
    force_plan = calc.estimate_resources(
        [atoms], properties=("energy", "forces"), **inputs
    ).require_feasible()
    energy_schedule = json.loads(energy_plan.requests[0].identity.schedule)
    force_schedule = json.loads(force_plan.requests[0].identity.schedule)
    assert energy_schedule["fleet_inventory"] == "native-cpu-df-jk-v1"
    assert force_schedule["fleet_inventory"] == "native-cpu-df-jk-force-v1"
    assert force_plan.peak_bytes["host"] > energy_plan.peak_bytes["host"]

    # Distinct from DF-J: on a non-tiny orbital/auxiliary topology where
    # exchange apply and reverse-weight scratch are not masked by fixed setup
    # overhead, DF-JK strictly exceeds DF-J PBE for both energy and forces.
    water = (
        Atom(8, (0.0, 0.0, 0.0)),
        Atom(1, (0.0, 1.43, 1.11)),
        Atom(1, (0.0, -1.43, 1.11)),
    )
    water_inputs: dict[str, Any] = (
        {"charges": [0], "multiplicities": [1]}
        if multiplicity == 1
        else {"charges": [1], "multiplicities": [2]}
    )
    pbe0_water = Calculator(
        method=method,
        basis="def2-svp",
        auxiliary_basis="def2-tzvp",
        device="cpu",
        density_fitting="cpu",
        initial_guess=None,
        ks_options=KsOptions(grid=SMALL_GRID),
    )
    pbe_water = Calculator(
        method="pbe-rks" if multiplicity == 1 else "pbe-uks",
        basis="def2-svp",
        auxiliary_basis="def2-tzvp",
        device="cpu",
        density_fitting="cpu",
        initial_guess=None,
        ks_options=KsOptions(grid=SMALL_GRID),
    )
    pbe0_water_e = pbe0_water.estimate_resources(
        [water], properties=("energy",), **water_inputs
    ).require_feasible()
    pbe_water_e = pbe_water.estimate_resources(
        [water], properties=("energy",), **water_inputs
    ).require_feasible()
    pbe0_water_f = pbe0_water.estimate_resources(
        [water], properties=("energy", "forces"), **water_inputs
    ).require_feasible()
    pbe_water_f = pbe_water.estimate_resources(
        [water], properties=("energy", "forces"), **water_inputs
    ).require_feasible()
    assert pbe0_water_e.peak_bytes["host"] > pbe_water_e.peak_bytes["host"]
    assert pbe0_water_f.peak_bytes["host"] > pbe_water_f.peak_bytes["host"]

    # Energy-only lease cannot replay forces.
    exact_energy = energy_plan.peak_bytes["host"]
    with HostResources(exact_energy) as pool:
        with calc.prepare_batch(
            [atoms], resource_plan=energy_plan, host_resources=pool, **inputs
        ) as batch:
            with pytest.raises(NotImplementedError, match="energy only"):
                batch.execute(properties=("energy", "forces"))
            e_item = batch.execute(strict=True, properties=("energy",)).items[0]
        assert pool.snapshot().owner_count == 0

    # Force lease: 1-byte-short refuses atomically, exact cap runs cold + warm + moved.
    exact_force = force_plan.peak_bytes["host"]
    with HostResources(exact_force - 1) as short:
        with pytest.raises(MemoryError, match="out of memory|capacity|limit"):
            calc.prepare_batch(
                [atoms], resource_plan=force_plan, host_resources=short, **inputs
            )
        assert short.snapshot().owner_count == 0

    uncapped = calc.singlepoint(
        atoms, multiplicity=multiplicity, properties=("energy", "forces")
    )
    moved = [
        (atoms[0].position[0], atoms[0].position[1], atoms[0].position[2] - 0.1),
        (atoms[1].position[0], atoms[1].position[1], atoms[1].position[2] + 0.1),
    ]
    moved_atoms = (
        Atom(atoms[0].atomic_number, moved[0]),
        Atom(atoms[1].atomic_number, moved[1]),
    )
    uncapped_moved = calc.singlepoint(
        moved_atoms, multiplicity=multiplicity, properties=("energy", "forces")
    )
    with HostResources(exact_force) as pool:
        with calc.prepare_batch(
            [atoms], resource_plan=force_plan, host_resources=pool, **inputs
        ) as batch:
            live = pool.snapshot()
            assert live.owner_count == 1
            assert live.retained_bytes + live.workspace_bytes == exact_force
            cold = batch.execute(strict=True, properties=("energy", "forces")).items[0]
            warm = batch.execute(strict=True, properties=("energy", "forces")).items[0]
            displaced = batch.execute(
                [moved], strict=True, properties=("energy", "forces")
            ).items[0]
            assert warm.warm_start_used
            assert pool.snapshot() == live
        assert pool.snapshot().owner_count == 0

    assert e_item.energy == pytest.approx(uncapped.energy, abs=1e-12)
    assert cold.energy == pytest.approx(uncapped.energy, abs=1e-12)
    np.testing.assert_allclose(cold.forces, uncapped.forces, atol=1e-10, rtol=0)
    assert displaced.energy == pytest.approx(uncapped_moved.energy, abs=1e-12)
    np.testing.assert_allclose(
        displaced.forces, uncapped_moved.forces, atol=1e-10, rtol=0
    )

    raw_atoms = [("H" if a.atomic_number == 1 else "He", a.position) for a in atoms]
    assert cold.energy == pytest.approx(
        pyscf_energy(calc, raw_atoms, multiplicity, "PBE0"), abs=1e-8
    )

    # Python-free native CLI parity: quote, exact-cap run, and 1-byte-short refusal.
    cli = _resolve_cli(calc)
    if cli is None:
        pytest.skip("native CLI executable not present beside loaded library")
    xyz = tmp_path / f"{method}.xyz"
    lines = [str(len(atoms)), "Bohr"]
    for a in atoms:
        sym = "H" if a.atomic_number == 1 else "He"
        lines.append(f"{sym} {a.position[0]} {a.position[1]} {a.position[2]}")
    xyz.write_text("\n".join(lines) + "\n", encoding="utf-8")
    common = [
        str(xyz),
        "--units",
        "bohr",
        "--method",
        method,
        "--basis",
        "sto-3g",
        "--auxiliary-basis",
        "def2-svp",
        "--backend",
        "cpu",
        "--density-fitting",
        "cpu",
        "--initial-guess",
        "none",
        "--multiplicity",
        str(multiplicity),
        "--forces",
        "--grid-radial-points",
        "12",
        "--grid-polar-points",
        "6",
        "--grid-azimuth-points",
        "12",
        "--energy-tolerance",
        "1e-12",
        "--density-tolerance",
        "1e-10",
        "--screening-tolerance",
        "1e-14",
    ]
    quoted = subprocess.run(
        [str(cli), "resources", *common],
        capture_output=True,
        text=True,
        check=True,
    )
    quoted_json = json.loads(quoted.stdout)
    assert quoted_json["status"] == "feasible"
    assert quoted_json["host_fleet_composition"] == "native-cpu-df-jk-capacity"
    cli_peak = quoted_json["peak_bytes"]["host"]
    assert cli_peak == exact_force

    short_cli = subprocess.run(
        [str(cli), "run", *common, "--host-bytes", str(cli_peak - 1)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert short_cli.returncode != 0
    assert short_cli.stdout == ""

    exact_cli = subprocess.run(
        [str(cli), "run", *common, "--host-bytes", str(cli_peak), "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_result = json.loads(exact_cli.stdout)
    assert cli_result["energy_hartree"] == pytest.approx(uncapped.energy, abs=1e-11)
    np.testing.assert_allclose(
        cli_result["forces_hartree_per_bohr"], uncapped.forces, atol=1e-9, rtol=0
    )


@pytest.mark.parametrize(
    ("method", "charge", "multiplicity"),
    [
        ("pbe0-rks", 0, 1),
        ("pbe0-uks", 1, 2),
    ],
)
def test_scalar_ecp_cpu_pbe0_df_jk_host_lease_fd_and_cli(
    method: str,
    charge: int,
    multiplicity: int,
    tmp_path: Path,
) -> None:
    """Leased scalar-ECP NaH/NaH+ CPU PBE0 DF-JK matches finite differences and CLI."""
    ecp_basis, basis_json = _nah_ecp_basis_and_json(tmp_path)
    calc = Calculator(
        method=method,
        basis=ecp_basis,
        auxiliary_basis="def2-svp",
        basis_representation="spherical",
        device="cpu",
        density_fitting="cpu",
        initial_guess=None,
        ks_options=KsOptions(grid=SMALL_GRID),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-14,
    )
    inputs: dict[str, Any] = {
        "charges": [charge],
        "multiplicities": [multiplicity],
    }

    # Missing explicit auxiliary must refuse for ECP DF-JK.
    no_aux = Calculator(
        method=method,
        basis=ecp_basis,
        basis_representation="spherical",
        device="cpu",
        density_fitting="cpu",
        initial_guess=None,
        ks_options=KsOptions(grid=SMALL_GRID),
    )
    with pytest.raises((NotImplementedError, ValueError)):
        no_aux.estimate_resources([NAH], properties=("energy", "forces"), **inputs)

    plan = calc.estimate_resources(
        [NAH], properties=("energy", "forces"), **inputs
    ).require_feasible()
    exact = plan.peak_bytes["host"]

    with HostResources(exact - 1) as short:
        with pytest.raises(MemoryError, match="out of memory|capacity|limit"):
            calc.prepare_batch(
                [NAH], resource_plan=plan, host_resources=short, **inputs
            )
        assert short.snapshot().owner_count == 0

    with HostResources(exact) as pool:
        with calc.prepare_batch(
            [NAH], resource_plan=plan, host_resources=pool, **inputs
        ) as batch:
            live = pool.snapshot()
            assert live.owner_count == 1
            assert live.retained_bytes + live.workspace_bytes == exact
            item = batch.execute(strict=True, properties=("energy", "forces")).items[0]
        assert pool.snapshot().owner_count == 0

    # Independent 4-point central finite difference of total energy along bond axis.
    step = 5e-4
    energies = []
    for offset in (-2, -1, 1, 2):
        displaced = (
            Atom(11, (0.0, 0.0, 0.0)),
            Atom(1, (0.0, 0.0, 3.5 + offset * step)),
        )
        energies.append(
            calc.singlepoint(
                displaced,
                charge=charge,
                multiplicity=multiplicity,
                properties=("energy",),
            ).energy
        )
    fd_fz_h = -(energies[0] - 8 * energies[1] + 8 * energies[2] - energies[3]) / (
        12 * step
    )
    assert item.forces[1, 2] == pytest.approx(fd_fz_h, abs=2e-6)
    assert item.forces[0, 2] == pytest.approx(-fd_fz_h, abs=2e-6)

    cli = _resolve_cli(calc)
    if cli is None:
        pytest.skip("native CLI executable not present beside loaded library")
    xyz = tmp_path / f"nah_{method}.xyz"
    xyz.write_text("2\nBohr\nNa 0 0 0\nH 0 0 3.5\n", encoding="utf-8")
    common = [
        str(xyz),
        "--units",
        "bohr",
        "--method",
        method,
        "--basis",
        str(basis_json),
        "--auxiliary-basis",
        "def2-svp",
        "--representation",
        "spherical",
        "--backend",
        "cpu",
        "--density-fitting",
        "cpu",
        "--initial-guess",
        "none",
        "--charge",
        str(charge),
        "--multiplicity",
        str(multiplicity),
        "--forces",
        "--grid-radial-points",
        "12",
        "--grid-polar-points",
        "6",
        "--grid-azimuth-points",
        "12",
        "--energy-tolerance",
        "1e-12",
        "--density-tolerance",
        "1e-10",
        "--screening-tolerance",
        "1e-14",
    ]
    quoted = subprocess.run(
        [str(cli), "resources", *common],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_peak = json.loads(quoted.stdout)["peak_bytes"]["host"]
    assert cli_peak == exact

    short_cli = subprocess.run(
        [str(cli), "run", *common, "--host-bytes", str(cli_peak - 1)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert short_cli.returncode != 0
    assert short_cli.stdout == ""

    exact_cli = subprocess.run(
        [str(cli), "run", *common, "--host-bytes", str(cli_peak), "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_result = json.loads(exact_cli.stdout)
    assert cli_result["energy_hartree"] == pytest.approx(item.energy, abs=1e-11)
    np.testing.assert_allclose(
        cli_result["forces_hartree_per_bohr"], item.forces, atol=1e-9, rtol=0
    )
