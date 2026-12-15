"""Native CPU HF host leases across Direct, Fitted, ECP, and preliminary guesses."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from generativeqc import Calculator, InitialGuessSpec, ResourceBudget
from generativeqc.host_resources import HostResources

H2 = ((1, (0.0, 0.0, -0.7)), (1, (0.0, 0.0, 0.7)))


def _resolve_cli(calculator: Calculator) -> Path | None:
    """Locate the matching native CLI executable beside the loaded library."""
    library_path = Path(str(calculator._library._name)).resolve()
    candidates = [library_path.parent / "generativeqc"]
    prefix = os.environ.get("GENERATIVEQC_INSTALLED_PREFIX")
    if prefix:
        candidates.append(Path(prefix) / "bin" / "generativeqc")
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


def _python_free_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = "/nonexistent"
    env["PYTHONPATH"] = "/nonexistent"
    env["PYTHONHOME"] = "/nonexistent"
    return env


@pytest.mark.parametrize(
    ("method", "charge", "multiplicity", "density_fitting", "auxiliary_basis"),
    (
        ("rhf", 0, 1, "none", None),
        ("uhf", 1, 2, "none", None),
        ("rhf", 0, 1, "cpu", None),
        ("uhf", 1, 2, "cpu", None),
        ("rhf", 0, 1, "cpu", "def2-svp"),
        ("uhf", 1, 2, "cpu", "def2-svp"),
    ),
)
def test_cpu_hf_host_lease_direct_and_fitted_exact_admission_and_cleanup(
    method: str,
    charge: int,
    multiplicity: int,
    density_fitting: str,
    auxiliary_basis: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct and fitted CPU RHF/UHF bind exact native host leases across fleets."""
    calculator = Calculator(
        method=method,
        basis="sto-3g",
        auxiliary_basis=auxiliary_basis,
        device="cpu",
        density_fitting=density_fitting,
        initial_guess=None,
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-14,
    )
    inputs = {"charges": [charge], "multiplicities": [multiplicity]}
    plan = calculator.estimate_resources(
        [H2], properties=("energy", "forces"), **inputs
    ).require_feasible()
    exact = plan.peak_bytes["host"]
    assert exact > 0

    exact_plan = calculator.estimate_resources(
        [H2],
        properties=("energy", "forces"),
        budget=ResourceBudget(host_bytes=exact),
        **inputs,
    ).require_feasible()
    assert exact_plan.peak_bytes["host"] == exact
    below = calculator.estimate_resources(
        [H2],
        properties=("energy", "forces"),
        budget=ResourceBudget(host_bytes=exact - 1),
        **inputs,
    )
    assert below.status == "infeasible"

    # Explicit HostResources pool: exact cap succeeds, releases on close, and matches E/F.
    with HostResources(exact) as pool:
        with calculator.prepare_batch(
            [H2], resource_plan=exact_plan, host_resources=pool, **inputs
        ) as batch:
            live = pool.snapshot()
            assert live.owner_count == 1
            assert live.retained_bytes > 0 and live.workspace_bytes > 0
            assert live.retained_bytes + live.workspace_bytes == exact
            first = batch.execute(properties=("energy", "forces"), strict=True).items[0]
            second = batch.execute(properties=("energy", "forces"), strict=True).items[
                0
            ]
            assert first.executed_backend == second.executed_backend == "cpu"
            assert second.warm_start_used
            assert second.energy == pytest.approx(first.energy, abs=1e-11)
            np.testing.assert_allclose(second.forces, first.forces, atol=1e-9, rtol=0)
            assert pool.snapshot() == live
        cleared = pool.snapshot()
        assert (
            cleared.owner_count
            == cleared.retained_bytes
            == cleared.workspace_bytes
            == 0
        )

    # One byte below refuses without mutating the pool or publishing a batch.
    with HostResources(exact - 1) as short:
        before = short.snapshot()
        with pytest.raises(MemoryError, match="host capacity"):
            calculator.prepare_batch(
                [H2], resource_plan=exact_plan, host_resources=short, **inputs
            )
        assert short.snapshot() == before

    # Two concurrent owners share serialized workspace while summing retained state.
    aggregate = 2 * live.retained_bytes + live.workspace_bytes
    with HostResources(aggregate - 1) as tight:
        with calculator.prepare_batch(
            [H2], resource_plan=exact_plan, host_resources=tight, **inputs
        ):
            first_live = tight.snapshot()
            with pytest.raises(MemoryError, match="host capacity"):
                calculator.prepare_batch(
                    [H2], resource_plan=exact_plan, host_resources=tight, **inputs
                )
            assert tight.snapshot() == first_live
        assert tight.snapshot().owner_count == 0

    with HostResources(aggregate) as shared:
        with calculator.prepare_batch(
            [H2], resource_plan=exact_plan, host_resources=shared, **inputs
        ) as owner_a:
            with calculator.prepare_batch(
                [H2], resource_plan=exact_plan, host_resources=shared, **inputs
            ):
                both = shared.snapshot()
                assert both.owner_count == 2
                assert both.retained_bytes == 2 * live.retained_bytes
                assert both.workspace_bytes == live.workspace_bytes
            assert shared.snapshot().owner_count == 1
            replayed = owner_a.execute(properties=("energy",), strict=True).items[0]
            assert replayed.energy == pytest.approx(first.energy, abs=1e-11)
        assert shared.snapshot().owner_count == 0

    # Budgeted Calculator without an explicit HostResources pool still binds the
    # native leased batch preparation rather than unleased generativeqc_batch_prepare.
    budgeted = Calculator(
        method=method,
        basis="sto-3g",
        auxiliary_basis=auxiliary_basis,
        device="cpu",
        density_fitting=density_fitting,
        initial_guess=None,
        resource_budget=ResourceBudget(host_bytes=exact),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-14,
    )

    real_library = budgeted._library

    class ForbidUnleasedPrepare:
        def __getattr__(self, name: str) -> Any:
            if name == "generativeqc_batch_prepare":
                raise AssertionError(
                    "budgeted CPU HF escaped the native host lease path"
                )
            return getattr(real_library, name)

    monkeypatch.setattr(budgeted, "_library", ForbidUnleasedPrepare())
    leased_sp = budgeted.singlepoint(
        H2, charge=charge, multiplicity=multiplicity, properties=("energy", "forces")
    )
    assert leased_sp.energy == pytest.approx(first.energy, abs=1e-11)
    np.testing.assert_allclose(leased_sp.forces, first.forces, atol=1e-9, rtol=0)

    # Independent finite-difference check on fitted CPU RHF/UHF analytic forces.
    if density_fitting == "cpu":
        step = 2e-4
        coords = np.asarray([pos for _, pos in H2], dtype=np.float64)
        energies = []
        for delta in (step, -step):
            displaced = coords.copy()
            displaced[1, 2] += delta
            atoms = tuple((1, tuple(row)) for row in displaced)
            energies.append(
                calculator.singlepoint(
                    atoms,
                    charge=charge,
                    multiplicity=multiplicity,
                    properties=("energy",),
                ).energy
            )
        fd_force = -(energies[0] - energies[1]) / (2.0 * step)
        assert first.forces[1, 2] == pytest.approx(fd_force, abs=2e-6)


@pytest.mark.parametrize(
    ("density_fitting", "guess"),
    (
        ("none", "minao"),
        ("none", "huckel"),
        ("none", "auto"),
        ("cpu", "huckel"),
        ("cpu", "auto"),
    ),
)
def test_cpu_hf_preliminary_host_lease_and_cli_parity(
    density_fitting: str,
    guess: str,
    tmp_path: Path,
) -> None:
    """Seeded Direct and fitted CPU RHF leases match across Python and native CLI."""
    calc = Calculator(
        method="rhf",
        basis="sto-3g",
        device="cpu",
        density_fitting=density_fitting,
        initial_guess="auto" if guess == "auto" else InitialGuessSpec(guess),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-14,
    )
    plan = calc.estimate_resources(
        [H2], properties=("energy", "forces")
    ).require_feasible()
    exact = plan.peak_bytes["host"]

    with HostResources(exact - 1) as short:
        with pytest.raises(MemoryError, match="host capacity"):
            calc.prepare_batch([H2], resource_plan=plan, host_resources=short)
        assert short.snapshot().owner_count == 0

    with HostResources(exact) as pool:
        with calc.prepare_batch([H2], resource_plan=plan, host_resources=pool) as batch:
            live = pool.snapshot()
            assert live.owner_count == 1
            assert live.retained_bytes + live.workspace_bytes == exact
            item = batch.execute(properties=("energy", "forces"), strict=True).items[0]
        assert pool.snapshot().owner_count == 0

    cli = _resolve_cli(calc)
    if cli is None:
        pytest.skip("native CLI executable not present beside loaded library")
    xyz = tmp_path / "h2.xyz"
    xyz.write_text("2\nBohr\nH 0 0 -0.7\nH 0 0 0.7\n", encoding="utf-8")
    base_args = [
        str(xyz),
        "--units",
        "bohr",
        "--method",
        "rhf",
        "--basis",
        "sto-3g",
        "--density-fitting",
        density_fitting,
        "--initial-guess",
        guess,
        "--energy-tolerance",
        "1e-12",
        "--density-tolerance",
        "1e-10",
        "--screening-tolerance",
        "1e-14",
        "--forces",
        "--json",
    ]
    env = _python_free_env()
    quoted = json.loads(
        subprocess.check_output([cli, "resources", *base_args], env=env, timeout=30)
    )
    assert quoted["status"] == "feasible"
    assert quoted["peak_bytes"]["host"] == exact

    short_run = subprocess.run(
        [cli, "run", *base_args, "--host-bytes", str(exact - 1)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert short_run.returncode != 0
    assert short_run.stdout == ""

    exact_run = json.loads(
        subprocess.check_output(
            [cli, "run", *base_args, "--host-bytes", str(exact)], env=env, timeout=30
        )
    )
    assert exact_run["resource_admission"] == {
        "modeled_host_peak_bytes": exact,
        "effective_host_limit_bytes": exact,
        "owner": "native-cpu-hf-host-lease-v1",
    }
    assert exact_run["energy_hartree"] == pytest.approx(item.energy, abs=1e-11)
    np.testing.assert_allclose(
        exact_run["forces_hartree_per_bohr"], item.forces, atol=1e-9, rtol=0
    )


@pytest.mark.parametrize(
    ("method", "charge", "multiplicity"),
    (("rhf", 0, 1), ("uhf", 1, 2)),
)
def test_cpu_hf_fitted_cli_exact_and_one_byte_short(
    method: str,
    charge: int,
    multiplicity: int,
    tmp_path: Path,
) -> None:
    """Fitted CPU RHF/UHF CLI runs lease exact host caps and refuse one byte below."""
    probe = Calculator(
        method=method,
        basis="sto-3g",
        device="cpu",
        density_fitting="cpu",
        initial_guess=None,
    )
    cli = _resolve_cli(probe)
    if cli is None:
        pytest.skip("native CLI executable not present beside loaded library")
    xyz = tmp_path / "h2.xyz"
    xyz.write_text("2\nBohr\nH 0 0 -0.7\nH 0 0 0.7\n", encoding="utf-8")
    args = [
        str(xyz),
        "--units",
        "bohr",
        "--method",
        method,
        "--basis",
        "sto-3g",
        "--density-fitting",
        "cpu",
        "--charge",
        str(charge),
        "--multiplicity",
        str(multiplicity),
        "--forces",
        "--json",
    ]
    env = _python_free_env()
    plan = json.loads(
        subprocess.check_output([cli, "resources", *args], env=env, timeout=30)
    )
    assert plan["status"] == "feasible"
    peak = plan["peak_bytes"]["host"]
    baseline = json.loads(
        subprocess.check_output([cli, "run", *args], env=env, timeout=30)
    )
    exact = json.loads(
        subprocess.check_output(
            [cli, "run", *args, "--host-bytes", str(peak)], env=env, timeout=30
        )
    )
    assert exact["resource_admission"] == {
        "modeled_host_peak_bytes": peak,
        "effective_host_limit_bytes": peak,
        "owner": "native-cpu-hf-host-lease-v1",
    }
    assert exact["energy_hartree"] == pytest.approx(
        baseline["energy_hartree"], abs=1e-12
    )
    np.testing.assert_allclose(
        exact["forces_hartree_per_bohr"],
        baseline["forces_hartree_per_bohr"],
        atol=1e-12,
        rtol=0,
    )
    short = subprocess.run(
        [cli, "run", *args, "--host-bytes", str(peak - 1)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert short.returncode != 0
    assert short.stdout == ""


@pytest.mark.parametrize(
    ("method", "charge", "multiplicity", "spin"),
    (("rhf", 0, 1, 0), ("uhf", 1, 2, 1)),
)
def test_cpu_hf_direct_ecp_host_lease_python_cli_and_pyscf_parity(
    method: str,
    charge: int,
    multiplicity: int,
    spin: int,
    tmp_path: Path,
) -> None:
    """Direct scalar-ECP CPU RHF and UHF bind native leases in Python and CLI."""
    from pyscf import scf as pyscf_scf
    from test_ecp import fixture

    atoms, basis_record, mol = fixture(spin=spin, representation="spherical")
    if spin == 0:
        ref = pyscf_scf.RHF(mol)
    else:
        ref = pyscf_scf.UHF(mol)
    ref.conv_tol = 1e-12
    ref.conv_tol_grad = 1e-10
    ref_energy = float(ref.kernel())
    assert ref.converged
    ref_forces = -np.asarray(ref.nuc_grad_method().kernel(), dtype=np.float64)

    calc = Calculator(
        method=method,
        basis=basis_record,
        basis_representation="spherical",
        device="cpu",
        density_fitting="none",
        initial_guess=None,
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-14,
    )
    inputs = {"charges": [charge], "multiplicities": [multiplicity]}
    plan = calc.estimate_resources(
        [atoms], properties=("energy", "forces"), **inputs
    ).require_feasible()
    exact = plan.peak_bytes["host"]

    with HostResources(exact - 1) as short:
        with pytest.raises(MemoryError, match="host capacity"):
            calc.prepare_batch(
                [atoms], resource_plan=plan, host_resources=short, **inputs
            )
        assert short.snapshot().owner_count == 0

    with HostResources(exact) as pool:
        with calc.prepare_batch(
            [atoms], resource_plan=plan, host_resources=pool, **inputs
        ) as batch:
            live = pool.snapshot()
            assert live.owner_count == 1
            assert live.retained_bytes + live.workspace_bytes == exact
            item = batch.execute(properties=("energy", "forces"), strict=True).items[0]
        assert pool.snapshot().owner_count == 0

    assert item.energy == pytest.approx(ref_energy, abs=1e-8)
    np.testing.assert_allclose(item.forces, ref_forces, atol=1e-6, rtol=0)

    # Fitted ECP HF remains explicitly refused.
    fitted_ecp = Calculator(
        method=method,
        basis=basis_record,
        basis_representation="spherical",
        device="cpu",
        density_fitting="cpu",
        initial_guess=None,
    )
    with pytest.raises(NotImplementedError, match="ECP density-fitting"):
        fitted_ecp.estimate_resources([atoms], **inputs)

    cli = _resolve_cli(calc)
    if cli is None:
        pytest.skip("native CLI executable not present beside loaded library")
    basis_file = tmp_path / "nah_ecp_basis.json"
    basis_file.write_text(json.dumps(basis_record.to_payload()), encoding="utf-8")
    xyz = tmp_path / "nah.xyz"
    lines = [str(len(atoms)), "Bohr"]
    for raw_atom in atoms:
        symbol, (x, y, z) = raw_atom
        if isinstance(symbol, int):
            symbol = "Na" if symbol == 11 else "H"
        lines.append(f"{symbol} {x:.12f} {y:.12f} {z:.12f}")
    xyz.write_text("\n".join(lines) + "\n", encoding="utf-8")
    args = [
        str(xyz),
        "--units",
        "bohr",
        "--method",
        method,
        "--basis",
        str(basis_file),
        "--representation",
        "spherical",
        "--charge",
        str(charge),
        "--multiplicity",
        str(multiplicity),
        "--energy-tolerance",
        "1e-12",
        "--density-tolerance",
        "1e-10",
        "--screening-tolerance",
        "1e-14",
        "--forces",
        "--json",
    ]
    env = _python_free_env()
    cli_plan = json.loads(
        subprocess.check_output([cli, "resources", *args], env=env, timeout=30)
    )
    assert cli_plan["status"] == "feasible"
    assert cli_plan["peak_bytes"]["host"] == exact

    cli_short = subprocess.run(
        [cli, "run", *args, "--host-bytes", str(exact - 1)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert cli_short.returncode != 0
    assert cli_short.stdout == ""

    cli_exact = json.loads(
        subprocess.check_output(
            [cli, "run", *args, "--host-bytes", str(exact)], env=env, timeout=30
        )
    )
    assert cli_exact["resource_admission"] == {
        "modeled_host_peak_bytes": exact,
        "effective_host_limit_bytes": exact,
        "owner": "native-cpu-hf-host-lease-v1",
    }
    assert cli_exact["energy_hartree"] == pytest.approx(ref_energy, abs=1e-8)
    np.testing.assert_allclose(
        cli_exact["forces_hartree_per_bohr"], ref_forces, atol=1e-6, rtol=0
    )
