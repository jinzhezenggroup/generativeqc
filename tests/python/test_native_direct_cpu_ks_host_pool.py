"""The Direct CPU KS owner leases its admitted native host inventory."""

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from generativeqc import (
    Calculator,
    GridSpec,
    InitialGuessSpec,
    KsOptions,
    _named_ks,
    _native,
)
from generativeqc.host_resources import HostResources
from generativeqc_compiler.common.resources import ResourceBudget

H2 = ((1, (0.0, 0.0, -0.7)), (1, (0.0, 0.0, 0.7)))


@pytest.mark.parametrize(
    "method,charge,multiplicity",
    (
        ("lda-rks", 0, 1),
        ("pbe-rks", 0, 1),
        ("pbe0-rks", 0, 1),
        ("pbe0-uks", 1, 2),
        ("b3lyp-rks", 0, 1),
        ("b3lyp-uks", 1, 2),
        ("lda-uks", 1, 2),
        ("pbe-uks", 1, 2),
    ),
)
@pytest.mark.parametrize(
    "properties", (("energy",), ("energy", "forces")), ids=("energy", "force")
)
def test_direct_cpu_ks_host_lease_exact_admission_and_cleanup(
    method: str,
    charge: int,
    multiplicity: int,
    properties: tuple[str, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exact local/shared bounds admit the native endpoint and release on close."""
    calculator = Calculator(
        method=method,
        basis="sto-3g",
        device="cpu",
        density_fitting="none",
        initial_guess=None,
        ks_options=KsOptions(grid=GridSpec(12, 6, 12)),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-14,
    )
    inputs = {"charges": [charge], "multiplicities": [multiplicity]}
    plan = calculator.estimate_resources(
        [H2], properties=properties, **inputs
    ).require_feasible()
    exact = plan.peak_bytes["host"]
    assert exact > 0
    exact_plan = calculator.estimate_resources(
        [H2],
        properties=properties,
        budget=ResourceBudget(host_bytes=exact),
        **inputs,
    ).require_feasible()
    assert exact_plan.peak_bytes["host"] == exact
    assert set(exact_plan.requests[0].identity.observables) == set(properties)
    below = calculator.estimate_resources(
        [H2],
        properties=properties,
        budget=ResourceBudget(host_bytes=exact - 1),
        **inputs,
    )
    if len(plan.requests[0].candidates) > 1:
        assert dict(below.require_feasible().selections)["ks"] == "cpu-ks-streamed-ao"
    else:
        assert below.status == "infeasible"

    with HostResources(exact) as pool:
        with calculator.prepare_batch(
            [H2], resource_plan=exact_plan, host_resources=pool, **inputs
        ) as batch:
            live = pool.snapshot()
            assert live.owner_count == 1
            assert live.retained_bytes + live.workspace_bytes == exact
            if "forces" in properties:
                assert batch._native_dft_force_eligible()

                def forbidden(*_args: Any, **_kwargs: Any) -> None:
                    pytest.fail("Direct CPU KS force escaped the native prepared owner")

                monkeypatch.setattr(batch, "_public_dft_cpu_force", forbidden)
            else:
                with pytest.raises(
                    NotImplementedError,
                    match="outside the admitted Direct CPU KS host budget",
                ):
                    batch.execute(properties=("energy", "forces"))

            first = batch.execute(properties=properties, strict=True).items[0]
            second = (
                batch.execute(strict=True)
                if properties == ("energy",)
                else batch.execute(properties=properties, strict=True)
            ).items[0]
            assert first.executed_backend == second.executed_backend == "cpu"
            assert second.warm_start_used
            assert second.energy == pytest.approx(first.energy, abs=1e-11)
            if "forces" in properties:
                assert first.forces is not None and second.forces is not None
                np.testing.assert_allclose(
                    second.forces, first.forces, atol=1e-9, rtol=0
                )
                assert np.all(np.isfinite(first.forces))
            else:
                assert first.forces is None and second.forces is None
            assert pool.snapshot() == live
        assert pool.snapshot().owner_count == 0
        assert pool.snapshot().retained_bytes == pool.snapshot().workspace_bytes == 0

    with HostResources(exact - 1) as short:
        before = short.snapshot()
        with pytest.raises(MemoryError, match="shared host capacity exceeded"):
            calculator.prepare_batch(
                [H2], resource_plan=exact_plan, host_resources=short, **inputs
            )
        assert short.snapshot() == before

    if "forces" in properties:
        step = 2e-4
        coordinates = np.asarray([position for _, position in H2], dtype=np.float64)
        displaced_energies = []
        for offset in (step, -step):
            displaced = coordinates.copy()
            displaced[1, 2] += offset
            atoms = tuple((1, tuple(position)) for position in displaced)
            displaced_energies.append(
                calculator.singlepoint(
                    atoms,
                    charge=charge,
                    multiplicity=multiplicity,
                    properties=("energy",),
                ).energy
            )
        finite_difference_force = -(displaced_energies[0] - displaced_energies[1]) / (
            2 * step
        )
        assert first.forces[1, 2] == pytest.approx(finite_difference_force, abs=2e-6)


def test_direct_cpu_ks_host_leases_compose_and_release() -> None:
    """Separate prepared owners sum retained capacity and share one workspace."""
    calculator = Calculator(
        method="pbe-rks",
        basis="sto-3g",
        device="cpu",
        density_fitting="none",
        initial_guess=None,
        ks_options=KsOptions(grid=GridSpec(12, 6, 12)),
    )
    plan = calculator.estimate_resources(
        [H2], properties=("energy",)
    ).require_feasible()
    exact = plan.peak_bytes["host"]
    with (
        HostResources(exact) as probe,
        calculator.prepare_batch([H2], resource_plan=plan, host_resources=probe),
    ):
        single = probe.snapshot()
    assert single.owner_count == 1
    maximum = 2 * single.retained_bytes + single.workspace_bytes

    with HostResources(maximum) as pool:
        with calculator.prepare_batch([H2], resource_plan=plan, host_resources=pool):
            one = pool.snapshot()
            with calculator.prepare_batch(
                [H2], resource_plan=plan, host_resources=pool
            ):
                two = pool.snapshot()
                assert two.owner_count == 2
                assert two.retained_bytes == 2 * one.retained_bytes
                assert two.workspace_bytes == one.workspace_bytes
                with pytest.raises(MemoryError, match="shared host capacity exceeded"):
                    calculator.prepare_batch(
                        [H2], resource_plan=plan, host_resources=pool
                    )
                assert pool.snapshot() == two
            assert pool.snapshot().owner_count == 1
        empty = pool.snapshot()
        assert empty.owner_count == empty.retained_bytes == empty.workspace_bytes == 0


@pytest.mark.parametrize(
    ("method", "automatic_seed"),
    (
        ("pbe0-rks", False),
        ("pbe0-rks", True),
        ("pbe0-uks", False),
        ("b3lyp-rks", False),
        ("b3lyp-rks", True),
        ("b3lyp-uks", False),
    ),
)
def test_direct_cpu_hybrid_explicit_unshared_energy_keeps_default_replay(
    method: str,
    automatic_seed: bool,
) -> None:
    """An explicit quote binds replay without changing the legacy default quote."""
    calculator = Calculator(
        method=method,
        basis="sto-3g",
        device="cpu",
        density_fitting="none",
        ks_options=KsOptions(grid=GridSpec(12, 6, 12)),
        **({} if automatic_seed else {"initial_guess": None}),
    )
    assert (calculator.initial_guess is not None) == automatic_seed
    default = calculator.estimate_resources([H2]).require_feasible()
    assert set(default.requests[0].identity.observables) == {"energy", "forces"}
    energy = calculator.estimate_resources(
        [H2], properties=("energy",)
    ).require_feasible()
    assert set(energy.requests[0].identity.observables) == {"energy"}
    assert energy.peak_bytes["host"] < default.peak_bytes["host"]
    exact = energy.peak_bytes["host"]
    energy = calculator.estimate_resources(
        [H2], properties=("energy",), budget=ResourceBudget(host_bytes=exact)
    ).require_feasible()
    with calculator.prepare_batch([H2], resource_plan=energy) as batch:
        assert batch.execute(strict=True).items[0].forces is None
        with pytest.raises(NotImplementedError, match="energy-only resource plans"):
            batch.execute(properties=("energy", "forces"))
    if automatic_seed:
        with HostResources(exact - 1) as short:
            with pytest.raises(MemoryError, match="host capacity"):
                calculator.prepare_batch(
                    [H2], resource_plan=energy, host_resources=short
                )
            assert short.snapshot().owner_count == 0
        with HostResources(exact) as pool:
            with calculator.prepare_batch(
                [H2], resource_plan=energy, host_resources=pool
            ) as seeded_batch:
                live = pool.snapshot()
                assert live.owner_count == 1
                assert live.retained_bytes + live.workspace_bytes == exact
                assert seeded_batch.execute(strict=True).items[0].forces is None
            assert pool.snapshot().owner_count == 0


def test_direct_cpu_ks_host_admission_rejects_unlisted_method() -> None:
    """A named, quotable graph outside the qualified set has no shared lease."""
    calculator = Calculator(
        method="libxc:gga_x_pbe",
        basis="sto-3g",
        device="cpu",
        density_fitting="none",
        initial_guess=None,
        ks_options=KsOptions(grid=GridSpec(12, 6, 12)),
    )
    plan = calculator.estimate_resources(
        [H2], properties=("energy",)
    ).require_feasible()
    with HostResources(plan.peak_bytes["host"]) as pool:
        with pytest.raises(NotImplementedError, match="qualified named Direct CPU KS"):
            calculator.prepare_batch([H2], resource_plan=plan, host_resources=pool)
        assert pool.snapshot().owner_count == 0


def test_private_host_budget_preserves_unqualified_named_ks_route() -> None:
    """Private ResourceBudget(host_bytes=...) keeps unqualified named KS graphs on the base route."""
    calculator = Calculator(
        method="libxc:gga_x_pbe",
        basis="sto-3g",
        device="cpu",
        density_fitting="none",
        initial_guess=None,
        ks_options=KsOptions(grid=GridSpec(12, 6, 12)),
    )
    probe = calculator.estimate_resources(
        [H2], properties=("energy",)
    ).require_feasible()
    plan = calculator.estimate_resources(
        [H2],
        properties=("energy",),
        budget=ResourceBudget(host_bytes=probe.peak_bytes["host"]),
    ).require_feasible()
    with calculator.prepare_batch([H2], resource_plan=plan) as batch:
        assert not batch._cpu_direct_host_plan
        item = batch.execute(strict=True, properties=("energy",)).items[0]
        assert np.isfinite(item.energy)


def test_packed_pbe_d4_admission_matches_canonical_method_ir() -> None:
    """Packed PBE-D4 admission keys off the authenticated catalog program, not _method_name."""
    from generativeqc_compiler.method import resolve_method

    packed_cap = 1 << 20
    common: dict[str, Any] = {
        "basis": "sto-3g",
        "basis_representation": "spherical",
        "device": "cpu",
        "density_fitting": "none",
        "initial_guess": None,
        "cpu_packed_eri_maximum_bytes": packed_cap,
        "ks_options": KsOptions(grid=GridSpec(12, 6, 12)),
    }
    named = Calculator(method="pbe-d4(bj-eeq-atm)-rks", **common)
    canonical = Calculator(
        method=resolve_method("PBE-D4(BJ-EEQ-ATM)", spin="unpolarized"), **common
    )
    hybrid = Calculator(
        method=resolve_method("PBE0-D4(BJ-EEQ-ATM)", spin="unpolarized"), **common
    )
    assert named._direct_cpu_native_d4()
    assert canonical._direct_cpu_native_d4()
    assert not hybrid._direct_cpu_native_d4()
    named_plan = named.estimate_resources(
        [H2], properties=("energy",)
    ).require_feasible()
    canonical_plan = canonical.estimate_resources(
        [H2], properties=("energy",)
    ).require_feasible()
    ks_req = next(r for r in canonical_plan.requests if r.name == "ks")
    d4_req = next(r for r in canonical_plan.requests if r.name == "d4")
    assert set(ks_req.identity.observables) == {"energy"}
    assert '"cpu_force_peer": "forbidden"' in d4_req.identity.schedule
    assert canonical_plan.peak_bytes["host"] == named_plan.peak_bytes["host"]


def test_missing_direct_cpu_host_symbol_does_not_fall_back() -> None:
    with pytest.raises(
        NotImplementedError,
        match="native Direct CPU KS shared host preparation is unavailable",
    ):
        _named_ks.prepare_named_batch(
            SimpleNamespace(),
            None,
            None,
            0,
            None,
            0,
            None,
            b"pbe-rks",
            None,
            0,
            host_resources=object(),
            cpu_direct_host_budget=(1, _native.PROPERTY_ENERGY),
        )


def _resolve_cli(calculator: Calculator) -> Path | None:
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
    ("method", "charge", "multiplicity"),
    (
        ("pbe-d3(bj)-rks", 0, 1),
        ("pbe-d3(0)-rks", 0, 1),
        ("pbe0-d3(bj)-rks", 0, 1),
        ("b3lyp-d3(bj)-uks", 1, 2),
        ("pbe-d4(bj-eeq-atm)-rks", 0, 1),
        ("pbe0-d4(bj-eeq-atm)-rks", 0, 1),
        ("b3lyp-d4(bj-eeq-atm)-uks", 1, 2),
    ),
)
def test_direct_cpu_ks_d3_and_d4_host_lease_and_cli_parity(
    method: str,
    charge: int,
    multiplicity: int,
    tmp_path: Path,
) -> None:
    """Named Direct CPU D3 and D4 bind electronic and correction owners in one lease."""
    calc = Calculator(
        method=method,
        basis="sto-3g",
        device="cpu",
        density_fitting="none",
        initial_guess=None,
        ks_options=KsOptions(grid=GridSpec(12, 6, 12)),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-14,
    )
    inputs = {"charges": [charge], "multiplicities": [multiplicity]}
    energy_plan = calc.estimate_resources(
        [H2], properties=("energy",), **inputs
    ).require_feasible()
    force_plan = calc.estimate_resources(
        [H2], properties=("energy", "forces"), **inputs
    ).require_feasible()
    exact_e = energy_plan.peak_bytes["host"]
    exact_f = force_plan.peak_bytes["host"]

    with HostResources(exact_e) as pool:
        with calc.prepare_batch(
            [H2], resource_plan=energy_plan, host_resources=pool, **inputs
        ) as batch:
            assert (
                pool.snapshot().retained_bytes + pool.snapshot().workspace_bytes
                == exact_e
            )
            item_e = batch.execute(strict=True, properties=("energy",)).items[0]
            with pytest.raises(NotImplementedError, match="energy-only resource plans"):
                batch.execute(strict=True, properties=("energy", "forces"))
        assert pool.snapshot().owner_count == 0

    with HostResources(exact_f - 1) as short:
        with pytest.raises(MemoryError, match="host capacity"):
            calc.prepare_batch(
                [H2], resource_plan=force_plan, host_resources=short, **inputs
            )
        assert short.snapshot().owner_count == 0

    with HostResources(exact_f) as pool:
        with calc.prepare_batch(
            [H2], resource_plan=force_plan, host_resources=pool, **inputs
        ) as batch:
            assert (
                pool.snapshot().retained_bytes + pool.snapshot().workspace_bytes
                == exact_f
            )
            item_f = batch.execute(strict=True, properties=("energy", "forces")).items[
                0
            ]
            assert item_f.energy == pytest.approx(item_e.energy, abs=1e-11)
        assert pool.snapshot().owner_count == 0

    # Independent finite-difference force verification (ensures correction is added once).
    step = 2e-4
    coords = np.asarray([pos for _, pos in H2], dtype=np.float64)
    energies = []
    for delta in (step, -step):
        displaced = coords.copy()
        displaced[1, 2] += delta
        atoms = tuple((1, tuple(row)) for row in displaced)
        energies.append(
            calc.singlepoint(
                atoms, charge=charge, multiplicity=multiplicity, properties=("energy",)
            ).energy
        )
    fd_force = -(energies[0] - energies[1]) / (2.0 * step)
    assert item_f.forces[1, 2] == pytest.approx(fd_force, abs=2e-6)

    cli = _resolve_cli(calc)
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
        "--charge",
        str(charge),
        "--multiplicity",
        str(multiplicity),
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
        "--forces",
        "--json",
    ]
    env = _python_free_env()
    cli_plan = json.loads(
        subprocess.check_output([cli, "resources", *args], env=env, timeout=30)
    )
    assert cli_plan["status"] == "feasible"
    assert cli_plan["peak_bytes"]["host"] == exact_f

    cli_short = subprocess.run(
        [cli, "run", *args, "--host-bytes", str(exact_f - 1)],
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
            [cli, "run", *args, "--host-bytes", str(exact_f)], env=env, timeout=30
        )
    )
    assert cli_exact["resource_admission"] == {
        "modeled_host_peak_bytes": exact_f,
        "effective_host_limit_bytes": exact_f,
        "owner": "native-direct-cpu-ks-host-lease-v1",
    }
    assert cli_exact["energy_hartree"] == pytest.approx(item_f.energy, abs=1e-11)
    np.testing.assert_allclose(
        cli_exact["forces_hartree_per_bohr"], item_f.forces, atol=1e-9, rtol=0
    )


@pytest.mark.parametrize("method", ("pbe-rks", "pbe0-rks", "pbe-d4(bj-eeq-atm)-rks"))
def test_direct_cpu_ks_packed_eri_host_lease_and_cli_parity(
    method: str,
    tmp_path: Path,
) -> None:
    """Packed spherical ERIs charge packed bytes into the shared host lease and keep ERI caps."""
    unpacked = Calculator(
        method=method,
        basis="sto-3g",
        basis_representation="spherical",
        device="cpu",
        density_fitting="none",
        initial_guess=None,
        ks_options=KsOptions(grid=GridSpec(12, 6, 12)),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-14,
    )
    ref = unpacked.singlepoint(H2, properties=("energy", "forces"))

    packed_cap = 1 << 20
    calc = Calculator(
        method=method,
        basis="sto-3g",
        basis_representation="spherical",
        device="cpu",
        density_fitting="none",
        initial_guess=None,
        cpu_packed_eri_maximum_bytes=packed_cap,
        ks_options=KsOptions(grid=GridSpec(12, 6, 12)),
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
            item = batch.execute(strict=True, properties=("energy", "forces")).items[0]
        assert pool.snapshot().owner_count == 0

    assert item.energy == pytest.approx(ref.energy, abs=1e-11)
    np.testing.assert_allclose(item.forces, ref.forces, atol=1e-9, rtol=0)

    cli = _resolve_cli(calc)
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
        "--representation",
        "spherical",
        "--cpu-packed-eri-budget-bytes",
        str(packed_cap),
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
        "--forces",
        "--json",
    ]
    env = _python_free_env()
    cli_plan = json.loads(
        subprocess.check_output([cli, "resources", *args], env=env, timeout=30)
    )
    assert cli_plan["status"] == "feasible"
    assert cli_plan["peak_bytes"]["host"] == exact
    cli_exact = json.loads(
        subprocess.check_output(
            [cli, "run", *args, "--host-bytes", str(exact)], env=env, timeout=30
        )
    )
    assert cli_exact["resource_admission"] == {
        "modeled_host_peak_bytes": exact,
        "effective_host_limit_bytes": exact,
        "owner": "native-direct-cpu-ks-host-lease-v1",
    }
    assert cli_exact["energy_hartree"] == pytest.approx(ref.energy, abs=1e-11)
    np.testing.assert_allclose(
        cli_exact["forces_hartree_per_bohr"], ref.forces, atol=1e-9, rtol=0
    )


@pytest.mark.parametrize(
    ("method", "representation", "spin", "charge", "multiplicity"),
    (
        ("lda-rks", "cartesian", 0, 0, 1),
        ("pbe-uks", "spherical", 1, 1, 2),
    ),
)
def test_direct_cpu_ks_ecp_host_lease_python_and_cli(
    method: str,
    representation: str,
    spin: int,
    charge: int,
    multiplicity: int,
    tmp_path: Path,
) -> None:
    """Uncorrected Direct CPU KS ECP binds exact host leases in Python and CLI."""
    from test_ecp import fixture

    atoms, basis_record, _mol = fixture(spin=spin, representation=representation)
    calc = Calculator(
        method=method,
        basis=basis_record,
        basis_representation=representation,
        device="cpu",
        density_fitting="none",
        initial_guess=None,
        ks_options=KsOptions(grid=GridSpec(12, 6, 12)),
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
            item = batch.execute(strict=True, properties=("energy", "forces")).items[0]
        assert pool.snapshot().owner_count == 0

    # Independent finite-difference force verification on leased scalar ECP KS.
    step = 2e-4
    coords = np.asarray([pos for _, pos in atoms], dtype=np.float64)
    energies = []
    for delta in (step, -step):
        displaced = coords.copy()
        displaced[1, 2] += delta
        moved = tuple(
            (sym, tuple(row)) for (sym, _), row in zip(atoms, displaced, strict=True)
        )
        energies.append(
            calc.singlepoint(
                moved, charge=charge, multiplicity=multiplicity, properties=("energy",)
            ).energy
        )
    fd_force = -(energies[0] - energies[1]) / (2.0 * step)
    assert item.forces[1, 2] == pytest.approx(fd_force, abs=5e-6)

    cli = _resolve_cli(calc)
    if cli is None:
        pytest.skip("native CLI executable not present beside loaded library")
    basis_file = tmp_path / "nah_ecp.json"
    basis_file.write_text(json.dumps(basis_record.to_payload()), encoding="utf-8")
    xyz = tmp_path / "nah.xyz"
    lines = [str(len(atoms)), "Bohr"]
    for sym, (x, y, z) in atoms:
        label = ("Na" if sym == 11 else "H") if isinstance(sym, int) else sym
        lines.append(f"{label} {x:.12f} {y:.12f} {z:.12f}")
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
        representation,
        "--charge",
        str(charge),
        "--multiplicity",
        str(multiplicity),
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
        "owner": "native-direct-cpu-ks-host-lease-v1",
    }
    assert cli_exact["energy_hartree"] == pytest.approx(item.energy, abs=1e-10)
    np.testing.assert_allclose(
        cli_exact["forces_hartree_per_bohr"], item.forces, atol=1e-8, rtol=0
    )


@pytest.mark.parametrize("guess", ("minao", "huckel", "auto", "hf"))
def test_direct_cpu_ks_preliminary_host_lease_and_cli_parity(
    guess: str,
    tmp_path: Path,
) -> None:
    """Ordinary Direct CPU KS preliminary guesses compose into the native host lease."""
    calc = Calculator(
        method="pbe-rks",
        basis="sto-3g",
        device="cpu",
        density_fitting="none",
        initial_guess="auto" if guess == "auto" else InitialGuessSpec(guess),
        ks_options=KsOptions(grid=GridSpec(12, 6, 12)),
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
            item = batch.execute(strict=True, properties=("energy", "forces")).items[0]
        assert pool.snapshot().owner_count == 0

    cli = _resolve_cli(calc)
    if cli is None:
        pytest.skip("native CLI executable not present beside loaded library")
    xyz = tmp_path / "h2.xyz"
    xyz.write_text("2\nBohr\nH 0 0 -0.7\nH 0 0 0.7\n", encoding="utf-8")
    args = [
        str(xyz),
        "--units",
        "bohr",
        "--method",
        "pbe-rks",
        "--basis",
        "sto-3g",
        "--initial-guess",
        guess,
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
        "--forces",
        "--json",
    ]
    env = _python_free_env()
    cli_exact = json.loads(
        subprocess.check_output(
            [cli, "run", *args, "--host-bytes", str(exact)], env=env, timeout=30
        )
    )
    assert cli_exact["resource_admission"] == {
        "modeled_host_peak_bytes": exact,
        "effective_host_limit_bytes": exact,
        "owner": "native-direct-cpu-ks-host-lease-v1",
    }
    assert cli_exact["energy_hartree"] == pytest.approx(item.energy, abs=1e-11)
    np.testing.assert_allclose(
        cli_exact["forces_hartree_per_bohr"], item.forces, atol=1e-9, rtol=0
    )
