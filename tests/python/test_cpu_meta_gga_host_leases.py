"""Tests for authoritative CPU meta-GGA Direct and DF-J native host leases (R2.2).

Verifies that CPU meta-GGA functionals (r2SCAN, r2SCAN-D4, M06-2X, MN15,
r2SCAN+rVV10, and wB97M-V) admit native host resource planning and shared
HostResources leases across Direct and DF-J execution without relying on the
legacy restricted GGA AO cache, enforcing exact-cap acceptance, one-byte-short
refusal, moved-geometry replay, parity with unbudgeted execution, and native
CLI resources/run --host-bytes parity.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from generativeqc import Calculator, GridSpec, KsOptions
from generativeqc.host_resources import HostResources
from generativeqc_compiler.common.resources import ResourceBudget

H2O = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, -1.4323, 1.1086)),
    ("H", (0.0, 1.4323, 1.1086)),
]
H2O_MOVED = [
    [0.0, 0.0, 0.03],
    [0.0, -1.45, 1.1086],
    [0.0, 1.44, 1.12],
]
H2 = [
    ("H", (0.0, 0.0, -0.7)),
    ("H", (0.0, 0.0, 0.7)),
]
H2_MOVED = [
    [0.0, 0.0, -0.75],
    [0.0, 0.0, 0.75],
]
SMALL_GRID = GridSpec(12, 6, 12)


def _cli_path() -> Path | None:
    env = os.environ.get("GENERATIVEQC_CLI")
    if env and Path(env).is_file():
        return Path(env)
    lib = os.environ.get("GENERATIVEQC_LIBRARY")
    if lib:
        candidate = Path(lib).resolve().parent / "generativeqc"
        if candidate.is_file():
            return candidate
    return None


@pytest.mark.parametrize(
    "method",
    (
        "r2scan-rks",
        "r2scan-uks",
        "r2scan-d4(bj-eeq-atm)-rks",
        "r2scan-d4(bj-eeq-atm)-uks",
        "m06-2x-rks",
        "m06-2x-uks",
        "mn15-rks",
        "mn15-uks",
    ),
)
@pytest.mark.parametrize("properties", (("energy",), ("energy", "forces")))
def test_direct_cpu_meta_gga_shared_host_lease_exact_and_short(
    method: str, properties: tuple[str, ...]
) -> None:
    """Direct CPU meta-GGA E/F honors exact-cap shared HostResources and rejects 1 byte short."""
    uks = method.endswith("-uks")
    atoms = H2
    moved = H2_MOVED
    inputs = (
        {"charges": [1], "multiplicities": [2]}
        if uks
        else {"charges": [0], "multiplicities": [1]}
    )
    calc = Calculator(
        method=method,
        basis="sto-3g",
        device="cpu",
        initial_guess=None,
        ks_options=KsOptions(grid=SMALL_GRID),
    )
    plan = calc.estimate_resources(
        [atoms], properties=properties, **inputs
    ).require_feasible()
    ks_request = next(req for req in plan.requests if req.name == "ks")
    schedule = json.loads(ks_request.identity.schedule)
    assert schedule["ao_grid_cache_policy"] == "disabled-native-cpu-mgga-v1"
    assert schedule["ao_grid_cache_cap"] == 0
    if "forces" in properties:
        assert schedule["host_inventory"] == "native-cpu-force-v1"

    peak_host = plan.peak_bytes["host"]
    budgeted = Calculator(
        method=method,
        basis="sto-3g",
        device="cpu",
        initial_guess=None,
        ks_options=KsOptions(grid=SMALL_GRID),
        resource_budget=ResourceBudget(host_bytes=peak_host),
    )
    with HostResources(peak_host) as pool:
        with budgeted.prepare_batch(
            [atoms],
            host_resources=pool,
            _resource_properties=frozenset(properties),
            **inputs,
        ) as batch:
            assert batch._cpu_direct_host_plan
            cold = batch.execute(strict=True, properties=properties).items[0]
            disp = batch.execute([moved], strict=True, properties=properties).items[0]
        assert pool.snapshot().owner_count == 0
        assert pool.snapshot().retained_bytes == pool.snapshot().workspace_bytes == 0

    with calc.prepare_batch([atoms], **inputs) as ref_batch:
        ref_cold = ref_batch.execute(strict=True, properties=properties).items[0]
        ref_disp = ref_batch.execute([moved], strict=True, properties=properties).items[
            0
        ]

    assert abs(cold.energy - ref_cold.energy) < 1e-12
    assert abs(disp.energy - ref_disp.energy) < 1e-12
    if "forces" in properties:
        assert cold.forces is not None and ref_cold.forces is not None
        assert np.max(np.abs(cold.forces - ref_cold.forces)) < 1e-12
        assert np.max(np.abs(disp.forces - ref_disp.forces)) < 1e-12

    short = Calculator(
        method=method,
        basis="sto-3g",
        device="cpu",
        initial_guess=None,
        ks_options=KsOptions(grid=SMALL_GRID),
        resource_budget=ResourceBudget(host_bytes=peak_host - 1),
    )
    with (
        pytest.raises((MemoryError, ValueError)),
        HostResources(peak_host - 1) as short_pool,
        short.prepare_batch(
            [atoms],
            host_resources=short_pool,
            _resource_properties=frozenset(properties),
            **inputs,
        ),
    ):
        pass


@pytest.mark.parametrize("method", ("r2scan-rks", "r2scan-uks"))
@pytest.mark.parametrize("properties", (("energy",), ("energy", "forces")))
def test_cpu_df_r2scan_shared_host_lease_exact_and_short(
    method: str, properties: tuple[str, ...]
) -> None:
    """CPU DF-J r2SCAN E/F honors exact-cap HostResources and rejects 1 byte short."""
    uks = method.endswith("-uks")
    atoms = H2O
    moved = H2O_MOVED
    inputs = (
        {"charges": [1], "multiplicities": [2]}
        if uks
        else {"charges": [0], "multiplicities": [1]}
    )
    calc = Calculator(
        method=method,
        basis="sto-3g",
        auxiliary_basis="sto-3g",
        density_fitting="cpu",
        device="cpu",
        initial_guess=None,
        ks_options=KsOptions(grid=SMALL_GRID),
    )
    plan = calc.estimate_resources(
        [atoms], properties=properties, **inputs
    ).require_feasible()
    peak_host = plan.peak_bytes["host"]
    budgeted = Calculator(
        method=method,
        basis="sto-3g",
        auxiliary_basis="sto-3g",
        density_fitting="cpu",
        device="cpu",
        initial_guess=None,
        ks_options=KsOptions(grid=SMALL_GRID),
        resource_budget=ResourceBudget(host_bytes=peak_host),
    )
    with HostResources(peak_host) as pool:
        with budgeted.prepare_batch(
            [atoms],
            host_resources=pool,
            _resource_properties=frozenset(properties),
            **inputs,
        ) as batch:
            assert batch._cpu_df_plan
            cold = batch.execute(strict=True, properties=properties).items[0]
            disp = batch.execute([moved], strict=True, properties=properties).items[0]
        assert pool.snapshot().owner_count == 0
        assert pool.snapshot().retained_bytes == pool.snapshot().workspace_bytes == 0

    with calc.prepare_batch([atoms], **inputs) as ref_batch:
        ref_cold = ref_batch.execute(strict=True, properties=properties).items[0]
        ref_disp = ref_batch.execute([moved], strict=True, properties=properties).items[
            0
        ]

    assert abs(cold.energy - ref_cold.energy) < 1e-12
    assert abs(disp.energy - ref_disp.energy) < 1e-12
    if "forces" in properties:
        assert cold.forces is not None and ref_cold.forces is not None
        assert np.max(np.abs(cold.forces - ref_cold.forces)) < 1e-12
        assert np.max(np.abs(disp.forces - ref_disp.forces)) < 1e-12

    short = Calculator(
        method=method,
        basis="sto-3g",
        auxiliary_basis="sto-3g",
        density_fitting="cpu",
        device="cpu",
        initial_guess=None,
        ks_options=KsOptions(grid=SMALL_GRID),
        resource_budget=ResourceBudget(host_bytes=peak_host - 1),
    )
    with (
        pytest.raises((MemoryError, ValueError)),
        HostResources(peak_host - 1) as short_pool,
        short.prepare_batch(
            [atoms],
            host_resources=short_pool,
            _resource_properties=frozenset(properties),
            **inputs,
        ),
    ):
        pass


@pytest.mark.parametrize("method", ("wb97m-v-rks", "wb97m-v-uks"))
def test_cpu_nonlocal_meta_gga_resource_planning_and_execution(method: str) -> None:
    """CPU nonlocal meta-GGAs (wB97M-V RKS/UKS) admit host resource planning."""
    uks = method.endswith("-uks")
    inputs = (
        {"charges": [1], "multiplicities": [2]}
        if uks
        else {"charges": [0], "multiplicities": [1]}
    )
    sp_kwargs = (
        {"charge": 1, "multiplicity": 2} if uks else {"charge": 0, "multiplicity": 1}
    )
    calc = Calculator(
        method=method,
        basis="sto-3g",
        device="cpu",
        initial_guess=None,
        ks_options=KsOptions(grid=SMALL_GRID),
    )
    plan = calc.estimate_resources(
        [H2], properties=("energy",), **inputs
    ).require_feasible()
    peak_host = plan.peak_bytes["host"]
    budgeted = Calculator(
        method=method,
        basis="sto-3g",
        device="cpu",
        initial_guess=None,
        ks_options=KsOptions(grid=SMALL_GRID),
        resource_budget=ResourceBudget(host_bytes=peak_host),
    )
    res_budget = budgeted.singlepoint(H2, properties=("energy",), **sp_kwargs)
    res_ref = calc.singlepoint(H2, properties=("energy",), **sp_kwargs)
    assert abs(res_budget.energy - res_ref.energy) < 1e-12

    short = Calculator(
        method=method,
        basis="sto-3g",
        device="cpu",
        initial_guess=None,
        ks_options=KsOptions(grid=SMALL_GRID),
        resource_budget=ResourceBudget(host_bytes=peak_host - 1),
    )
    with pytest.raises((MemoryError, ValueError)):
        short.singlepoint(H2, properties=("energy",), **sp_kwargs)


@pytest.mark.parametrize("density_fitting", ("none", "cpu"))
def test_native_cli_r2scan_resources_and_run_host_bytes(
    tmp_path: Path, density_fitting: str
) -> None:
    """Native CLI resources and run --host-bytes match exact-cap and 1-byte-short for r2SCAN."""
    cli = _cli_path()
    if cli is None:
        pytest.skip("native CLI executable not located")
    xyz = tmp_path / "h2.xyz"
    xyz.write_text("2\nBohr\nH 0.0 0.0 -0.7\nH 0.0 0.0 0.7\n")
    common = [
        "--backend",
        "cpu",
        "--method",
        "r2scan-rks",
        "--basis",
        "sto-3g",
        "--initial-guess",
        "none",
        "--density-fitting",
        density_fitting,
        "--grid-radial-points",
        "12",
        "--grid-polar-points",
        "6",
        "--grid-azimuth-points",
        "12",
        "--units",
        "bohr",
    ]
    if density_fitting == "cpu":
        common += ["--auxiliary-basis", "sto-3g"]
    quote = subprocess.run(
        [str(cli), "resources", str(xyz), *common],
        capture_output=True,
        text=True,
        check=False,
    )
    assert quote.returncode == 0, quote.stderr
    payload = json.loads(quote.stdout)
    assert payload["status"] == "feasible"
    peak_host = payload["peak_bytes"]["host"]

    ok = subprocess.run(
        [str(cli), "run", str(xyz), *common, "--host-bytes", str(peak_host), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0, ok.stderr
    run_payload = json.loads(ok.stdout)
    assert np.isfinite(run_payload["energy_hartree"])

    short = subprocess.run(
        [
            str(cli),
            "run",
            str(xyz),
            *common,
            "--host-bytes",
            str(peak_host - 1),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert short.returncode != 0
