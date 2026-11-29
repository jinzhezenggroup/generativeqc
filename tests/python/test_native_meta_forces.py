"""Complete native meta-GGA force ownership, independent oracles and replay."""

from __future__ import annotations

import ctypes as ct
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from generativeqc import Calculator, GridSpec, KsOptions, ResourceBudget
from test_nonlocal_grid_endpoints import ATOMS, PRIMARY, _cpu_reference

WATER = (("O", (0.1, -0.1, 0.0)), ("H", (0.1, 0.2, 1.7)), ("H", (1.6, -0.2, -0.5)))


def require_device(device: str) -> None:
    if device == "cuda":
        if os.environ.get("GENERATIVEQC_DFT_CUDA_TEST") != "1":
            pytest.skip("requires an allocated CUDA device")
        assert os.environ.get("SLURM_JOB_ID"), "GPU qualification must run through srun"


def _rvv10_product_grid(centers: np.ndarray, spec: GridSpec) -> dict[str, list]:
    """Build a product grid and its independent moving Becke partition."""
    from test_native_grid_geometry import _partition

    radial, radial_weights = np.polynomial.legendre.leggauss(spec.radial_points)
    polar, polar_weights = np.polynomial.legendre.leggauss(spec.angular_polar)
    parameter = (1 + radial) / 2
    azimuth = np.arange(spec.angular_azimuth) * (2 * np.pi / spec.angular_azimuth)
    heights, angles = np.meshgrid(polar, azimuth, indexing="ij")
    rings = np.sqrt(1 - heights**2)
    directions = np.stack(
        (rings * np.cos(angles), rings * np.sin(angles), heights), axis=-1
    )
    relative = (parameter / (1 - parameter))[:, None, None, None] * directions
    relative = relative.reshape(-1, 3)
    radial_measures = radial_weights * parameter**2 / (2 * (1 - parameter) ** 4)
    angular_measures = np.repeat(polar_weights * 2 * np.pi / len(azimuth), len(azimuth))
    atomic = np.tile(
        np.multiply.outer(radial_measures, angular_measures).ravel(), len(centers)
    )
    points = (centers[:, None, :] + relative).reshape(-1, 3)
    partition = _partition(
        {
            "centers": centers,
            "points": points,
            "owner": np.repeat(np.arange(len(centers)), len(relative)),
            "left": np.zeros_like(centers),
            "right": np.zeros_like(centers),
            "atomic": atomic,
            "iterations": 3,
        }
    )
    return {
        "points": points.ravel().tolist(),
        "atomic": atomic.tolist(),
        "weights": list(partition),
    }


@pytest.mark.parametrize("fitted", (False, True), ids=("direct", "df-j"))
@pytest.mark.parametrize("spins", (1, 2), ids=("rks", "uks"))
def test_cuda_rvv10_native_force_replay_and_oracle(
    fitted: bool, spins: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Differentiate the independent reconverged total energy at the moved frame."""
    require_device("cuda")
    pytest.importorskip("pyscf")
    from generativeqc import batch as batch_module
    from test_native_wb97mv_stationary import MolecularEnergy

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("rVV10 force escaped the prepared native owner")

    monkeypatch.setattr(batch_module.PreparedBatch, "_public_dft_cuda_force", forbidden)
    monkeypatch.setenv("GENERATIVEQC_VV10_COMPONENT_REUSE", "1")
    atoms = [*ATOMS] if spins == 1 else [*ATOMS, ("H", (1.4, 0.1, -0.2))]
    centers = np.asarray([position for _, position in atoms])
    secondary = GridSpec(6, 3, 6)
    calculator = Calculator(
        method="r2scan+rvv10-rks" if spins == 1 else "r2scan+rvv10-uks",
        basis="sto-3g",
        basis_representation="spherical",
        device="cuda",
        initial_guess=None,
        density_fitting="cuda" if fitted else "none",
        ks_options=KsOptions(grid=PRIMARY, nonlocal_grid=secondary, tile_points=64),
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
        screening_tolerance=1e-14,
        max_iterations=250,
    )
    properties = ("energy", "forces")
    displacement = np.zeros_like(centers)
    displacement[-1] = (0.02, -0.01, 0.03)
    cached = calculator.estimate_resources(
        [atoms], multiplicities=[spins], properties=properties
    ).require_feasible()
    stationary_bytes = {
        dict(candidate.decisions)["cuda_stationary_cache"]: next(
            estimate.bytes
            for estimate in candidate.estimates
            if estimate.name == "all native KS stationary CUDA consumers"
        )
        for candidate in cached.requests[0].candidates
        if "cuda_stationary_cache" in dict(candidate.decisions)
    }
    assert 0 < stationary_bytes["minimum"] <= stationary_bytes["cached"]
    exact = (
        cached.peak_bytes["device"]
        - stationary_bytes["cached"]
        + stationary_bytes["minimum"]
    )
    assert (
        calculator.estimate_resources(
            [atoms],
            multiplicities=[spins],
            properties=properties,
            budget=ResourceBudget(device_bytes=exact - 1),
        ).status
        == "infeasible"
    )
    plan = calculator.estimate_resources(
        [atoms],
        multiplicities=[spins],
        properties=properties,
        budget=ResourceBudget(device_bytes=exact),
    ).require_feasible()
    selected = next(
        candidate
        for candidate in plan.requests[0].candidates
        if candidate.name == dict(plan.selections)["ks"]
    )
    assert dict(selected.decisions)["cuda_stationary_cache"] == "minimum"
    assert plan.peak_bytes["device"] == exact
    assert all(
        "force device staging cap" not in estimate.name
        for estimate in selected.estimates
    )
    with calculator.prepare_batch(
        [atoms], multiplicities=[spins], resource_plan=plan
    ) as batch:
        assert batch._native_dft_force_eligible()
        cold = batch.execute(properties=properties, strict=True).items[0]
        warm = batch.execute(properties=properties, strict=True).items[0]
        assert warm.warm_start_used
        np.testing.assert_allclose(warm.forces, cold.forces, atol=1e-9, rtol=0)
        moved = batch.execute(
            [centers + displacement], properties=properties, strict=True
        ).items[0]
        assert moved.executed_backend == "cuda"
        assert (
            batch.resource_diagnostics["observation"]["device_ledger"]["admission"][
                "combined_peak_bytes"
            ]
            <= exact
        )

    size = len(atoms)
    fixture = {
        "atoms": size,
        "spins": spins,
        "nao": size,
        "basis": centers.ravel().tolist(),
        "density": np.tile(np.eye(size), (spins, 1, 1)).ravel().tolist(),
        **_rvv10_product_grid(centers, PRIMARY),
    }
    if secondary is not None:
        fixture.update(
            {
                f"vv10_{key}": value
                for key, value in _rvv10_product_grid(centers, secondary).items()
            }
        )
    energy = MolecularEnergy(
        fixture,
        fitted=fitted,
        spherical=True,
        ecp=False,
        code="R2SCAN",
        method_case="r2scan-rvv10",
    )
    assert moved.energy == pytest.approx(energy(displacement), abs=2e-8)
    expected_force = np.empty(displacement.size)
    for component, axis in enumerate(np.eye(displacement.size)):
        direction = axis.reshape(displacement.shape)
        estimates = [
            (
                energy(displacement - step * direction)
                - energy(displacement + step * direction)
            )
            / (2 * step)
            for step in (0.002, 0.001)
        ]
        expected_force[component] = (4 * estimates[1] - estimates[0]) / 3
    np.testing.assert_allclose(
        moved.forces, expected_force.reshape(displacement.shape), atol=3e-7, rtol=0
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("spin,atoms", [(0, ATOMS), (1, ATOMS), (0, WATER), (1, WATER)])
@pytest.mark.parametrize("secondary", [PRIMARY, GridSpec(6, 4, 8), GridSpec(10, 4, 8)])
def test_complete_wb97mv_native_force_matches_independent_oracle(
    device: str,
    spin: int,
    atoms: Any,
    secondary: GridSpec,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PySCF supplies its own integrals, XC, VV10 and moving-grid response."""
    require_device(device)
    pytest.importorskip("pyscf")
    from generativeqc import batch as batch_module

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("complete native force escaped to the Python derivative consumer")

    monkeypatch.setattr(batch_module.PreparedBatch, "_public_dft_cpu_force", forbidden)
    monkeypatch.setattr(batch_module.PreparedBatch, "_public_dft_cuda_force", forbidden)
    calculator = Calculator(
        method="wb97m-v-uks" if spin else "wb97m-v-rks",
        basis="sto-3g",
        device=device,
        basis_representation="spherical",
        ks_options=KsOptions(grid=PRIMARY, nonlocal_grid=secondary, tile_points=64),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        max_iterations=200,
    )
    with calculator.prepare_batch(
        [atoms], charges=[spin], multiplicities=[spin + 1], warm_start=False
    ) as batch:
        assert batch._native_dft_force_eligible()
        result = batch.execute(strict=True, properties=("energy", "forces")).items[0]
        energy = batch.execute(strict=True, properties=("energy",)).items[0]
        assert energy.forces is None
        assert energy.energy == pytest.approx(result.energy, abs=2e-10)
        failed = batch.execute(
            [np.full((len(atoms), 3), np.nan)], properties=("energy", "forces")
        )
        assert not failed.items[0].succeeded and failed.items[0].forces is None
        replay = batch.execute(strict=True, properties=("energy", "forces")).items[0]
        np.testing.assert_allclose(replay.forces, result.forces, atol=1e-9, rtol=0)
    # Load the pinned *input* coefficients. PySCF's named STO-3G table rounds
    # them differently; using it would compare two different Hamiltonians.
    from pyscf.data.elements import charge

    pack = json.loads(
        (
            Path(__file__).resolve().parents[2]
            / "python/generativeqc/data/basis_pack.json"
        ).read_text()
    )
    basis = {
        symbol: [
            [
                shell["angular_momentum"],
                *[
                    (float(exponent), float(coefficient))
                    for exponent, coefficient in zip(
                        shell["exponents"], shell["coefficients"], strict=True
                    )
                ],
            ]
            for shell in pack["bases"]["sto-3g"]["elements"][str(charge(symbol))]
        ]
        for symbol, _ in atoms
    }
    reference_energy, reference_forces = _cpu_reference(
        spin, secondary, atoms=atoms, basis=basis
    )
    assert result.energy == pytest.approx(reference_energy, abs=2e-8)
    np.testing.assert_allclose(result.forces, reference_forces, atol=3e-7, rtol=0)
    np.testing.assert_allclose(np.sum(result.forces, axis=0), 0, atol=1e-10, rtol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("spin", [0, 1])
@pytest.mark.parametrize("xc_level", [0, 1])
def test_native_wb97mv_adjusted_atom_grids(
    device: str, spin: int, xc_level: int
) -> None:
    """Exercise V4 setup and topology switches with independent PySCF grids."""
    require_device(device)
    from test_treutler_endpoints import reference

    calculator = Calculator(
        method="wb97m-v-uks" if spin else "wb97m-v-rks",
        basis="sto-3g",
        basis_representation="spherical",
        device=device,
        ks_options=KsOptions(
            grid=GridSpec.treutler(xc_level), nonlocal_grid=GridSpec.treutler(0)
        ),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        max_iterations=200,
    )
    with calculator.prepare_batch(
        [ATOMS], charges=[spin], multiplicities=[spin + 1]
    ) as batch:
        assert batch._native_dft_force_eligible()
        actual = batch.execute(strict=True, properties=("energy", "forces")).items[0]
    # Match the documented molecular rho >= 1e-10 pair domain. PySCF's
    # unmodified CPU default drops a larger tail at 1e-8 on Treutler grids.
    from tools._pyscf_vv10_domain import vv10_density_domain

    with vv10_density_domain(1e-10):
        energy, forces = reference(
            calculator,
            fitted=False,
            functional="WB97M_V",
            spin=spin,
            nonlocal_level=0,
            grid_level=xc_level,
            atom_values=list(ATOMS),
        )
    assert actual.energy == pytest.approx(energy, abs=2e-8)
    np.testing.assert_allclose(actual.forces, forces, atol=3e-7, rtol=0)


def test_cuda_nonlocal_capacity_matches_prepared_grids() -> None:
    """Descriptor sizing cannot substitute XC extent for a distinct VV10 grid."""
    require_device("cuda")
    from generativeqc import _native

    for secondary in (GridSpec(10, 4, 8), GridSpec.treutler(0), GridSpec(160, 4, 8)):
        calculator = Calculator(
            method="wb97m-v-rks",
            basis="sto-3g",
            device="cuda",
            ks_options=KsOptions(grid=PRIMARY, nonlocal_grid=secondary, tile_points=64),
        )
        library = calculator._library
        descriptor = calculator._method_descriptor(systems=[ATOMS])
        shape = (ct.c_uint64 * 7)(2, 2, 6, 512, 0, 0, 0)
        output = (ct.c_uint64 * 9)(*[991] * 9)
        query = library.generativeqc_resource_ks_stationary_cuda_v1
        query.argtypes = [
            ct.POINTER(_native.MethodDescriptor),
            ct.POINTER(ct.c_uint64),
            ct.c_size_t,
            ct.POINTER(ct.c_uint64),
            ct.c_size_t,
        ]
        query.restype = ct.c_int
        status = query(ct.byref(descriptor), shape, 7, output, 9)
        if secondary == GridSpec.treutler(0):
            # Ragged element-specific grids require prepared topology; large
            # rectangular point grids instead use the checked shape polynomial.
            assert status == _native.STATUS_NOT_IMPLEMENTED
            assert list(output) == [991] * 9
            continue
        assert status == _native.STATUS_SUCCESS
        if secondary == GridSpec(160, 4, 8):
            assert 2 * 160 * 4 * 8 > 8192
        else:
            # Old 8-atom/64-AO admission is not a real executor capacity bound.
            wide = (ct.c_uint64 * 7)(12, 96, 192, 12 * 8 * 4 * 8, 1, 0, 0)
            wide_capacity = (ct.c_uint64 * 9)(*[991] * 9)
            assert (
                query(ct.byref(descriptor), wide, 7, wide_capacity, 9)
                == _native.STATUS_SUCCESS
            )
            assert list(wide_capacity) != [991] * 9
        prepared_query = library.generativeqc_ks_batch_stationary_cuda_capacity_v1
        prepared_query.argtypes = [
            ct.c_void_p,
            ct.c_uint32,
            ct.POINTER(ct.c_uint64),
            ct.c_size_t,
        ]
        prepared_query.restype = ct.c_int
        prepared = (ct.c_uint64 * 9)()
        with calculator.prepare_batch([ATOMS]) as batch:
            assert (
                prepared_query(batch._batch, 0, prepared, 9) == _native.STATUS_SUCCESS
            )
            assert list(prepared) == list(output)


@pytest.mark.parametrize(
    ("range_exchange", "spin"),
    ((None, 0), ("direct", 0), ("df", 0), ("auto", 0), ("auto", 1)),
    ids=("direct", "df-exact-lr", "df-fitted-lr", "df-auto-rks", "df-auto-uks"),
)
def test_cuda_distinct_ragged_vv10_native_budget_and_replay(
    range_exchange: str | None,
    spin: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Independent atom grids use an exact native quote and no staged force path."""
    require_device("cuda")
    from generativeqc import batch as batch_module
    from test_treutler_endpoints import reference

    from tools._pyscf_vv10_domain import vv10_density_domain

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("budgeted VV10 force escaped to staged Python execution")

    monkeypatch.setattr(batch_module.PreparedBatch, "_public_dft_cuda_force", forbidden)
    fitted = range_exchange is not None
    if range_exchange is None or range_exchange == "auto":
        monkeypatch.delenv("GENERATIVEQC_DF_RANGE_EXCHANGE", raising=False)
    else:
        monkeypatch.setenv("GENERATIVEQC_DF_RANGE_EXCHANGE", range_exchange)
    calculator = Calculator(
        method="wb97m-v-uks" if spin else "wb97m-v-rks",
        basis="sto-3g",
        basis_representation="spherical",
        device="cuda",
        density_fitting="cuda" if fitted else "none",
        initial_guess=None,
        ks_options=KsOptions(
            grid=GridSpec.treutler(1), nonlocal_grid=GridSpec.treutler(0)
        ),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        max_iterations=200,
    )
    systems = [WATER, ATOMS] if spin else [ATOMS, WATER]
    inputs = {
        "charges": [spin] * len(systems),
        "multiplicities": [spin + 1] * len(systems),
    }
    properties = ("energy", "forces")
    cached = calculator.estimate_resources(
        systems, properties=properties, **inputs
    ).require_feasible()
    force_bytes = {
        dict(candidate.decisions)["cuda_stationary_cache"]: next(
            entry.bytes
            for entry in candidate.estimates
            if entry.name == "all native KS stationary CUDA consumers"
        )
        for candidate in cached.requests[0].candidates
    }
    assert 0 < force_bytes["minimum"] < force_bytes["cached"]
    exact = cached.peak_bytes["device"] - force_bytes["cached"] + force_bytes["minimum"]
    assert (
        calculator.estimate_resources(
            systems,
            properties=properties,
            budget=ResourceBudget(device_bytes=exact - 1),
            **inputs,
        ).status
        == "infeasible"
    )
    plan = calculator.estimate_resources(
        systems,
        properties=properties,
        budget=ResourceBudget(device_bytes=exact),
        **inputs,
    ).require_feasible()
    candidate = next(
        candidate
        for candidate in plan.requests[0].candidates
        if candidate.name == dict(plan.selections)["ks"]
    )
    decisions = dict(candidate.decisions)
    assert decisions["cuda_stationary_cache"] == "minimum"
    inventories = json.loads(decisions["item_device_inventory"])
    assert len(inventories) == 2
    assert (
        inventories[0]["stationary"]["minimum"]
        != inventories[1]["stationary"]["minimum"]
    )
    with calculator.prepare_batch(systems, resource_plan=plan, **inputs) as batch:
        assert batch._native_dft_force_eligible()
        cold = batch.execute(strict=True, properties=properties).items
        warm = batch.execute(strict=True, properties=properties).items
        assert all(
            item.warm_start_used and item.executed_backend == "cuda" for item in warm
        )
        for before, after in zip(cold, warm, strict=True):
            np.testing.assert_allclose(before.forces, after.forces, atol=1e-9, rtol=0)
        moved_positions = np.array([xyz for _, xyz in systems[1]])
        moved_positions[1, 0] += 0.025
        moved = batch.execute(
            [None, moved_positions], strict=True, properties=properties
        ).items
        receipt = batch.resource_diagnostics["observation"]["device_ledger"]
        assert receipt["admission"]["combined_peak_bytes"] <= exact
    np.testing.assert_allclose(cold[0].forces, moved[0].forces, atol=1e-9, rtol=0)
    moved_atoms = [
        (symbol, xyz)
        for (symbol, _), xyz in zip(systems[1], moved_positions, strict=True)
    ]
    with vv10_density_domain(1e-10):
        energy, forces = reference(
            calculator,
            fitted=fitted,
            fitted_range=range_exchange in ("df", "auto"),
            spin=spin,
            functional="WB97M_V",
            nonlocal_level=0,
            grid_level=1,
            atom_values=moved_atoms,
        )
    assert moved[1].energy == pytest.approx(energy, abs=2e-8)
    np.testing.assert_allclose(moved[1].forces, forces, atol=3e-7, rtol=0)
