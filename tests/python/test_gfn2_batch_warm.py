"""Issue #2828: Ragged GFN2-xTB batches (Lane 1) and true WARM SCC state reuse (Lane 2)."""

from __future__ import annotations

import os

import numpy as np
import pytest
from generativeqc import Calculator, method_capabilities

WATER = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, 1.430, 1.107)),
    ("H", (0.0, -1.430, 1.107)),
]

METHANE = [
    ("C", (0.0, 0.0, 0.0)),
    ("H", (1.189, 1.189, 1.189)),
    ("H", (-1.189, -1.189, 1.189)),
    ("H", (-1.189, 1.189, -1.189)),
    ("H", (1.189, -1.189, -1.189)),
]

ETHANOL = [
    ("C", (-2.20, 0.05, 0.00)),
    ("C", (0.65, 0.00, 0.00)),
    ("O", (1.65, 2.48, 0.00)),
    ("H", (-2.95, -1.87, 0.00)),
    ("H", (-2.95, 1.00, 1.66)),
    ("H", (-2.95, 1.00, -1.66)),
    ("H", (1.38, -0.95, 1.66)),
    ("H", (1.38, -0.95, -1.66)),
    ("H", (3.45, 2.40, 0.00)),
]

# 21-atom aspirin-sized molecule (acetylsalicylic acid in Bohr, rough geometry).
ASPIRIN = [
    ("C", (0.000, 0.000, 0.000)),
    ("C", (2.630, 0.000, 0.000)),
    ("C", (3.945, 2.278, 0.000)),
    ("C", (2.630, 4.555, 0.000)),
    ("C", (0.000, 4.555, 0.000)),
    ("C", (-1.315, 2.278, 0.000)),
    ("C", (4.050, -2.450, 0.150)),
    ("O", (6.320, -2.620, 0.300)),
    ("O", (2.650, -4.550, 0.120)),
    ("O", (6.520, 2.278, -0.100)),
    ("C", (7.800, 3.850, 1.450)),
    ("O", (6.950, 5.250, 2.950)),
    ("C", (10.550, 3.600, 1.050)),
    ("H", (-1.020, -1.780, 0.000)),
    ("H", (3.650, 6.330, 0.000)),
    ("H", (-1.020, 6.330, 0.000)),
    ("H", (-3.360, 2.278, 0.000)),
    ("H", (3.650, -6.080, 0.220)),
    ("H", (11.450, 4.820, 2.380)),
    ("H", (11.150, 1.680, 1.380)),
    ("H", (11.100, 4.180, -0.880)),
]

H3_PLUS = [
    ("H", (-0.47073898552969, 0.81534384004086, 0.0)),
    ("H", (-0.47073898552969, -0.81534384004086, 0.0)),
    ("H", (0.94147797105939, 0.0, 0.0)),
]

OH_RADICAL = [("O", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.834))]


def _calculator(
    device: str,
    *,
    max_iterations: int = 250,
    energy_tolerance: float = 1.0e-12,
    density_tolerance: float = 1.0e-10,
) -> Calculator:
    if device == "cuda":
        if os.environ.get("GENERATIVEQC_TEST_GFN2_CUDA") != "1":
            pytest.skip(
                "set GENERATIVEQC_TEST_GFN2_CUDA=1 in a qualified GPU allocation"
            )
        if not os.environ.get("SLURM_JOB_ID"):
            pytest.fail("GFN2 CUDA qualification requires a Slurm allocation")
    return Calculator(
        method="gfn2-xtb",
        device=device,
        max_iterations=max_iterations,
        energy_tolerance=energy_tolerance,
        density_tolerance=density_tolerance,
    )


def _coords(atoms: list[tuple[str, tuple[float, float, float]]]) -> np.ndarray:
    return np.asarray([xyz for _, xyz in atoms], dtype=np.float64)


def _displace(
    atoms: list[tuple[str, tuple[float, float, float]]], delta: float
) -> np.ndarray:
    xyz = _coords(atoms).copy()
    for i in range(xyz.shape[0]):
        for j in range(3):
            sign = 1.0 if (i + j) % 2 == 0 else -1.0
            xyz[i, j] += sign * delta * (1.0 + 0.1 * j)
    return xyz


def _with_coords(
    atoms: list[tuple[str, tuple[float, float, float]]], xyz: np.ndarray
) -> list[tuple[str, tuple[float, float, float]]]:
    return [
        (symbol, (float(row[0]), float(row[1]), float(row[2])))
        for (symbol, _), row in zip(atoms, xyz, strict=True)
    ]


def test_gfn2_manifest_exposes_batch_capability() -> None:
    capability = method_capabilities("gfn2-xtb")
    assert capability.available
    assert capability.supports_batch
    assert capability.supported_properties == frozenset(("energy", "forces"))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_lane1_ragged_batch_matches_singlepoint_and_finite_differences(
    device: str,
) -> None:
    """Ragged mixed-size/charge/spin batch matches single-molecule E & analytic F."""
    calc = _calculator(device)
    systems = [WATER, METHANE, ETHANOL, ASPIRIN, H3_PLUS, OH_RADICAL]
    charges = [0, 0, 0, 0, 1, 0]
    multiplicities = [1, 1, 1, 1, 1, 2]

    independent = [
        calc.singlepoint(sys, charge=q, multiplicity=m)
        for sys, q, m in zip(systems, charges, multiplicities, strict=True)
    ]

    result = calc.batch_singlepoint(
        systems, charges=charges, multiplicities=multiplicities, strict=True
    )
    assert result.succeeded
    assert len(result.items) == len(systems)
    expected_backend = "cuda" if device == "cuda" else "cpu_reference"

    for idx, (item, ref) in enumerate(zip(result.items, independent, strict=True)):
        assert item.succeeded and item.converged
        assert item.executed_backend == expected_backend
        assert item.energy == pytest.approx(ref.energy, rel=0.0, abs=1.0e-10)
        assert item.forces is not None
        assert item.forces.shape == (len(systems[idx]), 3)
        np.testing.assert_allclose(item.forces, ref.forces, rtol=0.0, atol=1.0e-8)
        assert np.max(np.abs(item.forces.sum(axis=0))) < 1.0e-11
        assert not item.warm_start_used
        assert not item.warm_start_fallback
        assert item.restart_origin == "cold"
        assert item.scc_state is not None
        assert item.scc_state["warm_scc_state_used"] is False
        assert item.scc_state["disposition"] == "fresh_requested"

    # Cartesian finite-difference check on a ragged batch member (ethanol, atom 2, axis 1).
    step = 1.0e-4
    etoh_plus = _coords(ETHANOL)
    etoh_plus[2, 1] += step
    etoh_minus = _coords(ETHANOL)
    etoh_minus[2, 1] -= step
    with calc.prepare_batch([WATER, ETHANOL], warm_start=False) as prepared:
        center = prepared.execute(strict=True).items[1]
        plus = prepared.execute(
            [None, etoh_plus], strict=True, properties=("energy",)
        ).items[1]
        minus = prepared.execute(
            [None, etoh_minus], strict=True, properties=("energy",)
        ).items[1]
    fd_force = -(plus.energy - minus.energy) / (2.0 * step)
    assert center.forces[2, 1] == pytest.approx(fd_force, rel=0.0, abs=2.0e-7)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_lane1_per_item_failure_isolation_and_resource_lifetime(device: str) -> None:
    """Partial failures isolate without poisoning neighbors; results outlive close."""
    calc = _calculator(device)
    systems = [WATER, METHANE, ETHANOL]
    with calc.prepare_batch(systems, warm_start=True) as prepared:
        cold = prepared.execute(strict=True)
        saved_energy = float(cold.items[0].energy)
        saved_forces = cold.items[0].forces.copy()

        # Malformed coordinate shape on item 1; neighbors 0 and 2 must succeed warm.
        moved_water = _displace(WATER, 0.03)
        moved_ethanol = _displace(ETHANOL, 0.03)
        isolated = prepared.execute(
            [moved_water, np.zeros((1, 3)), moved_ethanol], strict=False
        )
        assert isolated.failure_indices == (1,)
        assert isolated.items[0].succeeded and isolated.items[2].succeeded
        assert isolated.items[0].warm_start_used and isolated.items[2].warm_start_used
        assert not isolated.items[1].succeeded
        assert isolated.items[1].forces is None
        assert np.isnan(isolated.energies[1])
        assert not isolated.items[1].warm_start_used
        with pytest.raises(RuntimeError, match="1: invalid argument"):
            isolated.raise_for_failures()

        # NaN coordinate on item 0; neighbors 1 and 2 still succeed, and item 1's
        # valid prior checkpoint from `cold` was NOT corrupted by the malformed call!
        nan_water = _coords(WATER)
        nan_water[0, 0] = np.nan
        isolated_nan = prepared.execute([nan_water, None, None], strict=False)
        assert isolated_nan.failure_indices == (0,)
        assert isolated_nan.items[1].succeeded and isolated_nan.items[1].warm_start_used
        assert isolated_nan.items[2].succeeded and isolated_nan.items[2].warm_start_used

        # Independent singlepoint parity for the moved healthy items.
        ref_water = calc.singlepoint(_with_coords(WATER, moved_water))
        ref_etoh = calc.singlepoint(_with_coords(ETHANOL, moved_ethanol))
        assert isolated.items[0].energy == pytest.approx(ref_water.energy, abs=1.0e-10)
        assert isolated.items[2].energy == pytest.approx(ref_etoh.energy, abs=1.0e-10)

    # Double-close is safe, closed batch rejects execution, detached outputs survive.
    prepared.close()
    assert cold.items[0].energy == saved_energy
    np.testing.assert_array_equal(cold.items[0].forces, saved_forces)
    with pytest.raises(RuntimeError, match="closed"):
        prepared.execute()
    with pytest.raises(RuntimeError, match="closed"):
        prepared.clear_warm_starts()
    with pytest.raises(RuntimeError, match="closed"):
        prepared.set_warm_start_updates(False)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_lane2_true_warm_scc_reduces_iterations_with_exact_parity(device: str) -> None:
    """Compatible geometry updates reuse converged SCC state and cut SCC iterations."""
    calc = _calculator(device)
    systems = [WATER, METHANE, ETHANOL, ASPIRIN]
    moved_coords = [_displace(mol, 0.03) for mol in systems]

    # FRESH baseline on the displaced geometries.
    with calc.prepare_batch(systems, warm_start=False) as fresh_batch:
        fresh_first = fresh_batch.execute(strict=True)
        fresh_moved = fresh_batch.execute(moved_coords, strict=True)

    # Verify workspace reuse vs warm SCC state reuse distinction on warm_start=False!
    for item in fresh_first.items:
        assert item.scc_state is not None
        assert item.scc_state["workspace_reused"] is False
        assert item.scc_state["warm_scc_state_used"] is False
        assert item.scc_state["disposition"] == "fresh_requested"
        assert not item.warm_start_used
    for item in fresh_moved.items:
        assert item.scc_state is not None
        assert item.scc_state["workspace_reused"] is True
        assert item.scc_state["warm_scc_state_used"] is False
        assert item.scc_state["disposition"] == "fresh_requested"
        assert not item.warm_start_used
        assert item.restart_origin == "cold"

    # WARM run on the same prepared batch.
    with calc.prepare_batch(systems, warm_start=True) as warm_batch:
        cold = warm_batch.execute(strict=True)
        for item in cold.items:
            assert not item.warm_start_used
            assert item.restart_origin == "cold"
            assert item.scc_state is not None
            assert item.scc_state["workspace_reused"] is False
            assert item.scc_state["warm_scc_state_used"] is False
            assert item.scc_state["disposition"] == "fresh_no_prior_state"

        warm_moved = warm_batch.execute(moved_coords, strict=True)
        for idx, (w_item, f_item) in enumerate(
            zip(warm_moved.items, fresh_moved.items, strict=True)
        ):
            assert w_item.succeeded and w_item.converged
            assert w_item.warm_start_used
            assert not w_item.warm_start_fallback
            assert w_item.restart_origin == "in_process_warm"
            assert w_item.scc_state is not None
            assert w_item.scc_state["workspace_reused"] is True
            assert w_item.scc_state["warm_scc_state_used"] is True
            assert w_item.scc_state["warm_scc_fallback"] is False
            assert w_item.scc_state["disposition"] == "warm_state_reused"
            # Tight scientific parity with FRESH.
            assert w_item.energy == pytest.approx(f_item.energy, rel=0.0, abs=1.0e-10)
            np.testing.assert_allclose(
                w_item.forces, f_item.forces, rtol=0.0, atol=1.0e-8
            )
            assert w_item.iterations < f_item.iterations, (
                f"item {idx} did not reduce SCC iterations: "
                f"warm={w_item.iterations}, fresh={f_item.iterations}"
            )

        # Frozen warm-state updates: replay twice from displaced coords with updates off.
        warm_batch.set_warm_start_updates(False)
        further_coords = [_displace(mol, 0.05) for mol in systems]
        frozen_a = warm_batch.execute(further_coords, strict=True)
        frozen_b = warm_batch.execute(further_coords, strict=True)
        for a, b in zip(frozen_a.items, frozen_b.items, strict=True):
            assert a.warm_start_used and b.warm_start_used
            assert a.iterations == b.iterations
            assert a.energy == pytest.approx(b.energy, rel=0.0, abs=1.0e-12)

        # Explicit clear_warm_starts(): workspace stays reused, SCC resets to FRESH.
        warm_batch.clear_warm_starts()
        warm_batch.set_warm_start_updates(True)
        after_clear = warm_batch.execute(moved_coords, strict=True)
        for item, f_item in zip(after_clear.items, fresh_moved.items, strict=True):
            assert not item.warm_start_used
            assert not item.warm_start_fallback
            assert item.restart_origin == "cold"
            assert item.scc_state is not None
            assert item.scc_state["workspace_reused"] is True
            assert item.scc_state["warm_scc_state_used"] is False
            assert item.scc_state["disposition"] == "fresh_cleared"
            assert item.iterations == f_item.iterations
            assert item.energy == pytest.approx(f_item.energy, rel=0.0, abs=1.0e-12)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_lane2_nonconvergence_invalidates_warm_state_without_poisoning(
    device: str,
) -> None:
    """A non-converged solve invalidates its warm checkpoint and isolates peers."""
    calc = _calculator(device, max_iterations=1)
    systems = [H3_PLUS, ETHANOL]
    with calc.prepare_batch(systems, charges=[1, 0], warm_start=True) as prepared:
        first = prepared.execute(strict=False)
        assert not first.items[1].succeeded
        assert first.items[1].status_message == "SCF did not converge"
        assert first.items[1].forces is None

        # Second call on the failed item must NOT reuse corrupted state; it must
        # report fresh_prior_solve_failed while keeping workspace_reused=True.
        second = prepared.execute(strict=False)
        assert not second.items[1].warm_start_used
        assert second.items[1].scc_state is not None
        assert second.items[1].scc_state["workspace_reused"] is True
        assert second.items[1].scc_state["warm_scc_state_used"] is False
        assert second.items[1].scc_state["disposition"] == "fresh_prior_solve_failed"
