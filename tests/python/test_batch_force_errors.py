"""Native force batch failures retain per-item status without Python fallback."""

from dataclasses import replace

import numpy as np
import pytest
from generativeqc import Calculator, GridSpec, KsOptions, _native


def test_native_force_batch_failure_isolates_neighbors_without_compatibility_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Per-item native force failures isolate neighbors and never enter Python controllers."""
    atoms = [("H", (0.0, 0.0, -0.7)), ("H", (0.0, 0.0, 0.7))]
    calculator = Calculator(
        method="pbe-rks",
        device="cpu",
        ks_options=KsOptions(
            grid=GridSpec(radial_points=24, angular_polar=8, angular_azimuth=16)
        ),
    )

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("public force execution entered a retired Python controller")

    with calculator.prepare_batch([atoms] * 3) as batch:
        monkeypatch.setattr(batch, "_public_dft_cpu_force", forbidden)
        monkeypatch.setattr(batch, "_public_dft_cuda_force", forbidden)
        monkeypatch.setattr(batch, "_stationary_cuda_compiler", forbidden)

        bad = np.full((2, 3), np.nan, dtype=np.float64)
        result = batch.execute([None, bad, None], properties=("energy", "forces"))
        assert tuple(item.index for item in result.items) == (0, 1, 2)
        assert result.failure_indices == (1,)
        failed = result.items[1]
        assert failed.status == _native.STATUS_INVALID_ARGUMENT
        assert failed.forces is None
        for index in (0, 2):
            assert result.items[index].succeeded
            assert result.items[index].converged
            assert result.items[index].forces is not None
            assert np.isfinite(result.items[index].forces).all()

        with pytest.raises(RuntimeError, match="batched item failures: 1:"):
            batch.execute(
                [None, bad, None], strict=True, properties=("energy", "forces")
            )

        # Energy-only replay and repaired force replay recover cleanly.
        energy = batch.execute(strict=True, properties=("energy",))
        assert energy.succeeded and all(item.forces is None for item in energy.items)
        recovered = batch.execute(strict=True, properties=("energy", "forces"))
        assert recovered.succeeded
        assert all(item.forces is not None for item in recovered.items)


def test_cuda_device_routing_never_enters_retired_python_force_controller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even when a simulated CUDA batch declines native forces, public execute never calls Python."""
    atoms = [("H", (0.0, 0.0, -0.7)), ("H", (0.0, 0.0, 0.7))]
    calculator = Calculator(
        method="pbe-rks",
        device="cpu",
        ks_options=KsOptions(
            grid=GridSpec(radial_points=12, angular_polar=6, angular_azimuth=12)
        ),
    )
    monkeypatch.setattr(
        calculator,
        "_capabilities",
        replace(
            calculator._capabilities,
            supported_properties=frozenset(("energy", "forces")),
        ),
    )

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("public CUDA force execution entered a retired Python controller")

    with calculator.prepare_batch([atoms]) as batch:
        monkeypatch.setattr(calculator, "_device_name", "cuda")
        monkeypatch.setattr(batch, "_public_dft_cuda_force", forbidden)
        monkeypatch.setattr(batch, "_stationary_cuda_compiler", forbidden)
        monkeypatch.setattr(
            batch, "_native_dft_force_eligible", lambda index=None: False
        )
        # Native batch execution itself handles the item (here backed by a real
        # CPU prepared batch); Python never detours to _public_dft_cuda_force.
        result = batch.execute(properties=("energy", "forces"))
        assert result.items[0].succeeded
        assert result.items[0].forces is not None
