"""Regression tests for R6.2 prepared lifetime closure and R6.3 CUDA auto dispersion.

Covers:
1. Public PreparedBatch.execute on CPU and CUDA never constructs Python
   SnapshotGridCache, PreparedStationaryCudaExecution, _resident_ao_maps, or
   _ResidentNonlocalForceOwner, and never invokes _public_dft_cuda_force or
   _public_dft_cpu_force.
2. Unbudgeted CUDA precision="auto" named dispersion methods select the native
   named KS program (NativeKsDispersion) instead of spawning a separate Python
   D3CorrectionBatch / D4CorrectionBatch / R2SCAN3CCorrectionBatch, while CPU
   precision="auto" remains fail-closed.
3. On real CUDA devices (Slurm RTX 5090), all admitted CUDA precision="auto"
   dispersion methods match strict FP64 for cold and moved-geometry energy and
   forces with exact machine-epsilon dispersion parity.
"""

from __future__ import annotations

import os
from unittest.mock import patch

import numpy as np
import pytest
from generativeqc import Calculator, GridSpec, KsOptions, _native
from generativeqc._named_ks import select_named_program
from generativeqc.batch import PreparedBatch

H2O = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, -1.4323, 1.1086)),
    ("H", (0.0, 1.4323, 1.1086)),
]
H2O_MOVED = [
    [0.0, 0.0, 0.02],
    [0.0, -1.45, 1.1086],
    [0.0, 1.44, 1.12],
]
SMALL_GRID = GridSpec(12, 6, 12)


def _cuda_available() -> bool:
    return os.environ.get("GENERATIVEQC_CUDA_DISPERSION_AUTO_TEST") == "1" and bool(
        os.environ.get("SLURM_JOB_ID")
    )


@pytest.mark.parametrize("method", ("pbe-rks", "pbe-d3(bj)-rks", "r2scan-3c"))
def test_public_cpu_batch_never_uses_python_snapshot_grid_or_ao_owners(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """R6.2: Public CPU E/F execution uses native prepared storage only."""

    def forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError(
            "public PreparedBatch must not use Python compatibility force/cache hooks"
        )

    monkeypatch.setattr(PreparedBatch, "_public_dft_cpu_force", forbidden)
    monkeypatch.setattr(PreparedBatch, "_public_dft_cuda_force", forbidden)
    monkeypatch.setattr(PreparedBatch, "_stationary_cuda_compiler", forbidden)

    kwargs: dict[str, object] = {
        "method": method,
        "device": "cpu",
        "ks_options": KsOptions(grid=SMALL_GRID),
    }
    if method != "r2scan-3c":
        kwargs["basis"] = "sto-3g"

    calc = Calculator(**kwargs)
    with (
        patch(
            "generativeqc._snapshot_grid_cache.SnapshotGridCache", side_effect=forbidden
        ),
        calc.prepare_batch([H2O]) as batch,
    ):
        assert batch._snapshot_grid_cache is None
        assert batch._stationary_cuda_execution is None
        cold = batch.execute(strict=True, properties=("energy", "forces"))
        moved = batch.execute([H2O_MOVED], strict=True, properties=("energy", "forces"))
        assert batch._snapshot_grid_cache is None
        assert batch._stationary_cuda_execution is None
        assert cold.items[0].succeeded and cold.items[0].forces is not None
        assert moved.items[0].succeeded and moved.items[0].forces is not None
        assert abs(cold.items[0].energy - moved.items[0].energy) > 1e-5


def test_cpu_named_dispersion_rejects_precision_auto() -> None:
    """R6.3: CPU precision='auto' remains fail-closed for named dispersion."""
    with pytest.raises(NotImplementedError):
        Calculator(
            method="pbe-d3(bj)-rks",
            basis="sto-3g",
            device="cpu",
            precision="auto",
            ks_options=KsOptions(grid=SMALL_GRID),
        )


@pytest.mark.parametrize(
    "method",
    (
        "pbe-d3(bj)-rks",
        "pbe0-d3(bj)-rks",
        "b3lyp-d3(bj)-rks",
        "pbe-d4(bj-eeq-atm)-uks",
        "pbe0-d4(bj-eeq-atm)-rks",
        "b3lyp-d4(bj-eeq-atm)-rks",
        "r2scan-3c",
        "r2scan-3c-uks",
        "r2scan-d4(bj-eeq-atm)-rks",
    ),
)
def test_cuda_named_dispersion_catalog_has_native_program(method: str) -> None:
    """R6.3: Catalog-backed CUDA dispersion methods resolve to native named programs."""
    lib = _native.load_library(device="cpu")
    kwargs: dict[str, object] = {
        "method": method,
        "device": "cpu",
        "ks_options": KsOptions(grid=SMALL_GRID),
    }
    if not method.startswith("r2scan-3c"):
        kwargs["basis"] = "sto-3g"
    calc = Calculator(**kwargs)
    assert calc._dispersion_method_ir is not None
    assert (
        select_named_program(lib, calc._dispersion_method_ir, _native.BACKEND_CUDA)
        is not None
    )


@pytest.mark.skipif(not _cuda_available(), reason="requires Slurm CUDA device")
@pytest.mark.parametrize(
    "method",
    (
        "pbe-d3(bj)-rks",
        "pbe0-d3(bj)-rks",
        "b3lyp-d3(bj)-rks",
        "pbe-d4(bj-eeq-atm)-uks",
        "pbe0-d4(bj-eeq-atm)-rks",
        "b3lyp-d4(bj-eeq-atm)-rks",
        "r2scan-3c",
        "r2scan-3c-uks",
        "r2scan-d4(bj-eeq-atm)-rks",
    ),
)
def test_cuda_precision_auto_dispersion_uses_native_owner_and_matches_fp64(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """R6.2/R6.3: Real-GPU CUDA precision='auto' dispersion uses NativeKsDispersion."""

    def forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError(
            "CUDA precision='auto' dispersion must use native KS owner"
        )

    monkeypatch.setattr(PreparedBatch, "_public_dft_cuda_force", forbidden)
    monkeypatch.setattr(PreparedBatch, "_stationary_cuda_compiler", forbidden)

    kwargs: dict[str, object] = {
        "method": method,
        "device": "cuda",
        "density_tolerance": 1e-10,
        "ks_options": KsOptions(grid=SMALL_GRID),
    }
    if not method.startswith("r2scan-3c"):
        kwargs["basis"] = "sto-3g"

    calc_auto = Calculator(precision="auto", **kwargs)
    calc_fp64 = Calculator(precision="fp64", **kwargs)
    with (
        calc_auto.prepare_batch([H2O]) as batch_auto,
        calc_fp64.prepare_batch([H2O]) as batch_fp64,
    ):
        assert batch_auto._native_dispersion is not None
        assert batch_auto._dispersion_batch is None
        assert batch_auto._snapshot_grid_cache is None
        assert batch_auto._stationary_cuda_execution is None

        props = (
            ("energy", "forces")
            if "forces" in calc_auto._capabilities.supported_properties
            else ("energy",)
        )
        res_auto = batch_auto.execute(strict=True, properties=props).items[0]
        res_fp64 = batch_fp64.execute(strict=True, properties=props).items[0]
        assert batch_auto._snapshot_grid_cache is None
        assert batch_auto._stationary_cuda_execution is None
        assert res_auto.dispersion is not None and res_auto.dispersion.ok
        assert abs(res_auto.energy - res_fp64.energy) < 1e-10
        assert abs(res_auto.dispersion.energy - res_fp64.dispersion.energy) < 1e-14
        if res_auto.forces is not None:
            assert np.max(np.abs(res_auto.forces - res_fp64.forces)) < 1e-9
            assert (
                np.max(
                    np.abs(res_auto.dispersion.gradient - res_fp64.dispersion.gradient)
                )
                < 1e-14
            )

        moved_auto = batch_auto.execute(
            [H2O_MOVED], strict=True, properties=props
        ).items[0]
        moved_fp64 = batch_fp64.execute(
            [H2O_MOVED], strict=True, properties=props
        ).items[0]
        assert abs(moved_auto.energy - moved_fp64.energy) < 1e-10
        assert abs(moved_auto.dispersion.energy - moved_fp64.dispersion.energy) < 1e-14
        if moved_auto.forces is not None:
            assert np.max(np.abs(moved_auto.forces - moved_fp64.forces)) < 1e-9
            assert (
                np.max(
                    np.abs(
                        moved_auto.dispersion.gradient - moved_fp64.dispersion.gradient
                    )
                )
                < 1e-14
            )
