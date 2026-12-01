"""Ownership boundary tests for progressive prepared-batch handle transfer."""

import ctypes
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from generativeqc import _native
from generativeqc.batch import PreparedBatch


def _library(path: Path, identity: bytes) -> Any:
    return SimpleNamespace(
        _name=str(path),
        generativeqc_get_source_identity=lambda: identity,
    )


def _prepared_batch(library: Any) -> PreparedBatch:
    batch = object.__new__(PreparedBatch)
    batch.__dict__.update(
        {
            "_systems": ((object(),),),
            "_calculator": SimpleNamespace(
                _device_name="cpu",
                _method=_native.METHOD_RHF,
                _density_fitting_mode=_native.DENSITY_FITTING_NONE,
                _auxiliary_basis=None,
                _initial_guess=None,
                _resource_budget=None,
                _dispersion_method_ir=None,
            ),
            "_library": library,
            "_batch": ctypes.c_void_p(0x101),
            "_context": ctypes.c_void_p(0x102),
            "_owns_context": True,
            "_progressive_native_handles_owned": False,
            "resource_plan": None,
            "_resource_ledger": None,
            "_resource_prepare": None,
            "resource_diagnostics": None,
            "_host_hessian_workspace_bytes": None,
            "_hessian_request": None,
            "_shell_class_profiling": False,
            "_inactive_eigensolver_profiling": False,
            "_ks_export": True,
            "_output_aware_cpu_forces": False,
            "_cpu_hybrid_energy_plan": False,
            "_dispersion_batch": None,
            "_native_dispersion": None,
            "_stationary_cuda_execution": None,
            "_snapshot_grid_cache": None,
            "_fixed_ks_resource_replay": None,
            "_packed_force_plan": False,
            "_dense_force_plan": False,
            "_cpu_df_plan": False,
            "_cpu_df_force_plan": False,
            "_cpu_direct_host_plan": False,
            "_cpu_direct_host_force_plan": False,
            "_cuda_ks_host_plan": False,
        }
    )
    return batch


def test_transfer_requires_matching_native_image_and_identity(tmp_path: Path) -> None:
    image = tmp_path / "libgenerativeqc.so"
    other_image = tmp_path / "other.so"
    image.touch()
    other_image.touch()
    library = _library(image, b"native-source")
    batch = _prepared_batch(library)

    transfer = batch._progressive_native_handle_transfer(
        scheduler_library=_library(image, b"native-source")
    )
    assert transfer is not None
    assert (transfer.batch, transfer.context) == (0x101, 0x102)
    assert (
        batch._progressive_native_handle_transfer(
            scheduler_library=_library(other_image, b"native-source")
        )
        is None
    )
    assert (
        batch._progressive_native_handle_transfer(
            scheduler_library=_library(image, b"different-source")
        )
        is None
    )
    transfer.commit()
    assert batch._progressive_native_handles_owned


def test_live_sidecar_keeps_python_cleanup_owner(tmp_path: Path) -> None:
    image = tmp_path / "libgenerativeqc.so"
    image.touch()
    library = _library(image, b"native-source")
    batch = _prepared_batch(library)
    batch._snapshot_grid_cache = object()

    assert batch._progressive_native_handle_transfer(scheduler_library=library) is None


def test_borrowed_context_cannot_transfer_and_is_not_destroyed(tmp_path: Path) -> None:
    image = tmp_path / "libgenerativeqc.so"
    image.touch()
    library = _library(image, b"source")
    destroyed = []
    library.generativeqc_batch_destroy = lambda handle: destroyed.append(
        ("batch", handle.value)
    )
    library.generativeqc_context_destroy = lambda handle: destroyed.append(
        ("context", handle.value)
    )
    batch = _prepared_batch(library)
    batch._owns_context = False

    assert batch._progressive_native_handle_transfer(scheduler_library=library) is None
    batch.close()

    assert destroyed == [("batch", 0x101)]
    assert batch._batch.value is None and batch._context.value is None


def test_close_skips_transferred_handles_but_clears_python_references(
    tmp_path: Path,
) -> None:
    image = tmp_path / "libgenerativeqc.so"
    image.touch()
    library = _library(image, b"native-source")
    destroyed = []
    library.generativeqc_batch_destroy = lambda handle: destroyed.append(
        ("batch", handle.value)
    )
    library.generativeqc_context_destroy = lambda handle: destroyed.append(
        ("context", handle.value)
    )
    batch = _prepared_batch(library)
    batch._progressive_native_handles_owned = True

    batch.close()

    assert destroyed == []
    assert batch._batch.value is None and batch._context.value is None
    assert not batch._progressive_native_handles_owned


def test_python_cleanup_remains_batch_before_context_when_not_transferred(
    tmp_path: Path,
) -> None:
    image = tmp_path / "libgenerativeqc.so"
    image.touch()
    library = _library(image, b"native-source")
    destroyed = []
    library.generativeqc_batch_destroy = lambda handle: destroyed.append(
        ("batch", handle.value)
    )
    library.generativeqc_context_destroy = lambda handle: destroyed.append(
        ("context", handle.value)
    )
    batch = _prepared_batch(library)

    batch.close()

    assert destroyed == [("batch", 0x101), ("context", 0x102)]
