"""Qualification-only allocation evidence; never grant residency acceptance.

CUPTI capture and prepared residency qualification require a finite Slurm GPU
allocation with preserved device visibility.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from tools.audit_replay_allocations import _require
from tools.capture_prepared_allocations import visible_device_uuid


def require_cupti_allocation(
    collector: Path,
    *,
    native_library: Path | None = None,
    native: Any = None,
) -> None:
    """Reject invalid allocation before enabling any activity/source observer."""
    _require(bool(os.environ.get("SLURM_JOB_ID")), "CUPTI capture requires Slurm")
    if native_library is not None:
        native_library = native_library.resolve(strict=True)
        collector = collector.resolve(strict=True)
        _require(
            not native_library.samefile(collector),
            "collector cannot substitute for the qualified native library",
        )
        if native is not None:
            _require(
                isinstance(getattr(native, "_name", None), str)
                and Path(native._name).resolve() == native_library,
                "observer native handle/library mismatch",
            )


def allocation_identity(
    library: Path,
    *,
    observer_native: Any = None,
) -> tuple[str, dict[str, Any]]:
    """Return the visible device UUID and Slurm allocation identity."""
    del observer_native
    uuid = visible_device_uuid(library)
    return uuid, {
        "platform": "slurm",
        "job_id": os.environ["SLURM_JOB_ID"],
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
    }
