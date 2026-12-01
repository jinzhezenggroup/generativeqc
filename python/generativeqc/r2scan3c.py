"""Pinned data access for the canonical first r2SCAN-3c support domain."""

import ctypes
import typing
from pathlib import Path

from .basis import _basis_from_json, load_basis

_DATA = Path(__file__).resolve().parent / "data" / "r2scan3c"


def load_r2scan3c_basis(*, library: typing.Any = None) -> typing.Any:
    """Load the pinned record, optionally through its selected native method owner.

    Passing a library makes this a strict native query: missing or rejected native
    ownership never retries through package JSON. Omitting it retains the explicit
    offline snapshot loader used by references and caller-owned workflows.
    """
    if library is not None:
        query = getattr(library, "generativeqc_r2scan3c_basis_record_v1", None)
        if query is None:
            raise RuntimeError(
                "loaded native library lacks the r2SCAN-3c basis record protocol"
            )
        query.argtypes = []
        query.restype = ctypes.c_char_p
        record = query()
        if record is None:
            raise RuntimeError(
                "native r2SCAN-3c catalog rejected its fixed-basis record"
            )
        return _basis_from_json(record)

    return load_basis(_DATA / "def2-mtzvpp-h-ar.json")
