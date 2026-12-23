"""Pinned data access for canonical basis-bound composite methods."""

import ctypes
import typing
from pathlib import Path

from .basis import _basis_from_json, load_basis

_DATA = Path(__file__).resolve().parent / "data" / "r2scan3c"
_BOUND_BASIS_OFFLINE_PATHS: dict[str, Path] = {
    "r2scan-3c": _DATA / "def2-mtzvpp-h-ar.json",
    "r2scan-3c-rks": _DATA / "def2-mtzvpp-h-ar.json",
    "r2scan-3c-uks": _DATA / "def2-mtzvpp-h-ar.json",
    "gqc-rxn-3c": Path(__file__).resolve().parent
    / "data"
    / "gqc_rxn3c"
    / "ma-def2-svp-pol.json",
    "gqc-rxn-3c-rks": Path(__file__).resolve().parent
    / "data"
    / "gqc_rxn3c"
    / "ma-def2-svp-pol.json",
    "gqc-rxn-3c-uks": Path(__file__).resolve().parent
    / "data"
    / "gqc_rxn3c"
    / "ma-def2-svp-pol.json",
}


def load_bound_basis(method_name: str, *, library: typing.Any = None) -> typing.Any:
    """Load a composite method's pinned defining basis, optionally via its native owner.

    Passing a library makes this a strict native query via
    ``generativeqc_bound_basis_record_v1``: missing or rejected native ownership
    never retries through package JSON.
    """
    selector = method_name.strip().lower()
    if library is not None:
        query = getattr(library, "generativeqc_bound_basis_record_v1", None)
        if query is None:
            raise RuntimeError(
                f"loaded native library lacks the bound basis record protocol for {method_name!r}"
            )
        query.argtypes = [ctypes.c_char_p]
        query.restype = ctypes.c_char_p
        record = query(selector.encode("utf-8"))
        if record is None:
            raise RuntimeError(
                f"native catalog rejected its fixed-basis record for {method_name!r}"
            )
        return _basis_from_json(record)

    path = _BOUND_BASIS_OFFLINE_PATHS.get(selector)
    if path is None:
        raise ValueError(f"unknown basis-bound composite method {method_name!r}")
    return load_basis(path)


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


def load_gqc_rxn3c_basis(*, library: typing.Any = None) -> typing.Any:
    """Load the pinned 72-element ma-def2-SVP-pol basis for GQC-Rxn-3c (v1.3)."""
    return load_bound_basis("gqc-rxn-3c-rks", library=library)
