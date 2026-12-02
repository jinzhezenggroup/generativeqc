"""Native named-basis selection and materialization for installed execution."""

from __future__ import annotations

import ctypes
import json
from functools import lru_cache
from typing import Any

from . import _native
from .basis import BasisSet, _basis_from_payload, _pairs
from .elements import checked_integer


class Descriptor(ctypes.Structure):
    """Borrowed named pack input and a raw-expansion-only admission limit."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("name", ctypes.c_char_p),
        ("name_count", ctypes.c_uint64),
        ("atoms", ctypes.POINTER(_native.AtomDescriptor)),
        ("atom_count", ctypes.c_uint64),
        ("representation", ctypes.c_int32),
        ("charge", ctypes.c_int32),
        ("multiplicity", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("maximum_expansion_bytes", ctypes.c_uint64),
        ("expected_pack_checksum", ctypes.c_char_p),
        ("expected_pack_checksum_count", ctypes.c_uint64),
    ]


class Capacity(ctypes.Structure):
    """Raw result counts and copied ctypes views of immutable native provenance."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("shell_count", ctypes.c_uint64),
        ("primitive_count", ctypes.c_uint64),
        ("ao_count", ctypes.c_uint64),
        ("expansion_bytes", ctypes.c_uint64),
        ("canonical_name", ctypes.c_char_p),
        ("pack_checksum", ctypes.c_char_p),
    ]


class RecordRequest(ctypes.Structure):
    """Versioned name and representation for an exact native basis record."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("name", ctypes.c_char_p),
        ("name_count", ctypes.c_uint64),
        ("representation", ctypes.c_int32),
        ("reserved", ctypes.c_uint32),
    ]


class RecordReceipt(ctypes.Structure):
    """Borrowed, byte-counted metadata backed by the selected library."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("canonical_name", ctypes.c_void_p),
        ("canonical_name_count", ctypes.c_uint64),
        ("record_json", ctypes.c_void_p),
        ("record_json_count", ctypes.c_uint64),
        ("pack_checksum", ctypes.c_void_p),
        ("pack_checksum_count", ctypes.c_uint64),
    ]


_RECORD_QUERY = "generativeqc_builtin_basis_record_query_v1"
_CATALOG_SELECTION_SYMBOLS = (
    "generativeqc_builtin_basis_count_v1",
    "generativeqc_builtin_basis_name_v1",
    "generativeqc_builtin_basis_resolve_name_v1",
    "generativeqc_bundled_basis_catalog_sha256",
    "generativeqc_builtin_basis_query_v1",
    "generativeqc_system_create_builtin_basis_v1",
    _RECORD_QUERY,
)


class _UnknownBasisSelector(NotImplementedError):
    """An absent name, as distinct from failure of an advertised record query."""


def is_catalog_record(basis: Any, *, library: Any = None) -> bool:
    """Authenticate complete data before selecting the native expansion route."""
    if type(basis) is not BasisSet:
        return False
    from ._model_resolution import _BUNDLED_BASIS_SOURCE, _bundled_basis_name

    if basis.provenance.source != _BUNDLED_BASIS_SOURCE:
        return False
    if library is not None:
        try:
            linked = resolve_record(library, basis.name, basis.representation)
        except _UnknownBasisSelector:
            return False
        return basis.identity == linked.identity
    return _bundled_basis_name(basis) is not None


def _require_symbol(library: Any, name: str) -> Any:
    """Do not reinterpret an installed ABI mismatch as a different basis route."""
    entry = getattr(library, name, None)
    if entry is None:
        raise RuntimeError(
            f"selected native library lacks the built-in basis protocol: {name}"
        )
    return entry


@lru_cache(maxsize=12)
def _checked_record(
    payload: bytes, canonical: bytes, pack_checksum: bytes, representation: str
) -> BasisSet:
    """Detach an immutable receipt; the cache cannot outlive borrowed pointers."""
    from ._model_resolution import _BUNDLED_BASIS_SOURCE

    record = _basis_from_payload(json.loads(payload, object_pairs_hook=_pairs))
    if (
        record.name.encode("ascii") != canonical
        or record.provenance.source != _BUNDLED_BASIS_SOURCE
        or record.provenance.checksum.encode("ascii") != pack_checksum
        or record.representation != representation
    ):
        raise RuntimeError("native builtin basis record disagrees with its receipt")
    return record


def _query_record(
    library: Any,
    query: Any,
    canonical: bytes,
    pack_checksum: bytes,
    representation: str,
) -> BasisSet:
    representations = {
        "cartesian": _native.BASIS_CARTESIAN,
        "spherical": _native.BASIS_SPHERICAL,
    }
    if representation not in representations:
        raise ValueError("basis representation must be Cartesian or real spherical")
    request = RecordRequest(
        ctypes.sizeof(RecordRequest),
        _native.ABI_VERSION,
        canonical,
        len(canonical),
        representations[representation],
        0,
    )
    receipt = RecordReceipt(ctypes.sizeof(RecordReceipt), _native.ABI_VERSION)
    query.argtypes = [ctypes.POINTER(RecordRequest), ctypes.POINTER(RecordReceipt)]
    query.restype = ctypes.c_int
    _native.check(library, query(ctypes.byref(request), ctypes.byref(receipt)))
    if (
        receipt.struct_size != ctypes.sizeof(RecordReceipt)
        or receipt.abi_version != _native.ABI_VERSION
        or not receipt.canonical_name
        or receipt.canonical_name_count != len(canonical)
        or not receipt.pack_checksum
        or receipt.pack_checksum_count != 64
        or not receipt.record_json
        or not 0 < receipt.record_json_count <= 16 * 1024 * 1024
        or ctypes.string_at(receipt.canonical_name, receipt.canonical_name_count)
        != canonical
        or ctypes.string_at(receipt.pack_checksum, receipt.pack_checksum_count)
        != pack_checksum
    ):
        raise RuntimeError("native builtin basis returned a malformed record receipt")
    return _checked_record(
        ctypes.string_at(receipt.record_json, receipt.record_json_count),
        canonical,
        pack_checksum,
        representation,
    )


def resolve_record(library: Any, selector: str, representation: str) -> BasisSet:
    """Resolve the built-in name and identity from the selected library.

    The current record protocol is required for selected native execution.
    Missing symbols, native refusal and malformed receipts are final.
    """

    resolve = _require_symbol(library, "generativeqc_builtin_basis_resolve_name_v1")
    resolve.argtypes = [ctypes.c_char_p, ctypes.c_uint64]
    resolve.restype = ctypes.c_char_p
    encoded = selector.encode("utf-8")
    canonical = resolve(encoded, len(encoded))
    if not canonical:
        raise _UnknownBasisSelector(f"bundled basis {selector!r} is unavailable")
    checksum = _require_symbol(library, "generativeqc_bundled_basis_catalog_sha256")
    checksum.argtypes = []
    checksum.restype = ctypes.c_char_p
    pack_checksum = checksum()
    query_record = _require_symbol(library, _RECORD_QUERY)
    if not pack_checksum or len(pack_checksum) != 64:
        raise RuntimeError("native builtin basis has no source-pack checksum")
    return _query_record(
        library, query_record, canonical, pack_checksum, representation
    )


def resolve_record_if_selected(
    library: Any, selector: Any, representation: str | None
) -> BasisSet | None:
    """Resolve names for standalone resource estimates with a catalog adapter.

    No library, or an explicit metadata-only inventory adapter with no catalog
    symbols, leaves the caller's offline estimate unchanged. A partial catalog
    must implement the current record protocol. Execution facades must call
    resolve_record directly for named inputs, not use this estimate helper.
    Explicit records and local JSON paths are not selectors.
    """
    if library is None or not isinstance(selector, str) or selector.endswith(".json"):
        return None
    if not any(
        getattr(library, symbol, None) is not None
        for symbol in _CATALOG_SELECTION_SYMBOLS
    ):
        return None
    return resolve_record(library, selector, representation or "cartesian")


def has_auxiliary_create(library: Any) -> bool:
    """Return True when the native library supports role-aware builtin auxiliary creation."""
    return (
        library is not None
        and getattr(library, "generativeqc_builtin_basis_query_v1", None) is not None
        and getattr(library, "generativeqc_system_create_builtin_auxiliary_v1", None)
        is not None
    )


def create_system(
    library: Any,
    context: Any,
    basis: BasisSet,
    atoms: Any,
    charge: Any,
    multiplicity: Any,
    *,
    maximum_expansion_bytes: int = 0,
    auxiliary_role: int | None = None,
) -> ctypes.c_void_p:
    """Marshal atom metadata; native AOT expansion and existing normalization own data.

    The caller must validate consumer capabilities and catalog identity first. Pack,
    ABI, admission and physical validation errors propagate without retry. The
    byte limit excludes normalized system/provider and caller storage. When
    ``auxiliary_role`` is set, creation dispatches to the role-aware native
    auxiliary constructor preserving distinct correlation/KS/SCF handle roles.
    """
    query = _require_symbol(library, "generativeqc_builtin_basis_query_v1")
    create_symbol = (
        "generativeqc_system_create_builtin_auxiliary_v1"
        if auxiliary_role is not None
        else "generativeqc_system_create_builtin_basis_v1"
    )
    create = _require_symbol(library, create_symbol)
    charge = checked_integer(charge, "ionic charge", low=-(2**31), high=2**31 - 1)
    multiplicity = checked_integer(multiplicity, "multiplicity", low=1, high=2**31 - 1)
    checked_integer(len(atoms), "atom count", low=1, high=2**32 - 1)
    maximum_expansion_bytes = checked_integer(
        maximum_expansion_bytes, "maximum_expansion_bytes", high=2**64 - 1
    )
    atom_array = (_native.AtomDescriptor * len(atoms))(
        *(_native.AtomDescriptor(atom.atomic_number, *atom.position) for atom in atoms)
    )
    name = basis.name.encode("ascii")
    checksum = basis.provenance.checksum.encode("ascii")
    descriptor = Descriptor(
        struct_size=ctypes.sizeof(Descriptor),
        abi_version=_native.ABI_VERSION,
        name=name,
        name_count=len(name),
        atoms=atom_array,
        atom_count=len(atoms),
        representation=(
            _native.BASIS_SPHERICAL
            if basis.representation == "spherical"
            else _native.BASIS_CARTESIAN
        ),
        charge=charge,
        multiplicity=multiplicity,
        maximum_expansion_bytes=maximum_expansion_bytes,
        expected_pack_checksum=checksum,
        expected_pack_checksum_count=len(checksum),
    )
    query.argtypes = [ctypes.POINTER(Descriptor), ctypes.POINTER(Capacity)]
    query.restype = ctypes.c_int
    capacity = Capacity(
        struct_size=ctypes.sizeof(Capacity), abi_version=_native.ABI_VERSION
    )
    _native.check(library, query(ctypes.byref(descriptor), ctypes.byref(capacity)))
    if (
        capacity.struct_size < ctypes.sizeof(Capacity)
        or capacity.abi_version != _native.ABI_VERSION
        or capacity.canonical_name != name
        or capacity.pack_checksum != checksum
    ):
        raise RuntimeError(
            "native builtin basis query returned inconsistent provenance"
        )
    system = ctypes.c_void_p()
    if auxiliary_role is not None:
        role = checked_integer(auxiliary_role, "auxiliary role", low=1, high=2**32 - 1)
        create.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(Descriptor),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        create.restype = ctypes.c_int
        status = create(context, ctypes.byref(descriptor), role, ctypes.byref(system))
    else:
        create.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(Descriptor),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        create.restype = ctypes.c_int
        status = create(context, ctypes.byref(descriptor), ctypes.byref(system))
    _native.check(library, status, context=context)
    if not system.value:
        raise RuntimeError("native builtin basis creation returned no system")
    return system
