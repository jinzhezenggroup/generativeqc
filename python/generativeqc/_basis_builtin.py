"""Native named-basis selection and materialization for installed execution."""

from __future__ import annotations

import ctypes
from typing import Any

from . import _native
from .basis import BasisSet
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


_CATALOG_SELECTION_SYMBOLS = (
    "generativeqc_builtin_basis_count_v1",
    "generativeqc_builtin_basis_name_v1",
    "generativeqc_builtin_basis_resolve_name_v1",
    "generativeqc_bundled_basis_catalog_sha256",
    "generativeqc_builtin_basis_query_v1",
    "generativeqc_system_create_builtin_basis_v1",
)


def is_catalog_record(basis: Any) -> bool:
    """Recognize the immutable built-in record, independent of library support."""
    if type(basis) is not BasisSet:
        return False
    from ._model_resolution import _bundled_basis_name

    return _bundled_basis_name(basis) is not None


def _require_symbol(library: Any, name: str) -> Any:
    """Do not reinterpret an installed ABI mismatch as a different basis route."""
    entry = getattr(library, name, None)
    if entry is None:
        raise RuntimeError(
            f"selected native library lacks the built-in basis protocol: {name}"
        )
    return entry


def resolve_record(library: Any, selector: str, representation: str) -> BasisSet:
    """Resolve a Calculator's name natively, then attach portable provenance.

    Missing symbols, native refusal, and pack mismatch are final. Offline
    metadata readers use the separate, library-free snapshot API.
    """
    from ._model_resolution import _named_basis_record

    resolve = _require_symbol(library, "generativeqc_builtin_basis_resolve_name_v1")
    resolve.argtypes = [ctypes.c_char_p, ctypes.c_uint64]
    resolve.restype = ctypes.c_char_p
    encoded = selector.encode("utf-8")
    canonical = resolve(encoded, len(encoded))
    if not canonical:
        raise NotImplementedError(f"bundled basis {selector!r} is unavailable")
    checksum = _require_symbol(library, "generativeqc_bundled_basis_catalog_sha256")
    checksum.argtypes = []
    checksum.restype = ctypes.c_char_p
    try:
        record = _named_basis_record(canonical.decode("ascii"), representation)
    except NotImplementedError as error:
        raise RuntimeError(
            "native builtin basis name is absent from package metadata"
        ) from error
    if canonical != record.name.encode(
        "ascii"
    ) or checksum() != record.provenance.checksum.encode("ascii"):
        raise RuntimeError(
            "native builtin basis catalog does not match package metadata"
        )
    return record


def resolve_record_if_selected(
    library: Any, selector: Any, representation: str | None
) -> BasisSet | None:
    """Resolve named built-ins natively when the selected library advertises them.

    Libraries with no built-in catalog retain the portable metadata route. A
    partial catalog or any native refusal is authoritative and is never retried
    through Python. Explicit records and local JSON paths are not selectors.
    """
    if library is None or not isinstance(selector, str) or selector.endswith(".json"):
        return None
    if not any(
        getattr(library, symbol, None) is not None
        for symbol in _CATALOG_SELECTION_SYMBOLS
    ):
        return None
    return resolve_record(library, selector, representation or "cartesian")


def create_system(
    library: Any,
    context: Any,
    basis: BasisSet,
    atoms: Any,
    charge: Any,
    multiplicity: Any,
    *,
    maximum_expansion_bytes: int = 0,
) -> ctypes.c_void_p:
    """Marshal atom metadata; native AOT expansion and existing normalization own data.

    The caller must validate consumer capabilities and catalog identity first. Pack,
    ABI, admission and physical validation errors propagate without retry. The
    byte limit excludes normalized system/provider and caller storage.
    """
    query = _require_symbol(library, "generativeqc_builtin_basis_query_v1")
    create = _require_symbol(library, "generativeqc_system_create_builtin_basis_v1")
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
    create.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(Descriptor),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    create.restype = ctypes.c_int
    system = ctypes.c_void_p()
    _native.check(
        library,
        create(context, ctypes.byref(descriptor), ctypes.byref(system)),
        context=context,
    )
    if not system.value:
        raise RuntimeError("native builtin basis creation returned no system")
    return system
