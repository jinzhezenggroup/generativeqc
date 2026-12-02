"""Method registry presentation bound to the caller's already-selected library."""

from __future__ import annotations

import ctypes
from typing import Any

from . import _generated_methods as _manifest
from . import _native
from ._api_types import MethodCapabilities


def resolve_canonical_id(library: Any, public_name: str) -> int | None:
    """Resolve exact public method names through the already-selected library.

    Python aliases and compiler-only compositions remain on their existing
    resolvers. An installed registry miss for a packaged canonical name is an
    incompatibility, not permission to retry the Python name table.
    """
    lookup = getattr(library, "generativeqc_method_from_name", None)
    if lookup is None:
        raise RuntimeError(
            "selected native library lacks the named method registry "
            "(generativeqc_method_from_name); install a matching native library"
        )
    name = public_name.lower()
    try:
        encoded_name = name.encode("ascii")
    except UnicodeEncodeError:
        return None
    expected = _manifest.METHOD_NAME_TO_ID.get(name)
    canonical = (
        expected is not None and _manifest.METHOD_ID_TO_NAME.get(expected) == name
    )
    lookup.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int32)]
    lookup.restype = ctypes.c_int
    resolved = ctypes.c_int32()
    status = lookup(encoded_name, ctypes.byref(resolved))
    if status == _native.STATUS_INVALID_ARGUMENT:
        if canonical:
            raise RuntimeError(
                "selected native method registry rejected a packaged canonical method"
            )
        return None
    _native.check(library, status)
    if expected is None or resolved.value != expected:
        raise RuntimeError(
            "selected native method registry disagrees with packaged method identity"
        )
    return resolved.value


def capabilities(library: Any, public_name: str, method_id: int) -> MethodCapabilities:
    """Query one native carrier without discovering or loading another library.

    Python still owns public aliases, explicit compiler compositions and metadata
    preflight. The selected library must resolve the expected canonical carrier
    before its capability record is accepted. A missing or failed lookup/query
    or inconsistent publication never falls back to another library, cached
    public discovery or a Python capability table.
    This backend-neutral registry view is not per-system scientific admission.
    """
    lookup = getattr(library, "generativeqc_method_from_name", None)
    if lookup is None:
        raise RuntimeError(
            "selected native library lacks the named method registry "
            "(generativeqc_method_from_name); install a matching native library"
        )
    lookup.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int32)]
    lookup.restype = ctypes.c_int
    resolved = ctypes.c_int32()
    canonical = _manifest.METHOD_ID_TO_NAME[method_id].encode("ascii")
    _native.check(library, lookup(canonical, ctypes.byref(resolved)))
    if resolved.value != method_id:
        raise RuntimeError(
            "selected native method selector disagrees with ABI metadata"
        )
    native = _native.MethodCapabilitiesDescriptor(
        ctypes.sizeof(_native.MethodCapabilitiesDescriptor), _native.ABI_VERSION
    )
    _native.check(
        library,
        library.generativeqc_method_get_capabilities(
            resolved.value, ctypes.byref(native)
        ),
    )
    families = {
        _native.METHOD_FAMILY_HARTREE_FOCK: "hartree_fock",
        _native.METHOD_FAMILY_DENSITY_FUNCTIONAL: "density_functional",
        _native.METHOD_FAMILY_COUPLED_CLUSTER: "coupled_cluster",
        _native.METHOD_FAMILY_PERTURBATION: "perturbation",
        _native.METHOD_FAMILY_SEMIEMPIRICAL: "semiempirical",
    }
    if (
        native.struct_size < ctypes.sizeof(native)
        or native.abi_version != _native.ABI_VERSION
        or native.method != method_id
        or native.family not in families
    ):
        raise RuntimeError(
            "selected native method registry returned inconsistent metadata"
        )
    properties = set()
    if native.supported_properties & _native.PROPERTY_ENERGY:
        properties.add("energy")
    if native.supported_properties & _native.PROPERTY_FORCES:
        properties.add("forces")
    return MethodCapabilities(
        method=public_name,
        family=families[native.family],
        available=bool(native.available),
        supports_batch=bool(native.supports_batch),
        supported_properties=frozenset(properties),
    )
