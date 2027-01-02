"""Presentation of complete native KS programs and their correction receipts.

This adapter performs no energy/gradient arithmetic. The native prepared KS
owner executes and combines all terms before publishing its result.
"""

from __future__ import annotations

import ctypes as ct
import json
from dataclasses import dataclass
from enum import IntEnum
from functools import lru_cache
from typing import Any

import numpy as np

from . import _generated_methods, _native


class CompositeCorrectionResult(ct.Structure):
    """Borrowed output buffers for the native complete correction receipt."""

    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("abi_version", ct.c_uint32),
        ("energy", ct.c_double),
        ("gcp_energy", ct.c_double),
        ("gradient", ct.POINTER(ct.c_double)),
        ("gradient_count", ct.c_uint64),
        ("gcp_gradient", ct.POINTER(ct.c_double)),
        ("gcp_gradient_count", ct.c_uint64),
    ]


class _CatalogBinding(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("abi_version", ct.c_uint32),
        ("identifier", ct.c_char_p),
        ("identity", ct.c_char_p),
        ("spin", ct.c_uint32),
    ]


class CorrectionRole(IntEnum):
    """Facade representation of a complete named program, not system admission."""

    NONE = 1
    DETACHED = 2
    INTRINSIC = 3
    BOUND = 4


class _CatalogBindingV2(ct.Structure):
    # The role occupies tail padding in v1 on some ABIs; ctypes inheritance
    # would place it after that padding, disagreing with the native layout.
    _fields_ = [
        *_CatalogBinding._fields_,
        ("correction_role", ct.c_uint32),
        ("facade_carrier", ct.c_int32),
    ]


class _CatalogBindingV3(ct.Structure):
    _fields_ = [
        *_CatalogBindingV2._fields_,
        ("graph_data", ct.c_void_p),
        ("graph_size", ct.c_size_t),
        ("manifest_identity", ct.c_char_p),
    ]


_NAMED_CATALOG_LOOKUP_SYMBOLS = (
    "generativeqc_ks_catalog_lookup_v3",
    "generativeqc_ks_catalog_lookup_v2",
    "generativeqc_ks_catalog_lookup_v1",
)


def _has_named_catalog_lookup(library: Any) -> bool:
    return any(
        getattr(library, name, None) is not None
        for name in _NAMED_CATALOG_LOOKUP_SYMBOLS
    )


class _ExecutionPolicyResult(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("abi_version", ct.c_uint32),
        ("xc_level", ct.c_int32),
        ("vv10_level", ct.c_int32),
        ("scf_domain", ct.c_char_p),
        ("has_nonlocal_correlation", ct.c_uint32),
    ]


class _ExecutionPolicyResultV2(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32),
        ("abi_version", ct.c_uint32),
        ("backend", ct.c_int32),
        ("xc_level", ct.c_int32),
        ("vv10_level", ct.c_int32),
        ("scf_domain", ct.c_char_p),
        ("has_nonlocal_correlation", ct.c_uint32),
    ]


@dataclass(frozen=True)
class NamedModel:
    """Backend-bound role with the separately authenticated public graph view."""

    graph: Any
    correction_role: CorrectionRole | None
    facade_carrier: str | None


@dataclass(frozen=True)
class _NamedCatalogBinding:
    """Validated identity fields published by the selected native catalog."""

    identifier: str
    identity: str
    spin: str
    correction_role: CorrectionRole | None
    facade_carrier: str | None
    graph_data: bytes | None = None
    manifest_identity: str | None = None


@dataclass(frozen=True)
class NamedExecutionPolicy:
    """Detached controls and metadata of an authenticated backend-bound program."""

    xc_level: int
    vv10_level: int
    scf_domain: str
    has_nonlocal_correlation: bool


def select_execution_policy(
    library: Any, selector: str, identity: str, options: Any
) -> NamedExecutionPolicy:
    """Read the native defaults for an authenticated named CPU model.

    The selected catalog must supply the current CPU policy query.
    Missing or rejecting queries cannot change the owner of the defaults.
    """
    query = getattr(library, "generativeqc_ks_catalog_execution_policy_v1", None)
    if query is None:
        raise RuntimeError("selected native library lacks the CPU KS execution policy")
    name, digest = selector.encode("utf-8"), identity.encode("ascii")
    grid = None if options is None else options.grid
    output = _ExecutionPolicyResult(
        ct.sizeof(_ExecutionPolicyResult), _native.ABI_VERSION, -2, -2
    )
    query.argtypes = [
        ct.c_char_p,
        ct.c_size_t,
        ct.c_char_p,
        ct.c_size_t,
        ct.c_uint32,
        ct.c_uint32,
        ct.c_uint32,
        ct.POINTER(_ExecutionPolicyResult),
    ]
    query.restype = ct.c_int
    _native.check(
        library,
        query(
            name,
            len(name),
            digest,
            len(digest),
            options is not None and options.grid_accuracy == "tight",
            0 if grid is None else grid.version,
            grid.level if grid is not None and grid.level is not None else 0,
            ct.byref(output),
        ),
    )
    if (
        output.struct_size != ct.sizeof(_ExecutionPolicyResult)
        or output.abi_version != _native.ABI_VERSION
        or (
            output.xc_level != -1 if grid is not None else not 0 <= output.xc_level <= 9
        )
        or not -1 <= output.vv10_level <= 9
        or (grid is not None and grid.version != 4 and output.vv10_level != -1)
        or output.has_nonlocal_correlation not in (0, 1)
        or (output.vv10_level >= 0 and not output.has_nonlocal_correlation)
        or not output.scf_domain
        or not output.scf_domain.isascii()
    ):
        raise RuntimeError("invalid native KS execution policy receipt")
    return NamedExecutionPolicy(
        output.xc_level,
        output.vv10_level,
        output.scf_domain.decode("ascii"),
        bool(output.has_nonlocal_correlation),
    )


def select_cuda_execution_policy(
    library: Any, selector: str, identity: str, options: Any
) -> NamedExecutionPolicy:
    """Read authenticated CUDA catalog defaults without changing v1's CPU scope.

    The selected CUDA v2 query is required for a confirmed catalog binding.
    Missing or rejecting queries cannot retry another policy source.
    """
    query = getattr(library, "generativeqc_ks_catalog_execution_policy_v2", None)
    if query is None:
        raise RuntimeError("selected native library lacks the CUDA KS execution policy")
    name, digest = selector.encode("utf-8"), identity.encode("ascii")
    grid = None if options is None else options.grid
    output = _ExecutionPolicyResultV2(
        ct.sizeof(_ExecutionPolicyResultV2), _native.ABI_VERSION, -1, -2, -2
    )
    query.argtypes = [
        ct.c_char_p,
        ct.c_size_t,
        ct.c_char_p,
        ct.c_size_t,
        ct.c_int32,
        ct.c_uint32,
        ct.c_uint32,
        ct.c_uint32,
        ct.POINTER(_ExecutionPolicyResultV2),
    ]
    query.restype = ct.c_int
    _native.check(
        library,
        query(
            name,
            len(name),
            digest,
            len(digest),
            _native.BACKEND_CUDA,
            options is not None and options.grid_accuracy == "tight",
            0 if grid is None else grid.version,
            grid.level if grid is not None and grid.level is not None else 0,
            ct.byref(output),
        ),
    )
    if (
        output.struct_size != ct.sizeof(_ExecutionPolicyResultV2)
        or output.abi_version != _native.ABI_VERSION
        or output.backend != _native.BACKEND_CUDA
        or (
            output.xc_level != -1 if grid is not None else not 0 <= output.xc_level <= 9
        )
        or not -1 <= output.vv10_level <= 9
        or (grid is not None and grid.version != 4 and output.vv10_level != -1)
        or output.has_nonlocal_correlation not in (0, 1)
        or (output.vv10_level >= 0 and not output.has_nonlocal_correlation)
        or not output.scf_domain
        or not output.scf_domain.isascii()
    ):
        raise RuntimeError("invalid native KS execution policy receipt")
    return NamedExecutionPolicy(
        output.xc_level,
        output.vv10_level,
        output.scf_domain.decode("ascii"),
        bool(output.has_nonlocal_correlation),
    )


def registry_carrier(library: Any, selector: str) -> int | None:
    """Query a named KS carrier without constructing a MethodIR."""
    name = selector.encode("utf-8")
    if not name or len(name) > 256 or b"\0" in name:
        return None
    query = getattr(library, "generativeqc_ks_catalog_registry_carrier_v1", None)
    if query is None:
        raise RuntimeError(
            "selected native library lacks the named KS registry projection; "
            "install a matching native library"
        )
    query.argtypes = [ct.c_char_p, ct.c_size_t, ct.POINTER(ct.c_int32)]
    query.restype = ct.c_int
    carrier = ct.c_int32()
    _native.check(library, query(name, len(name), ct.byref(carrier)))
    if carrier.value == 0:
        return None
    if carrier.value not in _generated_methods.NATIVE_DFT_METHOD_IDS:
        raise RuntimeError("selected native KS registry returned an invalid carrier")
    return carrier.value


def _lookup_named_catalog_binding(
    library: Any, selector: str, backend: int, *, with_graph: bool = False
) -> _NamedCatalogBinding | None:
    if with_graph:
        query = getattr(library, "generativeqc_ks_catalog_lookup_v3", None)
        binding_type = _CatalogBindingV3
        if query is None:
            raise RuntimeError(
                "selected native library lacks generativeqc_ks_catalog_lookup_v3"
            )
    else:
        # Identity-only APIs remain valid without decoding a compiler graph.
        query = getattr(library, "generativeqc_ks_catalog_lookup_v2", None)
        binding_type = _CatalogBindingV2
        if query is None:
            query = getattr(library, "generativeqc_ks_catalog_lookup_v1", None)
            binding_type = _CatalogBinding
        if query is None:
            query = getattr(library, "generativeqc_ks_catalog_lookup_v3", None)
            binding_type = _CatalogBindingV3
        if query is None:
            raise RuntimeError("selected native library lacks the KS catalog lookup")
    name = selector.encode("utf-8")
    if not name or len(name) > 256 or b"\0" in name:
        return None
    binding = binding_type(ct.sizeof(binding_type), _native.ABI_VERSION)
    query.argtypes = [ct.c_char_p, ct.c_size_t, ct.c_int32, ct.POINTER(binding_type)]
    query.restype = ct.c_int
    _native.check(library, query(name, len(name), backend, ct.byref(binding)))
    if (
        binding.struct_size != ct.sizeof(binding_type)
        or binding.abi_version != _native.ABI_VERSION
    ):
        raise RuntimeError("invalid native KS catalog binding ABI")
    role = getattr(binding, "correction_role", None)
    carrier_id = getattr(binding, "facade_carrier", 0)
    graph_pointer = getattr(binding, "graph_data", None)
    graph_size = getattr(binding, "graph_size", 0)
    manifest_digest = getattr(binding, "manifest_identity", None)
    if (
        binding.identifier is None
        and binding.identity is None
        and binding.spin == 0
        and role in (None, 0)
        and not carrier_id
    ):
        if graph_pointer or graph_size or manifest_digest is not None:
            raise RuntimeError("native KS catalog miss carries graph data")
        return None
    if (
        binding.identifier is None
        or binding.identity is None
        or binding.spin not in (1, 2)
    ):
        raise RuntimeError("incomplete native KS catalog binding")
    try:
        identifier = binding.identifier.decode("utf-8")
        identity = binding.identity.decode("ascii")
    except UnicodeDecodeError as error:
        raise RuntimeError("invalid native KS catalog identity encoding") from error
    if role is not None:
        try:
            role = CorrectionRole(role)
        except ValueError as error:
            raise RuntimeError("invalid native KS catalog correction role") from error
    facade_carrier = None
    if carrier_id:
        if carrier_id not in _generated_methods.NATIVE_DFT_METHOD_IDS:
            raise RuntimeError("invalid native KS facade carrier")
        facade_carrier = _generated_methods.METHOD_ID_TO_NAME[carrier_id]
        if facade_carrier.endswith("-uks") != (binding.spin == 2):
            raise RuntimeError("native KS facade carrier disagrees with spin")
    if (role is CorrectionRole.INTRINSIC) != (facade_carrier == "pbe-d4-rks"):
        raise RuntimeError("native KS catalog correction role disagrees with carrier")
    graph_data = manifest_identity = None
    if binding_type is _CatalogBindingV3:
        from generativeqc_compiler.method.named_ks_graph import MAX_NAMED_KS_GRAPH_BYTES

        if (
            not graph_pointer
            or not 0 < graph_size <= MAX_NAMED_KS_GRAPH_BYTES
            or not manifest_digest
            or len(manifest_digest) != 64
            or not manifest_digest.isascii()
        ):
            raise RuntimeError("incomplete native KS catalog graph receipt")
        graph_data = ct.string_at(graph_pointer, graph_size)
        manifest_identity = manifest_digest.decode("ascii")
    return _NamedCatalogBinding(
        identifier,
        identity,
        "unpolarized" if binding.spin == 1 else "polarized",
        role,
        facade_carrier,
        graph_data,
        manifest_identity,
    )


def native_named_model_identity(
    library: Any, selector: str, backend: int
) -> str | None:
    """Read the selected native identity, with no Python reconstruction."""
    binding = _lookup_named_catalog_binding(library, selector, backend)
    if binding is None:
        raise NotImplementedError(
            f"selected native KS catalog does not contain {selector!r}"
        )
    return binding.identity


def matches_catalog_method(
    library: Any, graph: Any, selector: str, backend: int, *, legacy_identifier: str
) -> bool:
    """Match a prepared capability by exact graph, not by its facade label."""
    if library is None:
        from generativeqc_compiler.method import resolve_method

        return (
            graph.identity
            == resolve_method(legacy_identifier, spin=graph.spin).identity
        )
    binding = _lookup_named_catalog_binding(library, selector, backend)
    return binding is not None and (
        binding.spin == graph.spin and binding.identity == graph.identity
    )


def matches_bound_catalog_manifest(
    library: Any, graph: Any, selector: str, backend: int, *, legacy_identifier: str
) -> bool:
    """Match a basis-bound correction by its full catalog provenance, not only science."""
    if library is None:
        from generativeqc_compiler.method import resolve_method

        return (
            graph.manifest_identity
            == resolve_method(legacy_identifier, spin=graph.spin).manifest_identity
        )
    binding = _lookup_named_catalog_binding(library, selector, backend, with_graph=True)
    return (
        binding is not None
        and binding.correction_role is CorrectionRole.BOUND
        and binding.identifier == graph.identifier
        and binding.spin == graph.spin
        and binding.identity == graph.identity
        and binding.manifest_identity == graph.manifest_identity
    )


@lru_cache(maxsize=256)
def _resolve_authenticated_catalog_graph(
    identifier: str,
    spin: str,
    identity: str,
    graph_data: bytes | None,
    manifest_identity: str | None,
) -> Any:
    """Cache only verified complete native graph receipts."""
    if graph_data is None or manifest_identity is None:
        raise RuntimeError("native KS catalog lacks its complete graph receipt")
    from generativeqc_compiler.method.named_ks_graph import decode_named_ks_graph

    try:
        graph = decode_named_ks_graph(graph_data, identifier=identifier, spin=spin)
    except (TypeError, ValueError, ArithmeticError, RecursionError) as error:
        raise RuntimeError("invalid native KS catalog graph receipt") from error
    if graph.manifest_identity != manifest_identity:
        raise RuntimeError("native KS catalog manifest identity disagrees with graph")
    if graph.identity != identity:
        raise RuntimeError("native KS catalog identity disagrees with Python metadata")
    return graph


def resolve_named_model(library: Any, selector: str, backend: int) -> NamedModel | None:
    """Use native name/role selection and authenticate the public graph view.

    A successful catalog miss leaves explicit compiler models available.
    Missing v3, native errors and malformed receipts never retry an older ABI.
    """
    binding = _lookup_named_catalog_binding(library, selector, backend, with_graph=True)
    if binding is None:
        return None
    graph = _resolve_authenticated_catalog_graph(
        binding.identifier,
        binding.spin,
        binding.identity,
        binding.graph_data,
        binding.manifest_identity,
    )
    return NamedModel(graph, binding.correction_role, binding.facade_carrier)


def select_named_program(library: Any, graph: Any, backend: int) -> bytes | None:
    """Discover an exact full graph; missing symbols/catalog entries retain compatibility."""
    query = getattr(library, "generativeqc_ks_catalog_name_v1", None)
    if query is None or not hasattr(library, "generativeqc_batch_prepare_named_ks_v1"):
        return None
    query.argtypes = [ct.c_char_p, ct.c_int32, ct.POINTER(ct.c_char_p)]
    query.restype = ct.c_int
    selected = ct.c_char_p()
    _native.check(
        library, query(graph.identity.encode("ascii"), backend, ct.byref(selected))
    )
    return selected.value


_DIRECT_CPU_FULL_RANGE_HYBRID_PROGRAMS = frozenset(
    (
        b"libxc:pbe0",
        b"libxc-uks:pbe0",
        b"pbe0-rks",
        b"pbe0-uks",
        b"b3lyp-rks",
        b"b3lyp-uks",
        b"libxc:m06-2x",
        b"libxc-uks:m06-2x",
        b"m06-2x-rks",
        b"m06-2x-uks",
        b"libxc:mn15",
        b"libxc-uks:mn15",
        b"mn15-rks",
        b"mn15-uks",
    )
)

_DIRECT_CPU_D3_PROGRAMS = frozenset(
    (
        b"libxc:pbe-d3(bj)",
        b"libxc-uks:pbe-d3(bj)",
        b"pbe-d3(bj)-rks",
        b"pbe-d3(bj)-uks",
        b"libxc:pbe-d3(0)",
        b"libxc-uks:pbe-d3(0)",
        b"pbe-d3(0)-rks",
        b"pbe-d3(0)-uks",
        b"libxc:pbe0-d3(bj)",
        b"libxc-uks:pbe0-d3(bj)",
        b"pbe0-d3(bj)-rks",
        b"pbe0-d3(bj)-uks",
        b"b3lyp-d3(bj)-rks",
        b"b3lyp-d3(bj)-uks",
    )
)

_DIRECT_CPU_PACKED_D4_PROGRAMS = frozenset(
    (
        b"libxc:pbe-d4(bj-eeq-atm)",
        b"libxc-uks:pbe-d4(bj-eeq-atm)",
        b"pbe-d4(bj-eeq-atm)-rks",
        b"pbe-d4(bj-eeq-atm)-uks",
    )
)

_DIRECT_CPU_HYBRID_D4_PROGRAMS = frozenset(
    (
        b"libxc:pbe0-d4(bj-eeq-atm)",
        b"libxc-uks:pbe0-d4(bj-eeq-atm)",
        b"pbe0-d4(bj-eeq-atm)-rks",
        b"pbe0-d4(bj-eeq-atm)-uks",
        b"b3lyp-d4(bj-eeq-atm)-rks",
        b"b3lyp-d4(bj-eeq-atm)-uks",
    )
)

_DIRECT_CPU_META_GGA_D4_PROGRAMS = frozenset(
    (
        b"libxc:r2scan-d4(bj-eeq-atm)",
        b"libxc-uks:r2scan-d4(bj-eeq-atm)",
        b"r2scan-d4(bj-eeq-atm)-rks",
        b"r2scan-d4(bj-eeq-atm)-uks",
    )
)


def direct_cpu_d3_program(library: Any, graph: Any) -> bytes | None:
    """Identify a complete native D3 correction with a qualified Direct envelope."""
    if graph is None:
        return None
    program = select_named_program(library, graph, _native.BACKEND_CPU_REFERENCE)
    return program if program in _DIRECT_CPU_D3_PROGRAMS else None


def direct_cpu_d4_program(library: Any, graph: Any) -> bytes | None:
    """Identify a complete native correction with a qualified Direct envelope."""
    if graph is None:
        return None
    program = select_named_program(library, graph, _native.BACKEND_CPU_REFERENCE)
    return (
        program
        if program
        in (
            _DIRECT_CPU_PACKED_D4_PROGRAMS
            | _DIRECT_CPU_HYBRID_D4_PROGRAMS
            | _DIRECT_CPU_META_GGA_D4_PROGRAMS
        )
        else None
    )


def direct_cpu_host_program(library: Any, graph: Any) -> bytes | None:
    """Identify a named Direct CPU KS graph admitted by CpuKsDirectHostAdmission."""
    if graph is None:
        return None
    program = select_named_program(library, graph, _native.BACKEND_CPU_REFERENCE)
    if program is None:
        return None
    if (
        select_cpu_df_energy_program(library, graph) is not None
        or program in _DIRECT_CPU_FULL_RANGE_HYBRID_PROGRAMS
        or program in _DIRECT_CPU_D3_PROGRAMS
        or program in _DIRECT_CPU_PACKED_D4_PROGRAMS
        or program in _DIRECT_CPU_HYBRID_D4_PROGRAMS
        or program in _DIRECT_CPU_META_GGA_D4_PROGRAMS
    ):
        return program
    return None


def select_cpu_df_energy_program(library: Any, graph: Any) -> bytes | None:
    """Ask the shared CLI/native catalog which exact graph admits CPU DF sizing."""
    query = getattr(library, "generativeqc_ks_cpu_df_energy_program_v1", None)
    if query is None or not hasattr(library, "generativeqc_batch_prepare_named_ks_v1"):
        return None
    query.argtypes = [ct.c_char_p, ct.POINTER(ct.c_char_p)]
    query.restype = ct.c_int
    selected = ct.c_char_p()
    _native.check(library, query(graph.identity.encode("ascii"), ct.byref(selected)))
    return selected.value


def select_cpu_df_jk_program(library: Any, graph: Any) -> bytes | None:
    """Ask the shared native catalog which exact hybrid graph admits CPU DF-JK sizing."""
    query = getattr(library, "generativeqc_ks_cpu_df_jk_program_v1", None)
    if query is None or not hasattr(library, "generativeqc_batch_prepare_named_ks_v1"):
        return None
    query.argtypes = [ct.c_char_p, ct.POINTER(ct.c_char_p)]
    query.restype = ct.c_int
    selected = ct.c_char_p()
    _native.check(library, query(graph.identity.encode("ascii"), ct.byref(selected)))
    return selected.value


def cuda_r2scan3c_resource_graph(graph: Any, backend: str) -> bool:
    """Match the native composite identity rather than a descriptive label."""
    from generativeqc_compiler.method import resolve_method

    return (
        backend == "cuda"
        and graph.identifier == "R2SCAN-3c"
        and graph.identity == resolve_method("R2SCAN-3c", spin=graph.spin).identity
    )


def cuda_gqc_rxn3c_resource_graph(graph: Any, backend: str) -> bool:
    """Match the canonical GQC-Rxn-3c CUDA composite identity."""
    from generativeqc_compiler.method import resolve_method

    return (
        backend == "cuda"
        and graph.identifier == "GQC-RXN-3C"
        and graph.identity == resolve_method("GQC-RXN-3C", spin=graph.spin).identity
    )


def cpu_r2scan3c_host_program(library: Any, graph: Any) -> bytes | None:
    """Select CPU 3c only from the exact native bound catalog manifest.

    CPU resource accounting needs both the meta-GGA AO-cache control and
    the composed D4/gCP inventory. Older identity-only catalog ABIs cannot
    authenticate the basis provenance required by this prepared owner.
    """
    if (
        graph is None
        or graph.identifier != "R2SCAN-3c"
        or graph.basis is None
        or getattr(library, "generativeqc_ks_catalog_lookup_v3", None) is None
        or not all(
            hasattr(library, symbol)
            for symbol in (
                "generativeqc_ks_catalog_name_v1",
                "generativeqc_batch_prepare_named_ks_v1",
                "generativeqc_resource_ks_cpu_fleet_v2",
                "generativeqc_resource_ks_r2scan3c_v1",
            )
        )
    ):
        return None
    selector = "r2scan-3c-uks" if graph.spin == "polarized" else "r2scan-3c-rks"
    if not matches_bound_catalog_manifest(
        library,
        graph,
        selector,
        _native.BACKEND_CPU_REFERENCE,
        legacy_identifier="R2SCAN-3c",
    ):
        return None
    return select_named_program(library, graph, _native.BACKEND_CPU_REFERENCE)


def has_d4_correction(graph: Any) -> bool:
    """Identify D4 on a resolved graph, independently of its carrier name."""
    from generativeqc_compiler.method import D4Spec, DispersionCorrectionPrimitive

    return graph is not None and any(
        isinstance(node, DispersionCorrectionPrimitive)
        and isinstance(node.specification, D4Spec)
        for node in graph.primitives
    )


def select_resource_program(calculator: Any, electronic_request: Any) -> bytes | None:
    """Select a complete program only with matching correction capacity ownership.

    Missing additive resource support retains the standalone compatibility
    owner. After positive selection, query/preparation errors are authoritative.
    This does not extend the global planner's electronic or correction domains.
    CUDA force plans need the native stationary receipt; compatibility forces
    would otherwise need a second correction owner. A CUDA named energy-only
    plan cannot be promoted to forces on the prepared owner.
    """
    from generativeqc_compiler.method import (
        D3Spec,
        D4Spec,
        DispersionCorrectionPrimitive,
        GeometricCounterpoisePrimitive,
    )

    graph = calculator._resource_dispersion_graph()
    if graph is None:
        from .resources_ks import native_dense_force_request

        if calculator._cpu_packed_eri_maximum_bytes or native_dense_force_request(
            electronic_request
        ):
            return select_named_program(
                calculator._library, calculator.method_ir, _native.BACKEND_CPU_REFERENCE
            )
        return None
    composite = any(
        isinstance(node, GeometricCounterpoisePrimitive) for node in graph.primitives
    )
    library = calculator._library
    if composite:
        if calculator._device_name == "cuda":
            if not (
                cuda_r2scan3c_resource_graph(graph, "cuda")
                and getattr(calculator, "_cuda_r2scan_stationary", False)
                and hasattr(library, "generativeqc_resource_ks_r2scan3c_v1")
            ):
                return None
        elif calculator._device_name == "cpu":
            cpu_binding = calculator._cpu_r2scan3c_catalog_binding()
            if cpu_binding is None:
                return None
            from .resources_ks import native_cpu_df_program

            controls = json.loads(electronic_request.identity.schedule)
            if calculator._density_fitting_mode == _native.DENSITY_FITTING_NONE:
                selector = controls.get("cpu_direct_3c_named_program")
                manifest = controls.get("cpu_direct_3c_catalog_manifest_identity")
            else:
                program = native_cpu_df_program(electronic_request)
                selector = None if program is None else program.decode("ascii")
                manifest = controls.get("cpu_df_catalog_manifest_identity")
            if selector != cpu_binding[0].decode("ascii") or manifest != cpu_binding[1]:
                return None
        else:
            return None
    corrections = [
        node.specification
        for node in graph.primitives
        if isinstance(node, DispersionCorrectionPrimitive)
    ]
    if len(corrections) != 1 or not isinstance(corrections[0], (D3Spec, D4Spec)):
        return None
    family = "d4" if isinstance(corrections[0], D4Spec) else "d3"
    energy_only = electronic_request.identity.observables == ("energy",)
    if (
        calculator._precision_mode != _native.PRECISION_FP64
        or (
            not composite
            and not hasattr(library, f"generativeqc_ks_{family}_resource_query_v1")
        )
        or (
            calculator._device_name == "cuda"
            and (
                not hasattr(
                    library,
                    "generativeqc_batch_prepare_named_ks_with_device_resources_v1",
                )
                or not electronic_request.candidates
                or (
                    not energy_only
                    and any(
                        "cuda_stationary_cache" not in dict(candidate.decisions)
                        for candidate in electronic_request.candidates
                    )
                )
            )
        )
    ):
        return None
    return select_named_program(
        library,
        graph,
        _native.BACKEND_CUDA
        if calculator._device_name == "cuda"
        else _native.BACKEND_CPU_REFERENCE,
    )


def create_named_system(
    library: Any,
    context: Any,
    atoms: Any,
    charge: int,
    multiplicity: int,
    name: bytes,
    graph: Any,
) -> Any:
    """Let the native catalog materialize the method's defining orbital template.

    Callers validate scalar widths and the exact offline basis snapshot first.
    A selected native refusal propagates without retrying Python expansion.
    """
    atom_array = (_native.AtomDescriptor * len(atoms))(
        *(_native.AtomDescriptor(atom.atomic_number, *atom.position) for atom in atoms)
    )
    descriptor = _native.SystemDescriptor(
        ct.sizeof(_native.SystemDescriptor),
        _native.ABI_VERSION,
        atom_array,
        len(atoms),
        None,
        0,
        None,
        0,
        charge,
        multiplicity,
        _native.BASIS_SPHERICAL,
    )
    named = _native.NamedKsDescriptor(
        ct.sizeof(_native.NamedKsDescriptor),
        _native.ABI_VERSION,
        name,
        graph.identity.encode("ascii"),
        0,
        0,
    )
    create = library.generativeqc_system_create_named_ks_v1
    create.argtypes = [
        ct.c_void_p,
        ct.POINTER(_native.SystemDescriptor),
        ct.POINTER(_native.NamedKsDescriptor),
        ct.POINTER(ct.c_void_p),
    ]
    create.restype = ct.c_int
    system = ct.c_void_p()
    _native.check(
        library,
        create(context, ct.byref(descriptor), ct.byref(named), ct.byref(system)),
        context=context,
    )
    return system


def prepare_named_batch(
    library: Any,
    context: Any,
    systems: Any,
    count: int,
    method: Any,
    flags: int,
    output: Any,
    name: bytes,
    graph: Any,
    maximum_bytes: int,
    resources: Any = None,
    *,
    cpu_packed_eri_maximum_bytes: int = 0,
    cold_rks_fock: _native.RksColdFockOptions | None = None,
    cpu_df_host_budget: tuple[int, int] | None = None,
    host_resources: Any = None,
    host_hessian_budget: tuple[int, int] | None = None,
    cpu_direct_host_budget: tuple[int, int] | None = None,
) -> int:
    """Pass controls plus a pinned full identity to the selected library."""
    if cpu_direct_host_budget is not None:
        if (
            host_resources is None
            or resources is not None
            or cold_rks_fock is not None
            or cpu_df_host_budget is not None
            or host_hessian_budget is not None
        ):
            raise ValueError("incompatible named Direct CPU KS host admission controls")
        prepare = getattr(
            library,
            "generativeqc_batch_prepare_named_ks_with_direct_host_resources_v1",
            None,
        )
        if prepare is None:
            raise NotImplementedError(
                "native Direct CPU KS shared host preparation is unavailable"
            )
    elif host_hessian_budget is not None:
        if (
            host_resources is None
            or resources is not None
            or cold_rks_fock is not None
            or cpu_df_host_budget is not None
        ):
            raise ValueError("incompatible named CPU Hessian host admission controls")
        prepare = getattr(
            library,
            "generativeqc_batch_prepare_named_ks_with_host_hessian_resources_v1",
            None,
        )
        if prepare is None:
            raise NotImplementedError(
                "native shared host Hessian preparation is unavailable"
            )
    elif cold_rks_fock is not None:
        if resources is not None:
            raise NotImplementedError(
                "cold RKS Fock damping does not support device resources"
            )
        prepare = getattr(
            library, "generativeqc_batch_prepare_named_ks_cold_rks_v1", None
        )
        if prepare is None:
            raise NotImplementedError("native cold RKS Fock damping is unavailable")
    elif resources is not None:
        prepare = library.generativeqc_batch_prepare_named_ks_with_device_resources_v1
    else:
        prepare = library.generativeqc_batch_prepare_named_ks_v1
    prepare.argtypes = [
        ct.c_void_p,
        ct.POINTER(ct.c_void_p),
        ct.c_uint32,
        ct.POINTER(_native.MethodDescriptor),
        ct.POINTER(_native.NamedKsDescriptor),
    ]
    if cold_rks_fock is not None:
        prepare.argtypes += [ct.POINTER(_native.RksColdFockOptions)]
    prepare.argtypes += [ct.c_uint32]
    if resources is not None:
        prepare.argtypes += [ct.c_void_p]
    if host_hessian_budget is not None:
        prepare.argtypes += [ct.c_void_p, ct.c_uint64, ct.c_uint64]
    if cpu_direct_host_budget is not None:
        prepare.argtypes += [ct.c_void_p, ct.c_uint64, ct.c_uint32]
    prepare.argtypes += [ct.POINTER(ct.c_void_p)]
    prepare.restype = ct.c_int
    named = _native.NamedKsDescriptor(
        ct.sizeof(_native.NamedKsDescriptor),
        _native.ABI_VERSION,
        name,
        graph.identity.encode("ascii"),
        maximum_bytes,
        cpu_packed_eri_maximum_bytes,
    )
    if cpu_df_host_budget is not None:
        named.struct_size = ct.sizeof(_native.NamedKsCpuDfHostDescriptor)
        extended = _native.NamedKsCpuDfHostDescriptor(named, *cpu_df_host_budget, 0)
        named = extended.base
        if host_resources is not None:
            named.struct_size = ct.sizeof(_native.NamedKsSharedHostDescriptor)
            shared = _native.NamedKsSharedHostDescriptor(extended, host_resources)
            named = shared.base.base
    # The complete catalog graph owns its spin. PBE here is only the existing
    # ABI transport carrier, including when the public alias is legacy PBE-D4.
    method.method = (
        _native.METHOD_PBE_RKS
        if graph.spin == "unpolarized"
        else _native.METHOD_PBE_UKS
    )
    arguments = [context, systems, count, ct.byref(method), ct.byref(named)]
    if cold_rks_fock is not None:
        arguments.append(ct.byref(cold_rks_fock))
    arguments.append(flags)
    if resources is not None:
        arguments.append(resources)
    if host_hessian_budget is not None:
        arguments.extend((host_resources, *host_hessian_budget))
    if cpu_direct_host_budget is not None:
        arguments.extend((host_resources, *cpu_direct_host_budget))
    return prepare(*arguments, output)


class NativeKsDispersion:
    """Borrow correction receipts from a live KS batch; owns no numerical plan."""

    def __init__(self, batch: Any, graph: Any) -> None:
        from generativeqc_compiler.method import (
            ChgSpec,
            D4Spec,
            DispersionCorrectionPrimitive,
            GeometricCounterpoisePrimitive,
        )

        self.batch, self.graph = batch, graph
        self.spec = next(
            node.specification
            for node in graph.primitives
            if isinstance(node, DispersionCorrectionPrimitive)
        )
        self.d4 = isinstance(self.spec, D4Spec)
        self.chg = isinstance(self.spec, ChgSpec)
        self.gcp = next(
            (
                node
                for node in graph.primitives
                if isinstance(node, GeometricCounterpoisePrimitive)
            ),
            None,
        )
        self.library = batch._library

    def _identity(self, suffix: str) -> str:
        family = "d4" if self.d4 else "d3"
        query = getattr(self.library, f"generativeqc_{family}_{suffix}")
        query.argtypes, query.restype = [], ct.c_char_p
        value = query()
        if not value:
            raise RuntimeError("native dispersion identity is unavailable")
        return value.decode("ascii")

    def compatibility_owner(self) -> Any:
        """Retain the established correction route for unqualified electronic forces.

        Only those force consumers still assemble outside the native endpoint;
        their correction energy must never be added to the already complete energy.
        """
        from .dispersion import (
            D3CorrectionBatch,
            D4CorrectionBatch,
            R2SCAN3CCorrectionBatch,
        )

        if self.chg:
            raise NotImplementedError(
                "CHG forces require the prepared native ωB97X-D owner"
            )

        systems = []
        for index, atoms in enumerate(self.batch._systems):
            item = (
                self.batch._atomic_numbers[index],
                [atom.position for atom in atoms],
            )
            systems.append((*item, self.batch._charges[index]) if self.d4 else item)
        calculator = self.batch._calculator
        owner = (
            R2SCAN3CCorrectionBatch
            if self.gcp
            else D4CorrectionBatch
            if self.d4
            else D3CorrectionBatch
        )
        return owner(
            self.graph,
            systems,
            device=calculator._device_name,
            device_id=calculator._device_id,
            maximum_bytes=calculator._dispersion_memory_budget_bytes,
        )

    def result(self, index: int, gradients: bool) -> Any:
        """Copy published correction data; failed/rejected items have no receipt."""
        from .dispersion import (
            ChgCorrectionResult,
            D3CorrectionResult,
            D4CorrectionResult,
        )

        atoms = self.batch._atom_counts[index]
        gradient = np.empty((atoms, 3), dtype=np.float64) if gradients else None
        charges = np.empty(atoms, dtype=np.float64) if self.d4 else None
        pointer = ct.POINTER(ct.c_double)
        native = _native.D4BatchItemResultDescriptor(
            struct_size=ct.sizeof(_native.D4BatchItemResultDescriptor),
            abi_version=_native.ABI_VERSION,
            gradient=gradient.ctypes.data_as(pointer) if gradient is not None else None,
            gradient_count=3 * atoms if gradients else 0,
            charges=charges.ctypes.data_as(pointer) if charges is not None else None,
            charge_count=atoms if self.d4 else 0,
        )
        query = self.library.generativeqc_ks_batch_dispersion_result_v1
        query.argtypes = [ct.c_void_p, ct.c_uint32, ct.POINTER(type(native))]
        query.restype = ct.c_int
        _native.check(
            self.library,
            query(self.batch._batch, index, ct.byref(native)),
            context=self.batch._context,
        )
        backend = self.batch._calculator._device_name
        if self.d4:
            result = D4CorrectionResult(
                0,
                native.energy,
                native.two_body_energy,
                native.atm_energy,
                gradient,
                charges,
                backend,
                "success",
            )
            return (
                self._composite_result(index, gradients, result) if self.gcp else result
            )
        query = self.library.generativeqc_ks_batch_dispersion_variant_v1
        query.argtypes, query.restype = [ct.c_void_p, ct.c_uint32], ct.c_char_p
        variant = query(self.batch._batch, index)
        if not variant:
            raise RuntimeError(
                "native pair dispersion receipt omitted its variant identity"
            )
        if self.chg:
            return ChgCorrectionResult(
                native.status,
                native.energy,
                gradient,
                backend,
                variant.decode("ascii"),
                "success",
            )
        return D3CorrectionResult(
            0,
            native.energy,
            gradient,
            backend,
            "success",
            self.spec.identity,
            variant.decode("ascii"),
            self._identity("provider_identity"),
            self._identity("scheduler_identity"),
        )

    def _gcp_identities(self) -> tuple[str, str]:
        """Present component provenance without constructing a correction owner."""
        from generative_compiler.common.provenance import canonical_hash

        query = self.library.generativeqc_r2scan3c_gcp_provider_identity
        query.argtypes, query.restype = [], ct.c_char_p
        provider = query().decode("ascii")
        if self.batch._calculator._device_name == "cuda":
            provider = "r2scan3c-gcp-cuda-v1"
        return provider, canonical_hash(self.gcp.semantic_payload())

    def _composite_result(self, index: int, gradients: bool, d4: Any) -> Any:
        """Copy the already combined result and gCP term, with no Python arithmetic."""
        from .dispersion import GCPCorrectionResult, R2SCAN3CCorrectionResult

        atoms = self.batch._atom_counts[index]
        total = np.empty((atoms, 3)) if gradients else None
        gcp = np.empty((atoms, 3)) if gradients else None
        pointer = ct.POINTER(ct.c_double)
        output = CompositeCorrectionResult(
            ct.sizeof(CompositeCorrectionResult),
            _native.ABI_VERSION,
            0,
            0,
            total.ctypes.data_as(pointer) if gradients else None,
            3 * atoms if gradients else 0,
            gcp.ctypes.data_as(pointer) if gradients else None,
            3 * atoms if gradients else 0,
        )
        query = self.library.generativeqc_ks_batch_composite_correction_result_v1
        query.argtypes, query.restype = (
            [ct.c_void_p, ct.c_uint32, ct.POINTER(type(output))],
            ct.c_int,
        )
        _native.check(
            self.library,
            query(self.batch._batch, index, ct.byref(output)),
            context=self.batch._context,
        )
        component = GCPCorrectionResult(
            0,
            output.gcp_energy,
            gcp,
            self.batch._calculator._device_name,
            "success",
            *self._gcp_identities(),
        )
        return R2SCAN3CCorrectionResult(
            0,
            output.energy,
            total,
            self.batch._calculator._device_name,
            "success",
            d4,
            component,
        )

    def diagnostic(self) -> Any:
        """Aggregate current per-system owners, including duplicated retained tables.

        Native KS rebuilds an owner on geometry change; these counters describe
        those current owners, not retired correction plans.
        """
        from generative_compiler.common.provenance import canonical_hash

        from .dispersion import D3RuntimeDiagnostic, D4RuntimeDiagnostic

        if self.chg:
            # The inline CHG pair loop owns no retained resources or scheduler.
            return None

        family = "d4" if self.d4 else "d3"
        descriptor = (
            _native.D4RuntimeDiagnostic if self.d4 else _native.D3RuntimeDiagnostic
        )
        query = getattr(self.library, f"generativeqc_ks_batch_{family}_diagnostic_v1")
        query.argtypes, query.restype = (
            [ct.c_void_p, ct.c_uint32, ct.POINTER(descriptor)],
            ct.c_int,
        )
        records = []
        for index in range(len(self.batch._systems)):
            record = descriptor(ct.sizeof(descriptor), _native.ABI_VERSION)
            _native.check(
                self.library,
                query(self.batch._batch, index, ct.byref(record)),
                context=self.batch._context,
            )
            records.append(record)
        summed = (
            "plan_host_bytes",
            "execution_host_bytes",
            "device_bytes",
            "table_bytes",
            "workspace_bytes",
            "maximum_bytes",
            "total_atoms",
            "system_count",
        )
        values = {name: sum(getattr(item, name) for item in records) for name in summed}
        values.update(
            backend=self.batch._calculator._device_name,
            maximum_atoms=max(item.maximum_atoms for item in records),
            method_ir_identity=self.graph.identity,
            correction_identity=self.spec.identity,
            table_sha256=self._identity("table_sha256"),
            provider_identity=self._identity("provider_identity"),
            scheduler_identity=self._identity("scheduler_identity"),
        )
        if not self.d4:
            variant = (
                "d3.zero-two-body"
                if self.spec.damping == "zero"
                else "d3.bj-atm"
                if self.spec.s9
                else "d3.bj-two-body"
            )
            return D3RuntimeDiagnostic(
                **values,
                radii_sha256=self._identity("radii_sha256"),
                variant_identity=variant,
            )
        counters = (
            "worker_blocks",
            "workspace_slots",
            "execution_count",
            "unchanged_geometry_replays",
            "changed_geometry_replays",
            "coordinate_h2d_bytes",
            "kernel_launches",
        )
        values.update(
            {name: sum(getattr(item, name) for item in records) for name in counters}
        )
        values.update(
            profile=self.spec.profile,
            atm_enabled=bool(self.spec.s9),
            charge_parameter_sha256=self._identity("charge_parameter_sha256"),
            derivative_identity=self._identity("derivative_identity"),
        )
        values["cache_identity"] = canonical_hash(
            {
                "provider": values["provider_identity"],
                "scheduler": values["scheduler_identity"],
                "method_ir": self.graph.identity,
                "correction": self.spec.identity,
                "table_sha256": values["table_sha256"],
                "charge_parameter_sha256": values["charge_parameter_sha256"],
                "derivative": values["derivative_identity"],
            }
        )
        result = D4RuntimeDiagnostic(
            **values,
            peak_host_bytes=values["plan_host_bytes"] + values["execution_host_bytes"],
            peak_device_bytes=values["device_bytes"],
        )
        if self.gcp:
            from .dispersion import R2SCAN3CRuntimeDiagnostic

            return R2SCAN3CRuntimeDiagnostic(
                self.graph.identity,
                result,
                self.batch._calculator._device_name,
                *self._gcp_identities(),
            )
        return result
