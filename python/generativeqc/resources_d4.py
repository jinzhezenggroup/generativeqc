"""Present native D4 correction capacity without owning a sizing formula.

Global D4 plans require the complete named KS owner and its additive inventory
protocol. An older library remains usable for ordinary D4 execution, but cannot
claim global D4 capacity. CUDA r2SCAN-3c additionally requires the native gCP
layout query for the retained composite owner.
"""

from __future__ import annotations

import ctypes as ct
import json
from dataclasses import replace
from typing import Any

from generativeqc_compiler.common.resources import (
    ResourceCandidate,
    ResourceEstimate,
    ResourceIdentity,
    ResourceRequest,
    checked_bytes,
)
from generativeqc_compiler.method import (
    D4Spec,
    DispersionCorrectionPrimitive,
    GeometricCounterpoisePrimitive,
    MethodIR,
)

from . import _native
from ._named_ks import cpu_r2scan3c_host_program, cuda_r2scan3c_resource_graph

_KEYS = (
    "plan_host_bytes",
    "execution_host_bytes",
    "device_bytes",
    "table_bytes",
    "workspace_bytes",
)


def cpu_native_only_request(request: ResourceRequest) -> bool:
    """A complete Direct KS quote has no standalone correction peer."""
    return (
        request.name in ("d3", "d4")
        and request.identity.backend == "cpu"
        and json.loads(request.identity.schedule).get("cpu_force_peer") == "forbidden"
    )


def with_native_xc_capacity(
    request: Any,
    calculator: Any,
    model: Any = None,
    *,
    _native_ks: bool | None = None,
) -> Any:
    """Offer optional XC/MD-J storage for a complete, bounded native D4 owner.

    The preferred candidate includes explicit headroom from the selected native
    image. The original selected-inventory candidates remain available at tight
    limits. Only this candidate requests NumericCap admission: native preparation
    must reserve the entire electronic and correction fleet before spending any
    optional bytes. Unrelated global-plan requests never lend their capacity.
    """
    from ._named_ks import select_resource_program
    from .ks import _native_semilocal_code

    query = getattr(
        calculator._library, "generativeqc_resource_ks_d4_optional_cuda_v1", None
    )
    graph = calculator._dispersion_method_ir
    model = calculator._ks_options if model is None else model
    if (
        query is None
        or request.identity.backend != "cuda"
        or graph is None
        or calculator._initial_guess is not None
        or calculator._precision_mode != _native.PRECISION_FP64
        or model.xc_schedule != "device_fused"
        or model.has_nonlocal_correlation
        or any(
            isinstance(node, GeometricCounterpoisePrimitive)
            for node in graph.primitives
        )
        or getattr(calculator, "_application_precision_budget", None) is not None
        or not any(
            isinstance(node, DispersionCorrectionPrimitive)
            and isinstance(node.specification, D4Spec)
            for node in graph.primitives
        )
        or not (
            select_resource_program(calculator, request) is not None
            if _native_ks is None
            else _native_ks
        )
    ):
        return request
    items = json.loads(request.identity.topology)["items"]
    if any(
        item["orbital"]["maximum_angular"] > 2 or item["orbital"].get("ecp_terms")
        for item in items
    ):
        return request
    cached = next(
        (
            candidate
            for candidate in request.candidates
            if dict(candidate.decisions).get("cuda_stationary_cache") == "cached"
        ),
        None,
    )
    if cached is None:
        return request
    query.argtypes = [ct.c_size_t] * 8 + [ct.POINTER(ct.c_uint64), ct.c_size_t]
    query.restype = ct.c_int
    host = device = 0
    for item in items:
        row = (ct.c_uint64 * 2)()
        status = query(
            item["orbital"]["nbf"],
            item["atoms"],
            item["orbital"]["primitives"],
            item["grid_points"],
            calculator._diis_history,
            item["spins"],
            _native_semilocal_code(model.method_ir),
            model.tile_points or 256,
            row,
            len(row),
        )
        if status == 2:
            return request
        if status or not row[1]:
            raise ValueError("native D4 optional capacity query failed")
        host = checked_bytes(host + row[0], "optional XC/MD-J host capacity")
        device = checked_bytes(device + row[1], "optional XC/MD-J device capacity")
    decisions = dict(cached.decisions)
    decisions.update(
        native_d4_complete_cap="1",
        xc_ao_selection="native promise with bounded optional map capacity",
        xc_point_batching="native promise with bounded optional panel capacity",
        direct_coulomb="native promise with bounded optional MD-J capacity",
    )
    preferred = replace(
        cached,
        name=cached.name + "-optional-xc",
        estimates=(
            *cached.estimates,
            ResourceEstimate(
                "native optional XC/MD-J host headroom", host, "pageable", 0, 0
            ),
            ResourceEstimate(
                "native optional XC/MD-J device headroom",
                device,
                f"device:{calculator._device_id}",
                0,
                0,
            ),
        ),
        relative_cost=0,
        decisions=tuple(decisions.items()),
    )
    return replace(
        request,
        candidates=(
            preferred,
            *(
                replace(c, relative_cost=c.relative_cost + 1)
                for c in request.candidates
            ),
        ),
    )


def _ks_d4_inventory(
    counts: tuple[int, ...], backend: str, library: Any
) -> dict[str, int]:
    """Read per-item retained owners; errors and malformed receipts are final."""
    query = library.generativeqc_ks_d4_resource_query_v1
    query.argtypes = [
        ct.c_int32,
        ct.POINTER(ct.c_uint32),
        ct.c_uint32,
        ct.POINTER(_native.D4RuntimeDiagnostic),
    ]
    query.restype = ct.c_int
    receipt = _native.D4RuntimeDiagnostic(
        ct.sizeof(_native.D4RuntimeDiagnostic), _native.ABI_VERSION
    )
    _native.check(
        library,
        query(
            int(backend == "cuda"),
            (ct.c_uint32 * len(counts))(*counts),
            len(counts),
            ct.byref(receipt),
        ),
    )
    inventory = {
        key: checked_bytes(int(getattr(receipt, key)), "KS D4 " + key) for key in _KEYS
    }
    inventory["retained_bytes"] = checked_bytes(
        sum(inventory[key] for key in _KEYS[:3]), "KS D4 retained bytes"
    )
    inventory["minimum_maximum_bytes"] = checked_bytes(
        int(receipt.maximum_bytes), "KS D4 correction cap"
    )
    if (
        receipt.backend != int(backend == "cuda")
        or receipt.system_count != len(counts)
        or receipt.total_atoms != sum(counts)
        or receipt.maximum_atoms != max(counts)
        or receipt.worker_blocks != len(counts)
        or receipt.workspace_slots != len(counts)
        or not 0 < inventory["retained_bytes"] <= inventory["minimum_maximum_bytes"]
        or (backend == "cpu" and inventory["device_bytes"] != 0)
    ):
        raise ValueError("native KS D4 inventory returned inconsistent capacity")
    return inventory


def _standalone_d4_inventory(
    counts: tuple[int, ...], backend: str, library: Any, maximum_bytes: int
) -> dict[str, int]:
    """Reserve the existing CPU compatibility force consumer by native sizing."""
    query = library.generativeqc_resource_d4_layout_v1
    query.argtypes = [
        ct.c_int,
        ct.c_uint64,
        ct.c_uint64,
        ct.c_uint64,
        ct.c_uint64,
        ct.POINTER(ct.c_uint64),
        ct.c_size_t,
    ]
    query.restype = ct.c_int
    values = (ct.c_uint64 * 7)()
    if query(
        int(backend == "cuda"),
        len(counts),
        sum(counts),
        max(counts),
        maximum_bytes,
        values,
        7,
    ):
        raise ValueError("native standalone D4 inventory rejected shape or capacity")
    result = {
        key: checked_bytes(int(value), "D4 " + key)
        for key, value in zip(
            (*_KEYS, "retained_bytes", "workspace_slots"), values, strict=True
        )
    }
    if (
        result["retained_bytes"] != sum(result[key] for key in _KEYS[:3])
        or not 0 < result["retained_bytes"] <= maximum_bytes
        or not 0 < result["workspace_slots"] <= min(len(counts), 32)
        or (
            backend == "cpu"
            and (result["device_bytes"] != 0 or result["workspace_slots"] != 1)
        )
    ):
        raise ValueError(
            "native standalone D4 inventory returned inconsistent capacity"
        )
    return result


def _cuda_gcp_inventory(counts: tuple[int, ...], library: Any) -> tuple[int, int, int]:
    """Read native CUDA gCP owners and compute their equal-share charge."""
    query = library.generativeqc_resource_ks_gcp_cuda_v1
    query.argtypes = [ct.c_uint32, ct.POINTER(ct.c_uint64), ct.c_size_t]
    query.restype = ct.c_int
    layouts = {}
    for count in set(counts):
        output = (ct.c_uint64 * 2)()
        if query(count, output, len(output)):
            raise NotImplementedError(
                "native CUDA gCP inventory rejected the shape/build"
            )
        layouts[count] = tuple(output)
    host = checked_bytes(sum(layouts[count][0] for count in counts))
    device = checked_bytes(sum(layouts[count][1] for count in counts))
    equal_share = checked_bytes(len(counts) * sum(layouts[max(counts)]))
    return host, device, equal_share


def _r2scan3c_inventory(
    counts: tuple[int, ...], backend: str, library: Any
) -> dict[str, int]:
    """Read the retained D4/gCP owners and equal-share cap as one receipt."""
    keys = (*_KEYS, "gcp_host_bytes", "gcp_device_bytes", "minimum_maximum_bytes")
    query = library.generativeqc_resource_ks_r2scan3c_v1
    query.argtypes = [
        ct.c_int32,
        ct.POINTER(ct.c_uint32),
        ct.c_uint32,
        ct.POINTER(ct.c_uint64),
        ct.c_size_t,
    ]
    query.restype = ct.c_int
    output = (ct.c_uint64 * len(keys))()
    _native.check(
        library,
        query(
            int(backend == "cuda"),
            (ct.c_uint32 * len(counts))(*counts),
            len(counts),
            output,
            len(output),
        ),
    )
    inventory = {
        key: checked_bytes(value, "KS r2SCAN-3c " + key)
        for key, value in zip(keys, output, strict=True)
    }
    retained = checked_bytes(sum(inventory[key] for key in (*_KEYS[:3], *keys[5:7])))
    if (
        not 0 < retained <= inventory["minimum_maximum_bytes"]
        or not inventory["gcp_host_bytes"]
        or (inventory["gcp_device_bytes"] > 0) != (backend == "cuda")
        or (inventory["device_bytes"] > 0) != (backend == "cuda")
    ):
        raise ValueError("native KS r2SCAN-3c inventory returned inconsistent capacity")
    return inventory


def d4_resource_request(
    systems: Any,
    *,
    method: MethodIR,
    backend: str = "cpu",
    device_id: int = 0,
    maximum_bytes: int = 256 * 1024 * 1024,
    name: str = "d4",
    first_phase: int = 0,
    last_phase: int = 0,
    library: Any = None,
    _native_ks: bool = False,
    _cpu_native_only: bool = False,
) -> ResourceRequest:
    """Describe admitted per-item D4 owners using the already selected library.

    No context/provider is created. Missing native capacity fails closed; there
    is no Python sizing fallback. Host estimates include a possible standalone
    correction-gradient owner for CPU electronic force domains not admitted by
    the complete native force endpoint. Global CUDA plans already require native
    stationary capacity and cannot create that extra correction owner.
    """
    if not isinstance(method, MethodIR):
        raise TypeError("D4 resource planning requires a MethodIR")
    specs = [
        node.specification
        for node in method.primitives
        if isinstance(node, DispersionCorrectionPrimitive)
    ]
    has_gcp = any(
        isinstance(node, GeometricCounterpoisePrimitive) for node in method.primitives
    )
    cpu_composite_program = (
        cpu_r2scan3c_host_program(library, method)
        if has_gcp and backend == "cpu" and _native_ks and _cpu_native_only
        else None
    )
    cpu_composite = cpu_composite_program is not None
    cuda_composite = has_gcp and cuda_r2scan3c_resource_graph(method, backend)
    composite = cpu_composite or cuda_composite
    if (
        len(specs) != 1
        or not isinstance(specs[0], D4Spec)
        or (has_gcp and not composite)
    ):
        raise NotImplementedError(
            "D4 resource planning requires individual D4 or a qualified native r2SCAN-3c owner"
        )
    if backend not in {"cpu", "cuda"}:
        raise ValueError("D4 backend must be cpu or cuda")
    checked_bytes(device_id, "device ordinal")
    checked_bytes(first_phase, "first phase")
    checked_bytes(last_phase, "last phase")
    if last_phase < first_phase:
        raise ValueError("D4 resource lifetime ends before its first use")
    if type(maximum_bytes) is not int or not 0 < maximum_bytes < 2**64:
        raise ValueError("D4 maximum_bytes must be a positive uint64 integer")
    if (
        not _native_ks
        or (
            not cpu_composite
            and not hasattr(library, "generativeqc_ks_d4_resource_query_v1")
        )
        or (
            cuda_composite
            and not hasattr(library, "generativeqc_resource_ks_gcp_cuda_v1")
        )
        or (
            backend == "cpu"
            and not _cpu_native_only
            and not hasattr(library, "generativeqc_resource_d4_layout_v1")
        )
    ):
        raise NotImplementedError(
            "global D4 ResourcePlan requires native correction capacity"
        )
    numbers = tuple(tuple(system) for system in systems)
    if not numbers or any(not system for system in numbers):
        raise ValueError("D4 resource planning requires nonempty systems")
    if any(type(z) is not int for system in numbers for z in system):
        raise TypeError("D4 atomic numbers must be integers")
    counts = tuple(len(system) for system in numbers)
    spec = specs[0]
    controls = {
        "correction_identity": spec.identity,
        "device_id": device_id,
        "inventory_version": 1,
        "inventory_owner": "native-ks-r2scan3c-layout-v1"
        if cpu_composite
        else "native-ks-d4-layout-v1",
        "maximum_bytes": maximum_bytes,
        "method_ir_identity": method.identity,
        "schedule": "retained-native-ks-d4-gcp"
        if composite
        else "retained-native-ks-d4",
    }
    if cpu_composite:
        controls["bound_catalog_manifest_identity"] = method.manifest_identity
    identity = ResourceIdentity(
        method.identifier,
        "native-d4-bj-eeq-v1",
        backend,
        "fp64",
        json.dumps({"atomic_numbers": numbers, "counts": counts}),
        ("energy", "forces"),
        json.dumps(controls, sort_keys=True),
    )
    exclusions = (
        "caller-owned inputs and Python objects",
        "allocator bookkeeping, arenas and page rounding",
    )
    if backend == "cuda":
        exclusions += ("CUDA driver/context/modules and pool/page retention",)
    elif _cpu_native_only:
        identity = replace(
            identity,
            schedule=json.dumps(
                {**controls, "cpu_force_peer": "forbidden"}, sort_keys=True
            ),
        )
    unsupported = None
    if composite and any(z < 1 or z > 18 for system in numbers for z in system):
        unsupported = "canonical r2SCAN-3c gCP supports only H-Ar"
    elif any(z < 1 or z > 86 for system in numbers for z in system):
        unsupported = "production D4 supports atomic numbers 1 through 86"
    elif len(counts) > 2**32 - 1 or sum(counts) > 2**32 - 1:
        unsupported = "D4 compatibility topology requires uint32 aggregate atom counts"
    if unsupported:
        return ResourceRequest(
            name, identity, (), exclusions, unsupported_reason=unsupported
        )
    inventory = (
        _r2scan3c_inventory(counts, backend, library)
        if cpu_composite
        else _ks_d4_inventory(counts, backend, library)
    )
    required = inventory["minimum_maximum_bytes"]
    if cuda_composite:
        gcp_host, gcp_device, gcp_minimum = _cuda_gcp_inventory(counts, library)
        inventory["gcp_host_bytes"] = gcp_host
        inventory["gcp_device_bytes"] = gcp_device
        required = checked_bytes(required + gcp_minimum)
    if required > maximum_bytes:
        return ResourceRequest(
            name,
            identity,
            (),
            exclusions,
            infeasible_reason=f"native KS correction owners require {required} bytes, exceeding dispersion maximum_bytes={maximum_bytes}",
        )
    estimates = [
        ResourceEstimate(
            "D4 retained plan host",
            inventory["plan_host_bytes"],
            "pageable",
            first_phase,
            last_phase,
            kind="persistent",
        ),
        ResourceEstimate(
            "D4 retained execution host",
            inventory["execution_host_bytes"],
            "pageable",
            first_phase,
            last_phase,
            kind="persistent",
        ),
    ]
    if backend == "cpu" and not _cpu_native_only:
        compatibility = _standalone_d4_inventory(
            counts, backend, library, maximum_bytes
        )
        estimates.append(
            ResourceEstimate(
                "D4 CPU compatibility force owner allowance",
                compatibility["retained_bytes"],
                "pageable",
                first_phase,
                last_phase,
                kind="persistent",
            )
        )
    elif backend == "cuda":
        estimates.append(
            ResourceEstimate(
                "D4 retained CUDA owner",
                inventory["device_bytes"],
                f"device:{device_id}",
                first_phase,
                last_phase,
                kind="persistent",
            )
        )
    if composite:
        estimates.extend(
            (
                ResourceEstimate(
                    "gCP host staging",
                    inventory["gcp_host_bytes"],
                    "pageable",
                    first_phase,
                    last_phase,
                ),
                ResourceEstimate(
                    "gCP retained CUDA owner",
                    inventory["gcp_device_bytes"],
                    f"device:{device_id}",
                    first_phase,
                    last_phase,
                    kind="persistent",
                ),
            )
        )
    candidate = ResourceCandidate(
        f"{backend}-d4-resident",
        "resident",
        tuple(estimates),
        decisions=(
            ("backend", backend),
            ("correction_identity", spec.identity),
            ("maximum_bytes", str(maximum_bytes)),
            *(
                (("bound_catalog_manifest_identity", method.manifest_identity),)
                if cpu_composite
                else ()
            ),
            *((key, str(inventory[key])) for key in _KEYS),
        ),
    )
    return ResourceRequest(name, identity, (candidate,), exclusions)
