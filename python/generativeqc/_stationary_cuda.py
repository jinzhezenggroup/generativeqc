"""Complete CUDA RKS/UKS gradient diagnostic with explicit host export.

This bounded consumer also supplies qualified public Calculator CUDA forces. Native
CUDA SCF exports its verified D/W frame to the host. Python submits compact AO-tuple
tasks; immutable basis topology and D/W are resident while primitive enumeration,
generated TensorIR source-weight evaluation, derivative contraction, AO/features/XC
work, atom scatter and final source reduction execute on CUDA. No CPU derivative or
interpreter fallback is available.
"""

from __future__ import annotations

import ctypes as ct
import os
import threading
import typing
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import perf_counter
from types import MappingProxyType

import numpy as np
from generativeqc_compiler.common.arrays import immutable
from generativeqc_compiler.common.cuda_adapter import CudaCompilerAdapter
from generativeqc_compiler.common.cuda_target import CudaTargetInfo
from generativeqc_compiler.common.execution import CompiledExecutionIdentity
from generativeqc_compiler.common.native_call import checked_native_call
from generativeqc_compiler.common.prepared_execution import (
    PreparedArtifactBinding,
    PreparedExecutionLease,
    PreparedExecutionMismatch,
    PreparedExecutionRequest,
)
from generativeqc_compiler.common.provenance import canonical_hash, file_hash
from generativeqc_compiler.common.runtime_domain import (
    RuntimeTaskDomain,
    RuntimeTaskPage,
)
from generativeqc_compiler.dft._generated_native_semilocal import (
    SEMILOCAL_FAMILY_BY_CODE,
    SEMILOCAL_FAMILY_CODES,
)
from generativeqc_compiler.dft.ao_map_plan import ExactAoMapResources
from generativeqc_compiler.dft.cuda import (
    CudaGrid,
    GridTaskView,
    NativeGridLibrary,
)
from generativeqc_compiler.dft.cuda import (
    compile_cuda as compile_grid,
)
from generativeqc_compiler.dft.plan import plan_tiles
from generativeqc_compiler.integral.first_derivative_schedule import (
    COMPONENT_LABELS,
    CUDA_REQUESTS_PER_UNIT,
    cached_derivative_cuda_source,
    derivative_binding,
    derivative_requests,
)
from generativeqc_compiler.method.stationary_cuda import (
    QUALIFIED_SPD_COMPONENTS,
    STATIONARY_RUNTIME_SOURCE_NAMES,
    compile_stationary_cuda,
    encode_stationary_derivative_kind,
    load_stationary_aot_artifact,
    plan_stationary_cuda_primitive_demand,
    qualified_sp_requests,
    stationary_aot_bundle_fingerprint,
    stationary_runtime_sources,
)
from generativeqc_compiler.method.stationary_gradient import (
    SCF_POINT_MODEL,
    StationaryGradientPlan,
    StationaryMeanField,
)
from generativeqc_compiler.method.stationary_resources import (
    plan_stationary_cuda_grid_schedule,
    plan_stationary_cuda_grid_work,
    plan_stationary_cuda_resources,
    stationary_cuda_allocation_bytes,
    stationary_cuda_requires_native_integrals,
    stationary_native_pair_reserve,
)
from generativeqc_compiler.tensor.cuda_execute import PreparedCuda, compile_cuda
from generativeqc_compiler.tensor.cuda_plan import plan_cuda
from generativeqc_compiler.xc._generated_split_hybrids import SPLIT_HYBRIDS

from ._dft_gradient import (
    StationaryDerivativeContract,
    _native_ao_atoms,
    native_ao_geometry_identity,
)
from ._stationary_cpu import DiagnosticStationaryGradient

_REGISTERED_STATIONARY_CODES = SEMILOCAL_FAMILY_CODES | frozenset(
    record["functional_code"] for record in SPLIT_HYBRIDS.values()
)


def _stationary_density_jet_count(functional: int) -> int:
    """Admit first AO derivatives by ingredients, with conservative legacy fallback."""
    record = SEMILOCAL_FAMILY_BY_CODE.get(functional)
    return (
        4
        if record is None or record["requires_gradient"] or record["requires_tau"]
        else 1
    )


_DOUBLE = ct.POINTER(ct.c_double)
_INT = ct.POINTER(ct.c_int64)
_SOURCE_NAMES = STATIONARY_RUNTIME_SOURCE_NAMES
_DEFAULT_MAX_PRIMITIVE_RECORDS = 16_000_000
_AUTO_PHASED_BECKE_MIN_ATOMS = 48
_BECKE_PHASE_NAMES = (
    "point_center_distance",
    "pair_primal_switch_log",
    "atom_log_reduction",
    "normalization",
    "reverse_derivative",
    "atom_gather",
    "point_motion_publication",
)
_BECKE_ANALYTIC_COUNTER_NAMES = (
    "becke_analytic_batches",
    "becke_analytic_points",
    "becke_analytic_pair_states",
)

_BECKE_PHASE_COUNTER_NAMES = (
    "becke_phase_batches",
    "becke_phase_points",
    "becke_distance_atom_entries",
    "becke_pair_primal_visits",
    "becke_log_incident_visits",
    "becke_normalization_atom_entries",
    "becke_reverse_pair_visits",
    "becke_gather_incident_visits",
    "becke_motion_atom_entries",
    "becke_phase_launches",
    "becke_primal_pair_panel_write_bytes",
    "becke_reverse_pair_panel_write_bytes",
    "becke_gather_unique_pair_panel_read_bytes",
    "becke_gather_extra_center_direction_read_bytes",
    "becke_profile_batches",
    "becke_profile_event_records",
    "becke_profile_synchronizations",
)


def _resolve_phased_becke_policy(atoms: int, selection: bool | None) -> bool:
    """Use the measured large-system phase schedule unless explicitly overridden."""
    if type(atoms) is not int or atoms < 1:
        raise ValueError("phased Becke atom count must be a positive integer")
    if selection is None:
        return atoms >= _AUTO_PHASED_BECKE_MIN_ATOMS
    if type(selection) is not bool:
        raise TypeError("phased Becke selection must be boolean or None")
    return selection


def _resolve_becke_primitive_policy(selection: bool | None = None) -> bool | int:
    """Keep the measured losing primitive qualification-only and method-neutral.

    Explicit owner selections take precedence over the experiment environment.
    Native admission/metrics, not this request, prove actual execution. Older
    artifacts and insufficient concurrent resources retain their bounded route.
    """
    if selection is not None:
        if type(selection) is not bool:
            raise TypeError("Becke primitive selection must be boolean or None")
        return selection
    mode = os.environ.get("GENERATIVEQC_STATIONARY_BECKE_PRIMITIVE", "off")
    if mode == "normalized-adjoints":
        return 2
    if mode not in {"off", "coefficients"}:
        raise ValueError(
            "Becke primitive mode must be 'off', 'coefficients' or 'normalized-adjoints'"
        )
    return mode == "coefficients"


def _resolve_restricted_point_policy(selection: bool | None = None) -> bool:
    """Request restricted point scheduling without asserting producer equality.

    This requests a schedule, not an equal-spin proof. Native mathematical,
    generation and scratch admission gates still select the actual kernel.
    All registered candidates now default to equal-spin XC sharing when the
    producer and resource gates pass. The PBE0-named environment variable
    remains a compatibility spelling for this request.
    Older stationary/grid artifacts retain the general point route.
    """
    if selection is not None:
        if type(selection) is not bool:
            raise TypeError("restricted point selection must be boolean or None")
        return selection
    mode = os.environ.get("GENERATIVEQC_STATIONARY_RESTRICTED_POINT")
    if mode is None:
        mode = os.environ.get("GENERATIVEQC_STATIONARY_PBE0_RESTRICTED_POINT", "on")
    if mode not in {"off", "on"}:
        raise ValueError("restricted point mode must be 'off' or 'on'")
    return mode == "on"


def _resolve_becke_zero_seed_policy() -> bool | None:
    """Allow a qualification opt-out without mutating an installed native owner.

    Unspecified controls preserve legacy artifacts. Explicit controls require
    the configure-once capability; numerical/resource admission stays native.
    """
    mode = os.environ.get("GENERATIVEQC_STATIONARY_BECKE_ZERO_SEED")
    if mode is None:
        return None
    if mode not in {"off", "on"}:
        raise ValueError("Becke zero-seed mode must be 'off' or 'on'")
    return mode == "on"


class _StationaryTaskSource(typing.Protocol):
    """Versioned/identity-bearing bounded derivative task producer."""

    @property
    def identity(self) -> str: ...

    @property
    def logical_size(self) -> int: ...

    def pages(self, capacity: int) -> typing.Iterator[RuntimeTaskPage]: ...

    def to_payload(self) -> dict[str, typing.Any]: ...


@dataclass(frozen=True, slots=True)
class _StationaryTaskExecution:
    """Bounded producer evidence independent of the derivative task source."""

    mode: str
    source_schema: str
    domain_identity: str
    logical_tasks: int
    fixed_capacity: int
    resident_capacity: int
    page_capacity: int
    producer_pages: int


class _BoundedStationaryTaskExecutor:
    """Run a finite derivative-task producer without retaining its full domain.

    The current AO producer is only one client of this boundary. #1477 can
    replace it with compact shell tasks without changing the execution policy.
    resident_capacity classifies when one logical producer fits the current
    descriptor reservoir; native task-batch metrics remain authoritative when
    Cartesian component expansion causes an earlier flush.
    """

    def __init__(
        self,
        *,
        fixed_capacity: int,
        resident_capacity: int,
        page_capacity: int,
    ) -> None:
        for value, label in (
            (fixed_capacity, "stationary fixed task capacity"),
            (resident_capacity, "stationary resident task capacity"),
            (page_capacity, "stationary task page capacity"),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{label} must be a positive integer")
        if fixed_capacity > resident_capacity:
            raise ValueError(
                "stationary fixed task capacity exceeds resident task capacity"
            )
        if page_capacity > resident_capacity:
            raise ValueError(
                "stationary task page capacity exceeds resident task capacity"
            )
        self.fixed_capacity = fixed_capacity
        self.resident_capacity = resident_capacity
        self.page_capacity = page_capacity

    def execute_pages(
        self,
        source: _StationaryTaskSource,
        submit_page: typing.Callable[[RuntimeTaskPage], None],
        *,
        finish_page: typing.Callable[[], None] | None = None,
    ) -> _StationaryTaskExecution:
        try:
            identity = source.identity
            logical_tasks = source.logical_size
            page_source = source.pages
            payload_source = source.to_payload
        except AttributeError as error:
            raise TypeError(
                "stationary derivative producer requires a versioned identity-bearing task source"
            ) from error
        if (
            type(identity) is not str
            or len(identity) != 64
            or any(char not in "0123456789abcdef" for char in identity)
        ):
            raise ValueError(
                "stationary derivative task source requires a SHA-256 identity"
            )
        if type(logical_tasks) is not int or logical_tasks < 0:
            raise ValueError(
                "stationary derivative task source requires nonnegative logical size"
            )
        if not callable(page_source) or not callable(payload_source):
            raise TypeError(
                "stationary derivative task source requires bounded pages/payload"
            )
        payload = payload_source()
        if not isinstance(payload, dict) or type(payload.get("schema")) is not str:
            raise ValueError(
                "stationary derivative task source requires a versioned schema"
            )
        source_schema = payload["schema"]
        if not source_schema.startswith("generativeqc.") or not source_schema.endswith(
            ".v1"
        ):
            raise ValueError("unsupported stationary derivative task-source schema")
        if canonical_hash(payload) != identity:
            raise ValueError(
                "stationary derivative task-source identity/payload mismatch"
            )
        if not callable(submit_page):
            raise TypeError("stationary derivative producer requires a page callback")
        if finish_page is not None and not callable(finish_page):
            raise TypeError("stationary derivative producer requires a finish callback")

        mode = (
            "empty"
            if logical_tasks == 0
            else (
                "fixed"
                if logical_tasks <= self.fixed_capacity
                else (
                    "resident" if logical_tasks <= self.resident_capacity else "paged"
                )
            )
        )
        submitted = pages = 0
        page_rank: int | None = None
        for page in page_source(self.page_capacity):
            if not isinstance(page, RuntimeTaskPage):
                raise TypeError(
                    "stationary derivative task source yielded an invalid page"
                )
            if (
                page.domain_identity != identity
                or page.ordinal != pages
                or page.offset != submitted
                or page.capacity != self.page_capacity
            ):
                raise RuntimeError(
                    "stationary derivative task page identity/order mismatch"
                )
            if page.count > self.page_capacity:
                raise RuntimeError("stationary task producer exceeded page capacity")
            if page_rank is None:
                page_rank = page.rank
            elif page.rank != page_rank:
                raise RuntimeError(
                    "stationary derivative task source changed page rank"
                )
            submit_page(page)
            if finish_page is not None:
                finish_page()
            submitted += page.count
            pages += 1
        if submitted != logical_tasks:
            raise RuntimeError("stationary task producer coverage mismatch")
        return _StationaryTaskExecution(
            mode,
            source_schema,
            identity,
            logical_tasks,
            self.fixed_capacity,
            self.resident_capacity,
            self.page_capacity,
            pages,
        )

    def execute(
        self,
        source: _StationaryTaskSource,
        submit: typing.Callable[[tuple[int, ...]], None],
        *,
        finish_page: typing.Callable[[], None] | None = None,
    ) -> _StationaryTaskExecution:
        if not callable(submit):
            raise TypeError("stationary derivative producer requires a submit callback")

        def submit_page(page: RuntimeTaskPage) -> None:
            for coordinate in page.coordinates:
                submit(coordinate)

        return self.execute_pages(source, submit_page, finish_page=finish_page)


class _ExclusiveWallTimeline:
    """Additive host-wall phases that do not introduce CUDA synchronization."""

    def __init__(self, clock: typing.Callable[[], float] | None = None) -> None:
        self._clock = perf_counter if clock is None else clock
        self._started = self._last = self._clock()
        self._active = "preparation"
        self._seconds: dict[str, float] = {}
        self._closed = False

    def _charge(self, now: float) -> None:
        elapsed = now - self._last
        if elapsed < 0:
            raise RuntimeError("stationary timeline clock moved backwards")
        self._seconds[self._active] = self._seconds.get(self._active, 0.0) + elapsed
        self._last = now

    def switch(self, name: str) -> None:
        if self._closed or not name:
            raise RuntimeError("invalid stationary timeline phase transition")
        now = self._clock()
        self._charge(now)
        self._active = name

    @contextmanager
    def phase(self, name: str) -> typing.Iterator[None]:
        previous = self._active
        self.switch(name)
        try:
            yield
        finally:
            self.switch(previous)

    def finish(self) -> dict[str, typing.Any]:
        if self._closed:
            raise RuntimeError("stationary timeline is already closed")
        now = self._clock()
        self._charge(now)
        self._closed = True
        endpoint = now - self._started
        reconciled = sum(self._seconds.values())
        return {
            "schema": "generativeqc.stationary-cuda-exclusive-wall.v1",
            "clock": "time.perf_counter",
            "exclusive_wall_seconds": dict(sorted(self._seconds.items())),
            "reconciled_seconds": reconciled,
            "endpoint_seconds": endpoint,
            "reconciliation_error_seconds": endpoint - reconciled,
            "measurement_policy": (
                "exclusive host-wall phases; CUDA transfer/kernel attribution is reported "
                "separately and is not added to wall time"
            ),
        }


def _ptr(array: typing.Any) -> typing.Any:
    return array.ctypes.data_as(_INT if array.dtype == np.int64 else _DOUBLE)


def _checked(
    array: typing.Any, shape: typing.Any, dtype: typing.Any = np.float64
) -> typing.Any:
    """Reject lossy/coercive admission before ctypes or device access."""
    value = np.asarray(array)
    if value.shape != shape or value.dtype != dtype or not np.isfinite(value).all():
        raise ValueError(f"CUDA source requires finite {dtype} with shape {shape}")
    return np.ascontiguousarray(value)


def _basis_topology_identity(basis: typing.Any) -> str:
    """Hash immutable AO topology while deliberately excluding Cartesian centers."""
    digest = sha256()
    digest.update(
        repr(
            (
                basis.natom,
                basis.nprimitive,
                basis.nao,
                basis.representation,
                basis.charge,
                basis.multiplicity,
                tuple(atom.atomic_number for atom in basis.atoms),
            )
        ).encode()
    )
    digest.update(np.ascontiguousarray(basis.packed[3 * basis.natom :]).tobytes())
    return digest.hexdigest()


def _component_mode(expansions: typing.Any) -> bool:
    """Return whether public AOs need Cartesian component expansion."""

    return any(
        len(expansion) != 1 or len(expansion[0][0]) > 1 for expansion in expansions
    )


def _component_domain(expansions: typing.Any) -> tuple[str, ...]:
    labels = {component for expansion in expansions for component, _ in expansion}
    domain = tuple(component for component in COMPONENT_LABELS if component in labels)
    if len(domain) != len(labels):
        raise ValueError("stationary CUDA component domain exceeds s/p/d labels")
    return domain


def _artifact_derivative_requests(
    requests: typing.Any, artifact: typing.Any
) -> typing.Any:
    """Use the loaded component artifact's inventory as the task-kind ABI.

    JIT kernels use the compact basis inventory. Packaged kernels contain the
    complete SPD inventory, whose request indices differ for a basis subset.
    Selecting the package must therefore also select its request numbering.
    """
    domain = artifact.metadata.get("component_domain")
    if domain is None:
        if artifact.metadata.get("artifact_kind") != "packaged-aot":
            return requests
        # A geometry-only consumer still dispatches nuclear repulsion through
        # the packaged s/p inventory, whose nuclear kind is not zero.
        inventory = qualified_sp_requests()
    else:
        inventory = derivative_requests(tuple(domain))
    if not set(requests).issubset(inventory):
        raise ValueError("stationary CUDA artifact omits required derivative requests")
    return inventory


def _layout(basis: typing.Any, *, integral_derivatives: bool = True) -> typing.Any:
    """Read normalized public-AO records without evaluating integrals.

    Generic stationary integral descriptors remain qualified through d shells.
    Geometry-only consumers can reuse the same packed AO topology through f
    without constructing the combinatorial Cartesian derivative inventory.
    """
    if type(integral_derivatives) is not bool:
        raise TypeError("integral_derivatives must be boolean")
    if integral_derivatives and any(s.angular_momentum > 2 for s in basis.shells):
        raise NotImplementedError(
            "CUDA gradient integral descriptors admit s/p/d bases only"
        )
    if not integral_derivatives and any(s.angular_momentum > 3 for s in basis.shells):
        raise NotImplementedError(
            "CUDA stationary geometry admits through f bases only"
        )
    start = 3 * basis.natom
    primitives = basis.packed[start : start + 2 * basis.nprimitive].reshape(-1, 2)
    aos = basis.packed[start + 2 * basis.nprimitive :].reshape(-1, 16)
    if any(int(row[3]) not in (1, 2, 3) for row in aos):
        raise ValueError("public AOs require one to three Cartesian components")
    expansions = tuple(
        tuple(
            (
                "".join(
                    axis * int(power)
                    for axis, power in zip(
                        "xyz", row[4 + 4 * term : 7 + 4 * term], strict=True
                    )
                ),
                float(row[7 + 4 * term]),
            )
            for term in range(int(row[3]))
        )
        for row in aos
    )
    requests = (
        (
            derivative_requests(_component_domain(expansions))
            if _component_mode(expansions)
            else qualified_sp_requests()
        )
        if integral_derivatives
        else (("nuclear", ()),)
    )
    return primitives, aos, expansions, requests


class _Fp32GeometryUnavailable(NotImplementedError):
    """Optional mixed transport/proof absent; not a numerical or driver failure."""


class _PackagedStationarySymbols:
    """Present the logical force ABI for one profile in the shared library."""

    def __init__(self, library: ct.CDLL, prefix: str) -> None:
        self._library = library
        self._prefix = prefix

    def __getattr__(self, name: str) -> typing.Any:
        return getattr(self._library, self._prefix + name)


class _OrderedAoTaskInput(ct.Structure):
    """Immutable compiler topology and kind tables borrowed by native paging."""

    _fields_ = [
        ("ao_ranges", _INT),
        ("component_counts", _INT),
        ("component_labels", _INT),
        ("component_coefficients", _DOUBLE),
        ("kinds", _INT),
        ("attraction_kinds", _INT),
        ("ionic_charges", _DOUBLE),
        ("component_width", ct.c_size_t),
        ("component_stride", ct.c_size_t),
    ]


class _CudaSources:
    """Serialized finite owner; bounded AO tasks expand primitives only on CUDA.

    Geometry-only owners use plain nuclear dispatch kinds, independently of
    their AO angular momentum. Encoded Cartesian bindings belong exclusively
    to the sharded integral-derivative dispatcher.
    """

    def __init__(
        self,
        basis: typing.Any,
        artifact: typing.Any,
        compiler: typing.Any,
        device: typing.Any,
        points: typing.Any,
        records: typing.Any,
        budget: typing.Any,
        spin_blocks: typing.Any = 1,
        target: typing.Any = None,
        page_work_budget: typing.Any = _DEFAULT_MAX_PRIMITIVE_RECORDS,
        timeline: _ExclusiveWallTimeline | None = None,
        profile_device: bool = False,
        source_names: tuple[str, ...] = _SOURCE_NAMES,
        integral_derivatives: bool = True,
        cooperative_becke: bool | None = None,
        phased_becke: bool | None = None,
        becke_primitive: bool | int | None = None,
        becke_normalize: bool | None = None,
        restricted_point: bool | None = None,
        fp32_geometry: bool = False,
    ) -> None:
        if type(integral_derivatives) is not bool:
            raise TypeError("integral_derivatives must be boolean")
        if type(fp32_geometry) is not bool:
            raise TypeError("FP32 geometry selection must be boolean")
        if fp32_geometry and profile_device:
            raise ValueError(
                "FP32 geometry requires the unprofiled resident-weight consumer"
            )
        self.fp32_geometry_requested = fp32_geometry
        if becke_normalize is not None and type(becke_normalize) is not bool:
            raise TypeError("Becke normalization selection must be boolean or None")
        zero_seed = _resolve_becke_zero_seed_policy()
        self.restricted_point_requested = _resolve_restricted_point_policy(
            restricted_point
        )
        phased_becke = _resolve_phased_becke_policy(basis.natom, phased_becke)
        if type(becke_primitive) is not int or becke_primitive != 2:
            becke_primitive = _resolve_becke_primitive_policy(becke_primitive)
        self.source_names = source_names
        self.integral_derivatives = integral_derivatives
        packaged = artifact.metadata.get("artifact_kind") == "packaged-aot"
        digest = (
            stationary_aot_bundle_fingerprint(artifact.library)[0]
            if packaged
            else file_hash(artifact.library)
        )
        if digest != artifact.metadata["binary_sha256"]:
            raise ValueError("stationary CUDA binary hash mismatch")
        self.artifact = artifact
        self.timeline = timeline
        self.profile_device = False
        self.handle = ct.c_void_p()
        binary = ct.CDLL(str(artifact.library))
        self.library = lib = (
            _PackagedStationarySymbols(binary, artifact.metadata["symbol_prefix"])
            if packaged
            else binary
        )
        configure_normalize = getattr(
            lib, "stationary_configure_becke_normalize_v1", None
        )
        if becke_normalize is not None and configure_normalize is None:
            raise ValueError("stationary artifact lacks normalization schedule control")
        self.natom, self.nao, self.point_capacity = basis.natom, basis.nao, points
        if spin_blocks not in (1, 2):
            raise ValueError("stationary CUDA requires one or two density spin blocks")
        self.spin_blocks = spin_blocks
        self.tasks = np.full((records, 9), -1, dtype=np.int64)
        self.charges = np.ones(records)
        self.used = 0
        self.page_work_budget = int(page_work_budget)
        self.pending_primitive_records = 0
        self.primitive_pages = 0
        self.primitive_page_peak_records = 0
        self.bulk_pack_chunks = 0
        self.bulk_packed_descriptors = 0
        self.scalar_packed_descriptors = 0
        self.device = device
        self.borrowed_streams = set()
        self.centers = np.ascontiguousarray(
            basis.packed[: 3 * basis.natom].reshape(-1, 3)
        )
        self.ao_atoms = np.ascontiguousarray(_native_ao_atoms(basis), dtype=np.int64)
        self.primitives, self.aos, expansions, requests = _layout(
            basis, integral_derivatives=integral_derivatives
        )
        self.expansions = tuple(expansions)
        self.component_mode = integral_derivatives and _component_mode(self.expansions)
        self.components = tuple(expansion[0][0] for expansion in self.expansions)
        self.primitive_table = np.ascontiguousarray(self.primitives, dtype=np.float64)
        self.ao_ranges = np.ascontiguousarray(self.aos[:, 1:3], dtype=np.int64)
        self.ao_norms = np.ascontiguousarray(
            np.ones(len(self.aos)) if self.component_mode else self.aos[:, 7],
            dtype=np.float64,
        )
        self.topology_identity = _basis_topology_identity(basis)
        self.bound_basis_identity = basis.identity
        self.kinds = {
            key: i
            for i, key in enumerate(_artifact_derivative_requests(requests, artifact))
        }
        if integral_derivatives:
            component_index = {label: i for i, label in enumerate(COMPONENT_LABELS)}
            self.component_ids = np.asarray(
                [component_index[label] for label in self.components], dtype=np.int64
            )
        else:
            self.component_ids = None
        self.kind_tables: dict[tuple[str, int, bool], np.ndarray] = {}
        self.component_page_arrays: tuple[np.ndarray, ...] | None = None
        tail = [ct.c_char_p, ct.c_size_t]
        lib.stationary_create.argtypes = (
            [ct.c_int] * 3 + [ct.c_size_t] * 10 + [ct.POINTER(ct.c_void_p), *tail]
        )
        lib.stationary_configure_becke.argtypes = [
            ct.c_void_p,
            ct.c_size_t,
            ct.c_size_t,
            *tail,
        ]
        lib.stationary_topology.argtypes = [
            ct.c_void_p,
            _DOUBLE,
            _INT,
            _DOUBLE,
            _INT,
            *tail,
        ]
        lib.stationary_reset.argtypes = [
            ct.c_void_p,
            _DOUBLE,
            _DOUBLE,
            _DOUBLE,
            ct.c_double,
            *tail,
        ]
        lib.stationary_geometry_reset.argtypes = [
            ct.c_void_p,
            _DOUBLE,
            ct.c_double,
            *tail,
        ]
        lib.stationary_tasks.argtypes = [
            ct.c_void_p,
            _INT,
            _DOUBLE,
            ct.c_size_t,
            *tail,
        ]
        lib.stationary_nuclear.argtypes = [
            ct.c_void_p,
            ct.c_uint,
            ct.c_int64,
            ct.c_int64,
            ct.c_double,
            ct.c_double,
            *tail,
        ]
        geometry_args = [
            ct.c_void_p,
            ct.POINTER(GridTaskView),
            _DOUBLE,
            _INT,
            _DOUBLE,
            _DOUBLE,
            *tail,
        ]
        lib.stationary_geometry.argtypes = geometry_args
        lib.stationary_geometry_enqueue.argtypes = geometry_args
        resident_external_args = [
            ct.c_void_p,
            ct.POINTER(GridTaskView),
            _DOUBLE,
            _INT,
            _DOUBLE,
            _DOUBLE,
            ct.c_void_p,
            ct.c_size_t,
            ct.c_size_t,
            *tail,
        ]
        lib.stationary_geometry_external_device.argtypes = resident_external_args
        lib.stationary_geometry_external_device_enqueue.argtypes = (
            resident_external_args
        )
        molecular_args = [
            ct.c_void_p,
            ct.POINTER(GridTaskView),
            _DOUBLE,
            ct.c_size_t,
            ct.c_size_t,
            _DOUBLE,
            _DOUBLE,
            *tail,
        ]
        lib.stationary_geometry_molecular_enqueue.argtypes = molecular_args
        resident_molecular_args = [
            ct.c_void_p,
            ct.POINTER(GridTaskView),
            _DOUBLE,
            ct.c_size_t,
            ct.c_size_t,
            _DOUBLE,
            _DOUBLE,
            ct.c_void_p,
            ct.c_size_t,
            ct.c_size_t,
            *tail,
        ]
        lib.stationary_geometry_external_device_molecular_enqueue.argtypes = (
            resident_molecular_args
        )
        molecular_resident_weight_args = [
            ct.c_void_p,
            ct.POINTER(GridTaskView),
            _DOUBLE,
            ct.c_size_t,
            ct.c_size_t,
            ct.c_void_p,
            _DOUBLE,
            *tail,
        ]
        lib.stationary_geometry_molecular_resident_weights_enqueue.argtypes = (
            molecular_resident_weight_args
        )
        restricted_enqueue = getattr(
            lib, "stationary_geometry_molecular_resident_weights_enqueue_v2", None
        )
        if restricted_enqueue is not None:
            restricted_enqueue.argtypes = [
                *molecular_resident_weight_args[:-2],
                ct.c_uint64,
                ct.c_uint64,
                *tail,
            ]
        mixed_enqueue = getattr(
            lib, "stationary_geometry_molecular_resident_weights_fp32_enqueue_v1", None
        )
        if fp32_geometry and (
            mixed_enqueue is None
            or not hasattr(lib, "stationary_geometry_precision_metrics_v1")
        ):
            raise _Fp32GeometryUnavailable(
                "stationary artifact lacks FP32 geometry transport or work counters"
            )
        if mixed_enqueue is not None:
            mixed_enqueue.argtypes = [
                *molecular_resident_weight_args[:-2],
                ct.c_uint64,
                ct.c_uint64,
                *tail,
            ]
        resident_molecular_resident_weight_args = [
            ct.c_void_p,
            ct.POINTER(GridTaskView),
            _DOUBLE,
            ct.c_size_t,
            ct.c_size_t,
            ct.c_void_p,
            _DOUBLE,
            ct.c_void_p,
            ct.c_size_t,
            ct.c_size_t,
            *tail,
        ]
        lib.stationary_geometry_external_device_molecular_resident_weights_enqueue.argtypes = resident_molecular_resident_weight_args
        lib.stationary_geometry_drain.argtypes = [ct.c_void_p, *tail]
        lib.stationary_finish.argtypes = [ct.c_void_p, _DOUBLE, ct.c_size_t, *tail]
        lib.stationary_finish_span.argtypes = [
            ct.c_void_p,
            ct.c_size_t,
            ct.c_size_t,
            _DOUBLE,
            ct.c_size_t,
            *tail,
        ]
        lib.stationary_finish_reduced.argtypes = [
            ct.c_void_p,
            _DOUBLE,
            ct.c_size_t,
            *tail,
        ]
        lib.stationary_metrics.argtypes = [
            ct.c_void_p,
            ct.POINTER(ct.c_uint64),
            ct.c_size_t,
        ]
        lib.stationary_destroy.argtypes = [ct.c_void_p]
        lib.stationary_destroy.restype = None
        # This is the admitted upper bound. Native metrics report actual retained
        # geometry bytes if a typed device-allocation failure selects the fallback.
        self.resources = plan_stationary_cuda_resources(
            atoms=basis.natom,
            aos=basis.nao,
            primitives=basis.nprimitive,
            points=points,
            tasks=records,
            spins=spin_blocks,
            sources=len(source_names),
            target=compiler.target if target is None else target,
            budget_bytes=budget,
            cooperative_becke=cooperative_becke,
            phased_becke=phased_becke,
            becke_primitive=bool(becke_primitive),
        )
        self._call(
            "stationary_create",
            device,
            *(compiler.target if target is None else target).compute_capability,
            basis.natom,
            basis.nao,
            basis.nprimitive,
            points,
            records,
            spin_blocks,
            page_work_budget,
            budget,
            self.resources.geometry_lanes,
            self.resources.geometry_threads,
            ct.byref(self.handle),
        )
        self._call(
            "stationary_configure_becke",
            self.handle,
            self.resources.becke_threads_per_point,
            self.resources.becke_shared_bytes,
        )
        configure_phased = getattr(lib, "stationary_configure_phased_becke_v1", None)
        self.phased_becke_supported = configure_phased is not None and hasattr(
            lib, "stationary_phased_becke_metrics_v1"
        )
        if self.resources.phased_becke_bytes and self.phased_becke_supported:
            configure_phased.argtypes = [ct.c_void_p, ct.c_size_t, *tail]
            self._call(
                "stationary_configure_phased_becke_v1",
                self.handle,
                self.resources.phased_becke_bytes,
            )
        # An older AOT artifact retains its bounded route. The plan reservation
        # stays conservative; only native metrics report actual phase allocation.
        configure_primitive = getattr(
            lib, "stationary_configure_becke_primitive_v1", None
        )
        self.becke_primitive_supported = configure_primitive is not None and hasattr(
            lib, "stationary_becke_primitive_metrics_v1"
        )
        configure_normalized = getattr(
            lib, "stationary_configure_becke_normalized_adjoint_v1", None
        )
        if becke_primitive == 2:
            self.becke_primitive_supported = (
                self.becke_primitive_supported and configure_normalized is not None
            )
        if self.becke_primitive_supported and becke_primitive == 2:
            configure_normalized.argtypes = [ct.c_void_p, *tail]
            self._call("stationary_configure_becke_normalized_adjoint_v1", self.handle)
        elif self.becke_primitive_supported:
            configure_primitive.argtypes = [ct.c_void_p, ct.c_int, *tail]
            self._call(
                "stationary_configure_becke_primitive_v1",
                self.handle,
                int(becke_primitive),
            )
        # Qualification selects a schedule only during construction. Legacy
        # artifacts keep their serial default; never reconfigure a live owner.
        if zero_seed is not None:
            configure_zero = getattr(
                lib, "stationary_configure_becke_zero_seed_v1", None
            )
            if configure_zero is None:
                raise NotImplementedError(
                    "artifact predates zero-seed Becke configuration"
                )
            configure_zero.argtypes = [ct.c_void_p, ct.c_int, *tail]
            self._call(
                "stationary_configure_becke_zero_seed_v1", self.handle, int(zero_seed)
            )
        if becke_normalize is not None:
            assert configure_normalize is not None
            configure_normalize.argtypes = [ct.c_void_p, ct.c_int, *tail]
            self._call(
                "stationary_configure_becke_normalize_v1",
                self.handle,
                int(becke_normalize),
            )
        if profile_device:
            self.enable_profile()
        self._call(
            "stationary_topology",
            self.handle,
            _ptr(self.primitive_table),
            _ptr(self.ao_ranges),
            _ptr(self.ao_norms),
            _ptr(self.ao_atoms),
        )

    def _call(self, name: typing.Any, *args: typing.Any) -> None:
        checked_native_call(
            getattr(self.library, name),
            *args,
            status_error_types={
                2: MemoryError,
                3: MemoryError,
                4: OSError,
                5: ArithmeticError,
            },
        )

    def configure_grid(self, spec: typing.Any, atoms: typing.Any) -> None:
        """Bind immutable atom-major extents and adjusted-partition parameters.

        Topology is copied once per scientific grid identity; moving centers
        continue to use reset/rebind_geometry without rebuilding quadrature.
        """
        identity = (spec, tuple(a.atomic_number for a in atoms))
        if getattr(self, "_grid_topology_identity", None) == identity:
            return
        offsets = np.asarray(spec.atom_offsets(atoms), dtype=np.uint64)
        radii = spec.partition_radii(atoms)
        function = self.library.stationary_grid_topology_v1
        function.argtypes = [
            ct.c_void_p,
            ct.c_void_p,
            _DOUBLE,
            ct.c_size_t,
            ct.c_char_p,
            ct.c_size_t,
        ]
        radius_array = None if radii is None else np.asarray(radii, dtype=np.float64)
        self._call(
            "stationary_grid_topology_v1",
            self.handle,
            offsets.ctypes.data_as(ct.c_void_p),
            None if radius_array is None else _ptr(radius_array),
            self.natom,
        )
        self._grid_offsets = offsets
        self._grid_topology_identity = identity

    def _molecular_owners(self, begin: int, count: int, per_atom: int) -> np.ndarray:
        indices = np.arange(begin, begin + count, dtype=np.int64)
        if per_atom:
            return indices // per_atom
        return np.searchsorted(self._grid_offsets, indices, side="right") - 1

    def enable_profile(self) -> None:
        if self.profile_device:
            return
        tail = [ct.c_char_p, ct.c_size_t]
        self.library.stationary_profile.argtypes = [ct.c_void_p, *tail]
        self._call("stationary_profile", self.handle)
        self.profile_device = True

    def rebind_geometry(self, basis: typing.Any) -> None:
        """Refresh centers only for a basis with the prepared scientific topology."""
        if (
            basis.natom != self.natom
            or basis.nao != self.nao
            or _basis_topology_identity(basis) != self.topology_identity
        ):
            raise ValueError("stationary CUDA prepared basis topology changed")
        self.centers = np.ascontiguousarray(
            basis.packed[: 3 * basis.natom].reshape(-1, 3)
        )
        self.ao_atoms = np.ascontiguousarray(_native_ao_atoms(basis), dtype=np.int64)
        self.bound_basis_identity = basis.identity

    def reset(
        self,
        tolerance: typing.Any,
        density: typing.Any,
        weighted_density: typing.Any,
    ) -> None:
        self.used = 0
        self.pending_primitive_records = 0
        self.primitive_pages = 0
        self.primitive_page_peak_records = 0
        self.bulk_pack_chunks = 0
        self.bulk_packed_descriptors = 0
        self.scalar_packed_descriptors = 0
        self.borrowed_streams.clear()
        shape = (self.spin_blocks, self.nao, self.nao)
        density = _checked(density, shape)
        weighted_density = _checked(weighted_density, shape)
        self._call(
            "stationary_reset",
            self.handle,
            _ptr(self.centers),
            _ptr(density),
            _ptr(weighted_density),
            tolerance,
        )

    def reset_geometry(self, tolerance: typing.Any) -> None:
        """Reset only geometry accumulators without uploading unused D/W matrices."""
        self.used = 0
        self.pending_primitive_records = 0
        self.primitive_pages = 0
        self.primitive_page_peak_records = 0
        self.bulk_pack_chunks = 0
        self.bulk_packed_descriptors = 0
        self.scalar_packed_descriptors = 0
        self.borrowed_streams.clear()
        self._call(
            "stationary_geometry_reset",
            self.handle,
            _ptr(self.centers),
            tolerance,
        )

    def flush(self) -> None:
        if self.used:
            pending = self.tasks[: self.used]
            order = np.lexsort((pending[:, 1], pending[:, 0]))
            tasks = np.ascontiguousarray(pending[order])
            charges = np.ascontiguousarray(self.charges[: self.used][order])
            phase = (
                self.timeline.phase("primitive_derivative_reduction_sync")
                if self.timeline is not None
                else nullcontext()
            )
            page_primitive_records = int(np.sum(tasks[:, 8], dtype=np.int64))
            with phase:
                self._call(
                    "stationary_tasks",
                    self.handle,
                    _ptr(tasks),
                    _ptr(charges),
                    self.used,
                )
            self.primitive_pages += 1
            self.primitive_page_peak_records = max(
                self.primitive_page_peak_records, page_primitive_records
            )
            self.used = 0
            self.pending_primitive_records = 0

    def integral(
        self,
        source: typing.Any,
        operator: typing.Any,
        indices: typing.Any,
        nucleus: typing.Any = None,
        charge: typing.Any = 1.0,
    ) -> None:
        """Append public-AO tasks while Cartesian primitive products stay native."""
        if not self.integral_derivatives:
            raise NotImplementedError(
                "geometry-only stationary CUDA source does not admit integral tasks"
            )
        indices = tuple(int(i) for i in indices)
        rank = len(indices)
        if rank not in (2, 4):
            raise ValueError("stationary CUDA task rank must be two or four")
        rows = self.aos[list(indices)]
        primitive_work = 1
        for row in rows:
            primitive_work *= int(row[2])
        if self.component_mode:
            for terms in product(*(self.expansions[i] for i in indices)):
                binding = derivative_binding(
                    operator, tuple(component for component, _ in terms)
                )
                kind = encode_stationary_derivative_kind(
                    self.kinds[binding.request],
                    binding,
                    rank=rank,
                    has_nucleus=nucleus is not None,
                )
                coefficient = float(charge) * float(
                    np.prod([value for _, value in terms])
                )
                self._append_task(
                    kind,
                    source,
                    rank,
                    indices,
                    primitive_work,
                    nucleus,
                    coefficient,
                )
            return
        kind = self.kinds[operator, tuple(self.components[i] for i in indices)]
        self._append_task(
            kind, source, rank, indices, primitive_work, nucleus, float(charge)
        )

    def _kind_table(
        self, operator: str, rank: int, has_nucleus: bool = False
    ) -> np.ndarray:
        """Cache artifact-bound kinds, including public center/axis permutations."""
        key = (operator, rank, has_nucleus)
        cached = self.kind_tables.get(key)
        if cached is not None:
            return cached
        shape = (len(COMPONENT_LABELS),) * rank
        table = np.full(shape, -1, dtype=np.int64)
        component_index = {label: i for i, label in enumerate(COMPONENT_LABELS)}
        if self.component_mode:
            for components in product(_component_domain(self.expansions), repeat=rank):
                binding = derivative_binding(operator, components)
                kind = self.kinds.get(binding.request)
                if kind is not None:
                    table[tuple(component_index[label] for label in components)] = (
                        encode_stationary_derivative_kind(
                            kind, binding, rank=rank, has_nucleus=has_nucleus
                        )
                    )
        else:
            for request, kind in self.kinds.items():
                request_operator, components = request
                if request_operator != operator or len(components) != rank:
                    continue
                table[tuple(component_index[label] for label in components)] = kind
        self.kind_tables[key] = table
        return table

    @property
    def supports_ordered_ao_tasks(self) -> bool:
        """Keep profiling and explicit legacy packing on their existing route."""
        return (
            self.integral_derivatives
            and not self.profile_device
            and "GENERATIVEQC_STATIONARY_COMPONENT_PACKING" not in os.environ
            and hasattr(self.library, "stationary_ordered_ao_tasks_v1")
        )

    def ordered_ao_tasks(
        self,
        source: int,
        operator: str,
        domain: RuntimeTaskDomain,
        executor: _BoundedStationaryTaskExecutor,
        *,
        ionic_charges: np.ndarray | None,
    ) -> _StationaryTaskExecution:
        """Submit one complete rectangular source to the bounded native packer."""
        if (
            self.used
            or domain.extents != (self.nao,) * domain.rank
            or domain.kind != "rectangular"
            or domain.rank not in (2, 4)
            or len(self.tasks) != executor.page_capacity
            or (
                ionic_charges is not None
                and (domain.rank != 2 or ionic_charges.shape != (self.natom,))
            )
        ):
            raise ValueError("invalid ordered stationary AO task domain")
        if self.component_mode:
            counts, labels, coefficients = self._component_arrays()
            stride = labels.shape[1]
        else:
            counts, labels, coefficients = None, self.component_ids, None
            stride = 1
        kinds = self._kind_table(operator, domain.rank)
        attraction = (
            None
            if ionic_charges is None
            else self._kind_table("nuclear_attraction", 2, True)
        )
        charges = (
            None
            if ionic_charges is None
            else np.ascontiguousarray(ionic_charges, dtype=np.float64)
        )
        inputs = _OrderedAoTaskInput(
            _ptr(self.ao_ranges),
            _ptr(counts) if counts is not None else None,
            _ptr(labels),
            _ptr(coefficients) if coefficients is not None else None,
            _ptr(kinds),
            _ptr(attraction) if attraction is not None else None,
            _ptr(charges) if charges is not None else None,
            len(COMPONENT_LABELS),
            stride,
        )
        submit = self.library.stationary_ordered_ao_tasks_v1
        submit.argtypes = [
            ct.c_void_p,
            ct.c_int64,
            ct.c_uint,
            ct.POINTER(_OrderedAoTaskInput),
            _INT,
            _DOUBLE,
            ct.c_size_t,
            ct.POINTER(ct.c_uint64),
            ct.c_size_t,
            ct.c_char_p,
            ct.c_size_t,
        ]
        submit.restype = ct.c_int
        receipt = (ct.c_uint64 * 4)()
        with (
            self.timeline.phase("native_ordered_ao_tasks")
            if self.timeline is not None
            else nullcontext()
        ):
            self._call(
                "stationary_ordered_ao_tasks_v1",
                self.handle,
                source,
                domain.rank,
                ct.byref(inputs),
                _ptr(self.tasks),
                _ptr(self.charges),
                executor.page_capacity,
                receipt,
                len(receipt),
            )
        logical_pages, submitted, peak, descriptors = receipt
        if (
            logical_pages != domain.page_count(executor.page_capacity)
            or not 1 <= submitted <= descriptors
            or descriptors < domain.logical_size
            or not 1 <= peak <= self.page_work_budget
        ):
            raise RuntimeError("invalid stationary native AO task receipt")
        self.primitive_pages += submitted
        self.primitive_page_peak_records = max(self.primitive_page_peak_records, peak)
        return _StationaryTaskExecution(
            "fixed"
            if domain.logical_size <= executor.fixed_capacity
            else "resident"
            if domain.logical_size <= executor.resident_capacity
            else "paged",
            domain.to_payload()["schema"],
            domain.identity,
            domain.logical_size,
            executor.fixed_capacity,
            executor.resident_capacity,
            executor.page_capacity,
            logical_pages,
        )

    def _component_arrays(self) -> tuple[np.ndarray, ...]:
        """Retain only linear AO topology, never a Cartesian descriptor inventory."""
        if self.component_page_arrays is None:
            component_index = {label: i for i, label in enumerate(COMPONENT_LABELS)}
            counts = np.asarray([len(row) for row in self.expansions], dtype=np.int64)
            labels = np.full((self.nao, 3), -1, dtype=np.int64)
            coefficients = np.zeros((self.nao, 3), dtype=np.float64)
            for ao_index, expansion in enumerate(self.expansions):
                for term, (component, coefficient) in enumerate(expansion):
                    labels[ao_index, term] = component_index[component]
                    coefficients[ao_index, term] = coefficient
            self.component_page_arrays = counts, labels, coefficients
        return self.component_page_arrays

    def _component_integral_page(
        self,
        source: int,
        operator: str,
        coordinates: tuple[tuple[int, ...], ...],
        nucleus: int | None,
        charge: float,
    ) -> None:
        """Expand ragged spherical components in descriptor-capacity-sized windows.

        Mixed-radix decoding visits exactly the scalar Cartesian products, with
        the last AO varying fastest. Both logical and expanded scratch are
        bounded by task capacity, including when one quartet spans many windows.
        """
        rank = len(coordinates[0])
        counts, labels, coefficients = self._component_arrays()
        table = self._kind_table(operator, rank, nucleus is not None)
        capacity = len(self.tasks)
        for logical_begin in range(0, len(coordinates), capacity):
            indices = np.asarray(
                coordinates[logical_begin : logical_begin + capacity], dtype=np.int64
            )
            if np.any(indices < 0) or np.any(indices >= self.nao):
                raise ValueError("stationary CUDA page contains invalid AO indices")
            primitive_work = np.prod(
                self.aos[indices, 2].astype(np.int64), axis=1, dtype=np.int64
            )
            if np.any(primitive_work > self.page_work_budget):
                raise ValueError(
                    "stationary CUDA descriptor exceeds primitive page work budget"
                )
            radices = counts[indices]
            fanout = np.prod(radices, axis=1, dtype=np.int64)
            ends = np.cumsum(fanout, dtype=np.int64)
            starts = ends - fanout
            for begin in range(0, int(ends[-1]), capacity):
                ordinals = np.arange(begin, min(begin + capacity, ends[-1]))
                rows = np.searchsorted(ends, ordinals, side="right")
                remainder = ordinals - starts[rows]
                expanded_indices = indices[rows]
                term_ids = np.empty_like(expanded_indices)
                for axis in reversed(range(rank)):
                    radix = radices[rows, axis]
                    term_ids[:, axis] = remainder % radix
                    remainder = remainder // radix
                selectors = tuple(
                    labels[expanded_indices[:, axis], term_ids[:, axis]]
                    for axis in range(rank)
                )
                kinds = table[selectors]
                if np.any(kinds < 0):
                    raise ValueError(
                        "stationary CUDA page requests an unavailable derivative kind"
                    )
                # Match np.prod in the scalar producer before multiplying charge;
                # padding or pre-multiplying charge changes signed FP64 products.
                charges = float(charge) * np.prod(
                    coefficients[expanded_indices, term_ids], axis=1
                )
                self._pack_integral_descriptors(
                    source,
                    expanded_indices,
                    kinds,
                    primitive_work[rows],
                    nucleus,
                    charges,
                )

    def integral_page(
        self,
        source: int,
        operator: str,
        coordinates: typing.Iterable[tuple[int, ...]],
        nucleus: int | None = None,
        charge: float = 1.0,
    ) -> None:
        """Append one bounded logical page, vectorizing the scalar AO producer."""
        if not self.integral_derivatives:
            raise NotImplementedError(
                "geometry-only stationary CUDA source does not admit integral tasks"
            )
        coordinates = tuple(coordinates)
        if not coordinates:
            return
        rank = len(coordinates[0])
        if rank not in (2, 4) or any(len(row) != rank for row in coordinates):
            raise ValueError("stationary CUDA page requires uniform rank two or four")
        if self.component_mode:
            packing = os.environ.get(
                "GENERATIVEQC_STATIONARY_COMPONENT_PACKING", "bulk"
            )
            if packing not in ("scalar", "bulk"):
                raise ValueError(
                    "stationary CUDA component packing must be scalar or bulk"
                )
            if packing == "bulk":
                self._component_integral_page(
                    source, operator, coordinates, nucleus, charge
                )
                return
            for indices in coordinates:
                self.integral(
                    source,
                    operator,
                    indices,
                    nucleus=nucleus,
                    charge=charge,
                )
            return
        indices = np.asarray(coordinates, dtype=np.int64)
        if np.any(indices < 0) or np.any(indices >= self.nao):
            raise ValueError("stationary CUDA page contains invalid AO indices")
        table = self._kind_table(operator, rank)
        selectors = tuple(self.component_ids[indices[:, axis]] for axis in range(rank))
        kinds = table[selectors]
        if np.any(kinds < 0):
            raise ValueError(
                "stationary CUDA page requests an unavailable derivative kind"
            )
        primitive_work = np.prod(
            self.aos[indices, 2].astype(np.int64),
            axis=1,
            dtype=np.int64,
        )
        if np.any(primitive_work > self.page_work_budget):
            raise ValueError(
                "stationary CUDA descriptor exceeds primitive page work budget"
            )

        self._pack_integral_descriptors(
            source, indices, kinds, primitive_work, nucleus, float(charge)
        )

    def _pack_integral_descriptors(
        self,
        source: int,
        indices: np.ndarray,
        kinds: np.ndarray,
        primitive_work: np.ndarray,
        nucleus: int | None,
        charges: float | np.ndarray,
    ) -> None:
        """Share scalar-compatible capacity/work flush boundaries across producers."""
        rank = indices.shape[1]
        scalar_charge = np.ndim(charges) == 0
        offset = 0
        while offset < len(indices):
            if self.used == len(self.tasks):
                self.flush()
            descriptor_room = len(self.tasks) - self.used
            work_room = self.page_work_budget - self.pending_primitive_records
            if work_room <= 0:
                self.flush()
                continue
            candidate = primitive_work[offset : offset + descriptor_room]
            cumulative = np.cumsum(candidate, dtype=np.int64)
            count = int(np.searchsorted(cumulative, work_room, side="right"))
            if count == 0:
                self.flush()
                continue

            begin, end = self.used, self.used + count
            source_begin, source_end = offset, offset + count
            tasks = self.tasks[begin:end]
            tasks.fill(-1)
            tasks[:, 0] = kinds[source_begin:source_end]
            tasks[:, 1] = int(source)
            tasks[:, 2] = rank
            tasks[:, 3] = -1 if nucleus is None else int(nucleus)
            tasks[:, 4 : 4 + rank] = indices[source_begin:source_end]
            selected_work = primitive_work[source_begin:source_end]
            tasks[:, 8] = selected_work
            self.charges[begin:end] = (
                charges if scalar_charge else charges[source_begin:source_end]
            )
            self.used = end
            self.pending_primitive_records += int(np.sum(selected_work, dtype=np.int64))
            self.bulk_pack_chunks += 1
            self.bulk_packed_descriptors += count
            offset = source_end

    def _append_task(
        self,
        kind: int,
        source: int,
        rank: int,
        indices: tuple[int, ...],
        primitive_work: int,
        nucleus: typing.Any,
        charge: float,
    ) -> None:
        if primitive_work > self.page_work_budget:
            raise ValueError(
                "stationary CUDA descriptor exceeds primitive page work budget"
            )
        if (
            self.used == len(self.tasks)
            or self.pending_primitive_records + primitive_work > self.page_work_budget
        ):
            self.flush()
        task = self.tasks[self.used]
        task.fill(-1)
        task[:4] = (
            kind,
            source,
            rank,
            -1 if nucleus is None else int(nucleus),
        )
        task[4 : 4 + rank] = indices
        task[8] = primitive_work
        self.charges[self.used] = charge
        self.used += 1
        self.pending_primitive_records += primitive_work
        self.scalar_packed_descriptors += 1

    def nuclear(self, a: typing.Any, b: typing.Any, charges: typing.Any) -> None:
        self.flush()
        kind = self.kinds["nuclear", ()]
        if self.component_mode:
            kind = encode_stationary_derivative_kind(
                kind,
                derivative_binding("nuclear", ()),
                rank=2,
                has_nucleus=False,
            )
        self._call(
            "stationary_nuclear",
            self.handle,
            kind,
            int(a),
            int(b),
            float(charges[a]),
            float(charges[b]),
        )

    def nuclear_all(self, charges: typing.Any) -> None:
        """Submit every nuclear pair in deterministic atom-major order with one gate."""
        self.flush()
        charges = _checked(charges, (self.natom,))
        kind = self.kinds["nuclear", ()]
        if self.component_mode:
            kind = encode_stationary_derivative_kind(
                kind,
                derivative_binding("nuclear", ()),
                rank=2,
                has_nucleus=False,
            )
        tail = [ct.c_char_p, ct.c_size_t]
        self.library.stationary_nuclear_all.argtypes = [
            ct.c_void_p,
            ct.c_uint,
            _DOUBLE,
            ct.c_size_t,
            *tail,
        ]
        self._call(
            "stationary_nuclear_all",
            self.handle,
            kind,
            _ptr(charges),
            self.natom,
        )

    def geometry(
        self,
        task: typing.Any,
        owners: typing.Any,
        weights: typing.Any,
        raw: typing.Any,
        *,
        functional: typing.Any = None,
        pbe: typing.Any = None,
    ) -> None:
        """Enqueue one semilocal geometry tile on the borrowed grid stream.

        Production execution defers the host error/synchronization gate until
        drain_geometry(). Detailed device profiling keeps the legacy synchronous
        call so its per-phase event timings remain attributable.
        """
        view = task.view
        if task._owner.device_id != self.device:
            raise ValueError("stationary/grid current owner device mismatch")
        self.borrowed_streams.add(view.stream)
        owners = _checked(owners, (view.npoint,), np.int64)
        weights = _checked(weights, (view.npoint,))
        raw = _checked(raw, (view.npoint,))
        if functional is None:
            if type(pbe) is not bool:
                raise TypeError(
                    "stationary geometry requires a registered functional code or pbe bool"
                )
            functional = int(pbe)
        elif pbe is not None:
            raise ValueError("specify functional or pbe, not both")
        if (
            type(functional) is not int
            or functional not in _REGISTERED_STATIONARY_CODES
        ):
            raise ValueError("unsupported stationary semilocal functional")
        work = task.density_jets(_stationary_density_jet_count(functional))
        self._call(
            "stationary_geometry"
            if self.profile_device
            else "stationary_geometry_enqueue",
            self.handle,
            ct.byref(view),
            work,
            _ptr(owners),
            _ptr(weights),
            _ptr(raw),
        )

    def geometry_molecular(
        self,
        task: typing.Any,
        owner_offset: typing.Any,
        points_per_atom: typing.Any,
        weights: typing.Any,
        raw: typing.Any,
        *,
        functional: typing.Any = None,
        pbe: typing.Any = None,
    ) -> None:
        """Consume atom-major molecular-grid ownership without an owner upload."""
        view = task.view
        if task._owner.device_id != self.device:
            raise ValueError("stationary/grid current owner device mismatch")
        if (
            type(owner_offset) is not int
            or owner_offset < 0
            or type(points_per_atom) is not int
            or points_per_atom < 0
            or (points_per_atom == 0 and not hasattr(self, "_grid_offsets"))
        ):
            raise ValueError("invalid molecular-grid owner interval")
        self.borrowed_streams.add(view.stream)
        weights = _checked(weights, (view.npoint,))
        raw = _checked(raw, (view.npoint,))
        if functional is None:
            if type(pbe) is not bool:
                raise TypeError(
                    "stationary geometry requires a registered functional code or pbe bool"
                )
            functional = int(pbe)
        elif pbe is not None:
            raise ValueError("specify functional or pbe, not both")
        if (
            type(functional) is not int
            or functional not in _REGISTERED_STATIONARY_CODES
        ):
            raise ValueError("unsupported stationary semilocal functional")
        if self.profile_device:
            owners = self._molecular_owners(owner_offset, view.npoint, points_per_atom)
            self.geometry(task, owners, weights, raw, functional=functional)
            return
        work = task.density_jets(_stationary_density_jet_count(functional))
        self._call(
            "stationary_geometry_molecular_enqueue",
            self.handle,
            ct.byref(view),
            work,
            owner_offset,
            points_per_atom,
            _ptr(weights),
            _ptr(raw),
        )

    @staticmethod
    def _device_pointer(value: typing.Any, label: str) -> ct.c_void_p:
        if isinstance(value, int):
            pointer = ct.c_void_p(value)
        elif isinstance(value, ct.c_void_p):
            pointer = value
        else:
            try:
                pointer = ct.cast(value, ct.c_void_p)
            except (TypeError, ValueError) as error:
                raise TypeError(f"{label} requires a device pointer") from error
        if not pointer.value:
            raise ValueError(f"{label} device pointer is null")
        return pointer

    @property
    def supports_resident_grid_chunk(self) -> bool:
        """A strict dense window can use the private native runner."""
        return (
            not self.profile_device
            and not self.fp32_geometry_requested
            and hasattr(self.library, "stationary_geometry_resident_chunk_v1")
        )

    @property
    def supports_resident_indexed_grid_chunk(self) -> bool:
        """Require strict geometry and the indexed work-receipt ABI."""
        return self.supports_resident_grid_chunk and hasattr(
            self.library, "stationary_geometry_resident_indexed_chunk_v1"
        )

    def geometry_resident_grid_chunk(
        self,
        grid: typing.Any,
        resident: typing.Any,
        begin: int,
        count: int,
        points_per_atom: int,
        ingredients: typing.Any,
        functional: int,
        *,
        ao_maps: typing.Any = None,
    ) -> None:
        """Submit one admitted device window, borrowing neither view on return."""
        if grid.device_id != self.device or resident.device != self.device:
            raise ValueError("stationary/grid current owner device mismatch")
        indexed = ao_maps is not None
        symbol = (
            "stationary_geometry_resident_indexed_chunk_v1"
            if indexed
            else "stationary_geometry_resident_chunk_v1"
        )
        submit = getattr(self.library, symbol)
        submit.argtypes = [
            ct.c_void_p,
            ct.c_void_p,
            _DOUBLE,
            _DOUBLE,
            _DOUBLE,
            ct.c_size_t,
            ct.c_size_t,
            ct.c_size_t,
            ct.c_size_t,
            ct.c_uint,
            ct.c_int,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_void_p,
            *([ct.c_char_p, ct.POINTER(ct.c_uint64), ct.c_size_t] if indexed else []),
            ct.POINTER(ct.c_size_t),
            ct.POINTER(ct.c_char),
            ct.c_size_t,
        ]
        submit.restype = ct.c_int
        stream = ct.c_size_t()
        work = (ct.c_uint64 * 7)() if indexed else None
        map_lease = (
            ao_maps.stationary_window(grid, resident, begin, count)
            if indexed
            else nullcontext()
        )
        with (
            map_lease as identity,
            grid._borrow_stationary_runner(ingredients, indexed=indexed) as (
                handle,
                functions,
            ),
        ):
            self._call(
                symbol,
                self.handle,
                handle,
                ct.cast(resident.points, _DOUBLE),
                ct.cast(resident.weights, _DOUBLE),
                ct.cast(resident.atomic_weights, _DOUBLE),
                begin,
                count,
                grid.plan.tile_points,
                points_per_atom,
                _stationary_density_jet_count(functional),
                int(self.restricted_point_requested),
                *functions,
                *((identity, work, len(work)) if work is not None else ()),
                ct.byref(stream),
            )
            if not stream.value:
                raise RuntimeError("stationary native grid window returned no stream")
            if work is not None:
                ao_maps.record_stationary_window(count, tuple(work))
        self.borrowed_streams.add(stream.value)

    def geometry_molecular_resident_weights(
        self,
        task: typing.Any,
        owner_offset: typing.Any,
        points_per_atom: typing.Any,
        device_weights: typing.Any,
        host_weights: typing.Any,
        device_raw: typing.Any,
        host_raw: typing.Any,
        *,
        functional: typing.Any = None,
        pbe: typing.Any = None,
    ) -> None:
        """Consume resident weights; experimental FP32 requires a live density proof.

        The explicit candidate does not silently widen if the transport or
        producer is missing. Its caller owns complete-endpoint qualification
        and any bounded strict retry; external nonlocal seeds stay strict.
        """
        view = task.view
        if task._owner.device_id != self.device:
            raise ValueError("stationary/grid current owner device mismatch")
        if (
            type(owner_offset) is not int
            or owner_offset < 0
            or type(points_per_atom) is not int
            or points_per_atom < 0
            or (points_per_atom == 0 and not hasattr(self, "_grid_offsets"))
        ):
            raise ValueError("invalid molecular-grid owner interval")
        self.borrowed_streams.add(view.stream)
        device_weights = self._device_pointer(
            device_weights, "resident molecular-grid weights"
        )
        device_raw = self._device_pointer(
            device_raw, "resident molecular-grid atomic measures"
        )
        if functional is None:
            if type(pbe) is not bool:
                raise TypeError(
                    "stationary geometry requires a registered functional code or pbe bool"
                )
            functional = int(pbe)
        elif pbe is not None:
            raise ValueError("specify functional or pbe, not both")
        if (
            type(functional) is not int
            or functional not in _REGISTERED_STATIONARY_CODES
        ):
            raise ValueError("unsupported stationary semilocal functional")
        if self.profile_device:
            self.geometry_molecular(
                task,
                owner_offset,
                points_per_atom,
                _checked(host_weights, (view.npoint,)),
                _checked(host_raw, (view.npoint,)),
                functional=functional,
            )
            return
        jets = _stationary_density_jet_count(functional)
        binding = getattr(task, "density_jets_binding", None)
        if getattr(self, "fp32_geometry_requested", False):
            if binding is None:
                raise _Fp32GeometryUnavailable(
                    "FP32 geometry requires a current density binding"
                )
            work, flags = binding(jets)
            self._call(
                "stationary_geometry_molecular_resident_weights_fp32_enqueue_v1",
                self.handle,
                ct.byref(view),
                work,
                owner_offset,
                points_per_atom,
                device_weights,
                ct.cast(device_raw, _DOUBLE),
                view.generation,
                flags,
            )
            return
        restricted_enqueue = getattr(
            self.library,
            "stationary_geometry_molecular_resident_weights_enqueue_v2",
            None,
        )
        if (
            getattr(self, "restricted_point_requested", False)
            and restricted_enqueue is not None
            and binding is not None
        ):
            work, flags = binding(jets)
            self._call(
                "stationary_geometry_molecular_resident_weights_enqueue_v2",
                self.handle,
                ct.byref(view),
                work,
                owner_offset,
                points_per_atom,
                device_weights,
                ct.cast(device_raw, _DOUBLE),
                view.generation,
                flags,
            )
            return
        work = task.density_jets(jets)
        self._call(
            "stationary_geometry_molecular_resident_weights_enqueue",
            self.handle,
            ct.byref(view),
            work,
            owner_offset,
            points_per_atom,
            device_weights,
            ct.cast(device_raw, _DOUBLE),
        )

    def geometry_external_device_molecular_resident_weights(
        self,
        task: typing.Any,
        owner_offset: typing.Any,
        points_per_atom: typing.Any,
        device_weights: typing.Any,
        host_weights: typing.Any,
        device_raw: typing.Any,
        host_raw: typing.Any,
        external_device: typing.Any,
        external_stride: typing.Any,
        external_offset: typing.Any = 0,
    ) -> None:
        """Borrow resident partition weights and resident nonlocal force seeds."""
        view = task.view
        if task._owner.device_id != self.device:
            raise ValueError("stationary/grid current owner device mismatch")
        if (
            type(owner_offset) is not int
            or owner_offset < 0
            or type(points_per_atom) is not int
            or points_per_atom < 0
            or (points_per_atom == 0 and not hasattr(self, "_grid_offsets"))
        ):
            raise ValueError("invalid molecular-grid owner interval")
        self.borrowed_streams.add(view.stream)
        device_weights = self._device_pointer(
            device_weights, "resident molecular-grid weights"
        )
        device_raw = self._device_pointer(
            device_raw, "resident molecular-grid atomic measures"
        )
        external_device = self._device_pointer(
            external_device, "resident nonlocal seeds"
        )
        if type(external_stride) is not int or type(external_offset) is not int:
            raise TypeError("resident nonlocal seed stride/offset must be integers")
        if (
            external_stride <= 0
            or external_offset < 0
            or external_offset > external_stride
            or view.npoint > external_stride - external_offset
        ):
            raise ValueError("resident nonlocal seed tile exceeds its strided owner")
        if self.profile_device:
            self.geometry_external_device_molecular(
                task,
                owner_offset,
                points_per_atom,
                _checked(host_weights, (view.npoint,)),
                _checked(host_raw, (view.npoint,)),
                external_device,
                external_stride,
                external_offset,
            )
            return
        work = task.density_jets(4)
        self._call(
            "stationary_geometry_external_device_molecular_resident_weights_enqueue",
            self.handle,
            ct.byref(view),
            work,
            owner_offset,
            points_per_atom,
            device_weights,
            ct.cast(device_raw, _DOUBLE),
            external_device,
            external_stride,
            external_offset,
        )

    def geometry_external_device_molecular(
        self,
        task: typing.Any,
        owner_offset: typing.Any,
        points_per_atom: typing.Any,
        weights: typing.Any,
        raw: typing.Any,
        external_device: typing.Any,
        external_stride: typing.Any,
        external_offset: typing.Any = 0,
    ) -> None:
        """Borrow resident nonlocal seeds with implicit atom-major grid owners."""
        view = task.view
        if task._owner.device_id != self.device:
            raise ValueError("stationary/grid current owner device mismatch")
        if (
            type(owner_offset) is not int
            or owner_offset < 0
            or type(points_per_atom) is not int
            or points_per_atom < 0
            or (points_per_atom == 0 and not hasattr(self, "_grid_offsets"))
        ):
            raise ValueError("invalid molecular-grid owner interval")
        self.borrowed_streams.add(view.stream)
        weights = _checked(weights, (view.npoint,))
        raw = _checked(raw, (view.npoint,))
        if type(external_stride) is not int or type(external_offset) is not int:
            raise TypeError("resident nonlocal seed stride/offset must be integers")
        if (
            external_stride <= 0
            or external_offset < 0
            or external_offset > external_stride
            or view.npoint > external_stride - external_offset
        ):
            raise ValueError("resident nonlocal seed tile exceeds its strided owner")
        if isinstance(external_device, int):
            external_device = ct.c_void_p(external_device)
        elif not isinstance(external_device, ct.c_void_p):
            try:
                external_device = ct.cast(external_device, ct.c_void_p)
            except (TypeError, ValueError) as error:
                raise TypeError(
                    "resident nonlocal seeds require a device pointer"
                ) from error
        if not external_device.value:
            raise ValueError("resident nonlocal seed device pointer is null")
        if self.profile_device:
            owners = self._molecular_owners(owner_offset, view.npoint, points_per_atom)
            self.geometry_external_device(
                task,
                owners,
                weights,
                raw,
                external_device,
                external_stride,
                external_offset,
            )
            return
        work = task.density_jets(4)
        self._call(
            "stationary_geometry_external_device_molecular_enqueue",
            self.handle,
            ct.byref(view),
            work,
            owner_offset,
            points_per_atom,
            _ptr(weights),
            _ptr(raw),
            external_device,
            external_stride,
            external_offset,
        )

    def geometry_external_device(
        self,
        task: typing.Any,
        owners: typing.Any,
        weights: typing.Any,
        raw: typing.Any,
        external_device: typing.Any,
        external_stride: typing.Any,
        external_offset: typing.Any = 0,
    ) -> None:
        """Borrow one strided tile from a resident [6, stride] nonlocal seed owner.

        The seed allocation must belong to the same CUDA device and remain alive
        until drain_geometry() when production uses the deferred entry point.
        No seed values cross the host boundary here; the device kernel validates
        all six seed fields before consuming them.
        """
        view = task.view
        if task._owner.device_id != self.device:
            raise ValueError("stationary/grid current owner device mismatch")
        self.borrowed_streams.add(view.stream)
        owners = _checked(owners, (view.npoint,), np.int64)
        weights = _checked(weights, (view.npoint,))
        raw = _checked(raw, (view.npoint,))
        if type(external_stride) is not int or type(external_offset) is not int:
            raise TypeError("resident nonlocal seed stride/offset must be integers")
        if (
            external_stride <= 0
            or external_offset < 0
            or external_offset > external_stride
            or view.npoint > external_stride - external_offset
        ):
            raise ValueError("resident nonlocal seed tile exceeds its strided owner")
        if isinstance(external_device, int):
            external_device = ct.c_void_p(external_device)
        elif not isinstance(external_device, ct.c_void_p):
            try:
                external_device = ct.cast(external_device, ct.c_void_p)
            except (TypeError, ValueError) as error:
                raise TypeError(
                    "resident nonlocal seeds require a device pointer"
                ) from error
        if not external_device.value:
            raise ValueError("resident nonlocal seed device pointer is null")
        work = task.density_jets(4)
        self._call(
            (
                "stationary_geometry_external_device"
                if self.profile_device
                else "stationary_geometry_external_device_enqueue"
            ),
            self.handle,
            ct.byref(view),
            work,
            _ptr(owners),
            _ptr(weights),
            _ptr(raw),
            external_device,
            external_stride,
            external_offset,
        )

    def drain_geometry(self) -> None:
        """Complete all queued semilocal geometry tiles with one error/sync gate."""
        self._call("stationary_geometry_drain", self.handle)

    def finish(self) -> typing.Any:
        self.flush()
        out = np.empty((len(self.source_names), self.natom, 3))
        self._call("stationary_finish", self.handle, _ptr(out), out.size)
        return {name: out[i] for i, name in enumerate(self.source_names)}

    def finish_span(self, names: typing.Iterable[str]) -> typing.Any:
        """Publish one contiguous source interval without downloading unused sources."""
        self.flush()
        names = tuple(names)
        if not names:
            raise ValueError("stationary source span must not be empty")
        if len(names) != len(set(names)):
            raise ValueError("stationary source span contains duplicate names")
        try:
            indices = tuple(self.source_names.index(name) for name in names)
        except ValueError as error:
            raise ValueError(
                "stationary source span contains an unknown source"
            ) from error
        start = indices[0]
        if indices != tuple(range(start, start + len(names))):
            raise ValueError(
                "stationary source span must be contiguous and in runtime order"
            )
        out = np.empty((len(names), self.natom, 3))
        self._call(
            "stationary_finish_span",
            self.handle,
            start,
            len(names),
            _ptr(out),
            out.size,
        )
        return dict(zip(names, out, strict=True))

    def reduced(self) -> typing.Any:
        """Return the complete plan-ordered all-electron sum reduced on CUDA."""
        out = np.empty((self.natom, 3))
        self._call("stationary_finish_reduced", self.handle, _ptr(out), out.size)
        return out

    def metrics(self) -> typing.Any:
        point_metrics = getattr(
            self.library, "stationary_point_binding_metrics_v1", None
        )
        point_values = (ct.c_uint64 * 5)()
        if point_metrics is not None:
            point_metrics.argtypes = [
                ct.c_void_p,
                ct.POINTER(ct.c_uint64),
                ct.c_size_t,
            ]
            if point_metrics(self.handle, point_values, 5):
                raise RuntimeError("stationary point binding metrics unavailable")
        zero_metrics = getattr(
            self.library, "stationary_becke_zero_seed_metrics_v1", None
        )
        zero_values = (ct.c_uint64 * 2)()
        if zero_metrics is not None:
            zero_metrics.argtypes = [
                ct.c_void_p,
                ct.POINTER(ct.c_uint64),
                ct.c_size_t,
            ]
            if zero_metrics(self.handle, zero_values, 2):
                raise RuntimeError("stationary Becke zero-seed metrics unavailable")
        values = (ct.c_uint64 * 24)()
        if self.library.stationary_metrics(self.handle, values, 24):
            raise RuntimeError("stationary metrics unavailable")
        metrics = dict(
            zip(
                (
                    "owned_device_bytes",
                    "h2d_bytes",
                    "d2h_bytes",
                    "launches",
                    "primitive_records",
                    "xc_points",
                    "grid_pair_visits",
                    "stream",
                    "task_descriptors",
                    "task_batches",
                    "h2d_calls",
                    "d2h_calls",
                    "synchronizations",
                    "geometry_batches",
                    "geometry_lane_capacity",
                    "geometry_threads",
                    "geometry_scratch_bytes",
                    "geometry_peak_lanes",
                    "center_geometry_bytes",
                    "center_distance_evaluations",
                    "center_geometry_preparations",
                    "becke_threads_per_point",
                    "becke_shared_bytes",
                    "becke_pair_state_evaluations",
                ),
                values,
                strict=True,
            )
        )
        metrics["restricted_point_requested"] = int(
            getattr(self, "restricted_point_requested", False)
        )
        precision_metrics = getattr(
            self.library, "stationary_geometry_precision_metrics_v1", None
        )
        if precision_metrics is not None:
            precision_metrics.argtypes = [
                ct.c_void_p,
                ct.POINTER(ct.c_uint64),
                ct.c_size_t,
            ]
            precision_values = (ct.c_uint64 * 3)()
            if precision_metrics(self.handle, precision_values, 3):
                raise RuntimeError("stationary geometry precision metrics unavailable")
            metrics.update(
                zip(
                    (
                        "fp32_geometry_capable",
                        "fp32_geometry_batches",
                        "fp32_geometry_points",
                    ),
                    precision_values,
                    strict=True,
                )
            )
        if point_metrics is not None:
            metrics["restricted_point_capable"] = int(point_values[0])
            metrics.update(
                zip(
                    (
                        "pbe0_restricted_point_capable",
                        "restricted_point_batches",
                        "restricted_point_count",
                        "general_point_batches",
                        "general_point_count",
                    ),
                    point_values,
                    strict=True,
                )
            )
        metrics["primitive_batches"] = metrics["task_batches"]
        if zero_metrics is not None:
            metrics["becke_zero_seed_elision_enabled"] = bool(zero_values[0])
            metrics["becke_zero_seed_points"] = int(zero_values[1])
        phased_metrics = getattr(
            self.library, "stationary_phased_becke_metrics_v1", None
        )
        if phased_metrics is not None:
            phased_metrics.argtypes = [
                ct.c_void_p,
                ct.POINTER(ct.c_uint64),
                ct.c_size_t,
            ]
            phased_values = (ct.c_uint64 * 2)()
            if phased_metrics(self.handle, phased_values, 2):
                raise RuntimeError("stationary phased Becke metrics unavailable")
            metrics["phased_becke_bytes"], metrics["phased_becke_batches"] = (
                phased_values
            )
        primitive_metrics = getattr(
            self.library, "stationary_becke_primitive_metrics_v1", None
        )
        if primitive_metrics is not None:
            primitive_metrics.argtypes = [
                ct.c_void_p,
                ct.POINTER(ct.c_uint64),
                ct.c_size_t,
            ]
            primitive_values = (ct.c_uint64 * 4)()
            if primitive_metrics(self.handle, primitive_values, 4):
                raise RuntimeError("stationary Becke primitive metrics unavailable")
            metrics.update(
                zip(
                    (
                        "becke_primitive_requested",
                        "becke_primitive_selected",
                        "becke_primitive_batches",
                        "becke_primitive_reverse_pair_visits",
                    ),
                    primitive_values,
                    strict=True,
                )
            )
        scaled_metrics = getattr(
            self.library, "stationary_becke_binary_scaled_metrics_v1", None
        )
        if scaled_metrics is not None:
            scaled_metrics.argtypes = [
                ct.c_void_p,
                ct.POINTER(ct.c_uint64),
                ct.c_size_t,
            ]
            scaled_values = (ct.c_uint64 * 6)()
            if scaled_metrics(self.handle, scaled_values, 6):
                raise RuntimeError("stationary binary-scaled Becke metrics unavailable")
            metrics.update(
                zip(
                    (
                        "becke_binary_scaled_requested",
                        "becke_binary_scaled_selected",
                        "becke_binary_scaled_batches",
                        "becke_binary_scaled_points",
                        "becke_binary_scaled_phased_bytes",
                        "becke_binary_scaled_cooperative_normalize",
                    ),
                    scaled_values,
                    strict=True,
                )
            )
        becke_counters = getattr(
            self.library, "stationary_becke_phase_metrics_v1", None
        )
        if becke_counters is not None:
            becke_counters.argtypes = [
                ct.c_void_p,
                ct.POINTER(ct.c_uint64),
                ct.c_size_t,
            ]
            becke_values = (ct.c_uint64 * len(_BECKE_PHASE_COUNTER_NAMES))()
            if becke_counters(self.handle, becke_values, len(becke_values)):
                raise RuntimeError("stationary Becke phase counters unavailable")
            metrics.update(zip(_BECKE_PHASE_COUNTER_NAMES, becke_values, strict=True))
        analytic_metrics = getattr(
            self.library, "stationary_becke_analytic_metrics_v1", None
        )
        if analytic_metrics is not None:
            # Older artifacts omit the analytic route and keep phased batches.
            analytic_metrics.argtypes = [
                ct.c_void_p,
                ct.POINTER(ct.c_uint64),
                ct.c_size_t,
            ]
            analytic_values = (ct.c_uint64 * 4)()
            if analytic_metrics(self.handle, analytic_values, 4):
                raise RuntimeError("stationary analytic Becke metrics unavailable")
            metrics["becke_analytic_requested"] = int(analytic_values[0])
            metrics.update(
                zip(_BECKE_ANALYTIC_COUNTER_NAMES, analytic_values[1:], strict=True)
            )
            if zero_metrics is not None:
                elided_pairs = (
                    metrics["becke_zero_seed_points"]
                    * self.natom
                    * (self.natom - 1)
                    // 2
                )
                evaluated_pairs = metrics["becke_pair_primal_visits"] - elided_pairs
                metrics["becke_primal_evaluated_pair_visits"] = evaluated_pairs
                metrics["becke_reverse_evaluated_pair_visits"] = evaluated_pairs
                metrics["becke_gather_evaluated_incident_visits"] = 2 * evaluated_pairs
                metrics["becke_elided_primal_pair_panel_write_bytes"] = (
                    32 * elided_pairs
                )
                metrics["becke_elided_reverse_pair_panel_write_bytes"] = (
                    32 * elided_pairs
                )
                metrics["becke_elided_gather_pair_panel_read_bytes"] = 64 * elided_pairs
            metrics["becke_work_counter_semantics"] = (
                "launched dense domains; evaluated domains subtract exact zero-seed "
                "rows counted on device; failed forces are not accepted work"
            )
            metrics["becke_traffic_model"] = (
                "logical distinct pair-panel values and extra cached directions; "
                "not executed loads or hardware transactions"
            )
        becke_profile = getattr(self.library, "stationary_becke_phase_profile_v1", None)
        metrics["becke_phase_profile_supported"] = becke_profile is not None
        metrics["becke_phase_profile_enabled"] = (
            self.profile_device and becke_profile is not None
        )
        if becke_profile is not None:
            becke_profile.argtypes = [
                ct.c_void_p,
                ct.POINTER(ct.c_double),
                ct.c_size_t,
            ]
            becke_times = (ct.c_double * len(_BECKE_PHASE_NAMES))()
            if becke_profile(self.handle, becke_times, len(becke_times)):
                raise RuntimeError("stationary Becke phase profile unavailable")
            metrics["becke_phase_ms"] = dict(
                zip(_BECKE_PHASE_NAMES, becke_times, strict=True)
            )
            metrics["becke_phase_profile_scope"] = (
                "phased kernels after AO/XC seeds; intrusive per-tile fence "
                "when enabled; generic fallback is not split"
            )
        profile = (ct.c_double * 10)()
        if self.profile_device:
            self.library.stationary_profile_metrics.argtypes = [
                ct.c_void_p,
                ct.POINTER(ct.c_double),
                ct.c_size_t,
            ]
            if self.library.stationary_profile_metrics(self.handle, profile, 10):
                raise RuntimeError("stationary profile metrics unavailable")
        metrics["device_profile_enabled"] = self.profile_device
        metrics["device_phase_ms"] = dict(
            zip(
                (
                    "synchronization_wait_wall",
                    "setup_transfer_and_clear",
                    "setup_validation_kernel",
                    "primitive_h2d",
                    "primitive_derivative_kernel",
                    "primitive_reduction",
                    "geometry_h2d",
                    "geometry_kernel",
                    "geometry_reduction",
                    "final_d2h_wall",
                ),
                profile,
                strict=True,
            )
        )
        return metrics

    def close(self) -> None:
        if self.handle:
            self.library.stationary_destroy(self.handle)
            self.handle = ct.c_void_p()

    def __enter__(self) -> typing.Any:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        if hasattr(self, "handle"):
            self.close()


def _stationary_source_cache_enabled() -> bool:
    """Allow a diagnostic no-source-cache fallback without changing binary reuse."""
    value = os.environ.get("GENERATIVEQC_STATIONARY_SOURCE_CACHE", "1")
    if value not in ("0", "1"):
        raise ValueError("GENERATIVEQC_STATIONARY_SOURCE_CACHE must be 0 or 1")
    return value == "1"


def _native_grid_artifact(library: typing.Any, architecture: str) -> NativeGridLibrary:
    """Defer native-build identity to the admitted grid owner that consumes it.

    No expected digest is supplied by this route. The owner hashes the complete
    current binary before loading; ordinary compiled artifacts remain verified
    against their externally supplied digest. Prepared owners retain the bound
    artifact and rehash it on geometry refresh exactly as before.
    """
    return NativeGridLibrary(Path(library).resolve(), architecture)


def _unique_prepared_artifacts(
    artifacts: tuple[typing.Any, ...],
) -> tuple[typing.Any, ...]:
    """Bind shared compiled kernels once while keeping each tensor slot separate."""
    unique: dict[str, typing.Any] = {}
    for artifact in artifacts:
        key = artifact.metadata["key"]
        previous = unique.get(key)
        if previous is not None:
            if previous.metadata["binary_sha256"] != artifact.metadata["binary_sha256"]:
                raise ValueError(
                    "stationary CUDA artifact key has conflicting binaries"
                )
            continue
        unique[key] = artifact
    return tuple(unique.values())


class PreparedStationaryCudaTopologyMismatch(ValueError):
    """Retained execution is incompatible with the requested scientific topology."""


def _prepare_force_memory(
    source: typing.Any, additional_device_bytes: int
) -> dict[str, int]:
    """Ask the authenticated SCF owner for room before force allocations begin."""
    prepare = getattr(source, "cuda_prepare_force_memory", None)
    return prepare(additional_device_bytes) if callable(prepare) else {}


class PreparedStationaryCudaExecution:
    """Retain method-owned CUDA resources behind the shared prepared-region lease."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._stack: ExitStack | None = None
        self._lease = PreparedExecutionLease()
        self.preparation_seconds = 0.0
        self._resident_ao_maps = None
        self._resident_ao_map_key = None
        self._attempt_source_metrics = None

    @property
    def identity(self) -> str | None:
        return self._lease.identity

    @property
    def host_bound(self) -> int:
        contract = self._lease.contract
        return 0 if contract is None else contract.host_bytes

    @property
    def device_peak_bound(self) -> int:
        contract = self._lease.contract
        return 0 if contract is None else contract.device_bytes

    def _request(
        self,
        *,
        state: typing.Any,
        basis: typing.Any,
        contract: typing.Any,
        plan: typing.Any,
        tensor_plans: typing.Any,
        target: typing.Any,
        aot_directory: typing.Any,
        native_grid_library: typing.Any,
        ecp: bool,
        device: int,
        spec: typing.Any,
        grid_plan: typing.Any,
        source_bytes: int,
        tile_points: int,
        primitive_tile: int,
        integral_terms: int,
        page_work_budget: int,
        ecp_workspace: int = 0,
        resident_ao_cutoff: float | None = None,
        resident_ao_cache_bytes: int = 0,
        resident_ao_producer: str = "sampled-jets",
        resident_ao_max_active_fraction: float = 1.0,
        integral_derivatives: bool = True,
        fp32_semilocal_geometry: bool = False,
    ) -> PreparedExecutionRequest:
        topology = _basis_topology_identity(basis)
        scientific_identity = canonical_hash(
            {
                "plan": plan.identity,
                "method": state.identity.method,
                "family": contract.family,
                "spin": contract.spin,
                "ecp": ecp,
                "topology": topology,
                "backend": state._source.backend,
                "functional": state.identity.functional_identity,
                "regularization": state.identity.regularization_identity,
                "ecp_model": repr(
                    (state._source.ecp_cores, state._source.ecp_terms)
                    if ecp
                    else ("all-electron",)
                ),
                "grid_spec": repr(spec),
            }
        )
        schedule_identity = canonical_hash(
            {
                "partition_iterations": spec.partition_iterations,
                "tile_points": tile_points,
                "primitive_tile": primitive_tile,
                "integral_terms": integral_terms,
                "primitive_page_work_budget": page_work_budget,
                "primitive_integral_derivatives": integral_derivatives,
                "fp32_semilocal_geometry": fp32_semilocal_geometry,
                "pbe0_restricted_point": _resolve_restricted_point_policy(),
                "grid_allocation_bytes": grid_plan.allocation_bytes,
                "grid_features_only": getattr(grid_plan, "features_only", False),
                "resident_ao_cutoff": resident_ao_cutoff,
                "resident_ao_cache_bytes": resident_ao_cache_bytes,
                "resident_ao_producer": resident_ao_producer,
                "resident_ao_max_active_fraction": resident_ao_max_active_fraction,
                "tensor_plans": [
                    (name, value.identity)
                    for name, value in sorted(tensor_plans.items())
                ],
                "aot_directory": (
                    None
                    if aot_directory is None
                    else str(Path(aot_directory).resolve())
                ),
                "native_grid_library": (
                    None
                    if native_grid_library is None
                    else str(Path(native_grid_library).resolve())
                ),
            }
        )
        workspace_identity = canonical_hash(
            {
                "grid_peak_bytes": grid_plan.peak_bytes,
                "source_bytes": source_bytes,
                "ecp_workspace": ecp_workspace,
                "tensor": [
                    (name, value.peak_bytes, value.host_bytes)
                    for name, value in sorted(tensor_plans.items())
                ],
            }
        )
        return PreparedExecutionRequest(
            "stationary-dft-cuda",
            scientific_identity,
            canonical_hash(target.to_payload()),
            schedule_identity,
            workspace_identity,
            device=device,
        )

    def ensure(
        self,
        *,
        state: typing.Any,
        basis: typing.Any,
        contract: typing.Any,
        plan: typing.Any,
        tensor_plans: typing.Any,
        compiler: typing.Any,
        cache: typing.Any,
        aot_directory: typing.Any = None,
        native_grid_library: typing.Any = None,
        target: typing.Any = None,
        requests: typing.Any,
        functional: int,
        ecp: bool,
        device: int,
        spec: typing.Any,
        grid_plan: typing.Any,
        source_bytes: int,
        tile_points: int,
        primitive_tile: int,
        integral_terms: int,
        page_work_budget: int,
        max_device_bytes: int,
        max_host_bytes: int,
        host_bound: int,
        ecp_workspace: int = 0,
        profile_device: bool = False,
        resident_ao_cutoff: float | None = None,
        resident_ao_cache_bytes: int = 0,
        resident_ao_producer: str = "sampled-jets",
        resident_ao_max_active_fraction: float = 1.0,
        integral_derivatives: bool = True,
        fp32_semilocal_geometry: bool = False,
    ) -> None:
        if self._lease.closed:
            raise RuntimeError("prepared stationary CUDA execution is closed")
        if self._lease.running:
            raise RuntimeError("prepared stationary CUDA execution is running")
        if not integral_derivatives and (
            aot_directory is not None
            or ecp
            or requests != (("nuclear", ()),)
            or not stationary_cuda_requires_native_integrals(
                atoms=basis.natom, aos=basis.nao, primitives=basis.nprimitive
            )
        ):
            raise ValueError(
                "pruned primitive roots require mandatory native JIT sources"
            )
        target = compiler.target if target is None else target
        request = self._request(
            state=state,
            basis=basis,
            contract=contract,
            plan=plan,
            tensor_plans=tensor_plans,
            target=target,
            aot_directory=aot_directory,
            native_grid_library=native_grid_library,
            ecp=ecp,
            device=device,
            spec=spec,
            grid_plan=grid_plan,
            source_bytes=source_bytes,
            tile_points=tile_points,
            primitive_tile=primitive_tile,
            integral_terms=integral_terms,
            page_work_budget=page_work_budget,
            ecp_workspace=ecp_workspace,
            resident_ao_cutoff=resident_ao_cutoff,
            resident_ao_cache_bytes=resident_ao_cache_bytes,
            resident_ao_producer=resident_ao_producer,
            resident_ao_max_active_fraction=resident_ao_max_active_fraction,
            integral_derivatives=integral_derivatives,
            fp32_semilocal_geometry=fp32_semilocal_geometry,
        )
        if self._lease.contract is not None:
            try:
                self._lease.require(
                    request,
                    max_host_bytes=max_host_bytes,
                    max_device_bytes=max_device_bytes,
                )
            except PreparedExecutionMismatch as error:
                raise PreparedStationaryCudaTopologyMismatch(
                    "stationary CUDA prepared execution topology changed"
                ) from error
            if getattr(self.sources, "profile_device", False) != profile_device:
                raise PreparedStationaryCudaTopologyMismatch(
                    "stationary CUDA prepared profiling mode changed"
                )
            # Replays retain their force arenas. Only remaining transient work
            # competes with optional SCF values in this phase.
            self.force_memory = _prepare_force_memory(
                state._source, max(0, max_device_bytes - self.device_peak_bound)
            )
            if (
                basis.identity != self._bound_basis_identity
                or self._lease.needs_refresh
            ):
                if any(
                    file_hash(artifact.library) != artifact.metadata["binary_sha256"]
                    for artifact in self.artifacts
                ):
                    raise ValueError("stationary CUDA prepared artifact hash mismatch")
                self.sources.rebind_geometry(basis)
                self._resident_ao_maps = None
                self._resident_ao_map_key = None
                self.grid._rebind_centers(
                    np.ascontiguousarray(
                        basis.packed[: 3 * basis.natom].reshape(basis.natom, 3)
                    )
                )
                self._bound_basis_identity = basis.identity
                self._lease.mark_refresh()
            return

        tensor_peak = sum(value.peak_bytes for value in tensor_plans.values())
        # ECP executes while the prepared grid/source/tensor arenas are live.
        device_peak_bound = (
            grid_plan.peak_bytes + source_bytes + tensor_peak + ecp_workspace
        )
        if resident_ao_producer in {
            "pre-ao-envelope-native-csr",
            "exact-jets-native-bitmask",
        }:
            device_peak_bound += resident_ao_cache_bytes
        if device_peak_bound > max_device_bytes:
            raise ValueError("prepared stationary CUDA device budget exceeded")
        retained_host = host_bound + sum(
            value.host_bytes for value in tensor_plans.values()
        )
        if retained_host > max_host_bytes:
            raise ValueError("prepared stationary CUDA host budget exceeded")

        self.force_memory = _prepare_force_memory(state._source, max_device_bytes)
        started = perf_counter()
        cache = Path(cache)
        _, _, expansions, _ = _layout(basis)
        component_mode = integral_derivatives and _component_mode(expansions)
        stationary_artifact = (
            compile_stationary_cuda(
                lambda: cached_derivative_cuda_source(
                    requests,
                    cache=cache,
                    target=compiler.target,
                    component_domain=_component_domain(expansions)
                    if component_mode
                    else None,
                    enabled=_stationary_source_cache_enabled(),
                ),
                functional=functional,
                plan=plan,
                iterations=spec.partition_iterations,
                compiler=compiler,
                cache=cache,
                primitive_shard_width=CUDA_REQUESTS_PER_UNIT
                if component_mode
                else None,
                cache_generated_sources=_stationary_source_cache_enabled(),
                include_external=bool(plan.range_exchange_sources),
            )
            if aot_directory is None or ecp
            else load_stationary_aot_artifact(
                aot_directory,
                functional=functional,
                spin=contract.spin,
                plan=plan,
                architecture=target.architecture,
                iterations=spec.partition_iterations,
                component_domain=(QUALIFIED_SPD_COMPONENTS if component_mode else None),
            )
        )
        grid_artifact = (
            compile_grid(compiler, cache)
            if native_grid_library is None
            else _native_grid_artifact(native_grid_library, target.architecture)
        )
        tensor_artifacts = {
            name: compile_cuda(value, compiler, cache)
            for name, value in tensor_plans.items()
        }
        stack = ExitStack()
        try:
            source_names = stationary_runtime_sources(
                plan, include_external=bool(plan.range_exchange_sources)
            )
            needs_first = _stationary_density_jet_count(functional) > 1
            # Register the borrowed grid owner first so ExitStack closes the
            # stationary consumer before destroying the CUDA stream it borrows.
            grid = stack.enter_context(
                CudaGrid(
                    basis,
                    grid_artifact,
                    order=2 if needs_first else 1,
                    tile_points=tile_points,
                    budget_bytes=grid_plan.peak_bytes,
                    device_id=device,
                    active_ao_capacity=grid_plan.active_ao_capacity,
                    features_only=getattr(grid_plan, "features_only", False),
                    ingredients=(
                        ("rho", "gradient", "tau") if needs_first else ("rho",)
                    ),
                )
            )
            if isinstance(grid_artifact, NativeGridLibrary):
                grid_artifact = grid.artifact
            sources = stack.enter_context(
                _CudaSources(
                    basis,
                    stationary_artifact,
                    compiler,
                    device,
                    tile_points,
                    primitive_tile,
                    source_bytes,
                    spin_blocks=plan.spin_blocks,
                    source_names=source_names,
                    target=target,
                    page_work_budget=page_work_budget,
                    profile_device=profile_device,
                    integral_derivatives=integral_derivatives,
                    fp32_geometry=fp32_semilocal_geometry,
                )
            )
            tensors = {
                name: stack.enter_context(
                    PreparedCuda(value, tensor_artifacts[name], device=device)
                )
                for name, value in tensor_plans.items()
            }
        except Exception:
            stack.close()
            raise
        try:
            artifacts = _unique_prepared_artifacts(
                (
                    stationary_artifact,
                    grid_artifact,
                    *(tensor_artifacts[name] for name in sorted(tensor_artifacts)),
                )
            )
            self._lease.install(
                request,
                tuple(PreparedArtifactBinding.from_artifact(a) for a in artifacts),
                host_bytes=retained_host,
                device_bytes=device_peak_bound,
            )
        except Exception:
            stack.close()
            raise
        self._stack = stack
        self.sources, self.grid, self.tensors = sources, grid, tensors
        self.stationary_plan = plan
        self.tensor_plans = dict(tensor_plans)
        self.grid_plan = grid_plan
        self.stationary_artifact = stationary_artifact
        self.grid_artifact = grid_artifact
        self.tensor_artifacts = tensor_artifacts
        self.artifacts = artifacts
        self._bound_basis_identity = basis.identity
        self.preparation_seconds = perf_counter() - started
        self.compiled_execution_identity = CompiledExecutionIdentity.from_payloads(
            owner="stationary-cuda",
            request={
                "plan": plan.identity,
                "method": state.identity.method,
                "contract": {
                    "family": contract.family,
                    "spin": contract.spin,
                    "ecp": ecp,
                },
                "basis_topology": _basis_topology_identity(basis),
                "source_backend": state._source.backend,
                "functional": state.identity.functional_identity,
                "regularization": state.identity.regularization_identity,
                "grid": asdict(spec),
                "schedule": {
                    "tile_points": tile_points,
                    "primitive_tile": primitive_tile,
                    "integral_terms": integral_terms,
                    "primitive_page_work_budget": page_work_budget,
                    "grid_allocation_bytes": grid_plan.allocation_bytes,
                    "resident_ao_cutoff": resident_ao_cutoff,
                    "resident_ao_cache_bytes": resident_ao_cache_bytes,
                    "geometry_resources": asdict(sources.resources),
                },
                "tensor_plans": tuple(
                    (name, tensor_plans[name].identity) for name in sorted(tensor_plans)
                ),
            },
            artifacts=tuple(
                {
                    "key": artifact.metadata["key"],
                    "binary_sha256": artifact.metadata["binary_sha256"],
                }
                for artifact in self.artifacts
            ),
            runtime={
                "device": device,
                "target": target.to_payload(),
            },
        )

    def _discard_resources(self) -> None:
        """Drain borrowed streams before invalidating a rejected execution.

        Unlike close(), this keeps the public owner reusable for a bounded
        strict retry. Its next ensure() must re-admit and rebuild all resources.
        The caller holds the execution lock and no source may escape this drain.
        """
        self._resident_ao_maps = None
        self._resident_ao_map_key = None
        if self._stack is not None:
            self._stack.close()
            self._stack = None
        self._lease.invalidate()
        self._attempt_source_metrics = None

    def close(self) -> None:
        with self._lock:
            if not self._lease.closed:
                try:
                    self._discard_resources()
                finally:
                    self._lease.close()

    def __enter__(self) -> typing.Any:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        if hasattr(self, "_lock"):
            self.close()


@contextmanager
def _tensor_execution(
    prepared: PreparedStationaryCudaExecution | None,
    name: str,
    plan: typing.Any,
    compiler: typing.Any,
    cache: typing.Any,
    device: int,
    artifacts: list[typing.Any],
    timeline: _ExclusiveWallTimeline,
) -> typing.Iterator[PreparedCuda]:
    if prepared is not None:
        yield prepared.tensors[name]
        return
    with timeline.phase("artifact_lookup_compile"):
        artifact = compile_cuda(plan, compiler, cache)
    artifacts.append(artifact)
    with timeline.phase("owner_construction"):
        owner = PreparedCuda(plan, artifact, device=device)
    with owner:
        yield owner


def _metric_delta(after: typing.Any, before: typing.Any) -> typing.Any:
    result = dict(after)
    for name in (
        "h2d_bytes",
        "d2h_bytes",
        "launches",
        "primitive_records",
        "xc_points",
        "grid_pair_visits",
        "task_descriptors",
        "task_batches",
    ):
        result[name] = after[name] - before[name]
    for name in (
        "h2d_calls",
        "d2h_calls",
        "synchronizations",
        "primitive_batches",
        "geometry_batches",
        "center_distance_evaluations",
        "center_geometry_preparations",
        "becke_pair_state_evaluations",
        "becke_zero_seed_points",
        "becke_primal_evaluated_pair_visits",
        "becke_reverse_evaluated_pair_visits",
        "becke_gather_evaluated_incident_visits",
        "becke_elided_primal_pair_panel_write_bytes",
        "becke_elided_reverse_pair_panel_write_bytes",
        "becke_elided_gather_pair_panel_read_bytes",
        "phased_becke_batches",
        "becke_binary_scaled_batches",
        "becke_binary_scaled_points",
        "becke_primitive_batches",
        "becke_primitive_reverse_pair_visits",
        "restricted_point_batches",
        "restricted_point_count",
        "general_point_batches",
        "general_point_count",
        "fp32_geometry_batches",
        "fp32_geometry_points",
        *_BECKE_PHASE_COUNTER_NAMES,
        *_BECKE_ANALYTIC_COUNTER_NAMES,
    ):
        if name in after and name in before:
            result[name] = after[name] - before[name]
    if "device_phase_ms" in after and "device_phase_ms" in before:
        result["device_phase_ms"] = {
            name: value - before["device_phase_ms"][name]
            for name, value in after["device_phase_ms"].items()
        }
    if "becke_phase_ms" in after and "becke_phase_ms" in before:
        result["becke_phase_ms"] = {
            name: value - before["becke_phase_ms"][name]
            for name, value in after["becke_phase_ms"].items()
        }
    return result


def _grid_metric_delta(after: typing.Any, before: typing.Any) -> typing.Any:
    result = dict(after)
    for name in (
        "device_ms",
        "input_ms",
        "output_ms",
        "packing_ms",
        "library_ms",
        "kernel_ms",
    ):
        result[name] = after[name] - before[name]
    if "ao_grid_work" in after and "ao_grid_work" in before:
        result["ao_grid_work"] = {
            name: value - before["ao_grid_work"][name]
            for name, value in after["ao_grid_work"].items()
        }
    return result


@dataclass(frozen=True, slots=True)
class _StationaryCudaTileLayout:
    """One complete dry admission, before artifact lookup or native allocation."""

    grid_plan: typing.Any
    tensor_plans: dict[str, typing.Any]
    host_bound: int
    native_integral_host_reserve: int
    ecp_workspace: int
    ecp_pair_samples: int
    native_geometry_reserve: int
    source_resources: typing.Any
    compact_ecp: bool = False


def _plan_stationary_cuda_tile(
    state: typing.Any,
    basis: typing.Any,
    *,
    plan: typing.Any,
    target: CudaTargetInfo,
    needs_first: bool,
    tile_points: int,
    primitive_tile: int,
    integral_terms: int,
    source_names: tuple[str, ...],
    ecp: bool,
    max_device_bytes: int,
    max_host_bytes: int,
    max_ecp_pair_samples: int,
    reserve_active_ao: bool = True,
    features_only: bool = False,
) -> _StationaryCudaTileLayout:
    """Retain the ordinary force owner inventory for each candidate tile.

    These are capacity queries, not native execution or allocations. In
    particular, a larger AO tile cannot borrow the concurrently live integral
    provider's allowance, hide host staging, or bypass the ECP work guard.
    """
    na, n = basis.natom, basis.nao
    grid_plan = plan_tiles(
        basis,
        backend="cuda",
        order=2 if needs_first else 1,
        tile_points=tile_points,
        # Indexed density preparation owns additional dense packing/validation
        # buffers. A consumer without AO maps must use the dense contract, so
        # unused optional storage cannot exclude an otherwise bounded force.
        active_ao_capacity=n if reserve_active_ao else None,
        features_only=features_only,
        budget_bytes=max_device_bytes,
    )
    # Admit the bounded fallback first. Optional lane expansion uses only the
    # space left after every other retained force owner has been planned.
    minimum_source_bytes = stationary_cuda_allocation_bytes(
        atoms=na,
        aos=n,
        primitives=basis.nprimitive,
        points=tile_points,
        tasks=primitive_tile,
        spins=plan.spin_blocks,
        sources=len(source_names),
        geometry_lanes=min(32, tile_points),
    )
    available = max_device_bytes - grid_plan.peak_bytes - minimum_source_bytes
    if available <= 0:
        raise ValueError("stationary additional-device budget exceeded")
    tensor_plans = {}
    if ecp:
        tensor_plans["reduction"] = plan_cuda(
            plan.reduction_program(atoms=na), target, max_bytes=available
        )
    # Conservative numeric-array bound: compact task pages/sort staging, resident
    # topology mirrors, D/W admission copies, adapter staging, cached Cartesian
    # derivative-kind lookup tables, candidate/publication copies, and tile owners.
    # The component producer reserves 48 additional task-capacity words of
    # transient mixed-radix scratch and seven retained words per public AO even
    # when the scalar fallback is selected. An environment change cannot evade
    # prepared-owner admission. No page-times-Cartesian-fanout storage is retained.
    # Compiler objects, Python headers and the caller's existing SCF snapshot
    # are explicit exclusions, as in the reused grid/TensorIR resource contracts.
    host_bound = (
        grid_plan.host_bytes
        + 8
        * (
            82 * primitive_tile
            + 4 * plan.spin_blocks * n * n
            + 120 * na
            + 12 * (len(source_names) - len(_SOURCE_NAMES)) * na
            + 26 * integral_terms
            + len(COMPONENT_LABELS) ** 4
            + 3 * len(COMPONENT_LABELS) ** 2
            + 3 * tile_points
            + 2 * basis.nprimitive
            + 11 * n
            + 80
        )
        + max((tp.host_bytes for tp in tensor_plans.values()), default=0)
    )
    # The shared Direct provider can use its explicit paired one-electron
    # fallback while these force owners coexist. Charge that host staging as
    # well as reserving its device allowance below; incidental grid-plan slack
    # is not a concurrent-owner resource contract. Retained SCF/snapshot storage
    # remains outside this additional-consumer bound.
    native_integral_host_reserve = (
        stationary_native_pair_reserve(atoms=na, aos=n, primitives=basis.nprimitive)
        if not ecp
        and not bool(getattr(state._source, "density_fitted", False))
        and callable(getattr(state._source, "cuda_integral_derivatives", None))
        else 0
    )
    host_bound += native_integral_host_reserve
    if host_bound > max_host_bytes:
        raise ValueError("stationary additional-host byte budget exceeded")
    ecp_workspace = ecp_pair_samples = 0
    compact_ecp = False
    if ecp:
        from generativeqc_compiler.integral.ecp_policy import (
            COARSE_POLAR_POINTS,
            COARSE_RADIAL_POINTS,
            REFINED_POLAR_POINTS,
            REFINED_RADIAL_POINTS,
        )

        from .resources_hf import _ecp_workspace

        active_pairs = sum(core > 0 for core in state._source.ecp_cores) * (
            n * (n + 1) // 2
        )
        ecp_pair_samples = (
            active_pairs
            * 2
            * (
                COARSE_RADIAL_POINTS * COARSE_POLAR_POINTS**2
                + REFINED_RADIAL_POINTS * REFINED_POLAR_POINTS**2
            )
        )
        if ecp_pair_samples > max_ecp_pair_samples:
            raise ValueError("ECP quadrature pair-sample work budget exceeded")
        # The native checked grids scan every term once per radial/AO pair,
        # including terms that belong to a different ECP center.
        term_count = len(state._source.ecp_terms)
        term_visits = (
            active_pairs * (COARSE_RADIAL_POINTS + REFINED_RADIAL_POINTS) * term_count
        )
        if term_visits > max_ecp_pair_samples:
            raise ValueError("ECP radial term work budget exceeded")
        quote = getattr(state._source, "cuda_ecp_gradient_capacity", None)
        capacity = quote() if callable(quote) else None
        if capacity is not None:
            compact_ecp = True
            ecp_workspace, ecp_host = capacity
            # The provider charge includes its staged result; the caller's
            # compact array and immutable copy are distinct publications.
            host_bound += ecp_host + 96 * na
        else:
            ecp_workspace = _ecp_workspace(
                {
                    "atoms": na,
                    "orbital": {
                        "nbf": n,
                        "cartesian_nbf": n,
                        "primitives": basis.nprimitive,
                        "ecp_terms": term_count,
                    },
                },
                cuda=True,
                library=getattr(state._source, "_library", None),
            )
            for name in ("ecp_local", "ecp_nonlocal"):
                tensor_plans[name] = plan_cuda(
                    plan.integral_block(
                        name, terms=n * n, coordinates=3 * na
                    ).contraction,
                    target,
                    max_bytes=available,
                )
            host_bound += (
                ecp_workspace + 4 * state._source.values.nbytes + 144 * na * n * n
            )
        host_bound += max(t.host_bytes for t in tensor_plans.values())
        if host_bound > max_host_bytes:
            raise ValueError("ECP additional-host byte budget exceeded")
        if ecp_workspace > max_device_bytes:
            raise ValueError("ECP additional-device budget exceeded")
    # Lane expansion is optional: retain the old native provider allowance so
    # a tighter geometry budget cannot disable or OOM an already-admitted
    # prepared integral path. If the old remainder was itself too small, keep
    # all of it and leave that existing provider decision unchanged. The fitted
    # provider has a separate response contract. Only its known snapshot
    # provider can bound the additional one-electron/publication consumer;
    # unknown providers retain their full previously admitted allowance.
    native_geometry_reserve = (
        min(
            max(
                0, available - sum(value.peak_bytes for value in tensor_plans.values())
            ),
            state._source.stationary_integral_device_reserve(
                atoms=na,
                aos=n,
                primitives=basis.nprimitive,
                **({"range_exchange": True} if plan.range_exchange_sources else {}),
            ),
        )
        if not ecp
        and bool(getattr(state._source, "density_fitted", False))
        and callable(getattr(state._source, "stationary_integral_device_reserve", None))
        else max(
            0, available - sum(value.peak_bytes for value in tensor_plans.values())
        )
        if not ecp and bool(getattr(state._source, "density_fitted", False))
        else min(
            max(
                0, available - sum(value.peak_bytes for value in tensor_plans.values())
            ),
            stationary_native_pair_reserve(
                atoms=na, aos=n, primitives=basis.nprimitive
            ),
        )
        if not ecp
        and callable(getattr(state._source, "cuda_integral_derivatives", None))
        else 0
    )
    source_resources = plan_stationary_cuda_resources(
        atoms=na,
        aos=n,
        primitives=basis.nprimitive,
        points=tile_points,
        tasks=primitive_tile,
        spins=plan.spin_blocks,
        sources=len(source_names),
        target=target,
        budget_bytes=max_device_bytes
        - grid_plan.peak_bytes
        - sum(value.peak_bytes for value in tensor_plans.values())
        - native_geometry_reserve,
        phased_becke=_resolve_phased_becke_policy(na, None),
        becke_primitive=bool(_resolve_becke_primitive_policy()),
    )
    return _StationaryCudaTileLayout(
        grid_plan,
        tensor_plans,
        host_bound,
        native_integral_host_reserve,
        ecp_workspace,
        ecp_pair_samples,
        native_geometry_reserve,
        source_resources,
        compact_ecp=compact_ecp,
    )


def _plan_stationary_optional_ao_schedule(
    *,
    grid_points: int,
    tile_points: int | None,
    preferred_tile_points: int,
    requested_maps: bool,
    admit: typing.Callable[[int, bool], tuple[_StationaryCudaTileLayout, typing.Any]],
) -> tuple[_StationaryCudaTileLayout, typing.Any, str | None]:
    """Admit optional indexed storage, retaining the complete dense fallback.

    Both searches are dry and include every concurrent owner's original caps.
    Retrying cannot bypass a grid/work/explicit-tile rejection: dense admission
    rechecks those same constraints. No native allocation or execution is retried.
    """

    def choose(indexed: bool) -> tuple[_StationaryCudaTileLayout, typing.Any]:
        return plan_stationary_cuda_grid_schedule(
            grid_points=grid_points,
            tile_points=tile_points,
            admit=lambda points: admit(points, indexed),
            preferred_tile_points=preferred_tile_points,
        )

    try:
        layout, work = choose(requested_maps)
        return layout, work, None
    except ValueError as error:
        if not requested_maps:
            raise
        indexed_rejection = str(error)
    layout, work = choose(False)
    return layout, work, indexed_rejection


def _stationary_ao_map_reserve(
    cutoff: float | None, requested_bytes: int, host_bound: int, max_host_bytes: int
) -> int:
    """Admit optional mask storage without stealing the dense fallback's budget."""
    if cutoff is not None and (
        type(cutoff) not in (int, float) or not np.isfinite(cutoff) or cutoff <= 0
    ):
        raise ValueError("resident AO cutoff must be finite and positive")
    if type(requested_bytes) is not int or not 0 <= requested_bytes <= 1 << 40:
        raise ValueError("resident AO cache budget must be an integer in [0,2**40]")
    if host_bound > max_host_bytes:
        raise ValueError("stationary additional-host byte budget exceeded")
    return 0 if cutoff is None else min(requested_bytes, max_host_bytes - host_bound)


def _stationary_device_ao_map_reserve(
    layout: _StationaryCudaTileLayout, requested_bytes: int, max_device_bytes: int
) -> int:
    """Keep optional CSR storage out of the native integral provider's reserve.

    Geometry planning already preserves this allowance for the concurrently
    live derivative provider. Spending it on a CSR map afterwards can leave a
    zero provider budget and disable a previously admitted complete force path.
    A declined or smaller map must instead retain the bounded dense fallback.
    """
    dense_device_bound = (
        layout.grid_plan.peak_bytes
        + layout.source_resources.allocation_bytes
        + sum(value.peak_bytes for value in layout.tensor_plans.values())
    )
    available = max_device_bytes - dense_device_bound - layout.native_geometry_reserve
    return min(requested_bytes, max(0, available))


class _ResidentAoMapBinding(typing.Protocol):
    """One optional map allowance retained by any stationary force owner."""

    _resident_ao_maps: typing.Any
    _resident_ao_map_key: tuple[typing.Any, ...] | None


def _stationary_resident_ao_cache(
    prepared: _ResidentAoMapBinding | None,
    grid: typing.Any,
    state: typing.Any,
    resident: typing.Any,
    *,
    cutoff: float | None,
    budget_bytes: int,
    producer: str = "sampled-jets",
    max_active_fraction: float = 1.0,
) -> typing.Any:
    """Bind ordinary or composite force maps to a token-checked resident grid.

    Density-only replay preserves maps. Scientific identity, grid generations,
    derivative layout and omission/resource policy all belong to the binding;
    functional names do not. Disabled selection releases the optional owner.
    """
    if cutoff is None or resident is None:
        if prepared is not None:
            prepared._resident_ao_maps = None
            prepared._resident_ao_map_key = None
        return None
    from ._resident_ao_maps import (
        ResidentAoMapCache,
        ResidentAoMapDomain,
        ResidentDeviceAoMapOwner,
    )

    state._source.check_current()
    domain = ResidentAoMapDomain(
        basis_identity=grid.basis_identity,
        geometry_identity=state.identity.geometry_identity,
        grid_identity=state.identity.grid_identity,
        device=resident.device,
        point_pointer=resident.points,
        point_count=resident.point_count,
        tile_points=grid.plan.tile_points,
        derivative_order=grid.plan.order,
    )
    key = (
        domain,
        id(grid),
        grid.geometry_generation,
        grid.basis_generation,
        float(cutoff),
        budget_bytes,
        producer,
        max_active_fraction,
    )
    owner = None if prepared is None else prepared._resident_ao_maps
    if owner is None or prepared._resident_ao_map_key != key:
        # Drop both references before constructing a replacement: its discovery
        # staging must not coexist with the old maps under a one-cache allowance.
        if prepared is not None:
            prepared._resident_ao_maps = None
            prepared._resident_ao_map_key = None
        owner = None
        owner = (
            ResidentDeviceAoMapOwner(
                grid,
                domain,
                cutoff=cutoff,
                budget_bytes=budget_bytes,
                max_active_fraction=max_active_fraction,
                **(
                    {"producer": producer}
                    if producer == "exact-jets-native-bitmask"
                    else {}
                ),
            )
            if producer in {"pre-ao-envelope-native-csr", "exact-jets-native-bitmask"}
            else ResidentAoMapCache(
                grid,
                domain,
                cutoff=cutoff,
                budget_bytes=budget_bytes,
                producer=producer,
            )
        )
        if prepared is not None:
            prepared._resident_ao_maps = owner
            prepared._resident_ao_map_key = key
    owner.reset_work()
    return owner


def _validate_stationary_cuda_compiler_and_budgets(
    state: typing.Any,
    basis: typing.Any,
    *,
    compiler: typing.Any,
    aot_directory: typing.Any,
    native_grid_library: typing.Any,
    target: CudaTargetInfo | None,
    integral_terms: typing.Any,
    primitive_tile: typing.Any,
    max_device_bytes: typing.Any,
    max_host_bytes: typing.Any,
    max_primitive_records: typing.Any,
    max_ecp_pair_samples: int,
    fp32_semilocal_geometry: bool,
    contract_cls: typing.Any = StationaryDerivativeContract,
    geometry_identity_fn: typing.Any = native_ao_geometry_identity,
    compiler_adapter_cls: typing.Any = CudaCompilerAdapter,
) -> tuple[typing.Any, bool, CudaTargetInfo]:
    """Validate snapshot contract, ECP electron count, compiler target, and scalar bounds."""
    if type(fp32_semilocal_geometry) is not bool:
        raise TypeError("FP32 semilocal geometry selection must be boolean")
    contract = contract_cls.for_native_force(state)
    contract.validate(state)
    if state._source.backend != "cuda":
        raise NotImplementedError("CUDA diagnostic requires a native CUDA KS state")
    if state._source.metadata[0] not in (3, 5, 8) or state._source.grid_spec is None:
        raise NotImplementedError(
            "CUDA diagnostic requires supported raw-measure/composition snapshots"
        )
    if (
        basis.identity != state.identity.basis_identity
        or geometry_identity_fn(basis) != state.identity.geometry_identity
    ):
        raise ValueError("stationary CUDA basis/geometry mismatch")
    ecp = state._source.hamiltonian == "scalar-semilocal-ecp"
    # Legacy v3 has no Hamiltonian records. Core-adjusted v3 remains rejected.
    if (
        float(np.sum(state.occupations))
        != sum(a.atomic_number for a in basis.atoms)
        - sum(state._source.ecp_cores)
        - basis.charge
    ):
        raise NotImplementedError("CUDA gradient diagnostic requires bound ECP states")
    if compiler is None:
        if ecp or aot_directory is None or native_grid_library is None:
            raise TypeError(
                "runtime compilation requires an explicit CUDA compiler adapter"
            )
        if not isinstance(target, CudaTargetInfo):
            raise TypeError(
                "packaged stationary CUDA requires an explicit execution target"
            )
    elif not isinstance(compiler, compiler_adapter_cls):
        raise TypeError("an explicit CUDA compiler adapter is required")
    elif target is not None and target != compiler.target:
        raise ValueError("stationary CUDA compiler/execution target mismatch")
    else:
        target = compiler.target
    for value, name, cap in (
        (primitive_tile, "primitive_tile", 4096),
        (integral_terms, "integral_terms", 128),
        (max_device_bytes, "max_device_bytes", 1 << 40),
        (max_host_bytes, "max_host_bytes", 1 << 40),
        (max_primitive_records, "max_primitive_records", 1 << 40),
        (max_ecp_pair_samples, "max_ecp_pair_samples", 1 << 40),
    ):
        if type(value) is not int or not 1 <= value <= cap:
            raise ValueError(f"{name} must be an integer in [1,{cap}]")
    return contract, ecp, target


def _load_unprepared_stationary_artifacts(
    *,
    contract: typing.Any,
    ecp: bool,
    target: CudaTargetInfo,
    requests: typing.Any,
    expansions: typing.Any,
    component_mode: typing.Any,
    functional: int,
    plan: StationaryGradientPlan,
    range_only: bool,
    compiler: typing.Any,
    cache: Path,
    aot_directory: typing.Any,
    native_grid_library: typing.Any,
    spec: typing.Any,
    timeline: _ExclusiveWallTimeline,
    compile_stationary_fn: typing.Any = compile_stationary_cuda,
    load_aot_fn: typing.Any = load_stationary_aot_artifact,
    compile_grid_fn: typing.Any = compile_grid,
    native_grid_artifact_fn: typing.Any = _native_grid_artifact,
) -> tuple[typing.Any, typing.Any, list[typing.Any]]:
    """Compile or load stationary and grid artifacts for an unprepared execution."""
    with timeline.phase("artifact_lookup_compile"):
        artifact = (
            compile_stationary_fn(
                lambda: cached_derivative_cuda_source(
                    requests,
                    cache=cache,
                    target=compiler.target,
                    component_domain=_component_domain(expansions)
                    if component_mode
                    else None,
                    enabled=_stationary_source_cache_enabled(),
                ),
                functional=functional,
                plan=plan,
                iterations=spec.partition_iterations,
                compiler=compiler,
                cache=cache,
                primitive_shard_width=CUDA_REQUESTS_PER_UNIT
                if component_mode
                else None,
                cache_generated_sources=_stationary_source_cache_enabled(),
                include_external=range_only,
            )
            if aot_directory is None or ecp
            else load_aot_fn(
                aot_directory,
                functional=functional,
                spin=contract.spin,
                plan=plan,
                architecture=target.architecture,
                iterations=spec.partition_iterations,
                component_domain=(QUALIFIED_SPD_COMPONENTS if component_mode else None),
            )
        )
        grid_artifact = (
            compile_grid_fn(compiler, cache)
            if native_grid_library is None
            else native_grid_artifact_fn(native_grid_library, target.architecture)
        )
    return artifact, grid_artifact, [artifact, grid_artifact]


def _resolve_stationary_native_integrals(
    *,
    state: typing.Any,
    basis: typing.Any,
    ecp: bool,
    na: int,
    n: int,
    range_only: bool,
    prepared: PreparedStationaryCudaExecution | None,
    ao_producer: str,
    ao_map_reserve: int,
    max_device_bytes: int,
    max_host_bytes: int,
    peak: int,
    host_bound: int,
    native_integral_host_reserve: int,
    timeline: _ExclusiveWallTimeline,
    direct_force_reduction: str,
) -> tuple[
    typing.Any,
    typing.Mapping[str, int],
    bool,
    bool,
    int,
    int,
    int,
]:
    """Query prepared native DF/Direct/ECP-complement integral derivatives."""
    native_integral_components = None
    native_integral_resources: typing.Mapping[str, int] = MappingProxyType({})
    fitted_integral_provider = getattr(
        state._source, "density_fitted_integral_derivatives", None
    )
    direct_integral_provider = getattr(state._source, "cuda_integral_derivatives", None)
    use_fitted_integrals = bool(getattr(state._source, "density_fitted", False))
    # Total forces can combine the canonical J/K cotangents before the
    # derivative program. Explicit source exports keep their separate ABI.
    native_combined_integrals = False
    combined_requested = (
        not ecp and not use_fitted_integrals and direct_force_reduction == "combined"
    )
    integral_provider = (
        direct_integral_provider
        if range_only
        else fitted_integral_provider
        if use_fitted_integrals
        else direct_integral_provider
    )
    native_integral_budget = max_device_bytes - peak
    native_integral = None
    if (
        ecp
        and not use_fitted_integrals
        and getattr(state._source, "has_cuda_ecp_integral_complement", False)
        and callable(direct_integral_provider)
    ):
        # Keep optional complement admission inside the original cap. Grid
        # and maps are already admitted independently of this provider.
        if prepared is None and ao_producer in {
            "pre-ao-envelope-native-csr",
            "exact-jets-native-bitmask",
        }:
            native_integral_budget -= ao_map_reserve
        complement_reserve = stationary_native_pair_reserve(
            atoms=na, aos=n, primitives=basis.nprimitive
        )
        retained_host = host_bound if prepared is None else prepared.host_bound
        if (
            complement_reserve <= native_integral_budget
            and retained_host + ao_map_reserve + complement_reserve <= max_host_bytes
        ):
            with timeline.phase("prepared_stationary_integral_derivatives"):
                native_integral = direct_integral_provider(
                    na,
                    native_integral_budget,
                    range_exchange=False,
                    separate_ecp=True,
                )
            if native_integral is not None:
                native_integral_host_reserve = complement_reserve
                host_bound += complement_reserve
    elif not ecp and native_integral_budget > 0 and callable(integral_provider):
        with timeline.phase("prepared_stationary_integral_derivatives"):
            native_integral = (
                integral_provider(na, native_integral_budget)
                if use_fitted_integrals and not range_only
                else integral_provider(
                    na,
                    native_integral_budget,
                    range_exchange=range_only,
                    **({"combined_two_electron": True} if combined_requested else {}),
                )
            )
            if combined_requested and native_integral is None:
                # An older native library may expose only v1. Preserve its
                # complete bounded owner before considering an AO fallback;
                # errors or malformed combined outputs still fail closed.
                native_integral = integral_provider(
                    na, native_integral_budget, range_exchange=False
                )
                combined_requested = False
    if native_integral is not None:
        native_integral_components, native_integral_resources = native_integral
        native_integral_components = np.asarray(native_integral_components)
        if (
            native_integral_components.shape
            != (3 if combined_requested else 5 if range_only else 4, na, 3)
            or not np.isfinite(native_integral_components).all()
        ):
            raise RuntimeError(
                "prepared stationary integral source returned invalid output"
            )
        native_combined_integrals = combined_requested
    if (use_fitted_integrals or range_only) and native_integral_components is None:
        raise NotImplementedError(
            "density-fitted stationary derivative provider is unavailable; "
            "Direct derivative fallback would change the Hamiltonian"
        )
    return (
        native_integral_components,
        native_integral_resources,
        use_fitted_integrals,
        native_combined_integrals,
        native_integral_budget,
        native_integral_host_reserve,
        host_bound,
    )


def _resolve_stationary_grid_residency(
    *,
    state: typing.Any,
    basis: typing.Any,
    spec: typing.Any,
    device: int,
    profile_device: bool,
) -> tuple[typing.Any, int, dict[str, typing.Any]]:
    """Validate optional resident molecular-grid lease and report H2D accounting."""
    grid_points = len(state.grid.points)
    resident_grid_provider = getattr(state._source, "cuda_resident_grid", None)
    resident_grid = (
        resident_grid_provider() if callable(resident_grid_provider) else None
    )
    if resident_grid is not None:
        if resident_grid.device != device or resident_grid.point_count != grid_points:
            raise ValueError(
                "resident molecular-grid lease differs from stationary state"
            )
        points_per_atom = 0 if spec.version == 4 else spec.points_per_atom
        if grid_points != spec.point_count(a.atomic_number for a in basis.atoms):
            raise ValueError(
                "resident molecular grid is not the expected atom-major GridSpec"
            )
        if profile_device:
            grid_residency = {
                "grid_owner_source": "profile-host-materialized-atom-major-index",
                "grid_owner_h2d_bytes": grid_points * 8,
                "grid_point_source": "exact-native-resident-grid",
                "grid_point_h2d_bytes": 0,
                "grid_weight_source": "profile-host-snapshot",
                "grid_weight_h2d_bytes": grid_points * 8,
                "grid_atomic_measure_source": "profile-host-snapshot",
                "grid_atomic_measure_h2d_bytes": grid_points * 8,
            }
        else:
            grid_residency = {
                "grid_owner_source": "implicit-atom-major-index",
                "grid_owner_h2d_bytes": 0,
                "grid_point_source": "exact-native-resident-grid",
                "grid_point_h2d_bytes": 0,
                "grid_weight_source": "exact-native-resident-grid",
                "grid_weight_h2d_bytes": 0,
                "grid_atomic_measure_source": "exact-native-resident-grid",
                "grid_atomic_measure_h2d_bytes": 0,
            }
    else:
        points_per_atom = 0
        grid_residency = {
            "grid_owner_source": "host-grid-owners",
            "grid_owner_h2d_bytes": grid_points * 8,
            "grid_point_source": "host-grid-points",
            "grid_point_h2d_bytes": 3 * grid_points * 8,
            "grid_weight_source": "host-grid-weights",
            "grid_weight_h2d_bytes": grid_points * 8,
            "grid_atomic_measure_source": "host-grid-atomic-measures",
            "grid_atomic_measure_h2d_bytes": grid_points * 8,
        }
    return resident_grid, points_per_atom, grid_residency


def _assemble_and_reduce_stationary_gradient(
    *,
    sources: _CudaSources,
    state: typing.Any,
    ecp: bool,
    na: int,
    n: int,
    device: int,
    plan: StationaryGradientPlan,
    has_exchange: bool,
    range_only: bool,
    prepared: PreparedStationaryCudaExecution | None,
    grid_plan: typing.Any,
    tensor_plans: typing.Mapping[str, typing.Any],
    source_bytes: int,
    compiler: typing.Any,
    cache: Path,
    artifacts: list[typing.Any],
    timeline: _ExclusiveWallTimeline,
    record_tensor: typing.Callable[[typing.Any, typing.Any], None],
    components: dict[str, np.ndarray],
    native_complete_integrals: bool,
    native_combined_integrals: bool,
    native_integral_components: typing.Any,
    native_shell_full_range: bool,
    shell_full_range: typing.Any,
    ecp_gradient: typing.Any,
    derivatives: typing.Any,
    peak: int,
) -> tuple[np.ndarray, int]:
    """Merge native/ECP gradient components, validate coverage, and reduce total."""
    if native_complete_integrals:
        components["one_electron"] = np.ascontiguousarray(native_integral_components[0])
        components["overlap_pulay"] = np.ascontiguousarray(
            native_integral_components[1]
        )
        if native_combined_integrals:
            components.pop("coulomb", None)
            components.pop("exact_exchange", None)
            components["two_electron"] = np.ascontiguousarray(
                native_integral_components[2]
            )
        else:
            components["coulomb"] = np.ascontiguousarray(native_integral_components[2])
        if range_only:
            # Native rows already contain the primary full-range exchange
            # and its exact LR correction in the plan's SR/LR convention.
            # Never replace either row with an exact full-range derivative.
            for index, source in enumerate(plan.range_exchange_sources, start=3):
                components[source.name] = np.ascontiguousarray(
                    native_integral_components[index]
                )
        elif has_exchange and not native_combined_integrals:
            components["exact_exchange"] = np.ascontiguousarray(
                native_integral_components[3]
            )
        elif not native_combined_integrals and np.any(
            native_integral_components[3] != 0
        ):
            raise RuntimeError(
                "semilocal prepared stationary source published unexpected K"
            )
    elif native_shell_full_range:
        components["coulomb"] = np.ascontiguousarray(shell_full_range[0])
        if has_exchange:
            components["exact_exchange"] = np.ascontiguousarray(shell_full_range[1])
        elif np.any(shell_full_range[1] != 0):
            raise RuntimeError(
                "semilocal Direct shell derivative published unexpected K"
            )
    if ecp_gradient is not None:
        if ecp_gradient.shape != (2, na, 3) or not np.isfinite(ecp_gradient).all():
            raise RuntimeError("invalid compact CUDA ECP gradient")
        components["ecp_local"], components["ecp_nonlocal"] = ecp_gradient
    elif ecp:
        # Full ordered AO-pair contraction; the existing TensorIR supplies
        # spin summation and every scientific weight/reduction on CUDA.
        for k, name in enumerate(("ecp_local", "ecp_nonlocal")):
            tp = tensor_plans[name]
            if prepared is None:
                peak = max(peak, grid_plan.peak_bytes + source_bytes + tp.peak_bytes)
            feeds = {
                "density_left": np.ascontiguousarray(
                    state.density.reshape(plan.spin_blocks, n * n)
                ),
                "integral_derivatives": np.ascontiguousarray(
                    derivatives[k].reshape(3 * na, n * n).T
                ),
            }
            with _tensor_execution(
                prepared, name, tp, compiler, cache, device, artifacts, timeline
            ) as contraction:
                with timeline.phase("tensorir_weight_execution"):
                    result = contraction.execute(feeds)
                record_tensor(result, feeds)
                components[name] = result.outputs["gradient"].reshape(na, 3)
    # Validate actual coverage before the complete reduction. All-electron
    # plan-owned work reduces inside the stationary owner; ECP retains the
    # generated TensorIR sum because its two extra sources are separate owners.
    plan.validate_source_coverage(
        sources=components,
        combined_two_electron=native_combined_integrals,
    )
    if ecp:
        tp = tensor_plans["reduction"]
        if prepared is None:
            peak = max(peak, grid_plan.peak_bytes + source_bytes + tp.peak_bytes)
        with _tensor_execution(
            prepared,
            "reduction",
            tp,
            compiler,
            cache,
            device,
            artifacts,
            timeline,
        ) as reduction:
            with timeline.phase("final_reduction"):
                reduced = reduction.execute(components)
            record_tensor(reduced, components)
            gradient = reduced.outputs["gradient"]
    else:
        with timeline.phase("final_reduction"):
            gradient = sources.reduced()
            if native_complete_integrals:
                gradient = (
                    gradient
                    + components["one_electron"]
                    + components["overlap_pulay"]
                    + components[
                        "two_electron" if native_combined_integrals else "coulomb"
                    ]
                )
                if has_exchange and not native_combined_integrals:
                    gradient = gradient + components["exact_exchange"]
                if range_only:
                    for source in plan.range_exchange_sources:
                        gradient = gradient + components[source.name]
            elif native_shell_full_range:
                gradient = gradient + components["coulomb"]
                if has_exchange:
                    gradient = gradient + components["exact_exchange"]
    return gradient, peak


def _publish_stationary_diagnostic_gradient(
    *,
    state: typing.Any,
    contract: typing.Any,
    ecp: bool,
    n: int,
    device: int,
    plan: StationaryGradientPlan,
    has_exchange: bool,
    range_only: bool,
    requires_native_integrals: bool,
    primitive_demand: typing.Any,
    density: typing.Any,
    gradient: np.ndarray,
    components: dict[str, np.ndarray],
    work: dict[str, typing.Any],
    records: int,
    pair_visits: int,
    grid_work: typing.Any,
    grid_plan: typing.Any,
    artifacts: list[typing.Any],
    artifact: typing.Any,
    grid_artifact: typing.Any,
    timeline: _ExclusiveWallTimeline,
    fp32_semilocal_geometry: bool,
    ecp_gradient: typing.Any,
    ecp_workspace: int,
    derivatives: typing.Any,
    ecp_pair_samples: int,
    max_ecp_pair_samples: int,
    resident_indexed_grid_chunk: bool,
    resident_grid_chunk: bool,
    requested_resident_ao_cutoff: float | None,
    ao_capacity_fallback: str | None,
    resident_ao_cutoff: float | None,
    ao_maps: typing.Any,
    ao_producer: str,
    resident_ao_cache_bytes: int,
    ao_map_reserve: int,
    ao_max_active_fraction: float,
    requested_tile_points: int | None,
    native_complete_integrals: bool,
    native_combined_integrals: bool,
    native_shell_full_range: bool,
    native_integral_resources: typing.Mapping[str, int],
    native_integral_host_reserve: int,
    native_integral_device_peak: int,
    peak: int,
    prepared: PreparedStationaryCudaExecution | None,
    force_memory: typing.Mapping[str, typing.Any],
    max_device_bytes: int,
    max_host_bytes: int,
    tensor_work: dict[str, typing.Any],
    resident_grid_density: typing.Any,
    fixed_task_capacity: int,
    primitive_tile: int,
    max_primitive_records: int,
    task_executions: list[dict[str, typing.Any]],
    host_bound: int,
    use_fitted_integrals: bool,
) -> DiagnosticStationaryGradient:
    """Validate final work counters and assemble immutable DiagnosticStationaryGradient."""
    timeline.switch("publication_validation")
    contract.validate(state)  # Replay/replacement/closure revokes publication.
    if (
        work["primitive_records"] != records
        or work["grid_pair_visits"] != pair_visits
        or work["xc_points"] != grid_work.grid_points
    ):
        raise RuntimeError("CUDA executed work disagrees with admitted source coverage")
    published_gradient = immutable(gradient)
    published_components = MappingProxyType(
        {key: immutable(value) for key, value in components.items()}
    )
    artifacts_record = tuple(
        {
            "library": str(item.library),
            "binary_sha256": item.metadata["binary_sha256"],
            "key": item.metadata["key"],
        }
        for item in artifacts
    )
    timeline.switch("publication_metadata")
    work.update(
        fp32_semilocal_geometry_requested=fp32_semilocal_geometry,
        fp64_geometry_retries=0,
        ecp_provider=(
            "generated-cuda/two-grid/compact-gradient"
            if ecp_gradient is not None
            else "generated-cuda/two-grid/dense-host-export"
            if ecp
            else None
        ),
        ecp_provider_workspace_bound=ecp_workspace,
        ecp_state_export=(
            "one additional live final-state read/validation before CUDA ECP export"
            if derivatives is not None
            else None
        ),
        ecp_derivative_export_bytes=derivatives.nbytes
        if derivatives is not None
        else 0,
        ecp_compact_export_bytes=ecp_gradient.nbytes if ecp_gradient is not None else 0,
        ecp_ordered_pairs=2 * n * n if ecp else 0,
        ecp_quadrature_pair_samples=ecp_pair_samples,
        ecp_pair_sample_budget=max_ecp_pair_samples,
        grid_tile_submit_owner=(
            "native-resident-indexed-window"
            if resident_indexed_grid_chunk
            else "native-resident-window"
            if resident_grid_chunk
            else "python-per-tile"
        ),
        grid_work_plan={
            "schema": "generativeqc.stationary-grid-work.v1",
            **asdict(grid_work),
        },
        resident_ao_selection={
            "schema": "generativeqc.stationary-resident-ao-selection.v1",
            "requested_cutoff": requested_resident_ao_cutoff,
            "capacity_fallback": ao_capacity_fallback,
            "mode": "dense-capacity-fallback"
            if ao_capacity_fallback is not None
            else "disabled"
            if resident_ao_cutoff is None
            else ("dense-no-resident-grid" if ao_maps is None else ao_producer),
            "cutoff": resident_ao_cutoff,
            "cache_budget_requested_bytes": resident_ao_cache_bytes,
            "cache_host_reserve_bytes": ao_map_reserve,
            "cache_device_reserve_bytes": (
                ao_map_reserve
                if ao_producer
                in {"pre-ao-envelope-native-csr", "exact-jets-native-bitmask"}
                else 0
            ),
            "full_ao_capacity": n,
            "derivative_order": grid_plan.order,
            "max_active_fraction": ao_max_active_fraction,
            "work": None if ao_maps is None else ao_maps.work,
        },
        grid_tile_schedule=(
            "budget-auto" if requested_tile_points is None else "explicit"
        ),
        grid_tile_points_requested=requested_tile_points,
        native_integrals_required=requires_native_integrals,
        primitive_integral_roots_retained=primitive_demand.integral_derivatives,
        ordered_pairs=n * n,
        ordered_quartets=(1 + int(has_exchange) + len(plan.range_exchange_sources))
        * n**4,
        exchange_ordered_quartets=(int(has_exchange) + len(plan.range_exchange_sources))
        * n**4,
        full_range_derivative_route=(
            "prepared-native-stationary"
            if native_complete_integrals
            else (
                "prepared-direct-shell"
                if native_shell_full_range
                else "bounded-ao-task"
            )
        ),
        full_range_ao_task_domain_elided=bool(
            native_complete_integrals or native_shell_full_range
        ),
        full_range_shell_sources=(
            ("coulomb", "exact_exchange")
            if (native_complete_integrals or native_shell_full_range) and has_exchange
            else (
                ("coulomb",)
                if native_complete_integrals or native_shell_full_range
                else ()
            )
        ),
        stationary_integral_derivative_route=(
            "prepared-native-ecp-complement"
            if ecp and native_complete_integrals
            else "prepared-native-complete"
            if native_complete_integrals
            else (
                "prepared-shell-two-electron"
                if native_shell_full_range
                else "bounded-ao-task"
            )
        ),
        stationary_native_integral_sources=(
            (
                "one_electron",
                "overlap_pulay",
                "two_electron" if native_combined_integrals else "coulomb",
                *(
                    ("exact_exchange",)
                    if has_exchange and not native_combined_integrals
                    else ()
                ),
                *(source.name for source in plan.range_exchange_sources),
            )
            if native_complete_integrals
            else ()
        ),
        native_integral_resources=dict(native_integral_resources),
        native_range_exchange_sources=tuple(
            source.name for source in plan.range_exchange_sources
        ),
        native_range_work_scope=(
            "independent mixed radial providers; executed quartet counts unavailable"
            if range_only
            else "not requested"
        ),
        native_integral_host_reserve=native_integral_host_reserve,
        additional_device_peak_bound=peak
        + (
            ao_map_reserve
            if prepared is None
            and ao_producer
            in {"pre-ao-envelope-native-csr", "exact-jets-native-bitmask"}
            else 0
        )
        + native_integral_device_peak,
        scf_force_memory=force_memory if prepared is None else prepared.force_memory,
        additional_device_budget=max_device_bytes,
        device_ordinal=device,
        tensor_executions=tensor_work["executions"],
        tensor_work=tensor_work,
        stationary_weight_lowering="generated-tensorir/device-pointwise-v1",
        stationary_weight_plan_identity=plan.identity,
        stationary_weight_programs=(
            dict(artifact.metadata["weight_programs"])
            if artifact.metadata.get("artifact_kind") == "packaged-aot"
            else {
                name: plan.integral_block(name, terms=1).weights.logical_hash
                for name in (
                    "one_electron",
                    "overlap_pulay",
                    "coulomb",
                    *(("exact_exchange",) if has_exchange else ()),
                )
            }
        ),
        stationary_weight_tensor_executions=0,
        stationary_weight_roundtrip_bytes=0,
        stationary_final_reduction=(
            "generated-tensorir-v1"
            if ecp
            else (
                "native-plan-source-device-sum-plus-prepared-integrals-v1"
                if native_complete_integrals
                else (
                    "native-plan-source-device-sum-plus-direct-shell-compose-v1"
                    if native_shell_full_range
                    else (
                        "native-plan-source-device-sum-v1"
                        if has_exchange
                        else "native-seven-source-device-sum-v1"
                    )
                )
            )
        ),
        stationary_state_dw_upload_bytes=(
            0
            if native_complete_integrals
            else state.density.nbytes + state.weighted_density.nbytes
        ),
        grid_density_source=(
            "exact-final-scf-device-binding"
            if resident_grid_density is not None
            else "host-snapshot-density"
        ),
        grid_density_h2d_bytes=(
            0 if resident_grid_density is not None else np.asarray(density).nbytes
        ),
        stationary_task_executor={
            "schema": "generativeqc.stationary-bounded-task-executor.v2",
            "fixed_capacity": fixed_task_capacity,
            "resident_capacity": primitive_tile,
            "page_capacity": primitive_tile,
            "primitive_record_page_budget": max_primitive_records,
            "logical_primitive_records": records,
            "sources": tuple(task_executions),
        },
        additional_host_numeric_bound=(
            host_bound
            if prepared is None
            else prepared.host_bound + (native_integral_host_reserve if ecp else 0)
        ),
        additional_host_budget=max_host_bytes,
        prepared_execution=prepared is not None,
        prepared_execution_identity=None if prepared is None else prepared.identity,
        prepared_execution_reused=(
            False if prepared is None else prepared._lease.executions > 0
        ),
        prepared_execution_index=(
            None if prepared is None else prepared._lease.executions + 1
        ),
        prepared_owner_preparation_seconds=(
            0.0 if prepared is None else prepared.preparation_seconds
        ),
        stationary_source_cache=artifact.metadata.get("source_cache"),
        prepared_geometry_rebinds=(
            0 if prepared is None else prepared._lease.refreshes
        ),
        snapshot_host_bytes=state._source.values.nbytes,
        snapshot_grid_cache_work=dict(state._source.grid_cache_work),
        snapshot_export_work=dict(state._source.export_work),
        snapshot_export="explicit native CUDA final-state export; W/frame validation is host work",
        host_scope=(
            "snapshot validation; bounded geometry scheduling; immutable result copies"
            if native_complete_integrals
            else "snapshot validation; AO task descriptor packing/sorting; one D/W owner upload; final TensorIR reduction; immutable result copies"
        ),
        measurement_profile_enabled=bool(work.get("device_profile_enabled", False)),
        transfer_work={
            "source_h2d_bytes": work["h2d_bytes"],
            "source_d2h_bytes": work["d2h_bytes"],
            "source_h2d_calls": work.get("h2d_calls", 0),
            "source_d2h_calls": work.get("d2h_calls", 0),
            "source_synchronizations": work.get("synchronizations", 0),
            "tensor_h2d_numeric_bytes": tensor_work["h2d_numeric_bytes"],
            "tensor_d2h_bytes": tensor_work["d2h_bytes"],
        },
        stationary_artifact_kind=artifact.metadata.get("artifact_kind", "runtime-jit"),
        stationary_runtime_module_load=True,
        stationary_driver_ptx_jit_possible=artifact.metadata.get(
            "driver_ptx_jit_possible", True
        ),
        stationary_driver_ptx_jit_required=artifact.metadata.get(
            "driver_ptx_jit_required", False
        ),
        grid_artifact_kind=grid_artifact.metadata.get("artifact_kind", "runtime-jit"),
        artifacts=artifacts_record,
    )
    if use_fitted_integrals:
        work["density_fitted_response_resources_included"] = False
        resident_df_one_electron = bool(
            native_integral_resources.get(
                "density_fitted_one_electron_resident_cuda", 0
            )
        )
        work["native_integral_resource_scope"] = (
            "compact-publication-one-electron-and-lazy-lr-derivative-owner"
            if range_only
            else "compact-publication-and-resident-cuda-one-electron"
            if resident_df_one_electron
            else "compact-publication-and-host-one-electron-fallback"
        )
        work["additional_device_peak_bound_scope"] = (
            "stationary-consumer-only; excludes DF-provider response scratch"
        )
        work["transfer_work"]["density_fitted_response_included"] = False
        work["host_scope"] += (
            "; final D/W remain resident for H'/S' contraction"
            if resident_df_one_electron
            else "; retained H'/S' source contraction fallback"
        )
    timeline_record = timeline.finish()
    work.update(
        endpoint_seconds=timeline_record["endpoint_seconds"],
        timeline=timeline_record,
    )
    return DiagnosticStationaryGradient(
        published_gradient,
        published_components,
        plan.identity,
        state.identity,
        MappingProxyType(work),
        execution=(
            "cuda-nine-source"
            if ecp
            else ("cuda-eight-source" if has_exchange else "cuda-seven-source")
        )
        + "/generated-device-stationary-weights-v1",
    )


def _complete_rks_cuda_gradient_diagnostic(
    state: typing.Any,
    basis: typing.Any,
    *,
    compiler: typing.Any,
    cache: typing.Any,
    aot_directory: typing.Any = None,
    native_grid_library: typing.Any = None,
    target: CudaTargetInfo | None = None,
    tile_points: int | None = 256,
    integral_terms: typing.Any = 32,
    primitive_tile: typing.Any = 4096,
    max_device_bytes: typing.Any = 512 << 20,
    max_host_bytes: typing.Any = 256 << 20,
    max_grid_points: typing.Any = 1_000_000,
    max_primitive_records: typing.Any = _DEFAULT_MAX_PRIMITIVE_RECORDS,
    max_grid_pair_visits: typing.Any = 100_000_000,
    max_pending_grid_tiles: typing.Any = 64,
    max_pending_grid_pair_visits: typing.Any = 100_000_000,
    max_ecp_pair_samples: int = 100_000_000,
    prepared: PreparedStationaryCudaExecution | None = None,
    profile_device: bool = False,
    resident_ao_cutoff: float | None = None,
    resident_ao_cache_bytes: int = 16 << 20,
    resident_ao_producer: str = "sampled-jets",
    resident_ao_max_active_fraction: float = 1.0,
    fp32_semilocal_geometry: bool = False,
) -> typing.Any:
    """Consume a current native CUDA RKS/UKS snapshot with every plan source.

    Domain: qualified real FP64 RKS/UKS compositions, native fixed-topology grid and
    distinct noncolliding centers. Enlarged domains require the shared native
    stationary integral owner. No CPKS is required. None for either whole-grid
    work guard admits the finite complete grid, retaining bounded submission
    windows and the unchanged host/device byte budgets.
    None for tile_points uses the shared budget-admitted composite/semilocal
    schedule. An explicit tile is honored or rejected, never silently resized.
    Device ordinal comes only from the opaque native snapshot. CUDA source
    accumulators, grid owner and one TensorIR consumer coexist under the stated
    additional-device budget; the pre-existing SCF owner/export and Python
    objects are reported separately. No claim of full device residency is made.
    Compilation and the selected GPU allocation are explicit.
    Scalar-ECP v5 adds generated CUDA local/nonlocal derivatives and effective
    charges (nine sources). Its small dense export is separately budgeted and
    preserves the checked native two-grid gate. The public wrapper restricts ECP
    force capability to Cartesian/real-spherical s/p records.

    The private FP32 geometry candidate changes only its typed semilocal
    consumer, never the fitted metric/three-center response or final SCF state.
    It requires a current producer proof and reports actual candidate launches.
    It does not itself grant Fast admission. The public policy validates the
    complete fitted model separately; the wrapper owns bounded retry.
    """
    if prepared is not None:
        prepared._attempt_source_metrics = None
    timeline = _ExclusiveWallTimeline()
    contract, ecp, target = _validate_stationary_cuda_compiler_and_budgets(
        state,
        basis,
        compiler=compiler,
        aot_directory=aot_directory,
        native_grid_library=native_grid_library,
        target=target,
        integral_terms=integral_terms,
        primitive_tile=primitive_tile,
        max_device_bytes=max_device_bytes,
        max_host_bytes=max_host_bytes,
        max_primitive_records=max_primitive_records,
        max_ecp_pair_samples=max_ecp_pair_samples,
        fp32_semilocal_geometry=fp32_semilocal_geometry,
        contract_cls=StationaryDerivativeContract,
        geometry_identity_fn=native_ao_geometry_identity,
        compiler_adapter_cls=CudaCompilerAdapter,
    )
    na, n = basis.natom, basis.nao
    requires_native_integrals = stationary_cuda_requires_native_integrals(
        atoms=na, aos=n, primitives=basis.nprimitive
    )
    if requires_native_integrals and (
        ecp
        or not callable(
            getattr(
                state._source,
                "density_fitted_integral_derivatives"
                if bool(getattr(state._source, "density_fitted", False))
                else "cuda_integral_derivatives",
                None,
            )
        )
    ):
        raise NotImplementedError(
            "enlarged stationary CUDA domains require prepared native integral derivatives"
        )
    _, aos, expansions, requests = _layout(basis)
    if ecp and max(int(row[2]) for row in aos) ** 4 > max_primitive_records:
        # Scalar ECP still uses the complete ordered AO quartet fallback. The
        # largest contraction appears on all four legs in that domain; reject
        # its indivisible descriptor before starting the separate ECP provider.
        raise ValueError(
            "stationary CUDA descriptor exceeds primitive page work budget"
        )
    primitive_demand = plan_stationary_cuda_primitive_demand(
        requests,
        component_mode=_component_mode(expansions),
        native_integrals_required=requires_native_integrals,
        packaged=aot_directory is not None and not ecp,
    )
    requests = primitive_demand.requests
    component_mode = primitive_demand.component_mode
    primitive_sum = sum(
        int(row[2]) * len(expansion)
        for row, expansion in zip(aos, expansions, strict=True)
    )
    has_exchange = bool(state._source.method_ir.full_range_exact_exchange)
    records = (
        (1 + int(has_exchange)) * primitive_sum**4
        + (na + 2) * primitive_sum**2
        + na * (na - 1) // 2
    )
    # Keep the frozen whole-force capacity expression above intact for
    # admission/evidence tooling. Production removes this AO^4 contribution
    # from executed primitive work only after the prepared shell source succeeds.
    ao_quartet_primitive_records = (1 + int(has_exchange)) * primitive_sum**4
    ao_pair_primitive_records = (na + 2) * primitive_sum**2
    ao_integral_primitive_records = (
        ao_quartet_primitive_records + ao_pair_primitive_records
    )
    if records > np.iinfo(np.uint64).max:
        raise ValueError("primitive work count exceeds uint64 metric range")
    # Preserve the actual composition; the public selector is only a label.
    method = state._source.method_ir
    plan = StationaryGradientPlan(
        method,
        StationaryMeanField(
            SCF_POINT_MODEL,
            hamiltonian="scalar-semilocal-ecp" if ecp else "all-electron",
        ),
    )
    range_only = bool(plan.range_exchange_sources)
    if range_only and (
        ecp
        or any(name.startswith("nonlocal_") for name in plan.source_names)
        or not bool(getattr(state._source, "density_fitted", False))
    ):
        raise NotImplementedError(
            "range-only CUDA forces require a fitted all-electron plan without NLC"
        )
    source_names = stationary_runtime_sources(plan, include_external=range_only)
    density = state.density if contract.spin == "polarized" else state.density[0]
    if (
        tuple(s for s in plan.source_names if s not in ("ecp_local", "ecp_nonlocal"))
        != source_names
    ):
        raise ValueError(
            "CUDA runtime source coverage differs from StationaryGradientPlan"
        )
    functional = int(state._source.metadata[6])
    if functional not in _REGISTERED_STATIONARY_CODES:
        raise ValueError("native snapshot reported an unknown semilocal functional")
    record = SEMILOCAL_FAMILY_BY_CODE.get(functional)
    if ecp and record is not None and not record["stationary_ecp_gradient"]:
        raise NotImplementedError(
            f"{record['name']} CUDA stationary gradients do not inherit ECP support"
        )
    ingredients = state._source.functional.ingredients
    needs_first = "sigma" in ingredients
    device = int(state._source.metadata[12])

    # Validate the requested optional policy even if indexed capacity is later
    # declined, so fallback cannot conceal a malformed cutoff or cache budget.
    _stationary_ao_map_reserve(
        resident_ao_cutoff, resident_ao_cache_bytes, 0, max_host_bytes
    )
    requested_resident_ao_cutoff = resident_ao_cutoff

    def admit_tile(
        points: int, reserve_active_ao: bool
    ) -> tuple[_StationaryCudaTileLayout, typing.Any]:
        work = plan_stationary_cuda_grid_work(
            atoms=na,
            grid_points=len(state.grid.points),
            tile_points=points,
            max_grid_points=max_grid_points,
            max_grid_pair_visits=max_grid_pair_visits,
            max_pending_tiles=max_pending_grid_tiles,
            max_pending_pair_visits=max_pending_grid_pair_visits,
        )
        layout = _plan_stationary_cuda_tile(
            state,
            basis,
            plan=plan,
            target=target,
            needs_first=needs_first,
            tile_points=points,
            primitive_tile=primitive_tile,
            integral_terms=integral_terms,
            source_names=source_names,
            ecp=ecp,
            max_device_bytes=max_device_bytes,
            max_host_bytes=max_host_bytes,
            max_ecp_pair_samples=max_ecp_pair_samples,
            reserve_active_ao=reserve_active_ao,
            features_only=True,
        )
        # Prepared ECP retains all tensor owners simultaneously. Its later lease
        # admission charges their host storage in addition to the ordinary bound;
        # include that same charge while a smaller candidate can still be tried.
        if (
            prepared is not None
            and layout.host_bound
            + sum(value.host_bytes for value in layout.tensor_plans.values())
            > max_host_bytes
        ):
            raise ValueError("prepared stationary CUDA host budget exceeded")
        return layout, work

    requested_tile_points = tile_points
    from ._cuda_force_resources import expanded_cuda_force_tile

    # Large fitted grids need both a larger AO tile and the phased Becke cache.
    # A larger tile under the original small cap can evict that cache and lose
    # point concurrency. Prefer 1024 only with the larger explicit reservations;
    # the dry admission search still includes every concurrent owner and may
    # shrink the tile. Explicit requests never raise either caller budget.
    large_fitted = (
        na >= _AUTO_PHASED_BECKE_MIN_ATOMS
        and bool(getattr(state._source, "density_fitted", False))
        and callable(getattr(state._source, "stationary_integral_device_reserve", None))
    )
    preferred_tile_points = 512
    direct_candidate = (
        not large_fitted
        and not ecp
        and callable(getattr(state._source, "cuda_integral_derivatives", None))
    )
    if (large_fitted or direct_candidate) and expanded_cuda_force_tile(
        na,
        density_fitted=large_fitted,
        hamiltonian="scalar-semilocal-ecp" if ecp else "all-electron",
        device_bytes=max_device_bytes,
        host_bytes=max_host_bytes,
        library=getattr(state._source, "_library", None),
    ):
        preferred_tile_points = 1024
    elif large_fitted:
        preferred_tile_points = 256
    layout, grid_work, ao_capacity_fallback = _plan_stationary_optional_ao_schedule(
        grid_points=len(state.grid.points),
        tile_points=tile_points,
        admit=admit_tile,
        preferred_tile_points=preferred_tile_points,
        requested_maps=resident_ao_cutoff is not None,
    )
    if ao_capacity_fallback is not None:
        resident_ao_cutoff = None
    grid_plan = layout.grid_plan
    tensor_plans = layout.tensor_plans
    host_bound = layout.host_bound
    native_integral_host_reserve = layout.native_integral_host_reserve
    ecp_workspace = layout.ecp_workspace
    ecp_pair_samples = layout.ecp_pair_samples
    source_resources = layout.source_resources
    tile_points = grid_plan.tile_points
    pair_visits = grid_work.grid_pair_visits
    source_bytes = source_resources.allocation_bytes
    ao_map_reserve = _stationary_ao_map_reserve(
        resident_ao_cutoff,
        resident_ao_cache_bytes,
        host_bound
        + (
            sum(value.host_bytes for value in tensor_plans.values())
            if prepared is not None
            else 0
        ),
        max_host_bytes,
    )
    if type(resident_ao_producer) is not str or resident_ao_producer not in {
        "sampled-jets",
        "pre-ao-envelope",
        "pre-ao-envelope-native-csr",
        "exact-jets-native-bitmask",
    }:
        raise ValueError("unsupported resident AO domain producer")
    if resident_ao_producer in {
        "pre-ao-envelope-native-csr",
        "exact-jets-native-bitmask",
    }:
        # Charge both device storage/staging and the host offset mirror without
        # consuming the already admitted native integral provider's allowance.
        ao_map_reserve = _stationary_device_ao_map_reserve(
            layout, ao_map_reserve, max_device_bytes
        )
    if resident_ao_producer == "exact-jets-native-bitmask":
        ao_map_reserve = ExactAoMapResources(
            n, len(state.grid.points), tile_points
        ).admitted_bytes(ao_map_reserve)
    host_bound += ao_map_reserve
    force_memory = (
        _prepare_force_memory(state._source, max_device_bytes)
        if prepared is None
        else {}
    )
    cache = Path(cache)
    spec = state._source.grid_spec
    if prepared is None:
        artifact, grid_artifact, artifacts = _load_unprepared_stationary_artifacts(
            contract=contract,
            ecp=ecp,
            target=target,
            requests=requests,
            expansions=expansions,
            component_mode=component_mode,
            functional=functional,
            plan=plan,
            range_only=range_only,
            compiler=compiler,
            cache=cache,
            aot_directory=aot_directory,
            native_grid_library=native_grid_library,
            spec=spec,
            timeline=timeline,
            compile_stationary_fn=compile_stationary_cuda,
            load_aot_fn=load_stationary_aot_artifact,
            compile_grid_fn=compile_grid,
            native_grid_artifact_fn=_native_grid_artifact,
        )
    else:
        with timeline.phase("prepared_owner_lookup_or_construction"):
            prepared.ensure(
                state=state,
                basis=basis,
                contract=contract,
                plan=plan,
                tensor_plans=tensor_plans,
                compiler=compiler,
                cache=cache,
                aot_directory=aot_directory,
                native_grid_library=native_grid_library,
                target=target,
                requests=requests,
                functional=functional,
                ecp=ecp,
                device=device,
                spec=spec,
                grid_plan=grid_plan,
                source_bytes=source_bytes,
                tile_points=tile_points,
                primitive_tile=primitive_tile,
                integral_terms=integral_terms,
                page_work_budget=max_primitive_records,
                max_device_bytes=max_device_bytes,
                max_host_bytes=max_host_bytes,
                host_bound=host_bound,
                ecp_workspace=ecp_workspace,
                profile_device=profile_device,
                resident_ao_cutoff=resident_ao_cutoff,
                resident_ao_cache_bytes=ao_map_reserve,
                resident_ao_producer=resident_ao_producer,
                resident_ao_max_active_fraction=resident_ao_max_active_fraction,
                integral_derivatives=primitive_demand.integral_derivatives,
                fp32_semilocal_geometry=fp32_semilocal_geometry,
            )
        artifact = prepared.stationary_artifact
        grid_artifact = prepared.grid_artifact
        artifacts = list(prepared.artifacts)
        prepared._lease.begin(
            prepared._lease.contract.request,
            max_host_bytes=max_host_bytes,
            max_device_bytes=max_device_bytes,
        )
    tensor_work = {
        "executions": 0,
        "h2d_numeric_bytes": 0,
        "d2h_bytes": 0,
        "owned_device_peak_bytes": 0,
        "endpoint_ms": 0.0,
        "device_ms": 0.0,
    }

    def record_tensor(result: typing.Any, feeds: typing.Any) -> None:
        # Aggregate in constant storage; retaining one metrics dictionary per
        # AO quartet block would defeat the bounded diagnostic orchestration.
        tensor_work["executions"] += 1
        tensor_work["h2d_numeric_bytes"] += sum(a.nbytes for a in feeds.values())
        tensor_work["d2h_bytes"] += sum(a.nbytes for a in result.outputs.values()) + 4
        tensor_work["owned_device_peak_bytes"] = max(
            tensor_work["owned_device_peak_bytes"], result.metrics["owned_device_bytes"]
        )
        for name in ("endpoint_ms", "device_ms"):
            tensor_work[name] += result.metrics[name]

    derivatives = ecp_gradient = None
    # Run the checked CUDA provider only after all admission checks pass.
    with timeline.phase("ecp_provider") if ecp else nullcontext():
        if ecp and layout.compact_ecp:
            ecp_gradient = state._source.cuda_ecp_gradient(ecp_workspace)
        elif ecp:
            derivatives = state._source.ecp_derivatives()
    peak = (
        max(ecp_workspace, grid_plan.peak_bytes + source_bytes)
        if prepared is None
        else prepared.device_peak_bound
    )
    if peak > max_device_bytes:
        raise ValueError("stationary additional-device budget exceeded")
    charges = np.asarray(
        [atom.atomic_number for atom in basis.atoms], dtype=np.float64
    ) - np.asarray(state._source.ecp_cores)
    with ExitStack() as stack:
        if prepared is None:
            with timeline.phase("owner_construction"):
                # ExitStack unwinds in reverse: keep the borrowed grid stream
                # alive until the stationary consumer has drained and closed.
                ao = stack.enter_context(
                    CudaGrid(
                        basis,
                        grid_artifact,
                        order=2 if needs_first else 1,
                        tile_points=tile_points,
                        budget_bytes=grid_plan.peak_bytes,
                        device_id=device,
                        active_ao_capacity=grid_plan.active_ao_capacity,
                        features_only=getattr(grid_plan, "features_only", False),
                        # GGA/meta-GGA geometry needs all four D*jet panels; r2SCAN
                        # additionally consumes tau from the same current density.
                        ingredients=("rho", "gradient", "tau")
                        if needs_first
                        else ("rho",),
                    )
                )
                if isinstance(grid_artifact, NativeGridLibrary):
                    grid_artifact = ao.artifact
                    artifacts[1] = grid_artifact
                sources = stack.enter_context(
                    _CudaSources(
                        basis,
                        artifact,
                        compiler,
                        device,
                        tile_points,
                        primitive_tile,
                        source_bytes,
                        spin_blocks=plan.spin_blocks,
                        source_names=source_names,
                        target=target,
                        page_work_budget=max_primitive_records,
                        timeline=timeline,
                        profile_device=profile_device,
                        integral_derivatives=primitive_demand.integral_derivatives,
                        fp32_geometry=fp32_semilocal_geometry,
                    )
                )
            source_before = grid_before = None
        else:
            sources, ao = prepared.sources, prepared.grid
            sources.timeline = timeline
            with timeline.phase("metrics_collection"):
                source_before, grid_before = sources.metrics(), ao.metrics()
            prepared._attempt_source_metrics = source_before
        sources.configure_grid(spec, basis.atoms)
        if profile_device:
            ao.profile_stages()
        (
            native_integral_components,
            native_integral_resources,
            use_fitted_integrals,
            native_combined_integrals,
            native_integral_budget,
            native_integral_host_reserve,
            host_bound,
        ) = _resolve_stationary_native_integrals(
            state=state,
            basis=basis,
            ecp=ecp,
            na=na,
            n=n,
            range_only=range_only,
            prepared=prepared,
            ao_producer=resident_ao_producer,
            ao_map_reserve=ao_map_reserve,
            max_device_bytes=max_device_bytes,
            max_host_bytes=max_host_bytes,
            peak=peak,
            host_bound=host_bound,
            native_integral_host_reserve=native_integral_host_reserve,
            timeline=timeline,
            direct_force_reduction=os.environ.get(
                "GENERATIVEQC_DIRECT_FORCE_REDUCTION", "combined"
            ),
        )
        native_complete_integrals = native_integral_components is not None
        # The mixed decoder includes the lazy LR owner, not just H'/S'
        # staging. Validate and publish the same concurrent-consumer peak.
        native_integral_device_peak = int(
            native_integral_resources.get(
                "mixed_rsh_additional_device_peak_bytes"
                if range_only
                else "one_electron_device_peak_bytes",
                0,
            )
        )
        if (
            use_fitted_integrals
            and native_integral_device_peak > layout.native_geometry_reserve
        ):
            raise RuntimeError(
                "fitted stationary device staging exceeds admitted reserve"
            )
        if ecp and native_integral_device_peak > max(0, native_integral_budget):
            raise RuntimeError("stationary ECP complement exceeds device allowance")
        if (
            not use_fitted_integrals
            and int(native_integral_resources.get("one_electron_host_peak_bytes", 0))
            > native_integral_host_reserve
        ):
            raise RuntimeError(
                "native stationary host staging exceeds admitted reserve"
            )
        if requires_native_integrals and not native_complete_integrals:
            raise NotImplementedError(
                "prepared native integral derivatives are unavailable within the admitted "
                "budget; enlarged stationary CUDA domains cannot use AO-task fallback"
            )
        # The grid needs only the accepted D, regardless of whether the
        # integral provider still needs separately staged host D and W.
        resident_provider = getattr(state._source, "cuda_resident_density", None)
        resident_grid_density = (
            resident_provider() if callable(resident_provider) else None
        )
        with timeline.phase("owner_state_reset"):
            if native_complete_integrals:
                sources.reset_geometry(spec.coincident_tolerance)
            else:
                sources.reset(
                    spec.coincident_tolerance, state.density, state.weighted_density
                )
            if resident_grid_density is None:
                ao.set_density(density)
            else:
                ao.set_density_device(
                    device_id=resident_grid_density.device,
                    alpha=resident_grid_density.alpha,
                    beta=resident_grid_density.beta,
                    matrix_elements=resident_grid_density.matrix_elements,
                    spins=resident_grid_density.spins,
                    source_stream=resident_grid_density.source_stream,
                )
                state._source.check_current()
        shell_full_range = None
        shell_provider = getattr(state._source, "cuda_full_range_derivatives", None)
        if not native_complete_integrals and not ecp and callable(shell_provider):
            with timeline.phase("direct_shell_integral_derivatives"):
                shell_full_range = shell_provider(na)
        native_shell_full_range = shell_full_range is not None
        if native_complete_integrals:
            records -= ao_integral_primitive_records
        elif native_shell_full_range:
            shell_full_range = np.asarray(shell_full_range)
            if (
                shell_full_range.shape != (2, na, 3)
                or not np.isfinite(shell_full_range).all()
            ):
                raise RuntimeError(
                    "prepared Direct shell derivative source returned invalid output"
                )
            records -= ao_quartet_primitive_records
        timeline.switch("python_packing")
        # integral_terms and primitive_tile are admitted independently. A fixed
        # producer must fit both the logical fixed threshold and the resident
        # native descriptor reservoir.
        fixed_task_capacity = min(integral_terms, primitive_tile)
        task_executor = _BoundedStationaryTaskExecutor(
            fixed_capacity=fixed_task_capacity,
            resident_capacity=primitive_tile,
            page_capacity=primitive_tile,
        )
        task_executions: list[dict[str, typing.Any]] = []
        task_sources = (
            ()
            if native_complete_integrals
            else (
                ("one_electron", 2, "kinetic"),
                ("overlap_pulay", 2, "overlap"),
                *(
                    ()
                    if native_shell_full_range
                    else (
                        ("coulomb", 4, "four_center_eri"),
                        *(
                            (("exact_exchange", 4, "four_center_eri"),)
                            if has_exchange
                            else ()
                        ),
                    )
                ),
            )
        )
        for source, rank, operator in task_sources:
            domain = RuntimeTaskDomain.rectangular((n,) * rank)
            source_index = source_names.index(source)
            if getattr(sources, "supports_ordered_ao_tasks", False):
                execution = sources.ordered_ao_tasks(
                    source_index,
                    operator,
                    domain,
                    task_executor,
                    ionic_charges=charges if source == "one_electron" else None,
                )
                task_executions.append(
                    {
                        "source": source,
                        "rank": rank,
                        "submit_owner": "native-ordered-ao",
                        **asdict(execution),
                    }
                )
                continue

            def submit_page(
                page: RuntimeTaskPage,
                *,
                _source_index: int = source_index,
                _operator: str = operator,
                _source: str = source,
            ) -> None:
                sources.integral_page(
                    _source_index,
                    _operator,
                    page.coordinates,
                )
                if _source == "one_electron":
                    for atom in range(na):
                        sources.integral_page(
                            0,
                            "nuclear_attraction",
                            page.coordinates,
                            atom,
                            charges[atom],
                        )

            execution = task_executor.execute_pages(domain, submit_page)
            task_executions.append(
                {
                    "source": source,
                    "rank": rank,
                    **asdict(execution),
                }
            )
            sources.flush()
        # Admission already charges every unordered pair. Keep that count and
        # summation order while native code owns the entire nuclear source.
        sources.nuclear_all(charges)
        grid = state.grid
        resident_grid, points_per_atom, grid_residency = (
            _resolve_stationary_grid_residency(
                state=state,
                basis=basis,
                spec=spec,
                device=device,
                profile_device=profile_device,
            )
        )
        ao_maps = _stationary_resident_ao_cache(
            prepared,
            ao,
            state,
            resident_grid,
            cutoff=resident_ao_cutoff,
            budget_bytes=ao_map_reserve,
            producer=resident_ao_producer,
            max_active_fraction=resident_ao_max_active_fraction,
        )
        resident_grid_chunk = (
            resident_grid is not None
            and ao_maps is None
            and getattr(sources, "supports_resident_grid_chunk", False)
            and getattr(ao, "_supports_dense_stationary_runner", False)
        )
        resident_indexed_grid_chunk = (
            resident_grid is not None
            and getattr(ao_maps, "supports_stationary_window", False)
            and getattr(sources, "supports_resident_indexed_grid_chunk", False)
            and getattr(ao, "_supports_indexed_stationary_runner", False)
        )
        for chunk_begin, chunk_end in grid_work.chunks():
            if resident_grid_chunk or resident_indexed_grid_chunk:
                with timeline.phase("xc_geometry_enqueue"):
                    sources.geometry_resident_grid_chunk(
                        ao,
                        resident_grid,
                        chunk_begin,
                        chunk_end - chunk_begin,
                        points_per_atom,
                        ingredients,
                        functional,
                        ao_maps=ao_maps if resident_indexed_grid_chunk else None,
                    )
                with timeline.phase("xc_geometry_drain"):
                    sources.drain_geometry()
                continue
            with timeline.phase("xc_geometry_enqueue"):
                for begin in range(chunk_begin, chunk_end, tile_points):
                    end = min(begin + tile_points, chunk_end)
                    if resident_grid is not None:
                        point_pointer = resident_grid.points + 3 * begin * 8
                        feature_lease = (
                            ao.feature_task_device_points(
                                point_pointer,
                                end - begin,
                                None,
                                ingredients,
                            )
                            if ao_maps is None
                            else ao_maps.feature_task(
                                ao,
                                ao_maps.domain,
                                begin,
                                end - begin,
                                ingredients,
                            )
                        )
                        with feature_lease as task:
                            task.layout.require_derivative_order(
                                2 if needs_first else 1
                            )
                            sources.geometry_molecular_resident_weights(
                                task,
                                begin,
                                points_per_atom,
                                resident_grid.weights + begin * 8,
                                grid.weights[begin:end] if profile_device else None,
                                resident_grid.atomic_weights + begin * 8,
                                (
                                    state._source.atomic_weights[begin:end]
                                    if profile_device
                                    else None
                                ),
                                functional=functional,
                            )
                    else:
                        with ao.feature_task(
                            grid.points[begin:end],
                            None,
                            ingredients,
                            defer_error_to_consumer=True,
                        ) as task:
                            sources.geometry(
                                task,
                                np.asarray(grid.owners[begin:end], dtype=np.int64),
                                grid.weights[begin:end],
                                state._source.atomic_weights[begin:end],
                                functional=functional,
                            )
            with timeline.phase("xc_geometry_drain"):
                sources.drain_geometry()
        with timeline.phase("source_d2h_publication"):
            components = sources.finish()
        gradient, peak = _assemble_and_reduce_stationary_gradient(
            sources=sources,
            state=state,
            ecp=ecp,
            na=na,
            n=n,
            device=device,
            plan=plan,
            has_exchange=has_exchange,
            range_only=range_only,
            prepared=prepared,
            grid_plan=grid_plan,
            tensor_plans=tensor_plans,
            source_bytes=source_bytes,
            compiler=compiler,
            cache=cache,
            artifacts=artifacts,
            timeline=timeline,
            record_tensor=record_tensor,
            components=components,
            native_complete_integrals=native_complete_integrals,
            native_combined_integrals=native_combined_integrals,
            native_integral_components=native_integral_components,
            native_shell_full_range=native_shell_full_range,
            shell_full_range=shell_full_range,
            ecp_gradient=ecp_gradient,
            derivatives=derivatives,
            peak=peak,
        )
        with timeline.phase("metrics_collection"):
            source_after = sources.metrics()
            grid_after = ao.metrics()
            work = (
                source_after
                if source_before is None
                else _metric_delta(source_after, source_before)
            )
            work["grid_metrics"] = (
                grid_after
                if grid_before is None
                else _grid_metric_delta(grid_after, grid_before)
            )
            work["borrowed_grid_streams"] = tuple(sorted(sources.borrowed_streams))
            work.update(grid_residency)
            work["primitive_pages"] = sources.primitive_pages
            work["primitive_page_peak_records"] = sources.primitive_page_peak_records
            work["primitive_record_page_budget"] = max_primitive_records
            work["bulk_pack_chunks"] = sources.bulk_pack_chunks
            work["bulk_packed_descriptors"] = sources.bulk_packed_descriptors
            work["scalar_packed_descriptors"] = sources.scalar_packed_descriptors
        # A typed cache-allocation failure may retain the exact direct arena.
        # Keep admission/peak accounting conservative, but verify actual storage.
        actual_center_bytes = work["center_geometry_bytes"]
        planned_center_bytes = source_resources.center_geometry_bytes
        planned_phase_bytes = source_resources.phased_becke_bytes
        expected_source_bytes = (
            source_bytes - planned_center_bytes + actual_center_bytes
        )
        if "phased_becke_bytes" in work:
            if work["phased_becke_bytes"] not in (0, planned_phase_bytes):
                raise RuntimeError(
                    "stationary phase allocation disagrees with admitted bytes"
                )
            expected_source_bytes -= planned_phase_bytes - work["phased_becke_bytes"]
        elif planned_phase_bytes:
            if getattr(sources, "phased_becke_supported", True):
                raise RuntimeError("stationary phase allocation metrics missing")
            # This is a known old-ABI fallback, not a zero-filled work counter.
            expected_source_bytes -= planned_phase_bytes
        if (
            actual_center_bytes not in (0, planned_center_bytes)
            or work["owned_device_bytes"] != expected_source_bytes
        ):
            raise RuntimeError("stationary allocation disagrees with admitted bytes")
        timeline.switch("owner_cleanup")
    return _publish_stationary_diagnostic_gradient(
        state=state,
        contract=contract,
        ecp=ecp,
        n=n,
        device=device,
        plan=plan,
        has_exchange=has_exchange,
        range_only=range_only,
        requires_native_integrals=requires_native_integrals,
        primitive_demand=primitive_demand,
        density=density,
        gradient=gradient,
        components=components,
        work=work,
        records=records,
        pair_visits=pair_visits,
        grid_work=grid_work,
        grid_plan=grid_plan,
        artifacts=artifacts,
        artifact=artifact,
        grid_artifact=grid_artifact,
        timeline=timeline,
        fp32_semilocal_geometry=fp32_semilocal_geometry,
        ecp_gradient=ecp_gradient,
        ecp_workspace=ecp_workspace,
        derivatives=derivatives,
        ecp_pair_samples=ecp_pair_samples,
        max_ecp_pair_samples=max_ecp_pair_samples,
        resident_indexed_grid_chunk=resident_indexed_grid_chunk,
        resident_grid_chunk=resident_grid_chunk,
        requested_resident_ao_cutoff=requested_resident_ao_cutoff,
        ao_capacity_fallback=ao_capacity_fallback,
        resident_ao_cutoff=resident_ao_cutoff,
        ao_maps=ao_maps,
        ao_producer=resident_ao_producer,
        resident_ao_cache_bytes=resident_ao_cache_bytes,
        ao_map_reserve=ao_map_reserve,
        ao_max_active_fraction=resident_ao_max_active_fraction,
        requested_tile_points=requested_tile_points,
        native_complete_integrals=native_complete_integrals,
        native_combined_integrals=native_combined_integrals,
        native_shell_full_range=native_shell_full_range,
        native_integral_resources=native_integral_resources,
        native_integral_host_reserve=native_integral_host_reserve,
        native_integral_device_peak=native_integral_device_peak,
        peak=peak,
        prepared=prepared,
        force_memory=force_memory,
        max_device_bytes=max_device_bytes,
        max_host_bytes=max_host_bytes,
        tensor_work=tensor_work,
        resident_grid_density=resident_grid_density,
        fixed_task_capacity=fixed_task_capacity,
        primitive_tile=primitive_tile,
        max_primitive_records=max_primitive_records,
        task_executions=task_executions,
        host_bound=host_bound,
        use_fitted_integrals=use_fitted_integrals,
    )


def complete_rks_cuda_gradient_diagnostic(
    state: typing.Any,
    basis: typing.Any,
    *,
    compiler: typing.Any,
    cache: typing.Any,
    aot_directory: typing.Any = None,
    native_grid_library: typing.Any = None,
    target: CudaTargetInfo | None = None,
    tile_points: int | None = 256,
    integral_terms: typing.Any = 32,
    primitive_tile: typing.Any = 4096,
    max_device_bytes: typing.Any = 512 << 20,
    max_host_bytes: typing.Any = 256 << 20,
    max_grid_points: typing.Any = 1_000_000,
    max_primitive_records: typing.Any = _DEFAULT_MAX_PRIMITIVE_RECORDS,
    max_grid_pair_visits: typing.Any = 100_000_000,
    max_pending_grid_tiles: typing.Any = 64,
    max_pending_grid_pair_visits: typing.Any = 100_000_000,
    max_ecp_pair_samples: int = 100_000_000,
    prepared: PreparedStationaryCudaExecution | None = None,
    profile_device: bool = False,
    resident_ao_cutoff: float | None = None,
    resident_ao_cache_bytes: int = 16 << 20,
    resident_ao_producer: str = "sampled-jets",
    resident_ao_max_active_fraction: float = 1.0,
    fp32_semilocal_geometry: bool = False,
) -> typing.Any:
    """Execute complete sources, optionally retaining owners for later replay.

    Only an explicit candidate with positive mixed work and a typed numerical
    failure can retry. Drain and discard all sources first, then execute once
    in strict arithmetic at the same authenticated state. Allocation, driver,
    identity failures never authorize a retry. Missing optional mixed transport
    has a separate strict replay, recorded as capability fallback, not numerical
    recovery. Neither replay recursively retries a failed strict execution.
    """
    started = perf_counter()
    kwargs = {
        "compiler": compiler,
        "cache": cache,
        "aot_directory": aot_directory,
        "native_grid_library": native_grid_library,
        "target": target,
        "tile_points": tile_points,
        "integral_terms": integral_terms,
        "primitive_tile": primitive_tile,
        "max_device_bytes": max_device_bytes,
        "max_host_bytes": max_host_bytes,
        "max_grid_points": max_grid_points,
        "max_primitive_records": max_primitive_records,
        "max_grid_pair_visits": max_grid_pair_visits,
        "max_pending_grid_tiles": max_pending_grid_tiles,
        "max_pending_grid_pair_visits": max_pending_grid_pair_visits,
        "max_ecp_pair_samples": max_ecp_pair_samples,
        "prepared": prepared,
        "profile_device": profile_device,
        "resident_ao_cutoff": resident_ao_cutoff,
        "resident_ao_cache_bytes": resident_ao_cache_bytes,
        "resident_ao_producer": resident_ao_producer,
        "resident_ao_max_active_fraction": resident_ao_max_active_fraction,
        "fp32_semilocal_geometry": fp32_semilocal_geometry,
    }
    if prepared is None:
        if not fp32_semilocal_geometry:
            return _complete_rks_cuda_gradient_diagnostic(state, basis, **kwargs)
        with PreparedStationaryCudaExecution() as temporary:
            kwargs["prepared"] = temporary
            return complete_rks_cuda_gradient_diagnostic(state, basis, **kwargs)
    if not isinstance(prepared, PreparedStationaryCudaExecution):
        raise TypeError("prepared CUDA execution has the wrong owner type")
    with prepared._lock:
        if prepared._lease.closed:
            raise RuntimeError("prepared stationary CUDA execution is closed")
        if prepared._lease.running:
            raise RuntimeError("prepared stationary CUDA execution is running")
        try:
            try:
                result = _complete_rks_cuda_gradient_diagnostic(state, basis, **kwargs)
            except _Fp32GeometryUnavailable as error:
                if not fp32_semilocal_geometry:
                    raise
                baseline = prepared._attempt_source_metrics
                attempts = (
                    {}
                    if baseline is None
                    else _metric_delta(prepared.sources.metrics(), baseline)
                )
                prepared._lease.mark_failure()
                prepared._discard_resources()
                kwargs["fp32_semilocal_geometry"] = False
                result = _complete_rks_cuda_gradient_diagnostic(state, basis, **kwargs)
                result = replace(
                    result,
                    work=MappingProxyType(
                        {
                            **result.work,
                            "fp32_semilocal_geometry_requested": True,
                            "fp32_geometry_unavailable": str(error),
                            "rejected_semilocal_work": attempts,
                            "endpoint_seconds": perf_counter() - started,
                        }
                    ),
                )
            except ArithmeticError:
                baseline = prepared._attempt_source_metrics
                if not fp32_semilocal_geometry or baseline is None:
                    raise
                attempts = _metric_delta(prepared.sources.metrics(), baseline)
                if not attempts.get("fp32_geometry_points", 0):
                    raise
                prepared._lease.mark_failure()
                prepared._discard_resources()
                kwargs["fp32_semilocal_geometry"] = False
                result = _complete_rks_cuda_gradient_diagnostic(state, basis, **kwargs)
                result = replace(
                    result,
                    work=MappingProxyType(
                        {
                            **result.work,
                            "fp32_semilocal_geometry_requested": True,
                            "fp64_geometry_retries": 1,
                            "rejected_semilocal_work": attempts,
                            "endpoint_seconds": perf_counter() - started,
                        }
                    ),
                )
        except BaseException:
            prepared._lease.mark_failure()
            if fp32_semilocal_geometry:
                prepared._discard_resources()
            raise
        prepared._lease.mark_success()
        return result
