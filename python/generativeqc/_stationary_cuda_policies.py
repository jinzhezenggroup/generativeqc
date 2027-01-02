"""Policy resolvers, bounded task scheduling, and basis/layout helpers for stationary CUDA."""

from __future__ import annotations

import ctypes as ct
import os
import typing
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import numpy as np
from generative_compiler.common.provenance import canonical_hash
from generative_compiler.common.runtime_domain import RuntimeTaskPage
from generativeqc_compiler.dft._generated_native_semilocal import (
    SEMILOCAL_FAMILY_BY_CODE,
    SEMILOCAL_FAMILY_CODES,
)
from generativeqc_compiler.integral.first_derivative_schedule import (
    COMPONENT_LABELS,
    derivative_requests,
)
from generativeqc_compiler.method.stationary_cuda import (
    STATIONARY_RUNTIME_SOURCE_NAMES,
    qualified_sp_requests,
)
from generativeqc_compiler.xc._generated_split_hybrids import SPLIT_HYBRIDS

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
