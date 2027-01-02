"""Native ctypes/CUDA stationary source bridge, task packing, and geometry enqueue."""

from __future__ import annotations

import ctypes as ct
import os
import typing
from contextlib import nullcontext
from itertools import product

import numpy as np
from generative_compiler.common.native_call import checked_native_call
from generative_compiler.common.provenance import file_hash
from generativeqc_compiler.dft.cuda import GridTaskView
from generativeqc_compiler.integral.first_derivative_schedule import (
    COMPONENT_LABELS,
    derivative_binding,
)
from generativeqc_compiler.method.stationary_cuda import (
    encode_stationary_derivative_kind,
    stationary_aot_bundle_fingerprint,
)
from generativeqc_compiler.method.stationary_resources import (
    plan_stationary_cuda_resources,
)

from ._dft_gradient import _native_ao_atoms
from ._stationary_cuda_policies import (
    _BECKE_ANALYTIC_COUNTER_NAMES,
    _BECKE_PHASE_COUNTER_NAMES,
    _BECKE_PHASE_NAMES,
    _DEFAULT_MAX_PRIMITIVE_RECORDS,
    _DOUBLE,
    _INT,
    _REGISTERED_STATIONARY_CODES,
    _SOURCE_NAMES,
    _artifact_derivative_requests,
    _basis_topology_identity,
    _BoundedStationaryTaskExecutor,
    _checked,
    _component_domain,
    _component_mode,
    _ExclusiveWallTimeline,
    _Fp32GeometryUnavailable,
    _layout,
    _OrderedAoTaskInput,
    _PackagedStationarySymbols,
    _ptr,
    _resolve_becke_primitive_policy,
    _resolve_becke_zero_seed_policy,
    _resolve_phased_becke_policy,
    _resolve_restricted_point_policy,
    _stationary_density_jet_count,
    _StationaryTaskExecution,
)

if typing.TYPE_CHECKING:
    from generative_compiler.common.runtime_domain import RuntimeTaskDomain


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
            becke_primitive = _resolve_becke_primitive_policy(
                typing.cast("bool | None", becke_primitive)
            )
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
            assert configure_phased is not None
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
            assert configure_normalized is not None
            configure_normalized.argtypes = [ct.c_void_p, *tail]
            self._call("stationary_configure_becke_normalized_adjoint_v1", self.handle)
        elif self.becke_primitive_supported:
            assert configure_primitive is not None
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
        assert self.component_ids is not None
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
                charges
                if not isinstance(charges, np.ndarray) or scalar_charge
                else charges[source_begin:source_end]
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
