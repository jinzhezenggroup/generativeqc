"""Explicit CUDA AO/feature execution with a persistent private plan/arena."""

from __future__ import annotations

import ctypes as ct
import threading
import typing
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from generative_compiler.common.arrays import immutable
from generative_compiler.common.cuda_runtime import (
    CUDA_PREPARATION_LOCK,
    CudaArtifact,
    CudaRuntimeMetrics,
)
from generative_compiler.common.native_call import checked_native_call
from generative_compiler.common.native_runtime import compile_runtime
from generative_compiler.common.provenance import canonical_hash, file_hash
from generative_compiler.common.resources import (
    MAX_BYTES,
    ResourceBudget,
    plan_resources,
)

from .ao import DOUBLE, SIZE, jet_indices, pointer
from .ao_cuda import emit_grid_source
from .ao_map_plan import ExactAoMapResources
from .density_source import DensitySource
from .features import requested_ingredients, spin_densities
from .grid import checked_int
from .indexed_layout import AoGridBlockLayout
from .native_semilocal import device_feature_ingredients
from .plan import plan_tiles
from .xc_kernel import GridXcConsumer, grid_xc_consumer


@dataclass(frozen=True)
class NativeGridLibrary:
    """Unbound native-build input; the consuming grid establishes its identity.

    This is not a verified artifact or a digest cache. Each new grid owner reads
    the current complete binary after resource admission, then creates its own
    immutable artifact record. Externally supplied CudaArtifact digests retain
    their independent verification path.
    """

    library: Path
    architecture: str

    def bind(self) -> CudaArtifact:
        """Read current binary bytes and establish the existing native-grid key."""
        path = Path(self.library).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"native CUDA library not found: {path}")
        digest = file_hash(path)
        identity = {
            "schema": "generativeqc.native-grid-aot.v1",
            "target": {"architecture": self.architecture},
        }
        return CudaArtifact(
            path,
            {
                "identity": identity,
                "binary_sha256": digest,
                "key": canonical_hash({"identity": identity, "binary_sha256": digest}),
                "artifact_kind": "native-build-aot",
            },
        )


class CudaAoMapAllocationError(MemoryError):
    """An optional native CSR allocation failed; dense scratch remains valid."""


class _AoGridWork(ct.Structure):
    """ABI mirror of native schedule counters; timing is opt-in and intrusive."""

    _fields_ = [
        (name, ct.c_uint64)
        for name in (
            "evaluation_passes",
            "deriv0_passes",
            "deriv1_passes",
            "deriv2_passes",
            "deriv3_passes",
            "deriv0_point_ao",
            "deriv1_point_ao",
            "deriv2_point_ao",
            "deriv3_point_ao",
            "evaluation_tiles",
            "evaluation_points",
            "active_point_ao",
            "dense_point_ao",
            "ao_jet_values",
            "discovery_passes",
            "discovery_point_ao",
            "discovery_ao_jet_values",
            "density_gather_passes",
            "density_gather_elements",
            "projection_passes",
            "projection_matrices",
            "projection_fma_pairs",
            "projection_output_values",
            "identical_spin_copy_bytes",
            "feature_passes",
            "ao_map_h2d_bytes",
            "scatter_passes",
            "scatter_elements",
            "orbital_feature_tiles",
        )
    ] + [
        (name, ct.c_double)
        for name in ("ao_stage_ms", "density_gather_ms", "projection_ms", "feature_ms")
    ]


class GridTaskView(ct.Structure):
    """Layout mirror of grid_task_view.cuh, borrowed only inside a task lease."""

    _fields_ = [
        ("version", ct.c_uint64),
        ("generation", ct.c_uint64),
        ("npoint", ct.c_size_t),
        ("nao", ct.c_size_t),
        ("nactive", ct.c_size_t),
        ("jets", ct.c_size_t),
        ("ao_ids", SIZE),
        ("points", DOUBLE),
        ("ao", DOUBLE),
        ("features", DOUBLE),
        ("local_potential", DOUBLE),
        ("potential", DOUBLE),
        ("stream", ct.c_void_p),
        ("error", ct.POINTER(ct.c_int)),
    ]


class DeviceGridTask:
    """Lease of a native task view; later consumers can operate on its stream.

    The owner serializes preparation and consumption. Only explicit diagnostic
    scatter inputs/outputs cross the host boundary; ordinary consumers write
    the view's local potential and call scatter without host arrays.
    """

    def __init__(
        self,
        owner: typing.Any,
        view: typing.Any,
        *,
        layout: AoGridBlockLayout | None = None,
    ) -> None:
        self._owner, self._view, self._active = owner, view, True
        self._layout = layout

    @property
    def view(self) -> typing.Any:
        if not self._active:
            raise RuntimeError("expired device grid task lease")
        return self._view

    @property
    def layout(self) -> AoGridBlockLayout:
        """Expose the current local TensorIR domain without downloading its map.

        An arbitrary caller-supplied sparse map has unknown derivative
        provenance. Only its producer can qualify higher-order map reuse;
        evaluated jet shape alone is not that qualification.
        """
        view = self.view
        if self._layout is None:
            self._layout = AoGridBlockLayout(
                view.nao,
                view.nactive,
                view.npoint,
                self._owner.plan.order,
                self._owner.basis_identity,
                bool(view.ao_ids),
                basis_generation=getattr(self._owner, "basis_generation", None),
                geometry_generation=getattr(self._owner, "geometry_generation", None),
            )
        return self._layout

    def scatter(
        self,
        local: typing.Any = None,
        *,
        reset: typing.Any = False,
        download: typing.Any = False,
    ) -> typing.Any:
        """Accumulate symmetric spin-local matrices through the explicit AO map.

        A device failure may partially update the global matrix. Retry with
        ``reset=True`` (or start a new density execution) to discard it; error
        status is fresh for every scatter attempt.
        """
        if self._owner.plan.features_only:
            raise RuntimeError("features-only CUDA grids cannot assemble potentials")
        view = self.view
        if type(reset) is not bool or type(download) is not bool:
            raise ValueError("scatter flags must be boolean")
        if local is not None:
            local = immutable(local, shape=(2, view.nactive, view.nactive))
            if not np.allclose(local, local.swapaxes(1, 2), atol=1e-12, rtol=1e-10):
                raise ValueError("local potential must be symmetric")
        result = np.empty((2, view.nao, view.nao)) if download else None
        self._owner._call(
            "grid_cuda_scatter_v1",
            self._owner._handle,
            view.generation,
            None if local is None else pointer(local),
            int(reset),
            None if result is None else pointer(result),
        )
        return None if result is None else immutable(result)

    def density_jets(self, jets: typing.Any) -> typing.Any:
        """Borrow [spin,4,point,active AO] D-contracted jets within this lease.

        Only requested jet slots are valid. Call before xc(), which reuses
        the work arena. The consumer must finish on view.stream before return.
        """
        view = self.view
        if type(jets) is not int or jets not in (1, 4):
            raise ValueError("contracted jet domain must be one or four")
        output = DOUBLE()
        self._owner._call(
            "grid_cuda_density_jets_v1",
            self._owner._handle,
            view.generation,
            jets,
            ct.byref(output),
        )
        return output

    def density_jets_binding(self, jets: typing.Any) -> tuple[typing.Any, int]:
        """Borrow jets and producer flags from this exact task generation.

        Bit zero witnesses equal spin features from an owned restricted density
        split. It is meaningful only while this lease remains active. Older
        native artifacts return the existing jets with no proof, so consumers
        retain their general path rather than trusting a functional label.
        """
        view = self.view
        if type(jets) is not int or jets not in (1, 4):
            raise ValueError("contracted jet domain must be one or four")
        if not hasattr(self._owner._library, "grid_cuda_density_jets_v2"):
            return self.density_jets(jets), 0
        output, flags = DOUBLE(), ct.c_uint64()
        self._owner._call(
            "grid_cuda_density_jets_v2",
            self._owner._handle,
            view.generation,
            jets,
            ct.byref(output),
            ct.byref(flags),
        )
        return output, flags.value

    def xc(
        self,
        weights: typing.Any,
        functional: typing.Any,
        *,
        restricted: typing.Any = False,
        reset: typing.Any = False,
        download: typing.Any = False,
        matrix_precision: str = "fp64",
    ) -> typing.Any:
        """Evaluate artifact-admitted XC and scatter its local spin potentials.

        AO jets and density features remain device-resident. Only the tile's
        three scalar integrals and, when requested, the accumulated global
        potential cross back to the host.
        """
        if self._owner.plan.features_only:
            raise RuntimeError("features-only CUDA grids cannot assemble potentials")
        view = self.view
        capability = self._owner.xc_capability(
            functional, spin="unpolarized" if restricted else "polarized"
        )
        if capability is None:
            raise ValueError("native CUDA XC artifact does not support this functional")
        if (
            type(restricted) is not bool
            or type(reset) is not bool
            or type(download) is not bool
        ):
            raise ValueError("XC flags must be boolean")
        weights = immutable(weights, shape=(view.npoint,))
        if matrix_precision not in ("fp64", "fp32"):
            raise ValueError("XC matrix precision must be fp64 or fp32")
        integrals = np.empty(3)
        self._owner._call(
            "grid_cuda_xc_v3",
            self._owner._handle,
            view.generation,
            capability.evaluator,
            int(restricted),
            1,
            int(matrix_precision == "fp32"),
            pointer(weights),
            len(weights),
            pointer(integrals),
        )
        potential = self.scatter(reset=reset, download=download)
        return immutable(integrals), potential


def compile_cuda(
    compiler: typing.Any,
    cache: typing.Any,
    *,
    ao_radial_reuse: bool = False,
    xc_kernel: typing.Any = None,
) -> typing.Any:
    """Compile the device runtime without running a GPU or importing PySCF."""
    source, identity, headers = emit_grid_source(
        ao_radial_reuse=ao_radial_reuse, xc_kernel=xc_kernel
    )
    folder = Path(cache).resolve() / "source" / identity
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "grid.cu"
    if path.exists() and path.read_text() != source:
        raise ValueError("generated grid source identity mismatch")
    path.write_text(source)
    include_root = headers[-1].parents[1]
    return compile_runtime(
        compiler,
        cache,
        path,
        headers=headers,
        libraries=("cublas",),
        options=(
            "-std=c++20",
            "--fmad=false",
            f"-I{headers[0].parent}",
            f"-I{headers[0].parent.parent}",
            f"-I{include_root}",
        ),
    )


class CudaGrid:
    """Own basis/D/B/tiles and execute AO jets, prepared contractions and invariants.

    Grid generation and partition weights remain on the CPU. Points upload
    explicitly, features download explicitly, and AO jets download only when
    requested by validation or a CPU consumer. No molecular AO grid is retained. Calls on
    one plan are serialized; different plans own independent arenas/streams.
    ``features_only=True`` removes host potential-scatter staging from admission
    and rejects potential assembly before packing inputs; native device buffers
    keep their ordinary bound. Density preparation and feature/jet reads remain
    available, including indexed and resident-point leases.
    """

    _fixed = frozenset(
        (
            "plan",
            "ingredients",
            "basis_identity",
            "basis_generation",
            "artifact",
            "resource_plan",
            "device_id",
            "compiled_xc_identity",
        )
    )

    def __setattr__(self, name: typing.Any, value: typing.Any) -> None:
        if name in self._fixed and name in self.__dict__:
            raise AttributeError(
                "CUDA scientific topology is immutable; prepare a new owner"
            )
        super().__setattr__(name, value)

    @property
    def geometry_generation(self) -> int:
        """Monotonic center-rebind epoch for geometry-bound resident consumers."""
        return self._geometry_generation

    @property
    def source_stamp(self) -> typing.Any:
        """Read-only identity of the successfully uploaded current source."""
        return self._source_stamp

    @property
    def source_kind(self) -> typing.Any:
        """Selected route; reset to the empty D state when an upload fails."""
        return self._source_kind

    @property
    def fallback_reason(self) -> typing.Any:
        """Explicit availability decision; no matrix approximation is implied."""
        return self._fallback_reason

    @property
    def source_statistics(self) -> typing.Any:
        """Detached identity, packing and upload diagnostics."""
        return dict(self._source_statistics)

    def xc_capability(
        self, functional: typing.Any, *, spin: str | None = None
    ) -> typing.Any:
        """Resolve exact scientific identity against this immutable artifact."""
        return grid_xc_consumer(functional, self.compiled_xc_identity, spin=spin)

    def __init__(
        self,
        basis: typing.Any,
        artifact: typing.Any,
        *,
        order: typing.Any = 1,
        tile_points: typing.Any = 256,
        budget_bytes: typing.Any = None,
        device_id: typing.Any = 0,
        grid: typing.Any = None,
        active_ao_capacity: typing.Any = None,
        orbital_capacity: typing.Any = None,
        orbital_tile: typing.Any = 32,
        features_only: bool = False,
        ingredients: typing.Any = None,
        resource_budget: typing.Any = None,
        basis_generation: typing.Any = 0,
    ) -> None:
        self._lock = threading.RLock()
        self._handle = ct.c_void_p()
        self._density_ready = False
        self._borrowed = False
        self._natom = basis.natom
        self._geometry_generation = 0
        self._source_stamp = None
        self._source_kind = "density_matrix"
        self._fallback_reason = "missing_orbitals"
        self._source_statistics = {}
        self.ingredients = requested_ingredients(ingredients)
        self.basis_generation = checked_int(basis_generation, "basis generation", low=0)
        checked_int(device_id, "visible device ordinal", low=0)
        if resource_budget is not None and budget_bytes is not None:
            raise ValueError("use the shared resource budget or the legacy grid budget")
        self.plan = plan_tiles(
            basis,
            backend="cuda",
            order=order,
            tile_points=tile_points,
            budget_bytes=(
                MAX_BYTES
                if resource_budget is not None
                else (256 << 20 if budget_bytes is None else budget_bytes)
            ),
            grid=grid,
            active_ao_capacity=active_ao_capacity,
            orbital_capacity=orbital_capacity,
            orbital_tile=orbital_tile,
            features_only=features_only,
        )
        self.resource_plan = plan_resources(
            (self.plan.resource_request(self.ingredients, device_id),),
            resource_budget or ResourceBudget(),
        ).require_feasible()
        if isinstance(artifact, NativeGridLibrary):
            # Native-build requests carry no earlier digest to validate. Bind
            # once here, immediately before loading, instead of hashing once in
            # the caller to create an artifact and again here to consume it.
            artifact = artifact.bind()
        elif file_hash(artifact.library) != artifact.metadata["binary_sha256"]:
            raise ValueError("CUDA grid binary hash mismatch")
        self.basis_identity = basis.identity
        self.artifact = artifact
        self.device_id = device_id
        lib = self._library = ct.CDLL(str(artifact.library))
        lib.grid_cuda_xc_identity_v1.restype = ct.c_char_p
        lib.grid_cuda_xc_identity_v1.argtypes = []
        self.compiled_xc_identity = lib.grid_cuda_xc_identity_v1().decode()
        lib.grid_cuda_create_v1.argtypes = [
            ct.c_int,
            ct.c_int,
            ct.c_int,
            SIZE,
            DOUBLE,
            ct.c_size_t,
            ct.c_uint,
            ct.c_size_t,
            ct.POINTER(ct.c_void_p),
            ct.c_char_p,
            ct.c_size_t,
        ]
        lib.grid_cuda_create_v2.argtypes = [
            *lib.grid_cuda_create_v1.argtypes[:8],
            ct.c_size_t,
            *lib.grid_cuda_create_v1.argtypes[8:],
        ]
        lib.grid_cuda_create_v3.argtypes = [
            *lib.grid_cuda_create_v2.argtypes[:-3],
            SIZE,
            ct.c_size_t,
            ct.c_uint,
            *lib.grid_cuda_create_v2.argtypes[-3:],
        ]
        lib.grid_cuda_destroy_v1.argtypes = [ct.c_void_p]
        lib.grid_cuda_destroy_v1.restype = None
        lib.grid_cuda_centers_v1.argtypes = [
            ct.c_void_p,
            DOUBLE,
            ct.c_size_t,
            ct.c_char_p,
            ct.c_size_t,
        ]
        lib.grid_cuda_density_v1.argtypes = [
            ct.c_void_p,
            DOUBLE,
            ct.c_size_t,
            ct.c_char_p,
            ct.c_size_t,
        ]
        lib.grid_cuda_density_device_v1.argtypes = [
            ct.c_void_p,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_size_t,
            ct.c_uint,
            ct.c_void_p,
            ct.c_char_p,
            ct.c_size_t,
        ]
        lib.grid_cuda_source_v1.argtypes = [
            ct.c_void_p,
            DOUBLE,
            ct.c_size_t,
            DOUBLE,
            DOUBLE,
            SIZE,
            ct.c_int,
            ct.c_char_p,
            ct.c_size_t,
        ]
        lib.grid_cuda_run_v1.argtypes = [
            ct.c_void_p,
            DOUBLE,
            ct.c_size_t,
            ct.c_int,
            DOUBLE,
            DOUBLE,
            ct.c_char_p,
            ct.c_size_t,
        ]
        selected_run_args = [
            ct.c_void_p,
            DOUBLE,
            ct.c_size_t,
            ct.c_int,
            SIZE,
            ct.c_size_t,
            DOUBLE,
            DOUBLE,
            ct.c_char_p,
            ct.c_size_t,
        ]
        lib.grid_cuda_run_selected_v1.argtypes = selected_run_args
        lib.grid_cuda_run_selected_deferred_v1.argtypes = selected_run_args
        lib.grid_cuda_run_selected_device_deferred_v1.argtypes = [
            ct.c_void_p,
            ct.c_void_p,
            ct.c_size_t,
            ct.c_int,
            SIZE,
            ct.c_size_t,
            DOUBLE,
            DOUBLE,
            ct.c_char_p,
            ct.c_size_t,
        ]
        # Older artifact libraries retain the identity/explicit-map routes.
        # Discovery is an optional capability, checked only when requested.
        for selector in (
            "grid_cuda_select_ao_device_v1",
            "grid_cuda_screen_ao_region_device_v1",
        ):
            if not hasattr(lib, selector):
                continue
            getattr(lib, selector).argtypes = [
                ct.c_void_p,
                ct.c_void_p,
                ct.c_size_t,
                ct.c_double,
                ct.POINTER(ct.c_uint),
                ct.c_char_p,
                ct.c_size_t,
            ]
        if hasattr(lib, "grid_cuda_prepare_ao_map_device_v1"):
            lib.grid_cuda_prepare_ao_map_device_v1.argtypes = [
                ct.c_void_p,
                ct.c_void_p,
                ct.c_size_t,
                ct.c_double,
                ct.c_size_t,
                ct.c_char_p,
                SIZE,
                ct.c_char_p,
                ct.c_size_t,
            ]
            if hasattr(lib, "grid_cuda_prepare_exact_ao_map_device_v1"):
                lib.grid_cuda_prepare_exact_ao_map_device_v1.argtypes = (
                    lib.grid_cuda_prepare_ao_map_device_v1.argtypes
                )
            lib.grid_cuda_run_ao_map_device_deferred_v1.argtypes = [
                ct.c_void_p,
                ct.c_void_p,
                ct.c_size_t,
                ct.c_size_t,
                ct.c_char_p,
                ct.c_char_p,
                ct.c_size_t,
            ]
        lib.grid_cuda_view_v1.argtypes = [
            ct.c_void_p,
            ct.POINTER(GridTaskView),
            ct.c_char_p,
            ct.c_size_t,
        ]
        lib.grid_cuda_density_jets_v1.argtypes = [
            ct.c_void_p,
            ct.c_uint64,
            ct.c_uint,
            ct.POINTER(DOUBLE),
            ct.c_char_p,
            ct.c_size_t,
        ]
        if hasattr(lib, "grid_cuda_density_jets_v2"):
            lib.grid_cuda_density_jets_v2.argtypes = [
                ct.c_void_p,
                ct.c_uint64,
                ct.c_uint,
                ct.POINTER(DOUBLE),
                ct.POINTER(ct.c_uint64),
                ct.c_char_p,
                ct.c_size_t,
            ]
        lib.grid_cuda_xc_v3.argtypes = [
            ct.c_void_p,
            ct.c_uint64,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            DOUBLE,
            ct.c_size_t,
            DOUBLE,
            ct.c_char_p,
            ct.c_size_t,
        ]
        lib.grid_cuda_xc_batch_create_v1.argtypes = [
            ct.c_void_p,
            ct.c_size_t,
            ct.c_int,
            ct.c_size_t,
            ct.POINTER(ct.c_void_p),
            ct.c_char_p,
            ct.c_size_t,
        ]
        lib.grid_cuda_xc_batch_destroy_v1.argtypes = [
            ct.c_void_p,
            ct.c_void_p,
            ct.c_char_p,
            ct.c_size_t,
        ]
        lib.grid_cuda_xc_batch_enqueue_v1.argtypes = [
            ct.c_void_p,
            ct.c_void_p,
            ct.c_uint64,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_int,
            DOUBLE,
            ct.c_size_t,
            DOUBLE,
            DOUBLE,
            ct.c_char_p,
            ct.c_size_t,
        ]
        lib.grid_cuda_scatter_v1.argtypes = [
            ct.c_void_p,
            ct.c_uint64,
            DOUBLE,
            ct.c_int,
            DOUBLE,
            ct.c_char_p,
            ct.c_size_t,
        ]
        lib.grid_cuda_lowering_v1.argtypes = [
            ct.c_void_p,
            ct.POINTER(ct.c_char_p),
            SIZE,
            ct.POINTER(ct.c_double),
            ct.c_char_p,
            ct.c_size_t,
        ]
        lib.grid_cuda_metrics_v1.argtypes = [
            ct.c_void_p,
            ct.POINTER(CudaRuntimeMetrics),
            ct.POINTER(ct.c_int),
            ct.c_char_p,
            ct.c_size_t,
        ]
        if hasattr(lib, "grid_cuda_work_metrics_v1"):
            lib.grid_cuda_work_metrics_v1.argtypes = [
                ct.c_void_p,
                ct.POINTER(_AoGridWork),
                ct.c_char_p,
                ct.c_size_t,
            ]
        if hasattr(lib, "grid_cuda_profile_stages_v1"):
            lib.grid_cuda_profile_stages_v1.argtypes = [
                ct.c_void_p,
                ct.c_int,
                ct.c_char_p,
                ct.c_size_t,
            ]
        architecture = artifact.metadata["identity"]["target"]["architecture"]
        number = int(architecture.removeprefix("sm_"))
        with CUDA_PREPARATION_LOCK:
            self._call(
                "grid_cuda_create_v3",
                device_id,
                number // 10,
                number % 10,
                (ct.c_size_t * 3)(basis.natom, basis.nprimitive, basis.nao),
                pointer(basis.packed),
                tile_points,
                order,
                self.plan.allocation_bytes,
                0 if active_ao_capacity is None else active_ao_capacity,
                None
                if self.plan.orbital_capacity is None
                else (ct.c_size_t * 2)(*self.plan.orbital_capacity),
                self.plan.orbital_tile,
                sum(
                    1 << ("rho", "gradient", "sigma", "tau").index(k)
                    for k in self.ingredients
                ),
                ct.byref(self._handle),
            )

    def _call(self, name: typing.Any, *args: typing.Any) -> None:
        checked_native_call(getattr(self._library, name), *args)

    def _check_open(self) -> None:
        if not self._handle:
            raise RuntimeError("CUDA grid plan is closed")
        if self._borrowed:
            raise RuntimeError("CUDA grid buffers are leased to a task consumer")

    def _rebind_centers(self, centers: typing.Any) -> None:
        """Refresh geometry only; scientific topology and allocation stay fixed."""
        with self._lock:
            self._check_open()
            value = np.asarray(centers)
            if (
                value.shape != (self._natom, 3)
                or value.dtype != np.float64
                or not np.isfinite(value).all()
            ):
                raise ValueError("CUDA grid centers require finite float64 [atom,3]")
            value = np.ascontiguousarray(value)
            self._density_ready = False
            self._source_stamp = None
            self._source_kind = "density_matrix"
            self._fallback_reason = "missing_orbitals"
            self._source_statistics = {}
            # Revoke cached geometry even when the native update fails: a failed
            # device call cannot establish that the old centers remain intact.
            self._geometry_generation += 1
            self._call("grid_cuda_centers_v1", self._handle, pointer(value), value.size)

    def set_density(self, density: typing.Any) -> None:
        """Validate and replace both spin matrices; no old-density reuse is implicit."""
        with self._lock:
            self._check_open()
            d = spin_densities(density, self.plan.nao)
            self._density_ready = False
            self._source_stamp = None
            self._source_kind = "density_matrix"
            self._fallback_reason = "missing_orbitals"
            self._source_statistics = {}
            self._call("grid_cuda_density_v1", self._handle, pointer(d), d.size)
            self._density_ready = True

    def set_density_device(
        self,
        *,
        device_id: typing.Any,
        alpha: typing.Any,
        beta: typing.Any,
        matrix_elements: typing.Any,
        spins: typing.Any,
        source_stream: typing.Any,
    ) -> None:
        """Borrow a token-checked resident KS density without host staging.

        Native execution copies/splits on the producer stream and establishes
        device-side ordering with this grid owner's stream. The external source
        allocation remains owned by the KS plan.
        """
        with self._lock:
            self._check_open()
            device_id = checked_int(device_id, "resident density device", low=0)
            matrix_elements = checked_int(
                matrix_elements, "resident density matrix elements", low=1
            )
            spins = checked_int(spins, "resident density spins", low=1)
            if (
                device_id != self.device_id
                or matrix_elements != self.plan.nao * self.plan.nao
                or spins not in (1, 2)
                or type(alpha) is not int
                or alpha <= 0
                or (spins == 2 and (type(beta) is not int or beta <= 0))
                or (spins == 1 and beta not in (None, 0))
                or type(source_stream) is not int
                or source_stream <= 0
            ):
                raise ValueError("incompatible resident CUDA density binding")
            self._density_ready = False
            self._source_stamp = None
            self._source_kind = "density_matrix"
            self._fallback_reason = "missing_orbitals"
            self._source_statistics = {}
            before = perf_counter()
            self._call(
                "grid_cuda_density_device_v1",
                self._handle,
                ct.c_void_p(alpha),
                ct.c_void_p(0 if beta is None else beta),
                matrix_elements,
                spins,
                ct.c_void_p(source_stream),
            )
            self._source_kind = "resident_density"
            self._fallback_reason = None
            self._source_statistics = {
                "source_kind": self._source_kind,
                "source_upload_seconds": perf_counter() - before,
                "source_upload_bytes": 0,
                "source_device_copy_bytes": matrix_elements
                * 8
                * (2 if spins == 2 else 1),
            }
            self._density_ready = True

    def set_source(
        self, source: typing.Any, *, stamp: typing.Any, route: typing.Any = "auto"
    ) -> None:
        """Upload one checked current D/B pair; never reconstruct D on tile replay.

        DensitySource performs external-factor validation before this boundary.
        The caller carries its current stamp; geometry/basis generations must
        match this owner. Auto selects an available validated route, with an
        explicit D fallback when factors or prepared capacity are unavailable.
        This is an availability policy, not the #168 performance selector.
        """
        with self._lock:
            self._check_open()
            if not isinstance(source, DensitySource):
                raise TypeError("expected a validated DensitySource")
            if stamp != source.stamp or (
                stamp.basis_identity != self.basis_identity
                or stamp.basis_generation != self.basis_generation
                or source.density.shape != (2, self.plan.nao, self.plan.nao)
            ):
                raise ValueError("stale density source or CUDA basis generation")
            if route not in ("auto", "density_matrix", "orbitals"):
                raise ValueError("unsupported density feature route")
            counts = (
                (0, 0)
                if source.occupations is None
                else tuple(map(len, source.occupations))
            )
            reason = source.fallback_reason
            available = source.source_kind == "orbitals"
            if available and (
                self.plan.orbital_capacity is None
                or any(
                    n > cap
                    for n, cap in zip(counts, self.plan.orbital_capacity, strict=True)
                )
            ):
                available, reason = False, "orbital_capacity_exceeded"
            if route == "orbitals" and not available:
                raise ValueError(f"orbital route unavailable: {reason}")
            use_orbitals = available and route != "density_matrix"
            before = perf_counter()
            factors = (
                tuple(
                    immutable(c * np.sqrt(f))
                    for c, f in zip(
                        source.coefficients, source.occupations, strict=True
                    )
                )
                if use_orbitals
                else ()
            )
            packing_seconds = perf_counter() - before
            counts = counts if use_orbitals else (0, 0)
            self._density_ready = False
            self._source_stamp = None
            self._source_kind = "density_matrix"
            self._fallback_reason = "missing_orbitals"
            self._source_statistics = {}
            before = perf_counter()
            self._call(
                "grid_cuda_source_v1",
                self._handle,
                pointer(source.density),
                source.density.size,
                pointer(factors[0]) if factors else None,
                pointer(factors[1]) if factors else None,
                (ct.c_size_t * 2)(*counts),
                int(use_orbitals),
            )
            self._source_stamp = stamp
            self._source_kind = "orbitals" if use_orbitals else "density_matrix"
            self._fallback_reason = (
                None
                if use_orbitals
                else (
                    "requested_density_matrix" if route == "density_matrix" else reason
                )
            )
            self._source_statistics = {
                "source_identity": stamp.identity,
                "factor_identity": source.factor_identity if use_orbitals else None,
                "source_kind": self.source_kind,
                "fallback_reason": self.fallback_reason,
                "occupied_counts": counts,
                "factor_packing_seconds": packing_seconds,
                "source_upload_seconds": perf_counter() - before,
                "source_upload_bytes": source.density.nbytes
                + sum(f.nbytes for f in factors),
            }
            self._density_ready = True

    def _selected_ao_map(self, ao_ids: typing.Any) -> tuple[int, typing.Any]:
        """Validate a host AO map shared by host-point and resident-point leases.

        The native owner copies selected indices into its charged device buffer
        and gathers the complete D[I,I] panel. None retains the identity fast
        path; an empty explicit map publishes zero features.
        """
        active = self.plan.nao
        selected = None
        if self.plan.active_ao_capacity is None:
            if ao_ids is not None:
                raise ValueError("active AO maps require a local CUDA plan")
        else:
            if ao_ids is None:
                if self.plan.active_ao_capacity < self.plan.nao:
                    raise ValueError(
                        "identity AO map exceeds the prepared local capacity"
                    )
                active = self.plan.nao
            else:
                raw_ids = np.asarray(ao_ids)
                if raw_ids.ndim != 1 or (
                    raw_ids.size
                    and (
                        raw_ids.dtype.kind not in "iu"
                        or np.any(raw_ids < 0)
                        or np.any(raw_ids >= self.plan.nao)
                        or np.any(raw_ids[1:] <= raw_ids[:-1])
                    )
                ):
                    raise ValueError(
                        "active AO IDs must be sorted unique in-range integers"
                    )
                active = len(raw_ids)
                if active > self.plan.active_ao_capacity:
                    raise ValueError("active AO map exceeds the prepared capacity")
                selected = np.array(raw_ids, dtype=np.uintp, copy=True)
        return active, selected

    def evaluate(
        self,
        points: typing.Any,
        *,
        features: typing.Any = True,
        download_jets: typing.Any = False,
        ao_ids: typing.Any = None,
        download_features: typing.Any = True,
        stamp: typing.Any = None,
        block_layout: AoGridBlockLayout | None = None,
        _defer_error_to_consumer: typing.Any = False,
    ) -> typing.Any:
        """Return one detached result tile; no downstream CPU arithmetic fallback."""
        raw = np.asarray(points)
        if raw.ndim != 2 or raw.shape[1] != 3 or len(raw) > self.plan.tile_points:
            raise ValueError("grid points exceed the prepared tile shape")
        if (
            type(features) is not bool
            or type(download_jets) is not bool
            or type(download_features) is not bool
            or type(_defer_error_to_consumer) is not bool
            or not (features or download_jets)
        ):
            raise ValueError("request features and/or AO jets")
        if _defer_error_to_consumer and (
            not features or download_features or download_jets
        ):
            raise ValueError(
                "deferred CUDA grid errors require device-only feature publication"
            )
        with self._lock:
            self._check_open()
            need_first = any(k != "rho" for k in self.ingredients)
            if features and (
                (need_first and self.plan.order < 1) or not self._density_ready
            ):
                raise ValueError(
                    "features require the requested derivatives and supplied density"
                )
            if (
                features
                and self.source_stamp is not None
                and stamp != self.source_stamp
            ):
                raise ValueError("stale or missing current CUDA density source stamp")
            points = immutable(raw)
            active, selected = self._selected_ao_map(ao_ids)
            self._admit_block_layout(
                block_layout, active, len(points), indexed=selected is not None
            )
            values = (
                np.empty((13, len(points))) if features and download_features else None
            )
            jets = (
                np.empty((len(jet_indices(self.plan.order)), len(points), active))
                if download_jets
                else None
            )
            self._call(
                (
                    "grid_cuda_run_selected_deferred_v1"
                    if _defer_error_to_consumer
                    else "grid_cuda_run_selected_v1"
                ),
                self._handle,
                pointer(points),
                len(points),
                int(features),
                None if selected is None else selected.ctypes.data_as(SIZE),
                active,
                pointer(values) if values is not None else None,
                pointer(jets) if jets is not None else None,
            )
            result = {}
            if values is not None:
                # The transfer ABI has thirteen slots, but publication copies
                # belong only to the features actually requested on the GPU.
                for key in self.ingredients:
                    if key == "gradient":
                        value = (
                            values[[1, 2, 3, 6, 7, 8]]
                            .reshape(2, 3, len(points))
                            .transpose(0, 2, 1)
                        )
                    else:
                        value = values[
                            {"rho": [0, 5], "tau": [4, 9], "sigma": slice(10, 13)}[key]
                        ]
                    result[key] = immutable(value)
            if download_jets:
                result["ao_jets"] = immutable(jets)
            return result

    @contextmanager
    def _borrow_current_task(
        self, block_layout: AoGridBlockLayout | None = None
    ) -> typing.Any:
        """Lend the buffers from the immediately preceding evaluated tile."""
        view = GridTaskView()
        self._call("grid_cuda_view_v1", self._handle, ct.byref(view))
        if block_layout is not None and block_layout.indexed != bool(view.ao_ids):
            raise RuntimeError("native task map differs from admitted indexed layout")
        self._borrowed = True
        lease = DeviceGridTask(self, view, layout=block_layout)
        try:
            yield lease
        finally:
            lease._active = False
            self._borrowed = False

    @contextmanager
    def _task(
        self,
        points: typing.Any,
        ao_ids: typing.Any,
        *,
        stamp: typing.Any = None,
        defer_error_to_consumer: typing.Any = False,
        block_layout: AoGridBlockLayout | None = None,
    ) -> typing.Any:
        """Evaluate local features and lend their current private device view.

        A deferred error lease is valid only for a same-stream consumer that
        inspects or propagates view.error before reading AO/features.
        """
        if type(defer_error_to_consumer) is not bool:
            raise ValueError("deferred grid error flag must be boolean")
        self.evaluate(
            points,
            ao_ids=ao_ids,
            download_features=False,
            stamp=stamp,
            block_layout=block_layout,
            _defer_error_to_consumer=defer_error_to_consumer,
        )
        with self._borrow_current_task(block_layout) as lease:
            yield lease

    @contextmanager
    def task(
        self,
        points: typing.Any,
        ao_ids: typing.Any,
        *,
        stamp: typing.Any = None,
        block_layout: AoGridBlockLayout | None = None,
    ) -> typing.Any:
        """Evaluate full features and lend device buffers with no array D2H.

        Consumers enqueue on ``lease.view.stream`` and finish while the lease
        is held. Reconfiguration, density changes and nested tasks are rejected.
        Only the scalar device error status is downloaded automatically.
        """
        with self._lock:
            self._check_open()
            if set(self.ingredients) != {"rho", "gradient", "sigma", "tau"}:
                raise ValueError("device task ABI v1 requires the full feature layout")
            with self._task(
                points, ao_ids, stamp=stamp, block_layout=block_layout
            ) as lease:
                yield lease

    @contextmanager
    def xc_task(
        self,
        points: typing.Any,
        ao_ids: typing.Any,
        functional: typing.Any,
        *,
        stamp: typing.Any = None,
        block_layout: AoGridBlockLayout | None = None,
    ) -> typing.Any:
        """Lend the minimal prepared feature layout required by native CUDA XC."""
        if isinstance(functional, GridXcConsumer):
            capability = self.xc_capability(functional)
            if capability is None:
                raise ValueError(
                    "native CUDA XC artifact does not support this functional"
                )
            required = capability.ingredients
        else:
            required = device_feature_ingredients(functional)
        # Scientific XC evaluation belongs to the downstream consumer; this
        # lease is selected solely from the functional ingredient contract.
        with self.feature_task(
            points, ao_ids, required, stamp=stamp, block_layout=block_layout
        ) as lease:
            yield lease

    @staticmethod
    def _normalize_task_ingredients(
        ingredients: typing.Iterable[str],
    ) -> tuple[set[str], set[str]]:
        """Return published and device-required feature contracts.

        FunctionalSpec sigma is represented by Cartesian gradients in the
        resident task ABI. Keep the requested host publication contract
        separate so composed consumers never need a functional-name alias.
        """
        published = set(ingredients)
        if (
            not published
            or not published <= {"rho", "sigma", "gradient", "tau"}
            or "rho" not in published
        ):
            raise ValueError("unsupported CUDA task ingredient contract")
        required = set(published)
        if "sigma" in required:
            required.remove("sigma")
            required.add("gradient")
        return published, required

    def _admit_block_layout(
        self,
        layout: AoGridBlockLayout | None,
        active: int,
        count: int,
        *,
        indexed: bool | None = None,
    ) -> None:
        """Validate typed producer provenance before enqueuing any CUDA work."""
        if layout is None:
            return
        if not isinstance(layout, AoGridBlockLayout):
            raise TypeError("grid block layout must be an AoGridBlockLayout")
        if (
            layout.nao != self.plan.nao
            or layout.nactive != active
            or layout.npoint != count
            or layout.derivative_order != self.plan.order
            or layout.basis_identity != self.basis_identity
            or (indexed is not None and layout.indexed != indexed)
            or (
                layout.basis_generation is not None
                and layout.basis_generation != self.basis_generation
            )
            or (
                layout.geometry_generation is not None
                and layout.geometry_generation != self.geometry_generation
            )
        ):
            raise ValueError("indexed grid block layout differs from its current owner")
        layout.require_derivative_order(self.plan.order)

    @contextmanager
    def _borrow_stationary_runner(
        self, ingredients: typing.Iterable[str], *, indexed: bool = False
    ) -> typing.Any:
        """Lease the current grid for a same-stream native stationary window."""
        _, required = self._normalize_task_ingredients(ingredients)
        with self._lock:
            self._check_open()
            if not required.issubset(self.ingredients):
                raise ValueError("prepared CUDA features do not cover native XC")
            if not self._density_ready or self.source_stamp is not None:
                raise ValueError(
                    "native grid window requires current unstamped density"
                )
            functions = tuple(
                ct.cast(getattr(self._library, name), ct.c_void_p)
                for name in (
                    "grid_cuda_run_ao_map_device_deferred_v1"
                    if indexed
                    else "grid_cuda_run_selected_device_deferred_v1",
                    "grid_cuda_view_v1",
                    "grid_cuda_density_jets_v2",
                )
            )
            self._borrowed = True
            try:
                yield self._handle, functions
            finally:
                self._borrowed = False

    @property
    def _supports_dense_stationary_runner(self) -> bool:
        return all(
            hasattr(self._library, name)
            for name in (
                "grid_cuda_run_selected_device_deferred_v1",
                "grid_cuda_view_v1",
                "grid_cuda_density_jets_v2",
            )
        )

    @property
    def _supports_indexed_stationary_runner(self) -> bool:
        return self._supports_dense_stationary_runner and hasattr(
            self._library, "grid_cuda_run_ao_map_device_deferred_v1"
        )

    @contextmanager
    def feature_task_device_points(
        self,
        device_points: typing.Any,
        point_count: typing.Any,
        ao_ids: typing.Any,
        ingredients: typing.Iterable[str],
        *,
        stamp: typing.Any = None,
        block_layout: AoGridBlockLayout | None = None,
    ) -> typing.Any:
        """Lend AO/features from immutable resident CUDA point coordinates.

        This device-only path is deliberately deferred: the downstream same-stream
        consumer propagates the grid error before reading AO/features. The point
        allocation remains caller-owned and must outlive the lease. Dense
        owners expose read-only AO/features with no potential/scatter buffers;
        explicit AO maps still require a capacity-qualified indexed owner.
        """
        _, required = self._normalize_task_ingredients(ingredients)
        with self._lock:
            self._check_open()
            if not required.issubset(self.ingredients):
                raise ValueError("prepared CUDA features do not cover native XC")
            active, selected = self._selected_ao_map(ao_ids)
            point_count = checked_int(point_count, "resident grid point count", low=1)
            if point_count > self.plan.tile_points:
                raise ValueError("resident grid points exceed the prepared tile shape")
            self._admit_block_layout(
                block_layout, active, point_count, indexed=selected is not None
            )
            if type(device_points) is not int or device_points <= 0:
                raise ValueError("invalid resident CUDA point binding")
            if not self._density_ready:
                raise ValueError("resident grid features require supplied density")
            if self.source_stamp is not None and stamp != self.source_stamp:
                raise ValueError("stale or missing current CUDA density source stamp")
            self._call(
                "grid_cuda_run_selected_device_deferred_v1",
                self._handle,
                ct.c_void_p(device_points),
                point_count,
                1,
                None if selected is None else selected.ctypes.data_as(SIZE),
                active,
                None,
                None,
            )
            with self._borrow_current_task(block_layout) as lease:
                yield lease

    def select_ao_device_points(
        self,
        device_points: int,
        point_count: int,
        *,
        cutoff: float,
        producer: str = "sampled-jets",
    ) -> np.ndarray:
        """Discover a sorted AO map from all configured jets on a resident tile.

        An AO is retained if any sampled jet has magnitude greater than cutoff.
        This explicit threshold is not a bound on density, energy, or forces.
        Callers own numerical qualification, geometry identity, mask storage,
        and its budget; no map is cached or automatically used by this owner.
        ``pre-ao-envelope`` instead bounds the entire tile before AO evaluation;
        it uses the same through-order capability and cannot under-bound a
        derivative node by sampling only AO values. Neither producer supplies
        an energy/force error certificate or registers a production profile.
        Discovery uses the existing full AO arena without density work and
        invalidates the previous tile. Resident points must remain immutable
        until this synchronous call returns. Capability misses stay explicit.
        """
        with self._lock:
            self._check_open()
            if type(producer) is not str or producer not in {
                "sampled-jets",
                "pre-ao-envelope",
            }:
                raise ValueError("unsupported resident AO domain producer")
            selector = (
                "grid_cuda_select_ao_device_v1"
                if producer == "sampled-jets"
                else "grid_cuda_screen_ao_region_device_v1"
            )
            if not hasattr(self._library, selector):
                raise NotImplementedError(
                    "CUDA grid artifact lacks resident AO selection"
                )
            if self.plan.active_ao_capacity != self.plan.nao:
                raise ValueError(
                    "AO selection requires a full-capacity local grid plan"
                )
            count = checked_int(point_count, "resident grid point count", low=1)
            if count > self.plan.tile_points:
                raise ValueError("resident grid points exceed the prepared tile shape")
            if type(device_points) is not int or device_points <= 0:
                raise ValueError("invalid resident CUDA point binding")
            if (
                type(cutoff) not in (int, float)
                or not np.isfinite(cutoff)
                or cutoff <= 0
            ):
                raise ValueError("resident AO cutoff must be finite and positive")
            selected = np.empty(self.plan.nao, dtype=np.uint32)
            self._call(
                selector,
                self._handle,
                ct.c_void_p(device_points),
                count,
                float(cutoff),
                selected.ctypes.data_as(ct.POINTER(ct.c_uint)),
            )
            # Irreversibly immutable numeric ownership; the caller may retain
            # these indices after the discovery arena is reused by a grid run.
            ids = np.flatnonzero(selected).astype(np.uintp)
            return np.frombuffer(ids.tobytes(), dtype=np.uintp)

    def prepare_ao_map_device_points(
        self,
        device_points: int,
        point_count: int,
        *,
        cutoff: float,
        budget_bytes: int,
        identity: str,
        exact: bool = False,
    ) -> dict[str, int]:
        """Build a resident indexed domain without downloading AO jets.

        The caller owns scientific identity and immutable point lifetime. This
        mechanism provides no default omission policy or endpoint error bound.
        Exact mode evaluates the canonical sampled-jet predicate directly into
        bitmasks, without writing a dense jet panel. It retains one rebased AO
        span for same-stream compaction, not all CSR labels. Envelope mode keeps
        the existing conservative CSR producer. Numeric peak includes all map
        staging and the host offset mirror; budget misses publish no inventory.
        """
        with self._lock:
            self._check_open()
            if type(exact) is not bool:
                raise TypeError("resident AO exact selector must be boolean")
            symbol = (
                "grid_cuda_prepare_exact_ao_map_device_v1"
                if exact
                else "grid_cuda_prepare_ao_map_device_v1"
            )
            if not hasattr(self._library, symbol):
                raise NotImplementedError("CUDA grid artifact lacks resident AO CSR")
            if type(device_points) is not int or device_points <= 0:
                raise ValueError("invalid resident CUDA point binding")
            count = checked_int(point_count, "resident grid point count", low=1)
            budget = checked_int(budget_bytes, "resident AO numeric budget", low=0)
            if (
                type(cutoff) not in (int, float)
                or not np.isfinite(cutoff)
                or cutoff <= 0
            ):
                raise ValueError("resident AO cutoff must be finite and positive")
            if not isinstance(identity, str) or not identity or "\0" in identity:
                raise ValueError("resident AO map requires an explicit identity")
            info = (ct.c_size_t * 8)()
            # The grid ABI returns OUT_OF_MEMORY=7 before publishing any CSR.
            checked_native_call(
                getattr(self._library, symbol),
                self._handle,
                ct.c_void_p(device_points),
                count,
                float(cutoff),
                budget,
                identity.encode("utf-8"),
                info,
                status_error_types={7: CudaAoMapAllocationError},
            )
            names = (
                "ready",
                "retained_map_bytes",
                "numeric_peak_bound_bytes",
                "map_entries",
                "map_tiles",
                "discovery_d2h_bytes",
                "discovery_offsets_h2d_bytes",
                "discovery_region_bounds",
            )
            result = dict(zip(names, info, strict=True))
            if exact:
                resources = ExactAoMapResources(
                    self.plan.nao, count, self.plan.tile_points
                )
                if (
                    result["ready"]
                    and result["numeric_peak_bound_bytes"]
                    != resources.numeric_peak_bound_bytes
                ):
                    raise RuntimeError(
                        "native exact AO map violates its compiler resource bound"
                    )
                result["discovery_ao_jet_values"] = (
                    count * self.plan.nao * len(jet_indices(self.plan.order))
                    if result["discovery_d2h_bytes"]
                    else 0
                )
            return result

    @contextmanager
    def feature_task_resident_ao_map(
        self,
        device_points: int,
        point_count: int,
        begin: int,
        ingredients: typing.Iterable[str],
        *,
        identity: str,
        stamp: typing.Any = None,
    ) -> typing.Any:
        """Execute the existing indexed consumer using its native CSR span.

        No AO-label lookup or transfer occurs here. The native owner validates
        the immutable domain token, point order and geometry epoch before work.
        Its same-stream device error remains the downstream consumer's gate.
        """
        _, required = self._normalize_task_ingredients(ingredients)
        with self._lock:
            self._check_open()
            if not required.issubset(self.ingredients) or not self._density_ready:
                raise ValueError(
                    "resident grid features require supplied density/ingredients"
                )
            if self.source_stamp is not None and stamp != self.source_stamp:
                raise ValueError("stale or missing current CUDA density source stamp")
            if not isinstance(identity, str) or not identity or "\0" in identity:
                raise ValueError("resident AO map requires an explicit identity")
            if type(device_points) is not int or device_points <= 0:
                raise ValueError("invalid resident CUDA point binding")
            count = checked_int(point_count, "resident grid point count", low=1)
            start = checked_int(begin, "resident grid point start", low=0)
            self._call(
                "grid_cuda_run_ao_map_device_deferred_v1",
                self._handle,
                ct.c_void_p(device_points),
                count,
                start,
                identity.encode("utf-8"),
            )
            with self._borrow_current_task() as lease:
                view = lease.view
                lease._layout = AoGridBlockLayout(
                    view.nao,
                    view.nactive,
                    view.npoint,
                    self.plan.order,
                    self.basis_identity,
                    bool(view.ao_ids),
                    self.plan.order,
                    start,
                    self.basis_generation,
                    self.geometry_generation,
                )
                yield lease

    @contextmanager
    def feature_task(
        self,
        points: typing.Any,
        ao_ids: typing.Any,
        ingredients: typing.Iterable[str],
        *,
        stamp: typing.Any = None,
        defer_error_to_consumer: typing.Any = False,
        block_layout: AoGridBlockLayout | None = None,
    ) -> typing.Any:
        """Lend AO/features for a composed consumer without a functional alias.

        FunctionalSpec sigma requires Cartesian gradients. The consumer builds
        sigma locally while preserving the native fixed feature-buffer layout.
        defer_error_to_consumer is reserved for same-stream consumers that
        consume GridTaskView.error before reading the borrowed buffers.
        """
        _, required = self._normalize_task_ingredients(ingredients)
        with self._lock:
            self._check_open()
            if not required.issubset(self.ingredients):
                raise ValueError("prepared CUDA features do not cover native XC")
            with self._task(
                points,
                ao_ids,
                stamp=stamp,
                defer_error_to_consumer=defer_error_to_consumer,
                block_layout=block_layout,
            ) as lease:
                yield lease

    @contextmanager
    def feature_task_with_features(
        self,
        points: typing.Any,
        ao_ids: typing.Any,
        ingredients: typing.Iterable[str],
        *,
        stamp: typing.Any = None,
        block_layout: AoGridBlockLayout | None = None,
    ) -> typing.Any:
        """Evaluate one tile once, publish requested features, and lend its device view.

        The host publication and the borrowed GridTaskView refer to the same
        physical tile evaluation. This is an ingredient-driven composition
        boundary for semilocal geometry and nonlocal consumers; no functional
        identifier participates in dispatch.
        """
        published, required = self._normalize_task_ingredients(ingredients)
        with self._lock:
            self._check_open()
            if not required.issubset(self.ingredients) or not published.issubset(
                self.ingredients
            ):
                raise ValueError(
                    "prepared CUDA features do not cover requested publication"
                )
            evaluated = self.evaluate(
                points, ao_ids=ao_ids, stamp=stamp, block_layout=block_layout
            )
            features = {
                name: evaluated[name] for name in self.ingredients if name in published
            }
            with self._borrow_current_task(block_layout) as lease:
                yield features, lease

    @contextmanager
    def xc_task_with_features(
        self,
        points: typing.Any,
        ao_ids: typing.Any,
        functional: typing.Any,
        *,
        stamp: typing.Any = None,
    ) -> typing.Any:
        """Compatibility wrapper over the ingredient-driven resident feature lease."""
        if isinstance(functional, GridXcConsumer):
            capability = self.xc_capability(functional)
            if capability is None:
                raise ValueError(
                    "native CUDA XC artifact does not support this functional"
                )
            required = capability.ingredients
        else:
            required = device_feature_ingredients(functional)
        with self.feature_task_with_features(
            points, ao_ids, required, stamp=stamp
        ) as borrowed:
            yield borrowed

    def profile_stages(self, enabled: bool = True) -> None:
        """Enable intrusive, per-stage CUDA event timing for mechanism audits.

        This adds stream fences to resident leases. Do not compare these calls
        with clean endpoint timings. Counters remain available without timing.
        """
        if type(enabled) is not bool:
            raise TypeError("AO/grid stage profiling requires a Boolean")
        with self._lock:
            self._check_open()
            if self._borrowed:
                raise RuntimeError(
                    "cannot change profiling while a grid task is leased"
                )
            if not hasattr(self._library, "grid_cuda_profile_stages_v1"):
                raise NotImplementedError("loaded CUDA grid lacks stage profiling")
            self._call("grid_cuda_profile_stages_v1", self._handle, int(enabled))

    def metrics(self) -> typing.Any:
        """Synchronized cumulative timings, owned allocations and loaded versions."""
        with self._lock:
            self._check_open()
            metrics = CudaRuntimeMetrics()
            versions = (ct.c_int * 3)()
            self._call(
                "grid_cuda_metrics_v1", self._handle, ct.byref(metrics), versions
            )
            labels = (ct.c_char_p * 4)()
            work = (ct.c_size_t * 5)()
            prepare = ct.c_double()
            self._call(
                "grid_cuda_lowering_v1", self._handle, labels, work, ct.byref(prepare)
            )
            result = {
                **{name: getattr(metrics, name) for name, _ in metrics._fields_},
                "lowering": {
                    **dict(
                        zip(
                            (
                                "provider",
                                "candidate_identity",
                                "precision_identity",
                                "semantic_identity",
                            ),
                            (value.decode() for value in labels),
                            strict=True,
                        )
                    ),
                    **dict(
                        zip(
                            (
                                "calls",
                                "summands",
                                "binding_bytes",
                                "host_bytes",
                                "preparations",
                            ),
                            work,
                            strict=True,
                        )
                    ),
                    "prepare_seconds": prepare.value,
                },
                "runtime_version": versions[0],
                "driver_version": versions[1],
                "cublas_version": versions[2],
            }
            if hasattr(self._library, "grid_cuda_work_metrics_v1"):
                work = _AoGridWork()
                self._call("grid_cuda_work_metrics_v1", self._handle, ct.byref(work))
                result["ao_grid_work"] = {
                    name: getattr(work, name) for name, _ in work._fields_
                }
            return result

    def close(self) -> None:
        with self._lock, CUDA_PREPARATION_LOCK:
            if self._borrowed:
                raise RuntimeError("CUDA grid buffers are leased to a task consumer")
            if self._handle:
                self._library.grid_cuda_destroy_v1(self._handle)
                self._handle = ct.c_void_p()

    def __enter__(self) -> typing.Any:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        if hasattr(self, "_lock"):
            self.close()
