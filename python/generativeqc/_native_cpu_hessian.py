"""Marshal linked CPU stationary derivatives without a Python numerical owner.

Only detached results and scalar receipts cross this bridge. Native code borrows
the accepted batch's actual sources, solves coupled spin response and composes
the native geometry-only correction exactly once. No AO reconstruction, runtime
compiler, displaced production SCF or reference electronic engine is used here.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import json
import math
import time
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _native
from ._native_hessian import NativeKsHessianResult, NativeKsHVPResult, _capacity

_MODEL_UNLINKED = 0
_MODEL_ELECTRONIC_ONLY = 1
_MODEL_MATCHED = 2
_DEFAULT_INTEGRAL_BYTES = 64 << 20

if TYPE_CHECKING:
    from ._api_types import Atom
    from .batch import PreparedBatch
    from .calculator import Calculator
    from .response_solver import GMRESOptions


class _Options(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_size_t),
        ("abi_version", ct.c_uint32),
        ("expected_atoms", ct.POINTER(_native.AtomDescriptor)),
        ("expected_atom_count", ct.c_size_t),
        ("expected_charge", ct.c_int32),
        ("expected_multiplicity", ct.c_int32),
        *(
            (name, ct.c_size_t)
            for name in (
                "numeric_bytes",
                "integral_bytes",
                "grid_bytes",
                "response_bytes",
                "ecp_bytes",
                "dispersion_bytes",
                "output_bytes",
                "max_eri_primitives",
                "max_map_terms",
                "max_grid_visits",
                "max_d3_pairs",
                "restart",
                "max_iterations",
                "gmres_bytes",
                "true_residual_every",
                "stagnation_window",
            )
        ),
        ("reorthogonalizations", ct.c_uint),
        *(
            (name, ct.c_double)
            for name in (
                "relative_tolerance",
                "absolute_tolerance",
                "breakdown_tolerance",
                "stagnation_tolerance",
                "symmetry_absolute_tolerance",
                "symmetry_relative_tolerance",
            )
        ),
    ]


class _Receipt(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_size_t),
        ("abi_version", ct.c_uint32),
        *(
            (name, ct.c_uint64)
            for name in (
                "numeric_reservation_bytes",
                "frame_bytes",
                "geometry_bytes",
                "output_bytes",
                "fixed_bound_bytes",
                "gmres_workspace_bytes",
                "completed_directions",
                "response_iterations",
                "induced_fock_actions",
                "first_eri_primitives",
                "curvature_eri_primitives",
                "first_one_electron_primitives",
                "curvature_one_electron_primitives",
                "source_xc_point_visits",
                "curvature_xc_point_visits",
                "response_xc_point_visits",
                "ecp_kernel_blocks",
                "ecp_radial_layers",
                "ecp_ao_primitive_points",
                "ecp_contraction_terms",
                "d3_pair_visits",
                "d3_reference_terms",
            )
        ),
        *(
            (name, ct.c_double)
            for name in (
                "response_residual_norm",
                "response_relative_residual",
                "electronic_energy",
                "total_energy",
                "d3_energy",
                "source_energy_error",
                "raw_symmetry_error",
                "execution_seconds",
            )
        ),
    ]


class _OrbitalsReceipt(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_size_t),
        ("abi_version", ct.c_uint32),
        *(
            (name, ct.c_uint64)
            for name in (
                "basis",
                "spins",
                "alpha_occupied",
                "beta_occupied",
                "output_elements",
                "numeric_reservation_bytes",
            )
        ),
    ]


@dataclass(frozen=True)
class _OrbitalIdentity:
    spin: str


@dataclass(frozen=True)
class _OrbitalFrame:
    """Detached canonical C and integer occupations, not a response snapshot."""

    identity: _OrbitalIdentity
    coefficients: np.ndarray
    occupations: np.ndarray
    numeric_reservation_bytes: int


def _numeric_budgets(
    numeric_budget_bytes: int | None,
    response_budget_bytes: int | None,
    *,
    grid_budget_bytes: int = 128 << 20,
    integral_budget_bytes: int = _DEFAULT_INTEGRAL_BYTES,
    output_budget_bytes: int = 64 << 20,
) -> tuple[int, int]:
    """Resolve the Hessian and nested response reservations for either caller.

    When ``numeric_budget_bytes`` is omitted, auto-size it to at least the
    512 MiB baseline and enough to cover the active grid, integral, response,
    and output budgets plus 128 MiB of frame/assembly headroom. When the caller
    supplies an explicit ``numeric_budget_bytes``, enforce it strictly.
    """
    response = _capacity(
        (128 << 20) if response_budget_bytes is None else response_budget_bytes,
        "response_budget_bytes",
    )
    if numeric_budget_bytes is None:
        auto_floor = (
            grid_budget_bytes
            + integral_budget_bytes
            + response
            + output_budget_bytes
            + (128 << 20)
        )
        numeric = _capacity(
            min(max(512 << 20, auto_floor), (1 << 63) - 1),
            "numeric_budget_bytes",
        )
    else:
        numeric = _capacity(numeric_budget_bytes, "numeric_budget_bytes")
    if response > numeric:
        raise ValueError("response_budget_bytes must fit within numeric_budget_bytes")
    return numeric, response


def _options(
    integral_budget_bytes: int,
    grid_budget_bytes: int,
    output_budget_bytes: int,
    dispersion_budget_bytes: int,
    solver_options: GMRESOptions | None,
    max_eri_primitives: int | None = None,
    max_map_terms: int | None = None,
    *,
    numeric_budget_bytes: int | None = None,
    response_budget_bytes: int | None = None,
) -> _Options:
    """Keep fixed response admission distinct from the solver workspace limit.

    The explicit default absolute gate handles symmetry-zero right-hand sides;
    cancellation roundoff cannot satisfy a relative-only tolerance there. An
    explicitly supplied GMRESOptions retains its original absolute tolerance.
    """
    from .response_solver import GMRESOptions

    solver = GMRESOptions(atol=1e-12) if solver_options is None else solver_options
    if not isinstance(solver, GMRESOptions):
        raise TypeError("solver_options must be GMRESOptions or None")
    if not 0 < solver.reorthogonalize < 2**32:
        raise ValueError("reorthogonalize must fit a positive uint32")
    if not (solver.rtol > 0 or solver.atol > 0):
        raise ValueError("native CPU response requires a positive residual tolerance")
    integral_bytes = _capacity(integral_budget_bytes, "integral_budget_bytes")
    grid_bytes = _capacity(grid_budget_bytes, "grid_budget_bytes")
    output_bytes = _capacity(output_budget_bytes, "output_budget_bytes")
    numeric, response = _numeric_budgets(
        numeric_budget_bytes,
        response_budget_bytes,
        grid_budget_bytes=grid_bytes,
        integral_budget_bytes=integral_bytes,
        output_budget_bytes=output_bytes,
    )
    return _Options(
        struct_size=ct.sizeof(_Options),
        abi_version=_native.ABI_VERSION,
        numeric_bytes=numeric,
        integral_bytes=integral_bytes,
        grid_bytes=grid_bytes,
        response_bytes=response,
        ecp_bytes=128 << 20,
        dispersion_bytes=_capacity(
            dispersion_budget_bytes, "dispersion_memory_budget_bytes"
        ),
        output_bytes=output_bytes,
        max_eri_primitives=_capacity(
            100_000_000 if max_eri_primitives is None else max_eri_primitives,
            "max_eri_primitives",
        ),
        max_map_terms=_capacity(
            (1 << 40) if max_map_terms is None else max_map_terms, "max_map_terms"
        ),
        max_grid_visits=1 << 40,
        max_d3_pairs=16_777_216,
        restart=_capacity(solver.restart, "restart"),
        max_iterations=_capacity(solver.max_iterations, "max_iterations"),
        gmres_bytes=_capacity(solver.max_workspace_bytes, "max_workspace_bytes"),
        true_residual_every=_capacity(
            solver.true_residual_every, "true_residual_every"
        ),
        stagnation_window=_capacity(solver.stagnation_window, "stagnation_window"),
        reorthogonalizations=solver.reorthogonalize,
        relative_tolerance=solver.rtol,
        absolute_tolerance=solver.atol,
        breakdown_tolerance=solver.breakdown_tolerance,
        stagnation_tolerance=solver.stagnation_tolerance,
        symmetry_absolute_tolerance=1e-7,
        symmetry_relative_tolerance=1e-7,
    )


def linked_method(library: Any, method_identity: str) -> bool:
    """Query the installed CPU derivative package without preparing SCF."""
    version = getattr(library, "generativeqc_ks_hessian_cpu_version_v1", None)
    query = getattr(library, "generativeqc_ks_hessian_cpu_method_v1", None)
    if (
        version is None
        or query is None
        or not hasattr(library, "generativeqc_ks_hessian_cpu_v1")
    ):
        return False
    version.argtypes, version.restype = [], ct.c_uint32
    query.argtypes, query.restype = [ct.c_char_p], ct.c_uint32
    return version() == 1 and query(method_identity.encode("ascii")) == 1


def compiled_expression_available(library: Any) -> bool:
    """Inspect the package without loading an expression or preparing SCF."""
    query = getattr(
        library, "generativeqc_internal_user_xc_cpu_hessian_available_v1", None
    )
    if query is None:
        return False
    query.argtypes, query.restype = [], ct.c_uint32
    return query() == 1


def preflight(calculator: Calculator) -> None:
    """Authenticate linked electronic and complete correction selectors before SCF."""
    if calculator._device_name != "cpu":
        raise NotImplementedError("native CPU Hessian requires a CPU prepared owner")
    library = calculator._library
    if calculator._compiled_user_xc is not None:
        if not calculator._native_cpu_second_order or not compiled_expression_available(
            library
        ):
            raise NotImplementedError("native CPU user XC second order is unavailable")
        # A local artifact has no catalog selector. Execute authenticates it
        # using the ready batch and its exact accepted determinant instead.
        return
    version = getattr(library, "generativeqc_ks_hessian_cpu_version_v1", None)
    query = getattr(library, "generativeqc_ks_hessian_cpu_method_v1", None)
    if (
        version is None
        or query is None
        or not hasattr(library, "generativeqc_ks_hessian_cpu_v1")
    ):
        raise NotImplementedError(
            "native CPU Hessian bridge is unavailable; no Python/JIT fallback"
        )
    match = getattr(library, "generativeqc_ks_hessian_cpu_model_match_v1", None)
    if match is not None:
        version.argtypes, version.restype = [], ct.c_uint32
        match.argtypes, match.restype = [ct.c_char_p, ct.c_char_p], ct.c_uint32
        electronic_identity = calculator.ks_options.method_ir.identity.encode("ascii")
        total_identity = calculator.method_ir.identity.encode("ascii")
        matched = (
            match(electronic_identity, total_identity)
            if version() == 1
            else _MODEL_UNLINKED
        )
        if matched == _MODEL_UNLINKED:
            raise NotImplementedError(
                "native CPU Hessian has no exact linked electronic MethodIR; no Python/JIT fallback"
            )
        if matched not in (_MODEL_ELECTRONIC_ONLY, _MODEL_MATCHED):
            raise RuntimeError("invalid native CPU Hessian model receipt")
        if matched == _MODEL_ELECTRONIC_ONLY or (
            calculator._dispersion_method_ir is not None
            and not hasattr(library, "generativeqc_batch_prepare_named_ks_v1")
        ):
            raise NotImplementedError(
                "native CPU Hessian requires the exact total native correction program; "
                "electronic-only publication is forbidden"
            )
        return

    if not linked_method(library, calculator.ks_options.method_ir.identity):
        raise NotImplementedError(
            "native CPU Hessian has no exact linked electronic MethodIR; no Python/JIT fallback"
        )
    if calculator._dispersion_method_ir is not None:
        from ._named_ks import select_named_program

        if (
            not linked_method(library, calculator.method_ir.identity)
            or select_named_program(
                library, calculator.method_ir, _native.BACKEND_CPU_REFERENCE
            )
            is None
        ):
            raise NotImplementedError(
                "native CPU Hessian requires the exact total native correction program; "
                "electronic-only publication is forbidden"
            )


def _bind_batch(
    calculator: Calculator,
    batch: PreparedBatch,
    atoms: tuple[Atom, ...],
    charge: int,
    multiplicity: int,
    index: int,
    options: _Options,
) -> None:
    """Bind presentation geometry to the actual live native producer."""
    preflight(calculator)
    batch._ensure_open()
    if (
        batch._calculator is not calculator
        or batch._model_signature != calculator._model_signature()
    ):
        raise ValueError("native CPU Hessian calculator/batch model changed")
    if type(index) is not int or not 0 <= index < len(batch._atom_counts):
        raise ValueError("native CPU Hessian batch index is invalid")
    if len(atoms) != batch._atom_counts[index]:
        raise ValueError("native CPU Hessian geometry shape disagrees with its batch")
    if type(charge) is not int or not -(1 << 31) <= charge < 1 << 31:
        raise ValueError("native CPU Hessian charge must fit int32")
    if type(multiplicity) is not int or not 0 < multiplicity < 1 << 31:
        raise ValueError("native CPU Hessian multiplicity must fit positive int32")
    if (
        calculator._dispersion_method_ir is not None
        and batch._native_dispersion is None
    ):
        raise NotImplementedError(
            "native CPU Hessian refuses a standalone frontend correction"
        )
    options.expected_atoms = (_native.AtomDescriptor * len(atoms))(
        *(_native.AtomDescriptor(atom.atomic_number, *atom.position) for atom in atoms)
    )
    options.expected_atom_count = len(atoms)
    options.expected_charge = charge
    options.expected_multiplicity = multiplicity


def orbital_frame(
    calculator: Calculator,
    batch: PreparedBatch,
    atoms: tuple[Atom, ...],
    *,
    charge: int,
    multiplicity: int,
    maximum_bytes: int,
    index: int = 0,
) -> _OrbitalFrame:
    """Export verified native orbitals for root continuity without AO/grid/JIT.

    Shape and numerical reservation are admitted before a Python output panel or
    a native verified frame is allocated. The second call authenticates the
    producer and expected geometry again; a failed export publishes no C.
    This budget does not include eigensolver scratch or detached Python copies.
    """
    options = _options(64 << 20, 128 << 20, 64 << 20, 64 << 20, None)
    options.numeric_bytes = _capacity(maximum_bytes, "root_overlap_budget_bytes")
    _bind_batch(calculator, batch, atoms, charge, multiplicity, index, options)
    export = getattr(calculator._library, "generativeqc_ks_orbitals_cpu_v1", None)
    if export is None:
        raise NotImplementedError("native CPU occupied-root bridge is unavailable")
    pointer = ct.POINTER(ct.c_double)
    export.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.POINTER(_Options),
        pointer,
        ct.c_size_t,
        ct.POINTER(_OrbitalsReceipt),
    ]
    export.restype = ct.c_int
    receipt = _OrbitalsReceipt(
        struct_size=ct.sizeof(_OrbitalsReceipt), abi_version=_native.ABI_VERSION
    )

    def read(output: np.ndarray | None) -> None:
        _native.check(
            calculator._library,
            export(
                batch._batch,
                index,
                ct.byref(options),
                None if output is None else output.ctypes.data_as(pointer),
                0 if output is None else output.size,
                ct.byref(receipt),
            ),
            context=batch._context,
        )

    read(None)
    shape = (receipt.spins, receipt.basis, receipt.basis)
    if (
        receipt.spins
        != (1 if calculator.ks_options.method_ir.spin == "unpolarized" else 2)
        or not receipt.basis
        or receipt.output_elements != math.prod(shape)
        or receipt.numeric_reservation_bytes > maximum_bytes
        or receipt.alpha_occupied > receipt.basis
        or receipt.beta_occupied > receipt.basis
    ):
        raise RuntimeError("native CPU occupied-root shape/receipt is invalid")
    planned = bytes(receipt)
    output = np.empty(shape, dtype=np.float64)
    read(output)
    if bytes(receipt) != planned:
        raise RuntimeError("native CPU occupied-root shape changed before publication")
    coefficients = np.frombuffer(output.tobytes(), dtype=np.float64).reshape(shape)
    occupations = np.zeros(shape[:2], dtype=np.float64)
    occupations[0, : receipt.alpha_occupied] = 2.0 if receipt.spins == 1 else 1.0
    if receipt.spins == 2:
        occupations[1, : receipt.beta_occupied] = 1.0
    occupations = np.frombuffer(occupations.tobytes(), dtype=np.float64).reshape(
        shape[:2]
    )
    return _OrbitalFrame(
        _OrbitalIdentity(calculator.ks_options.method_ir.spin),
        coefficients,
        occupations,
        receipt.numeric_reservation_bytes,
    )


def _output_panel_bytes(
    coordinates: int, dense: bool, direction_count: int | None = None
) -> int:
    """Account for the native candidate, caller result and scalar column staging."""
    elements = coordinates * (coordinates if dense else direction_count or 1)
    panels = 3 if direction_count is not None and direction_count > 1 else 2
    return 8 * (panels * elements + 3 * coordinates + 2)


def _minimum_bytes(
    calculator: Calculator,
    atoms: tuple[Atom, ...],
    charge: int,
    multiplicity: int,
    dense: bool,
    options: _Options,
    direction_count: int | None = None,
) -> int:
    """Ask the derivative owner to size the normalized system without SCF."""
    library = calculator._library
    query_name = (
        "generativeqc_ks_hessian_cpu_minimum_bytes_v1"
        if direction_count is None
        else "generativeqc_ks_hvp_cpu_batch_minimum_bytes_v1"
    )
    query = getattr(library, query_name, None)
    if query is None:
        raise NotImplementedError("native CPU Hessian lacks pre-SCF byte sizing")
    query.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_char_p,
        ct.c_uint32 if direction_count is None else ct.c_size_t,
        ct.POINTER(_Options),
        ct.POINTER(ct.c_size_t),
    ]
    query.restype = ct.c_int
    context = ct.c_void_p()
    _native.check(
        library,
        library.generativeqc_context_create(
            ct.byref(calculator._context_descriptor()), ct.byref(context)
        ),
    )
    system = None
    try:
        system = calculator._create_native_system(context, atoms, charge, multiplicity)
        minimum = ct.c_size_t()
        _native.check(
            library,
            query(
                context,
                system,
                calculator.method_ir.identity.encode("ascii"),
                dense if direction_count is None else direction_count,
                ct.byref(options),
                ct.byref(minimum),
            ),
            context=context,
        )
        return minimum.value
    finally:
        if system is not None:
            library.generativeqc_system_destroy(system)
        library.generativeqc_context_destroy(context)


def execute_batch(
    calculator: Calculator,
    batch: PreparedBatch,
    atoms: tuple[Atom, ...],
    *,
    charge: int,
    multiplicity: int,
    direction: np.ndarray | None = None,
    directions: np.ndarray | None = None,
    integral_budget_bytes: int = 64 << 20,
    grid_budget_bytes: int = 128 << 20,
    output_budget_bytes: int = 64 << 20,
    solver_options: GMRESOptions | None = None,
    max_eri_primitives: int | None = None,
    max_map_terms: int | None = None,
    numeric_budget_bytes: int | None = None,
    response_budget_bytes: int | None = None,
    index: int = 0,
    recycle_block_size: int | None = None,
    sequential_block_size: int | None = None,
    derivative_plan: tuple[Any, Any] | None = None,
) -> NativeKsHVPResult | NativeKsHessianResult:
    """Consume the current accepted native state without starting another SCF.

    This synchronous helper retains the batch through publication. A geometry
    optimizer may reuse its primal owner, but neither a changed calculator nor a
    standalone frontend correction authorizes a native total-method result.
    """
    options = _options(
        integral_budget_bytes,
        grid_budget_bytes,
        output_budget_bytes,
        calculator._dispersion_memory_budget_bytes,
        solver_options,
        max_eri_primitives,
        max_map_terms,
        numeric_budget_bytes=numeric_budget_bytes,
        response_budget_bytes=response_budget_bytes,
    )
    _bind_batch(calculator, batch, atoms, charge, multiplicity, index, options)
    coordinates = 3 * len(atoms)
    direction_count = None if directions is None else len(directions)
    dense = direction is None and directions is None
    if direction is not None:
        from ._native_hessian import checked_direction

        direction = checked_direction(direction, len(atoms))
    seeds = direction if directions is None else directions
    shape = (coordinates, coordinates) if seeds is None else seeds.shape
    panel_bytes = _output_panel_bytes(coordinates, dense, direction_count)
    if panel_bytes > options.output_bytes:
        raise ValueError("native CPU result/staging exceeds output_budget_bytes")
    resource_admission = None
    resource_plan, request = (
        (batch.resource_plan, batch._hessian_request)
        if derivative_plan is None
        else derivative_plan
    )
    if resource_plan is not None:
        from ._hessian_resources import CPU_HESSIAN_CAPACITY, CPU_HESSIAN_PROVIDER

        product = "hessian" if dense else "hvp" if directions is None else "hvp-batch"
        topology = {} if request is None else json.loads(request.identity.topology)
        if (
            request is None
            or request.identity.provider != CPU_HESSIAN_PROVIDER
            or request.identity.observables != (product,)
            or request not in resource_plan.requests
            or (
                (derivative_plan is None and len(batch._atom_counts) != 1)
                or (
                    derivative_plan is not None
                    and topology.get("system_index") != index
                )
            )
            or (
                direction_count is not None
                and topology.get("directions") != direction_count
            )
        ):
            raise NotImplementedError(
                "budgeted CPU Hessian execution requires its composed derivative reservation"
            )
        selected = dict(resource_plan.selections)[request.name]
        candidate = next(item for item in request.candidates if item.name == selected)
        (capacity,) = (
            row.bytes for row in candidate.estimates if row.name == CPU_HESSIAN_CAPACITY
        )
        options.numeric_bytes = min(options.numeric_bytes, capacity)
        resource_admission = {
            "plan_host_peak_bytes": resource_plan.peak_bytes["host"],
            "effective_host_limit_bytes": resource_plan.budget.limits().get("host"),
            "derivative_host_cap_bytes": capacity,
            "scope_exclusions": tuple(
                dict.fromkeys(
                    exclusion
                    for owner in resource_plan.requests
                    for exclusion in owner.scope_exclusions
                )
            ),
        }
    pointer = ct.POINTER(ct.c_double)
    library = calculator._library
    if directions is not None:
        if (
            direction is not None
            or recycle_block_size is not None
            or sequential_block_size is not None
        ):
            raise ValueError("native HVP panel cannot use a dense or scalar schedule")
        execute = library.generativeqc_ks_hvp_cpu_batch_v1
        source_types = [pointer, ct.c_size_t]
        source = (directions.ctypes.data_as(pointer), directions.size)
    elif sequential_block_size is not None:
        if (
            direction is not None
            or recycle_block_size is not None
            or not 1 <= sequential_block_size <= coordinates
        ):
            raise ValueError("native sequential Hessian requires dense independent RHS")
        execute = library.generativeqc_ks_hessian_cpu_sequential_v1
        source_types = []
        source = ()
    elif recycle_block_size is None:
        execute = library.generativeqc_ks_hessian_cpu_v1
        source_types = [pointer, ct.c_size_t]
        source = (
            None if direction is None else direction.ctypes.data_as(pointer),
            0 if direction is None else direction.size,
        )
    else:
        if direction is not None or not 2 <= recycle_block_size <= min(4, coordinates):
            raise ValueError(
                "native recycled Hessian requires two to four dense RHS per group"
            )
        execute = library.generativeqc_ks_hessian_cpu_recycled_v1
        source_types = [ct.c_size_t]
        source = (recycle_block_size,)
    execute.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.POINTER(_Options),
        *source_types,
        pointer,
        ct.c_size_t,
        ct.POINTER(_Receipt),
    ]
    execute.restype = ct.c_int
    output = np.empty(shape, dtype=np.float64)
    receipt = _Receipt(struct_size=ct.sizeof(_Receipt), abi_version=_native.ABI_VERSION)
    _native.check(
        library,
        execute(
            batch._batch,
            index,
            ct.byref(options),
            *source,
            output.ctypes.data_as(pointer),
            output.size,
            ct.byref(receipt),
        ),
        context=batch._context,
    )
    if (
        resource_admission is not None
        and receipt.numeric_reservation_bytes > options.numeric_bytes
    ):
        raise RuntimeError(
            "native CPU Hessian exceeded its admitted numerical capacity"
        )
    value = np.frombuffer(output.tobytes(), dtype=np.float64).reshape(shape)
    diagnostics = {name: getattr(receipt, name) for name, _ in _Receipt._fields_[2:]}
    if resource_admission is not None:
        diagnostics["resource_admission"] = resource_admission
    from .profiles import canonical_hash

    sources = ("nuclear_integrals", "moving_grid_xc", "scalar_ecp", "nuclear_repulsion")
    if calculator._d3_second_order_spec is not None:
        sources = (*sources, "d3_bj_two_body")
    diagnostics.update(
        derivative_authority="compiler-ad",
        numerical_runtime="native-cpp-cpu",
        runtime_compilation=False,
        displaced_scf_evaluations=0,
        reference_engine_fallbacks=0,
        posthoc_symmetrization=False,
        response_algorithm="native-restarted-gmres",
        response_strategy="scalar" if recycle_block_size is None else "recycled",
        numerical_reservation_scope="derivative-owned; excludes primal/export-scratch/BLAS/RSS",
        component_publication="aggregate-with-scalar-energy-receipt",
        nuclear_response_solves=receipt.completed_directions,
        response_absolute_tolerance=options.absolute_tolerance,
        response_relative_tolerance=options.relative_tolerance,
        source_names=sources,
        source_order=sources,
        complete_source_coverage=True,
        public_calculator_endpoint=False,
        max_eri_primitives=options.max_eri_primitives,
        max_map_terms=options.max_map_terms,
        numeric_budget_bytes=options.numeric_bytes,
        response_budget_bytes=options.response_bytes,
        spin=calculator.ks_options.method_ir.spin,
        geometry_identity=canonical_hash(
            {
                "schema": "generativeqc.stationary-geometry/v1",
                "atoms": [
                    [atom.atomic_number, *map(float, atom.position)] for atom in atoms
                ],
                "units": "Bohr",
            }
        ),
        electronic_method_identity=calculator.ks_options.method_ir.identity,
        total_method_identity=calculator.method_ir.identity,
        total_method_manifest_identity=calculator.method_ir.manifest_identity,
        dispersion_identity=(
            None
            if calculator._d3_second_order_spec is None
            else calculator._d3_second_order_spec.identity
        ),
    )
    if recycle_block_size is not None:
        diagnostics["block_size"] = recycle_block_size
        diagnostics["block_count"] = (
            coordinates + recycle_block_size - 1
        ) // recycle_block_size
    if sequential_block_size is not None:
        # Preserve the caller's logical partition without allocating group panels.
        diagnostics.update(
            strategy="sequential",
            response_strategy="sequential",
            response_concurrent_rhs=1,
            block_size=sequential_block_size,
            block_count=(coordinates + sequential_block_size - 1)
            // sequential_block_size,
        )
    if calculator._d3_second_order_spec is not None:
        diagnostics["dispersion"] = {
            "electronic_response_solves": 0,
            "pair_visits": receipt.d3_pair_visits,
            "reference_terms": receipt.d3_reference_terms,
            "energy": receipt.d3_energy,
            "identity": calculator._d3_second_order_spec.identity,
        }
    identity = hashlib.sha256(b"generativeqc.native-cpu-second-order/v1")
    identity.update(
        json.dumps(
            {
                "model": batch._model_signature,
                "atoms": [(atom.atomic_number, atom.position) for atom in atoms],
                "charge": charge,
                "multiplicity": multiplicity,
                "shape": shape,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
    )
    identity.update(memoryview(value).cast("B"))
    if seeds is not None:
        if directions is not None:
            diagnostics.update(
                response_strategy="independent", direction_count=direction_count
            )
        identity.update(memoryview(seeds).cast("B"))
        return NativeKsHVPResult(
            seeds, value, identity.hexdigest(), MappingProxyType(diagnostics)
        )
    return NativeKsHessianResult(
        value, identity.hexdigest(), MappingProxyType(diagnostics)
    )


def _direction_panel(directions: Any, atoms: int) -> np.ndarray:
    """Inspect shape before accounting for or allocating the FP64 snapshot."""
    panel = np.asarray(directions)
    if (
        panel.ndim != 3
        or not len(panel)
        or panel.shape[1:] != (atoms, 3)
        or panel.dtype.kind not in "iuf"
    ):
        raise ValueError(
            "directions must be a nonempty finite real array with shape (nrhs, natoms, 3)"
        )
    return panel


def _pack_direction_panel(directions: np.ndarray) -> np.ndarray:
    """Detach the finite FP64 input before borrowing the native item."""
    with np.errstate(over="ignore", invalid="ignore"):
        panel = np.asarray(directions, dtype=np.float64)
    detached = np.frombuffer(panel.tobytes(), dtype=np.float64).reshape(panel.shape)
    if not np.isfinite(detached).all():
        raise ValueError("directions must be finite and representable in FP64")
    return detached


def run_prepared_panel(
    batch: PreparedBatch,
    index: int,
    atoms: tuple[Atom, ...],
    directions: Any,
    *,
    integral_budget_bytes: int,
    grid_budget_bytes: int,
    output_budget_bytes: int,
    solver_options: GMRESOptions | None,
    max_eri_primitives: int | None,
    max_map_terms: int | None,
    numeric_budget_bytes: int | None,
    response_budget_bytes: int | None,
) -> NativeKsHVPResult:
    """Quote and execute an action on the existing primal without changing its plan."""
    from dataclasses import replace

    started = time.perf_counter()
    calculator = batch._calculator
    library = batch._library
    query = getattr(library, "generativeqc_ks_hvp_cpu_prepared_minimum_bytes_v1", None)
    if (
        not calculator._native_cpu_second_order
        or query is None
        or not hasattr(library, "generativeqc_ks_hvp_cpu_batch_v1")
    ):
        raise NotImplementedError(
            "prepared HVP panels require a linked native CPU KS owner"
        )
    controls = {
        "integral_budget_bytes": integral_budget_bytes,
        "grid_budget_bytes": grid_budget_bytes,
        "output_budget_bytes": output_budget_bytes,
        "solver_options": solver_options,
        "max_eri_primitives": max_eri_primitives,
        "max_map_terms": max_map_terms,
        "numeric_budget_bytes": numeric_budget_bytes,
        "response_budget_bytes": response_budget_bytes,
    }
    charge, multiplicity = batch.charges[index], batch.multiplicities[index]
    options = _options(
        integral_budget_bytes,
        grid_budget_bytes,
        output_budget_bytes,
        calculator._dispersion_memory_budget_bytes,
        solver_options,
        max_eri_primitives,
        max_map_terms,
        numeric_budget_bytes=numeric_budget_bytes,
        response_budget_bytes=response_budget_bytes,
    )
    panel = _direction_panel(directions, len(atoms))
    if batch._host_hessian_workspace_bytes is not None:
        options.numeric_bytes = min(
            options.numeric_bytes, batch._host_hessian_workspace_bytes
        )
    coordinates = 3 * len(atoms)
    if _output_panel_bytes(coordinates, False, len(panel)) > options.output_bytes:
        raise ValueError("native CPU result/staging exceeds output_budget_bytes")
    _bind_batch(calculator, batch, atoms, charge, multiplicity, index, options)
    query.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(_Options),
        ct.POINTER(ct.c_size_t),
    ]
    query.restype = ct.c_int
    minimum = ct.c_size_t()
    _native.check(
        library,
        query(batch._batch, index, len(panel), ct.byref(options), ct.byref(minimum)),
        context=batch._context,
    )
    if minimum.value > options.numeric_bytes:
        raise MemoryError(
            "CPU Hessian aggregate numerical reservation exceeded "
            f"(required={minimum.value}, cap={options.numeric_bytes}; "
            "raise numeric_budget_bytes or omit it to auto-size above sub-budgets)"
        )
    derivative_plan = None
    if batch.resource_plan is not None:
        from ._hessian_resources import plan_prepared_cpu_hvp

        derivative_plan = plan_prepared_cpu_hvp(
            batch,
            index,
            len(panel),
            options,
            minimum.value,
            ct.sizeof(_native.AtomDescriptor) * len(atoms) + panel.size * 8,
        )
    # Release the quote's geometry before marshalling the execution request.
    del options
    result = execute_batch(
        calculator,
        batch,
        atoms,
        charge=charge,
        multiplicity=multiplicity,
        directions=_pack_direction_panel(panel),
        index=index,
        derivative_plan=derivative_plan,
        **controls,
    )
    return replace(
        result,
        _diagnostics=MappingProxyType(
            {
                **result.diagnostics,
                "endpoint_seconds": time.perf_counter() - started,
                "prepared_batch_index": index,
                "reused_accepted_scf": True,
                "scf_fock_builds": 0,
                "minimum_numeric_bytes": minimum.value,
            }
        ),
    )


def run_native_cpu(
    calculator: Calculator,
    atoms: tuple[Atom, ...],
    *,
    charge: int,
    multiplicity: int,
    direction: np.ndarray | None = None,
    directions: Any = None,
    integral_budget_bytes: int = _DEFAULT_INTEGRAL_BYTES,
    grid_budget_bytes: int = 128 << 20,
    output_budget_bytes: int = 64 << 20,
    solver_options: GMRESOptions | None = None,
    max_eri_primitives: int | None = None,
    max_map_terms: int | None = None,
    numeric_budget_bytes: int | None = None,
    response_budget_bytes: int | None = None,
    recycle_block_size: int | None = None,
    sequential_block_size: int | None = None,
) -> NativeKsHVPResult | NativeKsHessianResult:
    """Detach one native response, retaining electronic and total primal energies.

    The SCF energy excludes the separately composed D3 contribution, matching
    the public Python-owned second-order endpoint's diagnostic contract.
    The native assembly timing includes its complete synchronous response phase;
    endpoint timing additionally includes primal preparation and execution.
    """
    from contextlib import ExitStack
    from dataclasses import replace
    from os import environ

    started = time.perf_counter()
    preflight(calculator)
    options = _options(
        integral_budget_bytes,
        grid_budget_bytes,
        output_budget_bytes,
        calculator._dispersion_memory_budget_bytes,
        solver_options,
        max_eri_primitives,
        max_map_terms,
        numeric_budget_bytes=numeric_budget_bytes,
        response_budget_bytes=response_budget_bytes,
    )
    coordinates = 3 * len(atoms)
    if directions is not None:
        directions = _direction_panel(directions, len(atoms))
    direction_count = None if directions is None else len(directions)
    dense = direction is None and directions is None
    panel_bytes = _output_panel_bytes(coordinates, dense, direction_count)
    if panel_bytes > options.output_bytes:
        raise ValueError("native CPU result/staging exceeds output_budget_bytes")
    batch_controls = {}
    host_lease = None
    # Nondefault integral limits require pre-SCF sizing by the native owner.
    # Missing selected sizing support must not defer the check until after SCF.
    check_integral_cap = options.integral_bytes != _DEFAULT_INTEGRAL_BYTES
    if calculator._compiled_user_xc is None and (
        calculator._resource_budget is not None
        or numeric_budget_bytes is not None
        or response_budget_bytes is not None
        or direction_count is not None
        or check_integral_cap
    ):
        minimum = _minimum_bytes(
            calculator, atoms, charge, multiplicity, dense, options, direction_count
        )
        if minimum > options.numeric_bytes:
            raise MemoryError(
                "CPU Hessian aggregate numerical reservation exceeded "
                f"(required={minimum}, cap={options.numeric_bytes}; "
                "raise numeric_budget_bytes or omit it to auto-size above sub-budgets)"
            )
        if calculator._resource_budget is not None:
            from ._hessian_resources import plan_cpu_hessian
            from .initial_guess import _uses_native_automatic_cpu

            staging_bytes = len(atoms) * ct.sizeof(_native.AtomDescriptor) + (
                0 if dense else 2 * (direction_count or 1) * coordinates * 8
            )
            plan, request = plan_cpu_hessian(
                calculator,
                atoms,
                charge=charge,
                multiplicity=multiplicity,
                dense=dense,
                budget=calculator._resource_budget,
                options=options,
                minimum=minimum,
                staging_bytes=staging_bytes,
                direction_count=direction_count,
            )
            batch_controls.update(resource_plan=plan, _hessian_request=request)
            # Fund the same prepared host owner as the CLI. The native owner
            # retains admitted D3(BJ) buffers alongside the primal/response.
            host_limit = plan.budget.limits().get("host")
            method = calculator._method_name
            native_d3 = (
                method
                in {
                    "pbe-d3(bj)-rks",
                    "pbe0-d3(bj)-rks",
                    "pbe0-d3(bj)-uks",
                }
                and calculator._d3_second_order_spec is not None
            )
            semilocal = method in {"lda-rks", "pbe-rks"} or (
                method == "pbe-d3(bj)-rks" and native_d3
            )
            seedless_hybrid = (
                method
                in {
                    "pbe0-rks",
                    "pbe0-uks",
                    "b3lyp-rks",
                    "b3lyp-uks",
                }
                or (native_d3 and not semilocal)
            ) and calculator._initial_guess is None
            if (
                host_limit is not None
                and (semilocal or seedless_hybrid)
                and calculator._ordinary_cpu_direct_context()
                and (
                    calculator._initial_guess is None
                    or _uses_native_automatic_cpu(calculator)
                )
                and (calculator._dispersion_method_ir is None or native_d3)
                and not calculator.ks_options.has_nonlocal_correlation
                and "GENERATIVEQC_KS_INCREMENTAL_DIRECT_JK" not in environ
                and "GENERATIVEQC_PBE0_INCREMENTAL_DIRECT_JK" not in environ
            ):
                from ._hessian_resources import CPU_HESSIAN_CAPACITY

                (capacity,) = (
                    row.bytes
                    for row in request.candidates[0].estimates
                    if row.name == CPU_HESSIAN_CAPACITY
                )
                # Frontend marshalling was admitted by the composed plan but
                # is outside the native lease. Do not let it spend the cap twice.
                host_lease = host_limit - staging_bytes, capacity
    if directions is not None:
        directions = _pack_direction_panel(directions)
    with ExitStack() as owners:
        if host_lease is not None:
            from .host_resources import HostResources

            host_limit, capacity = host_lease
            batch_controls.update(
                host_resources=owners.enter_context(HostResources(host_limit)),
                host_hessian_workspace_bytes=capacity,
            )
        batch = owners.enter_context(
            calculator.prepare_batch(
                [atoms],
                charges=[charge],
                multiplicities=[multiplicity],
                warm_start=False,
                **batch_controls,
            )
        )
        primal = batch.execute(strict=True, properties=("energy",)).items[0]
        result = execute_batch(
            calculator,
            batch,
            atoms,
            charge=charge,
            multiplicity=multiplicity,
            direction=direction,
            directions=directions,
            integral_budget_bytes=integral_budget_bytes,
            grid_budget_bytes=grid_budget_bytes,
            output_budget_bytes=output_budget_bytes,
            solver_options=solver_options,
            max_eri_primitives=max_eri_primitives,
            max_map_terms=max_map_terms,
            numeric_budget_bytes=numeric_budget_bytes,
            response_budget_bytes=response_budget_bytes,
            recycle_block_size=recycle_block_size,
            sequential_block_size=sequential_block_size,
        )
    return replace(
        result,
        _diagnostics=MappingProxyType(
            {
                **result.diagnostics,
                "endpoint_seconds": time.perf_counter() - started,
                "assembly_seconds": result.diagnostics["execution_seconds"],
                "assembly_scope": "complete-native-response",
                "public_calculator_endpoint": True,
                "scf_energy": primal.energy
                - (0 if primal.dispersion is None else primal.dispersion.energy),
                "total_energy": primal.energy,
                "dispersion_energy": 0
                if primal.dispersion is None
                else primal.dispersion.energy,
                "scf_iterations": primal.iterations,
                "scf_fock_builds": primal.fock_builds,
                "scf_executed_backend": primal.executed_backend,
            }
        ),
    )
