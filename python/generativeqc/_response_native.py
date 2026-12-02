"""Synchronous host-callback adapters; the shared C++ owner performs GMRES arithmetic."""

from __future__ import annotations

import ctypes
from dataclasses import replace
from typing import Any

import numpy as np
from generativeqc_compiler.common.arrays import immutable

from . import _native
from .elements import checked_integer

_REASONS = {
    1: "initial_residual",
    2: "converged",
    3: "workspace_limit",
    4: "max_iterations",
    5: "breakdown",
    6: "stagnation",
    7: "nonfinite_input",
    8: "nonfinite_operator",
    9: "nonfinite_preconditioner",
    10: "zero_rhs",
    11: "rank_deficient_rhs",
}


def _descriptor(
    dimension: int, options: Any, *, collect_basis: bool
) -> _native.ResponseGmresDescriptor:
    """Marshal validated control values without vectors, callbacks or allocations by dimension."""
    return _native.ResponseGmresDescriptor(
        struct_size=ctypes.sizeof(_native.ResponseGmresDescriptor),
        abi_version=_native.ABI_VERSION,
        # This facade always publishes history/timings. Capacity queries and
        # execution must request the same optional native storage, including
        # a basis temporarily required by host recycling.
        flags=1 | 4 | (2 if collect_basis else 0),
        dimension=checked_integer(
            dimension, "response dimension", low=1, high=2**64 - 1
        ),
        rtol=options.rtol,
        atol=options.atol,
        restart=checked_integer(
            options.restart, "response restart", low=1, high=2**64 - 1
        ),
        max_iterations=checked_integer(
            options.max_iterations, "response iterations", low=1, high=2**64 - 1
        ),
        max_workspace_bytes=checked_integer(
            options.max_workspace_bytes, "response workspace", low=1, high=2**64 - 1
        ),
        reorthogonalize=checked_integer(
            options.reorthogonalize,
            "response reorthogonalization",
            low=1,
            high=2**32 - 1,
        ),
        breakdown_tolerance=options.breakdown_tolerance,
        true_residual_every=checked_integer(
            options.true_residual_every,
            "response checkpoint interval",
            low=1,
            high=2**64 - 1,
        ),
        stagnation_window=checked_integer(
            options.stagnation_window,
            "response stagnation window",
            low=1,
            high=2**64 - 1,
        ),
        stagnation_tolerance=options.stagnation_tolerance,
    )


def workspace_bytes(
    library: Any, dimension: int, options: Any, *, collect_basis: bool = True
) -> int:
    """Query the same owner that admits the solve before creating dimension-sized buffers."""
    descriptor = _descriptor(dimension, options, collect_basis=collect_basis)
    output = ctypes.c_uint64()
    _native.check(
        library,
        library.generativeqc_response_gmres_workspace_v1(
            ctypes.byref(descriptor), ctypes.byref(output)
        ),
    )
    return output.value


def _action_callback(
    action: Any,
    engine: Any,
    failures: list[BaseException],
    *,
    precondition: bool = False,
) -> Any:
    """Never lend user callbacks a NumPy view into temporary native storage."""

    def invoke(user_data: Any, source: Any, destination: Any, count: int) -> int:
        try:
            vector = np.ctypeslib.as_array(source, shape=(count,)).copy()
            vector.flags.writeable = False
            output = (
                engine.precondition(action, vector)
                if precondition
                else engine.apply(action, vector)
            )
            if not np.isfinite(output).all():
                raise ValueError("response action must return finite real data")
            np.ctypeslib.as_array(destination, shape=(count,))[:] = output
            return _native.STATUS_SUCCESS
        except BaseException as error:  # noqa: BLE001 - a ctypes callback cannot unwind through C
            failures.append(error)
            return _native.STATUS_INTERNAL_ERROR

    return _native.ResponseAction(invoke)


def _published_result(view: Any, dimension: int, guess: Any = None) -> Any:
    """Detach every publication before its borrowed native lease expires."""
    from .response_solver import SolveResult

    if view.reason == 7:
        raise ValueError("GMRES vector norm overflows FP64")

    def copied(pointer: Any, count: int) -> np.ndarray:
        if not count:
            return immutable(np.empty(0))
        return immutable(np.ctypeslib.as_array(pointer, shape=(count,)).copy())

    solution = copied(view.solution, view.solution_count)
    if view.reason == 3:
        solution = immutable(np.zeros(dimension) if guess is None else guess)
    basis = (
        copied(view.basis, dimension * view.basis_columns)
        .reshape((view.basis_columns, dimension))
        .T
    )
    return SolveResult(
        solution,
        bool(view.converged),
        view.residual_norm,
        view.relative_residual,
        view.iterations,
        _REASONS[view.reason],
        tuple(copied(view.history, view.history_count)),
        view.operator_actions,
        view.preconditioner_actions,
        view.orthogonalization_seconds,
        view.operator_seconds,
        view.workspace_bytes,
        basis=basis,
    )


def solve_host(
    library: Any,
    operator: Any,
    rhs: Any,
    options: Any,
    *,
    initial_guess: Any,
    preconditioner: Any,
    collect_basis: bool,
) -> Any:
    """Copy native publication before cleanup, and rethrow original callback failures.

    No callback or NumPy view outlives the synchronous call. The operator retains
    its own physical equations and current-lease validation. A native refusal is
    a failure, not permission to retry Python arithmetic.
    """
    from .response_solver import _HostKrylovEngine

    dimension = checked_integer(
        operator.dimension, "response dimension", low=1, high=2**64 - 1
    )
    values = np.array(rhs, dtype=np.float64, order="C", copy=True)
    guess = (
        None
        if initial_guess is None
        else np.array(initial_guess, dtype=np.float64, order="C", copy=True)
    )
    engine = _HostKrylovEngine(dimension)
    failures: list[BaseException] = []

    apply = _action_callback(operator, engine, failures)
    condition = (
        _native.ResponseAction()
        if preconditioner is None
        else _action_callback(preconditioner, engine, failures, precondition=True)
    )
    descriptor = _descriptor(dimension, options, collect_basis=collect_basis)
    descriptor.rhs = values.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    descriptor.initial_guess = (
        None if guess is None else guess.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    )
    descriptor.apply = apply
    descriptor.precondition = condition
    owner = ctypes.c_void_p()
    try:
        status = library.generativeqc_response_solve_v1(
            ctypes.byref(descriptor), ctypes.byref(owner)
        )
        if failures:
            raise failures[0]
        _native.check(library, status)
        view = _native.ResponseResultView(
            struct_size=ctypes.sizeof(_native.ResponseResultView),
            abi_version=_native.ABI_VERSION,
        )
        _native.check(
            library,
            library.generativeqc_response_result_view_v1_get(owner, ctypes.byref(view)),
        )
        return _published_result(view, dimension, guess)
    finally:
        if owner:
            library.generativeqc_response_result_destroy(owner)


def solve_sequence(
    library: Any,
    operator: Any,
    rhs: np.ndarray,
    options: Any,
    *,
    preconditioner: Any,
    collect_basis: bool,
) -> tuple[list[Any], int, int]:
    """Marshal a native-owned prefix schedule without a Python solve/admission loop.

    Validated RHS storage is borrowed read-only. Only publication copies live
    after the synchronous callback. A native error never retries Python science.
    """
    from .response_solver import _HostKrylovEngine

    dimension = checked_integer(
        operator.dimension, "response dimension", low=1, high=2**64 - 1
    )
    if rhs.ndim != 2 or rhs.shape[0] != dimension:
        raise ValueError("response RHS dimension mismatch")
    engine = _HostKrylovEngine(dimension)
    failures: list[BaseException] = []
    results: list[Any] = []

    def validate(user_data: Any) -> int:
        try:
            getattr(operator, "validate_current", lambda: None)()
            return _native.STATUS_SUCCESS
        except BaseException as error:  # noqa: BLE001 - a ctypes callback cannot unwind through C
            failures.append(error)
            return _native.STATUS_INTERNAL_ERROR

    def publish(user_data: Any, index: int, view: Any) -> int:
        try:
            if index != len(results):
                raise RuntimeError("native response publication order mismatch")
            data = _native.ResponseResultView.from_buffer_copy(view.contents)
            if data.reason == 3 and results and results[-1].reason == "workspace_limit":
                results.append(results[-1])
            else:
                results.append(_published_result(data, dimension))
            return _native.STATUS_SUCCESS
        except BaseException as error:  # noqa: BLE001 - a ctypes callback cannot unwind through C
            failures.append(error)
            return _native.STATUS_INTERNAL_ERROR

    apply = _action_callback(operator, engine, failures)
    condition = (
        _native.ResponseAction()
        if preconditioner is None
        else _action_callback(preconditioner, engine, failures, precondition=True)
    )
    validate_callback = _native.ResponseValidate(validate)
    publish_callback = _native.ResponsePublish(publish)
    gmres = _descriptor(dimension, options, collect_basis=collect_basis)
    gmres.apply, gmres.precondition = apply, condition
    gmres.rhs = rhs.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    row_stride, column_stride = (value // rhs.itemsize for value in rhs.strides)
    count = rhs.shape[1]
    descriptor = _native.ResponseSequenceDescriptor(
        struct_size=ctypes.sizeof(_native.ResponseSequenceDescriptor),
        abi_version=_native.ABI_VERSION,
        gmres=gmres,
        rhs_count=count,
        row_stride=row_stride,
        column_stride=column_stride,
        rhs_element_count=(dimension - 1) * row_stride
        + (count - 1) * column_stride
        + 1,
        max_numeric_bytes=options.max_workspace_bytes,
        validate=validate_callback,
        publish=publish_callback,
    )
    summary = _native.ResponseSequenceSummary(
        struct_size=ctypes.sizeof(_native.ResponseSequenceSummary),
        abi_version=_native.ABI_VERSION,
    )
    status = library.generativeqc_response_sequence_solve_v1(
        ctypes.byref(descriptor), ctypes.byref(summary)
    )
    if failures:
        raise failures[0]
    _native.check(library, status)
    if summary.published_count != count or len(results) != count:
        raise RuntimeError("native response sequence lost a publication")
    return results, summary.operator_actions, summary.peak_workspace_bytes


def solve_recycled_sequence(
    library: Any,
    operator: Any,
    rhs: np.ndarray,
    options: Any,
    *,
    preconditioner: Any,
    collect_basis: bool,
) -> tuple[list[Any], Any]:
    """Run the automatic bounded recycle schedule inside the native response owner.

    This path accepts only the detached, aligned FP64 RHS matrix selected by the
    public host-admission gate. Scientific operator/preconditioner callbacks and
    reference validation remain borrowed synchronously; the native owner controls
    rank assessment, projection, solve order, replacement, and workspace refusal.
    """
    from .response_solver import _HostKrylovEngine

    dimension = checked_integer(
        operator.dimension, "response dimension", low=1, high=2**64 - 1
    )
    if (
        rhs.ndim != 2
        or rhs.shape[0] != dimension
        or rhs.dtype != np.float64
        or not rhs.flags.c_contiguous
        or not rhs.flags.aligned
    ):
        raise ValueError(
            "native recycled response requires aligned C-order FP64 RHS data"
        )
    count = rhs.shape[1]
    engine = _HostKrylovEngine(dimension)
    failures: list[BaseException] = []
    results: list[Any] = []

    def validate(user_data: Any) -> int:
        try:
            getattr(operator, "validate_current", lambda: None)()
            return _native.STATUS_SUCCESS
        except BaseException as error:  # noqa: BLE001 - callbacks cannot unwind through C
            failures.append(error)
            return _native.STATUS_INTERNAL_ERROR

    def publish(user_data: Any, index: int, view: Any) -> int:
        try:
            if index != len(results):
                raise RuntimeError(
                    "native recycled response publication order mismatch"
                )
            data = _native.ResponseResultView.from_buffer_copy(view.contents)
            if data.reason == 3 and results and results[-1].reason == "workspace_limit":
                results.append(results[-1])
            else:
                result = _published_result(data, dimension)
                results.append(
                    replace(
                        result,
                        recycled_vectors=int(recycled_vector_counts[index]),
                        workspace_bytes=int(workspace_bytes[index]),
                        recycling_seconds=float(recycling_seconds[index]),
                    )
                )
            return _native.STATUS_SUCCESS
        except BaseException as error:  # noqa: BLE001 - callbacks cannot unwind through C
            failures.append(error)
            return _native.STATUS_INTERNAL_ERROR

    apply = _action_callback(operator, engine, failures)
    condition = (
        _native.ResponseAction()
        if preconditioner is None
        else _action_callback(preconditioner, engine, failures, precondition=True)
    )
    validate_callback = _native.ResponseValidate(validate)
    publish_callback = _native.ResponsePublish(publish)
    gmres = _descriptor(dimension, options, collect_basis=collect_basis)
    gmres.apply, gmres.precondition = apply, condition
    element_count = rhs.size
    rhs_columns = _native.ResponseColumns(
        struct_size=ctypes.sizeof(_native.ResponseColumns),
        abi_version=_native.ABI_VERSION,
        storage=rhs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        element_count=element_count,
        rows=dimension,
        columns=count,
        origin=0,
        row_stride=rhs.strides[0] // rhs.itemsize,
        column_stride=rhs.strides[1] // rhs.itemsize,
    )
    recycled_vector_counts = (ctypes.c_uint64 * count)()
    workspace_bytes = (ctypes.c_uint64 * count)()
    recycling_seconds = (ctypes.c_double * count)()
    descriptor = _native.ResponseRecycledSequenceDescriptor(
        struct_size=ctypes.sizeof(_native.ResponseRecycledSequenceDescriptor),
        abi_version=_native.ABI_VERSION,
        gmres=gmres,
        rhs=rhs_columns,
        max_numeric_bytes=options.max_workspace_bytes,
        recycled_vector_counts=recycled_vector_counts,
        workspace_bytes=workspace_bytes,
        recycling_seconds=recycling_seconds,
        validate=validate_callback,
        publish=publish_callback,
    )
    summary = _native.ResponseRecycledSequenceSummary(
        struct_size=ctypes.sizeof(_native.ResponseRecycledSequenceSummary),
        abi_version=_native.ABI_VERSION,
    )
    status = library.generativeqc_response_recycled_sequence_solve_v1(
        ctypes.byref(descriptor), ctypes.byref(summary)
    )
    if failures:
        raise failures[0]
    _native.check(library, status)
    if summary.published_count != count or len(results) != count:
        raise RuntimeError("native recycled response controller lost a publication")
    return results, summary


def solve_recycled_sequence_v2(
    library: Any,
    operator: Any,
    rhs: np.ndarray,
    options: Any,
    *,
    preconditioner: Any,
    collect_basis: bool,
    recycle: Any = None,
) -> tuple[list[Any], Any]:
    """Run an automatic or caller-owned host recycle schedule natively in C++.

    When ``recycle`` is supplied, its native retained-vector owner is borrowed
    synchronously, updated in place after each converged solve, and its Python
    generation counter is synchronized on every exit.
    """
    from ._response_recycle_native import _columns
    from .response_solver import _HostKrylovEngine

    dimension = checked_integer(
        operator.dimension, "response dimension", low=1, high=2**64 - 1
    )
    if rhs.ndim != 2 or rhs.shape[0] != dimension:
        raise ValueError("response RHS dimension mismatch")
    count = rhs.shape[1]
    engine = _HostKrylovEngine(dimension)
    failures: list[BaseException] = []
    results: list[Any] = []

    def validate(user_data: Any) -> int:
        try:
            getattr(operator, "validate_current", lambda: None)()
            return _native.STATUS_SUCCESS
        except BaseException as error:  # noqa: BLE001 - callbacks cannot unwind through C
            failures.append(error)
            return _native.STATUS_INTERNAL_ERROR

    def publish(user_data: Any, index: int, view: Any) -> int:
        try:
            if index != len(results):
                raise RuntimeError(
                    "native recycled response publication order mismatch"
                )
            data = _native.ResponseResultView.from_buffer_copy(view.contents)
            if data.reason == 3 and results and results[-1].reason == "workspace_limit":
                results.append(results[-1])
            else:
                result = _published_result(data, dimension)
                results.append(
                    replace(
                        result,
                        recycled_vectors=int(recycled_vector_counts[index]),
                        workspace_bytes=int(workspace_bytes[index]),
                        recycling_seconds=float(recycling_seconds[index]),
                    )
                )
            return _native.STATUS_SUCCESS
        except BaseException as error:  # noqa: BLE001 - callbacks cannot unwind through C
            failures.append(error)
            return _native.STATUS_INTERNAL_ERROR

    apply = _action_callback(operator, engine, failures)
    condition = (
        _native.ResponseAction()
        if preconditioner is None
        else _action_callback(preconditioner, engine, failures, precondition=True)
    )
    validate_callback = _native.ResponseValidate(validate)
    publish_callback = _native.ResponsePublish(publish)
    gmres = _descriptor(dimension, options, collect_basis=collect_basis)
    gmres.apply, gmres.precondition = apply, condition
    rhs_columns = _columns(rhs)
    recycled_vector_counts = (ctypes.c_uint64 * count)()
    workspace_bytes = (ctypes.c_uint64 * count)()
    recycling_seconds = (ctypes.c_double * count)()

    native_recycle = None
    before_generation = 0
    max_vectors = 8
    max_retained_bytes = 8 << 20
    if recycle is not None:
        native_recycle = recycle._ensure_native(dimension)
        if native_recycle is None:
            raise RuntimeError("native recycle owner is unavailable for host solve")
        before_generation = int(native_recycle.state().generation)
        max_vectors = checked_integer(
            min(recycle.max_vectors, dimension),
            "recycle vectors",
            low=1,
            high=2**64 - 1,
        )
        max_retained_bytes = checked_integer(
            min(recycle.max_bytes, 2**64 - 1),
            "recycle bytes",
            low=1,
            high=2**64 - 1,
        )

    descriptor = _native.ResponseRecycledSequenceDescriptorV2(
        struct_size=ctypes.sizeof(_native.ResponseRecycledSequenceDescriptorV2),
        abi_version=_native.ABI_VERSION,
        gmres=gmres,
        rhs=rhs_columns,
        max_numeric_bytes=options.max_workspace_bytes,
        recycle=None if native_recycle is None else native_recycle.owner,
        expected_generation=before_generation,
        max_vectors=max_vectors,
        max_retained_bytes=max_retained_bytes,
        recycled_vector_counts=recycled_vector_counts,
        workspace_bytes=workspace_bytes,
        recycling_seconds=recycling_seconds,
        validate=validate_callback,
        publish=publish_callback,
    )
    summary = _native.ResponseRecycledSequenceSummaryV2(
        struct_size=ctypes.sizeof(_native.ResponseRecycledSequenceSummaryV2),
        abi_version=_native.ABI_VERSION,
    )
    try:
        status = library.generativeqc_response_recycled_sequence_solve_v2(
            ctypes.byref(descriptor), ctypes.byref(summary)
        )
    finally:
        if recycle is not None and native_recycle is not None:
            after_generation = int(native_recycle.state().generation)
            if after_generation > before_generation:
                recycle.generation += after_generation - before_generation
    if failures:
        raise failures[0]
    _native.check(library, status)
    if summary.published_count != count or len(results) != count:
        raise RuntimeError("native recycled response controller lost a publication")
    return results, summary


def solve_block(
    library: Any,
    operator: Any,
    rhs: np.ndarray,
    options: Any,
    *,
    collect_basis: bool,
) -> tuple[tuple[Any, ...], int, int, int, bool]:
    """Run block-Arnoldi multi-RHS inside the shared native response owner."""
    from ._response_recycle_native import _columns
    from .response_solver import SolveResult, _HostKrylovEngine

    dimension = checked_integer(
        operator.dimension, "response dimension", low=1, high=2**64 - 1
    )
    if rhs.ndim != 2 or rhs.shape[0] != dimension:
        raise ValueError("response RHS dimension mismatch")
    count = rhs.shape[1]
    engine = _HostKrylovEngine(dimension)
    failures: list[BaseException] = []
    results: list[Any] = []
    shared_basis: np.ndarray | None = None
    empty_basis = immutable(np.empty((dimension, 0), dtype=np.float64))

    def validate(user_data: Any) -> int:
        try:
            getattr(operator, "validate_current", lambda: None)()
            return _native.STATUS_SUCCESS
        except BaseException as error:  # noqa: BLE001 - callbacks cannot unwind through C
            failures.append(error)
            return _native.STATUS_INTERNAL_ERROR

    def publish(user_data: Any, index: int, view: Any) -> int:
        nonlocal shared_basis
        try:
            if index != len(results):
                raise RuntimeError("native block response publication order mismatch")
            data = _native.ResponseResultView.from_buffer_copy(view.contents)
            if data.reason == 7:
                raise ValueError("GMRES vector norm overflows FP64")
            if data.reason == 3:
                if results and results[-1].reason == "workspace_limit":
                    results.append(results[-1])
                else:
                    results.append(_published_result(data, dimension))
                return _native.STATUS_SUCCESS
            solution = (
                immutable(
                    np.ctypeslib.as_array(
                        data.solution, shape=(data.solution_count,)
                    ).copy()
                )
                if data.solution_count
                else immutable(np.zeros(dimension, dtype=np.float64))
            )
            history = (
                tuple(
                    np.ctypeslib.as_array(
                        data.history, shape=(data.history_count,)
                    ).copy()
                )
                if data.history_count
                else ()
            )
            if collect_basis and data.basis_columns:
                if shared_basis is None:
                    shared_basis = immutable(
                        np.ctypeslib.as_array(
                            data.basis, shape=(dimension * data.basis_columns,)
                        )
                        .copy()
                        .reshape((data.basis_columns, dimension))
                        .T
                    )
                basis = shared_basis
            else:
                basis = empty_basis
            results.append(
                SolveResult(
                    solution,
                    bool(data.converged),
                    data.residual_norm,
                    data.relative_residual,
                    data.iterations,
                    _REASONS[data.reason],
                    history,
                    data.operator_actions,
                    data.preconditioner_actions,
                    data.orthogonalization_seconds,
                    data.operator_seconds,
                    data.workspace_bytes,
                    basis=basis,
                )
            )
            return _native.STATUS_SUCCESS
        except BaseException as error:  # noqa: BLE001 - callbacks cannot unwind through C
            failures.append(error)
            return _native.STATUS_INTERNAL_ERROR

    apply = _action_callback(operator, engine, failures)
    validate_callback = _native.ResponseValidate(validate)
    publish_callback = _native.ResponsePublish(publish)
    gmres = _descriptor(dimension, options, collect_basis=collect_basis)
    gmres.apply = apply
    gmres.precondition = _native.ResponseAction()
    rhs_columns = _columns(rhs)
    descriptor = _native.ResponseBlockDescriptor(
        struct_size=ctypes.sizeof(_native.ResponseBlockDescriptor),
        abi_version=_native.ABI_VERSION,
        gmres=gmres,
        rhs=rhs_columns,
        max_numeric_bytes=options.max_workspace_bytes,
        validate=validate_callback,
        publish=publish_callback,
    )
    summary = _native.ResponseBlockSummary(
        struct_size=ctypes.sizeof(_native.ResponseBlockSummary),
        abi_version=_native.ABI_VERSION,
    )
    status = library.generativeqc_response_block_solve_v1(
        ctypes.byref(descriptor), ctypes.byref(summary)
    )
    if failures:
        raise failures[0]
    _native.check(library, status)
    if summary.published_count != count or len(results) != count:
        raise RuntimeError("native block response controller lost a publication")
    if not summary.workspace_limited:
        rank = int(summary.rhs_rank)
        results = [replace(item, rank=rank) for item in results]
    return (
        tuple(results),
        int(summary.operator_actions),
        int(summary.peak_workspace_bytes),
        int(summary.rhs_rank),
        bool(summary.rank_deficient_rhs),
    )
