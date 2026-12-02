"""Native-owned recycled RHS scheduling and independent residual gates."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from generativeqc import _native
from generativeqc.response_solver import (
    DiagonalPreconditioner,
    GMRESOptions,
    KrylovRecycleSpace,
    solve_many,
)


class MatrixOperator:
    """Nonsymmetric FP64 action with observable callback work."""

    def __init__(self, matrix: np.ndarray) -> None:
        self.matrix = matrix
        self.dimension = len(matrix)
        self.actions = 0
        self.problem = SimpleNamespace(
            compatibility_identity="recycled-sequence-independent-matrix",
            validate_rhs=lambda values: np.asarray(values),
        )

    def apply(self, vector: np.ndarray) -> np.ndarray:
        self.actions += 1
        return self.matrix @ vector


@pytest.fixture
def library() -> Any:
    result = _native.optional_response_recycled_sequence_library()
    assert result is not None, (
        "build the native recycled response controller for this gate"
    )
    return result


@pytest.mark.parametrize("preconditioned", (False, True))
@pytest.mark.parametrize("collect_basis", (False, True))
def test_native_recycled_controller_matches_dense_solution_and_true_residual(
    library: Any,
    monkeypatch: pytest.MonkeyPatch,
    preconditioned: bool,
    collect_basis: bool,
) -> None:
    from generativeqc import response_solver

    dimension = 9
    random = np.random.default_rng(9127)
    matrix = np.diag(np.linspace(2.0, 5.0, dimension))
    matrix += 0.035 * random.normal(size=(dimension, dimension))
    rhs = random.normal(size=(dimension, 3))
    rhs[:, 1] = -0.4 * rhs[:, 0]
    rhs[:, 2] = 0.0
    operator = MatrixOperator(matrix)

    def python_solve_is_not_the_controller(*args: Any, **kwargs: Any) -> Any:
        pytest.fail(
            "eligible automatic recycled requests must not loop through Python solve"
        )

    monkeypatch.setattr(response_solver, "solve", python_solve_is_not_the_controller)
    options = GMRESOptions(rtol=1e-11, atol=1e-13, restart=dimension)
    answer = solve_many(
        operator,
        rhs,
        strategy="recycled",
        options=options,
        preconditioner=(
            DiagonalPreconditioner(np.diag(matrix)) if preconditioned else None
        ),
        collect_basis=collect_basis,
        raise_on_failure=True,
    )

    expected = np.linalg.solve(matrix, rhs)
    np.testing.assert_allclose(answer.solution, expected, atol=2e-11, rtol=2e-11)
    for column, result in enumerate(answer.results):
        residual = rhs[:, column] - matrix @ result.solution
        target = max(options.atol, options.rtol * np.linalg.norm(rhs[:, column]))
        assert np.linalg.norm(residual) <= target
        assert result.converged and result.relative_residual <= options.rtol
        assert result.workspace_bytes > 0
        assert result.recycling_seconds >= 0.0
        assert result.basis.shape[0] == dimension
        if collect_basis and result.iterations:
            assert result.basis.shape[1] > 0
        else:
            assert result.basis.shape[1] == 0
    assert answer.rhs_rank == np.linalg.matrix_rank(rhs, tol=1e-12) == 1
    assert answer.rank_deficient_rhs
    assert answer.operator_actions == operator.actions
    assert answer.operator_actions == sum(
        item.operator_actions for item in answer.results
    )
    assert answer.results[0].recycled_vectors == 0
    assert all(item.recycled_vectors > 0 for item in answer.results[1:])
    assert answer.peak_workspace_bytes >= rhs.nbytes


def test_native_recycled_controller_refuses_before_physics_when_rank_stage_does_not_fit(
    library: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from generativeqc import response_solver

    operator = MatrixOperator(np.diag([2.0, 3.0, 4.0, 5.0]))
    rhs = np.arange(1.0, 13.0).reshape(4, 3)
    monkeypatch.setattr(
        response_solver,
        "solve",
        lambda *_args, **_kwargs: pytest.fail(
            "workspace refusal retried Python solving"
        ),
    )
    result = solve_many(
        operator,
        rhs,
        strategy="recycled",
        options=GMRESOptions(max_workspace_bytes=rhs.nbytes + 1),
    )
    assert not result.converged
    assert all(item.reason == "workspace_limit" for item in result.results)
    assert result.operator_actions == operator.actions == 0
    assert result.peak_workspace_bytes > rhs.nbytes


def test_selected_native_recycled_failure_never_retries_python(
    library: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from generativeqc import response_solver

    class RejectedLibrary:
        def __getattr__(self, name: str) -> Any:
            return getattr(library, name)

        def generativeqc_response_recycled_sequence_solve_v1(
            self, descriptor: Any, summary: Any
        ) -> int:
            return _native.STATUS_NUMERICAL_FAILURE

    monkeypatch.setattr(
        _native,
        "optional_response_recycled_sequence_library",
        lambda: RejectedLibrary(),
    )
    monkeypatch.setattr(
        response_solver,
        "solve",
        lambda *_args, **_kwargs: pytest.fail(
            "selected native failure retried Python solving"
        ),
    )
    operator = MatrixOperator(np.eye(4))
    with pytest.raises(RuntimeError):
        solve_many(operator, np.ones((4, 2)), strategy="recycled")
    assert operator.actions == 0


def test_missing_recycled_controller_abi_keeps_bounded_python_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        _native, "optional_response_recycled_sequence_library", lambda: None
    )
    matrix = np.diag([2.0, 3.0, 4.0, 5.0])
    operator = MatrixOperator(matrix)
    rhs = np.arange(1.0, 9.0).reshape(4, 2)
    answer = solve_many(operator, rhs, strategy="recycled", raise_on_failure=True)
    np.testing.assert_allclose(
        answer.solution, np.linalg.solve(matrix, rhs), atol=1e-11
    )
    assert answer.operator_actions == operator.actions


def test_explicit_recycle_space_runs_natively_and_updates_caller_handle(
    library: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from generativeqc import response_solver

    assert _native.optional_response_recycled_sequence_v2_library() is not None
    monkeypatch.setattr(
        response_solver,
        "solve",
        lambda *_args, **_kwargs: pytest.fail(
            "eligible explicit host recycle must not loop through Python solve"
        ),
    )
    matrix = np.diag([2.0, 3.0, 4.0, 5.0])
    operator = MatrixOperator(matrix)
    rhs = np.arange(1.0, 9.0).reshape(4, 2)
    with KrylovRecycleSpace(operator.problem) as recycle:
        first = solve_many(
            operator,
            rhs,
            strategy="recycled",
            recycle=recycle,
            raise_on_failure=True,
        )
        assert recycle.generation == 2
        assert recycle._vector_count > 0
        second = solve_many(
            operator,
            rhs,
            strategy="recycled",
            recycle=recycle,
            raise_on_failure=True,
        )
        assert recycle.generation == 4
        assert second.results[0].recycled_vectors > 0
    np.testing.assert_allclose(first.solution, np.linalg.solve(matrix, rhs), atol=1e-11)
    np.testing.assert_allclose(
        second.solution, np.linalg.solve(matrix, rhs), atol=1e-11
    )


@pytest.mark.parametrize("collect_basis", (False, True))
def test_native_block_controller_matches_dense_solution_and_forbids_python_block(
    monkeypatch: pytest.MonkeyPatch,
    collect_basis: bool,
) -> None:
    from generativeqc import response_solver

    assert _native.optional_response_block_library() is not None
    monkeypatch.setattr(
        response_solver,
        "_block_solve",
        lambda *_args, **_kwargs: pytest.fail(
            "eligible host blocked GMRES must not run Python _block_solve"
        ),
    )
    dimension = 8
    rng = np.random.default_rng(4242)
    matrix = np.diag(np.linspace(2.0, 6.0, dimension)) + 0.05 * rng.normal(
        size=(dimension, dimension)
    )
    rhs = rng.normal(size=(dimension, 3))
    rhs[:, 2] = 0.7 * rhs[:, 0] - 0.3 * rhs[:, 1]
    operator = MatrixOperator(matrix)
    options = GMRESOptions(rtol=1e-11, atol=1e-13, restart=dimension)
    answer = solve_many(
        operator,
        rhs,
        strategy="blocked",
        options=options,
        collect_basis=collect_basis,
        raise_on_failure=True,
    )
    expected = np.linalg.solve(matrix, rhs)
    np.testing.assert_allclose(answer.solution, expected, atol=2e-11, rtol=2e-11)
    assert answer.rhs_rank == 2
    assert answer.rank_deficient_rhs
    assert answer.operator_actions == operator.actions
    if collect_basis:
        assert answer.results[0].basis.shape[1] > 0
        assert answer.results[1].basis is answer.results[0].basis
    else:
        assert all(item.basis.shape == (dimension, 0) for item in answer.results)


def test_selected_native_block_failure_never_retries_python(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from generativeqc import response_solver

    lib = _native.optional_response_block_library()
    assert lib is not None

    class RejectedBlockLibrary:
        def __getattr__(self, name: str) -> Any:
            return getattr(lib, name)

        def generativeqc_response_block_solve_v1(
            self, descriptor: Any, summary: Any
        ) -> int:
            return _native.STATUS_NUMERICAL_FAILURE

    monkeypatch.setattr(
        _native, "optional_response_block_library", lambda: RejectedBlockLibrary()
    )
    monkeypatch.setattr(
        response_solver,
        "_block_solve",
        lambda *_args, **_kwargs: pytest.fail(
            "selected native block failure retried Python _block_solve"
        ),
    )
    operator = MatrixOperator(np.eye(4))
    with pytest.raises(RuntimeError):
        solve_many(operator, np.ones((4, 2)), strategy="blocked")
    assert operator.actions == 0
