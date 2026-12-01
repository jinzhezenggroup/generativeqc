"""Live-owner compact CPU ECP gradient ABI and fail-closed boundaries."""

from __future__ import annotations

import ctypes as ct
from typing import Any

import numpy as np
import pytest
from generativeqc import Atom, Calculator, KsOptions, _native
from generativeqc._cpu_force_resources import cpu_force_inventory
from generativeqc._dft_gradient import StationaryKsState
from generativeqc._ks_snapshot import NativeKsSnapshot
from generativeqc_compiler.dft import NativeAO
from test_ecp import fixture
from test_ecp_stationary_cpu import GRID
from test_wb97mv_ecp_hessian import synthetic_basis


def _evaluate(
    state: StationaryKsState,
    *,
    maximum_workspace_bytes: int,
    output: np.ndarray,
    reported: np.ndarray,
    count: int | None = None,
) -> int:
    source = state._source
    evaluate = source._library.generativeqc_ks_snapshot_ecp_stationary_gradient_v1
    evaluate.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_size_t,
        ct.POINTER(ct.c_double),
        ct.c_size_t,
        ct.POINTER(ct.c_uint64),
        ct.c_size_t,
    ]
    evaluate.restype = ct.c_int
    return int(
        evaluate(
            source._batch._batch,
            source._handle,
            maximum_workspace_bytes,
            output.ctypes.data_as(ct.POINTER(ct.c_double)),
            output.size if count is None else count,
            reported.ctypes.data_as(ct.POINTER(ct.c_uint64)),
            reported.size,
        )
    )


@pytest.mark.parametrize("method", ["lda-rks", "lda-uks"])
@pytest.mark.parametrize("route", ["checked-grid", "gaussian"])
def test_compact_cpu_ecp_gradient_matches_checked_dense_source_and_fails_closed(
    method: str, route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    spin = int(method.endswith("uks"))
    if route == "gaussian":
        atoms = [("Na", (0.13, -0.21, 0.17)), ("H", (0.43, 0.19, 2.1))]
        record = synthetic_basis()
    else:
        atoms, record, _ = fixture(representation="cartesian", spin=spin)
    calculator = Calculator(
        basis=record,
        method=method,
        device="cpu",
        ks_options=KsOptions(grid=GRID),
        max_iterations=150,
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    )
    if not hasattr(
        calculator._library, "generativeqc_ks_snapshot_ecp_stationary_gradient_v1"
    ):
        pytest.skip("library lacks the private compact CPU ECP ABI")
    with (
        calculator.prepare_batch(
            [atoms], charges=[spin], multiplicities=[spin + 1]
        ) as batch,
        NativeAO(
            atoms,
            basis=record,
            representation=record.representation,
            charge=spin,
            multiplicity=spin + 1,
        ) as basis,
    ):
        batch.execute(strict=True, properties=("energy",))
        state = StationaryKsState.from_native(batch, basis)
        try:
            inventory = cpu_force_inventory(
                basis,
                grid_points=len(state.grid.points),
                ecp_terms=len(state._source.ecp_terms),
                library=calculator._library,
            )
            budgets = {
                "maximum_workspace_bytes": inventory["ecp_provider"],
                "publication_budget_bytes": inventory["ecp_export_and_contraction"],
            }
            derivatives = state._source.ecp_derivatives()
            expected = np.einsum(
                "sij,kaxij->kax", state.density, derivatives, optimize=False
            )
            output = np.full(2 * 3 * len(atoms), 71.0, dtype=np.float64)
            work = np.full(5, 83, dtype=np.uint64)
            maximum_workspace_bytes = inventory["ecp_provider"]

            status = _evaluate(
                state,
                maximum_workspace_bytes=maximum_workspace_bytes,
                output=output,
                reported=work,
            )
            assert status == 0
            assert output.nbytes < work[0] <= maximum_workspace_bytes
            expected_dense = 0 if route == "gaussian" else output.size * basis.nao**2
            assert work[1] == expected_dense
            assert work[2] == output.size
            assert work[3] == state.density.shape[0]
            assert work[4] == (2 if route == "gaussian" else 1)
            np.testing.assert_allclose(
                output.reshape(2, len(atoms), 3), expected, atol=2e-11, rtol=2e-12
            )
            compact = state._source.cpu_ecp_stationary_gradient(**budgets)
            assert compact is not None
            value, receipt = compact
            np.testing.assert_array_equal(value, output.reshape(2, len(atoms), 3))
            assert (
                0
                < receipt["ecp_native_provider_bound_bytes"]
                <= budgets["maximum_workspace_bytes"]
            )
            assert (
                0
                < receipt["ecp_native_publication_bound_bytes"]
                <= budgets["publication_budget_bytes"]
            )
            with pytest.raises(MemoryError, match="publication reservation"):
                state._source.cpu_ecp_stationary_gradient(
                    maximum_workspace_bytes=budgets["maximum_workspace_bytes"],
                    publication_budget_bytes=receipt[
                        "ecp_native_publication_bound_bytes"
                    ]
                    - 1,
                )

            if route == "gaussian":
                _check_gaussian_force(calculator, batch, atoms, spin, monkeypatch)

            refused_output = np.full_like(output, 19.0)
            refused_work = np.full_like(work, 23)
            status = _evaluate(
                state,
                maximum_workspace_bytes=int(work[0]) - 1,
                output=refused_output,
                reported=refused_work,
            )
            assert status == _native.STATUS_OUT_OF_MEMORY
            np.testing.assert_array_equal(refused_output, 19.0)
            np.testing.assert_array_equal(refused_work, 23)
            with pytest.raises(MemoryError, match="workspace reservation"):
                state._source.cpu_ecp_stationary_gradient(
                    maximum_workspace_bytes=int(work[0]) - 1,
                    publication_budget_bytes=budgets["publication_budget_bytes"],
                )

            assert (
                _evaluate(
                    state,
                    maximum_workspace_bytes=int(work[0]),
                    output=refused_output,
                    reported=refused_work,
                )
                == _native.STATUS_SUCCESS
            )
            np.testing.assert_array_equal(refused_output, output)
            np.testing.assert_array_equal(refused_work, work)

            bad_count_output = np.full_like(output, 29.0)
            bad_count_work = np.full_like(work, 31)
            status = _evaluate(
                state,
                maximum_workspace_bytes=maximum_workspace_bytes,
                output=bad_count_output,
                reported=bad_count_work,
                count=output.size - 1,
            )
            assert status == _native.STATUS_INVALID_ARGUMENT
            np.testing.assert_array_equal(bad_count_output, 29.0)
            np.testing.assert_array_equal(bad_count_work, 31)

            batch.execute(strict=True, properties=("energy",))
            stale_output = np.full_like(output, 37.0)
            stale_work = np.full_like(work, 41)
            status = _evaluate(
                state,
                maximum_workspace_bytes=maximum_workspace_bytes,
                output=stale_output,
                reported=stale_work,
            )
            assert status == _native.STATUS_INVALID_ARGUMENT
            np.testing.assert_array_equal(stale_output, 37.0)
            np.testing.assert_array_equal(stale_work, 41)
        finally:
            state._source.close()


def _check_gaussian_force(
    calculator: Calculator,
    batch: Any,
    atoms: list[tuple[str, tuple[float, float, float]]],
    spin: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare the complete force with displaced energies for analytic ECP."""

    def forbidden_dense(*args: Any, **kwargs: Any) -> None:
        pytest.fail("the compact analytic ECP force exported dense derivatives")

    with monkeypatch.context() as patch:
        patch.setattr(NativeKsSnapshot, "ecp_derivatives", forbidden_dense)
        forces, work = batch._public_dft_cpu_force(
            0, [Atom.from_value(atom) for atom in atoms]
        )
    assert work["ecp_derivative_route"] == "prepared-native-cpu"
    assert work["ecp_native_provider_route"] == 2
    assert work["ecp_dense_derivative_elements"] == 0
    assert (
        work["ecp_native_provider_bound_bytes"]
        <= work["host_inventory"]["ecp_provider"]
    )
    assert (
        work["ecp_native_publication_bound_bytes"]
        <= work["host_inventory"]["ecp_export_and_contraction"]
    )
    direction = np.array([[0.06, -0.1, 0.12], [-0.11, -0.16, 0.09]])
    step = 1e-4
    energies = []
    for sign in (-1, 1):
        displaced = [
            (symbol, tuple(np.asarray(position) + sign * step * motion))
            for (symbol, position), motion in zip(atoms, direction, strict=True)
        ]
        with calculator.prepare_batch(
            [displaced], charges=[spin], multiplicities=[spin + 1]
        ) as candidate:
            energies.append(
                candidate.execute(strict=True, properties=("energy",)).items[0].energy
            )
    np.testing.assert_allclose(
        (energies[1] - energies[0]) / (2 * step),
        -np.vdot(forces, direction),
        atol=2e-7,
        rtol=0,
    )
