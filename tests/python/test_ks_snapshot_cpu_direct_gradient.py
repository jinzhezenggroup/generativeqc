"""Prepared CPU Direct integral sources and their independent force oracle."""

import ctypes as ct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from generativeqc import Calculator, KsOptions, _native, _stationary_cpu_streaming
from generativeqc._dft_gradient import StationaryKsState
from generativeqc._ks_snapshot import NativeKsSnapshot
from generativeqc._stationary_cpu import complete_rks_gradient_diagnostic
from generativeqc_compiler.dft import NativeAO
from test_ecp import fixture
from test_ecp_stationary_cpu import GRID, reference


@pytest.mark.parametrize(
    "consumer",
    ["cpu_direct_integral_derivatives", "cpu_direct_range_derivatives"],
)
def test_direct_source_rejects_mismatched_atom_count_before_native_quote(
    consumer: str,
) -> None:
    # The stand-in exposes the snapshot shape but no native quote or allocator.
    source = SimpleNamespace(backend="cpu", density_fitted=False, metadata=(2, 1, 1, 2))
    with pytest.raises(ValueError, match="atom count does not match the snapshot"):
        getattr(NativeKsSnapshot, consumer)(source, 3, 1 << 20)


@pytest.mark.parametrize("method,ecp", [("pbe0-rks", False), ("pbe-uks", True)])
@pytest.mark.parametrize("prepared_nuclear", [True, False])
def test_prepared_cpu_direct_sources_are_bounded_and_match_reference(
    method: str,
    ecp: bool,
    prepared_nuclear: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gto = pytest.importorskip("pyscf.gto")
    if ecp:
        atoms, record, mol = fixture(representation="cartesian", spin=1)
    else:
        atoms = [("H", (0.13, 0.24, -0.71)), ("He", (-0.07, 0.19, 0.83))]
        record = "sto-3g"
        mol = gto.M(atom=atoms, basis=record, charge=1, unit="Bohr", cart=True)
    calculator = Calculator(
        basis=record,
        method=method,
        device="cpu",
        density_fitting="none",
        basis_representation="cartesian",
        ks_options=KsOptions(grid=GRID),
        max_iterations=150,
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    )
    with (
        calculator.prepare_batch(
            [atoms], charges=[mol.charge], multiplicities=[mol.spin + 1]
        ) as batch,
        NativeAO(
            atoms,
            basis=record,
            representation="cartesian",
            charge=mol.charge,
            multiplicity=mol.spin + 1,
        ) as basis,
    ):
        energy = batch.execute(strict=True, properties=("energy",)).items[0].energy
        state = StationaryKsState.from_native(batch, basis)
        source = state._source
        try:
            capacity = source.cpu_direct_integral_source_capacity()
            if capacity is None:
                pytest.skip("prepared CPU ERI derivative pack unavailable")
            output = np.full((4, len(atoms), 3), 31.0)
            receipt = (ct.c_uint64 * 4)(*[41] * 4)
            bounds = (ct.c_double * 2)(51.0, 51.0)
            prepared = source.cpu_direct_integral_derivatives(len(atoms), capacity)
            assert prepared is not None
            parts, work = prepared
            assert (
                output.nbytes <= work["direct_integral_native_numeric_capacity_bytes"]
            )
            assert work["direct_integral_native_numeric_capacity_bytes"] <= capacity
            assert work["direct_integral_primitive_evaluations"] > 0
            assert work["direct_integral_ecp_residual_included"] == 0
            if ecp:
                np.testing.assert_array_equal(parts[3], 0.0)
            else:
                assert np.max(np.abs(parts[3])) > 1e-8

            evaluate = (
                source._library.generativeqc_ks_snapshot_cpu_direct_integral_gradient_v1
            )

            def evaluate_raw(budget: int) -> int:
                return evaluate(
                    batch._batch,
                    source._handle,
                    output.ctypes.data_as(ct.POINTER(ct.c_double)),
                    output.size,
                    budget,
                    receipt,
                    len(receipt),
                    bounds,
                    len(bounds),
                )

            assert evaluate_raw(capacity - 1) == _native.STATUS_OUT_OF_MEMORY
            np.testing.assert_array_equal(output, 31.0)
            assert list(receipt) == [41] * 4
            assert list(bounds) == [51.0] * 2

            def unavailable_component_executor(
                *_args: object, **_kwargs: object
            ) -> None:
                pytest.fail("prepared Direct forces must not load legacy components")

            monkeypatch.setattr(
                _stationary_cpu_streaming,
                "CompiledComponentExecutor",
                unavailable_component_executor,
            )
            if not prepared_nuclear:
                # Older packages can lack the nuclear symbol even with a usable
                # Direct integral provider. The nuclear-only fallback must work.
                monkeypatch.setattr(
                    source._library,
                    "generativeqc_ks_snapshot_cpu_nuclear_gradient_v1",
                    None,
                )
            result = complete_rks_gradient_diagnostic(
                state,
                basis,
                execution="native",
                cache=tmp_path,
                max_host_bytes=256 << 20,
            )
            assert (
                result.work["stationary_integral_derivative_route"]
                == "prepared-direct-cpu"
            )
            if prepared_nuclear:
                assert result.work["nuclear_pair_records"] == 1
            else:
                assert "nuclear_gradient_route" not in result.work
            assert (
                result.work["primitive_record_bound"]
                == result.work["primitive_records"]
                == 1
            )
            assert result.work["direct_integral_recurrence_scratch_included"] is False
            assert (
                sum(result.work["host_inventory"].values())
                == result.work["additional_host_numeric_bound"]
            )
            np.testing.assert_array_equal(result.components["one_electron"], parts[0])
            reference_energy, gradient = reference(mol, state, method)
            assert energy == pytest.approx(reference_energy, abs=2e-8)
            np.testing.assert_allclose(result.gradient, gradient, rtol=0, atol=1e-7)

            if prepared_nuclear and not ecp:
                baseline = complete_rks_gradient_diagnostic(
                    state,
                    basis,
                    execution="native",
                    component_execution="python",
                    cache=tmp_path,
                    max_host_bytes=256 << 20,
                )
                assert baseline.work["ordered_quartets"] > 0
                assert baseline.work["primitive_records"] > 1
                for name, component in result.components.items():
                    np.testing.assert_allclose(
                        baseline.components[name], component, rtol=0, atol=1e-10
                    )

            batch.execute(strict=True, properties=("energy",))
            assert evaluate_raw(capacity) == _native.STATUS_INVALID_ARGUMENT
            np.testing.assert_array_equal(output, 31.0)
            assert list(receipt) == [41] * 4
            assert list(bounds) == [51.0] * 2
        finally:
            source.close()
