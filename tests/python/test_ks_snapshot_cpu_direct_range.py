"""Composite CPU Direct snapshot gradients against separate libcint oracles."""

import ctypes as ct
from pathlib import Path

import numpy as np
import pytest
from generativeqc import Atom, Calculator, GridSpec, KsOptions, _native
from generativeqc import _stationary_cpu as stationary
from generativeqc._dft_gradient import StationaryKsState
from generativeqc_compiler.dft import NativeAO


@pytest.mark.parametrize(
    ("spin", "basis_name"),
    [(0, "sto-3g"), (1, "sto-3g"), (0, "def2-svp")],
    ids=["rks", "uks", "rks-p-shell"],
)
def test_live_direct_range_sources_match_independent_operator_derivatives(
    spin: int, basis_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gto = pytest.importorskip("pyscf.gto")
    libxc = pytest.importorskip("pyscf.dft.libxc")
    coordinates = np.array([[0.14, -0.23, -0.68], [-0.21, 0.07, 0.91]])
    method = f"wb97m-v-{'uks' if spin else 'rks'}"
    charge = 1 - spin

    def atoms(geometry: np.ndarray) -> list[tuple[str, tuple[float, ...]]]:
        return list(zip(("H", "He"), map(tuple, geometry), strict=True))

    calc = Calculator(
        method=method,
        basis=basis_name,
        device="cpu",
        ks_options=KsOptions(
            grid=GridSpec(radial_points=16, angular_polar=6, angular_azimuth=12)
        ),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    )
    quote = getattr(
        calc._library, "generativeqc_ks_snapshot_cpu_direct_range_capacity_v1", None
    )
    if quote is None:
        pytest.skip("native CPU Direct range pair is not packaged")
    with (
        calc.prepare_batch(
            [atoms(coordinates)], charges=[charge], multiplicities=[spin + 1]
        ) as batch,
        NativeAO(
            atoms(coordinates), basis=basis_name, charge=charge, multiplicity=spin + 1
        ) as basis,
    ):
        batch.execute(strict=True, properties=("energy",))
        state = StationaryKsState.from_native(batch, basis)
        source = state._source
        try:

            def forbidden(*args: object, **kwargs: object) -> None:
                pytest.fail("admitted CPU Direct force re-entered Python integrals")

            integral_names = ("one_electron", "overlap_pulay", "coulomb")
            with monkeypatch.context() as patch:
                patch.setattr(stationary, "RangeExchangeExecutor", forbidden)
                patch.setattr(
                    stationary.StationaryGradientPlan, "integral_block", forbidden
                )
                result = stationary.complete_rks_gradient_diagnostic(
                    state,
                    basis,
                    cache=tmp_path,
                    execution="native",
                    max_host_bytes=256 << 20,
                )
                force, work = batch._public_dft_cpu_force(
                    0, tuple(Atom.from_value(atom) for atom in atoms(coordinates))
                )
            assert result.work["range_exchange_native_route"] == "prepared-cpu-direct"
            assert work["range_exchange_native_route"] == "prepared-cpu-direct"
            assert work["stationary_integral_derivative_route"] == "prepared-direct-cpu"
            assert result.work["stationary_native_integral_sources"] == integral_names
            assert "exact_exchange" not in result.components
            assert result.work["primitive_records"] == (
                result.work["range_exchange_primitive_records"] + 1
            )
            assert work["range_exchange_runtime_compilations"] == 0
            assert (
                work["direct_range_short_canonical_quartets"]
                == work["direct_range_long_canonical_quartets"]
                > 0
            )
            assert work["range_exchange_primitive_records"] > 0
            np.testing.assert_allclose(force, -result.gradient, atol=2e-10, rtol=0)

            omega, long_coefficient, beta = libxc.rsh_coeff("wb97m-v")
            coefficients = (long_coefficient + beta, long_coefficient)
            exchange_prefactor = -0.5 if spin else -0.25
            density = state.density
            total_density = density.sum(axis=0)
            weighted_density = state.weighted_density.sum(axis=0)

            def fixed_state_energies(geometry: np.ndarray) -> np.ndarray:
                """Hold D/W fixed and displace only independent libcint operators."""
                molecule = gto.M(
                    atom=atoms(geometry),
                    basis=basis_name,
                    charge=charge,
                    spin=spin,
                    unit="Bohr",
                )
                hcore = molecule.intor("int1e_kin") + molecule.intor("int1e_nuc")
                energies = [
                    np.sum(total_density * hcore),
                    -np.sum(weighted_density * molecule.intor("int1e_ovlp")),
                    0.5
                    * np.einsum(
                        "ab,cd,abcd->",
                        total_density,
                        total_density,
                        molecule.intor("int2e"),
                        optimize=True,
                    ),
                ]
                for operator, coefficient in zip(
                    (-omega, omega), coefficients, strict=True
                ):
                    with molecule.with_range_coulomb(operator):
                        integrals = molecule.intor("int2e")
                    energies.append(
                        exchange_prefactor
                        * coefficient
                        * np.einsum(
                            "sac,sbd,abcd->", density, density, integrals, optimize=True
                        )
                    )
                return np.asarray(energies)

            names = ("exchange_short_range", "exchange_long_range")
            expected_sources = np.empty((5, *coordinates.shape))
            for atom, axis in np.ndindex(coordinates.shape):
                displacement = np.zeros_like(coordinates)
                displacement[atom, axis] = 1e-4
                expected_sources[:, atom, axis] = (
                    fixed_state_energies(coordinates + displacement)
                    - fixed_state_energies(coordinates - displacement)
                ) / 2e-4
            for name, expected in zip(
                integral_names + names, expected_sources, strict=True
            ):
                assert np.linalg.norm(expected) > 1e-5
                np.testing.assert_allclose(
                    result.components[name],
                    expected,
                    atol=3e-9 if name in names else 2e-8,
                    rtol=0,
                )

            if basis_name == "sto-3g":
                with monkeypatch.context() as patch:
                    patch.setattr(
                        calc._library,
                        "generativeqc_ks_snapshot_cpu_direct_range_capacity_v1",
                        None,
                    )
                    fallback = stationary.complete_rks_gradient_diagnostic(
                        state,
                        basis,
                        cache=tmp_path,
                        execution="native",
                        max_host_bytes=256 << 20,
                    )
                assert "range_exchange_native_route" not in fallback.work
                assert (
                    fallback.work["stationary_integral_derivative_route"]
                    == "prepared-direct-cpu"
                )
                for name in names:
                    np.testing.assert_allclose(
                        result.components[name],
                        fallback.components[name],
                        atol=2e-11,
                        rtol=0,
                    )

            primary_budget = source.cpu_direct_integral_source_capacity()
            assert primary_budget is not None
            with pytest.raises(MemoryError):
                source.cpu_direct_integral_derivatives(
                    len(coordinates), primary_budget - 1
                )
            primary = source.cpu_direct_integral_derivatives(
                len(coordinates), primary_budget
            )
            assert primary is not None
            primary_values, primary_work = primary
            assert primary_work["direct_integral_omitted_exchange_bound"] == 0
            assert primary_work["direct_integral_ecp_residual_included"] == 0
            np.testing.assert_array_equal(primary_values[3], 0)
            np.testing.assert_array_equal(
                primary_values[:3],
                np.stack([result.components[name] for name in integral_names]),
            )

            budget = ct.c_uint64()
            assert quote(batch._batch, source._handle, ct.byref(budget)) == 0
            evaluate = (
                calc._library.generativeqc_ks_snapshot_cpu_direct_range_gradient_v1
            )
            values = np.full((2, *coordinates.shape), 19.0)
            receipt = (ct.c_uint64 * 7)(*[23] * 7)

            def raw(capacity: int) -> int:
                return evaluate(
                    batch._batch,
                    source._handle,
                    capacity,
                    values.ctypes.data_as(ct.POINTER(ct.c_double)),
                    values.size,
                    receipt,
                    len(receipt),
                )

            assert raw(budget.value - 1) == _native.STATUS_OUT_OF_MEMORY
            np.testing.assert_array_equal(values, 19.0)
            assert list(receipt) == [23] * len(receipt)
            assert raw(budget.value) == 0
            assert 0 < receipt[0] <= budget.value
            np.testing.assert_array_equal(
                values, np.stack([result.components[name] for name in names])
            )

            values.fill(31.0)
            receipt[:] = [37] * len(receipt)
            batch.execute(strict=True, properties=("energy",))
            assert raw(budget.value) == _native.STATUS_INVALID_ARGUMENT
            np.testing.assert_array_equal(values, 31.0)
            assert list(receipt) == [37] * len(receipt)
        finally:
            source.close()
