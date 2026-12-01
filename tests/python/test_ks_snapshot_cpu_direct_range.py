"""Direct CPU SR/LR snapshot gradients against separate libcint oracles."""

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
                pytest.fail(
                    "admitted Direct range force re-entered the Python recurrence"
                )

            with monkeypatch.context() as patch:
                patch.setattr(stationary, "RangeExchangeExecutor", forbidden)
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

            def exchange(
                geometry: np.ndarray, operator: float, coefficient: float
            ) -> float:
                molecule = gto.M(
                    atom=atoms(geometry),
                    basis=basis_name,
                    charge=charge,
                    spin=spin,
                    unit="Bohr",
                )
                with molecule.with_range_coulomb(operator):
                    integrals = molecule.intor("int2e")
                return (
                    exchange_prefactor
                    * coefficient
                    * float(
                        np.einsum(
                            "sac,sbd,abcd->", density, density, integrals, optimize=True
                        )
                    )
                )

            names = ("exchange_short_range", "exchange_long_range")
            for name, operator, coefficient in zip(
                names, (-omega, omega), coefficients, strict=True
            ):
                expected = np.empty_like(coordinates)
                for index in np.ndindex(coordinates.shape):
                    displacement = np.zeros_like(coordinates)
                    displacement[index] = 1e-4
                    expected[index] = (
                        exchange(coordinates + displacement, operator, coefficient)
                        - exchange(coordinates - displacement, operator, coefficient)
                    ) / 2e-4
                assert np.linalg.norm(expected) > 1e-5
                np.testing.assert_allclose(
                    result.components[name], expected, atol=3e-9, rtol=0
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
                for name in names:
                    np.testing.assert_allclose(
                        result.components[name],
                        fallback.components[name],
                        atol=2e-11,
                        rtol=0,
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
