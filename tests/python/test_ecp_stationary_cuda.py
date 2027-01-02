"""Opt-in real-device ECP stationary gradients; independent CPU/PySCF oracles."""

from __future__ import annotations

import ctypes as ct
import os
import typing
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from generativeqc import Calculator, KsOptions, _native
from generativeqc._dft_gradient import StationaryDerivativeContract, StationaryKsState
from generativeqc._stationary_cuda import complete_rks_cuda_gradient_diagnostic
from generativeqc_compiler.dft import NativeAO
from test_dft_complete_cuda import no_cpu_derivatives
from test_ecp import fixture
from test_ecp_stationary_cpu import GRID, reference

pytestmark = pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_ECP_CUDA_TEST") != "1",
    reason="explicit real-device ECP gate",
)


@pytest.fixture(scope="module")
def compiler() -> typing.Any:
    from generative_compiler.common.cuda_adapter import CudaCompilerAdapter
    from generative_compiler.common.cuda_target import cuda_target_info

    # The caller selects an allocated GPU and its actual target explicitly.
    return CudaCompilerAdapter(
        Path(os.environ["CUDACXX"]),
        cuda_target_info(os.environ["GENERATIVEQC_ECP_CUDA_TARGET"]),
        compile_timeout=600,
    )


def diagnostic(
    state: typing.Any, basis: typing.Any, compiler: typing.Any, **kwargs: typing.Any
) -> typing.Any:
    with no_cpu_derivatives():
        return complete_rks_cuda_gradient_diagnostic(
            state,
            basis,
            compiler=compiler,
            cache=os.environ.get(
                "GENERATIVEQC_STATIONARY_CACHE", ".cache/ecp-stationary-cuda"
            ),
            tile_points=137,
            primitive_tile=29,
            integral_terms=17,
            **kwargs,
        )


def test_cuda_compact_ecp_gradient_contracts_both_occupied_spins() -> None:
    """An ordered CPU contraction detects a dropped beta in either source."""
    from generativeqc.ecp import ecp_integrals

    atoms, record, _ = fixture(spin=1, representation="cartesian")
    # Neutral NaH2 has three valence electrons with the ten-electron Na core.
    # Break the spatial symmetry so the beta force cannot vanish by design.
    atoms = [*atoms, ("H", (2.98, -0.62, 0.91))]
    calc = Calculator(
        basis=record,
        method="pbe-uks",
        device="cuda",
        ks_options=KsOptions(grid=GRID),
        max_iterations=150,
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    )
    with (
        calc.prepare_batch([atoms], multiplicities=[2]) as batch,
        NativeAO(atoms, basis=record, multiplicity=2) as basis,
    ):
        batch.execute(strict=True, properties=("energy",))
        state = StationaryKsState.from_native(batch, basis)
        source = state._source
        np.testing.assert_allclose(state.occupations.sum(axis=1), [2, 1])
        density = state.density
        assert np.linalg.norm(density[0] - density[1]) > 1e-3

        capacity = source.cuda_ecp_gradient_capacity()
        assert capacity is not None
        compact = source.cuda_ecp_gradient(capacity[0])
        oracle = ecp_integrals(
            atoms, record, multiplicity=2, radial_points=224, polar_points=44
        )
        ordered = np.stack((oracle.local_derivative, oracle.nonlocal_derivative))
        total = np.einsum("sij,pcdij->pcd", density, ordered)
        alpha_only = np.einsum("ij,pcdij->pcd", density[0], ordered)

        tolerance = 3e-9
        assert np.all(np.max(np.abs(total - alpha_only), axis=(1, 2)) > 100 * tolerance)
        np.testing.assert_allclose(compact, total, atol=tolerance, rtol=0)


@pytest.mark.parametrize("method", ["lda-rks", "pbe-rks", "lda-uks", "pbe-uks"])
def test_ecp_complete_cuda_gradient_analytic_fd_and_live_owner(
    method: typing.Any,
    record_property: typing.Any,
    compiler: typing.Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spin = int(method.endswith("uks"))
    atoms, record, mol = fixture(spin=spin, representation="cartesian")
    calc = Calculator(
        basis=record,
        method=method,
        device="cuda",
        ks_options=KsOptions(grid=GRID),
        max_iterations=150,
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    )
    with (
        calc.prepare_batch([atoms], charges=[spin], multiplicities=[spin + 1]) as batch,
        NativeAO(
            atoms,
            basis=record,
            charge=spin,
            multiplicity=spin + 1,
        ) as basis,
    ):
        energy = batch.execute(strict=True, properties=("energy",)).items[0].energy
        state = StationaryKsState.from_native(batch, basis)
        assert state._source.metadata[0] == 5
        assert state._source.ecp_cores == (10, 0)
        assert state._source.hamiltonian == "scalar-semilocal-ecp"
        assert state.occupations.sum() == 2 - spin
        source = state._source
        capacity = source.cuda_ecp_gradient_capacity()
        assert capacity is not None

        def forbidden() -> typing.NoReturn:
            pytest.fail("compact CUDA ECP route materialized the AO derivatives")

        with monkeypatch.context() as patch:
            patch.setattr(type(source), "ecp_derivatives", lambda self: forbidden())
            result = diagnostic(state, basis, compiler)
        assert result.execution.startswith("cuda-nine-source/")
        assert len(result.components) == 9
        assert result.work["ecp_derivative_export_bytes"] == 0
        assert result.work["ecp_compact_export_bytes"] == 48 * basis.natom
        assert result.work["ecp_provider_workspace_bound"] == capacity[0]
        evaluate = source._library.generativeqc_ks_snapshot_cuda_ecp_gradient_v1
        sentinel = np.full((2, basis.natom, 3), 51.0)

        def submit(limit: int) -> int:
            return evaluate(
                batch._batch,
                source._handle,
                sentinel.ctypes.data_as(ct.POINTER(ct.c_double)),
                sentinel.size,
                limit,
            )

        assert submit(capacity[0] - 1) == _native.STATUS_OUT_OF_MEMORY
        np.testing.assert_array_equal(sentinel, 51.0)
        assert (
            result.work["additional_device_peak_bound"]
            <= result.work["additional_device_budget"]
        )
        from generativeqc.ecp import ecp_integrals

        oracle = ecp_integrals(
            atoms,
            record,
            charge=spin,
            multiplicity=spin + 1,
            radial_points=224,
            polar_points=44,
        )
        raw = state._source.ecp_derivatives()
        np.testing.assert_allclose(raw[0], oracle.local_derivative, atol=2e-9, rtol=0)
        np.testing.assert_allclose(
            raw[1], oracle.nonlocal_derivative, atol=2e-9, rtol=0
        )
        individual = np.einsum(
            "sij,pcdij->pcd",
            state.density,
            np.stack((oracle.local_derivative, oracle.nonlocal_derivative)),
        )
        np.testing.assert_allclose(
            np.stack(
                (result.components["ecp_local"], result.components["ecp_nonlocal"])
            ),
            individual,
            atol=3e-9,
            rtol=0,
        )
        expected_energy, expected = reference(mol, state, method)
        assert abs(energy - expected_energy) < 2e-8
        np.testing.assert_allclose(result.gradient, expected, atol=1e-7, rtol=0)
        np.testing.assert_allclose(result.gradient.sum(axis=0), 0, atol=1e-9, rtol=0)
        ecp = result.components["ecp_local"] + result.components["ecp_nonlocal"]
        assert np.max(np.abs(ecp)) > 1e-3
        assert np.max(np.abs(result.gradient - ecp - expected)) > 1e-3
        # Effective ionic charges are +1/+1, not bare Na(+11)/H(+1).
        delta = mol.atom_coord(0) - mol.atom_coord(1)
        np.testing.assert_allclose(
            result.components["nuclear"][0],
            -delta / np.linalg.norm(delta) ** 3,
            atol=1e-13,
        )
        record_property("work", dict(result.work))
        record_property(
            "analytic_max_error", float(np.max(np.abs(result.gradient - expected)))
        )
        direction = np.array([[0.2, -0.13, 0.07], [-0.11, 0.08, 0.19]])
        projection = float(np.sum(result.gradient * direction))
        estimates = []
        for step in (1e-3, 3e-4, 1e-4):
            energies = []
            for sign in (1, -1):
                moved = [
                    (a, np.asarray(r) + sign * step * d)
                    for (a, r), d in zip(atoms, direction, strict=True)
                ]
                energies.append(
                    calc.singlepoint(
                        moved,
                        charge=spin,
                        multiplicity=spin + 1,
                        properties=("energy",),
                    ).energy
                )
            estimates.append((energies[0] - energies[1]) / (2 * step))
        np.testing.assert_allclose(estimates[-2:], projection, atol=2e-7, rtol=0)
        record_property("fd_errors", [abs(x - projection) for x in estimates])
        with pytest.raises(ValueError, match="identity"):
            forged = replace(
                state, identity=replace(state.identity, model_identity="all-electron")
            )
            StationaryDerivativeContract(forged.identity).validate(forged)
        # A fresh ECP owner must never authorize the old derivative proof.
        batch.execute(strict=True, properties=("energy",))
        assert submit(capacity[0]) == _native.STATUS_INVALID_ARGUMENT
        np.testing.assert_array_equal(sentinel, 51.0)
        with pytest.raises(ValueError, match="stale"):
            state._source.ecp_derivatives()
        current = StationaryKsState.from_native(batch, basis)
        assert current.identity.solve_epoch > state.identity.solve_epoch
        assert current._source.ecp_terms == state._source.ecp_terms
        replay = diagnostic(current, basis, compiler)
        np.testing.assert_allclose(replay.gradient, result.gradient, atol=1e-9, rtol=0)


@pytest.mark.parametrize("spin", [0, 1])
def test_cuda_ecp_grid_uses_live_density_with_fallback_integrals(
    spin: int, compiler: typing.Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the grid density lease while the integral fallback is in use."""
    from generativeqc_compiler.dft.cuda import CudaGrid

    atoms, record, _ = fixture(spin=spin, representation="cartesian")
    calc = Calculator(
        basis=record,
        method="pbe-uks" if spin else "pbe-rks",
        device="cuda",
        ks_options=KsOptions(grid=GRID),
        max_iterations=150,
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    )
    with (
        calc.prepare_batch([atoms], charges=[spin], multiplicities=[spin + 1]) as batch,
        NativeAO(atoms, basis=record, charge=spin, multiplicity=spin + 1) as basis,
    ):
        batch.execute(strict=True, properties=("energy",))
        state = StationaryKsState.from_native(batch, basis)

        def forbid_upload(*args: typing.Any) -> typing.NoReturn:
            pytest.fail("selected resident AO-grid density retried through the host")

        monkeypatch.setattr(
            type(state._source),
            "has_cuda_ecp_integral_complement",
            False,
            raising=False,
        )
        with monkeypatch.context() as patch:
            patch.setattr(CudaGrid, "set_density", forbid_upload)
            resident = diagnostic(state, basis, compiler)

            def reject_binding(*args: typing.Any, **kwargs: typing.Any) -> None:
                raise RuntimeError("injected resident AO-grid density failure")

            patch.setattr(CudaGrid, "set_density_device", reject_binding)
            with pytest.raises(RuntimeError, match="injected resident AO-grid"):
                diagnostic(state, basis, compiler)

        with monkeypatch.context() as patch:
            patch.setattr(
                type(state._source), "cuda_resident_density", lambda self: None
            )
            host = diagnostic(state, basis, compiler)

        assert (
            resident.work["stationary_integral_derivative_route"] == "bounded-ao-task"
        )
        assert resident.work["grid_density_source"] == "exact-final-scf-device-binding"
        assert resident.work["grid_density_h2d_bytes"] == 0
        assert host.work["grid_density_source"] == "host-snapshot-density"
        assert host.work["grid_density_h2d_bytes"] == state.density.nbytes
        assert resident.work["stationary_state_dw_upload_bytes"] == (
            state.density.nbytes + state.weighted_density.nbytes
        )
        np.testing.assert_allclose(resident.gradient, host.gradient, atol=2e-11, rtol=0)


def test_cuda_same_core_count_different_ecp_is_bound_to_actual_energy_owner() -> None:
    import json

    atoms, record, _ = fixture(representation="cartesian")
    changed = []
    for element in record.elements:
        changed_element = element
        if element.ecp_core_electrons:
            potentials = json.loads(element.ecp_data)
            potentials[0]["coefficients"][0][0] = str(
                float(potentials[0]["coefficients"][0][0]) * 1.01
            )
            changed_element = replace(element, ecp_data=json.dumps(potentials))
        changed.append(changed_element)
    other_record = replace(record, elements=tuple(changed))
    options = {
        "method": "lda-rks",
        "device": "cuda",
        "ks_options": KsOptions(grid=GRID),
        "energy_tolerance": 1e-12,
        "density_tolerance": 1e-10,
    }
    with (
        Calculator(basis=record, **options).prepare_batch([atoms]) as batch,
        Calculator(basis=other_record, **options).prepare_batch([atoms]) as other,
        NativeAO(atoms, basis=record) as basis,
    ):
        batch.execute(strict=True, properties=("energy",))
        other.execute(strict=True, properties=("energy",))
        state = StationaryKsState.from_native(batch, basis)
        changed_state = StationaryKsState.from_native(other, basis)
        assert state.identity.basis_identity == changed_state.identity.basis_identity
        assert state._source.ecp_cores == changed_state._source.ecp_cores
        assert state._source.ecp_terms != changed_state._source.ecp_terms
        assert (
            np.max(
                np.abs(
                    state._source.ecp_derivatives()
                    - changed_state._source.ecp_derivatives()
                )
            )
            > 1e-6
        )
        with pytest.raises(ValueError, match="identity"):
            StationaryDerivativeContract(state.identity).validate(
                replace(state, _source=changed_state._source)
            )
    with pytest.raises(RuntimeError, match="closed"):
        state._source.ecp_derivatives()


@pytest.mark.parametrize("d_shell", [False, True])
def test_cuda_ecp_native_ao_pages_preserve_descriptor_reduction(
    d_shell: bool, compiler: typing.Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compare the two bounded AO packers without a higher-level integral owner."""
    from generativeqc._stationary_cuda_sources import _CudaSources

    representation = "spherical" if d_shell else "cartesian"
    atoms, record, mol = fixture(
        representation=representation,
        d_shell=d_shell,
        compact_d_oracle=d_shell,
    )
    method = "pbe-rks"
    calc = Calculator(
        basis=record,
        method=method,
        device="cuda",
        ks_options=KsOptions(grid=GRID),
        max_iterations=150,
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    )
    with (
        calc.prepare_batch([atoms]) as batch,
        NativeAO(atoms, basis=record, representation=representation) as basis,
    ):
        batch.execute(strict=True, properties=("energy",))
        state = StationaryKsState.from_native(batch, basis)

        def forbid_python(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
            pytest.fail("selected native fallback re-entered Python AO packing")

        monkeypatch.setattr(
            type(state._source),
            "has_cuda_ecp_integral_complement",
            False,
            raising=False,
        )
        with monkeypatch.context() as patch:
            patch.delenv("GENERATIVEQC_STATIONARY_COMPONENT_PACKING", raising=False)
            patch.setattr(_CudaSources, "integral_page", forbid_python)
            native = diagnostic(state, basis, compiler)

            def fail(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
                raise RuntimeError("injected native ordered AO failure")

            patch.setattr(_CudaSources, "ordered_ao_tasks", fail)
            with pytest.raises(
                RuntimeError, match="injected native ordered AO failure"
            ):
                diagnostic(state, basis, compiler)

        with monkeypatch.context() as patch:
            patch.setenv("GENERATIVEQC_STATIONARY_COMPONENT_PACKING", "bulk")
            legacy = diagnostic(state, basis, compiler)

        native_sources = native.work["stationary_task_executor"]["sources"]
        assert native_sources and all(
            source["submit_owner"] == "native-ordered-ao" for source in native_sources
        )
        assert (
            tuple(
                {key: value for key, value in source.items() if key != "submit_owner"}
                for source in native_sources
            )
            == legacy.work["stationary_task_executor"]["sources"]
        )
        for key in (
            "primitive_records",
            "primitive_pages",
            "primitive_page_peak_records",
        ):
            assert native.work[key] == legacy.work[key]
        for name, component in legacy.components.items():
            np.testing.assert_allclose(
                native.components[name], component, atol=2e-11, rtol=0
            )
        _, expected = reference(mol, state, method)
        np.testing.assert_allclose(native.gradient, expected, atol=1e-7, rtol=0)


def test_cuda_ecp_admission_failure_recovery_and_legacy_guard(
    compiler: typing.Any, monkeypatch: typing.Any
) -> None:
    from generativeqc._ks_snapshot import NativeKsSnapshot

    atoms, record, _ = fixture(representation="cartesian")
    calc = Calculator(
        basis=record,
        method="pbe-rks",
        device="cuda",
        ks_options=KsOptions(grid=GRID),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    )
    with calc.prepare_batch([atoms]) as batch, NativeAO(atoms, basis=record) as basis:
        batch.execute(strict=True, properties=("energy",))
        state = StationaryKsState.from_native(batch, basis)
        largest_quartet = max(len(shell.primitives) for shell in basis.shells) ** 4
        assert largest_quartet > 1

        def forbidden(*args: typing.Any) -> None:
            pytest.fail("budget rejection occurred after ECP execution")

        with monkeypatch.context() as patch:
            patch.setattr(NativeKsSnapshot, "ecp_derivatives", forbidden)
            patch.setattr(NativeKsSnapshot, "cuda_ecp_gradient", forbidden)
            for kwargs in (
                {"max_device_bytes": 1},
                {"max_host_bytes": 1},
                {"max_ecp_pair_samples": 1},
            ):
                with pytest.raises(ValueError, match="budget"):
                    diagnostic(state, basis, compiler, **kwargs)
            with pytest.raises(ValueError, match="descriptor exceeds primitive page"):
                diagnostic(
                    state, basis, compiler, max_primitive_records=largest_quartet - 1
                )
            with pytest.raises(ValueError, match="max_primitive_records"):
                diagnostic(state, basis, compiler, max_primitive_records=0)

        def nonfinite(source: typing.Any, limit: int) -> typing.Any:
            result = np.zeros((2, basis.natom, 3))
            result[0, 0, 0] = np.nan
            return result

        with monkeypatch.context() as patch:
            patch.setattr(NativeKsSnapshot, "ecp_derivatives", forbidden)
            patch.setattr(NativeKsSnapshot, "cuda_ecp_gradient", nonfinite)
            with pytest.raises(RuntimeError, match="invalid compact CUDA ECP gradient"):
                diagnostic(state, basis, compiler)
        # A selected provider may not fall back after a failure.
        result = diagnostic(
            state, basis, compiler, max_primitive_records=largest_quartet
        )
        assert np.isfinite(result.gradient).all()
        with monkeypatch.context() as patch:
            patch.setattr(
                NativeKsSnapshot, "cuda_ecp_gradient_capacity", lambda self: None
            )
            patch.setattr(NativeKsSnapshot, "cuda_ecp_gradient", forbidden)
            fallback = diagnostic(state, basis, compiler)
        assert fallback.work["ecp_derivative_export_bytes"] > 0
        assert fallback.work["ecp_compact_export_bytes"] == 0
        np.testing.assert_allclose(
            fallback.gradient, result.gradient, atol=2e-11, rtol=0
        )

        # Host admission includes the selected provider before ECP execution.
        with monkeypatch.context() as patch:
            patch.setattr(NativeKsSnapshot, "cuda_ecp_gradient", forbidden)
            with pytest.raises(ValueError, match="ECP.*budget"):
                diagnostic(
                    state,
                    basis,
                    compiler,
                    max_host_bytes=result.work["additional_host_numeric_bound"] - 1,
                )
        # The exact declared work boundary is admitted; one sample less is not.
        samples = result.work["ecp_quadrature_pair_samples"]
        with monkeypatch.context() as patch:
            patch.setattr(NativeKsSnapshot, "cuda_ecp_gradient", forbidden)
            with pytest.raises(ValueError, match="ECP.*work budget"):
                diagnostic(state, basis, compiler, max_ecp_pair_samples=samples - 1)
            for invalid in (0, -1, True, 1.5):
                with pytest.raises(ValueError, match="max_ecp_pair_samples"):
                    diagnostic(state, basis, compiler, max_ecp_pair_samples=invalid)
        boundary = diagnostic(state, basis, compiler, max_ecp_pair_samples=samples)
        np.testing.assert_allclose(
            boundary.gradient, result.gradient, atol=1e-12, rtol=0
        )
        # Old CUDA wire has no ECP records: preserve its fail-closed guard.
        source = state._source
        metadata, cores, hamiltonian = (
            source.metadata,
            source.ecp_cores,
            source.hamiltonian,
        )
        try:
            object.__setattr__(source, "metadata", (3, *metadata[1:]))
            object.__setattr__(source, "ecp_cores", (0, 0))
            object.__setattr__(source, "hamiltonian", "unbound")
            with pytest.raises(NotImplementedError, match="bound ECP"):
                diagnostic(state, basis, compiler)
        finally:
            object.__setattr__(source, "metadata", metadata)
            object.__setattr__(source, "ecp_cores", cores)
            object.__setattr__(source, "hamiltonian", hamiltonian)


@pytest.mark.parametrize("method", ["lda-rks", "pbe-rks", "pbe-uks"])
def test_cuda_ecp_native_resident_windows_match_per_tile(
    method: str, compiler: typing.Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from generativeqc._stationary_cuda_sources import _CudaSources
    from generativeqc_compiler.dft.cuda import CudaGrid

    spin = int(method.endswith("uks"))
    atoms, record, mol = fixture(spin=spin, representation="cartesian")
    calc = Calculator(
        basis=record,
        method=method,
        device="cuda",
        ks_options=KsOptions(grid=GRID),
        max_iterations=150,
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    )
    with (
        calc.prepare_batch([atoms], charges=[spin], multiplicities=[spin + 1]) as batch,
        NativeAO(atoms, basis=record, charge=spin, multiplicity=spin + 1) as basis,
    ):
        batch.execute(strict=True, properties=("energy",))
        state = StationaryKsState.from_native(batch, basis)

        def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
            pytest.fail("selected native window returned to Python tile submission")

        with monkeypatch.context() as patch:
            patch.setattr(CudaGrid, "feature_task_device_points", forbidden)
            native = diagnostic(state, basis, compiler, max_pending_grid_tiles=2)

            def reject(*args: typing.Any, **kwargs: typing.Any) -> None:
                raise RuntimeError("injected resident window failure")

            patch.setattr(_CudaSources, "geometry_resident_grid_chunk", reject)
            with pytest.raises(RuntimeError, match="injected resident window failure"):
                diagnostic(state, basis, compiler, max_pending_grid_tiles=2)
        with monkeypatch.context() as patch:
            patch.setattr(_CudaSources, "supports_resident_grid_chunk", False)
            fallback = diagnostic(state, basis, compiler, max_pending_grid_tiles=2)

        assert native.work["grid_tile_submit_owner"] == "native-resident-window"
        assert fallback.work["grid_tile_submit_owner"] == "python-per-tile"
        work = native.work["grid_work_plan"]
        assert work == fallback.work["grid_work_plan"]
        assert work["chunk_count"] > 1
        assert work["grid_points"] % work["tile_points"]
        assert native.work["geometry_batches"] == fallback.work["geometry_batches"]
        assert native.work["borrowed_grid_streams"]
        for name, component in fallback.components.items():
            np.testing.assert_allclose(
                native.components[name], component, atol=2e-11, rtol=0
            )
        _, expected = reference(mol, state, method)
        np.testing.assert_allclose(native.gradient, expected, atol=1e-7, rtol=0)


@pytest.mark.parametrize(
    ("method", "producer"),
    [
        ("pbe-rks", "pre-ao-envelope-native-csr"),
        ("pbe-uks", "exact-jets-native-bitmask"),
    ],
)
def test_cuda_ecp_native_indexed_windows_preserve_components_and_work(
    method: typing.Any,
    producer: str,
    compiler: typing.Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from generativeqc._resident_ao_maps import ResidentDeviceAoMapOwner
    from generativeqc._stationary_cuda_sources import _CudaSources

    spin = int(method.endswith("uks"))
    atoms, record, mol = fixture(spin=spin, representation="cartesian")
    calc = Calculator(
        basis=record,
        method=method,
        device="cuda",
        ks_options=KsOptions(grid=GRID),
        max_iterations=150,
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    )
    options = {
        "max_pending_grid_tiles": 2,
        "resident_ao_cutoff": 1e-10,
        "resident_ao_cache_bytes": 2**21,
        "resident_ao_producer": producer,
    }
    with (
        calc.prepare_batch([atoms], charges=[spin], multiplicities=[spin + 1]) as batch,
        NativeAO(atoms, basis=record, charge=spin, multiplicity=spin + 1) as basis,
    ):
        batch.execute(strict=True, properties=("energy",))
        state = StationaryKsState.from_native(batch, basis)

        def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
            pytest.fail(
                "admitted indexed window unexpectedly used Python tile submission"
            )

        with monkeypatch.context() as patch:
            patch.setattr(ResidentDeviceAoMapOwner, "feature_task", forbidden)
            native = diagnostic(state, basis, compiler, **options)

            def fail(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
                raise RuntimeError("injected indexed window execution failure")

            patch.setattr(_CudaSources, "geometry_resident_grid_chunk", fail)
            with pytest.raises(RuntimeError, match="indexed window execution failure"):
                diagnostic(state, basis, compiler, **options)

        with monkeypatch.context() as patch:
            patch.setattr(_CudaSources, "supports_resident_indexed_grid_chunk", False)
            fallback = diagnostic(state, basis, compiler, **options)

        assert native.work["grid_tile_submit_owner"] == "native-resident-indexed-window"
        assert fallback.work["grid_tile_submit_owner"] == "python-per-tile"
        plan = native.work["grid_work_plan"]
        assert plan == fallback.work["grid_work_plan"]
        assert plan["chunk_count"] > 1 and plan["grid_points"] % plan["tile_points"]
        assert native.work["geometry_batches"] == fallback.work["geometry_batches"]
        native_work = dict(native.work["resident_ao_selection"]["work"])
        fallback_work = dict(fallback.work["resident_ao_selection"]["work"])
        native_work.pop("discovery_seconds")
        fallback_work.pop("discovery_seconds")
        assert native_work == fallback_work
        assert (
            native_work["native_csr_ready"]
            and native_work["host_ao_label_lookups"] == 0
        )
        for name, component in fallback.components.items():
            np.testing.assert_allclose(
                native.components[name], component, atol=2e-11, rtol=0
            )
        _, expected = reference(mol, state, method)
        np.testing.assert_allclose(native.gradient, expected, atol=1e-7, rtol=0)

        if not spin:
            declined = diagnostic(
                state, basis, compiler, resident_ao_max_active_fraction=1e-12, **options
            )
            assert declined.work["grid_tile_submit_owner"] == "python-per-tile"
            declined_work = declined.work["resident_ao_selection"]["work"]
            assert declined_work["occupancy_declined"]
            assert declined_work["dense_occupancy_tiles"] == declined_work["tile_count"]
            np.testing.assert_allclose(declined.gradient, expected, atol=1e-7, rtol=0)


@pytest.mark.parametrize("method", ["lda-rks", "pbe-rks", "lda-uks", "pbe-uks"])
def test_all_electron_cuda_v3_regression(
    method: typing.Any, compiler: typing.Any
) -> None:
    from test_dft_complete_cpu import (
        ATOMS,
        independent_gradient,
        independent_uks_gradient,
    )

    spin = int(method.endswith("uks"))
    calc = Calculator(
        method=method,
        device="cuda",
        ks_options=KsOptions(grid=GRID),
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        max_iterations=200,
    )
    with (
        calc.prepare_batch([ATOMS], charges=[spin], multiplicities=[spin + 1]) as batch,
        NativeAO(ATOMS, charge=spin, multiplicity=spin + 1) as basis,
    ):
        batch.execute(strict=True, properties=("energy",))
        state = StationaryKsState.from_native(batch, basis)
        assert state._source.metadata[0] == 3
        result = diagnostic(state, basis, compiler, max_ecp_pair_samples=1)
        assert result.work["ecp_quadrature_pair_samples"] == 0
        oracle = (independent_uks_gradient if spin else independent_gradient)(
            basis, state, method
        )
        np.testing.assert_allclose(result.gradient, oracle[1], atol=1e-7, rtol=0)
        assert result.execution.startswith("cuda-seven-source/")


@pytest.mark.parametrize("spin", [0, 1])
def test_cuda_ecp_prepared_integral_complement_keeps_separate_rows(
    spin: int, compiler: typing.Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The native complement replaces only the old AO integral source work."""
    atoms, record, mol = fixture(spin=spin, representation="cartesian")
    method = "pbe-uks" if spin else "pbe-rks"
    calc = Calculator(
        basis=record,
        method=method,
        device="cuda",
        ks_options=KsOptions(grid=GRID),
        max_iterations=150,
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    )
    with (
        calc.prepare_batch([atoms], charges=[spin], multiplicities=[spin + 1]) as batch,
        NativeAO(atoms, basis=record, charge=spin, multiplicity=spin + 1) as basis,
    ):
        batch.execute(strict=True, properties=("energy",))
        state = StationaryKsState.from_native(batch, basis)
        source = state._source
        assert source.has_cuda_ecp_integral_complement
        assert (
            source.cuda_integral_derivatives(
                basis.natom, 64 << 20, range_exchange=False
            )
            is None
        )

        with monkeypatch.context() as patch:
            patch.setattr(type(source), "has_cuda_ecp_integral_complement", False)
            fallback = diagnostic(state, basis, compiler)
        original = type(source).cuda_integral_derivatives

        def forbidden(*args: typing.Any, **kwargs: typing.Any) -> typing.NoReturn:
            pytest.fail(
                "insufficient host capacity selected the optional ECP complement"
            )

        with monkeypatch.context() as patch:
            patch.setattr(type(source), "cuda_integral_derivatives", forbidden)
            tight = diagnostic(
                state,
                basis,
                compiler,
                max_host_bytes=fallback.work["additional_host_numeric_bound"],
            )
        assert tight.work["stationary_integral_derivative_route"] == "bounded-ao-task"

        def injected(
            self: typing.Any, *args: typing.Any, **kwargs: typing.Any
        ) -> typing.Any:
            if kwargs.get("separate_ecp"):
                raise RuntimeError("injected ECP complement failure")
            return original(self, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(type(source), "cuda_integral_derivatives", injected)
            with pytest.raises(RuntimeError, match="injected ECP complement"):
                diagnostic(state, basis, compiler)
        native = diagnostic(state, basis, compiler)
        assert native.work["stationary_integral_derivative_route"] == (
            "prepared-native-ecp-complement"
        )
        assert native.work["stationary_task_executor"]["sources"] == ()
        assert native.work["stationary_state_dw_upload_bytes"] == 0
        assert native.components.keys() == fallback.components.keys()
        for name, component in fallback.components.items():
            np.testing.assert_allclose(
                native.components[name], component, atol=2e-9, rtol=0
            )
        _, expected = reference(mol, state, method)
        np.testing.assert_allclose(native.gradient, expected, atol=1e-7, rtol=0)
