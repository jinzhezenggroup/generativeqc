"""Complete bounded CPU ECP public forces, independent references and replay."""

from __future__ import annotations

import hashlib
import json
import os
import typing
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest
from generativeqc import Calculator, KsOptions, ResourceBudget, _native
from generativeqc._dft_gradient import StationaryKsState
from generativeqc_compiler.dft import NativeAO
from generativeqc_compiler.method import MethodSpec, resolve_method
from test_ecp import fixture
from test_ecp_stationary_cpu import GRID, reference


@pytest.fixture(autouse=True)
def retain_endpoint_evidence(request: typing.Any) -> typing.Iterator[None]:
    """Retain timings/errors/work even when CI does not request JUnit XML."""
    yield
    path = Path(".artifacts/spd-cpu")
    path.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(request.node.nodeid.encode()).hexdigest()[:16]
    (path / f"{key}.json").write_text(
        json.dumps(
            {
                "test": request.node.nodeid,
                "measurements": dict(request.node.user_properties),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def calculator(
    record: typing.Any, method: typing.Any = "pbe-rks", **kwargs: typing.Any
) -> typing.Any:
    return Calculator(
        basis=record,
        method=method,
        device="cpu",
        ks_options=KsOptions(grid=GRID),
        max_iterations=150,
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        **kwargs,
    )


@pytest.mark.parametrize("method", ["lda-rks", "pbe-rks", "lda-uks", "pbe-uks"])
@pytest.mark.parametrize("representation", ["cartesian", "spherical"])
def test_public_ecp_force_analytic_and_reconverged_fd(
    method: typing.Any,
    representation: typing.Any,
    record_property: typing.Any,
    tmp_path: typing.Any,
    d_shell: bool = False,
    f_shell: bool = False,
) -> None:
    spin = int(method.endswith("uks"))
    atoms, record, mol = fixture(
        spin=spin,
        representation=representation,
        d_shell=d_shell,
        f_shell=f_shell,
        f_on_h=f_shell,
        compact_f_oracle=f_shell,
    )
    charge, multiplicity = mol.charge, mol.spin + 1
    # Exercise serialized spherical ECP data through the real public endpoint.
    public_basis = record
    if representation == "spherical":
        path = tmp_path / "spherical-ecp.json"
        record.write(path)
        public_basis = path
    calc = calculator(public_basis, method)
    started = perf_counter()
    result = calc.singlepoint(atoms, charge=charge, multiplicity=multiplicity)
    record_property("complete_endpoint_seconds", perf_counter() - started)
    assert result.executed_backend == "cpu_reference"
    assert result.converged and np.isfinite(result.forces).all()
    with (
        calc.prepare_batch(
            [atoms], charges=[charge], multiplicities=[multiplicity]
        ) as batch,
        NativeAO(
            atoms,
            basis=record,
            representation=representation,
            charge=charge,
            multiplicity=multiplicity,
        ) as basis,
    ):
        energy = batch.execute(strict=True, properties=("energy",)).items[0]
        assert energy.forces is None
        if f_shell:
            replay = batch.execute(strict=True).items[0]
            np.testing.assert_allclose(replay.forces, result.forces, atol=2e-9, rtol=0)
        state = StationaryKsState.from_native(batch, basis)
        try:
            expected_energy, gradient, independent = reference(
                mol, state, method, return_mean_field=True
            )
            if f_shell:
                density = np.asarray(independent.make_rdm1())
                if density.ndim == 2:
                    density = density[None]
                if representation == "cartesian":
                    scale = np.sqrt(np.diag(independent.get_ovlp()))
                    density = density * scale[:, None] * scale[None, :]
                np.testing.assert_allclose(state.density, density, atol=2e-8, rtol=0)
                assert (
                    np.linalg.norm(
                        independent.get_grad(independent.mo_coeff, independent.mo_occ)
                    )
                    < 2e-9
                )
        finally:
            state._source.close()
    assert abs(result.energy - expected_energy) < 2e-8
    np.testing.assert_allclose(result.forces, -gradient, atol=1e-7, rtol=0)
    np.testing.assert_allclose(result.forces.sum(axis=0), 0, atol=1e-9, rtol=0)
    record_property(
        "analytic_max_error", float(np.max(np.abs(result.forces + gradient)))
    )
    direction = np.array([[0.2, -0.13, 0.07], [-0.11, 0.08, 0.19]])
    projection = float(np.sum(result.forces * direction))
    errors = []
    for step in (3e-4, 1e-4):
        energies = []
        for sign in (1, -1):
            moved = [
                (a, np.asarray(r) + sign * step * d)
                for (a, r), d in zip(atoms, direction, strict=True)
            ]
            energies.append(
                calc.singlepoint(
                    moved,
                    charge=charge,
                    multiplicity=multiplicity,
                    properties=("energy",),
                ).energy
            )
        errors.append(abs(-(energies[0] - energies[1]) / (2 * step) - projection))
    assert max(errors) < 2e-7
    record_property("fd_errors", errors)
    if representation == "spherical" and not (d_shell or f_shell):
        # s/p real spherical and Cartesian spaces are equivalent, but public
        # normalized AO ordering/representation identities remain distinct.
        from dataclasses import replace

        cartesian = calculator(replace(record, representation="cartesian"), method)
        other = cartesian.singlepoint(atoms, charge=charge, multiplicity=multiplicity)
        assert abs(result.energy - other.energy) < 2e-9
        np.testing.assert_allclose(result.forces, other.forces, atol=1e-9, rtol=0)
        record_property(
            "representation_force_error",
            float(np.max(np.abs(result.forces - other.forces))),
        )


def assert_ecp_force_work(
    batch: typing.Any, successful_indices: tuple[int, ...] = (0, 1)
) -> list[dict[str, typing.Any]]:
    """Native forces own their ledger; only compatibility calls publish here."""
    native = tuple(batch._native_dft_force_eligible(i) for i in (0, 1))
    compatibility_indices = tuple(
        i for i, admitted in enumerate(native) if not admitted
    )
    work = batch.resource_diagnostics["generated_force"]
    assert [item["index"] for item in work] == [
        index for index in compatibility_indices if index in successful_indices
    ]
    for item in work:
        samples = item["work"]["ecp_quadrature_pair_samples"]
        assert samples > 0 if item["index"] == 0 else samples == 0
    return work


@pytest.mark.parametrize("method", ["pbe-rks", "pbe-uks"])
@pytest.mark.parametrize("representation", ["cartesian", "spherical"])
def test_public_ecp_budgeted_ragged_replay_and_failure_recovery(
    method: typing.Any,
    representation: typing.Any,
    record_property: typing.Any,
    d_shell: bool = False,
    component_execution: str = "native",
    compatibility_only: bool = False,
) -> None:
    spin = int(method.endswith("uks"))
    atoms, record, mol = fixture(
        spin=spin, representation=representation, d_shell=d_shell
    )
    charge, multiplicity = mol.charge, mol.spin + 1
    fragment = [("H", (0, 0, 0))] if spin else [("H", (0, 0, -0.7)), ("H", (0, 0, 0.7))]
    systems, charges, multiplicities = (
        [atoms, fragment],
        [charge, 0],
        [multiplicity, spin + 1],
    )
    calc = calculator(record, method)
    plan = calc.estimate_resources(
        systems, charges=charges, multiplicities=multiplicities
    ).require_feasible()
    assert "forces" in plan.requests[0].identity.observables
    too_small = calculator(
        record,
        method,
        resource_budget=ResourceBudget(host_bytes=plan.peak_bytes["host"] - 1),
    )
    with pytest.raises(MemoryError):
        too_small.prepare_batch(systems, charges=charges, multiplicities=multiplicities)
    bounded = calculator(
        record,
        method,
        resource_budget=ResourceBudget(
            host_bytes=plan.peak_bytes["host"],
            device_bytes=plan.peak_bytes["device"],
        ),
    )
    with bounded.prepare_batch(
        systems, charges=charges, multiplicities=multiplicities
    ) as batch:
        if compatibility_only:
            batch.execute(strict=True, properties=("energy",))
            generated = []
            for index, atoms in enumerate(batch._systems):
                forces, work = batch._public_dft_cpu_force(index, atoms)
                assert np.isfinite(forces).all()
                generated.append({"index": index, "work": work})
            record_property("generated_force", generated)
            return
        assert batch._native_dft_force_eligible()
        started = perf_counter()
        cold = batch.execute(strict=True)
        record_property("batch_cold_seconds", perf_counter() - started)
        assert_ecp_force_work(batch)
        started = perf_counter()
        warm = batch.execute(strict=True)
        record_property("batch_warm_seconds", perf_counter() - started)
        assert_ecp_force_work(batch)
        assert all(item.warm_start_used for item in warm.items)
        for a, b in zip(cold.items, warm.items, strict=True):
            np.testing.assert_allclose(a.forces, b.forces, atol=1e-9, rtol=0)
        xyz = mol.atom_coords()
        moved = xyz.copy()
        moved[1] += [0.03, -0.02, 0.09]
        started = perf_counter()
        replay = batch.execute(coordinates=[moved, None], strict=True)
        record_property("batch_changed_geometry_seconds", perf_counter() - started)
        assert_ecp_force_work(batch)
        fresh_atoms = [(a, r) for (a, _), r in zip(atoms, moved, strict=True)]
        fresh = calc.singlepoint(fresh_atoms, charge=charge, multiplicity=multiplicity)
        np.testing.assert_allclose(
            replay.items[0].forces, fresh.forces, atol=1e-9, rtol=0
        )
        assert np.max(np.abs(replay.items[0].forces - cold.items[0].forces)) > 1e-5
        failed = batch.execute(coordinates=[[0.0], None])
        assert_ecp_force_work(batch, successful_indices=(1,))
        assert not failed.items[0].succeeded and failed.items[0].forces is None
        assert failed.items[1].succeeded
        np.testing.assert_allclose(
            failed.items[1].forces, cold.items[1].forces, atol=1e-9, rtol=0
        )
        restored = batch.execute(coordinates=[xyz, None], strict=True)
        np.testing.assert_allclose(
            restored.items[0].forces, cold.items[0].forces, atol=1e-9, rtol=0
        )
        record_property("planned_peaks", dict(plan.peak_bytes))
        work = assert_ecp_force_work(batch)
        for item in work:
            index = item["index"]
            generated = item["work"]
            if component_execution == "python" and index == 1:
                # The s-only fragment deliberately uses the legacy primitive baseline.
                assert "component_execution" not in generated
                assert "primitive_packaged_aot" not in generated
                assert "component_contract_runtime_compilations" not in generated
                continue
            assert generated["component_execution"] == component_execution
            assert generated["primitive_packaged_aot"] == 1
            assert generated["primitive_runtime_compilations"] == 0
            if component_execution == "native":
                assert generated["component_contract_runtime_compilations"] == 0
            else:
                assert component_execution == "python"
                assert "component_contract_runtime_compilations" not in generated
        if d_shell and work:
            schedule = work[0]["work"]
            assert schedule["primitive_compiled_kernels"] == 362
            assert schedule["primitive_translation_units"] == 46
            assert schedule["primitive_generated_source_bytes"] <= 64 << 20
            assert schedule["primitive_largest_source_bytes"] <= 4 << 20
        for item in work:
            assert item["work"]["additional_host_numeric_bound"] <= 256 << 20
        assert all(
            item["work"]["ecp_provider"] == "checked-native-cpu-two-grid-v1"
            for item in work
        )
        record_property("generated_force", work)


@pytest.mark.parametrize("representation", ["cartesian", "spherical"])
@pytest.mark.parametrize("budget", ["max_ecp_pair_samples", "max_host_bytes"])
def test_cpu_ecp_diagnostic_budget_refusal_closes_snapshot_and_preserves_native_replay(
    monkeypatch: typing.Any, representation: typing.Any, budget: typing.Any
) -> None:
    from generativeqc import _stationary_cpu
    from generativeqc._ks_snapshot import NativeKsSnapshot

    atoms, record, _ = fixture(representation=representation)
    fragment = [("H", (0, 0, -0.7)), ("H", (0, 0, 0.7))]
    calc = calculator(record)
    sources = []
    original = _stationary_cpu.complete_rks_gradient_diagnostic

    def rejected(
        state: typing.Any, basis: typing.Any, **kwargs: typing.Any
    ) -> typing.Any:
        sources.append(state._source)
        if state._source.hamiltonian == "scalar-semilocal-ecp":
            # Exercise the real admission path, before the ECP provider runs.
            kwargs[budget] = 1
        return original(state, basis, **kwargs)

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> None:
        pytest.fail("ECP provider ran after rejected work admission")

    with calc.prepare_batch([atoms, fragment]) as batch:

        def forbidden_cpu_controller(*args: typing.Any, **kwargs: typing.Any) -> None:
            pytest.fail("public CPU ECP force entered the retired Python controller")

        with monkeypatch.context() as patch:
            patch.setattr(batch, "_public_dft_cpu_force", forbidden_cpu_controller)
            public = batch.execute(strict=True)
        assert all(
            item.succeeded and np.isfinite(item.forces).all() for item in public.items
        )

        with monkeypatch.context() as patch:
            patch.setattr(_stationary_cpu, "complete_rks_gradient_diagnostic", rejected)
            patch.setattr(NativeKsSnapshot, "ecp_derivatives", forbidden)
            with pytest.raises(ValueError):
                batch._public_dft_cpu_force(0, batch._systems[0])
        assert sources and all(not source._handle for source in sources)

        energy = batch.execute(strict=True, properties=("energy",))
        assert all(item.forces is None for item in energy.items)
        with monkeypatch.context() as patch:
            patch.setattr(batch, "_public_dft_cpu_force", forbidden_cpu_controller)
            recovered = batch.execute(strict=True)
        assert all(
            item.succeeded and np.isfinite(item.forces).all()
            for item in recovered.items
        )


def test_cpu_force_budget_rejects_before_snapshot_export(
    monkeypatch: typing.Any,
) -> None:
    from generativeqc import _cpu_force_resources

    atoms, record, _ = fixture()
    calc = calculator(record)

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> None:
        pytest.fail("snapshot exported after host-cap rejection")

    with calc.prepare_batch([atoms]) as batch:
        batch.execute(strict=True, properties=("energy",))
        monkeypatch.setattr(_cpu_force_resources, "CPU_FORCE_HOST_CAP", 1)
        monkeypatch.setattr(StationaryKsState, "from_native", forbidden)
        with pytest.raises(ValueError, match="additional-host byte"):
            batch._public_dft_cpu_force(0, batch._systems[0])


def check_spd_arbitrary_ordered_weights_against_libcint_energy_differences(
    representation: str,
) -> None:
    from generativeqc._stationary_cpu_components import ComponentPrimitiveExecutor
    from generativeqc._stationary_cpu_streaming import CompiledComponentExecutor
    from generativeqc_compiler.common.cpp_adapter import CppCompilerAdapter

    atoms, record, mol = fixture(representation=representation, d_shell=True)
    direction = np.array([[0.17, -0.11, 0.29], [-0.23, 0.31, -0.07]])
    with NativeAO(atoms, basis=record, representation=representation) as basis:
        aot_library = _native.load_library()
        cache = Path(
            os.environ.get("GENERATIVEQC_STATIONARY_CACHE", ".cache/stationary-cpu")
        )
        compiler = CppCompilerAdapter(Path(os.environ.get("CXX", "c++")))
        executor = ComponentPrimitiveExecutor(
            basis,
            cache,
            2,
            compiler,
            aot_library=aot_library,
        )
        candidates = [
            CompiledComponentExecutor(
                basis,
                cache,
                tile,
                compiler,
                aot_library=aot_library,
            )
            for tile in (1, 2, 128)
        ]
        n = basis.nao
        norms = np.sqrt(mol.intor("int1e_ovlp").diagonal())
        for op, intor, selections in (
            (
                "overlap",
                "int1e_ovlp",
                [(8, n - 1), (n - 2, n - 1), (n - 1, 8), (8, n - 2)],
            ),
            (
                "kinetic",
                "int1e_kin",
                [(8, n - 1), (n - 2, n - 1), (n - 1, 8), (8, n - 2)],
            ),
            (
                "nuclear_attraction",
                "int1e_nuc",
                [(8, n - 1), (n - 2, n - 1), (n - 1, 8), (8, n - 2)],
            ),
            (
                "four_center_eri",
                "int2e",
                [
                    (8, 1, n - 2, n - 1),
                    (n - 2, n - 1, 8, 1),
                    (n - 2, 8, n - 2, n - 1),
                    (n - 1, n - 1, 8, 8),
                ],
            ),
        ):
            gradient = np.zeros((2, 3))
            weights = (0.37, -0.81, 0.21, -0.49)
            for indices, weight in zip(selections, weights, strict=True):
                nuclei = range(2) if op == "nuclear_attraction" else (None,)
                for nucleus in nuclei:
                    owners, values = executor.integral(
                        op,
                        indices,
                        weight
                        if nucleus is None
                        else weight * mol.atom_charge(nucleus),
                        nucleus,
                    )
                    for candidate in candidates:
                        mapped, actual = candidate.integral(
                            op,
                            indices,
                            weight
                            if nucleus is None
                            else weight * mol.atom_charge(nucleus),
                            nucleus,
                        )
                        assert mapped == owners
                        np.testing.assert_allclose(
                            actual, values, atol=2e-13, rtol=2e-13
                        )
                        assert candidate.records == executor.records
                    np.add.at(gradient, owners, values)
            for step in (3e-4, 1e-4):
                energies = []
                for sign in (1, -1):
                    displaced = mol.copy()
                    displaced.set_geom_(
                        mol.atom_coords() + sign * step * direction, unit="Bohr"
                    )
                    values = displaced.intor(intor)
                    energies.append(
                        sum(
                            weight * values[indices] / np.prod(norms[list(indices)])
                            for indices, weight in zip(selections, weights, strict=True)
                        )
                    )
                assert (
                    abs(
                        (energies[0] - energies[1]) / (2 * step)
                        - np.sum(gradient * direction)
                    )
                    < 2e-8
                )
        # A failed native derivative publishes nothing and does not advance
        # semantic work; restoring the dispatch permits a valid subsequent call.
        request = ("nuclear", ())
        original = executor.calls[request]
        before = executor.records
        executor.calls[request] = (lambda *args: 1, 0)
        with pytest.raises(ArithmeticError, match="component derivative failed"):
            executor.nuclear(0, 1, mol.atom_charges())
        assert executor.records == before
        executor.calls[request] = original
        assert np.isfinite(executor.nuclear(0, 1, mol.atom_charges())).all()
        assert executor.records == before + 1
        for candidate in candidates:
            before = candidate.records
            with pytest.raises(ArithmeticError, match="component derivative failed"):
                candidate.integral("overlap", (8, n - 1), float("nan"))
            assert candidate.records == before
            _, zero = candidate.integral("four_center_eri", (8, 8, n - 1, n - 1), 0.0)
            np.testing.assert_array_equal(zero, 0)


def test_compatibility_ecp_and_fragment_component_parity(
    monkeypatch: typing.Any,
    record_property: typing.Any,
) -> None:
    check_spd_paired_endpoint("spherical", monkeypatch, record_property)


def check_spd_paired_endpoint(
    representation: str,
    monkeypatch: typing.Any,
    record_property: typing.Any,
) -> None:
    """Compare explicitly invoked compatibility diagnostics on the same inputs.

    The shared mathematical source cache is populated by the numerical gates;
    the prepared energy state feeds the retained diagnostic consumer, not the
    public production force route.
    """
    from generativeqc import _stationary_cpu, resources_ks
    from generativeqc._ks_snapshot import NativeKsSnapshot

    original = _stationary_cpu.complete_rks_gradient_diagnostic
    fleet_inventory = resources_ks._native_host_fleet_inventory
    results = {}

    def compatibility_inventory(*args: typing.Any, **kwargs: typing.Any) -> typing.Any:
        """Do not fund simulated compatibility forces with a native-only quote."""
        if kwargs.get("dense_forces"):
            return None
        return fleet_inventory(*args, **kwargs)

    for strategy in ("python", "native"):
        measurements = {}
        gradients = []

        def selected(
            state: typing.Any,
            basis: typing.Any,
            strategy: str = strategy,
            gradients: list = gradients,
            **kwargs: typing.Any,
        ) -> typing.Any:
            value = original(state, basis, component_execution=strategy, **kwargs)
            gradients.append(value.gradient.copy())
            return value

        with monkeypatch.context() as patch:
            # Compare both retained diagnostic component consumers without
            # changing native admission or public force routing.
            patch.setattr(
                NativeKsSnapshot,
                "cpu_direct_integral_source_capacity",
                lambda self: None,
            )
            patch.setattr(
                resources_ks, "_native_host_fleet_inventory", compatibility_inventory
            )
            patch.setattr(_stationary_cpu, "complete_rks_gradient_diagnostic", selected)
            test_public_ecp_budgeted_ragged_replay_and_failure_recovery(
                "pbe-rks",
                representation,
                measurements.__setitem__,
                d_shell=True,
                component_execution=strategy,
                compatibility_only=True,
            )
        record_property(strategy, measurements)
        results[strategy] = (measurements, gradients)
    baseline, candidate = results["python"], results["native"]
    assert len(baseline[1]) == len(candidate[1])
    for old, new in zip(baseline[1], candidate[1], strict=True):
        np.testing.assert_allclose(new, old, atol=2e-12, rtol=0)
    for old, new in zip(
        baseline[0]["generated_force"], candidate[0]["generated_force"], strict=True
    ):
        for counter in (
            "primitive_records",
            "primitive_record_bound",
            "ecp_quadrature_pair_samples",
            "ordered_quartets",
        ):
            assert old["work"][counter] == new["work"][counter]


@pytest.mark.parametrize("method", ["pbe-rks", "pbe-uks"])
@pytest.mark.parametrize("representation", ["cartesian", "spherical"])
def test_ecp_force_admission_uses_prepared_hybrid_program(
    method: str, representation: str, monkeypatch: typing.Any
) -> None:
    """Named and admitted scaled hybrids use native ECP; other graphs stay closed."""
    from generativeqc.batch import PreparedBatch

    spin = int(method.endswith("uks"))
    atoms, record, _ = fixture(spin=spin, representation=representation)
    suffix = "uks" if spin else "rks"

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> None:
        pytest.fail("prepared hybrid force admission escaped to Python")

    monkeypatch.setattr(PreparedBatch, "_public_dft_cpu_force", forbidden)
    for name in ("lda", "pbe", "pbe0", "b3lyp", "pbe50"):
        candidate = calculator(record, f"{name}-{suffix}")
        with candidate.prepare_batch(
            [atoms], charges=[spin], multiplicities=[spin + 1]
        ) as batch:
            assert batch._native_dft_force_eligible()
            result = batch.execute(strict=True, properties=("energy", "forces")).items[
                0
            ]
            assert result.succeeded and np.isfinite(result.forces).all()

    # Arbitrary scaled full-range PBE hybrids (e.g. PBE37) share the native
    # scaled PBE stationary gradient owner on scalar ECP as well as all-electron.
    graph = resolve_method(
        MethodSpec(
            "PBE37-ecp-force-boundary",
            (("GGA_X_PBE", Fraction(63, 100)), ("GGA_C_PBE", Fraction(1))),
            exact_exchange=Fraction(37, 100),
        ),
        spin="polarized" if spin else "unpolarized",
    )
    custom = Calculator(
        basis=record,
        method=method,
        device="cpu",
        ks_options=KsOptions(grid=GRID, composition=graph),
        max_iterations=150,
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
    )
    with custom.prepare_batch(
        [atoms], charges=[spin], multiplicities=[spin + 1]
    ) as batch:
        assert batch._native_dft_force_eligible()
        custom_result = batch.execute(
            strict=True, properties=("energy", "forces")
        ).items[0]
        assert custom_result.succeeded and np.isfinite(custom_result.forces).all()


def check_cpu_f_ecp_forces_owned_by_prepared_provider(
    method: str,
    representation: str,
    monkeypatch: pytest.MonkeyPatch,
    record_property: typing.Any,
    tmp_path: Path,
) -> None:
    """Check both-center orbital f forces against independent analytic/FD oracles."""
    from generativeqc.batch import PreparedBatch

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> None:
        pytest.fail("native f-shell ECP forces reached the compatibility consumer")

    monkeypatch.setattr(PreparedBatch, "_public_dft_cpu_force", forbidden)
    test_public_ecp_force_analytic_and_reconverged_fd(
        method, representation, record_property, tmp_path, f_shell=True
    )


def test_cpu_f_ecp_default_requires_native_capability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A native refusal keeps energy-only defaults outside the s/p/d bridge."""
    from generativeqc.batch import PreparedBatch

    atoms, record, _ = fixture(f_shell=True, f_on_h=True, compact_f_oracle=True)
    calc = calculator(record)

    def forbidden(*args: typing.Any, **kwargs: typing.Any) -> None:
        pytest.fail("unqualified f-shell ECP reached the compatibility consumer")

    monkeypatch.setattr(PreparedBatch, "_public_dft_cpu_force", forbidden)
    with calc.prepare_batch([atoms]) as batch:
        monkeypatch.setattr(
            PreparedBatch, "_native_dft_force_eligible", lambda self, index=None: False
        )
        assert batch.execute(strict=True).items[0].forces is None
        with pytest.raises(ValueError, match="does not support properties: forces"):
            batch.execute(strict=True, properties=("energy", "forces"))
        assert calc.singlepoint(atoms).forces is None
        with pytest.raises(ValueError, match="does not support properties: forces"):
            calc.singlepoint(atoms, properties=("energy", "forces"))


def test_cpu_f_ecp_forces_do_not_reuse_an_energy_only_resource_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A native force promotion must reserve and retain its larger resource plan."""
    atoms, record, _ = fixture(f_shell=True, f_on_h=True, compact_f_oracle=True)
    estimator = calculator(record)
    energy_plan = estimator.estimate_resources([atoms], properties=("energy",))
    force_plan = estimator.estimate_resources(
        [atoms], properties=("energy", "forces")
    ).require_feasible()
    assert force_plan.requests[0].identity.observables == ("energy", "forces")
    assert force_plan.peak_bytes["host"] > energy_plan.peak_bytes["host"]
    calc = calculator(
        record,
        resource_budget=ResourceBudget(host_bytes=energy_plan.peak_bytes["host"]),
    )
    with calc.prepare_batch([atoms]) as batch:
        assert batch._native_dft_force_eligible()
        assert batch.resource_plan.requests[0].identity.observables == ("energy",)

        def forbidden(*args: typing.Any, **kwargs: typing.Any) -> None:
            pytest.fail("unbudgeted f-shell force reached native execution")

        with monkeypatch.context() as patch:
            patch.setattr(batch._library, "generativeqc_batch_execute", forbidden)
            with pytest.raises(MemoryError):
                batch.execute(strict=True)
            with pytest.raises(MemoryError):
                batch.execute(strict=True, properties=("energy", "forces"))
            with pytest.raises(MemoryError):
                calc.singlepoint(atoms)
        energy = batch.execute(strict=True, properties=("energy",)).items[0]
        assert energy.converged and energy.forces is None
    with estimator.prepare_batch([atoms], resource_plan=force_plan) as batch:
        assert batch.execute(strict=True, properties=("energy",)).items[0].converged
        assert batch.execute(strict=True, properties=("energy",)).items[0].converged
        assert batch.resource_plan.requests[0].identity.observables == (
            "energy",
            "forces",
        )
    bounded = calculator(record, resource_budget=ResourceBudget(host_bytes=2 << 30))
    with bounded.prepare_batch([atoms]) as batch:
        result = batch.execute(strict=True).items[0]
        assert result.converged and np.isfinite(result.forces).all()
        assert batch.resource_plan.requests[0].identity.observables == (
            "energy",
            "forces",
        )
        assert (
            batch.execute(strict=True, properties=("energy",)).items[0].forces is None
        )
