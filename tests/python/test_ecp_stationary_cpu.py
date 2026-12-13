"""CPU ECP stationary gradients: independent full-grid-response and SCF oracles."""

import typing
from dataclasses import replace

import numpy as np
import pytest
from generativeqc import (
    Calculator,
    GridSpec,
    HostResources,
    KsOptions,
    ResourceAllocationError,
)
from generativeqc._dft_gradient import StationaryDerivativeContract, StationaryKsState
from generativeqc._stationary_cpu import complete_rks_gradient_diagnostic
from generativeqc.basis import (
    BasisProvenance,
    BasisSet,
    BasisShell,
    ElementBasis,
    canonical_hash,
)
from generativeqc_compiler.dft import NativeAO
from test_ecp import fixture
from test_r1_native_forces import forbid_python_force

GRID = GridSpec(radial_points=24, angular_polar=8, angular_azimuth=16)


def test_ecp_cpu_ao_spatial_jets_do_not_promote_ecp_higher_derivatives() -> None:
    from generativeqc.basis_capabilities import basis_capability

    atoms, record, mol = fixture(representation="cartesian")
    points = np.array([[0.21, -0.15, 0.8], [0.43, 0.36, 2.1]])
    with NativeAO(atoms, basis=record) as basis:
        np.testing.assert_allclose(
            basis.evaluate(points, 3),
            mol.eval_gto("GTOval_cart_deriv3", points),
            atol=2e-12,
            rtol=2e-12,
        )
    assert basis_capability(record, atoms, operator="ao", derivative_order=3)[
        "eligible"
    ]
    assert not basis_capability(
        record, atoms, operator="nuclear_attraction", derivative_order=2
    )["eligible"]
    assert not basis_capability(
        record, atoms, backend="cuda", operator="ao", derivative_order=2
    )["eligible"]


def reference(
    mol: typing.Any,
    state: typing.Any,
    method: typing.Any,
    *,
    initial_guess: str = "1e",
    maximum_cycles: int = 150,
    return_mean_field: bool = False,
    auxiliary: dict | None = None,
) -> typing.Any:
    from pyscf import dft, lib

    lib.num_threads(1)
    solver = dft.UKS(mol) if method.endswith("uks") else dft.RKS(mol)
    if auxiliary is not None:
        solver = solver.density_fit(auxbasis=auxiliary)
    if method.startswith("b3lyp"):
        # Pin the Gaussian/VWN-RPA definition independently of native admission.
        solver.xc = "0.08*LDA_X+0.72*GGA_X_B88+0.19*LDA_C_VWN_RPA+0.81*GGA_C_LYP+0.2*HF"
    elif method.startswith("pbe0"):
        solver.xc = "0.75*GGA_X_PBE+0.25*HF,GGA_C_PBE"
    else:
        solver.xc = "PBE" if method.startswith("pbe") else "LDA_X,LDA_C_PW"
    solver.grids.coords = np.array(state.grid.points)
    solver.grids.weights = np.array(state.grid.weights)
    solver.grids.radii_adjust = None
    owners = np.asarray(state.grid.owners)
    atomic = {
        mol.atom_symbol(a): (
            np.array(state.grid.points[owners == a] - mol.atom_coord(a)),
            np.array(state._source.atomic_weights[owners == a]),
        )
        for a in range(mol.natm)
    }
    solver.grids.gen_atomic_grids = lambda *args, **kwargs: atomic
    solver.small_rho_cutoff = 0
    solver.conv_tol, solver.conv_tol_grad = 1e-13, 1e-10
    solver.max_cycle = maximum_cycles
    solver.init_guess = initial_guess
    solver.kernel()
    assert solver.converged
    gradient = solver.nuc_grad_method()
    gradient.grid_response = True
    if auxiliary is not None:
        gradient.auxbasis_response = True
    derivative = gradient.kernel()
    return (
        (solver.e_tot, derivative, solver)
        if return_mean_field
        else (solver.e_tot, derivative)
    )


def ecp_auxiliary_basis(representation: str) -> tuple[dict[str, typing.Any], BasisSet]:
    """Build the shared ECP-free Na/H auxiliary fixture for CPU DF tests."""
    from pyscf import gto

    raw_auxiliary = {
        symbol: gto.basis.load("def2-svp", symbol) for symbol in ("Na", "H")
    }
    auxiliary = BasisSet(
        "Na/H def2-SVP test auxiliary",
        tuple(
            ElementBasis(
                atomic_number,
                tuple(
                    BasisShell(
                        angular,
                        tuple(str(row[0]) for row in rows),
                        tuple(
                            tuple(str(row[column]) for row in rows)
                            for column in range(1, len(rows[0]))
                        ),
                    )
                    for angular, *rows in raw_auxiliary[symbol]
                ),
            )
            for symbol, atomic_number in (("Na", 11), ("H", 1))
        ),
        BasisProvenance(
            "PySCF test-only installed basis library",
            "def2-SVP",
            "local test data, not redistributed",
            canonical_hash(raw_auxiliary),
        ),
        representation=representation,
    )
    return raw_auxiliary, auxiliary


@pytest.mark.parametrize("method,spin", [("pbe0-rks", 0), ("pbe0-uks", 1)])
@pytest.mark.parametrize("representation", ["cartesian", "spherical"])
def test_native_cpu_ecp_pbe0_fitted_jk(
    method: str, spin: int, representation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check fitted J and K, the ECP gradient and auxiliary-center response."""
    forbid_python_force(monkeypatch)
    atoms, orbital, molecule = fixture(spin=spin, representation=representation)
    raw_auxiliary, auxiliary = ecp_auxiliary_basis(representation)
    calculator = Calculator(
        method=method,
        device="cpu",
        basis=orbital,
        auxiliary_basis=auxiliary,
        density_fitting="cpu",
        ks_options=KsOptions(grid=GRID),
        max_iterations=150,
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-13,
    )
    with (
        calculator.prepare_batch(
            [atoms], charges=[spin], multiplicities=[spin + 1]
        ) as prepared,
        NativeAO(
            atoms,
            basis=orbital,
            representation=representation,
            charge=spin,
            multiplicity=spin + 1,
        ) as ao,
    ):
        assert prepared._native_dft_force_eligible(0)
        results = tuple(
            prepared.execute(strict=True, properties=("energy", "forces")).items[0]
            for _ in range(2)
        )
        state = StationaryKsState.from_native(prepared, ao)
        try:
            assert state._source.hamiltonian == "scalar-semilocal-ecp"
            assert state._source.ecp_cores == (10, 0)
            assert state._source.fock_provider_proof()[:2] == (
                "density-fitted",
                "density-fitted",
            )
            energy, gradient = reference(
                molecule, state, method, auxiliary=raw_auxiliary
            )
        finally:
            state._source.close()
        for result in results:
            assert result.executed_backend == "cpu_reference"
            np.testing.assert_allclose(result.energy, energy, atol=2e-8, rtol=0)
            np.testing.assert_allclose(result.forces, -gradient, atol=1e-7, rtol=0)


@pytest.mark.parametrize("case", ["no-auxiliary", "materialized-derivatives"])
def test_native_cpu_ecp_pbe0_fitted_jk_refuses_unsupported_context(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    atoms, orbital, _ = fixture(representation="spherical")
    _, auxiliary = ecp_auxiliary_basis("spherical")
    if case == "materialized-derivatives":
        monkeypatch.setenv("GENERATIVEQC_CPU_DF_MATERIALIZED_DERIVATIVES", "1")
    calculator = Calculator(
        method="pbe0-rks",
        device="cpu",
        basis=orbital,
        auxiliary_basis=None if case == "no-auxiliary" else auxiliary,
        density_fitting="cpu",
        ks_options=KsOptions(grid=GRID),
    )
    with (
        pytest.raises(NotImplementedError, match="DFT ECP density fitting"),
        calculator.prepare_batch([atoms]),
    ):
        pytest.fail("an unsupported ECP fitting context was prepared")


@pytest.mark.parametrize("method", ["lda-rks", "lda-uks", "pbe-rks", "pbe-uks"])
@pytest.mark.parametrize("representation", ["cartesian", "spherical"])
@pytest.mark.parametrize("density_fitting", ["cpu", "auto"])
def test_native_cpu_df_j_preserves_the_ecp_hamiltonian(
    method: str,
    representation: str,
    density_fitting: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare the native force to an independent moving-grid and moving-fit oracle."""
    forbid_python_force(monkeypatch)
    spin = int(method.endswith("uks"))
    atoms, orbital, molecule = fixture(spin=spin, representation=representation)
    raw_auxiliary, auxiliary = ecp_auxiliary_basis(representation)
    calculator = Calculator(
        basis=orbital,
        auxiliary_basis=auxiliary,
        density_fitting=density_fitting,
        method=method,
        device="cpu",
        ks_options=KsOptions(grid=GRID),
        max_iterations=150,
        energy_tolerance=1e-12,
        density_tolerance=1e-10,
        screening_tolerance=1e-13,
    )
    with (
        calculator.prepare_batch(
            [atoms], charges=[spin], multiplicities=[spin + 1]
        ) as prepared,
        NativeAO(
            atoms,
            basis=orbital,
            representation=representation,
            charge=spin,
            multiplicity=spin + 1,
        ) as ao,
    ):
        assert prepared._native_dft_force_eligible(0)
        cold, warm = (
            prepared.execute(strict=True, properties=("energy", "forces")).items[0]
            for _ in range(2)
        )
        state = StationaryKsState.from_native(prepared, ao)
        try:
            assert state._source.hamiltonian == "scalar-semilocal-ecp"
            assert state._source.ecp_cores == (10, 0)
            coulomb, exchange, threshold = state._source.fock_provider_proof()
            assert coulomb == "density-fitted"
            assert exchange is None
            assert threshold == calculator._density_fitting_relative_threshold
            expected_energy, expected_gradient = reference(
                molecule, state, method, auxiliary=raw_auxiliary
            )
        finally:
            state._source.close()
        energy = prepared.execute(strict=True, properties=("energy",)).items[0]
        assert energy.forces is None
        if representation == "spherical" and not spin:
            moved = np.asarray([position for _, position in atoms])
            moved[1, 0] += 0.004
            force_request = {
                "strict": True,
                "properties": ("energy", "forces"),
                "coordinates": [moved],
            }
            with monkeypatch.context() as diagnostic:
                diagnostic.setenv("GENERATIVEQC_CPU_DF_MATERIALIZED_DERIVATIVES", "1")
                with pytest.raises(NotImplementedError):
                    prepared.execute(**force_request)
            resumed = prepared.execute(**force_request).items[0]
            assert np.max(np.abs(resumed.forces - warm.forces)) > 1e-6
            with calculator.prepare_batch(
                [atoms], charges=[spin], multiplicities=[spin + 1], warm_start=False
            ) as fresh:
                expected = fresh.execute(**force_request).items[0]
            assert abs(resumed.energy - expected.energy) < 2e-10
            np.testing.assert_allclose(
                resumed.forces, expected.forces, atol=2e-9, rtol=0
            )
    for result in (cold, warm):
        assert result.executed_backend == "cpu_reference"
        assert abs(result.energy - expected_energy) < 2e-8
        np.testing.assert_allclose(result.forces, -expected_gradient, atol=1e-7, rtol=0)


@pytest.mark.parametrize("method", ["pbe0-rks", "b3lyp-rks", "r2scan-rks"])
def test_cpu_ecp_density_fitting_auto_admits_other_profiles_with_ecp_free_aux(
    method: str,
) -> None:
    """Orthogonal CPU DF-ECP admits full-range functionals when given an ECP-free auxiliary."""
    atoms, orbital, _ = fixture(representation="spherical")
    _, auxiliary = ecp_auxiliary_basis("spherical")
    calculator = Calculator(
        basis=orbital,
        auxiliary_basis=auxiliary,
        method=method,
        device="cpu",
        density_fitting="auto",
        ks_options=KsOptions(grid=GRID),
    )
    with calculator.prepare_batch([atoms]) as prepared:
        assert prepared._native_dft_force_eligible(0)
        result = prepared.execute(strict=True, properties=("energy", "forces")).items[0]
        assert result.converged
        assert result.forces is not None
        assert np.all(np.isfinite(result.forces))

    # An ECP-bearing or missing auxiliary basis must remain fail-closed.
    ecp_aux_calculator = Calculator(
        basis=orbital,
        auxiliary_basis=orbital,
        method=method,
        device="cpu",
        density_fitting="auto",
        ks_options=KsOptions(grid=GRID),
    )
    with pytest.raises(
        NotImplementedError, match="ECP density-fitting execution is not yet validated"
    ):
        ecp_aux_calculator.prepare_batch([atoms])


@pytest.mark.parametrize("method,spin", [("lda-rks", 0), ("pbe-uks", 1)])
@pytest.mark.parametrize("fitting", ["cpu", "auto"])
def test_cpu_ecp_df_j_shared_host_cap(
    method: str, spin: int, fitting: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Native allocation admission uses the same peak as the fitted ECP quote."""
    forbid_python_force(monkeypatch)
    atoms, orbital, _ = fixture(spin=spin, representation="spherical")
    _, auxiliary = ecp_auxiliary_basis("spherical")
    calculator = Calculator(
        method=method,
        basis=orbital,
        auxiliary_basis=auxiliary,
        density_fitting=fitting,
        initial_guess=None,
        ks_options=KsOptions(grid=GRID),
    )
    fleet = {"charges": [spin], "multiplicities": [spin + 1]}
    properties = ("energy", "forces")
    plan = calculator.estimate_resources(
        [atoms], properties=properties, **fleet
    ).require_feasible()
    peak = plan.peak_bytes["host"]
    retained = plan.resident_bytes["host"]
    with HostResources(peak - 1) as pool:
        before = pool.snapshot()
        with pytest.raises(ResourceAllocationError):
            calculator.prepare_batch(
                [atoms], resource_plan=plan, host_resources=pool, **fleet
            )
        assert pool.snapshot() == before
    with calculator.prepare_batch([atoms], **fleet) as unbudgeted:
        expected = unbudgeted.execute(strict=True, properties=properties).items[0]
    with HostResources(peak) as pool:
        with calculator.prepare_batch(
            [atoms], resource_plan=plan, host_resources=pool, **fleet
        ) as prepared:
            receipt = pool.snapshot()
            assert (
                receipt.retained_bytes,
                receipt.workspace_bytes,
                receipt.owner_count,
            ) == (retained, peak - retained, 1)
            actual = prepared.execute(strict=True, properties=properties).items[0]
            assert pool.snapshot() == receipt
            np.testing.assert_array_equal(actual.forces, expected.forces)
            assert actual.energy == expected.energy
        assert pool.snapshot().owner_count == 0


@pytest.mark.parametrize("method", ["lda-rks", "pbe-rks", "lda-uks", "pbe-uks"])
@pytest.mark.parametrize("representation", ["cartesian", "spherical"])
def test_ecp_complete_cpu_gradient_analytic_fd_and_live_owner(
    method: typing.Any, representation: typing.Any, record_property: typing.Any
) -> None:
    spin = int(method.endswith("uks"))
    atoms, record, mol = fixture(spin=spin, representation=representation)
    calc = Calculator(
        basis=record,
        method=method,
        device="cpu",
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
            representation=representation,
            charge=spin,
            multiplicity=spin + 1,
        ) as basis,
    ):
        energy = batch.execute(strict=True, properties=("energy",)).items[0].energy
        state = StationaryKsState.from_native(batch, basis)
        assert state._source.metadata[0] == 4
        assert state._source.ecp_cores == (10, 0)
        assert state._source.hamiltonian == "scalar-semilocal-ecp"
        assert state.occupations.sum() == 2 - spin
        result = complete_rks_gradient_diagnostic(
            state,
            basis,
            cache=".cache/ecp-stationary-tests",
            execution="native",
        )
        expected_energy, expected = reference(mol, state, method)
        assert result.work["primitive_records"] == result.work["primitive_record_bound"]
        assert result.work["ecp_quadrature_pair_samples"] > 0
        assert abs(energy - expected_energy) < 2e-8
        np.testing.assert_allclose(result.gradient, expected, atol=1e-7, rtol=0)
        if method == "pbe-uks":
            interpreted = complete_rks_gradient_diagnostic(
                state, basis, cache=".cache/ecp-stationary-tests", execution="reference"
            )
            np.testing.assert_allclose(
                interpreted.gradient, expected, atol=1e-7, rtol=0
            )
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
        with pytest.raises(ValueError, match="stale"):
            state._source.ecp_derivatives()
        current = StationaryKsState.from_native(batch, basis)
        assert current.identity.solve_epoch > state.identity.solve_epoch
        assert current._source.ecp_terms == state._source.ecp_terms
        assert "forces" in calc._capabilities.supported_properties


def test_same_core_count_different_ecp_is_bound_to_actual_energy_owner() -> None:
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


@pytest.mark.parametrize("execution", ["native", "reference"])
def test_cpu_ecp_work_rejects_before_compilation_and_recovers(
    execution: typing.Any,
    monkeypatch: typing.Any,
) -> None:
    from generativeqc import _stationary_cpu as module
    from generativeqc._ks_snapshot import NativeKsSnapshot

    atoms, record, _ = fixture(representation="cartesian")
    calc = Calculator(basis=record, method="pbe-rks", ks_options=KsOptions(grid=GRID))
    with calc.prepare_batch([atoms]) as batch, NativeAO(atoms, basis=record) as basis:
        batch.execute(strict=True, properties=("energy",))
        state = StationaryKsState.from_native(batch, basis)
        kwargs = {
            "cache": ".cache/ecp-stationary-tests",
            "execution": execution,
            "tile_points": 137,
        }
        if execution == "native":
            kwargs["max_host_bytes"] = 256 << 20
        result = complete_rks_gradient_diagnostic(state, basis, **kwargs)
        limits = {
            # Prepared Direct reports fewer executed records, but admission
            # still gates on the full legacy bound before consulting the quote.
            "max_primitive_records": result.work.get(
                "legacy_direct_primitive_record_bound", result.work["primitive_records"]
            ),
            "max_grid_points": result.work["xc_points"],
            "max_grid_pair_visits": result.work["grid_pair_work_bound"],
            "max_ecp_pair_samples": result.work["ecp_quadrature_pair_samples"],
        }

        def forbidden(*args: typing.Any, **kw: typing.Any) -> None:
            pytest.fail("CPU work rejection reached derivative compilation/provider")

        with monkeypatch.context() as patch:
            patch.setattr(module, "_PrimitiveExecutor", forbidden)
            patch.setattr(NativeKsSnapshot, "ecp_derivatives", forbidden)
            patch.setattr(
                NativeKsSnapshot, "cpu_direct_integral_derivatives", forbidden
            )
            for name, bound in limits.items():
                with pytest.raises(ValueError, match="work budget"):
                    complete_rks_gradient_diagnostic(
                        state, basis, **kwargs, **{name: bound - 1}
                    )
                for invalid in (0, -1, True, 1.5, (1 << 40) + 1):
                    with pytest.raises(ValueError, match=name):
                        complete_rks_gradient_diagnostic(
                            state, basis, **kwargs, **{name: invalid}
                        )
            if execution == "native":
                for invalid in (0, -1, True, 1.5, (1 << 40) + 1):
                    with pytest.raises(ValueError, match="max_host_bytes"):
                        complete_rks_gradient_diagnostic(
                            state, basis, **(kwargs | {"max_host_bytes": invalid})
                        )
                host_bound = result.work["additional_host_numeric_bound"]
                with pytest.raises(ValueError, match="additional-host byte"):
                    complete_rks_gradient_diagnostic(
                        state, basis, **(kwargs | {"max_host_bytes": host_bound - 1})
                    )
                kwargs["max_host_bytes"] = host_bound
            else:
                with pytest.raises(ValueError, match="compiled native consumer"):
                    complete_rks_gradient_diagnostic(
                        state, basis, **kwargs, max_host_bytes=256 << 20
                    )
        StationaryDerivativeContract(state.identity).validate(state)
        boundary = complete_rks_gradient_diagnostic(state, basis, **kwargs, **limits)
        np.testing.assert_array_equal(boundary.gradient, result.gradient)
        # Rejection did not revoke the energy owner or authorize stale replay.
        batch.execute(strict=True, properties=("energy",))
        with pytest.raises(ValueError, match="stale"):
            complete_rks_gradient_diagnostic(state, basis, **kwargs, **limits)
