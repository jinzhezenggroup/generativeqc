"""Complete open-shell CBS energies against source-matched independent PySCF."""

from __future__ import annotations

import builtins
import ctypes
import json
import math
import os
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from generativeqc import (
    Atom,
    Calculator,
    CBSBasis,
    CCSDTCBSCalculator,
    ResourceBudget,
    _native,
)
from generativeqc.basis import BasisShell, ElementBasis

if TYPE_CHECKING:
    from generativeqc import BasisSet


ATOMS = (
    ("H", (0.0, 0.0, 0.0)),
    ("H", (1.4, 0.0, 0.2)),
    ("H", (-0.4, 1.8, 0.3)),
)


@pytest.fixture(scope="module")
def compact_bases() -> tuple[CBSBasis, CBSBasis]:
    """Small s-only records qualify the algebra, not a physical CBS family."""
    template = CBSBasis("sto-3g", 2).basis
    records = []
    for cardinal, exponents in ((2, (0.9, 0.25)), (3, (0.9, 0.25, 0.07))):
        element = replace(
            template.by_element[1],
            shells=tuple(
                BasisShell(0, (str(exponent),), (("1",),)) for exponent in exponents
            ),
        )
        records.append(
            CBSBasis(
                replace(
                    template, name=f"cbs-open-shell-{cardinal}", elements=(element,)
                ),
                cardinal,
            )
        )
    return tuple(records)


def independent_components(
    basis: BasisSet,
    charge: int,
    multiplicity: int,
    atoms: tuple = ATOMS,
    auxiliary: BasisSet | None = None,
    full_reference: bool = False,
    restricted: bool = False,
    include_cc: bool = True,
) -> dict:
    """Feed canonical input shells, never native orbitals/intermediates, to PySCF.

    High-cardinal CBS groups can omit CC, matching their HF/MP2-only workload.
    """
    pyscf = pytest.importorskip("pyscf")
    from pyscf import cc, mp

    labels = [f"{atom[0]}{index}" for index, atom in enumerate(atoms)]
    matched = {label: [] for label in labels}
    for shell in basis.shells_for(tuple(Atom.from_value(atom) for atom in atoms)):
        matched[labels[shell.atom_index]].append(
            [
                shell.angular_momentum,
                *[
                    [primitive.exponent, primitive.coefficient]
                    for primitive in shell.primitives
                ],
            ]
        )
    potentials = {}
    for label, atom in zip(labels, atoms, strict=True):
        element = basis.by_element[Atom.from_value(atom).atomic_number]
        if not element.ecp_data:
            continue
        channels = json.loads(element.ecp_data)
        local = max(channel["angular_momentum"][0] for channel in channels)
        converted = []
        for channel in channels:
            rows = [[] for _ in range(5)]
            for power, exponent, coefficient in zip(
                channel["r_exponents"],
                channel["gaussian_exponents"],
                channel["coefficients"][0],
                strict=True,
            ):
                rows[power].append([float(exponent), float(coefficient)])
            angular = channel["angular_momentum"][0]
            converted.append([-1 if angular == local else angular, rows])
        potentials[label] = [element.ecp_core_electrons, converted]
    molecule = pyscf.gto.M(
        atom=[(label, atom[1]) for label, atom in zip(labels, atoms, strict=True)],
        basis=matched,
        ecp=potentials,
        charge=charge,
        spin=multiplicity - 1,
        unit="Bohr",
        cart=basis.representation == "cartesian",
        verbose=0,
    )
    reference = (pyscf.scf.RHF if restricted else pyscf.scf.UHF)(molecule)
    fitted_eri = None
    if auxiliary is not None:
        from pyscf import ao2mo, df

        auxiliary_shells = {label: [] for label in labels}
        for shell in auxiliary.shells_for(
            tuple(Atom.from_value(atom) for atom in atoms)
        ):
            auxiliary_shells[labels[shell.atom_index]].append(
                [
                    shell.angular_momentum,
                    *[
                        [primitive.exponent, primitive.coefficient]
                        for primitive in shell.primitives
                    ],
                ]
            )
        auxmol = df.addons.make_auxmol(molecule, auxiliary_shells)
        metric = auxmol.intor("int2c2e")
        raw = df.incore.aux_e2(molecule, auxmol, aosym="s1")
        values, vectors = np.linalg.eigh(metric)
        retained = values > values[-1] * 1e-10
        inverse = (vectors[:, retained] / values[retained]) @ vectors[:, retained].T
        fitted_eri = np.einsum("mnP,PQ,klQ->mnkl", raw, inverse, raw)
        if full_reference:
            reference._eri = ao2mo.restore(8, fitted_eri, molecule.nao)
    reference.conv_tol, reference.conv_tol_grad, reference.max_cycle = 1e-13, 1e-11, 300
    reference.kernel()
    assert reference.converged
    if fitted_eri is not None:
        if not full_reference:
            from pyscf.scf.hf import dot_eri_dm

            exact_eri = reference._eri.copy()

            def exact_jk(
                mol: Any = None, dm: Any = None, hermi: int = 1, **kwargs: Any
            ) -> tuple[np.ndarray, np.ndarray]:
                return dot_eri_dm(exact_eri, dm, hermi)

            reference.get_jk = exact_jk
        reference._eri = ao2mo.restore(8, fitted_eri, molecule.nao)
    perturbation = (mp.MP2 if restricted else mp.UMP2)(reference).run()
    prefix = "" if restricted else "u"
    result = {
        "rhf" if restricted else "uhf": reference.e_tot,
        prefix + "mp2": perturbation.e_tot,
    }
    if not include_cc:
        return result
    coupled = (cc.CCSD if restricted else cc.UCCSD)(reference)
    coupled.conv_tol, coupled.conv_tol_normt, coupled.max_cycle = 1e-13, 1e-11, 200
    coupled.kernel()
    assert coupled.converged
    triples = coupled.ccsd_t()
    return {
        **result,
        prefix + "ccsd": coupled.e_tot,
        prefix + "ccsd(t)": coupled.e_tot + triples,
        "triples": triples,
    }


@pytest.mark.parametrize("full_reference", (False, True))
@pytest.mark.parametrize("charge,multiplicity", ((0, 2), (1, 3)))
@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_open_shell_df_analytic_components(
    compact_bases: tuple[CBSBasis, CBSBasis],
    full_reference: bool,
    charge: int,
    multiplicity: int,
    device: str,
) -> None:
    """Independently fit raw Coulomb integrals and reconverge displaced energies."""
    if device == "cuda" and os.environ.get("GENERATIVEQC_OPEN_SHELL_CUDA_TEST") != "1":
        pytest.skip("real CUDA endpoint qualification must run under Slurm")
    basis, auxiliary = compact_bases[0].basis, compact_bases[1].basis
    options = {
        "method": "uccsd(t)",
        "device": device,
        "basis": basis,
        "auxiliary_basis": auxiliary,
        "density_fitting": "full_cuda" if full_reference else "correlation_cuda",
        "initial_guess": None,
        "max_iterations": 300,
        "energy_tolerance": 1e-13,
        "density_tolerance": 1e-11,
        "ccsd_max_iterations": 200,
        "ccsd_energy_tolerance": 1e-13,
        "ccsd_residual_tolerance": 1e-11,
        "correlation_memory_budget_bytes": 1 << 30,
    }
    calculator = Calculator(**options)
    try:
        actual = calculator.singlepoint_components(
            ATOMS,
            companions=("uhf", "ump2"),
            charge=charge,
            multiplicity=multiplicity,
            properties=("energy", "forces"),
        )
    finally:
        calculator.clear_cache()
    expected = independent_components(
        basis, charge, multiplicity, auxiliary=auxiliary, full_reference=full_reference
    )
    for method, result in actual.items():
        assert result.executed_backend == (
            "cuda" if device == "cuda" else "cpu_reference"
        )
        assert result.energy == pytest.approx(expected[method], abs=1e-8)
    standalone = Calculator(**{**options, "method": "ump2"})
    try:
        # Match the grouped request's UHF-force lifetime as well as its frame.
        perturbation = standalone.singlepoint_components(
            ATOMS,
            companions=("uhf",),
            charge=charge,
            multiplicity=multiplicity,
            properties=("energy", "forces"),
        )["ump2"]
    finally:
        standalone.clear_cache()
    assert perturbation.energy == pytest.approx(actual["ump2"].energy, abs=1e-10)
    # Grouped and standalone MP2 use the same physical frame/provider. A fitted
    # source must be charged once in both paths, on CPU as well as CUDA.
    assert perturbation.correlation is not None
    assert actual["ump2"].correlation is not None
    assert (
        actual["ump2"].correlation.numeric_capacity_bytes
        == perturbation.correlation.numeric_capacity_bytes
    )
    assert (
        actual["ump2"].correlation.planned_endpoint_peak_bytes
        == perturbation.correlation.planned_endpoint_peak_bytes
    )
    np.testing.assert_allclose(
        perturbation.forces, actual["ump2"].forces, atol=2e-9, rtol=0
    )
    step = 2e-4
    for atom_index, axis in ((0, 0), (1, 2), (2, 1)):
        displaced = []
        for direction in (1, -1):
            atoms = [(symbol, list(position)) for symbol, position in ATOMS]
            atoms[atom_index][1][axis] += direction * step
            displaced.append(
                independent_components(
                    basis, charge, multiplicity, tuple(atoms), auxiliary, full_reference
                )
            )
        for method, result in actual.items():
            force = -(displaced[0][method] - displaced[1][method]) / (2 * step)
            assert result.forces[atom_index][axis] == pytest.approx(force, abs=3e-7)
            np.testing.assert_allclose(
                np.sum(result.forces, axis=0), 0, atol=2e-9, rtol=0
            )


@pytest.mark.parametrize("method", ("uccsd", "uccsd(t)"))
@pytest.mark.parametrize("charge,multiplicity", ((0, 2), (1, 3)))
def test_open_shell_analytic_force_against_independent_energy_differences(
    compact_bases: tuple[CBSBasis, CBSBasis],
    method: str,
    charge: int,
    multiplicity: int,
) -> None:
    """Re-converge the independent reference/CC at each displaced geometry.

    The doublet has a nonzero (T) correction; the triplet exercises an empty
    beta occupied space. These are analytic production forces, not a Python
    finite-difference execution path.
    """
    basis = compact_bases[0].basis
    calculator = Calculator(
        method=method,
        device="cpu",
        basis=basis,
        initial_guess=None,
        max_iterations=300,
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
        ccsd_max_iterations=200,
        ccsd_energy_tolerance=1e-13,
        ccsd_residual_tolerance=1e-11,
    )
    actual = calculator.singlepoint(
        ATOMS, charge=charge, multiplicity=multiplicity, properties=("energy", "forces")
    )
    np.testing.assert_allclose(np.sum(actual.forces, axis=0), 0, atol=2e-9, rtol=0)
    step = 2e-4
    for atom, axis in ((0, 0), (1, 1), (2, 2)):
        energies = []
        for sign in (-1, 1):
            displaced = [(symbol, list(position)) for symbol, position in ATOMS]
            displaced[atom][1][axis] += sign * step
            energies.append(
                independent_components(basis, charge, multiplicity, tuple(displaced))[
                    method
                ]
            )
        expected = -(energies[1] - energies[0]) / (2 * step)
        np.testing.assert_allclose(
            actual.forces[atom, axis], expected, atol=2e-7, rtol=0
        )
    assert actual.correlation.force_provenance_flags == 7


def test_complete_open_shell_cbs_analytic_force(
    compact_bases: tuple[CBSBasis, CBSBasis],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Complete shared-reference force groups obey the independently weighted energy."""

    def forbidden_component_dispatch(*_args: object, **_kwargs: object) -> None:
        pytest.fail("conventional CPU CBS used the Python component loop")

    monkeypatch.setattr(
        Calculator, "singlepoint_components", forbidden_component_dispatch
    )
    monkeypatch.setattr(Calculator, "singlepoint", forbidden_component_dispatch)
    calculator = CCSDTCBSCalculator(
        compact_bases,
        device="cpu",
        calculator_options={
            "initial_guess": None,
            "max_iterations": 300,
            "energy_tolerance": 1e-13,
            "density_tolerance": 1e-11,
            "ccsd_max_iterations": 200,
            "ccsd_energy_tolerance": 1e-13,
            "ccsd_residual_tolerance": 1e-11,
        },
    )
    actual = calculator.singlepoint(ATOMS, multiplicity=2)
    step = 2e-4
    energies = []
    for sign in (-1, 1):
        displaced = [(symbol, list(position)) for symbol, position in ATOMS]
        displaced[1][1][0] += sign * step
        components = [
            independent_components(record.basis, 0, 2, tuple(displaced))
            for record in compact_bases
        ]
        hf_ratio = math.exp(1.63)
        hf = (hf_ratio * components[1]["uhf"] - components[0]["uhf"]) / (hf_ratio - 1)
        mp2 = sum(
            weight * (values["ump2"] - values["uhf"])
            for weight, values in zip((-8 / 19, 27 / 19), components, strict=True)
        )
        energies.append(hf + mp2 + components[0]["uccsd(t)"] - components[0]["ump2"])
    np.testing.assert_allclose(
        actual.forces[1, 0],
        -(energies[1] - energies[0]) / (2 * step),
        atol=3e-7,
        rtol=0,
    )
    np.testing.assert_allclose(actual.forces.sum(axis=0), 0, atol=2e-9, rtol=0)


def test_fitted_open_shell_cpu_cbs_native_transaction_against_pyscf(
    compact_bases: tuple[CBSBasis, CBSBasis],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Route fitted CPU UHF/UMP2/UCCSD(T) through one native CBS transaction."""

    def forbidden_component_dispatch(*_args: object, **_kwargs: object) -> None:
        pytest.fail("fitted CPU CBS used the Python component loop")

    monkeypatch.setattr(
        Calculator, "singlepoint_components", forbidden_component_dispatch
    )
    monkeypatch.setattr(Calculator, "singlepoint", forbidden_component_dispatch)
    low, high = compact_bases
    auxiliary = high.basis
    workflow = CCSDTCBSCalculator(
        compact_bases,
        auxiliary_bases=(auxiliary, auxiliary),
        device="cpu",
        calculator_options={
            "initial_guess": None,
            "max_iterations": 300,
            "energy_tolerance": 1e-13,
            "density_tolerance": 1e-11,
            "ccsd_max_iterations": 200,
            "ccsd_energy_tolerance": 1e-13,
            "ccsd_residual_tolerance": 1e-11,
        },
    )
    result = workflow.singlepoint(
        ATOMS, multiplicity=2, properties=("energy", "forces")
    )

    low_oracle = independent_components(low.basis, 0, 2, auxiliary=auxiliary)
    high_oracle = independent_components(
        high.basis, 0, 2, auxiliary=auxiliary, include_cc=False
    )
    expected_roles = (
        low_oracle["uhf"],
        high_oracle["uhf"],
        low_oracle["ump2"],
        high_oracle["ump2"],
        low_oracle["uccsd(t)"],
        low_oracle["ump2"],
    )
    expected_by_role = {
        "hf_low": expected_roles[0],
        "hf_high": expected_roles[1],
        "mp2_low": expected_roles[2],
        "mp2_high": expected_roles[3],
        "correction_ccsdt": expected_roles[4],
        "correction_mp2": expected_roles[5],
    }
    assert result.executed_backend == "cpu_reference" and result.converged
    assert result.basis_metadata["density_fitting"] is True
    assert result.basis_metadata["auxiliary_basis_identities"] == {
        low.basis.identity: auxiliary.identity,
        high.basis.identity: auxiliary.identity,
    }
    assert len(result.execution_groups) == 2
    results_by_method = {
        component.method: component.result for component in result.components
    }
    assert results_by_method["ump2"].correlation is not None
    assert results_by_method["uccsd(t)"].correlation is not None
    assert results_by_method["uccsd(t)"].cc_performance is not None
    for component in result.components:
        for role in component.roles:
            assert component.result.energy == pytest.approx(
                expected_by_role[role], abs=1e-8
            )
    assert result.energy == pytest.approx(
        sum(
            coefficient * energy
            for coefficient, energy in zip(
                workflow._plan.coefficients, expected_roles, strict=True
            )
        ),
        abs=1e-8,
    )

    def oracle_composite_energy(atoms: tuple) -> float:
        low_values = independent_components(low.basis, 0, 2, atoms, auxiliary=auxiliary)
        high_values = independent_components(
            high.basis, 0, 2, atoms, auxiliary=auxiliary, include_cc=False
        )
        role_values = (
            low_values["uhf"],
            high_values["uhf"],
            low_values["ump2"],
            high_values["ump2"],
            low_values["uccsd(t)"],
            low_values["ump2"],
        )
        return sum(
            coefficient * energy
            for coefficient, energy in zip(
                workflow._plan.coefficients, role_values, strict=True
            )
        )

    step = 2e-4
    displaced_energies = []
    for direction in (-1, 1):
        displaced = [(symbol, list(position)) for symbol, position in ATOMS]
        displaced[1][1][0] += direction * step
        displaced_energies.append(oracle_composite_energy(tuple(displaced)))
    expected_force = -(displaced_energies[1] - displaced_energies[0]) / (2 * step)
    np.testing.assert_allclose(result.forces[1, 0], expected_force, atol=8e-7, rtol=0)
    np.testing.assert_allclose(result.forces.sum(axis=0), 0, atol=2e-8, rtol=0)

    singlet_h2 = (("H", (0.0, 0.0, 0.0)), ("H", (1.4, 0.0, 0.0)))
    with pytest.raises(NotImplementedError, match="only unrestricted"):
        workflow.singlepoint(singlet_h2, multiplicity=1, properties=("energy",))

    with pytest.raises(NotImplementedError, match="hf_reference='exact'"):
        CCSDTCBSCalculator(
            compact_bases,
            auxiliary_bases=(auxiliary, auxiliary),
            device="cpu",
            hf_reference="df",
        )

    with pytest.raises(NotImplementedError, match="external ResourceBudget"):
        CCSDTCBSCalculator(
            compact_bases,
            auxiliary_bases=(auxiliary, auxiliary),
            device="cpu",
            calculator_options={"resource_budget": ResourceBudget()},
        )


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_FITTED_CPU_CBS_PHYSICAL_TEST") != "1",
    reason="requires opt-in physical fitted CPU CBS endpoint qualification",
)
def test_physical_fitted_open_shell_cpu_cbs_against_independent_oracle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Qualify fitted CPU CBS energies on physical BH+ cc-pV(D,T)Z."""
    from tools.generativeqc_validation.correlation_df_oracle import basis_snapshot

    atoms = (("B", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 2.3)))
    elements = (1, 5)
    orbital_bases = tuple(
        basis_snapshot(name, elements) for name in ("cc-pvdz", "cc-pvtz")
    )
    auxiliary_bases = tuple(
        basis_snapshot(name, elements) for name in ("cc-pvdz-jkfit", "cc-pvtz-jkfit")
    )
    bases = tuple(
        CBSBasis(basis, cardinal)
        for basis, cardinal in zip(orbital_bases, (2, 3), strict=True)
    )
    workflow = CCSDTCBSCalculator(
        bases,
        auxiliary_bases=auxiliary_bases,
        device="cpu",
        policy="standard",
        calculator_options={
            "max_iterations": 250,
            "ccsd_max_iterations": 180,
            "correlation_memory_budget_bytes": 2 << 30,
        },
    )

    def forbidden_component_dispatch(*_args: object, **_kwargs: object) -> None:
        pytest.fail("physical fitted CPU CBS used the Python component loop")

    monkeypatch.setattr(
        Calculator, "singlepoint_components", forbidden_component_dispatch
    )
    monkeypatch.setattr(Calculator, "singlepoint", forbidden_component_dispatch)
    result = workflow.singlepoint(
        atoms, charge=1, multiplicity=2, properties=("energy",)
    )

    def oracle(geometry: tuple) -> dict[str, float]:
        low = independent_components(
            orbital_bases[0], 1, 2, geometry, auxiliary=auxiliary_bases[0]
        )
        high = independent_components(
            orbital_bases[1],
            1,
            2,
            geometry,
            auxiliary=auxiliary_bases[1],
            include_cc=False,
        )
        return {
            "hf_low": low["uhf"],
            "hf_high": high["uhf"],
            "mp2_low": low["ump2"],
            "mp2_high": high["ump2"],
            "correction_ccsdt": low["uccsd(t)"],
            "correction_mp2": low["ump2"],
        }

    expected_roles = oracle(atoms)
    actual_roles = {
        role: component.result.energy
        for component in result.components
        for role in component.roles
    }
    assert result.converged and result.executed_backend == "cpu_reference"
    assert result.basis_metadata["density_fitting"] is True
    assert result.basis_metadata["auxiliary_basis_identities"] == {
        basis.basis.identity: auxiliary.identity
        for basis, auxiliary in zip(bases, auxiliary_bases, strict=True)
    }
    assert len(result.execution_groups) == 2
    assert actual_roles.keys() == expected_roles.keys()
    for role, energy in expected_roles.items():
        assert actual_roles[role] == pytest.approx(energy, abs=3e-8)
    expected_composite = sum(
        coefficient * expected_roles[role]
        for coefficient, role in zip(
            workflow._plan.coefficients,
            (
                "hf_low",
                "hf_high",
                "mp2_low",
                "mp2_high",
                "correction_ccsdt",
                "correction_mp2",
            ),
            strict=True,
        )
    )
    assert result.energy == pytest.approx(expected_composite, abs=3e-8)
    assert all(component.result.converged for component in result.components)
    assert result.forces is None


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_native_unrestricted_cbs_transaction_against_pyscf(
    compact_bases: tuple[CBSBasis, CBSBasis],
    device: str,
) -> None:
    """Exercise native UHF/UMP2/UCCSD(T) grouping against independent PySCF."""
    from generativeqc._cbs_plan import native_cbs_execute

    if device == "cuda":
        if os.environ.get("GENERATIVEQC_OPEN_SHELL_CUDA_TEST") != "1":
            pytest.skip("real CUDA endpoint qualification must run under Slurm")
        assert os.environ.get("SLURM_JOB_ID")

    workflow = CCSDTCBSCalculator(
        compact_bases,
        device=device,
        calculator_options={
            "initial_guess": None,
            "max_iterations": 300,
            "energy_tolerance": 1e-13,
            "density_tolerance": 1e-11,
            "ccsd_max_iterations": 200,
            "ccsd_energy_tolerance": 1e-13,
            "ccsd_residual_tolerance": 1e-11,
        },
    )
    basis_slots = (
        compact_bases[0].basis,
        compact_bases[1].basis,
        workflow.correction_basis,
    )
    identities = tuple(basis.identity for basis in basis_slots)
    schedule = workflow._schedules[1]
    atoms = tuple(Atom.from_value(atom) for atom in ATOMS)
    options = dict(workflow._options)
    options.pop("_correlation_convergence_budget", None)
    calculators = tuple(
        Calculator(
            method=group.components[0].method,
            basis=basis_slots[group.basis_slot],
            device=device,
            precision="fp64",
            **options,
        )
        for group in schedule
    )
    library = calculators[0]._library
    context = ctypes.c_void_p()
    context_descriptor = calculators[0]._context_descriptor()
    _native.check(
        library,
        library.generativeqc_context_create(
            ctypes.byref(context_descriptor), ctypes.byref(context)
        ),
    )
    systems = []
    try:
        group_inputs = []
        for calculator in calculators:
            system = calculator._create_native_system(context, atoms, 0, 2)
            systems.append(system)
            method = calculator._method_descriptor(systems=(atoms,))
            group_inputs.append((system, method))
        receipt = native_cbs_execute(
            library,
            context,
            workflow._plan,
            identities,
            tuple(group_inputs),
            unrestricted=True,
            fitted=False,
        )
    finally:
        for system in reversed(systems):
            library.generativeqc_system_destroy(system)
        library.generativeqc_context_destroy(context)

    assert receipt.forces is None
    low_oracle = independent_components(compact_bases[0].basis, 0, 2)
    high_oracle = independent_components(compact_bases[1].basis, 0, 2, include_cc=False)
    expected_roles = (
        low_oracle["uhf"],
        high_oracle["uhf"],
        low_oracle["ump2"],
        high_oracle["ump2"],
        low_oracle["uccsd(t)"],
        low_oracle["ump2"],
    )
    assert len(receipt.groups) == 2
    for summary, expected in zip(receipt.components, expected_roles, strict=True):
        assert summary.executed_backend == (
            _native.BACKEND_CUDA if device == "cuda" else _native.BACKEND_CPU_REFERENCE
        )
        assert summary.energy == pytest.approx(expected, abs=1e-8)
    assert receipt.energies[0] == pytest.approx(
        sum(
            weight * energy
            for weight, energy in zip(
                workflow._plan.coefficients, expected_roles, strict=True
            )
        ),
        abs=1e-8,
    )


@pytest.mark.parametrize("density_fitting", ("none", "correlation_cuda", "full_cuda"))
@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_open_shell_force_above_twelve_aos(density_fitting: str, device: str) -> None:
    """A charged 14-AO LiH doublet tests nonzero forces and d-shell response."""
    if device == "cuda" and os.environ.get("GENERATIVEQC_OPEN_SHELL_CUDA_TEST") != "1":
        pytest.skip("real CUDA endpoint qualification must run under Slurm")
    atoms = (("Li", (0.0, 0.0, 0.0)), ("H", (0.2, 0.0, 3.0)))
    template = CBSBasis("sto-3g", 2).basis
    lithium = replace(
        template.by_element[3],
        shells=tuple(
            BasisShell(angular, (str(exponent),), (("1",),))
            for angular, exponent in ((0, 2.3), (0, 0.4), (1, 0.8), (2, 0.7), (1, 0.16))
        ),
    )
    hydrogen = replace(
        template.by_element[1], shells=(BasisShell(0, ("0.5",), (("1",),)),)
    )
    basis = replace(
        template,
        name="open-shell-force-14-ao",
        elements=(hydrogen, lithium),
        representation="spherical",
    )
    calculator = Calculator(
        method="uccsd(t)",
        device=device,
        basis=basis,
        initial_guess=None,
        density_fitting=density_fitting,
        auxiliary_basis=basis if density_fitting != "none" else None,
        correlation_memory_budget_bytes=1 << 30,
        max_iterations=300,
        energy_tolerance=1e-13,
        density_tolerance=1e-11,
        ccsd_max_iterations=200,
        ccsd_energy_tolerance=1e-13,
        ccsd_residual_tolerance=1e-11,
    )
    try:
        actual = calculator.singlepoint(
            atoms, charge=1, multiplicity=2, properties=("energy", "forces")
        )
    finally:
        calculator.clear_cache()
    step = 2e-4
    energies = []
    for sign in (-1, 1):
        displaced = [(symbol, list(position)) for symbol, position in atoms]
        displaced[1][1][2] += sign * step
        energies.append(
            independent_components(
                basis,
                1,
                2,
                tuple(displaced),
                auxiliary=basis if density_fitting != "none" else None,
                full_reference=density_fitting == "full_cuda",
            )["uccsd(t)"]
        )
    assert abs(actual.forces[1, 2]) > 1e-4
    np.testing.assert_allclose(
        actual.forces[1, 2],
        -(energies[1] - energies[0]) / (2 * step),
        atol=3e-7,
        rtol=0,
    )
    np.testing.assert_allclose(actual.forces.sum(axis=0), 0, atol=2e-9, rtol=0)


@pytest.mark.parametrize("charge,multiplicity", ((0, 2), (1, 3)))
@pytest.mark.parametrize("policy", ("standard", "tight"))
def test_complete_open_shell_cbs_against_independent_oracle(
    compact_bases: tuple[CBSBasis, CBSBasis],
    monkeypatch: pytest.MonkeyPatch,
    charge: int,
    multiplicity: int,
    policy: str,
) -> None:
    """Qualify neutral doublets and ionic, empty-beta triplets without fallback."""
    references = {
        record.basis.identity: independent_components(
            record.basis, charge, multiplicity
        )
        for record in compact_bases
    }
    original_import = builtins.__import__

    def guarded_import(name: str, *arguments: Any, **keywords: Any) -> Any:
        if name.startswith(
            ("pyscf", "tools.generativeqc_cc", "generativeqc_compiler.cc")
        ):
            raise AssertionError(f"production CBS imported a reference owner: {name}")
        return original_import(name, *arguments, **keywords)

    workflow = CCSDTCBSCalculator(compact_bases, policy=policy)
    with monkeypatch.context() as guarded:
        guarded.setattr(builtins, "__import__", guarded_import)
        result = workflow.singlepoint(
            ATOMS, charge=charge, multiplicity=multiplicity, properties=("energy",)
        )
    low, high = [references[record.basis.identity] for record in compact_bases]
    if multiplicity == 2:
        assert abs(low["triples"]) > 1e-6
    ratio = math.exp(-1.63)
    hf_weights = (-ratio / (1 - ratio), 1 / (1 - ratio))
    mp2_weights = (-8 / 19, 27 / 19)
    expected_hf = sum(
        weight * reference["uhf"]
        for weight, reference in zip(hf_weights, (low, high), strict=True)
    )
    expected_mp2 = sum(
        weight * (reference["ump2"] - reference["uhf"])
        for weight, reference in zip(mp2_weights, (low, high), strict=True)
    )
    expected_delta = low["uccsd(t)"] - low["ump2"]
    tolerance = 1e-7 if policy == "standard" else 1e-8
    assert result.hf_energy == pytest.approx(expected_hf, abs=tolerance)
    assert result.mp2_correlation_energy == pytest.approx(expected_mp2, abs=tolerance)
    assert result.delta_ccsdt_energy == pytest.approx(expected_delta, abs=tolerance)
    assert result.energy == pytest.approx(
        expected_hf + expected_mp2 + expected_delta, abs=tolerance
    )
    assert result.converged and result.executed_backend == "cpu_reference"
    assert result.forces is None
    for component in result.components:
        assert component.result.energy == pytest.approx(
            references[component.basis_identity][component.method], abs=tolerance
        )
        assert component.result.forces is None
        if component.method != "uhf":
            assert component.result.correlation.reference_energy == next(
                other.result.energy
                for other in result.components
                if other.basis_identity == component.basis_identity
                and other.method == "uhf"
            )


@pytest.mark.parametrize("method", ("ump2", "uccsd(t)"))
def test_unrestricted_default_companion_and_spin_identity(method: str) -> None:
    """Default companions follow the owner's spin; restricted names are refused."""
    calculator = Calculator(method=method, basis="sto-3g", initial_guess=None)
    try:
        results = calculator.singlepoint_components(
            [("Li", (0.0, 0.0, 0.0))], multiplicity=2, properties=("energy",)
        )
        assert set(results) == {method, "uhf"}
        assert results[method].correlation.reference_energy == results["uhf"].energy
        if method == "uccsd(t)":
            grouped = calculator.singlepoint_components(
                [("Li", (0.0, 0.0, 0.0))],
                multiplicity=2,
                properties=("energy",),
                companions=("uhf", "ump2"),
            )
            assert grouped[method].correlation.planned_endpoint_peak_bytes >= max(
                grouped[method].correlation.numeric_capacity_bytes,
                grouped["ump2"].correlation.numeric_capacity_bytes,
            )
        with pytest.raises(ValueError, match="companion"):
            calculator.singlepoint_components(
                ATOMS, companions=("rhf",), multiplicity=2
            )
    finally:
        calculator.clear_cache()


@pytest.mark.parametrize(
    "options,error",
    (
        ({"ccsd_max_iterations": 1}, RuntimeError),
        ({"mp2_denominator_threshold": 100.0}, RuntimeError),
    ),
)
def test_unrestricted_failed_group_publishes_nothing(
    compact_bases: tuple[CBSBasis, CBSBasis],
    monkeypatch: pytest.MonkeyPatch,
    options: dict,
    error: type[Exception],
) -> None:
    """A failed CC or MP2 companion must not export even a successful UHF subset."""
    calculator = Calculator(method="uccsd(t)", basis=compact_bases[0].basis, **options)
    library = calculator._library
    native_execute = library.generativeqc_calculation_execute_components_v1
    observed = []

    def execute(owner: object, *outputs: object) -> int:
        descriptors = [
            ctypes.cast(value, ctypes.POINTER(_native.ResultDescriptor)).contents
            for value in outputs
        ]
        for descriptor in descriptors:
            descriptor.energy = 123.0
        status = native_execute(owner, *outputs)
        assert status != _native.STATUS_SUCCESS
        assert all(descriptor.energy == 123.0 for descriptor in descriptors)
        assert (
            library.generativeqc_calculation_get_mp2_component_diagnostic_v1(
                owner, None
            )
            == _native.STATUS_NOT_IMPLEMENTED
        )
        observed.append(status)
        return status

    with monkeypatch.context() as wrapped:
        wrapped.setattr(
            library, "generativeqc_calculation_execute_components_v1", execute
        )
        try:
            with pytest.raises(error):
                calculator.singlepoint_components(
                    ATOMS,
                    companions=("uhf", "ump2"),
                    multiplicity=2,
                    properties=("energy",),
                )
        finally:
            calculator.clear_cache()
    assert observed
    recovered = CCSDTCBSCalculator(compact_bases).singlepoint(
        ATOMS, multiplicity=2, properties=("energy",)
    )
    assert recovered.converged and np.isfinite(recovered.energy)


def test_ump2_companions_publish_matching_uhf_forces() -> None:
    """Companion forces complete on the same physical unrestricted reference."""
    calculator = Calculator(method="ump2", basis="sto-3g", initial_guess=None)
    try:
        forced = calculator.singlepoint_components(
            [("Li", (0.0, 0.0, 0.0))],
            multiplicity=2,
            properties=("energy", "forces"),
        )
        assert set(forced) == {"ump2", "uhf"}
        for result in forced.values():
            np.testing.assert_allclose(result.forces, 0, atol=1e-10, rtol=0)
        results = calculator.singlepoint_components(
            [("Li", (0.0, 0.0, 0.0))], multiplicity=2, properties=("energy",)
        )
        assert all(
            result.converged and result.forces is None for result in results.values()
        )
    finally:
        calculator.clear_cache()


def test_open_shell_force_admission_failure_preserves_energy_replay(
    compact_bases: tuple[CBSBasis, CBSBasis],
) -> None:
    """An energy-sized reservation cannot publish an unadmitted force endpoint."""
    options = {
        "method": "uccsd(t)",
        "basis": compact_bases[0].basis,
        "initial_guess": None,
        "ccsd_max_iterations": 200,
    }
    baseline = Calculator(**options)
    try:
        expected = baseline.singlepoint(ATOMS, multiplicity=2)
    finally:
        baseline.clear_cache()
    bounded = Calculator(
        **options,
        correlation_memory_budget_bytes=expected.correlation.numeric_capacity_bytes,
    )
    try:
        before = bounded.singlepoint(ATOMS, multiplicity=2)
        with pytest.raises(RuntimeError, match="budget"):
            bounded.singlepoint(ATOMS, multiplicity=2, properties=("energy", "forces"))
        recovered = bounded.singlepoint(ATOMS, multiplicity=2)
        assert before.energy == pytest.approx(recovered.energy, abs=1e-13)
        assert recovered.forces is None and recovered.converged
    finally:
        bounded.clear_cache()


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_OPEN_SHELL_CUDA_TEST") != "1",
    reason="real CUDA endpoint qualification must run under Slurm",
)
@pytest.mark.parametrize("charge,multiplicity", ((1, 1), (0, 2), (1, 3)))
def test_cuda_complete_cbs_native_force_parity(
    compact_bases: tuple[CBSBasis, CBSBasis],
    charge: int,
    multiplicity: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Qualify native-only restricted, unequal-spin and empty-beta force paths."""
    assert os.environ.get("SLURM_JOB_ID")
    options = {
        "initial_guess": None,
        "max_iterations": 300,
        "energy_tolerance": 1e-13,
        "density_tolerance": 1e-11,
        "ccsd_max_iterations": 200,
        "ccsd_energy_tolerance": 1e-13,
        "ccsd_residual_tolerance": 1e-11,
        "correlation_memory_budget_bytes": 1 << 30,
    }
    expected = CCSDTCBSCalculator(
        compact_bases, device="cpu", calculator_options=options
    ).singlepoint(ATOMS, charge=charge, multiplicity=multiplicity)

    def reject_legacy_group(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("ordinary CUDA CBS must execute through the native transaction")

    monkeypatch.setattr(Calculator, "singlepoint_components", reject_legacy_group)
    actual = CCSDTCBSCalculator(
        compact_bases, device="cuda", calculator_options=options
    ).singlepoint(ATOMS, charge=charge, multiplicity=multiplicity)
    np.testing.assert_allclose(actual.energy, expected.energy, atol=1e-9, rtol=0)
    np.testing.assert_allclose(actual.forces, expected.forces, atol=2e-8, rtol=0)
    for component in actual.components:
        assert component.result.executed_backend == "cuda"
        assert component.result.forces is not None


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_OPEN_SHELL_CUDA_TEST") != "1",
    reason="real CUDA endpoint qualification must run under Slurm",
)
def test_open_shell_cuda_convergence_failure_recovery(
    compact_bases: tuple[CBSBasis, CBSBasis],
) -> None:
    """Release device graph owners after an unpublished, unconverged CC parent."""
    options = {
        "method": "uccsd(t)",
        "device": "cuda",
        "basis": compact_bases[0].basis,
        "initial_guess": None,
        "correlation_memory_budget_bytes": 1 << 30,
        "ccsd_max_iterations": 1,
    }
    failing = Calculator(**options)
    try:
        for _attempt in range(2):
            with pytest.raises(RuntimeError, match="converg"):
                failing.singlepoint(
                    ATOMS, multiplicity=2, properties=("energy", "forces")
                )
    finally:
        failing.clear_cache()
    recovered = Calculator(**{**options, "ccsd_max_iterations": 200})
    try:
        result = recovered.singlepoint(
            ATOMS, multiplicity=2, properties=("energy", "forces")
        )
        assert result.converged and np.isfinite(result.forces).all()
        assert result.executed_backend == "cuda"
    finally:
        recovered.clear_cache()


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_OPEN_SHELL_CUDA_TEST") != "1",
    reason="real CUDA endpoint qualification must run under Slurm",
)
@pytest.mark.parametrize("preconvergence", ("auto", "mixed", "fp64"))
@pytest.mark.parametrize("hf_reference", ("exact", "df"))
def test_restricted_cuda_df_cbs_preserves_native_arithmetic_receipts(
    compact_bases: tuple[CBSBasis, CBSBasis],
    preconvergence: str,
    hf_reference: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep CC/Lambda request and execution distinct after changing the driver."""
    assert os.environ.get("SLURM_JOB_ID")
    auxiliary = compact_bases[1].basis
    workflow = CCSDTCBSCalculator(
        compact_bases,
        device="cuda",
        auxiliary_bases=(auxiliary,) * 2,
        hf_reference=hf_reference,
        policy="tight",
        preconvergence=preconvergence,
        calculator_options={
            "initial_guess": None,
            "correlation_memory_budget_bytes": 1 << 30,
        },
    )

    def reject_legacy_group(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("restricted fitted CUDA CBS must use the native transaction")

    monkeypatch.setattr(Calculator, "singlepoint_components", reject_legacy_group)
    result = workflow.singlepoint(ATOMS, charge=1)
    energy_only = workflow.singlepoint(ATOMS, charge=1, properties=("energy",))
    assert result.executed_backend == energy_only.executed_backend == "cuda"
    assert energy_only.energy == pytest.approx(result.energy, abs=1e-10)
    assert energy_only.forces is None
    assert energy_only.convergence["lambda_arithmetic"] == "not_requested"

    def independent_energy(atoms: tuple) -> float:
        oracles = {
            record.basis.identity: independent_components(
                record.basis,
                1,
                1,
                atoms,
                auxiliary,
                hf_reference == "df",
                restricted=True,
                include_cc=index == 0,
            )
            for index, record in enumerate(compact_bases)
        }
        return math.fsum(
            component.coefficient
            * oracles[component.basis_identity][component.method.removeprefix("df-")]
            for component in result.components
        )

    assert result.energy == pytest.approx(independent_energy(ATOMS), abs=1e-8)
    step = 6e-5
    direction = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    displaced = [
        independent_energy(
            tuple(
                (symbol, np.asarray(position) + sign * step * delta)
                for (symbol, position), delta in zip(ATOMS, direction, strict=True)
            )
        )
        for sign in (-1, 1)
    ]
    assert -np.vdot(result.forces, direction) == pytest.approx(
        (displaced[1] - displaced[0]) / (2 * step), abs=3e-7
    )
    performance = next(
        component.result.cc_performance
        for component in result.components
        if component.method == "df-ccsd(t)"
    )
    assert performance is not None
    if preconvergence == "mixed":
        assert performance.ccsd_fp32_requested is True
        assert performance.lambda_fp32_requested is True
    elif preconvergence == "fp64":
        assert performance.ccsd_fp32_requested is False
        assert performance.lambda_fp32_requested is False


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_OPEN_SHELL_CUDA_TEST") != "1",
    reason="real CUDA endpoint qualification must run under Slurm",
)
@pytest.mark.parametrize("hf_reference", ("exact", "df"))
@pytest.mark.parametrize("auxiliary_g", (False, True))
def test_open_shell_cuda_df_complete_cbs_force(
    compact_bases: tuple[CBSBasis, CBSBasis],
    hf_reference: str,
    auxiliary_g: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Qualify the complete fitted composite against independently fitted energies."""
    assert os.environ.get("SLURM_JOB_ID")
    auxiliary = compact_bases[1].basis
    if auxiliary_g:
        element = auxiliary.by_element[1]
        auxiliary = replace(
            auxiliary,
            elements=(
                replace(
                    element,
                    shells=(
                        *element.shells,
                        BasisShell(4, ("0.65", "1.8"), (("0.8", "-0.1"),)),
                    ),
                ),
            ),
        )
    workflow = CCSDTCBSCalculator(
        compact_bases,
        device="cuda",
        auxiliary_bases=(auxiliary, auxiliary),
        hf_reference=hf_reference,
        policy="tight",
        calculator_options={
            "initial_guess": None,
            "max_iterations": 300,
            "energy_tolerance": 1e-13,
            "density_tolerance": 1e-11,
            "ccsd_max_iterations": 200,
            "ccsd_energy_tolerance": 1e-13,
            "ccsd_residual_tolerance": 1e-11,
            "correlation_memory_budget_bytes": 1 << 30,
        },
    )

    def reject_legacy_group(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("open-shell fitted CUDA CBS must use the native transaction")

    monkeypatch.setattr(Calculator, "singlepoint_components", reject_legacy_group)
    actual = workflow.singlepoint(ATOMS, multiplicity=2)

    def oracle(atoms: tuple) -> list[dict]:
        return [
            independent_components(
                record.basis, 0, 2, atoms, auxiliary, hf_reference == "df"
            )
            for record in compact_bases
        ]

    def composite(values: list[dict]) -> float:
        ratio = math.exp(-1.63)
        return (
            (values[1]["uhf"] - ratio * values[0]["uhf"]) / (1 - ratio)
            + sum(
                weight * (entry["ump2"] - entry["uhf"])
                for weight, entry in zip((-8 / 19, 27 / 19), values, strict=True)
            )
            + values[0]["uccsd(t)"]
            - values[0]["ump2"]
        )

    values = oracle(ATOMS)
    assert actual.energy == pytest.approx(composite(values), abs=1e-8)
    for component in actual.components:
        index = int(component.basis_identity == compact_bases[1].basis.identity)
        assert component.result.energy == pytest.approx(
            values[index][component.method], abs=1e-8
        )
    direction = np.random.default_rng(3029).normal(size=(len(ATOMS), 3))
    direction -= direction.mean(axis=0)
    direction /= np.linalg.norm(direction)
    for step in (2e-4, 6e-5):
        displaced = [
            oracle(
                tuple(
                    (symbol, np.asarray(position) + sign * step * shift)
                    for (symbol, position), shift in zip(ATOMS, direction, strict=True)
                )
            )
            for sign in (-1, 1)
        ]
        assert -np.vdot(actual.forces, direction) == pytest.approx(
            (composite(displaced[1]) - composite(displaced[0])) / (2 * step), abs=3e-7
        )
        for component in actual.components:
            index = int(component.basis_identity == compact_bases[1].basis.identity)
            slope = (
                displaced[1][index][component.method]
                - displaced[0][index][component.method]
            ) / (2 * step)
            assert -np.vdot(component.result.forces, direction) == pytest.approx(
                slope, abs=3e-7
            )
    assert all(
        component.result.executed_backend == "cuda" for component in actual.components
    )
    replay = workflow.singlepoint(ATOMS, multiplicity=2, properties=("energy",))
    assert replay.energy == pytest.approx(actual.energy, abs=1e-10)
    assert replay.forces is None


def test_open_shell_cbs_correction_above_twelve_aos() -> None:
    """Exercise a nonzero-correlation Li doublet through the complete public CBS."""
    template = CBSBasis("sto-3g", 2).basis
    shells = tuple(
        BasisShell(angular, (str(exponent),), (("1",),))
        for angular, exponent in ((0, 2.3), (0, 0.4), (1, 0.8), (2, 0.7), (1, 0.16))
    )
    low = replace(template, name="li-13-ao", elements=(ElementBasis(3, shells),))
    high = replace(
        low,
        name="li-14-ao",
        elements=(ElementBasis(3, (*shells, BasisShell(0, ("0.08",), (("1",),)))),),
    )
    atoms = (("Li", (0.0, 0.0, 0.0)),)
    low_reference = independent_components(low, 0, 2, atoms)
    high_reference = independent_components(high, 0, 2, atoms)
    assert abs(low_reference["uccsd(t)"] - low_reference["uhf"]) > 1e-5
    workflow = CCSDTCBSCalculator((CBSBasis(low, 2), CBSBasis(high, 3)), policy="tight")
    result = workflow.singlepoint(atoms, multiplicity=2, properties=("energy",))
    ratio = math.exp(-1.63)
    expected = (
        (-ratio * low_reference["uhf"] + high_reference["uhf"]) / (1 - ratio)
        - (8 / 19) * (low_reference["ump2"] - low_reference["uhf"])
        + (27 / 19) * (high_reference["ump2"] - high_reference["uhf"])
        + low_reference["uccsd(t)"]
        - low_reference["ump2"]
    )
    assert result.converged and result.executed_backend == "cpu_reference"
    assert result.energy == pytest.approx(expected, abs=1e-8)


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_OPEN_SHELL_CUDA_TEST") != "1",
    reason="requires allocated native open-shell CUDA qualification",
)
@pytest.mark.parametrize("cardinal", (2, 3))
@pytest.mark.parametrize("multiplicity", (2, 3))
def test_physical_hydrogen_df_ump2_force(cardinal: int, multiplicity: int) -> None:
    """Qualify DZ/TZ fitted forces, including the zero-beta triplet channel."""
    from tools.generativeqc_validation.correlation_df_oracle import basis_snapshot

    assert os.environ.get("SLURM_JOB_ID"), "real GPU tests must run through srun"
    atoms = (
        ATOMS
        if multiplicity == 2
        else (("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 0.85 / 0.529177210903)))
    )
    name = "cc-pvdz" if cardinal == 2 else "cc-pvtz"
    basis = basis_snapshot(name, (1,))
    auxiliary = basis_snapshot(name + "-jkfit", (1,))
    calc = Calculator(
        method="ump2",
        basis=basis,
        auxiliary_basis=auxiliary,
        density_fitting="full_cuda",
        device="cuda",
        initial_guess=None,
        correlation_memory_budget_bytes=32 << 30,
        max_iterations=200,
    )
    try:
        actual = calc.singlepoint(
            atoms, multiplicity=multiplicity, properties=("energy", "forces")
        )
        expected = independent_components(
            basis, 0, multiplicity, atoms, auxiliary, True
        )
        assert actual.converged and actual.executed_backend == "cuda"
        np.testing.assert_allclose(actual.energy, expected["ump2"], atol=3e-8, rtol=0)
        np.testing.assert_allclose(actual.forces.sum(axis=0), 0, atol=2e-8, rtol=0)
        step = 3e-4
        displaced = []
        for sign in (-1, 1):
            moved = [(symbol, list(position)) for symbol, position in atoms]
            moved[1][1][2] += sign * step
            displaced.append(
                independent_components(
                    basis, 0, multiplicity, tuple(moved), auxiliary, True
                )["ump2"]
            )
        np.testing.assert_allclose(
            actual.forces[1, 2],
            -(displaced[1] - displaced[0]) / (2 * step),
            atol=5e-7,
            rtol=0,
        )
    finally:
        calc.clear_cache()


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_OPEN_SHELL_CUDA_LADDER_TEST") != "1",
    reason="requires allocated physical open-shell CBS size-ladder qualification",
)
@pytest.mark.parametrize("atom_count", (2, 3, 4))
def test_physical_df_cbs_size_ladder(atom_count: int) -> None:
    """Qualify the complete requested composite, not only its fitted MP2 stage."""
    from tools.generativeqc_validation.correlation_df_oracle import basis_snapshot

    assert os.environ.get("SLURM_JOB_ID"), "real GPU tests must run through srun"
    atoms = (
        (("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 0.85 / 0.529177210903)))
        if atom_count == 2
        else ATOMS + ((("H", (1.9, 1.9, -0.2)),) if atom_count == 4 else ())
    )
    multiplicity = 2 if atom_count % 2 else 3
    bases = tuple(basis_snapshot(name, (1,)) for name in ("cc-pvdz", "cc-pvtz"))
    auxiliary = tuple(
        basis_snapshot(name + "-jkfit", (1,)) for name in ("cc-pvdz", "cc-pvtz")
    )
    calculator = CCSDTCBSCalculator(
        tuple(
            CBSBasis(basis, cardinal)
            for basis, cardinal in zip(bases, (2, 3), strict=True)
        ),
        auxiliary_bases=auxiliary,
        hf_reference="df",
        device="cuda",
        policy="standard",
        preconvergence="auto",
        calculator_options={
            "max_iterations": 200,
            "correlation_memory_budget_bytes": 32 << 30,
        },
    )
    actual = calculator.singlepoint(
        atoms, multiplicity=multiplicity, properties=("energy", "forces")
    )
    assert actual.converged and actual.executed_backend == "cuda"
    np.testing.assert_allclose(actual.forces.sum(axis=0), 0, atol=2e-8, rtol=0)

    def independent_energy(geometry: tuple) -> float:
        low, high = (
            independent_components(basis, 0, multiplicity, geometry, fit, True)
            for basis, fit in zip(bases, auxiliary, strict=True)
        )
        ratio = math.exp(-1.63)
        return (
            (-ratio * low["uhf"] + high["uhf"]) / (1 - ratio)
            + (-8 * (low["ump2"] - low["uhf"]) + 27 * (high["ump2"] - high["uhf"])) / 19
            + low["uccsd(t)"]
            - low["ump2"]
        )

    np.testing.assert_allclose(
        actual.energy, independent_energy(atoms), atol=3e-8, rtol=0
    )
    direction = np.random.default_rng(2980 + atom_count).normal(size=(atom_count, 3))
    direction -= direction.mean(axis=0)
    direction /= np.linalg.norm(direction)
    for step in (1e-3, 3e-4):
        displaced = [
            independent_energy(
                tuple(
                    (symbol, np.asarray(position) + sign * step * shift)
                    for (symbol, position), shift in zip(atoms, direction, strict=True)
                )
            )
            for sign in (-1, 1)
        ]
        np.testing.assert_allclose(
            -np.vdot(actual.forces, direction),
            (displaced[1] - displaced[0]) / (2 * step),
            atol=5e-7,
            rtol=0,
        )


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_OPEN_SHELL_AUXILIARY_G_CUDA_TEST") != "1",
    reason="requires allocated physical Na/B auxiliary-g UHF/UMP2 qualification",
)
@pytest.mark.parametrize(
    "symbol,orbital_name,auxiliary_name",
    (
        ("Na", "cc-pvdz", "def2-universal-jkfit"),
        ("B", "cc-pvtz", "cc-pvtz-jkfit"),
    ),
)
def test_physical_auxiliary_g_full_df_ump2(
    symbol: str, orbital_name: str, auxiliary_name: str
) -> None:
    """Isolate the reported failing cardinal without requiring atomic CC triples.

    The separate full-CBS gate retains the complete requested workload. Compact
    molecular CBS tests exercise nonzero CCSD(T)/MP2/HF directional responses.
    """
    from pyscf import gto

    from tools.generativeqc_validation.correlation_df_oracle import basis_snapshot

    assert os.environ.get("SLURM_JOB_ID"), "real GPU tests must run through srun"
    number = gto.charge(symbol)
    atoms = ((symbol, (0.1, -0.2, 0.3)),)
    basis = basis_snapshot(orbital_name, (number,))
    fit = basis_snapshot(auxiliary_name, (number,))
    assert max(shell.angular_momentum for shell in fit.by_element[number].shells) == 4
    owner = Calculator(
        method="ump2",
        basis=basis,
        auxiliary_basis=fit,
        density_fitting="full_cuda",
        device="cuda",
        initial_guess=None,
        correlation_memory_budget_bytes=32 << 30,
        max_iterations=300,
        energy_tolerance=1e-12,
        density_tolerance=1e-11,
    )
    try:
        actual = owner.singlepoint_components(
            atoms, companions=("uhf",), multiplicity=2, properties=("energy", "forces")
        )
    finally:
        owner.clear_cache()

    def oracle(geometry: tuple) -> dict:
        return independent_components(
            basis, 0, 2, geometry, fit, True, include_cc=False
        )

    expected = oracle(atoms)
    for method, result in actual.items():
        assert result.converged and result.executed_backend == "cuda"
        assert result.energy == pytest.approx(expected[method], abs=3e-8)
        np.testing.assert_allclose(result.forces, 0, atol=2e-8, rtol=0)
    direction = np.array([[0.3, -0.4, 0.5]])
    for step in (1e-3, 3e-4):
        values = [
            oracle(((symbol, np.asarray(atoms[0][1]) + sign * step * direction[0]),))
            for sign in (-1, 1)
        ]
        for method, result in actual.items():
            slope = (values[1][method] - values[0][method]) / (2 * step)
            assert -np.vdot(result.forces, direction) == pytest.approx(slope, abs=5e-7)


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_OPEN_SHELL_AUXILIARY_G_CBS_CUDA_TEST") != "1",
    reason="requires a long allocated physical Na/B auxiliary-g CBS qualification",
)
@pytest.mark.parametrize(
    "symbol,auxiliary_names",
    (
        ("Na", ("def2-universal-jkfit", "def2-universal-jkfit")),
        ("B", ("cc-pvdz-jkfit", "cc-pvtz-jkfit")),
    ),
)
def test_physical_auxiliary_g_full_df_cbs(
    symbol: str, auxiliary_names: tuple[str, str]
) -> None:
    """Preserve complete Na/B fitting bases and qualify the requested CBS route.

    Atomic translations check the real reproducer's force contract. The compact
    molecular g regression separately checks nonzero internal-coordinate slopes.
    Only the low cardinal requires independent CCSD(T), matching the CBS work.
    """
    from tools.generativeqc_validation.correlation_df_oracle import basis_snapshot

    assert os.environ.get("SLURM_JOB_ID"), "real GPU tests must run through srun"
    from pyscf import gto

    number = gto.charge(symbol)
    atoms = ((symbol, (0.1, -0.2, 0.3)),)
    bases = tuple(
        CBSBasis(basis_snapshot(name, (number,)), cardinal)
        for name, cardinal in zip(("cc-pvdz", "cc-pvtz"), (2, 3), strict=True)
    )
    fits = tuple(basis_snapshot(name, (number,)) for name in auxiliary_names)
    assert (
        max(
            shell.angular_momentum
            for fit in fits
            for shell in fit.by_element[number].shells
        )
        == 4
    )
    workflow = CCSDTCBSCalculator(
        bases,
        auxiliary_bases=fits,
        hf_reference="df",
        device="cuda",
        policy="tight",
        preconvergence="auto",
        calculator_options={
            "initial_guess": None,
            "max_iterations": 300,
            "ccsd_max_iterations": 200,
            "correlation_memory_budget_bytes": 32 << 30,
        },
    )
    actual = workflow.singlepoint(
        atoms, multiplicity=2, properties=("energy", "forces")
    )
    assert actual.converged and actual.executed_backend == "cuda"

    def oracle(geometry: tuple) -> list[dict]:
        return [
            independent_components(
                basis.basis, 0, 2, geometry, fit, True, include_cc=index == 0
            )
            for index, (basis, fit) in enumerate(zip(bases, fits, strict=True))
        ]

    def component_values(values: list[dict]) -> np.ndarray:
        return np.array(
            [
                values[int(component.basis_identity == bases[1].basis.identity)][
                    component.method
                ]
                for component in actual.components
            ]
        )

    expected = component_values(oracle(atoms))
    coefficients = np.array([component.coefficient for component in actual.components])
    assert actual.energy == pytest.approx(coefficients @ expected, abs=3e-8)
    for component, energy in zip(actual.components, expected, strict=True):
        assert (
            component.result.converged and component.result.executed_backend == "cuda"
        )
        assert component.result.energy == pytest.approx(energy, abs=3e-8)
        np.testing.assert_allclose(component.result.forces, 0, atol=2e-8, rtol=0)
    direction = np.array([[0.3, -0.4, 0.5]])
    for step in (1e-3, 3e-4):
        values = [
            component_values(
                oracle(
                    ((symbol, np.asarray(atoms[0][1]) + sign * step * direction[0]),)
                )
            )
            for sign in (-1, 1)
        ]
        slopes = (values[1] - values[0]) / (2 * step)
        for component, slope in zip(actual.components, slopes, strict=True):
            assert -np.vdot(component.result.forces, direction) == pytest.approx(
                slope, abs=5e-7
            )
        assert -np.vdot(actual.forces, direction) == pytest.approx(
            coefficients @ slopes, abs=5e-7
        )
