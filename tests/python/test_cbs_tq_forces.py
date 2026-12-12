"""End-to-end 3-basis (S < X < Y: TQ + DZ) CCSD(T)/CBS analytic forces and VRAM tests.

Covers:
1. Fast CPU unit and native tests verifying 3-basis linear-combination weights,
   6-role scheduling, complete Cartesian central finite differences on H2O,
   sequential group lifecycle cleanup, and error recovery.
2. Full RTX 5090 GPU end-to-end verification (gated by
   ``GENERATIVEQC_CBS_CUDA_TEST=1`` under ``srun``) for H2O, NH3, and CH2O with
   cc-pVTZ / cc-pVQZ MP2 CBS + cc-pVDZ Delta-CCSD(T), complete Cartesian central
   finite differences, independent PySCF energy cross-checks, and explicit
   bounded-VRAM / clean-release verification across all 3 sequential basis groups.
"""

from __future__ import annotations

import ctypes
import math
import os
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generativeqc import (
    Atom,
    BasisSet,
    Calculator,
    CBSBasis,
    CCSDTCBSCalculator,
    _native,
)
from generativeqc import cbs as cbs_module
from generativeqc._cbs_plan import native_cbs_execute
from generativeqc._cuda_runtime import preload_cuda_runtime_libraries
from generativeqc.basis import BasisShell

if TYPE_CHECKING:
    from collections.abc import Sequence

# Asymmetric geometries in Bohr so every Cartesian force component is exercised.
H2O_BOHR: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("O", (0.0, 0.0, 0.12)),
    ("H", (1.43, 0.05, -0.98)),
    ("H", (-1.40, -0.07, -1.04)),
)

NH3_BOHR: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("N", (0.01, -0.02, 0.24)),
    ("H", (1.76, 0.03, -0.52)),
    ("H", (-0.86, 1.54, -0.55)),
    ("H", (-0.91, -1.51, -0.49)),
)

CH2O_BOHR: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("C", (0.00, 0.01, -1.02)),
    ("O", (0.02, -0.01, 1.28)),
    ("H", (1.77, 0.06, -2.14)),
    ("H", (-1.75, -0.04, -2.18)),
)

GPU_MOLECULES: dict[str, tuple[tuple[str, tuple[float, float, float]], ...]] = {
    "H2O": H2O_BOHR,
    "NH3": NH3_BOHR,
    "CH2O": CH2O_BOHR,
}


def _displace_atom(
    atoms: Sequence[tuple[str, tuple[float, float, float]]],
    atom_index: int,
    axis: int,
    delta: float,
) -> tuple[tuple[str, tuple[float, float, float]], ...]:
    """Return a copy of ``atoms`` with one Cartesian coordinate shifted by ``delta`` Bohr."""
    displaced = []
    for index, (symbol, position) in enumerate(atoms):
        coords = list(position)
        if index == atom_index:
            coords[axis] += delta
        displaced.append((symbol, (coords[0], coords[1], coords[2])))
    return tuple(displaced)


def _cartesian_central_fd_forces(
    workflow: CCSDTCBSCalculator,
    atoms: Sequence[tuple[str, tuple[float, float, float]]],
    *,
    step: float,
    charge: int = 0,
    multiplicity: int = 1,
) -> np.ndarray:
    """Compute all 3N Cartesian forces by reconverged central energy differences."""
    fd_forces = np.empty((len(atoms), 3), dtype=np.float64)
    for atom_index in range(len(atoms)):
        for axis in range(3):
            e_plus = workflow.singlepoint(
                _displace_atom(atoms, atom_index, axis, step),
                charge=charge,
                multiplicity=multiplicity,
                properties=("energy",),
            ).energy
            e_minus = workflow.singlepoint(
                _displace_atom(atoms, atom_index, axis, -step),
                charge=charge,
                multiplicity=multiplicity,
                properties=("energy",),
            ).energy
            fd_forces[atom_index, axis] = -(e_plus - e_minus) / (2.0 * step)
    return fd_forces


def _require_allocated_cuda() -> None:
    """Gate real GPU tests behind explicit opt-in and an active Slurm allocation."""
    if os.environ.get("GENERATIVEQC_CBS_CUDA_TEST") != "1":
        pytest.skip(
            "requires explicitly allocated CUDA library "
            "(set GENERATIVEQC_CBS_CUDA_TEST=1 under srun)"
        )
    if not os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_STEP_ID") in {
        None,
        "batch",
        "extern",
    }:
        pytest.fail("real GPU CBS qualification must run through srun")


def _cuda_mem_used_bytes() -> int:
    """Return current CUDA device used bytes via libcudart cudaMemGetInfo."""
    preload_cuda_runtime_libraries()
    cudart = ctypes.CDLL("libcudart.so.12")
    cudart.cudaMemGetInfo.argtypes = [
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    cudart.cudaMemGetInfo.restype = ctypes.c_int
    free_bytes = ctypes.c_size_t()
    total_bytes = ctypes.c_size_t()
    status = cudart.cudaMemGetInfo(ctypes.byref(free_bytes), ctypes.byref(total_bytes))
    assert status == 0, f"cudaMemGetInfo failed with status {status}"
    return int(total_bytes.value - free_bytes.value)


def _create_device_resource_cap(
    library: ctypes.CDLL, limit_bytes: int, device_id: int = 0
) -> ctypes.c_void_p:
    """Create a public native CUDA numeric-cap resource ledger."""
    row = _native.DeviceResourceBuffer(limit_bytes, 4, device_id, 0, 0, 0)
    descriptor = _native.DeviceResourceDescriptor(
        ctypes.sizeof(_native.DeviceResourceDescriptor),
        _native.ABI_VERSION,
        ctypes.pointer(row),
        1,
        1,  # GENERATIVEQC_DEVICE_RESOURCE_NUMERIC_CAP
    )
    handle = ctypes.c_void_p()
    _native.check(
        library,
        library.generativeqc_device_resources_create(
            ctypes.byref(descriptor), ctypes.byref(handle)
        ),
    )
    assert handle.value
    return handle


def _read_device_resources(
    library: ctypes.CDLL, handle: ctypes.c_void_p
) -> _native.DeviceResourceDiagnostic:
    """Read a snapshot from a public native CUDA device-resource handle."""
    snapshot = _native.DeviceResourceDiagnostic(
        ctypes.sizeof(_native.DeviceResourceDiagnostic), _native.ABI_VERSION
    )
    _native.check(
        library,
        library.generativeqc_device_resources_read(handle, ctypes.byref(snapshot)),
    )
    return snapshot


def _load_tq_dz_bases(
    atoms: Sequence[tuple[str, tuple[float, float, float]]],
) -> tuple[tuple[BasisSet, BasisSet, BasisSet], tuple[BasisSet, BasisSet, BasisSet]]:
    """Load exact spherical cc-pV(T,Q,D)Z orbital and JKFIT auxiliary snapshots."""
    pytest.importorskip("pyscf")
    from tools.generativeqc_validation.correlation_df_oracle import basis_snapshot

    atomic_numbers = sorted({Atom.from_value(atom).atomic_number for atom in atoms})
    orbital_names = ("cc-pvtz", "cc-pvqz", "cc-pvdz")
    orbitals = tuple(basis_snapshot(name, atomic_numbers) for name in orbital_names)
    auxiliaries = tuple(
        basis_snapshot(f"{name}-jkfit", atomic_numbers) for name in orbital_names
    )
    return (
        (orbitals[0], orbitals[1], orbitals[2]),
        (auxiliaries[0], auxiliaries[1], auxiliaries[2]),
    )


def _run_native_cbs_with_ledger(
    workflow: CCSDTCBSCalculator,
    atoms: Sequence[tuple[str, tuple[float, float, float]]],
    *,
    limit_bytes: int,
    compute_forces: bool = True,
) -> tuple[tuple[float, ...], np.ndarray | None, _native.DeviceResourceDiagnostic]:
    """Execute one 3-basis native CBS transaction bound to a shared CUDA ledger."""
    geometry = tuple(Atom.from_value(atom) for atom in atoms)
    basis_slots = (
        workflow.mp2_bases[0].basis,
        workflow.mp2_bases[1].basis,
        workflow.correction_basis,
    )
    identities = tuple(basis.identity for basis in basis_slots)
    schedule = workflow._schedules[0]
    calculators: list[Calculator] = []
    library: ctypes.CDLL | None = None
    context = ctypes.c_void_p()
    ledger = ctypes.c_void_p()
    systems: list[ctypes.c_void_p] = []
    auxiliaries: list[ctypes.c_void_p] = []
    try:
        for group in schedule:
            basis = basis_slots[group.basis_slot]
            primary = group.components[0].method
            group_options = {
                **workflow._options,
                **cbs_module._cbs_preconvergence_options(workflow, primary),
            }
            auxiliary_basis = workflow._auxiliary_bases.get(basis.identity)
            if auxiliary_basis is not None:
                group_options["density_fitting"] = group.density_fitting
                group_options["auxiliary_basis"] = auxiliary_basis
            calculator = Calculator(
                method=primary,
                basis=basis,
                device=workflow.device,
                device_id=workflow.device_id,
                precision="fp64",
                **group_options,
            )
            calculators.append(calculator)
            calculator._preflight_hf_basis(geometry, compute_forces=compute_forces)

        library = calculators[0]._library
        ledger = _create_device_resource_cap(library, limit_bytes, workflow.device_id)
        descriptor = calculators[0]._context_descriptor()
        _native.check(
            library,
            library.generativeqc_context_create(
                ctypes.byref(descriptor), ctypes.byref(context)
            ),
        )
        group_inputs = []
        for calculator in calculators:
            system = calculator._create_native_system(context, geometry, 0, 1)
            systems.append(system)
            auxiliary = None
            if calculator._auxiliary_basis is not None:
                auxiliary = calculator._create_native_system(
                    context, geometry, 0, 1, calculator._auxiliary_basis
                )
                auxiliaries.append(auxiliary)
            method = calculator._method_descriptor(auxiliary, systems=(geometry,))
            group_inputs.append((system, method))

        receipt = native_cbs_execute(
            library,
            context,
            workflow._plan,
            identities,
            tuple(group_inputs),
            unrestricted=False,
            fitted=bool(workflow._auxiliary_bases),
            fitted_reference=workflow.hf_reference == "df",
            force_atom_count=len(geometry) if compute_forces else 0,
            device_resources=ledger,
        )
        snapshot = _read_device_resources(library, ledger)
        return receipt.energies, receipt.forces, snapshot
    finally:
        if library is not None:
            for aux in reversed(auxiliaries):
                library.generativeqc_system_destroy(aux)
            for sys_handle in reversed(systems):
                library.generativeqc_system_destroy(sys_handle)
            if context.value:
                library.generativeqc_context_destroy(context)
            if ledger.value:
                library.generativeqc_device_resources_destroy(ledger)
        for calculator in reversed(calculators):
            calculator.clear_cache()


def _measure_single_group_peak_bytes(
    workflow: CCSDTCBSCalculator,
    atoms: Sequence[tuple[str, tuple[float, float, float]]],
    slot: int,
    *,
    limit_bytes: int,
    compute_forces: bool = True,
) -> _native.DeviceResourceDiagnostic:
    """Run one basis group standalone under a fresh CUDA device-resource ledger."""
    geometry = tuple(Atom.from_value(atom) for atom in atoms)
    basis_slots = (
        workflow.mp2_bases[0].basis,
        workflow.mp2_bases[1].basis,
        workflow.correction_basis,
    )
    group = workflow._schedules[0][slot]
    basis = basis_slots[group.basis_slot]
    primary = group.components[0].method
    group_options = {
        **workflow._options,
        **cbs_module._cbs_preconvergence_options(workflow, primary),
    }
    auxiliary_basis = workflow._auxiliary_bases.get(basis.identity)
    if auxiliary_basis is not None:
        group_options["density_fitting"] = group.density_fitting
        group_options["auxiliary_basis"] = auxiliary_basis
    calculator = Calculator(
        method=primary,
        basis=basis,
        device=workflow.device,
        device_id=workflow.device_id,
        precision="fp64",
        **group_options,
    )
    library = calculator._library
    context = ctypes.c_void_p()
    system = ctypes.c_void_p()
    auxiliary = ctypes.c_void_p()
    ledger = ctypes.c_void_p()
    owner = ctypes.c_void_p()
    try:
        ledger = _create_device_resource_cap(library, limit_bytes, workflow.device_id)
        descriptor = calculator._context_descriptor()
        _native.check(
            library,
            library.generativeqc_context_create(
                ctypes.byref(descriptor), ctypes.byref(context)
            ),
        )
        system = calculator._create_native_system(context, geometry, 0, 1)
        if calculator._auxiliary_basis is not None:
            auxiliary = calculator._create_native_system(
                context, geometry, 0, 1, calculator._auxiliary_basis
            )
        method = calculator._method_descriptor(
            auxiliary if auxiliary.value else None, systems=(geometry,)
        )
        _native.check(
            library,
            library.generativeqc_calculation_prepare_with_device_resources(
                context,
                system,
                ctypes.byref(method),
                ledger,
                ctypes.byref(owner),
            ),
            context=context,
        )
        # Read prepare-phase peak before execute re-binds the ledger and resets
        # the window peak, matching the combined CBS scope accounting.
        prepare_snapshot = _read_device_resources(library, ledger)
        coords = len(geometry) * 3
        primary_buf = np.empty(coords, dtype=np.float64) if compute_forces else None
        companion_buf = np.empty(coords, dtype=np.float64) if compute_forces else None
        primary_res = _native.ResultDescriptor(
            struct_size=ctypes.sizeof(_native.ResultDescriptor),
            abi_version=_native.ABI_VERSION,
            forces=(
                primary_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                if primary_buf is not None
                else None
            ),
            force_count=coords if compute_forces else 0,
        )
        companion_res = _native.ResultDescriptor(
            struct_size=ctypes.sizeof(_native.ResultDescriptor),
            abi_version=_native.ABI_VERSION,
            forces=(
                companion_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                if companion_buf is not None
                else None
            ),
            force_count=coords if compute_forces else 0,
        )
        companion_method = group.components[1].method
        hf_ptr = ctypes.byref(companion_res) if companion_method == "rhf" else None
        mp2_ptr = ctypes.byref(companion_res) if companion_method == "mp2" else None
        _native.check(
            library,
            library.generativeqc_calculation_execute_components_v1(
                owner, ctypes.byref(primary_res), hf_ptr, mp2_ptr
            ),
            context=context,
        )
        assert primary_res.converged == 1
        library.generativeqc_calculation_destroy(owner)
        owner = ctypes.c_void_p()
        execute_snapshot = _read_device_resources(library, ledger)
        execute_snapshot.numeric_peak_bytes = max(
            prepare_snapshot.numeric_peak_bytes, execute_snapshot.numeric_peak_bytes
        )
        return execute_snapshot
    finally:
        if owner.value:
            library.generativeqc_calculation_destroy(owner)
        if auxiliary.value:
            library.generativeqc_system_destroy(auxiliary)
        if system.value:
            library.generativeqc_system_destroy(system)
        if context.value:
            library.generativeqc_context_destroy(context)
        if ledger.value:
            library.generativeqc_device_resources_destroy(ledger)
        calculator.clear_cache()


# ---------------------------------------------------------------------------
# Part 1: Fast CPU / unit & native tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("hf_extrapolation", ("exponential", "highest"))
@pytest.mark.parametrize("fitted_mode", ("conventional", "df_corr", "df_full"))
def test_three_basis_tq_dz_plan_schedule_and_weights(
    hf_extrapolation: str, fitted_mode: str
) -> None:
    """Verify exact 3-basis (S < X < Y) T/Q + DZ weights, coefficients, and schedule."""
    kwargs: dict[str, object] = {
        "correction_basis": "sto-3g",
        "hf_extrapolation": hf_extrapolation,
        "policy": "tight",
    }
    if fitted_mode == "conventional":
        kwargs["device"] = "cpu"
    else:
        kwargs["device"] = "cuda"
        kwargs["auxiliary_bases"] = ("def2-svp", "def2-tzvp")
        kwargs["correction_auxiliary_basis"] = "def2-svp"
        kwargs["hf_reference"] = "df" if fitted_mode == "df_full" else "exact"
        kwargs["preconvergence"] = "fp64"

    workflow = CCSDTCBSCalculator(
        (CBSBasis("6-31g", 3), CBSBasis("6-31g*", 4)), **kwargs
    )

    # Helgaker X=3, Y=4, beta=3: w_low = -3^3 / (4^3 - 3^3) = -27/37, w_high = 64/37.
    expected_mp2 = (-27.0 / 37.0, 64.0 / 37.0)
    if hf_extrapolation == "exponential":
        ratio = math.exp(-1.63)
        expected_hf = (-ratio / (1.0 - ratio), 1.0 / (1.0 - ratio))
    else:
        expected_hf = (0.0, 1.0)

    np.testing.assert_allclose(workflow.mp2_weights, expected_mp2, atol=1e-15, rtol=0)
    np.testing.assert_allclose(workflow.hf_weights, expected_hf, atol=1e-15, rtol=0)
    assert math.fsum(workflow.mp2_weights) == pytest.approx(1.0, abs=1e-15)
    assert math.fsum(workflow.hf_weights) == pytest.approx(1.0, abs=1e-15)

    expected_coeffs = (
        expected_hf[0] - expected_mp2[0],
        expected_hf[1] - expected_mp2[1],
        expected_mp2[0],
        expected_mp2[1],
        1.0,
        -1.0,
    )
    np.testing.assert_allclose(
        workflow._plan.coefficients, expected_coeffs, atol=1e-15, rtol=0
    )
    assert math.fsum(workflow._plan.coefficients) == pytest.approx(1.0, abs=1e-15)

    # Restricted schedule must have 3 distinct basis groups: X (MP2+RHF), Y (MP2+RHF),
    # and S (CCSD(T)+MP2, with NO RHF companion because HF(S) cancels identically).
    schedule = workflow._schedules[0]
    assert len(schedule) == 3
    assert [group.basis_slot for group in schedule] == [0, 1, 2]
    assert [tuple(c.method for c in group.components) for group in schedule] == [
        ("mp2", "rhf"),
        ("mp2", "rhf"),
        ("ccsd(t)" if fitted_mode == "conventional" else "df-ccsd(t)", "mp2"),
    ]
    assert [tuple(c.roles for c in group.components) for group in schedule] == [
        ((2,), (0,)),
        ((3,), (1,)),
        ((4,), (5,)),
    ]
    if fitted_mode == "conventional":
        assert [group.density_fitting for group in schedule] == ["none", "none", "none"]
    elif fitted_mode == "df_corr":
        assert [group.density_fitting for group in schedule] == [
            "correlation_cuda",
            "correlation_cuda",
            "cuda",
        ]
    else:
        assert [group.density_fitting for group in schedule] == [
            "full_cuda",
            "full_cuda",
            "full_cuda",
        ]


def _compact_water_three_bases() -> tuple[BasisSet, BasisSet, BasisSet]:
    """Build a fast 3-basis (S < X < Y) spherical H2O triple for CPU FD tests.

    AO counts on H2O: S=7 (sto-3g), X=9 (+diffuse H s), Y=12 (+diffuse H s, O p).
    """
    small = CBSBasis("sto-3g", 2).basis
    h_base = small.by_element[1]
    o_base = small.by_element[8]
    h_plus = replace(
        h_base,
        shells=(*h_base.shells, BasisShell(0, ("0.25",), (("1.0",),))),
    )
    o_plus = replace(
        o_base,
        shells=(*o_base.shells, BasisShell(1, ("0.60",), (("1.0",),))),
    )
    low = replace(small, name="cbs-water-x-9ao", elements=(h_plus, o_base))
    high = replace(small, name="cbs-water-y-12ao", elements=(h_plus, o_plus))
    return low, high, small


def _pyscf_basis_from_record(
    basis: BasisSet, atoms: Sequence[tuple[str, tuple[float, float, float]]]
) -> dict[str, list]:
    """Convert an exact GenerativeQC BasisSet snapshot into PySCF shell inputs."""
    geometry = tuple(Atom.from_value(atom) for atom in atoms)
    labels = [f"{atom[0]}{index}" for index, atom in enumerate(atoms)]
    shells_by_label: dict[str, list] = {label: [] for label in labels}
    for shell in basis.shells_for(geometry):
        shells_by_label[labels[shell.atom_index]].append(
            [
                shell.angular_momentum,
                *[
                    [primitive.exponent, primitive.coefficient]
                    for primitive in shell.primitives
                ],
            ]
        )
    return shells_by_label


@pytest.mark.parametrize("hf_extrapolation", ("exponential", "highest"))
def test_three_basis_cpu_full_cartesian_finite_differences(
    hf_extrapolation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end 3-basis (S < X < Y) native CPU CBS forces vs all 3N central FDs."""
    low, high, small = _compact_water_three_bases()
    workflow = CCSDTCBSCalculator(
        (CBSBasis(low, 3), CBSBasis(high, 4)),
        correction_basis=small,
        hf_extrapolation=hf_extrapolation,
        device="cpu",
        policy="tight",
    )

    def forbidden_python_dispatch(*_args: object, **_kwargs: object) -> None:
        pytest.fail(
            "3-basis CBS must execute via the native transaction, not Python loop"
        )

    monkeypatch.setattr(Calculator, "singlepoint", forbidden_python_dispatch)
    monkeypatch.setattr(Calculator, "singlepoint_components", forbidden_python_dispatch)

    result = workflow.singlepoint(H2O_BOHR, properties=("energy", "forces"))
    assert result.converged
    assert result.executed_backend == "cpu_reference"
    assert len(result.execution_groups) == 3
    assert len(result.components) == 6
    assert result.forces is not None
    assert result.hf_forces is not None
    assert result.mp2_correlation_forces is not None
    assert result.delta_ccsdt_forces is not None

    # All 6 roles must be distinct (no shared correction_mp2 / mp2_low).
    roles = [role for component in result.components for role in component.roles]
    assert len(roles) == 6 and len(set(roles)) == 6
    assert len({group["basis_identity"] for group in result.execution_groups}) == 3

    # Exact linear-combination consistency for energies and forces.
    assert result.energy == pytest.approx(
        result.hf_energy + result.mp2_correlation_energy + result.delta_ccsdt_energy,
        abs=1e-13,
    )
    assert result.energy == pytest.approx(
        math.fsum(c.coefficient * c.result.energy for c in result.components),
        abs=1e-12,
    )
    np.testing.assert_allclose(
        result.forces,
        result.hf_forces + result.mp2_correlation_forces + result.delta_ccsdt_forces,
        atol=1e-13,
        rtol=0,
    )
    np.testing.assert_allclose(
        result.forces,
        sum(c.coefficient * c.result.forces for c in result.components),
        atol=1e-12,
        rtol=0,
    )
    # Translational invariance.
    np.testing.assert_allclose(result.forces.sum(axis=0), 0.0, atol=1e-8, rtol=0)

    # Energy-only parity.
    energy_only = workflow.singlepoint(H2O_BOHR, properties=("energy",))
    assert energy_only.forces is None
    assert energy_only.hf_forces is None
    assert energy_only.mp2_correlation_forces is None
    assert energy_only.delta_ccsdt_forces is None
    assert energy_only.energy == pytest.approx(result.energy, abs=1e-10)

    # Complete 3N = 9 Cartesian central finite differences.
    fd_forces = _cartesian_central_fd_forces(workflow, H2O_BOHR, step=2e-4)
    np.testing.assert_allclose(result.forces, fd_forces, atol=2e-6, rtol=0)

    # Independent PySCF cross-check using the exact same Gaussian shell decimals.
    pyscf = pytest.importorskip("pyscf")
    from pyscf import cc, mp

    by_role = {
        role: component.result.energy
        for component in result.components
        for role in component.roles
    }
    labels = [f"{atom[0]}{index}" for index, atom in enumerate(H2O_BOHR)]
    pyscf_atoms = [
        (label, atom[1]) for label, atom in zip(labels, H2O_BOHR, strict=True)
    ]
    oracle_energies: dict[str, dict[str, float]] = {}
    for label, record, need_cc in (
        ("low", low, False),
        ("high", high, False),
        ("small", small, True),
    ):
        mol = pyscf.gto.M(
            atom=pyscf_atoms,
            basis=_pyscf_basis_from_record(record, H2O_BOHR),
            unit="Bohr",
            cart=False,
            verbose=0,
        )
        rhf = pyscf.scf.RHF(mol)
        rhf.conv_tol, rhf.conv_tol_grad, rhf.max_cycle = 1e-13, 1e-11, 200
        rhf.kernel()
        assert rhf.converged
        mp2 = mp.MP2(rhf).run()
        entry = {"rhf": float(rhf.e_tot), "mp2": float(mp2.e_tot)}
        if need_cc:
            ccsd = cc.CCSD(rhf)
            ccsd.conv_tol, ccsd.conv_tol_normt, ccsd.max_cycle = 1e-13, 1e-11, 150
            ccsd.kernel()
            assert ccsd.converged
            entry["ccsd(t)"] = float(ccsd.e_tot + ccsd.ccsd_t())
        oracle_energies[label] = entry

    expected_roles = {
        "hf_low": oracle_energies["low"]["rhf"],
        "hf_high": oracle_energies["high"]["rhf"],
        "mp2_low": oracle_energies["low"]["mp2"],
        "mp2_high": oracle_energies["high"]["mp2"],
        "correction_ccsdt": oracle_energies["small"]["ccsd(t)"],
        "correction_mp2": oracle_energies["small"]["mp2"],
    }
    for role, expected in expected_roles.items():
        assert by_role[role] == pytest.approx(expected, abs=1e-9)

    expected_hf = (
        workflow.hf_weights[0] * expected_roles["hf_low"]
        + workflow.hf_weights[1] * expected_roles["hf_high"]
    )
    expected_mp2_corr = workflow.mp2_weights[0] * (
        expected_roles["mp2_low"] - expected_roles["hf_low"]
    ) + workflow.mp2_weights[1] * (
        expected_roles["mp2_high"] - expected_roles["hf_high"]
    )
    expected_delta = (
        expected_roles["correction_ccsdt"] - expected_roles["correction_mp2"]
    )
    assert result.hf_energy == pytest.approx(expected_hf, abs=1e-9)
    assert result.mp2_correlation_energy == pytest.approx(expected_mp2_corr, abs=1e-9)
    assert result.delta_ccsdt_energy == pytest.approx(expected_delta, abs=1e-9)
    assert result.energy == pytest.approx(
        expected_hf + expected_mp2_corr + expected_delta, abs=1e-9
    )


def test_three_basis_sequential_lifecycle_cleanup_and_error_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify cleanup across all 3 groups on preflight, budget, and CC failures."""
    low, high, small = _compact_water_three_bases()
    bases = (CBSBasis(low, 3), CBSBasis(high, 4))

    # 1. Preflight failure on the correction basis must still clear_cache every
    # constructed calculator (checked by basis identity, not exact call count).
    expected_bases = {low.identity, high.identity, small.identity}
    cleared_bases: set[str] = set()
    original_clear = Calculator.clear_cache
    original_preflight = Calculator._preflight_hf_basis

    def tracked_clear(self: Calculator) -> None:
        cleared_bases.add(self._basis.identity)
        original_clear(self)

    def failing_correction_preflight(
        self: Calculator, atoms: object, *, compute_forces: bool = True
    ) -> None:
        if self._basis.identity == small.identity:
            raise NotImplementedError("injected third-group preflight failure")
        original_preflight(self, atoms, compute_forces=compute_forces)

    monkeypatch.setattr(Calculator, "clear_cache", tracked_clear)
    monkeypatch.setattr(
        Calculator, "_preflight_hf_basis", failing_correction_preflight
    )

    workflow = CCSDTCBSCalculator(
        bases, correction_basis=small, device="cpu", policy="tight"
    )
    with pytest.raises(NotImplementedError, match="injected third-group preflight"):
        workflow.singlepoint(H2O_BOHR)
    assert cleared_bases == expected_bases

    monkeypatch.setattr(Calculator, "_preflight_hf_basis", original_preflight)
    cleared_bases.clear()

    # 2. Failure inside the 3rd basis group (CC nonconvergence) releases all native
    # resources cleanly and never breaks a subsequent valid 3-basis run.
    nonconverging = CCSDTCBSCalculator(
        bases,
        correction_basis=small,
        device="cpu",
        policy="tight",
        calculator_options={"ccsd_max_iterations": 1},
    )
    with pytest.raises(RuntimeError, match=r"CCSD\(T\).*did not converge"):
        nonconverging.singlepoint(H2O_BOHR)
    assert cleared_bases == expected_bases

    cleared_bases.clear()
    # 3. Native memory-budget refusal on a 3-basis run cleans up and recovers.
    tiny_budget = CCSDTCBSCalculator(
        bases,
        correction_basis=small,
        device="cpu",
        policy="tight",
        calculator_options={"correlation_memory_budget_bytes": 1024},
    )
    with pytest.raises(RuntimeError, match="memory budget"):
        tiny_budget.singlepoint(H2O_BOHR)
    assert cleared_bases == expected_bases

    cleared_bases.clear()
    recovered = workflow.singlepoint(H2O_BOHR, properties=("energy",))
    assert recovered.converged and len(recovered.execution_groups) == 3
    assert cleared_bases == expected_bases


# ---------------------------------------------------------------------------
# Part 2: Full RTX 5090 GPU End-to-End TQ + DZ Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("molecule_name", ("H2O", "NH3", "CH2O"))
def test_gpu_three_basis_tq_dz_full_cartesian_forces(molecule_name: str) -> None:
    """Complete Cartesian central FD verification for 3-basis TQ + DZ on GPU."""
    _require_allocated_cuda()
    from tools.generativeqc_validation.correlation_df_oracle import energies

    atoms = GPU_MOLECULES[molecule_name]
    (tz, qz, dz), (tz_aux, qz_aux, dz_aux) = _load_tq_dz_bases(atoms)

    workflow = CCSDTCBSCalculator(
        (CBSBasis(tz, 3), CBSBasis(qz, 4)),
        correction_basis=dz,
        auxiliary_bases=(tz_aux, qz_aux),
        correction_auxiliary_basis=dz_aux,
        hf_reference="df",
        device="cuda",
        policy="tight",
        preconvergence="fp64",
        calculator_options={"correlation_memory_budget_bytes": 4 << 30},
    )

    result = workflow.singlepoint(atoms, properties=("energy", "forces"))
    assert result.converged
    assert result.executed_backend == "cuda"
    assert len(result.execution_groups) == 3
    assert len(result.components) == 6
    assert result.forces is not None
    assert result.hf_forces is not None
    assert result.mp2_correlation_forces is not None
    assert result.delta_ccsdt_forces is not None

    # Verify exact T/Q extrapolation weights and linear-combination consistency.
    np.testing.assert_allclose(
        result.mp2_weights, (-27.0 / 37.0, 64.0 / 37.0), atol=1e-15, rtol=0
    )
    ratio = math.exp(-1.63)
    np.testing.assert_allclose(
        result.hf_weights,
        (-ratio / (1.0 - ratio), 1.0 / (1.0 - ratio)),
        atol=1e-15,
        rtol=0,
    )
    assert result.energy == pytest.approx(
        result.hf_energy + result.mp2_correlation_energy + result.delta_ccsdt_energy,
        abs=1e-12,
    )
    np.testing.assert_allclose(
        result.forces,
        result.hf_forces + result.mp2_correlation_forces + result.delta_ccsdt_forces,
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_allclose(
        result.forces,
        sum(c.coefficient * c.result.forces for c in result.components),
        atol=1e-11,
        rtol=0,
    )
    # Translational invariance.
    np.testing.assert_allclose(result.forces.sum(axis=0), 0.0, atol=2e-6, rtol=0)

    # Independent PySCF energy oracle at the reference geometry.
    oracle_tz = energies(atoms, "cc-pvtz", "cc-pvtz-jkfit", df_reference=True)
    oracle_qz = energies(atoms, "cc-pvqz", "cc-pvqz-jkfit", df_reference=True)
    oracle_dz = energies(
        atoms, "cc-pvdz", "cc-pvdz-jkfit", triples=True, df_reference=True
    )
    expected_by_role = {
        "hf_low": oracle_tz["rhf"],
        "hf_high": oracle_qz["rhf"],
        "mp2_low": oracle_tz["mp2"],
        "mp2_high": oracle_qz["mp2"],
        "correction_ccsdt": oracle_dz["df-ccsd(t)"],
        "correction_mp2": oracle_dz["mp2"],
    }
    for component in result.components:
        assert len(component.roles) == 1
        role = component.roles[0]
        assert component.result.energy == pytest.approx(
            expected_by_role[role], abs=5e-8
        )
    expected_total = (
        result.hf_weights[0] * expected_by_role["hf_low"]
        + result.hf_weights[1] * expected_by_role["hf_high"]
        + result.mp2_weights[0]
        * (expected_by_role["mp2_low"] - expected_by_role["hf_low"])
        + result.mp2_weights[1]
        * (expected_by_role["mp2_high"] - expected_by_role["hf_high"])
        + (expected_by_role["correction_ccsdt"] - expected_by_role["correction_mp2"])
    )
    assert result.energy == pytest.approx(expected_total, abs=5e-8)

    # Complete 3N Cartesian central finite differences on GPU (all 9 or 12 coords).
    fd_forces = _cartesian_central_fd_forces(workflow, atoms, step=1e-4)
    np.testing.assert_allclose(result.forces, fd_forces, atol=5e-6, rtol=0)


def test_gpu_three_basis_tq_dz_bounded_vram_and_clean_release() -> None:
    """Verify sequential 3-basis VRAM peaks stay bounded to max(T, Q, D) and release cleanly."""
    _require_allocated_cuda()

    # Use CH2O (4 atoms, 170 AOs at cc-pVQZ) so each basis group allocates nontrivial VRAM.
    atoms = CH2O_BOHR
    (tz, qz, dz), (tz_aux, qz_aux, dz_aux) = _load_tq_dz_bases(atoms)
    workflow = CCSDTCBSCalculator(
        (CBSBasis(tz, 3), CBSBasis(qz, 4)),
        correction_basis=dz,
        auxiliary_bases=(tz_aux, qz_aux),
        correction_auxiliary_basis=dz_aux,
        hf_reference="df",
        device="cuda",
        policy="tight",
        preconvergence="fp64",
        calculator_options={"correlation_memory_budget_bytes": 4 << 30},
    )

    # 1. Measure individual basis-group peak tracked numeric device bytes.
    generous_cap = 8 << 30
    group_peaks: list[int] = []
    for slot in range(3):
        snapshot = _measure_single_group_peak_bytes(
            workflow, atoms, slot, limit_bytes=generous_cap, compute_forces=True
        )
        assert snapshot.numeric_live_bytes == 0
        assert snapshot.provider_reserved_bytes == 0
        assert snapshot.capacity_reserved_bytes == 0
        assert snapshot.rejected_allocations == 0
        assert snapshot.numeric_peak_bytes > 0
        group_peaks.append(int(snapshot.numeric_peak_bytes))

    max_group_peak = max(group_peaks)
    sum_group_peaks = sum(group_peaks)

    # 2. Run the complete 3-basis transaction under one shared native CUDA ledger.
    energies_out, forces_out, combined = _run_native_cbs_with_ledger(
        workflow, atoms, limit_bytes=generous_cap, compute_forces=True
    )
    assert all(math.isfinite(value) for value in energies_out)
    assert forces_out is not None and np.all(np.isfinite(forces_out))
    assert combined.numeric_live_bytes == 0
    assert combined.provider_reserved_bytes == 0
    assert combined.capacity_reserved_bytes == 0
    assert combined.rejected_allocations == 0
    assert combined.numeric_peak_bytes > 0
    # Peak across all 3 sequential groups must reflect the largest single group
    # (not get overwritten by the smaller correction basis) while staying
    # bounded by max(T, Q, D), never accumulating T + Q + D simultaneously.
    assert combined.numeric_peak_bytes >= int(max_group_peak * 0.90), (
        f"3-basis CBS ledger peak {combined.numeric_peak_bytes} lost the largest "
        f"group peak {max_group_peak} (individual peaks: {group_peaks})"
    )
    assert combined.numeric_peak_bytes <= int(max_group_peak * 1.05), (
        f"3-basis CBS peak {combined.numeric_peak_bytes} exceeded max single-group "
        f"peak {max_group_peak} (individual peaks: {group_peaks})"
    )
    assert combined.numeric_peak_bytes < sum_group_peaks, (
        f"3-basis CBS peak {combined.numeric_peak_bytes} was not below sum of "
        f"group peaks {sum_group_peaks} (individual peaks: {group_peaks})"
    )

    # 3. Tight-cap proof: if a cap strictly between max(T, Q, D) and T + Q + D exists,
    # the 3-basis transaction must still succeed under that cap.
    tight_cap = int(max_group_peak * 1.15)
    if tight_cap < sum_group_peaks:
        _, _, tight_snapshot = _run_native_cbs_with_ledger(
            workflow, atoms, limit_bytes=tight_cap, compute_forces=True
        )
        assert tight_snapshot.numeric_live_bytes == 0
        assert tight_snapshot.rejected_allocations == 0
        assert tight_snapshot.numeric_peak_bytes <= tight_cap

    # 4. Real CUDA driver VRAM check across repeated public singlepoint calls.
    # Warm up once on the same molecule to establish fixed CUDA/cuBLAS/cuSOLVER
    # context overhead before measuring steady-state VRAM retention.
    warmup = workflow.singlepoint(atoms, properties=("energy", "forces"))
    assert warmup.converged
    used_baseline = _cuda_mem_used_bytes()

    observed_used: list[int] = []
    for _ in range(2):
        repeat = workflow.singlepoint(atoms, properties=("energy", "forces"))
        assert repeat.converged
        assert repeat.forces is not None
        observed_used.append(_cuda_mem_used_bytes())

    # Repeated calls must not leak or grow driver-reported used VRAM.
    assert observed_used[0] - used_baseline <= 16 << 20, (
        f"VRAM grew after first repeated 3-basis CBS call: baseline={used_baseline}, "
        f"after_call1={observed_used[0]}"
    )
    assert observed_used[1] - used_baseline <= 16 << 20, (
        f"VRAM grew across repeated 3-basis CBS calls: baseline={used_baseline}, "
        f"after_call1={observed_used[0]}, after_call2={observed_used[1]}"
    )
