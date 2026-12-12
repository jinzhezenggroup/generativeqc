"""Dual-auxiliary (JKFIT + RIFIT) full-DF MP2, DF-CCSD(T), and CBS tests.

Covers:
1. Pure Python / ctypes API and descriptor contract tests (no GPU required).
2. CPU RI-MP2 dual-aux energy and analytic-force verification against
   independent PySCF dual-aux DF-MP2 and Cartesian central finite differences.
3. GPU full-DF MP2, DF-CCSD(T), companion, and CCSDTCBSCalculator dual-aux
   energy and analytic-force verification (gated by GENERATIVEQC_FULL_DF_CUDA_TEST=1
   and SLURM_JOB_ID).
"""

from __future__ import annotations

import ctypes
import os
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from generativeqc import Calculator, CBSBasis, CCSDTCBSCalculator, _native

from tools.generativeqc_validation.correlation_df_oracle import basis_snapshot, energies
from tools.generativeqc_validation.native_registry_stub import (
    install_initial_guess_default_stub,
    install_registry_stub,
)

HYDROGEN = ((1, (0.0, 0.0, -0.7)), (1, (0.0, 0.0, 0.7)))
WATER = ((8, (0.0, 0.0, 0.0)), (1, (1.4, 0.0, 1.1)), (1, (-1.4, 0.0, 1.1)))
HF_MOL = ((9, (0.0, 0.0, 0.0)), (1, (0.0, 0.0, 1.73)))


def _displaced(atoms: tuple, direction: np.ndarray, step: float) -> list:
    return [
        (number, tuple(np.asarray(position, dtype=float) + step * shift))
        for (number, position), shift in zip(atoms, direction, strict=True)
    ]


@pytest.fixture
def stubbed_methods(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub library discovery while exercising real Calculator descriptor logic."""

    def available(method: int, output: object) -> int:
        ctypes.cast(output, ctypes.POINTER(ctypes.c_int32))[0] = 1
        return _native.STATUS_SUCCESS

    library = SimpleNamespace(generativeqc_method_available=available)
    install_registry_stub(library, frozenset({"energy", "forces"}))
    install_initial_guess_default_stub(library)
    monkeypatch.setattr(_native, "load_library", lambda **kwargs: library)


@pytest.mark.usefixtures("stubbed_methods")
@pytest.mark.parametrize("method", ("mp2", "df-ccsd(t)"))
def test_dual_aux_descriptor_marshaling_and_backward_compat(method: str) -> None:
    """Omitted correlation_auxiliary_basis leaves the C field NULL; supplied sets it."""
    single = Calculator(
        method=method,
        device="cuda",
        basis="sto-3g",
        auxiliary_basis="def2-svp",
        density_fitting="full_cuda",
    )
    single_desc = single._method_descriptor(auxiliary_basis=ctypes.c_void_p(1111))
    assert single_desc.struct_size == ctypes.sizeof(_native.MethodDescriptor)
    assert single_desc.density_fitting_auxiliary_basis == 1111

    dual = Calculator(
        method=method,
        device="cuda",
        basis="sto-3g",
        auxiliary_basis="def2-svp",
        correlation_auxiliary_basis="sto-3g",
        density_fitting="full_cuda",
    )
    dual_desc = dual._method_descriptor(
        auxiliary_basis=ctypes.c_void_p(1111),
        correlation_auxiliary_basis=ctypes.c_void_p(2222),
    )
    assert dual_desc.struct_size == ctypes.sizeof(
        _native.CorrelationAuxiliaryMethodDescriptor
    )
    assert dual_desc.density_fitting_auxiliary_basis == 1111
    assert dual_desc._extension_owner.correlation_auxiliary_basis == 2222
    assert dual._model_signature() != single._model_signature()


@pytest.mark.usefixtures("stubbed_methods")
@pytest.mark.parametrize(
    "kwargs,error,match",
    (
        (
            {
                "method": "mp2",
                "density_fitting": "none",
                "correlation_auxiliary_basis": "sto-3g",
            },
            ValueError,
            "density_fitting to be enabled",
        ),
        (
            {
                "method": "mp2",
                "density_fitting": "cpu",
                "auxiliary_basis": None,
                "correlation_auxiliary_basis": "sto-3g",
            },
            ValueError,
            "explicit auxiliary_basis",
        ),
        (
            {
                "method": "rhf",
                "density_fitting": "cpu",
                "auxiliary_basis": "sto-3g",
                "correlation_auxiliary_basis": "def2-svp",
            },
            ValueError,
            "density-fitted correlated method",
        ),
        (
            {
                "method": "mp2",
                "device": "cuda",
                "density_fitting": "correlation_cuda",
                "auxiliary_basis": "sto-3g",
                "correlation_auxiliary_basis": "def2-svp",
            },
            ValueError,
            "density-fitted HF reference",
        ),
        (
            {
                "method": "df-ccsd(t)",
                "device": "cuda",
                "density_fitting": "cuda",
                "auxiliary_basis": "sto-3g",
                "correlation_auxiliary_basis": "def2-svp",
            },
            ValueError,
            "full_cuda",
        ),
        (
            {
                "method": "ump2",
                "device": "cuda",
                "density_fitting": "full_cuda",
                "auxiliary_basis": "sto-3g",
                "correlation_auxiliary_basis": "def2-svp",
            },
            NotImplementedError,
            "unrestricted",
        ),
    ),
)
def test_dual_aux_calculator_validation_rejects_invalid_combinations(
    kwargs: dict, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        Calculator(basis="sto-3g", **kwargs)


def test_cbs_dual_aux_validation() -> None:
    """CCSDTCBSCalculator enforces consistent JKFIT + RIFIT pairs."""
    dz = CBSBasis("sto-3g", 2)
    tz = CBSBasis("def2-svp", 3)
    with pytest.raises(ValueError, match="auxiliary_bases"):
        CCSDTCBSCalculator(
            (dz, tz),
            correlation_auxiliary_bases=("sto-3g", "def2-svp"),
            hf_reference="df",
            device="cuda",
        )
    with pytest.raises(ValueError, match="hf_reference='df'"):
        CCSDTCBSCalculator(
            (dz, tz),
            auxiliary_bases=("sto-3g", "def2-svp"),
            correlation_auxiliary_bases=("sto-3g", "def2-svp"),
            hf_reference="exact",
            device="cuda",
        )
    with pytest.raises(ValueError, match="two explicit correlation_auxiliary_bases"):
        CCSDTCBSCalculator(
            (dz, tz),
            auxiliary_bases=("sto-3g", "def2-svp"),
            correlation_auxiliary_bases=("sto-3g",),
            hf_reference="df",
            device="cuda",
        )
    workflow = CCSDTCBSCalculator(
        (dz, tz),
        auxiliary_bases=("def2-svp", "def2-svp"),
        correlation_auxiliary_bases=("sto-3g", "def2-svp"),
        hf_reference="df",
        device="cuda",
        policy="tight",
        preconvergence="fp64",
    )
    assert len(workflow._correlation_auxiliary_bases) == 2
    assert (
        workflow._correlation_auxiliary_bases[dz.basis.identity].identity
        != workflow._auxiliary_bases[dz.basis.identity].identity
    )


@pytest.mark.parametrize("cartesian", (False, True))
def test_cpu_dual_aux_ri_mp2_energy_forces_vs_pyscf_and_fd(cartesian: bool) -> None:
    """Verify dual-aux CPU RI-MP2 energies and analytic forces vs PySCF and central FD."""
    pytest.importorskip("pyscf")
    representation = "cartesian" if cartesian else "spherical"
    elements = [atom[0] for atom in WATER]
    orbital = replace(
        basis_snapshot("cc-pvdz", elements), representation=representation
    )
    jkfit = replace(
        basis_snapshot("cc-pvdz-jkfit", elements), representation=representation
    )
    rifit = replace(
        basis_snapshot("cc-pvdz-ri", elements), representation=representation
    )

    # 1. Backward compatibility: omitted correlation_auxiliary_basis == explicit jkfit.
    single_omitted = Calculator(
        method="mp2",
        basis=orbital,
        auxiliary_basis=jkfit,
        density_fitting="cpu",
        device="cpu",
        energy_tolerance=1e-12,
        density_tolerance=1e-11,
        correlation_memory_budget_bytes=512 << 20,
    )
    single_explicit = Calculator(
        method="mp2",
        basis=orbital,
        auxiliary_basis=jkfit,
        correlation_auxiliary_basis=jkfit,
        density_fitting="cpu",
        device="cpu",
        energy_tolerance=1e-12,
        density_tolerance=1e-11,
        correlation_memory_budget_bytes=512 << 20,
    )
    res_omitted = single_omitted.singlepoint(WATER, properties=("energy", "forces"))
    res_explicit = single_explicit.singlepoint(WATER, properties=("energy", "forces"))
    assert res_omitted.converged and res_explicit.converged
    assert res_explicit.energy == pytest.approx(res_omitted.energy, abs=1e-13)
    np.testing.assert_allclose(
        res_explicit.forces, res_omitted.forces, atol=1e-11, rtol=0
    )

    # 2. Dual-aux (JKFIT + RIFIT) energy and analytic forces.
    dual = Calculator(
        method="mp2",
        basis=orbital,
        auxiliary_basis=jkfit,
        correlation_auxiliary_basis=rifit,
        density_fitting="cpu",
        device="cpu",
        energy_tolerance=1e-12,
        density_tolerance=1e-11,
        correlation_memory_budget_bytes=512 << 20,
    )
    res_dual = dual.singlepoint(WATER, properties=("energy", "forces"))
    assert res_dual.converged and res_dual.forces is not None
    assert "correlation_auxiliary" in res_dual.basis_metadata
    # Confirm dual-aux genuinely differs from single-aux JKFIT.
    assert abs(res_dual.energy - res_omitted.energy) > 1e-5
    # Translational invariance.
    np.testing.assert_allclose(res_dual.forces.sum(axis=0), 0.0, atol=1e-10)

    # 3. Independent PySCF dual-aux energy parity.
    expected = energies(
        WATER,
        "cc-pvdz",
        "cc-pvdz-jkfit",
        correlation_auxiliary="cc-pvdz-ri",
        df_reference=True,
        cartesian=cartesian,
    )
    assert res_dual.correlation is not None
    assert res_dual.correlation.reference_energy == pytest.approx(
        expected["rhf"], abs=1e-9
    )
    assert res_dual.energy == pytest.approx(expected["mp2"], abs=1e-9)

    # 4. Exact Cartesian central finite-difference check on ALL coordinates of H2O.
    step = 1e-4
    fd_forces = np.zeros_like(res_dual.forces)
    for atom_idx in range(len(WATER)):
        for axis in range(3):
            direction = np.zeros((len(WATER), 3), dtype=float)
            direction[atom_idx, axis] = 1.0
            e_plus = dual.singlepoint(
                _displaced(WATER, direction, step), properties=("energy",)
            ).energy
            e_minus = dual.singlepoint(
                _displaced(WATER, direction, -step), properties=("energy",)
            ).energy
            fd_forces[atom_idx, axis] = -(e_plus - e_minus) / (2.0 * step)
    # Cartesian cc-pvdz-jkfit has a metric eigenvalue (9.06e-11) right near the
    # 1e-10 cutoff, adding ~2e-11 Ha eigensolver jitter to displaced DF-RHF
    # energies (~1.6e-7 Ha/Bohr at step=1e-4); independent PySCF FD below stays
    # at strict 1e-7.
    native_fd_tol = 3e-7 if cartesian else 1e-7
    np.testing.assert_allclose(res_dual.forces, fd_forces, atol=native_fd_tol, rtol=0)

    # 5. Directional central finite-difference check against PySCF dual-aux oracle.
    direction = np.random.default_rng(42).normal(size=(len(WATER), 3))
    direction /= np.linalg.norm(direction)
    e_p = energies(
        _displaced(WATER, direction, step),
        "cc-pvdz",
        "cc-pvdz-jkfit",
        correlation_auxiliary="cc-pvdz-ri",
        df_reference=True,
        cartesian=cartesian,
    )["mp2"]
    e_m = energies(
        _displaced(WATER, direction, -step),
        "cc-pvdz",
        "cc-pvdz-jkfit",
        correlation_auxiliary="cc-pvdz-ri",
        df_reference=True,
        cartesian=cartesian,
    )["mp2"]
    pyscf_slope = (e_p - e_m) / (2.0 * step)
    assert -np.vdot(res_dual.forces, direction) == pytest.approx(pyscf_slope, abs=1e-6)


@pytest.mark.parametrize("method", ("mp2", "df-ccsd(t)"))
@pytest.mark.parametrize("cartesian", (False, True))
def test_cuda_dual_aux_full_df_energy_forces_and_companions(
    method: str, cartesian: bool
) -> None:
    """GPU full-DF dual-aux (JKFIT + RIFIT) MP2 & CCSD(T) parity vs PySCF & FD."""
    if os.environ.get("GENERATIVEQC_FULL_DF_CUDA_TEST") != "1":
        pytest.skip("requires allocated full-DF CUDA qualification")
    assert os.environ.get("SLURM_JOB_ID"), "real GPU tests must run through srun"
    pytest.importorskip("pyscf")

    representation = "cartesian" if cartesian else "spherical"
    elements = [atom[0] for atom in WATER]
    orbital = replace(
        basis_snapshot("cc-pvdz", elements), representation=representation
    )
    jkfit = replace(
        basis_snapshot("cc-pvdz-jkfit", elements), representation=representation
    )
    rifit = replace(
        basis_snapshot("cc-pvdz-ri", elements), representation=representation
    )

    owner = Calculator(
        method=method,
        basis=orbital,
        auxiliary_basis=jkfit,
        correlation_auxiliary_basis=rifit,
        density_fitting="full_cuda",
        device="cuda",
        precision="fp64",
        correlation_memory_budget_bytes=2 << 30,
        max_iterations=200,
        energy_tolerance=1e-12,
        density_tolerance=1e-11,
    )
    triples = method == "df-ccsd(t)"
    try:
        components = owner.singlepoint_components(
            WATER,
            companions=("mp2", "rhf") if triples else ("rhf",),
            properties=("energy", "forces"),
        )
        expected = energies(
            WATER,
            "cc-pvdz",
            "cc-pvdz-jkfit",
            correlation_auxiliary="cc-pvdz-ri",
            triples=triples,
            df_reference=True,
            cartesian=cartesian,
        )
        expected_names = {method, "mp2", "rhf"} if triples else {method, "rhf"}
        assert set(components.keys()) == expected_names
        for name, comp in components.items():
            assert comp.converged and comp.executed_backend == "cuda"
            assert comp.energy == pytest.approx(expected[name], abs=5e-9)
            assert comp.forces is not None
            np.testing.assert_allclose(comp.forces.sum(axis=0), 0.0, atol=3e-7)

        # Native central finite differences for primary method.
        # Cartesian cc-pvdz-jkfit has a metric eigenvalue (9.06e-11) right near
        # the 1e-10 cutoff, adding ~2e-11 Ha eigensolver jitter to displaced
        # DF-RHF energies (~1.2e-7 Ha/Bohr at step=1e-4), while the analytic
        # force itself matches independent PySCF FD to < 1e-7 Ha/Bohr below.
        direction = np.random.default_rng(724).normal(size=(len(WATER), 3))
        direction /= np.linalg.norm(direction)
        step = 1e-4
        e_plus = owner.singlepoint(
            _displaced(WATER, direction, step), properties=("energy",)
        ).energy
        e_minus = owner.singlepoint(
            _displaced(WATER, direction, -step), properties=("energy",)
        ).energy
        native_fd_slope = (e_plus - e_minus) / (2.0 * step)
        native_fd_tol = 3e-7 if cartesian else 1e-7
        assert -np.vdot(components[method].forces, direction) == pytest.approx(
            native_fd_slope, abs=native_fd_tol
        )

        # Independent PySCF dual-aux central finite differences for every companion.
        oracle_plus = energies(
            _displaced(WATER, direction, step),
            "cc-pvdz",
            "cc-pvdz-jkfit",
            correlation_auxiliary="cc-pvdz-ri",
            triples=triples,
            df_reference=True,
            cartesian=cartesian,
        )
        oracle_minus = energies(
            _displaced(WATER, direction, -step),
            "cc-pvdz",
            "cc-pvdz-jkfit",
            correlation_auxiliary="cc-pvdz-ri",
            triples=triples,
            df_reference=True,
            cartesian=cartesian,
        )
        for name, comp in components.items():
            pyscf_slope = (oracle_plus[name] - oracle_minus[name]) / (2.0 * step)
            assert -np.vdot(comp.forces, direction) == pytest.approx(
                pyscf_slope, abs=1e-7
            )
    finally:
        owner.clear_cache()


def test_cuda_dual_aux_cbs_energy_and_forces() -> None:
    """GPU CCSDTCBSCalculator with separate JKFIT and RIFIT auxiliary bases."""
    if os.environ.get("GENERATIVEQC_FULL_DF_CUDA_TEST") != "1":
        pytest.skip("requires allocated full-DF CUDA qualification")
    assert os.environ.get("SLURM_JOB_ID"), "real GPU tests must run through srun"
    pytest.importorskip("pyscf")

    elements = [atom[0] for atom in HF_MOL]
    dz = basis_snapshot("cc-pvdz", elements)
    tz = basis_snapshot("cc-pvtz", elements)
    dz_jk = basis_snapshot("cc-pvdz-jkfit", elements)
    tz_jk = basis_snapshot("cc-pvtz-jkfit", elements)
    dz_ri = basis_snapshot("cc-pvdz-ri", elements)
    tz_ri = basis_snapshot("cc-pvtz-ri", elements)

    workflow = CCSDTCBSCalculator(
        (CBSBasis(dz, 2), CBSBasis(tz, 3)),
        auxiliary_bases=(dz_jk, tz_jk),
        correlation_auxiliary_bases=(dz_ri, tz_ri),
        hf_reference="df",
        device="cuda",
        policy="tight",
        preconvergence="fp64",
        calculator_options={"correlation_memory_budget_bytes": 2 << 30},
    )
    result = workflow.singlepoint(HF_MOL)
    assert result.converged and result.executed_backend == "cuda"
    assert result.forces is not None
    assert "correlation_auxiliary_basis_identities" in result.basis_metadata
    assert (
        result.basis_metadata["correlation_auxiliary_basis_identities"][dz.identity]
        == dz_ri.identity
    )
    assert (
        result.basis_metadata["correlation_auxiliary_basis_identities"][tz.identity]
        == tz_ri.identity
    )

    def oracle(geom: tuple | list) -> np.ndarray:
        vals = {
            dz.identity: energies(
                geom,
                "cc-pvdz",
                "cc-pvdz-jkfit",
                correlation_auxiliary="cc-pvdz-ri",
                triples=True,
                df_reference=True,
            ),
            tz.identity: energies(
                geom,
                "cc-pvtz",
                "cc-pvtz-jkfit",
                correlation_auxiliary="cc-pvtz-ri",
                triples=False,
                df_reference=True,
            ),
        }
        return np.array(
            [vals[comp.basis_identity][comp.method] for comp in result.components]
        )

    coeffs = np.array([comp.coefficient for comp in result.components])
    expected = oracle(HF_MOL)
    assert abs(result.energy - float(coeffs @ expected)) < 1e-8
    for idx, comp in enumerate(result.components):
        assert abs(comp.result.energy - expected[idx]) < 1e-8

    direction = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]], dtype=float)
    direction /= np.linalg.norm(direction)
    step = 1e-4
    slopes = (
        oracle(_displaced(HF_MOL, direction, step))
        - oracle(_displaced(HF_MOL, direction, -step))
    ) / (2.0 * step)
    assert -np.vdot(result.forces, direction) == pytest.approx(
        float(coeffs @ slopes), abs=2e-6
    )
