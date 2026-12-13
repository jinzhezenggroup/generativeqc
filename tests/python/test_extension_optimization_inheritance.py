"""Actual built-in vs custom optimization inheritance and observability contracts.

Verifies that equivalent built-in named methods and user-composed MethodIR
recipes select the exact same qualified native catalog/provider, resource plan,
SCF/force schedule, and work/transfer behavior across cold, prepared, and moved
geometries; that changed recipes take their distinct qualified route or fail
closed; and that explicitly compiled user XC expressions inherit eligible
surrounding native infrastructure without a name whitelist.
"""

from __future__ import annotations

import os
from shutil import which
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from generativeqc import Calculator, ResourceBudget, _native
from generativeqc._named_ks import (
    direct_cpu_host_program,
    select_cpu_df_energy_program,
    select_cpu_df_jk_program,
    select_named_program,
)
from generativeqc.extensions import method as ext_method
from generativeqc.extensions import xc as ext_xc
from generativeqc_compiler.common.cpp_adapter import CppCompilerAdapter
from generativeqc_compiler.common.cuda_adapter import CudaCompilerAdapter
from generativeqc_compiler.common.cuda_target import cuda_target_info
from generativeqc_compiler.method.stationary_cuda import stationary_aot_profile_for_plan
from generativeqc_compiler.method.stationary_gradient import (
    SCF_POINT_MODEL,
    StationaryGradientPlan,
    StationaryMeanField,
)

if TYPE_CHECKING:
    from pathlib import Path

_WATER = (
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, 1.43, 1.11)),
    ("H", (0.0, -1.43, 1.11)),
)
_WATER_MOVED = np.array(
    [
        [0.0, 0.0, 0.02],
        [0.0, 1.46, 1.09],
        [0.0, -1.46, 1.09],
    ],
    dtype=np.float64,
)
_H2_ION = (
    ("H", (0.0, 0.0, -0.7)),
    ("H", (0.0, 0.0, 0.7)),
)
_H2_ION_MOVED = np.array(
    [
        [0.0, 0.0, -0.74],
        [0.0, 0.0, 0.74],
    ],
    dtype=np.float64,
)
_USER_XC_FORMULA = "-rho_a*rho_b/70 - (rho_a**2 + rho_b**2)/110"


def _has_usable_cuda_device() -> bool:
    """Return whether the native library can access a live CUDA device."""
    try:
        from generativeqc.profiles import probe_device

        library = _native.load_library(device="cuda")
        info = probe_device(library, 0)
        return bool(info and info.get("device"))
    except (OSError, RuntimeError, NotImplementedError, ValueError, AttributeError):
        return False


def _compose_pbe(spin: str) -> Any:
    spec = ext_xc.compose(
        f"user-opaque-pbe-{spin}",
        {"GGA_X_PBE": 1, "GGA_C_PBE": 1},
        spin=spin,
    )
    return ext_method.compose(f"user-opaque-pbe-method-{spin}", xc=spec)


def _compose_pbe0(spin: str) -> Any:
    spec = ext_xc.compose(
        f"user-opaque-pbe0-{spin}",
        {"GGA_X_PBE": "3/4", "GGA_C_PBE": 1},
        spin=spin,
        exact_exchange="1/4",
    )
    return ext_method.compose(f"user-opaque-pbe0-method-{spin}", xc=spec)


def _compose_pbe50(spin: str = "unpolarized") -> Any:
    spec = ext_xc.compose(
        f"user-opaque-pbe50-{spin}",
        {"GGA_X_PBE": "1/2", "GGA_C_PBE": 1},
        spin=spin,
        exact_exchange="1/2",
    )
    return ext_method.compose(f"user-opaque-pbe50-method-{spin}", xc=spec)


def _assert_capabilities_parity(builtin_caps: Any, custom_caps: Any) -> None:
    """Assert identical execution capabilities independently of method display label."""
    assert custom_caps.family == builtin_caps.family
    assert custom_caps.available == builtin_caps.available
    assert custom_caps.supports_batch == builtin_caps.supports_batch
    assert custom_caps.supported_properties == builtin_caps.supported_properties
    assert custom_caps.supported_second_order == builtin_caps.supported_second_order


def _assert_execution_plan_parity(builtin_plan: Any, custom_plan: Any) -> None:
    """Assert identical compiled KS execution plan independently of user MethodIR label."""
    assert custom_plan.method.identity == builtin_plan.method.identity
    assert custom_plan.semilocal == builtin_plan.semilocal
    assert custom_plan.exchange == builtin_plan.exchange
    assert custom_plan.nonlocal_correlation == builtin_plan.nonlocal_correlation
    assert custom_plan.post_scf == builtin_plan.post_scf
    assert custom_plan.version == builtin_plan.version


def _assert_ks_diagnostic_parity(builtin_diag: Any, custom_diag: Any) -> None:
    """Assert identical native KS schedule, grid, domain, and work diagnostics."""
    assert builtin_diag is not None
    assert custom_diag is not None
    assert custom_diag.scf_domain == builtin_diag.scf_domain
    assert custom_diag.grid_points == builtin_diag.grid_points
    assert custom_diag.tile_points == builtin_diag.tile_points
    assert custom_diag.ao_order == builtin_diag.ao_order
    assert custom_diag.initial_density_used == builtin_diag.initial_density_used
    assert custom_diag.fock_builds == builtin_diag.fock_builds
    assert custom_diag.coulomb_exchange_work == builtin_diag.coulomb_exchange_work


def _assert_transport_parity(builtin_tx: Any, custom_tx: Any) -> None:
    """Assert identical CUDA KS host/device transfer and sync counts."""
    assert builtin_tx is not None
    assert custom_tx is not None
    assert custom_tx.setup_h2d_bytes == builtin_tx.setup_h2d_bytes
    assert custom_tx.density_h2d_bytes == builtin_tx.density_h2d_bytes
    assert custom_tx.scalar_d2h_bytes == builtin_tx.scalar_d2h_bytes
    assert custom_tx.matrix_d2h_bytes == builtin_tx.matrix_d2h_bytes
    assert custom_tx.synchronizations == builtin_tx.synchronizations
    assert custom_tx.iterations == builtin_tx.iterations


@pytest.mark.parametrize(
    ("builtin_name", "custom_factory", "spin", "atoms", "moved", "charge", "mult"),
    (
        ("pbe-rks", _compose_pbe, "unpolarized", _WATER, _WATER_MOVED, 0, 1),
        ("pbe-uks", _compose_pbe, "polarized", _H2_ION, _H2_ION_MOVED, 1, 2),
        ("pbe0-rks", _compose_pbe0, "unpolarized", _WATER, _WATER_MOVED, 0, 1),
        ("pbe0-uks", _compose_pbe0, "polarized", _H2_ION, _H2_ION_MOVED, 1, 2),
    ),
    ids=("pbe-rks", "pbe-uks", "pbe0-rks", "pbe0-uks"),
)
def test_cpu_builtin_and_custom_composition_share_selection_plan_and_execution(
    builtin_name: str,
    custom_factory: Any,
    spin: str,
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
    moved: np.ndarray,
    charge: int,
    mult: int,
) -> None:
    """Built-in and user-composed semilocal/hybrid share CPU providers, plans, and work."""
    custom_ir = custom_factory(spin)
    builtin_calc = Calculator(method=builtin_name, basis="sto-3g", device="cpu")
    custom_calc = Calculator(method=custom_ir, basis="sto-3g", device="cpu")

    # 1. Canonical identity, capabilities, resolved options, and native catalog match.
    assert custom_calc.method_ir.identity == builtin_calc.method_ir.identity
    _assert_capabilities_parity(builtin_calc.capabilities, custom_calc.capabilities)
    assert custom_calc.ks_options.grid == builtin_calc.ks_options.grid
    assert custom_calc.ks_options.scf_domain == builtin_calc.ks_options.scf_domain
    assert custom_calc.ks_options.xc_schedule == builtin_calc.ks_options.xc_schedule
    assert custom_calc.ks_options.coefficients == builtin_calc.ks_options.coefficients
    _assert_execution_plan_parity(
        builtin_calc.ks_options.execution_plan, custom_calc.ks_options.execution_plan
    )

    library = builtin_calc._library
    assert select_named_program(
        library, custom_calc.method_ir, _native.BACKEND_CPU_REFERENCE
    ) == select_named_program(
        library, builtin_calc.method_ir, _native.BACKEND_CPU_REFERENCE
    )
    assert direct_cpu_host_program(
        library, custom_calc.method_ir
    ) == direct_cpu_host_program(library, builtin_calc.method_ir)
    assert select_cpu_df_energy_program(
        library, custom_calc.method_ir
    ) == select_cpu_df_energy_program(library, builtin_calc.method_ir)
    assert select_cpu_df_jk_program(
        library, custom_calc.method_ir
    ) == select_cpu_df_jk_program(library, builtin_calc.method_ir)

    # 2. Sealed energy-only and E+F resource plans match (guards _direct_cpu_sealed_energy_plan).
    budget = ResourceBudget(host_bytes=512 * 1024 * 1024)
    for props in (("energy",), ("energy", "forces")):
        builtin_plan = builtin_calc.estimate_resources(
            [atoms],
            budget=budget,
            charges=[charge],
            multiplicities=[mult],
            properties=props,
        )
        custom_plan = custom_calc.estimate_resources(
            [atoms],
            budget=budget,
            charges=[charge],
            multiplicities=[mult],
            properties=props,
        )
        assert custom_plan.selections == builtin_plan.selections
        assert custom_plan.status == builtin_plan.status
        assert custom_plan.diagnostic == builtin_plan.diagnostic

    # 3. Cold singlepoint parity (energy, forces, and native KS diagnostics).
    builtin_cold = builtin_calc.singlepoint(
        atoms, charge=charge, multiplicity=mult, properties=("energy", "forces")
    )
    custom_cold = custom_calc.singlepoint(
        atoms, charge=charge, multiplicity=mult, properties=("energy", "forces")
    )
    assert custom_cold.converged and builtin_cold.converged
    assert custom_cold.executed_backend == builtin_cold.executed_backend
    assert custom_cold.iterations == builtin_cold.iterations
    np.testing.assert_allclose(
        custom_cold.energy, builtin_cold.energy, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        custom_cold.forces, builtin_cold.forces, rtol=0, atol=1e-12
    )
    _assert_ks_diagnostic_parity(builtin_cold.ks_diagnostic, custom_cold.ks_diagnostic)

    # 4. Prepared batch + moved-geometry warm replay parity.
    with (
        builtin_calc.prepare_batch(
            [atoms], charges=[charge], multiplicities=[mult]
        ) as builtin_batch,
        custom_calc.prepare_batch(
            [atoms], charges=[charge], multiplicities=[mult]
        ) as custom_batch,
    ):
        assert (
            custom_batch._native_dft_force_eligible()
            == builtin_batch._native_dft_force_eligible()
        )
        b_prep = builtin_batch.execute(properties=("energy", "forces")).items[0]
        c_prep = custom_batch.execute(properties=("energy", "forces")).items[0]
        np.testing.assert_allclose(c_prep.energy, b_prep.energy, rtol=0, atol=1e-12)
        np.testing.assert_allclose(c_prep.forces, b_prep.forces, rtol=0, atol=1e-12)
        _assert_ks_diagnostic_parity(b_prep.ks_diagnostic, c_prep.ks_diagnostic)

        b_moved = builtin_batch.execute([moved], properties=("energy", "forces")).items[
            0
        ]
        c_moved = custom_batch.execute([moved], properties=("energy", "forces")).items[
            0
        ]
        assert b_moved.converged and c_moved.converged
        assert c_moved.ks_diagnostic.initial_density_used is True
        np.testing.assert_allclose(c_moved.energy, b_moved.energy, rtol=0, atol=1e-12)
        np.testing.assert_allclose(c_moved.forces, b_moved.forces, rtol=0, atol=1e-12)
        _assert_ks_diagnostic_parity(b_moved.ks_diagnostic, c_moved.ks_diagnostic)


def test_cpu_df_builtin_and_custom_pbe0_share_provider_and_execution() -> None:
    """Built-in and user-composed PBE0 share CPU DF-JK planning and E+F execution."""
    custom_pbe0 = _compose_pbe0("unpolarized")
    kwargs = {
        "basis": "sto-3g",
        "auxiliary_basis": "def2-svp",
        "density_fitting": "cpu",
        "device": "cpu",
    }
    builtin_calc = Calculator(method="pbe0-rks", **kwargs)
    custom_calc = Calculator(method=custom_pbe0, **kwargs)

    _assert_capabilities_parity(builtin_calc.capabilities, custom_calc.capabilities)
    assert custom_calc.method_ir.identity == builtin_calc.method_ir.identity

    budget = ResourceBudget(host_bytes=512 * 1024 * 1024)
    b_plan = builtin_calc.estimate_resources(
        [_WATER], budget=budget, properties=("energy", "forces")
    )
    c_plan = custom_calc.estimate_resources(
        [_WATER], budget=budget, properties=("energy", "forces")
    )
    assert c_plan.selections == b_plan.selections
    assert c_plan.status == b_plan.status
    assert c_plan.diagnostic == b_plan.diagnostic

    b_res = builtin_calc.singlepoint(_WATER, properties=("energy", "forces"))
    c_res = custom_calc.singlepoint(_WATER, properties=("energy", "forces"))
    assert c_res.converged and b_res.converged
    np.testing.assert_allclose(c_res.energy, b_res.energy, rtol=0, atol=1e-12)
    np.testing.assert_allclose(c_res.forces, b_res.forces, rtol=0, atol=1e-12)
    _assert_ks_diagnostic_parity(b_res.ks_diagnostic, c_res.ks_diagnostic)


def test_changed_hybrid_recipe_takes_distinct_qualified_route_not_pbe0_alias() -> None:
    """Changing exact-exchange fraction rejects PBE0 catalog/AOT aliasing."""
    pbe0_calc = Calculator(method="pbe0-rks", basis="sto-3g", device="cpu")
    pbe50_ir = _compose_pbe50("unpolarized")
    pbe50_calc = Calculator(method=pbe50_ir, basis="sto-3g", device="cpu")

    # PBE50 has a distinct MethodIR identity and resolves to libxc:pbe50, not pbe0-rks.
    assert pbe50_calc.method_ir.identity != pbe0_calc.method_ir.identity
    # Third coefficient is the Fock-matrix K scale (-0.5 * exact_exchange).
    assert pbe50_calc.ks_options.coefficients == (0.5, 1.0, -0.25)
    pbe0_program = select_named_program(
        pbe0_calc._library, pbe0_calc.method_ir, _native.BACKEND_CPU_REFERENCE
    )
    pbe50_program = select_named_program(
        pbe50_calc._library, pbe50_calc.method_ir, _native.BACKEND_CPU_REFERENCE
    )
    assert pbe50_program != pbe0_program
    assert pbe50_calc._direct_cpu_sealed_energy_plan(pbe50_calc.ks_options) is False

    # A non-catalog custom exact-exchange fraction (3/8) returns no named program.
    custom38_spec = ext_xc.compose(
        "user-opaque-pbe38",
        {"GGA_X_PBE": "5/8", "GGA_C_PBE": 1},
        spin="unpolarized",
        exact_exchange="3/8",
    )
    custom38_ir = ext_method.compose("user-opaque-pbe38-method", xc=custom38_spec)
    custom38_calc = Calculator(method=custom38_ir, basis="sto-3g", device="cpu")
    assert (
        select_named_program(
            custom38_calc._library,
            custom38_calc.method_ir,
            _native.BACKEND_CPU_REFERENCE,
        )
        is None
    )
    assert (
        custom38_calc._direct_cpu_sealed_energy_plan(custom38_calc.ks_options) is False
    )

    # Packaged CUDA stationary AOT selector must not alias PBE50 onto PBE0.
    pbe0_plan = StationaryGradientPlan(
        pbe0_calc.method_ir, StationaryMeanField(SCF_POINT_MODEL)
    )
    pbe50_plan = StationaryGradientPlan(
        pbe50_calc.method_ir, StationaryMeanField(SCF_POINT_MODEL)
    )
    assert stationary_aot_profile_for_plan(1, "unpolarized", pbe0_plan) is not None
    assert stationary_aot_profile_for_plan(1, "unpolarized", pbe50_plan) is None

    # Orthogonal strict-FP64 CPU Auto DF-ECP admits custom-composed full-range
    # PBE0 with an explicit ECP-free auxiliary basis, while omitted auxiliary
    # remains fail-closed.
    custom_pbe0_auto = Calculator(
        method=_compose_pbe0("unpolarized"),
        basis="sto-3g",
        auxiliary_basis="def2-svp",
        density_fitting="auto",
        device="cpu",
    )
    custom_pbe0_auto_no_aux = Calculator(
        method=_compose_pbe0("unpolarized"),
        basis="sto-3g",
        density_fitting="auto",
        device="cpu",
    )
    custom_pbe_auto = Calculator(
        method=_compose_pbe("unpolarized"),
        basis="sto-3g",
        auxiliary_basis="def2-svp",
        density_fitting="auto",
        device="cpu",
    )
    assert custom_pbe0_auto._supports_fitted_ecp_basis() is True
    assert custom_pbe0_auto_no_aux._supports_fitted_ecp_basis() is False
    assert custom_pbe_auto._supports_fitted_ecp_basis() is True

    # Real SCF executes PBE50 via the shared native hybrid engine with distinct physics.
    pbe0_res = pbe0_calc.singlepoint(_WATER, properties=("energy", "forces"))
    pbe50_res = pbe50_calc.singlepoint(_WATER, properties=("energy", "forces"))
    assert pbe50_res.converged
    assert pbe50_res.executed_backend == "cpu_reference"
    assert abs(pbe50_res.energy - pbe0_res.energy) > 1.0e-2
    assert pbe50_res.forces is not None and np.all(np.isfinite(pbe50_res.forces))


@pytest.mark.parametrize(
    ("builtin_name", "custom_factory", "spin", "atoms", "moved", "charge", "mult"),
    (
        ("pbe-rks", _compose_pbe, "unpolarized", _WATER, _WATER_MOVED, 0, 1),
        ("pbe0-rks", _compose_pbe0, "unpolarized", _WATER, _WATER_MOVED, 0, 1),
        ("pbe0-uks", _compose_pbe0, "polarized", _H2_ION, _H2_ION_MOVED, 1, 2),
    ),
    ids=("cuda-pbe-rks", "cuda-pbe0-rks", "cuda-pbe0-uks"),
)
def test_cuda_builtin_and_custom_composition_share_selection_and_transport(
    builtin_name: str,
    custom_factory: Any,
    spin: str,
    atoms: tuple[tuple[str, tuple[float, float, float]], ...],
    moved: np.ndarray,
    charge: int,
    mult: int,
) -> None:
    """Built-in and user-composed semilocal/hybrid share CUDA schedule, work, and transport."""
    if not _has_usable_cuda_device():
        pytest.skip("usable CUDA device unavailable in this environment")

    custom_ir = custom_factory(spin)
    builtin_calc = Calculator(method=builtin_name, basis="sto-3g", device="cuda")
    custom_calc = Calculator(method=custom_ir, basis="sto-3g", device="cuda")

    assert custom_calc.method_ir.identity == builtin_calc.method_ir.identity
    _assert_capabilities_parity(builtin_calc.capabilities, custom_calc.capabilities)
    assert custom_calc.profile_diagnostics == builtin_calc.profile_diagnostics
    assert select_named_program(
        builtin_calc._library, custom_calc.method_ir, _native.BACKEND_CUDA
    ) == select_named_program(
        builtin_calc._library, builtin_calc.method_ir, _native.BACKEND_CUDA
    )

    budget = ResourceBudget(
        host_bytes=512 * 1024 * 1024, device_bytes=512 * 1024 * 1024
    )
    b_plan = builtin_calc.estimate_resources(
        [atoms],
        budget=budget,
        charges=[charge],
        multiplicities=[mult],
        properties=("energy", "forces"),
    )
    c_plan = custom_calc.estimate_resources(
        [atoms],
        budget=budget,
        charges=[charge],
        multiplicities=[mult],
        properties=("energy", "forces"),
    )
    assert c_plan.selections == b_plan.selections
    assert c_plan.status == b_plan.status
    assert c_plan.diagnostic == b_plan.diagnostic

    with (
        builtin_calc.prepare_batch(
            [atoms], charges=[charge], multiplicities=[mult]
        ) as b_batch,
        custom_calc.prepare_batch(
            [atoms], charges=[charge], multiplicities=[mult]
        ) as c_batch,
    ):
        assert (
            c_batch._native_dft_force_eligible() == b_batch._native_dft_force_eligible()
        )
        assert c_batch._native_dft_force_eligible() is True

        b_cold = b_batch.execute(properties=("energy", "forces")).items[0]
        c_cold = c_batch.execute(properties=("energy", "forces")).items[0]
        assert c_cold.converged and b_cold.converged
        assert c_cold.executed_backend == "cuda"
        np.testing.assert_allclose(c_cold.energy, b_cold.energy, rtol=0, atol=1e-12)
        np.testing.assert_allclose(c_cold.forces, b_cold.forces, rtol=0, atol=1e-12)
        _assert_ks_diagnostic_parity(b_cold.ks_diagnostic, c_cold.ks_diagnostic)
        _assert_transport_parity(
            b_batch.ks_transport_diagnostics[0],
            c_batch.ks_transport_diagnostics[0],
        )

        b_moved = b_batch.execute([moved], properties=("energy", "forces")).items[0]
        c_moved = c_batch.execute([moved], properties=("energy", "forces")).items[0]
        assert c_moved.converged and b_moved.converged
        assert c_moved.ks_diagnostic.initial_density_used is True
        np.testing.assert_allclose(c_moved.energy, b_moved.energy, rtol=0, atol=1e-12)
        np.testing.assert_allclose(c_moved.forces, b_moved.forces, rtol=0, atol=1e-12)
        _assert_ks_diagnostic_parity(b_moved.ks_diagnostic, c_moved.ks_diagnostic)
        _assert_transport_parity(
            b_batch.ks_transport_diagnostics[0],
            c_batch.ks_transport_diagnostics[0],
        )


def test_compiled_user_xc_inherits_native_surrounding_owners_and_enforces_exceptions(
    tmp_path: Path,
) -> None:
    """Original compiled XC inherits shared native grid/Fock/force/warm-replay owners."""
    cxx = which(os.environ.get("CXX") or "c++")
    if cxx is None:
        pytest.skip("requires a runtime C++ compiler for explicit user XC compilation")

    formula = ext_xc.expression(
        _USER_XC_FORMULA, name="opaque-user-lda", ingredients=("rho",)
    )
    compiled = ext_xc.compile_expression_method(
        formula,
        compiler=CppCompilerAdapter(cxx),
        cache=tmp_path / "user-xc-cpu",
        spin="unpolarized",
    )

    # CPU Direct inherits shared native grid, AO order, Fock, forces, and warm replay.
    lda_ref = Calculator(method="lda-rks", basis="sto-3g", device="cpu")
    user_direct = Calculator(method=compiled, basis="sto-3g", device="cpu")
    assert user_direct.ks_options.grid == lda_ref.ks_options.grid

    with (
        lda_ref.prepare_batch([_WATER]) as ref_batch,
        user_direct.prepare_batch([_WATER]) as user_batch,
    ):
        assert user_batch._native_dft_force_eligible() is True
        ref_cold = ref_batch.execute(properties=("energy", "forces")).items[0]
        cold = user_batch.execute(properties=("energy", "forces")).items[0]
        assert cold.converged and cold.executed_backend == "cpu_reference"
        assert cold.forces is not None and np.all(np.isfinite(cold.forces))
        assert cold.ks_diagnostic.scf_domain == "user-expression/physical-semilocal-v1"
        assert cold.ks_diagnostic.grid_points == ref_cold.ks_diagnostic.grid_points
        assert cold.ks_diagnostic.tile_points == ref_cold.ks_diagnostic.tile_points
        assert cold.ks_diagnostic.ao_order == ref_cold.ks_diagnostic.ao_order

        moved = user_batch.execute(
            [_WATER_MOVED], properties=("energy", "forces")
        ).items[0]
        assert moved.converged
        assert moved.ks_diagnostic.initial_density_used is True
        assert moved.forces is not None and np.all(np.isfinite(moved.forces))

    # CPU DF-J Coulomb sharing works through the common native fitted Coulomb owner.
    user_df = Calculator(
        method=compiled,
        basis="sto-3g",
        auxiliary_basis="def2-svp",
        density_fitting="cpu",
        device="cpu",
    )
    df_res = user_df.singlepoint(_WATER, properties=("energy", "forces"))
    assert df_res.converged
    assert df_res.forces is not None and np.all(np.isfinite(df_res.forces))

    # Explicit documented exception: global ResourceBudget fails closed for compiled user XC.
    with pytest.raises(NotImplementedError, match="compiled user XC"):
        Calculator(
            method=compiled,
            basis="sto-3g",
            device="cpu",
            resource_budget=ResourceBudget(host_bytes=256 * 1024 * 1024),
        )


def test_compiled_user_xc_cuda_inherits_native_grid_fock_forces_and_transport(
    tmp_path: Path,
) -> None:
    """Explicit CUDA compiled user XC inherits shared native Direct CUDA SCF/forces/transport."""
    if not _has_usable_cuda_device():
        pytest.skip("usable CUDA device unavailable in this environment")
    cxx = which(os.environ.get("CXX") or "c++")
    if cxx is None:
        pytest.skip("requires a host C++ compiler for explicit user XC compilation")
    from generativeqc.profiles import find_nvcc, probe_device

    nvcc = find_nvcc()
    if nvcc is None:
        pytest.skip("requires NVCC for explicit CUDA user XC compilation")

    library = _native.load_library(device="cuda")
    device = probe_device(library, 0)["device"]
    target = cuda_target_info(f"sm_{device['major']}{device['minor']}")

    formula = ext_xc.expression(
        _USER_XC_FORMULA, name="opaque-user-lda-cuda", ingredients=("rho",)
    )
    compiled = ext_xc.compile_expression_method(
        formula,
        compiler=CppCompilerAdapter(cxx),
        cuda_compiler=CudaCompilerAdapter(nvcc, target),
        cache=tmp_path / "user-xc-cuda",
        spin="unpolarized",
    )

    user_cuda = Calculator(
        method=compiled,
        basis="sto-3g",
        basis_representation="cartesian",
        device="cuda",
    )
    lda_cuda = Calculator(
        method="lda-rks",
        basis="sto-3g",
        basis_representation="cartesian",
        device="cuda",
    )
    with (
        lda_cuda.prepare_batch([_WATER]) as ref_batch,
        user_cuda.prepare_batch([_WATER]) as user_batch,
    ):
        assert user_batch._native_dft_force_eligible() is True
        ref_cold = ref_batch.execute(properties=("energy", "forces")).items[0]
        cold = user_batch.execute(properties=("energy", "forces")).items[0]
        assert cold.converged and cold.executed_backend == "cuda"
        assert cold.forces is not None and np.all(np.isfinite(cold.forces))
        assert cold.ks_diagnostic.scf_domain == "user-expression/physical-semilocal-v1"
        assert cold.ks_diagnostic.grid_points == ref_cold.ks_diagnostic.grid_points
        assert cold.ks_diagnostic.ao_order == ref_cold.ks_diagnostic.ao_order
        tx = user_batch.ks_transport_diagnostics[0]
        assert tx is not None and tx.iterations > 0

        moved = user_batch.execute(
            [_WATER_MOVED], properties=("energy", "forces")
        ).items[0]
        assert moved.converged
        assert moved.ks_diagnostic.initial_density_used is True
        assert moved.forces is not None and np.all(np.isfinite(moved.forces))

    # Explicit documented exception: CUDA DF fails closed for compiled user XC (#3423).
    with pytest.raises(NotImplementedError, match="compiled user XC"):
        Calculator(
            method=compiled,
            basis="sto-3g",
            auxiliary_basis="def2-svp",
            density_fitting="cuda",
            device="cuda",
        )
