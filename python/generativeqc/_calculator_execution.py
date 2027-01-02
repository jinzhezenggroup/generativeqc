"""Internal execution, initialization, and singlepoint helpers for Calculator."""

from __future__ import annotations

import ctypes
import hashlib
import math
import typing
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from . import _generated_methods as _method_manifest
from . import _native
from ._api_types import (
    Atom,
    Result,
)
from ._result_translation import (
    read_cc_performance_result as _read_cc_performance_result,
)
from ._result_translation import read_correlation_result as _read_correlation_result
from ._result_translation import read_spin_squared as _read_spin_squared
from .basis import BasisSet
from .initial_guess import read_initial_guess_diagnostic

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from types import ModuleType

    from .accuracy import TargetAccuracy
    from .periodic import Cell, KPointSampling, OccupationMetadata


def _require_uniform_periodic_kpoint_mesh(kpoints: typing.Any) -> None:
    """Validate that an explicit k-point set forms a uniform 3-D mesh with uniform weights."""
    pts = kpoints.kpoints_fractional
    weights = kpoints.weights
    nk = len(pts)
    if nk == 0 or len(weights) != nk:
        raise NotImplementedError(
            "periodic hybrid DFT exact exchange requires a non-empty uniform 3-D k-point mesh"
        )
    w_sum = sum(float(w) for w in weights)
    if not math.isfinite(w_sum) or w_sum <= 0.0:
        raise NotImplementedError(
            "periodic hybrid DFT exact exchange requires positive finite uniform k-point weights"
        )
    expected_w = 1.0 / float(nk)
    for w in weights:
        nw = float(w) / w_sum
        if not math.isfinite(nw) or abs(nw - expected_w) > 1.0e-7:
            raise NotImplementedError(
                "periodic hybrid DFT exact exchange requires uniform k-point weights (1/N_k)"
            )
    if nk == 1:
        return
    tol = 1.0e-9
    wrapped: list[tuple[float, float, float]] = []
    for pt in pts:
        wpt = []
        for coord in pt:
            val = float(coord) - math.floor(float(coord))
            if val >= 1.0 - 1.0e-12:
                val = 0.0
            wpt.append(val)
        wrapped.append((wpt[0], wpt[1], wpt[2]))
    uniq: list[list[float]] = [[], [], []]
    for d in range(3):
        for wpt in wrapped:
            f = wpt[d]
            if not any(
                abs(f - u) <= tol or abs(abs(f - u) - 1.0) <= tol for u in uniq[d]
            ):
                uniq[d].append(f)
        uniq[d].sort()
        nd = len(uniq[d])
        if nd > 1:
            step = 1.0 / float(nd)
            for i in range(nd):
                nxt = uniq[d][i + 1] if i + 1 < nd else uniq[d][0] + 1.0
                if abs((nxt - uniq[d][i]) - step) > tol:
                    raise NotImplementedError(
                        "periodic hybrid DFT exact exchange requires a uniform 3-D k-point mesh "
                        "with uniform spacing along each reciprocal axis"
                    )
    nx, ny, nz = len(uniq[0]), len(uniq[1]), len(uniq[2])
    if nx * ny * nz != nk:
        raise NotImplementedError(
            "periodic hybrid DFT exact exchange requires a complete uniform 3-D k-point mesh "
            "(N_x * N_y * N_z == N_k)"
        )
    seen: set[tuple[int, int, int]] = set()
    for wpt in wrapped:
        idx = []
        for d in range(3):
            found = -1
            for i, u in enumerate(uniq[d]):
                diff = abs(wpt[d] - u)
                if diff <= tol or abs(diff - 1.0) <= tol:
                    found = i
                    break
            if found < 0:
                raise NotImplementedError(
                    "periodic hybrid DFT exact exchange requires a uniform 3-D k-point mesh"
                )
            idx.append(found)
        key = (idx[0], idx[1], idx[2])
        if key in seen:
            raise NotImplementedError(
                "periodic hybrid DFT exact exchange does not admit duplicate k-points in a uniform mesh"
            )
        seen.add(key)


def _calc_mod() -> ModuleType:
    """Resolve calculator module lazily so monkeypatches on calculator globals apply."""
    from . import calculator

    return calculator


_UNSET: typing.Any = object()
_COMPOSITE_METHOD_ALIASES = _method_manifest.COMPOSITE_METHOD_ALIASES
_HF_METHODS = _method_manifest.HF_METHOD_IDS
_COUPLED_CLUSTER_METHODS = frozenset(
    (
        _native.METHOD_RCCSD,
        _native.METHOD_RCCSD_T,
        _native.METHOD_DF_RCCSD_T,
        _native.METHOD_UCCSD,
        _native.METHOD_UCCSD_T,
    )
)
_CORRELATED_METHODS = frozenset(
    (_native.METHOD_MP2, _native.METHOD_UMP2, *_COUPLED_CLUSTER_METHODS)
)


class _CalculatorExecutionMixin:
    """Execution initialization, property dispatch, and singlepoint helpers."""

    def _validate_execution_abi_and_precision(
        self,
        *,
        method: typing.Any,
        density_fitting_mode: int,
        device: str,
        energy_tolerance: float | None,
        density_tolerance: float | None,
    ) -> None:
        """Validate native precision/KS-options ABIs, method availability, and base capabilities."""
        if self._application_precision_budget is not None:
            from .force_aware_numerics import TargetErrorBudget

            if not isinstance(self._application_precision_budget, TargetErrorBudget):
                raise TypeError(
                    "application precision requires an immutable TargetErrorBudget"
                )
            if device != "cuda" or self._method not in (
                _HF_METHODS | _method_manifest.NATIVE_DFT_METHOD_IDS
            ):
                raise NotImplementedError("application precision requires CUDA HF/KS")
        if (
            self._method == _native.METHOD_PBE_D4_RKS
            and self._precision_mode != _native.PRECISION_FP64
        ):
            raise NotImplementedError("PBE-D4 currently requires strict FP64")
        self._ks_options_version = 0
        if self._application_precision_budget is not None:
            query = getattr(
                self._library, "generativeqc_application_precision_version_v2", None
            )
            if query is None:
                raise NotImplementedError(
                    "native library lacks method precision transport"
                )
            query.argtypes, query.restype = [], ctypes.c_uint32
            if query() != 2:
                raise NotImplementedError(
                    "unsupported native method precision transport"
                )
        if self._ks_options is not None:
            query = self._library.generativeqc_ks_options_version
            query.argtypes, query.restype = [], ctypes.c_uint32
            self._ks_options_version = query()

            if self._ks_options_version != 1:
                raise NotImplementedError(
                    "native library does not support the current semantic KS execution-plan ABI"
                )
            if self._ks_options._precision_budget is not None:
                if self._application_precision_budget is not None:
                    raise ValueError(
                        "application precision must have one method/KS transport owner"
                    )
                query = getattr(
                    self._library, "generativeqc_application_precision_version_v1", None
                )
                if query is None:
                    raise NotImplementedError(
                        "native library lacks application precision transport"
                    )
                query.argtypes, query.restype = [], ctypes.c_uint32
                if query() != 1:
                    raise NotImplementedError(
                        "unsupported native application precision transport"
                    )
                if self._precision_mode != _native.PRECISION_AUTO:
                    raise ValueError("application precision transport requires AUTO")

        available = ctypes.c_int32()
        _native.check(
            self._library,
            self._library.generativeqc_method_available(
                self._method, ctypes.byref(available)
            ),
        )
        if not available.value:
            raise NotImplementedError(
                f"method {method!r} is reserved but not implemented"
            )
        self._capabilities = _calc_mod()._native_method_capabilities(
            self._library, self._method_name, self._method
        )
        from ._scf_defaults_native import default_controls

        convergence_defaults = default_controls(self)
        if energy_tolerance is None:
            self._energy_tolerance = convergence_defaults["energy_tolerance"]
        if density_tolerance is None:
            self._density_tolerance = convergence_defaults["density_tolerance"]
        if self._automatic_libxc_name is not None:
            self._capabilities = replace(
                self._capabilities, supported_properties=frozenset({"energy"})
            )
        if density_fitting_mode in (
            _native.DENSITY_FITTING_CORRELATION_CUDA,
            _native.DENSITY_FITTING_FULL_CUDA,
        ):
            self._capabilities = replace(self._capabilities, supports_batch=False)

    def _admit_dft_force_capabilities(
        self,
        *,
        basis_has_ecp: bool,
        density_fitting_mode: int,
    ) -> tuple[bool, bool]:
        """Promote public DFT force capabilities for qualified native/stationary routes."""
        from generativeqc_compiler.method import resolve_method

        from ._cpu_force_resources import (
            qualified_all_electron_basis,
            qualified_basis,
            qualified_direct_semilocal_context,
        )
        from .ks import (
            cpu_stationary_all_electron_force_eligible,
            cuda_global_hybrid_force_eligible,
            cuda_mixed_density_fitted_force_eligible,
            cuda_nonlocal_force_basis_eligible,
            cuda_range_only_force_basis_eligible,
            find_host_range_point,
            is_canonical_r2scan_rvv10,
            mixed_density_fitted_force_eligible,
            split_hybrid_df_force_admitted,
        )

        cpu_composed_all_electron_force = (
            self._device_name == "cpu"
            and (
                not basis_has_ecp
                or (
                    self._precision_mode == _native.PRECISION_FP64
                    and (
                        (
                            qualified_basis(self._basis)
                            and self._ks_options is not None
                            and self._ks_options.execution_plan.nonlocal_correlation
                            is None
                            and all(
                                term.operator == "full-range"
                                for term in self._ks_options.execution_plan.exchange
                            )
                        )
                        or (
                            self._dispersion_method_ir is not None
                            and self._dispersion_method_ir.basis is not None
                            and cuda_nonlocal_force_basis_eligible(self._basis)
                        )
                    )
                )
            )
            and self._automatic_libxc_name is None
            and self._ks_options is not None
            and cpu_stationary_all_electron_force_eligible(
                self._ks_options.method_ir,
                dispersion_method_ir=self._dispersion_method_ir,
                basis_has_ecp=basis_has_ecp,
            )
        )
        if (
            cpu_composed_all_electron_force
            and self._ks_options.execution_plan.nonlocal_correlation is not None
        ):
            # Native CPU range+nonlocal and r2SCAN-rVV10 forces support through
            # f shells (l <= 3), matching CUDA nonlocal force basis admission.
            cpu_composed_all_electron_force = cuda_nonlocal_force_basis_eligible(
                self._basis
            )
        cpu_direct_semilocal_force = qualified_direct_semilocal_context(self)
        libxc_point = (
            find_host_range_point(self._ks_options.execution_plan)
            if self._device_name == "cuda" and self._ks_options is not None
            else None
        )
        self._cuda_libxc_recipe = libxc_point is not None
        wb97x_rks = (
            libxc_point is not None
            and libxc_point.plan.method.identifier == "WB97X"
            and self._ks_options.method_ir.spin == "unpolarized"
            and self._dispersion_method_ir is None
        )
        wb97x_df = (
            wb97x_rks
            and density_fitting_mode == _native.DENSITY_FITTING_CUDA
            and self._auxiliary_basis is not None
        )
        auxiliary_basis = getattr(self, "_auxiliary_basis", None)
        auxiliary_ecp_free = auxiliary_basis is not None and not (
            isinstance(auxiliary_basis, BasisSet)
            and any(element.ecp_core_electrons for element in auxiliary_basis.elements)
        )
        # All CUDA host-range catalog recipes share the same native DF full-range
        # + erf-LR (or mixed DF + Direct LR) stationary force consumer across both
        # spins, both basis representations, and all-electron shells through f.
        host_range_df = (
            libxc_point is not None
            and density_fitting_mode == _native.DENSITY_FITTING_CUDA
            and (not wb97x_rks or auxiliary_basis is not None)
            and (auxiliary_basis is None or auxiliary_ecp_free)
        )
        automatic_cuda_df = (
            self._automatic_libxc_name is not None
            and self._device_name == "cuda"
            and density_fitting_mode == _native.DENSITY_FITTING_CUDA
            and self._dispersion_method_ir is None
        )
        automatic_cuda_force = False
        if (
            (self._automatic_libxc_name is not None or self._cuda_libxc_recipe)
            and self._device_name == "cuda"
            and (
                self._precision_mode == _native.PRECISION_FP64
                or (
                    wb97x_df
                    and self._precision_mode == _native.PRECISION_AUTO
                    and self._application_precision_budget is None
                )
            )
            and (
                density_fitting_mode == _native.DENSITY_FITTING_NONE
                or host_range_df
                or automatic_cuda_df
            )
            and self._ks_options.xc_schedule == "device_fused"
            and (
                (not basis_has_ecp and cuda_nonlocal_force_basis_eligible(self._basis))
                or (
                    self._automatic_libxc_name is not None
                    and not self._cuda_libxc_recipe
                    and qualified_basis(self._basis)
                    and (
                        density_fitting_mode == _native.DENSITY_FITTING_NONE
                        or auxiliary_ecp_free
                    )
                )
            )
        ):
            from .resources_ks import native_cuda_stationary_model_available

            automatic_cuda_force = native_cuda_stationary_model_available(
                self._library,
                self._ks_options,
                precision="fp64",
                max_iterations=self._max_iterations,
                diis_history=self._diis_history,
                energy_tolerance=self._energy_tolerance,
                density_tolerance=self._density_tolerance,
                screening_tolerance=self._screening_tolerance,
                fitted=(
                    self._density_fitting_memory_budget_bytes,
                    self._density_fitting_relative_threshold,
                )
                if (host_range_df or automatic_cuda_df)
                else None,
            )
        automatic_cpu_direct_force = (
            self._automatic_libxc_name is not None
            and self._device_name == "cpu"
            and density_fitting_mode == _native.DENSITY_FITTING_NONE
            and self._precision_mode == _native.PRECISION_FP64
            and self._dispersion_method_ir is None
            and self._ks_options is not None
            and self._ks_options.execution_plan.nonlocal_correlation is None
            and all(
                term.operator == "full-range"
                for term in self._ks_options.execution_plan.exchange
            )
            and (
                (not basis_has_ecp and qualified_all_electron_basis(self._basis))
                or (basis_has_ecp and qualified_basis(self._basis))
            )
        )
        automatic_cpu_df_force = (
            self._automatic_libxc_name is not None
            and self._device_name == "cpu"
            and density_fitting_mode
            in (_native.DENSITY_FITTING_CPU_REFERENCE, _native.DENSITY_FITTING_AUTO)
            and self._precision_mode == _native.PRECISION_FP64
            and (
                not basis_has_ecp
                or (auxiliary_ecp_free and qualified_basis(self._basis))
            )
            and self._dispersion_method_ir is None
            and self._ks_options is not None
            and self._ks_options.execution_plan.nonlocal_correlation is None
            and all(
                term.operator == "full-range"
                for term in self._ks_options.execution_plan.exchange
            )
        )
        semilocal_force = (
            (
                (self._automatic_libxc_name is None and not self._cuda_libxc_recipe)
                or cpu_direct_semilocal_force
                or automatic_cuda_force
            )
            and self._ks_options is not None
            and self._ks_options.coefficients == (1.0, 1.0, 0.0)
            and not (
                self._device_name == "cuda"
                and self._ks_options.execution_plan.nonlocal_correlation is not None
            )
            and (
                self._device_name == "cuda"
                or (
                    self._device_name == "cpu"
                    and (qualified_basis(self._basis) or cpu_direct_semilocal_force)
                )
            )
        )
        cuda_hybrid_force = (
            self._device_name == "cuda"
            and (
                not basis_has_ecp
                or (
                    self._precision_mode == _native.PRECISION_FP64
                    and qualified_basis(self._basis)
                )
            )
            and self._ks_options is not None
            and self._ks_options.xc_schedule == "device_fused"
            and cuda_global_hybrid_force_eligible(self._ks_options.method_ir)
        )
        from ._native_hessian import has_cuda_r2scan_stationary_domain

        cuda_r2scan_rvv10_force = (
            self._device_name == "cuda"
            and self._precision_mode == _native.PRECISION_FP64
            and self._ks_options is not None
            and self._ks_options.xc_schedule == "device_fused"
            and self._application_precision_budget is None
            and self._dispersion_method_ir is None
            and is_canonical_r2scan_rvv10(self._ks_options.method_ir)
            and (
                self._ks_options.grid is None
                or self._ks_options.grid.partition_iterations == 3
            )
            and (
                self._ks_options.nonlocal_grid is None
                or self._ks_options.nonlocal_grid.partition_iterations == 3
            )
            and has_cuda_r2scan_stationary_domain(self._library)
        )
        cuda_nonlocal_force = (
            self._device_name == "cuda"
            and not self._cuda_libxc_recipe
            and self._ks_options is not None
            and self._ks_options.execution_plan.nonlocal_correlation is not None
            and (
                (not basis_has_ecp and self._ks_options.has_range_exchange)
                or (
                    cuda_r2scan_rvv10_force
                    and (not basis_has_ecp or qualified_basis(self._basis))
                )
            )
            and cuda_nonlocal_force_basis_eligible(self._basis)
        )
        from ._df_precision import fitted_scf_budget_admitted

        fitted_budget = fitted_scf_budget_admitted(
            self, self._application_precision_budget
        )
        fitted_pbe_auto = False
        if (
            self._device_name == "cuda"
            and self._precision_mode == _native.PRECISION_AUTO
            and density_fitting_mode
            in (_native.DENSITY_FITTING_CUDA, _native.DENSITY_FITTING_AUTO)
            and not basis_has_ecp
            and self._application_precision_budget is None
            and self._dispersion_method_ir is None
            and self._automatic_libxc_name is None
            and self._ks_options is not None
            and not self._ks_options.uses_host_xc_schedule
        ):
            fitted_pbe_auto = (
                self._ks_options.method_ir.identity
                == resolve_method("PBE", spin="unpolarized").identity
            )
        fitted_rsh_auto = False
        if (
            self._device_name == "cuda"
            and self._precision_mode == _native.PRECISION_AUTO
            and density_fitting_mode
            in (_native.DENSITY_FITTING_CUDA, _native.DENSITY_FITTING_AUTO)
            and (
                not basis_has_ecp
                or (
                    isinstance(self._basis, BasisSet)
                    and any(
                        element.ecp_core_electrons == 0
                        and all(shell.angular_momentum <= 2 for shell in element.shells)
                        for element in self._basis.elements
                    )
                )
            )
            and self._application_precision_budget is None
            and self._automatic_libxc_name is None
            and self._ks_options is not None
            and not self._ks_options.uses_host_xc_schedule
            and self._ks_options.method_ir.spin == "unpolarized"
        ):
            _plan = self._ks_options.execution_plan
            fitted_rsh_auto = (
                _plan.nonlocal_correlation is None
                and {term.operator for term in _plan.exchange}
                == {"short-range", "long-range"}
                and (
                    cuda_mixed_density_fitted_force_eligible(self._ks_options.method_ir)
                    or wb97x_df
                )
            )
        self._fitted_rsh_auto = fitted_rsh_auto
        density_fitted_force = (
            self._compiled_user_xc is None
            and density_fitting_mode != _native.DENSITY_FITTING_NONE
            and (
                self._precision_mode == _native.PRECISION_FP64
                or fitted_budget
                or fitted_rsh_auto
            )
            and (
                not basis_has_ecp
                or (
                    (
                        self._precision_mode == _native.PRECISION_FP64
                        or fitted_budget
                        or fitted_rsh_auto
                    )
                    and (
                        qualified_basis(self._basis)
                        or (
                            self._dispersion_method_ir is not None
                            and self._dispersion_method_ir.basis is not None
                            and cuda_nonlocal_force_basis_eligible(self._basis)
                        )
                    )
                    and getattr(self, "_auxiliary_basis", None) is not None
                    and not (
                        isinstance(self._auxiliary_basis, BasisSet)
                        and any(
                            element.ecp_core_electrons
                            for element in self._auxiliary_basis.elements
                        )
                    )
                )
            )
            and self._automatic_libxc_name is None
            and self._density_fitted_composite_force_eligible()
            and self._ks_options is not None
            and split_hybrid_df_force_admitted(
                self._ks_options.method_ir,
                backend=self._device_name,
                xc_schedule=self._ks_options.xc_schedule,
            )
            and (
                (
                    self._ks_options.execution_plan.nonlocal_correlation is None
                    and all(
                        term.operator == "full-range"
                        for term in self._ks_options.execution_plan.exchange
                    )
                )
                or (
                    self._device_name == "cuda"
                    and self._ks_options.xc_schedule == "device_fused"
                    and cuda_nonlocal_force_basis_eligible(self._basis)
                    and (
                        self._ks_options.execution_plan.nonlocal_correlation is not None
                        or (
                            (
                                self._precision_mode == _native.PRECISION_FP64
                                or fitted_rsh_auto
                                or fitted_budget
                            )
                            and (
                                cuda_range_only_force_basis_eligible(self._basis)
                                or (
                                    self._dispersion_method_ir is not None
                                    and self._dispersion_method_ir.basis is not None
                                    and cuda_nonlocal_force_basis_eligible(self._basis)
                                )
                            )
                        )
                    )
                    and cuda_mixed_density_fitted_force_eligible(
                        self._ks_options.method_ir
                    )
                )
                or (
                    self._device_name == "cpu"
                    and mixed_density_fitted_force_eligible(
                        self._ks_options.method_ir, backend="cpu"
                    )
                )
            )
            and (self._device_name == "cpu" or self._device_name == "cuda")
        )
        if (
            self._capabilities.family == "density_functional"
            and (
                (
                    density_fitting_mode == _native.DENSITY_FITTING_NONE
                    and (
                        semilocal_force
                        or automatic_cuda_force
                        or automatic_cpu_direct_force
                        or cpu_composed_all_electron_force
                        or cuda_hybrid_force
                        or cuda_nonlocal_force
                    )
                )
                or ((host_range_df or automatic_cuda_df) and automatic_cuda_force)
                or automatic_cpu_df_force
                or density_fitted_force
                or (
                    self._ks_options is not None
                    and self._ks_options.exchange_provider == "cosx-v1"
                )
            )
            and not (
                self._device_name == "cuda"
                and basis_has_ecp
                and not qualified_basis(self._basis)
                and not (
                    self._dispersion_method_ir is not None
                    and self._dispersion_method_ir.basis is not None
                    and cuda_nonlocal_force_basis_eligible(self._basis)
                )
            )
            and self._method in _method_manifest.NATIVE_DFT_METHOD_IDS
        ):
            # Python public capability layered on the native KS prepared owner
            # plus the backend's compiled stationary gradient consumer.
            # Keep the backend-neutral C registry conservative.
            # ECP promotion admits s/p/d on CPU and s/p on CUDA, in both layouts. The shared
            # nine-source consumer also enforces shape, byte and work caps;
            # higher-angular ECP domains remain energy-only.
            self._capabilities = replace(
                self._capabilities,
                supported_properties=self._capabilities.supported_properties
                | {"forces"},
            )
        return fitted_budget, fitted_pbe_auto, wb97x_df

    def _admit_second_order_capabilities(
        self,
        *,
        basis_has_ecp: bool,
        density_fitting_mode: int,
        device: str,
        fitted_pbe_auto: bool,
        wb97x_df: bool,
    ) -> None:
        """Resolve native CPU/CUDA second-order (HVP/Hessian) ownership and capabilities."""
        from generativeqc_compiler.method import resolve_method

        from ._named_ks import matches_catalog_method
        from .ks import (
            cpu_semilocal_composite_second_order_eligible,
            cuda_pbe_range_stationary_second_order_eligible,
            cuda_semilocal_stationary_second_order_eligible,
            full_range_stationary_second_order_eligible,
            gqc_rxn3c_stationary_second_order_eligible,
            stationary_second_order_eligible,
            wb97x_stationary_second_order_eligible,
        )

        second_order_basis = self._basis is not None and (
            isinstance(self._basis, str)
            or (
                isinstance(self._basis, BasisSet)
                and all(
                    shell.angular_momentum <= 3
                    for element in self._basis.elements
                    for shell in element.shells
                )
            )
            or (
                not isinstance(self._basis, BasisSet)
                and not isinstance(self._basis, str)
                and all(shell.angular_momentum <= 3 for shell in self._basis)
            )
        )
        graph = None if self._ks_options is None else self._ks_options.method_ir
        spin_suffix = (
            "uks" if graph is not None and graph.spin == "polarized" else "rks"
        )
        native_cpu_b3lyp = (
            self._device_name == "cpu"
            and graph is not None
            and (
                matches_catalog_method(
                    self._library,
                    graph,
                    f"b3lyp-{spin_suffix}",
                    _native.BACKEND_CPU_REFERENCE,
                    legacy_identifier="B3LYP",
                )
            )
        )
        cpu_df_explicit = (
            density_fitting_mode == _native.DENSITY_FITTING_CPU_REFERENCE
            or (
                density_fitting_mode == _native.DENSITY_FITTING_AUTO
                and self._auxiliary_basis is not None
            )
        )
        cpu_df_admitted = (
            density_fitting_mode == _native.DENSITY_FITTING_NONE or cpu_df_explicit
        )
        cpu_direct_r2scan = (
            graph is not None
            and density_fitting_mode == _native.DENSITY_FITTING_NONE
            and not basis_has_ecp
            and cpu_semilocal_composite_second_order_eligible(
                graph, include_lda_pbe=False
            )
        )
        cpu_df_all_electron = (
            graph is not None
            and cpu_df_explicit
            and not basis_has_ecp
            and (
                full_range_stationary_second_order_eligible(graph)
                or cpu_semilocal_composite_second_order_eligible(
                    graph, include_lda_pbe=True
                )
            )
        )
        self._composite_rks_second_order = graph is not None and (
            (
                self._ks_options.has_nonlocal_correlation
                and matches_catalog_method(
                    self._library,
                    graph,
                    f"wb97m-v-{spin_suffix}",
                    _native.BACKEND_CPU_REFERENCE
                    if device == "cpu"
                    else _native.BACKEND_CUDA,
                    legacy_identifier="WB97M-V",
                )
            )
            or (
                self._device_name == "cpu"
                and cpu_df_admitted
                and not basis_has_ecp
                and wb97x_stationary_second_order_eligible(self._ks_options.method_ir)
            )
            or (
                self._device_name == "cpu"
                and density_fitting_mode == _native.DENSITY_FITTING_NONE
                and gqc_rxn3c_stationary_second_order_eligible(
                    self._ks_options.method_ir
                )
            )
            or (
                self._device_name == "cpu"
                and (
                    (
                        density_fitting_mode == _native.DENSITY_FITTING_NONE
                        and (not basis_has_ecp or native_cpu_b3lyp)
                        and full_range_stationary_second_order_eligible(
                            self._ks_options.method_ir
                        )
                    )
                    or cpu_direct_r2scan
                    or cpu_df_all_electron
                    or (
                        density_fitting_mode == _native.DENSITY_FITTING_NONE
                        and not basis_has_ecp
                        and self._method == _native.METHOD_PBE_D4_RKS
                    )
                )
            )
        )
        self._cuda_r2scan_stationary = False
        self._cuda_pbe_range_stationary = False
        self._cuda_wb97x_stationary = False
        self._cuda_gqc_rxn3c_stationary = False
        self._cuda_split_hybrid_stationary: tuple[str, str] | None = None
        self._cuda_direct_hybrid_energy_plan = False
        cuda_named_correction = False
        cuda_intrinsic_pbe_d4 = False
        if (
            self._device_name == "cuda"
            and self._precision_mode in (_native.PRECISION_FP64, _native.PRECISION_AUTO)
            and self._ks_options is not None
            and not self._ks_options.uses_host_xc_schedule
            and self._application_precision_budget is None
            and self._automatic_libxc_name is None
            and (
                self._ks_options.grid is None
                or self._ks_options.grid.partition_iterations == 3
            )
        ):
            from ._named_ks import select_named_program
            from ._native_hessian import (
                canonical_cuda_split_hybrid_domain,
                has_cuda_r2scan_stationary_domain,
            )
            from .ks import is_canonical_r2scan_rvv10

            graph = self.method_ir
            electronic = self._ks_options.method_ir
            self._cuda_gqc_rxn3c_stationary = (
                density_fitting_mode
                in (
                    _native.DENSITY_FITTING_NONE,
                    _native.DENSITY_FITTING_CUDA,
                    _native.DENSITY_FITTING_AUTO,
                )
                and gqc_rxn3c_stationary_second_order_eligible(electronic)
                and (
                    self._dispersion_method_ir is None
                    or select_named_program(self._library, graph, _native.BACKEND_CUDA)
                    is not None
                )
            )
        if (
            self._device_name == "cuda"
            and self._precision_mode == _native.PRECISION_FP64
            and self._ks_options is not None
            and not self._ks_options.uses_host_xc_schedule
            and self._application_precision_budget is None
            and self._automatic_libxc_name is None
            and (
                self._ks_options.grid is None
                or self._ks_options.grid.partition_iterations == 3
            )
        ):
            from ._named_ks import select_named_program
            from ._native_hessian import (
                canonical_cuda_split_hybrid_domain,
                has_cuda_r2scan_stationary_domain,
            )
            from .ks import is_canonical_r2scan_rvv10

            graph = self.method_ir
            electronic = self._ks_options.method_ir
            self._cuda_pbe_range_stationary = (
                self._dispersion_method_ir is None
                and density_fitting_mode
                in (
                    _native.DENSITY_FITTING_NONE,
                    _native.DENSITY_FITTING_CUDA,
                )
                and hasattr(self._library, "generativeqc_resource_ks_cuda_rebuild_v1")
                and cuda_pbe_range_stationary_second_order_eligible(electronic)
            )
            self._cuda_wb97x_stationary = (
                self._dispersion_method_ir is None
                and not basis_has_ecp
                and (density_fitting_mode == _native.DENSITY_FITTING_NONE or wb97x_df)
                and wb97x_stationary_second_order_eligible(electronic)
            )
            self._cuda_direct_hybrid_energy_plan = (
                density_fitting_mode == _native.DENSITY_FITTING_NONE
                and self._dispersion_method_ir is None
                and bool(self._ks_options.coefficients[2])
                and cuda_semilocal_stationary_second_order_eligible(electronic)
            )
            split_domain = canonical_cuda_split_hybrid_domain(self._library, graph)
            if (
                split_domain is not None
                and (
                    self._dispersion_method_ir is None
                    or select_named_program(self._library, graph, _native.BACKEND_CUDA)
                    is not None
                )
                and (
                    density_fitting_mode == _native.DENSITY_FITTING_NONE
                    or (
                        density_fitting_mode == _native.DENSITY_FITTING_CUDA
                        and self._auxiliary_basis is not None
                    )
                )
            ):
                self._cuda_split_hybrid_stationary = (graph.identifier, split_domain)
            variational_available = has_cuda_r2scan_stationary_domain(self._library)
            canonical_r2scan, canonical_composite = (
                _calc_mod()._cuda_r2scan_stationary_catalog_matches(
                    self._library, graph, electronic
                )
                if variational_available
                else (False, False)
            )
            if self._dispersion_method_ir is not None and (
                canonical_r2scan
                or self._cuda_gqc_rxn3c_stationary
                or cuda_semilocal_stationary_second_order_eligible(electronic)
                or split_domain is not None
            ):
                # The linked endpoint cannot see standalone Python correction
                # owners. Admit only an exact catalog-backed full graph.
                cuda_named_correction = (
                    select_named_program(self._library, graph, _native.BACKEND_CUDA)
                    is not None
                )
            cuda_intrinsic_pbe_d4 = self._method == _native.METHOD_PBE_D4_RKS and (
                graph.semantic_payload()
                == resolve_method(
                    "PBE-D4(BJ-EEQ-ATM)", spin="unpolarized"
                ).semantic_payload()
            )
            self._cuda_r2scan_stationary = (
                canonical_composite
                or (
                    canonical_r2scan
                    and (self._dispersion_method_ir is None or cuda_named_correction)
                )
                or (
                    variational_available
                    and self._dispersion_method_ir is None
                    and is_canonical_r2scan_rvv10(electronic)
                    and (
                        self._ks_options.nonlocal_grid is None
                        or self._ks_options.nonlocal_grid.partition_iterations == 3
                    )
                )
            )
        if self._cuda_gqc_rxn3c_stationary and self._dispersion_method_ir is not None:
            cuda_named_correction = True
        self._cuda_intrinsic_pbe_d4 = cuda_intrinsic_pbe_d4
        self._cuda_named_correction = cuda_named_correction
        self._cuda_rks_second_order = (
            self._device_name == "cuda"
            and self._ks_options is not None
            and (
                self._composite_rks_second_order
                or (
                    density_fitting_mode
                    in (
                        _native.DENSITY_FITTING_NONE,
                        _native.DENSITY_FITTING_CUDA,
                        _native.DENSITY_FITTING_AUTO,
                    )
                    and (
                        self._cuda_r2scan_stationary
                        or self._cuda_pbe_range_stationary
                        or self._cuda_wb97x_stationary
                        or self._cuda_gqc_rxn3c_stationary
                        or self._cuda_split_hybrid_stationary is not None
                        or cuda_intrinsic_pbe_d4
                        or cuda_semilocal_stationary_second_order_eligible(
                            self._ks_options.method_ir
                        )
                    )
                )
            )
        )
        # AUTO is only a preconvergence policy. The native Hessian requires
        # proof of a fresh FP64 Fock from the accepted SCF generation.
        auto_cuda_second_order = (
            self._device_name == "cuda"
            and self._cuda_rks_second_order
            and self._precision_mode == _native.PRECISION_AUTO
            and (
                self._cuda_gqc_rxn3c_stationary
                or (
                    (
                        density_fitting_mode == _native.DENSITY_FITTING_NONE
                        or fitted_pbe_auto
                    )
                    and not basis_has_ecp
                    and self._dispersion_method_ir is None
                    and not cuda_intrinsic_pbe_d4
                    and self._method != _native.METHOD_PBE_D4_RKS
                )
            )
            and self._application_precision_budget is None
            and not self._ks_options.uses_host_xc_schedule
        )
        stationary_semilocal = self._ks_options is not None and (
            stationary_second_order_eligible(self._ks_options.method_ir)
        )
        # Without a separately qualified composite route, UKS depends on the
        # native library's exact total-method binding, not a Python name list.
        native_cpu_exact_uks = (
            self._device_name == "cpu"
            and density_fitting_mode == _native.DENSITY_FITTING_NONE
            and self._ks_options is not None
            and self._ks_options.method_ir.spin == "polarized"
            and not self._composite_rks_second_order
        )
        canonical_cpu_ecp_linked = (
            self._device_name == "cpu"
            and density_fitting_mode == _native.DENSITY_FITTING_NONE
            and graph is not None
            and any(
                matches_catalog_method(
                    self._library,
                    graph,
                    f"{family}-{spin_suffix}",
                    _native.BACKEND_CPU_REFERENCE,
                    legacy_identifier=legacy,
                )
                for family, legacy in (
                    ("lda", "LDA"),
                    ("pbe", "PBE"),
                    ("pbe0", "PBE0"),
                    ("b3lyp", "B3LYP"),
                )
            )
        )
        second_order_context = (
            (self._device_name == "cpu" or self._cuda_rks_second_order)
            and (
                self._cuda_rks_second_order
                or not self._ks_options
                or not self._ks_options.has_separate_nonlocal_grid
            )
            and (
                not basis_has_ecp
                or canonical_cpu_ecp_linked
                or (
                    self._composite_rks_second_order
                    and (
                        self._ks_options.has_nonlocal_correlation
                        or gqc_rxn3c_stationary_second_order_eligible(
                            self._ks_options.method_ir
                        )
                    )
                )
                or self._cuda_rks_second_order
            )
            and (
                density_fitting_mode == _native.DENSITY_FITTING_NONE
                or self._composite_rks_second_order
                or self._cuda_rks_second_order
            )
            and (
                self._precision_mode == _native.PRECISION_FP64 or auto_cuda_second_order
            )
            and self._automatic_libxc_name is None
            and second_order_basis
            and self._ks_options is not None
            and (
                stationary_semilocal
                or canonical_cpu_ecp_linked
                or self._composite_rks_second_order
                or self._cuda_rks_second_order
                or native_cpu_exact_uks
            )
        )
        # Canonical B3LYP uses the exact linked CPU closure, never a silent JIT
        # substitute when the installed native package omits that closure.
        self._native_cpu_second_order = (
            self._composite_rks_second_order
            and native_cpu_b3lyp
            and density_fitting_mode == _native.DENSITY_FITTING_NONE
            and self._dispersion_method_ir is None
        )
        if (
            second_order_context
            and self._device_name == "cpu"
            and density_fitting_mode == _native.DENSITY_FITTING_NONE
            and (
                stationary_semilocal
                or canonical_cpu_ecp_linked
                or native_cpu_exact_uks
                or (
                    self._composite_rks_second_order
                    and (
                        native_cpu_b3lyp
                        or (
                            graph.spin == "unpolarized"
                            and matches_catalog_method(
                                self._library,
                                graph,
                                "pbe0-rks",
                                _native.BACKEND_CPU_REFERENCE,
                                legacy_identifier="PBE0",
                            )
                        )
                    )
                )
            )
        ):
            # Only previously qualified contexts retain a compatibility route
            # when the package lacks its exact physical binding.
            from ._native_cpu_hessian import linked_method

            self._native_cpu_second_order = linked_method(
                self._library, self.method_ir.identity
            )
        if (
            self._compiled_user_xc is not None
            and self._compiled_user_xc.response_order == 2
            and self._device_name == "cpu"
            and self._precision_mode == _native.PRECISION_FP64
            and density_fitting_mode == _native.DENSITY_FITTING_NONE
            and not basis_has_ecp
            and self._dispersion_method_ir is None
        ):
            from ._native_cpu_hessian import compiled_expression_available

            self._native_cpu_second_order = compiled_expression_available(self._library)
        self._native_cpu_scalar_only_second_order = self._native_cpu_second_order and (
            self._composite_rks_second_order
            or native_cpu_exact_uks
            or self._compiled_user_xc is not None
        )
        self._d3_second_order_spec = None
        self._additive_second_order_specs = None
        additive_method_ir = (
            self._dispersion_method_ir
            if self._dispersion_method_ir is not None
            else (self.method_ir if self._method == _native.METHOD_PBE_D4_RKS else None)
        )
        self._additive_second_order_method_ir = additive_method_ir
        if (
            additive_method_ir is not None
            and self._device_name == "cpu"
            and self._ks_options is not None
            and (
                full_range_stationary_second_order_eligible(self._ks_options.method_ir)
                or cpu_semilocal_composite_second_order_eligible(
                    self._ks_options.method_ir, include_lda_pbe=cpu_df_explicit
                )
                or wb97x_stationary_second_order_eligible(self._ks_options.method_ir)
                or gqc_rxn3c_stationary_second_order_eligible(
                    self._ks_options.method_ir
                )
                or self._method == _native.METHOD_PBE_D4_RKS
                or self._native_cpu_second_order
            )
        ):
            from .d3_hessian import additive_second_order_specs, second_order_spec

            self._d3_second_order_spec = second_order_spec(additive_method_ir)
            self._additive_second_order_specs = additive_second_order_specs(
                additive_method_ir
            )
        # Public second-order endpoints require an admitted native or explicit
        # composite owner; never fall back to the legacy Cartesian Python RKS
        # Hessian controller when the linked native owner is absent.
        public_rks_second_order = (
            self._compiled_user_xc is not None and self._native_cpu_second_order
        ) or (
            second_order_context
            and (not native_cpu_exact_uks or self._native_cpu_second_order)
            and (
                self._dispersion_method_ir is None
                or self._d3_second_order_spec is not None
                or self._additive_second_order_specs is not None
                or self._cuda_r2scan_stationary
                or cuda_named_correction
            )
            and (
                self._native_cpu_second_order
                or self._composite_rks_second_order
                or self._cuda_rks_second_order
            )
        )
        self._cuda_hessian_package_error = None
        if public_rks_second_order and self._device_name == "cuda":
            from ._native_hessian import cuda_hessian_bridge

            try:
                cuda_hessian_bridge(self._library)
            except NotImplementedError as error:
                self._cuda_hessian_package_error = str(error)
        if public_rks_second_order and self._cuda_hessian_package_error is None:
            common_second_order_options = frozenset(
                (
                    "integral_budget_bytes",
                    "grid_budget_bytes",
                    "output_budget_bytes",
                    "solver_options",
                )
            )
            if self._native_cpu_second_order:
                second_order_backend = "native_cpu"
                second_order_options = common_second_order_options | frozenset(
                    (
                        "numeric_budget_bytes",
                        "response_budget_bytes",
                        "max_eri_primitives",
                        "max_map_terms",
                    )
                )
            elif self._cuda_rks_second_order:
                second_order_backend = "native_cuda"
                second_order_options = common_second_order_options | frozenset(
                    ("max_nonlocal_pairs", "response_cache_precision")
                )
            else:
                second_order_backend = "composite_cpu"
                second_order_options = common_second_order_options | frozenset(
                    ("max_nonlocal_pairs",)
                )
            self._capabilities = replace(
                self._capabilities,
                supported_second_order=frozenset(("hvp", "hessian")),
                second_order_backend=second_order_backend,
                second_order_options=second_order_options,
            )

    def _validate_method_specific_execution_options(
        self,
        *,
        auxiliary_basis: typing.Any,
        density_fitting_mode: int,
        device: str,
        target_accuracy: TargetAccuracy | None,
        intrinsic_df_rccsdt: bool,
        unrestricted_correlated: bool,
        fitted_budget: bool,
        fitted_pbe_auto: bool,
    ) -> None:
        """Enforce coupled-cluster and DFT precision/DF/target-accuracy guards."""
        if (
            self._method in _COUPLED_CLUSTER_METHODS
            and not intrinsic_df_rccsdt
            and not unrestricted_correlated
        ):
            if density_fitting_mode != _native.DENSITY_FITTING_NONE:
                raise NotImplementedError(
                    "native coupled-cluster density fitting is not implemented"
                )
            if auxiliary_basis is not None:
                raise ValueError(
                    "conventional coupled-cluster methods do not accept an auxiliary basis"
                )
        if self._capabilities.family == "density_functional":
            if (
                self._precision_mode == _native.PRECISION_AUTO
                and self._device_name != "cuda"
            ):
                raise NotImplementedError(
                    "DFT automatic precision currently requires CUDA"
                )
            if density_fitting_mode != _native.DENSITY_FITTING_NONE:
                # DF changes the Hamiltonian. Keep its backend explicit; the
                # stationary force consumer is admitted only through the
                # token-bound auxiliary/metric-response provider above.
                if self._precision_mode != _native.PRECISION_FP64 and not (
                    fitted_budget or fitted_pbe_auto or self._fitted_rsh_auto
                ):
                    raise NotImplementedError(
                        "DFT density fitting requires precision='fp64'"
                    )
                if (
                    density_fitting_mode == _native.DENSITY_FITTING_CPU_REFERENCE
                    and device != "cpu"
                ) or (
                    density_fitting_mode == _native.DENSITY_FITTING_CUDA
                    and device != "cuda"
                ):
                    raise ValueError(
                        "DFT density-fitting backend must match device; use 'auto' to follow it"
                    )
            if target_accuracy is not None:
                raise NotImplementedError(
                    "DFT accuracy-model identities are not implemented yet"
                )

    def _configure_initial_guess_capabilities(self, *, basis_has_ecp: bool) -> None:
        """Resolve automatic/explicit initial guess admission and update capabilities."""
        restricted = self._method == _native.METHOD_RHF or (
            self._ks_options is not None
            and self._ks_options.method_ir.spin == "unpolarized"
        )
        if self._automatic_initial_guess:
            from .initial_guess import (
                automatic_initial_guess_candidate,
            )

            candidate, self._native_automatic_initial_guess_kind = (
                automatic_initial_guess_candidate(
                    self,
                    restricted=restricted,
                    has_ecp=False,
                )
            )
            if candidate is not None:
                # Unused ECP records do not change the target. CUDA checks actual
                # atoms in initial_guess_for_systems; CPU resolves each native item.
                self._initial_guess = candidate

        if self._initial_guess is not None:
            from .initial_guess import (
                _initial_guess_precision,
                require_initial_guess_library,
            )

            minao = self._initial_guess.kind in ("minao", "huckel")
            if self._native_automatic_initial_guess_kind is None:
                # Explicit choices have not passed automatic model admission.
                backend_ok = self._device_name == "cpu" or (
                    minao
                    and self._device_name == "cuda"
                    and (
                        self._capabilities.family == "density_functional"
                        or (
                            self._initial_guess.kind == "huckel"
                            and self._method == _native.METHOD_RHF
                        )
                    )
                )
                if (
                    not backend_ok
                    or (
                        _initial_guess_precision(self)
                        if minao
                        else self._precision_mode
                    )
                    != _native.PRECISION_FP64
                    or (
                        self._density_fitting_mode != _native.DENSITY_FITTING_NONE
                        and self._initial_guess.kind != "huckel"
                    )
                    or not restricted
                    or (basis_has_ecp and not self._automatic_initial_guess)
                    or self._capabilities.family
                    not in ("hartree_fock", "density_functional")
                ):
                    raise NotImplementedError(
                        "MINAO requires FP64 all-electron restricted exact CPU HF/KS or CUDA KS; Huckel also supports CUDA RHF and restricted DF HF/KS"
                        if minao
                        else "preliminary SCF requires CPU FP64 all-electron restricted exact HF/KS"
                    )
            if not self._automatic_initial_guess:
                require_initial_guess_library(self._library)
            self._capabilities = replace(
                self._capabilities,
                supported_properties=(
                    self._capabilities.supported_properties
                    if minao
                    else frozenset({"energy"})
                ),
                supported_second_order=(
                    self._capabilities.supported_second_order
                    if self._automatic_initial_guess
                    else frozenset()
                ),
            )

    def _initialize_execution(
        self,
        *,
        method: typing.Any,
        auxiliary_basis: typing.Any,
        density_fitting_mode: int,
        device: str,
        target_accuracy: TargetAccuracy | None,
        energy_tolerance: float | None,
        density_tolerance: float | None,
        intrinsic_df_rccsdt: bool,
        unrestricted_correlated: bool,
    ) -> None:
        """Admit arithmetic, capabilities and guesses without resolving a new model.

        Ordinary calculators and application profiles use the same validation.
        This construction-only phase allocates no molecular workspace; failed
        optional arithmetic can therefore retry the immutable resolved model.
        """
        self._validate_execution_abi_and_precision(
            method=method,
            density_fitting_mode=density_fitting_mode,
            device=device,
            energy_tolerance=energy_tolerance,
            density_tolerance=density_tolerance,
        )
        basis_has_ecp = isinstance(self._basis, BasisSet) and any(
            element.ecp_core_electrons for element in self._basis.elements
        )
        fitted_budget, fitted_pbe_auto, wb97x_df = self._admit_dft_force_capabilities(
            basis_has_ecp=basis_has_ecp,
            density_fitting_mode=density_fitting_mode,
        )
        self._admit_second_order_capabilities(
            basis_has_ecp=basis_has_ecp,
            density_fitting_mode=density_fitting_mode,
            device=device,
            fitted_pbe_auto=fitted_pbe_auto,
            wb97x_df=wb97x_df,
        )
        self._validate_method_specific_execution_options(
            auxiliary_basis=auxiliary_basis,
            density_fitting_mode=density_fitting_mode,
            device=device,
            target_accuracy=target_accuracy,
            intrinsic_df_rccsdt=intrinsic_df_rccsdt,
            unrestricted_correlated=unrestricted_correlated,
            fitted_budget=fitted_budget,
            fitted_pbe_auto=fitted_pbe_auto,
        )
        self._configure_initial_guess_capabilities(basis_has_ecp=basis_has_ecp)

    def _density_fitted_composite_force_eligible(self) -> bool:
        """Keep DF correction admission separate from fitted electronic forces.

        Canonical r2SCAN-3c (bound D4+gCP) and intrinsic PBE-D4 (additive D4
        dispersion) both own qualified native gradients on fitted FP64 routes.
        Other corrected DF methods remain energy-only until qualified.
        """
        if self._method == _native.METHOD_PBE_D4_RKS:
            return (
                self._dispersion_method_ir is None
                and self._precision_mode == _native.PRECISION_FP64
            )
        graph = self._dispersion_method_ir
        if graph is None:
            return True
        if graph.identifier not in ("R2SCAN-3c", "GQC-RXN-3C"):
            return False
        from ._named_ks import matches_bound_catalog_manifest

        suffix = "uks" if graph.spin == "polarized" else "rks"
        selector = f"{graph.identifier.lower()}-{suffix}"
        return matches_bound_catalog_manifest(
            self._library,
            graph,
            selector,
            self._backend,
            legacy_identifier=graph.identifier,
        )

    def _default_properties(
        self, *, batch: bool = False, native_forces: bool = False
    ) -> frozenset[str]:
        """New bounded CPU forces are opt-in; retain established defaults."""
        from ._cpu_force_resources import qualified_direct_semilocal_context

        if (
            self._method
            in (
                _native.METHOD_RCCSD,
                _native.METHOD_UMP2,
                _native.METHOD_UCCSD,
                _native.METHOD_UCCSD_T,
            )
            or (
                not batch
                and self._method == _native.METHOD_MP2
                and self._density_fitting_mode != _native.DENSITY_FITTING_NONE
            )
            or (
                qualified_direct_semilocal_context(self)
                and not (native_forces and self._resource_budget is None)
            )
            or self._automatic_libxc_name is not None
            or self._cuda_libxc_recipe
            or (
                self._cpu_packed_eri_maximum_bytes and self._resource_budget is not None
            )
        ):
            return frozenset({"energy"})
        supported = self._capabilities.supported_properties
        if (
            native_forces
            and self._capabilities.family == "density_functional"
            and isinstance(self._basis, BasisSet)
            and any(element.ecp_core_electrons for element in self._basis.elements)
        ):
            # ECP method metadata also covers the narrower compatibility owner.
            # Only the actual prepared provider can extend its default outputs;
            # this must not widen that Python consumer's angular/resource domain.
            return supported | {"forces"}
        return supported

    def _resource_properties(self, properties: typing.Any) -> frozenset[str]:
        """Validate an output request before building its capacity contract."""
        if properties is None:
            return (
                frozenset({"energy"})
                if self._cpu_packed_eri_maximum_bytes
                else self._default_properties()
            )
        if isinstance(properties, (str, bytes)):
            raise TypeError("properties must be an iterable of property names")
        requested = frozenset(properties)
        if "energy" not in requested:
            raise ValueError("properties must include 'energy'")
        unsupported = requested - self._capabilities.supported_properties
        if unsupported and not (
            unsupported == {"forces"}
            and self._capabilities.family == "density_functional"
        ):
            raise ValueError(self._unsupported_properties_message(unsupported))
        return requested

    def _unsupported_properties_message(self, properties: Iterable[str]) -> str:
        """Identify physical MethodIR rather than mistaking its carrier for chemistry.

        Prepared owners can reject a narrower derivative domain than the method
        registry. Include the execution context without claiming a particular
        missing source or granting force support from conservative metadata.
        """
        graph = self.method_ir
        method = self._method_name if graph is None else graph.identifier
        context = ""
        if graph is not None:
            context = (
                f" (MethodIR {graph.manifest_identity}; "
                f"carrier {self._native_method_name!r}; "
                f"{self._device_name}/{self._representation_name} derivative domain)"
            )
        return f"method {method!r}{context} does not support properties: " + ", ".join(
            sorted(properties)
        )

    def _checked_rks_second_order_atoms(
        self,
        atoms: Iterable[Atom | tuple[str | int, Sequence[float]]],
        *,
        multiplicity: int,
        endpoint: str,
    ) -> tuple[Atom, ...]:
        from .periodic import _reject_unadmitted_periodic_system

        _reject_unadmitted_periodic_system(
            atoms,
            method_name=getattr(self, "_method_name", "<unknown>"),
            capabilities=getattr(self, "_capabilities", None),
            operation=endpoint,
        )
        if (
            self._ks_options is not None
            and self._ks_options.has_separate_nonlocal_grid
            and not self._cuda_rks_second_order
        ):
            raise NotImplementedError(
                "independent XC/VV10 Hessians and HVPs require native CUDA"
            )
        if endpoint not in self._capabilities.supported_second_order:
            if self._cuda_hessian_package_error is not None:
                raise NotImplementedError(self._cuda_hessian_package_error)
            graph = self.method_ir
            method = self._method_name if graph is None else graph.identifier
            raise NotImplementedError(
                f"method {method!r} does not expose public {endpoint}; "
                "qualified domains are CPU Direct all-electron FP64 LDA/PBE RKS "
                "and linked UKS, including exact linked PBE-D3(BJ), ATM off "
                "(spherical requires a linked owner); CPU Direct all-electron FP64 "
                "Cartesian/spherical PBE0 RKS or B3LYP RKS/UKS compositions with "
                "full-range exchange in (0, 1], optionally with uncut two-body "
                "D3(BJ); exact linked CPU PBE0 UKS with the same bounds; "
                "canonical linked CPU B3LYP RKS/UKS also admits scalar "
                "ECPs; CUDA FP64 LDA/PBE/PBE0/B3LYP RKS/UKS with direct "
                "or cutoff-separated CUDA DF integrals, with or without scalar ECP; "
                "CUDA FP64 variational r2SCAN, r2SCAN-3c, r2SCAN+rVV10 "
                "and qualified catalog D3/D4; opt-in CUDA FP64 "
                "PBE plus explicit range-separated HF; "
                "variational M06-2X or MN15 RKS/UKS with orbital shells through f; "
                "canonical FP64 all-electron WB97X RKS/UKS (CPU Direct/DF, "
                "CUDA Direct, and CUDA spherical RKS DF); "
                "or canonical FP64 WB97M-V RKS/UKS with "
                "CPU/CUDA, Cartesian/spherical, admitted DF and scalar ECPs"
            )
        if multiplicity != 1 and not (
            (
                self._composite_rks_second_order
                or self._cuda_rks_second_order
                or self._native_cpu_second_order
            )
            and self._ks_options.method_ir.spin == "polarized"
        ):
            raise NotImplementedError(
                "RKS requires multiplicity=1; open-shell second order requires "
                "an admitted polarized graph"
            )
        native_atoms = tuple(Atom.from_value(atom) for atom in atoms)
        if not native_atoms:
            raise ValueError("at least one atom is required")
        if self._cuda_split_hybrid_stationary is not None:
            # The molecular qualification covers spherical polarization; the
            # native endpoint separately admits the linked derivative leaves.
            basis_limits = [(None, 3, "orbital", "f")]
            if self._density_fitting_mode == _native.DENSITY_FITTING_CUDA:
                basis_limits.append((self._auxiliary_basis, 4, "auxiliary", "g"))
            for basis, limit, role, label in basis_limits:
                selected = self._basis_for_atoms(native_atoms, basis)
                spherical = (
                    selected.representation == "spherical"
                    if isinstance(selected, BasisSet)
                    else self._basis_representation == _native.BASIS_SPHERICAL
                )
                if any(
                    shell.angular_momentum > (limit if spherical else 1)
                    for shell in self._shells_for_atoms(native_atoms, basis)
                ):
                    raise NotImplementedError(
                        f"CUDA split-hybrid Hessian/HVP requires {role} shells "
                        f"through {label} "
                        "(spherical for d and higher)"
                    )
        return native_atoms

    def _run_public_rks_second_order(
        self,
        atoms: tuple[Atom, ...],
        *,
        charge: int,
        multiplicity: int,
        operation: typing.Callable[[typing.Any], typing.Any],
        cache: typing.Any = ".artifacts",
        output_budget_bytes: int | None = None,
        grid_budget_bytes: int = 2 << 30,
        max_nonlocal_pairs: int = 2_000_000_000,
    ) -> typing.Any:
        import time
        from types import MappingProxyType

        from generativeqc_compiler.dft import NativeAO

        from .composite_rks_hessian import CompositeRKSResponse

        if not self._composite_rks_second_order or self._device_name == "cuda":
            raise NotImplementedError(
                "public second-order execution requires a linked native CPU/CUDA owner "
                "or an admitted CPU composite second-order model"
            )
        started = time.perf_counter()
        if type(grid_budget_bytes) is not int or grid_budget_bytes < 1:
            raise ValueError("grid_budget_bytes must be a positive integer")
        if type(max_nonlocal_pairs) is not int or max_nonlocal_pairs < 1:
            raise ValueError("max_nonlocal_pairs must be a positive integer")
        factory = CompositeRKSResponse.from_native
        options = {
            "grid_budget_bytes": grid_budget_bytes,
            "max_nonlocal_pairs": max_nonlocal_pairs,
        }

        with self.prepare_batch(
            [atoms],
            charges=[charge],
            multiplicities=[multiplicity],
            warm_start=False,
        ) as batch:
            primal = batch.execute(strict=True, properties=("energy",)).items[0]
            with (
                NativeAO(
                    atoms,
                    basis=self._basis,
                    representation=self._representation_name,
                    charge=charge,
                    multiplicity=multiplicity,
                ) as basis,
                factory(batch, basis, **options) as operator,
            ):
                result = operation(operator)
                result = replace(
                    result,
                    _diagnostics=MappingProxyType(
                        {
                            **result.diagnostics,
                            "geometry_identity": operator.state.identity.geometry_identity,
                            "electronic_method_identity": self._ks_options.method_ir.identity,
                            "total_method_identity": self.method_ir.identity,
                            "total_method_manifest_identity": self.method_ir.manifest_identity,
                            "scf_density_sha256": hashlib.sha256(
                                np.asarray(operator.state.density, dtype="<f8").tobytes(
                                    order="C"
                                )
                            ).hexdigest(),
                            "scf_density_shape": tuple(operator.state.density.shape),
                            "scf_occupied_orbitals": tuple(
                                int(np.count_nonzero(occupations))
                                for occupations in operator.state.occupations
                            ),
                            "scf_physical_residual": operator.state.physical_residual,
                            "scf_basis_identity": operator.state.identity.basis_identity,
                            "scf_grid_identity": operator.state.identity.grid_identity,
                            "scf_grid_sha256": _calc_mod()._scf_grid_fingerprint(
                                operator.state.grid
                            ),
                            "scf_grid_point_count": len(operator.state.grid.points),
                        }
                    ),
                )
        del operator, basis, batch
        primal_diagnostics = {
            "scf_energy": primal.energy
            - (0 if primal.dispersion is None else primal.dispersion.energy),
            "total_energy": primal.energy,
            "dispersion_energy": 0
            if primal.dispersion is None
            else primal.dispersion.energy,
            "scf_iterations": primal.iterations,
            "scf_fock_builds": primal.fock_builds,
            "scf_executed_backend": primal.executed_backend,
        }
        del primal
        if (
            self._d3_second_order_spec is not None
            or self._additive_second_order_specs is not None
        ):
            from .d3_hessian import compose_second_order

            result = compose_second_order(
                result,
                self._additive_second_order_method_ir,
                atoms,
                cache=cache,
                max_workspace_bytes=self._dispersion_memory_budget_bytes,
                output_budget_bytes=output_budget_bytes,
                charge=charge,
            )
        if self._composite_rks_second_order:
            result = replace(
                result,
                _diagnostics=MappingProxyType(
                    {
                        **result.diagnostics,
                        "public_calculator_endpoint": True,
                        **primal_diagnostics,
                        "endpoint_seconds": time.perf_counter() - started,
                    }
                ),
            )
        return result

    def _validate_periodic_request(
        self,
        periodic_cell: typing.Any,
        *,
        charge: int = _UNSET,
        multiplicity: int = _UNSET,
        requested_properties: frozenset[str],
        kpoints: typing.Any = None,
        occupations: typing.Any = None,
        operation: str = "singlepoint",
        stability_check: typing.Any = None,
    ) -> tuple[int, int, typing.Any, typing.Any, bool]:
        """Validate periodic Cell admission, state consistency, and controls before execution."""
        from .periodic import (
            _KB_HARTREE_PER_KELVIN,
            KPointSampling,
            OccupationMetadata,
            _reject_unadmitted_periodic_system,
        )

        _reject_unadmitted_periodic_system(
            periodic_cell,
            method_name=self._method_name,
            capabilities=self._capabilities,
            operation=operation,
        )
        if kpoints is not None and not isinstance(kpoints, KPointSampling):
            raise TypeError("kpoints must be a KPointSampling instance or None")
        if occupations is not None and not isinstance(occupations, OccupationMetadata):
            raise TypeError(
                "occupations must be an OccupationMetadata instance or None"
            )
        resolved_kpoints = KPointSampling.gamma() if kpoints is None else kpoints
        requested_occupations = occupations
        is_smeared_request = (
            requested_occupations is not None
            and requested_occupations.scheme != "fixed"
        )
        periodic_caps = self._capabilities.periodic
        if self._device_name not in periodic_caps.supported_backends:
            raise NotImplementedError(
                f"periodic Cell execution for {self._method_name!r} is not "
                f"admitted on backend {self._device_name!r}"
            )
        if charge is not _UNSET:
            if isinstance(charge, bool) or not isinstance(charge, int):
                raise TypeError("charge must be an int")
            if charge != periodic_cell.charge:
                raise ValueError(
                    f"explicit charge={charge} conflicts with Cell.charge={periodic_cell.charge}"
                )
        if multiplicity is not _UNSET:
            if isinstance(multiplicity, bool) or not isinstance(multiplicity, int):
                raise TypeError("multiplicity must be an int")
            if multiplicity != periodic_cell.multiplicity:
                raise ValueError(
                    f"explicit multiplicity={multiplicity} conflicts with "
                    f"Cell.multiplicity={periodic_cell.multiplicity}"
                )
        resolved_charge = periodic_cell.charge
        resolved_multiplicity = periodic_cell.multiplicity
        if resolved_charge != 0:
            raise NotImplementedError(
                f"periodic {self._method_name!r} currently requires "
                "electrically neutral cells (charge == 0)"
            )
        if requested_occupations is not None:
            if not periodic_caps.supports_metallic_occupations:
                raise NotImplementedError(
                    f"explicit periodic occupations are not admitted for "
                    f"{self._method_name!r} on backend {self._device_name!r}"
                )
            if is_smeared_request:
                if requested_occupations.objective != "mermin_free_energy":
                    raise NotImplementedError(
                        "periodic metallic smearing currently requires "
                        "objective='mermin_free_energy'"
                    )
                if (
                    requested_occupations.smearing_width_eh is not None
                    and requested_occupations.electronic_temperature_k is not None
                ):
                    w_eh = float(requested_occupations.smearing_width_eh)
                    expected_w_eh = (
                        float(requested_occupations.electronic_temperature_k)
                        * _KB_HARTREE_PER_KELVIN
                    )
                    if abs(w_eh - expected_w_eh) > 1.0e-9 * max(w_eh, expected_w_eh):
                        raise ValueError(
                            "smearing_width_eh and electronic_temperature_k are "
                            "inconsistent with sigma = k_B * T_e"
                        )
                width_eh = (
                    float(requested_occupations.smearing_width_eh)
                    if requested_occupations.smearing_width_eh is not None
                    else float(requested_occupations.electronic_temperature_k)
                    * _KB_HARTREE_PER_KELVIN
                )
                if not (width_eh > 0.0):
                    raise ValueError(
                        "smeared occupation scheme requires a strictly positive "
                        "smearing_width_eh or electronic_temperature_k"
                    )
        if self._capabilities.family == "density_functional":
            basis_obj = self._basis
            if isinstance(basis_obj, str):
                from .resources_hf import _resource_basis_snapshot

                try:
                    basis_obj = _resource_basis_snapshot(
                        basis_obj, self._representation_name, self._library
                    )
                except (
                    FileNotFoundError,
                    KeyError,
                    LookupError,
                    TypeError,
                    ValueError,
                ):
                    basis_obj = None
            by_element = getattr(basis_obj, "by_element", None)
            ecp_core_total = sum(
                int(getattr(by_element[atom.atomic_number], "ecp_core_electrons", 0))
                if by_element is not None and atom.atomic_number in by_element
                else 0
                for atom in periodic_cell.atoms
            )
            electron_count = (
                sum(atom.atomic_number for atom in periodic_cell.atoms)
                - ecp_core_total
                - resolved_charge
            )
            is_uks_periodic = (
                self._ks_options is not None
                and self._ks_options.method_ir.spin == "polarized"
            )
            if not is_uks_periodic:
                if is_smeared_request:
                    if resolved_multiplicity != 1 or electron_count <= 0:
                        raise NotImplementedError(
                            f"smeared periodic {self._method_name!r} requires a spin-paired "
                            "cell (multiplicity == 1) with at least one electron"
                        )
                elif (
                    resolved_multiplicity != 1
                    or electron_count <= 0
                    or (electron_count % 2) != 0
                ):
                    raise NotImplementedError(
                        f"periodic {self._method_name!r} requires a closed-shell "
                        "even-electron singlet cell"
                    )
            else:
                spin_excess = resolved_multiplicity - 1
                if (
                    resolved_multiplicity < 1
                    or electron_count <= 0
                    or spin_excess > electron_count
                    or ((electron_count + spin_excess) % 2) != 0
                ):
                    raise ValueError(
                        f"periodic {self._method_name!r} requires multiplicity={resolved_multiplicity} "
                        f"compatible with unit-cell electron count {electron_count}"
                    )
        is_non_gamma_kpoints = len(resolved_kpoints.kpoints_fractional) != 1 or any(
            abs(coord) > 1e-12 for coord in resolved_kpoints.kpoints_fractional[0]
        )
        if is_non_gamma_kpoints and not periodic_caps.supports_kpoints:
            raise NotImplementedError(
                f"general k-point sampling is not yet admitted for periodic "
                f"{self._method_name!r} on backend {self._device_name!r}"
            )
        if (
            periodic_caps.supports_exact_exchange
            and resolved_kpoints.mode == "explicit"
            and self._ks_options is not None
            and any(
                term.operator == "full-range"
                for term in self._ks_options.execution_plan.exchange
            )
        ):
            _require_uniform_periodic_kpoint_mesh(resolved_kpoints)
        unadmitted_periodic_props = (
            requested_properties - periodic_caps.supported_properties
        )
        if unadmitted_periodic_props:
            names = ", ".join(sorted(unadmitted_periodic_props))
            raise NotImplementedError(
                f"periodic {self._method_name!r} on {self._device_name!r} "
                f"does not yet admit properties: {names}"
            )
        if stability_check is not None:
            raise NotImplementedError(
                "periodic Cell execution is not yet supported for orbital stability checks"
            )
        return (
            resolved_charge,
            resolved_multiplicity,
            resolved_kpoints,
            requested_occupations,
            is_smeared_request,
        )

    def _singlepoint(
        self,
        atoms: Cell | Iterable[Atom | tuple[str | int, Sequence[float]]],
        *,
        charge: int = _UNSET,
        multiplicity: int = _UNSET,
        properties: Iterable[str] | None = None,
        component_methods: tuple[str, ...] = (),
        component_outputs: dict[str, Result] | None = None,
        stability_check: typing.Any = None,
        kpoints: KPointSampling | None = None,
        occupations: OccupationMetadata | None = None,
        _retain_periodic_state: list[typing.Any] | None = None,
    ) -> Result:
        """Execute under the retained context's transaction lock, when present."""
        from .periodic import (
            _KB_HARTREE_PER_KELVIN,
            Cell,
            KPointSampling,
            OccupationMetadata,
            PeriodicMetadata,
            StressConvention,
            _reject_unadmitted_periodic_system,
        )

        _reject_unadmitted_periodic_system(
            atoms,
            method_name=self._method_name,
            capabilities=self._capabilities,
            operation="singlepoint",
        )
        periodic_cell: Cell | None = atoms if isinstance(atoms, Cell) else None
        if kpoints is not None:
            if periodic_cell is None:
                raise ValueError(
                    "kpoints can only be specified for periodic Cell calculations"
                )
            if not isinstance(kpoints, KPointSampling):
                raise TypeError("kpoints must be a KPointSampling instance or None")
        if occupations is not None:
            if periodic_cell is None:
                raise ValueError(
                    "occupations can only be specified for periodic Cell calculations"
                )
            if not isinstance(occupations, OccupationMetadata):
                raise TypeError(
                    "occupations must be an OccupationMetadata instance or None"
                )
        resolved_kpoints = KPointSampling.gamma() if kpoints is None else kpoints
        requested_occupations = occupations
        intent = getattr(self, "_provider_initialization_intent", None)
        if intent is not None:
            from ._provider_initialization_lifetime import require_no_pending_owner

            require_no_pending_owner()
        if periodic_cell is None and not self._capabilities.supported_properties:
            raise NotImplementedError(
                f"method {self._method_name!r} is only admitted for periodic Cell calculations"
            )
        default_properties = properties is None
        if default_properties:
            if periodic_cell is not None:
                periodic_props = self._capabilities.periodic.supported_properties
                properties = (
                    ("energy", "forces") if "forces" in periodic_props else ("energy",)
                )
            else:
                properties = self._default_properties()
        if isinstance(properties, (str, bytes)):
            raise TypeError("properties must be an iterable of property names")
        try:
            requested_properties = frozenset(properties)
        except TypeError as error:
            raise TypeError(
                "properties must contain hashable property names"
            ) from error
        supported_properties = self._capabilities.supported_properties
        if not requested_properties or "energy" not in requested_properties:
            raise ValueError("properties must include 'energy'")
        from ._electronic_properties import PROPERTY_NAMES, DensityCapture

        electronic_properties = requested_properties & PROPERTY_NAMES
        if periodic_cell is not None:
            (
                charge,
                multiplicity,
                resolved_kpoints,
                requested_occupations,
                _is_smeared_request,
            ) = self._validate_periodic_request(
                periodic_cell,
                charge=charge,
                multiplicity=multiplicity,
                requested_properties=requested_properties,
                kpoints=kpoints,
                occupations=occupations,
                operation="singlepoint",
                stability_check=stability_check,
            )
        else:
            if charge is _UNSET:
                charge = 0
            if multiplicity is _UNSET:
                multiplicity = 1
        known_properties = (
            {"energy", "forces", "stress"}
            if periodic_cell is not None
            else {"energy", "forces"}
        )
        unknown_properties = requested_properties - known_properties - PROPERTY_NAMES
        if unknown_properties:
            raise ValueError(
                self._unsupported_properties_message(
                    repr(name) for name in unknown_properties
                )
            )
        effective_supported = (
            supported_properties | self._capabilities.periodic.supported_properties
            if periodic_cell is not None
            else supported_properties
        )
        unsupported_properties = (
            requested_properties - effective_supported - PROPERTY_NAMES
        )
        # DFT forces are admitted by the prepared context after the actual
        # basis, operators and linked derivative providers are known.
        if unsupported_properties and not (
            unsupported_properties == {"forces"}
            and self._capabilities.family == "density_functional"
        ):
            raise ValueError(
                self._unsupported_properties_message(unsupported_properties)
            )
        compute_forces = "forces" in requested_properties
        compute_stress = "stress" in requested_properties
        native_atoms = (
            periodic_cell.atoms
            if periodic_cell is not None
            else tuple(Atom.from_value(atom) for atom in atoms)
        )
        if not native_atoms:
            raise ValueError("at least one atom is required")
        density_capture = (
            DensityCapture(
                self, native_atoms, charge, multiplicity, requested_properties
            )
            if electronic_properties
            else None
        )
        self._preflight_hf_basis(native_atoms, compute_forces=compute_forces)
        resource_plan = None
        # A CPU KS singlepoint already uses PreparedBatch. Pass the requested
        # outputs to that owner instead of revalidating its own plan as external.
        batch_admits_cpu_ks = (
            periodic_cell is None
            and self._resource_budget is not None
            and self._device_name == "cpu"
            and self._capabilities.family == "density_functional"
            and (
                self._dispersion_method_ir is None
                or compute_forces
                or self._direct_cpu_native_d4()
                or self._direct_cpu_native_d3()
                or self._density_fitting_mode
                in (
                    _native.DENSITY_FITTING_CPU_REFERENCE,
                    _native.DENSITY_FITTING_AUTO,
                )
                or self._cpu_r2scan3c_catalog_binding() is not None
            )
            and requested_properties <= {"energy", "forces"}
        )
        if periodic_cell is not None and self._resource_budget is not None:
            self.estimate_resources(
                periodic_cell,
                charges=[charge],
                multiplicities=[multiplicity],
                properties=requested_properties,
                kpoints=resolved_kpoints,
                occupations=requested_occupations,
            ).require_feasible()
        if (
            not batch_admits_cpu_ks
            and periodic_cell is None
            and self._resource_budget is not None
            and (
                self._dispersion_method_ir is None
                or (self._device_name == "cpu" and compute_forces)
            )
        ):
            resource_plan = self.estimate_resources(
                [native_atoms],
                charges=[charge],
                multiplicities=[multiplicity],
                properties=requested_properties,
            ).require_feasible()
        if periodic_cell is None and (
            self._dispersion_method_ir is not None
            or self._capabilities.family == "density_functional"
            or stability_check is not None
        ):
            # For ordinary CPU KS and CPU force requests, the owner plans the
            # electronic and any correction work together for the requested outputs.
            # Reuse the prepared-batch owner because the stationary snapshot ABI
            # is intentionally tied to a live native owner.  This avoids a second
            # scientific implementation in the single-system path. Energy-only
            # uses the same SCF owner and physical convergence gates. An explicit
            # energy-only request does not promise a canonical derivative export.
            # Optional Davidson SCF stability checks also reuse this live batch
            # owner so the converged density/KS snapshot is inspected with zero
            # duplicate SCF solves.
            is_ks_family = self._capabilities.family == "density_functional"
            need_hf_density_export = stability_check is not None and not is_ks_family
            with self.prepare_batch(
                [native_atoms],
                charges=[charge],
                multiplicities=[multiplicity],
                warm_start=need_hf_density_export,
                ks_export=(
                    True
                    if stability_check is not None and is_ks_family
                    else not (
                        not default_properties
                        and requested_properties == {"energy"}
                        and self._device_name == "cpu"
                        and is_ks_family
                    )
                ),
                resource_plan=resource_plan,
                _resource_properties=requested_properties
                if batch_admits_cpu_ks
                else None,
            ) as batch:
                execution_properties = requested_properties - PROPERTY_NAMES
                if default_properties and is_ks_family:
                    execution_properties = self._default_properties(
                        native_forces=batch._native_dft_force_eligible()
                    )
                item = batch.execute(
                    strict=True, properties=execution_properties
                ).items[0]
                electronic_outputs = (
                    density_capture.from_batch(batch)
                    if density_capture is not None
                    else {}
                )
                stability_report = None
                if stability_check is not None:
                    from .orbital_stability import evaluate_batch_orbital_stability

                    stability_report = evaluate_batch_orbital_stability(
                        self,
                        batch,
                        native_atoms,
                        charge=charge,
                        multiplicity=multiplicity,
                        options=stability_check,
                    )
                return Result(
                    energy=item.energy,
                    forces=item.forces,
                    converged=item.converged,
                    iterations=item.iterations,
                    energy_change=item.energy_change,
                    density_rms=item.density_rms,
                    executed_backend=item.executed_backend,
                    basis_metadata=item.basis_metadata,
                    accuracy=item.accuracy,
                    resource_diagnostics=batch.resource_diagnostics,
                    precision=item.precision,
                    physical_residual_rms=item.physical_residual_rms,
                    ks_diagnostic=item.ks_diagnostic,
                    fock_builds=(
                        getattr(item, "fock_builds", None)
                        if getattr(item, "fock_builds", None) is not None
                        else (
                            item.ks_diagnostic.fock_builds
                            if getattr(item, "ks_diagnostic", None) is not None
                            else None
                        )
                    ),
                    exchange_provider=item.exchange_provider,
                    initial_guess=item.initial_guess,
                    ks_transport_diagnostic=batch.ks_transport_diagnostics[0],
                    dispersion=item.dispersion,
                    stability=stability_report,
                    spin_squared=getattr(item, "spin_squared", None),
                    stress=getattr(item, "stress", None),
                    periodic=getattr(item, "periodic", None),
                    **electronic_outputs,
                )
        effective_ks_options = self._effective_ks_options(
            (native_atoms,),
            charges=(charge,),
            multiplicities=(multiplicity,),
        )
        if getattr(self, "_provider_initialization_intent", None) is not None and (
            multiplicity != 1 or resource_plan is not None
        ):
            raise NotImplementedError(
                "provider intent does not admit unrestricted or ledger execution"
            )
        provider_transaction = None
        isolated_context = False
        if intent is not None:
            from ._provider_initialization_lifetime import begin

            provider_transaction = begin(self._library, self._singlepoint_context)
            context = provider_transaction.context
        elif self._singlepoint_context is not None and _retain_periodic_state is None:
            context = self._singlepoint_context.get(self._context_descriptor())
        else:
            isolated_context = True
            context = ctypes.c_void_p()
            _native.check(
                self._library,
                self._library.generativeqc_context_create(
                    ctypes.byref(self._context_descriptor()), ctypes.byref(context)
                ),
            )
        system = ctypes.c_void_p()
        auxiliary_system = ctypes.c_void_p()
        correlation_auxiliary_system = ctypes.c_void_p()
        calculation = ctypes.c_void_p()
        ledger = None
        resource_prepare = None
        resource_diagnostics = None
        primary_error: BaseException | None = None
        transferred_periodic_state = False
        if provider_transaction is not None:
            provider_transaction.calculation = calculation
        try:
            if provider_transaction is not None:
                context = provider_transaction.open_context(self._context_descriptor())
            if (
                resource_plan is not None
                and resource_plan.requests[0].identity.backend == "cuda"
            ):
                from .resources_native import NativeDeviceLedger

                ledger = NativeDeviceLedger(
                    self._library,
                    resource_plan,
                    owner=resource_plan.requests[0].name,
                    prepared_kind="calculation",
                )
                resource_prepare = ledger.prepared_call
            system = self._create_native_system(
                context,
                native_atoms,
                charge,
                multiplicity,
                cell=periodic_cell,
                kpoints=resolved_kpoints if periodic_cell is not None else None,
                occupations=(
                    requested_occupations if periodic_cell is not None else None
                ),
            )
            if provider_transaction is not None:
                provider_transaction.system = system
            if self._auxiliary_basis is not None:
                auxiliary_system = self._create_native_system(
                    context,
                    native_atoms,
                    charge,
                    multiplicity,
                    self._auxiliary_basis,
                )
                if provider_transaction is not None:
                    provider_transaction.auxiliary_system = auxiliary_system
            if getattr(self, "_correlation_auxiliary_basis", None) is not None:
                correlation_auxiliary_system = self._create_native_system(
                    context,
                    native_atoms,
                    charge,
                    multiplicity,
                    self._correlation_auxiliary_basis,
                )
            method_descriptor = self._method_descriptor(
                auxiliary_system if auxiliary_system.value else None,
                correlation_auxiliary_basis=(
                    correlation_auxiliary_system
                    if correlation_auxiliary_system.value
                    else None
                ),
                resource_plan=resource_plan,
                ks_options=effective_ks_options,
                systems=(native_atoms,),
            )

            def prepare() -> typing.Any:
                intent = getattr(self, "_provider_initialization_intent", None)
                if intent is not None:
                    from ._provider_initialization_native import (
                        prepare as prepare_intent,
                    )

                    return prepare_intent(
                        self._library,
                        context,
                        system,
                        ctypes.byref(method_descriptor),
                        ctypes.byref(calculation),
                        intent,
                    )
                if resource_prepare is not None:
                    return resource_prepare(
                        context,
                        system,
                        ctypes.byref(method_descriptor),
                        ledger.handle,
                        ctypes.byref(calculation),
                    )
                periodic_named_ir = (
                    self._dispersion_method_ir
                    if self._dispersion_method_ir is not None
                    else (
                        self._ks_options.method_ir
                        if self._method == _native.METHOD_PBE_D4_RKS
                        and self._ks_options is not None
                        else None
                    )
                )
                if periodic_cell is not None and periodic_named_ir is not None:
                    from ._named_ks import select_named_program

                    backend_id = (
                        _native.BACKEND_CUDA
                        if self._device_name == "cuda"
                        else _native.BACKEND_CPU_REFERENCE
                    )
                    selected_name = select_named_program(
                        self._library, periodic_named_ir, backend_id
                    )
                    if selected_name is None:
                        raise NotImplementedError(
                            f"periodic dispersion method {self._method_name!r} is not "
                            f"available in the native KS catalog for {self._device_name!r}"
                        )
                    named_desc = _native.NamedKsDescriptor(
                        ctypes.sizeof(_native.NamedKsDescriptor),
                        _native.ABI_VERSION,
                        selected_name,
                        periodic_named_ir.identity.encode("ascii"),
                        self._dispersion_memory_budget_bytes,
                        0,
                    )
                    named_method_desc = _native.MethodDescriptor.from_buffer_copy(
                        method_descriptor
                    )
                    named_method_desc.method = (
                        _native.METHOD_PBE_RKS
                        if periodic_named_ir.spin == "unpolarized"
                        else _native.METHOD_PBE_UKS
                    )
                    prep_named = (
                        self._library.generativeqc_calculation_prepare_named_ks_v1
                    )
                    prep_named.argtypes = [
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.POINTER(_native.MethodDescriptor),
                        ctypes.POINTER(_native.NamedKsDescriptor),
                        ctypes.POINTER(ctypes.c_void_p),
                    ]
                    prep_named.restype = ctypes.c_int
                    return prep_named(
                        context,
                        system,
                        ctypes.byref(named_method_desc),
                        ctypes.byref(named_desc),
                        ctypes.byref(calculation),
                    )
                return self._library.generativeqc_calculation_prepare(
                    context,
                    system,
                    ctypes.byref(method_descriptor),
                    ctypes.byref(calculation),
                )

            if resource_plan is None:
                _native.check(self._library, prepare(), context=context)
            else:
                from .resources_native import check_resource_status, observe_method_call

                status, resource_diagnostics = observe_method_call(
                    self._library,
                    resource_plan,
                    ledger,
                    prepare,
                    owner=resource_plan.requests[0].name,
                    phase="preparation",
                    native_managed=resource_prepare is not None,
                )
                if status != _native.STATUS_SUCCESS:
                    check_resource_status(self._library, status, resource_diagnostics)
            force_storage = (
                (ctypes.c_double * (3 * len(native_atoms)))()
                if compute_forces
                else None
            )
            result_descriptor = _native.ResultDescriptor(
                ctypes.sizeof(_native.ResultDescriptor),
                _native.ABI_VERSION,
                0.0,
                force_storage,
                len(force_storage) if force_storage is not None else 0,
                0,
                0.0,
                0.0,
                0,
                _native.BACKEND_CPU_REFERENCE,
            )
            component_buffers = {
                method: (ctypes.c_double * (3 * len(native_atoms)))()
                if compute_forces
                else None
                for method in component_methods
            }
            component_descriptors = {
                method: _native.ResultDescriptor(
                    ctypes.sizeof(_native.ResultDescriptor),
                    _native.ABI_VERSION,
                    0.0,
                    buffer,
                    len(buffer) if buffer is not None else 0,
                    0,
                    0.0,
                    0.0,
                    0,
                    _native.BACKEND_CPU_REFERENCE,
                )
                for method, buffer in component_buffers.items()
            }

            stress_descriptor = (
                _native.PeriodicStressV1(
                    ctypes.sizeof(_native.PeriodicStressV1),
                    _native.ABI_VERSION,
                )
                if compute_stress
                else None
            )

            def execute() -> int:
                if density_capture is not None:
                    return density_capture.execute(calculation, result_descriptor)
                if stress_descriptor is not None:
                    exec_periodic = getattr(
                        self._library,
                        "generativeqc_calculation_execute_periodic_v1",
                        None,
                    )
                    if exec_periodic is None:
                        return _native.STATUS_NOT_IMPLEMENTED
                    return exec_periodic(
                        calculation,
                        ctypes.byref(result_descriptor),
                        ctypes.byref(stress_descriptor),
                    )
                if not component_methods:
                    return self._library.generativeqc_calculation_execute(
                        calculation, ctypes.byref(result_descriptor)
                    )
                unrestricted = self._method_name in ("ump2", "uccsd(t)")
                hf_method = "uhf" if unrestricted else "rhf"
                mp2_method = "ump2" if unrestricted else "mp2"
                return self._library.generativeqc_calculation_execute_components_v1(
                    calculation,
                    ctypes.byref(result_descriptor),
                    ctypes.byref(component_descriptors[hf_method])
                    if hf_method in component_descriptors
                    else None,
                    ctypes.byref(component_descriptors[mp2_method])
                    if mp2_method in component_descriptors
                    else None,
                )

            if resource_plan is None:
                status = execute()
            else:
                status, resource_diagnostics = observe_method_call(
                    self._library,
                    resource_plan,
                    ledger,
                    execute,
                    owner=resource_plan.requests[0].name,
                    previous=resource_diagnostics,
                    native_managed=resource_prepare is not None,
                )
            try:
                if resource_diagnostics is None:
                    _native.check(self._library, status, context=context)
                else:
                    from .resources_native import check_resource_status

                    check_resource_status(self._library, status, resource_diagnostics)
            except (RuntimeError, MemoryError) as error:
                # The ordinary checker already attaches the context detail.
                if resource_diagnostics is not None:
                    detail = self._library.generativeqc_context_get_last_detail(context)
                    if detail:
                        error.args = (f"{error}: {detail.decode('utf-8')}",)
                raise
            forces = (
                np.ctypeslib.as_array(force_storage).copy().reshape(-1, 3)
                if force_storage is not None
                else None
            )
            stress = (
                np.ctypeslib.as_array(stress_descriptor.stress).copy().reshape(3, 3)
                if stress_descriptor is not None and bool(result_descriptor.converged)
                else None
            )
            correlation = (
                _read_correlation_result(self._library, calculation, context=context)
                if self._method in _CORRELATED_METHODS
                else None
            )
            cc_performance = (
                _read_cc_performance_result(self._library, calculation, context=context)
                if self._method in _COUPLED_CLUSTER_METHODS
                else None
            )
            physical_residual_rms = None
            scf_diag = _native.ScfDiagnostic(
                ctypes.sizeof(_native.ScfDiagnostic), _native.ABI_VERSION
            )
            scf_status = self._library.generativeqc_calculation_get_scf_diagnostic(
                calculation, ctypes.byref(scf_diag)
            )
            if scf_status != _native.STATUS_NOT_IMPLEMENTED:
                _native.check(self._library, scf_status, context=context)
                physical_residual_rms = scf_diag.physical_residual_rms
            spin_squared = (
                _read_spin_squared(self._library, calculation, context=context)
                if bool(result_descriptor.converged)
                else None
            )
            backend = (
                "cuda"
                if result_descriptor.executed_backend == _native.BACKEND_CUDA
                else "cpu"
            )
            ks_diagnostic = None
            ks_transport_diagnostic = None
            if self._ks_options is not None:
                from .ks_diagnostics import (
                    read_ks_diagnostic,
                    read_ks_transport_diagnostic,
                )

                ks_diagnostic = read_ks_diagnostic(
                    self._library,
                    calculation,
                    expected_domain=self._ks_options.scf_domain,
                )
                ks_transport_diagnostic = read_ks_transport_diagnostic(
                    self._library, calculation
                )
            periodic_metadata = None
            if periodic_cell is not None:
                energy_components: dict[str, float] | None = None
                entropy_eh: float | None = None
                diag_fn = getattr(
                    self._library,
                    "generativeqc_calculation_get_gfn2_periodic_energy_diagnostic_v1",
                    None,
                )
                if diag_fn is not None and bool(result_descriptor.converged):
                    pdiag = _native.Gfn2PeriodicEnergyDiagnosticV1(
                        ctypes.sizeof(_native.Gfn2PeriodicEnergyDiagnosticV1),
                        _native.ABI_VERSION,
                    )
                    pstatus = diag_fn(calculation, ctypes.byref(pdiag))
                    if pstatus == _native.STATUS_SUCCESS and pdiag.available:
                        energy_components = {
                            "core": float(pdiag.core_energy),
                            "es2": float(pdiag.es2_energy),
                            "es3": float(pdiag.es3_energy),
                            "aes2": float(pdiag.aes2_energy),
                            "spin": float(pdiag.spin_energy),
                            "d4_two_body": float(pdiag.d4_two_body_energy),
                            "d4_atm": float(pdiag.d4_atm_energy),
                            "repulsion": float(pdiag.repulsion_energy),
                            "entropy": float(pdiag.entropy_energy),
                            "internal": float(pdiag.internal_energy),
                            "total": float(pdiag.total_energy),
                            "ewald_alpha_es2": float(pdiag.ewald_alpha_es2),
                            "ewald_alpha_aes2": float(pdiag.ewald_alpha_aes2),
                        }
                        entropy_eh = float(pdiag.entropy_energy)
                    elif pstatus != _native.STATUS_NOT_IMPLEMENTED:
                        _native.check(self._library, pstatus, context=context)
                occ_diag_fn = getattr(
                    self._library,
                    "generativeqc_calculation_get_periodic_occupation_diagnostic_v1",
                    None,
                )
                smeared_occ_meta: OccupationMetadata | None = None
                if occ_diag_fn is not None and bool(result_descriptor.converged):
                    occ_diag = _native.PeriodicOccupationDiagnosticV1(
                        ctypes.sizeof(_native.PeriodicOccupationDiagnosticV1),
                        _native.ABI_VERSION,
                    )
                    occ_status = occ_diag_fn(calculation, ctypes.byref(occ_diag))
                    if occ_status == _native.STATUS_SUCCESS and occ_diag.available:
                        scheme_names = {
                            _native.PERIODIC_OCCUPATION_FIXED: "fixed",
                            _native.PERIODIC_OCCUPATION_FERMI_DIRAC: "fermi_dirac",
                            _native.PERIODIC_OCCUPATION_GAUSSIAN: "gaussian",
                            _native.PERIODIC_OCCUPATION_METHFESSEL_PAXTON: "methfessel_paxton",
                        }
                        scheme_name = scheme_names.get(int(occ_diag.scheme), "fixed")
                        width_val = float(occ_diag.smearing_width_eh)
                        smeared_occ_meta = OccupationMetadata(
                            scheme=scheme_name,
                            electronic_temperature_k=width_val / _KB_HARTREE_PER_KELVIN,
                            smearing_width_eh=width_val,
                            fermi_level_eh=float(occ_diag.fermi_level_eh),
                            objective="mermin_free_energy",
                            entropy_contribution_eh=float(occ_diag.entropy_energy_eh),
                        )
                        if energy_components is None:
                            energy_components = {
                                "internal": float(occ_diag.internal_energy_eh),
                                "entropy": float(occ_diag.entropy_energy_eh),
                                "free": float(occ_diag.free_energy_eh),
                                "total": float(occ_diag.free_energy_eh),
                            }
                    elif occ_status != _native.STATUS_NOT_IMPLEMENTED:
                        _native.check(self._library, occ_status, context=context)
                resolved_occupations = (
                    smeared_occ_meta
                    if smeared_occ_meta is not None
                    else (
                        OccupationMetadata(
                            scheme="fermi_dirac",
                            electronic_temperature_k=300.0,
                            objective="mermin_free_energy",
                            entropy_contribution_eh=entropy_eh,
                        )
                        if self._method == _native.METHOD_GFN2_XTB
                        else OccupationMetadata(
                            scheme="fixed",
                            electronic_temperature_k=0.0,
                            objective="internal_energy",
                        )
                    )
                )
                periodic_metadata = PeriodicMetadata.from_cell(
                    periodic_cell,
                    periodic_backend=backend,
                    kpoints=resolved_kpoints,
                    occupations=resolved_occupations,
                    stress_convention=(
                        StressConvention() if stress is not None else None
                    ),
                    energy_components=energy_components,
                )
            native_result = Result(
                **(
                    density_capture.analyze(context, system)
                    if density_capture is not None
                    else {}
                ),
                energy=result_descriptor.energy,
                forces=forces,
                converged=bool(result_descriptor.converged),
                iterations=result_descriptor.iterations,
                energy_change=result_descriptor.energy_change,
                density_rms=result_descriptor.density_rms,
                executed_backend=backend,
                resource_diagnostics=resource_diagnostics,
                precision=self._precision_report(calculation),
                incremental_direct_jk=self._incremental_direct_jk_diagnostic(
                    calculation
                ),
                basis_metadata=self.basis_metadata(
                    native_atoms, charge=charge, multiplicity=multiplicity
                ),
                accuracy=self._accuracy_assessment(
                    native_atoms,
                    charge,
                    multiplicity,
                    bool(result_descriptor.converged),
                ),
                correlation=correlation,
                cc_performance=cc_performance,
                physical_residual_rms=physical_residual_rms,
                ks_diagnostic=ks_diagnostic,
                fock_builds=(
                    ks_diagnostic.fock_builds if ks_diagnostic is not None else None
                ),
                exchange_provider=self._ks_options.exchange_provider
                if self._ks_options
                else None,
                initial_guess=read_initial_guess_diagnostic(self._library, calculation),
                ks_transport_diagnostic=ks_transport_diagnostic,
                spin_squared=spin_squared,
                stress=stress,
                periodic=periodic_metadata,
            )
            if component_outputs is not None:
                for method, descriptor in component_descriptors.items():
                    buffer = component_buffers[method]
                    component_outputs[method] = Result(
                        energy=descriptor.energy,
                        forces=np.ctypeslib.as_array(buffer)
                        .reshape(len(native_atoms), 3)
                        .copy()
                        if buffer is not None
                        else None,
                        converged=bool(descriptor.converged),
                        iterations=descriptor.iterations,
                        energy_change=descriptor.energy_change,
                        density_rms=descriptor.density_rms,
                        executed_backend="cuda"
                        if descriptor.executed_backend == _native.BACKEND_CUDA
                        else "cpu",
                        correlation=_read_correlation_result(
                            self._library,
                            calculation,
                            context=context,
                            mp2_component=True,
                        )
                        if method in ("mp2", "ump2")
                        else None,
                    )
            if _retain_periodic_state is not None and bool(result_descriptor.converged):
                _retain_periodic_state.append((self._library, context, calculation))
                transferred_periodic_state = True
            return native_result
        except BaseException as error:
            primary_error = error
            raise
        finally:
            if provider_transaction is not None:
                provider_transaction.budget_lease = ledger
                provider_transaction.close_preserving_primary(primary_error)
            else:
                if calculation.value and not transferred_periodic_state:
                    self._library.generativeqc_calculation_destroy(calculation)
                if system.value:
                    self._library.generativeqc_system_destroy(system)
                if correlation_auxiliary_system.value:
                    self._library.generativeqc_system_destroy(
                        correlation_auxiliary_system
                    )
                if auxiliary_system.value:
                    self._library.generativeqc_system_destroy(auxiliary_system)
                if (
                    self._singlepoint_context is None or isolated_context
                ) and not transferred_periodic_state:
                    self._library.generativeqc_context_destroy(context)
                if ledger is not None:
                    ledger.close()
