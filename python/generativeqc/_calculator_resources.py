"""Internal resource planning, quoting, and KS selection helpers for Calculator."""

from __future__ import annotations

import ctypes
import typing
from dataclasses import replace
from typing import TYPE_CHECKING

from . import _generated_methods as _method_manifest
from . import _native
from .basis import BasisSet

if TYPE_CHECKING:
    from types import ModuleType


def _calc_mod() -> ModuleType:
    """Resolve calculator module lazily so monkeypatches on calculator globals apply."""
    from . import calculator

    return calculator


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


class _CalculatorResourcesMixin:
    """Resource planning, fleet quoting, and effective KS selection helpers."""

    def _resource_request(
        self,
        systems: typing.Any,
        *,
        charges: typing.Any = None,
        multiplicities: typing.Any = None,
        ks_options: typing.Any = None,
        properties: typing.Any = None,
        _include_native_program: bool = False,
        _allow_native_dense_forces: bool = True,
    ) -> typing.Any:
        """Build capacity metadata, optionally carrying its native discovery result.

        CUDA preparation consumes the same local catalog selection for optional
        headroom, correction sizing and native preparation. This avoids repeated
        graph serialization without caching discovery across library lifetimes.
        """
        from .initial_guess import with_initial_guess_resources

        systems = tuple(tuple(system) for system in systems)
        request = self._base_resource_request(
            systems,
            charges=charges,
            multiplicities=multiplicities,
            ks_options=ks_options,
            properties=properties,
            _allow_native_dense_forces=_allow_native_dense_forces,
        )
        request = with_initial_guess_resources(
            request, self, systems, charges, multiplicities
        )
        native_program = None
        if _include_native_program:
            from ._named_ks import select_resource_program

            native_program = select_resource_program(self, request)
        if self._dispersion_method_ir is not None:
            from .resources_d4 import with_native_xc_capacity

            request = with_native_xc_capacity(
                request,
                self,
                ks_options,
                _native_ks=native_program is not None
                if _include_native_program
                else None,
            )
        return (request, native_program) if _include_native_program else request

    def _resource_dispersion_graph(self) -> typing.Any:
        """Use the identical catalog program for budgeted intrinsic CUDA PBE-D4."""
        if self._cuda_intrinsic_pbe_d4 or (
            self._device_name == "cpu" and self._method == _native.METHOD_PBE_D4_RKS
        ):
            # The intrinsic C ABI has a fixed D4 allowance. The named ABI
            # transports the caller's correction cap and global device ledger.
            return self.method_ir
        if self._dispersion_method_ir is not None:
            return self._dispersion_method_ir
        if self._cpu_r2scan3c_catalog_binding() is not None:
            return self.method_ir
        return None

    def _cpu_r2scan3c_catalog_binding(self) -> tuple[bytes, str] | None:
        """Authenticate the CPU Hcore 3c lease, including backend-following DF.

        The native CPU resolver gives Auto the same FP64 DF-J layout as explicit
        CPU fitting. Keep the original setting in the execution descriptor.
        """
        if (
            self._device_name != "cpu"
            or self._density_fitting_mode
            not in (
                _native.DENSITY_FITTING_NONE,
                _native.DENSITY_FITTING_CPU_REFERENCE,
                _native.DENSITY_FITTING_AUTO,
            )
            or self._precision_mode != _native.PRECISION_FP64
            or self._automatic_initial_guess
            or self._initial_guess is not None
        ):
            return None
        if self._density_fitting_mode == _native.DENSITY_FITTING_NONE and not hasattr(
            self._library,
            "generativeqc_batch_prepare_named_ks_with_direct_host_resources_v1",
        ):
            return None
        graph = self._dispersion_method_ir
        basis_binding = None if graph is None else graph.basis
        basis = self._basis
        if (
            graph is None
            or graph.identifier != "R2SCAN-3c"
            or basis_binding is None
            or not isinstance(basis, BasisSet)
            or basis.name != basis_binding.name
            or basis.identity != basis_binding.basis_identity
            or basis.provenance.checksum != basis_binding.source_sha256
            or basis.representation != basis_binding.representation
            or basis_binding.ecp_core_electrons
            or any(element.ecp_core_electrons for element in basis.elements)
            or (
                isinstance(self._auxiliary_basis, BasisSet)
                and any(
                    element.ecp_core_electrons
                    for element in self._auxiliary_basis.elements
                )
            )
        ):
            return None
        from ._named_ks import cpu_r2scan3c_host_program

        program = cpu_r2scan3c_host_program(self._library, graph)
        if program is None:
            return None
        return program, graph.manifest_identity

    def _ordinary_cpu_direct_context(self, *, allow_packed: bool = False) -> bool:
        """Match the base graph for Direct quotes independently of seed policy."""
        return (
            self._device_name == "cpu"
            and self._density_fitting_mode == _native.DENSITY_FITTING_NONE
            and self._precision_mode == _native.PRECISION_FP64
            and self._auxiliary_basis is None
            and (allow_packed or not self._cpu_packed_eri_maximum_bytes)
            and (
                not isinstance(self._basis, BasisSet)
                or not any(
                    element.ecp_core_electrons for element in self._basis.elements
                )
            )
        )

    def _direct_cpu_native_d3(self) -> bool:
        """Match qualified named Direct CPU KS D3 graphs without a compatibility peer."""
        from generativeqc_compiler.method import D3Spec, DispersionCorrectionPrimitive

        from ._named_ks import direct_cpu_d3_program

        graph = self._resource_dispersion_graph()
        if graph is None:
            return False
        corrections = tuple(
            node
            for node in graph.primitives
            if isinstance(node, DispersionCorrectionPrimitive)
        )
        return (
            self._ordinary_cpu_direct_context(allow_packed=True)
            and len(corrections) == 1
            and isinstance(corrections[0].specification, D3Spec)
            and direct_cpu_d3_program(self._library, graph) is not None
        )

    def _direct_cpu_native_d4(self) -> bool:
        """Match the complete correction graph and its seed-free admission scope."""
        from ._named_ks import _DIRECT_CPU_PACKED_D4_PROGRAMS, direct_cpu_d4_program

        if not (
            self._ordinary_cpu_direct_context(allow_packed=True)
            and self._initial_guess is None
        ):
            return False
        program = direct_cpu_d4_program(
            self._library, self._resource_dispersion_graph()
        )
        if program is None:
            return False
        if not self._cpu_packed_eri_maximum_bytes:
            return True
        return program in _DIRECT_CPU_PACKED_D4_PROGRAMS

    def _direct_cpu_sealed_energy_plan(self, options: typing.Any) -> bool:
        """Honor separate energy quotes for qualified native hybrid/D3/D4 models."""
        from ._named_ks import select_named_program

        if self._direct_cpu_native_d4() or self._direct_cpu_native_d3():
            return True
        # Match by canonical MethodIR identity through the native catalog so
        # user-composed MethodIR recipes and Libxc aliases inherit the same
        # energy-only resource quoting as built-in named hybrid selectors.
        return (
            self._ordinary_cpu_direct_context()
            and self._resource_dispersion_graph() is None
            and select_named_program(
                self._library, options.method_ir, _native.BACKEND_CPU_REFERENCE
            )
            in (
                b"libxc:pbe0",
                b"libxc-uks:pbe0",
                b"pbe0-rks",
                b"pbe0-uks",
                b"b3lyp-rks",
                b"b3lyp-uks",
            )
        )

    def _quote_cuda_direct_hf_fleet(
        self, systems: typing.Any, charges: typing.Any, multiplicities: typing.Any
    ) -> tuple[int, ...]:
        """Quote the same cold native HF topology without retaining a second fleet."""
        library = self._library
        query = library.generativeqc_resource_hf_cuda_prepared_quote_v1
        query.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
        ]
        query.restype = ctypes.c_int
        count = len(systems)
        charges = (0,) * count if charges is None else charges
        multiplicities = (1,) * count if multiplicities is None else multiplicities
        context = ctypes.c_void_p()
        batch = ctypes.c_void_p()
        handles = []
        try:
            _native.check(
                library,
                library.generativeqc_context_create(
                    ctypes.byref(self._context_descriptor()), ctypes.byref(context)
                ),
            )
            for atoms, charge, multiplicity in zip(
                systems, charges, multiplicities, strict=True
            ):
                handles.append(
                    self._create_native_system(context, atoms, charge, multiplicity)
                )
            handle_array = (ctypes.c_void_p * count)(
                *(handle.value for handle in handles)
            )
            method = self._method_descriptor(systems=systems)
            _native.check(
                library,
                library.generativeqc_batch_prepare(
                    context,
                    handle_array,
                    count,
                    ctypes.cast(
                        ctypes.byref(method), ctypes.POINTER(_native.MethodDescriptor)
                    ),
                    _native.BATCH_ENABLE_WARM_STARTS,
                    ctypes.byref(batch),
                ),
                context=context,
            )
            output = (ctypes.c_uint64 * 7)()
            _native.check(library, query(batch, 1, output, len(output)))
            return tuple(output)
        finally:
            if batch.value:
                library.generativeqc_batch_destroy(batch)
            for handle in handles:
                library.generativeqc_system_destroy(handle)
            if context.value:
                library.generativeqc_context_destroy(context)

    def _base_resource_request(
        self,
        systems: typing.Any,
        *,
        charges: typing.Any = None,
        multiplicities: typing.Any = None,
        ks_options: typing.Any = None,
        properties: typing.Any = None,
        _allow_native_dense_forces: bool = True,
    ) -> typing.Any:
        """Resolve this calculator's active scientific controls without executing."""
        if self._capabilities.family == "density_functional":
            fitted = self._density_fitting_mode == _native.DENSITY_FITTING_CUDA
            cpu_fitted = self._device_name == "cpu" and self._density_fitting_mode in (
                _native.DENSITY_FITTING_CPU_REFERENCE,
                _native.DENSITY_FITTING_AUTO,
            )
            cpu_composite_binding = self._cpu_r2scan3c_catalog_binding()
            direct_cpu_3c = cpu_composite_binding is not None and not cpu_fitted
            if self._density_fitting_mode != _native.DENSITY_FITTING_NONE and not (
                fitted or cpu_fitted
            ):
                raise NotImplementedError(
                    "unqualified KS density-fitting resource plans"
                )
            correction_graph = self._resource_dispersion_graph()
            fitted_ks_huckel = (
                cpu_fitted
                and cpu_composite_binding is None
                and self._initial_guess is not None
                and self._initial_guess.kind == "huckel"
                and self._ks_options is not None
                and self._ks_options.method_ir.spin == "unpolarized"
            )
            if cpu_fitted and (
                (self._initial_guess is not None and not fitted_ks_huckel)
                or (correction_graph is not None and cpu_composite_binding is None)
            ):
                raise NotImplementedError(
                    "CPU DF KS host resource plans require Hcore or restricted Huckel and exclude unsupported corrections"
                )
            from ._cpu_force_resources import qualified_direct_semilocal_context
            from ._named_ks import has_d4_correction, select_named_program
            from .ks import (
                composite_stationary_second_order_eligible,
                electronic_method_ir,
                find_host_range_point,
                resolve_ks_options,
            )
            from .resources_ks import ks_resource_request

            requested = self._resource_properties(properties)
            options = self._ks_options if ks_options is None else ks_options
            method = self._method_name
            if self._cuda_intrinsic_pbe_d4 or (
                self._device_name == "cpu" and self._method == _native.METHOD_PBE_D4_RKS
            ):
                if self._cuda_intrinsic_pbe_d4 and "forces" in requested:
                    raise NotImplementedError(
                        "budgeted CUDA pbe-d4-rks supports energy and second derivatives, not forces"
                    )
                method = "pbe-rks"
                options = resolve_ks_options(
                    method,
                    replace(
                        options,
                        functional=None,
                        composition=electronic_method_ir(options.method_ir),
                    ),
                )
            named_cuda_correction = self._device_name == "cuda" and (
                self._cuda_named_correction
                or has_d4_correction(self._resource_dispersion_graph())
            )
            cuda_output_aware = (
                named_cuda_correction
                or (
                    self._device_name == "cuda"
                    and find_host_range_point(options.execution_plan) is not None
                )
                or self._cuda_split_hybrid_stationary is not None
                or self._cuda_direct_hybrid_energy_plan
                or self._cuda_pbe_range_stationary
                or self._cuda_gqc_rxn3c_stationary
                or (
                    properties is not None
                    and requested == {"energy"}
                    and self._device_name == "cuda"
                    and self._method
                    in (
                        _native.METHOD_LDA_RKS,
                        _native.METHOD_LDA_UKS,
                        _native.METHOD_PBE_RKS,
                        _native.METHOD_PBE_UKS,
                        _native.METHOD_R2SCAN_RKS,
                        _native.METHOD_R2SCAN_UKS,
                    )
                    and self._density_fitting_mode == _native.DENSITY_FITTING_NONE
                    and self._precision_mode == _native.PRECISION_FP64
                    and self._initial_guess is None
                    and options.xc_schedule == "device_fused"
                    and hasattr(
                        self._library,
                        "generativeqc_internal_ks_batch_prepare_with_host_device_v1",
                    )
                )
            )
            output_aware = (
                self._cpu_packed_eri_maximum_bytes
                or qualified_direct_semilocal_context(self)
                or (
                    properties is not None
                    and requested == {"energy"}
                    and self._direct_cpu_sealed_energy_plan(options)
                )
                or cpu_fitted
                or direct_cpu_3c
                or (
                    self._device_name == "cuda"
                    and (
                        fitted
                        or cuda_output_aware
                        or composite_stationary_second_order_eligible(options.method_ir)
                    )
                )
            )
            planned = (
                requested
                if output_aware
                else self._capabilities.supported_properties | requested
            )
            correction = self._resource_dispersion_graph()
            native_dense_correction = _allow_native_dense_forces and (
                correction is None
                or (
                    self._device_name == "cpu"
                    and "forces" in planned
                    and hasattr(
                        self._library,
                        "generativeqc_ks_d4_resource_query_v1"
                        if has_d4_correction(correction)
                        else "generativeqc_ks_d3_resource_query_v1",
                    )
                    and select_named_program(
                        self._library, correction, _native.BACKEND_CPU_REFERENCE
                    )
                    is not None
                )
            )
            return ks_resource_request(
                systems,
                charges=charges,
                multiplicities=multiplicities,
                method=method,
                basis=self._basis,
                backend=self._device_name,
                precision={
                    _native.PRECISION_FP64: "fp64",
                    _native.PRECISION_AUTO: "auto",
                }[self._precision_mode],
                basis_representation=self._representation_name,
                diis_history=self._diis_history,
                max_iterations=self._max_iterations,
                energy_tolerance=self._energy_tolerance,
                density_tolerance=self._density_tolerance,
                screening_tolerance=self._screening_tolerance,
                ks_options=options,
                device_id=self._device_id,
                library=self._library,
                include_forces="forces" in planned,
                cpu_packed_eri_maximum_bytes=self._cpu_packed_eri_maximum_bytes,
                _allow_native_dense_forces=native_dense_correction,
                _cuda_energy_only=cuda_output_aware and "forces" not in planned,
                _fitted=(
                    (
                        self._auxiliary_basis,
                        self._density_fitting_memory_budget_bytes,
                        self._density_fitting_relative_threshold,
                    )
                    if fitted or cpu_fitted
                    else None
                ),
                _cpu_df_catalog_program=cpu_composite_binding if cpu_fitted else None,
                _cpu_direct_3c_catalog_program=cpu_composite_binding
                if direct_cpu_3c
                else None,
                _cpu_df_explicit=(
                    self._density_fitting_mode == _native.DENSITY_FITTING_CPU_REFERENCE
                ),
                _application_precision_budget=getattr(
                    self, "_application_precision_budget", None
                ),
            )
        if self._method in {_native.METHOD_MP2, _native.METHOD_UMP2}:
            raise NotImplementedError(
                "resource planning is not implemented for canonical MP2"
            )
        if self._method not in _HF_METHODS:
            raise NotImplementedError(
                "resource estimation currently supports Hartree-Fock methods only"
            )
        from .resources_hf import hf_resource_request

        request = hf_resource_request(
            systems,
            charges=charges,
            multiplicities=multiplicities,
            method=_method_manifest.METHOD_ID_TO_NAME[self._method],
            basis=self._basis,
            auxiliary_basis=self._auxiliary_basis,
            backend=self._device_name,
            basis_representation=self._representation_name,
            density_fitting={
                _native.DENSITY_FITTING_NONE: "none",
                _native.DENSITY_FITTING_CPU_REFERENCE: "cpu",
                _native.DENSITY_FITTING_CUDA: "cuda",
                _native.DENSITY_FITTING_AUTO: "auto",
            }[self._density_fitting_mode],
            diis_history=self._diis_history,
            max_iterations=self._max_iterations,
            energy_tolerance=self._energy_tolerance,
            density_tolerance=self._density_tolerance,
            screening_tolerance=self._screening_tolerance,
            precision={
                _native.PRECISION_FP64: "fp64",
                _native.PRECISION_AUTO: "auto",
            }[self._precision_mode],
            density_fitting_relative_threshold=self._density_fitting_relative_threshold,
            density_fitting_memory_budget_bytes=self._density_fitting_memory_budget_bytes,
            device_id=self._device_id,
            library=self._library,
            _prepared_cuda_quote=(
                lambda: self._quote_cuda_direct_hf_fleet(
                    systems, charges, multiplicities
                )
            )
            if self._device_name == "cuda"
            and self._density_fitting_mode == _native.DENSITY_FITTING_NONE
            and hasattr(
                self._library, "generativeqc_resource_hf_cuda_prepared_quote_v1"
            )
            else None,
        )
        if request.identity.backend == "cpu":
            query = getattr(
                self._library, "generativeqc_cpu_resource_inventory_version_v1", None
            )
            if query is not None:
                query.argtypes = []
                query.restype = ctypes.c_int
            if query is None or query() != 1:
                return replace(
                    request,
                    unsupported_reason="native library does not implement CPU allocation inventory v1",
                )
        return request

    def _dispersion_resource_request(
        self,
        systems: typing.Any,
        electronic_request: typing.Any,
        *,
        _native_ks: bool | None = None,
        _native_ks_required: bool = False,
    ) -> typing.Any:
        """Present the native correction inventory for an admitted global plan."""
        graph = self._resource_dispersion_graph()
        if graph is None:
            return None

        from generativeqc_compiler.method import (
            D3Spec,
            D4Spec,
            DispersionCorrectionPrimitive,
            GeometricCounterpoisePrimitive,
        )

        corrections = tuple(
            node
            for node in graph.primitives
            if isinstance(node, DispersionCorrectionPrimitive)
        )
        has_gcp = any(
            isinstance(node, GeometricCounterpoisePrimitive)
            for node in graph.primitives
        )
        from ._named_ks import cuda_r2scan3c_resource_graph, select_resource_program

        cpu_composite_binding = self._cpu_r2scan3c_catalog_binding()
        cpu_composite = self._device_name == "cpu" and cpu_composite_binding is not None

        if (
            len(corrections) != 1
            or not isinstance(corrections[0].specification, (D3Spec, D4Spec))
            or (
                has_gcp
                and not (
                    cuda_r2scan3c_resource_graph(graph, self._device_name)
                    or cpu_composite
                )
            )
        ):
            raise NotImplementedError(
                "global ResourcePlan supports individual D3/D4 or qualified native r2SCAN-3c corrections"
            )

        native_ks = (
            select_resource_program(self, electronic_request) is not None
            if _native_ks is None
            else _native_ks
        )
        if _native_ks_required and not native_ks:
            raise NotImplementedError(
                "CUDA Hessian requires dispersion capacity owned by the native KS batch"
            )
        if isinstance(corrections[0].specification, D4Spec):
            if not native_ks:
                raise NotImplementedError(
                    "global D4 ResourcePlan requires native KS correction capacity and qualified electronic ownership"
                )
            from .resources_d4 import d4_resource_request
            from .resources_ks import native_dense_force_request

            request = d4_resource_request
            correction_controls = {
                "_cpu_native_only": (
                    self._direct_cpu_native_d4() or (cpu_composite and native_ks)
                )
                and (
                    electronic_request.identity.observables == ("energy",)
                    or native_dense_force_request(electronic_request)
                    or cpu_composite
                    or bool(self._cpu_packed_eri_maximum_bytes)
                )
            }
        else:
            from .resources_d3 import d3_resource_request
            from .resources_ks import native_dense_force_request

            request = d3_resource_request
            correction_controls = {
                "_cpu_native_only": (
                    native_ks
                    and self._direct_cpu_native_d3()
                    and (
                        electronic_request.identity.observables == ("energy",)
                        or native_dense_force_request(electronic_request)
                        or bool(self._cpu_packed_eri_maximum_bytes)
                    )
                )
            }
        return request(
            tuple(tuple(atom.atomic_number for atom in system) for system in systems),
            method=graph,
            backend=self._device_name,
            device_id=self._device_id,
            maximum_bytes=self._dispersion_memory_budget_bytes,
            library=self._library,
            _native_ks=native_ks,
            **correction_controls,
        )

    def _effective_ks_selection(
        self,
        systems: typing.Any,
        *,
        charges: typing.Any = None,
        multiplicities: typing.Any = None,
    ) -> typing.Any:
        """Resolve an exact DFT profile without overriding resource promises.

        Explicit budgets retain the user's bounded native schedule: a profile
        was qualified under its own capacity and cannot enlarge that promise.
        """

        from .ks import ProfiledKsSelection

        if (
            self._ks_options is None
            or self._device_name != "cuda"
            or self._precision_mode != _native.PRECISION_FP64
            or self._resource_budget is not None
            or self._density_fitting_mode != _native.DENSITY_FITTING_NONE
            or not self._automatic_initial_guess
        ):
            return ProfiledKsSelection(self._ks_options)
        count = len(systems)
        charges = tuple(0 for _ in range(count)) if charges is None else tuple(charges)
        multiplicities = (
            tuple(1 for _ in range(count))
            if multiplicities is None
            else tuple(multiplicities)
        )
        if len(charges) != count or len(multiplicities) != count:
            raise ValueError("charges and multiplicities must match the batch size")
        from .ks import native_ks_options, profiled_ks_selection
        from .profiles import dft_selection_context

        selection = profiled_ks_selection(
            self._ks_options,
            self.profile_diagnostics,
            systems,
            charges=charges,
            multiplicities=multiplicities,
            selection_context=dft_selection_context(
                basis=self._basis,
                representation="spherical"
                if self._basis_representation == _native.BASIS_SPHERICAL
                else "cartesian",
                batch=count,
                method_identity=self._ks_options.method_ir.identity,
                controls=(
                    self._max_iterations,
                    self._diis_history,
                    self._energy_tolerance,
                    self._density_tolerance,
                    self._screening_tolerance,
                ),
            ),
        )
        if selection.options is not None:
            if self._ks_options_version != 1:
                raise NotImplementedError(
                    "native library does not support the current semantic KS execution-plan ABI"
                )
            native_ks_options(
                selection.options, library=self._library, backend=self._backend
            )
        return selection

    def _effective_ks_options(
        self,
        systems: typing.Any,
        *,
        charges: typing.Any = None,
        multiplicities: typing.Any = None,
    ) -> typing.Any:
        """Resolve an exact local DFT09 schedule for this batch without mutation."""

        return self._effective_ks_selection(
            systems,
            charges=charges,
            multiplicities=multiplicities,
        ).options
