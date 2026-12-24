"""Private ctypes declarations for the GENERATIVEQC C ABI.

Keeping the binding thin ensures Python, Torch, and future JAX callers use the
same native calculation path instead of reimplementing SCF orchestration.
"""

from __future__ import annotations

import ctypes
import os
import typing
from functools import lru_cache
from pathlib import Path

from ._generated_methods import METHOD_CONSTANTS as _METHOD_CONSTANTS

globals().update(_METHOD_CONSTANTS)

PACKAGE_DIR = Path(__file__).resolve().parent

ABI_VERSION = 0
STATUS_SUCCESS = 0
STATUS_INVALID_ARGUMENT = 1
STATUS_ABI_MISMATCH = 2
STATUS_NOT_IMPLEMENTED = 3
STATUS_NOT_CONVERGED = 4
STATUS_SCF_NOT_CONVERGED = 4
STATUS_NUMERICAL_FAILURE = 5
STATUS_CUDA_ERROR = 6
STATUS_OUT_OF_MEMORY = 7
STATUS_INTERNAL_ERROR = 8
STATUS_PRECISION_UNAVAILABLE = 9
STATUS_RESOURCE_LIMIT = 10
METHOD_FAMILY_HARTREE_FOCK = 1
METHOD_FAMILY_DENSITY_FUNCTIONAL = 2
METHOD_FAMILY_COUPLED_CLUSTER = 3
METHOD_FAMILY_PERTURBATION = 4
METHOD_FAMILY_SEMIEMPIRICAL = 5
PROPERTY_ENERGY = 1 << 0
PROPERTY_FORCES = 1 << 1
PROPERTY_STRESS = 1 << 2
INITIAL_GUESS_MINAO = 3
INITIAL_GUESS_AUTO_CPU = 4
INITIAL_GUESS_HUCKEL = 5
INITIAL_GUESS_AUTO_HUCKEL_CPU = 6
INITIAL_GUESS_CAPABILITY_HF = 1 << 0
INITIAL_GUESS_CAPABILITY_LDA = 1 << 1
INITIAL_GUESS_CAPABILITY_MINAO = 1 << 2
INITIAL_GUESS_CAPABILITY_AUTO_CPU = 1 << 3
INITIAL_GUESS_CAPABILITY_HUCKEL = 1 << 4
INITIAL_GUESS_CAPABILITY_HUCKEL_CUDA_RHF = 1 << 5
INITIAL_GUESS_CAPABILITY_HUCKEL_DF = 1 << 6
INITIAL_GUESS_CAPABILITY_AUTO_HUCKEL_CPU = 1 << 7
BACKEND_CPU_REFERENCE = 0
BACKEND_CUDA = 1
BACKEND_HYBRID_CUDA = 2
DENSITY_FITTING_NONE = 0
DENSITY_FITTING_CPU_REFERENCE = 1
DENSITY_FITTING_CUDA = 2
DENSITY_FITTING_AUTO = 3
DENSITY_FITTING_CORRELATION_CUDA = 4
DENSITY_FITTING_FULL_CUDA = 5
PRECISION_FP64 = 0
PRECISION_AUTO = 1
PRECISION_WORK_DETAIL_VERSION = 1
PRECISION_EVENT_MIXED_FOCK = 1
PRECISION_EVENT_STRICT_FOCK = 2
PRECISION_EVENT_POST_SCF_FOCK = 3
PRECISION_EVENT_FINAL_AUDIT = 4
PRECISION_EVENT_RETRY = 5
PRECISION_EVENT_FALLBACK = 6
PRECISION_EVENT_CONVERSION = 7
PRECISION_PHASE_SCF = 1
PRECISION_PHASE_REFINEMENT = 2
PRECISION_PHASE_FINALIZATION = 3
PRECISION_PHASE_RETRY = 4
PRECISION_PHASE_PREPARATION = 5
PRECISION_OPERATOR_COULOMB_J = 1
PRECISION_OPERATOR_EXCHANGE_K = 2
PRECISION_OPERATOR_XC = 3
PRECISION_OPERATOR_FOCK_ASSEMBLY = 4
PRECISION_OPERATOR_PHYSICAL_RESIDUAL = 5
PRECISION_OPERATOR_EIGENSOLVER = 6
PRECISION_OPERATOR_DENSITY_BUILD = 7
PRECISION_OPERATOR_DIIS = 8
PRECISION_OPERATOR_MATRIX_PRODUCT = 9
PRECISION_OPERATOR_DIAGNOSTICS = 10
PRECISION_OPERATOR_OCCUPATION_STABILIZATION = 11
PRECISION_OPERATOR_COULOMB_RECURRENCE = 12
PRECISION_OPERATOR_EXCHANGE_RECURRENCE = 13
PRECISION_OPERATOR_NONLOCAL_CORRELATION = 14
PRECISION_DTYPE_UNKNOWN = 0
PRECISION_DTYPE_FP64 = 1
PRECISION_DTYPE_FP32 = 2
PRECISION_DTYPE_TF32 = 3
PRECISION_DTYPE_FP16 = 4
PRECISION_DTYPE_BF16 = 5
PRECISION_ARITHMETIC_STRICT = 1
PRECISION_ARITHMETIC_MIXED = 2
PRECISION_ARITHMETIC_TF32 = 3
PRECISION_ARITHMETIC_FP16 = 4
PRECISION_ARITHMETIC_BF16 = 5
XC_EXECUTION_DEVICE_FUSED = 0
XC_EXECUTION_HOST_UNFUSED = 1
BASIS_CARTESIAN = 0
BASIS_SPHERICAL = 1

AUXILIARY_ROLE_CORRELATION = 1
AUXILIARY_ROLE_KS = 2
AUXILIARY_ROLE_SCF = 3
D3_DAMPING_BJ = 1
D3_DAMPING_ZERO = 2
D4_PROFILE_STANDARD_EEQ = 1
D4_PROFILE_R2SCAN3C_EEQ = 2
NONLOCAL_VV10 = 1
KS_EXCHANGE_FULL_RANGE = 1
KS_EXCHANGE_SHORT_RANGE = 2
KS_EXCHANGE_LONG_RANGE = 3
NONLOCAL_RVV10 = 2
BATCH_ENABLE_WARM_STARTS = 1 << 0
BATCH_ENABLE_SHELL_CLASS_PROFILING = 1 << 1
BATCH_ENABLE_INACTIVE_EIGENSOLVER_PROFILING = 1 << 2
BATCH_DISABLE_KS_EXPORT = 1 << 3
EIGENSOLVER_INACTIVE_TOUCH_COPY = 1 << 0
EIGENSOLVER_INACTIVE_TOUCH_CUBLAS_TRANSFORM = 1 << 1
EIGENSOLVER_INACTIVE_TOUCH_IDENTITY_SANITIZE = 1 << 2
DIRECT_SHELL_CLASS_COUNT = 55
PPPS_PROFILE_BLOCK_SIZE_COUNT = 4
PPPS_PROFILE_ORIENTATION_COUNT = 2
PPPS_PROFILE_PRIMITIVE_PAIR_BUCKET_COUNT = 65
EIGENSOLVER_FAMILY_NAMES = (
    "small_native",
    "jacobi_batched",
    "xsyev_batched",
    "graph_native",
    "xsyevd",
)
EIGENSOLVER_SELECTION_SOURCE_NAMES = (
    "dimension_policy",
    "exact_probe",
    "exact_probe_fallback",
    "benchmark_override",
)
XSYEV_ELIGIBILITY_REASON_NAMES = (
    "eligible",
    "zero_dimension",
    "invalid_leading_dimension",
    "documented_dimension_limit",
    "solver_batch_limit",
    "documented_product_limit",
)
XSYEV_GRAPH_PROBE_STAGE_NAMES = (
    "none",
    "api_eligibility",
    "select_device",
    "device_identity",
    "create_stream",
    "create_solver",
    "create_parameters",
    "allocate_probe_data",
    "query_workspace",
    "insufficient_device_memory",
    "allocate_workspace",
    "ordinary_execution",
    "ordinary_validation",
    "begin_capture",
    "capture_provider",
    "end_capture",
    "instantiate_device_launch_graph",
    "upload_graph",
    "host_graph_replay",
    "host_graph_validation",
    "device_tail_replay",
    "device_tail_validation",
)


class HfWarmState(ctypes.Structure):
    """Live buffer descriptor; checkpoint files never serialize this struct."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("density", ctypes.POINTER(ctypes.c_double)),
        ("density_count", ctypes.c_uint64),
        ("coordinates", ctypes.POINTER(ctypes.c_double)),
        ("coordinate_count", ctypes.c_uint64),
        ("energy", ctypes.c_double),
        ("energy_change", ctypes.c_double),
        ("density_rms", ctypes.c_double),
        ("iterations", ctypes.c_int32),
        ("present", ctypes.c_int32),
    ]


class ContextDescriptor(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("device_id", ctypes.c_int32),
        ("backend", ctypes.c_int),
    ]


class EcpTermDescriptor(ctypes.Structure):
    _fields_ = [
        ("atom_index", ctypes.c_uint32),
        ("channel", ctypes.c_int32),
        ("power", ctypes.c_uint32),
        ("exponent", ctypes.c_double),
        ("coefficient", ctypes.c_double),
    ]


class AtomDescriptor(ctypes.Structure):
    _fields_ = [
        ("atomic_number", ctypes.c_int32),
        ("x", ctypes.c_double),
        ("y", ctypes.c_double),
        ("z", ctypes.c_double),
    ]


class PrimitiveDescriptor(ctypes.Structure):
    _fields_ = [("exponent", ctypes.c_double), ("coefficient", ctypes.c_double)]


class ShellDescriptor(ctypes.Structure):
    _fields_ = [
        ("atom_index", ctypes.c_uint32),
        ("angular_momentum", ctypes.c_uint32),
        ("primitive_offset", ctypes.c_uint32),
        ("primitive_count", ctypes.c_uint32),
    ]


class BasisShellTemplate(ctypes.Structure):
    _fields_ = [
        ("angular_momentum", ctypes.c_uint32),
        ("exponent_offset", ctypes.c_uint32),
        ("primitive_count", ctypes.c_uint32),
        ("coefficient_offset", ctypes.c_uint32),
        ("contraction_count", ctypes.c_uint32),
    ]


class BasisEcpTemplate(ctypes.Structure):
    _fields_ = [
        ("angular_momentum", ctypes.c_uint32),
        ("power", ctypes.c_uint32),
        ("exponent", ctypes.c_double),
        ("coefficient", ctypes.c_double),
    ]


class BasisElementTemplate(ctypes.Structure):
    _fields_ = [
        ("atomic_number", ctypes.c_int32),
        ("ecp_core_electrons", ctypes.c_int32),
        ("shell_offset", ctypes.c_uint32),
        ("shell_count", ctypes.c_uint32),
        ("ecp_term_offset", ctypes.c_uint32),
        ("ecp_term_count", ctypes.c_uint32),
    ]


class BasisTemplateDescriptor(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("elements", ctypes.POINTER(BasisElementTemplate)),
        ("element_count", ctypes.c_uint32),
        ("shells", ctypes.POINTER(BasisShellTemplate)),
        ("shell_count", ctypes.c_uint32),
        ("exponents", ctypes.POINTER(ctypes.c_double)),
        ("exponent_count", ctypes.c_uint32),
        ("coefficients", ctypes.POINTER(ctypes.c_double)),
        ("coefficient_count", ctypes.c_uint32),
        ("ecp_terms", ctypes.POINTER(BasisEcpTemplate)),
        ("ecp_term_count", ctypes.c_uint32),
    ]


class SystemDescriptor(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("atoms", ctypes.POINTER(AtomDescriptor)),
        ("atom_count", ctypes.c_uint32),
        ("shells", ctypes.POINTER(ShellDescriptor)),
        ("shell_count", ctypes.c_uint32),
        ("primitives", ctypes.POINTER(PrimitiveDescriptor)),
        ("primitive_count", ctypes.c_uint32),
        ("charge", ctypes.c_int32),
        ("multiplicity", ctypes.c_uint32),
        ("basis_representation", ctypes.c_int32),
    ]


class PeriodicSystemDescriptorV1(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("system", ctypes.POINTER(SystemDescriptor)),
        ("lattice", ctypes.c_double * 9),
        ("pbc", ctypes.c_uint8 * 3),
        ("reserved", ctypes.c_uint8 * 5),
    ]


class Gfn2PeriodicEnergyDiagnosticV1(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("available", ctypes.c_int32),
        ("reserved", ctypes.c_uint32),
        ("total_energy", ctypes.c_double),
        ("core_energy", ctypes.c_double),
        ("es2_energy", ctypes.c_double),
        ("es3_energy", ctypes.c_double),
        ("aes2_energy", ctypes.c_double),
        ("spin_energy", ctypes.c_double),
        ("d4_two_body_energy", ctypes.c_double),
        ("d4_atm_energy", ctypes.c_double),
        ("repulsion_energy", ctypes.c_double),
        ("entropy_energy", ctypes.c_double),
        ("internal_energy", ctypes.c_double),
        ("ewald_alpha_es2", ctypes.c_double),
        ("ewald_alpha_aes2", ctypes.c_double),
    ]


class PeriodicStressV1(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("stress", ctypes.c_double * 9),
    ]


PERIODIC_OCCUPATION_FIXED = 0
PERIODIC_OCCUPATION_FERMI_DIRAC = 1
PERIODIC_OCCUPATION_GAUSSIAN = 2
PERIODIC_OCCUPATION_METHFESSEL_PAXTON = 3


class PeriodicOccupationDiagnosticV1(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("available", ctypes.c_int32),
        ("scheme", ctypes.c_uint32),
        ("smearing_width_eh", ctypes.c_double),
        ("fermi_level_eh", ctypes.c_double),
        ("entropy_energy_eh", ctypes.c_double),
        ("internal_energy_eh", ctypes.c_double),
        ("free_energy_eh", ctypes.c_double),
    ]


class PeriodicBandOutputV1(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("band_count", ctypes.c_uint32),
        ("atom_count", ctypes.c_uint32),
        ("band_capacity", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("eigenvalues", ctypes.POINTER(ctypes.c_double)),
        ("atom_projections", ctypes.POINTER(ctypes.c_double)),
    ]


class KsSemilocalComponentDescriptor(ctypes.Structure):
    _fields_ = [
        ("component_id", ctypes.c_char_p),
        ("coefficient", ctypes.c_double),
    ]


class KsExchangeTermDescriptor(ctypes.Structure):
    _fields_ = [
        ("operator_kind", ctypes.c_int32),
        ("coefficient", ctypes.c_double),
        ("omega", ctypes.c_double),
        ("fock_coefficient", ctypes.c_double),
    ]


class KsOptionsDescriptor(ctypes.Structure):
    """Borrowed compiler execution plan; native preparation copies every pointee."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("scf_domain", ctypes.c_char_p),
        ("grid_version", ctypes.c_uint32),
        ("radial_points", ctypes.c_uint32),
        ("angular_polar", ctypes.c_uint32),
        ("angular_azimuth", ctypes.c_uint32),
        ("partition_iterations", ctypes.c_uint32),
        ("coincident_tolerance", ctypes.c_double),
        ("tile_points", ctypes.c_uint64),
        ("element_radii", ctypes.POINTER(ctypes.c_double)),
        ("element_radius_count", ctypes.c_uint32),
        ("xc_execution_schedule", ctypes.c_int32),
        ("spin_channels", ctypes.c_uint32),
        ("semilocal_components", ctypes.POINTER(KsSemilocalComponentDescriptor)),
        ("semilocal_component_count", ctypes.c_uint32),
        ("semilocal_range_omega", ctypes.c_double),
        ("exchange_terms", ctypes.POINTER(KsExchangeTermDescriptor)),
        ("exchange_term_count", ctypes.c_uint32),
        ("has_nonlocal_correlation", ctypes.c_uint32),
        ("nonlocal_variant", ctypes.c_int32),
        ("nonlocal_b", ctypes.c_double),
        ("nonlocal_c", ctypes.c_double),
        ("nonlocal_coefficient", ctypes.c_double),
        ("nonlocal_maximum_bytes", ctypes.c_uint64),
        ("force_tile_points", ctypes.c_uint64),
    ]


class NamedKsDescriptor(ctypes.Structure):
    """Complete compiled program selected by name and exact MethodIR identity."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("name", ctypes.c_char_p),
        ("identity", ctypes.c_char_p),
        ("dispersion_maximum_bytes", ctypes.c_uint64),
        ("cpu_packed_eri_maximum_bytes", ctypes.c_uint64),
    ]


class NamedKsCpuDfHostDescriptor(ctypes.Structure):
    """Size-tagged native capacity limit for a named CPU DF-J endpoint."""

    _fields_ = [
        ("base", NamedKsDescriptor),
        ("cpu_df_host_maximum_bytes", ctypes.c_uint64),
        ("cpu_df_host_properties", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class NamedKsSharedHostDescriptor(ctypes.Structure):
    """Optional shared ledger for a budgeted named KS owner."""

    _fields_ = [
        ("base", NamedKsCpuDfHostDescriptor),
        ("host_resources", ctypes.c_void_p),
    ]


class RksColdFockOptions(ctypes.Structure):
    """Bounded native RKS orbital-proposal policy, separate from MethodIR."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("prefix_iterations", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("previous_weight", ctypes.c_double),
        ("maximum_bytes", ctypes.c_uint64),
    ]


class ExchangeProviderKsOptionsDescriptor(KsOptionsDescriptor):
    """Mirror the public size-tagged generativeqc_ks_exchange_provider_options."""

    _fields_ = [
        ("exchange_provider", ctypes.c_int32),
        ("exchange_provider_reserved", ctypes.c_uint32),
    ]


class ApplicationPrecisionKsOptionsDescriptor(KsOptionsDescriptor):
    """Mirror the public size-tagged generativeqc_ks_precision_options."""

    _fields_ = [
        ("application_energy_budget", ctypes.c_double),
        ("application_max_force_budget", ctypes.c_double),
        ("application_rms_force_budget", ctypes.c_double),
    ]


class NonlocalGridKsOptionsDescriptor(ApplicationPrecisionKsOptionsDescriptor):
    """Mirror generativeqc_ks_nonlocal_grid_options; discover support before use."""

    _fields_ = [
        ("nonlocal_grid_version", ctypes.c_uint32),
        ("nonlocal_grid_reserved", ctypes.c_uint32),
        ("nonlocal_grid", ctypes.POINTER(KsOptionsDescriptor)),
    ]


class CpuAoCacheKsOptionsDescriptor(NonlocalGridKsOptionsDescriptor):
    """Exact CPU RKS AO cache allowance copied into the prepared owner."""

    _fields_ = [("ao_cache_bytes", ctypes.c_uint64)]


class InitialGuessOptionsDescriptor(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("kind", ctypes.c_int32),
        ("max_iterations", ctypes.c_uint32),
        ("diis_history", ctypes.c_uint32),
        ("energy_tolerance", ctypes.c_double),
        ("density_tolerance", ctypes.c_double),
        ("maximum_numeric_bytes", ctypes.c_uint64),
        ("radial_points", ctypes.c_uint32),
        ("angular_polar", ctypes.c_uint32),
        ("angular_azimuth", ctypes.c_uint32),
    ]


class InitialGuessAutoPolicyDescriptor(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("method", ctypes.c_int32),
        ("backend", ctypes.c_int32),
        ("precision_mode", ctypes.c_int32),
        ("density_fitting_mode", ctypes.c_int32),
        ("restricted", ctypes.c_uint32),
        ("has_ecp", ctypes.c_uint32),
        ("atomic_numbers", ctypes.POINTER(ctypes.c_int32)),
        ("atom_count", ctypes.c_size_t),
    ]


class InitialGuessDiagnosticDescriptor(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("requested_kind", ctypes.c_uint32),
        ("outcome", ctypes.c_uint32),
        ("preliminary_iterations", ctypes.c_uint32),
        ("preliminary_fock_builds", ctypes.c_uint64),
        ("target_attempts", ctypes.c_uint32),
        ("discarded_target_iterations", ctypes.c_uint32),
        ("discarded_target_fock_builds", ctypes.c_uint64),
        ("preparation_numeric_capacity", ctypes.c_uint64),
        ("preparation_seconds", ctypes.c_double),
        ("work_counters_complete", ctypes.c_uint32),
    ]


class MethodDescriptor(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("method", ctypes.c_int),
        ("max_iterations", ctypes.c_uint32),
        ("diis_history", ctypes.c_uint32),
        ("energy_tolerance", ctypes.c_double),
        ("density_tolerance", ctypes.c_double),
        ("screening_tolerance", ctypes.c_double),
        ("density_fitting_mode", ctypes.c_int32),
        ("density_fitting_auxiliary_basis", ctypes.c_void_p),
        ("density_fitting_relative_threshold", ctypes.c_double),
        ("density_fitting_memory_budget_bytes", ctypes.c_uint64),
        ("precision_mode", ctypes.c_int32),
        ("correlation_memory_budget_bytes", ctypes.c_uint64),
        ("mp2_denominator_threshold", ctypes.c_double),
        ("ks_options", ctypes.POINTER(KsOptionsDescriptor)),
        ("ccsd_max_iterations", ctypes.c_uint32),
        ("ccsd_diis_history", ctypes.c_uint32),
        ("ccsd_energy_tolerance", ctypes.c_double),
        ("ccsd_residual_tolerance", ctypes.c_double),
        ("ccsd_denominator_threshold", ctypes.c_double),
        ("ccsd_damping", ctypes.c_double),
        ("ccsd_level_shift", ctypes.c_double),
        ("ccsd_frozen_core", ctypes.c_uint32),
        ("initial_guess", ctypes.POINTER(InitialGuessOptionsDescriptor)),
    ]


class ApplicationPrecisionMethodDescriptor(MethodDescriptor):
    """Private v2 prefix extension; scientific method descriptors stay unchanged."""

    _fields_ = [
        ("application_energy_budget", ctypes.c_double),
        ("application_max_force_budget", ctypes.c_double),
        ("application_rms_force_budget", ctypes.c_double),
    ]


class CorrelationExecutionMethodDescriptor(ApplicationPrecisionMethodDescriptor):
    """Private DF warmup selector; zero allowance retains strict convergence."""

    _fields_ = [
        ("df_preconvergence", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class CorrelationAuxiliaryMethodDescriptor(CorrelationExecutionMethodDescriptor):
    """Additive dual-auxiliary extension preserving legacy precision offsets."""

    _fields_ = [
        ("correlation_auxiliary_basis", ctypes.c_void_p),
    ]


class MethodCapabilitiesDescriptor(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("method", ctypes.c_int),
        ("family", ctypes.c_int),
        ("supported_properties", ctypes.c_uint32),
        ("available", ctypes.c_int32),
        ("supports_batch", ctypes.c_int32),
    ]


class CorrelationDiagnostic(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("reference_energy", ctypes.c_double),
        ("opposite_spin_energy", ctypes.c_double),
        ("same_spin_energy", ctypes.c_double),
        ("minimum_absolute_denominator", ctypes.c_double),
        ("reference_residual", ctypes.c_double),
        ("numeric_capacity_bytes", ctypes.c_uint64),
        ("energy_tile_count", ctypes.c_uint64),
        ("mo_host_staging", ctypes.c_int32),
        ("correlation_owned_device_bytes", ctypes.c_uint64),
        ("correlation_provider_retained_bytes", ctypes.c_uint64),
        ("mo_transfer_bytes", ctypes.c_uint64),
        ("host_to_device_ms", ctypes.c_double),
        ("device_to_host_ms", ctypes.c_double),
        ("transform_library_ms", ctypes.c_double),
        ("tensor_kernel_ms", ctypes.c_double),
        ("equation_hash", ctypes.c_char * 65),
        ("response_iterations", ctypes.c_uint64),
        ("response_restarts", ctypes.c_uint64),
        ("response_absolute_residual", ctypes.c_double),
        ("response_relative_residual", ctypes.c_double),
        ("response_workspace_bytes", ctypes.c_uint64),
        ("derivative_workspace_bytes", ctypes.c_uint64),
        ("planned_endpoint_peak_bytes", ctypes.c_uint64),
        ("measured_endpoint_peak_bytes", ctypes.c_uint64),
        ("force_provenance_flags", ctypes.c_uint64),
        ("response_operator_hash", ctypes.c_char * 65),
        ("measured_response_workspace_peak_bytes", ctypes.c_uint64),
        ("response_workspace_allocation_count", ctypes.c_uint64),
        ("ccsd_iterations", ctypes.c_uint64),
        ("ccsd_diis_restarts", ctypes.c_uint64),
        ("ccsd_correlation_energy", ctypes.c_double),
        ("ccsd_energy_change", ctypes.c_double),
        ("ccsd_singles_residual_max", ctypes.c_double),
        ("ccsd_doubles_residual_max", ctypes.c_double),
        ("ccsd_replay_singles_residual_max", ctypes.c_double),
        ("ccsd_replay_doubles_residual_max", ctypes.c_double),
        ("ccsd_setup_h2d_bytes", ctypes.c_uint64),
        ("ccsd_scalar_d2h_bytes", ctypes.c_uint64),
        ("ccsd_amplitude_d2h_bytes", ctypes.c_uint64),
        ("ccsd_synchronizations", ctypes.c_uint64),
        ("ccsd_replay_equation_hash", ctypes.c_char * 65),
        ("ccsd_t_triples_energy", ctypes.c_double),
        ("ccsd_t_virtual_triples", ctypes.c_uint64),
        ("ccsd_t_workspace_bytes", ctypes.c_uint64),
        ("ccsd_t_equation_hash", ctypes.c_char * 65),
        ("reference_execution_plan_reused", ctypes.c_int32),
        ("reference_execution_plan_owned_device_bytes", ctypes.c_uint64),
    ]


class CcPerformanceDiagnostic(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("reference_seconds", ctypes.c_double),
        ("problem_seconds", ctypes.c_double),
        ("provider_seconds", ctypes.c_double),
        ("source_seconds", ctypes.c_double),
        ("solver_seconds", ctypes.c_double),
        ("iteration_seconds", ctypes.c_double),
        ("replay_seconds", ctypes.c_double),
        ("update_seconds", ctypes.c_double),
        ("diis_seconds", ctypes.c_double),
        ("triples_seconds", ctypes.c_double),
        ("source_scans", ctypes.c_uint64),
        ("source_reads", ctypes.c_uint64),
        ("source_values", ctypes.c_uint64),
        ("transform_fmas", ctypes.c_uint64),
        ("transform_stages", ctypes.c_uint64),
        ("mo_blocks", ctypes.c_uint64),
        ("cuda_transform_calls", ctypes.c_uint64),
        ("cuda_batch_calls", ctypes.c_uint64),
        ("iteration_graph_calls", ctypes.c_uint64),
        ("replay_graph_calls", ctypes.c_uint64),
        ("update_calls", ctypes.c_uint64),
        ("generated_error_checks", ctypes.c_uint64),
        ("diis_gram_calls", ctypes.c_uint64),
        ("diis_coefficient_calls", ctypes.c_uint64),
        ("diis_combine_calls", ctypes.c_uint64),
    ]


class CcT1Diagnostic(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("unrestricted", ctypes.c_int32),
        ("correlated_electrons", ctypes.c_uint64),
        ("t1_norm", ctypes.c_double),
        ("t1_diagnostic", ctypes.c_double),
        ("t1_alpha_norm", ctypes.c_double),
        ("t1_beta_norm", ctypes.c_double),
    ]


class ResultDescriptor(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("energy", ctypes.c_double),
        ("forces", ctypes.POINTER(ctypes.c_double)),
        ("force_count", ctypes.c_uint32),
        ("iterations", ctypes.c_uint32),
        ("energy_change", ctypes.c_double),
        ("density_rms", ctypes.c_double),
        ("converged", ctypes.c_int32),
        ("executed_backend", ctypes.c_int),
    ]


class DeviceResourceBuffer(ctypes.Structure):
    """One typed native selected-inventory capacity and inclusive lifetime."""

    _fields_ = [
        (name, ctypes.c_uint64)
        for name in (
            "bytes",
            "space",
            "device",
            "first_phase",
            "last_phase",
            "runtime_allowance",
        )
    ]


class DeviceResourceDescriptor(ctypes.Structure):
    """Selected inventory for one native prepared visible-device owner."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("buffers", ctypes.POINTER(DeviceResourceBuffer)),
        ("buffer_count", ctypes.c_uint32),
        ("admission", ctypes.c_int),
    ]


class DeviceResourceDiagnostic(ctypes.Structure):
    """Versioned native owner snapshot, independent of Python observation scopes."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("numeric_limit", ctypes.c_uint64),
        ("declared_device_peak", ctypes.c_uint64),
        ("numeric_live_bytes", ctypes.c_uint64),
        ("numeric_peak_bytes", ctypes.c_uint64),
        ("allocations", ctypes.c_uint64),
        ("rejected_allocations", ctypes.c_uint64),
        ("requested_bytes", ctypes.c_uint64),
        ("provider_reserved_bytes", ctypes.c_uint64),
        ("provider_reservation_peak_bytes", ctypes.c_uint64),
        ("combined_peak_bytes", ctypes.c_uint64),
        ("sampled_host_peak_bytes", ctypes.c_uint64),
        ("host_samples", ctypes.c_uint64),
        ("sampled_cuda_arena_peak_bytes", ctypes.c_uint64),
        ("cuda_arena_samples", ctypes.c_uint64),
        ("device", ctypes.c_int32),
        ("requested_bytes_available", ctypes.c_int32),
        ("capacity_reserved_bytes", ctypes.c_uint64),
        ("admission", ctypes.c_int),
    ]


class ScfDiagnostic(ctypes.Structure):
    """Additive query record; existing ResultDescriptor keeps its ABI layout."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("density_rms", ctypes.c_double),
        ("physical_residual_rms", ctypes.c_double),
    ]


class KsIterationDescriptor(ctypes.Structure):
    """Physical iteration; initial +inf/later -1 mark unavailable stage dE."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("iteration", ctypes.c_uint32),
        ("occupation_stabilized", ctypes.c_int32),
        ("nuclear_energy", ctypes.c_double),
        ("one_electron_energy", ctypes.c_double),
        ("hartree_energy", ctypes.c_double),
        ("xc_energy", ctypes.c_double),
        ("energy_change", ctypes.c_double),
        ("density_change_max", ctypes.c_double),
        ("physical_residual_max", ctypes.c_double),
        ("electrons", ctypes.c_double * 2),
    ]


class KsDiagnosticDescriptor(ctypes.Structure):
    """Additive KS summary; legacy result arrays retain their exact stride."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("scf_domain_version", ctypes.c_uint32),
        ("required_ao_order", ctypes.c_uint32),
        ("history_count", ctypes.c_uint32),
        ("initial_density_used", ctypes.c_int32),
        ("occupations", ctypes.c_uint64 * 2),
        ("grid_points", ctypes.c_uint64),
        ("tile_points", ctypes.c_uint64),
        ("fock_builds", ctypes.c_uint64),
        ("electrons", ctypes.c_double * 2),
        ("nuclear_energy", ctypes.c_double),
        ("one_electron_energy", ctypes.c_double),
        ("hartree_energy", ctypes.c_double),
        ("xc_energy", ctypes.c_double),
        ("density_change_max", ctypes.c_double),
        ("physical_residual_max", ctypes.c_double),
    ]


class KsCoulombExchangeWorkDescriptor(ctypes.Structure):
    """Narrow observed target-KS value-provider applications; not precision certification."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("complete", ctypes.c_int32),
        ("coulomb_applications", ctypes.c_uint64),
        ("exchange_applications", ctypes.c_uint64),
    ]


class KsTransportDiagnosticDescriptor(ctypes.Structure):
    """Cumulative measured CUDA KS movement for one prepared owner."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("setup_h2d_bytes", ctypes.c_uint64),
        ("density_h2d_bytes", ctypes.c_uint64),
        ("scalar_d2h_bytes", ctypes.c_uint64),
        ("matrix_d2h_bytes", ctypes.c_uint64),
        ("synchronizations", ctypes.c_uint64),
        ("iterations", ctypes.c_uint64),
        ("occupation_stabilized_proposals", ctypes.c_uint64),
    ]


class PrecisionProvenance(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("policy_version", ctypes.c_uint32),
        ("requested_mode", ctypes.c_int32),
        ("effective_bits", ctypes.c_uint32),
        ("mixed_precision_fock_threshold", ctypes.c_double),
        ("strict_refinement_applied", ctypes.c_int32),
        ("mixed_precision_reserved_error", ctypes.c_double),
        ("refinement_iterations", ctypes.c_int32),
        ("mixed_stage_fock_builds", ctypes.c_uint64),
        ("strict_stage_fock_builds", ctypes.c_uint64),
        ("post_scf_fock_builds", ctypes.c_uint64),
        ("execution_retries", ctypes.c_uint64),
        ("mixed_admission_census", ctypes.c_uint64),
        ("final_residual_audits", ctypes.c_uint64),
        ("skipped_final_fock_builds", ctypes.c_uint64),
        ("operator_work_counters_valid", ctypes.c_uint32),
    ]


class IncrementalDirectJkDiagnostic(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("policy_version", ctypes.c_uint32),
        ("requested", ctypes.c_int32),
        ("active", ctypes.c_int32),
        ("quartet_work_counters_valid", ctypes.c_int32),
        ("anchor_full_builds", ctypes.c_uint64),
        ("delta_builds", ctypes.c_uint64),
        ("periodic_rebuilds", ctypes.c_uint64),
        ("bypass_full_builds", ctypes.c_uint64),
        ("post_scf_full_builds", ctypes.c_uint64),
        ("anchor_updates", ctypes.c_uint64),
        ("max_abs_delta_density", ctypes.c_double),
        ("full_candidate_shell_quartets", ctypes.c_uint64),
        ("full_rejected_shell_quartets", ctypes.c_uint64),
        ("full_admitted_shell_quartets", ctypes.c_uint64),
        ("full_admitted_quartet_tiles", ctypes.c_uint64),
        ("delta_candidate_shell_quartets", ctypes.c_uint64),
        ("delta_rejected_shell_quartets", ctypes.c_uint64),
        ("delta_admitted_shell_quartets", ctypes.c_uint64),
        ("delta_admitted_quartet_tiles", ctypes.c_uint64),
    ]


class PrecisionWorkDetail(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("detail_version", ctypes.c_uint32),
        ("complete", ctypes.c_int32),
        ("operator_inventory_complete", ctypes.c_int32),
        ("event_count", ctypes.c_uint32),
        ("operator_count", ctypes.c_uint32),
        ("conversion_count", ctypes.c_uint64),
        ("fallback_count", ctypes.c_uint64),
        ("owner_id", ctypes.c_uint64),
        ("returned_solve_epoch", ctypes.c_uint64),
        ("returned_state_generation", ctypes.c_uint64),
    ]


class PrecisionWorkEvent(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("kind", ctypes.c_int32),
        ("phase", ctypes.c_int32),
        ("sequence", ctypes.c_uint64),
        ("iteration", ctypes.c_uint32),
        ("owner_id", ctypes.c_uint64),
        ("solve_epoch", ctypes.c_uint64),
        ("state_generation", ctypes.c_uint64),
    ]


class PrecisionOperatorRecord(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("kind", ctypes.c_int32),
        ("storage_dtype", ctypes.c_int32),
        ("compute_dtype", ctypes.c_int32),
        ("accumulation_dtype", ctypes.c_int32),
        ("reduction_dtype", ctypes.c_int32),
        ("arithmetic_mode", ctypes.c_int32),
        ("count", ctypes.c_uint64),
    ]


class BatchInputDescriptor(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("coordinates", ctypes.POINTER(ctypes.c_double)),
        ("coordinate_count", ctypes.c_uint32),
    ]


class D3SystemDescriptor(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("atomic_numbers", ctypes.POINTER(ctypes.c_int32)),
        ("coordinates", ctypes.POINTER(ctypes.c_double)),
        ("atom_count", ctypes.c_uint32),
    ]


class D3BjDescriptor(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("damping", ctypes.c_int32),
        ("s6", ctypes.c_double),
        ("s8", ctypes.c_double),
        ("a1", ctypes.c_double),
        ("a2", ctypes.c_double),
        ("s9", ctypes.c_double),
        ("cn_cutoff", ctypes.c_double),
        ("pair_cutoff", ctypes.c_double),
        ("pair_switch_width", ctypes.c_double),
        ("maximum_bytes", ctypes.c_uint64),
        ("rs6", ctypes.c_double),
        ("rs8", ctypes.c_double),
        ("alp", ctypes.c_double),
        ("atm_cutoff", ctypes.c_double),
        ("atm_switch_width", ctypes.c_double),
    ]


class D3BatchInputDescriptor(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("coordinates", ctypes.POINTER(ctypes.c_double)),
        ("coordinate_count", ctypes.c_uint32),
    ]


class D3BatchItemResultDescriptor(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("status", ctypes.c_int32),
        ("energy", ctypes.c_double),
        ("gradient", ctypes.POINTER(ctypes.c_double)),
        ("gradient_count", ctypes.c_uint32),
        ("executed_backend", ctypes.c_int32),
    ]


class D3RuntimeDiagnostic(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("backend", ctypes.c_int32),
        ("plan_host_bytes", ctypes.c_uint64),
        ("execution_host_bytes", ctypes.c_uint64),
        ("device_bytes", ctypes.c_uint64),
        ("table_bytes", ctypes.c_uint64),
        ("workspace_bytes", ctypes.c_uint64),
        ("maximum_bytes", ctypes.c_uint64),
        ("total_atoms", ctypes.c_uint64),
        ("system_count", ctypes.c_uint32),
        ("maximum_atoms", ctypes.c_uint32),
    ]


class D4SystemDescriptor(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("atomic_numbers", ctypes.POINTER(ctypes.c_int32)),
        ("coordinates", ctypes.POINTER(ctypes.c_double)),
        ("atom_count", ctypes.c_uint32),
        ("total_charge", ctypes.c_double),
    ]


class D4BjEeqDescriptor(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("profile", ctypes.c_int32),
        ("s6", ctypes.c_double),
        ("s8", ctypes.c_double),
        ("s9", ctypes.c_double),
        ("a1", ctypes.c_double),
        ("a2", ctypes.c_double),
        ("ga", ctypes.c_double),
        ("gc", ctypes.c_double),
        ("cn_cutoff", ctypes.c_double),
        ("pair_cutoff", ctypes.c_double),
        ("atm_cutoff", ctypes.c_double),
        ("maximum_bytes", ctypes.c_uint64),
    ]


class D4BatchInputDescriptor(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("coordinates", ctypes.POINTER(ctypes.c_double)),
        ("coordinate_count", ctypes.c_uint32),
    ]


class D4BatchItemResultDescriptor(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("status", ctypes.c_int32),
        ("energy", ctypes.c_double),
        ("two_body_energy", ctypes.c_double),
        ("atm_energy", ctypes.c_double),
        ("gradient", ctypes.POINTER(ctypes.c_double)),
        ("gradient_count", ctypes.c_uint32),
        ("charges", ctypes.POINTER(ctypes.c_double)),
        ("charge_count", ctypes.c_uint32),
        ("executed_backend", ctypes.c_int32),
    ]


class R2SCAN3CBatchItemResultV1(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("status", ctypes.c_int32),
        ("d4_status", ctypes.c_int32),
        ("gcp_status", ctypes.c_int32),
        ("d4_backend", ctypes.c_int32),
        ("gcp_backend", ctypes.c_int32),
        ("reserved", ctypes.c_uint32),
        ("energy", ctypes.c_double),
        ("d4_energy", ctypes.c_double),
        ("d4_two_body_energy", ctypes.c_double),
        ("d4_atm_energy", ctypes.c_double),
        ("gcp_energy", ctypes.c_double),
        ("gradient", ctypes.POINTER(ctypes.c_double)),
        ("gradient_count", ctypes.c_uint64),
        ("d4_gradient", ctypes.POINTER(ctypes.c_double)),
        ("d4_gradient_count", ctypes.c_uint64),
        ("gcp_gradient", ctypes.POINTER(ctypes.c_double)),
        ("gcp_gradient_count", ctypes.c_uint64),
        ("charges", ctypes.POINTER(ctypes.c_double)),
        ("charge_count", ctypes.c_uint64),
    ]


class D4RuntimeDiagnostic(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("backend", ctypes.c_int32),
        ("profile", ctypes.c_int32),
        ("plan_host_bytes", ctypes.c_uint64),
        ("execution_host_bytes", ctypes.c_uint64),
        ("device_bytes", ctypes.c_uint64),
        ("table_bytes", ctypes.c_uint64),
        ("workspace_bytes", ctypes.c_uint64),
        ("maximum_bytes", ctypes.c_uint64),
        ("total_atoms", ctypes.c_uint64),
        ("system_count", ctypes.c_uint32),
        ("maximum_atoms", ctypes.c_uint32),
        ("worker_blocks", ctypes.c_uint32),
        ("workspace_slots", ctypes.c_uint32),
        ("execution_count", ctypes.c_uint64),
        ("unchanged_geometry_replays", ctypes.c_uint64),
        ("changed_geometry_replays", ctypes.c_uint64),
        ("coordinate_h2d_bytes", ctypes.c_uint64),
        ("kernel_launches", ctypes.c_uint64),
        ("atm_enabled", ctypes.c_int32),
    ]


class NonlocalDescriptor(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("variant", ctypes.c_int32),
        ("b", ctypes.c_double),
        ("c", ctypes.c_double),
        ("coefficient", ctypes.c_double),
        ("point_count", ctypes.c_uint32),
        ("tile_points", ctypes.c_uint32),
        ("maximum_bytes", ctypes.c_uint64),
    ]


class NonlocalInputDescriptor(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("coordinates", ctypes.POINTER(ctypes.c_double)),
        ("coordinate_count", ctypes.c_uint32),
        ("weights", ctypes.POINTER(ctypes.c_double)),
        ("weight_count", ctypes.c_uint32),
        ("density", ctypes.POINTER(ctypes.c_double)),
        ("density_count", ctypes.c_uint32),
        ("density_gradient", ctypes.POINTER(ctypes.c_double)),
        ("density_gradient_count", ctypes.c_uint32),
    ]


class NonlocalResultDescriptor(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("energy", ctypes.c_double),
        ("vrho", ctypes.POINTER(ctypes.c_double)),
        ("vrho_count", ctypes.c_uint32),
        ("vsigma", ctypes.POINTER(ctypes.c_double)),
        ("vsigma_count", ctypes.c_uint32),
        ("point_derivative", ctypes.POINTER(ctypes.c_double)),
        ("point_derivative_count", ctypes.c_uint32),
        ("weight_derivative", ctypes.POINTER(ctypes.c_double)),
        ("weight_derivative_count", ctypes.c_uint32),
        ("executed_backend", ctypes.c_int32),
    ]


class NonlocalRuntimeDiagnostic(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("backend", ctypes.c_int32),
        ("workspace_bytes", ctypes.c_uint64),
        ("host_workspace_bytes", ctypes.c_uint64),
        ("device_workspace_bytes", ctypes.c_uint64),
        ("maximum_bytes", ctypes.c_uint64),
        ("pair_evaluations", ctypes.c_uint64),
        ("tiles", ctypes.c_uint64),
        ("point_count", ctypes.c_uint32),
        ("tile_points", ctypes.c_uint32),
    ]


class BatchItemResultDescriptor(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("status", ctypes.c_int32),
        ("energy", ctypes.c_double),
        ("forces", ctypes.POINTER(ctypes.c_double)),
        ("force_count", ctypes.c_uint32),
        ("iterations", ctypes.c_uint32),
        ("energy_change", ctypes.c_double),
        ("density_rms", ctypes.c_double),
        ("converged", ctypes.c_int32),
        ("executed_backend", ctypes.c_int32),
        ("bucket_id", ctypes.c_uint32),
        ("warm_start_used", ctypes.c_int32),
        ("warm_start_fallback", ctypes.c_int32),
    ]


class ShellClassProfileEntry(ctypes.Structure):
    _fields_ = [
        ("shell_quartets", ctypes.c_uint64),
        ("tiles", ctypes.c_uint64),
        ("ao_quartets", ctypes.c_uint64),
        ("primitive_quartets", ctypes.c_uint64),
    ]


class DensityFittingMetricDiagnostic(ctypes.Structure):
    _fields_ = [
        ("bucket_id", ctypes.c_uint32),
        ("system_index", ctypes.c_uint32),
        ("effective_rank", ctypes.c_uint64),
        ("absolute_threshold", ctypes.c_double),
        ("condition_number", ctypes.c_double),
        ("solver_device_workspace_bytes", ctypes.c_uint64),
        ("solver_host_workspace_bytes", ctypes.c_uint64),
        ("device_resident_bytes", ctypes.c_uint64),
        ("peak_device_bytes", ctypes.c_uint64),
        ("host_resident_bytes", ctypes.c_uint64),
        ("peak_host_bytes", ctypes.c_uint64),
        ("auxiliary_tile", ctypes.c_uint64),
        ("streamed", ctypes.c_int32),
    ]


class PppsQueueProfile(ctypes.Structure):
    _fields_ = [
        ("descriptor_slots", ctypes.c_uint64),
        ("non_empty_descriptors", ctypes.c_uint64),
        ("empty_descriptors", ctypes.c_uint64),
        ("tasks", ctypes.c_uint64),
        ("primitive_work", ctypes.c_uint64),
        ("ket_count_min", ctypes.c_uint32),
        ("ket_count_median", ctypes.c_uint32),
        ("ket_count_p90", ctypes.c_uint32),
        ("ket_count_p99", ctypes.c_uint32),
        ("ket_count_max", ctypes.c_uint32),
        (
            "lane_efficiency",
            ctypes.c_double * PPPS_PROFILE_BLOCK_SIZE_COUNT,
        ),
        ("primitive_warp_efficiency", ctypes.c_double),
        (
            "task_tail_imbalance",
            ctypes.c_double * PPPS_PROFILE_BLOCK_SIZE_COUNT,
        ),
        (
            "primitive_tail_imbalance",
            ctypes.c_double * PPPS_PROFILE_BLOCK_SIZE_COUNT,
        ),
        (
            "orientation_tasks",
            ctypes.c_uint64 * PPPS_PROFILE_ORIENTATION_COUNT,
        ),
        (
            "orientation_primitive_work",
            ctypes.c_uint64 * PPPS_PROFILE_ORIENTATION_COUNT,
        ),
        (
            "bra_primitive_tasks",
            ctypes.c_uint64 * PPPS_PROFILE_PRIMITIVE_PAIR_BUCKET_COUNT,
        ),
        (
            "bra_primitive_work",
            ctypes.c_uint64 * PPPS_PROFILE_PRIMITIVE_PAIR_BUCKET_COUNT,
        ),
        (
            "ket_primitive_tasks",
            ctypes.c_uint64 * PPPS_PROFILE_PRIMITIVE_PAIR_BUCKET_COUNT,
        ),
        (
            "ket_primitive_work",
            ctypes.c_uint64 * PPPS_PROFILE_PRIMITIVE_PAIR_BUCKET_COUNT,
        ),
    ]


class EigensolverDiagnostic(ctypes.Structure):
    _fields_ = [
        ("bucket_id", ctypes.c_uint32),
        ("ordinary_family", ctypes.c_int32),
        ("graph_family", ctypes.c_int32),
        ("selection_source", ctypes.c_int32),
        ("matrix_dimension", ctypes.c_uint64),
        ("physical_system_count", ctypes.c_uint64),
        ("solver_batch_count", ctypes.c_uint64),
        ("api_eligible", ctypes.c_int32),
        ("api_reason", ctypes.c_int32),
        ("matrix_batch_product", ctypes.c_uint64),
        ("probe_failure_stage", ctypes.c_int32),
        ("device_workspace_bytes", ctypes.c_uint64),
        ("host_workspace_bytes", ctypes.c_uint64),
        ("available_device_bytes", ctypes.c_uint64),
        ("device_id", ctypes.c_int32),
        ("device_uuid", ctypes.c_uint8 * 16),
        ("device_name", ctypes.c_char * 256),
        ("compute_capability_major", ctypes.c_int32),
        ("compute_capability_minor", ctypes.c_int32),
        ("cuda_runtime_version", ctypes.c_int32),
        ("cuda_driver_version", ctypes.c_int32),
        ("cusolver_version", ctypes.c_int32),
        ("cuda_error", ctypes.c_int32),
        ("cusolver_error", ctypes.c_int32),
        ("ordinary_execution_passed", ctypes.c_int32),
        ("graph_capture_passed", ctypes.c_int32),
        ("host_graph_replay_passed", ctypes.c_int32),
        ("device_tail_replay_passed", ctypes.c_int32),
        ("graph_eligible", ctypes.c_int32),
        ("maximum_eigenvalue_error", ctypes.c_double),
        ("maximum_residual", ctypes.c_double),
        ("maximum_orthogonality_error", ctypes.c_double),
    ]


class InactiveEigensolverProfileEntry(ctypes.Structure):
    _fields_ = [
        ("bucket_id", ctypes.c_uint32),
        ("iteration", ctypes.c_uint32),
        ("family", ctypes.c_int32),
        ("physical_system_count", ctypes.c_uint32),
        ("solver_batch_count", ctypes.c_uint32),
        ("active_physical_count", ctypes.c_uint32),
        ("active_solver_count", ctypes.c_uint32),
        ("solver_elapsed_nanoseconds", ctypes.c_uint64),
        ("inactive_input_nonfinite_count", ctypes.c_uint32),
        ("inactive_submission_nonfinite_count", ctypes.c_uint32),
        ("inactive_info_nonzero_count", ctypes.c_uint32),
        ("inactive_touch_flags", ctypes.c_uint32),
        ("provider_invoked", ctypes.c_int32),
    ]


class ResponseRecycleDescriptor(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("dimension", ctypes.c_uint64),
        ("max_vectors", ctypes.c_uint64),
        ("max_retained_bytes", ctypes.c_uint64),
    ]


class ResponseColumns(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("storage", ctypes.POINTER(ctypes.c_double)),
        ("element_count", ctypes.c_uint64),
        ("rows", ctypes.c_uint64),
        ("columns", ctypes.c_uint64),
        ("origin", ctypes.c_uint64),
        ("row_stride", ctypes.c_int64),
        ("column_stride", ctypes.c_int64),
    ]


class ResponseRecycleCapacity(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("dimension", ctypes.c_uint64),
        ("vector_capacity", ctypes.c_uint64),
        ("retained_capacity_bytes", ctypes.c_uint64),
        ("projection_workspace_bytes", ctypes.c_uint64),
        ("update_workspace_bytes", ctypes.c_uint64),
    ]


class ResponseRecycleState(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("dimension", ctypes.c_uint64),
        ("vector_count", ctypes.c_uint64),
        ("generation", ctypes.c_uint64),
        ("storage_bytes", ctypes.c_uint64),
        ("measured_live_bytes", ctypes.c_uint64),
        ("measured_peak_bytes", ctypes.c_uint64),
        ("allocation_count", ctypes.c_uint64),
    ]


def optional_response_recycle_library() -> ctypes.CDLL | None:
    """Discover an additive CPU protocol, never suppress a selected-library load error."""
    from ._cuda_runtime import ensure_cuda_runtime_for_library

    selected = next((path for path in _candidate_paths() if path.is_file()), None)
    if selected is None:
        return None
    resolved = selected.resolve()
    ensure_cuda_runtime_for_library(resolved)
    library = ctypes.CDLL(str(resolved))
    names = (
        "generativeqc_response_recycle_capacity_v1_get",
        "generativeqc_response_recycle_create_v1",
        "generativeqc_response_recycle_state_v1_get",
        "generativeqc_response_recycle_project_v1",
        "generativeqc_response_recycle_update_v1",
        "generativeqc_response_recycle_copy_v1",
        "generativeqc_response_recycle_destroy",
    )
    if any(not hasattr(library, name) for name in names):
        return None
    library.generativeqc_status_message.argtypes = [ctypes.c_int32]
    library.generativeqc_status_message.restype = ctypes.c_char_p
    handle = ctypes.c_void_p
    count = ctypes.c_uint64
    vector = ctypes.POINTER(ctypes.c_double)
    columns = ctypes.POINTER(ResponseColumns)
    signatures = (
        [
            ctypes.POINTER(ResponseRecycleDescriptor),
            ctypes.POINTER(ResponseRecycleCapacity),
        ],
        [ctypes.POINTER(ResponseRecycleDescriptor), ctypes.POINTER(handle)],
        [handle, ctypes.POINTER(ResponseRecycleState)],
        [handle, count, columns, vector, count, count],
        [handle, count, columns, columns, count, count, count],
        [handle, count, count, count, vector, count],
        [handle],
    )
    for name, arguments in zip(names, signatures, strict=True):
        function = getattr(library, name)
        function.argtypes = arguments
        function.restype = None if name.endswith("destroy") else ctypes.c_int32
    return library


ResponseAction = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_size_t,
)


class ResponseGmresDescriptor(ctypes.Structure):
    """Borrowed synchronous CPU action and bounded shared-GMRES controls."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("dimension", ctypes.c_uint64),
        ("rhs", ctypes.POINTER(ctypes.c_double)),
        ("initial_guess", ctypes.POINTER(ctypes.c_double)),
        ("apply", ResponseAction),
        ("apply_data", ctypes.c_void_p),
        ("precondition", ResponseAction),
        ("precondition_data", ctypes.c_void_p),
        ("rtol", ctypes.c_double),
        ("atol", ctypes.c_double),
        ("restart", ctypes.c_uint64),
        ("max_iterations", ctypes.c_uint64),
        ("max_workspace_bytes", ctypes.c_uint64),
        ("reorthogonalize", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("breakdown_tolerance", ctypes.c_double),
        ("true_residual_every", ctypes.c_uint64),
        ("stagnation_window", ctypes.c_uint64),
        ("stagnation_tolerance", ctypes.c_double),
    ]


class ResponseResultView(ctypes.Structure):
    """Arrays borrow an immutable native result handle, never its input callbacks."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("reason", ctypes.c_int32),
        ("converged", ctypes.c_int32),
        ("dimension", ctypes.c_uint64),
        ("solution", ctypes.POINTER(ctypes.c_double)),
        ("solution_count", ctypes.c_uint64),
        ("history", ctypes.POINTER(ctypes.c_double)),
        ("history_count", ctypes.c_uint64),
        ("basis", ctypes.POINTER(ctypes.c_double)),
        ("basis_columns", ctypes.c_uint64),
        ("residual_norm", ctypes.c_double),
        ("relative_residual", ctypes.c_double),
        ("iterations", ctypes.c_uint64),
        ("restarts", ctypes.c_uint64),
        ("operator_actions", ctypes.c_uint64),
        ("preconditioner_actions", ctypes.c_uint64),
        ("workspace_bytes", ctypes.c_uint64),
        ("measured_workspace_peak_bytes", ctypes.c_uint64),
        ("workspace_allocation_count", ctypes.c_uint64),
        ("orthogonalization_seconds", ctypes.c_double),
        ("operator_seconds", ctypes.c_double),
    ]


ResponseValidate = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
ResponsePublish = ctypes.CFUNCTYPE(
    ctypes.c_int32, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ResponseResultView)
)


class ResponseSequenceDescriptor(ctypes.Structure):
    """Borrowed RHS matrix and synchronous lease/publication callbacks."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("gmres", ResponseGmresDescriptor),
        ("rhs_count", ctypes.c_uint64),
        ("row_stride", ctypes.c_uint64),
        ("column_stride", ctypes.c_uint64),
        ("rhs_element_count", ctypes.c_uint64),
        ("max_numeric_bytes", ctypes.c_uint64),
        ("validate", ResponseValidate),
        ("validate_data", ctypes.c_void_p),
        ("publish", ResponsePublish),
        ("publish_data", ctypes.c_void_p),
    ]


class ResponseSequenceSummary(ctypes.Structure):
    """Planned solver/staging/publication bounds, not full physical endpoint memory."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("workspace_limited", ctypes.c_int32),
        ("published_count", ctypes.c_uint64),
        ("converged_count", ctypes.c_uint64),
        ("operator_actions", ctypes.c_uint64),
        ("preconditioner_actions", ctypes.c_uint64),
        ("peak_workspace_bytes", ctypes.c_uint64),
        ("retained_solution_basis_bytes", ctypes.c_uint64),
        ("staging_peak_bytes", ctypes.c_uint64),
    ]


class ResponseRecycledSequenceDescriptor(ctypes.Structure):
    """Borrowed response matrix plus a native-owned per-RHS recycle schedule."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("gmres", ResponseGmresDescriptor),
        ("rhs", ResponseColumns),
        ("max_numeric_bytes", ctypes.c_uint64),
        ("recycled_vector_counts", ctypes.POINTER(ctypes.c_uint64)),
        ("workspace_bytes", ctypes.POINTER(ctypes.c_uint64)),
        ("recycling_seconds", ctypes.POINTER(ctypes.c_double)),
        ("validate", ResponseValidate),
        ("validate_data", ctypes.c_void_p),
        ("publish", ResponsePublish),
        ("publish_data", ctypes.c_void_p),
    ]


class ResponseRecycledSequenceSummary(ctypes.Structure):
    """Native rank, prefix-admission and recycling diagnostics."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("workspace_limited", ctypes.c_int32),
        ("rank_deficient_rhs", ctypes.c_int32),
        ("published_count", ctypes.c_uint64),
        ("converged_count", ctypes.c_uint64),
        ("operator_actions", ctypes.c_uint64),
        ("preconditioner_actions", ctypes.c_uint64),
        ("rhs_rank", ctypes.c_uint64),
        ("peak_workspace_bytes", ctypes.c_uint64),
        ("retained_solution_basis_bytes", ctypes.c_uint64),
        ("rank_workspace_bytes", ctypes.c_uint64),
        ("staging_peak_bytes", ctypes.c_uint64),
    ]


class ResponseRecycledSequenceDescriptorV2(ctypes.Structure):
    """Borrowed response matrix plus automatic or caller-owned host recycle schedule."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("gmres", ResponseGmresDescriptor),
        ("rhs", ResponseColumns),
        ("max_numeric_bytes", ctypes.c_uint64),
        ("recycle", ctypes.c_void_p),
        ("expected_generation", ctypes.c_uint64),
        ("max_vectors", ctypes.c_uint64),
        ("max_retained_bytes", ctypes.c_uint64),
        ("recycled_vector_counts", ctypes.POINTER(ctypes.c_uint64)),
        ("workspace_bytes", ctypes.POINTER(ctypes.c_uint64)),
        ("recycling_seconds", ctypes.POINTER(ctypes.c_double)),
        ("validate", ResponseValidate),
        ("validate_data", ctypes.c_void_p),
        ("publish", ResponsePublish),
        ("publish_data", ctypes.c_void_p),
    ]


class ResponseRecycledSequenceSummaryV2(ctypes.Structure):
    """Native v2 recycled sequence summary including final recycle generation."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("workspace_limited", ctypes.c_int32),
        ("rank_deficient_rhs", ctypes.c_int32),
        ("published_count", ctypes.c_uint64),
        ("converged_count", ctypes.c_uint64),
        ("operator_actions", ctypes.c_uint64),
        ("preconditioner_actions", ctypes.c_uint64),
        ("rhs_rank", ctypes.c_uint64),
        ("peak_workspace_bytes", ctypes.c_uint64),
        ("retained_solution_basis_bytes", ctypes.c_uint64),
        ("rank_workspace_bytes", ctypes.c_uint64),
        ("staging_peak_bytes", ctypes.c_uint64),
        ("final_recycle_generation", ctypes.c_uint64),
    ]


class ResponseBlockDescriptor(ctypes.Structure):
    """Borrowed response matrix plus native block-Arnoldi controls and callbacks."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("gmres", ResponseGmresDescriptor),
        ("rhs", ResponseColumns),
        ("max_numeric_bytes", ctypes.c_uint64),
        ("validate", ResponseValidate),
        ("validate_data", ctypes.c_void_p),
        ("publish", ResponsePublish),
        ("publish_data", ctypes.c_void_p),
    ]


class ResponseBlockSummary(ctypes.Structure):
    """Native block-Arnoldi multi-RHS summary diagnostics."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("workspace_limited", ctypes.c_int32),
        ("rank_deficient_rhs", ctypes.c_int32),
        ("published_count", ctypes.c_uint64),
        ("converged_count", ctypes.c_uint64),
        ("operator_actions", ctypes.c_uint64),
        ("rhs_rank", ctypes.c_uint64),
        ("peak_workspace_bytes", ctypes.c_uint64),
    ]


@lru_cache(maxsize=8)
def _load_response_library(path: str) -> ctypes.CDLL | None:
    """Bind only the additive CPU response protocol; an older library is explicit compatibility."""
    from ._cuda_runtime import ensure_cuda_runtime_for_library

    ensure_cuda_runtime_for_library(Path(path))
    library = ctypes.CDLL(path)
    names = (
        "generativeqc_response_gmres_workspace_v1",
        "generativeqc_response_solve_v1",
        "generativeqc_response_result_view_v1_get",
        "generativeqc_response_result_destroy",
    )
    if any(not hasattr(library, name) for name in names):
        return None
    library.generativeqc_status_message.argtypes = [ctypes.c_int]
    library.generativeqc_status_message.restype = ctypes.c_char_p
    library.generativeqc_response_gmres_workspace_v1.argtypes = [
        ctypes.POINTER(ResponseGmresDescriptor),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    library.generativeqc_response_gmres_workspace_v1.restype = ctypes.c_int32
    library.generativeqc_response_solve_v1.argtypes = [
        ctypes.POINTER(ResponseGmresDescriptor),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.generativeqc_response_solve_v1.restype = ctypes.c_int32
    library.generativeqc_response_result_view_v1_get.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ResponseResultView),
    ]
    library.generativeqc_response_result_view_v1_get.restype = ctypes.c_int32
    library.generativeqc_response_result_destroy.argtypes = [ctypes.c_void_p]
    library.generativeqc_response_result_destroy.restype = None
    return library


def optional_response_library() -> ctypes.CDLL | None:
    """Discover AOT host GMRES without compiling, selecting a CUDA profile or probing a device.

    Discovery remains live for explicit path overrides. Only absence of an installed
    library/additive protocol permits compatibility, never a load error or solve rejection.
    """
    for candidate in _candidate_paths():
        if candidate.exists():
            return _load_response_library(str(candidate.resolve()))
    return None


def optional_response_sequence_library() -> ctypes.CDLL | None:
    """Bind the additive sequence protocol without changing selected-library failure policy."""
    library = optional_response_library()
    names = (
        "generativeqc_response_sequence_workspace_v1",
        "generativeqc_response_sequence_solve_v1",
    )
    if library is None or any(not hasattr(library, name) for name in names):
        return None
    library.generativeqc_response_sequence_workspace_v1.argtypes = [
        ctypes.POINTER(ResponseSequenceDescriptor),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    library.generativeqc_response_sequence_workspace_v1.restype = ctypes.c_int32
    library.generativeqc_response_sequence_solve_v1.argtypes = [
        ctypes.POINTER(ResponseSequenceDescriptor),
        ctypes.POINTER(ResponseSequenceSummary),
    ]
    library.generativeqc_response_sequence_solve_v1.restype = ctypes.c_int32
    return library


def optional_response_recycled_sequence_library() -> ctypes.CDLL | None:
    """Bind native independent-RHS recycling when its controller ABI is present."""
    library = optional_response_library()
    name = "generativeqc_response_recycled_sequence_solve_v1"
    if library is None or not hasattr(library, name):
        return None
    function = getattr(library, name)
    function.argtypes = [
        ctypes.POINTER(ResponseRecycledSequenceDescriptor),
        ctypes.POINTER(ResponseRecycledSequenceSummary),
    ]
    function.restype = ctypes.c_int32
    return library


def optional_response_recycled_sequence_v2_library() -> ctypes.CDLL | None:
    """Bind native v2 recycled controller supporting caller-owned host recycle handles."""
    library = optional_response_library()
    name = "generativeqc_response_recycled_sequence_solve_v2"
    if library is None or not hasattr(library, name):
        return None
    function = getattr(library, name)
    function.argtypes = [
        ctypes.POINTER(ResponseRecycledSequenceDescriptorV2),
        ctypes.POINTER(ResponseRecycledSequenceSummaryV2),
    ]
    function.restype = ctypes.c_int32
    return library


def optional_response_block_library() -> ctypes.CDLL | None:
    """Bind native block-Arnoldi multi-RHS controller when its ABI is present."""
    library = optional_response_library()
    names = (
        "generativeqc_response_block_workspace_v1",
        "generativeqc_response_block_solve_v1",
    )
    if library is None or any(not hasattr(library, name) for name in names):
        return None
    library.generativeqc_response_block_workspace_v1.argtypes = [
        ctypes.POINTER(ResponseBlockDescriptor),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    library.generativeqc_response_block_workspace_v1.restype = ctypes.c_int32
    library.generativeqc_response_block_solve_v1.argtypes = [
        ctypes.POINTER(ResponseBlockDescriptor),
        ctypes.POINTER(ResponseBlockSummary),
    ]
    library.generativeqc_response_block_solve_v1.restype = ctypes.c_int32
    return library


ORBITAL_STABILITY_CERTIFIED_STABLE = 1
ORBITAL_STABILITY_UNSTABLE = 2
ORBITAL_STABILITY_INCONCLUSIVE_SUBSPACE_LIMIT = 3
ORBITAL_STABILITY_EXPLICIT_ZERO_COUNTS = 1


class OrbitalStabilityOptions(ctypes.Structure):
    """Controls for native Davidson orbital-Hessian stability analysis."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("max_subspace_directions", ctypes.c_uint64),
        ("complete_space_limit", ctypes.c_uint64),
        ("unit_seed_count", ctypes.c_uint64),
        ("dense_seed_count", ctypes.c_uint64),
        ("complement_probe_iterations", ctypes.c_uint64),
        ("tracked_roots", ctypes.c_uint64),
        ("max_davidson_iterations", ctypes.c_uint64),
        ("instability_threshold", ctypes.c_double),
        ("davidson_residual_tolerance", ctypes.c_double),
    ]


class OrbitalStabilityResult(ctypes.Structure):
    """Output summary from native Davidson orbital-Hessian stability analysis."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("status", ctypes.c_int32),
        ("full_space_certified", ctypes.c_int32),
        ("lowest_eigenvalue", ctypes.c_double),
        ("residual_norm", ctypes.c_double),
        ("total_rotation_dim", ctypes.c_uint64),
        ("searched_subspace_dim", ctypes.c_uint64),
        ("hessian_actions", ctypes.c_uint64),
    ]


def bind_orbital_stability_library(
    library: ctypes.CDLL | None = None,
) -> ctypes.CDLL | None:
    """Bind ``generativeqc_orbital_stability_davidson_v1`` if exported by the library."""
    target = optional_response_library() if library is None else library
    name = "generativeqc_orbital_stability_davidson_v1"
    if target is None or not hasattr(target, name):
        return None
    function = getattr(target, name)
    function.argtypes = [
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double),
        ResponseAction,
        ctypes.c_void_p,
        ctypes.POINTER(OrbitalStabilityOptions),
        ctypes.POINTER(OrbitalStabilityResult),
        ctypes.POINTER(ctypes.c_double),
    ]
    function.restype = ctypes.c_int32
    return target


def _installed_package_library() -> Path | None:
    """Return the native library bundled beside the installed Python package."""
    candidates: list[Path] = []
    for runtime_dir in (
        PACKAGE_DIR / "lib",
        PACKAGE_DIR / "lib64",
        PACKAGE_DIR / "bin",
    ):
        candidates.extend(sorted(runtime_dir.glob("libgenerativeqc.so*")))
        candidates.extend(sorted(runtime_dir.glob("libgenerativeqc.dylib*")))
        candidates.extend(sorted(runtime_dir.glob("generativeqc.dll")))
    return candidates[0] if candidates else None


def _candidate_paths() -> typing.Iterator[Path]:
    """Discover lower-priority locations only when earlier candidates are absent.

    Recreate this iterator for each load so overrides and installed libraries
    remain live inputs. A usable explicit path needs no wheel-directory scan.
    """
    if configured := os.environ.get("GENERATIVEQC_LIBRARY"):
        yield Path(configured)
    if bundled := _installed_package_library():
        yield bundled
    root = Path(__file__).resolve().parents[2]
    yield root / "build" / "libgenerativeqc.so"
    yield root / "build" / "libgenerativeqc.dylib"
    yield root / "build" / "generativeqc.dll"
    yield root / "build" / "Release" / "generativeqc.dll"


_WINDOWS_DLL_DIRECTORIES: dict[Path, typing.Any] = {}


def _register_windows_dll_directory(library_path: Path) -> None:
    """Register sibling binary directories once so Windows loads bundled OpenBLAS DLLs."""
    if os.name != "nt":
        return
    add_dll_directory = getattr(os, "add_dll_directory", None)
    if add_dll_directory is None:
        return
    directory = library_path.resolve().parent
    if directory.is_dir() and directory not in _WINDOWS_DLL_DIRECTORIES:
        _WINDOWS_DLL_DIRECTORIES[directory] = add_dll_directory(str(directory))


def load_library(*, device: str | None = None, device_id: int = 0) -> ctypes.CDLL:
    """Load the native ABI, optionally resolving a validated local CUDA build.

    Capability queries and CPU calculators never probe a GPU or consult a
    local CUDA profile. GENERATIVEQC_PROFILE=off keeps the baseline for tuning A/Bs.
    When ``device == "cuda"`` is requested on a CPU-only PyPI installation and
    ``GENERATIVEQC_LIBRARY`` is unset, transparently resolves a verified
    single-architecture CUDA backend via ``generativeqc.cuda_backend``.
    """
    selected_path: Path | None = None
    for candidate in _candidate_paths():
        if candidate.exists():
            selected_path = candidate
            break
    if selected_path is None:
        raise RuntimeError(
            "GENERATIVEQC native library was not found; set GENERATIVEQC_LIBRARY, install a native wheel, or build in ./build"
        )

    if device == "cuda" and not os.environ.get("GENERATIVEQC_LIBRARY"):
        from .cuda_backend import resolve_cuda_library_path

        resolved_cuda = resolve_cuda_library_path(selected_path, device_id=device_id)
        if resolved_cuda is not None:
            selected_path = resolved_cuda

    _register_windows_dll_directory(selected_path)
    from ._cuda_runtime import ensure_cuda_runtime_for_library

    ensure_cuda_runtime_for_library(selected_path)
    library = ctypes.CDLL(str(selected_path))

    if device == "cuda":
        from .profiles import select_library

        library, diagnostics = select_library(library, device_id)
        library._generativeqc_profile_diagnostics = diagnostics

    void_pp = ctypes.POINTER(ctypes.c_void_p)
    library.generativeqc_get_abi_version.restype = ctypes.c_uint32
    library.generativeqc_get_source_identity.argtypes = []
    library.generativeqc_get_source_identity.restype = ctypes.c_char_p
    library.generativeqc_status_message.argtypes = [ctypes.c_int]
    library.generativeqc_status_message.restype = ctypes.c_char_p
    library.generativeqc_method_available.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
    ]
    library.generativeqc_method_available.restype = ctypes.c_int
    library.generativeqc_method_get_capabilities.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(MethodCapabilitiesDescriptor),
    ]
    library.generativeqc_method_get_capabilities.restype = ctypes.c_int
    library.generativeqc_context_create.argtypes = [
        ctypes.POINTER(ContextDescriptor),
        void_pp,
    ]
    library.generativeqc_context_create.restype = ctypes.c_int
    library.generativeqc_context_destroy.argtypes = [ctypes.c_void_p]
    library.generativeqc_system_create.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(SystemDescriptor),
        void_pp,
    ]
    library.generativeqc_system_create.restype = ctypes.c_int
    if hasattr(library, "generativeqc_bundled_basis_catalog_sha256"):
        library.generativeqc_bundled_basis_catalog_sha256.argtypes = []
        library.generativeqc_bundled_basis_catalog_sha256.restype = ctypes.c_char_p
    if hasattr(library, "generativeqc_system_create_basis_template_v1"):
        library.generativeqc_system_create_basis_template_v1.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(SystemDescriptor),
            ctypes.POINTER(BasisTemplateDescriptor),
            void_pp,
        ]
        library.generativeqc_system_create_basis_template_v1.restype = ctypes.c_int
    if hasattr(library, "generativeqc_system_create_basis_template_auxiliary_v1"):
        library.generativeqc_system_create_basis_template_auxiliary_v1.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(SystemDescriptor),
            ctypes.POINTER(BasisTemplateDescriptor),
            ctypes.c_uint32,
            void_pp,
        ]
        library.generativeqc_system_create_basis_template_auxiliary_v1.restype = (
            ctypes.c_int
        )
    if hasattr(library, "generativeqc_system_create_periodic_v1"):
        library.generativeqc_system_create_periodic_v1.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PeriodicSystemDescriptorV1),
            void_pp,
        ]
        library.generativeqc_system_create_periodic_v1.restype = ctypes.c_int
    if hasattr(library, "generativeqc_system_set_periodic_kpoints_v1"):
        library.generativeqc_system_set_periodic_kpoints_v1.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint32,
        ]
        library.generativeqc_system_set_periodic_kpoints_v1.restype = ctypes.c_int
    if hasattr(library, "generativeqc_system_set_periodic_smearing_v1"):
        library.generativeqc_system_set_periodic_smearing_v1.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_double,
        ]
        library.generativeqc_system_set_periodic_smearing_v1.restype = ctypes.c_int
    for name in (
        "generativeqc_correlation_auxiliary_system_create_v1",
        "generativeqc_ks_auxiliary_system_create_v1",
        "generativeqc_scf_auxiliary_system_create_v1",
    ):
        create_auxiliary = getattr(library, name, None)
        if create_auxiliary is None:
            continue
        create_auxiliary.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(SystemDescriptor),
            void_pp,
        ]
        create_auxiliary.restype = ctypes.c_int
    library.generativeqc_system_create_ecp.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(SystemDescriptor),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(EcpTermDescriptor),
        ctypes.c_size_t,
        void_pp,
    ]
    library.generativeqc_system_create_ecp.restype = ctypes.c_int
    library.generativeqc_system_ecp_integrals.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_size_t,
    ]
    library.generativeqc_system_ecp_integrals.restype = ctypes.c_int
    library.generativeqc_system_destroy.argtypes = [ctypes.c_void_p]
    library.generativeqc_system_cross_overlap_cpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_size_t,
    ]
    library.generativeqc_system_cross_overlap_cpu.restype = ctypes.c_int
    library.generativeqc_batch_get_last_fock_builds.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    library.generativeqc_batch_get_last_fock_builds.restype = ctypes.c_int
    for name, arguments in (
        ("generativeqc_calculation_get_precision_provenance", [ctypes.c_void_p]),
        (
            "generativeqc_batch_get_precision_provenance",
            [ctypes.c_void_p, ctypes.c_uint32],
        ),
    ):
        getter = getattr(library, name)
        getter.argtypes = [*arguments, ctypes.POINTER(PrecisionProvenance)]
        getter.restype = ctypes.c_int
    for name, arguments in (
        (
            "generativeqc_calculation_get_incremental_direct_jk_diagnostic",
            [ctypes.c_void_p],
        ),
        (
            "generativeqc_batch_get_incremental_direct_jk_diagnostic",
            [ctypes.c_void_p, ctypes.c_uint32],
        ),
    ):
        getter = getattr(library, name, None)
        if getter is not None:
            getter.argtypes = [
                *arguments,
                ctypes.POINTER(IncrementalDirectJkDiagnostic),
            ]
            getter.restype = ctypes.c_int
    for name, arguments in (
        ("generativeqc_calculation_get_precision_work", [ctypes.c_void_p]),
        ("generativeqc_batch_get_precision_work", [ctypes.c_void_p, ctypes.c_uint32]),
    ):
        getter = getattr(library, name, None)
        if getter is None:
            continue  # Older libraries keep their unchanged aggregate ABI.
        getter.argtypes = [
            *arguments,
            ctypes.c_uint32,
            ctypes.POINTER(PrecisionWorkDetail),
            ctypes.POINTER(PrecisionWorkEvent),
            ctypes.c_uint32,
            ctypes.POINTER(PrecisionOperatorRecord),
            ctypes.c_uint32,
        ]
        getter.restype = ctypes.c_int
    for name, arguments in (
        ("generativeqc_calculation_gradient_precision_v1", [ctypes.c_void_p]),
        ("generativeqc_calculation_gradient_precision_v2", [ctypes.c_void_p]),
        ("generativeqc_calculation_gradient_precision_v3", [ctypes.c_void_p]),
        (
            "generativeqc_batch_gradient_precision_v1",
            [ctypes.c_void_p, ctypes.c_uint32],
        ),
        (
            "generativeqc_batch_gradient_precision_v2",
            [ctypes.c_void_p, ctypes.c_uint32],
        ),
        (
            "generativeqc_batch_gradient_precision_v3",
            [ctypes.c_void_p, ctypes.c_uint32],
        ),
    ):
        getter = getattr(library, name, None)
        if getter is not None:
            getter.argtypes = [
                *arguments,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_size_t,
            ]
            getter.restype = ctypes.c_int
    library.generativeqc_calculation_prepare.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(MethodDescriptor),
        void_pp,
    ]
    library.generativeqc_calculation_prepare.restype = ctypes.c_int
    library.generativeqc_calculation_destroy.argtypes = [ctypes.c_void_p]
    library.generativeqc_calculation_execute.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ResultDescriptor),
    ]
    library.generativeqc_calculation_execute.restype = ctypes.c_int
    if hasattr(library, "generativeqc_calculation_execute_periodic_v1"):
        library.generativeqc_calculation_execute_periodic_v1.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ResultDescriptor),
            ctypes.POINTER(PeriodicStressV1),
        ]
        library.generativeqc_calculation_execute_periodic_v1.restype = ctypes.c_int
    if hasattr(library, "generativeqc_calculation_execute_components_v1"):
        library.generativeqc_calculation_execute_components_v1.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ResultDescriptor),
            ctypes.POINTER(ResultDescriptor),
            ctypes.POINTER(ResultDescriptor),
        ]
        library.generativeqc_calculation_execute_components_v1.restype = ctypes.c_int
        library.generativeqc_calculation_get_mp2_component_diagnostic_v1.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(CorrelationDiagnostic),
        ]
        library.generativeqc_calculation_get_mp2_component_diagnostic_v1.restype = (
            ctypes.c_int
        )
    library.generativeqc_calculation_get_scf_diagnostic.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ScfDiagnostic),
    ]
    library.generativeqc_calculation_get_scf_diagnostic.restype = ctypes.c_int
    library.generativeqc_batch_get_scf_diagnostic.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ScfDiagnostic),
    ]
    library.generativeqc_batch_get_scf_diagnostic.restype = ctypes.c_int
    if hasattr(library, "generativeqc_calculation_get_spin_squared_v1"):
        library.generativeqc_calculation_get_spin_squared_v1.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
        ]
        library.generativeqc_calculation_get_spin_squared_v1.restype = ctypes.c_int
    if hasattr(library, "generativeqc_batch_get_spin_squared_v1"):
        library.generativeqc_batch_get_spin_squared_v1.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_double),
        ]
        library.generativeqc_batch_get_spin_squared_v1.restype = ctypes.c_int
    if hasattr(
        library, "generativeqc_calculation_get_gfn2_periodic_energy_diagnostic_v1"
    ):
        library.generativeqc_calculation_get_gfn2_periodic_energy_diagnostic_v1.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(Gfn2PeriodicEnergyDiagnosticV1),
        ]
        library.generativeqc_calculation_get_gfn2_periodic_energy_diagnostic_v1.restype = ctypes.c_int
    if hasattr(
        library, "generativeqc_calculation_get_periodic_occupation_diagnostic_v1"
    ):
        library.generativeqc_calculation_get_periodic_occupation_diagnostic_v1.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PeriodicOccupationDiagnosticV1),
        ]
        library.generativeqc_calculation_get_periodic_occupation_diagnostic_v1.restype = ctypes.c_int
    if hasattr(library, "generativeqc_calculation_eval_periodic_bands_v1"):
        library.generativeqc_calculation_eval_periodic_bands_v1.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint32,
            ctypes.POINTER(PeriodicBandOutputV1),
        ]
        library.generativeqc_calculation_eval_periodic_bands_v1.restype = ctypes.c_int
    if hasattr(library, "generativeqc_calculation_periodic_cpks_hvp_v1"):
        library.generativeqc_calculation_periodic_cpks_hvp_v1.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
            ctypes.c_double,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_double),
        ]
        library.generativeqc_calculation_periodic_cpks_hvp_v1.restype = ctypes.c_int
    if hasattr(library, "generativeqc_calculation_periodic_dfpt_qpoint_v2"):
        library.generativeqc_calculation_periodic_dfpt_qpoint_v2.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        library.generativeqc_calculation_periodic_dfpt_qpoint_v2.restype = ctypes.c_int
    if hasattr(library, "generativeqc_batch_get_gfn2_periodic_energy_diagnostic_v1"):
        library.generativeqc_batch_get_gfn2_periodic_energy_diagnostic_v1.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(Gfn2PeriodicEnergyDiagnosticV1),
        ]
        library.generativeqc_batch_get_gfn2_periodic_energy_diagnostic_v1.restype = (
            ctypes.c_int
        )
    library.generativeqc_batch_prepare.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_uint32,
        ctypes.POINTER(MethodDescriptor),
        ctypes.c_uint32,
        void_pp,
    ]
    library.generativeqc_batch_prepare.restype = ctypes.c_int
    for kind in ("batch", "calculation"):
        resource_prepare = getattr(
            library, f"generativeqc_{kind}_prepare_with_device_resources", None
        )
        if resource_prepare is not None:
            ordinary_prepare = getattr(library, f"generativeqc_{kind}_prepare")
            resource_prepare.argtypes = [
                *ordinary_prepare.argtypes[:-1],
                ctypes.c_void_p,
                void_pp,
            ]
            resource_prepare.restype = ctypes.c_int
        resource_get = getattr(
            library, f"generativeqc_{kind}_get_device_resources", None
        )
        if resource_get is not None:
            resource_get.argtypes = [ctypes.c_void_p, void_pp]
            resource_get.restype = ctypes.c_int
    resource_read = getattr(library, "generativeqc_device_resources_read", None)
    if resource_read is not None:
        resource_read.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(DeviceResourceDiagnostic),
        ]
        resource_read.restype = ctypes.c_int
    resource_create = getattr(library, "generativeqc_device_resources_create", None)
    if resource_create is not None:
        resource_create.argtypes = [ctypes.POINTER(DeviceResourceDescriptor), void_pp]
        resource_create.restype = ctypes.c_int
    resource_destroy = getattr(library, "generativeqc_device_resources_destroy", None)
    if resource_destroy is not None:
        resource_destroy.argtypes = [ctypes.c_void_p]
        resource_destroy.restype = None
    library.generativeqc_batch_destroy.argtypes = [ctypes.c_void_p]
    library.generativeqc_batch_get_system_count.argtypes = [ctypes.c_void_p]
    library.generativeqc_batch_get_system_count.restype = ctypes.c_uint32
    library.generativeqc_batch_get_item_failure_detail_v1.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_char),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    library.generativeqc_batch_get_item_failure_detail_v1.restype = ctypes.c_int
    library.generativeqc_batch_get_last_shell_class_profile.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ShellClassProfileEntry),
        ctypes.c_uint32,
    ]
    library.generativeqc_batch_get_last_shell_class_profile.restype = ctypes.c_int
    library.generativeqc_batch_get_last_ppps_queue_profile.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(PppsQueueProfile),
    ]
    library.generativeqc_batch_get_last_ppps_queue_profile.restype = ctypes.c_int
    for name, prefix in (
        ("generativeqc_calculation_get_ks_diagnostic", [ctypes.c_void_p]),
        ("generativeqc_batch_get_ks_diagnostic", [ctypes.c_void_p, ctypes.c_uint32]),
    ):
        ks_query = getattr(library, name)
        ks_query.argtypes = [
            *prefix,
            ctypes.POINTER(KsDiagnosticDescriptor),
            ctypes.POINTER(KsIterationDescriptor),
            ctypes.c_uint32,
        ]
        ks_query.restype = ctypes.c_int
    for name, prefix in (
        ("generativeqc_calculation_get_ks_coulomb_exchange_work_v1", [ctypes.c_void_p]),
        (
            "generativeqc_batch_get_ks_coulomb_exchange_work_v1",
            [ctypes.c_void_p, ctypes.c_uint32],
        ),
    ):
        work_query = getattr(library, name, None)
        if work_query is not None:
            work_query.argtypes = [
                *prefix,
                ctypes.POINTER(KsCoulombExchangeWorkDescriptor),
            ]
            work_query.restype = ctypes.c_int
    for kind, prefix in (
        ("calculation", [ctypes.c_void_p]),
        ("batch", [ctypes.c_void_p, ctypes.c_uint32]),
    ):
        route_query = getattr(
            library,
            f"generativeqc_internal_{kind}_get_ks_range_exchange_route_v1",
            None,
        )
        if route_query is not None:
            route_query.argtypes = [*prefix, ctypes.POINTER(ctypes.c_uint32)]
            route_query.restype = ctypes.c_int
        selection_query = getattr(
            library,
            f"generativeqc_internal_{kind}_get_ks_execution_selection_v1",
            None,
        )
        if selection_query is not None:
            selection_query.argtypes = [
                *prefix,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_size_t,
            ]
            selection_query.restype = ctypes.c_int
    for name in (
        "generativeqc_internal_batch_get_nonlocal_work_v1",
        "generativeqc_internal_batch_get_nonlocal_history_scopes_v1",
    ):
        nonlocal_query = getattr(library, name, None)
        if nonlocal_query is not None:
            nonlocal_query.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_size_t,
            ]
            nonlocal_query.restype = ctypes.c_int
    for name, prefix in (
        ("generativeqc_calculation_get_ks_transport_diagnostic", [ctypes.c_void_p]),
        (
            "generativeqc_batch_get_ks_transport_diagnostic",
            [ctypes.c_void_p, ctypes.c_uint32],
        ),
    ):
        transport_query = getattr(library, name)
        transport_query.argtypes = [
            *prefix,
            ctypes.POINTER(KsTransportDiagnosticDescriptor),
        ]
        transport_query.restype = ctypes.c_int

    library.generativeqc_batch_get_last_eigensolver_diagnostics.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(EigensolverDiagnostic),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    library.generativeqc_batch_get_last_eigensolver_diagnostics.restype = ctypes.c_int
    library.generativeqc_batch_get_last_density_fitting_metric_diagnostics.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(DensityFittingMetricDiagnostic),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    library.generativeqc_batch_get_last_density_fitting_metric_diagnostics.restype = (
        ctypes.c_int
    )
    library.generativeqc_batch_get_last_inactive_eigensolver_profile.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(InactiveEigensolverProfileEntry),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    library.generativeqc_batch_get_last_inactive_eigensolver_profile.restype = (
        ctypes.c_int
    )
    library.generativeqc_context_get_last_detail.argtypes = [ctypes.c_void_p]
    library.generativeqc_context_get_last_detail.restype = ctypes.c_char_p
    for name, prefix in (
        ("generativeqc_calculation_get_correlation_diagnostic", [ctypes.c_void_p]),
        (
            "generativeqc_batch_get_correlation_diagnostic",
            [ctypes.c_void_p, ctypes.c_uint32],
        ),
    ):
        correlation_diagnostic = getattr(library, name)
        correlation_diagnostic.argtypes = [
            *prefix,
            ctypes.POINTER(CorrelationDiagnostic),
        ]
        correlation_diagnostic.restype = ctypes.c_int
    for name, prefix in (
        ("generativeqc_calculation_get_cc_performance_diagnostic", [ctypes.c_void_p]),
        (
            "generativeqc_batch_get_cc_performance_diagnostic",
            [ctypes.c_void_p, ctypes.c_uint32],
        ),
    ):
        performance_diagnostic = getattr(library, name)
        performance_diagnostic.argtypes = [
            *prefix,
            ctypes.POINTER(CcPerformanceDiagnostic),
        ]
        performance_diagnostic.restype = ctypes.c_int
    for name, prefix in (
        ("generativeqc_calculation_get_cc_t1_diagnostic_v1", [ctypes.c_void_p]),
        (
            "generativeqc_batch_get_cc_t1_diagnostic_v1",
            [ctypes.c_void_p, ctypes.c_uint32],
        ),
    ):
        t1_diagnostic = getattr(library, name, None)
        if t1_diagnostic is not None:
            t1_diagnostic.argtypes = [
                *prefix,
                ctypes.POINTER(CcT1Diagnostic),
            ]
            t1_diagnostic.restype = ctypes.c_int
    library.generativeqc_batch_get_hf_warm_state.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(HfWarmState),
    ]
    library.generativeqc_batch_get_hf_warm_state.restype = ctypes.c_int
    library.generativeqc_batch_restore_hf_warm_states.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(HfWarmState),
        ctypes.c_uint32,
    ]
    library.generativeqc_batch_restore_hf_warm_states.restype = ctypes.c_int
    library.generativeqc_batch_clear_warm_starts.argtypes = [ctypes.c_void_p]
    library.generativeqc_batch_clear_warm_starts.restype = ctypes.c_int
    library.generativeqc_batch_set_warm_start_updates.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    library.generativeqc_batch_set_warm_start_updates.restype = ctypes.c_int
    library.generativeqc_batch_execute.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(BatchInputDescriptor),
        ctypes.c_uint32,
        ctypes.POINTER(BatchItemResultDescriptor),
        ctypes.c_uint32,
    ]
    library.generativeqc_batch_execute.restype = ctypes.c_int
    if hasattr(library, "generativeqc_batch_execute_periodic_v1"):
        library.generativeqc_batch_execute_periodic_v1.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(BatchInputDescriptor),
            ctypes.c_uint32,
            ctypes.POINTER(BatchItemResultDescriptor),
            ctypes.c_uint32,
            ctypes.POINTER(PeriodicStressV1),
            ctypes.c_uint32,
        ]
        library.generativeqc_batch_execute_periodic_v1.restype = ctypes.c_int
    selected_forces = getattr(
        library, "generativeqc_ks_batch_execute_selected_forces_v1", None
    )
    if selected_forces is not None:
        selected_forces.argtypes = library.generativeqc_batch_execute.argtypes
        selected_forces.restype = ctypes.c_int
    hessian_reference = getattr(
        library, "generativeqc_ks_batch_execute_hessian_reference_v1", None
    )
    if hessian_reference is not None:
        hessian_reference.argtypes = library.generativeqc_batch_execute.argtypes
        hessian_reference.restype = ctypes.c_int
    d3_prepare = getattr(library, "generativeqc_d3_batch_prepare", None)
    if d3_prepare is not None:
        library.generativeqc_d3_table_sha256.argtypes = []
        library.generativeqc_d3_table_sha256.restype = ctypes.c_char_p
        library.generativeqc_d3_radii_sha256.argtypes = []
        library.generativeqc_d3_radii_sha256.restype = ctypes.c_char_p
        library.generativeqc_d3_provider_identity.argtypes = []
        library.generativeqc_d3_provider_identity.restype = ctypes.c_char_p
        library.generativeqc_d3_scheduler_identity.argtypes = []
        library.generativeqc_d3_scheduler_identity.restype = ctypes.c_char_p
        library.generativeqc_d3_batch_variant_identity.argtypes = [ctypes.c_void_p]
        library.generativeqc_d3_batch_variant_identity.restype = ctypes.c_char_p
        d3_prepare.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(D3SystemDescriptor),
            ctypes.c_uint32,
            ctypes.POINTER(D3BjDescriptor),
            void_pp,
        ]
        d3_prepare.restype = ctypes.c_int
        library.generativeqc_d3_batch_destroy.argtypes = [ctypes.c_void_p]
        library.generativeqc_d3_batch_destroy.restype = None
        library.generativeqc_d3_batch_get_diagnostic.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(D3RuntimeDiagnostic),
        ]
        library.generativeqc_d3_batch_get_diagnostic.restype = ctypes.c_int
        library.generativeqc_d3_batch_execute.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(D3BatchInputDescriptor),
            ctypes.c_uint32,
            ctypes.POINTER(D3BatchItemResultDescriptor),
            ctypes.c_uint32,
        ]
        library.generativeqc_d3_batch_execute.restype = ctypes.c_int
    d3_hvp = getattr(library, "generativeqc_d3_bj_hvp_v1", None)
    if d3_hvp is not None:
        library.generativeqc_d3_bj_hvp_workspace_bytes_v1.argtypes = [ctypes.c_uint32]
        library.generativeqc_d3_bj_hvp_workspace_bytes_v1.restype = ctypes.c_uint64
        d3_hvp.argtypes = [
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint32,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint64),
        ]
        d3_hvp.restype = ctypes.c_int
    gcp_evaluate = getattr(library, "generativeqc_r2scan3c_gcp_evaluate", None)
    if gcp_evaluate is not None:
        library.generativeqc_r2scan3c_gcp_provider_identity.argtypes = []
        library.generativeqc_r2scan3c_gcp_provider_identity.restype = ctypes.c_char_p
        gcp_evaluate.argtypes = [
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint32,
        ]
        gcp_evaluate.restype = ctypes.c_int
    gcp_hvp = getattr(library, "generativeqc_r2scan3c_gcp_hvp_v1", None)
    if gcp_hvp is not None:
        gcp_hvp.argtypes = [
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint32,
        ]
        gcp_hvp.restype = ctypes.c_int
    d4_hvp = getattr(library, "generativeqc_d4_bj_eeq_hvp_v1", None)
    if d4_hvp is not None:
        library.generativeqc_d4_bj_eeq_hvp_workspace_bytes_v1.argtypes = [
            ctypes.c_uint32
        ]
        library.generativeqc_d4_bj_eeq_hvp_workspace_bytes_v1.restype = ctypes.c_uint64
        d4_hvp.argtypes = [
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint32,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint64),
        ]
        d4_hvp.restype = ctypes.c_int
    d4_prepare = getattr(library, "generativeqc_d4_batch_prepare", None)
    if d4_prepare is not None:
        library.generativeqc_d4_table_sha256.argtypes = []
        library.generativeqc_d4_table_sha256.restype = ctypes.c_char_p
        library.generativeqc_d4_charge_parameter_sha256.argtypes = []
        library.generativeqc_d4_charge_parameter_sha256.restype = ctypes.c_char_p
        library.generativeqc_d4_derivative_identity.argtypes = []
        library.generativeqc_d4_derivative_identity.restype = ctypes.c_char_p
        library.generativeqc_d4_provider_identity.argtypes = []
        library.generativeqc_d4_provider_identity.restype = ctypes.c_char_p
        library.generativeqc_d4_scheduler_identity.argtypes = []
        library.generativeqc_d4_scheduler_identity.restype = ctypes.c_char_p
        d4_prepare.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(D4SystemDescriptor),
            ctypes.c_uint32,
            ctypes.POINTER(D4BjEeqDescriptor),
            void_pp,
        ]
        d4_prepare.restype = ctypes.c_int
        library.generativeqc_d4_batch_destroy.argtypes = [ctypes.c_void_p]
        library.generativeqc_d4_batch_destroy.restype = None
        library.generativeqc_d4_batch_get_diagnostic.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(D4RuntimeDiagnostic),
        ]
        library.generativeqc_d4_batch_get_diagnostic.restype = ctypes.c_int
        library.generativeqc_d4_batch_execute.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(D4BatchInputDescriptor),
            ctypes.c_uint32,
            ctypes.POINTER(D4BatchItemResultDescriptor),
            ctypes.c_uint32,
        ]
        library.generativeqc_d4_batch_execute.restype = ctypes.c_int
    r2scan3c_batch_execute = getattr(
        library, "generativeqc_r2scan3c_correction_batch_execute_v1", None
    )
    if r2scan3c_batch_execute is not None:
        r2scan3c_batch_execute.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(D4BatchInputDescriptor),
            ctypes.c_uint32,
            ctypes.POINTER(R2SCAN3CBatchItemResultV1),
            ctypes.c_uint32,
        ]
        r2scan3c_batch_execute.restype = ctypes.c_int
    nonlocal_prepare = getattr(library, "generativeqc_nonlocal_plan_prepare", None)
    if nonlocal_prepare is not None:
        nonlocal_prepare.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(NonlocalDescriptor),
            void_pp,
        ]
        nonlocal_prepare.restype = ctypes.c_int
        library.generativeqc_nonlocal_plan_destroy.argtypes = [ctypes.c_void_p]
        library.generativeqc_nonlocal_plan_destroy.restype = None
        library.generativeqc_nonlocal_plan_get_diagnostic.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(NonlocalRuntimeDiagnostic),
        ]
        library.generativeqc_nonlocal_plan_get_diagnostic.restype = ctypes.c_int
        library.generativeqc_nonlocal_plan_execute.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(NonlocalInputDescriptor),
            ctypes.POINTER(NonlocalResultDescriptor),
        ]
        library.generativeqc_nonlocal_plan_execute.restype = ctypes.c_int
    if library.generativeqc_get_abi_version() != ABI_VERSION:
        raise RuntimeError("GENERATIVEQC Python/native ABI version mismatch")
    return library


def check(library: ctypes.CDLL, status: int, *, context: typing.Any = None) -> None:
    if status != STATUS_SUCCESS:
        message = library.generativeqc_status_message(status).decode("utf-8")
        if context is not None:
            detail = library.generativeqc_context_get_last_detail(context)
            if detail:
                message = detail.decode("utf-8")
        if status == STATUS_NOT_IMPLEMENTED:
            raise NotImplementedError(f"GENERATIVEQC error {status}: {message}")
        raise RuntimeError(f"GENERATIVEQC error {status}: {message}")
