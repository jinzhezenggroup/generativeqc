"""Enforce the dependency direction of shared native SCF modules."""

from __future__ import annotations

import argparse
import json
import re
import typing
from pathlib import Path

# These are implementation boundaries, independent of #231's scientific CUDA
# ownership inventory. A reference oracle must not acquire a method driver or
# generated backend dependency merely because a future consumer needs it.
ALLOWED = {
    "reference": ("scf/reference/",),
    "initial_guess": ("scf/reference/", "scf/initial_guess/", "core/", "integrals/"),
    "gradient": ("scf/gradient/", "scf/reference/", "integrals/", "core/"),
    "solver": (
        "solver/",
        "scf/solver/",
        "scf/gradient/",
        "scf/reference/",
        "scf/initial_guess/",
        "scf/types.hpp",
        "scf/proposals.hpp",
        "scf/fock_prepared.hpp",
        "scf/fock_build.hpp",
        "scf/density_factor.hpp",
        # The checked CPU target adapter owns only shared dense algebra. The
        # independent reference/initial-guess layers retain their old boundary.
        "tensor/cpu_linalg.hpp",
        "core/",
        "integrals/",
        "runtime/",
    ),
}
# The native atomic Hückel provider is production preparation, not an oracle.
# Keep its exact-Fock/DIIS/scalar-eigen ownership specific to this file; MINAO
# projection and all reference modules retain their narrower dependency rules.
SOURCE_EXACT_ALLOWED = {
    # Private generated-dispatch declarations expose no recurrence or owner state.
    "scf/cuda_rhf.cpp": (
        "scf/shared_rys_weighted_z.hpp",
        "scf/rhf_block_convergence_policy.hpp",
        # Resolve immutable owner facts before sharing admission with both
        # convergence consumers; this leaf exposes no solver/provider state.
        "scf/convergence_limits.hpp",
    ),
    # Optional DIIS counters share CUDA-free size/enablement/readback metadata.
    # This header has no solver, provider or mutable device-owner dependency.
    "scf/cuda/arena.cpp": ("scf/diis_work.hpp",),
    "scf/cuda/rhf_bucket_internal.hpp": ("scf/diis_work.hpp",),
    # Share scalar convergence limits without importing host solver ownership.
    "scf/cuda/scf_convergence_policy.cuh": ("scf/convergence_limits.hpp",),
    "scf/cuda/direct_md_j.hpp": ("scf/cuda/md_j_engine_contract.hpp",),
    "scf/cuda/direct_md_j.cu": ("scf/cuda/md_j_engine.cuh",),
    # The host tier shares the lease's scalar bucket fitter, without importing
    # a consumer, mutable source lease, or method-specific execution owner.
    # Source preparation also borrows an admitted FP64 vector equation; its
    # narrow Tensor provider owns BLAS lifetime, not integral recurrences.
    "scf/cuda/direct_jk.cpp": (
        "scf/cuda/direct_jk_source_policy.hpp",
        "tensor/cuda_vector_accumulation.hpp",
    ),
    # The immutable DF basis lease is exported only by its actual source owner;
    # it does not authorize dependencies on KS consumers or mutable plan state.
    "scf/cuda/df_source.cpp": ("scf/cuda_density_fitting_basis.hpp",),
    "scf/initial_guess/huckel.cpp": (
        "molecule/basis.hpp",
        "scf/fock_prepared.hpp",
        "scf/solver/cpu_target_eigen.hpp",
        "scf/solver/diis.hpp",
    ),
    # Production capacity shares scalar AO dimensions and overflow-checked byte
    # arithmetic. This grants no provider/solver ownership to other guess code.
    "scf/initial_guess/huckel_capacity.hpp": (
        "molecule/basis.hpp",
        "runtime/bounded_workspace.hpp",
    ),
    # Production overlap construction borrows only the stateless FP64 product
    # adapter, not a solver driver or mutable provider owner. Reference algebra
    # and other initial-guess modules keep their independent scalar boundary.
    "scf/initial_guess/overlap.hpp": ("scf/solver/validation_products.hpp",),
}
# CUDA planning and linear algebra have separate rebuild ownership. Enumerate
# these extracted owners rather than exempting all historical cuda/ fragments.
CUDA_MODULES = {
    "cuda_planning": (
        "arena",
        "direct_constants",
        "direct_metadata",
        "packed_basis",
        "topology",
        "queue_plan",
        "queue_profile",
    ),
    "cuda_eigensolver": (
        "eigensolver",
        "eigensolver_kernels",
        "eigensolver_types",
        "matrix_index",
        "device_timer",
        "launch_geometry",
    ),
}
CUDA_MODULES["cuda_df_source"] = (
    "df_source_domain",
    "df_source",
    "df_source_setup",
    "df_source_internal",
    "df_source_kernels",
    "metadata_upload",
    "df_integral_export",
    "df_integral_export_batch",
)
CUDA_ALLOWED: dict[str, tuple[str, ...]] = {
    "cuda_planning": (
        "runtime/bounded_workspace.hpp",
        "scf/cuda/arena.",
        "scf/cuda/direct_constants.",
        "scf/cuda/integral_limits.",
        "scf/cuda/scf_constants.",
        "scf/cuda/direct_metadata.",
        "scf/cuda/packed_basis.",
        "scf/cuda/topology.",
        "scf/cuda/queue_plan.",
        "scf/cuda/queue_profile.",
        "scf/cuda/eigensolver_types.",
        "scf/cuda/launch_geometry.",
        "scf/cuda/rhf_policy.hpp",
        "scf/cuda/hf_matrix_profile.hpp",
        "scf/cuda_batch.hpp",
        "scf/direct_task_layout.hpp",
        "scf/generated_shell_task.hpp",
        "scf/aot_shell_registry.hpp",
        "molecule/",
        "core/",
    ),
    "cuda_eigensolver": (
        "solver/cuda/symmetric_eigen_provider.hpp",
        "solver/cuda/symmetric_eigen_workspace.hpp",
        "solver/cuda/symmetric_eigen_handles.hpp",
        "scf/cuda/eigensolver.",
        "scf/cuda/eigensolver_kernels.",
        "scf/cuda/eigensolver_types.",
        "scf/cuda/matrix_index.",
        "scf/cuda/device_timer.",
        "scf/cuda/launch_geometry.",
        "scf/cuda_batch.hpp",
        "scf/eigensolver_workspace.hpp",
        "runtime/resource_cuda.cuh",
        "runtime/residency_cuda.cuh",
        "runtime/lowering_binding.hpp",
        "generativeqc/generativeqc.hpp",
    ),
}
CUDA_ALLOWED["cuda_df_source"] = (
    "scf/cuda/df_md_raw.hpp",
    "scf/cuda_density_fitting_md.hpp",
    "runtime/cuda_component_trace.hpp",
    # The CUDA-free construction planner shares checked metadata sizes only.
    "scf/df_source_capacity.hpp",
    "scf/cuda/df_source_domain.",
    "scf/cuda/df_source.",
    "scf/cuda/df_source_setup.",
    "scf/cuda/df_source_internal.",
    "scf/cuda/metadata_upload.",
    "scf/cuda/rhf_policy.hpp",
    "scf/cuda/df_source_kernels.",
    "scf/cuda/df_integral_export.",
    "scf/cuda/df_integral_export_batch.",
    "scf/cuda/packed_basis.",
    "scf/cuda/topology.",
    "scf/cuda/checked_layout.",
    "scf/cuda_density_fitting.hpp",
    "scf/cuda_density_fitting_integrals.hpp",
    "molecule/",
    "runtime/",
    "core/",
)
# DF plan/provider ownership is separate from direct HF queues and from the
# generic SCF driver. Kernel owners cannot acquire host plan or solver state.
CUDA_MODULES["cuda_df_runtime"] = (
    "df_plan",
    "df_plan_setup",
    "df_md_plan",
    "df_plan_internal",
    "df_setup_internal",
    "df_plan_lifetime",
    "df_runtime",
    "df_jk",
    "df_jk_internal",
    "df_generated_tiles",
    "df_host_panels",
    "df_coulomb",
    "df_exchange",
    "df_occupied_exchange",
    "df_force_response",
    "df_scf_state",
    "df_scf_library",
    "df_scf_diis",
    "df_eigensystem",
    "df_final_validation",
    "df_scf_factor",
    "df_scf_final_state",
    "df_scf_warm",
    "df_rhf_scf",
    "df_uhf_scf",
)
CUDA_ALLOWED["cuda_df_runtime"] = tuple(
    "scf/cuda/" + stem + "." for stem in CUDA_MODULES["cuda_df_runtime"]
) + (
    "scf/application_precision.hpp",
    "solver/cuda/cholesky_provider.hpp",
    "solver/cuda/generalized_eigen.hpp",
    "solver/cuda/symmetric_eigen_provider.hpp",
    "solver/cuda/symmetric_eigen_workspace.hpp",
    "solver/cuda/symmetric_eigen_handles.hpp",
    "runtime/cuda_component_trace.hpp",
    "tensor/cuda_vector_contraction.hpp",
    "scf/cuda/df_md_owner.hpp",
    "scf/cuda/df_md_layout.hpp",
    "scf/cuda_density_fitting_md.hpp",
    "scf/cuda/df_metric_kernels.",
    "scf/cuda/df_jk_kernels.",
    "scf/cuda/df_packed_values.",
    "scf/cuda/df_scf_kernels.",
    "scf/cuda/final_validation_kernels.",
    "scf/cuda/scf_diis_kernels.",
    "scf/cuda_density_fitting.hpp",
    "scf/cuda_density_fitting_device.hpp",
    "scf/cuda_df_gradient.hpp",
    "scf/cuda_density_fitting_eigen.hpp",
    "scf/cuda_density_fitting_final_state.hpp",
    "scf/cuda/eigensolver.hpp",
    "scf/cuda_density_fitting_integrals.hpp",
    "scf/density_fitting.hpp",
    "scf/df_exchange_policy.hpp",
    "scf/df_fock_capacity.hpp",
    # Shared scalar proof limits carry no backend or method-driver ownership.
    "scf/df_density_seed_policy.hpp",
    "scf/df_streamed_k_policy.hpp",
    "scf/df_projected_exchange_schedule.hpp",
    "molecule/basis.hpp",
    "runtime/",
)
CUDA_MODULES["cuda_component_trace"] = (
    "runtime/cuda_component_trace",
    "runtime/df_progress_trace",
)
# The journal is a host-only sink shared by both collectors; it may not depend
# on an SCF provider, plan, or scientific implementation.
CUDA_ALLOWED["cuda_component_trace"] = (
    "runtime/cuda_component_trace.hpp",
    "runtime/df_progress_trace.hpp",
)
CUDA_MODULES["cuda_residency_observation"] = (
    "runtime/residency_boundaries",
    "runtime/residency_observer",
    "runtime/residency_cuda",
)
CUDA_ALLOWED["cuda_residency_observation"] = (
    "runtime/residency_boundaries.hpp",
    "runtime/residency_observer.hpp",
    "runtime/residency_cuda.cuh",
)
CUDA_MODULES["cuda_df_kernels"] = (
    "df_metric_kernels",
    "df_jk_kernels",
    "df_packed_values",
    "df_scf_kernels",
)
CUDA_ALLOWED["cuda_df_kernels"] = tuple(
    "scf/cuda/" + stem + "." for stem in CUDA_MODULES["cuda_df_kernels"]
) + ("scf/df_value_storage.hpp", "scf/cuda/scf_convergence_policy.")
CUDA_MODULES["cuda_scf_kernels"] = (
    "scf_constants",
    "scf_incremental_policy",
    "scf_state_kernels",
    "scf_matrix_kernels",
    "scf_density_kernels",
    "scf_diis_kernels",
    "scf_convergence_kernels",
    "scf_convergence_policy",
    "basis_transform_kernels",
    "structured_matrix",
)
CUDA_ALLOWED["cuda_scf_kernels"] = tuple(
    "scf/cuda/" + stem + "." for stem in CUDA_MODULES["cuda_scf_kernels"]
) + (
    "scf/cuda/matrix_index.",
    "tensor/cuda_history.cuh",
    "tensor/cuda_ring_gram.cuh",
    # Operand transport uses the same generated ordered dot algebra; it does
    # not import a method driver or change the shared DIIS solve owner.
    "tensor/cuda_ring_gram_staging.cuh",
    "tensor/ring_gram.hpp",
    "runtime/cuda_component_trace.hpp",
    # Allocation-free small solve/acceptance policy shared with host Pulay;
    # the CUDA kernel still owns normalization, history and Fock transport.
    "solver/diis_affine.hpp",
    "scf/cuda/matrix_library.hpp",
    "scf/cuda/runtime_support.hpp",
)
CUDA_MODULES["cuda_resources"] = ("resources",)
CUDA_ALLOWED["cuda_resources"] = (
    "scf/provider_initialization.hpp",
    "scf/provider_initialization_teardown.hpp",
    "solver/cuda/symmetric_eigen_handles.hpp",
    "scf/cuda/resources.",
    "scf/cuda/eigensolver.",
    "scf/cuda/matrix_library.",
    "runtime/resource_cuda.cuh",
    "runtime/residency_cuda.cuh",
    "runtime/allocation_measurement.hpp",
)
CUDA_MODULES["cuda_provider_owner"] = ("rhf_provider_owner",)
CUDA_ALLOWED["cuda_provider_owner"] = (
    "runtime/allocation_measurement.hpp",
    "runtime/residency_cuda.cuh",
    "runtime/resource_cuda.cuh",
    "runtime/resource_usage.hpp",
    "scf/cuda/direct_tile_validation.hpp",
    "scf/cuda/rhf_bucket_internal.hpp",
    "scf/provider_initialization_runtime.hpp",
    "scf/provider_initialization_owner.hpp",
)
CUDA_MODULES["cuda_provider_initialization"] = ("provider_initialization",)
CUDA_ALLOWED["cuda_provider_initialization"] = (
    "scf/provider_initialization.hpp",
    "tensor/cuda_error.hpp",
)
CUDA_MODULES["cuda_matrix_library"] = ("matrix_library", "runtime_support")
CUDA_ALLOWED["cuda_matrix_library"] = (
    # Prepared matrix handles share only the neutral allocation-measurement
    # mutex; bucket/graph state and unrelated runtime ownership stay forbidden.
    "runtime/allocation_measurement.hpp",
    "scf/cuda/matrix_library.",
    "scf/cuda/runtime_support.",
    "scf/cuda/scf_matrix_kernels.",
    "scf/cuda/launch_geometry.",
    "tensor/cuda_matrix_product.hpp",
    "tensor/cuda_structured_product.hpp",
    # Unmasked seed validation also borrows this adapter's prepared provider.
    "tensor/cuda_square_linalg.hpp",
)
# Device queue owners consume borrowed metadata and screening contracts. They
# cannot acquire host bucket/graph ownership or integral recurrence code.
CUDA_MODULES["cuda_direct_queues"] = (
    "direct_queue_index",
    "direct_screening",
    "direct_coarse_screening",
    "direct_task_encoding",
    "direct_page_screening",
    "direct_queue_profile",
    "direct_tile_validation",
    "direct_density_bounds",
    "direct_tile_compaction",
    "direct_generated_tasks",
    "direct_resident_tasks",
    "direct_bounded_pages",
    "direct_bounded_tasks",
    "direct_queue_scan",
    "direct_queue_diagnostics",
)
CUDA_ALLOWED["cuda_direct_queues"] = tuple(
    "scf/cuda/" + stem + "." for stem in CUDA_MODULES["cuda_direct_queues"]
) + (
    "scf/cuda/direct_metadata.",
    "scf/cuda/direct_constants.",
    "scf/cuda/matrix_index.",
    "scf/cuda/packed_basis.",
    "scf/cuda/device_timer.",
)
# Prepared lowering reads the optional compiler inventory and freezes a schedule
# enum from the shared POD task ABI. That leaf header owns no provider lifetime,
# queue implementation, or retained device recurrence; those remain forbidden.
CUDA_MODULES["cuda_direct_fock_lowering"] = ("direct_fock_lowering.hpp",)
CUDA_ALLOWED["cuda_direct_fock_lowering"] = ("scf/aot_shell_registry.hpp",)
# This new leaf allowance is an exact path, not a module-name prefix: a file
# such as generated_shell_task.hpp.cuh must not acquire device implementation.
CUDA_EXACT_ALLOWED = {
    "cuda_df_runtime": (
        "scf/cuda_df_index_limits.hpp",
        "tensor/cuda_square_linalg.hpp",
    ),
    "cuda_direct_fock_lowering": ("scf/generated_shell_task.hpp",),
    # Shared leaf arithmetic carries generated scalar AD, not integral traversal.
    "cuda_integral_numerics": (
        "integrals/execution_qualifiers.hpp",
        "integrals/generated_scalar_ad.hpp",
    ),
    # Generic rounded accumulation changes no compiler-owned spin/operator
    # equations. Admit this leaf only, not the broader runtime implementation.
    "cuda_direct_contractions": ("runtime/compensated_atomic.cuh",),
    "cuda_direct_consumers": ("runtime/compensated_atomic.cuh",),
}
# The shared sink must not acquire scientific, provider, or host-plan state.
CUDA_MODULES["cuda_compensated_atomic"] = (
    "runtime/compensated_atomic.cuh",
    "runtime/compensated_output.hpp",
)
CUDA_ALLOWED["cuda_compensated_atomic"] = ("runtime/compensated_output.hpp",)
# Provider host APIs own staging and lifetime while borrowing kernel launches.
# A retained recurrence fragment must not enter a host implementation.
CUDA_MODULES["cuda_direct_provider_host"] = (
    "direct_jk",
    "direct_jk_plan",
    "direct_jk_host_cache",
    "direct_coulomb",
)
CUDA_ALLOWED["cuda_direct_provider_host"] = (
    "molecule/basis.hpp",
    "scf/cuda/direct_force_schedule.hpp",
    "scf/cuda/direct_spd_force_schedule.hpp",
    "scf/direct_block_schedule.hpp",
    "scf/cuda/direct_jk.",
    "scf/cuda/direct_jk_plan.",
    "scf/cuda/direct_jk_host_cache.",
    "scf/cuda/direct_coulomb.",
    "scf/cuda/basis_transform_kernels.hpp",
    "scf/cuda/structured_matrix.hpp",
    "scf/cuda/df_jk_kernels.hpp",
    "scf/cuda/direct_bounded_dddd.hpp",
    "scf/cuda/direct_constants.hpp",
    "scf/cuda/direct_density_bounds.hpp",
    "scf/cuda/direct_fock_lowering.hpp",
    "scf/cuda/direct_pair_cache.hpp",
    "scf/cuda/direct_schwarz_kernels.hpp",
    "scf/cuda/queue_plan.hpp",
    "scf/direct_task_layout.hpp",
    "scf/md_transform_layout.hpp",
    "scf/aot_shell_registry.hpp",
    "scf/cuda/direct_jk_kernels.hpp",
    "scf/cuda/direct_rys_values.hpp",
    "scf/cuda/direct_rys_derivatives.hpp",
    "scf/cuda/direct_response_pair_kernels.hpp",
    "scf/cuda/direct_response_row_capacity.hpp",
    "scf/cuda/direct_md_j.hpp",
    "scf/cuda/packed_basis.",
    "scf/cuda/checked_layout.",
    "scf/cuda/metadata_upload.",
    "scf/cuda/topology.",
    "scf/cuda_direct_jk.hpp",
    "scf/cuda_direct_jk_device.hpp",
    "runtime/",
)
# Reference MD mathematics stays generated; the native consumer owns only
# exact-mask admission, cooperative scheduling and stream-owned scratch.
CUDA_MODULES["cuda_md_j_engine"] = ("md_j_engine.cuh",)
CUDA_ALLOWED["cuda_md_j_engine"] = (
    "scf/cuda/direct_md_j.hpp",
    "runtime/cuda_resources.cuh",
    "generated_md_j_engine.cuh",
)
CUDA_MODULES["md_j_engine_contract"] = ("md_j_engine_contract.hpp",)
CUDA_ALLOWED["md_j_engine_contract"] = ("integrals/execution_qualifiers.hpp",)
CUDA_MODULES["md_transform_metadata"] = ("scf/md_transform_layout.hpp",)
CUDA_ALLOWED["md_transform_metadata"] = ()
CUDA_MODULES["cuda_one_electron_export"] = (
    "one_electron_export",
    "one_electron_export_batch",
    "one_electron_view",
)
CUDA_ALLOWED["cuda_one_electron_export"] = tuple(
    "scf/cuda/" + stem + "." for stem in CUDA_MODULES["cuda_one_electron_export"]
) + (
    "integrals/ecp_cuda.hpp",
    "integrals/external_electrostatics.hpp",
    "scf/cuda/one_electron_export_kernels.hpp",
    "scf/cuda/one_electron_values.cuh",
    "scf/cuda/packed_basis.",
    "scf/cuda/rhf_policy.hpp",
    "scf/cuda/runtime_support.",
    "scf/cuda/topology.",
    "scf/cuda_density_fitting_integrals.hpp",
    "molecule/basis.hpp",
    "runtime/",
)
CUDA_MODULES["cuda_provider_kernel_interfaces"] = (
    "direct_jk_kernels.hpp",
    "direct_response_pair_kernels.hpp",
    "direct_md_j.hpp",
    "one_electron_export_kernels.hpp",
)
CUDA_ALLOWED["cuda_provider_kernel_interfaces"] = (
    "scf/cuda/direct_source_layout.hpp",
    "scf/cuda/direct_force_schedule.hpp",
    "scf/cuda/direct_spd_force_schedule.hpp",
    "scf/cuda/packed_basis.",
    "scf/direct_block_domain.hpp",
)
CUDA_MODULES["cuda_direct_response_pair_consumer"] = (
    "direct_response_pair_kernels.cu",
)
CUDA_ALLOWED["cuda_direct_response_pair_consumer"] = (
    "scf/cuda/direct_queue_index.cuh",
    "scf/cuda/direct_response_pair_kernels.hpp",
)
CUDA_MODULES["canonical_source_layout"] = ("direct_source_layout.hpp",)
CUDA_ALLOWED["canonical_source_layout"] = ()
# Retained numerical primitives have no queue policy or host plan dependency.
# One-electron consumers share only these bounded scientific building blocks.
CUDA_MODULES["cuda_integral_numerics"] = (
    "integral_limits",
    "scalar_math",
    "gaussian_geometry",
    "cartesian_angular",
    "boys_table",
    "direct_rys_tables",
    "hermite_recurrence",
    "coulomb_auxiliary",
    "md_hermite_index",
)
CUDA_ALLOWED["cuda_integral_numerics"] = tuple(
    "scf/cuda/" + stem + "." for stem in CUDA_MODULES["cuda_integral_numerics"]
) + (
    "scf/cuda/packed_basis.",
    "molecule/basis.hpp",
    # Range moments are the shared CPU/CUDA scientific primitive. Keep this
    # exception exact so CUDA numerics cannot acquire the broader integral layer.
    "integrals/range_moments.hpp",
)
CUDA_MODULES["cuda_one_electron_native"] = (
    "one_electron_reference",
    "one_electron_native_overlap",
    "one_electron_native_attraction",
    "one_electron_native_contraction",
)
CUDA_ALLOWED["cuda_one_electron_native"] = (
    tuple("scf/cuda/" + stem + "." for stem in CUDA_MODULES["cuda_one_electron_native"])
    + tuple("scf/cuda/" + stem + "." for stem in CUDA_MODULES["cuda_integral_numerics"])
    + (
        "scf/cuda/one_electron_export_kernels.hpp",
        "scf/cuda/packed_basis.",
        "scf/cuda/matrix_index.",
    )
)
CUDA_MODULES["cuda_nuclear_kernels"] = ("nuclear_kernels",)
CUDA_ALLOWED["cuda_nuclear_kernels"] = (
    "scf/cuda/nuclear_kernels.",
    "scf/cuda/one_electron_export_kernels.hpp",
    "scf/cuda/gaussian_geometry.",
    "scf/cuda/packed_basis.",
)
CUDA_MODULES["cuda_direct_pair_cache"] = ("direct_pair_cache",)
CUDA_ALLOWED["cuda_direct_pair_cache"] = (
    "scf/cuda/direct_pair_cache.",
    "scf/cuda/packed_basis.",
    "generated_direct_pair_cache.cuh",
)
# Retained direct numerics and fused consumers have separate dependency/rebuild
# boundaries. Exact .hpp entries keep host launch contracts independent of the
# device implementations that share their basename.
CUDA_MODULES["cuda_direct_numerics"] = (
    "direct_native_cartesian",
    "direct_native_contraction",
    "direct_native_eri_order2",
    "direct_native_eri_order3",
    "direct_native_eri_order4",
    "direct_native_order2_gradient",
    "direct_native_order2_shell",
    "direct_native_order456_gradient",
    "direct_native_pair_order2",
    "direct_native_pair_order2_gradient",
    "direct_native_pair_order3",
    "direct_native_shell_class",
    "direct_native_shell_pair_hermite",
    "direct_native_source_contraction",
)
CUDA_ALLOWED["cuda_direct_numerics"] = (
    tuple("scf/cuda/" + stem + ".cuh" for stem in CUDA_MODULES["cuda_direct_numerics"])
    + tuple("scf/cuda/" + stem + "." for stem in CUDA_MODULES["cuda_integral_numerics"])
    + (
        "scf/cuda/packed_basis.hpp",
        "scf/cuda/direct_queue_index.cuh",
        "scf/cuda/direct_gradient_types.cuh",
    )
)
# The output-layout policy is a leaf shared by device tasks and host interfaces.
CUDA_MODULES["cuda_direct_force_sources"] = ("direct_force_sources.hpp",)
CUDA_ALLOWED["cuda_direct_force_sources"] = ()
# Diagnostic storage is a leaf; only host dispatch owns its allocation and
# serialization. Device consumers may increment counters without owning them.
CUDA_MODULES["cuda_direct_force_work"] = ("direct_force_work.hpp",)
CUDA_ALLOWED["cuda_direct_force_work"] = ("scf/direct_task_layout.hpp",)
CUDA_MODULES["cuda_direct_force_diagnostic"] = ("direct_force_diagnostic.hpp",)
CUDA_ALLOWED["cuda_direct_force_diagnostic"] = (
    "runtime/resource_cuda.cuh",
    "scf/cuda/direct_force_work.hpp",
)
# The borrowed resident lease exposes metadata only, never device execution.
CUDA_MODULES["cuda_direct_force_schedule"] = ("direct_force_schedule.hpp",)
CUDA_ALLOWED["cuda_direct_force_schedule"] = ("scf/cuda/direct_metadata.hpp",)
CUDA_MODULES["cuda_direct_order_seven_pages"] = ("direct_order_seven_pages.cuh",)
CUDA_ALLOWED["cuda_direct_order_seven_pages"] = ()
CUDA_MODULES["cuda_direct_force_class_pages"] = ("direct_force_class_pages.cuh",)
CUDA_ALLOWED["cuda_direct_force_class_pages"] = ()
CUDA_MODULES["cuda_direct_force_queue_order"] = ("direct_force_queue_order.hpp",)
CUDA_ALLOWED["cuda_direct_force_queue_order"] = ()
CUDA_MODULES["cuda_direct_spd_force_schedule"] = ("direct_spd_force_schedule.hpp",)
CUDA_ALLOWED["cuda_direct_spd_force_schedule"] = ()
CUDA_MODULES["cuda_direct_bounded_queue_page"] = ("direct_bounded_queue_page.cuh",)
CUDA_ALLOWED["cuda_direct_bounded_queue_page"] = (
    "scf/cuda/direct_queue_index.cuh",
    "scf/direct_block_domain.hpp",
    "scf/direct_task_layout.hpp",
)
CUDA_MODULES["cuda_direct_contractions"] = (
    "direct_schwarz_order",
    "eri_tensor_index",
    "direct_eri_symmetry",
    "direct_fock_accumulation",
    "direct_fock_quartet",
    "direct_fock_order2",
    "direct_force_density",
    "direct_force_low_order",
    "direct_force_low_order_sources",
    "direct_force_execution",
    "direct_force_order4_sources",
    "direct_force_order5_sources",
    "direct_force_order2",
    "direct_force_order3",
    "direct_force_quartet",
    "direct_force_profile",
    "direct_bounded_contraction",
)
CUDA_ALLOWED["cuda_direct_contractions"] = (
    CUDA_ALLOWED["cuda_direct_numerics"]
    + tuple(
        "scf/cuda/" + stem + ".cuh" for stem in CUDA_MODULES["cuda_direct_contractions"]
    )
    + (
        # Weighted LR force consumers reuse the shared scalar moment primitive;
        # this exact dependency does not admit integral tensors or CPU oracles.
        "integrals/range_moments.hpp",
        "scf/cuda/direct_constants.hpp",
        "scf/cuda/direct_force_sources.hpp",
        "scf/cuda/direct_force_work.hpp",
        "scf/cuda/direct_metadata.hpp",
        "scf/cuda/packed_basis.hpp",
        "scf/cuda/direct_queue_index.cuh",
        "scf/cuda/direct_screening.cuh",
        "scf/cuda/direct_task_encoding.cuh",
        "scf/cuda/direct_page_screening.cuh",
        "scf/cuda/direct_order_seven_pages.cuh",
        "scf/cuda/direct_force_class_pages.cuh",
        "scf/cuda/direct_queue_profile.cuh",
        "scf/cuda/matrix_index.cuh",
        "scf/cuda/device_timer.cuh",
    )
)
CUDA_MODULES["cuda_direct_consumers"] = (
    "direct_cached_tensor_kernels.cu",
    "direct_schwarz_kernels.cu",
    "direct_packed_fock_kernels.cu",
    "direct_angular_fock.cu",
    "direct_reference_force.cu",
    "direct_bounded_dddd.cu",
    "direct_bounded_exact_force.cu",
    "direct_order_seven_force.cu",
    "direct_force_class_domains.cu",
    "direct_bounded_fallback.cu",
    "direct_angular_force.cu",
    "direct_jk_kernels.cu",
    "direct_md_j.cu",
    "direct_md_jk.cu",
    "weighted_eri_kernels.cu",
)
CUDA_ALLOWED["cuda_direct_consumers"] = (
    CUDA_ALLOWED["cuda_direct_contractions"]
    + tuple(
        "scf/cuda/" + Path(name).stem + ".hpp"
        for name in CUDA_MODULES["cuda_direct_consumers"]
    )
    + (
        "scf/cuda_weighted_eri.hpp",
        "scf/cuda/direct_bounded_queue_page.cuh",
        "scf/cuda/direct_force_diagnostic.hpp",
        "scf/cuda/direct_force_queue_order.hpp",
        "runtime/cuda_component_trace.hpp",
    )
)
CUDA_MODULES["cuda_direct_kernel_interfaces"] = (
    "direct_cached_tensor_kernels.hpp",
    "direct_schwarz_kernels.hpp",
    "direct_packed_fock_kernels.hpp",
    "direct_angular_fock.hpp",
    "direct_reference_force.hpp",
    "direct_bounded_dddd.hpp",
    "direct_bounded_exact_force.hpp",
    "direct_order_seven_force.hpp",
    "direct_force_class_domains.hpp",
    "direct_bounded_fallback.hpp",
    "direct_angular_force.hpp",
    "weighted_eri_kernels.hpp",
)
CUDA_ALLOWED["cuda_direct_kernel_interfaces"] = (
    "scf/cuda/direct_force_schedule.hpp",
    "scf/cuda/direct_spd_force_schedule.hpp",
    "scf/cuda/direct_force_sources.hpp",
    "scf/cuda/direct_metadata.hpp",
    "scf/cuda/packed_basis.hpp",
    "scf/cuda_weighted_eri.hpp",
    "scf/direct_block_domain.hpp",
)
# Direct-HF host control is split from numerical launch orchestration. The
# bucket owner may consume planning/policy interfaces but never device
# implementations; the Graph owner knows only CUDA capture lifecycle.
CUDA_MODULES["cuda_hf_bucket"] = ("rhf_bucket", "rhf_bucket_internal")
CUDA_ALLOWED["cuda_hf_bucket"] = (
    # The capacity quote borrows the same ECP and seed layout declarations as
    # execution. It never owns or calls the underlying integral kernels.
    "integrals/ecp_cuda.hpp",
    "runtime/cuda_device_scope.hpp",
    # The bucket plan owns a lifetime stack lease through this host-side RAII interface.
    "runtime/cuda_stack_lease.hpp",
    "runtime/resource_usage.hpp",
    "molecule/basis.hpp",
    "scf/cuda/rhf_bucket.",
    "scf/cuda/rhf_bucket_internal.",
    "scf/cuda/rhf_graph.",
    "scf/cuda/resources.",
    "scf/cuda/arena.",
    "scf/cuda/topology.",
    "scf/cuda/rhf_policy.",
    "scf/cuda/hf_initial_guess.hpp",
    "scf/cuda/runtime_support.hpp",
    "scf/hf_cuda_resources.hpp",
    # #1792 shares this pure topology/budget policy with reference export;
    # the bucket still cannot depend on the reference-export implementation.
    "scf/cuda/reference_eri_policy.hpp",
    "scf/cuda/direct_constants.",
    "scf/cuda/checked_layout.",
    "scf/cuda/direct_tile_validation.",
    "scf/cuda/eigensolver_types.",
    "scf/cuda_batch.hpp",
    "scf/fock_build.hpp",
)
CUDA_MODULES["cuda_hf_bounded_page_policy"] = ("hf_bounded_page_policy",)
CUDA_ALLOWED["cuda_hf_bounded_page_policy"] = ("scf/cuda/rhf_policy.hpp",)
# Calibration parsing and compatibility are host-only policy. Runtime stack
# observation stays in the numerical owner, not this leaf or the host packer.
CUDA_MODULES["cuda_hf_matrix_profile"] = ("hf_matrix_profile",)
CUDA_ALLOWED["cuda_hf_matrix_profile"] = (
    "scf/cuda/hf_matrix_profile.",
    "runtime/cuda_provider.hpp",
    "runtime/cuda_target_info.hpp",
    "tensor/cuda_matrix_product_admission.hpp",
)
CUDA_MODULES["cuda_hf_graph"] = ("rhf_graph",)
CUDA_ALLOWED["cuda_hf_graph"] = (
    "scf/provider_initialization_teardown.hpp",
    "runtime/allocation_measurement.hpp",
    "runtime/cuda_device_scope.hpp",
    "runtime/residency_cuda.cuh",
    "runtime/residency_observer.hpp",
    "scf/cuda/rhf_graph.",
    "scf/types.hpp",
)
# A phase-local exact source borrows public Direct/assembly capabilities and
# owns local graphs; it must not acquire bucket state or recurrence internals.
CUDA_MODULES["cuda_rhf_resident_values"] = ("rhf_resident_values",)
CUDA_ALLOWED["cuda_rhf_resident_values"] = (
    "molecule/basis.hpp",
    "posthf/capacity.hpp",
    "runtime/df_progress_trace.hpp",
    "runtime/resource_cuda.cuh",
    "scf/cuda/df_scf_kernels.hpp",
    "scf/cuda/reference_eri_policy.hpp",
    "scf/cuda/rhf_graph.hpp",
    "scf/cuda/rhf_resident_values.",
    "scf/cuda/direct_jk_source_lease.hpp",
    "scf/cuda/runtime_support.hpp",
    "scf/cuda_direct_jk_device.hpp",
)
# Source lifetime/admission cannot acquire method graphs or recurrences.
CUDA_MODULES["cuda_direct_jk_source_lease"] = ("direct_jk_source_lease",)
CUDA_ALLOWED["cuda_direct_jk_source_lease"] = (
    "molecule/basis.hpp",
    "posthf/capacity.hpp",
    "runtime/df_progress_trace.hpp",
    # Optional staging admission reads host/job capacity without owning math.
    "runtime/host_cache_budget.hpp",
    "runtime/resource_cuda.cuh",
    "scf/cuda/direct_jk_source_lease.",
    "scf/cuda/direct_jk_source_policy.hpp",
    "scf/cuda/runtime_support.hpp",
    "scf/cuda_direct_jk_device.hpp",
)
# The portable queue crossover consumes scalar work/resource counts only.
# It owns neither allocation state nor recurrence/kernel implementations.
CUDA_MODULES["cuda_force_queue_policy"] = ("force_queue_policy",)
CUDA_ALLOWED["cuda_force_queue_policy"] = ()
# The remaining host driver owns direct-HF numerical launch order, not bucket
# admission/lifetime or CUDA Graph handles. Keep recurrence and kernel
# implementation includes out of C++.
CUDA_MODULES["cuda_hf_driver"] = ("scf/cuda_rhf.cpp",)
CUDA_ALLOWED["cuda_hf_driver"] = (
    "scf/cuda/force_queue_policy.hpp",
    "scf/application_precision.hpp",
    "scf/cuda/hf_initial_guess.hpp",
    "solver/cuda/symmetric_eigen_provider.hpp",
    "solver/cuda/symmetric_eigen_workspace.hpp",
    # Public ECP device consumer only; quadrature kernels remain in integrals.
    "integrals/ecp_cuda.hpp",
    "molecule/basis.hpp",
    # The driver owns finalization work counts. The host-only journal is a
    # leaf sink with no dependency on any scientific provider or collector.
    "runtime/df_progress_trace.hpp",
    "runtime/cuda_component_trace.hpp",
    "runtime/cuda_device_facts.hpp",
    "runtime/cuda_device_scope.hpp",
    "runtime/cuda_stack_lease.hpp",
    # Exact loaded-object metadata is observed before preparing an opt-in
    # calibration. Lifecycle/planning owners may consume only its value record.
    "runtime/loaded_provider_identity.hpp",
    "runtime/resource_cuda.cuh",
    "runtime/residency_cuda.cuh",
    "runtime/resource_usage.hpp",
    "scf/aot_shell_registry.hpp",
    "runtime/bounded_workspace.hpp",
    "scf/cuda/arena.hpp",
    "scf/cuda/basis_transform_kernels.hpp",
    "scf/cuda/direct_bounded_pages.hpp",
    "scf/cuda/direct_bounded_tasks.hpp",
    "scf/cuda/direct_constants.hpp",
    # The host driver captures shared weighted-force arithmetic at preparation;
    # this declaration surface does not expose recurrence implementations.
    "scf/cuda/direct_coulomb.hpp",
    "scf/cuda/direct_angular_fock.hpp",
    "scf/cuda/direct_angular_force.hpp",
    "scf/cuda/direct_bounded_dddd.hpp",
    "scf/cuda/direct_bounded_exact_force.hpp",
    "scf/cuda/direct_bounded_fallback.hpp",
    "scf/cuda/direct_cached_tensor_kernels.hpp",
    "scf/cuda/direct_packed_fock_kernels.hpp",
    "scf/cuda/direct_reference_force.hpp",
    "scf/cuda/direct_schwarz_kernels.hpp",
    "scf/cuda/direct_density_bounds.hpp",
    "scf/cuda/direct_fock_lowering.hpp",
    "scf/cuda/direct_generated_tasks.hpp",
    "scf/cuda/direct_jk_kernels.hpp",
    "scf/cuda/weighted_eri_kernels.hpp",
    "scf/cuda/direct_metadata.hpp",
    "scf/cuda/direct_pair_cache.hpp",
    "scf/cuda/direct_queue_diagnostics.hpp",
    "scf/cuda/direct_queue_scan.hpp",
    "scf/cuda/direct_resident_tasks.hpp",
    "scf/cuda/direct_tile_compaction.hpp",
    "scf/cuda/direct_tile_validation.hpp",
    "scf/cuda/eigensolver.hpp",
    "scf/cuda/matrix_library.hpp",
    "scf/cuda/metadata_upload.hpp",
    "scf/cuda/nuclear_kernels.hpp",
    "scf/cuda/one_electron_derivatives.cuh",
    "scf/cuda/one_electron_export_kernels.hpp",
    "scf/cuda/one_electron_values.cuh",
    "scf/cuda/one_electron_view.hpp",
    "scf/cuda/packed_basis.hpp",
    "scf/cuda/queue_plan.hpp",
    "scf/cuda/resources.hpp",
    "scf/cuda/rhf_bucket_internal.hpp",
    "scf/cuda/rhf_policy.hpp",
    "scf/cuda/rhf_resident_values.hpp",
    "scf/cuda/hf_bounded_page_policy.hpp",
    "scf/cuda/runtime_support.hpp",
    "scf/cuda/scf_convergence_kernels.hpp",
    "scf/cuda/scf_density_kernels.hpp",
    "scf/cuda/structured_matrix.hpp",
    "scf/cuda/scf_diis_kernels.hpp",
    "scf/cuda/scf_matrix_kernels.hpp",
    "scf/cuda/scf_state_kernels.hpp",
    "scf/cuda/topology.hpp",
    "scf/cuda_density_fitting.hpp",
    "scf/cuda_density_fitting_integrals.hpp",
    "scf/cuda_direct_jk.hpp",
    "scf/cuda_eigensolver_policy.hpp",
    "scf/cuda_weighted_eri.hpp",
    "scf/direct_task_layout.hpp",
    "scf/generated_shell_task.hpp",
    "solver/iteration_control.hpp",
)
CUDA_MODULES["cuda_hf_initial_guess"] = ("hf_initial_guess",)
CUDA_ALLOWED["cuda_hf_initial_guess"] = (
    "scf/cuda/hf_initial_guess.hpp",
    "scf/cuda/matrix_library.hpp",
    "scf/cuda/rhf_bucket_internal.hpp",
    "scf/cuda/eigensolver.hpp",
    "scf/preliminary_guess.hpp",
    "scf/solver/eigen_frame.hpp",
    "scf/types.hpp",
    "runtime/resource_usage.hpp",
    "integrals/s_integrals.hpp",
    "generativeqc/generativeqc.hpp",
)
# Upstream physical-reference export is a host bridge for post-HF clients.
CUDA_ALLOWED["cuda_hf_driver"] += (
    "posthf/capacity.hpp",
    "runtime/allocation_measurement.hpp",
    "scf/cuda/reference_export.cuh",
    "scf/cuda/provider_initialization.cuh",
    "scf/cuda/reference_eri_policy.hpp",
    "scf/mean_field.hpp",
    "tensor/metrics.hpp",
)
CUDA_MODULES["cuda_reference_export"] = ("reference_export", "reference_eri_policy")
CUDA_ALLOWED["cuda_reference_export"] = (
    "scf/cuda/direct_jk_source_policy.hpp",
    "posthf/capacity.hpp",
    "scf/mean_field.hpp",
    "tensor/cuda_error.hpp",
)
# A compact post-RHF source is a host lifetime adapter, not another recurrence
# or a consumer of solver equations. Only the raw ERI provider surface is used.
CUDA_MODULES["cuda_rhf_source_handoff"] = ("rhf_source_handoff",)
CUDA_ALLOWED["cuda_rhf_source_handoff"] = (
    "scf/cuda/rhf_source_view.hpp",
    "core/types.hpp",
    "integrals/electron_interaction_source.hpp",
    "posthf/capacity.hpp",
    "runtime/",
    "scf/rhf_source_handoff.hpp",
    "scf/cuda/rhf_source_handoff.hpp",
    "scf/cuda/rhf_bucket_internal.hpp",
    "scf/cuda/direct_jk_plan.hpp",
    "scf/cuda_direct_jk_device.hpp",
    "tensor/cuda_error.hpp",
)
SUFFIXES = {".cpp", ".hpp", ".cu", ".cuh"}
ROOT = Path(__file__).resolve().parents[1]


def audit_scf_structure(root: Path = ROOT) -> dict:
    """Check quoted/angle source includes, including relative-path spellings.

    Standard-library headers are outside this source graph. Comments do not
    introduce edges. Report source sizes without treating a small line count as
    evidence that the full HF decomposition has been completed.
    """
    source = (root / "src").resolve()
    errors, edges, modules = [], [], []
    groups = [
        (owner, allowed, sorted((source / "scf" / owner).rglob("*")))
        for owner, allowed in ALLOWED.items()
    ]
    for owner, stems in CUDA_MODULES.items():
        paths = []
        for stem in stems:
            # A full source-relative path selects a legacy root owner; an
            # explicit suffix separates implementation and interface rules.
            base = (
                source / stem
                if stem.startswith(("scf/", "runtime/"))
                else source / "scf/cuda" / stem
            )
            paths.extend(
                [base]
                if base.suffix in SUFFIXES
                else [Path(str(base) + suffix) for suffix in sorted(SUFFIXES)]
            )
        groups.append((owner, CUDA_ALLOWED[owner], paths))
    for owner, allowed, paths in groups:
        for path in paths:
            if path.suffix not in SUFFIXES or not path.is_file():
                continue
            content = path.read_text()
            relative = path.relative_to(source).as_posix()
            modules.append(
                {
                    "path": relative,
                    "bytes": path.stat().st_size,
                    "lines": len(content.splitlines()),
                }
            )
            # Preserve line numbers when dropping multiline comments.
            text = re.sub(
                r"/\*.*?\*/|//[^\n]*",
                lambda m: "\n" * m[0].count("\n"),
                content,
                flags=re.DOTALL,
            )
            for match in re.finditer(
                r'^\s*#\s*include\s*["<]([^">]+)[">]', text, re.MULTILINE
            ):
                header = match[1]
                candidate = source / header
                if not candidate.is_file():
                    candidate = path.parent / header
                if not candidate.is_file():
                    continue
                try:
                    target = candidate.resolve().relative_to(source).as_posix()
                except ValueError:
                    continue
                edges.append({"from": relative, "to": target})
                if (
                    target not in SOURCE_EXACT_ALLOWED.get(relative, ())
                    and target not in CUDA_EXACT_ALLOWED.get(owner, ())
                    and not target.startswith(allowed)
                ):
                    line = text.count("\n", 0, match.start()) + 1
                    errors.append(
                        f"{relative}:{line}: forbidden {owner} dependency on {target}"
                    )
    return {"modules": modules, "edges": edges, "errors": errors}


def main() -> typing.Any:
    """Return failure for a dependency violation; expose an optional JSON inventory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = audit_scf_structure()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for error in report["errors"]:
            print(error)
        print(
            f"Checked {len(report['modules'])} shared SCF modules; "
            f"{len(report['errors'])} dependency errors"
        )
    return bool(report["errors"])


if __name__ == "__main__":
    raise SystemExit(main())
