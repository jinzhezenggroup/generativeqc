include_guard(GLOBAL)

# Keep production source enumeration explicit and component-owned. Generated
# outputs are registered separately in GenerativeQCGeneratedSources.cmake.
function(generativeqc_add_api_sources target)
  set_property(SOURCE src/api/c_api_ks_hessian.cpp APPEND PROPERTY COMPILE_DEFINITIONS
    "GENERATIVEQC_HAS_NATIVE_HESSIAN=$<BOOL:${GENERATIVEQC_ENABLE_HESSIAN_AOT_LEAVES}>")
  set_property(SOURCE src/api/c_api_ks_host_hessian.cpp APPEND PROPERTY COMPILE_DEFINITIONS
    "GENERATIVEQC_HAS_HOST_HESSIAN=$<BOOL:${GENERATIVEQC_ENABLE_HOST_KS_HESSIAN}>")
  target_sources(${target} PRIVATE
    src/api/c_api_batch.cpp
    src/api/c_api_calculation.cpp
    src/api/c_api_electronic_properties.cpp
    src/api/c_api_provider_initialization.cpp
    src/api/c_api_provider_initialization_lifetime.cpp
    src/api/c_api_integral_ad.cpp
    src/api/c_api_prepared_execution.cpp
    src/api/c_api_ks_snapshot.cpp
    src/api/c_api_ks_hessian.cpp
    src/api/c_api_ks_host_hessian.cpp
    src/api/c_api_fock.cpp
    src/api/c_api_one_electron_gradient.cpp
    src/api/c_api_projection.cpp
    src/api/c_api_fleet_projection.cpp
    src/api/c_api_hf_physical_audit.cpp
    src/api/c_api_progressive_hf.cpp
    src/api/c_api_response.cpp
    src/api/c_api_saddle.cpp
    src/api/c_api_df_gradient.cpp
    src/api/c_api_d3.cpp
    src/api/c_api_d4.cpp
    src/api/c_api_nonlocal.cpp
    src/api/c_api_gcp.cpp
    src/api/c_api_common.cpp
    src/api/c_api_context.cpp
    src/api/c_api_basis_catalog.cpp
    src/api/c_api_basis_builtin.cpp
    src/api/c_api_resources.cpp
    src/api/c_api_resource_planning.cpp
    src/api/c_api_resource_ledger_plan.cpp
    src/api/c_api_device_resources.cpp
    src/api/c_api_scf_effort.cpp
    src/api/c_api_hf_verification.cpp
    src/api/c_api_hf_plan.cpp
    src/api/c_api_cbs.cpp
    src/api/c_api_f12.cpp
    src/api/c_api_correlation_convergence.cpp
    src/api/c_api_precision_admission.cpp
    src/api/c_api_precision_candidate.cpp
    src/api/c_api_scf_defaults.cpp
    src/api/c_api_warm_seed.cpp
    src/api/c_api_response_recycle.cpp
    src/api/c_api_tuning.cpp
    src/api/c_api_ecp.cpp
    src/api/c_api_periodic_response.cpp
    src/api/error.cpp
    src/core/periodic_cell.cpp
    src/methods/registry.cpp
    src/methods/named_ks_catalog.cpp
    src/methods/prepared_execution.cpp)
endfunction()

function(generativeqc_add_runtime_sources target)
  target_sources(${target} PRIVATE
    src/molecule/basis_catalog.cpp
    src/molecule/basis_template.cpp
    src/runtime/context.cpp
    src/runtime/ragged_topology.cpp
    src/runtime/resource_planning.cpp
    src/runtime/resource_ledger_plan.cpp
    src/runtime/cuda_provider.cpp
    src/tensor/cpu_linalg.cpp
    src/tensor/cpu/lp64_provider.cpp)
  if(GENERATIVEQC_ENABLE_CUDA)
    target_sources(${target} PRIVATE
      src/runtime/cuda_runtime.cu
      src/tensor/cuda_vector_contraction.cpp
      src/runtime/cuda_device_facts.cpp
      src/runtime/cuda_component_trace.cpp)
    if(CMAKE_DL_LIBS)
      target_link_libraries(${target} PRIVATE ${CMAKE_DL_LIBS})
    endif()
  endif()
endfunction()

function(generativeqc_add_dft_sources target)
  target_sources(${target} PRIVATE
    src/dft/ks_final_state.cpp
    src/methods/dft_method.cpp
    src/methods/dft_method_admission.cpp
    src/methods/dft_method_capacity.cpp
    src/methods/dft_method_preparation.cpp
    src/methods/dft_method_final_state_adapter.cpp
    src/methods/dft_method_derivative_adapter.cpp
    src/methods/periodic_dft_method.cpp)
  if(GENERATIVEQC_ENABLE_CUDA)
    target_sources(${target} PRIVATE
      src/dft/cosx_fock_provider.cpp
      src/dft/cosx_scf.cpp
      src/dft/cuda_cosx.cu
      src/dft/cuda_cosx_derivative.cu
      src/dft/cuda_xc.cpp
      src/dft/cuda_ks.cpp
      src/dft/cuda_stationary_controller.cpp
      src/dft/cuda_ks_kernels.cu
      src/integrals/external_electrostatics_cuda.cu
      src/dft/electronic_properties_cuda.cu
      src/dft/periodic_rks_cuda.cu
      src/dft/periodic_response_cuda.cu
      src/dft/cuda_quadrature.cu
      src/dft/dispersion/d3_cuda.cu
      src/dft/dispersion/d4_cuda.cu
      src/dft/dispersion/periodic_dispersion_cuda.cu
      src/integrals/periodic_gaussian_cuda.cu
      src/dft/dispersion/chg_cuda.cu
      src/dft/dispersion/gcp_cuda.cu
      src/dft/dispersion/d4_runtime_cuda.cu
      src/dft/nonlocal_correlation/vv10_runtime_cuda.cu)
    # Preserve Becke tail behavior; reassociation/FMA changes cancellation at
    # saturated partition boundaries. Independent grids qualify this policy.
    if(GENERATIVEQC_CUDA_PROVIDER STREQUAL "cumetal")
      set_property(SOURCE src/dft/cuda_quadrature.cu APPEND PROPERTY
                   COMPILE_OPTIONS "-ffp-contract=off")
    else()
      set_property(SOURCE src/dft/cuda_quadrature.cu APPEND PROPERTY
                   COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>")
    endif()
  else()
    target_sources(${target} PRIVATE src/dft/cuda_stationary_binding_stub.cpp)
  endif()
endfunction()

function(generativeqc_add_posthf_cc_sources target)
  target_sources(${target} PRIVATE
    src/methods/mp2_method.cpp
    src/methods/correlated_batch.cpp
    src/methods/ump2_method.cpp
    src/methods/rccsd_method.cpp
    src/methods/uccsd_method.cpp
    src/methods/df_uccsd_engine.cpp
    src/methods/rccsdt_method.cpp
    src/methods/df_rccsdt_method.cpp
    src/methods/df_hf_guess.cpp
    src/hf/df_reference.cpp
    src/posthf/bridge.cpp
    src/posthf/cuda_derivative.cpp
    src/posthf/f12_ccsd.cpp
    src/posthf/f12_ccsd_rhf_core.cpp
    src/posthf/f12_ccsd_uhf.cpp
    src/posthf/f12_ccsd_uhf_core.cpp
    src/posthf/f12_ccsd_uhf_triples.cpp
    src/posthf/f12_corrections.cpp
    src/posthf/f12_focal.cpp
    src/posthf/f12_molecular.cpp
    src/posthf/f12_molecular_uhf.cpp
    src/posthf/f12_runtime.cpp
    src/posthf/smooth_dlpno.cpp
    src/posthf/smooth_dlpno_spatial.cpp
    src/posthf/smooth_dlpno_triples.cpp
    src/posthf/smooth_dlpno_uhf.cpp
    src/posthf/smooth_dlpno_local_f12.cpp
    src/posthf/smooth_dlpno_local_f12_ops.cpp
    src/posthf/smooth_dlpno_local_f12_pair_aot.cpp
    src/posthf/smooth_dlpno_local_f12_uhf.cpp
    src/posthf/smooth_dlpno_local_f12_uhf_ops.cpp
    src/posthf/smooth_dlpno_local_f12_uhf_pair_aot.cpp
    src/posthf/dlpno_ccsd_t.cpp
    src/posthf/smooth_dlpno_focal.cpp
    src/posthf/smooth_dlpno_adaptive.cpp
    src/posthf/smooth_dlpno_sparse.cpp
    src/posthf/smooth_dlpno_sparse_cc_local.cpp
    src/posthf/smooth_dlpno_sparse_forces.cpp
    src/posthf/smooth_dlpno_sparse_triples.cpp
    src/posthf/mp2_derivative_cuda.cpp
    src/methods/gfn1_runtime_bridge.cpp
    src/methods/gfn2_runtime_bridge.cpp
    src/methods/xtb_method.cpp)
  if(GENERATIVEQC_ENABLE_CUDA)
    target_sources(${target} PRIVATE
      src/methods/df_ccsdt_force.cu
      src/hf/rhf_frame_response.cu
      src/cc/df_source_cuda.cu
      src/posthf/df_mo_response.cu
      src/posthf/df_factor_blocks.cu
      src/posthf/f12_ao_mo_cuda.cu
      src/posthf/f12_ccsd_rhf_cuda.cu
      src/posthf/f12_ccsd_uhf_cuda.cu
      src/posthf/f12_corrections_cuda.cu
      src/posthf/f12_corrections_cuda_kernels.cu
      src/posthf/f12_molecular_cuda.cu
      src/posthf/f12_runtime_cuda.cu
      src/posthf/smooth_dlpno_cuda.cu
      src/posthf/smooth_dlpno_spatial_cuda.cu
      src/posthf/smooth_dlpno_triples_cuda.cu
      src/posthf/smooth_dlpno_uhf_cuda.cu
      src/posthf/smooth_dlpno_local_f12_cuda.cu
      src/posthf/smooth_dlpno_sparse_cuda.cu
      src/posthf/smooth_dlpno_sparse_cuda_kernels.cu
      src/cc/df_triples_cuda.cu
      src/cc/df_lambda_cuda.cu
      src/cc/cuda_solver.cu
      src/cc/lambda_response_cuda.cu
      src/cc/triples_response_cuda.cu
      src/cc/triples_fock_response_cuda.cu
      src/posthf/df_bridge.cu
      src/posthf/cuda_transform.cu
      src/posthf/ri_mp2_cuda.cu)
  endif()
endfunction()

function(generativeqc_add_integrals_scf_sources target)
  target_sources(${target} PRIVATE
    src/methods/hf_method.cpp
    src/scf/density_fitting.cpp
    src/scf/hf_df_resources.cpp
    src/scf/fleet.cpp
    src/scf/fleet_projection.cpp
    src/scf/cuda_fock_provider.cpp
    src/scf/fock_prepared.cpp
    src/scf/explicit_integral_backend.cpp
    src/scf/rhf.cpp
    src/scf/cuda/df_source_domain.cpp
    src/scf/cuda/hf_matrix_profile.cpp
    src/scf/cuda/rhf_policy.cpp)

  if(GENERATIVEQC_ENABLE_CUDA)
    target_sources(${target} PRIVATE
      src/integrals/df_coulomb_i_cuda.cu
      src/integrals/df_f12_i_cuda.cu
      src/integrals/ecp_cuda.cu
      src/scf/cuda/df_derivatives.cu
      src/scf/cuda/df_metric_shell_derivatives.cu
      src/scf/cuda/df_shell_derivatives.cu
      src/scf/cuda/df_gradient_bridge.cu
      src/scf/cuda/df_gradient_bridge_kernels.cu
      src/scf/cuda/df_response_weights.cu
      src/scf/cuda/one_electron_values.cu
      src/scf/cuda/one_electron_values_f.cu
      src/scf/cuda/one_electron_derivatives.cu
      src/scf/cuda/one_electron_derivatives_f.cu
      src/scf/cuda/one_electron_gradient_bridge.cu
      src/scf/cuda/df_coulomb.cpp
      src/scf/cuda/df_exchange.cpp
      src/scf/cuda/df_occupied_exchange.cpp
      src/scf/cuda/df_scf_factor.cpp
      src/scf/cuda/df_scf_final_state.cpp
      src/scf/cuda/df_scf_warm.cpp
      src/scf/cuda/df_force_response.cpp
      src/scf/cuda/df_jk.cpp
      src/scf/cuda/df_jk_kernels.cu
      src/scf/cuda/df_packed_values.cu
      src/scf/cuda/df_metric_kernels.cu
      src/scf/cuda/df_plan.cpp
      src/scf/cuda/df_plan_lifetime.cpp
      src/scf/cuda/df_plan_setup.cpp
      src/scf/cuda/df_rhf_scf.cpp
      src/scf/cuda/df_runtime.cpp
      src/scf/cuda/df_scf_kernels.cu
      src/scf/cuda/df_scf_library.cpp
      src/scf/cuda/df_scf_diis.cpp
      src/scf/cuda/df_eigensystem.cpp
      src/scf/cuda/df_final_validation.cpp
      src/scf/cuda/resident_final_validation.cpp
      src/scf/cuda/final_validation_kernels.cu
      src/scf/cuda/df_uhf_scf.cpp
      src/scf/cuda_eigensolver_probe.cu
      src/scf/cuda_rhf.cpp
      src/scf/cuda/rhf_bucket.cpp
      src/scf/cuda/rhf_provider_owner.cpp
      src/scf/cuda/hf_initial_guess.cpp
      src/scf/cuda/warm_density.cpp
      src/scf/cuda/rhf_source_handoff.cpp
      src/scf/cuda/rhf_graph.cpp
      src/scf/cuda/rhf_resident_values.cpp
      src/scf/cuda/direct_jk_source_lease.cpp
      src/scf/cuda/one_electron_reference.cu
      src/scf/cuda/nuclear_kernels.cu
      src/scf/cuda/direct_pair_cache.cu
      src/scf/cuda/direct_jk.cpp
      src/scf/cuda/direct_coulomb.cpp
      src/scf/cuda_fock_execution.cpp
      src/scf/cuda/one_electron_view.cpp
      src/scf/cuda/one_electron_export.cpp
      src/scf/cuda/one_electron_export_batch.cpp
      src/scf/cuda/direct_tile_validation.cu
      src/scf/cuda/direct_density_bounds.cu
      src/scf/cuda/direct_tile_compaction.cu
      src/scf/cuda/direct_generated_tasks.cu
      src/scf/cuda/direct_resident_tasks.cu
      src/scf/cuda/direct_bounded_pages.cu
      src/scf/cuda/direct_bounded_tasks.cu
      src/scf/cuda/direct_queue_scan.cu
      src/scf/cuda/direct_queue_diagnostics.cu
      src/scf/cuda/resources.cpp
      src/scf/cuda/matrix_library.cpp
      src/tensor/cuda_matrix_product.cpp
      src/tensor/cuda_dense_operations.cu
      src/scf/cuda/runtime_support.cpp
      src/scf/cuda/scf_state_kernels.cu
      src/scf/cuda/scf_matrix_kernels.cu
      src/scf/cuda/mean_field_setup.cu
      src/scf/cuda/scf_density_kernels.cu
      src/scf/cuda/structured_matrix.cu
      src/scf/cuda/scf_diis_kernels.cu
      src/scf/cuda/scf_convergence_kernels.cu
      src/scf/cuda/basis_transform_kernels.cu
      src/scf/cuda/df_source_setup.cpp
      src/scf/cuda/df_md_owner.cu
      src/scf/cuda/df_md_raw.cu
      src/scf/cuda/df_md_plan.cpp
      src/scf/cuda/df_source.cpp
      src/scf/cuda/df_source_kernels.cu
      src/scf/cuda/df_integral_export.cpp
      src/scf/cuda/df_integral_export_batch.cpp
      src/scf/cuda/arena.cpp
      src/scf/cuda/topology.cpp
      src/scf/cuda/queue_plan.cpp
      src/scf/cuda/queue_profile.cpp
      src/scf/cuda/eigensolver.cpp
      src/solver/cuda/generalized_eigen.cpp
      src/solver/cuda/symmetric_eigen_provider.cpp
      src/solver/cuda/cholesky_provider.cpp
      src/solver/cuda/symmetric_eigen_handles.cpp
      src/solver/cuda/symmetric_eigen_workspace.cpp
      src/scf/cuda/eigensolver_kernels.cu
      src/scf/cuda/explicit_integral_backend.cu
      src/scf/cuda_hf_entry.cpp)
    if(GENERATIVEQC_CUDA_PROVIDER STREQUAL "nvidia")
      target_sources(${target} PRIVATE
        src/tensor/cuda_ozaki_int8.cu
        src/tensor/cuda_ozaki_ii.cu)
    else()
      target_sources(${target} PRIVATE
        src/tensor/cuda_ozaki_int8_stub.cpp
        src/tensor/cuda_ozaki_ii_stub.cpp)
    endif()
    if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND NOT APPLE
       AND NOT CMAKE_SCRIPT_MODE_FILE
       AND NOT GENERATIVEQC_CUDA_PROVIDER STREQUAL "cumetal")
      # Compile verified host-only CUDA orchestration/bridge files (zero
      # __global__/__device__ kernels or device header includes) with the host
      # CXX compiler rather than nvcc to avoid multi-arch fatbin/ptxas overhead
      # while preserving source paths, ABI, and CUDA ownership ledgers.
      set_source_files_properties(
        src/runtime/cuda_runtime.cu
        src/methods/df_ccsdt_force.cu
        src/posthf/df_bridge.cu
        src/posthf/f12_corrections_cuda.cu
        src/posthf/smooth_dlpno_sparse_cuda.cu
        src/scf/cuda/df_gradient_bridge.cu
        src/scf/cuda/one_electron_gradient_bridge.cu
        src/tensor/cuda_dense_operations.cu
        PROPERTIES LANGUAGE CXX)
    endif()
    if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND NOT APPLE AND NOT CMAKE_SCRIPT_MODE_FILE)
      # Partition DF value and derivative source kernels into disjoint
      # whole-program TUs so the 132K-line derivative policy and 180K-line
      # value policy compile concurrently with zero duplicated device functions.
      set_source_files_properties(src/scf/cuda/df_source_kernels.cu PROPERTIES
        COMPILE_DEFINITIONS "GENERATIVEQC_DF_SOURCE_PART_VALUE=1")
      set(_generativeqc_df_source_derivatives
        "${CMAKE_CURRENT_BINARY_DIR}/generated/df_source_derivatives_kernels.cu")
      file(GENERATE OUTPUT "${_generativeqc_df_source_derivatives}" CONTENT
        "#define GENERATIVEQC_DF_SOURCE_PART_DERIVATIVE 1\n#include \"scf/cuda/df_source_kernels.cu\"\n")
      target_sources(${target} PRIVATE "${_generativeqc_df_source_derivatives}")
    endif()
  else()
    target_sources(${target} PRIVATE
      src/scf/cuda_density_fitting_stub.cpp
      src/integrals/ecp_cuda_stub.cpp
      src/scf/cuda_direct_jk_stub.cpp
      src/scf/cuda_density_fitting_integrals_stub.cpp
      src/scf/cuda_weighted_eri_stub.cpp
      src/tensor/cuda_ozaki_int8_stub.cpp
      src/tensor/cuda_ozaki_ii_stub.cpp)
  endif()
endfunction()

function(generativeqc_add_component_sources target)
  generativeqc_add_api_sources(${target})
  generativeqc_add_runtime_sources(${target})
  generativeqc_add_integrals_scf_sources(${target})
  generativeqc_add_dft_sources(${target})
  generativeqc_add_posthf_cc_sources(${target})
endfunction()

# Internal CPU-only compile boundaries. Keep CUDA, generated-header consumers,
# and device-link owners on the parent target until their dependencies are split.
# OBJECT libraries preserve every compiled object in both the shared SDK/wheel
# and the static monolithic CLI; ordinary STATIC archives could omit objects.
# OBJECT boundaries compile host C++ once and inject all symbols into the
# published library. Explicit generated-header edges keep parallel Ninja builds
# correct without depending on every code generator through the parent.
function(generativeqc_add_host_object_component parent component)
  cmake_parse_arguments(PARSE_ARGV 2 HOC "" "" "SOURCES;CODEGEN")
  if(HOC_UNPARSED_ARGUMENTS OR HOC_KEYWORDS_MISSING_VALUES OR NOT HOC_SOURCES)
    message(FATAL_ERROR "${component}: expected SOURCES and optional CODEGEN")
  endif()
  if(NOT TARGET ${parent})
    message(FATAL_ERROR "${component}: missing parent library ${parent}")
  endif()
  get_target_property(_parent_sources ${parent} SOURCES)
  get_property(_claimed GLOBAL PROPERTY GENERATIVEQC_HOST_COMPONENT_SOURCES)
  foreach(_source IN LISTS HOC_SOURCES)
    if(NOT _source MATCHES "\\.cpp$")
      message(FATAL_ERROR "${component}: only host .cpp units belong in OBJECT components: ${_source}")
    endif()
    if(_source IN_LIST _parent_sources OR _source IN_LIST _claimed)
      message(FATAL_ERROR "${component}: duplicate production translation unit ${_source}")
    endif()
    list(APPEND _claimed "${_source}")
  endforeach()
  set_property(GLOBAL PROPERTY GENERATIVEQC_HOST_COMPONENT_SOURCES "${_claimed}")

  add_library(${component} OBJECT ${HOC_SOURCES})
  set_target_properties(${component} PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_include_directories(${component} PRIVATE
    "$<TARGET_PROPERTY:${parent},INCLUDE_DIRECTORIES>")
  target_compile_definitions(${component} PRIVATE
    "$<TARGET_PROPERTY:${parent},COMPILE_DEFINITIONS>")
  target_compile_options(${component} PRIVATE
    "$<TARGET_PROPERTY:${parent},COMPILE_OPTIONS>")
  target_link_libraries(${component} PRIVATE Threads::Threads)

  # The shared/wheel CUDA parent can obtain toolkit includes through its
  # link interfaces; OBJECT compilation has no such implicit link inheritance.
  if(GENERATIVEQC_ENABLE_CUDA)
    target_include_directories(${component} PRIVATE
      ${GENERATIVEQC_CUDA_TOOLKIT_INCLUDE_DIRS})
  endif()
  foreach(_generator IN LISTS HOC_CODEGEN)
    if(NOT TARGET ${_generator})
      message(FATAL_ERROR "${component}: missing generated-header owner ${_generator}")
    endif()
    add_dependencies(${component} ${_generator})
  endforeach()
  if(GENERATIVEQC_ENABLE_CXX_PCH)
    target_precompile_headers(${component} PRIVATE
      "$<$<COMPILE_LANGUAGE:CXX>:${CMAKE_CURRENT_SOURCE_DIR}/src/pch.hpp>")
  endif()
  target_sources(${parent} PRIVATE $<TARGET_OBJECTS:${component}>)
endfunction()

function(generativeqc_add_cpu_component_object_targets target)
  generativeqc_add_host_object_component(${target} generativeqc_ecp_gaussian_cpu
    SOURCES
      src/integrals/ecp_gaussian.cpp
      ${GENERATIVEQC_ECP_GAUSSIAN_SOURCES}
    CODEGEN generativeqc_ecp_codegen generativeqc_ecp_gaussian_codegen)
  generativeqc_add_host_object_component(${target} generativeqc_cpu_scf_solver
    SOURCES
      src/scf/reference/linalg.cpp
      src/scf/solver/proposal_control.cpp
      src/scf/solver/eigen_frame.cpp
      src/scf/solver/cpu_target_eigen.cpp
      src/scf/solver/final_state.cpp
      src/scf/solver/warm_subspace.cpp
      src/solver/cpu/prepared_spectral.cpp)
  generativeqc_add_host_object_component(${target} generativeqc_cpu_basis_integrals
    SOURCES
      src/molecule/basis.cpp
      src/integrals/minao_basis.cpp
      src/integrals/density_fitting_metric.cpp)
  generativeqc_add_host_object_component(${target} generativeqc_host_integrals
    SOURCES
      src/integrals/s_integrals.cpp
      src/integrals/periodic_ecp.cpp
      src/integrals/periodic_gaussian.cpp
      src/integrals/s_integrals_df.cpp
      src/integrals/s_integrals_derivatives.cpp
      src/integrals/external_electrostatics.cpp
      src/integrals/generated_df_cpu.cpp
      src/integrals/generated_df_derivatives_cpu.cpp
      src/integrals/ecp.cpp
      src/integrals/ecp_f12_catalog.cpp
      src/integrals/x2c_1e.cpp
      src/integrals/ecp_direction.cpp
      src/integrals/ecp_curvature.cpp
      src/integrals/stationary_component_contract.cpp
    CODEGEN
      generativeqc_eri_cpu_codegen
      generativeqc_one_electron_st_cpu_codegen
      generativeqc_stationary_cpu_dispatch_codegen
      generativeqc_cpu_coulomb_derivative_codegen
      generativeqc_nuclear_repulsion_codegen
      generativeqc_df_values_cpu_codegen
      generativeqc_df_derivatives_cpu_codegen
      generativeqc_ecp_codegen)
  generativeqc_add_host_object_component(${target} generativeqc_host_scf
    SOURCES
      src/scf/density_factor.cpp
      src/scf/df_response_weights.cpp
      src/scf/fock_build.cpp
      src/solver/orbital_stability.cpp
      src/scf/fock_provider.cpp
      src/scf/fock_execution.cpp
      src/scf/stationary_integral_gradient.cpp
      src/scf/solver/diis.cpp
      src/scf/solver/mean_field_driver.cpp
      src/solver/cpu/johnson_broyden.cpp
      src/scf/gradient/hf_gradient.cpp
      src/scf/reference/mean_field.cpp
      src/scf/initial_guess/density.cpp
      src/scf/occupied_projection.cpp
      src/scf/initial_guess/minao.cpp
      src/scf/initial_guess/huckel.cpp
      src/scf/preliminary_guess.cpp
      src/tensor/symmetric_matrix_function.cpp
    CODEGEN
      generativeqc_scf_array_cpu_codegen
      generativeqc_broyden_cpu_codegen
      generativeqc_stationary_integral_weights_codegen
      generativeqc_native_range_force_codegen)
  generativeqc_add_host_object_component(${target} generativeqc_host_dft
    SOURCES
      src/dft/ao_grid.cpp
      src/dft/cosx_reference.cpp
      src/dft/bridge.cpp
      src/dft/grid.cpp
      src/dft/rks.cpp
      src/dft/periodic_response.cpp
      src/dft/periodic_rks.cpp
      src/dft/uks.cpp
      src/dft/xc.cpp
      src/dft/dispersion/d3_runtime.cpp
      src/dft/dispersion/d4_table_data.cpp
      src/dft/dispersion/d4_runtime.cpp
      src/dft/dispersion/periodic_dispersion.cpp
      src/dft/nonlocal_correlation/vv10_runtime.cpp
      src/dft/nonlocal_correlation/vv10_integration.cpp
    CODEGEN
      generativeqc_xc_cpu_codegen
      generativeqc_quadrature_codegen
      generativeqc_dispersion_scalar_codegen
      generativeqc_d3_codegen
      generativeqc_d4_derivative_codegen
      # d4_reference.hpp includes the shared method-parameter constants.
      generativeqc_method_parameters_codegen
      generativeqc_nonlocal_pair_codegen
      generativeqc_libxc_semilocal_cpu_codegen)
  if(GENERATIVEQC_ENABLE_CUDA)
    # rks.cpp transitively includes generated_split_hybrid_registry.cuh via
    # global_hybrid_composition.hpp when CUDA is enabled.
    add_dependencies(generativeqc_host_dft generativeqc_split_hybrid_registry_codegen)
  endif()
  generativeqc_add_host_object_component(${target} generativeqc_host_posthf_cc
    SOURCES
      src/cc/solver.cpp
      src/cc/lambda_response.cpp
      src/cc/triples_response.cpp
      src/cc/triples_fock_response.cpp
      src/cc/rccsdt_force.cpp
      src/cc/uccsd_solver.cpp
      src/cc/uccsd_force.cpp
      src/posthf/ks_pt2.cpp
      src/posthf/mp2_derivative_common.cpp
      src/posthf/mp2_derivative_cpu.cpp
      src/posthf/mp2_energy.cpp
      src/posthf/ump2_energy.cpp
      src/posthf/ump2_force.cpp
      src/posthf/df_interaction_source.cpp
      src/posthf/mp2_force.cpp
      src/posthf/mp2_gradient.cpp
      src/posthf/native_provider.cpp
      src/response/native_gmres.cpp
      src/response/resident_gmres.cpp
    CODEGEN
      generativeqc_rccsd_cpu_codegen
      generativeqc_uccsd_cpu_codegen
      generativeqc_nuclear_repulsion_codegen
      generativeqc_df_ao_codegen
      # df_plan.hpp -> hoisted -> core -> native generated headers.
      generativeqc_df_ccsd_native_codegen
      generativeqc_df_ccsd_core_codegen
      generativeqc_df_ccsd_hoisted_codegen
      generativeqc_triples_fock_cpu_codegen
      generativeqc_df_mo_source_codegen)
endfunction()
