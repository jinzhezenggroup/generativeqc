include_guard(GLOBAL)

# Resolve the installed standalone generative_compiler package so generated-source
# DEPENDS track extracted TensorIR / Array API / common modules accurately.
if(NOT Python3_EXECUTABLE)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
endif()
execute_process(
  COMMAND "${Python3_EXECUTABLE}" -c "import pathlib, sys; sys.path.insert(0, '${CMAKE_CURRENT_LIST_DIR}/../python'); import generativeqc_compiler, generative_compiler; print(pathlib.Path(generative_compiler.__file__).resolve().parent)"
  OUTPUT_VARIABLE GENERATIVE_COMPILER_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE _generative_compiler_dir_rc
)
if(NOT _generative_compiler_dir_rc EQUAL 0 OR NOT EXISTS "${GENERATIVE_COMPILER_DIR}")
  message(FATAL_ERROR "Unable to locate standalone generative_compiler package via ${Python3_EXECUTABLE}")
endif()

# Track all canonical layered Python sources inside generative_compiler
# (ir/, ad/, opt/, low_ir/, backends/, common/, tensor/) so incremental CMake
# builds invalidate even when codegen imports through tensor/*.py shims.
file(GLOB_RECURSE GENERATIVE_COMPILER_CANONICAL_SOURCES CONFIGURE_DEPENDS
     "${GENERATIVE_COMPILER_DIR}/tensor/*.py"
     "${GENERATIVE_COMPILER_DIR}/ir/*.py"
     "${GENERATIVE_COMPILER_DIR}/ad/*.py"
     "${GENERATIVE_COMPILER_DIR}/opt/*.py"
     "${GENERATIVE_COMPILER_DIR}/low_ir/*.py"
     "${GENERATIVE_COMPILER_DIR}/backends/*.py"
     "${GENERATIVE_COMPILER_DIR}/common/*.py")

# Project-level generated-source declarations. The generic command mechanics
# live in GenerativeQCGenerated.cmake; this file owns generator inputs/outputs and the
# target(s) that consume each generated family.
function(generativeqc_register_named_ks_catalog target)
  # Method identities include source families the generator does not import.
  # Keep those provenance inputs explicit rather than relying on its depfile.
  file(GLOB_RECURSE _generativeqc_named_ks_inputs CONFIGURE_DEPENDS
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/common/*.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/common/*.json"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/*.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/*.json"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/*.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/dft/*.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/*.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/*.json")
  generativeqc_register_generated_sources(
    NAME generativeqc_named_ks_catalog_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_cli_method_catalog.py"
    OUTPUTS "${CMAKE_CURRENT_BINARY_DIR}/generated/native_method_catalog.hpp"
    DEPENDS ${_generativeqc_named_ks_inputs}
            "${CMAKE_CURRENT_SOURCE_DIR}/manifests/public_methods.json"
            "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/__init__.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc/basis.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc/data/r2scan3c/def2-mtzvpp-h-ar.json"
            "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc/data/gqc_rxn3c/ma-def2-svp-pol.json"
    ARGS --output "${CMAKE_CURRENT_BINARY_DIR}/generated/native_method_catalog.hpp"
    COMMENT "Generating the shared MethodIR-owned native KS catalog")
endfunction()

macro(generativeqc_register_host_generated_sources target)
  # Host profile admission consumes these compiler-owned domain bounds even
  # when no CUDA backend is built. The emitted header is device-independent.
  set(GENERATIVEQC_DIRECT_RESIDENT_PSSS_SCHEDULE_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_direct_resident_psss_schedule.cuh")
  generativeqc_register_generated_sources(
    NAME generativeqc_direct_resident_psss_schedule_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen.py"
    OUTPUTS "${GENERATIVEQC_DIRECT_RESIDENT_PSSS_SCHEDULE_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/direct_resident_schedule.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/cuda_schedule.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/shell_spec.py"
    ARGS direct_resident_schedule --output "${GENERATIVEQC_DIRECT_RESIDENT_PSSS_SCHEDULE_HEADER}"
    COMMENT "Generating compiler-owned Direct-HF resident-PSSS schedule")

  generativeqc_register_named_ks_catalog(${target})
  foreach(_method IN ITEMS M06-2X MN15)
    string(TOLOWER "${_method}" _stem)
    string(REPLACE "-" "_" _stem "${_stem}")
    set(_host_point "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_${_stem}_stationary_host.hpp")
    generativeqc_register_generated_sources(
      TARGET ${target}
      ADD_TO_TARGET
      GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_xc_split_hybrid_stationary.py"
      OUTPUTS "${_host_point}"
      DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/split_hybrid_stationary.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/_generated_split_hybrids.py"
      ARGS --method "${_method}" --output "${_host_point}" --value-only --host)
  endforeach()
  # MSVC cl.exe and clang-cl both set MSVC=TRUE (while clang-cl also sets
  # CMAKE_CXX_COMPILER_ID=Clang), so guard GCC/Clang-driver FP flags with
  # if(MSVC) to avoid leaking -ffp-contract=off / -fno-fast-math to clang-cl.
  if(MSVC)
    set(_gqc_cxx_no_fp_contract "/fp:strict")
    set(_gqc_cxx_no_fast_math "/fp:strict")
  else()
    set(_gqc_cxx_no_fp_contract "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-ffp-contract=off>")
    set(_gqc_cxx_no_fast_math "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-fno-fast-math>")
  endif()
  # The continued minority-spin coordinate must match the device point's FP64 rounding.
  set_property(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/src/methods/dft_method_preparation.cpp"
    APPEND PROPERTY COMPILE_OPTIONS "${_gqc_cxx_no_fp_contract}")
  set(_host_range_points "${CMAKE_CURRENT_BINARY_DIR}/generated/host_range_points.cpp")
  generativeqc_register_generated_sources(
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_host_range_points.py"
    OUTPUTS "${_host_range_points}"
    ARGS --output "${_host_range_points}"
    COMPILE_OPTIONS "${_gqc_cxx_no_fp_contract}")
  generativeqc_register_generated_sources(
    NAME generativeqc_chg_dispersion_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen.py"
    OUTPUTS "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_chg_dispersion.hpp"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/geometry/chg_dispersion.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/expr.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/scalar_c.py"
    ARGS chg_dispersion --output "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_chg_dispersion.hpp"
    COMMENT "Generating shared CPU/CUDA CHG dispersion math, AD, and kernels")
  generativeqc_register_generated_sources(
    NAME generativeqc_gcp_scalar_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen.py"
    OUTPUTS "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_gcp_scalar.hpp"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/geometry/gcp_scalar.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/expr.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/scalar_c.py"
    ARGS gcp_scalar --output "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_gcp_scalar.hpp"
    COMMENT "Generating shared gCP Slater-overlap energies and automatic derivatives")
  generativeqc_register_generated_sources(
    NAME generativeqc_dispersion_scalar_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen.py"
    OUTPUTS "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_dispersion_scalar.hpp"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/geometry/dispersion_scalar.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/expr.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/scalar_c.py"
    ARGS dispersion_scalar --output "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_dispersion_scalar.hpp"
    COMMENT "Generating shared dispersion scalar energies and automatic derivatives")
  if(TARGET generativeqc_gfn2_cuda)
    add_dependencies(generativeqc_gfn2_cuda generativeqc_dispersion_scalar_codegen)
  endif()
  generativeqc_register_generated_sources(
    NAME generativeqc_nuclear_repulsion_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_nuclear_repulsion.py"
    OUTPUTS "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_nuclear_repulsion.hpp"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/nuclear_repulsion.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/expr.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/scalar_c.py"
    ARGS --output "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_nuclear_repulsion.hpp"
    COMMENT "Generating shared nuclear-repulsion energy and coordinate derivatives")
  generativeqc_register_generated_sources(
    NAME generativeqc_basis_catalog_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_cli_basis_pack.py"
    OUTPUTS "${CMAKE_CURRENT_BINARY_DIR}/generated/native_basis_pack.hpp"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/data/basis_pack.json"
    ARGS
      --input "${CMAKE_CURRENT_SOURCE_DIR}/data/basis_pack.json"
      --output "${CMAKE_CURRENT_BINARY_DIR}/generated/native_basis_pack.hpp"
    COMMENT "Generating shared Python-free native basis catalog")
  generativeqc_register_generated_sources(
    NAME generativeqc_matrix_product_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen.py"
    OUTPUTS "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_matrix_product_lowering.hpp"
    DEPENDS
      "${GENERATIVE_COMPILER_DIR}/tensor/matrix_product.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/tensor/structured_scf.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/basis_transform.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/symmetric_rank_k.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/native_lowering.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/lowering.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/ir.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/program.py"
      "${GENERATIVE_COMPILER_DIR}/common/native_lowering.py"
      "${GENERATIVE_COMPILER_DIR}/common/lowering_provider.py"
      "${GENERATIVE_COMPILER_DIR}/common/lowering_contract.py"
    ARGS matrix_product_cuda --output "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_matrix_product_lowering.hpp"
    COMMENT "Generating canonical matrix-product lowering portfolios")
  set(_generativeqc_history_dependencies
      "${GENERATIVE_COMPILER_DIR}/tensor/ordered_history.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/ordered_history_artifacts.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/ordered_history_emit.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/ordered_history_gram.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/scalar_cpp.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/ir.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/program.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/optimize.py"
      "${GENERATIVE_COMPILER_DIR}/common/lowering_contract.py"
      "${GENERATIVE_COMPILER_DIR}/common/lowering_provider.py"
      "${GENERATIVE_COMPILER_DIR}/common/precision.py"
      "${GENERATIVE_COMPILER_DIR}/common/provenance.py"
      "${GENERATIVE_COMPILER_DIR}/common/schedule.py")
  set(_generativeqc_broyden_cpu_outputs)
  foreach(_phase helpers window gram correction)
    list(APPEND _generativeqc_broyden_cpu_outputs
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_broyden_cpu_${_phase}.inc")
  endforeach()
  list(APPEND _generativeqc_broyden_cpu_outputs
    "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_broyden_cpu_identity.json")
  generativeqc_register_generated_sources(
    NAME generativeqc_broyden_cpu_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_ordered_history_native.py"
    OUTPUTS ${_generativeqc_broyden_cpu_outputs}
    DEPENDS ${_generativeqc_history_dependencies}
      "${GENERATIVE_COMPILER_DIR}/tensor/broyden_cpu_lowering.py"
    ARGS --output-directory "${CMAKE_CURRENT_BINARY_DIR}/generated" --backend cpu
    COMMENT "Generating shared CPU Johnson-Broyden algebra")

  if(TARGET generativeqc_gfn2_cuda)
    set(_generativeqc_history_cuda_outputs)
    foreach(_phase helpers window gram correction)
      list(APPEND _generativeqc_history_cuda_outputs
        "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_gfn2_history_cuda_${_phase}.inc")
    endforeach()
    list(APPEND _generativeqc_history_cuda_outputs
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_gfn2_history_cuda_identity.json")
    generativeqc_register_generated_sources(
      NAME generativeqc_ordered_history_codegen
      GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_ordered_history_native.py"
      OUTPUTS ${_generativeqc_history_cuda_outputs}
      DEPENDS ${_generativeqc_history_dependencies}
        "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/gfn2_history_lowering.py"
      ARGS --output-directory "${CMAKE_CURRENT_BINARY_DIR}/generated" --backend cuda
      COMMENT "Generating retained GFN2 CUDA ordered-history algebra")
    add_dependencies(generativeqc_gfn2_cuda generativeqc_ordered_history_codegen)
  endif()

  generativeqc_register_generated_sources(
    NAME generativeqc_solver_lowering_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_solver_lowering.py"
    OUTPUTS "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_solver_lowering.hpp"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/src/scf/cuda/eigensolver.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/solver/generalized_eigen.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/solver/cuda/generalized_eigen.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/solver/cuda/generalized_eigen.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/tensor/cuda_square_linalg.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/solver/cuda/symmetric_eigen_provider.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/solver/cuda/cusolver_compat.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/solver/cuda/symmetric_eigen_provider.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/solver/cuda/symmetric_eigen_handles.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/solver/cuda/symmetric_eigen_handles.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/solver/cuda/symmetric_eigen_workspace.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/solver/cuda/symmetric_eigen_workspace.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/scf/cuda_eigensolver_policy.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/scf/cuda/eigensolver.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/scf/cuda/eigensolver_kernels.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/scf/cuda/eigensolver_types.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/scf/cuda/eigensolver_kernels.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/scf/cuda/matrix_index.cuh"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/scf/eigensolver_workspace.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/runtime/lowering_binding.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/runtime/execution_precision.hpp"
      "${GENERATIVE_COMPILER_DIR}/common/solver_lowering.py"
      "${GENERATIVE_COMPILER_DIR}/common/library.py"
    ARGS --output "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_solver_lowering.hpp"
    COMMENT "Generating shared symmetric eigensolver lowering portfolio")

  generativeqc_register_generated_sources(
    NAME generativeqc_stationary_integral_weights_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_stationary_integral_weights.py"
    OUTPUTS "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_stationary_integral_weights.hpp"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/stationary_gradient.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/stationary_cuda.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/cuda_inline.py"
    ARGS --output "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_stationary_integral_weights.hpp"
    COMMENT "Generating shared stationary integral AD weights")

  if(GENERATIVEQC_ENABLE_STATIONARY_CPU_FORCE_AOT)
    set(GENERATIVEQC_STATIONARY_CPU_AOT_DIRECTORY
        "${CMAKE_CURRENT_BINARY_DIR}/generated/stationary_cpu_derivatives")
    set(GENERATIVEQC_STATIONARY_CPU_AOT_SOURCES)
    foreach(_generativeqc_stationary_cpu_shard RANGE 0 45)
      list(APPEND GENERATIVEQC_STATIONARY_CPU_AOT_SOURCES
           "${GENERATIVEQC_STATIONARY_CPU_AOT_DIRECTORY}/generativeqc_stationary_cpu_derivative_${_generativeqc_stationary_cpu_shard}.cpp")
    endforeach()
    generativeqc_register_generated_sources(
      NAME generativeqc_stationary_cpu_derivatives_codegen
      TARGET ${target}
      ADD_TO_TARGET
      GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_stationary_cpu_derivative_aot.py"
      OUTPUTS ${GENERATIVEQC_STATIONARY_CPU_AOT_SOURCES}
      DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/expr.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/first_derivative_native.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/first_derivative_schedule.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/one_electron_derivatives.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/range_separation.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/scalar_c.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/shell_spec.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/weighted_eri.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/weighted_eri_cuda.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/weighted_eri_native.py"
      ARGS --output-directory "${GENERATIVEQC_STATIONARY_CPU_AOT_DIRECTORY}"
      COMPILE_OPTIONS "${_gqc_cxx_no_fp_contract}"
      COMMENT "Generating packaged stationary CPU s/p/d derivative inventory")
  endif()

  set(_generativeqc_stationary_dispatch_enabled 0)
  if(GENERATIVEQC_ENABLE_STATIONARY_CPU_FORCE_AOT)
    set(_generativeqc_stationary_dispatch_enabled 1)
  endif()
  generativeqc_register_generated_sources(
    NAME generativeqc_stationary_cpu_dispatch_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_stationary_cpu_derivative_dispatch.py"
    OUTPUTS "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_stationary_cpu_derivative_dispatch.hpp"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/first_derivative_schedule.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/eri_weights.py"
    ARGS --output "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_stationary_cpu_derivative_dispatch.hpp"
         --enabled ${_generativeqc_stationary_dispatch_enabled}
    COMMENT "Generating native bindings to packaged stationary CPU derivatives")

  set(_cpu_coulomb_derivative_outputs "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_cpu_coulomb_derivative.hpp")
  if(GENERATIVEQC_ENABLE_STATIONARY_CPU_FORCE_AOT)
    list(APPEND _cpu_coulomb_derivative_outputs "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_cpu_coulomb_derivative.cpp")
  endif()
  generativeqc_register_generated_sources(
    NAME generativeqc_cpu_coulomb_derivative_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_cpu_coulomb_derivative.py"
    OUTPUTS ${_cpu_coulomb_derivative_outputs}
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/range_exchange_cpu.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/direct_cartesian_contraction_cuda.py"
    ARGS --output-directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
         --enabled ${_generativeqc_stationary_dispatch_enabled}
    COMPILE_OPTIONS "${_gqc_cxx_no_fp_contract}"
    COMMENT "Packaging shared host full-range s/p/d/f primitive derivatives")

  set(_native_range_force_outputs "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_native_range_force.hpp")
  if(GENERATIVEQC_ENABLE_STATIONARY_CPU_FORCE_AOT)
    list(APPEND _native_range_force_outputs
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_native_range_force.cpp"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_native_short_range_force.cpp")
  endif()
  generativeqc_register_generated_sources(
    NAME generativeqc_native_range_force_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_native_range_force.py"
    OUTPUTS ${_native_range_force_outputs}
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/range_exchange_cpu.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/direct_cartesian_contraction_cuda.py"
    ARGS --output-directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
         --enabled ${_generativeqc_stationary_dispatch_enabled}
    COMPILE_OPTIONS "${_gqc_cxx_no_fp_contract}"
    COMMENT "Packaging shared host range derivative for native forces")

  if(GENERATIVEQC_ENABLE_STATIONARY_CPU_FORCE_AOT)
    generativeqc_register_generated_sources(
      NAME generativeqc_cpu_force_reduction_codegen
      TARGET ${target}
      ADD_TO_TARGET
      GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen.py"
      OUTPUTS "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_cpu_force_reduction.cpp"
      DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/stationary_cpu_reduction.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/stationary_gradient.py"
        "${GENERATIVE_COMPILER_DIR}/tensor/cpu.py"
      ARGS cpu_force_reduction --output "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_cpu_force_reduction.cpp"
      COMPILE_OPTIONS
        "${_gqc_cxx_no_fast_math}"
        "${_gqc_cxx_no_fp_contract}"
        "-I${CMAKE_CURRENT_SOURCE_DIR}/src/tensor"
      COMMENT "Generating bounded ordered CPU force reduction tiles")
  endif()

  if(GENERATIVEQC_ENABLE_STATIONARY_CPU_FORCE_AOT)
    set(GENERATIVEQC_RANGE_DERIVATIVE_CPU_AOT_DIRECTORY
        "${CMAKE_CURRENT_BINARY_DIR}/generated/range_derivative_cpu")
    set(GENERATIVEQC_RANGE_DERIVATIVE_CPU_AOT_SOURCES)
    foreach(_generativeqc_range_family IN ITEMS sr lr)
      foreach(_a RANGE 0 1)
        foreach(_b RANGE 0 1)
          foreach(_c RANGE 0 1)
            foreach(_d RANGE 0 1)
              set(_generativeqc_range_shell "${_a}${_b}${_c}${_d}")
              list(APPEND GENERATIVEQC_RANGE_DERIVATIVE_CPU_AOT_SOURCES
                   "${GENERATIVEQC_RANGE_DERIVATIVE_CPU_AOT_DIRECTORY}/generativeqc_derivative_range_${_generativeqc_range_family}_${_generativeqc_range_shell}_0.cpp")
              if(_generativeqc_range_shell STREQUAL "1111")
                list(APPEND GENERATIVEQC_RANGE_DERIVATIVE_CPU_AOT_SOURCES
                     "${GENERATIVEQC_RANGE_DERIVATIVE_CPU_AOT_DIRECTORY}/generativeqc_derivative_range_${_generativeqc_range_family}_1111_1.cpp")
              endif()
            endforeach()
          endforeach()
        endforeach()
      endforeach()
    endforeach()
    generativeqc_register_generated_sources(
      NAME generativeqc_range_derivative_cpu_aot_codegen
      TARGET ${target}
      ADD_TO_TARGET
      GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_derivative_range_aot.py"
      OUTPUTS ${GENERATIVEQC_RANGE_DERIVATIVE_CPU_AOT_SOURCES}
      DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/manifests/derivative_aot_radials.json"
        "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/derivative_aot_registry.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/weighted_eri.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/weighted_eri_native.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/weighted_eri_cuda.py"
      ARGS
        --output-directory "${GENERATIVEQC_RANGE_DERIVATIVE_CPU_AOT_DIRECTORY}"
        --radial-manifest "${CMAKE_CURRENT_SOURCE_DIR}/manifests/derivative_aot_radials.json"
      COMPILE_OPTIONS "${_gqc_cxx_no_fp_contract}"
      COMMENT "Generating manifest-owned CPU SR/LR derivative programs")
  endif()

  set(GENERATIVEQC_QUADRATURE_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_quadrature.cuh")
  generativeqc_register_generated_sources(
    NAME generativeqc_quadrature_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_quadrature_cuda.py"
    OUTPUTS "${GENERATIVEQC_QUADRATURE_HEADER}"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_atomic_grid.hpp"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/quadrature_cuda.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/grid_response_ir.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/dft/treutler.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/atomic_grid_native.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/dft/data/treutler-lebedev.json"
    ARGS --output "${GENERATIVEQC_QUADRATURE_HEADER}"
    COMMENT "Generating bounded CUDA molecular quadrature")
  set(GENERATIVEQC_DF_EXCHANGE_SCHEDULE_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_exchange_schedule.hpp")
  generativeqc_register_generated_sources(
    NAME generativeqc_df_exchange_schedule_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen.py"
    OUTPUTS "${GENERATIVEQC_DF_EXCHANGE_SCHEDULE_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/df_exchange_schedule.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/df_occupied_gram_cuda.py"
    ARGS df_exchange_schedule --output "${GENERATIVEQC_DF_EXCHANGE_SCHEDULE_HEADER}"
    COMMENT "Generating compiler-owned DF source-reuse schedule")

  generativeqc_register_generated_sources(
    NAME generativeqc_df_coulomb_lowering_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_df_coulomb_lowering.py"
    OUTPUTS "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_coulomb_lowering.hpp"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/src/tensor/cuda_vector_contraction.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/tensor/cuda_vector_contraction.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/tensor/native_contraction.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/runtime/lowering_binding.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/tensor/df_coulomb.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/tensor/df_coulomb_metric.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/metric_lowering.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/contraction_update.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/vector_lowering.py"
    ARGS --output "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_coulomb_lowering.hpp"
    COMMENT "Generating resident Coulomb canonical contraction bindings")

  # The native host policy is built even when CUDA execution is disabled.
  # Generate its CUDA-independent constants once for both build variants.
  set(GENERATIVEQC_ONE_ELECTRON_DERIVATIVE_POLICY_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_one_electron_derivative_policy.cuh")
  generativeqc_register_generated_sources(
    NAME generativeqc_one_electron_derivative_policy_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_one_electron_kernels.py"
    OUTPUTS "${GENERATIVEQC_ONE_ELECTRON_DERIVATIVE_POLICY_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_df_kernels.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/cooperative_schedule.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/one_electron_derivative_policy_cuda.py"
    ARGS --derivatives --derivative-policy-output "${GENERATIVEQC_ONE_ELECTRON_DERIVATIVE_POLICY_HEADER}")

  set(GENERATIVEQC_METHOD_PARAMETERS_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_method_parameters.hpp")
  generativeqc_register_generated_sources(
    NAME generativeqc_method_parameters_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_method_parameters.py"
    OUTPUTS "${GENERATIVEQC_METHOD_PARAMETERS_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/method_parameters.json"
    ARGS
      --source "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/method_parameters.json"
      --cpp-output "${GENERATIVEQC_METHOD_PARAMETERS_HEADER}"
    COMMENT "Generating audited method parameter constants")

  set(GENERATIVEQC_D4_DERIVATIVE_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_d4_derivative.hpp")
  generativeqc_register_generated_sources(
    NAME generativeqc_d4_derivative_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen.py"
    OUTPUTS "${GENERATIVEQC_D4_DERIVATIVE_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/d4_derivative.py"
      "${GENERATIVE_COMPILER_DIR}/common/provenance.py"
    ARGS d4_derivative --output "${GENERATIVEQC_D4_DERIVATIVE_HEADER}"
    COMMENT "Generating compiler-owned D4 EEQ derivative lowering")

  set(GENERATIVEQC_D3_DATA_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/d3_data.hpp")
  generativeqc_register_generated_sources(
    NAME generativeqc_d3_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generativeqc_d3/generate_native_data.py"
    OUTPUTS "${GENERATIVEQC_D3_DATA_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/data/parameters/d3_production.bin"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/common/d3_data.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/manifests/xtbloom-d3.json"
    ARGS --output "${GENERATIVEQC_D3_DATA_HEADER}"
    COMMENT "Generating pinned compact D3(BJ) tables")
  set(GENERATIVEQC_ONE_ELECTRON_ST_CPU_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_one_electron_st_cpu.hpp")
  generativeqc_register_generated_sources(
    NAME generativeqc_one_electron_st_cpu_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_one_electron_kernels.py"
    OUTPUTS "${GENERATIVEQC_ONE_ELECTRON_ST_CPU_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_df_kernels.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/one_electron_cpu.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/one_electron_cuda.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/one_electron_recurrence.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/recurrence_cpp.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/recurrence_ir.py"
    ARGS --cpu-st-output "${GENERATIVEQC_ONE_ELECTRON_ST_CPU_HEADER}")

  set(GENERATIVEQC_ERI_CPU_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_eri_cpu.hpp")
  generativeqc_register_generated_sources(
    NAME generativeqc_eri_cpu_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_eri_cpu.py"
    OUTPUTS "${GENERATIVEQC_ERI_CPU_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/eri_cpu.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/eri_cpu_recurrence.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/recurrence_cpp.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/recurrence_ir.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/shell_class.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/scalar_c.py"
    ARGS --output "${GENERATIVEQC_ERI_CPU_HEADER}"
    COMMENT "Generating shared-DAG CPU s/p/d ERI values")

  set(GENERATIVEQC_DF_VALUE_CPU_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_values_cpu.hpp")
  generativeqc_register_generated_sources(
    NAME generativeqc_df_values_cpu_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_df_kernels.py"
    OUTPUTS "${GENERATIVEQC_DF_VALUE_CPU_HEADER}"
    ARGS
      --cpu
      --output "${GENERATIVEQC_DF_VALUE_CPU_HEADER}")

  set(GENERATIVEQC_DF_DERIVATIVE_CPU_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_derivatives_cpu.hpp")
  generativeqc_register_generated_sources(
    NAME generativeqc_df_derivatives_cpu_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_df_kernels.py"
    OUTPUTS "${GENERATIVEQC_DF_DERIVATIVE_CPU_HEADER}"
    ARGS
      --derivatives
      --cpu
      --output "${GENERATIVEQC_DF_DERIVATIVE_CPU_HEADER}")

  set(GENERATIVEQC_XC_CPU_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/xc_cpu_generated.hpp")
  generativeqc_register_generated_sources(
    NAME generativeqc_xc_cpu_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_xc_cpu.py"
    OUTPUTS "${GENERATIVEQC_XC_CPU_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/semilocal_codegen.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/gqc_rxn3c.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/gqc_rxn3c_stationary.py"
    ARGS --output "${GENERATIVEQC_XC_CPU_HEADER}")

  set(GENERATIVEQC_LIBXC_SEMILOCAL_CPU_DIRECTORY
      "${CMAKE_CURRENT_BINARY_DIR}/generated/libxc_semilocal_cpu")
  # CPU expression identities bind the same compiler/data inventory as CUDA,
  # even files not imported by this generator. Keep incremental builds from
  # pairing a stale CPU descriptor with a freshly regenerated CUDA descriptor.
  file(GLOB_RECURSE _generativeqc_libxc_cpu_science_inputs CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/common/*.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/common/*.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/*.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/*.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/*.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/*.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/upstream/libxc-fulltree/7.0.0/*")
  list(APPEND _generativeqc_libxc_cpu_science_inputs
    "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/__init__.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/upstream/libxc/7.0.0/functionals.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/upstream/libxc/7.0.0/work_mgga_inc.c")
  set(GENERATIVEQC_LIBXC_SEMILOCAL_CPU_SOURCES
      "${GENERATIVEQC_LIBXC_SEMILOCAL_CPU_DIRECTORY}/generated_libxc_semilocal_registry.hpp"
      "${GENERATIVEQC_LIBXC_SEMILOCAL_CPU_DIRECTORY}/generated_libxc_semilocal_registry.cpp")
  foreach(_generativeqc_libxc_semilocal_shard RANGE 0 7)
    list(APPEND GENERATIVEQC_LIBXC_SEMILOCAL_CPU_SOURCES
         "${GENERATIVEQC_LIBXC_SEMILOCAL_CPU_DIRECTORY}/generated_libxc_semilocal_${_generativeqc_libxc_semilocal_shard}.cpp")
  endforeach()
  generativeqc_register_generated_sources(
    NAME generativeqc_libxc_semilocal_cpu_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_libxc_semilocal_cpu_registry.py"
    OUTPUTS ${GENERATIVEQC_LIBXC_SEMILOCAL_CPU_SOURCES}
    DEPENDS
      ${_generativeqc_libxc_cpu_science_inputs}
      "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_libxc_semilocal_cpu_registry.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/expr.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/scalar_c.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/automatic_point.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/automatic_semilocal.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/bulk_runtime.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/libxc_blacklist.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/libxc_bulk.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/libxc_bulk_capabilities.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/libxc_bulk_catalog.json"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/libxc_maple.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/libxc_work.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/spec.py"
    ARGS --output-directory "${GENERATIVEQC_LIBXC_SEMILOCAL_CPU_DIRECTORY}"
    COMPILE_OPTIONS "${_gqc_cxx_no_fp_contract}"
    COMMENT "Generating automatic Libxc CPU semilocal registry")

  generativeqc_register_generated_sources(
    NAME generativeqc_weighted_gram_cpu_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_weighted_gram_native.py"
    OUTPUTS "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_weighted_gram_native.hpp"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/tensor/scf.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/weighted_gram.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/weighted_gram_emit.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/native_lowering.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/tensor/weighted_gram.hpp"
    ARGS --output "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_weighted_gram_native.hpp"
    COMMENT "Generating shared checked weighted-Gram scalar stages")

  set(GENERATIVEQC_SCF_ARRAY_CPU_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_scf_array_native.hpp")
  generativeqc_register_generated_sources(
    NAME generativeqc_scf_array_cpu_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_scf_array_native.py"
    OUTPUTS "${GENERATIVEQC_SCF_ARRAY_CPU_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/array_api/scf.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/history_combination.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/tensor/scf.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/weighted_gram.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/weighted_gram_emit.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/native_lowering.py"
    ARGS --output "${GENERATIVEQC_SCF_ARRAY_CPU_HEADER}"
    COMMENT "Generating Array frontend SCF CPU tensor helpers")

  if(GENERATIVEQC_ENABLE_CUDA)
    generativeqc_register_generated_sources(
      NAME generativeqc_integral_ad_codegen
      TARGET ${target}
      GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen.py"
      OUTPUTS "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_integral_ad.cuh"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/rhf_integral_ad.py"
      ARGS integral_ad --output "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_integral_ad.cuh"
      COMMENT "Generating explicit-integral HF CUDA contractions")
    set(GENERATIVEQC_SCF_DENSITY_CUDA_HEADER
        "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_scf_density_cuda.cuh")
    generativeqc_register_generated_sources(
      NAME generativeqc_scf_diis_cuda_codegen
      TARGET ${target}
      GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_scf_array_native.py"
      OUTPUTS "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_scf_diis_cuda.cuh"
      DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/tensor/scf.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/array_api/scf.py"
        "${GENERATIVE_COMPILER_DIR}/tensor/history_combination.py"
      ARGS --backend cuda-diis --output
        "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_scf_diis_cuda.cuh"
      COMMENT "Generating shared ordered CUDA history contractions")
    generativeqc_register_generated_sources(
      NAME generativeqc_scf_density_cuda_codegen
      TARGET ${target}
      GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen.py"
      OUTPUTS "${GENERATIVEQC_SCF_DENSITY_CUDA_HEADER}"
      DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/tensor/scf.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/weighted_gram.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/weighted_gram_emit.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/native_lowering.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/tensor/scf_cuda.py"
      ARGS scf_density_cuda --output "${GENERATIVEQC_SCF_DENSITY_CUDA_HEADER}"
      COMMENT "Generating compiler-owned CUDA SCF density kernel")
  endif()

  set(GENERATIVEQC_NONLOCAL_PAIR_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_nonlocal_pair_native.hpp")
  set(GENERATIVEQC_NONLOCAL_METHOD_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_nonlocal_method_parameters.hpp")
  generativeqc_register_generated_sources(
    NAME generativeqc_nonlocal_pair_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_nonlocal_pair_native.py"
    OUTPUTS "${GENERATIVEQC_NONLOCAL_PAIR_HEADER}" "${GENERATIVEQC_NONLOCAL_METHOD_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/nonlocal_pair.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/nonlocal_pair_cuda.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/common/nonlocal_correlation.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/nonlocal_correlation.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/scalar_cpp.py"
    ARGS --output "${GENERATIVEQC_NONLOCAL_PAIR_HEADER}"
         --method-parameters "${GENERATIVEQC_NONLOCAL_METHOD_HEADER}"
    COMMENT "Generating shared CPU/CUDA nonlocal correlation pair algebra")

  set(GENERATIVEQC_GFN2_PAIR_CPU_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_gfn2_pair_native.hpp")
  generativeqc_register_generated_sources(
    NAME generativeqc_gfn2_pair_cpu_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_gfn2_pair_native.py"
    OUTPUTS "${GENERATIVEQC_GFN2_PAIR_CPU_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/geometry/gfn2_pair.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/ad_program.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/scalar_cpp.py"
    ARGS --output "${GENERATIVEQC_GFN2_PAIR_CPU_HEADER}"
    COMMENT "Generating compiler-owned GFN2 CPU pair kernels")

  set(GENERATIVEQC_GFN1_NATIVE_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_gfn1_native.hpp")
  generativeqc_register_generated_sources(
    NAME generativeqc_gfn1_native_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_gfn1_native.py"
    OUTPUTS "${GENERATIVEQC_GFN1_NATIVE_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/geometry/_gfn1_data.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/geometry/gfn1_runtime.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/gfn1_es3.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/onsite_third_order.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/ad_program.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/scalar_cpp.py"
    ARGS --output "${GENERATIVEQC_GFN1_NATIVE_HEADER}"
    COMMENT "Generating compiler-owned GFN1 native pair, halogen, and ES3 kernels")

  set(GENERATIVEQC_GFN2_AES2_CPU_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_gfn2_aes2_native.hpp")
  generativeqc_register_generated_sources(
    NAME generativeqc_gfn2_aes2_cpu_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_gfn2_aes2_native.py"
    OUTPUTS "${GENERATIVEQC_GFN2_AES2_CPU_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/gfn2_aes2.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/gfn2_aes2_schedule.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/ad_program.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/scalar_cpp.py"
    ARGS --cpu-output "${GENERATIVEQC_GFN2_AES2_CPU_HEADER}"
    COMMENT "Generating compiler-owned GFN2 AES2 CPU kernels")

  set(GENERATIVEQC_GFN2_ES2_NATIVE_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_gfn2_es2_native.hpp")
  generativeqc_register_generated_sources(
    NAME generativeqc_gfn2_es2_native_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_gfn2_es2_native.py"
    OUTPUTS "${GENERATIVEQC_GFN2_ES2_NATIVE_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/gfn2_es2_runtime.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/ad_program.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/scalar_cpp.py"
    ARGS --output "${GENERATIVEQC_GFN2_ES2_NATIVE_HEADER}"
    COMMENT "Generating compiler-owned GFN2 ES2 scalar kernels")

  set(GENERATIVEQC_GFN2_EXTERNAL_POINT_CHARGE_FORCE_NATIVE_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_gfn2_external_point_charge_force.hpp")
  generativeqc_register_generated_sources(
    NAME generativeqc_gfn2_external_point_charge_force_native_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_gfn2_external_point_charge_force.py"
    OUTPUTS "${GENERATIVEQC_GFN2_EXTERNAL_POINT_CHARGE_FORCE_NATIVE_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/gfn2_external_point_charge_force.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/ad_program.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/scalar_cpp.py"
    ARGS --output "${GENERATIVEQC_GFN2_EXTERNAL_POINT_CHARGE_FORCE_NATIVE_HEADER}"
    COMMENT "Generating compiler-owned GFN2 external point-charge force response")

  set(GENERATIVEQC_GFN2_H0_NATIVE_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_gfn2_h0_native.hpp")
  generativeqc_register_generated_sources(
    NAME generativeqc_gfn2_h0_native_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_gfn2_h0_native.py"
    OUTPUTS "${GENERATIVEQC_GFN2_H0_NATIVE_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/gfn2_h0_force_runtime.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/gfn2_h0_force_schedule.py"
      "${GENERATIVE_COMPILER_DIR}/common/schedule.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/ad_program.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/scalar_cpp.py"
    ARGS --output "${GENERATIVEQC_GFN2_H0_NATIVE_HEADER}"
    COMMENT "Generating compiler-owned GFN2 CPU/CUDA H0 values and adjoints")
  if(TARGET generativeqc_gfn2_cuda)
    add_dependencies(generativeqc_gfn2_cuda generativeqc_gfn2_h0_native_codegen)
  endif()

  set(GENERATIVEQC_GFN2_SPIN_NATIVE_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_gfn2_spin_native.hpp")
  generativeqc_register_generated_sources(
    NAME generativeqc_gfn2_spin_native_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_gfn2_spin_native.py"
    OUTPUTS "${GENERATIVEQC_GFN2_SPIN_NATIVE_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/gfn2_spin_runtime.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/ad_program.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/scalar_cpp.py"
    ARGS --output "${GENERATIVEQC_GFN2_SPIN_NATIVE_HEADER}"
    COMMENT "Generating compiler-owned GFN2 CPU/CUDA spin energy/potential")
  if(TARGET generativeqc_gfn2_cuda)
    add_dependencies(generativeqc_gfn2_cuda generativeqc_gfn2_spin_native_codegen)
  endif()

  set(GENERATIVEQC_GFN2_ES3_NATIVE_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_gfn2_es3_native.cuh")
  generativeqc_register_generated_sources(
    NAME generativeqc_gfn2_es3_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_gfn2_es3_native.py"
    OUTPUTS "${GENERATIVEQC_GFN2_ES3_NATIVE_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/gfn2_es3_runtime.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/ad_program.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/scalar_cpp.py"
    ARGS --output "${GENERATIVEQC_GFN2_ES3_NATIVE_HEADER}"
    COMMENT "Generating compiler-owned GFN2 ES3 shell energy/potential")
  if(TARGET generativeqc_gfn2_cuda)
    add_dependencies(generativeqc_gfn2_cuda generativeqc_gfn2_es3_codegen)
    target_include_directories(
      generativeqc_gfn2_cuda PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
  endif()

  set(GENERATIVEQC_GFN2_SCC_FREE_ENERGY_NATIVE_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_gfn2_scc_free_energy_native.hpp")
  generativeqc_register_generated_sources(
    NAME generativeqc_gfn2_scc_free_energy_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_gfn2_scc_free_energy_native.py"
    OUTPUTS "${GENERATIVEQC_GFN2_SCC_FREE_ENERGY_NATIVE_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/gfn2_scc_free_energy_runtime.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/scalar_cpp.py"
    ARGS --output "${GENERATIVEQC_GFN2_SCC_FREE_ENERGY_NATIVE_HEADER}"
    COMMENT "Generating compiler-owned GFN2 SCC internal/free-energy composition")
  if(TARGET generativeqc_gfn2_cuda)
    add_dependencies(generativeqc_gfn2_cuda generativeqc_gfn2_scc_free_energy_codegen)
    target_include_directories(
      generativeqc_gfn2_cuda PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
  endif()

  set(GENERATIVEQC_GFN2_ELECTRONIC_CPU_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_gfn2_electronic_native.hpp")
  generativeqc_register_generated_sources(
    NAME generativeqc_gfn2_electronic_cpu_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_gfn2_electronic_native.py"
    OUTPUTS "${GENERATIVEQC_GFN2_ELECTRONIC_CPU_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/gfn2_electronic_runtime.py"
      "${GENERATIVE_COMPILER_DIR}/common/provenance.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/ad_program.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/scalar_cpp.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/tensor/scf.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/weighted_gram.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/weighted_gram_emit.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/native_lowering.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/tensor/scf_cuda.py"
    ARGS --output "${GENERATIVEQC_GFN2_ELECTRONIC_CPU_HEADER}"
    COMMENT "Generating compiler-owned GFN2 CPU electronic kernels")

  file(GLOB GENERATIVEQC_RCCSD_GENERATOR_INPUTS CONFIGURE_DEPENDS
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/cc/*.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/tools/generativeqc_cc/*.py")
  list(APPEND GENERATIVEQC_RCCSD_GENERATOR_INPUTS
       "${GENERATIVE_COMPILER_DIR}/common/precision.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/cc_denominators.py"
       "${GENERATIVE_COMPILER_DIR}/tensor/complexity.py"
       "${GENERATIVE_COMPILER_DIR}/tensor/materialization.py"
       "${GENERATIVE_COMPILER_DIR}/tensor/native_dynamic.py"
       "${GENERATIVE_COMPILER_DIR}/tensor/native_dynamic_common.py"
       "${GENERATIVE_COMPILER_DIR}/tensor/native_dynamic_cpu.py"
       "${GENERATIVE_COMPILER_DIR}/tensor/native_dynamic_cuda.py"
       "${GENERATIVE_COMPILER_DIR}/tensor/optimize.py"
       "${GENERATIVE_COMPILER_DIR}/tensor/precision.py"
       "${GENERATIVE_COMPILER_DIR}/tensor/scalar_cpp.py")
  set(GENERATIVEQC_GFN2_SDQ_CPU_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_gfn2_sdq_native.hpp")
  generativeqc_register_generated_sources(
    NAME generativeqc_gfn2_sdq_cpu_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_gfn2_sdq_native.py"
    OUTPUTS "${GENERATIVEQC_GFN2_SDQ_CPU_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/gfn2_sdq.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/gfn2_sdq_cpu.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/gfn2_sdq_recurrence.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/recurrence_cpp.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/recurrence_ir.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/one_electron_values.py"
    ARGS --output "${GENERATIVEQC_GFN2_SDQ_CPU_HEADER}"
    COMMENT "Generating compiler-owned GFN2 S/D/Q CPU primitive kernels")

  # Shared post-HF source traversal is generated for both CPU and CUDA owners.
  set(GENERATIVEQC_DF_MO_SOURCE_INPUTS ${GENERATIVE_COMPILER_CANONICAL_SOURCES})
  set(GENERATIVEQC_DF_MO_SOURCE_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/df_mo_source_generated.hpp")
  generativeqc_register_generated_sources(
    NAME generativeqc_df_mo_source_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen.py"
    OUTPUTS "${GENERATIVEQC_DF_MO_SOURCE_HEADER}"
    DEPENDS ${GENERATIVEQC_DF_MO_SOURCE_INPUTS}
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/df_mo_source.py"
    ARGS df_mo_source --output "${GENERATIVEQC_DF_MO_SOURCE_HEADER}")

  set(GENERATIVEQC_RCCSD_CPU_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_rccsd_cpu.hpp")
  generativeqc_register_generated_sources(
    NAME generativeqc_rccsd_cpu_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_rccsd_native.py"
    OUTPUTS "${GENERATIVEQC_RCCSD_CPU_HEADER}"
    DEPENDS ${GENERATIVEQC_RCCSD_GENERATOR_INPUTS}
    ARGS ${_generativeqc_native_arena_args} --cpu-header "${GENERATIVEQC_RCCSD_CPU_HEADER}")

  generativeqc_register_generated_sources(
    NAME generativeqc_uccsd_cpu_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_uccsd_native.py"
    OUTPUTS "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_uccsd_cpu.hpp"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_uccsd_response.hpp"
    DEPENDS ${GENERATIVEQC_RCCSD_GENERATOR_INPUTS}
      "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_uccsd_native.py"
    ARGS --cpu-header "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_uccsd_cpu.hpp"
      --response-header "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_uccsd_response.hpp")

  generativeqc_register_generated_sources(
    NAME generativeqc_df_ao_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_df_ao_native.py"
    OUTPUTS "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_ao_source.hpp"
    DEPENDS ${GENERATIVEQC_RCCSD_GENERATOR_INPUTS}
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/df_ao_source.py"
    ARGS --cpu-header "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_ao_source.hpp")

  # The DF families share the dynamic TensorIR backend. Their CPU queries
  # also own exact admission sizes for CUDA; generate once for both backends.
  foreach(_df_family IN ITEMS native core hoisted spectator_pairs)
    if(_df_family STREQUAL "native")
      set(_df_prefix "generated_df_ccsd")
    else()
      set(_df_prefix "generated_df_ccsd_${_df_family}")
    endif()
    generativeqc_register_generated_sources(
      NAME generativeqc_df_ccsd_${_df_family}_codegen
      TARGET ${target}
      GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_df_ccsd_${_df_family}.py"
      OUTPUTS
        "${CMAKE_CURRENT_BINARY_DIR}/generated/${_df_prefix}_cpu.hpp"
        "${CMAKE_CURRENT_BINARY_DIR}/generated/${_df_prefix}_cuda.cuh"
        "${CMAKE_CURRENT_BINARY_DIR}/generated/${_df_prefix}_cuda.cu"
      DEPENDS ${GENERATIVEQC_RCCSD_GENERATOR_INPUTS}
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_df_ccsd_native.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_df_ccsd_core.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_df_ccsd_hoisted.py"
      ARGS ${_generativeqc_native_arena_args} --output-dir "${CMAKE_CURRENT_BINARY_DIR}/generated")
  endforeach()

  generativeqc_register_generated_sources(
    NAME generativeqc_df_cc_source_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_df_cc_source.py"
    OUTPUTS
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_cc_source_cpu.hpp"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_cc_source_cuda.cuh"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_cc_source_cuda.cu"
    DEPENDS ${GENERATIVEQC_RCCSD_GENERATOR_INPUTS}
      "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_df_ccsd_core.py"
    ARGS ${_generativeqc_native_arena_args} --output-dir "${CMAKE_CURRENT_BINARY_DIR}/generated")
  if(GENERATIVEQC_ENABLE_CUDA)
    target_sources(${target} PRIVATE
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_cc_source_cuda.cu")
  endif()

  generativeqc_register_generated_sources(
    NAME generativeqc_rhf_frame_response_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_rhf_frame_response.py"
    OUTPUTS
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_rhf_frame_response_cpu.hpp"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_rhf_frame_response_cuda.cuh"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_rhf_frame_response_cuda.cu"
    DEPENDS ${GENERATIVEQC_RCCSD_GENERATOR_INPUTS}
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/rhf_orbital_response.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/rhf_orbital_preconditioner.py"
    ARGS ${_generativeqc_native_arena_args} --output-dir "${CMAKE_CURRENT_BINARY_DIR}/generated")
  if(GENERATIVEQC_ENABLE_CUDA)
    target_sources(${target} PRIVATE
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_rhf_frame_response_cuda.cu")
  endif()

  set(GENERATIVEQC_TRIPLES_FOCK_CPU_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_triples_fock_response_cpu.hpp")
  generativeqc_register_generated_sources(
    NAME generativeqc_triples_fock_cpu_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_rccsd_native.py"
    OUTPUTS "${GENERATIVEQC_TRIPLES_FOCK_CPU_HEADER}"
    DEPENDS ${GENERATIVEQC_RCCSD_GENERATOR_INPUTS}
    ARGS ${_generativeqc_native_arena_args} --triples-fock-cpu-header "${GENERATIVEQC_TRIPLES_FOCK_CPU_HEADER}")

  set(GENERATIVEQC_RCCSDT_CPU_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_rccsdt_cpu.hpp")
  generativeqc_register_generated_sources(
    NAME generativeqc_rccsdt_cpu_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_rccsdt_native.py"
    OUTPUTS "${GENERATIVEQC_RCCSDT_CPU_HEADER}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/cc/triples.py"
    ARGS --output "${GENERATIVEQC_RCCSDT_CPU_HEADER}")

  set(GENERATIVEQC_DF_HF_RESPONSE_CONTRACT_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_hf_response_contract.hpp")
  generativeqc_register_generated_sources(
    NAME generativeqc_df_hf_response_contract_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_df_hf_response.py"
    OUTPUTS "${GENERATIVEQC_DF_HF_RESPONSE_CONTRACT_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/df_hf_response_contract.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/df_hf_response_cuda.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/df_occupied_response_cuda.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/cuda_dtype.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/cuda_gemm.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/ir.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/types.py"
      "${GENERATIVE_COMPILER_DIR}/common/layout.py"
    ARGS --contract-output "${GENERATIVEQC_DF_HF_RESPONSE_CONTRACT_HEADER}")

  set(GENERATIVEQC_ECP_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_ecp_ao.cuh")
  generativeqc_register_generated_sources(
    NAME generativeqc_ecp_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_ecp_kernels.py"
    OUTPUTS "${GENERATIVEQC_ECP_HEADER}"
    ARGS --output "${GENERATIVEQC_ECP_HEADER}")

  set(GENERATIVEQC_ECP_GAUSSIAN_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated/ecp_gaussian")
  set(GENERATIVEQC_ECP_GAUSSIAN_SOURCES
      "${GENERATIVEQC_ECP_GAUSSIAN_DIRECTORY}/ecp_gaussian_kernels.cpp")
  generativeqc_register_generated_sources(
    NAME generativeqc_ecp_gaussian_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_ecp_kernels.py"
    OUTPUTS
      "${GENERATIVEQC_ECP_GAUSSIAN_DIRECTORY}/generated_ecp_gaussian.hpp"
      ${GENERATIVEQC_ECP_GAUSSIAN_SOURCES}
    ARGS --gaussian-directory "${GENERATIVEQC_ECP_GAUSSIAN_DIRECTORY}"
    COMMENT "Generating bounded analytic Gaussian ECP projectors and derivative shifts")
  target_include_directories(${target} PRIVATE "${GENERATIVEQC_ECP_GAUSSIAN_DIRECTORY}")
  if(MSVC)
    set_source_files_properties(${GENERATIVEQC_ECP_GAUSSIAN_SOURCES} PROPERTIES
      COMPILE_OPTIONS "/fp:strict;/bigobj;/wd4100")
  else()
    set_source_files_properties(${GENERATIVEQC_ECP_GAUSSIAN_SOURCES} PROPERTIES
      COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off;-Wno-unused-parameter>")
  endif()

  # Build-time dynamic-shape F12 C++/BLAS AOT headers (#3197).
  set(GENERATIVEQC_F12_GENERATED_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated/f12")
  set(GENERATIVEQC_F12_CPU_AOT_HEADERS
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_cabs_singles_cpu.hpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_coulomb_fit_cpu.hpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_robust_df_pair_cpu.hpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_mp2_molecular_pair_cpu.hpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_mp2_same_spin_cpu.hpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_mp2_opp_spin_cpu.hpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_ccsd_v_tile_cpu.hpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_ccsd_pair_cpu.hpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_df_rccsd_core_cpu.hpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_df_uccsd_core_cpu.hpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_ucc_f12_ss_cpu.hpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_ucc_f12_ab_cpu.hpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_ucc_df_ladder_cpu.hpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_tplus_cpu.hpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_tf12_kohn_cpu.hpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_rhf_triples_cpu.hpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_uhf_triples_ss_cpu.hpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_uhf_triples_aab_cpu.hpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_ordinary_df_factors_cpu.hpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_df_ump2_same_cpu.hpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_df_ump2_opp_cpu.hpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_focal_combine_cpu.hpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_smooth_pno_cpu.hpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_smooth_local_f12_cpu.hpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_smooth_local_f12_uhf_cpu.hpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_smooth_sparse_cc_cpu.hpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_smooth_spatial_cpu.hpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_smooth_local_triples_cpu.hpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_smooth_uhf_pno_cpu.hpp")
  file(GLOB GENERATIVEQC_F12_AOT_GENERATOR_INPUTS CONFIGURE_DEPENDS
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/mp2/f12_*.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/mp2/ordinary_df_factors.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/mp2/unrestricted_df_response.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/cc/df_equations.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/cc/df_lambda.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/cc/doubles.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/cc/equations.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/cc/f12_*.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/cc/inventory.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/cc/lambda_equations.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/cc/smooth_pno.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/cc/smooth_local_f12.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/cc/smooth_local_f12_uhf.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/cc/smooth_sparse_cc.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/cc/smooth_spatial.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/cc/smooth_local_triples.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/cc/smooth_uhf_pno.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/cc/tf12_kohn.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/cc/tplus.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/cc/uccsd_df_core.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/cc/uccsd_df_virtual_ladder.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/cc/uccsd_equations.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/cc/uccsd_f12_residual.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/cc/uccsd_layout.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/f12_focal_extrapolation.py")
  list(APPEND GENERATIVEQC_F12_AOT_GENERATOR_INPUTS
       ${GENERATIVE_COMPILER_CANONICAL_SOURCES})
  set(GENERATIVEQC_F12_CPU_AOT_SHARDS
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_df_uccsd_core_cpu_part0.cpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_df_uccsd_core_cpu_part1.cpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_df_uccsd_core_cpu_part2.cpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_df_uccsd_core_cpu_part3.cpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_df_rccsd_core_cpu_part0.cpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_df_rccsd_core_cpu_part1.cpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_df_rccsd_core_cpu_part2.cpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_mp2_molecular_pair_cpu_part0.cpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_mp2_molecular_pair_cpu_part1.cpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_mp2_same_spin_cpu_part0.cpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_mp2_same_spin_cpu_part1.cpp"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_mp2_opp_spin_cpu_part0.cpp")
  generativeqc_register_generated_sources(
    NAME generativeqc_f12_cpu_aot_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_f12_aot.py"
    OUTPUTS ${GENERATIVEQC_F12_CPU_AOT_HEADERS} ${GENERATIVEQC_F12_CPU_AOT_SHARDS}
    DEPENDS ${GENERATIVEQC_F12_AOT_GENERATOR_INPUTS}
    ARGS --output-dir "${GENERATIVEQC_F12_GENERATED_DIRECTORY}" --backend cpu --sharded
    COMMENT "Generating dynamic-shape F12 CPU/BLAS AOT headers and shards")
  target_sources(${target} PRIVATE ${GENERATIVEQC_F12_CPU_AOT_SHARDS})
endmacro()

macro(generativeqc_register_cuda_generated_sources target)
  target_sources(${target} PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_ccsd_cuda.cu"
    "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_ccsd_core_cuda.cu"
    "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_ccsd_hoisted_cuda.cu"
    "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_ccsd_spectator_pairs_cuda.cu")
  set(GENERATIVEQC_MEAN_FIELD_SETUP_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_mean_field_setup.cuh")
  generativeqc_register_generated_sources(
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_mean_field_setup_cuda.py"
    OUTPUTS "${GENERATIVEQC_MEAN_FIELD_SETUP_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_scf_array_native.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/mean_field_setup_cuda.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/tensor/scf.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/weighted_gram.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/weighted_gram_emit.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/native_lowering.py"
    ARGS --output "${GENERATIVEQC_MEAN_FIELD_SETUP_HEADER}"
    COMMENT "Generating shared CUDA mean-field setup projectors")

  set(GENERATIVEQC_MATRIX_FUNCTION_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_symmetric_matrix_function.cuh")
  generativeqc_register_generated_sources(
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen.py"
    OUTPUTS "${GENERATIVEQC_MATRIX_FUNCTION_HEADER}"
    ARGS matrix_function_cuda --output "${GENERATIVEQC_MATRIX_FUNCTION_HEADER}")

  set(GENERATIVEQC_DF_HF_RESPONSE_CUDA_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_hf_response.cuh")
  generativeqc_register_generated_sources(
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_df_hf_response.py"
    OUTPUTS "${GENERATIVEQC_DF_HF_RESPONSE_CUDA_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/df_hf_response_contract.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/df_hf_response_cuda.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/df_occupied_response_cuda.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/cuda_dtype.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/cuda_gemm.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/ir.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/types.py"
      "${GENERATIVE_COMPILER_DIR}/common/layout.py"
    ARGS --cuda-output "${GENERATIVEQC_DF_HF_RESPONSE_CUDA_HEADER}")

  set(GENERATIVEQC_DF_GENERATED_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/df_values.cuh")
  set(GENERATIVEQC_DF_POLICY_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_policy.cuh")
  set(GENERATIVEQC_DF_VALUE_CANDIDATE_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_value_candidates.cuh")
  generativeqc_register_generated_sources(
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_df_kernels.py"
    OUTPUTS
      "${GENERATIVEQC_DF_GENERATED_HEADER}"
      "${GENERATIVEQC_DF_POLICY_HEADER}"
      "${GENERATIVEQC_DF_VALUE_CANDIDATE_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/production_df_values.json"
    ARGS
      --output "${GENERATIVEQC_DF_GENERATED_HEADER}"
      --policy-output "${GENERATIVEQC_DF_POLICY_HEADER}")

  # Orbital s/p/d/f and auxiliary through-g share generated shell reuse. Keep
  # stable canonical A >= B output paths; logical dispatch remains ordered.
  set(GENERATIVEQC_DF_SHELL_UNIT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated/df_shells")
  set(GENERATIVEQC_DF_SHELL_SOURCES)
  set(GENERATIVEQC_DF_HIGH_L_SHELL_SOURCES)
  set(GENERATIVEQC_DF_SHELL_UNIT_OUTPUTS
      "${GENERATIVEQC_DF_SHELL_UNIT_DIRECTORY}/generated_df_shell_dispatch.hpp"
      "${GENERATIVEQC_DF_SHELL_UNIT_DIRECTORY}/generated_df_fp32_derivatives.cuh"
      "${GENERATIVEQC_DF_SHELL_UNIT_DIRECTORY}/generated_df_fp32_auxiliary_g_derivatives.cuh")
  foreach(_a RANGE 0 3)
    foreach(_b RANGE 0 ${_a})
      foreach(_c RANGE 0 4)
        set(_class "${_a}${_b}${_c}")
        set(_df_shell_src "${GENERATIVEQC_DF_SHELL_UNIT_DIRECTORY}/df_shell_${_class}.cu")
        list(APPEND GENERATIVEQC_DF_SHELL_SOURCES "${_df_shell_src}")
        if(_a GREATER_EQUAL 3 OR _c GREATER_EQUAL 4)
          list(APPEND GENERATIVEQC_DF_HIGH_L_SHELL_SOURCES "${_df_shell_src}")
        endif()
        foreach(_header IN ITEMS polynomial math)
          list(APPEND GENERATIVEQC_DF_SHELL_UNIT_OUTPUTS
               "${GENERATIVEQC_DF_SHELL_UNIT_DIRECTORY}/df_shell_${_header}_${_class}.cuh")
        endforeach()
        list(APPEND GENERATIVEQC_DF_SHELL_UNIT_OUTPUTS
             "${GENERATIVEQC_DF_SHELL_UNIT_DIRECTORY}/df_shell_policy_${_class}.hpp")
      endforeach()
    endforeach()
  endforeach()
  target_include_directories(${target} PRIVATE "${GENERATIVEQC_DF_SHELL_UNIT_DIRECTORY}")

  set(GENERATIVEQC_DF_DERIVATIVE_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_derivatives.cuh")
  set(GENERATIVEQC_DF_DERIVATIVE_POLICY_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_derivative_policy.cuh")
  set(GENERATIVEQC_DF_DERIVATIVE_SCHEDULE_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_derivative_schedule.cuh")
  set(GENERATIVEQC_DF_SHELL_DERIVATIVE_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_shell_derivatives.cuh")
  set(GENERATIVEQC_DF_RYS_HEADERS
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_rys.cuh"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_rys_policy.hpp"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_production.hpp"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_screening.cuh"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_pair_screening.cuh"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_rys_shell.cuh")
  generativeqc_register_generated_sources(
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_df_kernels.py"
    OUTPUTS
      "${GENERATIVEQC_DF_DERIVATIVE_HEADER}"
      "${GENERATIVEQC_DF_DERIVATIVE_POLICY_HEADER}"
      "${GENERATIVEQC_DF_DERIVATIVE_SCHEDULE_HEADER}"
      "${GENERATIVEQC_DF_SHELL_DERIVATIVE_HEADER}"
      ${GENERATIVEQC_DF_RYS_HEADERS}
      ${GENERATIVEQC_DF_SHELL_SOURCES}
      ${GENERATIVEQC_DF_SHELL_UNIT_OUTPUTS}
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/production_df_derivatives.json"
    ARGS
      --derivatives
      --output "${GENERATIVEQC_DF_DERIVATIVE_HEADER}"
      --policy-output "${GENERATIVEQC_DF_DERIVATIVE_POLICY_HEADER}"
      --schedule-output "${GENERATIVEQC_DF_DERIVATIVE_SCHEDULE_HEADER}"
      --shell-output "${GENERATIVEQC_DF_SHELL_DERIVATIVE_HEADER}"
      --shell-units-directory "${GENERATIVEQC_DF_SHELL_UNIT_DIRECTORY}")

  set(GENERATIVEQC_ONE_ELECTRON_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_one_electron_values.cuh")
  set(GENERATIVEQC_ONE_ELECTRON_POLICY_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_one_electron_policy.cuh")
  set(GENERATIVEQC_ONE_ELECTRON_VALUE_FAMILY_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_one_electron_value_family.cuh")
  set(GENERATIVEQC_ONE_ELECTRON_FAMILY_METADATA_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_one_electron_family_metadata.cuh")
  generativeqc_register_generated_sources(
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_one_electron_kernels.py"
    OUTPUTS
      "${GENERATIVEQC_ONE_ELECTRON_HEADER}"
      "${GENERATIVEQC_ONE_ELECTRON_POLICY_HEADER}"
      "${GENERATIVEQC_ONE_ELECTRON_VALUE_FAMILY_HEADER}"
      "${GENERATIVEQC_ONE_ELECTRON_FAMILY_METADATA_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_df_kernels.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/one_electron_cuda.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/one_electron_cuda_recurrence.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/one_electron_families_cuda.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/recurrence_cpp.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/recurrence_ir.py"
    ARGS
      --output "${GENERATIVEQC_ONE_ELECTRON_HEADER}"
      --max-angular-momentum 4
      --family-output "${GENERATIVEQC_ONE_ELECTRON_VALUE_FAMILY_HEADER}"
      --family-metadata-output "${GENERATIVEQC_ONE_ELECTRON_FAMILY_METADATA_HEADER}"
      --policy-output "${GENERATIVEQC_ONE_ELECTRON_POLICY_HEADER}")

  set(GENERATIVEQC_ONE_ELECTRON_DERIVATIVE_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_one_electron_derivatives.cuh")
  set(GENERATIVEQC_ONE_ELECTRON_DERIVATIVE_FAMILY_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_one_electron_derivative_family.cuh")
  generativeqc_register_generated_sources(
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_one_electron_kernels.py"
    OUTPUTS "${GENERATIVEQC_ONE_ELECTRON_DERIVATIVE_HEADER}"
      "${GENERATIVEQC_ONE_ELECTRON_DERIVATIVE_FAMILY_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_df_kernels.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/one_electron_cuda.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/one_electron_cuda_recurrence.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/one_electron_derivatives_cuda.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/one_electron_families_cuda.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/cooperative_schedule.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/one_electron_derivative_policy_cuda.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/recurrence_cpp.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/recurrence_ir.py"
    ARGS --derivatives --max-angular-momentum 4
      --family-output "${GENERATIVEQC_ONE_ELECTRON_DERIVATIVE_FAMILY_HEADER}"
      --output "${GENERATIVEQC_ONE_ELECTRON_DERIVATIVE_HEADER}")

  # AoBasis rejects shells above f at every COSX entry point. Keep full-DF's g
  # primitives out of these translation units, with distinct symbols for ODR safety.
  set(GENERATIVEQC_COSX_ONE_ELECTRON_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_cosx_one_electron_values.cuh")
  set(GENERATIVEQC_COSX_ONE_ELECTRON_DERIVATIVE_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_cosx_one_electron_derivatives.cuh")
  generativeqc_register_generated_sources(
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_one_electron_kernels.py"
    OUTPUTS "${GENERATIVEQC_COSX_ONE_ELECTRON_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_df_kernels.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/one_electron_cuda.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/one_electron_cuda_recurrence.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/recurrence_cpp.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/recurrence_ir.py"
    ARGS --owner cosx --max-angular-momentum 3
      --output "${GENERATIVEQC_COSX_ONE_ELECTRON_HEADER}")
  generativeqc_register_generated_sources(
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_one_electron_kernels.py"
    OUTPUTS "${GENERATIVEQC_COSX_ONE_ELECTRON_DERIVATIVE_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_df_kernels.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/one_electron_cuda.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/one_electron_cuda_recurrence.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/one_electron_derivatives_cuda.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/recurrence_cpp.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/recurrence_ir.py"
    ARGS --owner cosx --derivatives --max-angular-momentum 3
      --output "${GENERATIVEQC_COSX_ONE_ELECTRON_DERIVATIVE_HEADER}")

  set(GENERATIVEQC_COSX_CONTRACTION_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_cosx_contractions.cuh")
  generativeqc_register_generated_sources(
    NAME generativeqc_cosx_contraction_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen.py"
    OUTPUTS "${GENERATIVEQC_COSX_CONTRACTION_HEADER}"
    ARGS cosx_contractions --output "${GENERATIVEQC_COSX_CONTRACTION_HEADER}"
    COMMENT "Generating semantic COSX matrix contraction sites")

  set(GENERATIVEQC_COSX_DERIVATIVE_CONTRACTION_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_cosx_derivative_contractions.cuh")
  generativeqc_register_generated_sources(
    NAME generativeqc_cosx_derivative_contraction_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_cosx_derivative_native.py"
    OUTPUTS "${GENERATIVEQC_COSX_DERIVATIVE_CONTRACTION_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/cosx_derivative_runtime.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/dft/cosx_contraction.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/checked_contraction.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/scalar_cpp.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/ir.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/program.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/types.py"
    ARGS --output "${GENERATIVEQC_COSX_DERIVATIVE_CONTRACTION_HEADER}"
    COMMENT "Generating compiler-owned COSX derivative contractions")

  set(GENERATIVEQC_GFN2_SDQ_CUDA_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_gfn2_sdq_cuda.cuh")
  generativeqc_register_generated_sources(
    NAME generativeqc_gfn2_sdq_cuda_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_gfn2_sdq_native.py"
    OUTPUTS "${GENERATIVEQC_GFN2_SDQ_CUDA_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/gfn2_force_schedule.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/gfn2_sdq.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/gfn2_sdq_cpu.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/gfn2_sdq_recurrence.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/recurrence_cpp.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/recurrence_ir.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/one_electron_values.py"
    ARGS --cuda-output "${GENERATIVEQC_GFN2_SDQ_CUDA_HEADER}"
    COMMENT "Generating compiler-owned GFN2 S/D/Q CUDA primitive kernels")

  set(GENERATIVEQC_DIRECT_FOCK_ACCUMULATION_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_direct_fock_accumulation.cuh")
  generativeqc_register_generated_sources(
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_shell_kernels.py"
    OUTPUTS "${GENERATIVEQC_DIRECT_FOCK_ACCUMULATION_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/lowering/fock_accumulation.py"
    ARGS
      --direct-fock-accumulation-output "${GENERATIVEQC_DIRECT_FOCK_ACCUMULATION_HEADER}"
    COMMENT "Generating compiler-owned Direct-Fock scatter contraction")

  set(GENERATIVEQC_WEIGHTED_ERI_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/weighted_eri.cuh")
  set(GENERATIVEQC_ORDER4_WEIGHTED_ERI_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/order4_weighted_eri.cuh")
  set(GENERATIVEQC_ORDER5_WEIGHTED_ERI_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/order5_weighted_eri.cuh")
  generativeqc_register_generated_sources(
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_weighted_eri_kernels.py"
    OUTPUTS "${GENERATIVEQC_WEIGHTED_ERI_HEADER}" "${GENERATIVEQC_ORDER4_WEIGHTED_ERI_HEADER}"
            "${GENERATIVEQC_ORDER5_WEIGHTED_ERI_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/weighted_eri.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/weighted_eri_cuda.py"
    ARGS --output "${GENERATIVEQC_WEIGHTED_ERI_HEADER}"
         --order4-output "${GENERATIVEQC_ORDER4_WEIGHTED_ERI_HEADER}"
         --order5-output "${GENERATIVEQC_ORDER5_WEIGHTED_ERI_HEADER}")

  set(GENERATIVEQC_DIRECT_HIGH_ORDER_PAIR_GRADIENT_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_direct_high_order_pair_gradient.cuh")
  generativeqc_register_generated_sources(
    NAME generativeqc_direct_high_order_pair_gradient_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen.py"
    OUTPUTS "${GENERATIVEQC_DIRECT_HIGH_ORDER_PAIR_GRADIENT_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/direct_pair_gradient_cuda.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/coulomb_recurrence_cuda.py"
    ARGS direct_pair_gradient --output "${GENERATIVEQC_DIRECT_HIGH_ORDER_PAIR_GRADIENT_HEADER}"
    COMMENT "Generating compiler-owned Direct-HF high-order pair-gradient helper")

  set(GENERATIVEQC_DIRECT_SOURCE_CONTRACTION_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_direct_source_contraction.cuh")
  generativeqc_register_generated_sources(
    NAME generativeqc_direct_source_contraction_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen.py"
    OUTPUTS "${GENERATIVEQC_DIRECT_SOURCE_CONTRACTION_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/direct_source_contraction_cuda.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/direct_relative_response_cuda.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/direct_cooperative_gradient_cuda.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/direct_density_gradient_cuda.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/md_j_engine_cuda.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/direct_pair_materialized_cuda.py"
    ARGS direct_source_contraction --output "${GENERATIVEQC_DIRECT_SOURCE_CONTRACTION_HEADER}"
    COMMENT "Generating compiler-owned Direct-HF source-contraction helper")

  set(GENERATIVEQC_MD_J_ENGINE_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_md_j_engine.cuh")
  generativeqc_register_generated_sources(
    NAME generativeqc_md_j_engine_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen.py"
    OUTPUTS "${GENERATIVEQC_MD_J_ENGINE_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/md_j_engine_cuda.py"
    ARGS md_j_engine --output "${GENERATIVEQC_MD_J_ENGINE_HEADER}"
    COMMENT "Generating compact reference-aligned MD Coulomb engine")

  set(GENERATIVEQC_DF_MD_J_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_md_j.cuh")
  generativeqc_register_generated_sources(
    NAME generativeqc_df_md_j_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen.py"
    OUTPUTS "${GENERATIVEQC_DF_MD_J_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/df_md_j_cuda.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/md_j_engine_cuda.py"
    ARGS df_md_j --output "${GENERATIVEQC_DF_MD_J_HEADER}"
    COMMENT "Generating compiler-owned DF Hermite charge/J contractions")

  set(GENERATIVEQC_MD_J_RECIPROCAL_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_md_j_reciprocal.cuh")
  generativeqc_register_generated_sources(
    NAME generativeqc_md_j_reciprocal_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen.py"
    OUTPUTS "${GENERATIVEQC_MD_J_RECIPROCAL_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/md_j_reciprocal_cuda.py"
    ARGS md_j_reciprocal --output "${GENERATIVEQC_MD_J_RECIPROCAL_HEADER}"
    COMMENT "Generating compiler-owned reciprocal MD Coulomb consumer")

  set(GENERATIVEQC_DERIVATIVE_SHELL_AOT_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_derivative_cuda_shell_aot.cuh")
  generativeqc_cuda_profile_arguments(_generativeqc_derivative_profile_args)
  if(NOT GENERATIVEQC_ENABLE_AOT_SHELLS)
    # No accepted shell bundle is linked. Emit empty derivative registries for
    # these targets and let the bounded native radial implementation handle them.
    set(_generativeqc_derivative_profile_args)
    foreach(architecture IN LISTS _generativeqc_cuda_compile_architectures)
      list(APPEND _generativeqc_derivative_profile_args --target-architecture "${architecture}")
    endforeach()
    # Portable is selection metadata, not a guarantee of empty custom policy.
    list(APPEND _generativeqc_derivative_profile_args --profile portable --disable-shell-packages)
  endif()
  generativeqc_register_generated_sources(
    NAME generativeqc_derivative_shell_aot_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_derivative_cuda_shell_aot.py"
    OUTPUTS "${GENERATIVEQC_DERIVATIVE_SHELL_AOT_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_derivative_cuda_shell_aot.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/manifests/derivative_aot_radials.json"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/derivative_aot_registry.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/derivative_cuda_shell_aot.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/production_cost.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/production_profile.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/production_selection.py"
      "${GENERATIVEQC_AOT_SHELL_MANIFEST}"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/shell_spec.py"
    ARGS
      --output "${GENERATIVEQC_DERIVATIVE_SHELL_AOT_HEADER}"
      --radial-manifest "${CMAKE_CURRENT_SOURCE_DIR}/manifests/derivative_aot_radials.json"
      --production-manifest "${GENERATIVEQC_AOT_SHELL_MANIFEST}"
      ${_generativeqc_derivative_profile_args}
    COMMENT "Generating method-neutral CUDA exact-shell derivative AOT package registry")

  set(GENERATIVEQC_DIRECT_RECURRENCE_HEADERS
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_direct_eri_order2.cuh"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_direct_eri_order3.cuh"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_direct_eri_order4.cuh"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_direct_shell_class.cuh")
  generativeqc_register_generated_sources(
    NAME generativeqc_direct_recurrence_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen.py"
    OUTPUTS ${GENERATIVEQC_DIRECT_RECURRENCE_HEADERS}
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/direct_recurrence_cuda.py"
    ARGS direct_recurrence --output-directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
    COMMENT "Generating compiler-owned Direct-HF primitive recurrence support")

  set(GENERATIVEQC_DIRECT_PAIR_SUPPORT_HEADERS
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_direct_pair_order2.cuh"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_direct_pair_order3.cuh"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_direct_shell_pair_hermite.cuh")
  generativeqc_register_generated_sources(
    NAME generativeqc_direct_pair_support_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen.py"
    OUTPUTS ${GENERATIVEQC_DIRECT_PAIR_SUPPORT_HEADERS}
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/direct_pair_support_cuda.py"
    ARGS direct_pair_support --output-directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
    COMMENT "Generating compiler-owned Direct-HF pair/Hermite support")

  set(GENERATIVEQC_DIRECT_ORDER2_SHELL_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_direct_order2_shell.cuh")
  generativeqc_register_generated_sources(
    NAME generativeqc_direct_order2_shell_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen.py"
    OUTPUTS "${GENERATIVEQC_DIRECT_ORDER2_SHELL_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/direct_order2_shell_cuda.py"
    ARGS direct_order2_shell --output "${GENERATIVEQC_DIRECT_ORDER2_SHELL_HEADER}"
    COMMENT "Generating compiler-owned Direct-HF order-two shell contraction")

  set(GENERATIVEQC_DIRECT_CARTESIAN_CONTRACTION_HEADERS
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_direct_cartesian.cuh"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_direct_contraction.cuh"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_direct_eri_materialization.cuh")
  generativeqc_register_generated_sources(
    NAME generativeqc_direct_cartesian_contraction_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen.py"
    OUTPUTS ${GENERATIVEQC_DIRECT_CARTESIAN_CONTRACTION_HEADERS}
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/direct_cartesian_contraction_cuda.py"
    ARGS direct_cartesian_contraction --output-directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
    COMMENT "Generating compiler-owned Direct-HF Cartesian/contraction support")

  set(GENERATIVEQC_DIRECT_PAIR_CACHE_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_direct_pair_cache.cuh")
  generativeqc_register_generated_sources(
    NAME generativeqc_direct_pair_cache_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/codegen.py"
    OUTPUTS "${GENERATIVEQC_DIRECT_PAIR_CACHE_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/direct_pair_cache_cuda.py"
    ARGS direct_pair_cache --output "${GENERATIVEQC_DIRECT_PAIR_CACHE_HEADER}"
    COMMENT "Generating compiler-owned Direct-HF primitive-pair cache geometry")

  set(GENERATIVEQC_B3LYP_CUDA_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_b3lyp_device.cuh")
  generativeqc_register_generated_sources(
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_xc_b3lyp_cuda.py"
    OUTPUTS "${GENERATIVEQC_B3LYP_CUDA_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/semilocal_codegen.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/b3lyp_production_policy.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/spec.py"
    ARGS --output "${GENERATIVEQC_B3LYP_CUDA_HEADER}")

  set(GENERATIVEQC_R2SCAN_CUDA_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_r2scan_device.cuh")
  set(_r2scan_domain_args)
  if(GENERATIVEQC_CUDA_VARIATIONAL_R2SCAN)
    list(APPEND _r2scan_domain_args --variational-value)
  endif()
  generativeqc_register_generated_sources(
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_xc_r2scan_cuda.py"
    OUTPUTS "${GENERATIVEQC_R2SCAN_CUDA_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/semilocal_codegen.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/r2scan_stationary.py"
    ARGS --output "${GENERATIVEQC_R2SCAN_CUDA_HEADER}" ${_r2scan_domain_args})

  set(GENERATIVEQC_WB97MV_CUDA_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_wb97mv_device.cuh")
  generativeqc_register_generated_sources(
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_xc_wb97mv_cuda.py"
    OUTPUTS "${GENERATIVEQC_WB97MV_CUDA_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/semilocal_codegen.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/wb97mv_maple.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/spec.py"
    ARGS --output "${GENERATIVEQC_WB97MV_CUDA_HEADER}")

  set(GENERATIVEQC_GQC_RXN3C_CUDA_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_gqc_rxn3c_device.cuh")
  generativeqc_register_generated_sources(
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_xc_gqc_rxn3c_cuda.py"
    OUTPUTS "${GENERATIVEQC_GQC_RXN3C_CUDA_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/manifests/libxc/7.0.0/wb97mv-manifest.json"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/semilocal_codegen.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/gqc_rxn3c.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/gqc_rxn3c_stationary.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/wb97mv_maple.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/libxc_maple.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/spec.py"
    ARGS --output "${GENERATIVEQC_GQC_RXN3C_CUDA_HEADER}")

  set(GENERATIVEQC_SPLIT_HYBRID_CUDA_HEADER
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_split_hybrid_registry.cuh")
  generativeqc_register_generated_sources(
    NAME generativeqc_split_hybrid_registry_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_xc_split_hybrid_registry.py"
    OUTPUTS "${GENERATIVEQC_SPLIT_HYBRID_CUDA_HEADER}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/manifests/cuda_split_hybrids.json"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/split_hybrid_codegen.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/split_hybrid_program.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/libxc_c_metadata.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/libxc_method_metadata.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/libxc_bulk.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/libxc_bulk_catalog.json"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/libxc_maple.py"
    ARGS --output "${GENERATIVEQC_SPLIT_HYBRID_CUDA_HEADER}")

  set(GENERATIVEQC_GRID_SOURCE
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_grid_policy.cu")
  set(_generativeqc_split_hybrid_point_args)
  set(_generativeqc_split_hybrid_point_headers)
  foreach(_key IN ITEMS M062X MN15)
    if(GENERATIVEQC_ENABLE_${_key}_STATIONARY_POINT)
      string(TOLOWER "${_key}" _stem)
      set(_method "${_key}")
      if(_key STREQUAL "M062X")
        set(_method "M06-2X")
        set(_stem "m06_2x")
      endif()
      set(_point_header "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_${_stem}_stationary_value.cuh")
      generativeqc_register_generated_sources(
        TARGET ${target}
        ADD_TO_TARGET
        GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_xc_split_hybrid_stationary.py"
        OUTPUTS "${_point_header}"
        ARGS --method "${_method}" --output "${_point_header}" --value-only)
      list(APPEND _generativeqc_split_hybrid_point_headers "${_point_header}")
      list(APPEND _generativeqc_split_hybrid_point_args --stationary-split-hybrid "${_method}")
    endif()
  endforeach()
  set(_generativeqc_grid_ao_schedule_args)
  if(GENERATIVEQC_CUDA_AO_RADIAL_REUSE)
    list(APPEND _generativeqc_grid_ao_schedule_args --ao-radial-reuse)
  endif()
  # The r2SCAN minority-spin derivative is sensitive to contraction of 1-zeta
  # near the work-density floor. Match the compiler XC FP64 policy and the
  # independent Libxc boundary qualification; do not introduce FMA. CuMetal's
  # nvcc-compatible driver delegates to Clang and requires its native spelling.
  if(GENERATIVEQC_CUDA_PROVIDER STREQUAL "cumetal")
    set(_generativeqc_grid_fp_contract_option -ffp-contract=off)
  else()
    set(_generativeqc_grid_fp_contract_option --fmad=false)
  endif()
  # The full structural census, not a representative-name whitelist, supplies
  # static executable plumbing. Public CUDA method admission is independent.
  set(GENERATIVEQC_LIBXC_SEMILOCAL_CUDA_DIRECTORY
      "${CMAKE_CURRENT_BINARY_DIR}/generated/libxc_semilocal_cuda")
  set(GENERATIVEQC_LIBXC_SEMILOCAL_CUDA_SOURCES
      "${GENERATIVEQC_LIBXC_SEMILOCAL_CUDA_DIRECTORY}/generated_libxc_semilocal_cuda_registry.hpp"
      "${GENERATIVEQC_LIBXC_SEMILOCAL_CUDA_DIRECTORY}/generated_libxc_semilocal_cuda_registry.cpp")
  set(_generativeqc_libxc_cuda_registry_args)
  if(GENERATIVEQC_ENABLE_NATIVE_STATIONARY_CUDA)
    if(GENERATIVEQC_STATIONARY_AOT_PROFILES STREQUAL "auto")
      list(APPEND _generativeqc_libxc_cuda_registry_args --stationary-all)
    else()
      foreach(_point_force_profile IN LISTS GENERATIVEQC_STATIONARY_AOT_PROFILES)
        if(_point_force_profile MATCHES "^libxc_")
          list(APPEND _generativeqc_libxc_cuda_registry_args
               --stationary-profile "${_point_force_profile}")
        endif()
      endforeach()
    endif()
  endif()
  set(_generativeqc_libxc_cuda_science_inputs)
  if(GENERATIVEQC_ENABLE_AUTOMATIC_XC_CUDA_AOT)
    if(GENERATIVEQC_SHARE_AUTOMATIC_XC_CUDA_PARAMETERS)
      list(APPEND _generativeqc_libxc_cuda_registry_args --share-parameters
           --parameter-policy "${GENERATIVEQC_AUTOMATIC_XC_CUDA_PARAMETER_POLICY}")
    else()
      list(APPEND _generativeqc_libxc_cuda_registry_args --no-share-parameters)
    endif()
    # Packaging selects structural registrations, never numerical admission.
    # Unpackaged codes retain the null-descriptor, fail-closed runtime path.
    foreach(_generativeqc_libxc_cuda_functional IN LISTS GENERATIVEQC_AUTOMATIC_XC_CUDA_FUNCTIONALS)
      list(APPEND _generativeqc_libxc_cuda_registry_args
           --functional "${_generativeqc_libxc_cuda_functional}")
    endforeach()
    # The descriptor's capability identity hashes these compiler families,
    # including modules not imported by this run. The generic Python depfile
    # cannot see those bytes or the catalog/Maple/work-policy data reads.
    file(GLOB_RECURSE _generativeqc_libxc_cuda_science_inputs CONFIGURE_DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/common/*.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/common/*.json"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/*.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/*.json"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/*.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/*.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/*.json"
      "${CMAKE_CURRENT_SOURCE_DIR}/upstream/libxc-fulltree/7.0.0/*")
    list(APPEND _generativeqc_libxc_cuda_science_inputs
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/__init__.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/upstream/libxc/7.0.0/functionals.c"
      "${CMAKE_CURRENT_SOURCE_DIR}/upstream/libxc/7.0.0/work_mgga_inc.c")
    foreach(_generativeqc_libxc_cuda_shard RANGE 0 31)
      list(APPEND GENERATIVEQC_LIBXC_SEMILOCAL_CUDA_SOURCES
           "${GENERATIVEQC_LIBXC_SEMILOCAL_CUDA_DIRECTORY}/generated_libxc_semilocal_cuda_${_generativeqc_libxc_cuda_shard}.cu")
    endforeach()
  else()
    list(APPEND _generativeqc_libxc_cuda_registry_args --disabled)
  endif()
  generativeqc_register_generated_sources(
    NAME generativeqc_libxc_semilocal_cuda_codegen
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_libxc_semilocal_cuda_registry.py"
    OUTPUTS ${GENERATIVEQC_LIBXC_SEMILOCAL_CUDA_SOURCES}
    DEPENDS
      ${_generativeqc_libxc_cuda_science_inputs}
      "${CMAKE_CURRENT_SOURCE_DIR}/src/dft/cuda_xc_point_program.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/dft/cuda_xc_point_value.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/tensor/cuda_runtime.cuh"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/dft/xc_point_cuda.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/automatic_cuda.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/parameter_cuda_package.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/constant_parameters.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/automatic_point.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/xc/automatic_semilocal.py"
    ARGS --output-directory "${GENERATIVEQC_LIBXC_SEMILOCAL_CUDA_DIRECTORY}" ${_generativeqc_libxc_cuda_registry_args}
    COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:${_generativeqc_grid_fp_contract_option}>"
    COMMENT "Generating optional automatic Libxc CUDA semilocal registry")
  # Reuse the exact AOT objects in the library and native qualification driver.
  add_library(generativeqc_libxc_semilocal_cuda OBJECT ${GENERATIVEQC_LIBXC_SEMILOCAL_CUDA_SOURCES})
  add_dependencies(generativeqc_libxc_semilocal_cuda generativeqc_libxc_semilocal_cuda_codegen)
  target_include_directories(generativeqc_libxc_semilocal_cuda PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${GENERATIVEQC_LIBXC_SEMILOCAL_CUDA_DIRECTORY}")
  # Wheel objects need CUDA headers for the host registry, but resolve runtime
  # providers through the final library's Implib trampolines, not SDK targets.
  if(GENERATIVEQC_PYTHON_WHEEL)
    generativeqc_ensure_cuda_wheel_import_interface()
    target_link_libraries(generativeqc_libxc_semilocal_cuda PRIVATE generativeqc_cuda_wheel_imports)
  else()
    target_link_libraries(generativeqc_libxc_semilocal_cuda PRIVATE CUDA::cudart)
  endif()
  set_target_properties(generativeqc_libxc_semilocal_cuda PROPERTIES
    POSITION_INDEPENDENT_CODE ON CXX_STANDARD 20 CUDA_STANDARD 20
    CUDA_ARCHITECTURES "${_generativeqc_cuda_compile_architectures}")
  generativeqc_set_cuda_compile_pool(generativeqc_libxc_semilocal_cuda "${_generativeqc_cuda_compile_pool}")
  target_sources(${target} PRIVATE $<TARGET_OBJECTS:generativeqc_libxc_semilocal_cuda>)
  add_dependencies(${target} generativeqc_libxc_semilocal_cuda_codegen)
  target_include_directories(${target} PRIVATE "${GENERATIVEQC_LIBXC_SEMILOCAL_CUDA_DIRECTORY}")
  # Standalone code-generation consumers can include this module without the
  # root project options. In that case retain the generator's default schedule.
  set(_generativeqc_grid_matrix_args)
  if(DEFINED GENERATIVEQC_CUDA_XC_MATRIX_TILE)
    list(APPEND _generativeqc_grid_matrix_args --xc-matrix-tile "${GENERATIVEQC_CUDA_XC_MATRIX_TILE}")
  endif()
  generativeqc_register_generated_sources(
    NAME generativeqc_grid_policy_codegen
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_grid_kernels.py"
    OUTPUTS "${GENERATIVEQC_GRID_SOURCE}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/src/dft/cuda_xc_kernels.cuh"
      "${GENERATIVEQC_B3LYP_CUDA_HEADER}"
      "${GENERATIVEQC_R2SCAN_CUDA_HEADER}"
      "${GENERATIVEQC_WB97MV_CUDA_HEADER}"
      "${GENERATIVEQC_GQC_RXN3C_CUDA_HEADER}"
      "${GENERATIVEQC_SPLIT_HYBRID_CUDA_HEADER}"
      ${_generativeqc_split_hybrid_point_headers}
      "${GENERATIVEQC_LIBXC_SEMILOCAL_CUDA_DIRECTORY}/generated_libxc_semilocal_cuda_registry.hpp"
    COMPILE_OPTIONS "${_generativeqc_grid_fp_contract_option}"
    ARGS --output "${GENERATIVEQC_GRID_SOURCE}"
      ${_generativeqc_grid_matrix_args} ${_generativeqc_grid_ao_schedule_args}
      ${_generativeqc_split_hybrid_point_args})
  # Share the single compiled grid-policy object between the main library and
  # standalone CUDA DFT/COSX test executables so heavy XC point/grid kernels
  # are not compiled three times in builds with tests enabled.
  add_library(generativeqc_grid_policy_cuda OBJECT "${GENERATIVEQC_GRID_SOURCE}")
  add_dependencies(generativeqc_grid_policy_cuda generativeqc_grid_policy_codegen)
  target_include_directories(generativeqc_grid_policy_cuda PRIVATE
    "$<TARGET_PROPERTY:${target},INCLUDE_DIRECTORIES>"
    "${GENERATIVEQC_LIBXC_SEMILOCAL_CUDA_DIRECTORY}")
  target_compile_definitions(generativeqc_grid_policy_cuda PRIVATE
    "$<TARGET_PROPERTY:${target},COMPILE_DEFINITIONS>")
  if(GENERATIVEQC_PYTHON_WHEEL)
    generativeqc_ensure_cuda_wheel_import_interface()
    target_link_libraries(generativeqc_grid_policy_cuda PRIVATE generativeqc_cuda_wheel_imports)
  else()
    target_link_libraries(generativeqc_grid_policy_cuda PRIVATE CUDA::cudart)
  endif()
  set_target_properties(generativeqc_grid_policy_cuda PROPERTIES
    POSITION_INDEPENDENT_CODE ON CXX_STANDARD 20 CUDA_STANDARD 20
    CUDA_ARCHITECTURES "${_generativeqc_cuda_compile_architectures}")
  if(NOT CMAKE_CUDA_COMPILER)
    # Codegen-only CMake probes enable only CXX while exercising the production
    # declaration; supply a linker language so OBJECT target generation succeeds.
    set_target_properties(generativeqc_grid_policy_cuda PROPERTIES LINKER_LANGUAGE CXX)
  endif()
  generativeqc_set_cuda_compile_pool(generativeqc_grid_policy_cuda "${_generativeqc_cuda_compile_pool}")
  if(GENERATIVEQC_CUDA_FAST_COMPILE)
    target_compile_options(generativeqc_grid_policy_cuda PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--Ofast-compile=max>)
  endif()
  target_sources(${target} PRIVATE $<TARGET_OBJECTS:generativeqc_grid_policy_cuda>)

  set(GENERATIVEQC_RCCSD_CUDA_SOURCE
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_rccsd_cuda.cu")
  generativeqc_register_generated_sources(
    NAME generativeqc_df_ao_cuda_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_df_ao_native.py"
    OUTPUTS "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_ao_source.cu"
    DEPENDS ${GENERATIVEQC_RCCSD_GENERATOR_INPUTS}
      "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_uccsd_native.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/df_ao_source.py"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_ao_source.hpp"
    ARGS --cuda-source "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_ao_source.cu")
  generativeqc_register_generated_sources(
    NAME generativeqc_uccsd_cuda_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_uccsd_native.py"
    OUTPUTS "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_uccsd_cuda.cu"
    DEPENDS ${GENERATIVEQC_RCCSD_GENERATOR_INPUTS}
      "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_uccsd_native.py"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_uccsd_response.hpp"
    ARGS --cuda-source "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_uccsd_cuda.cu")
  generativeqc_register_generated_sources(
    NAME generativeqc_rccsd_cuda_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_rccsd_native.py"
    OUTPUTS "${GENERATIVEQC_RCCSD_CUDA_SOURCE}"
    DEPENDS ${GENERATIVEQC_RCCSD_GENERATOR_INPUTS}
    ARGS ${_generativeqc_native_arena_args} --cuda-source "${GENERATIVEQC_RCCSD_CUDA_SOURCE}")

  set(GENERATIVEQC_TRIPLES_RESPONSE_CUDA_SOURCE
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_triples_response_cuda.cu")
  generativeqc_register_generated_sources(
    NAME generativeqc_triples_response_cuda_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_rccsd_native.py"
    OUTPUTS "${GENERATIVEQC_TRIPLES_RESPONSE_CUDA_SOURCE}"
    DEPENDS ${GENERATIVEQC_RCCSD_GENERATOR_INPUTS}
    ARGS ${_generativeqc_native_arena_args} --triples-cuda-source "${GENERATIVEQC_TRIPLES_RESPONSE_CUDA_SOURCE}")

  set(GENERATIVEQC_TRIPLES_FOCK_CUDA_SOURCE
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_triples_fock_response_cuda.cu")
  generativeqc_register_generated_sources(
    NAME generativeqc_triples_fock_cuda_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_rccsd_native.py"
    OUTPUTS "${GENERATIVEQC_TRIPLES_FOCK_CUDA_SOURCE}"
    DEPENDS ${GENERATIVEQC_RCCSD_GENERATOR_INPUTS}
    ARGS ${_generativeqc_native_arena_args} --triples-fock-cuda-source "${GENERATIVEQC_TRIPLES_FOCK_CUDA_SOURCE}")

  set(GENERATIVEQC_RCCSDT_CUDA_SOURCE
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_rccsdt_cuda.cu")
  generativeqc_register_generated_sources(
    NAME generativeqc_rccsdt_cuda_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_rccsdt_cuda.py"
    OUTPUTS "${GENERATIVEQC_RCCSDT_CUDA_SOURCE}"
    DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_rccsdt_cuda.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_rccsdt_native.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/cc/triples.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/cc/triples_cuda.hpp"
    ARGS --output "${GENERATIVEQC_RCCSDT_CUDA_SOURCE}")

  set(GENERATIVEQC_DF_OCCUPIED_TRIPLES_SOURCES
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_occupied_triples.hpp"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_occupied_triples_cuda.cuh"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_occupied_triples_cuda.cu")
  generativeqc_register_generated_sources(
    NAME generativeqc_df_occupied_triples_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_df_occupied_triples.py"
    OUTPUTS ${GENERATIVEQC_DF_OCCUPIED_TRIPLES_SOURCES}
    DEPENDS
      ${GENERATIVEQC_RCCSD_GENERATOR_INPUTS}
      "${GENERATIVE_COMPILER_DIR}/tensor/indexed_cuda_reduction.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/scalar_cpp.py"
      "${GENERATIVE_COMPILER_DIR}/tensor/cuda_gemm.py"
    ARGS ${_generativeqc_native_arena_args} --output-dir "${CMAKE_CURRENT_BINARY_DIR}/generated")

  generativeqc_register_generated_sources(
    NAME generativeqc_df_lambda_codegen
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_df_lambda.py"
    OUTPUTS
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_lambda.hpp"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_lambda_cuda.cuh"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_lambda_cuda_part0.cu"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_lambda_cuda_part1.cu"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_lambda_cuda_part2.cu"
    DEPENDS ${GENERATIVEQC_RCCSD_GENERATOR_INPUTS}
    ARGS ${_generativeqc_native_arena_args} --cuda-shards --output-dir "${CMAKE_CURRENT_BINARY_DIR}/generated")

  set(GENERATIVEQC_MP2_GENERATED_DIRECTORY
      "${CMAKE_CURRENT_BINARY_DIR}/generated/mp2")
  set(GENERATIVEQC_MP2_GENERATED_SOURCES
      "${GENERATIVEQC_MP2_GENERATED_DIRECTORY}/mp2_cuda_table.cu"
      "${GENERATIVEQC_MP2_GENERATED_DIRECTORY}/mp2_pair_energy.cuh")
  set(GENERATIVEQC_MP2_ARCHITECTURES "")
  foreach(_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
    string(REGEX REPLACE "-.*$" "" _numeric_arch "${_arch}")
    list(APPEND GENERATIVEQC_MP2_ARCHITECTURES "${_numeric_arch}")
  endforeach()
  list(REMOVE_DUPLICATES GENERATIVEQC_MP2_ARCHITECTURES)
  foreach(_arch IN LISTS GENERATIVEQC_MP2_ARCHITECTURES)
    foreach(_tile 1 2 4 8)
      list(APPEND GENERATIVEQC_MP2_GENERATED_SOURCES
           "${GENERATIVEQC_MP2_GENERATED_DIRECTORY}/mp2_sm${_arch}_t${_tile}_runtime.cu")
    endforeach()
  endforeach()
  file(GLOB GENERATIVEQC_MP2_GENERATOR_INPUTS CONFIGURE_DEPENDS
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/method/mp2_schedule.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/mp2/*.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/tools/generativeqc_mp2/*.py"
       "${CMAKE_CURRENT_SOURCE_DIR}/tools/generativeqc_posthf/*.py")
  list(APPEND GENERATIVEQC_MP2_GENERATOR_INPUTS
       ${GENERATIVE_COMPILER_CANONICAL_SOURCES})
  generativeqc_register_generated_sources(
    TARGET ${target}
    ADD_TO_TARGET
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_mp2_native.py"
    OUTPUTS ${GENERATIVEQC_MP2_GENERATED_SOURCES}
    DEPENDS ${GENERATIVEQC_MP2_GENERATOR_INPUTS}
    ARGS
      --cuda-dir "${GENERATIVEQC_MP2_GENERATED_DIRECTORY}"
      --architectures "${GENERATIVEQC_MP2_ARCHITECTURES}")

  # Build-time dynamic-shape F12 CUDA/cuBLAS AOT headers (#3197).
  set(GENERATIVEQC_F12_CUDA_AOT_HEADERS
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_cabs_singles_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_coulomb_fit_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_robust_df_pair_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_mp2_molecular_pair_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_mp2_same_spin_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_mp2_opp_spin_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_ccsd_v_tile_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_ccsd_pair_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_df_rccsd_core_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_df_rccsd_tiled_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_df_uccsd_core_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_ucc_f12_ss_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_ucc_f12_ab_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_ucc_df_ladder_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_tplus_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_tf12_kohn_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_rhf_triples_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_uhf_triples_ss_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_uhf_triples_aab_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_ordinary_df_factors_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_df_ump2_same_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_df_ump2_opp_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_focal_combine_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_smooth_pno_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_smooth_local_f12_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_smooth_local_f12_uhf_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_smooth_sparse_cc_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_smooth_spatial_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_smooth_local_triples_cuda.cuh"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_smooth_uhf_pno_cuda.cuh")
  set(GENERATIVEQC_F12_CUDA_AOT_SHARDS
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_df_uccsd_core_cuda_part0.cu"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_df_uccsd_core_cuda_part1.cu"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_df_uccsd_core_cuda_part2.cu"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_df_uccsd_core_cuda_part3.cu"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_df_uccsd_core_cuda_part4.cu"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_df_rccsd_core_cuda_part0.cu"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_df_rccsd_core_cuda_part1.cu"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_df_rccsd_core_cuda_part2.cu"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_mp2_molecular_pair_cuda_part0.cu"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_mp2_molecular_pair_cuda_part1.cu"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_mp2_same_spin_cuda_part0.cu"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_mp2_same_spin_cuda_part1.cu"
      "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_f12_mp2_opp_spin_cuda_part0.cu")
  generativeqc_register_generated_sources(
    NAME generativeqc_f12_cuda_aot_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_f12_aot.py"
    OUTPUTS ${GENERATIVEQC_F12_CUDA_AOT_HEADERS} ${GENERATIVEQC_F12_CUDA_AOT_SHARDS}
    DEPENDS ${GENERATIVEQC_F12_AOT_GENERATOR_INPUTS}
    ARGS --output-dir "${GENERATIVEQC_F12_GENERATED_DIRECTORY}" --backend cuda --sharded
    COMMENT "Generating dynamic-shape F12 CUDA/cuBLAS AOT headers and shards")
  target_sources(${target} PRIVATE ${GENERATIVEQC_F12_CUDA_AOT_SHARDS})

  # Build-time compiler-owned l<=6 (through i-shell) CUDA DF Coulomb & F12 geminal headers.
  set(_df_i_deps
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/df_derivatives.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/df_derivatives_cuda.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/cuda.py")
  generativeqc_register_generated_sources(
    NAME generativeqc_df_i_coulomb_cuda_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_f12_df_shell_kernels.py"
    OUTPUTS "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_df_auxiliary_i_coulomb_cuda.cuh"
    DEPENDS ${_df_i_deps}
    ARGS --operator coulomb --output "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_df_auxiliary_i_coulomb_cuda.cuh"
    COMMENT "Generating compiler-owned l<=6 Coulomb DF CUDA AOT header")
  generativeqc_register_generated_sources(
    NAME generativeqc_df_i_geminal_cuda_codegen
    TARGET ${target}
    GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_f12_df_shell_kernels.py"
    OUTPUTS "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_df_auxiliary_i_geminal_cuda.cuh"
    DEPENDS ${_df_i_deps}
    ARGS --operator geminal --output "${GENERATIVEQC_F12_GENERATED_DIRECTORY}/generated_df_auxiliary_i_geminal_cuda.cuh"
    COMMENT "Generating compiler-owned l<=6 F12 geminal DF CUDA AOT header")
endmacro()

macro(generativeqc_add_codegen_pilot)
  if(Python3_Interpreter_FOUND)
    set(GENERATIVEQC_CODEGEN_PILOT_DIRECTORY
        "${CMAKE_CURRENT_BINARY_DIR}/generated/shell_kernels")
    set(GENERATIVEQC_CODEGEN_PILOT_OUTPUTS)
    foreach(axis x y z)
      set(output
          "${GENERATIVEQC_CODEGEN_PILOT_DIRECTORY}/eri_psss_${axis}_gradient.cuh")
      generativeqc_register_generated_sources(
        GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_shell_kernels.py"
        OUTPUTS "${output}"
        ARGS --shell-class psss --axis "${axis}" --output "${output}"
        COMMENT "Generating symbolic/CSE psss ${axis}-gradient CUDA pilot")
      list(APPEND GENERATIVEQC_CODEGEN_PILOT_OUTPUTS "${output}")
    endforeach()

    set(output
        "${GENERATIVEQC_CODEGEN_PILOT_DIRECTORY}/eri_dppp_xy_xyz_factored_gradient.cuh")
    generativeqc_register_generated_sources(
      GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_shell_kernels.py"
      OUTPUTS "${output}"
      ARGS
        --shell-class dppp --d-component xy --p-components xyz
        --lowering factored --output "${output}"
      COMMENT "Generating factored symbolic/CSE dppp xy/xyz CUDA candidate")
    list(APPEND GENERATIVEQC_CODEGEN_PILOT_OUTPUTS "${output}")
    add_custom_target(generativeqc_codegen_pilot DEPENDS ${GENERATIVEQC_CODEGEN_PILOT_OUTPUTS})
  endif()
endmacro()
