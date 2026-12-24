include_guard(GLOBAL)

# Resolve the complete package at configure time, keeping Python out of the
# deployed numerical runtime. Explicit partial inventories remain opt-in for
# development; neither selection permits runtime JIT or a missing-leaf fallback.
function(generativeqc_resolve_hessian_aot_inventory output_variable inventory)
  if(NOT Python3_EXECUTABLE)
    message(FATAL_ERROR "Hessian AOT generation requires build-time Python")
  endif()
  if(NOT "${inventory}" STREQUAL "")
    get_filename_component(_inventory "${inventory}" ABSOLUTE
      BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    if(NOT EXISTS "${_inventory}" OR IS_DIRECTORY "${_inventory}")
      message(FATAL_ERROR "Explicit Hessian AOT inventory is missing: ${_inventory}")
    endif()
  else()
    set(_profile "${GENERATIVEQC_HESSIAN_AOT_PROFILE}")
    if("${_profile}" STREQUAL "")
      set(_profile "full")
    endif()
    if(_profile STREQUAL "full")
      set(_max_angular 3)
      set(_max_auxiliary_angular 4)
      set(_profile_label "complete factorized orbital-f/auxiliary-g closure (full and erf DF)")
    elseif(_profile STREQUAL "slim")
      set(_max_angular 2)
      set(_max_auxiliary_angular 3)
      set(_profile_label "slim factorized orbital-d/auxiliary-f closure (full and erf DF)")
    else()
      message(FATAL_ERROR
        "Invalid GENERATIVEQC_HESSIAN_AOT_PROFILE='${_profile}'. Expected 'full' or 'slim'.")
    endif()
    set(_seed "${PROJECT_SOURCE_DIR}/manifests/hessian_aot_development.json")
    set(_completion "${PROJECT_SOURCE_DIR}/tools/complete_hessian_aot_inventory.py")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
      "${_seed}" "${_completion}"
      "${PROJECT_SOURCE_DIR}/tools/generate_hessian_aot.py"
      "${PROJECT_SOURCE_DIR}/python/generativeqc_compiler/integral/hessian_aot.py"
      "${PROJECT_SOURCE_DIR}/python/generativeqc_compiler/integral/shell_spec.py")
    set(_inventory "${CMAKE_CURRENT_BINARY_DIR}/generated/hessian_aot/inventory.json")
    execute_process(
      COMMAND "${Python3_EXECUTABLE}" "${_completion}"
              --inventory "${_seed}"
              --families overlap kinetic nuclear_attraction eri three_center_eri coulomb_metric
              --max-angular "${_max_angular}"
              --max-auxiliary-angular "${_max_auxiliary_angular}"
              --integral-schedule factorized --df-long-range
              --output "${_inventory}"
      WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
      RESULT_VARIABLE _result ERROR_VARIABLE _error)
    if(NOT _result EQUAL 0)
      message(FATAL_ERROR "Cannot generate ${_profile} Hessian AOT inventory: ${_error}")
    endif()
    message(STATUS "Hessian AOT (${_profile}): ${_profile_label}")
  endif()
  set(${output_variable} "${_inventory}" PARENT_SCOPE)
endfunction()

function(generativeqc_add_hessian_aot target inventory)
  generativeqc_resolve_hessian_aot_inventory(inventory "${inventory}")
  set(_generator "${PROJECT_SOURCE_DIR}/tools/generate_hessian_aot.py")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${inventory}" "${_generator}"
    "${PROJECT_SOURCE_DIR}/tools/hessian_aot_inventory.py")
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" "${_generator}"
            --inventory "${inventory}" --list-units
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    RESULT_VARIABLE _result OUTPUT_VARIABLE _programs ERROR_VARIABLE _error
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT _result EQUAL 0 OR "${_programs}" STREQUAL "")
    message(FATAL_ERROR "Invalid explicit Hessian AOT inventory: ${_error}")
  endif()
  set(_directory "${CMAKE_CURRENT_BINARY_DIR}/generated/hessian_aot")
  set(_sources)
  foreach(_program IN LISTS _programs)
    set(_output "${_directory}/${_program}")
    generativeqc_register_generated_sources(
      OUTPUTS "${_output}"
      GENERATOR "${_generator}"
      DEPENDS "${inventory}" "${PROJECT_SOURCE_DIR}/src/dft/hessian_aot.hpp"
      ARGS --inventory "${inventory}" --unit "${_program}" --output "${_output}"
      COMMENT "Generating native Hessian AD leaf ${_program}")
    list(APPEND _sources "${_output}")
  endforeach()
  # Keep each bounded s/p degree class in its own unit. The handwritten
  # runtime owns windows, status publication and resource admission.
  foreach(_kind IN ITEMS pair aux quartet fitted2 fitted3)
    if(_kind STREQUAL "pair")
      set(_classes 00 01 10 11)
    elseif(_kind STREQUAL "aux")
      set(_classes 00 10)
    elseif(_kind STREQUAL "fitted2")
      set(_classes 00 10 11)
    elseif(_kind STREQUAL "fitted3")
      set(_classes 00 01 10 11 20 21)
    else()
      set(_classes 00 10 11 20 21 22)
    endif()
    foreach(_class IN LISTS _classes)
      string(SUBSTRING "${_class}" 0 1 _left)
      string(SUBSTRING "${_class}" 1 1 _right)
      set(_output "${_directory}/contracted_${_kind}_${_class}.cu")
      generativeqc_register_generated_sources(
        OUTPUTS "${_output}"
        GENERATOR "${PROJECT_SOURCE_DIR}/tools/generate_contracted_coulomb.py"
        DEPENDS "${PROJECT_SOURCE_DIR}/src/dft/contracted_coulomb.hpp"
        ARGS --kind "${_kind}" --left "${_left}" --right "${_right}" --output "${_output}"
        COMMENT "Generating contracted Coulomb ${_kind} ${_class}")
      list(APPEND _sources "${_output}")
    endforeach()
  endforeach()
  set(_registry "${_directory}/registry.cpp")
  generativeqc_register_generated_sources(
    OUTPUTS "${_registry}" GENERATOR "${_generator}" DEPENDS "${inventory}"
    ARGS --inventory "${inventory}" --registry --output "${_registry}"
    COMMENT "Generating explicit native Hessian AD leaf registry")
  set(_gmres "${CMAKE_CURRENT_BINARY_DIR}/generated/response/cuda_gmres_kernels.cuh")
  generativeqc_register_generated_sources(
    OUTPUTS "${_gmres}" GENERATOR "${PROJECT_SOURCE_DIR}/tools/codegen.py"
    DEPENDS "${PROJECT_SOURCE_DIR}/src/response/cuda_gmres.hpp"
    ARGS cuda_gmres --output "${_gmres}"
    COMMENT "Generating numerically device-only native GMRES kernels")
  set(_cpks "${CMAKE_CURRENT_BINARY_DIR}/generated/response/ks_cpks_maps.cuh")
  generativeqc_register_generated_sources(
    OUTPUTS "${_cpks}" GENERATOR "${PROJECT_SOURCE_DIR}/tools/generate_ks_cpks.py"
    DEPENDS "${PROJECT_SOURCE_DIR}/src/response/cuda_cpks.hpp"
    ARGS --output "${_cpks}"
    COMMENT "Generating compiler-AD native RKS/UKS response maps")
  set(_grid "${CMAKE_CURRENT_BINARY_DIR}/generated/response/wb97mv_grid_response.cuh")
  generativeqc_register_generated_sources(
    OUTPUTS "${_grid}" GENERATOR "${PROJECT_SOURCE_DIR}/tools/generate_wb97mv_grid_response.py"
    DEPENDS "${PROJECT_SOURCE_DIR}/src/dft/cuda_wb97mv_grid.hpp"
    ARGS --output "${_grid}"
    COMMENT "Generating compiler-AD native WB97M-V grid response")
  set(_fock "${CMAKE_CURRENT_BINARY_DIR}/generated/response/wb97mv_fock_response.cuh")
  generativeqc_register_generated_sources(
    OUTPUTS "${_fock}" GENERATOR "${PROJECT_SOURCE_DIR}/tools/generate_wb97mv_fock_response.py"
    DEPENDS "${PROJECT_SOURCE_DIR}/src/dft/cuda_ks_wb97mv_response.hpp"
    ARGS --output "${_fock}"
    COMMENT "Generating compiler-AD native WB97M-V physical Fock response")
  set(_geometry "${CMAKE_CURRENT_BINARY_DIR}/generated/response/grid_geometry_response.cuh")
  generativeqc_register_generated_sources(
    OUTPUTS "${_geometry}" GENERATOR "${PROJECT_SOURCE_DIR}/tools/generate_grid_geometry_response.py"
    DEPENDS "${PROJECT_SOURCE_DIR}/src/dft/cuda_grid_geometry.hpp"
    ARGS --output "${_geometry}"
    COMMENT "Generating compiler-AD native moving-grid geometry response")
  set(_nuclear "${CMAKE_CURRENT_BINARY_DIR}/generated/response/wb97mv_nuclear_grid.cuh")
  generativeqc_register_generated_sources(
    OUTPUTS "${_nuclear}" GENERATOR "${PROJECT_SOURCE_DIR}/tools/generate_wb97mv_nuclear_grid.py"
    DEPENDS "${PROJECT_SOURCE_DIR}/src/dft/cuda_wb97mv_grid.hpp"
    ARGS --output "${_nuclear}"
    COMMENT "Generating compiler-AD native WB97M-V moving-grid response")
  set(_one_electron "${CMAKE_CURRENT_BINARY_DIR}/generated/response/nuclear_integral_response.cuh")
  generativeqc_register_generated_sources(
    OUTPUTS "${_one_electron}" GENERATOR "${PROJECT_SOURCE_DIR}/tools/generate_nuclear_integral_response.py"
    DEPENDS "${PROJECT_SOURCE_DIR}/src/integrals/cuda_one_electron_response.hpp"
    ARGS --output "${_one_electron}"
    COMMENT "Generating compiler-AD native weighted integral response")
  set(_nuclear_jk "${CMAKE_CURRENT_BINARY_DIR}/generated/response/wb97mv_nuclear_jk.cuh")
  generativeqc_register_generated_sources(
    OUTPUTS "${_nuclear_jk}" GENERATOR "${PROJECT_SOURCE_DIR}/tools/generate_wb97mv_nuclear_jk.py"
    DEPENDS "${PROJECT_SOURCE_DIR}/src/dft/cuda_wb97mv_nuclear_jk.hpp"
    ARGS --output "${_nuclear_jk}"
    COMMENT "Generating compiler-AD native WB97M-V J/K nuclear response")
  set(_df "${CMAKE_CURRENT_BINARY_DIR}/generated/response/wb97mv_df_response.cuh")
  generativeqc_register_generated_sources(
    OUTPUTS "${_df}" GENERATOR "${PROJECT_SOURCE_DIR}/tools/generate_wb97mv_df_response.py"
    DEPENDS "${PROJECT_SOURCE_DIR}/src/dft/cuda_wb97mv_df_response.hpp"
    ARGS --output "${_df}"
    COMMENT "Generating compiler-AD native WB97M-V fitted-primary response")
  set(_ecp "${CMAKE_CURRENT_BINARY_DIR}/generated/response/ecp_response.cuh")
  set(_stationary "${CMAKE_CURRENT_BINARY_DIR}/generated/response/wb97mv_stationary_assembly.cuh")
  set(_stationary_model "${CMAKE_CURRENT_BINARY_DIR}/generated/response/wb97mv_stationary_model.hpp")
  generativeqc_register_generated_sources(
    OUTPUTS "${_stationary}" "${_stationary_model}" GENERATOR "${PROJECT_SOURCE_DIR}/tools/generate_wb97mv_stationary_assembly.py"
    DEPENDS "${PROJECT_SOURCE_DIR}/src/dft/cuda_ks_wb97mv_hessian.hpp"
    ARGS --output "${_stationary}" --model-output "${_stationary_model}"
    COMMENT "Generating compiler-owned native stationary WB97M-V assembly")
  set(_ecp_quadrature "${CMAKE_CURRENT_BINARY_DIR}/generated/response/ecp_quadrature.hpp")
  set(_ecp_density "${CMAKE_CURRENT_BINARY_DIR}/generated/response/ecp_density.cuh")
  generativeqc_register_generated_sources(
    OUTPUTS "${_ecp}" "${_ecp_quadrature}" "${_ecp_density}" GENERATOR "${PROJECT_SOURCE_DIR}/tools/generate_ecp_response.py"
    DEPENDS "${PROJECT_SOURCE_DIR}/src/integrals/cuda_ecp_nuclear_response.hpp"
    ARGS --output "${_ecp}" --quadrature "${_ecp_quadrature}" --density-output "${_ecp_density}"
    COMMENT "Generating compiler-AD residual ECP response and fixed quadrature")
  set(_b3lyp_response "${CMAKE_CURRENT_BINARY_DIR}/generated/response/b3lyp_direction.cuh")
  generativeqc_register_generated_sources(
    OUTPUTS "${_b3lyp_response}"
    GENERATOR "${PROJECT_SOURCE_DIR}/tools/generate_xc_b3lyp_cuda.py"
    DEPENDS
      "${PROJECT_SOURCE_DIR}/python/generativeqc_compiler/xc/semilocal_codegen.py"
      "${PROJECT_SOURCE_DIR}/python/generativeqc_compiler/xc/b3lyp_production_policy.py"
    ARGS --response-output "${_b3lyp_response}"
    COMMENT "Generating compiler-AD B3LYP point response from its SCF model")
  set(_r2scan_response "${CMAKE_CURRENT_BINARY_DIR}/generated/response/r2scan_stationary.cuh")
  generativeqc_register_generated_sources(
    OUTPUTS "${_r2scan_response}"
    GENERATOR "${PROJECT_SOURCE_DIR}/tools/generate_xc_r2scan_cuda.py"
    DEPENDS "${PROJECT_SOURCE_DIR}/python/generativeqc_compiler/xc/r2scan_stationary.py"
    ARGS --stationary-output "${_r2scan_response}"
    COMMENT "Generating variational r2SCAN point value and response")
  set(_wb97x_response "${CMAKE_CURRENT_BINARY_DIR}/generated/response/wb97x_stationary.cuh")
  generativeqc_register_generated_sources(
    OUTPUTS "${_wb97x_response}"
    GENERATOR "${PROJECT_SOURCE_DIR}/tools/generate_xc_wb97x_stationary.py"
    DEPENDS "${PROJECT_SOURCE_DIR}/python/generativeqc_compiler/xc/host_range_point.py"
    ARGS --output "${_wb97x_response}"
    COMMENT "Generating variational WB97X point value and f_xc action")
  set(_gqc_rxn3c_response "${CMAKE_CURRENT_BINARY_DIR}/generated/response/gqc_rxn3c_stationary.cuh")
  generativeqc_register_generated_sources(
    OUTPUTS "${_gqc_rxn3c_response}"
    GENERATOR "${PROJECT_SOURCE_DIR}/tools/generate_xc_gqc_rxn3c_stationary.py"
    DEPENDS
      "${PROJECT_SOURCE_DIR}/python/generativeqc_compiler/xc/gqc_rxn3c.py"
      "${PROJECT_SOURCE_DIR}/python/generativeqc_compiler/xc/gqc_rxn3c_stationary.py"
      "${PROJECT_SOURCE_DIR}/python/generativeqc_compiler/xc/wb97mv_maple.py"
    ARGS --output "${_gqc_rxn3c_response}"
    COMMENT "Generating GQC-Rxn-3c stationary point value and f_xc action")
  set(_split_hybrid_responses)
  foreach(_key IN ITEMS M062X MN15)
    if(GENERATIVEQC_ENABLE_${_key}_STATIONARY_POINT)
      string(TOLOWER "${_key}" _stem)
      set(_method "${_key}")
      if(_key STREQUAL "M062X")
        set(_method "M06-2X")
        set(_stem "m06_2x")
      endif()
      set(_split_response "${CMAKE_CURRENT_BINARY_DIR}/generated/response/${_stem}_stationary.cuh")
      generativeqc_register_generated_sources(
        OUTPUTS "${_split_response}"
        GENERATOR "${PROJECT_SOURCE_DIR}/tools/generate_xc_split_hybrid_stationary.py"
        DEPENDS "${PROJECT_SOURCE_DIR}/python/generativeqc_compiler/xc/split_hybrid_stationary.py"
        ARGS --method "${_method}" --output "${_split_response}"
        COMMENT "Generating variational ${_method} point value and response")
      list(APPEND _split_hybrid_responses "${_split_response}")
    endif()
  endforeach()
  add_library(${target} STATIC ${_sources} "${_registry}" "${_gmres}" "${_cpks}" "${_grid}" "${_fock}" "${_geometry}" "${_nuclear}" "${_one_electron}" "${_nuclear_jk}" "${_df}" "${_ecp}" "${_ecp_quadrature}" "${_ecp_density}" "${_b3lyp_response}" "${_r2scan_response}" "${_wb97x_response}" "${_gqc_rxn3c_response}"
    ${_split_hybrid_responses} "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_split_hybrid_registry.cuh"
    "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_symmetric_matrix_function.cuh"
    "${_stationary}" "${_stationary_model}" "${PROJECT_SOURCE_DIR}/src/dft/cuda_ks_wb97mv_hessian.cu"
    "${PROJECT_SOURCE_DIR}/src/dft/hessian_aot.cpp"
    "${PROJECT_SOURCE_DIR}/src/response/cuda_cpks.cu"
    "${PROJECT_SOURCE_DIR}/src/dft/cuda_wb97mv_grid.cu"
    "${PROJECT_SOURCE_DIR}/src/dft/cuda_grid_geometry.cu"
    "${PROJECT_SOURCE_DIR}/src/dft/cuda_ks_wb97mv_response.cu"
    "${PROJECT_SOURCE_DIR}/src/dft/cuda_ks_one_electron_response.cu"
    "${PROJECT_SOURCE_DIR}/src/dft/cuda_wb97mv_nuclear_jk.cu"
    "${PROJECT_SOURCE_DIR}/src/dft/cuda_ks_wb97mv_nuclear_jk.cu"
    "${PROJECT_SOURCE_DIR}/src/dft/cuda_wb97mv_df_response.cu"
    "${PROJECT_SOURCE_DIR}/src/dft/cuda_ks_wb97mv_df_response.cu"
    "${PROJECT_SOURCE_DIR}/src/dft/cuda_ks_wb97mv_df_nuclear.cu"
    "${PROJECT_SOURCE_DIR}/src/dft/cuda_wb97mv_df_sweep.cu"
    "${PROJECT_SOURCE_DIR}/src/dft/cuda_ks_wb97mv_ecp_nuclear.cu"
    "${PROJECT_SOURCE_DIR}/src/integrals/cuda_one_electron_response.cu"
    "${PROJECT_SOURCE_DIR}/src/integrals/cuda_df_nuclear_response.cu"
    "${PROJECT_SOURCE_DIR}/src/integrals/cuda_ecp_nuclear_response.cu"
    "${PROJECT_SOURCE_DIR}/src/response/cuda_gmres.cu")
  if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND NOT APPLE
     AND NOT CMAKE_SCRIPT_MODE_FILE
     AND NOT GENERATIVEQC_CUDA_PROVIDER STREQUAL "cumetal")
    # Pure host-only orchestration files (zero __global__/__device__ kernels):
    # compile with host CXX rather than nvcc.
    set_source_files_properties(
      "${PROJECT_SOURCE_DIR}/src/dft/cuda_ks_one_electron_response.cu"
      "${PROJECT_SOURCE_DIR}/src/dft/cuda_ks_wb97mv_df_nuclear.cu"
      "${PROJECT_SOURCE_DIR}/src/dft/cuda_ks_wb97mv_df_response.cu"
      "${PROJECT_SOURCE_DIR}/src/dft/cuda_ks_wb97mv_nuclear_jk.cu"
      PROPERTIES LANGUAGE CXX)
  endif()
  generativeqc_set_cuda_compile_pool(${target} "${_generativeqc_aot_compile_pool}")
  # A standalone Hessian build must generate its dispersion headers without
  # relying on the core library's independent consumers to build them first.
  add_dependencies(${target}
    generativeqc_d3_codegen
    generativeqc_dispersion_scalar_codegen
    generativeqc_method_parameters_codegen
    generativeqc_nonlocal_pair_codegen)
  target_compile_features(${target} PUBLIC cxx_std_20)
  target_include_directories(${target} PUBLIC "${PROJECT_SOURCE_DIR}/src"
    PRIVATE "${PROJECT_SOURCE_DIR}/include")
  target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated"
    ${GENERATIVEQC_CUDA_TOOLKIT_INCLUDE_DIRS})
  if(GENERATIVEQC_PYTHON_WHEEL)
    # The final wheel binaries resolve CUDA imports; a static leaf archive
    # only needs the compiler headers and the wheel's link interface.
    generativeqc_ensure_cuda_wheel_import_interface()
    target_link_libraries(${target} PUBLIC generativeqc_cuda_wheel_imports)
  else()
    target_link_libraries(${target} PUBLIC CUDA::cudart CUDA::cublas)
  endif()
  target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>")
  # Both moving-grid consumers include the generated force-owner pair layout.
  set_property(SOURCE "${PROJECT_SOURCE_DIR}/src/dft/cuda_grid_geometry.cu"
    "${PROJECT_SOURCE_DIR}/src/dft/cuda_wb97mv_grid.cu" APPEND
    PROPERTY COMPILE_OPTIONS --expt-relaxed-constexpr)
  # Keep FP64 multiply-add contraction local to Hessian grid geometry;
  # ordinary grids, functional evaluation, and integral AD keep their policies.
  set_property(SOURCE "${PROJECT_SOURCE_DIR}/src/dft/cuda_grid_geometry.cu" APPEND
    PROPERTY COMPILE_OPTIONS --fmad=true)
  set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON
    CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_SEPARABLE_COMPILATION OFF)
  if(GENERATIVEQC_BUILD_TESTS)
    add_executable(generativeqc_cuda_pseudoinverse_second_probe
      "${PROJECT_SOURCE_DIR}/tests/native/cuda_pseudoinverse_second_probe.cu"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_symmetric_matrix_function.cuh")
    target_include_directories(generativeqc_cuda_pseudoinverse_second_probe PRIVATE
      "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_link_libraries(generativeqc_cuda_pseudoinverse_second_probe PRIVATE CUDA::cudart)
    target_compile_options(generativeqc_cuda_pseudoinverse_second_probe PRIVATE --fmad=false)
    set_target_properties(generativeqc_cuda_pseudoinverse_second_probe PROPERTIES
      CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    add_executable(generativeqc_hessian_aot_probe
      "${PROJECT_SOURCE_DIR}/tests/native/hessian_aot_probe.cpp")
    target_link_libraries(generativeqc_hessian_aot_probe PRIVATE ${target})
    add_executable(generativeqc_cuda_gmres_probe
      "${PROJECT_SOURCE_DIR}/tests/native/cuda_gmres_probe.cu")
    target_link_libraries(generativeqc_cuda_gmres_probe PRIVATE ${target})
    target_compile_options(generativeqc_cuda_gmres_probe PRIVATE
      "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>")
    set_target_properties(generativeqc_cuda_gmres_probe PROPERTIES
      CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    add_executable(generativeqc_cuda_cpks_probe
      "${PROJECT_SOURCE_DIR}/tests/native/cuda_cpks_probe.cu")
    target_link_libraries(generativeqc_cuda_cpks_probe PRIVATE ${target})
    target_compile_options(generativeqc_cuda_cpks_probe PRIVATE
      "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>")
    set_target_properties(generativeqc_cuda_cpks_probe PROPERTIES
      CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    add_executable(generativeqc_cuda_wb97mv_grid_probe
      "${PROJECT_SOURCE_DIR}/tests/native/cuda_wb97mv_grid_probe.cpp")
    target_include_directories(generativeqc_cuda_wb97mv_grid_probe PRIVATE
      "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_link_libraries(generativeqc_cuda_wb97mv_grid_probe PRIVATE ${target})
    add_executable(generativeqc_ks_wb97mv_grid_probe
      "${PROJECT_SOURCE_DIR}/tests/native/ks_wb97mv_grid_probe.cpp")
    target_link_libraries(generativeqc_ks_wb97mv_grid_probe PRIVATE ${target} generativeqc)
    add_executable(generativeqc_ks_wb97mv_hessian_probe
      "${PROJECT_SOURCE_DIR}/tests/native/ks_wb97mv_hessian_probe.cpp")
    target_link_libraries(generativeqc_ks_wb97mv_hessian_probe PRIVATE ${target} generativeqc)
    if("${GENERATIVEQC_HESSIAN_AOT_INVENTORY}" STREQUAL "")
      add_test(NAME cuda_hessian_factored_host_admission
        COMMAND generativeqc_ks_wb97mv_hessian_probe factored-admission)
      set_tests_properties(cuda_hessian_factored_host_admission PROPERTIES TIMEOUT 180)
    endif()
    add_executable(generativeqc_cuda_grid_geometry_probe
      "${PROJECT_SOURCE_DIR}/tests/native/cuda_grid_geometry_probe.cpp")
    target_link_libraries(generativeqc_cuda_grid_geometry_probe PRIVATE ${target})
    add_executable(generativeqc_cuda_one_electron_probe
      "${PROJECT_SOURCE_DIR}/tests/native/cuda_one_electron_probe.cpp")
    target_link_libraries(generativeqc_cuda_one_electron_probe PRIVATE ${target} generativeqc)
    add_executable(generativeqc_cuda_one_electron_closure_tests
      "${PROJECT_SOURCE_DIR}/tests/native/cuda_one_electron_closure_tests.cpp")
    target_link_libraries(generativeqc_cuda_one_electron_closure_tests PRIVATE ${target})
    add_test(NAME cuda_one_electron_host_closure COMMAND generativeqc_cuda_one_electron_closure_tests)
    add_executable(generativeqc_cuda_wb97mv_nuclear_jk_probe
      "${PROJECT_SOURCE_DIR}/tests/native/cuda_wb97mv_nuclear_jk_probe.cpp")
    target_link_libraries(generativeqc_cuda_wb97mv_nuclear_jk_probe PRIVATE ${target} generativeqc)
    add_executable(generativeqc_cuda_wb97mv_jk_closure_tests
      "${PROJECT_SOURCE_DIR}/tests/native/cuda_wb97mv_jk_closure_tests.cpp")
    target_link_libraries(generativeqc_cuda_wb97mv_jk_closure_tests PRIVATE ${target})
    add_test(NAME cuda_wb97mv_jk_host_closure COMMAND generativeqc_cuda_wb97mv_jk_closure_tests)
    add_executable(generativeqc_cuda_wb97mv_df_probe
      "${PROJECT_SOURCE_DIR}/tests/native/cuda_wb97mv_df_probe.cpp")
    target_link_libraries(generativeqc_cuda_wb97mv_df_probe PRIVATE ${target} generativeqc)
    add_test(NAME cuda_wb97mv_df_host_admission COMMAND generativeqc_cuda_wb97mv_df_probe --host-only)
    add_executable(generativeqc_cuda_df_nuclear_probe
      "${PROJECT_SOURCE_DIR}/tests/native/cuda_df_nuclear_probe.cpp")
    target_link_libraries(generativeqc_cuda_df_nuclear_probe PRIVATE ${target} generativeqc)
    add_test(NAME cuda_df_nuclear_host_admission COMMAND generativeqc_cuda_df_nuclear_probe --host-only)
    add_executable(generativeqc_cuda_ecp_nuclear_probe
      "${PROJECT_SOURCE_DIR}/tests/native/cuda_ecp_nuclear_probe.cpp")
    target_link_libraries(generativeqc_cuda_ecp_nuclear_probe PRIVATE ${target} generativeqc)
    add_test(NAME cuda_ecp_nuclear_host_admission COMMAND generativeqc_cuda_ecp_nuclear_probe --host-only)
  endif()
endfunction()
