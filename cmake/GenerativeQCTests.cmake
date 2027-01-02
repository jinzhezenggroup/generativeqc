include_guard(GLOBAL)
include(CMakeParseArguments)

function(generativeqc_native_test target source)
  set(options NO_GENERATIVEQC NO_SRC_INCLUDE SKIP_77)
  set(multi_value_args LIBRARIES)
  cmake_parse_arguments(VNT "${options}" "" "${multi_value_args}" ${ARGN})
  add_executable(${target} ${source})
  if(NOT VNT_NO_GENERATIVEQC)
    target_link_libraries(${target} PRIVATE generativeqc ${VNT_LIBRARIES})
  elseif(VNT_LIBRARIES)
    target_link_libraries(${target} PRIVATE ${VNT_LIBRARIES})
  endif()
  if(NOT VNT_NO_SRC_INCLUDE)
    target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src"
      "${CMAKE_CURRENT_BINARY_DIR}/generated")
    add_dependencies(${target} generativeqc_nuclear_repulsion_codegen)
    if(NOT VNT_NO_GENERATIVEQC AND TARGET CUDA::cudart)
      # Internal device views expose CUDA types when the library enables CUDA.
      # Keep their toolkit usage requirements local to internal-header tests;
      # installed SDK consumers do not acquire a CUDA header dependency.
      target_link_libraries(${target} PRIVATE CUDA::cudart)
    endif()
  endif()
  add_test(NAME ${target} COMMAND ${target})
  if(VNT_SKIP_77)
    set_tests_properties(${target} PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endfunction()

function(generativeqc_add_ordered_history_cuda_compile_check)
  if(NOT GENERATIVEQC_ENABLE_CUDA OR
     NOT GENERATIVEQC_CUDA_PROVIDER STREQUAL "nvidia" OR
     NOT TARGET generativeqc_gfn2_cuda)
    return()
  endif()
  # Mandatory compile/link coverage for the optional device fixture. This is
  # never registered with CTest or loaded by the runtime test executable.
  add_library(generativeqc_ordered_history_cuda_compile_check SHARED
    tests/native/test_ordered_history_consumers.cu
    src/xtb/native/src/backends/cuda/gfn2_scc_mixer.cu)
  target_include_directories(generativeqc_ordered_history_cuda_compile_check PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/xtb/native"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/xtb/native/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_BINARY_DIR}/generated")
  target_compile_definitions(generativeqc_ordered_history_cuda_compile_check PRIVATE
    GENERATIVEQC_XTB_HAS_CUDA=1)
  # Match the native GFN2 archive. Compiler/cache flags remain inherited; in
  # particular, do not introduce an FMA override for this arithmetic fixture.
  set_target_properties(generativeqc_ordered_history_cuda_compile_check PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  if(NOT "${_generativeqc_cuda_compile_pool}" STREQUAL "")
    set_property(TARGET generativeqc_ordered_history_cuda_compile_check PROPERTY
                 JOB_POOL_COMPILE "${_generativeqc_cuda_compile_pool}")
  endif()
  target_link_libraries(generativeqc_ordered_history_cuda_compile_check PRIVATE CUDA::cudart)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(generativeqc_ordered_history_cuda_compile_check PRIVATE "LINKER:--no-undefined")
  endif()
  add_dependencies(generativeqc_ordered_history_cuda_compile_check generativeqc_ordered_history_codegen)
  add_dependencies(generativeqc_cuda_runtime_tests generativeqc_ordered_history_cuda_compile_check)
endfunction()

function(generativeqc_add_ordered_gram_host_admission_test)
  if(NOT GENERATIVEQC_ENABLE_CUDA OR
     NOT GENERATIVEQC_CUDA_PROVIDER STREQUAL "nvidia" OR
     NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    return()
  endif()
  get_target_property(_ordered_gram_library_type generativeqc TYPE)
  if(NOT _ordered_gram_library_type STREQUAL "SHARED_LIBRARY")
    # This gate exercises ELF interposition through the production DSO. The
    # monolithic CLI has its separate archive/package qualification.
    return()
  endif()
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  add_executable(generativeqc_ordered_gram_host_admission_tests
                 tests/native/test_ordered_gram_host_admission.cpp)
  target_link_libraries(generativeqc_ordered_gram_host_admission_tests PRIVATE
                        generativeqc CUDA::cudart)
  target_include_directories(generativeqc_ordered_gram_host_admission_tests PRIVATE
                             "${CMAKE_CURRENT_SOURCE_DIR}/src")
  target_compile_features(generativeqc_ordered_gram_host_admission_tests PRIVATE cxx_std_20)
  target_link_options(generativeqc_ordered_gram_host_admission_tests PRIVATE
                      "LINKER:--export-dynamic-symbol=cudaLaunchKernel"
                      "LINKER:--export-dynamic-symbol=cudaPeekAtLastError")
  add_test(NAME generativeqc_ordered_gram_host_admission_tests
           COMMAND "${Python3_EXECUTABLE}"
                   "${CMAKE_CURRENT_SOURCE_DIR}/tests/native/ordered_gram_host_admission.py"
                   "$<TARGET_FILE:generativeqc_ordered_gram_host_admission_tests>")
  set_tests_properties(generativeqc_ordered_gram_host_admission_tests PROPERTIES
                       TIMEOUT 60 ENVIRONMENT "CUDA_VISIBLE_DEVICES=")
endfunction()

macro(generativeqc_add_native_tests)
  enable_testing()
  # Algorithmic tests need no CUDA, native solver, Python, or external oracle.
  generativeqc_native_test(generativeqc_geometry_optimizer_tests
                       tests/native/test_geometry_optimizer.cpp
                       NO_GENERATIVEQC NO_SRC_INCLUDE)
  target_include_directories(generativeqc_geometry_optimizer_tests PRIVATE
                             "${CMAKE_CURRENT_SOURCE_DIR}/include")
  generativeqc_native_test(generativeqc_saddle_optimizer_tests
                       tests/native/test_saddle_optimizer.cpp NO_GENERATIVEQC)
  generativeqc_native_test(generativeqc_harmonic_modes_tests
                       tests/native/test_harmonic_modes.cpp NO_GENERATIVEQC)
  generativeqc_native_test(generativeqc_saddle_api_tests tests/native/test_saddle_api.cpp)
  generativeqc_native_test(generativeqc_cli_molecular_system_tests
                       tests/native/test_cli_molecular_system.cpp)
  generativeqc_native_test(generativeqc_rhf_external_bound_tests
                       tools/rhf_external_bound/verify.cpp)
  set_tests_properties(generativeqc_rhf_external_bound_tests PROPERTIES TIMEOUT 120)
  generativeqc_native_test(generativeqc_ks_mixed_warmup_tests
                       tests/native/test_ks_mixed_warmup.cpp NO_GENERATIVEQC)
  generativeqc_native_test(generativeqc_cuda_value_work_tests
                       tests/native/test_cuda_value_work.cpp NO_GENERATIVEQC)
  generativeqc_native_test(generativeqc_fleet_item_tests
                       tests/native/test_fleet_item.cpp NO_GENERATIVEQC)
  target_include_directories(generativeqc_fleet_item_tests PRIVATE
                             "${CMAKE_CURRENT_SOURCE_DIR}/include")
  generativeqc_native_test(generativeqc_df_ccsd_precision_policy_tests
                     tests/native/test_df_ccsd_precision_policy.cpp NO_GENERATIVEQC)
  if(GENERATIVEQC_ENABLE_CUDA)
    generativeqc_native_test(generativeqc_f12_runtime_tests
                       tests/native/test_f12_runtime.cpp
                       LIBRARIES CUDA::cudart CUDA::cublas)
    target_sources(generativeqc_f12_runtime_tests PRIVATE tests/native/test_f12_finite_retry.cu)
    set_tests_properties(generativeqc_f12_runtime_tests PROPERTIES TIMEOUT 120)
    generativeqc_native_test(generativeqc_f12_molecular_tests
                       tests/native/test_f12_molecular.cpp
                       LIBRARIES CUDA::cudart)
    set_tests_properties(generativeqc_f12_molecular_tests PROPERTIES TIMEOUT 180)
    generativeqc_native_test(generativeqc_f12_3203_3204_tests
                       tests/native/test_f12_3203_3204.cpp
                       LIBRARIES CUDA::cudart)
    set_tests_properties(generativeqc_f12_3203_3204_tests PROPERTIES TIMEOUT 420)
    generativeqc_native_test(generativeqc_f12_3205_3202_tests
                       tests/native/test_f12_3205_3202.cpp)
    set_tests_properties(generativeqc_f12_3205_3202_tests PROPERTIES TIMEOUT 240)
    generativeqc_native_test(generativeqc_f12_3199_3200_forces_tests
                       tests/native/test_f12_3199_3200_forces.cpp)
    set_tests_properties(generativeqc_f12_3199_3200_forces_tests PROPERTIES TIMEOUT 240)
    generativeqc_native_test(generativeqc_f12_3201_3206_tests
                       tests/native/test_f12_3201_3206.cpp)
    set_tests_properties(generativeqc_f12_3201_3206_tests PROPERTIES TIMEOUT 240)
    generativeqc_native_test(generativeqc_f12_3528_tests
                       tests/native/test_f12_3528.cpp)
    set_tests_properties(generativeqc_f12_3528_tests PROPERTIES TIMEOUT 240)
    generativeqc_native_test(generativeqc_f12_3529_tests
                       tests/native/test_f12_3529.cpp
                       LIBRARIES CUDA::cudart SKIP_77)
    set_tests_properties(generativeqc_f12_3529_tests PROPERTIES TIMEOUT 240)
    generativeqc_native_test(generativeqc_f12_3530_tests
                       tests/native/test_f12_3530.cpp)
    set_tests_properties(generativeqc_f12_3530_tests PROPERTIES TIMEOUT 300)
    generativeqc_native_test(generativeqc_f12_3531_tests
                       tests/native/test_f12_3531.cpp
                       LIBRARIES CUDA::cudart)
    set_tests_properties(generativeqc_f12_3531_tests PROPERTIES TIMEOUT 240)
    generativeqc_native_test(generativeqc_f12_3588_part1_tests
                       tests/native/test_f12_3588_part1.cpp
                       LIBRARIES CUDA::cudart)
    set_tests_properties(generativeqc_f12_3588_part1_tests PROPERTIES TIMEOUT 300)
    generativeqc_native_test(generativeqc_f12_3588_part2_triples_tests
                       tests/native/test_f12_3588_part2_triples.cpp)
    set_tests_properties(generativeqc_f12_3588_part2_triples_tests PROPERTIES TIMEOUT 300)
    generativeqc_native_test(generativeqc_f12_3588_part3_track_d_tests
                       tests/native/test_f12_3588_part3_track_d.cpp
                       LIBRARIES CUDA::cudart)
    set_tests_properties(generativeqc_f12_3588_part3_track_d_tests PROPERTIES TIMEOUT 300)
    generativeqc_native_test(generativeqc_f12_3588_part4_focal_tests
                       tests/native/test_f12_3588_part4_focal.cpp
                       LIBRARIES CUDA::cudart)
    set_tests_properties(generativeqc_f12_3588_part4_focal_tests PROPERTIES TIMEOUT 300)
    generativeqc_native_test(generativeqc_f12_3588_part5_c_abi_cuda_tests
                       tests/native/test_f12_3588_part5_c_abi_cuda.cpp
                       LIBRARIES CUDA::cudart)
    set_tests_properties(generativeqc_f12_3588_part5_c_abi_cuda_tests PROPERTIES TIMEOUT 300)
    generativeqc_native_test(generativeqc_f12_3588_part6_sec43_forces_tests
                       tests/native/test_f12_3588_part6_sec43_forces.cpp)
    set_tests_properties(generativeqc_f12_3588_part6_sec43_forces_tests PROPERTIES TIMEOUT 420)
    generativeqc_native_test(generativeqc_f12_3602_part1_contract_tplus_abi_tests
                       tests/native/test_f12_3602_part1_contract_tplus_abi.cpp
                       LIBRARIES Threads::Threads)
    set_tests_properties(generativeqc_f12_3602_part1_contract_tplus_abi_tests PROPERTIES TIMEOUT 300)
    generativeqc_native_test(generativeqc_f12_3621_smooth_dlpno_c_abi_tests
                       tests/native/test_f12_3621_smooth_dlpno_c_abi.cpp
                       LIBRARIES CUDA::cudart)
    set_tests_properties(generativeqc_f12_3621_smooth_dlpno_c_abi_tests PROPERTIES TIMEOUT 300)
    generativeqc_native_test(generativeqc_f12_3602_part4_scaling_tests
                       tests/native/test_f12_3602_part4_scaling.cpp)
    set_tests_properties(generativeqc_f12_3602_part4_scaling_tests PROPERTIES TIMEOUT 420)
    if(GENERATIVEQC_CUDA_PROVIDER STREQUAL "nvidia")
      generativeqc_native_test(generativeqc_f12_resident_vvvv_ozaki_tests
                         tests/native/test_f12_resident_vvvv_and_ozaki.cpp
                         LIBRARIES CUDA::cudart CUDA::cublas SKIP_77)
      set_tests_properties(generativeqc_f12_resident_vvvv_ozaki_tests PROPERTIES TIMEOUT 600)
      generativeqc_native_test(generativeqc_cuda_ozaki_ii_tests
                         tests/native/test_cuda_ozaki_ii.cu
                         LIBRARIES CUDA::cudart CUDA::cublas SKIP_77)
      set_tests_properties(generativeqc_cuda_ozaki_ii_tests PROPERTIES TIMEOUT 600)
    endif()
    generativeqc_native_test(generativeqc_f12_md_3c_df_gradient_cuda_tests
                       tests/native/test_f12_md_3c_df_gradient_cuda.cpp
                       LIBRARIES CUDA::cudart SKIP_77)
    set_tests_properties(generativeqc_f12_md_3c_df_gradient_cuda_tests PROPERTIES TIMEOUT 600)
    generativeqc_native_test(generativeqc_smooth_dlpno_phase1_tests
                       tests/native/test_smooth_dlpno_phase1.cpp
                       LIBRARIES CUDA::cudart CUDA::cublas)
    set_tests_properties(generativeqc_smooth_dlpno_phase1_tests PROPERTIES TIMEOUT 900)
    generativeqc_native_test(generativeqc_smooth_dlpno_phase2_tests
                       tests/native/test_smooth_dlpno_phase2.cpp
                       LIBRARIES CUDA::cudart CUDA::cublas)
    set_tests_properties(generativeqc_smooth_dlpno_phase2_tests PROPERTIES TIMEOUT 300)
    generativeqc_native_test(generativeqc_smooth_dlpno_phase3_tests
                       tests/native/test_smooth_dlpno_phase3.cpp
                       LIBRARIES CUDA::cudart CUDA::cublas)
    set_tests_properties(generativeqc_smooth_dlpno_phase3_tests PROPERTIES TIMEOUT 600)
    generativeqc_native_test(generativeqc_smooth_dlpno_phase4_uhf_tests
                       tests/native/test_smooth_dlpno_phase4_uhf.cpp
                       LIBRARIES CUDA::cudart CUDA::cublas)
    set_tests_properties(generativeqc_smooth_dlpno_phase4_uhf_tests PROPERTIES TIMEOUT 900)
    generativeqc_native_test(generativeqc_smooth_dlpno_phase4_focal_tests
                       tests/native/test_smooth_dlpno_phase4_focal.cpp)
    set_tests_properties(generativeqc_smooth_dlpno_phase4_focal_tests PROPERTIES TIMEOUT 900)
    generativeqc_native_test(generativeqc_dlpno_ccsd_t_tests
                       tests/native/test_dlpno_ccsd_t.cpp
                       LIBRARIES CUDA::cudart CUDA::cublas)
    set_tests_properties(generativeqc_dlpno_ccsd_t_tests
      PROPERTIES TIMEOUT 900 ENVIRONMENT "GENERATIVEQC_DLPNO_CCSDT_SLICE=core")
    add_test(NAME generativeqc_dlpno_ccsd_t_heldout_tests
      COMMAND generativeqc_dlpno_ccsd_t_tests --slice=heldout)
    set_tests_properties(generativeqc_dlpno_ccsd_t_heldout_tests PROPERTIES TIMEOUT 900)
    generativeqc_native_test(generativeqc_smooth_dlpno_sparse_tests
                       tests/native/test_smooth_dlpno_sparse.cpp
                       LIBRARIES CUDA::cudart CUDA::cublas)
    set_tests_properties(generativeqc_smooth_dlpno_sparse_tests
      PROPERTIES TIMEOUT 900 ENVIRONMENT "GENERATIVEQC_SPARSE_SLICE=core")
    add_test(NAME generativeqc_smooth_dlpno_sparse_local_tests
      COMMAND generativeqc_smooth_dlpno_sparse_tests --slice=local)
    set_tests_properties(generativeqc_smooth_dlpno_sparse_local_tests PROPERTIES TIMEOUT 900)
    add_test(NAME generativeqc_smooth_dlpno_sparse_scaling_tests
      COMMAND generativeqc_smooth_dlpno_sparse_tests --slice=scaling)
    set_tests_properties(generativeqc_smooth_dlpno_sparse_scaling_tests PROPERTIES TIMEOUT 900)
    generativeqc_native_test(generativeqc_smooth_dlpno_sparse_forces_tests
                       tests/native/test_smooth_dlpno_sparse_forces.cpp
                       LIBRARIES CUDA::cudart CUDA::cublas)
    set_tests_properties(generativeqc_smooth_dlpno_sparse_forces_tests PROPERTIES TIMEOUT 900)
    generativeqc_native_test(generativeqc_smooth_dlpno_sparse_crossings_tests
                       tests/native/test_smooth_dlpno_sparse_crossings.cpp)
    set_tests_properties(generativeqc_smooth_dlpno_sparse_crossings_tests PROPERTIES TIMEOUT 900)
    generativeqc_native_test(generativeqc_smooth_dlpno_adaptive_tests
                       tests/native/test_smooth_dlpno_adaptive.cpp
                       LIBRARIES CUDA::cudart CUDA::cublas)
    set_tests_properties(generativeqc_smooth_dlpno_adaptive_tests PROPERTIES TIMEOUT 900)
    generativeqc_native_test(generativeqc_smooth_dlpno_local_f12_tests
                       tests/native/test_smooth_dlpno_local_f12.cpp)
    set_tests_properties(generativeqc_smooth_dlpno_local_f12_tests PROPERTIES TIMEOUT 900)
    generativeqc_native_test(generativeqc_smooth_dlpno_local_f12_uhf_tests
                       tests/native/test_smooth_dlpno_local_f12_uhf.cpp
                       LIBRARIES CUDA::cudart CUDA::cublas)
    set_tests_properties(generativeqc_smooth_dlpno_local_f12_uhf_tests PROPERTIES TIMEOUT 900)
    generativeqc_native_test(generativeqc_smooth_dlpno_3621_m1b_tests
                       tests/native/test_smooth_dlpno_3621_m1b.cpp)
    set_tests_properties(generativeqc_smooth_dlpno_3621_m1b_tests PROPERTIES TIMEOUT 900)
    add_executable(generativeqc_dlpno_ccsdt_crossover_benchmark EXCLUDE_FROM_ALL
                   benchmarks/dlpno_ccsdt_crossover.cpp)
    target_link_libraries(generativeqc_dlpno_ccsdt_crossover_benchmark PRIVATE
                          generativeqc CUDA::cudart CUDA::cublas)
    target_include_directories(generativeqc_dlpno_ccsdt_crossover_benchmark PRIVATE
                               "${CMAKE_CURRENT_SOURCE_DIR}/src"
                               "${CMAKE_CURRENT_BINARY_DIR}/generated")
    add_executable(generativeqc_smooth_dlpno_scaling_benchmark EXCLUDE_FROM_ALL
                   benchmarks/smooth_dlpno_scaling.cpp)
    target_link_libraries(generativeqc_smooth_dlpno_scaling_benchmark PRIVATE
                          generativeqc CUDA::cudart CUDA::cublas)
    target_include_directories(generativeqc_smooth_dlpno_scaling_benchmark PRIVATE
                               "${CMAKE_CURRENT_SOURCE_DIR}/src"
                               "${CMAKE_CURRENT_BINARY_DIR}/generated")
    generativeqc_native_test(generativeqc_smooth_dlpno_audit_crossings_tests
                       tests/native/test_smooth_dlpno_audit_crossings.cpp)
    # Partition the crossing audit across three CTest invocations so full coverage (including
    # both monomers/atoms and cc-pVDZ moving-domain DualHard/DualSmooth crossings) runs in parallel
    # well within per-test timeout budgets under both GCC and Clang. When
    # GENERATIVEQC_AUDIT_JSON_OUT is set, each non-"all" slice automatically writes to a
    # slice-suffixed path (e.g. *_12.json, *_3fixed.json, *_3moving.json) to avoid clobbering.
    set_tests_properties(generativeqc_smooth_dlpno_audit_crossings_tests
      PROPERTIES TIMEOUT 900 ENVIRONMENT "GENERATIVEQC_AUDIT_SLICE=12")
    add_test(NAME generativeqc_smooth_dlpno_audit_crossings_wd_fixed_tests
      COMMAND generativeqc_smooth_dlpno_audit_crossings_tests --audit=3fixed)
    set_tests_properties(generativeqc_smooth_dlpno_audit_crossings_wd_fixed_tests
      PROPERTIES TIMEOUT 900)
    add_test(NAME generativeqc_smooth_dlpno_audit_crossings_wd_moving_tests
      COMMAND generativeqc_smooth_dlpno_audit_crossings_tests --audit=3moving)
    set_tests_properties(generativeqc_smooth_dlpno_audit_crossings_wd_moving_tests
      PROPERTIES TIMEOUT 900)
    generativeqc_native_test(generativeqc_smooth_dlpno_audit_calibration_tests
                       tests/native/test_smooth_dlpno_audit_calibration.cpp
                       LIBRARIES CUDA::cudart CUDA::cublas)
    set_tests_properties(generativeqc_smooth_dlpno_audit_calibration_tests PROPERTIES TIMEOUT 900)
  else()
    generativeqc_native_test(generativeqc_f12_runtime_tests
                       tests/native/test_f12_runtime.cpp)
    set_tests_properties(generativeqc_f12_runtime_tests PROPERTIES TIMEOUT 120)
    generativeqc_native_test(generativeqc_f12_molecular_tests
                       tests/native/test_f12_molecular.cpp)
    set_tests_properties(generativeqc_f12_molecular_tests PROPERTIES TIMEOUT 180)
    generativeqc_native_test(generativeqc_f12_3203_3204_tests
                       tests/native/test_f12_3203_3204.cpp)
    set_tests_properties(generativeqc_f12_3203_3204_tests PROPERTIES TIMEOUT 420)
    generativeqc_native_test(generativeqc_f12_3205_3202_tests
                       tests/native/test_f12_3205_3202.cpp)
    set_tests_properties(generativeqc_f12_3205_3202_tests PROPERTIES TIMEOUT 240)
    generativeqc_native_test(generativeqc_f12_3199_3200_forces_tests
                       tests/native/test_f12_3199_3200_forces.cpp)
    set_tests_properties(generativeqc_f12_3199_3200_forces_tests PROPERTIES TIMEOUT 240)
    generativeqc_native_test(generativeqc_f12_3201_3206_tests
                       tests/native/test_f12_3201_3206.cpp)
    set_tests_properties(generativeqc_f12_3201_3206_tests PROPERTIES TIMEOUT 240)
    generativeqc_native_test(generativeqc_f12_3528_tests
                       tests/native/test_f12_3528.cpp)
    set_tests_properties(generativeqc_f12_3528_tests PROPERTIES TIMEOUT 240)
    generativeqc_native_test(generativeqc_f12_3529_tests
                       tests/native/test_f12_3529.cpp)
    set_tests_properties(generativeqc_f12_3529_tests PROPERTIES TIMEOUT 240)
    generativeqc_native_test(generativeqc_f12_3530_tests
                       tests/native/test_f12_3530.cpp)
    set_tests_properties(generativeqc_f12_3530_tests PROPERTIES TIMEOUT 300)
    generativeqc_native_test(generativeqc_f12_3531_tests
                       tests/native/test_f12_3531.cpp)
    set_tests_properties(generativeqc_f12_3531_tests PROPERTIES TIMEOUT 240)
    generativeqc_native_test(generativeqc_f12_3588_part1_tests
                       tests/native/test_f12_3588_part1.cpp)
    set_tests_properties(generativeqc_f12_3588_part1_tests PROPERTIES TIMEOUT 300)
    generativeqc_native_test(generativeqc_f12_3588_part2_triples_tests
                       tests/native/test_f12_3588_part2_triples.cpp)
    set_tests_properties(generativeqc_f12_3588_part2_triples_tests PROPERTIES TIMEOUT 300)
    generativeqc_native_test(generativeqc_f12_3588_part3_track_d_tests
                       tests/native/test_f12_3588_part3_track_d.cpp)
    set_tests_properties(generativeqc_f12_3588_part3_track_d_tests PROPERTIES TIMEOUT 300)
    generativeqc_native_test(generativeqc_f12_3588_part4_focal_tests
                       tests/native/test_f12_3588_part4_focal.cpp)
    set_tests_properties(generativeqc_f12_3588_part4_focal_tests PROPERTIES TIMEOUT 300)
    generativeqc_native_test(generativeqc_f12_3588_part5_c_abi_cuda_tests
                       tests/native/test_f12_3588_part5_c_abi_cuda.cpp)
    set_tests_properties(generativeqc_f12_3588_part5_c_abi_cuda_tests PROPERTIES TIMEOUT 300)
    generativeqc_native_test(generativeqc_f12_3588_part6_sec43_forces_tests
                       tests/native/test_f12_3588_part6_sec43_forces.cpp)
    set_tests_properties(generativeqc_f12_3588_part6_sec43_forces_tests PROPERTIES TIMEOUT 420)
    generativeqc_native_test(generativeqc_f12_3602_part1_contract_tplus_abi_tests
                       tests/native/test_f12_3602_part1_contract_tplus_abi.cpp
                       LIBRARIES Threads::Threads)
    set_tests_properties(generativeqc_f12_3602_part1_contract_tplus_abi_tests PROPERTIES TIMEOUT 300)
    generativeqc_native_test(generativeqc_f12_3621_smooth_dlpno_c_abi_tests
                       tests/native/test_f12_3621_smooth_dlpno_c_abi.cpp)
    set_tests_properties(generativeqc_f12_3621_smooth_dlpno_c_abi_tests PROPERTIES TIMEOUT 300)
    generativeqc_native_test(generativeqc_f12_3602_part4_scaling_tests
                       tests/native/test_f12_3602_part4_scaling.cpp)
    set_tests_properties(generativeqc_f12_3602_part4_scaling_tests PROPERTIES TIMEOUT 420)
    generativeqc_native_test(generativeqc_smooth_dlpno_phase1_tests
                       tests/native/test_smooth_dlpno_phase1.cpp)
    set_tests_properties(generativeqc_smooth_dlpno_phase1_tests PROPERTIES TIMEOUT 900)
    generativeqc_native_test(generativeqc_smooth_dlpno_phase2_tests
                       tests/native/test_smooth_dlpno_phase2.cpp)
    set_tests_properties(generativeqc_smooth_dlpno_phase2_tests PROPERTIES TIMEOUT 300)
    generativeqc_native_test(generativeqc_smooth_dlpno_phase3_tests
                       tests/native/test_smooth_dlpno_phase3.cpp)
    set_tests_properties(generativeqc_smooth_dlpno_phase3_tests PROPERTIES TIMEOUT 600)
    generativeqc_native_test(generativeqc_smooth_dlpno_phase4_uhf_tests
                       tests/native/test_smooth_dlpno_phase4_uhf.cpp)
    set_tests_properties(generativeqc_smooth_dlpno_phase4_uhf_tests PROPERTIES TIMEOUT 900)
    generativeqc_native_test(generativeqc_smooth_dlpno_phase4_focal_tests
                       tests/native/test_smooth_dlpno_phase4_focal.cpp)
    set_tests_properties(generativeqc_smooth_dlpno_phase4_focal_tests PROPERTIES TIMEOUT 900)
    generativeqc_native_test(generativeqc_dlpno_ccsd_t_tests
                       tests/native/test_dlpno_ccsd_t.cpp)
    set_tests_properties(generativeqc_dlpno_ccsd_t_tests
      PROPERTIES TIMEOUT 900 ENVIRONMENT "GENERATIVEQC_DLPNO_CCSDT_SLICE=core")
    add_test(NAME generativeqc_dlpno_ccsd_t_heldout_tests
      COMMAND generativeqc_dlpno_ccsd_t_tests --slice=heldout)
    set_tests_properties(generativeqc_dlpno_ccsd_t_heldout_tests PROPERTIES TIMEOUT 900)
    generativeqc_native_test(generativeqc_smooth_dlpno_sparse_tests
                       tests/native/test_smooth_dlpno_sparse.cpp)
    set_tests_properties(generativeqc_smooth_dlpno_sparse_tests
      PROPERTIES TIMEOUT 900 ENVIRONMENT "GENERATIVEQC_SPARSE_SLICE=core")
    add_test(NAME generativeqc_smooth_dlpno_sparse_local_tests
      COMMAND generativeqc_smooth_dlpno_sparse_tests --slice=local)
    set_tests_properties(generativeqc_smooth_dlpno_sparse_local_tests PROPERTIES TIMEOUT 900)
    add_test(NAME generativeqc_smooth_dlpno_sparse_scaling_tests
      COMMAND generativeqc_smooth_dlpno_sparse_tests --slice=scaling)
    set_tests_properties(generativeqc_smooth_dlpno_sparse_scaling_tests PROPERTIES TIMEOUT 900)
    generativeqc_native_test(generativeqc_smooth_dlpno_sparse_forces_tests
                       tests/native/test_smooth_dlpno_sparse_forces.cpp)
    set_tests_properties(generativeqc_smooth_dlpno_sparse_forces_tests PROPERTIES TIMEOUT 900)
    generativeqc_native_test(generativeqc_smooth_dlpno_sparse_crossings_tests
                       tests/native/test_smooth_dlpno_sparse_crossings.cpp)
    set_tests_properties(generativeqc_smooth_dlpno_sparse_crossings_tests PROPERTIES TIMEOUT 900)
    generativeqc_native_test(generativeqc_smooth_dlpno_adaptive_tests
                       tests/native/test_smooth_dlpno_adaptive.cpp)
    set_tests_properties(generativeqc_smooth_dlpno_adaptive_tests PROPERTIES TIMEOUT 900)
    generativeqc_native_test(generativeqc_smooth_dlpno_local_f12_tests
                       tests/native/test_smooth_dlpno_local_f12.cpp)
    set_tests_properties(generativeqc_smooth_dlpno_local_f12_tests PROPERTIES TIMEOUT 900)
    generativeqc_native_test(generativeqc_smooth_dlpno_local_f12_uhf_tests
                       tests/native/test_smooth_dlpno_local_f12_uhf.cpp)
    set_tests_properties(generativeqc_smooth_dlpno_local_f12_uhf_tests PROPERTIES TIMEOUT 900)
    generativeqc_native_test(generativeqc_smooth_dlpno_3621_m1b_tests
                       tests/native/test_smooth_dlpno_3621_m1b.cpp)
    set_tests_properties(generativeqc_smooth_dlpno_3621_m1b_tests PROPERTIES TIMEOUT 900)
    add_executable(generativeqc_dlpno_ccsdt_crossover_benchmark EXCLUDE_FROM_ALL
                   benchmarks/dlpno_ccsdt_crossover.cpp)
    target_link_libraries(generativeqc_dlpno_ccsdt_crossover_benchmark PRIVATE generativeqc)
    target_include_directories(generativeqc_dlpno_ccsdt_crossover_benchmark PRIVATE
                               "${CMAKE_CURRENT_SOURCE_DIR}/src"
                               "${CMAKE_CURRENT_BINARY_DIR}/generated")
    add_executable(generativeqc_smooth_dlpno_scaling_benchmark EXCLUDE_FROM_ALL
                   benchmarks/smooth_dlpno_scaling.cpp)
    target_link_libraries(generativeqc_smooth_dlpno_scaling_benchmark PRIVATE generativeqc)
    target_include_directories(generativeqc_smooth_dlpno_scaling_benchmark PRIVATE
                               "${CMAKE_CURRENT_SOURCE_DIR}/src"
                               "${CMAKE_CURRENT_BINARY_DIR}/generated")
    generativeqc_native_test(generativeqc_smooth_dlpno_audit_crossings_tests
                       tests/native/test_smooth_dlpno_audit_crossings.cpp)
    # Partition the crossing audit across three CTest invocations so full coverage (including
    # both monomers/atoms and cc-pVDZ moving-domain DualHard/DualSmooth crossings) runs in parallel
    # well within per-test timeout budgets under both GCC and Clang. When
    # GENERATIVEQC_AUDIT_JSON_OUT is set, each non-"all" slice automatically writes to a
    # slice-suffixed path (e.g. *_12.json, *_3fixed.json, *_3moving.json) to avoid clobbering.
    set_tests_properties(generativeqc_smooth_dlpno_audit_crossings_tests
      PROPERTIES TIMEOUT 900 ENVIRONMENT "GENERATIVEQC_AUDIT_SLICE=12")
    add_test(NAME generativeqc_smooth_dlpno_audit_crossings_wd_fixed_tests
      COMMAND generativeqc_smooth_dlpno_audit_crossings_tests --audit=3fixed)
    set_tests_properties(generativeqc_smooth_dlpno_audit_crossings_wd_fixed_tests
      PROPERTIES TIMEOUT 900)
    add_test(NAME generativeqc_smooth_dlpno_audit_crossings_wd_moving_tests
      COMMAND generativeqc_smooth_dlpno_audit_crossings_tests --audit=3moving)
    set_tests_properties(generativeqc_smooth_dlpno_audit_crossings_wd_moving_tests
      PROPERTIES TIMEOUT 900)
    generativeqc_native_test(generativeqc_smooth_dlpno_audit_calibration_tests
                       tests/native/test_smooth_dlpno_audit_calibration.cpp)
    set_tests_properties(generativeqc_smooth_dlpno_audit_calibration_tests PROPERTIES TIMEOUT 900)
  endif()
  if(GENERATIVEQC_ENABLE_CUDA)
    if(GENERATIVEQC_CUDA_PROVIDER STREQUAL "nvidia")
      # Both FTZ modes must preserve the incumbent FP64 admission decisions.
      foreach(_screening_ftz IN ITEMS false true)
        set(_screening_target generativeqc_direct_coarse_screening_${_screening_ftz}_tests)
        generativeqc_native_test(${_screening_target}
                           tests/native/test_direct_coarse_screening_cuda.cu NO_GENERATIVEQC
                           LIBRARIES CUDA::cudart SKIP_77)
        target_include_directories(${_screening_target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
        target_compile_options(${_screening_target} PRIVATE "--ftz=${_screening_ftz}")
        set_target_properties(${_screening_target} PROPERTIES CUDA_STANDARD 20)
        set_tests_properties(${_screening_target} PROPERTIES TIMEOUT 90)
      endforeach()
    endif()
    generativeqc_native_test(generativeqc_compensated_atomic_cuda_tests
                       tests/native/test_compensated_atomic_cuda.cu LIBRARIES CUDA::cudart)
    if(GENERATIVEQC_CUDA_PROVIDER STREQUAL "nvidia" AND TARGET CUDA::cublasLt)
      generativeqc_native_test(generativeqc_native_cublaslt_tests
                         tests/native/test_native_cublaslt.cu NO_GENERATIVEQC
                         LIBRARIES CUDA::cudart CUDA::cublasLt CUDA::cublas)
      set_tests_properties(generativeqc_native_cublaslt_tests PROPERTIES TIMEOUT 180)
      target_compile_definitions(generativeqc_native_cublaslt_tests PRIVATE GENERATIVEQC_TEST_HOOKS=1)
      if(TARGET generativeqc_cublaslt)
        target_link_libraries(generativeqc_native_cublaslt_tests PRIVATE generativeqc_cublaslt)
      endif()
      if(TARGET generativeqc_cutensor)
        target_link_libraries(generativeqc_native_cublaslt_tests PRIVATE generativeqc_cutensor)
      endif()
    endif()
    if(TARGET generativeqc_cutensor)
      generativeqc_native_test(generativeqc_native_cutensor_tests
                         tests/native/test_native_cutensor.cu NO_GENERATIVEQC
                         LIBRARIES generativeqc_cutensor CUDA::cudart CUDA::cublas)
      set_tests_properties(generativeqc_native_cutensor_tests PROPERTIES TIMEOUT 120)
    endif()
    generativeqc_native_test(generativeqc_cuda_vector_contraction_tests
                       tests/native/test_cuda_vector_contraction.cpp NO_GENERATIVEQC
                       LIBRARIES CUDA::cudart CUDA::cublas SKIP_77)
    target_sources(generativeqc_cuda_vector_contraction_tests PRIVATE src/tensor/cuda_vector_contraction.cpp)
    add_dependencies(generativeqc_cuda_vector_contraction_tests generativeqc_df_coulomb_lowering_codegen)
    target_include_directories(generativeqc_cuda_vector_contraction_tests PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_BINARY_DIR}/generated")
    generativeqc_native_test(generativeqc_hf_resource_layout_tests tests/native/test_hf_resource_layout.cpp)
    generativeqc_native_test(generativeqc_hf_matrix_profile_cuda_tests
                       tests/native/test_hf_matrix_profile_cuda.cpp
                       LIBRARIES CUDA::cudart CUDA::cublas SKIP_77)
    add_executable(generativeqc_direct_jk_policy_benchmark EXCLUDE_FROM_ALL
                   benchmarks/direct_jk_policy.cpp)
    target_link_libraries(generativeqc_direct_jk_policy_benchmark PRIVATE
                          generativeqc CUDA::cudart CUDA::cublas)
    target_include_directories(generativeqc_direct_jk_policy_benchmark PRIVATE
                               "${CMAKE_CURRENT_SOURCE_DIR}/src"
                               "${CMAKE_CURRENT_BINARY_DIR}/generated")
    generativeqc_native_test(generativeqc_direct_persistent_queue_cuda_tests
                       tests/native/test_direct_persistent_queue_cuda.cu
                       LIBRARIES CUDA::cudart SKIP_77)
    generativeqc_native_test(generativeqc_incremental_direct_jk_cuda_tests
                       tests/native/test_incremental_direct_jk_cuda.cpp
                       LIBRARIES CUDA::cudart SKIP_77)
    generativeqc_native_test(generativeqc_mean_field_setup_cuda_tests tests/native/test_mean_field_setup_cuda.cpp
                       LIBRARIES CUDA::cudart SKIP_77)
    generativeqc_native_test(generativeqc_cuda_quadrature_tests tests/native/test_cuda_quadrature.cpp
                       LIBRARIES CUDA::cudart SKIP_77)
    generativeqc_native_test(generativeqc_grid_pruning_cuda_tests tests/native/test_grid_pruning_cuda.cpp
                       LIBRARIES CUDA::cudart SKIP_77)
    generativeqc_native_test(generativeqc_xc_response_cuda_tests tests/native/test_xc_response_cuda.cu
                       NO_GENERATIVEQC LIBRARIES CUDA::cudart SKIP_77)
    target_compile_definitions(generativeqc_xc_response_cuda_tests PRIVATE
                               GENERATIVEQC_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    # Run the same analytic/negative shared-policy suite through device algebra.
    generativeqc_native_test(generativeqc_df_final_validation_tests tests/native/test_final_state.cpp
                       LIBRARIES CUDA::cudart SKIP_77)
    target_compile_definitions(generativeqc_df_final_validation_tests PRIVATE GENERATIVEQC_TEST_DEVICE_FINAL_STATE=1)
    generativeqc_native_test(generativeqc_resident_final_validation_tests
                       tests/native/test_resident_final_validation.cpp
                       LIBRARIES CUDA::cudart CUDA::cublas SKIP_77)
    generativeqc_native_test(generativeqc_ks_resident_weights_tests
                       tests/native/test_ks_resident_weights.cpp
                       LIBRARIES CUDA::cudart SKIP_77)
    set_tests_properties(generativeqc_ks_resident_weights_tests PROPERTIES TIMEOUT 240)
    generativeqc_native_test(generativeqc_ks_resident_frame_tests
                       tests/native/test_ks_resident_frame.cpp
                       LIBRARIES CUDA::cudart SKIP_77)
    set_tests_properties(generativeqc_ks_resident_frame_tests PROPERTIES TIMEOUT 120)
    generativeqc_native_test(generativeqc_df_density_seed_tests tests/native/test_df_density_seed.cpp
                       LIBRARIES CUDA::cudart CUDA::cublas CUDA::cusolver SKIP_77)
    set_property(SOURCE "${GENERATIVEQC_GRID_SOURCE}" src/dft/cuda_ks.cpp src/dft/cuda_xc.cpp
                        src/tensor/cuda_matrix_product.cpp
                        src/dft/dispersion/d4_runtime_cuda.cu
                 APPEND PROPERTY COMPILE_DEFINITIONS GENERATIVEQC_TEST_HOOKS=1)
    add_executable(generativeqc_weighted_eri_probe tests/native/weighted_eri_probe.cpp)
    add_executable(generativeqc_structured_scf_endpoint_probe
                   tests/native/structured_scf_endpoint_probe.cpp)
    target_link_libraries(generativeqc_structured_scf_endpoint_probe PRIVATE
                          generativeqc CUDA::cudart CUDA::cublas CUDA::cusolver)
    target_include_directories(generativeqc_structured_scf_endpoint_probe PRIVATE
                               "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(generativeqc_weighted_eri_probe PRIVATE generativeqc CUDA::cudart)
    target_include_directories(generativeqc_weighted_eri_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    add_executable(generativeqc_df_value_probe tests/native/df_value_probe.cpp)
    target_link_libraries(generativeqc_df_value_probe PRIVATE generativeqc CUDA::cudart)
    target_include_directories(generativeqc_df_value_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    if(GENERATIVEQC_CUDA_PROVIDER STREQUAL "nvidia")
      # Compile and link the acceptance bridge against the real CUDA SDK even
      # in compile-only CI; its captured execution still requires a real GPU.
      add_library(generativeqc_md_j_resident_probe SHARED tests/native/md_j_resident_probe.cpp)
      target_link_libraries(generativeqc_md_j_resident_probe PRIVATE generativeqc CUDA::cudart)
      target_include_directories(generativeqc_md_j_resident_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
      target_link_options(generativeqc_md_j_resident_probe PRIVATE
                          "$<$<PLATFORM_ID:Linux>:-Wl,--no-undefined>")
    endif()
  endif()

  generativeqc_native_test(generativeqc_tracked_allocator_tests tests/native/test_tracked_allocator.cpp
                     NO_GENERATIVEQC LIBRARIES Threads::Threads)
  generativeqc_native_test(generativeqc_fock_build_tests tests/native/test_fock_build.cpp)
  generativeqc_native_test(generativeqc_cuda_fitted_lda_host_admission_tests
                           tests/native/test_cuda_fitted_lda_host_admission.cpp)
  generativeqc_native_test(generativeqc_mixed_rsh_df_sources_tests
                       tests/native/test_mixed_rsh_df_sources.cpp)
  generativeqc_native_test(generativeqc_ecp_projector_tests tests/native/test_ecp_projector.cpp NO_GENERATIVEQC)
  generativeqc_native_test(generativeqc_ecp_capability_tests tests/native/test_ecp_capabilities.cpp)
  generativeqc_native_test(generativeqc_ecp_cpu_tests tests/native/test_ecp_cpu.cpp)
  target_sources(generativeqc_ecp_cpu_tests PRIVATE tests/native/ecp_reference.cpp)
  generativeqc_native_test(generativeqc_ecp_gaussian_tests tests/native/test_ecp_gaussian.cpp)
  generativeqc_native_test(generativeqc_ecp_direction_tests tests/native/test_ecp_direction.cpp)
  target_sources(generativeqc_ecp_gaussian_tests PRIVATE tests/native/ecp_reference.cpp)
  add_dependencies(generativeqc_ecp_projector_tests generativeqc_ecp_codegen)
  target_include_directories(generativeqc_ecp_projector_tests PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
  generativeqc_native_test(generativeqc_fock_provider_tests tests/native/test_fock_provider.cpp)
  generativeqc_native_test(generativeqc_fock_api_tests tests/native/test_fock_api.cpp NO_SRC_INCLUDE)
  generativeqc_native_test(generativeqc_df_spin_admission_tests tests/native/test_df_spin_admission.cpp)
  generativeqc_native_test(generativeqc_native_tests tests/native/test_rhf.cpp)
  generativeqc_native_test(generativeqc_mean_field_options_tests
                       tests/native/test_mean_field_options.cpp)

  if(NOT WIN32)
    generativeqc_native_test(generativeqc_final_state_tests tests/native/test_final_state.cpp)
    generativeqc_native_test(generativeqc_ks_final_state_tests tests/native/test_ks_final_state.cpp)
    target_include_directories(generativeqc_ks_final_state_tests PRIVATE
      "${CMAKE_CURRENT_BINARY_DIR}/generated")
    if(GENERATIVEQC_ENABLE_CUDA)
      target_link_libraries(generativeqc_ks_final_state_tests PRIVATE CUDA::cudart)
    endif()
    generativeqc_native_test(generativeqc_eigen_frame_tests tests/native/test_eigen_frame.cpp)
    generativeqc_native_test(generativeqc_cpu_target_eigen_tests tests/native/test_cpu_target_eigen.cpp)
    generativeqc_native_test(generativeqc_cpu_oracle_bridge_tests tests/native/test_cpu_oracle_bridge.cpp)
    target_link_libraries(generativeqc_cpu_oracle_bridge_tests PRIVATE ${CMAKE_DL_LIBS})
    generativeqc_native_test(generativeqc_uhf_final_state_tests tests/native/test_uhf_final_state.cpp)
    generativeqc_native_test(generativeqc_warm_subspace_tests tests/native/test_warm_subspace.cpp)
    generativeqc_native_test(generativeqc_initial_density_tests tests/native/test_initial_density.cpp)
    generativeqc_native_test(generativeqc_occupied_projection_tests tests/native/test_occupied_projection.cpp)
    generativeqc_native_test(generativeqc_basis_projection_sdk_tests tests/native/test_basis_projection_sdk.cpp NO_SRC_INCLUDE)
    generativeqc_native_test(generativeqc_system_projection_sdk_tests tests/native/test_system_projection_sdk.cpp NO_SRC_INCLUDE)
    generativeqc_native_test(generativeqc_fleet_projection_sdk_tests tests/native/test_fleet_projection_sdk.cpp NO_SRC_INCLUDE)
    generativeqc_native_test(generativeqc_preliminary_initial_guess_tests tests/native/test_preliminary_initial_guess.cpp)
    generativeqc_native_test(generativeqc_mp2_contract_tests tests/native/test_mp2_contract.cpp)
    generativeqc_native_test(generativeqc_ump2_contract_tests tests/native/test_ump2_contract.cpp)
    add_test(NAME generativeqc_ump2_force_contract
             COMMAND generativeqc_ump2_contract_tests --force-contract)
    generativeqc_native_test(generativeqc_correlation_admission_tests tests/native/test_correlation_admission.cpp)
    generativeqc_native_test(generativeqc_native_safety_primitives_tests tests/native/test_native_safety_primitives.cpp)
    if(GENERATIVEQC_ENABLE_CUDA)
      generativeqc_native_test(generativeqc_df_factor_cuda_tests tests/native/test_df_factor_cuda.cpp SKIP_77)
      target_compile_definitions(generativeqc_df_factor_cuda_tests PRIVATE GENERATIVEQC_HAS_CUDA=1)
    endif()
    generativeqc_native_test(generativeqc_native_gmres_tests tests/native/test_native_gmres.cpp)
    generativeqc_native_test(generativeqc_response_recycle_sdk_tests
                            tests/native/test_response_recycle_sdk.cpp NO_SRC_INCLUDE)
    generativeqc_native_test(generativeqc_response_sdk_tests tests/native/test_response_sdk.cpp NO_SRC_INCLUDE)
    generativeqc_native_test(generativeqc_rhf_resident_policy_tests tests/native/test_rhf_resident_policy.cpp NO_GENERATIVEQC)
    target_include_directories(generativeqc_rhf_resident_policy_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    generativeqc_native_test(generativeqc_low_rank_preconditioner_tests tests/native/test_low_rank_preconditioner.cpp)
    generativeqc_native_test(generativeqc_rhf_frame_recycle_tests tests/native/test_rhf_frame_recycle.cpp)
    generativeqc_native_test(generativeqc_cc_lambda_preconditioner_tests tests/native/test_cc_lambda_preconditioner.cpp)
    generativeqc_native_test(generativeqc_cc_resident_endpoint_tests tests/native/test_cc_resident_endpoint.cpp)
    generativeqc_native_test(generativeqc_triples_fock_response_tests tests/native/test_triples_fock_response.cpp)
    generativeqc_native_test(generativeqc_mp2_gradient_tests tests/native/test_mp2_gradient.cpp)
    generativeqc_native_test(generativeqc_posthf_rank2_tests tests/native/test_posthf_rank2_transform.cpp)
  endif()

  if(GENERATIVEQC_ENABLE_CUDA AND NOT WIN32)
    generativeqc_native_test(generativeqc_rhf_df_preconditioner_tests tests/native/test_rhf_df_preconditioner.cpp)
    target_include_directories(generativeqc_rhf_df_preconditioner_tests PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    add_dependencies(generativeqc_rhf_df_preconditioner_tests generativeqc)
    generativeqc_native_test(generativeqc_cuda_reference_export_tests tests/native/test_cuda_reference_export.cpp
                       LIBRARIES CUDA::cudart)
    generativeqc_native_test(generativeqc_mp2_cuda_status_tests tests/native/test_mp2_cuda_status.cu
                       LIBRARIES CUDA::cudart CUDA::cublas SKIP_77)
    generativeqc_native_test(generativeqc_triples_response_cuda_tests tests/native/test_triples_response_cuda.cu
                       LIBRARIES CUDA::cudart SKIP_77)
    target_include_directories(generativeqc_triples_response_cuda_tests PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    add_dependencies(generativeqc_triples_response_cuda_tests generativeqc_rccsd_cpu_codegen)
  endif()

  generativeqc_native_test(generativeqc_scf_proposal_tests tests/native/test_scf_proposals.cpp)
  generativeqc_native_test(generativeqc_scf_effort_policy_tests tests/native/test_scf_effort_policy.cpp NO_GENERATIVEQC)
  generativeqc_native_test(generativeqc_scf_effort_sdk_tests tests/native/test_scf_effort_sdk.cpp NO_SRC_INCLUDE)
  generativeqc_native_test(generativeqc_self_consistent_tests tests/native/test_self_consistent.cpp NO_GENERATIVEQC)
  generativeqc_native_test(generativeqc_batch_tests tests/native/test_batch.cpp NO_SRC_INCLUDE)
  generativeqc_native_test(generativeqc_gfn1_xtb_tests tests/native/test_gfn1_xtb.cpp SKIP_77)
  generativeqc_native_test(generativeqc_gfn2_batch_warm_tests tests/native/test_gfn2_batch_warm.cpp SKIP_77)
  generativeqc_native_test(generativeqc_periodic_gfn2_cpu_tests tests/native/test_periodic_gfn2_cpu.cpp SKIP_77)
  target_include_directories(generativeqc_periodic_gfn2_cpu_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/xtb/native/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/xtb/native")
  generativeqc_native_test(generativeqc_periodic_pbe_rks_cpu_tests tests/native/test_periodic_pbe_rks_cpu.cpp)
  generativeqc_native_test(generativeqc_method_execution_tests tests/native/test_method_execution.cpp)
  generativeqc_native_test(generativeqc_cpp_api_tests tests/native/test_cpp_batch.cpp NO_SRC_INCLUDE)
  generativeqc_native_test(generativeqc_cartesian_integral_tests tests/native/test_cartesian_integrals.cpp)
  generativeqc_native_test(generativeqc_density_fitting_tests tests/native/test_density_fitting.cpp)
  generativeqc_native_test(generativeqc_density_factor_tests tests/native/test_density_factor.cpp)
  generativeqc_native_test(generativeqc_scf_array_native_tests tests/native/test_scf_array_native.cpp)
  if(GENERATIVEQC_ENABLE_CUDA)
    add_executable(generativeqc_df_occupied_probe benchmarks/df_occupied_probe.cpp)
    target_link_libraries(generativeqc_df_occupied_probe PRIVATE generativeqc)
    target_include_directories(generativeqc_df_occupied_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    add_executable(generativeqc_df_source_probe benchmarks/df_source_probe.cpp)
    target_link_libraries(generativeqc_df_source_probe PRIVATE generativeqc CUDA::cudart)
    target_include_directories(generativeqc_df_source_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
  endif()
  generativeqc_native_test(generativeqc_cuda_eigensolver_policy_tests tests/native/test_cuda_eigensolver_policy.cpp)
  generativeqc_native_test(generativeqc_uhf_tests tests/native/test_uhf.cpp)
  generativeqc_native_test(generativeqc_spherical_tests tests/native/test_spherical.cpp)
  generativeqc_native_test(generativeqc_spherical_eri_projection_tests tests/native/test_spherical_eri_projection.cpp)
  generativeqc_native_test(generativeqc_basis_contract_tests tests/native/test_basis_contract.cpp)
  generativeqc_native_test(generativeqc_progressive_hf_tests tests/native/test_progressive_hf.cpp)
  generativeqc_native_test(generativeqc_hf_physical_audit_tests tests/native/test_hf_physical_audit.cpp NO_SRC_INCLUDE)
  generativeqc_native_test(generativeqc_hf_verification_tests tests/native/test_hf_verification.cpp NO_SRC_INCLUDE)
  generativeqc_native_test(generativeqc_hf_plan_tests tests/native/test_hf_plan.cpp NO_SRC_INCLUDE)
  generativeqc_native_test(generativeqc_correlation_policy_tests tests/native/test_correlation_policy.cpp NO_SRC_INCLUDE)
  generativeqc_native_test(generativeqc_precision_admission_tests tests/native/test_precision_admission.cpp NO_SRC_INCLUDE)
  generativeqc_native_test(generativeqc_precision_candidate_tests tests/native/test_precision_candidate.cpp NO_SRC_INCLUDE)
  generativeqc_native_test(generativeqc_precision_controls_tests tests/native/test_precision_controls.cpp NO_SRC_INCLUDE)
  generativeqc_native_test(generativeqc_precision_execution_tests tests/native/test_precision_execution.cpp)
  generativeqc_native_test(generativeqc_observable_comparison_tests tests/native/test_observable_comparison.cpp NO_SRC_INCLUDE)
  generativeqc_native_test(generativeqc_scf_defaults_tests tests/native/test_scf_defaults.cpp)
  generativeqc_native_test(generativeqc_warm_seed_capacity_tests tests/native/test_warm_seed_capacity.cpp)
  generativeqc_native_test(generativeqc_warm_seed_snapshot_tests tests/native/test_warm_seed_snapshot.cpp)
  generativeqc_native_test(generativeqc_named_ks_catalog_tests tests/native/test_named_ks_catalog.cpp)
  generativeqc_native_test(generativeqc_grid_tests tests/native/test_grid.cpp)
  generativeqc_native_test(generativeqc_runtime_workspace_tests tests/native/test_runtime_workspace.cpp NO_GENERATIVEQC)
  generativeqc_native_test(generativeqc_resource_planning_tests tests/native/test_resource_planning.cpp)
  generativeqc_native_test(generativeqc_resource_ledger_plan_tests tests/native/test_resource_ledger_plan.cpp)
  # This test creates a std::thread itself; a shared library's private thread
  # dependency does not provide the executable's pthread symbols on older glibc.
  generativeqc_native_test(generativeqc_device_resources_tests tests/native/test_device_resources.cpp
                     NO_SRC_INCLUDE LIBRARIES Threads::Threads)
  generativeqc_native_test(generativeqc_execution_context_tests tests/native/test_execution_context.cpp)
  generativeqc_native_test(generativeqc_prepared_lifecycle_tests tests/native/test_prepared_lifecycle.cpp)
  generativeqc_native_test(generativeqc_cpu_linalg_tests tests/native/test_cpu_linalg.cpp)
  generativeqc_native_test(generativeqc_cpu_compensated_sum_tests
                     tests/native/test_cpu_compensated_sum.cpp NO_GENERATIVEQC)
  add_executable(generativeqc_cpu_linalg_probe benchmarks/cpu_linalg_probe.cpp)
  target_link_libraries(generativeqc_cpu_linalg_probe PRIVATE generativeqc)
  target_include_directories(generativeqc_cpu_linalg_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
  generativeqc_native_test(generativeqc_cosx_reference_tests tests/native/test_cosx_reference.cpp)

  # These host-side DFT support sources are compiled with identical settings by
  # several standalone native/CUDA tests. Reuse their objects instead of
  # reparsing the same translation units for every test executable.
  add_library(generativeqc_dft_grid_test_objects OBJECT
    src/dft/ao_grid.cpp
    src/dft/grid.cpp
    src/molecule/basis.cpp)
  target_include_directories(generativeqc_dft_grid_test_objects PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_BINARY_DIR}/generated")

  add_library(generativeqc_dft_xc_test_objects OBJECT
    src/scf/density_factor.cpp
    src/dft/xc.cpp)
  add_dependencies(generativeqc_dft_xc_test_objects
    generativeqc_xc_cpu_codegen generativeqc_scf_array_cpu_codegen)
  target_include_directories(generativeqc_dft_xc_test_objects PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_BINARY_DIR}/generated")

  add_executable(generativeqc_dft_tests
    tests/native/test_dft.cpp
    $<TARGET_OBJECTS:generativeqc_dft_grid_test_objects>
    $<TARGET_OBJECTS:generativeqc_dft_xc_test_objects>)
  add_dependencies(generativeqc_dft_tests generativeqc_xc_cpu_codegen generativeqc_scf_array_cpu_codegen)
  target_include_directories(generativeqc_dft_tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_BINARY_DIR}/generated")
  target_compile_definitions(generativeqc_dft_tests PRIVATE
    GENERATIVEQC_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(generativeqc_dft_tests PRIVATE generativeqc)
  add_test(NAME generativeqc_dft_tests COMMAND generativeqc_dft_tests)

  generativeqc_native_test(generativeqc_d3_atm_reference_tests tests/native/test_d3_atm.cpp NO_GENERATIVEQC)
  add_dependencies(generativeqc_d3_atm_reference_tests generativeqc_d3_codegen generativeqc_dispersion_scalar_codegen)
  target_include_directories(generativeqc_d3_atm_reference_tests PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
  generativeqc_native_test(generativeqc_d3_zero_reference_tests tests/native/test_d3_zero.cpp NO_GENERATIVEQC)
  add_dependencies(generativeqc_d3_zero_reference_tests generativeqc_d3_codegen generativeqc_dispersion_scalar_codegen)
  target_include_directories(generativeqc_d3_zero_reference_tests PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
  generativeqc_native_test(generativeqc_d3_ragged_tests tests/native/test_d3_ragged.cpp)
  generativeqc_native_test(generativeqc_d3_resource_tests tests/native/test_d3_resources.cpp)
  add_dependencies(generativeqc_d3_resource_tests generativeqc generativeqc_d3_codegen)
  target_include_directories(generativeqc_d3_resource_tests PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
  add_dependencies(generativeqc_d3_ragged_tests generativeqc)
  target_include_directories(generativeqc_d3_ragged_tests PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
  generativeqc_native_test(generativeqc_d3_public_variant_tests tests/native/test_d3_public_variants.cpp)
  add_dependencies(generativeqc_d3_public_variant_tests generativeqc generativeqc_d3_codegen)
  target_include_directories(generativeqc_d3_public_variant_tests PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
  if(GENERATIVEQC_ENABLE_CUDA)
    generativeqc_native_test(generativeqc_d3_cooperative_cuda_tests tests/native/test_d3_cooperative_cuda.cpp)
    add_dependencies(generativeqc_d3_cooperative_cuda_tests generativeqc generativeqc_d3_codegen)
    target_include_directories(generativeqc_d3_cooperative_cuda_tests PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_link_libraries(generativeqc_d3_cooperative_cuda_tests PRIVATE CUDA::cudart)
    add_executable(generativeqc_d3_cuda_endpoint_benchmark tools/benchmark_d3_cuda_endpoint.cpp)
    target_link_libraries(generativeqc_d3_cuda_endpoint_benchmark PRIVATE generativeqc CUDA::cudart)
    add_dependencies(generativeqc_d3_cuda_endpoint_benchmark generativeqc generativeqc_d3_codegen)
  endif()
  generativeqc_native_test(generativeqc_d4_production_tests tests/native/test_d4_production.cpp)
  generativeqc_native_test(generativeqc_d4_ragged_tests tests/native/test_d4_ragged.cpp)
  foreach(_generativeqc_d4_production_test IN ITEMS generativeqc_d4_production_tests generativeqc_d4_ragged_tests)
    add_dependencies(${_generativeqc_d4_production_test} generativeqc generativeqc_method_parameters_codegen
                     generativeqc_d4_derivative_codegen)
    target_include_directories(
      ${_generativeqc_d4_production_test} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
  endforeach()
  generativeqc_native_test(generativeqc_d4_reference_tests tests/native/test_d4_reference.cpp NO_GENERATIVEQC)
  target_sources(generativeqc_d4_reference_tests PRIVATE
    src/dft/dispersion/d4_table_data.cpp)
  generativeqc_native_test(generativeqc_d4_eeq_tests tests/native/test_d4_eeq.cpp NO_GENERATIVEQC)
  target_sources(generativeqc_d4_eeq_tests PRIVATE
    src/dft/dispersion/d4_table_data.cpp)
  add_dependencies(generativeqc_d4_reference_tests generativeqc_dispersion_scalar_codegen)
  add_dependencies(generativeqc_d4_eeq_tests generativeqc_dispersion_scalar_codegen)
  add_executable(generativeqc_classical_derivative_endpoints EXCLUDE_FROM_ALL
    benchmarks/classical_derivative_endpoints.cpp)
  target_link_libraries(generativeqc_classical_derivative_endpoints PRIVATE generativeqc)
  target_include_directories(generativeqc_classical_derivative_endpoints PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_BINARY_DIR}/generated")
  add_dependencies(generativeqc_classical_derivative_endpoints
    generativeqc_method_parameters_codegen generativeqc_dispersion_scalar_codegen)
  generativeqc_native_test(generativeqc_gcp_r2scan3c_tests tests/native/test_gcp_r2scan3c.cpp NO_GENERATIVEQC)
  add_dependencies(generativeqc_gcp_r2scan3c_tests
    generativeqc_gcp_scalar_codegen generativeqc_dispersion_scalar_codegen)
  if(GENERATIVEQC_ENABLE_CUDA)
    generativeqc_native_test(generativeqc_gcp_cuda_tests tests/native/test_gcp_r2scan3c.cpp SKIP_77)
    target_compile_definitions(generativeqc_gcp_cuda_tests PRIVATE GENERATIVEQC_GCP_CUDA_TEST=1)
    target_include_directories(generativeqc_gcp_cuda_tests PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    add_dependencies(generativeqc_gcp_cuda_tests generativeqc_method_parameters_codegen)
  endif()
  foreach(_generativeqc_parameter_test IN ITEMS
          generativeqc_d4_reference_tests generativeqc_d4_eeq_tests generativeqc_gcp_r2scan3c_tests)
    add_dependencies(${_generativeqc_parameter_test} generativeqc_method_parameters_codegen)
    target_include_directories(
      ${_generativeqc_parameter_test} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
  endforeach()
  generativeqc_native_test(generativeqc_xc_point_tests tests/native/test_xc_point.cpp NO_GENERATIVEQC)
  target_compile_definitions(generativeqc_xc_point_tests PRIVATE
    GENERATIVEQC_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  generativeqc_native_test(generativeqc_rks_response_tests tests/native/test_rks_response.cpp)
  target_compile_definitions(generativeqc_rks_response_tests PRIVATE
    GENERATIVEQC_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  generativeqc_native_test(generativeqc_uks_response_tests tests/native/test_uks_response.cpp)
  target_compile_definitions(generativeqc_uks_response_tests PRIVATE
    GENERATIVEQC_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  generativeqc_native_test(generativeqc_uks_state_tests tests/native/test_uks_state.cpp)

  if(GENERATIVEQC_ENABLE_CUDA)
    generativeqc_native_test(generativeqc_d3_atm_cuda_tests tests/native/test_d3_atm_cuda.cu
                       NO_GENERATIVEQC LIBRARIES CUDA::cudart SKIP_77)
    add_dependencies(generativeqc_d3_atm_cuda_tests generativeqc_d3_codegen generativeqc_dispersion_scalar_codegen)
    target_include_directories(generativeqc_d3_atm_cuda_tests PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    set_target_properties(generativeqc_d3_atm_cuda_tests PROPERTIES CUDA_STANDARD 20)

    generativeqc_native_test(generativeqc_d3_zero_cuda_tests tests/native/test_d3_zero_cuda.cu
                       NO_GENERATIVEQC LIBRARIES CUDA::cudart SKIP_77)
    add_dependencies(generativeqc_d3_zero_cuda_tests generativeqc_d3_codegen generativeqc_dispersion_scalar_codegen)
    target_include_directories(generativeqc_d3_zero_cuda_tests PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    set_target_properties(generativeqc_d3_zero_cuda_tests PROPERTIES CUDA_STANDARD 20)

    generativeqc_native_test(generativeqc_d3_cuda_replay_failure_tests
                       tests/native/test_d3_cuda_replay_failure.cu
                       NO_GENERATIVEQC LIBRARIES CUDA::cudart SKIP_77)
    target_sources(generativeqc_d3_cuda_replay_failure_tests PRIVATE
      src/dft/dispersion/d3_cuda.cu src/dft/dispersion/d3_runtime.cpp)
    target_compile_definitions(generativeqc_d3_cuda_replay_failure_tests PRIVATE
      GENERATIVEQC_HAS_CUDA=1)
    add_dependencies(generativeqc_d3_cuda_replay_failure_tests generativeqc_d3_codegen)
    target_include_directories(generativeqc_d3_cuda_replay_failure_tests PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_BINARY_DIR}/generated")
    set_target_properties(generativeqc_d3_cuda_replay_failure_tests PROPERTIES CUDA_STANDARD 20)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      target_compile_definitions(generativeqc_d3_cuda_replay_failure_tests
                                 PRIVATE GENERATIVEQC_D3_REPLAY_TEST_INTERPOSE=1)
      target_link_options(generativeqc_d3_cuda_replay_failure_tests PRIVATE
        "LINKER:--wrap=cudaMemcpyAsync"
        "LINKER:--wrap=cudaMemsetAsync"
        "LINKER:--wrap=cudaGetLastError"
        "LINKER:--wrap=cudaStreamSynchronize")
    endif()

    target_link_libraries(generativeqc_d4_production_tests PRIVATE CUDA::cudart)
    target_link_libraries(generativeqc_d4_ragged_tests PRIVATE CUDA::cudart)
    add_test(NAME generativeqc_d4_production_cuda_tests COMMAND generativeqc_d4_production_tests cuda)
    add_test(NAME generativeqc_d4_ragged_cuda_tests COMMAND generativeqc_d4_ragged_tests cuda)
    set_tests_properties(generativeqc_d4_production_cuda_tests generativeqc_d4_ragged_cuda_tests
                         PROPERTIES SKIP_RETURN_CODE 77)

    generativeqc_native_test(generativeqc_d4_reference_cuda_tests tests/native/test_d4_reference_cuda.cu
                       NO_GENERATIVEQC SKIP_77)
    target_sources(generativeqc_d4_reference_cuda_tests PRIVATE
      src/dft/dispersion/d4_table_data.cpp)
    add_dependencies(generativeqc_d4_reference_cuda_tests generativeqc_method_parameters_codegen generativeqc_dispersion_scalar_codegen)
    target_include_directories(
      generativeqc_d4_reference_cuda_tests PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    set_target_properties(generativeqc_d4_reference_cuda_tests PROPERTIES CUDA_STANDARD 20)

    generativeqc_native_test(generativeqc_d4_schedule_cuda_tests tests/native/test_d4_schedule_cuda.cu
                       LIBRARIES CUDA::cudart SKIP_77)
    add_dependencies(generativeqc_d4_schedule_cuda_tests generativeqc_method_parameters_codegen)
    target_include_directories(
      generativeqc_d4_schedule_cuda_tests PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    set_target_properties(generativeqc_d4_schedule_cuda_tests PROPERTIES CUDA_STANDARD 20
                          BUILD_RPATH "$<TARGET_FILE_DIR:CUDA::cudart>")

    add_executable(generativeqc_d4_schedule_probe EXCLUDE_FROM_ALL benchmarks/d4_cuda_schedule_probe.cu)
    target_link_libraries(generativeqc_d4_schedule_probe PRIVATE generativeqc CUDA::cudart)
    target_include_directories(generativeqc_d4_schedule_probe PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_BINARY_DIR}/generated")
    add_dependencies(generativeqc_d4_schedule_probe generativeqc_method_parameters_codegen)
    set_target_properties(generativeqc_d4_schedule_probe PROPERTIES CUDA_STANDARD 20
                          BUILD_RPATH "$<TARGET_FILE_DIR:CUDA::cudart>")

    generativeqc_native_test(generativeqc_d4_eeq_cuda_tests tests/native/test_d4_eeq_cuda.cu
                       NO_GENERATIVEQC SKIP_77)
    target_sources(generativeqc_d4_eeq_cuda_tests PRIVATE
      src/dft/dispersion/d4_table_data.cpp)
    add_dependencies(generativeqc_d4_eeq_cuda_tests generativeqc_method_parameters_codegen generativeqc_dispersion_scalar_codegen)
    target_include_directories(
      generativeqc_d4_eeq_cuda_tests PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    set_target_properties(generativeqc_d4_eeq_cuda_tests PROPERTIES CUDA_STANDARD 20)

    generativeqc_native_test(generativeqc_xc_point_cuda_tests tests/native/test_xc_point_cuda.cu
                       NO_GENERATIVEQC SKIP_77)
    target_compile_definitions(generativeqc_xc_point_cuda_tests PRIVATE
      GENERATIVEQC_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    set_target_properties(generativeqc_xc_point_cuda_tests PROPERTIES CUDA_STANDARD 20)

    # The resident-grid regression and XC borrowed-grid validation use the
    # CUDA quadrature owner; generated XC also borrows runtime facts and tracing.
    add_executable(generativeqc_dft_cuda_tests tests/native/test_dft_cuda.cu
      src/dft/cuda_xc.cpp src/dft/cuda_quadrature.cu src/runtime/cuda_device_facts.cpp
      src/runtime/cuda_component_trace.cpp
      $<TARGET_OBJECTS:generativeqc_grid_policy_cuda>
      $<TARGET_OBJECTS:generativeqc_libxc_semilocal_cuda>
      $<TARGET_OBJECTS:generativeqc_dft_grid_test_objects>
      $<TARGET_OBJECTS:generativeqc_dft_xc_test_objects>)
    add_dependencies(generativeqc_dft_cuda_tests generativeqc_xc_cpu_codegen generativeqc_scf_array_cpu_codegen generativeqc_quadrature_codegen generativeqc_libxc_semilocal_cuda_codegen)
    target_include_directories(generativeqc_dft_cuda_tests PRIVATE
      "${GENERATIVEQC_LIBXC_SEMILOCAL_CUDA_DIRECTORY}"
      "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/dft" "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_link_libraries(generativeqc_dft_cuda_tests PRIVATE
      generativeqc CUDA::cudart CUDA::cublas ${CMAKE_DL_LIBS})
    set_target_properties(generativeqc_dft_cuda_tests PROPERTIES CUDA_STANDARD 20)
    add_test(NAME generativeqc_dft_cuda_tests COMMAND generativeqc_dft_cuda_tests)
    add_test(NAME generativeqc_dft_cuda_mixed_matrix_tests COMMAND generativeqc_dft_cuda_tests --mixed-matrix-contractions)
    set_tests_properties(generativeqc_dft_cuda_mixed_matrix_tests PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME generativeqc_dft_cuda_point_batch_tests COMMAND generativeqc_dft_cuda_tests --point-batches)
    set_tests_properties(generativeqc_dft_cuda_point_batch_tests PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME generativeqc_dft_cuda_ragged_batch_tests COMMAND generativeqc_dft_cuda_tests --ragged-batches)
    set_tests_properties(generativeqc_dft_cuda_ragged_batch_tests PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME generativeqc_dft_cuda_matrix_tests COMMAND generativeqc_dft_cuda_tests --matrix-schedule)
    add_test(NAME generativeqc_dft_cuda_potential_lowering_tests COMMAND generativeqc_dft_cuda_tests --potential-lowering)
    set_tests_properties(generativeqc_dft_cuda_potential_lowering_tests PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME generativeqc_dft_cuda_local_ao_tests COMMAND generativeqc_dft_cuda_tests --local-ao)
    add_test(NAME generativeqc_dft_cuda_pbe0_local_ao_tests COMMAND generativeqc_dft_cuda_tests --pbe0-local-ao)
    set_tests_properties(generativeqc_dft_cuda_pbe0_local_ao_tests PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(generativeqc_dft_cuda_local_ao_tests PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(generativeqc_dft_cuda_matrix_tests PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(generativeqc_dft_cuda_tests PROPERTIES SKIP_RETURN_CODE 77)
    generativeqc_native_test(generativeqc_ks_cuda_tests tests/native/test_ks_cuda.cpp
                       LIBRARIES CUDA::cudart SKIP_77)
    target_include_directories(generativeqc_ks_cuda_tests PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_sources(generativeqc_ks_cuda_tests PRIVATE
      "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_split_hybrid_registry.cuh")
    add_executable(generativeqc_cosx_cuda_tests
      tests/native/test_cosx_cuda.cu
      src/dft/cuda_cosx.cu
      src/dft/cuda_cosx_derivative.cu
      "${GENERATIVEQC_COSX_CONTRACTION_HEADER}"
      "${GENERATIVEQC_ERI_CPU_HEADER}"
      "${GENERATIVEQC_COSX_ONE_ELECTRON_HEADER}"
      "${GENERATIVEQC_COSX_ONE_ELECTRON_DERIVATIVE_HEADER}"
      "${GENERATIVEQC_COSX_DERIVATIVE_CONTRACTION_HEADER}"
      "${GENERATIVEQC_ONE_ELECTRON_ST_CPU_HEADER}"
      "${GENERATIVEQC_DF_VALUE_CPU_HEADER}"
      "${GENERATIVEQC_DF_DERIVATIVE_CPU_HEADER}"
      $<TARGET_OBJECTS:generativeqc_grid_policy_cuda>
      $<TARGET_OBJECTS:generativeqc_libxc_semilocal_cuda>
      $<TARGET_OBJECTS:generativeqc_dft_grid_test_objects>
      src/dft/cosx_reference.cpp
      src/integrals/s_integrals.cpp
      src/integrals/external_electrostatics.cpp
      src/integrals/generated_df_cpu.cpp
      src/integrals/ecp.cpp
      $<TARGET_OBJECTS:generativeqc_ecp_gaussian_cpu>)
    add_dependencies(generativeqc_cosx_cuda_tests generativeqc_ecp_codegen generativeqc_libxc_semilocal_cuda_codegen)
    if(GENERATIVEQC_ENABLE_STATIONARY_CPU_FORCE_AOT)
      # This standalone test compiles s_integrals.cpp instead of linking the
      # production library, so its enabled dispatch needs the same CPU shards.
      target_sources(generativeqc_cosx_cuda_tests PRIVATE
        ${GENERATIVEQC_STATIONARY_CPU_AOT_SOURCES})
      add_dependencies(generativeqc_cosx_cuda_tests
        generativeqc_stationary_cpu_derivatives_codegen)
    endif()
    target_include_directories(generativeqc_cosx_cuda_tests PRIVATE
      "${GENERATIVEQC_LIBXC_SEMILOCAL_CUDA_DIRECTORY}"
      "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/dft" "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_link_libraries(generativeqc_cosx_cuda_tests PRIVATE CUDA::cudart CUDA::cublas)
    target_compile_definitions(generativeqc_cosx_cuda_tests PRIVATE GENERATIVEQC_TEST_HOOKS=1)
    set_target_properties(generativeqc_cosx_cuda_tests PROPERTIES CUDA_STANDARD 20)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      target_compile_definitions(generativeqc_cosx_cuda_tests PRIVATE GENERATIVEQC_COSX_TEST_INTERPOSE=1)
      target_link_options(generativeqc_cosx_cuda_tests PRIVATE
        "LINKER:--wrap=cudaMemcpyAsync" "LINKER:--wrap=cudaStreamSynchronize"
        "LINKER:--wrap=cudaGetDevice")
    endif()
    add_test(NAME generativeqc_cosx_cuda_tests COMMAND generativeqc_cosx_cuda_tests)
    set_tests_properties(generativeqc_cosx_cuda_tests PROPERTIES SKIP_RETURN_CODE 77)
    generativeqc_native_test(generativeqc_cosx_fock_provider_tests
                       tests/native/test_cosx_fock_provider.cpp
                       LIBRARIES CUDA::cudart SKIP_77)
    # Exercise qualification through the real enclosing Fock consumer without
    # enabling provider qualification hooks in the production shared library.
    target_sources(generativeqc_cosx_fock_provider_tests PRIVATE
      src/dft/cosx_fock_provider.cpp src/dft/cuda_cosx.cu
      "${GENERATIVEQC_COSX_CONTRACTION_HEADER}")
    target_include_directories(generativeqc_cosx_fock_provider_tests PRIVATE
      "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_compile_definitions(generativeqc_cosx_fock_provider_tests PRIVATE GENERATIVEQC_TEST_HOOKS=1)
    target_link_libraries(generativeqc_cosx_fock_provider_tests PRIVATE CUDA::cublas)
    set_target_properties(generativeqc_cosx_fock_provider_tests PROPERTIES CUDA_STANDARD 20)
    generativeqc_native_test(generativeqc_cosx_scf_tests
                       tests/native/test_cosx_scf.cpp
                       LIBRARIES CUDA::cudart SKIP_77)
  endif()

  generativeqc_native_test(generativeqc_native_api_inputs_tests tests/native/test_native_api_inputs.cpp)
  generativeqc_native_test(generativeqc_cbs_execute_tests tests/native/test_cbs_execute.cpp NO_SRC_INCLUDE)
  generativeqc_native_test(generativeqc_ks_hessian_sdk_tests
                           tests/native/test_ks_hessian_sdk.cpp NO_SRC_INCLUDE)
  generativeqc_native_test(generativeqc_basis_catalog_tests tests/native/test_basis_catalog.cpp)
  generativeqc_native_test(generativeqc_basis_template_tests tests/native/test_basis_template.cpp)
  generativeqc_native_test(generativeqc_basis_catalog_sdk_tests tests/native/test_basis_catalog_sdk.cpp NO_SRC_INCLUDE)
  generativeqc_native_test(generativeqc_builtin_basis_sdk_tests tests/native/test_builtin_basis_sdk.cpp NO_SRC_INCLUDE)
  generativeqc_native_test(generativeqc_dft_api_tests tests/native/test_dft_api.cpp NO_SRC_INCLUDE)
  generativeqc_native_test(generativeqc_dft_integral_sources_tests
                       tests/native/test_dft_integral_sources.cpp)
  generativeqc_native_test(generativeqc_ks_host_resource_tests
                       tests/native/test_ks_host_resources.cpp)
  generativeqc_native_test(generativeqc_ks_cuda_host_resource_tests
                       tests/native/test_ks_cuda_host_resources.cpp)
  generativeqc_native_test(generativeqc_ks_device_resource_tests
                       tests/native/test_ks_device_resources.cpp)
  generativeqc_native_test(generativeqc_df_fock_capacity_tests
                       tests/native/test_df_fock_capacity.cpp)
  generativeqc_native_test(generativeqc_hf_host_resource_tests
                       tests/native/test_hf_host_resources.cpp)
  generativeqc_native_test(generativeqc_hf_cuda_resource_tests
                       tests/native/test_hf_cuda_resources.cpp)
  generativeqc_native_test(generativeqc_hf_df_resource_tests
                       tests/native/test_hf_df_resources.cpp)
  generativeqc_native_test(generativeqc_stationary_integral_gradient_tests
                       tests/native/test_stationary_integral_gradient.cpp)
  generativeqc_native_test(generativeqc_range_exchange_runtime_tests
                       tests/native/test_range_exchange_runtime.cpp)
  generativeqc_native_test(generativeqc_scf_diagnostic_tests tests/native/test_scf_diagnostic.cpp)
  generativeqc_native_test(generativeqc_dft_density_source_tests tests/native/test_dft_density_source.cpp)
  generativeqc_native_test(generativeqc_ks_host_source_binding_tests
                       tests/native/test_ks_host_source_binding.cpp)
  if(GENERATIVEQC_ENABLE_HOST_KS_HESSIAN)
    add_test(NAME generativeqc_ks_host_hessian_sdk_tests
             COMMAND generativeqc_ks_hessian_sdk_tests --cpu)
    set_tests_properties(generativeqc_ks_host_hessian_sdk_tests PROPERTIES
      ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1" TIMEOUT 120)
    if(GENERATIVEQC_BUILD_CLI)
      if(Python3_EXECUTABLE AND NOT GENERATIVEQC_MONOLITHIC_CLI)
        get_target_property(_host_hessian_parity_inventory generativeqc_host_hessian_aot
                            GENERATIVEQC_HOST_SCALAR_INVENTORY)
        add_test(NAME generativeqc_ks_host_hessian_frontend_parity
          COMMAND "${Python3_EXECUTABLE}"
                  "${CMAKE_CURRENT_SOURCE_DIR}/tests/native/test_ks_host_hessian_frontend_parity.py"
                  $<TARGET_FILE:generativeqc_ks_hessian_sdk_tests> $<TARGET_FILE:generativeqc_cli>
                  "${_host_hessian_parity_inventory}")
        set_tests_properties(generativeqc_ks_host_hessian_frontend_parity PROPERTIES
          ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python;GENERATIVEQC_LIBRARY=$<TARGET_FILE:generativeqc>;OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1"
          TIMEOUT 120)
      endif()
      generativeqc_native_test(generativeqc_cli_molecular_evaluator_tests
                           tests/native/test_cli_molecular_evaluator.cpp
                           LIBRARIES nlohmann_json::nlohmann_json)
      set_tests_properties(generativeqc_cli_molecular_evaluator_tests PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1" TIMEOUT 120)
    endif()
    generativeqc_native_test(generativeqc_ks_host_hessian_tests
                         tests/native/test_ks_host_hessian.cpp)
    set_tests_properties(generativeqc_ks_host_hessian_tests PROPERTIES
      ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1" TIMEOUT 240)
  endif()
  generativeqc_native_test(generativeqc_dft_restricted_point_tests
                       tests/native/test_dft_restricted_point.cpp)
  add_dependencies(generativeqc_dft_restricted_point_tests generativeqc_libxc_semilocal_cpu_codegen)
  target_include_directories(generativeqc_dft_restricted_point_tests PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/generated/libxc_semilocal_cpu")
  generativeqc_native_test(generativeqc_uks_tests tests/native/test_uks.cpp)
  if(NOT WIN32)
    generativeqc_native_test(generativeqc_wb97mv_scf_tests tests/native/test_wb97mv_scf.cpp)
  endif()
  generativeqc_native_test(generativeqc_mixed_precision_tests tests/native/test_mixed_precision.cpp)
  generativeqc_native_test(generativeqc_precision_policy_tests tests/native/test_precision_policy.cpp)

  if(GENERATIVEQC_ENABLE_CUDA)
    generativeqc_native_test(generativeqc_cuda_runtime_tests tests/native/test_cuda_runtime.cu
                       LIBRARIES CUDA::cudart CUDA::cublas)
    if(GENERATIVEQC_CUDA_PROVIDER STREQUAL "nvidia")
      # Preserve the established mandatory CI target and its bounded command;
      # its dependency graph also compiles the acceptance bridge against CUDA.
      add_dependencies(generativeqc_cuda_runtime_tests generativeqc_md_j_resident_probe)
    endif()
    generativeqc_add_ordered_history_cuda_compile_check()
    generativeqc_native_test(generativeqc_df_eigensystem_tests tests/native/test_df_eigensystem.cpp
                       LIBRARIES CUDA::cudart CUDA::cublas CUDA::cusolver)
    generativeqc_native_test(generativeqc_df_capture_recovery_tests tests/native/test_df_capture_recovery.cpp
                       LIBRARIES CUDA::cudart CUDA::cusolver)
    generativeqc_native_test(generativeqc_df_final_snapshot_tests tests/native/test_df_final_snapshot.cpp
                       LIBRARIES CUDA::cudart CUDA::cublas CUDA::cusolver)
    generativeqc_native_test(generativeqc_df_occupied_response_tests tests/native/test_df_occupied_response.cpp
                       LIBRARIES CUDA::cudart CUDA::cublas CUDA::cusolver)
    generativeqc_native_test(generativeqc_cuda_diis_tests tests/native/test_cuda_diis.cpp
                       LIBRARIES CUDA::cudart SKIP_77)
    generativeqc_native_test(generativeqc_cuda_diis_cached_gram_tests
                       tests/native/test_cuda_diis_cached_gram.cpp
                       LIBRARIES CUDA::cudart SKIP_77)
    add_test(NAME generativeqc_cuda_diis_staged_gram_tests
             COMMAND generativeqc_cuda_diis_cached_gram_tests --large-only)
    set_tests_properties(generativeqc_cuda_diis_staged_gram_tests PROPERTIES
                        SKIP_RETURN_CODE 77 TIMEOUT 180)
    generativeqc_native_test(generativeqc_direct_streaming_graph_cuda_tests
                       tests/native/test_direct_streaming_graph_cuda.cpp
                       LIBRARIES CUDA::cudart SKIP_77)
    generativeqc_native_test(generativeqc_cuda_force_convergence_tests tests/native/test_cuda_force_convergence.cpp
                       LIBRARIES CUDA::cudart SKIP_77)
    generativeqc_native_test(generativeqc_df_shell_pairs_tests tests/native/test_df_shell_pairs.cpp
                       LIBRARIES CUDA::cudart SKIP_77)
    generativeqc_native_test(generativeqc_cuda_fock_provider_tests tests/native/test_cuda_fock_provider.cpp
                       LIBRARIES CUDA::cudart)
    add_test(NAME generativeqc_cuda_public_schwarz_tests
             COMMAND generativeqc_cuda_fock_provider_tests --public-schwarz-only)
    set_tests_properties(generativeqc_cuda_public_schwarz_tests PROPERTIES TIMEOUT 180)
    add_test(NAME generativeqc_cuda_spd_force_spatial_tests
             COMMAND generativeqc_cuda_fock_provider_tests --spd-force-spatial-only)
    set_tests_properties(generativeqc_cuda_spd_force_spatial_tests PROPERTIES TIMEOUT 600)
    add_test(NAME generativeqc_cuda_spd_force_spatial_combined_tests
             COMMAND generativeqc_cuda_fock_provider_tests --spd-force-spatial-combined-only)
    set_tests_properties(generativeqc_cuda_spd_force_spatial_combined_tests PROPERTIES TIMEOUT 600)
    # The value suite has a separate CLI entry point; register it so CTest does
    # not silently omit screening, projections, and budget-fallback coverage.
    add_test(NAME generativeqc_cuda_fock_canonical_tests
             COMMAND generativeqc_cuda_fock_provider_tests --canonical-values-only)
    set_tests_properties(generativeqc_cuda_fock_canonical_tests PROPERTIES TIMEOUT 900)
    add_test(NAME generativeqc_cuda_fock_materialized_tests
             COMMAND generativeqc_cuda_fock_provider_tests --canonical-materialized-only)
    set_tests_properties(generativeqc_cuda_fock_materialized_tests PROPERTIES TIMEOUT 900)
    add_test(NAME generativeqc_cuda_generated_j_budget_tests
             COMMAND generativeqc_cuda_fock_provider_tests --generated-j-budget-only)
    set_tests_properties(generativeqc_cuda_generated_j_budget_tests PROPERTIES TIMEOUT 180)
    add_test(NAME generativeqc_cuda_compensated_j_tests
             COMMAND generativeqc_cuda_fock_provider_tests --compensated-j-only)
    set_tests_properties(generativeqc_cuda_compensated_j_tests PROPERTIES TIMEOUT 180)
    add_test(NAME generativeqc_cuda_lr_domain_tests
             COMMAND generativeqc_cuda_fock_provider_tests --lr-domain-only)
    set_tests_properties(generativeqc_cuda_lr_domain_tests PROPERTIES
                         TIMEOUT 180 ENVIRONMENT "GENERATIVEQC_BOUNDED_SCHWARZ_SCHEDULE=1")
    generativeqc_native_test(generativeqc_cuda_stream_eigensolver_tests tests/native/test_cuda_stream_eigensolver.cpp
                       LIBRARIES CUDA::cudart CUDA::cusolver)
    generativeqc_native_test(generativeqc_ecp_cuda_error_tests tests/native/test_ecp_cuda_errors.cpp
                       LIBRARIES CUDA::cudart SKIP_77)
    generativeqc_native_test(generativeqc_ecp_policy_cuda_tests tests/native/test_ecp_policy_cuda.cu
                       NO_GENERATIVEQC LIBRARIES CUDA::cudart SKIP_77)
    add_dependencies(generativeqc_ecp_policy_cuda_tests generativeqc_ecp_codegen)
    target_include_directories(generativeqc_ecp_policy_cuda_tests PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    generativeqc_native_test(generativeqc_cuda_fock_composition_tests
                       tests/native/test_cuda_fock_composition.cpp LIBRARIES CUDA::cudart)
    generativeqc_native_test(generativeqc_native_stationary_cuda_binding_tests
                       tests/native/test_native_stationary_cuda_binding.cpp
                       LIBRARIES CUDA::cudart SKIP_77)
    if(TARGET generativeqc_stationary_pbe0_rks_manifest)
      # This lifecycle gate executes complete prepared forces as well as lazy
      # derivative ports, so its native stationary binding must be available.
      generativeqc_native_test(generativeqc_ks_capacity_cuda_tests
                         tests/native/test_ks_capacity_cuda.cpp
                         LIBRARIES CUDA::cudart SKIP_77)
      add_dependencies(generativeqc_ks_capacity_cuda_tests generativeqc_stationary_pbe0_rks_manifest)
      set_tests_properties(generativeqc_ks_capacity_cuda_tests PROPERTIES TIMEOUT 300)
    endif()
  endif()

  if(GENERATIVEQC_ENABLE_CUDA)
    generativeqc_native_test(generativeqc_aot_profile_tests tests/native/test_aot_profile.cpp
                       LIBRARIES CUDA::cudart)
    target_compile_definitions(generativeqc_aot_profile_tests PRIVATE
      GENERATIVEQC_TEST_AOT_SHELLS=$<BOOL:${GENERATIVEQC_ENABLE_AOT_SHELLS}>)
    if(GENERATIVEQC_ENABLE_AOT_SHELLS)
      target_include_directories(generativeqc_aot_profile_tests PRIVATE
        "${GENERATIVEQC_AOT_GENERATED_DIRECTORY}")
    endif()
  endif()
  generativeqc_native_test(generativeqc_qmmm_embedding_probe
                           tests/native/qmmm_embedding_probe.cpp NO_SRC_INCLUDE)
  generativeqc_add_ordered_gram_host_admission_test()
endmacro()

macro(generativeqc_apply_test_costs)
  # Schedule the longest CTest binaries first from measured hosted GCC Release
  # durations so parallel CI runners start heavy targets at t=0 rather than
  # stranding them as serial tails. Must run after all native and CLI tests are
  # registered so every `if(TEST ...)` check matches.
  foreach(_cost_entry IN ITEMS
      "generativeqc_smooth_dlpno_sparse_scaling_tests:549"
      "generativeqc_qmmm_embedding_probe:511"
      "generativeqc_smooth_dlpno_audit_crossings_wd_fixed_tests:403"
      "generativeqc_dlpno_ccsd_t_heldout_tests:278"
      "generativeqc_smooth_dlpno_phase4_uhf_tests:262"
      "generativeqc_smooth_dlpno_audit_crossings_wd_moving_tests:195"
      "generativeqc_smooth_dlpno_phase1_tests:164"
      "generativeqc_smooth_dlpno_phase3_tests:161"
      "generativeqc_f12_3203_3204_tests:123"
      "generativeqc_dlpno_ccsd_t_tests:121"
      "generativeqc_smooth_dlpno_local_f12_uhf_tests:98"
      "generativeqc_smooth_dlpno_audit_calibration_tests:97"
      "generativeqc_f12_3588_part3_track_d_tests:84"
      "generativeqc_periodic_pbe_rks_cpu_tests:76"
      "generativeqc_smooth_dlpno_phase4_focal_tests:50"
      "generativeqc_smooth_dlpno_audit_crossings_tests:49"
      "generativeqc_smooth_dlpno_phase2_tests:45"
      "generativeqc_cli_runtime_contract:38"
      "generativeqc_smooth_dlpno_3621_m1b_tests:37"
      "generativeqc_ecp_gaussian_tests:35"
      "generativeqc_smooth_dlpno_local_f12_tests:32"
      "generativeqc_f12_3530_tests:31"
      "generativeqc_cli_saddle_contract:31"
      "generativeqc_f12_3529_tests:30"
      "generativeqc_f12_3588_part6_sec43_forces_tests:27"
      "generativeqc_spherical_eri_projection_tests:19"
      "generativeqc_smooth_dlpno_sparse_crossings_tests:18"
      "generativeqc_f12_3602_part1_contract_tplus_abi_tests:18"
      "generativeqc_f12_3199_3200_forces_tests:16"
      "generativeqc_ks_host_hessian_tests:15"
      "generativeqc_ks_host_hessian_frontend_parity:15"
      "generativeqc_f12_3602_part4_scaling_tests:15"
      "generativeqc_f12_3588_part4_focal_tests:15"
      "generativeqc_cli_methodir_codegen:15"
      "generativeqc_cli_hessian_contract:12"
      "generativeqc_ecp_direction_tests:11"
      "generativeqc_dft_integral_sources_tests:10")
    string(REPLACE ":" ";" _cost_pair "${_cost_entry}")
    list(GET _cost_pair 0 _cost_test)
    list(GET _cost_pair 1 _cost_value)
    if(TEST ${_cost_test})
      set_tests_properties(${_cost_test} PROPERTIES COST ${_cost_value})
    endif()
  endforeach()
endmacro()
