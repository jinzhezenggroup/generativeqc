include_guard(GLOBAL)

include("${CMAKE_CURRENT_LIST_DIR}/GenerativeQCCudaCompression.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/GenerativeQCCudaArchive.cmake")

function(generativeqc_group_cuda_architectures output_prefix)
  # Source/profile identity is numeric SM, but each target must preserve all
  # requested device images. In particular real + virtual must not be last-wins.
  set(architectures)
  foreach(compile_architecture IN LISTS ARGN)
    if(NOT compile_architecture MATCHES "^([0-9]+)(-(real|virtual))?$")
      message(FATAL_ERROR
              "GenerativeQC AOT requires numeric CUDA architectures, got ${compile_architecture}")
    endif()
    set(architecture "${CMAKE_MATCH_1}")
    list(APPEND architectures "${architecture}")
    list(APPEND images_${architecture} "${compile_architecture}")
  endforeach()
  list(REMOVE_DUPLICATES architectures)
  list(SORT architectures COMPARE NATURAL)
  foreach(architecture IN LISTS architectures)
    if("${architecture}" IN_LIST images_${architecture})
      # An unsuffixed CMake architecture already requests both image kinds.
      set(images_${architecture} "${architecture}")
    else()
      list(REMOVE_DUPLICATES images_${architecture})
      list(SORT images_${architecture})
    endif()
    set(${output_prefix}_${architecture} "${images_${architecture}}" PARENT_SCOPE)
  endforeach()
  set(${output_prefix} "${architectures}" PARENT_SCOPE)
endfunction()

function(generativeqc_set_cuda_compile_pool target pool)
  if(NOT "${pool}" STREQUAL "")
    set_property(TARGET ${target} PROPERTY JOB_POOL_COMPILE "${pool}")
  endif()
endfunction()

function(generativeqc_cuda_profile_arguments output)
  # Share target/profile resolution between shell bundles and derivative
  # registries. Compile suffixes control NVCC images, not scientific identity.
  set(architectures)
  foreach(value IN LISTS _generativeqc_cuda_compile_architectures)
    string(REGEX REPLACE "-(real|virtual)$" "" architecture "${value}")
    if(NOT architecture MATCHES "^[0-9]+$")
      message(FATAL_ERROR "GenerativeQC AOT requires numeric CUDA architectures, got ${value}")
    endif()
    list(APPEND architectures "${architecture}")
  endforeach()
  list(REMOVE_DUPLICATES architectures)
  list(SORT architectures COMPARE NATURAL)
  set(arguments)
  foreach(architecture IN LISTS architectures)
    list(APPEND arguments --target-architecture "sm_${architecture}")
  endforeach()
  set(images ${_generativeqc_cuda_compile_architectures})
  list(REMOVE_DUPLICATES images)
  list(SORT images COMPARE NATURAL)
  foreach(image IN LISTS images)
    list(APPEND arguments --cuda-image "${image}")
  endforeach()
  if(NOT GENERATIVEQC_AOT_PROFILE STREQUAL "auto")
    list(APPEND arguments --profile "${GENERATIVEQC_AOT_PROFILE}")
  endif()
  set(overridden_targets)
  foreach(profile IN LISTS GENERATIVEQC_AOT_PROFILES)
    if(profile STREQUAL "")
      continue()
    elseif(profile MATCHES "^sm_([0-9]+)=(.+)$")
      set(target_architecture "${CMAKE_MATCH_1}")
      set(selected_profile "${CMAKE_MATCH_2}")
    elseif(profile MATCHES "^sm_([0-9]+)$")
      set(target_architecture "${CMAKE_MATCH_1}")
      set(selected_profile "${profile}")
    else()
      list(LENGTH architectures target_count)
      if(NOT target_count EQUAL 1)
        message(FATAL_ERROR
          "Named/portable GENERATIVEQC_AOT_PROFILES require one CUDA target; use sm_XX=profile for per-target overrides")
      endif()
      list(GET architectures 0 target_architecture)
      set(selected_profile "${profile}")
    endif()
    if(NOT target_architecture IN_LIST architectures)
      message(FATAL_ERROR "AOT profile override ${profile} has no matching CUDA compile target")
    endif()
    if(target_architecture IN_LIST overridden_targets)
      message(FATAL_ERROR "Duplicate AOT profile override for sm_${target_architecture}")
    endif()
    list(APPEND overridden_targets "${target_architecture}")
    list(APPEND arguments --profile-map "sm_${target_architecture}=${selected_profile}")
  endforeach()
  set(${output} "${arguments}" PARENT_SCOPE)
endfunction()

macro(generativeqc_configure_cuda_backend target)
  if(GENERATIVEQC_ENABLE_HESSIAN_AOT_LEAVES)
    generativeqc_add_hessian_aot(generativeqc_hessian_aot "${GENERATIVEQC_HESSIAN_AOT_INVENTORY}")
    generativeqc_compress_cold_cuda_target(generativeqc_hessian_aot)
    target_link_libraries(${target} PRIVATE generativeqc_hessian_aot)
  endif()
  foreach(_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
    if(_arch STREQUAL "native" OR _arch STREQUAL "all" OR _arch STREQUAL "all-major")
      message(FATAL_ERROR
        "GENERATIVEQC MP2 AOT generation requires numeric CMAKE_CUDA_ARCHITECTURES; "
        "special value '${_arch}' is unsupported. Configure with numeric architectures, "
        "for example 75;90.")
    endif()
  endforeach()

  target_include_directories(${target} PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/dft"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tensor")

  # These consumers share substantial retained numerical functions. Resolve
  # only this archive's device symbols so NVCC can coalesce those definitions
  # without coupling generated kernels or unrelated SCF/DF owners to its link.
  set(GENERATIVEQC_DIRECT_NATIVE_SOURCES
    src/scf/cuda/direct_jk_kernels.cu
    src/scf/cuda/direct_response_pair_kernels.cu
    src/scf/cuda/direct_md_j.cu
    src/scf/cuda/direct_md_jk.cu
    src/scf/cuda/weighted_eri_kernels.cu
    src/scf/cuda/direct_cached_tensor_kernels.cu
    src/scf/cuda/direct_schwarz_kernels.cu
    src/scf/cuda/direct_packed_fock_kernels.cu
    src/scf/cuda/direct_angular_fock.cu
    src/scf/cuda/direct_reference_force.cu
    src/scf/cuda/direct_bounded_dddd.cu
    src/scf/cuda/direct_bounded_exact_force.cu
    src/scf/cuda/direct_order_seven_force.cu
    src/scf/cuda/direct_force_class_domains.cu
    src/scf/cuda/direct_bounded_fallback.cu
  )
  # The resident angular-force kernels have launch-bound register ceilings.
  # NVCC 12.9 needs whole-program compilation to propagate those ceilings into
  # retained callees, including for PTX JIT. Keep this owner outside device
  # linking even when the caller enables whole-library separable compilation.
  set(_generativeqc_direct_angular_force_sources
    src/scf/cuda/direct_angular_force.cu)
  if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND NOT APPLE AND NOT CMAKE_SCRIPT_MODE_FILE)
    # Partition the four disjoint (Unrestricted, DirectForceOutputMode)
    # whole-program instantiations into separate CUDA_SEPARABLE_COMPILATION=OFF
    # TUs while retaining src/scf/cuda/direct_angular_force.cu as the
    # Combined+Restricted owner. Guard with NOT CMAKE_SCRIPT_MODE_FILE because
    # set_source_files_properties() and file(GENERATE ...) are not scriptable
    # under cmake -P graph inspection tests.
    set_source_files_properties(src/scf/cuda/direct_angular_force.cu PROPERTIES
      COMPILE_DEFINITIONS "GENERATIVEQC_DIRECT_ANGULAR_FORCE_PART_COMBINED_R=1")
    foreach(_af_spec IN ITEMS
      "combined_u:GENERATIVEQC_DIRECT_ANGULAR_FORCE_PART_COMBINED_U"
      "separate_r:GENERATIVEQC_DIRECT_ANGULAR_FORCE_PART_SEPARATE_R"
      "separate_u:GENERATIVEQC_DIRECT_ANGULAR_FORCE_PART_SEPARATE_U")
      string(REPLACE ":" ";" _af_pair "${_af_spec}")
      list(GET _af_pair 0 _af_name)
      list(GET _af_pair 1 _af_macro)
      set(_af_source
        "${CMAKE_CURRENT_BINARY_DIR}/generated/direct_angular_force_${_af_name}.cu")
      file(GENERATE OUTPUT "${_af_source}" CONTENT
        "#define ${_af_macro} 1\n#include \"scf/cuda/direct_angular_force.cu\"\n")
      list(APPEND _generativeqc_direct_angular_force_sources "${_af_source}")
    endforeach()
  endif()
  add_library(generativeqc_direct_angular_force OBJECT
    ${_generativeqc_direct_angular_force_sources}
    "${GENERATIVEQC_WEIGHTED_ERI_HEADER}"
    "${GENERATIVEQC_DIRECT_RESIDENT_PSSS_SCHEDULE_HEADER}"
    "${GENERATIVEQC_DIRECT_HIGH_ORDER_PAIR_GRADIENT_HEADER}"
    "${GENERATIVEQC_DIRECT_SOURCE_CONTRACTION_HEADER}"
    "${GENERATIVEQC_MD_J_RECIPROCAL_HEADER}"
    "${GENERATIVEQC_MD_J_ENGINE_HEADER}"
    ${GENERATIVEQC_DIRECT_RECURRENCE_HEADERS}
    ${GENERATIVEQC_DIRECT_PAIR_SUPPORT_HEADERS}
    "${GENERATIVEQC_DIRECT_ORDER2_SHELL_HEADER}"
    ${GENERATIVEQC_DIRECT_CARTESIAN_CONTRACTION_HEADERS}
    "${GENERATIVEQC_DIRECT_FOCK_ACCUMULATION_HEADER}")
  target_include_directories(generativeqc_direct_angular_force PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_BINARY_DIR}/generated")
  target_compile_definitions(generativeqc_direct_angular_force PRIVATE
    GENERATIVEQC_BUILDING_LIBRARY=1 GENERATIVEQC_HAS_CUDA=1)
  if(NOT GENERATIVEQC_PYTHON_WHEEL)
    target_link_libraries(generativeqc_direct_angular_force PRIVATE CUDA::cudart)
  endif()
  set_target_properties(generativeqc_direct_angular_force PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_ARCHITECTURES "${_generativeqc_cuda_compile_architectures}")
  generativeqc_set_cuda_compile_pool(
    generativeqc_direct_angular_force "${_generativeqc_cuda_compile_pool}")
  if(GENERATIVEQC_CUDA_FAST_COMPILE)
    target_compile_options(generativeqc_direct_angular_force PRIVATE --Ofast-compile=max)
  endif()
  target_sources(${target} PRIVATE $<TARGET_OBJECTS:generativeqc_direct_angular_force>)
  # Whole-program Rys-quadrature direct value & derivative engines covering all
  # 55 s/p/d/f quartet classes (nroots 1..7) without RDC device-link overhead.
  add_library(generativeqc_direct_rys OBJECT
    src/scf/cuda/direct_rys_values.cu
    src/scf/cuda/direct_rys_derivatives.cu)
  target_include_directories(generativeqc_direct_rys PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_BINARY_DIR}/generated")
  target_compile_definitions(generativeqc_direct_rys PRIVATE
    GENERATIVEQC_BUILDING_LIBRARY=1 GENERATIVEQC_HAS_CUDA=1)
  if(NOT GENERATIVEQC_PYTHON_WHEEL)
    target_link_libraries(generativeqc_direct_rys PRIVATE CUDA::cudart)
  endif()
  set_target_properties(generativeqc_direct_rys PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_ARCHITECTURES "${_generativeqc_cuda_compile_architectures}")
  generativeqc_set_cuda_compile_pool(
    generativeqc_direct_rys "${_generativeqc_cuda_compile_pool}")
  if(GENERATIVEQC_CUDA_FAST_COMPILE)
    target_compile_options(generativeqc_direct_rys PRIVATE --Ofast-compile=max)
  endif()
  target_sources(${target} PRIVATE $<TARGET_OBJECTS:generativeqc_direct_rys>)
  # The CuMetal toolkit shim on Apple hosts does not provide NVIDIA's device
  # linker. Keep independently compiled launch owners for that backend and for
  # other CUDA compilers; callers can also select this path explicitly.
  if(GENERATIVEQC_CUDA_DIRECT_DEVICE_LINK AND
     CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND NOT APPLE)
    # Cached-tensor and packed-Fock launches retain the same Cartesian
    # recurrence bodies. Compile them once without changing their device ABI;
    # other backends keep the independently compiled source owners above.
    set(_generativeqc_direct_tensor_fock_source
      "${CMAKE_CURRENT_BINARY_DIR}/generated/direct_tensor_fock_kernels.cu")
    file(GENERATE OUTPUT "${_generativeqc_direct_tensor_fock_source}" CONTENT
      "#include \"scf/cuda/direct_cached_tensor_kernels.cu\"\n#include \"scf/cuda/direct_packed_fock_kernels.cu\"\n")
    list(REMOVE_ITEM GENERATIVEQC_DIRECT_NATIVE_SOURCES
      src/scf/cuda/direct_cached_tensor_kernels.cu
      src/scf/cuda/direct_packed_fock_kernels.cu)
    list(APPEND GENERATIVEQC_DIRECT_NATIVE_SOURCES
      "${_generativeqc_direct_tensor_fock_source}")
    # The bounded and class-domain force launchers retain the same high-order
    # gradient callees. Share their compilation, not the separate angular-force
    # owner's whole-program launch-bound policy, while splitting out the
    # independent fixed-order angular-force and bounded-Fock families to cap
    # peak ptxas memory and expose parallel compilation across cores.
    set(_generativeqc_direct_force_fallback_source
      "${CMAKE_CURRENT_BINARY_DIR}/generated/direct_force_fallback_kernels.cu")
    file(GENERATE OUTPUT "${_generativeqc_direct_force_fallback_source}" CONTENT
      "#define GENERATIVEQC_DIRECT_BOUNDED_PART_FORCE 1\n#include \"scf/cuda/direct_force_class_domains.cu\"\n#include \"scf/cuda/direct_bounded_fallback.cu\"\n")
    set(_generativeqc_direct_bounded_range_force_source
      "${CMAKE_CURRENT_BINARY_DIR}/generated/direct_bounded_range_force_kernels.cu")
    file(GENERATE OUTPUT "${_generativeqc_direct_bounded_range_force_source}" CONTENT
      "#define GENERATIVEQC_DIRECT_BOUNDED_PART_RANGE_FORCE 1\n#include \"scf/cuda/direct_bounded_fallback.cu\"\n")
    set(_generativeqc_direct_bounded_angular_force_full_sources_source
      "${CMAKE_CURRENT_BINARY_DIR}/generated/direct_bounded_angular_force_full_sources_kernels.cu")
    file(GENERATE OUTPUT "${_generativeqc_direct_bounded_angular_force_full_sources_source}" CONTENT
      "#define GENERATIVEQC_DIRECT_BOUNDED_PART_ANGULAR_FORCE_FULL_SOURCES 1\n#include \"scf/cuda/direct_bounded_fallback.cu\"\n")
    set(_generativeqc_direct_bounded_angular_force_full_source
      "${CMAKE_CURRENT_BINARY_DIR}/generated/direct_bounded_angular_force_full_kernels.cu")
    file(GENERATE OUTPUT "${_generativeqc_direct_bounded_angular_force_full_source}" CONTENT
      "#define GENERATIVEQC_DIRECT_BOUNDED_PART_ANGULAR_FORCE_FULL 1\n#include \"scf/cuda/direct_bounded_fallback.cu\"\n")
    set(_generativeqc_direct_bounded_angular_force_long_source
      "${CMAKE_CURRENT_BINARY_DIR}/generated/direct_bounded_angular_force_long_kernels.cu")
    file(GENERATE OUTPUT "${_generativeqc_direct_bounded_angular_force_long_source}" CONTENT
      "#define GENERATIVEQC_DIRECT_BOUNDED_PART_ANGULAR_FORCE_LONG 1\n#include \"scf/cuda/direct_bounded_fallback.cu\"\n")
    set(_generativeqc_direct_bounded_fock_source
      "${CMAKE_CURRENT_BINARY_DIR}/generated/direct_bounded_fock_kernels.cu")
    file(GENERATE OUTPUT "${_generativeqc_direct_bounded_fock_source}" CONTENT
      "#define GENERATIVEQC_DIRECT_BOUNDED_PART_FOCK 1\n#include \"scf/cuda/direct_bounded_fallback.cu\"\n")
    list(REMOVE_ITEM GENERATIVEQC_DIRECT_NATIVE_SOURCES
      src/scf/cuda/direct_force_class_domains.cu
      src/scf/cuda/direct_bounded_fallback.cu)
    list(APPEND GENERATIVEQC_DIRECT_NATIVE_SOURCES
      "${_generativeqc_direct_force_fallback_source}"
      "${_generativeqc_direct_bounded_range_force_source}"
      "${_generativeqc_direct_bounded_angular_force_full_sources_source}"
      "${_generativeqc_direct_bounded_angular_force_full_source}"
      "${_generativeqc_direct_bounded_angular_force_long_source}"
      "${_generativeqc_direct_bounded_fock_source}")
    # Partition the 268-kernel direct_jk_kernels.cu monolith by kernel family
    # under NVCC separable compilation. Device linking coalesces shared weak
    # device symbols into one archive cubin while cutting peak ptxas RSS and
    # wall compile time across parallel workers.
    set(_generativeqc_direct_jk_partitions
      "materialized_fp64:GENERATIVEQC_DIRECT_JK_PART_MATERIALIZED_FP64"
      "materialized_mixed:GENERATIVEQC_DIRECT_JK_PART_MATERIALIZED_MIXED"
      "canonical_fp64:GENERATIVEQC_DIRECT_JK_PART_CANONICAL_FP64"
      "canonical_rsh:GENERATIVEQC_DIRECT_JK_PART_CANONICAL_RSH"
      "canonical_mixed:GENERATIVEQC_DIRECT_JK_PART_CANONICAL_MIXED"
      "derivatives:GENERATIVEQC_DIRECT_JK_PART_DERIVATIVES"
      "core:GENERATIVEQC_DIRECT_JK_PART_CORE")
    list(REMOVE_ITEM GENERATIVEQC_DIRECT_NATIVE_SOURCES
      src/scf/cuda/direct_jk_kernels.cu)
    foreach(_part_spec IN LISTS _generativeqc_direct_jk_partitions)
      string(REPLACE ":" ";" _part_pair "${_part_spec}")
      list(GET _part_pair 0 _part_name)
      list(GET _part_pair 1 _part_macro)
      set(_part_source
        "${CMAKE_CURRENT_BINARY_DIR}/generated/direct_jk_${_part_name}_kernels.cu")
      file(GENERATE OUTPUT "${_part_source}" CONTENT
        "#define ${_part_macro} 1\n#include \"scf/cuda/direct_jk_kernels.cu\"\n")
      list(APPEND GENERATIVEQC_DIRECT_NATIVE_SOURCES "${_part_source}")
    endforeach()
    add_library(generativeqc_direct_native STATIC ${GENERATIVEQC_DIRECT_NATIVE_SOURCES}
                "${GENERATIVEQC_DIRECT_RESIDENT_PSSS_SCHEDULE_HEADER}"
                "${GENERATIVEQC_WEIGHTED_ERI_HEADER}"
                "${GENERATIVEQC_ORDER4_WEIGHTED_ERI_HEADER}"
                "${GENERATIVEQC_DIRECT_HIGH_ORDER_PAIR_GRADIENT_HEADER}"
    "${GENERATIVEQC_DIRECT_SOURCE_CONTRACTION_HEADER}"
    "${GENERATIVEQC_MD_J_RECIPROCAL_HEADER}"
    "${GENERATIVEQC_MD_J_ENGINE_HEADER}"
    "${GENERATIVEQC_DERIVATIVE_SHELL_AOT_HEADER}"
    ${GENERATIVEQC_DIRECT_RECURRENCE_HEADERS}
    ${GENERATIVEQC_DIRECT_PAIR_SUPPORT_HEADERS}
    "${GENERATIVEQC_DIRECT_ORDER2_SHELL_HEADER}"
    ${GENERATIVEQC_DIRECT_CARTESIAN_CONTRACTION_HEADERS}
    "${GENERATIVEQC_DIRECT_FOCK_ACCUMULATION_HEADER}")
    target_include_directories(generativeqc_direct_native PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/src"
      "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_compile_definitions(generativeqc_direct_native PRIVATE
      GENERATIVEQC_BUILDING_LIBRARY=1 GENERATIVEQC_HAS_CUDA=1)
    if(NOT GENERATIVEQC_PYTHON_WHEEL)
      target_link_libraries(generativeqc_direct_native PRIVATE CUDA::cudart)
    endif()
    set_target_properties(generativeqc_direct_native PROPERTIES
      CUDA_SEPARABLE_COMPILATION ON
      CUDA_RESOLVE_DEVICE_SYMBOLS ON
      CUDA_ARCHITECTURES "${_generativeqc_cuda_compile_architectures}")
    generativeqc_set_cuda_compile_pool(
      generativeqc_direct_native "${_generativeqc_cuda_compile_pool}")
    # The shared recurrence call graph can overflow ptxas's compiler-generated
    # constant bank at device link (observed with CUDA 12.9 on SM80 and SM89).
    # Keep literal constants in instructions for this archive; unrelated AOT
    # kernels and independently compiled launch owners keep their normal policy.
    target_compile_options(generativeqc_direct_native PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=--disable-optimizer-constants>)
    if(GENERATIVEQC_CUDA_FAST_COMPILE)
      target_compile_options(generativeqc_direct_native PRIVATE --Ofast-compile=max)
    endif()
    generativeqc_cuda_host_archive(generativeqc_direct_native _generativeqc_direct_host_archive)
    target_link_libraries(${target} PRIVATE ${_generativeqc_direct_host_archive})
  else()
    target_sources(${target} PRIVATE ${GENERATIVEQC_DIRECT_NATIVE_SOURCES})
  endif()
  generativeqc_set_cuda_compile_pool(${target} "${_generativeqc_cuda_compile_pool}")
  if(GENERATIVEQC_CUDA_FAST_COMPILE)
    # Explicitly opt-in: this mode is for iteration speed and must not be used
    # for release performance/resource measurements.
    target_compile_options(${target} PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--Ofast-compile=max>)
    # NVCC 12.9 fast mode over-allocates shared storage for the derivative
    # entrypoints sharing contract_shell_task (even sss exceeds 48 KiB).
    # Compile the independent class units with the normal optimizer so scratch
    # remains within the launch limit. Release builds already use this mode.
    set_property(SOURCE ${GENERATIVEQC_DF_SHELL_SOURCES}
                 APPEND PROPERTY COMPILE_OPTIONS "--Ofast-compile=0")
  endif()
  if(NOT GENERATIVEQC_CUDA_SPLIT_COMPILE_THREADS STREQUAL "1")
    # Split compilation is useful for syntax/resource experiments on native
    # direct kernels, but NVCC may make different optimization choices.
    # Keep it opt-in so production benchmark binaries remain comparable.
    set_property(SOURCE ${GENERATIVEQC_DIRECT_NATIVE_SOURCES} ${_generativeqc_direct_angular_force_sources}
                 APPEND PROPERTY COMPILE_OPTIONS
                 "--split-compile=${GENERATIVEQC_CUDA_SPLIT_COMPILE_THREADS}")
  endif()
  if(GENERATIVEQC_ENABLE_AOT_SHELLS)
    if(NOT Python3_Interpreter_FOUND)
      find_package(Python3 COMPONENTS Interpreter REQUIRED)
    endif()
    set(GENERATIVEQC_AOT_GENERATED_DIRECTORY
        "${CMAKE_CURRENT_BINARY_DIR}/generated/production_shell_kernels")

    # Class-mode development builds need a stable output list at configure
    # time.  Read names from the manifest itself rather than relying on its
    # ordering; profile resolution still decides which units contain code.
    set(GENERATIVEQC_AOT_CLASS_NAMES)
    file(READ "${GENERATIVEQC_AOT_SHELL_MANIFEST}" _generativeqc_manifest_text)
    string(REGEX MATCHALL
           "\"shell_class\"[ \t\r\n]*:[ \t\r\n]*\"[a-z]+\""
           _generativeqc_manifest_class_matches "${_generativeqc_manifest_text}")
    foreach(_generativeqc_class_match IN LISTS _generativeqc_manifest_class_matches)
      string(REGEX REPLACE
             ".*\"shell_class\"[ \t\r\n]*:[ \t\r\n]*\"([a-z]+)\".*"
             "\\1" _generativeqc_class_name "${_generativeqc_class_match}")
      list(APPEND GENERATIVEQC_AOT_CLASS_NAMES "${_generativeqc_class_name}")
    endforeach()
    list(REMOVE_DUPLICATES GENERATIVEQC_AOT_CLASS_NAMES)
    list(SORT GENERATIVEQC_AOT_CLASS_NAMES)

    # Normalize and sort the compile targets so generated behavior and source
    # assignment do not depend on CMAKE_CUDA_ARCHITECTURES list order.
    generativeqc_group_cuda_architectures(_generativeqc_aot_compile_architecture
        ${_generativeqc_cuda_compile_architectures})
    set(GENERATIVEQC_AOT_TARGET_ARCHITECTURES
        ${_generativeqc_aot_compile_architecture})

    generativeqc_cuda_profile_arguments(GENERATIVEQC_AOT_GENERATOR_ARGUMENTS)
    set(_generativeqc_aot_unit_arguments
        --unit-mode "${GENERATIVEQC_AOT_UNIT_MODE}")
    if(GENERATIVEQC_AOT_UNIT_MODE STREQUAL "class")
      list(APPEND _generativeqc_aot_unit_arguments --all-class-units)
    endif()
    set(GENERATIVEQC_AOT_GENERATED_PROFILE_SOURCES)
    foreach(architecture IN LISTS GENERATIVEQC_AOT_TARGET_ARCHITECTURES)
      set(profile_architecture "sm_${architecture}")
      if(GENERATIVEQC_AOT_UNIT_MODE STREQUAL "class")
        foreach(shell_class IN LISTS GENERATIVEQC_AOT_CLASS_NAMES)
          list(APPEND GENERATIVEQC_AOT_GENERATED_PROFILE_SOURCES
               "${GENERATIVEQC_AOT_GENERATED_DIRECTORY}/${profile_architecture}/generativeqc_generated_shell_sm${architecture}_${shell_class}.cu")
        endforeach()
      else()
        foreach(shard RANGE 0 ${GENERATIVEQC_AOT_LAST_SHARD})
          list(APPEND GENERATIVEQC_AOT_GENERATED_PROFILE_SOURCES
               "${GENERATIVEQC_AOT_GENERATED_DIRECTORY}/${profile_architecture}/generativeqc_generated_shell_sm${architecture}_shard_${shard}.cu")
        endforeach()
      endif()
    endforeach()
    set(GENERATIVEQC_AOT_GENERATED_REGISTRY_SOURCE
        "${GENERATIVEQC_AOT_GENERATED_DIRECTORY}/generativeqc_generated_shell_registry.cu")
    set(GENERATIVEQC_AOT_GENERATED_HEADER
        "${GENERATIVEQC_AOT_GENERATED_DIRECTORY}/generativeqc_generated_shell_registry.hpp")
    set(GENERATIVEQC_AOT_GENERATED_POLICY
        "${GENERATIVEQC_AOT_GENERATED_DIRECTORY}/generativeqc_aot_build_policy.json")
    generativeqc_register_generated_sources(
      GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_shell_kernels.py"
      OUTPUTS
        ${GENERATIVEQC_AOT_GENERATED_PROFILE_SOURCES}
        "${GENERATIVEQC_AOT_GENERATED_REGISTRY_SOURCE}"
        "${GENERATIVEQC_AOT_GENERATED_HEADER}"
        "${GENERATIVEQC_AOT_GENERATED_POLICY}"
      DEPENDS
        "${GENERATIVEQC_AOT_SHELL_MANIFEST}"
      ARGS
        --production-manifest "${GENERATIVEQC_AOT_SHELL_MANIFEST}"
        --output-directory "${GENERATIVEQC_AOT_GENERATED_DIRECTORY}"
        --shards "${GENERATIVEQC_AOT_SHARDS}"
        ${_generativeqc_aot_unit_arguments}
        ${GENERATIVEQC_AOT_GENERATOR_ARGUMENTS}
      COMMENT "Generating target-specific fused shell-class CUDA bundles")

    # Each object target compiles only the schedule selected for that SM. The
    # handwritten CUDA sources and host registry still use the full fatbin set.
    foreach(architecture IN LISTS GENERATIVEQC_AOT_TARGET_ARCHITECTURES)
      set(profile_architecture "sm_${architecture}")
      set(profile_sources)
      if(GENERATIVEQC_AOT_UNIT_MODE STREQUAL "class")
        foreach(shell_class IN LISTS GENERATIVEQC_AOT_CLASS_NAMES)
          list(APPEND profile_sources
               "${GENERATIVEQC_AOT_GENERATED_DIRECTORY}/${profile_architecture}/generativeqc_generated_shell_sm${architecture}_${shell_class}.cu")
        endforeach()
      else()
        foreach(shard RANGE 0 ${GENERATIVEQC_AOT_LAST_SHARD})
          list(APPEND profile_sources
               "${GENERATIVEQC_AOT_GENERATED_DIRECTORY}/${profile_architecture}/generativeqc_generated_shell_sm${architecture}_shard_${shard}.cu")
        endforeach()
      endif()
      if(GENERATIVEQC_AOT_UNIT_MODE STREQUAL "class")
        # Give development builds a directly addressable object target per
        # shell class.  A dddd edit can therefore be built with
        # ``--target generativeqc_aot_sm_120_dddd`` without compiling neighboring
        # generated classes.
        foreach(shell_class IN LISTS GENERATIVEQC_AOT_CLASS_NAMES)
          set(class_source
              "${GENERATIVEQC_AOT_GENERATED_DIRECTORY}/${profile_architecture}/generativeqc_generated_shell_sm${architecture}_${shell_class}.cu")
          set(class_target "generativeqc_aot_${profile_architecture}_${shell_class}")
          add_library(${class_target} OBJECT "${class_source}")
          target_include_directories(${class_target} PRIVATE
              "${CMAKE_CURRENT_SOURCE_DIR}/src"
              "${GENERATIVEQC_AOT_GENERATED_DIRECTORY}")
          target_compile_definitions(${class_target} PRIVATE GENERATIVEQC_HAS_CUDA=1)
          set_target_properties(${class_target} PROPERTIES
              CUDA_ARCHITECTURES
              "${_generativeqc_aot_compile_architecture_${architecture}}"
              CUDA_STANDARD 20
              CUDA_STANDARD_REQUIRED ON
              POSITION_INDEPENDENT_CODE ON)
          generativeqc_set_cuda_compile_pool(
              ${class_target} "${_generativeqc_aot_compile_pool}")
          if(GENERATIVEQC_CUDA_FAST_COMPILE)
            target_compile_options(${class_target} PRIVATE
              $<$<COMPILE_LANGUAGE:CUDA>:--Ofast-compile=max>)
          endif()
          if(NOT GENERATIVEQC_AOT_SPLIT_COMPILE_THREADS STREQUAL "1")
            target_compile_options(${class_target} PRIVATE
              $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CUDA_COMPILER_ID:NVIDIA>>:--split-compile=${GENERATIVEQC_AOT_SPLIT_COMPILE_THREADS}>)
          endif()
          target_sources(${target} PRIVATE $<TARGET_OBJECTS:${class_target}>)
        endforeach()
      else()
        add_library(generativeqc_aot_${profile_architecture} OBJECT ${profile_sources})
        target_include_directories(generativeqc_aot_${profile_architecture} PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src"
            "${GENERATIVEQC_AOT_GENERATED_DIRECTORY}")
        target_compile_definitions(generativeqc_aot_${profile_architecture}
                                   PRIVATE GENERATIVEQC_HAS_CUDA=1)
        set_target_properties(generativeqc_aot_${profile_architecture} PROPERTIES
            CUDA_ARCHITECTURES
            "${_generativeqc_aot_compile_architecture_${architecture}}"
            CUDA_STANDARD 20
            CUDA_STANDARD_REQUIRED ON
            POSITION_INDEPENDENT_CODE ON)
        generativeqc_set_cuda_compile_pool(
            generativeqc_aot_${profile_architecture} "${_generativeqc_aot_compile_pool}")
        if(GENERATIVEQC_CUDA_FAST_COMPILE)
          target_compile_options(generativeqc_aot_${profile_architecture} PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:--Ofast-compile=max>)
        endif()
        if(NOT GENERATIVEQC_AOT_SPLIT_COMPILE_THREADS STREQUAL "1")
          target_compile_options(generativeqc_aot_${profile_architecture} PRIVATE
            $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CUDA_COMPILER_ID:NVIDIA>>:--split-compile=${GENERATIVEQC_AOT_SPLIT_COMPILE_THREADS}>)
        endif()
        target_sources(${target} PRIVATE
            $<TARGET_OBJECTS:generativeqc_aot_${profile_architecture}>)
      endif()
    endforeach()
    target_sources(${target} PRIVATE "${GENERATIVEQC_AOT_GENERATED_REGISTRY_SOURCE}")
    target_include_directories(${target} PRIVATE
        "${GENERATIVEQC_AOT_GENERATED_DIRECTORY}")
  else()
    target_sources(${target} PRIVATE src/scf/aot_shell_registry_stub.cpp)
  endif()
  generativeqc_select_stationary_aot_profiles(_generativeqc_stationary_names)
  # Automatic forces execute only through the shared native owner. Do not
  # multiply that package by legacy Python s/p and unadmitted s/p/d DSOs.
  set(_generativeqc_legacy_stationary_names ${_generativeqc_stationary_names})
  list(FILTER _generativeqc_legacy_stationary_names EXCLUDE REGEX "^libxc_")
  # Native C++/CLI force bindings and Python-only stationary DSOs are
  # independent products. The monolithic CLI needs only the former.
  if(_generativeqc_stationary_names AND
     (GENERATIVEQC_ENABLE_NATIVE_STATIONARY_CUDA OR
      GENERATIVEQC_ENABLE_STATIONARY_FORCE_AOT))
    # Preserve hashed source/asset identity separately from generator imports.
    set(_generativeqc_stationary_contract_assets
      "src/dft/stationary_gradient_cuda.cuh"
      "src/dft/becke_scaled_policy.hpp"
      "src/dft/grid_task_view.cuh"
      "src/dft/xc_point.hpp"
      "src/dft/generated_point_ad.hpp"
      "src/dft/xc_point_mixed.hpp"
      "src/integrals/eri_geometry.hpp"
      "src/integrals/range_moments.hpp"
      "src/tensor/cuda_runtime.cuh"
      "src/runtime/bounded_workspace.hpp"
      "src/runtime/cuda_resources.cuh"
      "src/runtime/cuda_device_scope.hpp"
      "src/runtime/resource_cuda.cuh"
      "src/runtime/resource_ledger.hpp"
      "src/runtime/resource_usage.hpp"
      "src/runtime/residency_boundaries.hpp"
      "src/runtime/residency_observer.hpp"
      "src/tensor/cuda_error.hpp"
      "src/tensor/metrics.hpp"
      "src/runtime/allocation_measurement.hpp"
    )
    set(_generativeqc_stationary_contract_inputs)
    foreach(_input IN LISTS _generativeqc_identity_inputs)
      if(_input MATCHES "^python/generative(qc)?_compiler/(common|integral|xc|dft|method|tensor)/.*\\.(py|json)$" OR
         _input STREQUAL "python/generativeqc_compiler/__init__.py" OR
         _input STREQUAL "python/generativeqc_compiler/method/stationary_resources.py" OR
         _input IN_LIST _generativeqc_stationary_contract_assets)
        list(APPEND _generativeqc_stationary_contract_inputs "${CMAKE_CURRENT_SOURCE_DIR}/${_input}")
      endif()
    endforeach()
    set(GENERATIVEQC_STATIONARY_AOT_DIRECTORY
        "${CMAKE_CURRENT_BINARY_DIR}/generated/stationary_force")
    set(_generativeqc_stationary_source_cache_args)
    set(_generativeqc_stationary_source_cache_inputs)
    set(_generativeqc_stationary_primitive_cache_inputs)
    if(GENERATIVEQC_STATIONARY_AOT_SOURCE_CACHE)
      list(APPEND _generativeqc_stationary_source_cache_args
           --source-cache "${GENERATIVEQC_STATIONARY_AOT_SOURCE_CACHE}")
      # Hits can skip lowering imports, so their depfiles alone are incomplete.
      # Track each recipe's closure, without broadening ordinary uncached builds
      # or making integral source replay depend on unrelated method policies.
      set(_generativeqc_stationary_source_cache_inputs
          ${_generativeqc_stationary_contract_inputs})
      foreach(_input IN LISTS _generativeqc_stationary_contract_inputs)
        if(_input MATCHES "/python/generativeqc_compiler/(common|integral)/.*\\.(py|json)$" OR
           _input MATCHES "/python/generativeqc_compiler/__init__\\.py$" OR
           _input MATCHES "/src/integrals/(eri_geometry|range_moments)\\.hpp$")
          list(APPEND _generativeqc_stationary_primitive_cache_inputs "${_input}")
        endif()
      endforeach()
    endif()
    set(_generativeqc_stationary_architectures)
    foreach(_generativeqc_stationary_arch IN LISTS _generativeqc_cuda_compile_architectures)
      string(REGEX REPLACE "-(real|virtual)$" "" _generativeqc_stationary_arch
             "${_generativeqc_stationary_arch}")
      list(APPEND _generativeqc_stationary_architectures
           "sm_${_generativeqc_stationary_arch}")
    endforeach()
    list(REMOVE_DUPLICATES _generativeqc_stationary_architectures)
    set(_generativeqc_stationary_architecture_args)
    foreach(_generativeqc_stationary_arch IN LISTS _generativeqc_stationary_architectures)
      list(APPEND _generativeqc_stationary_architecture_args
           --architecture "${_generativeqc_stationary_arch}")
    endforeach()
    set(_generativeqc_stationary_compile_architecture_args)
    foreach(_generativeqc_stationary_arch IN LISTS _generativeqc_cuda_compile_architectures)
      list(APPEND _generativeqc_stationary_compile_architecture_args
           --compile-architecture "${_generativeqc_stationary_arch}")
    endforeach()
    # The small-domain fallback primitives are method/spin independent too.
    # Keep their dispatch unchanged, but compile the inventory only once.
    set(_generativeqc_stationary_sp_primitive_source
        "${GENERATIVEQC_STATIONARY_AOT_DIRECTORY}/generativeqc_stationary_sp_primitive.cu")
    generativeqc_register_generated_sources(
      NAME generativeqc_stationary_sp_primitives_codegen
      GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_stationary_force_aot.py"
      OUTPUTS "${_generativeqc_stationary_sp_primitive_source}"
      DEPENDS ${_generativeqc_stationary_primitive_cache_inputs}
      ARGS --output "${_generativeqc_stationary_sp_primitive_source}" --primitive-only
           ${_generativeqc_stationary_source_cache_args}
      COMMENT "Generating shared stationary CUDA s/p primitive inventory")
    add_library(generativeqc_stationary_sp_primitives OBJECT
                "${_generativeqc_stationary_sp_primitive_source}")
    add_dependencies(generativeqc_stationary_sp_primitives
                     generativeqc_stationary_sp_primitives_codegen)
    target_include_directories(generativeqc_stationary_sp_primitives PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_definitions(generativeqc_stationary_sp_primitives PRIVATE
        GENERATIVEQC_HAS_CUDA=1)
    target_compile_options(generativeqc_stationary_sp_primitives PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
    set_target_properties(generativeqc_stationary_sp_primitives PROPERTIES
        CUDA_ARCHITECTURES "${_generativeqc_cuda_compile_architectures}"
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        CUDA_SEPARABLE_COMPILATION ON
        POSITION_INDEPENDENT_CODE ON)
    generativeqc_set_cuda_compile_pool(
        generativeqc_stationary_sp_primitives "${_generativeqc_aot_compile_pool}")

    if(GENERATIVEQC_ENABLE_STATIONARY_FORCE_AOT AND _generativeqc_legacy_stationary_names)
    # The shared s/p/d inventory's 23 x 16 layout is part of the manifest
    # contract and is checked independently by the Python manifest writer.
    set(_generativeqc_stationary_spd_primitive_sources)
    set(_generativeqc_stationary_spd_primitive_args)
    foreach(_generativeqc_stationary_shard RANGE 0 22)
      set(_generativeqc_stationary_shard_source
          "${GENERATIVEQC_STATIONARY_AOT_DIRECTORY}/generativeqc_stationary_spd_primitive_${_generativeqc_stationary_shard}.cu")
      list(APPEND _generativeqc_stationary_spd_primitive_sources
           "${_generativeqc_stationary_shard_source}")
      list(APPEND _generativeqc_stationary_spd_primitive_args
           --primitive-source "${_generativeqc_stationary_shard_source}")
    endforeach()
    # Each manifest retains independent generated-source and ELF integrity checks.
    # Compute the expected primitive identities just once per build, without
    # loading or trusting the persistent semantic source cache.
    set(_generativeqc_stationary_expected_primitives
        "${GENERATIVEQC_STATIONARY_AOT_DIRECTORY}/expected_primitives.json")
    generativeqc_register_generated_sources(
      NAME generativeqc_stationary_expected_primitives_codegen
      GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/write_stationary_aot_reference.py"
      OUTPUTS "${_generativeqc_stationary_expected_primitives}"
      DEPENDS ${_generativeqc_stationary_contract_inputs}
      ARGS --output "${_generativeqc_stationary_expected_primitives}"
      COMMENT "Computing independent stationary CUDA primitive hashes once")
    # One command owns every shard: separate Python processes cannot reuse the
    # compiler's in-process inventory cache and would repeat all lowering work.
    generativeqc_register_generated_sources(
      NAME generativeqc_stationary_spd_primitives_codegen
      GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_stationary_force_aot.py"
      OUTPUTS ${_generativeqc_stationary_spd_primitive_sources}
      DEPENDS
        ${_generativeqc_stationary_primitive_cache_inputs}
        "${CMAKE_CURRENT_SOURCE_DIR}/src/dft/stationary_gradient_cuda.cuh"
      ARGS
        --output "${GENERATIVEQC_STATIONARY_AOT_DIRECTORY}"
        --component-domain spd
        --all-shards
        ${_generativeqc_stationary_source_cache_args}
      COMMENT "Generating stationary CUDA s/p/d primitive inventory")
    add_library(generativeqc_stationary_spd_primitives OBJECT
                ${_generativeqc_stationary_spd_primitive_sources})
    add_dependencies(generativeqc_stationary_spd_primitives
                     generativeqc_stationary_spd_primitives_codegen)
    target_include_directories(generativeqc_stationary_spd_primitives PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_definitions(generativeqc_stationary_spd_primitives PRIVATE
        GENERATIVEQC_HAS_CUDA=1)
    target_compile_options(generativeqc_stationary_spd_primitives PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
    set_target_properties(generativeqc_stationary_spd_primitives PROPERTIES
        CUDA_ARCHITECTURES "${_generativeqc_cuda_compile_architectures}"
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        CUDA_SEPARABLE_COMPILATION ON
        POSITION_INDEPENDENT_CODE ON)
    generativeqc_set_cuda_compile_pool(
        generativeqc_stationary_spd_primitives "${_generativeqc_aot_compile_pool}")

    endif()  # GENERATIVEQC_ENABLE_STATIONARY_FORCE_AOT: Python s/p/d consumers

    if(GENERATIVEQC_ENABLE_NATIVE_STATIONARY_CUDA)
    # Native composition uses the same scientific wrappers and shared primitive
    # objects, but isolates their profile-local symbols before static linking.
    # Availability does not promote any public force capability by itself.
    set(_generativeqc_native_stationary_profiles)
    set(_generativeqc_native_stationary_sources)
    execute_process(
      COMMAND "${Python3_EXECUTABLE}"
              "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_native_stationary_cuda.py"
              --list-profiles
      OUTPUT_VARIABLE _generativeqc_native_stationary_catalog
      OUTPUT_STRIP_TRAILING_WHITESPACE
      COMMAND_ERROR_IS_FATAL ANY)
    foreach(_native_profile IN LISTS _generativeqc_stationary_names)
      if(_native_profile IN_LIST _generativeqc_native_stationary_catalog AND
         GENERATIVEQC_CUDA_PROVIDER STREQUAL "nvidia" AND
         CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
        list(APPEND _generativeqc_native_stationary_profiles "${_native_profile}")
        if(GENERATIVEQC_CUDA_VARIATIONAL_R2SCAN AND _native_profile MATCHES "^r2scan_(rks|uks)$")
          list(APPEND _generativeqc_native_stationary_profiles "r2scan_rvv10_${CMAKE_MATCH_1}")
        endif()
      endif()
    endforeach()
    if(_generativeqc_native_stationary_profiles)
      set(_native_variational_args)
      if(GENERATIVEQC_CUDA_VARIATIONAL_R2SCAN)
        list(APPEND _native_variational_args --include-variational-r2scan)
      endif()
      if(GENERATIVEQC_ENABLE_M062X_STATIONARY_POINT)
        list(APPEND _native_variational_args --include-variational-split-hybrid M06-2X)
      endif()
      if(GENERATIVEQC_ENABLE_MN15_STATIONARY_POINT)
        list(APPEND _native_variational_args --include-variational-split-hybrid MN15)
      endif()
      execute_process(
        COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_native_stationary_cuda.py"
                --list-sources ${_native_variational_args} --profiles ${_generativeqc_native_stationary_profiles}
                --fused-profiles ${GENERATIVEQC_AUTOMATIC_FORCE_FUSED_PROFILES}
        OUTPUT_VARIABLE _native_package_sources
        OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
      foreach(_native_source IN LISTS _native_package_sources)
        list(APPEND _generativeqc_native_stationary_sources
             "${GENERATIVEQC_STATIONARY_AOT_DIRECTORY}/${_native_source}")
      endforeach()
      # One compiler process owns the complete selected MethodIR inventory.
      # This reuses Python-side graph lowering/caches instead of executing the
      # same import and independent source lowering once for every method.
      generativeqc_register_generated_sources(
        NAME generativeqc_native_stationary_codegen
        GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_native_stationary_cuda.py"
        OUTPUTS ${_generativeqc_native_stationary_sources}
        DEPENDS ${_generativeqc_stationary_contract_inputs}
                "${CMAKE_CURRENT_SOURCE_DIR}/src/dft/native_stationary_runtime.cuh"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/dft/native_stationary_shared_kernels.hpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/dft/native_stationary_shared_kernels.cu"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/dft/cuda_stationary_binding.hpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/dft/cuda_xc_point_value.hpp"
        ARGS --output-dir "${GENERATIVEQC_STATIONARY_AOT_DIRECTORY}" --all-profiles
             ${_generativeqc_stationary_source_cache_args}
             ${_native_variational_args}
             --profiles ${_generativeqc_native_stationary_profiles}
             --fused-profiles ${GENERATIVEQC_AUTOMATIC_FORCE_FUSED_PROFILES}
        COMMENT "Generating compiler-selected CUDA stationary force graphs")
      add_library(generativeqc_native_stationary STATIC
                  src/dft/native_stationary_shared_kernels.cu
                  ${_generativeqc_native_stationary_sources}
                  $<TARGET_OBJECTS:generativeqc_stationary_sp_primitives>)
      add_dependencies(generativeqc_native_stationary generativeqc_native_stationary_codegen
                       generativeqc_libxc_semilocal_cuda_codegen)
      target_include_directories(generativeqc_native_stationary PRIVATE
          "${CMAKE_CURRENT_SOURCE_DIR}/src"
          "${CMAKE_CURRENT_BINARY_DIR}/generated"
          "$<TARGET_PROPERTY:generativeqc_libxc_semilocal_cuda,INCLUDE_DIRECTORIES>")
      target_compile_definitions(generativeqc_native_stationary PRIVATE GENERATIVEQC_HAS_CUDA=1)
      target_compile_options(generativeqc_native_stationary PRIVATE
          $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>
          $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
      if(NOT GENERATIVEQC_AOT_SPLIT_COMPILE_THREADS STREQUAL "1")
        target_compile_options(generativeqc_native_stationary PRIVATE
          $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CUDA_COMPILER_ID:NVIDIA>>:--split-compile=${GENERATIVEQC_AOT_SPLIT_COMPILE_THREADS}>)
      endif()
      set_target_properties(generativeqc_native_stationary PROPERTIES
          CUDA_ARCHITECTURES "${_generativeqc_cuda_compile_architectures}"
          CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON
          CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON
          POSITION_INDEPENDENT_CODE ON)
      generativeqc_compress_cold_cuda_target(generativeqc_native_stationary)
      generativeqc_set_cuda_compile_pool(
          generativeqc_native_stationary "${_generativeqc_aot_compile_pool}")
      if(NOT GENERATIVEQC_PYTHON_WHEEL)
        target_link_libraries(generativeqc_native_stationary PRIVATE CUDA::cudart CUDA::cublas)
      endif()
      # This archive owns a complete device link, just like Direct and GFN2.
      # The final host consumer does not need its resolved relocatable inputs.
      generativeqc_cuda_host_archive(generativeqc_native_stationary
                                    _generativeqc_stationary_host_archive)
      target_link_libraries(${target} PRIVATE ${_generativeqc_stationary_host_archive})
      set(_native_registry "${GENERATIVEQC_STATIONARY_AOT_DIRECTORY}/native_registry.cpp")
      generativeqc_register_generated_sources(
        NAME generativeqc_native_stationary_registry_codegen
        GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_native_stationary_cuda.py"
        OUTPUTS "${_native_registry}"
        ARGS --output "${_native_registry}" ${_native_variational_args}
             --registry ${_generativeqc_native_stationary_profiles}
        COMMENT "Recording native stationary CUDA inventory")
      target_sources(${target} PRIVATE "${_native_registry}")
      add_dependencies(${target} generativeqc_native_stationary_registry_codegen)
    else()
      target_sources(${target} PRIVATE src/dft/cuda_stationary_binding_stub.cpp)
    endif()

    else()
      target_sources(${target} PRIVATE src/dft/cuda_stationary_binding_stub.cpp)
    endif()  # GENERATIVEQC_ENABLE_NATIVE_STATIONARY_CUDA

    if(GENERATIVEQC_ENABLE_STATIONARY_FORCE_AOT AND _generativeqc_legacy_stationary_names)
      # Device link each shared derivative inventory once. The Python-facing
      # wrappers retain their exact plan and use disjoint entry namespaces.
      set(_force_target generativeqc_stationary_force)
      set(_force_sources)
      set(_force_manifests)
      foreach(_domain IN ITEMS sp spd)
        if(_domain STREQUAL "spd")
          set(_suffix _spd)
          set(_primitive_sources ${_generativeqc_stationary_spd_primitive_sources})
          set(_primitive_args ${_generativeqc_stationary_spd_primitive_args})
        else()
          set(_suffix "")
          set(_primitive_sources "${_generativeqc_stationary_sp_primitive_source}")
          set(_primitive_args --primitive-source ${_primitive_sources})
        endif()
        foreach(_profile IN LISTS _generativeqc_legacy_stationary_names)
          set(_name "generativeqc_stationary_${_profile}${_suffix}")
          set(_source "${GENERATIVEQC_STATIONARY_AOT_DIRECTORY}/${_name}.cu")
          set(_manifest "${CMAKE_CURRENT_BINARY_DIR}/${_name}.json")
          list(APPEND _force_sources "${_source}")
          list(APPEND _force_manifests "${_manifest}")
          generativeqc_register_generated_sources(
            NAME "${_name}_codegen"
            GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_stationary_force_aot.py"
            OUTPUTS "${_source}"
            DEPENDS ${_generativeqc_stationary_contract_inputs}
            ARGS --output "${_source}" --profile "${_profile}" --iterations 3
                 --bundle-wrapper --component-domain "${_domain}"
                 ${_generativeqc_stationary_source_cache_args}
            COMMENT "Generating ${_name} CUDA bundle wrapper")
          generativeqc_register_generated_sources(
            OUTPUTS "${_manifest}"
            GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/write_stationary_aot_manifest.py"
            ARGS --library "$<TARGET_FILE:${_force_target}>"
                 --source "${_source}" ${_primitive_args}
                 --output "${_manifest}" --profile "${_profile}" --iterations 3
                 --bundle --component-domain "${_domain}"
                 --expected-primitives "${_generativeqc_stationary_expected_primitives}"
                 ${_generativeqc_stationary_architecture_args}
                 ${_generativeqc_stationary_compile_architecture_args}
            DEPENDS ${_force_target} "${_source}" ${_primitive_sources}
                    "${_generativeqc_stationary_expected_primitives}"
                    ${_generativeqc_stationary_contract_inputs}
            COMMENT "Recording ${_name} CUDA bundle identity")
        endforeach()
      endforeach()
      generativeqc_add_cuda_shared_library(${_force_target} _force_owner
        ${_force_sources}
        $<TARGET_OBJECTS:generativeqc_stationary_sp_primitives>
        $<TARGET_OBJECTS:generativeqc_stationary_spd_primitives>)
      foreach(_profile IN LISTS _generativeqc_legacy_stationary_names)
        add_dependencies(${_force_owner}
          generativeqc_stationary_${_profile}_codegen
          generativeqc_stationary_${_profile}_spd_codegen)
      endforeach()
      target_include_directories(${_force_owner} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
      target_compile_definitions(${_force_owner} PRIVATE GENERATIVEQC_HAS_CUDA=1)
      target_compile_options(${_force_owner} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
      if(NOT GENERATIVEQC_AOT_SPLIT_COMPILE_THREADS STREQUAL "1")
        target_compile_options(${_force_owner} PRIVATE
          $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CUDA_COMPILER_ID:NVIDIA>>:--split-compile=${GENERATIVEQC_AOT_SPLIT_COMPILE_THREADS}>)
      endif()
      set_target_properties(${_force_owner} PROPERTIES
        CUDA_ARCHITECTURES "${_generativeqc_cuda_compile_architectures}"
        CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON
        CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON
        POSITION_INDEPENDENT_CODE ON)
      generativeqc_set_cuda_compile_pool(${_force_owner} "${_generativeqc_aot_compile_pool}")
      generativeqc_compress_cold_cuda_target(${_force_owner})
      if(GENERATIVEQC_PYTHON_WHEEL)
        generativeqc_attach_cuda_implib(${_force_target})
        target_link_libraries(${_force_owner} PRIVATE generativeqc_cuda_wheel_imports)
      else()
        target_link_libraries(${_force_owner} PRIVATE CUDA::cudart CUDA::cublas)
      endif()
      add_custom_target(generativeqc_stationary_force_manifest ALL DEPENDS ${_force_manifests})
      # The manifests seal the post-link bytes, including the final RPATH.
      # An install(TARGETS) rule can rewrite them via scikit-build's --strip.
      set_target_properties(${_force_target} PROPERTIES BUILD_WITH_INSTALL_RPATH ON)
      if(WIN32)
        set(_force_install_directory "${CMAKE_INSTALL_BINDIR}")
      else()
        set(_force_install_directory "${CMAKE_INSTALL_LIBDIR}")
      endif()
      install(PROGRAMS "$<TARGET_FILE:${_force_target}>"
        DESTINATION "${_force_install_directory}" COMPONENT stationary-force)
      install(FILES ${_force_manifests}
        DESTINATION "${_force_install_directory}" COMPONENT stationary-force)
    endif()  # GENERATIVEQC_ENABLE_STATIONARY_FORCE_AOT: Python shared artifacts
  else()
    target_sources(${target} PRIVATE src/dft/cuda_stationary_binding_stub.cpp)
  endif()

  if(GENERATIVEQC_PYTHON_WHEEL)
    generativeqc_attach_cuda_implib(${target})
  else()
    target_link_libraries(${target} PRIVATE CUDA::cudart CUDA::cublas CUDA::cusolver)
  endif()
  target_compile_definitions(${target} PUBLIC GENERATIVEQC_HAS_CUDA=1)
  generativeqc_compress_cold_cuda_sources(
    ${GENERATIVEQC_DF_HIGH_L_SHELL_SOURCES}
    "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_rccsd_cuda.cu"
    "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_uccsd_cuda.cu"
    "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_lambda_cuda_part0.cu"
    "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_lambda_cuda_part1.cu"
    "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_lambda_cuda_part2.cu"
    "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_triples_response_cuda.cu"
    "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_cc_source_cuda.cu"
    "${CMAKE_CURRENT_BINARY_DIR}/generated/generated_df_occupied_triples_cuda.cu")
  set_target_properties(${target} PROPERTIES
    CUDA_SEPARABLE_COMPILATION ${GENERATIVEQC_CUDA_SEPARABLE_COMPILATION})
endmacro()
