cmake_minimum_required(VERSION 3.24)

project(GenerativeQC VERSION 0.1.0 LANGUAGES CXX)

find_package(Python3 COMPONENTS Interpreter QUIET)
find_package(Threads REQUIRED)
include(GNUInstallDirs)

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerativeQCGenerated.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerativeQCHessianAot.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerativeQCHostHessianAot.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerativeQCGeneratedSources.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerativeQCSources.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerativeQCCuda.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerativeQCCutensor.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerativeQCCutlass.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerativeQCCudaImplib.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerativeQCCpuLinalg.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerativeQCGfn2Runtime.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerativeQCTests.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerativeQCSourceIdentity.cmake")

option(GENERATIVEQC_ENABLE_CUDA "Build the CUDA runtime backend" ON)
set(GENERATIVEQC_CUDA_XC_MATRIX_TILE "16" CACHE STRING
    "Experimental compiler-owned CUDA XC matrix tile (8, 16, 32); qualified default is 16")
set_property(CACHE GENERATIVEQC_CUDA_XC_MATRIX_TILE PROPERTY STRINGS 8 16 32)
if(NOT GENERATIVEQC_CUDA_XC_MATRIX_TILE MATCHES "^(8|16|32)$")
  message(FATAL_ERROR "GENERATIVEQC_CUDA_XC_MATRIX_TILE must be 8, 16, or 32")
endif()
option(GENERATIVEQC_NATIVE_CROSS_SIZE_ARENA
       "Coalesce disjoint native FP64 scratch slots across symbolic capacities" ON)
set(_generativeqc_native_arena_args)
if(GENERATIVEQC_NATIVE_CROSS_SIZE_ARENA)
  list(APPEND _generativeqc_native_arena_args --cross-size-arena)
endif()
option(GENERATIVEQC_ENABLE_AUTOMATIC_XC_CUDA_AOT
       "Build experimental automatic semilocal CUDA E/vxc AOT plumbing" OFF)
set(_generativeqc_parameter_sharing_default OFF)
if(GENERATIVEQC_ENABLE_CUDA AND GENERATIVEQC_ENABLE_AUTOMATIC_XC_CUDA_AOT)
  set(_generativeqc_parameter_sharing_default ON)
endif()
option(GENERATIVEQC_SHARE_AUTOMATIC_XC_CUDA_PARAMETERS
       "Share compatible CUDA workers with immutable coefficients"
       ${_generativeqc_parameter_sharing_default})
set(GENERATIVEQC_AUTOMATIC_XC_CUDA_PARAMETER_POLICY "discover" CACHE STRING
    "XC parameter sharing policy: discover compatible workers or retain legacy qualified groups")
set_property(CACHE GENERATIVEQC_AUTOMATIC_XC_CUDA_PARAMETER_POLICY PROPERTY STRINGS qualified discover)
if(NOT GENERATIVEQC_AUTOMATIC_XC_CUDA_PARAMETER_POLICY MATCHES "^(qualified|discover)$")
  message(FATAL_ERROR "Automatic CUDA XC parameter policy must be qualified or discover")
endif()
if(GENERATIVEQC_SHARE_AUTOMATIC_XC_CUDA_PARAMETERS AND
   (NOT GENERATIVEQC_ENABLE_AUTOMATIC_XC_CUDA_AOT OR NOT GENERATIVEQC_ENABLE_CUDA))
  message(FATAL_ERROR
    "GENERATIVEQC_SHARE_AUTOMATIC_XC_CUDA_PARAMETERS requires CUDA and automatic CUDA AOT")
endif()
set(GENERATIVEQC_AUTOMATIC_XC_CUDA_FUNCTIONALS "" CACHE STRING
    "Semicolon-separated automatic CUDA AOT registrations; empty selects the opt-in full catalog")
if(NOT GENERATIVEQC_AUTOMATIC_XC_CUDA_FUNCTIONALS STREQUAL "" AND
   (NOT GENERATIVEQC_ENABLE_AUTOMATIC_XC_CUDA_AOT OR NOT GENERATIVEQC_ENABLE_CUDA))
  message(FATAL_ERROR
    "GENERATIVEQC_AUTOMATIC_XC_CUDA_FUNCTIONALS requires CUDA and automatic CUDA AOT")
endif()
option(GENERATIVEQC_CUDA_AO_RADIAL_REUSE
       "Reuse compiler-owned AO radial and axis work for 4/10 jets" ON)
option(GENERATIVEQC_ENABLE_CUTENSOR "Link the optional native cuTENSOR provider" OFF)
option(GENERATIVEQC_ENABLE_CUBLASLT "Link the optional prepared cuBLASLt provider" OFF)
option(GENERATIVEQC_ENABLE_CUTLASS "Enable the optional CUTLASS AOT provider headers" OFF)
set(GENERATIVEQC_CUTENSOR_ROOT "" CACHE PATH "Root of an external cuTENSOR installation")
set(GENERATIVEQC_CUTLASS_ROOT "" CACHE PATH "Root of an external CUTLASS 3.9.2 source tree")
option(GENERATIVEQC_ENABLE_AOT_SHELLS
       "Build generated shell kernels in addition to the generic CUDA path" ON)
option(GENERATIVEQC_ENABLE_STATIONARY_FORCE_AOT
       "Build Python-consumer stationary CUDA force shared artifacts" ON)
option(GENERATIVEQC_ENABLE_NATIVE_STATIONARY_CUDA
       "Link graph-qualified native CUDA stationary force profiles into the C++ core"
       ${GENERATIVEQC_ENABLE_STATIONARY_FORCE_AOT})
option(GENERATIVEQC_ENABLE_HESSIAN_AOT_LEAVES
       "Build opt-in native compiler-AD Hessians with full f/g closure by default" OFF)
option(GENERATIVEQC_ENABLE_M062X_STATIONARY_POINT
       "Enable the development energy-derived M06-2X CUDA molecular model" OFF)
option(GENERATIVEQC_ENABLE_MN15_STATIONARY_POINT
       "Enable the development energy-derived MN15 CUDA molecular model" OFF)
set(GENERATIVEQC_HESSIAN_AOT_INVENTORY
    "" CACHE FILEPATH
    "Optional explicit Hessian AOT inventory; empty selects complete factorized orbital-f/auxiliary-g closure")
option(GENERATIVEQC_ENABLE_HOST_HESSIAN_AOT_LEAVES
       "Build CPU scalar AD leaves only, not a complete native Hessian endpoint" OFF)
option(GENERATIVEQC_ENABLE_HOST_KS_RESPONSE
       "Build native CPU fixed-geometry KS response, not a complete Hessian endpoint" OFF)
set(GENERATIVEQC_HOST_HESSIAN_AOT_INVENTORY
    "${CMAKE_CURRENT_SOURCE_DIR}/manifests/host_hessian_aot_catalog.json" CACHE FILEPATH
    "Explicit build-time physical-method inventory for CPU Hessian scalar leaves")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerativeQCStationaryProfiles.cmake")
option(GENERATIVEQC_ENABLE_STATIONARY_CPU_FORCE_AOT
       "Build packaged stationary CPU first-derivative artifacts" ON)
option(GENERATIVEQC_ENABLE_HOST_KS_HESSIAN
       "Link native CPU stationary full-range GGA-hybrid Hessian execution"
       ${GENERATIVEQC_ENABLE_STATIONARY_CPU_FORCE_AOT})
if(GENERATIVEQC_ENABLE_HOST_KS_HESSIAN)
  set(GENERATIVEQC_ENABLE_HOST_HESSIAN_AOT_LEAVES ON)
  set(GENERATIVEQC_ENABLE_HOST_KS_RESPONSE ON)
endif()
option(GENERATIVEQC_BUILD_TESTS "Build native tests" ON)
option(GENERATIVEQC_BUILD_CLI "Build the Python-free native command-line executable" ON)
option(GENERATIVEQC_BUILD_WEB "Build the single-threaded Emscripten browser demo" OFF)
option(GENERATIVEQC_MONOLITHIC_CLI
       "Link the native CLI to the static GenerativeQC core (external providers remain dynamic)" OFF)
option(GENERATIVEQC_PYTHON_WHEEL
       "Install one unversioned shared library for a Python wheel" OFF)
if(GENERATIVEQC_BUILD_WEB)
  if(NOT EMSCRIPTEN OR GENERATIVEQC_ENABLE_CUDA OR GENERATIVEQC_BUILD_CLI OR
     GENERATIVEQC_BUILD_TESTS OR GENERATIVEQC_PYTHON_WHEEL OR GENERATIVEQC_MONOLITHIC_CLI)
    message(FATAL_ERROR "The web demo requires Emscripten and a CPU-only, non-CLI build without native tests or Python wheels")
  endif()
  # The public ABI turns native C++ exceptions into status codes, including in WASM.
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-fexceptions>")
endif()
option(GENERATIVEQC_BUNDLE_XTB_OPENBLAS
       "Bundle the reviewed private LP64 OpenBLAS provider for GFN2 wheels"
       ${GENERATIVEQC_PYTHON_WHEEL})
option(GENERATIVEQC_CUDA_SEPARABLE_COMPILATION
       "Enable CUDA relocatable device code and the device-link stage" OFF)
option(GENERATIVEQC_CUDA_DIRECT_DEVICE_LINK
       "Share native direct numerical code through a bounded NVIDIA device link" ON)
option(GENERATIVEQC_PRUNE_CUDA_ARCHIVES
       "Prune resolved CUDA link inputs from private host-link archive copies" ON)
option(GENERATIVEQC_COMPRESS_CUDA_FATBINS
       "Compress NVIDIA device images (smaller files, additional first-load work)" OFF)
option(GENERATIVEQC_CUDA_FAST_COMPILE
       "Use compiler-oriented CUDA options (never for release measurements)" OFF)
option(GENERATIVEQC_ENABLE_CXX_PCH
       "Precompile stable standard-library headers for host C++ compilation" OFF)
set(GENERATIVEQC_COMPILER_CACHE "auto" CACHE STRING
    "Compiler cache launcher: auto, off, or an executable name/path")
set(GENERATIVEQC_CUDA_ARCHITECTURES "" CACHE STRING
    "CUDA architectures shipped by GenerativeQC; defaults to CMAKE_CUDA_ARCHITECTURES")
set(GENERATIVEQC_CUDA_COMPILE_ARCHITECTURES "" CACHE STRING
    "NVCC architecture values, retaining 120-real/120-virtual intent")
set(GENERATIVEQC_CUDA_COMPILE_JOBS "" CACHE STRING
    "Optional native CUDA compiler job limit; empty follows the build tool parallelism")
set(GENERATIVEQC_AOT_COMPILE_JOBS "" CACHE STRING
    "Optional independent generated-AOT CUDA job limit; empty follows native CUDA scheduling")
set(GENERATIVEQC_STATIONARY_AOT_SOURCE_CACHE "" CACHE PATH
    "Optional shared target-independent stationary source cache across AOT build directories")
set(GENERATIVEQC_AOT_SPLIT_COMPILE_THREADS "1" CACHE STRING
    "NVCC split-compile threads for generated AOT kernels; 1 preserves production code generation")
set(GENERATIVEQC_CUDA_SPLIT_COMPILE_THREADS "1" CACHE STRING
    "NVCC split-compile threads for native direct kernels; 1 preserves production code generation")
set(GENERATIVEQC_CUDA_PROVIDER "nvidia" CACHE STRING
    "CUDA execution provider identity: nvidia or cumetal")
set_property(CACHE GENERATIVEQC_CUDA_PROVIDER PROPERTY STRINGS nvidia cumetal)
set(GENERATIVEQC_AOT_PROFILE "auto" CACHE STRING
    "AOT profile for every target: auto (tuned then portable), explicit portable, sm_XX, or a named profile")
set(GENERATIVEQC_AOT_SHELL_MANIFEST
    "${CMAKE_CURRENT_SOURCE_DIR}/python/generativeqc_compiler/integral/production_shell_classes.json"
    CACHE FILEPATH "Accepted generated shell classes for production CUDA")
set(GENERATIVEQC_AOT_PROFILES "" CACHE STRING
    "Optional explicit list of AOT profiles, independent of architecture order")
set(GENERATIVEQC_AOT_SHARDS "8" CACHE STRING
    "Number of independently compiled CUDA shards per AOT architecture")
set(GENERATIVEQC_AOT_UNIT_MODE "stable-shards" CACHE STRING
    "Generated source layout: stable-shards (release) or class (development)")
set_property(CACHE GENERATIVEQC_AOT_UNIT_MODE PROPERTY STRINGS stable-shards class)

# Repeated CUDA experiments frequently return to byte-identical source after an
# A/B test or branch switch.  Reuse those expensive objects automatically when
# a supported cache is installed, while preserving explicit user launchers.
unset(_generativeqc_compiler_cache)
if(GENERATIVEQC_COMPILER_CACHE STREQUAL "auto")
  find_program(_generativeqc_compiler_cache NAMES sccache ccache NO_CACHE)
elseif(NOT GENERATIVEQC_COMPILER_CACHE STREQUAL "off"
       AND NOT GENERATIVEQC_COMPILER_CACHE STREQUAL "none"
       AND NOT GENERATIVEQC_COMPILER_CACHE STREQUAL "")
  if(IS_ABSOLUTE "${GENERATIVEQC_COMPILER_CACHE}")
    if(NOT EXISTS "${GENERATIVEQC_COMPILER_CACHE}")
      message(FATAL_ERROR
              "GENERATIVEQC_COMPILER_CACHE does not exist: ${GENERATIVEQC_COMPILER_CACHE}")
    endif()
    set(_generativeqc_compiler_cache "${GENERATIVEQC_COMPILER_CACHE}")
  else()
    find_program(_generativeqc_compiler_cache
                 NAMES "${GENERATIVEQC_COMPILER_CACHE}" NO_CACHE)
    if(NOT _generativeqc_compiler_cache)
      message(FATAL_ERROR
              "Compiler cache executable not found: ${GENERATIVEQC_COMPILER_CACHE}")
    endif()
  endif()
endif()
set(GENERATIVEQC_RESOLVED_COMPILER_CACHE
    "${_generativeqc_compiler_cache}" CACHE FILEPATH
    "Compiler cache executable selected by GenerativeQC" FORCE)
mark_as_advanced(GENERATIVEQC_RESOLVED_COMPILER_CACHE)
set(GENERATIVEQC_RESOLVED_CUDA_HOST_COMPILER "" CACHE FILEPATH
    "CUDA host compiler selected by CMake" FORCE)
mark_as_advanced(GENERATIVEQC_RESOLVED_CUDA_HOST_COMPILER)
if(_generativeqc_compiler_cache)
  get_filename_component(_generativeqc_compiler_cache_name
                         "${_generativeqc_compiler_cache}" NAME)
  set(_generativeqc_compiler_cache_launcher "${_generativeqc_compiler_cache}")
  if(_generativeqc_compiler_cache_name STREQUAL "ccache")
    # Generated CUDA/AOT sources live below the build tree. Without a stable
    # base directory, their absolute paths make byte-identical objects miss
    # when the same source is rebuilt in another worktree or build directory.
    set(_generativeqc_compiler_cache_launcher
        "${CMAKE_COMMAND};-E;env;CCACHE_BASEDIR=${CMAKE_BINARY_DIR};${_generativeqc_compiler_cache}")
  endif()
  if(NOT CMAKE_CXX_COMPILER_LAUNCHER)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${_generativeqc_compiler_cache_launcher}")
  endif()
  if(NOT CMAKE_CUDA_COMPILER_LAUNCHER)
    set(CMAKE_CUDA_COMPILER_LAUNCHER "${_generativeqc_compiler_cache_launcher}")
    set(_generativeqc_cuda_compiler_launcher_managed ON)
  else()
    set(_generativeqc_cuda_compiler_launcher_managed OFF)
  endif()
  set(GENERATIVEQC_CUDA_COMPILER_LAUNCHER_MANAGED
      "${_generativeqc_cuda_compiler_launcher_managed}" CACHE BOOL
      "Whether GenerativeQC selected the CUDA compiler launcher" FORCE)
  set(GENERATIVEQC_EFFECTIVE_CUDA_COMPILER_LAUNCHER
      "${CMAKE_CUDA_COMPILER_LAUNCHER}" CACHE STRING
      "Effective CUDA compiler launcher recorded by GenerativeQC" FORCE)
  message(STATUS "GenerativeQC compiler cache: ${_generativeqc_compiler_cache}")
endif()

if(NOT Python3_Interpreter_FOUND)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
endif()

if(NOT GENERATIVEQC_CUDA_SPLIT_COMPILE_THREADS MATCHES "^[0-9]+$")
  message(FATAL_ERROR
          "GENERATIVEQC_CUDA_SPLIT_COMPILE_THREADS must be a non-negative integer")
endif()
if(NOT GENERATIVEQC_AOT_SHARDS MATCHES "^[1-9][0-9]*$")
  message(FATAL_ERROR "GENERATIVEQC_AOT_SHARDS must be a positive integer")
endif()
if(NOT GENERATIVEQC_CUDA_COMPILE_JOBS STREQUAL ""
   AND NOT GENERATIVEQC_CUDA_COMPILE_JOBS MATCHES "^[1-9][0-9]*$")
  message(FATAL_ERROR
          "GENERATIVEQC_CUDA_COMPILE_JOBS must be empty or a positive integer")
endif()
if(NOT GENERATIVEQC_AOT_COMPILE_JOBS STREQUAL ""
   AND NOT GENERATIVEQC_AOT_COMPILE_JOBS MATCHES "^[1-9][0-9]*$")
  message(FATAL_ERROR
          "GENERATIVEQC_AOT_COMPILE_JOBS must be empty or a positive integer")
endif()
if(NOT GENERATIVEQC_AOT_SPLIT_COMPILE_THREADS MATCHES "^[1-9][0-9]*$")
  message(FATAL_ERROR
          "GENERATIVEQC_AOT_SPLIT_COMPILE_THREADS must be a positive integer")
endif()
if(NOT GENERATIVEQC_CUDA_PROVIDER STREQUAL "nvidia"
   AND NOT GENERATIVEQC_CUDA_PROVIDER STREQUAL "cumetal")
  message(FATAL_ERROR "GENERATIVEQC_CUDA_PROVIDER must be nvidia or cumetal")
endif()
if(NOT GENERATIVEQC_AOT_UNIT_MODE STREQUAL "stable-shards"
   AND NOT GENERATIVEQC_AOT_UNIT_MODE STREQUAL "class")
  message(FATAL_ERROR "GENERATIVEQC_AOT_UNIT_MODE must be stable-shards or class")
endif()
math(EXPR GENERATIVEQC_AOT_LAST_SHARD "${GENERATIVEQC_AOT_SHARDS} - 1")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(GENERATIVEQC_ENABLE_CUDA)
  # Resolve only caller-supplied target sources before CUDA language enablement.
  # CMake may otherwise initialize CMAKE_CUDA_ARCHITECTURES from NVCC's legacy
  # compiler default, which must not become an implicit GenerativeQC target.
  set(_generativeqc_cuda_requested_architectures "")
  if(GENERATIVEQC_CUDA_COMPILE_ARCHITECTURES)
    set(_generativeqc_cuda_requested_architectures
        ${GENERATIVEQC_CUDA_COMPILE_ARCHITECTURES})
  elseif(GENERATIVEQC_CUDA_ARCHITECTURES)
    set(_generativeqc_cuda_requested_architectures ${GENERATIVEQC_CUDA_ARCHITECTURES})
  elseif(DEFINED CMAKE_CUDA_ARCHITECTURES AND CMAKE_CUDA_ARCHITECTURES)
    set(_generativeqc_cuda_requested_architectures ${CMAKE_CUDA_ARCHITECTURES})
  elseif(DEFINED ENV{CUDAARCHS} AND NOT "$ENV{CUDAARCHS}" STREQUAL "")
    set(_generativeqc_cuda_requested_architectures "$ENV{CUDAARCHS}")
  endif()

  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    if(NOT _generativeqc_cuda_requested_architectures)
      message(FATAL_ERROR
        "CUDA target architecture is required; set GENERATIVEQC_CUDA_ARCHITECTURES, "
        "CMAKE_CUDA_ARCHITECTURES, GENERATIVEQC_CUDA_COMPILE_ARCHITECTURES, or CUDAARCHS")
    endif()
    set(CMAKE_CUDA_ARCHITECTURES ${_generativeqc_cuda_requested_architectures})
    enable_language(CUDA)
    set(GENERATIVEQC_RESOLVED_CUDA_HOST_COMPILER
        "${CMAKE_CUDA_HOST_COMPILER}" CACHE FILEPATH
        "CUDA host compiler selected by CMake" FORCE)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerativeQCCudaCompression.cmake")
    generativeqc_configure_cuda_compression()
    # Preserve NVCC's real/virtual suffixes for compilation. A separate
    # numeric profile identity is derived below for manifest and cache paths.
    set(_generativeqc_cuda_compile_architectures ${CMAKE_CUDA_ARCHITECTURES})
    set(_generativeqc_cuda_compile_pool "")
    set(_generativeqc_aot_compile_pool "")
    set(_generativeqc_cuda_job_pools "")
    if(NOT GENERATIVEQC_CUDA_COMPILE_JOBS STREQUAL "")
      set(_generativeqc_cuda_compile_pool generativeqc_cuda_compile)
      set(_generativeqc_aot_compile_pool generativeqc_cuda_compile)
      list(APPEND _generativeqc_cuda_job_pools
           generativeqc_cuda_compile=${GENERATIVEQC_CUDA_COMPILE_JOBS})
    endif()
    if(NOT GENERATIVEQC_AOT_COMPILE_JOBS STREQUAL "")
      list(APPEND _generativeqc_cuda_job_pools
           generativeqc_aot_compile=${GENERATIVEQC_AOT_COMPILE_JOBS})
      set(_generativeqc_aot_compile_pool generativeqc_aot_compile)
    endif()
    if(_generativeqc_cuda_job_pools)
      set_property(GLOBAL PROPERTY JOB_POOLS ${_generativeqc_cuda_job_pools})
    endif()
    # XsyevBatched is the capture-safe production eigensolver for realistic
    # AO buckets and is available in the supported CUDA 12.9 toolkit. Native
    # SDK builds link the toolkit providers normally. Python wheels instead
    # need only compiler-owned headers: hidden Implib.so trampolines resolve
    # the provider SONAMEs lazily at runtime.
    if(GENERATIVEQC_PYTHON_WHEEL)
      if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.9)
        message(FATAL_ERROR "GenerativeQC CUDA wheels require CUDA 12.9 or newer")
      endif()
      set(CMAKE_CUDA_RUNTIME_LIBRARY None)
      enable_language(C ASM)
      set(GENERATIVEQC_CUDA_TOOLKIT_INCLUDE_DIRS ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
      foreach(_generativeqc_cuda_header IN ITEMS cuda_runtime_api.h library_types.h)
        set(_generativeqc_cuda_header_found OFF)
        foreach(_generativeqc_cuda_include IN LISTS GENERATIVEQC_CUDA_TOOLKIT_INCLUDE_DIRS)
          if(EXISTS "${_generativeqc_cuda_include}/${_generativeqc_cuda_header}")
            set(_generativeqc_cuda_header_found ON)
            break()
          endif()
        endforeach()
        if(NOT _generativeqc_cuda_header_found)
          message(FATAL_ERROR "CUDA compiler include set lacks ${_generativeqc_cuda_header}")
        endif()
      endforeach()
    else()
      if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT GENERATIVEQC_CUDA_PROVIDER STREQUAL "cumetal")
        # Native GFN2 resolves its driver metadata calls lazily as well. Enable
        # import-source languages here, not inside a function-local scope.
        enable_language(C ASM)
      endif()
      find_package(CUDAToolkit 12.9 REQUIRED)
      set(GENERATIVEQC_CUDA_TOOLKIT_INCLUDE_DIRS ${CUDAToolkit_INCLUDE_DIRS})
    endif()
  else()
    message(WARNING "CUDA compiler not found; building the CPU reference backend only")
    set(GENERATIVEQC_ENABLE_CUDA OFF)
  endif()
endif()

if(GENERATIVEQC_ENABLE_HESSIAN_AOT_LEAVES AND NOT GENERATIVEQC_ENABLE_CUDA)
  message(FATAL_ERROR "Hessian AOT leaves require CUDA")
endif()
set(GENERATIVEQC_CUDA_VARIATIONAL_R2SCAN OFF)
if(GENERATIVEQC_ENABLE_CUDA AND GENERATIVEQC_ENABLE_NATIVE_STATIONARY_CUDA AND
   GENERATIVEQC_CUDA_PROVIDER STREQUAL "nvidia" AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
  set(GENERATIVEQC_CUDA_VARIATIONAL_R2SCAN ON)
endif()
configure_file(src/dft/r2scan_cuda_domain.hpp.in generated/r2scan_cuda_domain.hpp @ONLY)
if((GENERATIVEQC_ENABLE_M062X_STATIONARY_POINT OR GENERATIVEQC_ENABLE_MN15_STATIONARY_POINT) AND
   (NOT GENERATIVEQC_CUDA_VARIATIONAL_R2SCAN OR NOT GENERATIVEQC_ENABLE_HESSIAN_AOT_LEAVES))
  message(FATAL_ERROR "The variational split hybrids require NVIDIA CUDA with native force and Hessian AOT")
endif()
configure_file(src/dft/split_hybrid_cuda_domain.hpp.in generated/dft/split_hybrid_cuda_domain.hpp @ONLY)

if(NOT GENERATIVEQC_AUTOMATIC_XC_CUDA_FUNCTIONALS STREQUAL "" AND
   NOT GENERATIVEQC_ENABLE_CUDA)
  message(FATAL_ERROR
    "The selected automatic CUDA AOT package cannot use the CPU-only compiler fallback")
endif()
if(GENERATIVEQC_SHARE_AUTOMATIC_XC_CUDA_PARAMETERS AND NOT GENERATIVEQC_ENABLE_CUDA)
  message(FATAL_ERROR
    "Automatic CUDA parameter sharing cannot use the CPU-only compiler fallback")
endif()

# Scoped GenerativeQC-owned GFN2 CPU runtime is registered below.
# The default SDK/wheel keeps its ABI-compatible shared core. Distribution-only
# builds can instead link the same C++/CUDA core into the native CLI, avoiding a
# second GenerativeQC runtime DSO. CUDA toolkit, driver and system providers
# are intentionally not presented as a fully static Linux executable.
if(GENERATIVEQC_BUILD_WEB)
  add_library(generativeqc STATIC)
elseif(GENERATIVEQC_MONOLITHIC_CLI)
  if(NOT GENERATIVEQC_BUILD_CLI OR GENERATIVEQC_PYTHON_WHEEL)
    message(FATAL_ERROR
      "GENERATIVEQC_MONOLITHIC_CLI requires the native CLI and is not a wheel build")
  endif()
  add_library(generativeqc STATIC)
else()
  add_library(generativeqc SHARED)
endif()
target_link_libraries(generativeqc PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
generativeqc_configure_cutensor(generativeqc)
generativeqc_configure_cutlass(generativeqc)
if(GENERATIVEQC_ENABLE_CUBLASLT)
  if(NOT GENERATIVEQC_ENABLE_CUDA OR NOT GENERATIVEQC_CUDA_PROVIDER STREQUAL "nvidia"
     OR NOT TARGET CUDA::cublasLt)
    message(FATAL_ERROR "The optional cuBLASLt provider requires the NVIDIA CUDA toolkit")
  endif()
  add_library(generativeqc_cublaslt INTERFACE)
  target_compile_definitions(generativeqc_cublaslt INTERFACE GENERATIVEQC_HAS_CUBLASLT=1)
  target_link_libraries(generativeqc_cublaslt INTERFACE CUDA::cublasLt)
  # Keep internal header layouts/macros consistent in library and native tests.
  target_link_libraries(generativeqc PUBLIC generativeqc_cublaslt)
endif()
generativeqc_configure_cpu_linalg(generativeqc)
generativeqc_configure_private_cpu_linalg(generativeqc)
generativeqc_add_gfn2_runtime(generativeqc)
generativeqc_add_component_sources(generativeqc)
generativeqc_register_host_generated_sources(generativeqc)

# Keep prerequisite scalar leaves separate from complete-endpoint admission.
# They do not change CLI capability macros or link a Python response owner.
if(GENERATIVEQC_ENABLE_HOST_HESSIAN_AOT_LEAVES)
  generativeqc_add_host_hessian_aot(generativeqc_host_hessian_aot
    "${GENERATIVEQC_HOST_HESSIAN_AOT_INVENTORY}")
endif()
if(GENERATIVEQC_ENABLE_HOST_KS_RESPONSE)
  if(GENERATIVEQC_ENABLE_HOST_KS_HESSIAN)
    generativeqc_add_host_ks_response(generativeqc_host_ks_response
      generativeqc_host_hessian_aot generativeqc LINK_INTO_CORE)
  else()
    generativeqc_add_host_ks_response(generativeqc_host_ks_response
      generativeqc_host_hessian_aot generativeqc)
  endif()
endif()

# A local tuned library may replace this build only when its scientific source
# and generator are identical. Paths and Git metadata are deliberately excluded
# so the same installed build can be reused across homogeneous cluster nodes.
#
# Keep inventory discovery at configure time so additions/removals regenerate
# the build graph, but hash file contents only when the generated identity
# header is actually out of date. Ordinary source edits therefore do not force
# a CMake reconfigure before compilation can resume.
generativeqc_collect_source_identity_inputs(_generativeqc_identity_inputs)
# A removed dependency cannot make the remaining inputs newer than the header.
# Persist membership separately so deletions, renames and backdated additions
# invalidate identity too. file(GENERATE) preserves mtime when the list is unchanged.
set(_generativeqc_identity_inventory
    "${CMAKE_CURRENT_BINARY_DIR}/generated/build_identity_inputs.txt")
file(GENERATE OUTPUT "${_generativeqc_identity_inventory}"
     CONTENT "${_generativeqc_identity_inputs}\n")
set(_generativeqc_identity_dependencies)
foreach(_generativeqc_identity_path IN LISTS _generativeqc_identity_inputs)
  list(APPEND _generativeqc_identity_dependencies
       "${CMAKE_CURRENT_SOURCE_DIR}/${_generativeqc_identity_path}")
endforeach()
set(GENERATIVEQC_TUNING_RELEASE_BUILD OFF)
if(CMAKE_BUILD_TYPE STREQUAL "Release")
  set(GENERATIVEQC_TUNING_RELEASE_BUILD ON)
endif()
set(GENERATIVEQC_BUILD_IDENTITY_HEADER
    "${CMAKE_CURRENT_BINARY_DIR}/generated/build_identity.hpp")
generativeqc_register_generated_sources(
  NAME generativeqc_build_identity_codegen
  TARGET generativeqc
  GENERATOR "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_build_identity.py"
  OUTPUTS "${GENERATIVEQC_BUILD_IDENTITY_HEADER}"
  DEPENDS
    "${_generativeqc_identity_inventory}"
    ${_generativeqc_identity_dependencies}
    "${CMAKE_CURRENT_SOURCE_DIR}/src/api/build_identity.hpp.in"
  ARGS
    --source-root "${CMAKE_CURRENT_SOURCE_DIR}"
    --manifest "${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerativeQCSourceIdentity.json"
    --template "${CMAKE_CURRENT_SOURCE_DIR}/src/api/build_identity.hpp.in"
    --output "${GENERATIVEQC_BUILD_IDENTITY_HEADER}"
    --cuda-fast-compile "${GENERATIVEQC_CUDA_FAST_COMPILE}"
    --release-build "${GENERATIVEQC_TUNING_RELEASE_BUILD}"
  COMMENT "Generating GenerativeQC build identity")
target_include_directories(generativeqc PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")

target_include_directories(generativeqc
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(GENERATIVEQC_ENABLE_CXX_PCH)
  target_precompile_headers(generativeqc PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:${CMAKE_CURRENT_SOURCE_DIR}/src/pch.hpp>")
endif()

target_compile_definitions(generativeqc PRIVATE GENERATIVEQC_BUILDING_LIBRARY=1)
if(GENERATIVEQC_CUDA_PROVIDER STREQUAL "cumetal")
  target_compile_definitions(generativeqc PRIVATE GENERATIVEQC_CUDA_PROVIDER_CUMETAL=1)
else()
  target_compile_definitions(generativeqc PRIVATE GENERATIVEQC_CUDA_PROVIDER_CUMETAL=0)
endif()
target_compile_options(generativeqc PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>)

if(GENERATIVEQC_ENABLE_CUDA)
  # A single real architecture may use that architecture's measured host-side
  # candidate schedule. Fat binaries and virtual/PTX-only targets keep host
  # scheduling portable: their active runtime device is not a compile-time
  # property of shared host code and may differ from the PTX target.
  list(LENGTH _generativeqc_cuda_compile_architectures _generativeqc_cuda_architecture_count)
  if(_generativeqc_cuda_architecture_count EQUAL 1)
    list(GET _generativeqc_cuda_compile_architectures 0 _generativeqc_cuda_profile_architecture)
    if(NOT _generativeqc_cuda_profile_architecture MATCHES "-virtual$")
      string(REGEX REPLACE "-real$" "" _generativeqc_cuda_profile_architecture
             "${_generativeqc_cuda_profile_architecture}")
      target_compile_definitions(
        generativeqc PRIVATE GENERATIVEQC_CUDA_PROFILE_ARCHITECTURE=${_generativeqc_cuda_profile_architecture})
    endif()
  endif()
  generativeqc_register_cuda_generated_sources(generativeqc)
  generativeqc_configure_cuda_backend(generativeqc)
else()
  target_compile_definitions(generativeqc PUBLIC GENERATIVEQC_HAS_CUDA=0)
endif()

# Keep the public library/CLI/wheel artifact unchanged while isolating CPU-only
# solver and basis objects behind their own incremental compile boundaries.
generativeqc_add_cpu_component_object_targets(generativeqc)
if(GENERATIVEQC_ENABLE_HOST_KS_HESSIAN)
  # Only the core-owned integral objects link with the host first-order jet.
  # Standalone targets that compile the same source keep the force-only leaf.
  target_compile_definitions(generativeqc_host_integrals PRIVATE
    GENERATIVEQC_LINKED_HOST_ERI_FIRST=1)
endif()

if(GENERATIVEQC_BUILD_WEB)
  add_subdirectory(examples/web)
endif()

set_target_properties(generativeqc PROPERTIES OUTPUT_NAME generativeqc)
if(NOT GENERATIVEQC_PYTHON_WHEEL)
  # Native SDK installs retain the normal SONAME chain. Wheel archives often
  # dereference those symlinks and would otherwise store the large CUDA shared
  # object multiple times, so Python wheels install one unversioned library.
  set_target_properties(generativeqc PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
  )
endif()

if(GENERATIVEQC_BUILD_CLI)
  find_package(nlohmann_json 3.7 QUIET)
  if(GENERATIVEQC_PYTHON_WHEEL AND NOT nlohmann_json_FOUND)
    # PEP 517 owns the pinned headers; manylinux's system JSON may be too old.
    execute_process(
      COMMAND "${Python3_EXECUTABLE}" -c
              "import nlohmann_json; print(nlohmann_json.get_include())"
      RESULT_VARIABLE _generativeqc_json_status
      OUTPUT_VARIABLE _generativeqc_json_include
      OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT _generativeqc_json_status EQUAL 0 OR
       NOT EXISTS "${_generativeqc_json_include}/nlohmann/json.hpp")
      message(FATAL_ERROR "Wheel native CLI requires the declared nlohmann_json build dependency")
    endif()
    add_library(nlohmann_json::nlohmann_json INTERFACE IMPORTED)
    target_include_directories(nlohmann_json::nlohmann_json SYSTEM INTERFACE
                               "${_generativeqc_json_include}")
  elseif(NOT nlohmann_json_FOUND)
    find_package(nlohmann_json 3.7 REQUIRED)
  endif()
  find_package(OpenSSL REQUIRED COMPONENTS Crypto)
  find_package(LibArchive REQUIRED)
  add_executable(generativeqc_cli src/cli/main.cpp src/cli/native_basis.cpp
                 src/cli/geometry_command.cpp src/cli/json.cpp src/cli/profiles.cpp
                 src/cli/resources.cpp src/cli/hessian.cpp src/cli/saddle.cpp)
  generativeqc_link_cli_core(generativeqc_cli)
  if(GENERATIVEQC_ENABLE_HESSIAN_AOT_LEAVES)
    target_link_libraries(generativeqc_cli PRIVATE generativeqc_hessian_aot)
    target_compile_definitions(generativeqc_cli PRIVATE GENERATIVEQC_CLI_NATIVE_HESSIAN=1)
    if(GENERATIVEQC_PYTHON_WHEEL)
      # The CLI Hessian also owns CUDA stream and device-buffer operations.
      # Hidden imports in the core DSO cannot resolve the executable's calls.
      generativeqc_attach_cuda_implib(generativeqc_cli)
    endif()
  else()
    target_compile_definitions(generativeqc_cli PRIVATE GENERATIVEQC_CLI_NATIVE_HESSIAN=0)
  endif()
  target_link_libraries(generativeqc_cli PRIVATE nlohmann_json::nlohmann_json
                        OpenSSL::Crypto LibArchive::LibArchive ${CMAKE_DL_LIBS})
  target_include_directories(generativeqc_cli PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_BINARY_DIR}/generated")
  target_compile_definitions(generativeqc_cli PRIVATE GENERATIVEQC_CLI_VERSION="${PROJECT_VERSION}")
  target_compile_definitions(generativeqc_cli PRIVATE
    GENERATIVEQC_MONOLITHIC_CLI=$<BOOL:${GENERATIVEQC_MONOLITHIC_CLI}>)
  target_compile_options(generativeqc_cli PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>)
  set_target_properties(generativeqc_cli PROPERTIES OUTPUT_NAME generativeqc)
  if(GENERATIVEQC_PYTHON_WHEEL)
    # A native PATH launcher finds the full CLI in the adjacent wheel package.
    # The full binary stays beside its shared library for relocatable RPATH.
    # Native commands, including Hessian replay, never invoke Python.
    add_executable(generativeqc_wheel_launcher src/cli/wheel_launcher.cpp)
    set_target_properties(generativeqc_wheel_launcher PROPERTIES
      OUTPUT_NAME generativeqc
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/wheel_scripts")
    target_compile_options(generativeqc_wheel_launcher PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>)
  endif()
  if(APPLE)
    set_target_properties(generativeqc_cli PROPERTIES
      INSTALL_RPATH "@loader_path/../${CMAKE_INSTALL_LIBDIR}")
  elseif(UNIX)
    set_target_properties(generativeqc_cli PROPERTIES
      INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
  endif()
endif()

if(GENERATIVEQC_BUILD_TESTS)
  generativeqc_add_native_tests()
  if(GENERATIVEQC_BUILD_CLI)
    add_executable(generativeqc_cli_json_probe tests/native/cli_json_probe.cpp src/cli/json.cpp)
    add_library(generativeqc_cli_profile_probe SHARED tests/native/cli_profile_probe.cpp)
    target_include_directories(generativeqc_cli_profile_probe PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_features(generativeqc_cli_profile_probe PRIVATE cxx_std_20)
    target_link_libraries(generativeqc_cli_profile_probe PRIVATE ${CMAKE_DL_LIBS})
    target_include_directories(generativeqc_cli_json_probe PRIVATE
                               "${CMAKE_CURRENT_SOURCE_DIR}/src"
                               "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_link_libraries(generativeqc_cli_json_probe PRIVATE nlohmann_json::nlohmann_json OpenSSL::Crypto)
    target_compile_features(generativeqc_cli_json_probe PRIVATE cxx_std_20)
    add_test(NAME generativeqc_cli_runtime_contract
             COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/native/test_cli_runtime.py"
                     $<TARGET_FILE:generativeqc_cli> $<TARGET_FILE:generativeqc_cli_json_probe>
                     $<TARGET_FILE:generativeqc_cli_profile_probe>)
    set_tests_properties(generativeqc_cli_runtime_contract PROPERTIES
                         ENVIRONMENT "GENERATIVEQC_TEST_MONOLITHIC=$<BOOL:${GENERATIVEQC_MONOLITHIC_CLI}>;GENERATIVEQC_TEST_CPU_FORCE_AOT=$<BOOL:${GENERATIVEQC_ENABLE_STATIONARY_CPU_FORCE_AOT}>")
    add_test(NAME generativeqc_cli_methodir_codegen
             COMMAND "${Python3_EXECUTABLE}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/python/test_cli_method_catalog_codegen.py")
    add_test(NAME generativeqc_cli_comp_method_catalog
             COMMAND generativeqc_cli methods --compositions --json)
    set_tests_properties(generativeqc_cli_comp_method_catalog PROPERTIES
                         PASS_REGULAR_EXPRESSION "pbe0-rks")
    add_test(NAME generativeqc_cli_methods
             COMMAND generativeqc_cli methods --json)
    set_tests_properties(generativeqc_cli_methods PROPERTIES
                         PASS_REGULAR_EXPRESSION "gfn2-xtb")
    add_test(NAME generativeqc_cli_geometry
             COMMAND "${Python3_EXECUTABLE}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/native/test_cli_geometry.py"
                     $<TARGET_FILE:generativeqc_cli>
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/h2_bohr.xyz")
    set_tests_properties(generativeqc_cli_geometry PROPERTIES TIMEOUT 180)
    add_test(NAME generativeqc_cli_basis_list
             COMMAND generativeqc_cli basis list --json)
    set_tests_properties(generativeqc_cli_basis_list PROPERTIES
                         PASS_REGULAR_EXPRESSION "def2-svp")
    add_test(NAME generativeqc_cli_gaussian_contract
             COMMAND "${Python3_EXECUTABLE}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/native/test_cli_gaussian.py"
                     $<TARGET_FILE:generativeqc_cli>)
    add_test(NAME generativeqc_cli_hessian_contract
             COMMAND "${Python3_EXECUTABLE}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/native/test_cli_hessian.py"
                     $<TARGET_FILE:generativeqc_cli>)
    set_tests_properties(generativeqc_cli_hessian_contract PROPERTIES
                         ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python;OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;GENERATIVEQC_TEST_MONOLITHIC=$<BOOL:${GENERATIVEQC_MONOLITHIC_CLI}>;GENERATIVEQC_TEST_HOST_HESSIAN=$<BOOL:${GENERATIVEQC_ENABLE_HOST_KS_HESSIAN}>"
                         TIMEOUT 600)
    add_test(NAME generativeqc_cli_saddle_contract
             COMMAND "${Python3_EXECUTABLE}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/native/test_cli_saddle.py"
                     $<TARGET_FILE:generativeqc_cli>)
    set_tests_properties(generativeqc_cli_saddle_contract PROPERTIES
                         ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python;OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1;GENERATIVEQC_TEST_HOST_HESSIAN=$<BOOL:${GENERATIVEQC_ENABLE_HOST_KS_HESSIAN}>"
                         TIMEOUT 300)
    add_test(NAME generativeqc_cli_rhf_cpu
             COMMAND generativeqc_cli run
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/h2_bohr.xyz"
                     --method rhf --basis sto-3g --backend cpu --units bohr
                     --forces --json)
    set_tests_properties(generativeqc_cli_rhf_cpu PROPERTIES
                         PASS_REGULAR_EXPRESSION "\"basis\":\"sto-3g\"")
    add_test(NAME generativeqc_cli_uhf_cpu
             COMMAND generativeqc_cli run
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/h2_bohr.xyz"
                     --method uhf --basis sto-3g --backend cpu --units bohr
                     --charge 1 --multiplicity 2 --json)
    set_tests_properties(generativeqc_cli_uhf_cpu PROPERTIES
                         PASS_REGULAR_EXPRESSION "\"method\":\"uhf\"")
    add_test(NAME generativeqc_cli_rhf_df_cpu
             COMMAND generativeqc_cli run
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/h2_bohr.xyz"
                     --method rhf --basis sto-3g --backend cpu --units bohr
                     --density-fitting cpu --auxiliary-basis def2-svp --json)
    set_tests_properties(generativeqc_cli_rhf_df_cpu PROPERTIES
                         PASS_REGULAR_EXPRESSION "\"density_fitting\":\"cpu\"")
    add_test(NAME generativeqc_cli_pbe_rks_cpu
             COMMAND generativeqc_cli run
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/h2_bohr.xyz"
                     --method pbe-rks --basis sto-3g --backend cpu --units bohr
                     --json)
    set_tests_properties(generativeqc_cli_pbe_rks_cpu PROPERTIES
                         PASS_REGULAR_EXPRESSION "\"method\":\"pbe-rks\"")
    add_test(NAME generativeqc_cli_pbe_rks_df_cpu
             COMMAND generativeqc_cli run
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/h2_bohr.xyz"
                     --method pbe-rks --basis sto-3g --backend cpu --units bohr
                     --density-fitting cpu --auxiliary-basis def2-svp --json)
    set_tests_properties(generativeqc_cli_pbe_rks_df_cpu PROPERTIES
                         PASS_REGULAR_EXPRESSION "\\\"density_fitting\\\":\\\"cpu\\\"")
    add_test(NAME generativeqc_cli_dft_df_contract
             COMMAND "${Python3_EXECUTABLE}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/native/test_cli_dft_df.py"
                     $<TARGET_FILE:generativeqc_cli>
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/h2_bohr.xyz"
                     $<BOOL:${GENERATIVEQC_ENABLE_STATIONARY_CPU_FORCE_AOT}>)
    add_test(NAME generativeqc_cli_profile_safety
             COMMAND "${Python3_EXECUTABLE}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/native/test_cli_profile_cache.py"
                     $<TARGET_FILE:generativeqc_cli>)
    add_test(NAME generativeqc_cli_profile_clear
             COMMAND ${CMAKE_COMMAND} -E env
                     "GENERATIVEQC_PROFILE_CACHE=${CMAKE_CURRENT_BINARY_DIR}/cli-profile-cache"
                     $<TARGET_FILE:generativeqc_cli> profile clear)
    set_tests_properties(generativeqc_cli_profile_clear PROPERTIES
                         PASS_REGULAR_EXPRESSION "Local profiles deactivated")
    add_test(NAME generativeqc_cli_profile_show
             COMMAND ${CMAKE_COMMAND} -E env
                     "GENERATIVEQC_PROFILE_CACHE=${CMAKE_CURRENT_BINARY_DIR}/cli-profile-cache"
                     $<TARGET_FILE:generativeqc_cli> profile show)
    set_tests_properties(generativeqc_cli_profile_show PROPERTIES
                         DEPENDS generativeqc_cli_profile_clear
                         PASS_REGULAR_EXPRESSION "\"active\"")
    if(GENERATIVEQC_XTB_CPU_LINALG_LIBRARY OR GENERATIVEQC_BUNDLE_XTB_OPENBLAS)
      add_test(NAME generativeqc_cli_gfn2_cpu
               COMMAND generativeqc_cli run
                       "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/gfn2_h3_plus.xyz"
                       --method gfn2-xtb --backend cpu --charge 1 --units bohr
                       --forces --json)
      set_tests_properties(generativeqc_cli_gfn2_cpu PROPERTIES
                           PASS_REGULAR_EXPRESSION "energy_hartree")
    endif()
  endif()
endif()

generativeqc_add_codegen_pilot()

install(TARGETS generativeqc
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
# The native library embeds the BSE-derived catalog even without the CLI.
install(FILES LICENSES/bse-data-BSD-3-Clause.txt
              LICENSES/gpu4pyscf-Apache-2.0.txt
              LICENSES/pyscf-Apache-2.0.txt
              LICENSES/pyscf-NOTICE.txt
        DESTINATION "${CMAKE_INSTALL_DATADIR}/generativeqc/licenses")
if(GENERATIVEQC_BUILD_CLI)
  install(TARGETS generativeqc_cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  if(GENERATIVEQC_ENABLE_CUDA)
    include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerativeQCNativeCLIMetadata.cmake")
    generativeqc_write_native_cli_metadata(
      "${CMAKE_CURRENT_BINARY_DIR}/generated/native-cli-build.json")
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/generated/native-cli-build.json"
            DESTINATION "${CMAKE_INSTALL_DATADIR}/generativeqc")
  endif()
  if(GENERATIVEQC_PYTHON_WHEEL AND DEFINED SKBUILD_SCRIPTS_DIR)
    # scikit-build-core places this executable in wheel .data/scripts (venv/bin).
    # A Python entry point would shadow it and reintroduce Python startup.
    install(TARGETS generativeqc_wheel_launcher
      RUNTIME DESTINATION "${SKBUILD_SCRIPTS_DIR}")
  endif()
  install(FILES LICENSES/nlohmann-json-MIT.txt
          DESTINATION "${CMAKE_INSTALL_DATADIR}/generativeqc/licenses")
endif()
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
