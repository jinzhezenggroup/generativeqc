include(FetchContent)
set(GENERATIVEQC_WEB_EIGEN_ARCHIVE
  "https://gitlab.com/libeigen/eigen/-/archive/5.0.1/eigen-5.0.1.tar.gz" CACHE STRING
  "Eigen source archive URL or a local copy of the pinned archive")
FetchContent_Declare(web_eigen
  URL "${GENERATIVEQC_WEB_EIGEN_ARCHIVE}"
  URL_HASH SHA256=e9c326dc8c05cd1e044c71f30f1b2e34a6161a3b6ecf445d56b53ff1669e3dec
  SOURCE_SUBDIR generativeqc-no-eigen-targets)
FetchContent_MakeAvailable(web_eigen)

set(GENERATIVEQC_WEB_XTBLOOM_SHIM "https://raw.githubusercontent.com/jinzhezenggroup/xtbloom/f404d66df3086636858208aaf915a6023d7b17dc/web/wasm/linalg_eigen.cpp"
  CACHE STRING "Pinned xTBloom Eigen LP64 wrapper source URL or local path")
set(_shim_source "${CMAKE_CURRENT_BINARY_DIR}/xtbloom-linalg-eigen.cpp")
set(_shim_sha aa6323640c76ffa11a7bd40aea2e8652924ed13bb28c76642d18ab0f22662be7)
if(EXISTS "${GENERATIVEQC_WEB_XTBLOOM_SHIM}")
  file(SHA256 "${GENERATIVEQC_WEB_XTBLOOM_SHIM}" _local_sha)
  if(NOT _local_sha STREQUAL _shim_sha)
    message(FATAL_ERROR "Local xTBloom LP64 wrapper does not match the pinned source")
  endif()
  configure_file("${GENERATIVEQC_WEB_XTBLOOM_SHIM}" "${_shim_source}" COPYONLY)
else()
  file(DOWNLOAD "${GENERATIVEQC_WEB_XTBLOOM_SHIM}" "${_shim_source}"
    EXPECTED_HASH "SHA256=${_shim_sha}" TIMEOUT 60 TLS_VERIFY ON)
endif()

add_library(generativeqc_web_eigen STATIC "${_shim_source}")
target_compile_features(generativeqc_web_eigen PRIVATE cxx_std_20)
target_include_directories(generativeqc_web_eigen SYSTEM PRIVATE "${web_eigen_SOURCE_DIR}")
set_property(SOURCE "${PROJECT_SOURCE_DIR}/src/tensor/cpu/lp64_provider.cpp"
  TARGET_DIRECTORY generativeqc APPEND PROPERTY COMPILE_DEFINITIONS GENERATIVEQC_WEB_EIGEN_LP64)
target_link_libraries(generativeqc PRIVATE generativeqc_web_eigen)

add_executable(generativeqc_web bridge.cpp)
target_compile_features(generativeqc_web PRIVATE cxx_std_20)
target_include_directories(generativeqc_web PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_include_directories(generativeqc_web SYSTEM PRIVATE "${web_eigen_SOURCE_DIR}")
target_link_libraries(generativeqc_web PRIVATE generativeqc)
# Link at -O3: measured vs -O2 on WASM MT (2m24s vs 1m06s link) yields a
# 238 KB smaller binary (19.73 MB vs 19.96 MB) and 3-11% faster DFT runtimes.
target_link_options(generativeqc_web PRIVATE
  --no-entry -O3 -fwasm-exceptions -msimd128
  -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=web,worker,node
  -sSTACK_SIZE=8388608 -sALLOW_MEMORY_GROWTH=1
  "-sEXPORTED_FUNCTIONS=['_malloc','_free','_gqc_web_run','_gqc_web_optimize','_gqc_web_ts_opt','_gqc_web_vibrations','_gqc_web_set_options','_gqc_web_set_spin_mode','_gqc_web_set_casscf_space','_gqc_web_set_constraints','_gqc_web_set_vib_acceleration','_gqc_web_set_solvation','_gqc_web_set_webgpu_xc_enabled','_gqc_web_thread_count','_gqc_web_catalog','_gqc_web_last_error','_gqc_web_last_diagnostics','_gqc_web_sample_orbital','_gqc_web_sample_density','_gqc_web_evaluate_esp_points','_gqc_web_sample_plane','_gqc_web_sample_nci_grid','_gqc_web_bond_orders','_gqc_web_advanced_charges','_gqc_web_qtaim','_gqc_web_igmh','_gqc_web_cdft','_gqc_web_sample_dual_descriptor','_gqc_web_orbital_basis_json','_gqc_web_check_stability','_gqc_web_xc_prepare','_gqc_web_xc_basis_json','_gqc_web_xc_grid_points_ptr','_gqc_web_xc_grid_weights_ptr','_gqc_web_xc_eval_ao_reference','_gqc_web_xc_eval_points','_gqc_web_xc_eval_points_f64','_gqc_web_xc_eval_cpu_reference','_gqc_web_run_tddft','_gqc_web_sample_nto','_gqc_web_run_polarizability','_gqc_web_run_nmr','_gqc_web_run_raman']"
  "-sEXPORTED_RUNTIME_METHODS=['UTF8ToString','HEAPU8','HEAP32','HEAPF32','HEAPF64']")
if(GENERATIVEQC_WEB_THREADS)
  # Multithreaded builds use mimalloc (lock-free per-thread heaps) so concurrent
  # integral/gradient AD allocations do not contend on dlmalloc's global lock.
  # Reserve a 2 GiB linear-memory ceiling so up to 12 worker stacks (2 MiB each)
  # and per-thread mimalloc segment caches have headroom alongside packed/direct
  # ERI caches across back-to-back browser jobs (INITIAL_MEMORY stays 32 MiB).
  target_link_options(generativeqc_web PRIVATE
    -pthread
    -sMALLOC=mimalloc
    -sINITIAL_MEMORY=33554432
    -sMAXIMUM_MEMORY=2147483648
    "-sPTHREAD_POOL_SIZE=Math.min(Math.max((typeof navigator!=='undefined'?navigator.hardwareConcurrency:4)||4,2),12)"
    -sDEFAULT_PTHREAD_STACK_SIZE=2097152
    -Wno-pthreads-mem-growth)
  set(_web_output_name "generativeqc_web_mt")
  set(_web_size_name "wasm-size-mt.json")
else()
  target_link_options(generativeqc_web PRIVATE -sMAXIMUM_MEMORY=1073741824)
  set(_web_output_name "generativeqc_web")
  set(_web_size_name "wasm-size.json")
endif()
set(GENERATIVEQC_WEB_SITE_DIR "${CMAKE_CURRENT_BINARY_DIR}/site" CACHE PATH
  "Output directory for the complete static site")
set_target_properties(generativeqc_web PROPERTIES
  OUTPUT_NAME "${_web_output_name}"
  SUFFIX .mjs RUNTIME_OUTPUT_DIRECTORY "${GENERATIVEQC_WEB_SITE_DIR}")

# Static hosts can compress Wasm or omit Content-Length. Publish the decoded
# size from the linked binary without buffering or re-downloading it at runtime.
add_custom_command(
  OUTPUT "${GENERATIVEQC_WEB_SITE_DIR}/${_web_size_name}"
  COMMAND "${CMAKE_COMMAND}"
    "-DSITE_DIR=${GENERATIVEQC_WEB_SITE_DIR}"
    "-DWASM_NAME=${_web_output_name}.wasm"
    "-DSIZE_FILE=${_web_size_name}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/write-wasm-size.cmake"
  DEPENDS generativeqc_web "${CMAKE_CURRENT_SOURCE_DIR}/write-wasm-size.cmake"
  VERBATIM)
add_custom_target(generativeqc_web_size ALL
  DEPENDS "${GENERATIVEQC_WEB_SITE_DIR}/${_web_size_name}")

set(GENERATIVEQC_WEB_OPEN_CHEMLIB_ARCHIVE
  "https://registry.npmjs.org/openchemlib/-/openchemlib-9.21.0.tgz" CACHE STRING
  "OpenChemLib 9.21.0 archive URL or a local copy of the pinned release")
FetchContent_Declare(web_openchemlib
  URL "${GENERATIVEQC_WEB_OPEN_CHEMLIB_ARCHIVE}"
  URL_HASH SHA256=8538285e1a92ba61a9b6f1028e0d5f0780168e87b793e4bbded0a86d632768cb)
FetchContent_MakeAvailable(web_openchemlib)
foreach(asset dist/openchemlib.js dist/resources.json LICENSE)
  get_filename_component(name "${asset}" NAME)
  configure_file("${web_openchemlib_SOURCE_DIR}/${asset}"
    "${GENERATIVEQC_WEB_SITE_DIR}/openchemlib-9.21.0/${name}" COPYONLY)
endforeach()
# Node and browser both import the upstream .js as a standard ES module.
file(WRITE "${GENERATIVEQC_WEB_SITE_DIR}/openchemlib-9.21.0/package.json" "{\"type\":\"module\"}\n")

set(GENERATIVEQC_WEB_SHELL_ASSETS
    index.html style.css manifest.webmanifest app.mjs agent.mjs agent-history.mjs agent-skills.mjs agent-tools.mjs agent-ui.mjs builder.mjs sketcher2d.mjs charts.mjs citation.mjs command-palette.mjs history-store.mjs i18n.mjs interop-formats.mjs molecule.mjs multiwfn-kit.mjs pub-view.mjs trajectory.mjs webgl-view.mjs marching-cubes.mjs cube.mjs engine.mjs worker.mjs
    smiles.mjs smiles-worker.mjs methods.mjs mlip-loader.mjs mlip-opt.mjs mlip-webgpu.mjs presets.mjs properties.mjs pwa-update.mjs job-log.mjs basis.mjs orbitals.mjs eri-scratch.mjs thermo.mjs wasm-package.mjs wavefunction-analysis.mjs remote-engine.mjs
    symmetry.mjs scan-conformers.mjs reaction-path.mjs reaction-diagram.mjs si-export.mjs qc-diagnostics.mjs realspace.mjs solvation.mjs spectra-excited.mjs structure-gen.mjs
    webgpu.mjs webgpu-orbitals.mjs webgpu-compute.mjs webgpu-rij.mjs webgpu-xc.mjs webgpu-xc-worker.mjs orbital-sampler.mjs)
set(_gqc_sw_digest_input "")
foreach(asset ${GENERATIVEQC_WEB_SHELL_ASSETS})
  configure_file("${asset}" "${GENERATIVEQC_WEB_SITE_DIR}/${asset}" COPYONLY)
  file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/${asset}" _asset_hash)
  string(APPEND _gqc_sw_digest_input "${asset}:${_asset_hash}\n")
endforeach()
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/sw.js" _sw_hash)
string(APPEND _gqc_sw_digest_input "sw.js:${_sw_hash}\n")
string(SHA256 _gqc_sw_full_hash "${_gqc_sw_digest_input}")
string(SUBSTRING "${_gqc_sw_full_hash}" 0 12 _gqc_sw_version)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/sw.js" _gqc_sw_content)
string(REPLACE "__GQC_SW_VERSION__" "${_gqc_sw_version}" _gqc_sw_content "${_gqc_sw_content}")
file(WRITE "${GENERATIVEQC_WEB_SITE_DIR}/sw.js" "${_gqc_sw_content}")

foreach(asset icon.svg icon-192.png icon-512.png)
  configure_file("icons/${asset}" "${GENERATIVEQC_WEB_SITE_DIR}/icons/${asset}" COPYONLY)
endforeach()

foreach(asset 6-31g 6-31g-d 6-31g-dp 6-31+g-d 6-311++g-dp cc-pvdz cc-pvtz aug-cc-pvdz aug-cc-pvtz aug-cc-pvqz def2-svp def2-tzvp def2-tzvpp sto-3g
    cc-pvdz-rifit def2-svp-rifit def2-tzvp-rifit def2-universal-jfit def2-universal-jkfit provenance)
  configure_file("basis-data/${asset}.json" "${GENERATIVEQC_WEB_SITE_DIR}/basis-data/${asset}.json" COPYONLY)
endforeach()
configure_file("${PROJECT_SOURCE_DIR}/tests/data/external_basis/BSE-LICENSE"
  "${GENERATIVEQC_WEB_SITE_DIR}/basis-data/LICENSE" COPYONLY)
