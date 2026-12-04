include_guard(GLOBAL)

# Standalone Python-free native CLI and wheel PATH launcher target definitions.
function(generativeqc_add_cli_targets)
  if(NOT GENERATIVEQC_BUILD_CLI)
    return()
  endif()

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
endfunction()
