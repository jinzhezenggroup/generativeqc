include_guard(GLOBAL)

# Native library, CLI, license notice, and SDK header install rules.
function(generativeqc_configure_install)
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
                LICENSES/psi4-COPYING.LESSER.txt
                LICENSES/psi4-COPYING.txt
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
endfunction()
