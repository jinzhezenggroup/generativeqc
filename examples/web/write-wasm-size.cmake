# Keep the byte count derived from the exact wasm staged for static hosting.
if(NOT DEFINED WASM_NAME)
  set(WASM_NAME "generativeqc_web.wasm")
endif()
if(NOT DEFINED SIZE_FILE)
  set(SIZE_FILE "wasm-size.json")
endif()
file(SIZE "${SITE_DIR}/${WASM_NAME}" wasm_bytes)
file(WRITE "${SITE_DIR}/${SIZE_FILE}" "{\"bytes\":${wasm_bytes}}\n")
