# Keep the byte count derived from the exact wasm staged for static hosting.
file(SIZE "${SITE_DIR}/generativeqc_web.wasm" wasm_bytes)
file(WRITE "${SITE_DIR}/wasm-size.json" "{\"bytes\":${wasm_bytes}}\n")
