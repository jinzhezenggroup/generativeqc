include_guard(GLOBAL)

# Configure image storage before creating CUDA targets, including optional AOT
# libraries and object libraries. Preserve NVCC's executable instructions and
# every requested cubin/PTX architecture.
#
# When GENERATIVEQC_COMPRESS_CUDA_FATBINS=ON:
# - Modern modes (size, balance, speed) pass -Xfatbin=--compress-mode=<mode>,
#   requiring CUDA 12.4+ drivers (already satisfied by GenerativeQC's CUDA 12.9
#   toolkit floor) and achieving ~2.4-2.5x smaller compressed cubins/dlink
#   fatbins than the legacy LZ4 compressor under mode=size (zstd).
# - Mode "legacy" retains -Xfatbin=-compress-all for compatibility diagnostics.
function(generativeqc_configure_cuda_compression)
  if(GENERATIVEQC_COMPRESS_CUDA_FATBINS AND
     CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    set(_mode "${GENERATIVEQC_CUDA_FATBIN_COMPRESS_MODE}")
    if(NOT _mode)
      set(_mode "size")
    endif()
    if(_mode STREQUAL "legacy")
      set(_flag "-Xfatbin=-compress-all")
    elseif(_mode STREQUAL "size" OR _mode STREQUAL "balance" OR _mode STREQUAL "speed")
      if(CMAKE_CUDA_COMPILER_VERSION AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.4)
        message(FATAL_ERROR
          "GENERATIVEQC_CUDA_FATBIN_COMPRESS_MODE=${_mode} requires CUDA 12.4 or newer "
          "(found ${CMAKE_CUDA_COMPILER_VERSION}); use legacy for older toolkits.")
      endif()
      set(_flag "-Xfatbin=--compress-mode=${_mode}")
    else()
      message(FATAL_ERROR
        "Invalid GENERATIVEQC_CUDA_FATBIN_COMPRESS_MODE='${_mode}'. "
        "Expected one of: size, balance, speed, legacy.")
    endif()
    add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:${_flag}>")
    # RDC archives create a new fatbinary during device linking; compiling their
    # individual objects with compression alone does not cover that final image.
    add_link_options("$<DEVICE_LINK:${_flag}>")
  endif()
endfunction()
