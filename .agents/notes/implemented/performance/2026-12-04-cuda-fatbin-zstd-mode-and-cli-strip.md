# Decision: Add CUDA 12.4+ zstd fatbin compression mode and strip packaged native CLI

Status: implemented
Date: 2026-12-04

## Problem

After enabling `nvprune --no-relocatable-elf` in CUDA CI and wheel builds (PRs #3526 and #3527), two size opportunities remained:

1. `cmake/GenerativeQCCudaCompression.cmake` only supported the legacy `-Xfatbin=-compress-all` (LZ4) flag, because a 2026-10-28 decision avoided CUDA 12.4+ driver requirements. GenerativeQC now requires CUDA 12.9+ for all CUDA builds (`CMakeLists.txt`), making modern `-Xfatbin=--compress-mode=size` (zstd) available without raising the supported driver floor.
2. `tools/package_native_cli.py` shipped the unstripped monolithic `generativeqc` executable inside the `tar.gz` distribution even though CI already estimated `strip --strip-unneeded` savings during verification.

## Decision

1. **Add `GENERATIVEQC_CUDA_FATBIN_COMPRESS_MODE` (`size`, `balance`, `speed`, `legacy`; default `size`)**:
   - Keep `GENERATIVEQC_COMPRESS_CUDA_FATBINS` **default OFF**, preserving the cold-endpoint latency policy established in `.agents/notes/implemented/performance/2026-10-28-cuda-image-storage.md`.
   - When `GENERATIVEQC_COMPRESS_CUDA_FATBINS=ON`, pass `-Xfatbin=--compress-mode=<mode>` to both CUDA compilation and `<DEVICE_LINK:...>` linking for `size`/`balance`/`speed` (failing clearly if CUDA < 12.4), while retaining `legacy` (`-Xfatbin=-compress-all`) for compatibility diagnostics.
2. **Add `--strip` to `tools/package_native_cli.py` and enable it in `.github/workflows/ci.yml`**:
   - When `--strip` is passed, run `strip --strip-unneeded` on the staged copy (`staging/bin/generativeqc`) without modifying the installed prefix binary, and record `"stripped": true` in `build-metadata.json`.
   - Update CI verification (`Verify packaged executable and report byte sizes`) to compare the packaged binary byte-for-byte against a stripped copy of the installed CLI and smoke-test `"${packaged[0]}" --version`.

## Rejected alternatives

- **Enabling `GENERATIVEQC_COMPRESS_CUDA_FATBINS=ON` by default**:
  Rejected without a new complete cold-endpoint GPU benchmark campaign, because `.agents/notes/implemented/performance/2026-10-28-cuda-image-storage.md` documented 1.024–1.047x cold-endpoint regressions on 96-AO DF benchmarks under compressed fatbins.
- **Using `strip --strip-all`**:
  Rejected in favor of `strip --strip-unneeded`, which removes unneeded host symbol/debug tables while strictly preserving `SHF_ALLOC` `.nv_fatbin` and CUDA registration metadata.

## Invariants

- `GENERATIVEQC_COMPRESS_CUDA_FATBINS` remains `OFF` by default.
- Decoded cubin/PTX device images remain bit-identical across uncompressed, `legacy`, and `size` compression modes and before/after `strip --strip-unneeded`.
- `package_native_cli(..., strip=True)` remains deterministic across repeated runs and leaves the installed `--prefix` untouched.

## Evidence

Measured locally on NVIDIA CUDA 12.9.86 (`sm_120`, `-O3 -rdc=true`, 16-kernel probe with device link):
- Uncompressed: `.cu.o` = 116,896 B, `dlink.o` = 1,072,584 B.
- Legacy (`-Xfatbin=-compress-all`, LZ4): `.cu.o` = 116,896 B, `dlink.o` = 40,216 B.
- Modern (`-Xfatbin=--compress-mode=size`, zstd): `.cu.o` = 48,944 B (**2.39x smaller than legacy**), `dlink.o` = 16,080 B (**2.50x smaller than legacy / 66.7x smaller than uncompressed**).
- `cuobjdump -all --extract-elf/--extract-ptx` confirmed bit-identical decoded cubin and PTX payloads across compression modes and after `strip --strip-unneeded`.
- Unit tests: 281 passed, 51 subtests passed across `test_native_cli_{package,workflow,release,ci_scope}.py` and `test_cuda_host_archive.py`.

## Consequences

- Opt-in compressed CUDA distributions (e.g., space-constrained wheels or CLI builds) get ~2.4–2.5x stronger fatbin compression than legacy LZ4 with zero code changes.
- Published native CUDA CLI tarballs automatically drop host symbol/debug overhead while remaining reproducible and directly executable.

## Revisit when

- A dedicated real-GPU cold/warm endpoint qualification on RTX 5090 (`sm_120`) establishes whether `--compress-mode=size` or `--compress-mode=speed` meets the 1.02 cold-endpoint gate for enabling fatbin compression by default in wheels or CLI distributions.

## References

- `.agents/notes/implemented/performance/2026-10-28-cuda-image-storage.md`
- `cmake/GenerativeQCCudaCompression.cmake`
- `tools/package_native_cli.py`
- `tests/python/test_cuda_host_archive.py`
- `tests/python/test_native_cli_package.py`
