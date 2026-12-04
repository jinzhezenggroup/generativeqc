# Decision: Partition heavy Direct CUDA TUs and prune unreachable radial branches at compile time

Status: implemented
Date: 2026-12-04

## Problem

Under CUDA 12.9.86 (`sm_120`, Release `-O3 -rdc=true`, `--parallel 8`), two monolithic translation units inside `generativeqc_direct_native` dominated both cold build wall time and peak compiler memory:

1. `src/scf/cuda/direct_jk_kernels.cu` (268 `.entry` kernels, 165.44 MiB uncompressed cubin): **2,687.2s (44m 47s)** compile time and **4.75 GiB** peak `ptxas` RSS on a single architecture.
2. `generated/direct_force_fallback_kernels.cu` (`direct_force_class_domains.cu` + `direct_bounded_fallback.cu`, 202.2 MiB uncompressed cubin): **2,447.1s (40m 47s)** compile time and **6.18 GiB** peak `ptxas` RSS on a single architecture (exceeding 12 GiB on multi-arch wheel builds and causing 10-minute `sccache` daemon timeouts).

Two structural bugs amplified `direct_bounded_fallback.cu`:
- In `bounded_direct_shell_quartet_kernel`, `launch_angular_force_passes` instantiated fixed-order passes for `FullSources`, `Full`, and `Long` (orders 0..12, R/U), but the warp loop only specialized `FixedRadialOperator == FullSources` and `Long` — omitting `Full`. All 18 `Full` angular passes (orders 4..12) fell into the generic runtime `else` branch, instantiating all 13 orders and all 6 radial operators and inheriting a 59.4–60.4 KiB/thread worst-case local stack frame.
- Both the scalar (orders 0..5) and warp fallback paths branched at runtime on `radial_operator` and `angular_order` rather than using `if constexpr` on `FixedRadialOperator` and `FixedAngularOrder`, and `launch_bounded_direct_rsh_force_kernel` left `FixedRadialOperator = -1` despite always passing `DirectRangeOperator::RshSources`.
- `contract_bounded_direct_fock_subtile` forcibly inlined all 13 orders of `contract_fock_direct_quartet_subtile` into one 53.7 MiB PTX function inside `direct_force_fallback_kernels.cu`.

## Decision

1. **Compile-time radial/angular branch pruning in `src/scf/cuda/direct_bounded_fallback.cu`**:
   - Compute `constexpr bool allow_full`, `allow_full_sources`, `allow_long`, `allow_short`, and `allow_rsh_sources` from `FixedRadialOperator` and guard unreachable scalar/warp branches with `if constexpr`.
   - Add the missing `else if constexpr (FixedAngularOrder >= 4 && FixedRadialOperator == static_cast<int>(DirectRangeOperator::Full))` specialization calling `contract_two_electron_force_quartet_subtile_scaled<Unrestricted, FixedAngularOrder, false>(...)`.
   - Pass `FixedRadialOperator = static_cast<int>(DirectRangeOperator::RshSources)` in `launch_bounded_direct_rsh_force_kernel`.
2. **Single-order `__noinline__` wrapper for bounded Fock fallback in `src/scf/cuda/direct_bounded_contraction.cuh`**:
   - Wrap each `case order:` of `contract_bounded_direct_fock_subtile` in `contract_bounded_direct_fock_subtile_order<Unrestricted, Order>` (`__device__ inline __noinline__`) so `ptxas` allocates per-order register/stack frames instead of compiling one 53.7 MiB PTX monolith.
3. **Preprocessor-partitioned generated wrappers under NVIDIA separable compilation (`cmake/GenerativeQCCuda.cmake`)**:
   - Keep `src/scf/cuda/direct_jk_kernels.cu` and `src/scf/cuda/direct_bounded_fallback.cu` as single-TU sources by default (preserving Apple/CuMetal, non-device-linked builds, `tools/check_scf_structure.py`, `docs/cuda_ownership/`, and standalone host-dispatch extraction tests).
   - When `GENERATIVEQC_CUDA_DIRECT_DEVICE_LINK` is enabled with NVIDIA NVCC on non-Apple hosts, generate thin 2-line wrapper TUs under `${CMAKE_CURRENT_BINARY_DIR}/generated/`:
     - 6 bounded partitions: `direct_force_fallback_kernels.cu` (`direct_force_class_domains.cu` + full-range force), `direct_bounded_range_force_kernels.cu`, `direct_bounded_angular_force_{full_sources,full,long}_kernels.cu`, and `direct_bounded_fock_kernels.cu`.
     - 7 direct J/K partitions: `direct_jk_{materialized_fp64,materialized_mixed,canonical_fp64,canonical_rsh,canonical_mixed,derivatives,core}_kernels.cu` (guarding CUB headers to `core` only).
   - Device linking (`nvlink`) coalesces shared weak device symbols into `cmake_device_link.o`, and `nvprune` strips relocatable `.cu.o` payloads from shipped host archives (`generativeqc_cuda_host_archive`).

## Rejected alternatives

- **Single-order `__noinline__` wrappers for bounded force contractions (`contract_bounded_direct_force_subtile_*`)**:
  Measured on CUDA 12.9.86 `sm_120`: while single-order `__noinline__` cut `direct_bounded_fock_kernels.cu.o` compile time 2.24x (400.7s -> 179.3s) and `ptxas` RSS 3.0x (2.48 GiB -> 0.82 GiB) with zero size growth (11 MiB), applying the same pattern to the 80+ force/range/AOT permutations **regressed** `direct_force_fallback_kernels.cu.o` from 49 MiB / 880.5s to 72 MiB / >1800s and grew `cmake_device_link.o` from 76 MiB to 79 MiB by breaking cross-order CSE and adding ABI prologues/epilogues. Reverted for force; retained for Fock only.
- **Splitting into permanent new `.cu` files under `src/scf/cuda/`**:
  Would churn `docs/cuda_ownership/`, `tools/check_scf_structure.py`, and dozens of host-extraction contract tests while complicating Apple/CuMetal non-device-linked builds. Preprocessor partition macros + generated wrappers achieve the same compile parallelism and memory cap with zero ownership churn.

## Invariants

- Single-TU compilation (all partition macros defaulting to `1` when none is defined) must remain valid for `GENERATIVEQC_CUDA_DIRECT_DEVICE_LINK=OFF` and Apple/CuMetal builds.
- Every public launcher symbol in `libgenerativeqc_direct_native.a` must remain ABI-identical.
- Hot production s/p/d force paths (`direct_force_class_domains.cu`, `direct_order_seven_force.cu`, `direct_bounded_dddd.cu`, `direct_angular_force.cu`) and all `direct_jk` kernels must retain identical scientific arithmetic and zero register/stack regressions.
- Standalone source-extraction tests (`test_direct_force_schedule_composition.py`, `test_direct_pair_split_dispatch.py`, `test_direct_range_force_dispatch.py`, `test_bounded_force_claim_cuda.py`, `test_fused_rsh_aot_dispatch.py`) must continue to compile extracted production functions without partition macros defined.

## Evidence

Measured locally on NVIDIA CUDA 12.9.86 (`sm_120`, Release `-O3 -rdc=true`, `--parallel 8`, `sccache`):

| Metric | Baseline (`build-before`) | Partitioned + Pruned (`build-after`) | Delta |
| :--- | ---: | ---: | ---: |
| Longest TU compile time | 2,687.2s (44m 47s) | 803.1s (13m 23s) | **3.35x faster** |
| Second-longest TU compile time | 2,447.1s (40m 47s) | 732.8s (12m 13s) | **3.34x faster** |
| Cold `generativeqc_direct_native` wall time (`-j8`) | 47m 45s | ~16m 36s | **~2.9x faster** |
| Peak `ptxas` RSS (force fallback) | 6.18 GiB | 3.31 GiB (range 2.78, angular 1.19–1.76, fock 0.82) | **-46.4% to -86.7%** |
| Peak `ptxas` RSS (`direct_jk`) | 4.75 GiB | 1.65 GiB (0.24–1.65 GiB across 7 TUs) | **-65.3% to -94.9%** |
| `direct_bounded_fock_kernels` compile time / RSS | 400.7s / 2.48 GiB (pre-noinline) | 114.7s / 0.82 GiB | **3.5x faster / -67% RSS** |
| `sccache` daemon timeouts during build | 2 | 0 | Eliminated |
| Fixed-order `Full` angular force local stack | 59.4–60.4 KiB/thread | 1.3–12.6 KiB/thread | **Up to 46x lower** |
| `cmake_device_link.o` size (shipped after `nvprune`) | 72.13 MiB | 76.0 MiB (+3.8 MiB from fixed-order `Full` specialization) | +5.3% (offset by -84.6 MiB `nvprune` savings) |
| Public ABI launcher symbols (`nm -g --defined-only`) | 76 | 76 matched + 3 internal angular helpers | 0 missing |

Verification suites passed:
- `python3 tools/check_scf_structure.py`: 270 shared SCF modules, 0 errors.
- 17 direct/SCF/contract Python test modules (365 passed, 3 skipped — including `test_direct_force_schedule_composition.py`, `test_direct_pair_split_dispatch.py`, `test_direct_range_force_dispatch.py`, `test_fused_rsh_aot_dispatch.py`, `test_scf_structure.py`).
- `tests/python/test_direct_native_build.py` (`120-real` device-link ON and OFF): passed.
- Local Slurm RTX 5090 (`node3`) was occupied by another user's long-running job during local qualification; real-device CuMetal tests and CUDA 12.9 CI checks run on GitHub Actions.

## Consequences

- Unpruned static archive `libgenerativeqc_direct_native.a` grows on disk (261 MiB -> ~310–358 MiB before `nvprune`) because relocatable `.cu.o` objects hold duplicate weak device definitions prior to `nvlink`, while shipped binaries and wheels (which link `cmake_device_link.o` / `nvprune`-pruned host archives) retain only the single coalesced device image.
- Compiler cache granularity improves sharply: modifying one kernel family only invalidates its 1–13 minute partition rather than a 40–45 minute monolith.

## Revisit when

- `direct_force_fallback_kernels.cu` or `direct_jk_canonical_{fp64,mixed}_kernels.cu` exceeds ~15 minutes or ~4 GiB peak `ptxas` RSS on a single architecture.
- Diagnostic angular-force passes are retired, allowing `direct_bounded_angular_force_*` wrappers to be removed altogether.

## References

- `.agents/notes/proposed/2026-11-16-wheel-direct-fallback-compiler-oom.md`
- `cmake/GenerativeQCCuda.cmake`
- `cmake/GenerativeQCCudaArchive.cmake`
- `tests/python/test_direct_native_build.py`
