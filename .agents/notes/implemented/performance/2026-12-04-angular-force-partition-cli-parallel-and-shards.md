# Decision: Partition direct_angular_force, unblock CLI 4-core C++/codegen pools, and rebalance Python shards

Status: implemented
Date: 2026-12-04

## Problem
After Wave 1 CI optimizations (PRs #3525, #3526, #3527, #3535), three remaining
compile-time and CI critical paths dominated Linux builds:

1. `src/scf/cuda/direct_angular_force.cu` became the single slowest CUDA
   translation unit in release builds (`807.2s` / 13m27s on hosted CI run
   `47286494562`; `908.4s` / 15m08s and `2.14 GiB` peak `cicc`/`ptxas` RSS on
   local CUDA 12.9.86 `sm_120` Release) because it compiled all four disjoint
   `(Unrestricted, DirectForceOutputMode)` angular-force kernel families in one
   whole-program TU.
2. In `.github/workflows/ci.yml`, `native-cli-artifact` ran `cmake --build
   --parallel 2` to avoid OOM from concurrent heavy CUDA/AOT compiles, which
   also capped 456 C++ object compiles and 147 Python codegen invocations to 2
   cores on 4-vCPU runners.
3. On post-#3527 `master` (PR #3543 run `47309496043`), Python test shards
   still had a wide spread: `runtime-heavy` took `22m45s` (`3449 CPU-s`, due to
   unranked `test_second_component_schedule.py` `326.7s` and
   `test_hessian_rks_directional.py` `298.8s` running at the tail of
   `--dist=loadfile --no-loadscope-reorder`), `core-a` took `22m07s`
   (`4653 CPU-s`), and `core-c` took `19m31s` (`4013 CPU-s`), while
   `ecp-forces` finished in `11m09s` (`2133 CPU-s`) and `compiler-heavy` in
   `15m06s` (`3158 CPU-s`).

## Decision
1. **Whole-program 4-way partition of `generativeqc_direct_angular_force`**:
   - Add four partition macros
     `GENERATIVEQC_DIRECT_ANGULAR_FORCE_PART_{COMBINED_R,COMBINED_U,SEPARATE_R,SEPARATE_U}`
     to `src/scf/cuda/direct_angular_force.cu` (defaulting all four to `1` when
     none are defined so Apple/CuMetal and standalone builds keep single-TU
     semantics).
   - Route both `dispatch_angular_force_quartets_scaled` and
     `launch_two_electron_force_psss_resident_bra_kernel_scaled` through
     partition-local helpers under `namespace angular_force_partition` so each
     partition TU compiles only its own `(Unrestricted, DirectForceOutputMode)`
     kernels with zero kernel duplication.
   - Under `CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND NOT APPLE` in
     `cmake/GenerativeQCCuda.cmake`, assign `PART_COMBINED_R=1` to
     `src/scf/cuda/direct_angular_force.cu` (retaining
     `direct_angular_force.cu.o`) and generate three 2-line wrappers
     (`generated/direct_angular_force_{combined_u,separate_r,separate_u}.cu`)
     inside the existing `CUDA_SEPARABLE_COMPILATION OFF` object library
     `generativeqc_direct_angular_force`.
2. **Bounded Ninja job pools with 4-core overall build in `native-cli-artifact`**:
   - Configure `-DGENERATIVEQC_CUDA_COMPILE_JOBS=2` and
     `-DGENERATIVEQC_AOT_COMPILE_JOBS=2` and raise `--parallel 2` to
     `--parallel 4` in `native-cli-artifact`, keeping concurrent heavy CUDA/AOT
     memory usage bounded at 2 while letting C++ and Python codegen use all 4
     cores.
3. **Second-pass Python shard rebalance and `runtime-heavy` tail ordering**:
   - Transfer 11 intact files from `core-a` (`-1115 CPU-s`) and `core-c`
     (`-482 CPU-s`) into `ecp-forces` (`+1294 CPU-s`) and `compiler-heavy`
     (`+303 CPU-s`) via `rebalance_paths` (preserving all core modulo slots and
     zero deselections), bringing all 8 shards within `3295-3552 CPU-s`
     (`±3.9%` around the `3449 CPU-s` mean).
   - Add `test_second_component_schedule.py` and
     `test_hessian_rks_directional.py` directly after the pinned top-6 prefix
     in `.github/scripts/ci_prioritize_runtime_files.sh`.

## Rejected alternatives
- **Enabling `CUDA_SEPARABLE_COMPILATION ON` on `generativeqc_direct_angular_force`**:
  Rejected because whole-program compilation is required to propagate
  `__launch_bounds__(128, 4)` (`<=128` registers/thread) on
  `two_electron_force_psss_resident_bra_kernel` (`test_direct_native_build.py`
  explicitly enforces `-rdc=true` absence).
- **Raising `cuda-compile` `--parallel 3` or `CCACHE_MAXSIZE: 3G`**:
  Kept unchanged because both are pinned by existing CI memory/cache contracts.

## Invariants
- All 4 `generativeqc_direct_angular_force` TUs remain
  `CUDA_SEPARABLE_COMPILATION OFF` (verified in `test_direct_native_build.py`).
- All 80 angular-force kernels maintain identical `cuobjdump` register, stack,
  shared, and constant counts, zero kernel duplication across TUs, and
  identical exported `T` host ABI symbols.
- `native-cli-artifact` keeps CUDA/AOT job pools strictly bounded at 2 while
  explicit `--parallel 4` overrides larger inherited `CMAKE_BUILD_PARALLEL_LEVEL`
  values (`test_ci_cli_ccache.py`).
- All Python shard transfers preserve core modulo slots, whole-file fixture
  ownership, and zero test deselections (`test_ci_shard_ownership.py`).

## Evidence
- Local CUDA 12.9.86 `sm_120` Release benchmark (`sccache 0.16.0` verified):
  - Single-TU baseline `direct_angular_force.cu.o`: `908.4s` (15m08s), peak
    single-process `cicc`/`ptxas` RSS `2.14 GiB` (`2,248,756 KB`), `17,697,784`
    bytes, `80` kernels.
  - 4-way partitioned `generativeqc_direct_angular_force`: `238.8s / 244.3s /
    247.0s / 252.1s` per TU (**3.60x faster critical-path TU**; `252.1s` wall
    at `-j4`), peak single-process `cicc`/`ptxas` RSS `1.21 GiB`
    (`1,266,704 KB`, **-43.7%**), total object bytes `17,783,368` (+0.48% ELF
    headers), `80/80` unique kernels (0 duplicates).
  - `diff -u` of sorted `cuobjdump --dump-resource-usage` across all 80 kernels
    between 1-TU baseline and union of the 4 partitioned `.cu.o` files: empty
    (100% identical `REG`/`STACK`/`SHARED`/`CONSTANT`, including `REG:128` on
    all 4 `two_electron_force_psss_resident_bra_kernel` instantiations).
  - `diff -u` of exported `nm -gC --defined-only` `T` symbols: empty.
- Contract & build verification:
  - `test_direct_native_build.py -k "120-real"`, `test_ci_cli_ccache.py`,
    `test_ci_shard_ownership.py`, `test_ci_time_budgets.py`,
    `test_direct_schedule_build_dependency.py`, and
    `tools/check_scf_structure.py` all pass.

## Consequences
- Adds 3 tiny generated `.cu` wrapper files to NVIDIA non-Apple builds; no
  extra source files to maintain manually.
- Slightly reduces `native-cli-artifact` and `cuda-compile` wall time and
  cuts peak per-process `cicc`/`ptxas` memory by ~1 GiB during angular-force
  compilation.

## Revisit when
- `Order=7..12` high-order force kernels in `direct_angular_force.cu` are
  further simplified or deduplicated (tracked separately in Wave 2 PR 3).
- New Python test suites shift shard balance by >15% on hosted `master` runs.

## References
- PR #3535 (run `47286494562` Ninja compile timings)
- PR #3543 (run `47309496043` post-#3527 Python shard JUnit timings)
- `src/scf/cuda/direct_angular_force.cu`
- `cmake/GenerativeQCCuda.cmake`
- `.github/workflows/ci.yml`
- `.github/scripts/ci_select_python_shard.sh`
- `.github/scripts/ci_prioritize_runtime_files.sh`
