# Decision: Remove CUDA host-archive compile barriers, honor Fock pair-unroll schedules, partition DF source kernels, and share grid-policy compilation

Status: implemented
Date: 2026-12-09

## Problem

After PRs #3535 and #3546 partitioned `direct_jk_kernels.cu`, `direct_bounded_fallback.cu`, and `direct_angular_force.cu`, four remaining critical-path bottlenecks dominated cold Linux CUDA builds (CUDA 12.9.86, `sm_120`, Release):

1. **AOT `shard_1.cu` (`dddp`) compiled in 1,809.8s (30m 10s)** — becoming the single slowest translation unit in the repository, even though `dddp` force (36.6s), `psss` (33.3s), `rys_value_dddp` (3.6s), and `fsdp` (2.5s) combined took only ~76s.
   - Root cause: `python/generativeqc_compiler/integral/lowering/dispatch.py` substituted `GENERATIVEQC_PAIR_UNROLL` across the concatenated force+Fock source using `plan.schedule.unroll_pair_terms` (the force schedule, `True`), silently overwriting `fock_plan.schedule.unroll_pair_terms` (`False` on `sm_120` `dddp`, `dpdp`, `ddpp`, `dddd`, and `ddds`).
   - Simultaneously, `python/generativeqc_compiler/integral/lowering/fock_tiled.py` (`_emit_subgroup_fock_consumer_cuda`) hardcoded `#pragma unroll` on its three `local_component < components_per_lane` loops (`21` iterations for `dddp`/`dpdp`, `14` for `ddds`).
   - For `dddp`, this produced an unintended `21 x 128 x 8 = 21,504x` unroll expansion across the eight `__global__` Fock kernels (248,683 PTX lines), stalling `cicc`/`ptxas` for ~28.9 minutes and inflating `dddp` Fock register/stack usage to `246-251` registers and `456-472` bytes of stack spill.
2. **Pruned CUDA host archives serialized all `generativeqc` object compilation behind `generativeqc_direct_native`**:
   - `cmake/GenerativeQCCudaArchive.cmake` wrapped `nvprune` in `add_custom_target(${target}_host_artifact DEPENDS "${archive}")` and attached `add_dependencies(${target}_host ${target}_host_artifact)`.
   - Because CMake/Ninja promotes `UTILITY` target dependencies of linked libraries into `cmake_object_order_depends_target_generativeqc`, all 149 `.cu.o` files in `generativeqc` (including `df_source_kernels.cu`, `one_electron_derivatives.cu`, and `df_derivatives.cu`) were blocked from starting until `generativeqc_direct_native`, `generativeqc_native_stationary`, and `generativeqc_gfn2_cuda` finished compiling, device-linking, and pruning (~15-16 minutes of serial critical-path waiting).
3. **Monolithic `src/scf/cuda/df_source_kernels.cu` (~646s, 29 kernels, 320,675 PTX lines)**:
   - Compiled both the `generated_df_derivative_policy.cuh` derivative kernels (3 kernels, ~132K PTX lines of `axis_polynomial`) and the `generated_df_policy.cuh` value kernels (26 kernels, ~180K PTX lines) inside a single whole-program `.cu` TU.
4. **Redundant `generated/generated_grid_policy.cu` compilation and `--split-compile` omission**:
   - `generated/generated_grid_policy.cu` was listed directly in `generativeqc`, `generativeqc_dft_cuda_tests`, and `generativeqc_cosx_cuda_tests`, compiling the heavy XC/grid kernel TU three times on builds with tests enabled.
   - `cmake/GenerativeQCCuda.cmake` applied `--split-compile` only to `src/scf/cuda/direct_angular_force.cu`, omitting the three generated angular-force partition wrappers introduced in #3546.

## Decision

1. **Honor `fock_plan.schedule.unroll_pair_terms` independently of force schedules (`dispatch.py`, `fock_tiled.py`)**:
   - Resolve `GENERATIVEQC_PAIR_UNROLL` on the force section using `plan.schedule.unroll_pair_terms` and on the Fock/mixed-Fock section using `fock_plan.schedule.unroll_pair_terms` (and `value_plan.schedule.unroll_pair_terms` on value-only Rys classes).
   - Replace hardcoded `#pragma unroll` on the three `local_component` loops in `_emit_subgroup_fock_consumer_cuda` with `GENERATIVEQC_PAIR_UNROLL`. Classes whose Fock schedule sets `unroll_pair_terms: true` (including every class in resource-ledger-pinned `shard_6`) emit byte-identical CUDA source.
2. **Attach `nvprune` via `POST_BUILD` + `BYPRODUCTS` (`cmake/GenerativeQCCudaArchive.cmake`)**:
   - Replace `add_custom_command(OUTPUT ...)` + `add_custom_target(${target}_host_artifact)` + `add_dependencies(${target}_host ${target}_host_artifact)` with `add_custom_command(TARGET ${target} POST_BUILD ... BYPRODUCTS "${archive}")` and `add_dependencies(${target}_host ${target})`.
   - Final host links still depend on `cuda-host/<CONFIG>/${target}.a`, while `cmake_object_order_depends_target_*` no longer blocks downstream `.cu`/`.cpp` compilation.
3. **Partition `src/scf/cuda/df_source_kernels.cu` into disjoint VALUE and DERIVATIVE whole-program TUs (`df_source_kernels.cu`, `cmake/GenerativeQCSources.cmake`)**:
   - Add `GENERATIVEQC_DF_SOURCE_PART_VALUE` and `GENERATIVEQC_DF_SOURCE_PART_DERIVATIVE` macros (both defaulting to `1` for Apple/CuMetal and standalone single-TU builds).
   - Under NVIDIA non-Apple builds (`AND NOT CMAKE_SCRIPT_MODE_FILE`), assign `PART_VALUE=1` to `src/scf/cuda/df_source_kernels.cu` and generate `generated/df_source_derivatives_kernels.cu` (`PART_DERIVATIVE=1`), routing derivative launches through internal `df_source_kernels_partition::launch_*_derivative` helpers while preserving public host ABI symbols and `manifests/cuda_ownership/` regions.
4. **Share `generated/generated_grid_policy.cu` via a single `OBJECT` library (`generativeqc_grid_policy_cuda`)**:
   - Mirror `generativeqc_libxc_semilocal_cuda` by compiling `generated/generated_grid_policy.cu` once into `generativeqc_grid_policy_cuda` (preserving `LINKER_LANGUAGE CXX` fallback for CXX-only codegen probes and the exact `generated/generated_grid_policy.cu` Ninja target required by CI) and reusing `$<TARGET_OBJECTS:generativeqc_grid_policy_cuda>` in `generativeqc`, `generativeqc_dft_cuda_tests`, and `generativeqc_cosx_cuda_tests`.
5. **Propagate `--split-compile` across all angular-force partition wrappers (`cmake/GenerativeQCCuda.cmake`)**:
   - Pass `${_generativeqc_direct_angular_force_sources}` rather than only `src/scf/cuda/direct_angular_force.cu`.

## Rejected alternatives

- **Marking `generated_sm120_dddp_subgroup_fock_task` or `component_value` `__noinline__`**:
  Measured on CUDA 12.9.86 `sm_120`: honoring `fock_schedule.unroll_pair_terms=false` alone achieved 138.3s (82.2s under `sccache`/Ninja Release flags) vs 137.0s with `__noinline__`, while avoiding device call overhead and cleanly fixing the underlying unroll-schedule bug.
- **Splitting `df_source_kernels.cu` `PART_VALUE` (`Math=0..3`) into 4 separate non-RDC TUs**:
  Rejected because the `Math=0..3` kernels share ~72K PTX lines of `static __device__` `generated_df::{orbital_g,auxiliary_h,auxiliary_g}::axis_polynomial` helpers; non-RDC splitting would duplicate those cubins 4x (~100 MiB object growth / wheel bloat). The 2-way `VALUE` / `DERIVATIVE` split avoids duplicating the 89.6K-line `auxiliary_h_derivatives` or 72K-line value evaluators (+0.6 MiB / +1.5% total object delta) while cutting peak work and exposing concurrency.
- **Re-sharding AOT shells or changing `GENERATIVEQC_AOT_SHARDS` from 8**:
  Rejected because `tests/python/test_direct_jk_aot_resource_ledger.py` and `manifests/maintenance/direct_jk_aot_resource_ledger.json` pin `GENERATIVEQC_AOT_SHARDS=8` and `shard_6`'s exact source/cubin identity. Fixing the unroll bug shrinks `shard_1` by 22x with zero shard-map churn and byte-identical `shard_6.cu`.

## Invariants

- `generativeqc_generated_shell_sm120_shard_6.cu` remains 100% byte-identical to `origin/master`, preserving `manifests/maintenance/direct_jk_aot_resource_ledger.json`.
- `dddp` force and `rys_value_dddp` kernels preserve identical `REG`/`STACK`/`SHARED` resource counts; all `unroll_pair_terms: true` classes emit byte-identical CUDA source.
- `cmake_object_order_depends_target_*` for targets linking a pruned CUDA host archive must never depend on `*_host_artifact` or `cuda-host/`. Both `Ninja` and `Ninja Multi-Config` incremental, no-op, wheel, and compression contracts remain enforced.
- `df_source_kernels.cu` preserves single-TU compilation by default, zero kernel overlap (26 value + 3 derivative = 29 unique kernels), identical exported host `T` symbols, and existing `manifests/cuda_ownership/` region anchors.
- `cmake --build --target generated/generated_grid_policy.cu` remains valid in both CUDA and CXX-only codegen probes.

## Evidence

Measured locally on `node3` (NVIDIA CUDA 12.9.86, `sm_120`, Release `-O3`, `sccache 0.16.0` cold cache misses, `sccache --show-stats` captured before and after):

| Metric | Before (`origin/master` `4b83adc49f` / Dec 7 cold build) | After | Delta |
| :--- | ---: | ---: | ---: |
| `generativeqc_generated_shell_sm120_shard_1.cu.o` compile time | 1,809.8s (30m 10s) | **82.16s (1m 22s)** | **22.0x faster (-28.8m)** |
| `shard_1.cu.o` object size | 8.2 MiB | **5.4 MiB** | **-34%** |
| `dddp` Fock ordinary/persistent registers | `REG:246-251` | **`REG:96-100`** | **-150 regs** |
| `dddp` Fock streaming/work_streaming registers & stack | `REG:168 STACK:456-472` | **`REG:108-110 STACK:168`** | **-58 regs, -64% stack** |
| `shard_6.cu` byte diff vs `origin/master` | — | **0 bytes (`cmp` exit 0)** | Preserved |
| `cmake_object_order_depends_target_generativeqc` `*_host_artifact` deps | 3 (`direct_native`, `native_stationary`, `gfn2_cuda`) | **0** | Eliminates ~15-16m serial wait |
| `df_source_kernels` compile TUs (`VALUE` / `DERIVATIVE`) | 1 TU (`645.9s`, 39 MiB, 29 kernels) | 2 TUs (`558.95s` / `93.13s`, 34 + 5.6 MiB, 26 + 3 kernels, 0 overlap) | -87s critical path, 0 dupes |
| `generated_grid_policy.cu.o` builds with tests enabled | 3 targets | **1 shared `OBJECT` library (`253s`, 14 MiB)** | Eliminates 2x redundant compiles (~506 CPU-s) |

Verification suites passed:
- `python3 tools/check_scf_structure.py`: 271 shared SCF modules, 0 errors.
- `tests/python/test_cuda_host_archive.py` (with real `nvcc 12.9.1`, `nvprune`, `sccache 0.16.0`, Ninja + Ninja Multi-Config + wheel + compression + non-blocking barrier regression): 22 passed.
- `tests/python/test_direct_native_build.py` (all 7 architecture/device-link configurations, including `df_source_kernels` partition, `generativeqc_grid_policy_cuda`, and non-blocking `generativeqc` barrier): 7 passed.
- `tests/python/test_cuda_ownership.py`, `test_ddds_fock_arithmetic.py`, `test_direct_jk_aot_resource_ledger.py`, `test_integral_contracts.py`, `test_codegen_schedules.py`, `test_codegen_production.py`, `test_native_stationary_build_options.py`, `test_ci_cuda_resource_split.py`: 522 passed, 3 skipped.
- `ruff check`, `ruff format --check`, and `clang-format --dry-run --Werror`: clean.
- Local Slurm RTX 5090 (`node3`) was occupied by an existing active job during verification; real-GPU archive/AOT tests run on GitHub Actions CI.

## Consequences

- Cold multi-core GPU build critical path drops from ~30.4 min (`shard_1` + serialized `direct_native -> generativeqc`) to ~13-14 min (`direct_force_fallback_kernels` / `shard_6`), more than halving wall-clock time on top of #3535 and #3546.
- No extra permanent `.cu` source files are added under `src/`; Apple/CuMetal and standalone single-TU builds remain unchanged.

## Revisit when

- `df_source_kernels.cu` `PART_VALUE` (`Math=0..3`) is migrated into an RDC/device-linked library (allowing safe 4-way `Math` partitioning without duplicating the 72K-line value evaluators) or exceeds ~10 minutes.
- `direct_force_fallback_kernels.cu` (~13.4m) or `shard_6.cu` (~13.0m) becomes the next target for cold-build reduction.

## References

- `.agents/notes/implemented/performance/2026-12-04-direct-cuda-tu-partition-and-constexpr-pruning.md` (PR #3535)
- `.agents/notes/implemented/performance/2026-12-04-angular-force-partition-cli-parallel-and-shards.md` (PR #3546)
- `cmake/GenerativeQCCudaArchive.cmake`
- `cmake/GenerativeQCCuda.cmake`
- `cmake/GenerativeQCSources.cmake`
- `cmake/GenerativeQCGeneratedSources.cmake`
- `cmake/GenerativeQCTests.cmake`
- `python/generativeqc_compiler/integral/lowering/dispatch.py`
- `python/generativeqc_compiler/integral/lowering/fock_tiled.py`
- `src/scf/cuda/df_source_kernels.cu`
