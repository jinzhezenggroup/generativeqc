# Decision: Outline cold high-order Dual3 force fallback and retain optimizer-constant / non-LTO policies

Status: implemented
Date: 2026-12-04

## Problem
A full `cuobjdump --dump-resource-usage` audit of CUDA 12.9.86 `sm_120` Release
Direct-SCF targets (`generativeqc_direct_rys`, `generativeqc_direct_angular_force`,
and `generativeqc_direct_native/cmake_device_link.o`) showed:

1. `direct_rys_values.cu.o` (93 kernels, max `STACK=624 B`, 0 `REG=255`) and
   `direct_rys_derivatives.cu.o` (55 kernels, max `STACK=1,440 B`, 0 `REG=255`)
   were already well-bounded.
2. In contrast, `direct_angular_force.cu.o` (`17.70 MB`) had `STACK=32,336–48,112 B`
   and `REG=255` across all 24 `two_electron_force_quartet_kernel<Unrestricted, 7..12, Mode>`
   instantiations, and `generativeqc_direct_native/cmake_device_link.o` (`79.58 MB`,
   1,606 functions) had `STACK=59,680–60,952 B` on `bounded_direct_shell_quartet_kernel`.
   Root cause: in `src/scf/cuda/direct_force_quartet.cuh`, the hot `Order 7..11`
   shared-response path (`contracted_direct_shared_response_gradient`) was already
   `__noinline__`, whereas the cold `Dual3` 55-class fallback
   (`dispatch_contracted_eri_cartesian_source_shell_class<AngularOrder, Dual3>`)
   was `inline`. NVCC therefore duplicated the `Order 7..12` `Dual3` switch inside
   every `(Unrestricted, Mode, RadialOperator)` caller and stacked its ~12 KiB
   frame on top of the `shared_response` callee's stack frame.
3. Two additional candidate compiler flags on `generativeqc_direct_native`
   required empirical evaluation on CUDA 12.9.86 `sm_120`:
   - scoping or removing `-Xptxas=--disable-optimizer-constants`, and
   - enabling device LTO (`code=lto_120` + `nvcc -dlink -dlto`).

## Decision
1. **Outline cold `AngularOrder >= 7` `Dual3` fallback in `src/scf/cuda/direct_force_quartet.cuh`**:
   - Add `__device__ inline __noinline__ evaluate_high_order_direct_force_cartesian_dual3<AngularOrder>`
     (constrained by `static_assert(AngularOrder >= 7U && AngularOrder < detail::kDirectQuartetAngularOrderCount)`).
   - Route the `AngularOrder >= 7` `Dual3` fallback sites in
     `contract_two_electron_force_quartet_subtile_scaled`,
     `contract_two_electron_force_quartet_subtile_range_impl`, and
     `contract_two_electron_force_quartet_subtile_rsh` through this helper.
   - Leave all `AngularOrder < 7` sites untouched (inline) so low-order hot paths
     and `two_electron_force_psss_resident_bra_kernel` (`REG=128`) are completely
     unaffected.
2. **Retain `-Xptxas=--disable-optimizer-constants` on `generativeqc_direct_native`**
   (do not remove or per-arch scope it).
3. **Reject `-dlto` (`code=lto_120` + `-dlink -dlto`) on `generativeqc_direct_native`**.

## Rejected alternatives
- **Removing or `sm_120`-scoping `-Xptxas=--disable-optimizer-constants` on `generativeqc_direct_native`**:
  Measured on 4 representative `direct_native` TUs (`direct_bounded_dddd.cu`,
  `direct_order_seven_force.cu`, `direct_md_j.cu`, `direct_schwarz_kernels.cu`)
  with CUDA 12.9.86:
  - On `sm_80` without the flag, just those 4 TUs emitted `97,184 B` across 140
    functions into `CONSTANT[2]` (exceeding the 64 KiB device-link hardware bank),
    confirming the cross-arch safety requirement.
  - On `sm_120`, removing the flag produced **identical** total registers
    (`sum_REG=17,702`, `max_REG=254`) and stack (`sum_STACK=276,968 B`,
    `max_STACK=21,600 B`), only 8 functions used `CONSTANT[2]` (`616 B` total),
    and `dlink.o` grew slightly by `+6,848 B` (`6,252,568 B -> 6,259,416 B`).
    Zero gain on `sm_120`, unnecessary multi-arch risk.
- **Enabling CUDA 12.9 `-dlto` on `generativeqc_direct_native`**:
  Measured on the exact same 4 `direct_native` TUs on `sm_120`:
  - Incompatible with `sccache 0.16.0` (the repository's required compiler
    cache): fails with `fatbinary fatal: Could not open input file '*.ltoir'`.
  - With direct `nvcc` (uncached diagnostic measurement): serial `nvlink -dlto`
    wall time jumped **30.6x** (`8.0s -> 245.0s`), `nvlink` peak RSS jumped
    **6.18x** (`209 MiB -> 1,290 MiB` for just 4 small TUs, risking OOM on
    16 GiB CI runners for the full 16-TU archive), `dlink.o` grew **+27.6%**
    (`6,252,568 B -> 7,980,712 B`), and `max_STACK` worsened **+14.5%**
    (`21,600 B -> 24,736 B`; `sum_STACK` `276,968 B -> 283,352 B`). Although
    `max_REG` fell (`254 -> 198`), moving all optimization into one uncacheable
    serial link step with 6x RSS and +28% size is a severe regression.
- **Outlining `AngularOrder < 7` or outer `contract_bounded_direct_force_subtile_scaled`**:
  Previously rejected in Wave 1 because outlining bounded force loops bloated
  `direct_force_fallback_kernels.cu.o` (`49 MiB -> 72 MiB`) and `cmake_device_link.o`
  (`+3 MiB`). Outlining only the cold `AngularOrder >= 7` `Dual3` callee avoids
  that failure mode completely and shrinks every artifact.

## Invariants
- Exact same `dispatch_contracted_eri_cartesian_source_shell_class<AngularOrder, Dual3>`
  numerical evaluation; zero algorithmic or precision changes.
- All `AngularOrder < 7` kernels remain inline with identical `cuobjdump`
  resource usage (including `REG=128` on `two_electron_force_psss_resident_bra_kernel`).
- Compatible with both whole-program (`CUDA_SEPARABLE_COMPILATION=OFF`,
  `direct_angular_force`), device-linked (`CUDA_SEPARABLE_COMPILATION=ON`,
  `direct_native`), and Apple/CuMetal (`__device__ inline __noinline__`, matching
  `contracted_direct_shared_response_gradient`).

## Evidence
Local CUDA 12.9.86 `sm_120` Release measurements (`sccache 0.16.0` verified):

- **`direct_angular_force.cu.o` (single-TU comparison)**:
  - Compile time: `908.4s -> 737.4s` (**-171.0s / -18.8%**)
  - Object size: `17,697,784 B -> 15,104,216 B` (**-2.59 MB / -14.7%**)
  - `Order=7..11` `two_electron_force_quartet_kernel` `STACK`:
    - `Order=11`: `48,112 B -> 36,160 B` (**-11,952 B / -24.8%**)
    - `Order=10`: `44,480 B -> 32,496 B` (**-11,984 B / -26.9%**)
    - `Order=9`: `38,688 B -> 26,672 B` (**-12,016 B / -31.1%**)
    - `Order=8`: `36,400 B -> 24,352 B` (**-12,048 B / -33.1%**)
    - `Order=7`: `32,336 B -> 20,256 B` (**-12,080 B / -37.4%**; `CONSTANT[2]` `108 B -> 36 B`)
  - `Order=12` `REG`: `255 -> 244–245`
- **`generativeqc_direct_native`**:
  - `cmake_device_link.o` size: `79,579,664 B -> 72,674,640 B` (**-6.90 MB / -8.7%**)
  - `cmake_device_link.o` link time: `105.7s -> 93.5s` (**-11.5%**)
  - `bounded_direct_shell_quartet_kernel` `STACK`: `60,952 B -> 53,352 B` (**-7,600 B / -12.5%**)
- **Combined single-arch (`sm_120`) binary reduction**: **-9.50 MB (-9.8%)**
  (projects to ~57 MB across 6-arch release wheels).

## Consequences
- Cuts binary size, device-link time, compile time, and per-thread local-memory
  stack on high-order direct force kernels with a ~35-line header helper and
  zero changes to low-order hot paths.

## Revisit when
- `sccache` adds full `.ltoir` caching support AND `nvlink -dlto` supports
  parallel multi-threaded codegen without 6x RSS / +28% size regressions.
- High-order (`Order >= 7`) Cartesian fallback is retired in favor of Rys
  derivative kernels for all shell classes.

## References
- `src/scf/cuda/direct_force_quartet.cuh`
- `cmake/GenerativeQCCuda.cmake`
- `.agents/notes/implemented/performance/2026-12-04-angular-force-partition-cli-parallel-and-shards.md`
