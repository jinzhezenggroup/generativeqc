# Decision: Retire `native-low-order-force` Direct-HF `performance-exception` Family into Compiler-Owned Lowering

Status: implemented
Date: 2026-12-03

## Problem

In `docs/cuda_ownership/direct_hf_retirement.json`, the 9-file `native-low-order-force`
family (`direct_native_psss.cuh`, `direct_force_scatter.cuh`, `direct_force_low_order.cuh`,
`direct_force_low_order_sources.cuh`, `direct_force_order2.cuh`, `direct_force_order3.cuh`,
`direct_force_order4_sources.cuh`, `direct_force_order5_sources.cuh`, and
`direct_force_quartet.cuh`) remained tracked as a `performance-exception` even though
its cached-pair Gaussian geometry, exact RHF/UHF density coefficients, AO normalization,
shell-slot canonicalization, and Weighted IntegralIR force roots were already
compiler-owned. The remaining handwritten scientific glue was split across those headers:

- unique-center atom collection, fourth-center translational recovery, and atom-force
  scatter (`direct_force_scatter.cuh` plus duplicated loops in `direct_force_quartet.cuh`);
- canonical Cartesian component-index flattening across order-2/3/4/5 adapters;
- primitive-pair contraction loops (`direct_native_psss.cuh`, `direct_force_low_order.cuh`,
  `direct_force_order2.cuh`, `direct_force_order3.cuh`, `direct_force_low_order_sources.cuh`);
- hardcoded `LowOrderSourceRoots` / `Order4SourceRoots` / `Order5SourceRoots` shell-class
  dispatch tables.

## Decision

1. **Move Direct-force scatter and translational recovery into `fock_accumulation.py`:**
   `emit_direct_force_scatter()` emits `direct_force_unique_center_atoms`,
   `scatter_direct_force_independent_gradient`, `recover_direct_force_cartesian_gradient`,
   `accumulate_direct_force_unique_center_gradient`,
   `scatter_direct_force_unique_center_step`, and
   `scatter_direct_force_recovered_center` into `generated_direct_fock_accumulation.cuh`,
   alongside the existing compiler-owned Direct-force density and component-weight helpers.
   `direct_pair_materialized_gradient_cuda.py` includes
   `generated_direct_fock_accumulation.cuh` directly, and `direct_force_scatter.cuh` is
   deleted with no shim.
2. **Move canonical component indexing, primitive-pair contraction, and `SourceRoots`
   tables into `weighted_eri_cuda.py`:**
   - `emit_direct_force_weighted_adapters()` emits `canonical_component_index`,
     `contract_weighted_primitive_pairs`, and `LowOrderSourceRoots<ShellClass>` inside a
     second `namespace generativeqc::scf::generated_weighted_eri` block inside the
     `weighted_eri.cuh` include guard.
   - `emit_order4_weighted_header()` and `emit_order5_weighted_header()` emit
     `Order4SourceRoots<ShellClass>` and `Order5SourceRoots<ShellClass>` programmatically
     from the authoritative angular-tuple class lists.
   - `direct_native_psss.cuh` is deleted with no shim.
   - `cmake/GenerativeQCGeneratedSources.cmake` explicitly lists `weighted_eri.py` and
     `weighted_eri_cuda.py` as `DEPENDS` of the weighted-ERI codegen rule.
3. **Reduce the 7 remaining `direct_force_*.cuh` headers to thin runtime task adapters
   and retire `native-low-order-force`:**
   Following the precedent of `direct_fock_order2.cuh` and `direct_fock_quartet.cuh`,
   each remaining header retains only runtime task decoding, Schwarz gating, resident-bra
   lease selection, source-buffer routing, and generated-root dispatch, and is reclassified
   to `role: "runtime"` under `docs/cuda_ownership/files/`. The `native-low-order-force`
   family is removed from `docs/cuda_ownership/direct_hf_retirement.json` (reducing tracked
   Direct-HF scientific families from 5 to 4 and scientific files from 27 to 18).

## Rejected alternatives

- **Keeping `direct_force_scatter.cuh` or `direct_native_psss.cuh` as forwarding shims:**
  Rejected under the pre-1.0 repository invariant against backward-compatibility shims;
  all consumers migrate directly to the compiler-generated headers in the same change.
- **Moving Boys/range-moment numerical policy or resident-bra storage leases into
  `weighted_eri.cuh`:** Rejected to preserve subsystem boundaries.
  `contract_weighted_primitive_pairs` accepts caller-supplied primitive loaders and radial
  moment callbacks so numerical policy (`boys_table.cuh`, `range_moments.hpp`) and runtime
  shared-memory leases remain decoupled from generated Weighted IntegralIR code.
- **Buffering all unique-center source gradients in a `double[3][SourceCount][3]` local
  array inside `direct_force_quartet.cuh`:** Rejected to avoid increasing register
  pressure in high-order (`dddd`, order-7+) kernels; streaming
  `scatter_direct_force_unique_center_step` + `scatter_direct_force_recovered_center`
  preserves the exact register footprint (`double[SourceCount][3]`).

## Invariants

- `emit_direct_force_weighted_adapters()` MUST remain inside the `#ifndef` / `#endif`
  guard of `weighted_eri.cuh` and AFTER the first closing
  `}  // namespace generativeqc::scf::generated_weighted_eri` marker so existing root-body
  slicing and instrumentation hooks in `test_codegen_production.py` and
  `test_direct_low_order_sources.py` stay valid.
- `Order4SourceRoots<15U>` (`ddss`) MUST keep `requires(ShellClass != 15U)` on
  `evaluate_separable` because a one-component ket side has no separable projection.
- `direct_force_low_order_sources.cuh` MUST preserve `PSSS` unique-center ordering in raw
  shell order (`unique_order_atoms`) to remain bitwise identical to the standalone PSSS
  adapter.

## Evidence

- Repository invariant checks:
  - `python3 tools/check_direct_hf_retirement.py` -> `4 families, 18 scientific files`
  - `python3 tools/report_cuda_ownership.py --check` -> `450 files` passed
  - `python3 tools/check_scf_structure.py` -> `270 shared SCF modules; 0 dependency errors`
  - `python3 tools/check_compiler_structure.py` -> `640 compiler modules; 0 dependency errors`
  - `python3 tools/check_public_api_docstrings.py --ruff ruff` -> passed
- Host Python + compiled C++20 probes:
  - 162 passed across `test_direct_hf_retirement.py`, `test_direct_force_structure.py`,
    `test_direct_shell_canonicalization.py`, `test_direct_low_order_sources.py` (bitwise
    parity across all low-order classes), `test_direct_order4_sources.py`,
    `test_direct_force_scheduler_coefficients.py`, `test_psss_fock_retirement.py`,
    `test_codegen_fock_ownership.py`, `test_codegen_production.py`,
    `test_direct_pair_gradient_codegen.py`, `test_direct_shell_derivative_owner.py`.
  - 150 passed across `test_weighted_eri_inputs.py`, `test_weighted_eri_separable.py`,
    `test_direct_reference_force_retirement.py`, `test_direct_range_force_dispatch.py`,
    `test_direct_force_source_screening.py`, `test_direct_force_schedule_composition.py`,
    `test_direct_force_low_memory_host.py`.
  - Native C++20 host probes `test_direct_scalar_separable_host.py` and
    `test_direct_lr_weighted_host.py`: **903 passed, 0 failed** against compiled
    `Order4SourceRoots` / `Order5SourceRoots` and long-range weighted ERI roots.
- Real NVIDIA GeForce RTX 5090 (`sm_120`, CUDA 12.9.86, driver 580.95.05, `sccache 0.16.0`):
  - Full `libgenerativeqc.so` (`sm_120`) built cleanly (`sccache`: 944 compile requests,
    164 cache hits / 39.39% CUBIN hit rate).
  - `test_cuda_hybrid_snapshot.py`, `test_direct_force_grouped_sources_cuda.py`,
    `test_direct_force_scheduling_cuda.py`, `test_direct_force_scaled_numeric.py`:
    **162 passed, 0 failed** against independent PySCF/Libcint oracles across RKS/UKS,
    PBE/PBE0/B3LYP, Cartesian/spherical, bounded/angular/resident/cooperative/materialized
    schedules.
  - `test_direct_pair_materialized_cuda.py`: **1 passed** (compiled `nvcc` native CUDA
    test against `generated_direct_fock_accumulation.cuh`).
  - Complete-endpoint RTX 5090 Direct two-electron parity & timing vs independent Libcint:
    - `H2O/def2-tzvp` (s/p/d/f, exercises `fsss`): `sep_err=9.770e-15`,
      `comb_err=1.199e-14`, `sep_ms=312.99`, `comb_ms=302.53`.
    - `(H2O)4/def2-svp` (96 spherical AOs): `sep_err=4.297e-12`, `comb_err=4.828e-12`,
      `sep_ms=133.43`, `comb_ms=122.38`.

## Consequences

- `src/scf/cuda/` loses 2 handwritten scientific headers (`direct_native_psss.cuh`,
  `direct_force_scatter.cuh`) and shrinks the 7 remaining `direct_force_*.cuh` adapters
  substantially while concentrating all Direct-force scatter, component indexing,
  primitive-pair contraction, and `SourceRoots` tables under
  `python/generativeqc_compiler/integral/`.
- Future changes to Direct-force scatter or shell-class force root bindings only need to
  update `fock_accumulation.py` or `weighted_eri_cuda.py` and regenerate headers.

## Revisit when

- Order-6+ or remaining `native-fock-and-jk` families are retired into compiler-owned
  lowering, allowing further consolidation of `direct_force_quartet.cuh` or elimination of
  legacy standalone `direct_force_low_order.cuh` / `direct_force_order2.cuh` /
  `direct_force_order3.cuh` entrypoints once all host/test callers migrate to
  `direct_force_low_order_sources.cuh`.

## References

- Issue #3472 (Track 3b — Direct-HF `native-low-order-force` retirement)
- Issue #356 (`docs/cuda_ownership/direct_hf_retirement.json`)
- `python/generativeqc_compiler/integral/lowering/fock_accumulation.py`
- `python/generativeqc_compiler/integral/weighted_eri_cuda.py`
