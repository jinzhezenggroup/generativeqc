# Decision: Fail-closed `PrecisionSchedule` enforcement in dynamic TensorIR lowering

Status: implemented
Date: 2026-12-04

## Problem

Production DF-CCSD and DF-Lambda CUDA solvers already lower FP32 auxiliary
warmup graphs via `generativeqc_compiler.tensor.precision.lower_precision` and
enable them by default when `cc::default_df_ccsd_mixed_precision(nocc, nvir)`
holds (`src/methods/rccsd_method.cpp`, `src/methods/df_ccsdt_force.cu`), always
switching permanently to strict FP64 with fresh DIIS/GMRES and independent FP64
replay. However, the compiler middle-end contract had three remaining gaps that
kept `precision-placement` at `represented` in
`manifests/maintenance/compiler_optimization_ledger.json`:

1. `tensor.native_dynamic_cuda.emit_cuda_program`,
   `emit_ordered_batch_accumulation`, and `native_dynamic_common.arena_plan`
   checked only raw node `dtype` strings (`{"float32", "float64"}`) without
   calling `tensor.precision.describe_precision(...)`, allowing an unqualified
   or provenance-stripped FP32 `Program` to bypass `lower_precision`.
2. `tensor.native_dynamic_cpu.emit_cpu_function` emitted `double*` storage
   without explicitly rejecting non-FP64 floating storage.
3. Unlike `tools/generate_df_occupied_triples.py`, neither
   `tools/generate_df_ccsd_hoisted.py` nor `tools/generate_df_lambda.py`
   resolved or published `PrecisionSchedule` / `precision_request` identities in
   their generated CUDA headers, and `GENERATIVEQC_RCCSD_GENERATOR_INPUTS` in
   `cmake/GenerativeQCGeneratedSources.cmake` omitted `tensor/precision.py` and
   `common/precision.py`.

## Decision

1. Add `validate_dynamic_precision_schedule(program)` to
   `python/generativeqc_compiler/tensor/native_dynamic_common.py` (re-exported
   from `native_dynamic.py`) and invoke it in `arena_plan`,
   `emit_cuda_program`, and `emit_ordered_batch_accumulation`.
   - Uniform FP64 programs return `describe_precision(program)`.
   - Any uniform FP32 dynamic program must carry an intact `lower_precision`
     `precision_request_identity`, `strict_audit_dtype == "float64"`,
     `audit_owner == "method-controller"`, explicit qualification for every
     live computed `float32` value, and (for externally narrowed inputs) a
     distinct 64-hex `fp64_source_equation` paired with a matching
     `native_precision_boundary`.
2. Reject non-FP64 floating storage fail-closed in
   `tensor.native_dynamic_cpu.emit_cpu_function`.
3. Add `resolve_warmup_precision_schedule(program, expected_qualification=...)`
   to `python/generativeqc_compiler/cc/df_mixed_precision.py`, wire both
   `tools/generate_df_ccsd_hoisted.py` and `tools/generate_df_lambda.py` to
   resolve and emit `mixed_auxiliary_precision_schedule_identity`,
   `mixed_auxiliary_precision_request_identity`,
   `mixed_auxiliary_source_equation_hash`, and
   `mixed_auxiliary_precision_qualification`, and add `common/precision.py` and
   `tensor/precision.py` to `GENERATIVEQC_RCCSD_GENERATOR_INPUTS`.
4. Promote `precision-placement` for `CCSD(T)` / `cuda` from `represented` to
   `production` in `manifests/maintenance/compiler_optimization_ledger.json`,
   keeping `CCSD(T)/cpu` and `HF`/`DFT`/`MP2` at `represented` and keeping the
   occupied-triples W FP32 candidate explicitly marked opt-in.

## Rejected alternatives

- **Promoting the ledger row without wiring emitter enforcement:** Would leave
  `native_dynamic_cuda` accepting arbitrary unqualified FP32 DAGs, making
  `tensor.precision` descriptive rather than an enforced compiler gate.
- **Promoting `CCSD(T)/cpu` or `HF`/`DFT`/`MP2`:** Dynamic CPU TensorIR
  remains strictly FP64 and non-CCSD(T) methods do not yet run production
  `tensor.precision`-governed reduced-precision lowering.
- **Changing C++ diagnostic struct layouts in `src/cc/`:** Unnecessary for
  compiler/header provenance enforcement and would churn synthetic mock headers
  in ownership tests without changing runtime numerical contracts.

## Invariants

- Reduced-precision dynamic CUDA emission, ordered FP32->FP64 accumulation, and
  FP32 symbolic arena planning must always pass `describe_precision(program)`
  and fail closed when qualification, `strict_audit_dtype="float64"`,
  `precision_request_identity`, or `fp64_source_equation` provenance is missing
  or tampered.
- `native_dynamic_common.py` and `cc/df_mixed_precision.py` must stay usable
  under `python3 -S` without NumPy or runtime imports.
- Lower precision remains an execution schedule only; strict FP64 switch,
  fresh DIIS/GMRES, and independent FP64 replay stay owned by the method
  controller.

## Evidence

- `python3 tools/check_compiler_optimization_ledger.py`
- `python3 tools/check_compiler_structure.py`
- `pytest` on `test_compiler_optimization_ledger.py`,
  `test_optimization_adoption_boundaries.py`, `test_tensor_precision.py`,
  `test_df_cc_mixed_precision.py`, `test_df_lambda_mixed_precision.py`,
  `test_df_occupied_triples.py`, `test_tensor_native_arena.py`
- `python3 -S` verification of `generate_df_ccsd_hoisted.py` and
  `generate_df_lambda.py` plus `nvcc -arch=sm_120` compilation via `sccache`.

## Consequences

- Every production DF-CCSD(T) CUDA mixed-precision generator (`df_ccsd_hoisted`,
  `df_lambda`, `df_occupied_triples`) now publishes compiler-verified
  `PrecisionSchedule` identities.
- Any future dynamic TensorIR consumer that introduces FP32 execution must go
  through `tensor.precision.lower_precision` with explicit qualification and
  controller-owned FP64 audit.

## Revisit when

- Dynamic CPU TensorIR or another method family (`HF`, `DFT`, `MP2`) adopts
  production `tensor.precision`-governed lowering with strict FP64 audit gates.
- Retained endpoint benchmark receipts justify moving a concrete cell from
  `production` to `benchmark-qualified`.

## References

- Issue #3472
- `python/generativeqc_compiler/tensor/native_dynamic_common.py`
- `python/generativeqc_compiler/tensor/native_dynamic_cuda.py`
- `python/generativeqc_compiler/tensor/native_dynamic_cpu.py`
- `python/generativeqc_compiler/cc/df_mixed_precision.py`
- `tools/generate_df_ccsd_hoisted.py`
- `tools/generate_df_lambda.py`
- `manifests/maintenance/compiler_optimization_ledger.json`
