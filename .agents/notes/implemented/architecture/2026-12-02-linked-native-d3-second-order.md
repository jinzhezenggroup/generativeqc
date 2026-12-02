# Decision: Execute default D3(BJ) second-order curvature via linked native AOT kernels

Status: implemented
Date: 2026-12-02

## Problem

`NativeD3SecondOrder` in `python/generativeqc/d3_hessian.py` (used by
`compose_second_order` and `calculator.py` for unlinked/variable-coefficient
D3(BJ) second-order composition) always called `compile_d3_bj` and
`NativeTensorProgram(..., compiler=CppCompilerAdapter(...))`, invoking an
external C++ compiler at runtime per molecule/geometry even though
`libgenerativeqc.so` already links the compiler-generated `d3_response` scalar
AD kernels (`src/dft/dispersion/d3_response.hpp`).

## Decision

Expose `generativeqc_d3_bj_hvp_workspace_bytes_v1` and `generativeqc_d3_bj_hvp_v1`
in `src/api/c_api_d3.cpp`, evaluating uncut two-body D3(BJ) Hessian-vector
products in O(natoms) linear host workspace using `d3_response::{weights_for_atom,
local_response, cn_pullback}` and the pinned Grimme D3 tables (`d3_host_tables()`).
Update `NativeD3SecondOrder` so the default (`compiler=None`) path binds directly
to `generativeqc_d3_bj_hvp_v1` with zero runtime code generation or external
compiler invocation, while preserving the explicit `compiler=...` path for
caller-supplied compiler-AD workflows and cross-checking.

## Rejected alternatives

- Keeping implicit `CppCompilerAdapter` JIT compilation as the default in
  `NativeD3SecondOrder`: violates #2227 R3.3/R6.5 (no implicit runtime
  compiler/toolchain for built-in AOT production execution).
- Deleting the explicit `compiler=...` parameter: retains explicit compiler-AD
  cross-checks and custom compiler adapter tests per #2227's intentional
  compiler boundary.

## Invariants

- Default `NativeD3SecondOrder` and `compose_second_order` never invoke
  `compile_d3_bj`, `NativeTensorProgram`, or an external C++ compiler.
- Transactional error handling: workspace refusal (`OUT_OF_MEMORY`), invalid
  inputs, or nonfinite outputs leave the caller's output buffer untouched.
- All existing budget gates (`max_generation_bytes`, `max_workspace_bytes`,
  `max_work`, `output_budget_bytes`), identity hashing (bound to spec, pinned
  D3 table/radii hashes, elements, and coordinates), and isolated-atom zero
  curvature remain preserved.

## Evidence

- Native C++ test `test_d3_bj_hvp_c_api` in `tests/native/test_d3_public_variants.cpp`
  (Richardson-extrapolated central-difference parity < 1e-10, exact and
  one-byte-short workspace refusal, isolated-atom zero curvature).
- Python tests in `tests/python/test_d3_second_order.py`,
  `tests/python/test_d3_public_second_order.py`,
  `tests/python/test_global_hybrid_uks_d3_second_order.py`, and
  `tests/python/test_host_ks_nuclear_hessian.py`, including direct parity (< 2e-11)
  against the explicit compiler-AD TensorIR oracle with runtime compiler/codegen
  monkeypatched to fail.

## Revisit when

Second-order D3 support extends beyond uncut two-body BJ (e.g. switched cutoffs
or ATM curvature in `d3_hessian.py`); `d3_response.hpp` already supports switched
cutoffs and ATM when a dedicated model descriptor is qualified.

## References

- #2227 R3.3, R6.5; `src/api/c_api_d3.cpp`; `src/dft/dispersion/d3_response.hpp`;
  `python/generativeqc/d3_hessian.py`; `tests/native/test_d3_public_variants.cpp`;
  `tests/python/test_d3_second_order.py`.
