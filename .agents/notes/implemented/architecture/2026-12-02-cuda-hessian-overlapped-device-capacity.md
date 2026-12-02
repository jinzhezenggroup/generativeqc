# Decision: Select CUDA Hessian overlapped device capacity in native resource composition

Status: implemented
Date: 2026-12-02

## Problem

CPU Hessian/HVP headroom was moved into `generativeqc_resource_compose_host_workspace_v1` (#3139),
while `plan_cuda_hessian` in `python/generativeqc/_hessian_resources.py` still computed
`budget.limits()`, applied the explicit wide grid/integral ceiling lift, checked the mandatory
floor against that ceiling, and derived the final response device capacity in Python from
`provisional.peak_bytes` and user limits.

## Decision

Add `effective_device_workspace_ceiling` and `select_overlapped_device_workspace` to
`generativeqc::runtime::resources` and expose them through the private transactional ABI
`generativeqc_resource_compose_device_workspace_v1`. Python's `plan_native_device_workspace`
marshals the SCF-overlapped floor, caller device ceiling, target `device:<id>` space, and wide
opt-in lift flag to the selected native library, validates all returned peak/ceiling invariants,
and fails closed with `NotImplementedError` if the symbol is absent (no portable fallback).
`plan_cuda_hessian` passes the native response capacity and effective ceiling directly into the
composed plan without Python limit or peak arithmetic.

## Rejected alternatives

- Keeping Python `budget.limits()` arithmetic and only calling `generativeqc_resource_compose_v1`:
  leaves a competing Python capacity policy outside the native composer (the exact R2.6 remainder).
- Mutating or weakening the conservative full-primal overlap: subtracting an assumed post-SCF
  release without live native release proofs would undercharge retained device buffers.

## Invariants

- Conservative overlap with every primal SCF/correction phase is preserved.
- Effective device limits account for exact IEEE-754 headroom and `device_reserve_bytes` across
  both aggregate `"device"` and specific `"device:<id>"` caps.
- Wide opt-in (`grid_bytes >= 4 GiB` and `integral_bytes >= 3 GiB`) lifts `ceiling` only to the
  smaller present effective cap across `"device"` and `"device:<id>"`, leaving it unchanged when
  neither limit is set.
- `floor > effective_ceiling` returns status `4` without mutating output and raises `MemoryError`.
- Infeasible mandatory plans publish `UINT64_MAX` in all trailing workspace slots.

## Evidence

- Native C++ unit tests in `tests/native/test_resource_planning.cpp` (`test_overlapped_device_workspace`).
- Python contract tests in `tests/python/test_native_hessian_frontend.py` and
  `tests/python/test_native_resource_planning.py` covering wide/non-wide ceilings, headroom/reserve
  caps, exact and one-byte-short admission, floor-above-ceiling refusal, fail-closed missing ABI,
  and malformed native return rejection.
- Source-matched CPU and RTX 5090 CUDA build + CTest + pytest execution.

## Revisit when

A CUDA derivative provider proves a narrower overlap lifetime or participates directly in a shared
native device lease alongside SCF, backed by live allocator and rollback receipts.

## References

- #2227 R2.6; #3139; `src/runtime/resource_planning.cpp`; `src/api/c_api_resource_planning.cpp`;
  `python/generativeqc/resources_planning.py`; `python/generativeqc/_hessian_resources.py`;
  `docs/user/hessians.md`; `docs/maintainer/resource_planning.md`.
