# Retire Public Python `rks_hessian` Dispatch from `Calculator`

- **Status**: Implemented
- **Refs**: `#2227` (`R3.3`)
- **Date**: 2026-12-02

## Context

All canonical semilocal CPU second-order models (`lda-rks`, `lda-uks`, `pbe-rks`, `pbe-uks`, Cartesian and spherical, with or without D3(BJ)) and all admitted CUDA second-order models are now owned by the linked native CPU/CUDA Hessian controllers (`_native_cpu_hessian` and `_native_hessian`). However, `Calculator` still retained three legacy fallback doors into the Python `rks_hessian` / `NativeRKSResponse` controller:

1. `public_rks_second_order` in `Calculator.__init__` still accepted `self._representation_name == "cartesian"` even when `_native_cpu_second_order`, `_composite_rks_second_order`, and `_cuda_rks_second_order` were all `False`.
2. `Calculator.hessian` only rejected `not use_native_cpu` for spherical or dispersion-corrected CPU semilocal calculators, allowing uncorrected Cartesian LDA/PBE calls with unsupported `strategy` (e.g., `"block"`, `"blocked"`) or `block_size > 4` to escape to `rks_hessian.rks_hessian`.
3. `Calculator.hessian_vector_product`, `Calculator.hessian`, and `Calculator._run_public_rks_second_order` still imported `rks_hessian.rks_hvp`, `rks_hessian.rks_hessian`, and `rks_response.NativeRKSResponse`.

## Decision

- Require an admitted owner (`_native_cpu_second_order`, `_composite_rks_second_order`, or `_cuda_rks_second_order`) in `public_rks_second_order`.
- Fail closed in `Calculator.hessian` for every `_native_cpu_second_order` calculator when `not use_native_cpu` (matching the existing spherical/corrected refusal contract).
- Remove `rks_hvp`, `rks_hessian`, and `NativeRKSResponse` dispatch from `Calculator`; `_run_public_rks_second_order` now exclusively serves admitted CPU composite second-order models (CPU `WB97M-V` and explicit full-range hybrid `MethodIR`) and refuses CUDA or non-composite entry.
- Retain standalone `rks_hessian.py`, `rks_hessian_directional.py`, `rks_hessian_integrals.py`, and `rks_response.py` for explicit reference/oracle and standalone response consumers.
