# Decision: Libxc Maple `GGA_X_WPBEH` Cutover and Complex TensorIR Real-Split Lowering

Status: implemented
Date: 2026-12-24

## Problem

Two compiler-side items on the periodic/materials roadmap (Issue #805) remained incomplete after runtime periodic HSE06 and Bloch $k$-point execution landed:

1. **P6.2 (`GGA_X_WPBEH` compiler ownership)**: `MethodSpec("HSE06")` still carried a `GGA_X_PBE` placeholder with weight `3/4` rather than the actual screened Heyd-Scuseria-Ernzerhof exchange decomposition (`1 * GGA_X_WPBEH_0 - 1/4 * GGA_X_WPBEH + 1 * GGA_C_PBE`), and the compiler's symbolic/Libxc Maple importer lacked `erfcx` / `e1_scaled` unary ops and pinned `gga_x_wpbeh.mpl` / `scaling.mpl` sources.
2. **P4.2 (Complex TensorIR)**: Periodic Bloch Fock construction, Fourier transforms, and $k$/$q$-point linear response require complex-valued tensors, Hermitian symmetry, and Brillouin-zone index spaces, whereas `generativeqc_compiler.tensor` only supported real floating/control dtypes (`float32`, `float64`, `int64`, `bool`) and real index-permutation symmetries.

## Decision

1. **Libxc Maple `GGA_X_WPBEH` cutover**:
   - Pin Libxc 7.0.0 `gga_x_wpbeh.mpl` and `scaling.mpl` in `upstream/libxc/7.0.0/` and `upstream/manifest.json` (`rsh` collection), regenerated through `tools/source_registry.py`.
   - Extend `integral/expr.py`, `common/array_graph.py`, `xc/precision.py`, and `xc/libxc_maple.py` with `erfcx` and `e1_scaled` unary primitives and closed-form symbolic derivatives (`d/du erfcx(u) = 2*u*erfcx(u) - 2/sqrt(pi)` and `d/du e1_scaled(u) = e1_scaled(u) - 1/u`), keeping pure-Python overflow-safe scalar evaluators in `common/special_functions.py` to preserve the strict `common -> integral` layer boundary.
   - Implement `xc/wpbeh_maple.py` (`GGA_X_WPBEH` and `GGA_X_WPBEH_0`) and migrate `MethodSpec("HSE06")` and all runtime consumers (`python/generativeqc/calculator.py`, `python/generativeqc/ks.py`, `src/methods/dft_method.cpp`, `tests/python/test_periodic_hse06.py`) directly with no backward-compatibility placeholder alias.

2. **Complex TensorIR with `lower_complex_to_real`**:
   - Extend `tensor/types.py`, `tensor/ir.py`, and `tensor/interpreter.py` with `complex64`/`complex128` dtypes, `kpoint`/`qpoint` index-space kinds, Hermitian/anti-Hermitian `Symmetry(..., conjugate=True)` (omitted from `spec_to_payload` when `False` so existing real TensorIR hashes remain invariant), and explicit `conjugate`, `real`, `imag`, `complex_compose` primitives plus complex `einsum`/`exp`/elementwise/structural ops.
   - Add `tensor/complex_lowering.py` (`lower_complex_to_real`, `split_complex_feeds`, `combine_complex_outputs`) to lower complex TensorIR programs into the shared real TensorIR so existing real interpreters and C/CUDA emitters execute complex periodic graphs without duplicating backend passes.

## Rejected alternatives

- **Keeping `GGA_X_PBE` (`3/4`) in `MethodSpec("HSE06")` with a runtime-only special case**: Violates compiler single-source-of-truth for MethodIR and leaves the screened short-range exchange expression uncompilable and un-differentiable in the XC compiler.
- **Building a separate `ComplexProgram` IR or duplicating CPU/CUDA backends for complex kernels**: Doubles pass and emitter maintenance; real-split lowering reuses all existing real TensorIR validation, fusion, and backend emission while keeping complex semantics first-class at the IR boundary.

## Invariants

- `common/` must never import `integral/` (`tools/check_compiler_structure.py`).
- `spec_to_payload` must omit `"conjugate"` when `Symmetry.conjugate is False` so existing real TensorIR artifact hashes do not drift.
- `Symmetry(..., conjugate=True)` is rejected on non-complex dtypes, and implicit complex-to-real casts and ordering comparisons fail closed (requiring explicit `real_part`/`imag_part`).
- `GGA_X_WPBEH` / `GGA_X_WPBEH_0` source provenance must stay pinned in `upstream/manifest.json` and `manifests/libxc/7.0.0/rsh-manifest.json`.

## Evidence

- `tools/source_registry.py verify`, `tools/check_compiler_structure.py` (702 modules, 0 errors), and `tools/check_public_api_docstrings.py` pass.
- `tests/python/test_wpbeh_maple_cutover.py` verifies `GGA_X_WPBEH` / `GGA_X_WPBEH_0` energy, gradient, and second derivatives across small-$w$, mid-$w$, asymptotic $w > 14$, ramp $1 < s < 15$, and saturated $s > 15$ branches for both unpolarized and spin-polarized inputs.
- `tests/python/test_complex_tensorir.py` verifies Bloch Fock Fourier transforms, Hermitian symmetry validation, `lower_complex_to_real` numerical parity (`< 1e-13`), and real CPU code emission (`emit_cpu`).
- `tests/python/test_periodic_hse06.py` verifies end-to-end native periodic HSE06 execution with the new MethodIR composition.

## Consequences

- Complex TensorIR programs lower cleanly to real TensorIR with `2x` real-array representation for complex tensors; native interleaved-complex BLAS/cuBLAS lowering remains a clean future optimization without changing the IR.

## Revisit when

- A compiled periodic CUDA or CPU TensorIR backend requires direct interleaved-complex `zgemm`/`cuDoubleComplex` lowering instead of real-split lowering.

## References

- Issue #805 (`[Tracking] Periodic/materials roadmap: Cell/PBC, Gamma-point DFT, k-points, stress, hybrids, and phonons`)
- `python/generativeqc_compiler/xc/wpbeh_maple.py`
- `python/generativeqc_compiler/tensor/complex_lowering.py`
