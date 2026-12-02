# Decision: Compiler-owned F12 two-/three-center geminal primitives and nuclear derivatives (#3198)

Status: implemented
Date: 2026-12-02

## Problem

Explicitly correlated DF-MP2-F12 and CCSD-F12b (`#3197`) require two- and
three-center geminal integrals (`f`, `f/r12`, `f^2`, `grad_1(f).grad_1(f)`) and
their analytic first nuclear derivatives across orbital, OptRI/CABS, and
auxiliary shells (including orbital `g`, auxiliary `h`, and combined-space
`h`/`i`). Adding a standalone F12 integral recurrence or runtime Python
orchestration would duplicate existing DF angular-recurrence algebra and
conflict with the `#2227` native runtime migration.

## Decision

1. **Share Gaussian center binding without altering Coulomb/range behavior**:
   Factor `bind_eri_centers` out of `make_eri_geometry` in
   `src/integrals/eri_geometry.hpp` while preserving `PositiveFullRangeMoments`
   and all existing four-center/DF call contracts.
2. **Add host/device FP64 radial geminal moment providers**:
   Implement elementary Gaussian geminal Hermite moments ($e^{-z r_{12}^2}$,
   $e^{-z r_{12}^2}/r_{12}$, $r_{12}^2 e^{-z r_{12}^2}$) in
   `src/integrals/f12_geometry.hpp` and the six-Gaussian Slater-type geminal
   expansion (Psi4 1.11 `MintsHelper::f12_cgtg`, Kahan-compensated across
   linear/quadratic products) in `src/integrals/f12_geminal.hpp`. All moments
   satisfy $dM_n/dT = -M_{n+1}$, matching the existing ERI/DF angular DAG
   contract.
3. **Reuse existing compiler angular DAG and AOT emitters**:
   - Extend `python/generativeqc_compiler/integral/df_values.py`,
     `df_derivatives.py`, and `df_derivatives_cuda.py` with opt-in FP64
     `fitted_geminal`, `cabs_h`, and `cabs_i` domains while keeping all
     existing Coulomb/range-separated/FP32 emission modes byte-identical.
   - Add `python/generativeqc_compiler/integral/f12_df.py` (component-level
     lowering via `build_df_derivative_ir`, `build_df_derivative_kernel`, and
     `ScalarCEmitter`) and `f12_contracted.py` (shared per-primitive radial
     moments across contracted Cartesian/spherical projection terms with
     bounded scalar Kahan accumulation).
4. **Maintain strict `#2227` non-conflict boundary**:
   Do not modify shared runtime admission, resource leases, SCF/response
   controllers, basis catalogs, or CBS transactions in this slice.

## Rejected alternatives

- **Standalone hand-written F12 integral/derivative recurrence**: Rejected per
  `src/integrals/AGENTS.md` and `python/generativeqc_compiler/AGENTS.md`;
  duplicating Gaussian angular differentiation creates a second maintenance
  surface and risks center/normalization drift.
- **Per-component radial moment recomputation inside contracted shells**:
  Rejected because all Cartesian components of a contracted shell share the
  same six-Gaussian radial moments per primitive combination; `f12_contracted.py`
  computes radial moments once per primitive combination and reuses them across
  all projection terms.
- **FP32 fitted-geminal emission**: Rejected without independent cancellation
  qualification; `fitted_geminal=True` fails closed unless `scalar_type == "double"`.

## Invariants

- All 12 existing `emit_df_derivatives_{cuda,cpu}` modes (default, `auxiliary_g`,
  `auxiliary_h`, `maximum_orbital=4`, FP32 variants) remain byte-identical to
  `origin/master`.
- Generated F12 component and contracted kernels keep no coordinate-major
  primitive derivative tensor and preserve caller output unchanged on invalid
  inputs or budget exceedance.
- Runtime cache-miss compilation in harnesses and tests uses
  `generativeqc_compiler.common.compiler_cache.{resolve_compiler_cache,run_cached_compiler}`.

## Evidence

- Compiler & boundary audits:
  - `python3 tools/check_compiler_structure.py`: 628 modules, 0 dependency errors.
  - `python3 tools/check_codegen_test_ownership.py`, `tools/check_cuda_aot_policy.py`,
    `tools/check_vendor_boundaries.py`: all pass.
  - Byte-exact parity script confirmed identical SHA-256 across all 12 existing
    DF derivative CPU/CUDA emission modes against `origin/master` (`0b91a7798`).
- Host CPU verification (`218 passed`, `54 skipped` CUDA-only):
  - `tests/python/test_f12_radial_integrals.py`: direct 320-node Gauss-Legendre
    quadrature through order 20, complex-step $r^2 e^{-z r^2}$, 3D relative
    Gaussian integrals, and finite-difference center derivatives (`rtol=3e-11`,
    FD `< 4e-8`).
  - Full 108-row Libint2 primitive panel (all 9 signatures through `ggh`):
    component-specific max scaled error `9.489e-15`, bounded-polynomial
    `9.661e-15`, translation `0.0`, two-step FD `1.091e-8` (h=2e-4) ->
    `2.728e-9` (h=1e-4).
  - Full 72-row Libint2 contracted shell panel (all 6 groups including pure `g`
    and oxygen core): max scaled error `3.608e-16`, translation `1.735e-18`,
    independent-center and shared-atom nuclear FD `7.878e-9` -> `1.969e-9`,
    invalid-input output preservation verified.
- CUDA device compilation (`nvcc 12.4.99`, `-arch=sm_89`, via `sccache 0.16.0`):
  `f12_radial_probe.cu`, full 9-signature component and polynomial adapters,
  full 6-group contracted adapter, and `cabs_h` emitted header all compiled
  cleanly. Real-device GPU execution via Slurm (`GENERATIVEQC_TEST_CUDA=1`)
  remains to be run once `node3` (occupied by unrelated job `13122`) is free.

## Consequences

- Downstream `#3199` (HF+CABS) and `#3200` (MP2-F12/3C(FIX)) can consume
  audited compiler-generated geminal primitives and derivatives without
  re-implementing integrals or touching `#2227` generic DF code.
- Adding the Psi4 1.11 six-Gaussian fit coefficients requires retaining
  `LICENSES/psi4-COPYING.txt`, `LICENSES/psi4-COPYING.LESSER.txt`, and the
  attribution in `THIRD_PARTY_NOTICES.md`.

## Revisit when

- Real-device CUDA execution qualification is completed on an allocated GPU.
- A downstream native `#3199`/`#3200` consumer wires build-time AOT F12 shell
  targets into `cmake/GenerativeQCGeneratedSources.cmake` and needs native
  install-tree license copy rules in `CMakeLists.txt`.

## References

- Tracking series `#3197`, child issue `#3198`, precedence tracker `#2227`.
- Reference fork prototype: `Vibsteamer/generativeqc@da1dfac31`.
