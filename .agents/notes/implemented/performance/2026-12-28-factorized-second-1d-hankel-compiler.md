# Decision: Replace symbolic `coulomb_state` switch with O(L^2) 1D Hankel contraction in `factorized_second`

Status: implemented
Date: 2026-12-28

## Problem

`python/generativeqc_compiler/integral/factorized_second.py` previously lowered the Cartesian Coulomb tensor recurrence $R_{t,u,v}^{(m)}$ into an explicit 455-case symbolic `coulomb_state` switch (`_coulomb_source`) and contracted $(t, u, v)$ with Hermite pair coefficients via an $O(L^3)$ triple loop (`_cuda_sp_product_source` and host triple loop).

This caused three compounding problems:

1. **Extreme generated-code bloat and compile latency**: `factorized_integrals.cu` grew to 351,900 lines (~15 MB), taking 9–23 minutes to compile with `nvcc`.
2. **Redundant $O(L^3)$ runtime arithmetic and instruction-cache pressure**: Every Cartesian second-derivative shell quartet evaluated the unfactored triple loop over $(t, u, v)$ and branched through the large symbolic Coulomb table.
3. **Wasted derivative channels on density-fitting unit-paired shells**: For DF3 (`FixedFamily == 1`) and DF2 (`FixedFamily == 2`), unit-shell centers carry zero nuclear derivatives, yet generic contraction still iterated over all 4 center derivative slots.

## Decision

Replace `_coulomb_source` and the $O(L^3)$ triple-loop contraction in `factorized_second.py` across all four output modes (`full`, `first`, `directional`, `value`), both CPU and CUDA targets, all three integral families (ERI / DF3 / DF2), and all three radial operators (Full / Long / Short) with:

1. **Exact $O(L^2)$ 1D Hermite-shift-polynomial rolling recurrence + 2-stage Hankel contraction** (`contract_hankel_1d<max_axis_order, FixedFamily>`):
   - Exploit the exact McMurchie–Davidson identity $\partial_{d_\alpha} R_{t,u,v} = R_{t+1,u,v}$ so first and second Cartesian shift derivatives read directly from shifted orders $(t+1, t+2)$ without building symbolic derivative trees.
   - Roll $R_{t,u,v}^{(m)}$ in $O(L^2)$ slices and contract $(t, u, v)$ sequentially along $z \to y \to x$ (2-stage Hankel contraction) instead of a triple loop.
2. **Compile-time `FixedFamily` center pruning**:
   - Gate inactive ket center derivatives with `constexpr unsigned active_e_centers = FixedFamily == 2 ? 0u : (FixedFamily == 1 ? 2u : 4u)` and `if constexpr (active_e_centers > 0)` so DF3 and DF2 skip zero center-derivative work at zero runtime cost.
3. **Preserve `__noinline__` straight-line `pair_coefficients`**:
   - Keep `pair_coefficients` as a separate `__noinline__` straight-line helper rather than inlining dynamic Hermite recurrence loops into `evaluate_prepared_component`.

## Rejected alternatives

1. **Inlining `pair_coefficients` with dynamic `Jet<2> buf0[7], buf1[7]` arrays inside `evaluate_prepared_component`**:
   - Passed all 601 `test_factorized_second.py` parity checks, but `nvcc` spilled the 130-double `coefficients[13]` jet array into local memory inside the 128-thread `factorized_df_jvp_all_components_kernel`, regressing RTX 5090 `benzene` `gqc-rxn-3c` Hessian execution from `27.85 s` to `46.75 s`.
2. **Inline `scalar_unit_pair_coefficients` with dynamically indexed `double second_s[5]` inside `evaluate_prepared_component`**:
   - Also passed all 601 parity tests, but triggered the same `nvcc` local-memory register spill path, regressing `benzene` execution from `27.85 s` to `43.09 s`.

Keeping `pair_coefficients` `__noinline__` isolates its register frame and eliminates local-memory spills in the hot component-parallel DF kernels.

## Invariants

- All four output modes (`full`, `first`, `directional`, `value`), both CPU and CUDA backends, all three families (`ERI`, `DF3`, `DF2`), and all three radial operators (`Full`, `Long`, `Short`) must share the same exact McMurchie–Davidson mathematics and match independent FP64 references across angular momenta through `g` shells.
- `FixedFamily` pruning must only elide genuinely unit-paired (zero-derivative) centers (`DF3` ket centers 2–3; `DF2` all E-centers).
- Any future CUDA change to `pair_coefficients` or `evaluate_prepared_component` must verify register/local-memory usage and end-to-end RTX 5090 Hessian timing, not just unit parity.

## Evidence

- **Code size & compile time**:
  - `factorized_integrals.cu`: `351,900 -> 15,389` lines (**22.9× smaller**, ~15 MB → 568 KB).
  - `nvcc` compilation of `factorized_integrals.cu.o`: `9–23 min -> ~15 s` (**~35× faster**).
- **Correctness**:
  - `pytest -q tests/python/test_factorized_second.py`: **601 passed** (all modes, families, radial operators up to `g` shells).
  - `ruff check python/generativeqc_compiler/integral/factorized_second.py`: 0 errors.
- **RTX 5090 end-to-end `gqc-rxn-3c` Hessian benchmarks** (`def2-svp-rifit`, `density_fitting_relative_threshold=1e-8`, wide budget, compared against PR #6 on the same branch and original `origin/master` baseline):
  - `benzene` (`nbf=138, naux=372`, 36 coords):
    - Total `exec`: `34.740 s -> 27.847 s` (**1.25×** from compiler upgrade alone; **8.91×** vs `248.064 s` baseline).
    - `hessian_df_range_contract`: `5,937 ms -> 3,208 ms` (**1.85×**); `hessian_df_full_contract`: `5,916 ms -> 3,191 ms` (**1.85×**).
    - `hessian_df_range_values`: `1,776 ms -> 1,212 ms` (**1.47×**); `hessian_df_full_values`: `1,761 ms -> 1,202 ms` (**1.47×**).
    - Numerical parity: `sym = 2.34e-09`, `tr = 6.32e-10`, `max|H - baseline| = 1.42e-07`.
  - `ethanol` (`nbf=84, naux=228`, 27 coords):
    - Total `exec`: `17.564 s -> 13.829 s` (**1.27×**; **3.88×** vs `53.646 s` baseline).
    - `hessian_df_range_contract`: `2,602 ms -> 1,227 ms` (**2.12×**); `hessian_df_full_contract`: `2,600 ms -> 1,222 ms` (**2.13×**).
    - Numerical parity: `sym = 2.36e-09`, `tr = 8.55e-11`, `max|H - baseline| = 1.20e-07`.
  - `h2o` (`nbf=28, naux=76`, 9 coords):
    - Total `exec`: `1.427 s -> 1.023 s` (**1.39×**; **2.03×** vs `2.075 s` baseline).
    - `hessian_fitted_hvp`: `394 ms -> 257 ms` (**1.53×**).
    - Numerical parity: `sym = 1.43e-09`, `tr = 4.99e-10`, `max|H - baseline| = 1.92e-08`.

## Consequences

- Substantially smaller generated sources and ~35× faster CUDA builds across CI and local development.
- General algorithmic speedup across all second-derivative integral consumers (DF, Direct ERI, full/long/short range), without molecule- or method-specific special cases.
- Slightly more structured template/recurrence code inside `factorized_second.py` in place of unrolled symbolic switches.

## Revisit when

- A new GPU architecture or `nvcc` version changes register-file / ABI spill behavior enough to make inlined pair-coefficient recurrences profitable under end-to-end benchmarks.
- Higher angular momenta beyond `g` require different shared-memory or tile staging for `contract_hankel_1d`.

## References

- `python/generativeqc_compiler/integral/factorized_second.py`
- `tests/python/test_factorized_second.py`
- PR #4006 (universal O(L^2) 1D Hermite/shift-polynomial factorization for first-derivative integrals)
