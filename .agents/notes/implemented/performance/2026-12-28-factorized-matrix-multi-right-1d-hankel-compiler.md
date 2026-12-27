# Decision: Replace symbolic `coulomb_state` switch with shared O(L^2) 1D Hankel matrix contraction in `factorized_matrix` and `factorized_multi_right`

Status: implemented
Date: 2026-12-28

## Problem

Both `python/generativeqc_compiler/integral/factorized_matrix.py` (CPU physical-owner raw-matrix leaf through `f` shells) and `python/generativeqc_compiler/integral/factorized_multi_right.py` (CPU and CUDA multi-right dense frozen-sweep Hessian leaf through `d` shells) emitted symbolic `coulomb_state` switch tables (`_coulomb_source`) and contracted Hermite pair coefficients against Coulomb states in an $O(L^3)$ triple loop (`axis_product` / `add_hermite`):

- `host_factorized_matrix.cpp` expanded 455 symbolic `coulomb_t_u_v` functions (~12 MB of generated C++).
- `factorized_multi_right.cu` expanded 165 `__device__ __noinline__` symbolic `coulomb_t_u_v` functions (~2.2 MB of generated CUDA) and invoked `__noinline__` `coulomb_state` and `add_hermite` on every `(x, y, z)` iteration.

This bloated generated build artifacts, slowed host/CUDA compilation and unit-test compilation, and executed redundant $O(L^3)$ work.

## Decision

Replace `_coulomb_source`, `_axis_product_source`, `add_hermite`, and the $O(L^3)$ triple loops in both `factorized_matrix.py` and `factorized_multi_right.py` with a single shared template `_hankel_matrix_contraction_source` (`contract_hankel_matrix<MaxAxisOrder, Owners, CoefficientDimension, LiftOwners>`):

1. **1D forward Hermite-shift-polynomial projection**: For each Cartesian axis $a \in \{x, y, z\}$, compute scalar shift projections $p_{a,0}, p_{a,1}, p_{a,2}$ (orders $k, k+1, k+2$) and first-derivative projections $g_{a,o}$ in a single $O(L_a^2)$ rolling recurrence using $\partial_{d_a} R_{t,u,v} = R_{t+1,u,v}$.
2. **2-stage Hankel radial contraction**: Contract $p_{a,s}$ against `geometry.boys` along two axes at a time to obtain all 10 pure-separation derivatives $(D_0, D_1, D_2)$ and per-axis adjoint vectors $(M_a^{(0)}, M_a^{(b)})$ in $O(L^2)$.
3. **1D reverse projection & cross-axis contraction**: Project $M_a^{(0)}$ back through $\Phi_k$ and $\Phi_{k+1}$ to accumulate $G_E$, same-axis $H_{EE}$ (preserving ordered mixed partials `E[k].matrix[CD * o1 + o2]` without transpose copying), and same-axis $H_{ED}$; obtain off-axis $H_{ED}$ and cross-axis $H_{EE}$ from $g_{a,o}$ in $O(L^2)$.
4. **Compile-time output mode (`LiftOwners`)**:
   - `LiftOwners = true` (`factorized_matrix.py`, `MaxAxisOrder = 12`): combines $(E, d)$ blocks through `coulomb_scales[Owners]` into `Jet<3 * Owners>`.
   - `LiftOwners = false` (`factorized_multi_right.py`, `MaxAxisOrder = 8`, `Owners = 2`): publishes uncombined $(E_x, E_y, E_z, d)$ blocks directly into `Jet<9>`.

## Rejected alternatives

- **Keeping separate CPU matrix and CUDA multi-right Coulomb emitters**: Unnecessary duplication because both compute the exact same full-matrix Cartesian contraction $\sum_{t,u,v} E_x[t] E_y[u] E_z[v] R_{t,u,v}$ differing only in `MaxAxisOrder`, `Owners`, and whether `coulomb_scales` is applied before returning.
- **Keeping the triple loop while only replacing `coulomb_state` with a 3D recurrence**: Would eliminate code bloat but still perform $O(L^3)$ work and repeated `axis_product` / `add_hermite` jet multiplications per primitive.

## Invariants

- Same-axis ordered mixed partials `E[k].matrix[CoefficientDimension * o1 + o2]` must remain independently accumulated without symmetrization or transpose copying.
- All array bounds rely on $L_x + L_y + L_z \le \text{MaxAxisOrder}$ and `geometry.boys` populated through $L_x + L_y + L_z + 2$.
- Both `factorized_matrix_cpu` (up to `f` shells, all 14 physical-owner incidences) and `factorized_multi_right` (CPU & CUDA, up to `d` shells) must match independent analytic and finite-difference references to strict FP64 parity.

## Evidence

- **Generated source size**:
  - `host_factorized_matrix.cpp`: `~12 MB -> 234 KB` (**~51× smaller**; 6,779 lines, `.o` = 215 KB).
  - `factorized_multi_right.cu`: `~2.2 MB -> 39 KB` (**~56× smaller**; 1,041 lines, `.cu.o` = 887 KB).
- **Verification**:
  - `ruff check python/generativeqc_compiler/integral/factorized_matrix.py python/generativeqc_compiler/integral/factorized_multi_right.py`: 0 errors.
  - `python3 tools/check_compiler_structure.py`: `Checked 538 compiler modules; 0 dependency errors`.
  - `pytest -q tests/python/test_factorized_second.py -k "matrix or multi_right"`: **572 passed**.
  - Full `build-cuda` (`generativeqc` target) compiled cleanly with zero new warnings, and RTX 5090 direct CUDA Hessian tests verified parity.

## Consequences

- Eliminates the last two symbolic `coulomb_state` emitters in the second-derivative integral compiler (`factorized_second`, `factorized_matrix`, and `factorized_multi_right` all now use $O(L^2)$ 1D Hankel contraction).
- Substantially faster host/CUDA compilation and unit-test turnaround with zero runtime allocations.

## Revisit when

- Angular momentum ceilings are raised beyond `f` (`MaxAxisOrder > 12`) in `factorized_matrix` or beyond `d` (`MaxAxisOrder > 8`) in `factorized_multi_right`, which requires checking stack-frame footprint in `__launch_bounds__(32, 16)` CUDA kernels.

## References

- `python/generativeqc_compiler/integral/factorized_matrix.py`
- `python/generativeqc_compiler/integral/factorized_multi_right.py`
- `tests/python/test_factorized_second.py`
- `.agents/notes/implemented/performance/2026-12-28-factorized-second-1d-hankel-compiler.md`
