# Decision: Multi-threaded Native CPU Analytic Hessian and Compiled Native VV10 Second-Order

Status: implemented
Date: 2026-12-20

## Problem

Issue #3777 identified two major CPU analytic Hessian bottlenecks:

1. **Single-threaded native C++ CPU analytic Hessian**: Even with
   `GENERATIVEQC_NUM_THREADS=32` / `OMP_NUM_THREADS=32`, the linked native host
   KS Hessian (`src/dft/host_*`) ran on ~1.05 effective cores. On an 11-atom
   radical (`C4H7•`, `pbe0-d3(bj)-uks/def2-svp`), total CPU work (~6,314 s)
   caused wall-clock runs to time out past 1,200 s.
2. **`wB97M-V` CPU VV10 second-order bottleneck and missing separate `nonlocal_grid`**:
   `StationaryGridSecondOrder._nonlocal_partials` evaluated the quadratic
   $O(N_{\mathrm{grid}}^2)$ VV10 pair kernel in a single-threaded pure-Python
   double loop over `64x64` tiles calling `evaluate_array_graph`, while
   `CompositeRKSResponse` rejected a separate coarser `nonlocal_grid` even
   though SCF and analytic forces already supported it.

## Decision

### 1. Memory-bounded `PersistentPool` parallelism in native host KS Hessian

- Parallelize all dominant host Hessian hot phases using the existing
  header-only `generativeqc::runtime::web_threads::PersistentPool` (which
  honors `GENERATIVEQC_NUM_THREADS` / `OMP_NUM_THREADS` with zero OpenMP
  dependency and works in standalone probe builds):
  - **CPKS XC response (`host_xc_response.cpp`, `host_ao_prefix.hpp`)**:
    Added thread-safe `HostAoPrefix::read_concurrent` and an across-tile
    single-barrier `run_parallel` sweep in `HostGgaXcResponse::apply_batch`,
    retaining within-tile `fields_range` / `pullback_rows` parallelism as a
    fallback for standalone callers without a concurrent tile reader.
  - **First-order XC nuclear sources (`host_xc_nuclear.cpp`, `host_grid_geometry.cpp`)**:
    Added stateless `read_stateless` and parallelized tile evaluation with
    per-worker scratch and deterministic ordered reduction.
  - **Second-order XC nuclear curvature (`host_xc_column.cpp`, `host_grid_column_geometry.cpp`)**:
    Added stateless `read_stateless` and parallelized across tiles with
    deterministic Neumaier compensated merge.
  - **One-electron and ERI nuclear first/second derivatives (`host_nuclear_integrals.cpp`)**:
    Parallelized one-electron row loops and symmetry-unique ERI quartet loops
    using folded static scheduling (`k` paired with `num_pairs - 1 - k`) for
    balanced upper-triangular loads and run-to-run determinism, keeping tiny
    (`aos < 12`) and `Ordered` fault-injection probe paths serial.
- **Strict memory budgeting**: `c_api_ks_host_hessian.cpp` forwards
  `min(options.numeric_bytes - reservation, 256 MiB)` as
  `parallel_scratch_budget` to every child owner. Each owner clamps its active
  worker count to `budget / per_worker_scratch_bytes`, cleanly falling back to
  serial execution when the caller supplies an exact-minimum `ResourceBudget`.

### 2. Native C++ VV10/rVV10 second-order kernel and separate `nonlocal_grid`

- Implemented `execute_vv10_second_order_cpu` in
  `src/dft/nonlocal_correlation/vv10_runtime.cpp` (exported via
  `generativeqc_internal_nonlocal_second_order_cpu_v1` in
  `src/api/c_api_nonlocal.cpp`) using exact forward-mode `Dual` arithmetic for
  both `VV10` and `rVV10`, parallelized across active grid rows with
  `PersistentPool` and strictly gated by `budget_bytes`.
- Kept `generativeqc_compiler` completely independent of `libgenerativeqc` by
  injecting the native kernel through a `NonlocalPairProvider` protocol in
  `python/generativeqc_compiler/method/stationary_grid_second.py`, retaining the
  pure-Python `evaluate_array_graph` path as an explicit fallback.
- Extended `_CompositeGrid` and `CompositeRKSResponse` in
  `python/generativeqc/composite_rks_hessian.py` (and public CPU admission in
  `python/generativeqc/calculator.py`) to support a separate coarser
  `nonlocal_grid` in coupled CPKS response, frozen Fock construction, and
  Hessian/HVP assembly, reusing `_fixed_state_point_kernel` on the XC grid.

## Rejected alternatives

- **Per-tile inner parallel regions inside CPKS `apply_batch`**: Initially
  launching 6 `run_parallel` barriers per tile (`~132 tiles x 60 actions`)
  incurred ~49k barrier wakeups and limited `H2O` CPKS speedup to 3.3x
  (`27.7s -> 8.35s`). Switching to an across-tile single-barrier sweep via
  `HostAoPrefix::read_concurrent` cut `H2O` CPKS to `2.01s` (13.8x speedup).
- **OpenMP pragmas**: Rejected to keep zero OpenMP runtime dependency and avoid
  oversubscription or thread-pool conflicts with `PersistentPool`.
- **Direct `libgenerativeqc` import inside `generativeqc_compiler`**: Rejected
  to preserve the strict compiler/runtime package boundary enforced by
  `tools/check_compiler_structure.py`.

## Invariants

- All `validate()` fault-injection callbacks in host Hessian sources remain
  strictly on the caller thread before and after parallel regions.
- All parallel reductions accumulate in deterministic worker order (with
  Neumaier compensation on curvature columns) so multi-threaded Hessians agree
  with 1-thread execution to `< 1e-10 Eh/bohr^2` (measured `~4e-14`) and emit
  identical semantic work counters.
- Tight `numeric_budget_bytes` (down to exact reservation minimum) never OOMs;
  it degrades worker count cleanly to 1.
- Same-grid `wB97M-V` behavior is unchanged to `< 1e-12` when
  `nonlocal_grid is None`.

## Evidence

Measured on 48-core Linux x86_64 host with `sccache 0.16.0` Release build:

- **`H2O` (`pbe0-d3(bj)-uks/def2-svp`, 33,698 grid points)**:
  - 1 thread: `66.57s` wall (`63.20s` assembly)
  - 16 threads: `5.31s` wall (`4.94s` assembly, `12.53x` end-to-end / `12.79x`
    assembly speedup, `12.33` effective cores, `max|H16-H1| = 3.95e-14`,
    `max|H16-H_fd| = 1.21e-08`, identical ERI/XC work counters).
  - Exact-minimum host budget (`325,912,066 B`) @ 16T: clean serial fallback
    (`60.56s`, `max|H_tight-H16| = 3.51e-14`).
- **`H2O` (`b3lyp-rks/def2-svp`, linked-AD CPKS path)**:
  - 1 thread: `26.99s` wall (`24.93s` assembly) -> 16 threads: `2.83s` wall
    (`2.56s` assembly, `9.54x` speedup, `max|H16-H1| = 8.04e-14`).
- **`C4H7•` (11-atom radical, `pbe0-d3(bj)-uks/def2-svp`, `multiplicity=2`)**:
  - Before (Issue #3777): timed out `>1,200s` at `~1.05` effective cores
    (`~6,314s` CPU work).
  - After (32 threads): `353.49s` wall (`347.11s` assembly), `6,314.37s` CPU,
    `17.86` effective cores, `1,221.9 MiB` RSS, `asym = 1.88e-10 Eh/bohr^2`,
    `first_eri = 78,031,210`, `curv_eri = 63,559,432`, `fock_actions = 1,190`.
- **Native C++ VV10/rVV10 second-order pair kernel**:
  - `VV10` (`N=512`): Python `193.23 ms` -> C++ (16T) `2.40 ms` (`80.7x`,
    `max|dBase| = 2.60e-18`, `max|dDelta| = 3.69e-18`).
  - `rVV10` (`N=512`): Python `224.12 ms` -> C++ (16T) `1.28 ms` (`174.9x`,
    `max|dBase| = 3.47e-18`, `max|dDelta| = 7.59e-19`).
  - `VV10` (`N=2048`, 4.19M pairs): C++ (16T) `8.15 ms` (`514.7M pairs/s`,
    `~380x` vs Python `~1.35M pairs/s`).
- **`wB97M-V` CPU coupled response & split-grid FD parity**:
  - `H2` (`wb97m-v-rks/sto-3g`, `XC=12x6x12`, `NL=6x3x6`) HVP: Python same-grid
    `11.48s` -> C++ 16T same-grid `1.68s` (`6.85x`, `max|dHVP| = 4.71e-21`).
  - `H2O` (`wb97m-v-rks/sto-3g`, `10x5x10` / `6x3x6`) `_CompositeGrid.apply`:
    Python same-grid `1,152 ms/action` (`8.64M` pairs) -> C++ 16T same-grid
    `96.9 ms/action` (`11.9x`) -> C++ 16T split-grid `91.9 ms/action` (`437k`
    pairs, `19.8x` fewer pair evaluations).
  - `H2O` (`Treutler L2` / `L1`): C++ 16T split-grid reduces pairs `10.4x`
    (`5.36B -> 515M` pairs) and `5x apply` from `11.60s` to `7.59s`.
  - Split-grid FD parity: `wb97m-v-rks H2` (`max|H-H_fd| = 1.17e-07`),
    `wb97m-v-uks H2` (`1.17e-07`), open-shell `wb97m-v-uks H2+` (`1.90e-10`).

## Consequences

- Parallel tile workers use temporary scratch bounded by
  `min(numeric_bytes - reservation, 256 MiB)` (measured `+47 MiB` RSS on `H2O`,
  `1.22 GiB` peak RSS on `C4H7•` vs `1.82 GiB` reported previously).
- Adding a new C ABI helper (`generativeqc_internal_nonlocal_second_order_cpu_v1`)
  is internal-only and keeps a pure-Python fallback if the symbol is absent.

## Revisit when

- If CPU `wB97M-V` analytic Hessians migrate to a fully linked native C++
  meta-GGA + VV10 Hessian owner (eliminating the remaining Python ERI packing
  overhead in `rks_hessian_integrals.py`).
- If AVX-512 / explicit SIMD vectorization is added to the inner VV10 pair loop
  or ERI curvature contraction for higher per-core throughput.

## References

- Issue #3777
- `tests/python/test_cpu_hessian_parallel_and_vv10.py`
- `docs/maintainer/performance_engineering.md`
