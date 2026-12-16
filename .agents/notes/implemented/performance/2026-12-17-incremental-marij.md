# Incremental RI-J and Atom-Centered Far-Field Multipole Collapse (MARI-J)

- **Date**: 2026-12-17
- **Branch**: `perf/incremental-marij-jengine` (from `8418c4ddc0`)
- **Scope**: `src/integrals/s_integrals.hpp`, `src/integrals/s_integrals_df.cpp`, `src/scf/density_fitting.hpp`, `src/scf/density_fitting.cpp`, `tests/python/test_r2scan3c_cpu_rij.py`

## Problem & Motivation

Streamed matrix-free RI-J (#3730, `8418c4ddc0`) eliminated the $O(N_{\text{bf}}^2 N_{\text{aux}})$ 3-center tensor allocation so 33–56+ atom `r2SCAN-3c` calculations run cleanly within wasm32 memory limits (~537 MiB heap on 33-atom Ibuprofen). However, each SCF iteration still recomputed all $(ab|p)$ integrals from scratch over every orbital primitive pair and every auxiliary primitive (~30M+ `fill_coulomb_scalar` + power-series Boys calls per pass on 33-atom Ibuprofen), and only activated the incremental Coulomb anchor in the very late SCF tail (`||ΔD||_max <= 1e-3`).

## Design & Key Algorithmic Decisions

1. **Full Incremental RI-J (`src/scf/density_fitting.hpp`, `src/scf/density_fitting.cpp`)**:
   - **Mid-SCF chaining** (`1e-3 < ||D - D_ref||_max <= 0.35 * ||D||_max`): evaluates `J[D] = J[D_ref] + J[D - D_ref]` with per-shell-pair exact `ΔD` L1 screening and per-auxiliary-shell `Δc` screening, advancing the anchor and performing a periodic exact anchor refresh every `kMaxIncrementalUpdates = 8` updates so cumulative drift stays `< 1e-13 Ha`.
   - **Tail exact-anchor lock** (`||D - D_ref||_max <= 1e-3`): once cleanly anchored (`incremental_updates == 0`), keeps the exact anchor fixed and scales screening proportionally (`max_delta`) so non-variational FP64 noise in the SCF tail scales as $O(\|\Delta D\|) < 10^{-15}\,\text{Ha}$ and dense-DF iteration counts are preserved identically.
   - Controlled via `GENERATIVEQC_CPU_DF_INCREMENTAL={0,1}` (default `1`); optional `GENERATIVEQC_CPU_DF_PROFILE=1` reports per-build Pass 1 / GEMV / Pass 2 timings.

2. **Exact Single-Primitive Cauchy-Schwarz Screening (`src/integrals/s_integrals.hpp`, `src/integrals/s_integrals_df.cpp`)**:
   - `prepare_streamed_coulomb_df` stores exact single-primitive Schwarz bounds for auxiliary primitives (`auxiliary_primitive_bounds`, ~8 KB on 33 atoms) and orbital primitive pairs (`orbital_primitive_pair_bounds`, ~720 KB on 33 atoms, extracted at zero extra FLOP cost from the `k1 == k2` diagonal of `compute_orbital_schwarz_bounds_scalar`).
   - Eliminates dead/weak primitive pairs inside contracted shells that survive the shell-level bound `q_ab`.

3. **Two-Level Exact Far-Field Multipole Collapse — MARI-J (`src/integrals/s_integrals_df.cpp`)**:
   - Exploits the exact asymptotic factorization of the Gaussian Coulomb integral for $\rho R^2 \ge T_{\text{ff}}$:
     $$\text{prefactor}(p, q) \cdot R_{t+\tau, u+\nu, v+\phi}^{(0)}(\rho, \mathbf{d}) = \left(\frac{\pi}{p}\right)^{3/2} \left(\frac{\pi}{q}\right)^{3/2} I_{t+\tau, u+\nu, v+\phi}(\mathbf{d}),$$
     where $I_{t,u,v}(\mathbf{d}) = \partial_x^t \partial_y^u \partial_z^v (1/|\mathbf{d}|)$ is evaluated via `fill_point_coulomb_scalar` with zero Boys/`exp`/`erf` calls.
   - **Level A (Per-Atom Auxiliary Prefix Collapse)**: auxiliary primitives on each atom $A$ are sorted by descending exponent $q_k$, so every well-separated set is a contiguous prefix $[0, m)$. Pass 2 contracts a single precomputed prefix multipole tensor `prefix_Q[A][m]`; Pass 1 accumulates into a 1D difference array `local_ff` followed by a single reverse suffix scatter.
   - **Level B (Atom-Centered M2L + Separable 1D P2M / L2P)**: orbital primitive pairs are binned on their nearest atom $B$ into 7 Pythagorean radius bins (3 zero-shift same-atom bins with $L_{\text{orb}} = 6$, zero multipole truncation; 4 two-center bins with $L_{\text{orb}} = 10$, $l_{ab} \le 4$). Well-separated atom pairs $(B, A)$ are contracted once via parallel M2L (`fill_point_coulomb_scalar` shared across bins), with separable 1D $Z \to Y \to X$ P2M in Pass 1 and its exact transpose $X \to Y \to Z$ L2P in Pass 2. Direct/Level-A loops skip the M2L-covered prefix $[0, m_{\text{m2l}})$ completely, guaranteeing an exhaustive, non-overlapping partition.
   - Adaptive thresholds preserve `< 1e-11 Ha` dense-DF parity on small systems (`natoms < 16`, e.g., Benzene: `m2l_boys = 46.0`, `theta = 0.11`, `t_ff = 42 + 1.8L`) while widening far-field coverage on extended systems (`natoms >= 16`: `m2l_boys = 34.0`, `theta = 0.15`, `t_ff = 32 + 1.2L`, maintaining `< 1e-10 Ha` energy and `< 1e-10 Ha/Bohr` force parity).
   - Controlled via `GENERATIVEQC_CPU_DF_MARIJ={0,1}` (default `1`).

4. **Near-Field & Bookend Kernels (`src/integrals/s_integrals_df.cpp`)**:
   - L1-resident 7th-order Taylor lookup table for `boys_values_scalar` on $t \in [0, 32]$ ($\Delta t = 1/16$, $|h| \le 1/32$, truncation error $\le 2.2 \times 10^{-17}$): zero `std::exp`, zero `std::erf`, zero divisions.
   - Straight-line specialized `lab == 1` (4 FMAs) and `lab == 2` (10 FMAs) contractions in both Pass 1 and Pass 2.
   - Pre-filtered `lab`-descending active shell-pair lists with dynamic 16-pair atomic chunking to eliminate `dd/df/ff` straggler tail imbalance.
   - Parallel separable two-step `pullback_matrix_weights` and `transform_matrix` for `n >= 64`.

## Measured Evidence & Parity

### Native CPU (`build-native`, Release, GCC 11.4 + OpenBLAS)

| Benchmark (`r2SCAN-3c`, `def2-universal-jfit`) | Mode | RI-J Wall (Pass 1 / Pass 2 / Total) | Per-Build RI-J | Total CPU-s | Energy Parity `|dE|` | Force Parity `max|dF|` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 33-atom Ibuprofen E (26 iters, 32 builds) | Pre-edit `8418c4ddc0` | ~7.0 s est. | ~220 ms | 517.02 s | ref | — |
| 33-atom Ibuprofen E (26 iters, 32 builds) | `MARIJ=0 INC=0` (new Boys+`q_prim`) | 1.90 s / 1.57 s / 3.49 s | 109.1 ms | 433.36 s | `6.59e-12 Ha` | — |
| 33-atom Ibuprofen E (26 iters, 32 builds) | **`MARIJ=1 INC=1`** | **1.54 s / 1.20 s / 2.76 s** | **86.3 ms (`~2.5×`)** | **402.52 s (-114.5 s)** | **`6.24e-11 Ha`** | — |
| 33-atom Ibuprofen E+F (52 iters, 84 builds) | `MARIJ=1 INC=1` vs `MARIJ=0 INC=0` | 5.54 s / 3.84 s / 9.43 s | 112.3 ms (pre-Pass1-opt) | 1087.34 s (-106.3 s vs `MARIJ=0`) | **`8.91e-11 Ha`** | **`5.59e-11 Ha/Bohr`** |
| 56-atom `C18H38` (3-iter probe, 6 builds) | Pre-edit `8418c4ddc0` | ~2.2 s est. | ~370 ms | 133.34 s | — | — |
| 56-atom `C18H38` (3-iter probe, 6 builds) | `MARIJ=0 INC=0` | 0.51 s / 0.46 s / 0.98 s | 163.3 ms | 104.60 s | — | — |
| 56-atom `C18H38` (3-iter probe, 6 builds) | **`MARIJ=1 INC=1`** | **0.32 s / 0.26 s / 0.59 s** | **98.3 ms (`~3.7×`)** | **90.94 s (-42.4 s)** | — | — |

### WebAssembly MT (`build-web-mt`, Emscripten 4.0.21, 12T)

- `.wasm` size: `19,546,103 B` (`8418c4ddc0`) → `19,618,809 B` (`+72,706 B`, `+0.37%`).
- `wasm-smoke.mjs`: **PASS** (94 DFT selectors + full molecular/force/opt/orbital/cube smoke).
- Head-to-head 33-atom Ibuprofen `r2SCAN-3c` (`grid 1`, 4-iter / 8 Fock builds, back-to-back under identical host load):
  - `8418c4ddc0`: `151.47 s` → **`perf/incremental-marij-jengine`**: **`142.50 s` (`-8.97 s` saved across 8 RI-J builds, ~1.12 s/build faster; remaining wall time is dominated by single-threaded `573×573` Jacobi eigensolve and 4-thread XC grid)**.
- Full 33-atom Ibuprofen `r2SCAN-3c` (`grid 1`):
  - E: `iters=27`, `E=-656.484782119184` (`|dE| = 3.2e-10 Ha` vs `8418c4ddc0`), `wasmHeap=537.0 MiB`, `rss=569.7 MiB`.
  - E+F: `iters=27`, `|sumF|=3.49e-13`, `max|F|=0.0409`, `wasmHeap=1144.9 MiB`, `rss=602.6 MiB`.
- 56-atom `C18H38` `r2SCAN-3c` (`grid 1`, 2-iter probe): zero OOM, `wasmHeap=1144.9 MiB`, `rss=686.3 MiB`.

## Revisiting Conditions

- Once WASM-MT diagonalization and XC bottlenecks are accelerated by parallel Wave 3 tracks, streamed RI-J can be pushed further for `natoms >= 50` by replacing Cartesian $L_{\text{orb}} = 10$ M2L (286 components) with real solid-harmonic M2L (121 components) and hierarchical tree/cell grouping.
