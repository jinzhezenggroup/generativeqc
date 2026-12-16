# Decision: Streamed Matrix-Free RI-J and Resident DF Memory Hygiene for CPU and WebAssembly

Status: implemented
Date: 2026-12-16

## Problem

Running Grimme's `r2SCAN-3c` composite method (`def2-mTZVPP` + `def2-universal-jfit`) on 33-atom organic molecules (e.g., decanol `C10H22O` or ibuprofen `C13H18O2`, `nbf_cart = 633`, `nbf_sph = 573`, `naux_cart = 1155`, `naux_sph = 927`) immediately threw `std::bad_alloc` before SCF iteration 1 under wasm32 (`-sMAXIMUM_MEMORY=2 GiB` MT / `512 MiB` ST):

1. `integrals::build_density_fitting_integrals` materialized the full Cartesian 3-center tensor (`633^2 * 1155 * 8 B = 3.70 GiB`) and simultaneously allocated the spherical 3-center tensor (`573^2 * 927 * 8 B = 2.43 GiB`) during `transform_three_center`.
2. `PreparedFockPlan` retained both `raw.three_center` (`2.43 GiB`) and orthonormalized `three_center.values` (`2.43 GiB`) simultaneously, exceeding `6 GiB` peak host RAM even for pure-Coulomb functionals (`0%` HF exchange).
3. On CPU DF, `PreparedFockPlan` unconditionally materialized full `O(N_atom * N_bf^2)` `hcore_derivative` and `overlap_derivative` tensors (`1.15 GiB` peak on 33 atoms, `> 3.1 GiB` on 56 atoms) even when `strategy.spec.derivative_order == 0` with `retained_fitted_derivative_order == 1`.
4. `integrals::factor_density_fitting_metric` and `density_fitting_metric_response` hardcoded scalar Jacobi eigensolves and `O(N_aux^3)` triple-nested scalar reconstruction loops, spending ~36 s on a single `927 x 927` metric on native CPU.

## Decision

1. **Automatic Streamed Matrix-Free RI-J (`O(N_bf^2 + N_aux^2)` RAM)** for pure full-range Coulomb CPU/WASM DF (`!exchange.present && coulomb == DensityFitted && omega == 0 && !materialize_df_derivatives`):
   - **Activation threshold**: activates automatically whenever the resident spherical 3-center tensor `nbf * nbf * naux * sizeof(double)` exceeds `160 MiB` on `__EMSCRIPTEN__` or `512 MiB` on native CPU (or a lower explicit `density_fitting_memory_budget_bytes`; optional A/B env override `GENERATIVEQC_CPU_DF_STREAMED_J={0,1}`). Small systems like Benzene `r2SCAN-3c` (`129.9 MiB`) stay on the compact resident path with zero speed regression.
   - **Setup (`prepare_streamed_coulomb_df_scf`)**: builds only the 2-center spherical metric (`naux x naux`, `~6.9 MiB` for 33 atoms, `~19 MiB` for 56 atoms), factors `R = M^(-1/2)` and `M^+ = R R^T`, and computes exact Cartesian Cauchy-Schwarz shell bounds `Q_P = max_{p in P} sqrt((p|p))` and `Q_{ab} = max_{mu in a, nu in b} sqrt((mu nu|mu nu))` using pure-FP64 scalar McMurchie-Davidson recurrences (zero `Jet` objects, arbitrary angular momentum including `g`-shells `l = 4`).
   - **SCF Coulomb build (`build_streamed_density_fitting_coulomb`)**: two-pass Hermite J-engine with exact Schwarz screening (`tol = min(1e-14, screening_tolerance * 1e-2)`):
     - Pass 1 (`streamed_df_coulomb_gamma`): pulls `D_pub -> D_cart`, hoists orbital Hermite density `D_H(t,u,v)` per surviving primitive pair outside the auxiliary shell loop, exploits single-center auxiliary parity `((tau + nu + phi) & 1) == (lc & 1)`, deterministically reduces thread-local `O(N_aux_prims)` Hermite accumulators, and transforms `gamma_cart -> gamma_pub`.
     - Metric solve: applies `M^+` in factored form (`q = R^T * gamma`, `c = R * q`) so numerical conditioning (`sqrt(kappa(M))`) matches orthonormalized dense DF.
     - Pass 2 (`streamed_df_coulomb_potential`): pulls `c_pub -> c_cart`, precomputes auxiliary Hermite coefficients `C_H` once, streams disjoint `(si, sj)` shell pairs directly into `J_cart` with zero locks or thread-local `N_bf^2` buffers, and transforms `J_cart -> J_pub`.
   - **Analytic forces (`build_streamed_pure_coulomb_df_weighted_derivative`)**: reuses streamed Pass 1 to form exact `raw_charge = A^T * D_tot` (exact even for rank-deficient metrics), evaluates `density_fitting_metric_inverse_square_root_response`, and contracts nuclear derivatives through `contract_weighted_range_density_fitting_derivative_factored`, upgraded to a scalar Hermite J-engine derivative using the exact McMurchie-Davidson identity `dR_{0,T,U,V}/dP_x = R_{0,T+1,U,V}` (zero `Jet` objects inside the auxiliary loop for all `l` and `omega >= 0`).
2. **Resident DF Memory Hygiene**:
   - `build_density_fitting_integrals(..., include_derivatives=false)` now evaluates pure-FP64 scalar shell triples and transforms each tiny Cartesian block (`<= 12 KiB/thread`) directly into the public spherical/Cartesian output tensor, completely eliminating the `1.6x` larger Cartesian intermediate copy.
   - `PreparedFockPlan` defers one-electron derivative tensor materialization on CPU DF when only retained force capability is requested (matching CUDA), and `dft_method.cpp` streams CPU one-electron Hcore/Pulay derivatives via `contract_weighted_one_electron_derivative` whenever those tensors are deferred.
   - `density_fitting_metric.cpp` uses `CpuLinalgProvider::automatic` (OpenBLAS `dsyevd` on native, Eigen SIMD128 on WASM) for `n >= 128` metrics and replaces `O(N_aux^3)` scalar reconstruction/projection triple loops with `tensor::cpu_gemm`.

## Rejected alternatives

- **Only raising `-sMAXIMUM_MEMORY` or freeing intermediate copies in resident DF**: 33-atom ibuprofen still requires `2.43 GiB` for a single spherical 3-center tensor (`> 2 GiB` wasm32 MT ceiling and `> 4.7x` ST ceiling), and 56-atom `C18H38` requires `~19 GiB`. Only matrix-free streaming achieves `O(N_bf^2 + N_aux^2)` memory scaling.
- **Approximating `raw_charge = M^{1/2} (B^T D)` from `B`**: drops the truncated null-space projection when the metric is rank-deficient, which can break exact metric-response parity against `density_fitting_metric_inverse_square_root_response`. Running streamed Pass 1 gives exact `A^T D` in `O(N_aux)` RAM.
- **Switching small molecules (Benzene `r2SCAN-3c`, `129.9 MiB`) to streamed RI-J by default**: resident DF with direct-to-public setup is `1.58x` faster than streamed on Benzene (`3.30 s` vs `5.23 s` native E+F; `11.78 s` WASM-MT grid 3). Keeping the `160 MiB` (WASM) / `512 MiB` (native) crossover preserves full small-molecule speed while preventing OOM on larger molecules.

## Invariants

- Dense DF vs Streamed Matrix-Free RI-J parity must remain `< 1e-11 Ha` in energy and `< 1e-10 Ha/Bohr` in analytic nuclear forces across RKS/UKS and `l <= 4` (`g`-shell) auxiliary bases, with streamed forces matching central finite differences within `< 1e-6 Ha/Bohr` and translational sum `|sum F| < 1e-10 Ha/Bohr`.
- Streamed pure-Coulomb DF must never be selected when `exchange.present`, `omega != 0`, or `cpu_materialized_df_derivatives_requested()` is true.
- Small metrics (`n < 128`) stay on scalar Jacobi in `density_fitting_metric.cpp` to preserve exact deterministic unit test behavior.

## Evidence

- **Parity (`tests/python/test_r2scan3c_cpu_rij.py`, 13 passed, native CPU)**:
  - `H2O PBE/def2-svp`: `dE = 3.33e-12 Ha`, `dF = 4.18e-13 Ha/Bohr`, `|sum F| = 4.89e-15`
  - `H2O r2SCAN-3c`: `dE = 1.85e-13 Ha`, `dF = 1.51e-13 Ha/Bohr`, `|sum F| = 2.22e-15`
  - `OH PBE-UKS/def2-svp`: `dE = 8.67e-13 Ha`, `dF = 6.95e-13 Ha/Bohr`, `|sum F| = 2.67e-15`
  - `OH r2SCAN-3c-UKS`: `dE = 9.95e-14 Ha`, `dF = 3.74e-13 Ha/Bohr`, `|sum F| = 8.88e-16`
  - `H2S r2SCAN-3c`: `dE = 1.48e-12 Ha`, `dF = 2.23e-12 Ha/Bohr`, `|sum F| = 6.66e-16`
  - `Benzene r2SCAN-3c`: `dE = 1.59e-12 Ha`, `dF = 4.12e-11 Ha/Bohr`, `|sum F| = 6.58e-14`
- **Existing test suites**: `generativeqc_density_fitting_tests` (48 weighted DF FD gates), `generativeqc_fock_provider_tests`, `generativeqc_dft_api_tests`, `test_cpu_ks_final_closure.py`, `test_analytic_ecp_uks_hessian.py`, and `wasm-smoke.mjs` (12T, 94 DFT force selectors) all pass.
- **33-atom & 56-atom scalability & regression benchmarks**:
  - **WASM-MT (`generativeqc_web_mt.wasm`, 19,544,770 B, 12T)**:
    - Benzene `r2SCAN-3c` E (grid 3): `11.78 s`, 11 iters, `wasmHeap = 381.4 MiB`, `RSS = 456.4 MiB` (baseline `~12.6 s`, zero regression).
    - Benzene `r2SCAN-3c` E+F (grid 3): `11.82 s`, 11 iters, `|sum F| = 1.91e-14`.
    - Benzene `B3LYP/def2-svp` DF E (grid 3): `2.78 s`, 11 iters.
    - 33-atom Ibuprofen (`C13H18O2`) `r2SCAN-3c` E (grid 1): converged in 27 iters (`E = -656.4847821194 Ha`), `416.47 s`, `wasmHeap = 457.7 MiB`, `RSS = 546.3 MiB` (previously `std::bad_alloc` > 6 GiB).
    - 33-atom Ibuprofen `r2SCAN-3c` E+F (grid 1): converged in 27 iters, `|sum F| = 1.44e-13`, `max|F| = 0.0409`, `483.92 s`, `wasmHeap = 931.8 MiB`, `RSS = 615.3 MiB`.
    - 56-atom `C18H38` `r2SCAN-3c` (grid 1, `maxScfIterations=2`): completed setup + 2 full streamed RI-J SCF iterations with zero OOM, `378.31 s`, `wasmHeap = 1199.8 MiB`, `RSS = 532.8 MiB` (dense DF would require `~19 GiB`).
  - **Native CPU**:
    - 33-atom Ibuprofen `r2SCAN-3c` prepare: `1.83 s` (down from `38.14 s` before metric eigensolve/GEMM optimization), streamed RI-J iteration: `0.43 s/iter`.
    - 33-atom Ibuprofen `r2SCAN-3c` E (default grid): converged in 25 iters (`E = -656.4885987378 Ha`), `83.92 s`, `peak RSS = 417.0 MiB`.
    - 33-atom Ibuprofen `r2SCAN-3c` E+F (default grid): converged in 29 iters, `|sum F| = 2.94e-13`, `140.62 s`, `peak RSS = 501.2 MiB`.
    - 56-atom `C18H38` `r2SCAN-3c` E: converged in 14 iters (`E = -708.5778672969 Ha`), `261.23 s`, `peak RSS = 594.2 MiB`.

## Consequences

- Pure-Coulomb DF methods (`r2SCAN-3c`, `PBE`, `BLYP`, `TPSS`, `r2SCAN`, `LDA`, `M06-L`) now scale smoothly from 30 to 60+ atoms in browser WebAssembly and memory-constrained CPU environments without OOM.
- Hybrid DF methods (`B3LYP`, `PBE0`, `RHF`) also benefit from the eliminated `1.6x` Cartesian 3-center intermediate copy and deferred CPU one-electron derivatives, though hybrid exchange `K` still requires resident or tiled 3-center contractions.

## Revisit when

- If WASM-MT needs sub-minute 33-atom `r2SCAN-3c` wall times, add SIMD128 vectorization and persistent precomputed shell-pair Hermite tables across SCF iterations (or WebGPU offload for `fill_coulomb_scalar` + Hermite contractions).
- If hybrid DF (`B3LYP` / `PBE0`) is requested on 33+ atoms in WASM, add a bounded auxiliary-tiled RI-K streamer complementing this RI-J streamer.

## References

- `src/integrals/s_integrals.hpp`, `src/integrals/s_integrals_df.cpp`, `src/integrals/density_fitting_metric.cpp`
- `src/scf/density_fitting.hpp`, `src/scf/density_fitting.cpp`, `src/scf/fock_prepared.cpp`, `src/scf/fock_provider.cpp`
- `src/api/c_api_fock.cpp`, `src/methods/dft_method.cpp`
- `tests/python/test_r2scan3c_cpu_rij.py`
