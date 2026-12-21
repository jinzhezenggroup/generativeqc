# Decision: CPU Gamma-point periodic RKS PBE via Ewald 1e, diagonally equilibrated half-transformed RS-GDF, and periodic Becke quadrature

Status: implemented
Date: 2026-12-21

## Problem

Tracking issue #805 Phase P2.1 requires native all-electron periodic Gaussian DFT (`RKS PBE` energy at the Gamma point) on CPU that:

- reuses the backend-neutral `PeriodicCell` lattice infrastructure and the compiler-owned `generativeqc::dft::point::evaluate` PBE XC evaluator with zero functional duplication;
- matches independent `pyscf.pbc.dft.RKS` (`RSGDF` + `BeckeGrids(level=3)`) references across molecular crystals, ionic lattices, triclinic cells, spherical polarization shells, and covalent solids (`diamond C`);
- remains bounded in memory and numerically well-conditioned across both automatic even-tempered and standard contracted auxiliary bases (`def2-universal-jkfit`, spherical and Cartesian).

## Decision

1. **Exact $G \neq 0$ (tinfoil) one-electron operators (`src/integrals/periodic_gaussian.{hpp,cpp}`)**:
   - Overlap $S$ and kinetic $T$ use exact McMurchie-Davidson Hermite Bloch sums over sorted direct lattice translations.
   - Ion-ion Ewald energy $E_{\text{ion}}$ and electron-nuclear attraction $V_{\text{nuc}}$ split $1/r = \operatorname{erfc}(\eta r)/r + \operatorname{erf}(\eta r)/r$, evaluating short-range moments via `integrals::bounded_range_moments<14>(..., CoulombRange::Short, ...)` and long-range reciprocal sums via exact analytical Gaussian Fourier transforms $\rho_{\mu\nu}(\mathbf{G})$, adding the exact $G=0$ neutralizing background $+\frac{\pi}{V\eta^2}(\sum_I Z_I) S_{\mu\nu}$ to $V_{\text{nuc}}$.
2. **Bounded Range-Separated Periodic Gaussian Density Fitting (`PeriodicRsGdfGamma`)**:
   - Evaluates $(P|Q)_{G\neq 0}$ and $(\mu\nu|P)_{G\neq 0}$ via real-space short-range $\operatorname{erfc}(\omega r)/r$ moments + BLAS-GEMM reciprocal-space $\operatorname{erf}(\omega r)/r$ contractions minus the exact $G=0$ background $-\frac{\pi}{V\omega^2}Q_PQ_Q$ (and $-\frac{\pi}{V\omega^2}S_{\mu\nu}Q_P$).
   - Uses angular-momentum-aware screening cutoffs (`(1 + eff_w * r)^lmax * erfc(eff_w * r) / r <= tol`) so high-angular-momentum auxiliary shells (`f`, `g`) retain machine-precision $\omega$-invariance and positive-semidefiniteness.
   - Diagonally equilibrates the periodic metric $\tilde{M} = D^{-1/2} M D^{-1/2}$ before eigendecomposition so tight core and diffuse valence auxiliary shells share an $O(1)$ spectrum, then builds the half-transformed factor $L = (\mu\nu|P) M^{-1/2}$ (`three_center_fit`) so $J[D] = L (L^T D_{\text{packed}})$ is strictly positive semidefinite with $\sqrt{\kappa}$ conditioning instead of $\kappa$.
3. **Periodic Becke unit-cell quadrature (`src/dft/periodic_rks.{hpp,cpp}`)**:
   - Partitions Treutler-Ahlrichs/Lebedev atomic rules across periodic atom images in symmetric log-space, preserving negative weights present in high-order Lebedev rules (`std::abs(w_tot) > kBeckeWeightFloor`), caching AO values/gradients up to a bounded 128 MiB cap with streaming fallback, and invoking `generativeqc::dft::point::evaluate(true, ...)` directly.
4. **Strict P2.1 admission boundary**:
   - Admits only CPU FP64 pure semilocal `pbe-rks` (`MethodIR.identifier == "PBE"`, `{GGA_X_PBE: 1, GGA_C_PBE: 1}`, zero exact exchange/nonlocal/dispersion/ECP) for electrically neutral closed-shell singlet 3-D Gamma-only `energy` via `Calculator.singlepoint`. All other properties, backends, precision modes, batches, and DFT functionals fail closed with `NotImplementedError`.

## Rejected alternatives

- **Relative-to-$\lambda_{\max}$ un-equilibrated metric inversion ($M^{-1} = V \Lambda^{-1} V^T$)**: Rejected because diffuse `s` auxiliary functions have $(P|P) \sim 10^2$ while tight core shells ($\alpha \sim 384$) have $(P|P) \sim 10^{-7}$, causing `1e-10 * max_eig` to drop tight core functions and causing explicit $M^{-1}$ contraction to square the condition number and induce $\sim 10^{-6}$ Ha DIIS jitter on Cartesian `def2-universal-jkfit`.
- **Scalar $l=0$ `erfc` cutoff for high-$L$ auxiliary shells**: Rejected because Hermite derivatives introduce $( \text{eff\_w} \cdot r )^{l_{\max}}$ growth, leaving $10^{-6}$ truncation error in $g$-$g$ (`lmax=8`) metric blocks.
- **Filtering quadrature weights with `w_tot <= floor` instead of `abs(w_tot) <= floor`**: Rejected because high-order Lebedev rules contain small negative weights required for exact spherical integration; dropping them corrupted `H2` quadrature electron count by $+0.019$ electrons.
- **Dedicated periodic PBE XC formula**: Rejected to uphold single-source functional ownership (`generativeqc::dft::point::evaluate`).

## Invariants

- Both `E_ion`/`V_nuc` ($\eta$-invariance) and RS-GDF $(P|Q)$, $(\mu\nu|P)$, $J[D]$ ($\omega$-invariance) must remain invariant under splitting-parameter overrides to $< 10^{-8}$ Ha.
- `orbital_system` and `auxiliary_basis` passed from `c_api_context` are already radially normalized; `run_periodic_pbe_rks_cpu` must not normalize them a second time.
- Periodic `pbe-rks` must never advertise admission for hybrids (`b3lyp-rks`, `pbe0-rks`), meta-GGAs (`r2scan-rks`), dispersion-augmented methods (`pbe-d4-rks`), ECPs, charged/open-shell cells, forces, stress, or CUDA until those phases are explicitly implemented and qualified.

## Evidence

- Native C++ suite `generativeqc_periodic_pbe_rks_cpu_tests`: Ewald $\eta$-invariance $< 10^{-11}$ Ha, RS-GDF $\omega$-invariance $< 10^{-8}$ Ha, PSD $J[D]$, memory budget enforcement, and fail-closed guards.
- Python qualification suite `tests/python/test_periodic_pbe_rks_energy.py` against local `PySCF 2.14.0` (`RSGDF + BeckeGrids(level=3)`):
  - `H2` cubic `sto-3g` (`def2-universal-jkfit`): diff `-3.0e-8` Ha
  - `H2` cubic `def2-svp` (`def2-universal-jkfit`): diff `+1.3e-5` Ha
  - `triclinic H2O` `sto-3g` (`def2-universal-jkfit`, cart / sph): diff `+7.8e-7` / `+9.5e-7` Ha
  - `LiH` cubic `sto-3g` (`def2-universal-jkfit`): diff `+4.9e-5` Ha
  - `Diamond C` primitive `sto-3g` (`def2-universal-jkfit`, cart / sph): diff `+1.5e-5` / `+1.9e-5` Ha
  - Rigid translation, coordinate wrapping, unimodular lattice transform, SO(3) rotation, and large-supercell molecular convergence all verified.

## Consequences

- `PeriodicRsGdfGamma` retains both `three_center_packed` (for diagnostics/future derivative reuse) and `three_center_fit` ($L$) within the explicit `df_memory_budget_bytes` cap.
- Dense small-volume crystals (`diamond C`) run in ~12s on CPU with contracted `def2-universal-jkfit` (`l=4` shells); CUDA acceleration (P2.2) and direct-space shell-pair screening will further accelerate larger cells.

## Revisit when

- Implementing P2.2 (CUDA Gamma-point periodic RKS PBE), P3 (analytic periodic DFT forces, Cauchy stress, and `r2SCAN`), or P4 (general k-points with complex Bloch phases).

## References

- Tracking issue #805
- `src/integrals/periodic_gaussian.{hpp,cpp}`
- `src/dft/periodic_rks.{hpp,cpp}`
- `tests/native/test_periodic_pbe_rks_cpu.cpp`
- `tests/python/test_periodic_pbe_rks_energy.py`
