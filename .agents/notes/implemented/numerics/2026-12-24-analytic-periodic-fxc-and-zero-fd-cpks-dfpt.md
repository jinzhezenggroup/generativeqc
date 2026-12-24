# Decision: Analytic Order-2 Periodic $f_{\mathrm{xc}}$ and Zero-FD $q=0$ DFPT / CPKS HVP

Status: implemented
Date: 2026-12-24

## Problem

Periodic CPKS Hessian-vector products (`solve_periodic_cpks_hvp_with_context`) and $q = 0$ DFPT dynamical matrices (`solve_periodic_dfpt_qpoint`) previously relied on finite-difference shortcuts in two places:

1. `build_periodic_xc_kernel_cache` differentiated $v_{\mathrm{xc}}$ by first-order central finite differences with a fixed step floor (`1e-5`), introducing truncation error on smooth GGA/hybrid functionals and `~8.5e-5` error on low-density meta-GGA (`r2SCAN`) tails.
2. `solve_periodic_cpks_hvp_with_context` and `solve_periodic_dfpt_qpoint` at $q = 0$ used nuclear-displacement finite differences (`kGeomStep`) and response-density finite differences (`eta_step`) for skeletal Fock and Hessian-vector contractions, even for all-electron semilocal RKS where all first and second derivatives of $T, V_{\mathrm{nuc}}, J_{\mathrm{RS-GDF}}$, and $E_{\mathrm{xc}}$ are available analytically.
3. `build_periodic_qpoint_dfpt_integrals` omitted the $q = 0, G = 0$ neutralizing background terms in `b_kq` and `b1_q`, breaking parity between $q = 0$ DFPT and periodic RS-GDF SCF.

## Decision

1. **Analytic second-order $f_{\mathrm{xc}}$ (`detail::compute_periodic_xc_hessian_5x5_rks_cpu`)**:
   - Use exact analytic `point::restricted_response` (`ResponseJet`) for `Pbe` and `Pbe0`.
   - Extend `src/dft/hse06_point.hpp` with second-order forward AD (`Dual2Second` over $(w, s)$ with cancellation-free `d_erfcx`, `d_e1_scaled`, `d_e1_scaled_plus_log`) and `eval_hse06_exchange_spin_hessian`, applying the RKS spin factor `0.5` and explicitly handling the nonzero $\mathbf{g} \to \mathbf{0}$ limit ($-C_x k_{\mathrm{X2S}}^2 \rho^{-4/3} F_{ss}(w, 0) I_3$). Combine with analytic PBE correlation `ResponseJet` for `Hse06`.
   - For `R2scan`, `Program`, and tail fallbacks, use 4th-order Richardson extrapolation in the interior (with step floor scaled down to `1e-12` relative to $\rho$) and a 2nd-order 3-point forward stencil near $\tau = 0$.
2. **Exact $q = 0, G = 0$ RS-GDF background in DFPT**:
   - Add `bg_df_2c * aux_monopoles[p_i] * s0_k[m]` to `b_kq` and `bg_df_2c * aux_monopoles[p_i] * tr_d0_s1[mode]` to `b1_q` when `q_is_zero == true` in `build_periodic_qpoint_dfpt_integrals`.
3. **Zero-FD $q = 0$ DFPT and CPKS HVP for all-electron semilocal RKS**:
   - Route all-electron semilocal RKS without dispersion (`!has_exx && ecp_terms.empty() && !dispersion.has_value()`) at both $q = 0$ and $q \neq 0$ through the analytic DFPT assembly in `solve_periodic_dfpt_qpoint` (reusing `ao_k`, `s0_k`, `f0_k` at $q = 0$) and compute `s1_k`, `f1_skel_k`, `hvp_skel`, and `hvp_resp` analytically in `solve_periodic_cpks_hvp_with_context` with zero `kGeomStep` and zero `eta_step`.
   - Retain the bounded nuclear/response fallback for hybrids, ECPs, and periodic dispersion until their full analytic 2nd-derivative operators are unified.

## Rejected alternatives

- **Keeping a fixed `1e-5` FD floor for meta-GGA $f_{\mathrm{xc}}$**: Exceeds $|\nabla\rho|$ and $\tau$ in low-density tails, distorting $\tau_W$ and $\alpha$ and producing `~8.5e-5` CPKS HVP error on `r2scan-rks`.
- **Skipping the $\nabla_{\mathbf{g}}^2 e_x$ block when $|\mathbf{g}| = 0$ in HSE06**: Incorrect because $F_s(w, 0) = 0$ while $F_{ss}(w, 0) \neq 0$, yielding an error of `~2.5e-2` at stationary density points.

## Invariants

- For restricted spin-paired functionals, $e_{\mathrm{xc}}^{\mathrm{RKS}}(\rho, \mathbf{g}) = 2 e_{\mathrm{xc}}^{\mathrm{spin}}(\rho/2, \mathbf{g}/2) \implies \nabla^2 e_{\mathrm{xc}}^{\mathrm{RKS}} = \frac{1}{2} \nabla^2 e_{\mathrm{xc}}^{\mathrm{spin}}$.
- The $q = 0, G = 0$ RS-GDF background terms in `M(0)`, `b_kq`, and `b1_q` must remain mutually consistent with `PeriodicRsGdfKPoints`.
- All-electron semilocal RKS without dispersion must incur zero finite-difference displacements in CPKS HVP and $q = 0$ DFPT.

## Evidence

- `tests/native/test_periodic_pbe_rks_cpu.cpp` (`test_periodic_xc_hessian_analytic_parity`): verifies PBE (interior & $|\mathbf{g}|=0$), PBE0, HSE06 (small-$w$, mid-$w$, $w>14$, $1<s<15$, $s>15$, $|\mathbf{g}|=0$), and r2SCAN against 4th-order Richardson FD to `< 1e-9` / `< 1e-8`.
- `tests/python/test_periodic_cpks_dfpt.py` (`test_periodic_zero_fd_cpks_and_q0_dfpt_tight_parity_cpu`):
  - `pbe-rks`: `max|cpks - fd1| = 4.96e-9`, `max|dfpt*v - cpks| = 4.93e-13`, `raw_sym_err = 2.72e-14`.
  - `lda-rks`: `max|cpks - fd1| = 5.09e-9`, `max|dfpt*v - cpks| = 4.54e-13`, `raw_sym_err = 1.94e-14`.
  - `r2scan-rks`: `max|cpks - fd1| = 5.50e-9`, `max|dfpt*v - cpks| = 4.29e-13`, `raw_sym_err = 1.49e-14`.

## Consequences

- Eliminates FD step-size sensitivity in semilocal periodic vibrational/phonon linear response and brings $q = 0$ DFPT and CPKS HVP into machine-precision agreement (`< 1e-12`).

## Revisit when

- Analytic second derivatives for periodic screened EXX, ECPs, and periodic D3/D4 dispersion are added to extend the zero-FD path beyond all-electron semilocal RKS.

## References

- Issue #805 (`[Tracking] Periodic/materials roadmap: Cell/PBC, Gamma-point DFT, k-points, stress, hybrids, and phonons`)
- `src/dft/hse06_point.hpp`
- `src/dft/periodic_rks.cpp`
- `src/dft/periodic_response.cpp`
- `src/integrals/periodic_gaussian.cpp`
