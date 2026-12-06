# Decision: Smooth DLPNO audit closure — 4-way hard/smooth crossings, triple-local DF adjoints, UHF dual-domain/F12/SR, upstream focal dispatch, and calibration/scaling

Status: implemented
Date: 2026-12-06

## Problem

The December 5, 2026 independent implementation and acceptance audit of native `generativeqc::local_cc` Smooth DLPNO (`5ff018f318`) identified remaining NO-GO / pending items after PR #3570 (P0 invariants) and PR #3571 (sparse-block execution core):

1. **4-way hard vs smooth crossing evidence**: `smooth_dlpno_spatial` previously lacked a true energy-only hard spatial branch (`hard_spatial_domain`) that genuinely changes parent PAO/fit/pair members, local metrics, and integrals, and lacked per-pair PNO spectrum diagnostics and 4-way one-sided branch extrapolation on LiH and Water Dimer (`cc-pVDZ`) alongside full-axis finite-difference verification (`6/6`, `18/18`).
2. **Smooth triple-local DF fitting**: `smooth_dlpno_triples` previously used only global DF factors in local `(T0)`/`(T1)` rather than smooth triple-local DF fitting with exact reverse-mode adjoints.
3. **Open-shell UHF full dual-domain & full-axis heavy-halogen ECP**: `smooth_dlpno_uhf` lacked spin-resolved moving PAO virtual domains, regularized local DF fitting, and independent smooth UMP2-PNO compression (`SmoothMp2Pno`) with exact reverse-mode analytic forces, and default tests only checked representative ECP axes rather than all 9/9 axes on BrH₂ and IH₂.
4. **Open-shell UHF F12/CABS, UHF X2C-1e `ΔSR`, upstream `f12::execute_f12_focal_cpu` Smooth dispatch, and native DF-GPU UKS → Smooth-UHF handoff**: open-shell F12/CABS and X2C `ΔSR` were rejected in `smooth_dlpno_focal`, upstream `f12_focal` did not dispatch Smooth DLPNO, and end-to-end native DF-GPU UKS (`CudaKsPlan`) → Smooth-UHF `dm0` handoff had not been executed on live hardware.
5. **Preset accuracy calibration, Psi4 CH₄ / aug-cc-pVTZ oracle comparison, and all-off vs dual-domain scaling / focal timing**: `SmoothNormal` / `SmoothTight` / `SmoothNormalControl` needed matched-cost calibration against `HardPnoMp2Recovery` and `FullCanonical` on training + held-out molecular sets (energies, dimer interaction energies, and analytic forces), Psi4 `dlpnocc-2` CH₄ / `aug-cc-pVTZ`, all-off vs dual-domain alkane scaling on CPU & GPU, and multi-cardinal focal E vs E+F timing.

## Decision

Keep all local-CC work strictly inside the single unified native `generativeqc::local_cc` stack (no second local-CC stack):

- **True energy-only `hard_spatial_domain` & 4-way crossing audit**:
  - Add `bool hard_spatial_domain{false}` to `SmoothSpatialDlpnoOptions`, using step indicators at `pao_hi`, `pao_spec_hi`, `fit_hi`, and `pair_hi` that genuinely change parent domain members, local metrics `M_ij`, and integrals; fail closed (`std::invalid_argument`) if `compute_forces=true`.
  - Expose `mp2_partial_pno_count`, `pao_gram_hard_rank`, and `pno_occupations` in `SmoothSpatialPairDiagnostic` and fix the frozen-core orbital offset (`ref.eps[n_occ_tot + a]`) in the spatial Lambda preconditioner.
  - Use 4-offset one-sided quadratic branch extrapolation (`d, 2d, 4d, 8d`, `d = 5e-4 bohr`, fine vs coarse quadratic error estimate `/ 3`) in `tests/native/test_smooth_dlpno_audit_crossings.cpp` rather than 2-point finite differences across a step.
- **Smooth triple-local DF fitting & exact adjoints**:
  - Add `enable_triple_local_fitting`, `triple_fit_lo`, `triple_fit_hi`, `triple_fit_gamma` to `SmoothLocalTriplesOptions`, building per-triple smooth local auxiliary weights and regularized metrics $M_{ijk} = W J W + \gamma(I - W^2)$ with full reverse-mode pullbacks (`bar_j_ao_extra`, `bar_3c_ao_extra`, `bar_l_occ_extra`, `bar_c_vir_extra`, `bar_d_atom`) through `smooth_dlpno_spatial.cpp`.
- **Open-shell UHF full dual-domain**:
  - Add spin-resolved moving PAO projection $F_{\text{sp}} = U_v^T \operatorname{diag}(w_{\text{pao}}) U_v$ ($U_v = S^{1/2} C_{\text{vir}}$), regularized local DF fitting $K_{\text{fit}} = W M^{-1} W$, and independent smooth UMP2-PNO (`SmoothMp2Mode::SmoothMp2Pno`, `mp2_n_lo/hi`) with separate `mp2_anchor_forces` for $E_{\text{CC,inc}} = E_{\text{CC,pair}} - E_{\text{MP2,anchor}}$, rotated eigenbasis preconditioning, expanded singles filter activation, and `kMaxDiis = 16` / `max_it = 240`.
- **Open-shell UHF F12/CABS, UHF X2C-1e `ΔSR`, upstream `f12_focal` Smooth provider, and native DF-GPU UKS handoff**:
  - Wire `compute_molecular_df_mp2_f12_uhf_cpu` and UHF X2C-1e `ΔSR` (`sr_opts.unrestricted = use_uhf`) into `smooth_dlpno_focal.cpp`, enforcing same-root HF energy and $\alpha/\beta$ active occupied subspace overlap checks while failing closed on UHF F12 with `n_frozen_core != 0`, `(T+)`, or separate `df_jk_aux_system`.
  - Add `F12FocalRequest::smooth_dlpno` and `high_ccsd_slot` to `src/posthf/f12_focal.{hpp,cpp}` so upstream `f12::execute_f12_focal_cpu` dispatches Smooth DLPNO directly while retaining `FullCanonical` parity with the canonical F12 focal path.
  - Add end-to-end native DF-UKS (`dft::CudaKsPlan` on CUDA when GPU is visible, `scf::run_uks` on CPU) → `dm0_{alpha,beta}` → dual-domain Smooth UHF-DLPNO-CCSD(T0) handoff verification in `tests/native/test_smooth_dlpno_phase4_uhf.cpp`.
- **Sparse local-AO exchange ring, contiguous local-fit `(T0)`, and resident CUDA workspace**:
  - Eliminate per-iteration `cudaMalloc`/`cudaFree` inside `SparseCudaContext` via reusable resident `DeviceBuffer<double>` scratch.
  - Contract Step 4.4e exchange rings in Löwdin-AO (`u_v = S^{1/2} C_vir`) local neighborhoods and pre-transpose `three_center` into contiguous `[naux, nbf, nbf]` for local-fitting `(T0)` when `nz_aux < 0.75 * naux`.

## Rejected alternatives

- **Simulating hard spatial domains by narrowing quintic bandwidth to `1e-12` or post-hoc counting**: rejected because it does not genuinely swap domain members/metrics and creates artificial derivative spikes instead of true hard branch limits.
- **2-point central finite differences across hard crossings**: rejected because a step discontinuity produces $O(1/h)$ spikes that cannot distinguish energy steps from slope kinks; one-sided 4-offset quadratic branch extrapolation cleanly separates $\Delta E$ and $\Delta G$ with honest uncertainties.
- **Using linear diatomic OH or exact-$T_d$ CH₄ for multi-solver UHF-F12 / CPHF force benchmarks**: rejected because exact point-group orbital degeneracy ($\pi_x/\pi_y$ on OH, $t_2$ on $T_d$ CH₄) causes arbitrary gauge mixing across independent SCF solvers or triggers CPHF near-degeneracy guards; non-degenerate bent H₂O⁺ / H₃ and slightly symmetry-broken C₁ geometries eliminate gauge ambiguity cleanly.

## Invariants

- Hard-mode force requests (`HardPnoMp2Recovery`, `StepWeight`, `hard_spatial_domain=true`) always fail closed with `std::invalid_argument`.
- All smooth analytic force checks (isolated and overlapping all-layer, closed-shell and open-shell UHF, ECP, F12/CABS, X2C `ΔSR`, upstream `f12_focal`) satisfy `< 1e-7 Eh/bohr` against 4-point Richardson FD, and smooth one-sided boundary jumps satisfy $|\Delta G| + \sigma_G < 10^{-6}\,E_h/a_0$.
- Closed-shell and open-shell Smooth F12 focal slots explicitly record `is_hybrid_f12_conventional_cc = true` (molecular DF-MP2-F12/3C(FIX) + conventional local CC increment) and enforce same-root SCF & occupied-subspace agreement.
- Sparse CPU/CUDA execution preserves `< 1e-12 Eh` parity vs canonical DF-CCSD(T) in the full-space limit and `< 1e-15 Eh` CPU vs CUDA parity on RTX 5090.

## Evidence

- **Triple-local DF fitting (`Audit 1`, 9/9 axes)**: full-1 limit `|dE_T| = 3.17e-17 / 4.64e-17`, `max|dF_T| = 1.36e-15 / 1.58e-15`; isolated local-fit `(T0)`/`(T1)` `T_err = 9.79e-10 / 3.09e-9 Eh/bohr`; overlapping all-8-layer `(T0)`/`(T1)` `TOT_err = 4.76e-9 / 4.72e-9 Eh/bohr`.
- **4-way crossings (`Audit 2` LiH/6-31G & `Audit 3` Water Dimer/cc-pVDZ)**:
  - LiH `R_sp* = 5.014122 bohr`: `DualHard` `dE = +8.162e-3 Eh, dG = -4.609e-3 Eh/bohr` vs `DualSmooth` `dE = -3.28e-12 Eh, dG = +5.42e-10 ± 5.08e-9 Eh/bohr`; `R_pno* = 4.210344 bohr`: `SmoothSpatial_HardPNO` `dE = -7.635e-4 Eh` (`OnlySmoothMP2 -2.660e-4` + `OnlySmoothCC -4.976e-4`) vs `DualSmooth` `dE = -1.14e-11 Eh, dG = -1.00e-8 ± 1.56e-8 Eh/bohr`; simultaneous interior 6/6-axis FD `TOT = 3.693e-9 Eh/bohr`.
  - Water Dimer / cc-pVDZ `delta_OO* = -0.015789 A`: `DualHard` `dE = +1.929e-6 ± 1.27e-7 Eh` (15σ step) vs `DualSmooth` `dE = +6.44e-11 ± 8.31e-11 Eh, dG = -9.29e-8 ± 1.25e-7 Eh/bohr`; both `n_hi` (`1.00e-7 ± 4.76e-8`) and `n_lo` (`9.95e-8 ± 4.77e-8`) band edges pass `< 1e-6 Eh/bohr`; full 18/18-axis FD passes (`3.76e-8 Eh/bohr` fixed-parent cc-pVDZ, `6.19e-9 Eh/bohr` moving dual-domain).
- **UHF dual-domain, 9/9 ECP, UHF F12/SR, upstream `f12_focal`, and live RTX 5090 DF-GPU UKS handoff**:
  - UHF dual-domain 6/6-axis FD: full-1 `4.39e-11`, PAO-only `7.54e-9`, local-fit-only `7.33e-9`, SmoothMp2Pno-only `2.93e-9`, ALL-COUPLED `(T0)`/`(T1)` `5.01e-10 Eh/bohr`.
  - Heavy-halogen 9/9-axis ECP FD: `H2Br+` `8.65e-9`, `H2I+` `4.74e-8`, `BrH2 (T0/T1)` `1.62e-8 / 1.62e-8`, `IH2 (T0/T1)` `5.71e-9 / 5.68e-9 Eh/bohr`.
  - Bent H₂O⁺ UHF F12/CABS + X2C `ΔSR` 9/9-axis focal FD: `TOT = 2.22e-9 Eh/bohr`; upstream `f12::execute_f12_focal_cpu` canonical parity `|dE| = 6.78e-13, max|dF| = 1.90e-12`, dual-cardinal `high_ccsd_slot` + `(T+)` 6/6-axis FD `2.66e-11 Eh/bohr`.
  - Live RTX 5090 `CUDA-DF-GPU-UKS` (`CudaKsPlan`) → Smooth-UHF `dm0` handoff on bent H₃ doublet: `|dE_hf| = 4.44e-16 Eh`, `|dE_tot| = 3.52e-12 Eh`, `max|dF| = 6.18e-11 Eh/bohr`.
- **Calibration, Psi4 CH₄ / aug-cc-pVTZ, and scaling**:
  - Psi4 `dlpnocc-2` CH₄ / `aug-cc-pVTZ` + `aug-cc-pVTZ-RI` (`freeze_core=False`): `FullCanonical` matches independent PySCF 2.14.0 single-RI DF-CCSD(T) to `|dHF| = 5.76e-13`, `|dCC| = 1.07e-8`, `|dT| = 5.38e-10 Eh`; `SmoothTight` recovers `99.990%` CCSD (`0.0248 mEh`), `SmoothNormal` recovers `99.985%` (`0.0359 mEh`).
  - Training (`H2O, CH4, NH3, C2H6, H2O-dimer`) & held-out (`HF, H2CO, CH3OH, HF-dimer, C3H8`) `cc-pVDZ`/`cc-pVDZ-RI`: `SmoothTight` recovers `99.98%`–`100.00%` CCSD (`H2O-dimer` `ΔE_int` err `0.058 kcal/mol`, held-out `HF-dimer` `0.051 kcal/mol`); `SmoothNormal` recovers `99.96%`–`99.99%` (`0.163` / `0.149 kcal/mol`); analytic force accuracy vs canonical DF-CCSD `1.0e-6`–`6.25e-4 Eh/bohr`.
  - Linear alkane scaling: DZ `C4–C10` (`test_smooth_dlpno_sparse`) `C4` speedup `4.59x`, `C4->C10` `p = 3.48`, CPU vs RTX 5090 `dCCSD = 1.11e-16, dT0 = 8.67e-19`; `6-31G/cc-pVDZ-RI` `C4` speedup `2.92x` (CPU) / `2.74x` (GPU), `C6` speedup `6.29x` (CPU, `372.4s -> 63.9s`, `All-Off p = 5.71 -> Dual-ON p = 3.70`) / `6.03x` (GPU), bounded O(1) `meanPNO ≈ 17.0`, `meanTNO ≈ 22.3`, `peak_trip_MB = 25.2 MB` at `C8`.

## Consequences

- Honest remaining architectural boundaries:
  1. F12 Smooth focal slots implement a hybrid molecular DF-MP2-F12/3C(FIX) + conventional local CC increment recipe (`is_hybrid_f12_conventional_cc = true`), not full local CCSD-F12b pair-specific geminal coupling.
  2. Analytic nuclear forces run on the dense Smooth driver (`smooth_dlpno_spatial/triples/uhf/focal`, $O^2 V^2$ / $O^3 V^3$ storage), while the sparse-block engine (`smooth_dlpno_sparse`) currently provides energy-only bounded-memory execution.
  3. On short chains `C4–C10`, effective wall-time scaling is `p ≈ 3.5–3.8` (vs `p ≈ 5.7` dense canonical) because global DF-RHF, global AO→MO transforms, wide local-fit domains on 4–8 carbon chains, and CPU-side exchange-ring/`(T0)` transforms dominate before asymptotic $O(N)$ onset on longer chains.

## Revisit when

- True local CCSD-F12b pair-specific geminal coupling is implemented in `generativeqc::local_cc`.
- Sparse-block reverse-mode analytic forces or GPU-offloaded exchange-ring / `(T0)` local transforms are added to `smooth_dlpno_sparse`.

## References

- Prior notes: `2026-12-04-smooth-dlpno-uhf-screening-and-focal.md`, `2026-12-05-smooth-dlpno-invariants-and-per-orbital-tplus.md`, `2026-12-05-sparse-block-smooth-dlpno-core.md`.
- Tests: `tests/native/test_smooth_dlpno_audit_crossings.cpp`, `tests/native/test_smooth_dlpno_audit_calibration.cpp`, `tests/native/test_smooth_dlpno_phase4_uhf.cpp`, `tests/native/test_smooth_dlpno_phase4_focal.cpp`, `tests/native/test_smooth_dlpno_sparse.cpp`.
