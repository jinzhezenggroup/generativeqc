# Decision: Smooth DLPNO SO(3) spatial weights, size-consistent UHF singles, per-orbital Kállay (T+), and frozen-core/ΔCV guards

Status: implemented
Date: 2026-12-05

## Problem

An independent source and verification audit of Smooth DLPNO Phases 1–4 (#3547, #3548, #3552, #3553) identified four scientific-correctness and invariant gaps in the closed-shell and open-shell drivers:

1. **RHF spatial $SO(3)$ non-invariance**: `smooth_dlpno_spatial.cpp` and `smooth_dlpno_triples.cpp` applied nonlinear quintic smoothstep weights and pair/triple products directly to per-AO components $d_{i\mu} = (S L)_{\mu i}^2$, breaking 3D rigid-rotation invariance inside the transition band.
2. **RHF ΔCV core-valence double counting**: `SmoothSpatialDlpnoOptions` lacked `n_frozen_core`, so the closed-shell focal driver correlated all occupied orbitals (including O 1s) while also adding `delta_cv = E(n_frozen=0) - E(n_frozen=1)`.
3. **UHF singles non-extensivity**: `smooth_dlpno_uhf.cpp` normalized per-orbital singles filters $W_{s,\sigma}[i]$ by total occupied partner count `cnt = (n_a - 1) + n_b`, causing distant zero-weight fragments to dilute $W_{s,\sigma}[i]$ and perturb isolated-fragment energies and forces.
4. **Global single-ratio `(T+)` non-extensivity and weak F12/Smooth same-root guards**: `smooth_dlpno_focal.cpp` passed length-1 total energies to `evaluate_tplus_cpu`, giving $q_{\text{tot}}(T_A+T_B) \neq q_A T_A + q_B T_B$ and spurious inter-fragment forces, and did not verify same-root/same-JK alignment or record hybrid F12/CC provenance.

## Decision

- **RHF atom-summed $SO(3)$ descriptors & frozen core**:
  - Compute $d_{\text{atom}}[i, A] = \sum_{\mu \in A} (S L)_{\mu i}^2$ and assign all AOs on atom $A$ the shared scalar PAO weight $w_{\text{pao}}[i, A] = f(d_{\text{atom}}[i, A])$. Pair and triple screening use $s_{ij} = \sum_A d_{\text{atom}}[i, A] d_{\text{atom}}[j, A]$ and $s_{ijk} = \sum_A d_{\text{atom}}[i, A] d_{\text{atom}}[j, A] d_{\text{atom}}[k, A]$.
  - Add `n_frozen_core` to `SmoothPnoCcsdOptions` and `MolecularDfMp2F12Options`, localizing and correlating only active occupied orbitals $[n_{\text{frz}}, n_{\text{occ}})$ while keeping core orbitals in HF, Fock, CABS singles, $Q_{12}$, and full RHF CPHF (`pullback_cpl_pipek_mezey(..., occ_col_offset)`).
- **UHF size-consistent singles normalization & external `dm0` handoff**:
  - Normalize $W_{s,\sigma}[i]$ by $D_i = S_i + \varepsilon (1 - f(S_i; 0, \delta))$ where $S_i$ sums partner pair weights $w_{ij}$ ($\varepsilon = 10^{-6}, \delta = 10^{-3}$), propagating exact $\bar{D}_i \to \bar{S}_i \to \bar{w}_{ij}$ cotangents. Distant zero-weight partners contribute strictly zero to both numerator and denominator.
  - Add optional `initial_density_alpha` / `initial_density_beta` (`dm0`) to `SmoothUhfDlpnoOptions` (building iteration-1 $J/K$ directly from the external symmetric spin densities before reconverging DF-UHF) and expose converged `scf_density_alpha` / `scf_density_beta` on the result.
- **Per-occupied-orbital Kállay `(T+)` in shared localized frame & focal guards**:
  - Keep canonical `f12_correction_energy` / `f12_correction_forces` unchanged for non-`(T+)` recipes. When `(T0+)` or `(T1+)` is requested, warm-start `f12_molecular` from the Smooth SCF density, verify same-root HF energy ($< 10^{-8}\,E_h$) and active occupied subspace overlap $O = (C^{\text{f12}}_{\text{act}})^T S C^{\text{sp}}_{\text{act}}$ ($\max_{i,j} |(O^T O - I)_{ij}| \le 10^{-7}$), rotate the active RI F12 tensors by $U_{\text{eff}} = O U_{\text{loc}}$ to obtain semicanonical per-localized-orbital $F_i$ (using the rotated occupied Fock diagonal; equal in sum to canonical $E_{\text{F12}}$ for identity or degenerate-subspace rotations, and a separate semicanonical approximation under non-degenerate occupied mixing), invoke `evaluate_tplus_cpu` on packed active $(M_i, F_i, T_i)$, and pull $\sum_i c^{\text{f12}}_i F_i$ back through both canonical RI forces and exact $\bar{U}_{\text{loc}} = O^T \bar{U}_{\text{eff}}$ into Pipek-Mezey CPL alongside weighted local MP2 and local triples forces.
  - Fail closed if `delta_cv_slot.options.n_frozen_valence != main_n_frozen_core` or if a closed-shell Smooth F12 slot sets a separate `df_jk_aux_system`. Record explicit `is_hybrid_f12_conventional_cc`, `n_frozen_core`, `cabs_ranks`, `same_root_max_hf_diff`, `same_root_max_subspace_error`, and per-orbital `tplus_orbital_scales` / `tplus_high_orbital_scales` in `SmoothDlpnoFocalProvenance`.

## Rejected alternatives

- **Using canonical $F_i$ directly with localized $(M_i, T_i)$ for `(T+)`**: rejected because canonical orbitals do not match Pipek-Mezey ordering and delocalize across identical non-interacting fragments, breaking per-orbital matching and fragment additivity.
- **Non-smooth `std::max(S_i, eps)` for UHF singles denominator**: rejected because it introduces a kink at $S_i = \varepsilon$; the $C^2$ quintic floor keeps forces smooth everywhere while giving exact $D_i = S_i$ whenever $S_i \ge 10^{-3}$ (a one-electron doublet with $n_{\alpha}=1, n_{\beta}=0$ has $S_i = 0$ and uses $D_i = \varepsilon = 10^{-6}$).

## Invariants

- Rigid 3D $SO(3)$ rotations on spherical bases preserve closed-shell spatial+PNO+triples energies ($< 10^{-10}\,E_h$) and covary forces ($< 10^{-9}\,E_h/a_0$).
- Adding distant zero-weight fragments at 5000 bohr preserves UHF smooth singles/PNO/triples correlation energies and forces ($< 10^{-8}$) and per-orbital Kállay `(T+)` energies and forces ($< 10^{-8}$) even when fragments have distinct $q_i$.
- Closed-shell Smooth focal ΔCV refuses mismatched `n_frozen_core` vs `n_frozen_valence`; F12/Smooth slots refuse separate unshared JK auxiliary fits and verify same-root SCF agreement.
- Water monomer PNO band-edge continuity meets `< 1e-6 Eh/bohr` for both raw $\pm 10^{-6}\,a_0$ difference and two-step one-sided boundary extrapolation.

## Evidence

CPU Release + `sccache 0.16.0` native verification (6/6 suites passing):
- `generativeqc_smooth_dlpno_phase1_tests`: `n_lo` raw `8.970e-07` / extrap `1.043e-12`, `n_hi` raw `8.125e-07` / extrap `2.190e-12 Eh/bohr`.
- `generativeqc_smooth_dlpno_phase2_tests`: $SO(3)$ `dE=4.263e-14`, `max_dF=2.814e-13`; H₂O `n_frozen_core=1` 9-axis FD `MP2=2.626e-11`, `CC_inc=7.409e-12`, `TOT=3.926e-09 Eh/bohr`.
- `generativeqc_smooth_dlpno_phase3_tests`: `(T0)`/`(T1)` $SO(3)$ `dE3=1.256e-18 / 1.235e-18`, `dF3=7.442e-18 / 7.028e-18`; `n_frozen_core=1` FD `T_err=2.336e-13 / 2.195e-13 Eh/bohr`.
- `generativeqc_smooth_dlpno_phase4_uhf_tests`: `H3+H2@5000` `dE_MP2=6.675e-11`, `dE_CC=6.256e-10`, `dE_T0=1.752e-12`, `max_dF_corr=3.045e-09`; external `dm0` handoff `dE=6.588e-13`, `max_dF=9.630e-11`.
- `generativeqc_smooth_dlpno_phase4_focal_tests`: H₂O+H₂ `n_frozen_core=1` focal `T0+_err=5.369e-14`, `T1+_err=3.014e-12`, `TOT_err=2.884e-10 / 4.874e-09`; `LiH+LiH@5000` (`q_A=106.7 != q_B=98.2`) `dE_T+=8.510e-13`, `max_dF_T+(A)=2.137e-12`; `high_ccsd_slot` CBS FD `err_T+=1.747e-12`, `err_tot=9.168e-09`.
- `generativeqc_f12_3199_3200_forces_tests`: all existing F12 analytic force checks pass.

## Consequences

- Closed-shell Smooth focal slots with F12 still represent a hybrid recipe (canonical molecular DF-MP2-F12/3C(FIX) + conventional local CCSD increment) until true local CCSD-F12b coupling is implemented; this is now explicitly surfaced via `is_hybrid_f12_conventional_cc`.
- On Cartesian $d/f$ bases, atom-summed $(SL)^2$ is only strictly $SO(3)$-invariant for spherical AOs and Cartesian $s/p$; Cartesian $d/f$ invariance would require Mulliken/Löwdin descriptors and metric-covariant PAO projection.

## Revisit when

- True local CCSD-F12b coupling, sparse-block storage, or separate `df_jk_aux_system` support is added to `smooth_dlpno_spatial`.
- Cartesian $d/f$ Smooth PAO domains are required.

## References

- Prior Smooth DLPNO PRs: #3547, #3548, #3552, #3553
- Prior note: `.agents/notes/implemented/numerics/2026-12-04-smooth-dlpno-uhf-screening-and-focal.md`
