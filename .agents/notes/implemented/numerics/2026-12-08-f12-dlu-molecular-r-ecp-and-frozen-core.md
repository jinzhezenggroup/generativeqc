# Decision: DLU Molecular-R Hamiltonian, Power-2 ECP Analytic/Grid Split, and Frozen-Core Shell Guards

Status: implemented
Date: 2026-12-08

## Problem

1. **Scalar-relativistic `ΔSR` Hamiltonian mismatch**: Upstream DLU-X2C-1e used
   atom-block decoupling $X$ with atom-block renormalization $R$
   (`dlu_local_r`, zero nuclear derivative of atomic $R$ blocks), whereas
   historical focal F12 `ΔSR` references used atom-block $X$ with **molecular**
   renormalization $R$ (`dlu_molecular_r`). Conflating the two under a single
   name caused systematic `~mEh` discrepancies on `base + ΔSR` and
   `base + ΔCV + ΔSR` replays.
2. **Mixed all-electron/ECP `ΔSR` and heavy-halogen ECP grids**: Mixed systems
   such as `BrF` (`ECP10MDF`) and `FI` (`ECP28MDF`) require skipping X2C
   decoupling on scalar-ECP centers under DLU (avoiding relativistic
   double-counting) and accurate integration of steep power-2 MDF ECP channels
   without regressing the strict `(160,32)->(224,44)` grid-convergence gate
   on general non-power-2 ECP operators.
3. **Energy-ordered frozen-core shell splitting**: Heavy alkali/halide systems
   (e.g., `NaI+` at DZ, stretched `NaBr`) have near-degenerate or inverted
   semi-core shells (such as `I 4d` / `Br 3d` vs. `Na 2s`), so naive prefix
   freezing silently splits an angular-momentum shell.

## Decision

1. **Distinct `X2c1eVariant` modes (`Full`, `DluLocalR`, `DluMolecularR`)**:
   - Added `X2c1eVariant::DluMolecularR` alongside `DluLocalR` and `Full` in
     `src/integrals/x2c_1e.{hpp,cpp}` and exposed it in `F12CorrectionOptions`,
     `F12FocalRequest`, and `generativeqc_f12_focal_execute_v1`.
   - Implemented exact coupled nuclear derivatives for molecular $R$
     renormalization (`dlu_molecular_r`) via Daleckii-Krein spectral pullback
     of $\tilde{S} = S + X^\dagger T X / (2 c^2)$ and $R = S^{-1/2}(S^{1/2}\tilde{S}^{-1}S^{1/2})^{1/2}S^{1/2}$,
     verified against two-step Richardson FD for both all-electron and mixed
     AE/ECP (`BrF`, `FI`) molecules.
   - Under `DluLocalR` and `DluMolecularR`, scalar-ECP centers are explicitly
     skipped during relativistic decoupling (`X = I` and `X_W = 0` on ECP
     blocks, with `R_atom = I` under `DluLocalR` and global molecular `R`
     computed across the full molecule under `DluMolecularR`) and their scalar
     ECP potential is added once without double-counting.
2. **Scoped power-2 ECP analytic/grid split**:
   - Restricted the linear `s`/`p`/`d` analytic split and adaptive grid ladder
     to physical pure power-2 MDF/Stuttgart ECPs (`all_power_two`), preserving
     the strict `(160,32)->(224,44)` checked-grid convergence contract on
     arbitrary non-power-2 test operators.
3. **Unified frozen-core subspace, `0.05 Eh` shell-gap guard, and Löwdin shell-character selection**:
   - Frozen occupied orbitals remain in HF, extended DF Fock, CABS singles,
     `P_OBS`, and `Q_12`, while MP2, CC, and triples correlate active occupied
     orbitals only (supporting both prefix counts and explicit per-spin index
     sets).
   - Added `check_frozen_core_shell_gap_cpu` (default `0.05 Eh` boundary gap
     guard) and `select_frozen_core_orbitals_cpu` (Löwdin `(Z, ecp_core, l)`
     shell-character core selector) so ambiguous energy-ordered prefixes fail
     closed while shell-character selection recovers the exact intended core.
   - Enforced `ΔCV` compatibility guards rejecting all-active valence paired
     with nonzero `ΔCV` and verifying `n_frozen_cv <= n_frozen_valence`.

## Rejected alternatives

- **Replacing `dlu_local_r` in place with `dlu_molecular_r`**:
  Rejected because `dlu_local_r` and `dlu_molecular_r` define distinct
  Hamiltonians with distinct energy and force references; keeping both named
  explicitly prevents silent Hamiltonian drift.
- **Applying the adaptive ECP grid ladder unconditionally to all ECP powers**:
  Rejected because it bypassed the checked-grid failure contract tested by
  `test_native_ecp_direction.py` for non-power-2 operators.

## Invariants

- `dlu_local_r`, `dlu_molecular_r`, and `full_x2c_1e` must remain distinct,
  explicitly named Hamiltonian variants with independent energy and force tests.
- HF and CABS singles energies and forces must remain strictly invariant to
  `n_frozen_core` and `frozen_occupied_indices`.
- Energy-ordered frozen-core cuts with boundary gap `< 0.05 Eh` must fail
  closed unless explicit shell-character selection or explicit indices are
  supplied.

## Evidence

- `generativeqc_f12_3588_part1_tests`: PySCF 2.14.0 frozen-core RHF `H2O` and
  UHF `H2O+` prefix and non-prefix oracles matched to `< 1e-10 Ha`; HF/CABS
  invariance to `< 1e-14 Ha`; incompatible `ΔCV` guard verified.
- `generativeqc_f12_3588_part3_track_d_tests`: All three X2C variants
  (`full_x2c_1e`, `dlu_local_r`, `dlu_molecular_r`) verified on all-electron
  energies and Richardson FD forces (`< 1e-8 Eh/bohr`); `dlu_local_r` and
  `dlu_molecular_r` verified on mixed AE/ECP (`BrF`, `FI`) energies and forces
  while `full_x2c_1e` explicitly rejects mixed AE/ECP systems.
- `generativeqc_f12_3588_part4_focal_tests`: `NaI+` equilibrium and stretched
  `NaBr` shell-gap guard rejection + Löwdin shell-character recovery verified.
- `pytest tests/python/test_native_ecp_direction.py`: passes with `all_power_two`
  scoping.

## Consequences

- Callers reproducing historical fork `base + ΔSR` totals must select
  `X2c1eVariant::DluMolecularR` (`GENERATIVEQC_F12_X2C_DLU_MOLECULAR_R`).

## Revisit when

- Extending X2C-1e to two-component spin-orbit coupling or higher-angular-momentum
  (`g`/`h`) analytic ECP channels.

## References

- Issue #3588; PRs #3589, #3592, #3594, #3597.
- `docs/developer/f12.md`, `src/integrals/x2c_1e.cpp`, `src/posthf/f12_focal.cpp`.
