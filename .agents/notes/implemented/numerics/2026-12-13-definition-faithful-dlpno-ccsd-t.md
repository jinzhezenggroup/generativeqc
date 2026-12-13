# Decision: Single-stack definition-faithful closed-shell GPU DLPNO-CCSD(T0)/(T1)

Status: implemented
Date: 2026-12-13

## Problem

Issue #245 (`[LCC05]`) requires an explicitly defined, closed-shell, energy-only
DLPNO-CCSD / DLPNO-CCSD(T0) / DLPNO-CCSD(T1) capability on top of GenerativeQC's
unified native sparse local-CC engine (`src/posthf/smooth_dlpno_sparse.*`), without
maintaining a duplicate DLPNO solver stack or silently relabeling semicanonical `(T0)`
as iterative `(T1)`. Published names (`DLPNO-CCSD`, `DLPNO-CCSD(T0)`, `DLPNO-CCSD(T1)`,
`LoosePNO`, `NormalPNO`, `TightPNO`, `VeryTightPNO`) must only be exposed with
complete expanded threshold provenance, fail-closed scope contracts, independent
canonical reference parity, and honest RTX 5090 scaling and canonical-crossover data.

## Decision

Add a dedicated single-stack DLPNO facade in `src/posthf/dlpno_ccsd_t.{hpp,cpp}`
(`namespace generativeqc::local_cc`) that translates pinned literature definitions
directly onto `compute_sparse_dlpno_cpu` (`SmoothPnoMode::HardPnoMp2Recovery`,
`hard_spatial_domain = true`, Pipek-Mezey localization, bucketed CUDA execution):

1. **Distinct method identities (`DlpnoMethod`)**:
   - `Ccsd` (`DLPNO-CCSD`): Riplinger & Neese, J. Chem. Phys. 138, 034106 (2013).
   - `CcsdT0` (`DLPNO-CCSD(T0)`): semicanonical diagonal-Fock streaming local triples
     (Riplinger et al., J. Chem. Phys. 139, 134101, 2013) with zero persistent `T3`.
   - `CcsdT1` (`DLPNO-CCSD(T1)`): improved iterative local triples retaining full
     off-diagonal localized occupied Fock couplings `f_mi` (Guo et al., J. Chem. Phys.
     148, 011101, 2018).
2. **Complete expanded threshold presets (`DlpnoPreset`)**:
   - `LoosePNO`: `T_CutPNO=1.0e-6`, `T_CutPairs=1.0e-3`, `T_CutTNO=1.0e-8`,
     `t_cut_pao_atom=1.0e-2`, `t_cut_fit_atom=1.0e-2`, `t_cut_pair_overlap=1.0e-3`,
     `t_cut_triple_overlap=1.0e-4`.
   - `NormalPNO`: `T_CutPNO=3.33e-7`, `T_CutPairs=1.0e-4`, `T_CutTNO=1.0e-9`,
     `t_cut_pao_atom=1.0e-3`, `t_cut_fit_atom=1.0e-3`, `t_cut_pair_overlap=1.0e-4`,
     `t_cut_triple_overlap=1.0e-5`.
   - `TightPNO`: `T_CutPNO=1.0e-7`, `T_CutPairs=1.0e-5`, `T_CutTNO=1.0e-9`,
     `t_cut_pao_atom=1.0e-4`, `t_cut_fit_atom=1.0e-4`, `t_cut_pair_overlap=1.0e-5`,
     `t_cut_triple_overlap=1.0e-6`.
   - `VeryTightPNO`: `T_CutPNO=1.0e-8`, `T_CutPairs=1.0e-6`, `T_CutTNO=1.0e-10`,
     `t_cut_pao_atom=1.0e-5`, `t_cut_fit_atom=1.0e-5`, `t_cut_pair_overlap=1.0e-6`,
     `t_cut_triple_overlap=1.0e-7`.
   - `CanonicalReference`: unscreened full-space DF-CCSD / DF-CCSD(T) limit on the same
     sparse runtime.
   - Custom overrides (`use_custom_thresholds = true`) label `provenance.preset_name`
     as `"Custom"` so advertised `*PNO` presets can never be partially mutated silently.
3. **Fail-closed scope contract**:
   - Rejects `compute_forces = true` (hard-cutoff energy-only endpoint; analytic forces
     belong to the smooth $C^2$ local-CC stack), open-shell (`multiplicity != 1`),
     ECP systems (`!ecp_terms.empty()` or nonzero `atom.ecp_core`), misaligned OBS/AUX
     systems, and insufficient `host_memory_budget_bytes` / `device_memory_budget_bytes`
     without silent fallback to canonical CC.

## Rejected alternatives

- **Standalone DLPNO solver stack separate from `smooth_dlpno_sparse.*`**: Rejected per
  the 2026-12-05 single-stack architecture decision; hard-cutoff and smooth $C^2$ modes
  share the exact same bounded sparse pair/PNO/TNO/CUDA runtime.
- **Advertising `NormalPNO`/`TightPNO` by changing only `T_CutPNO`**: Rejected because
  pair-energy screening (`T_CutPairs`), PAO/fitting domains, and TNO cutoffs must move
  cohesively and be published verbatim in `DlpnoProvenanceMetadata`.

## Invariants

- `DLPNO-CCSD`, `DLPNO-CCSD(T0)`, and `DLPNO-CCSD(T1)` remain distinct in both options
  and output provenance; `(T1)` must iterate off-diagonal `f_mi` couplings rather than
  returning single-pass `(T0)`.
- Hard-cutoff DLPNO never claims analytic gradients (`compute_forces = true` throws).
- Full-space `CanonicalReference` with localized occupied orbitals recovers canonical
  DF-CCSD and iterative `(T1)` recovers canonical DF-CCSD(T) to solver tolerance.
- Explicit host and device memory budgets fail closed before allocation.

## Evidence

### 1. Independent PySCF 2.14.0 DF-CCSD(T) parity (`cc-pVDZ` / `cc-pVDZ-RI`, spherical)

- **Localized-MO full-space canonical recovery (`CanonicalReference`)**:
  - `H2CO` (38 AO): `dHF=2.39e-12`, `dCCSD=2.16e-10`, `d(T1)=2.21e-9 Eh` (`9` iters);
    `|E(T1) - E(T0)| = 4.370e-4 Eh` (genuine semicanonical vs iterative separation).
  - `C2H4` (48 AO): `dHF=2.74e-12`, `dCCSD=2.61e-10`, `d(T1)=5.24e-12 Eh` (`7` iters);
    `|E(T1) - E(T0)| = 2.878e-4 Eh`.
- **Held-out `H2O_dimer` (48 AO, total & interaction energy, `(T1)`)**:
  - `LoosePNO`: `dTot=2.706 mHa`, `dInt=1.707 mHa`, `99.369%` recovery (`26` strong / `17` weak).
  - `NormalPNO`: `dTot=0.436 mHa`, `dInt=0.100 mHa`, `99.898%` recovery (`37` strong / `17` weak).
  - `TightPNO`: `dTot=0.220 mHa`, `dInt=0.069 mHa`, `99.949%` recovery (`47` strong / `8` weak).
  - `VeryTightPNO`: `dTot=0.077 mHa`, `dInt=0.039 mHa`, `99.982%` recovery (`51` strong / `4` weak).
- **Held-out `CH3OH` (48 AO, `(T0)` vs `(T1)`)**:
  - `NormalPNO`: `dCCSD=0.835 mHa`, `d(T0)=0.834 mHa`, `d(T1)=0.143 mHa` (`dTot(T1)=0.978 mHa`).
  - `TightPNO`: `dCCSD=0.218 mHa`, `d(T0)=0.774 mHa`, `d(T1)=0.030 mHa` (`dTot(T1)=0.248 mHa`).
- **Diffuse-augmented `H2CO` (`cc-pVDZ` + diffuse `s,p` on C/O, unequal pair ranks `maxPNO=25` vs `meanPNO=16.8`)**:
  - `NormalPNO (T1)`: `dTot=0.614 mHa`; `TightPNO (T1)`: `dTot=0.251 mHa`.
- **Live RTX 5090 CUDA vs CPU parity (`H2O_dimer`, `NormalPNO`, 12 GPU buckets)**:
  - `DLPNO-CCSD(T0)`: `|dCCSD|=0.000e+00`, `|dTrip|=6.07e-18`, `|dTot|=0.000e+00 Eh`, `peak_dev=44.67 MB`.
  - `DLPNO-CCSD(T1)`: `|dCCSD|=0.000e+00`, `|dTrip|=9.54e-18`, `|dTot|=0.000e+00 Eh`, `peak_dev=72.60 MB`.

### 2. RTX 5090 scaling & canonical DF-CCSD(T) crossover (`def2-SVP`, compact RI, frozen core)

Measured on `node1` RTX 5090 (`sm_120`, `RelWithDebInfo`, `GENERATIVEQC_CUDA_FAST_COMPILE=OFF`,
`benchmarks/dlpno_ccsdt_crossover.cpp`, `use_cuda=true`):

| System | AO / Active Occ | Method & Preset | Pairs (S/W/Tot) | Triples | Wall (s) | Peak Dev / Host (MB) | `dE` vs Canon (mHa) |
| :--- | :---: | :--- | :---: | ---: | ---: | :---: | ---: |
| `C2H6` | 58 / 7 | `CanonicalReference` | 28 / 0 / 28 | 84 | 5.993 | 262.6 / 115.3 | 0.000 |
| `C2H6` | 58 / 7 | `NormalPNO (T0)` | 28 / 0 / 28 | 84 | **1.853** | 77.4 / 55.9 | +0.363 |
| `C2H6` | 58 / 7 | `NormalPNO (T1)` | 28 / 0 / 28 | 84 | 8.160 | 183.1 / 825.1 | +0.144 |
| `C2H6` | 58 / 7 | `TightPNO (T0)` | 28 / 0 / 28 | 84 | **2.505** | 100.3 / 70.3 | +0.299 |
| `C2H6` | 58 / 7 | `TightPNO (T1)` | 28 / 0 / 28 | 84 | 9.538 | 211.6 / 941.9 | +0.079 |
| `C3H8` | 82 / 10 | `CanonicalReference` | 55 / 0 / 55 | 220 | 35.890 | 1180.1 / 333.2 | 0.000 |
| `C3H8` | 82 / 10 | `NormalPNO (T0)` | 55 / 0 / 55 | 220 | **7.350** | 138.9 / 84.8 | +0.704 |
| `C3H8` | 82 / 10 | `NormalPNO (T1)` | 55 / 0 / 55 | 220 | 38.285 | 509.3 / 3143.3 | +0.325 |
| `C3H8` | 82 / 10 | `TightPNO (T0)` | 55 / 0 / 55 | 220 | **10.798** | 252.7 / 93.6 | +0.564 |
| `C3H8` | 82 / 10 | `TightPNO (T1)` | 55 / 0 / 55 | 220 | 56.735 | 779.4 / 4339.8 | +0.181 |
| `C4H10` | 106 / 13 | `NormalPNO (T0)` | 82 / 9 / 91 | 419 | **21.046** | 189.4 / 109.7 | — |
| `C4H10` | 106 / 13 | `NormalPNO (T1)` | 82 / 9 / 91 | 419 | 97.247 | 918.6 / 6160.5 | — |
| `C4H10` | 106 / 13 | `TightPNO (T0)` | 91 / 0 / 91 | 455 | **30.297** | 459.1 / 167.6 | — |
| `C4H10` | 106 / 13 | `TightPNO (T1)` | 91 / 0 / 91 | 455 | 177.879 | 1669.9 / 10343.8 | — |
| `C6H14` | 154 / 19 | `NormalPNO (T0)` | 136 / 45 / 190 | 893 | **64.207** | 365.5 / 210.1 | — |
| `C6H14` | 154 / 19 | `TightPNO (T0)` | 165 / 25 / 190 | 1186 | **119.517** | 821.1 / 365.1 | — |

Honest crossover summary: `NormalPNO (T0)` already beats canonical DF-CCSD(T) by `3.23x`
on `C2H6` and `4.88x` on `C3H8` (with `8.5x` lower peak VRAM), while `C6H14` (`154 AO`)
uses `365.5 MB` VRAM vs `1180.1 MB` for `C3H8` canonical (`82 AO`). On small compact chains
where all triples are active (`C2H6`, `C3H8`), iterative `(T1)` remains slower than
single-pass canonical `(T)` due to off-diagonal `f_mi` iterations and compressed `T3`
storage, while cutting triples error by `2.2x–4.0x` relative to `(T0)`.

## Consequences

- Provides a clean, single-stack, literature-pinned closed-shell DLPNO-CCSD/(T0)/(T1)
  endpoint with zero solver duplication and full CPU/CUDA parity.
- Retains explicit separation between algorithmic approximation error and solver residual.

## Revisit when

- Open-shell UHF hard-cutoff DLPNO-CCSD(T0)/(T1) or ECP/frozen-core parity is added.
- A batched GPU iterative `(T1)` contraction path reduces host-side `(T1)` `T3` transfer
  overhead on medium chains (`C4H10+`).

## References

- Issue #245 (`feat(local-cc): implement definition-faithful GPU DLPNO-CCSD(T0)/(T1) [LCC05]`)
- `src/posthf/dlpno_ccsd_t.{hpp,cpp}`, `tests/native/test_dlpno_ccsd_t.cpp`,
  `benchmarks/dlpno_ccsdt_crossover.cpp`
