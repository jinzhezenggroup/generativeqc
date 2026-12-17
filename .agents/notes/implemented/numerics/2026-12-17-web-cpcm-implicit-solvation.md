# Decision: Self-Consistent SwIG C-PCM Implicit Solvation for Web Workbench

Status: implemented
Date: 2026-12-17

## Problem
Browser-based quantum chemistry calculations in GenerativeQC previously supported
gas-phase energies, forces, optimizations, and vibrations only. Adding genuine
self-consistent implicit solvation (C-PCM) to the Web WASM workbench required:
1. Smooth, differentiable cavity discretization supporting exact analytic nuclear
   forces for geometry optimization and central-difference vibrations;
2. Direct self-consistent coupling inside HF, RKS/UKS DFT, and GFN1/GFN2-xTB SCF
   loops without outer macro-iterations; and
3. Zero ABI, behavior, or performance impact on native C++/CUDA builds.

## Decision
1. **Smooth York & Karplus (1999) SwIG C-PCM engine in `examples/web/cpcm.hpp`**:
   - Scaled Bondi/Mantina/UFF atomic radii (`1.2x`, Z=1..118) with exact
     octahedral Lebedev-110 (`natoms <= 25`, `zeta_leb = 4.90101060987`,
     `sw_frac = 0.12`) and Lebedev-50 (`natoms > 25`, `zeta_leb = 4.89250673295`,
     `sw_frac = 0.16`) angular grids and $C^2$ quintic switching functions.
   - Symmetric positive-definite Gaussian-blurred surface-interaction matrix $S$
     factorized once per geometry with `Eigen::LLT<Eigen::MatrixXd>`, dielectric
     scaling $f(\varepsilon) = (\varepsilon - 1)/\varepsilon$, polarization free
     energy $\Delta G_{\text{pol}} = \frac{1}{2} \mathbf{q}^T \mathbf{V}$, and
     exact Gauss-divergence cavity volume.
   - Thread-parallel McMurchie-Davidson packed-upper-triangle AO ESP cache
     (through $f$ shells, 64 MiB cap) with bounded streaming fallback for large
     systems and `integrals::build_esp_integrals` /
     `contract_weighted_esp_geometry_derivative` fallback for $g+$ angular
     momentum shells.
   - Exact analytic nuclear gradients covering SwIG metric derivative
     $\frac{1}{2 f(\varepsilon)} \mathbf{q}^T (\partial S / \partial \mathbf{R}) \mathbf{q}$,
     nuclear-tessera Coulomb derivatives, basis-center and probe electronic
     derivatives (HF/DFT), and charge-coupled atomic derivatives (GFN1/GFN2-xTB).
2. **Strictly `#ifdef __EMSCRIPTEN__` thread-local hook in `src/runtime/web_solvation_hook.hpp`**:
   - Minimal RAII `AoScope` and `XtbScope` callbacks invoked from single
     canonical Fock/potential/gradient sites in `rks.cpp`, `uks.cpp`,
     `dft_method.cpp`, `mean_field_driver.cpp`, `gfn2/scc_driver.cpp`,
     `gfn2_cpu_execution.cpp`, and `gfn1_cpu_execution.cpp`.
   - Compiles away completely on native builds (zero overhead, zero ABI changes).
3. **Web UI & Catalog (`examples/web/solvation.mjs`)**:
   - 15 built-in presets (Gas Phase + 14 chemical solvents) plus Custom
     $\varepsilon \in (1, 10^6]$, full zh/en localization, overview metrics for
     Solution Energy, $\Delta G_{\text{solv}}$ (`kcal/mol` & `Eₕ`), Cavity Area
     (`Å²`), Cavity Volume (`Å³`), and induced Surface Charge $Q_{\text{surf}}$.

## Rejected alternatives
- **Outer SCF macro-iterations around unmodified gas-phase solvers**: Rejected
  because each macro-step would re-run full SCF convergence (3–6x slower in
  WASM) and complicate analytic nuclear gradients.
- **Using generic AD `contract_weighted_esp_geometry_derivative` for all $s/p/d/f$
  shells**: Rejected as the primary hot path because instantiating full $3N+3$
  `Jet`s per primitive pair per tessera is ~100x slower than specialized
  McMurchie-Davidson derivative recurrences; retained strictly as the bounded
  $g+$ fallback.
- **Hard GePol / unsmoothed sphere intersections**: Rejected because discontinuous
  tessera appearance/disappearance breaks force continuity and finite-difference
  gradient parity during geometry optimization.

## Invariants
- $\varepsilon = 1.0$ (`none`) must reproduce gas-phase energies to `< 1e-12 Ha`.
- In RHF/UHF (`mean_field_driver.cpp`), `0.5 * Tr(D(H + F))` already accounts for
  $\frac{1}{2} \mathbf{q}^T \mathbf{V}_{\text{el}}$, so only
  $\frac{1}{2} \mathbf{q}^T \mathbf{V}_{\text{nuc}}$ is added to the total energy.
- In GFN2-xTB (`gfn2_cpu_execution.cpp`), `driver_state.free_energies` already
  contains the C-PCM polarization energy added in `evaluate_scc_energy_system`;
  never add it a second time in `SystemExecution::infer`.
- `engine.mjs` must always reset `_gqc_web_set_solvation(1.0, 0)` in `finally`.
- `CentralForceSnapshot` in `bridge.cpp` must key on `dielectric` so cached gas
  and solvent central forces cannot cross-contaminate vibrational analysis.

## Evidence
- Born spherical ion oracle in Water ($\varepsilon = 78.3553$):
  - GFN2-xTB ($\text{F}^-$, $\text{Cl}^-$, $\text{Li}^+$): `0.0000%` error on
    both $\Delta G_{\text{pol}}$ and Gauss's law $Q_{\text{surf}} = -f(\varepsilon) Q$.
  - RHF/def2-SVP ($\text{Li}^+$): `0.0022%` error on $\Delta G_{\text{pol}}$ and
    `0.0011%` on $Q_{\text{surf}}$ (gate `< 1%`).
- Neutral polar molecules in Water vs Gas Phase:
  - $\text{H}_2\text{O}$ RHF/def2-SVP: $\Delta G_{\text{solv}} = -5.859$ kcal/mol,
    dipole $2.1326 \to 2.3657$ D, area $48.67\,\text{Å}^2$, volume $30.62\,\text{Å}^3$.
  - $\text{H}_2\text{O}$ PBE/def2-SVP: $\Delta G_{\text{solv}} = -4.935$ kcal/mol,
    dipole $1.9354 \to 2.1684$ D; monotonic polarity trend Hexane ($-2.22$) <
    THF ($-4.27$) < Water ($-4.93$ kcal/mol).
  - $\text{HCN}$ PBE/def2-SVP: $\Delta G_{\text{solv}} = -4.494$ kcal/mol,
    dipole $2.7322 \to 3.3728$ D.
- Analytic force parity vs central finite differences (`h = 2e-4 Bohr`, gate `< 1e-5 Ha/Bohr`):
  - $\text{H}_2\text{O}$ RHF/STO-3G: `6.185e-9 Ha/Bohr`
  - $\text{H}_2\text{O}$ PBE/STO-3G: `6.296e-9 Ha/Bohr`
  - $\text{H}_2\text{O}$ GFN2-xTB: `5.695e-9 Ha/Bohr`
  - $\text{H}_2\text{O}$ GFN1-xTB: `5.186e-9 Ha/Bohr`
  - $\text{OH}$ PBE-UKS/STO-3G: `1.255e-8 Ha/Bohr`
- WASM-MT artifact size: `19,862,834` bytes (`18.94 MiB < 20.5 MiB`).

## Consequences
- Slight `#ifdef __EMSCRIPTEN__` hook surface (6–15 lines per solver file) in
  CPU SCF/xTB drivers, cleanly isolated behind `src/runtime/web_solvation_hook.hpp`.
- Post-HF methods (MP2/CCSD) inherit the solvated HF reference orbitals (`cpcm-hf-ref`).

## Revisit when
- First-class native CLI/Python/CUDA implicit solvation (C-PCM / SMD / ddCOSMO)
  is promoted into `src/solvation/`, at which point `examples/web/cpcm.hpp` and
  `src/runtime/web_solvation_hook.hpp` can be superseded by the unified native API.

## References
- Barone & Cossi, *J. Phys. Chem. A* 1998, 102, 1995–2001.
- York & Karplus, *J. Phys. Chem. A* 1999, 103, 11060–11079.
- Verification suite: `node examples/web/solvation-unit-test.mjs build-web-mt/examples/web/site`.
