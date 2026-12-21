# Decision: Native CPU Periodic GFN2-xTB Gamma-Point Energy Architecture (P1.1)

Status: implemented
Date: 2026-12-21

## Problem

Issue #805 Phase P1.1 requires native 3-D Gamma-point periodic GFN2-xTB CPU
energy execution while:

1. keeping generic lattice/PBC geometry independent of any method-specific
   science (`generic-lattice` dependency policy);
2. preserving molecular GFN2 runtime bridge boundaries and zero-regression
   behavior in `src/xtb/native/src/runtime/gfn2_cpu_execution.cpp`;
3. guaranteeing exact Ewald $\alpha$-invariance, unimodular lattice-basis
   invariance, and exact large-supercell convergence to molecular GFN2; and
4. invalidating SCC warm-start checkpoints whenever the unit cell changes.

## Decision

1. **Generic native lattice owner**: Added `src/core/periodic_cell.{hpp,cpp}`
   (`generativeqc::core::PeriodicCell`) with row-major Bohr direct lattice
   validation, reciprocal lattice $L B^T = 2\pi I$, Cartesian/fractional
   transforms, exact Cauchy-Schwarz direct/reciprocal search bounds, and smooth
   $C^2$-quintic Wigner-Seitz nearest-image weights.
2. **Dedicated periodic GFN2 CPU owner**: Added
   `src/xtb/native/src/runtime/gfn2_periodic_cpu_execution.{hpp,cpp}` reusing
   existing `BasisPlan`, `IntegralPlan`, `evaluate_shell_pair_sdq_cpu`,
   `ES2Plan`, `ES3Plan`, `AES2Plan`, `MullikenPlan`, `EigensolverPlan`,
   `SccMixerPlan`, and shared D4 tables without modifying molecular
   `gfn2_cpu_execution.cpp`.
3. **Ewald and Wigner-Seitz numerical contract**:
   - Periodic ES2 uses 3-D point-charge Ewald including the uniform background
     constant $-\pi / (V \alpha^2)$ so every matrix element $J_{st}$ is
     individually $\alpha$-invariant, combined with smooth Wigner-Seitz
     short-range Klopman-Ohno corrections for distinct atoms ($i \neq j$).
   - For same-atom pairs ($i = j$), $\mathbf{T} = \mathbf{0}$ is the unique
     Wigner-Seitz image, contributing the onsite Klopman-Ohno limit $+\gamma$
     with zero short-range subtraction from $\mathbf{T} \neq \mathbf{0}$ images
     at $|\mathbf{T}| = L$.
   - Direct-space lattice enumerations for pair-centered Ewald and AES2 damping
     sums add the cell half-diagonal margin $\frac{1}{2}(|\mathbf{a}| +
     |\mathbf{b}| + |\mathbf{c}|)$ and apply exact spherical distance filtering
     so cutoffs are invariant under unimodular lattice transformations
     $L \to U L$.
4. **Warm-start and fail-closed boundaries**:
   - `PeriodicWarmCheckpoint` stores the executed 3×3 lattice and transitions to
     `kFreshInvalidatedState` whenever the lattice changes.
   - Public C ABI (`generativeqc_system_create_periodic_v1` and periodic energy
     diagnostic getters) and Python `Cell` execution admit neutral 3-D
     Gamma-only CPU `gfn2-xtb` `energy` via `Calculator.singlepoint` and
     `PreparedBatch`, while failing closed (`NotImplementedError`) for forces,
     stress, charged cells, CUDA, other methods, mixed batches, and non-admitted
     endpoints.

## Rejected alternatives

- **Embedding periodic branches inside `gfn2_cpu_execution.cpp`**: Rejected to
  keep molecular runtime bridge boundaries clean and avoid contaminating
  molecular warm/batch paths.
- **Applying short-range Klopman-Ohno subtraction to `same_atom` (`i == j`)
  nonzero images at $r = L$**: Rejected because $\mathbf{T} \neq \mathbf{0}$
  images lie outside the Wigner-Seitz cell ($r \le L/2$) and introduce a
  spurious $-\frac{1}{2\gamma^2 L^3}$ error even for zero-dipole supercells.

## Invariants

- `src/core/periodic_cell.{hpp,cpp}` must never reference `model/gfn2/`,
  `gfn2_`, or `gfn2.`.
- ES2 and AES2 energies must remain invariant to Ewald $\alpha$ variations
  within $< 10^{-10}$ Eh.
- Nonpolar large supercells must converge as $O(L^{-5})$ without any $O(L^{-3})$
  artifact; polar large supercells must match $-\frac{2\pi}{3 V}\mu^2$ and
  Richardson-extrapolate to molecular GFN2 within $< 5 \times 10^{-8}$ Eh.
- Changing the lattice must always invalidate warm SCC checkpoints.

## Evidence

- `tests/native/test_periodic_gfn2_cpu.cpp` (`generativeqc_periodic_gfn2_cpu_tests`):
  unimodular Wigner-Seitz invariance, ES2/AES2 Ewald $\alpha$-invariance across
  rock-salt LiF, diamond Si, and triclinic H2O, C API singlepoint/batch, and
  warm-start lattice invalidation.
- `tests/python/test_periodic_gfn2_energy.py`: capability/fail-closed matrix,
  large-supercell nonpolar $O(L^{-5})$ and polar Richardson extrapolation
  against molecular GFN2, symmetry/translation/permutation/unimodular
  invariances across ionic, covalent, molecular, and triclinic crystals, and
  `PreparedBatch` warm-start reuse.

## Revisit when

- Phase P1.2 (analytic periodic GFN2 forces) and P1.3 (analytic periodic GFN2
  stress) extend `gfn2_periodic_cpu_execution.{hpp,cpp}` and relax the
  energy-only capability gate.
- Phase P1.4 adds CUDA periodic GFN2 execution.

## References

- Tracking issue #805
- `manifests/maintenance/periodic_asset_inventory.json`
- `docs/reference/python_execution_contracts.md`
