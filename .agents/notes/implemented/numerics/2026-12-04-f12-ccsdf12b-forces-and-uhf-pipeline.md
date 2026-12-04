# Decision: Analytic CCSD-F12b − MP2-F12 forces and open-shell UHF F12 focal pipeline

Status: implemented
Date: 2026-12-04

## Problem

Issue #3530 (tracked in #3532) required two major production capabilities on the
native C++/TensorIR AOT F12 stack without introducing any dense `O(V^4)` ERI
allocation or legacy Python orchestration:

1. Exact analytic Cartesian nuclear forces for `Δ(CCSD-F12b − MP2-F12)` and
   perturbative triples `(T)` and `(T+)` in both closed-shell RHF and open-shell
   UHF, integrated directly into componentwise focal assembly (`execute_f12_focal_cpu`).
2. Full open-shell UHF energies and analytic nuclear forces across every focal
   component: `HF+CABS`, `MP2-F12/3C(FIX)` (same-spin `αα`/`ββ` and opposite-spin
   `αβ` with explicit spin-flipped cross-overlap `S_αβ`), `CCSD-F12b − MP2-F12`,
   spin-blocked `(T)`/`(T+)`, frozen-core `ΔCV`, spin-free X2C-1e/DLU-X2C-1e
   `ΔSR` (with identical scalar ECPs on both sides), and $\alpha$/$\beta$
   same-root continuity checks.

## Decision

1. **Build-time AOT UHF MP2-F12 pair kernels**:
   Wired the existing TensorIR emitters `emit_same_spin_pair_aot_{cpu,cuda}(with_df=True)`
   and `emit_opposite_spin_pair_aot_{cpu,cuda}(with_df=True)` into
   `tools/generate_f12_aot.py` and `cmake/GenerativeQCGeneratedSources.cmake`
   (`generated_f12_mp2_{same,opp}_spin_{cpu.hpp,cuda.cuh}`).
2. **Shared RHF and UHF F12 force pullback sessions**:
   Added `MolecularF12ForceSession` (`src/posthf/f12_molecular.{hpp,cpp}`) and
   `MolecularUhfF12ForceSession` (`src/posthf/f12_molecular_uhf.cpp`) so
   `f12_ccsd.cpp` and `f12_ccsd_uhf.cpp` reuse the exact converged DF-RHF/DF-UHF
   reference, CABS+ orthogonalization (anchored to one shared OBS span), OBS
   correlation DF tensors, and coupled CPHF Z-vector pullback without re-solving
   SCF or duplicating AO derivative contractions.
   - The public `v1` C ABI (`generativeqc_df_mp2_f12_{energy,forces}_v1` in
     `src/api/c_api_f12.cpp`) keeps its documented closed-shell `multiplicity != 1 -> NOT_IMPLEMENTED`
     guard while the C++ runtime supports both RHF and UHF automatically.
   - The union RI system (`OBS + CABS`) reuses already-normalized shell objects
     without re-invoking `validate_and_normalize`, preventing double primitive
     normalization.
3. **Zero-`O(V^4)` CCSD-F12b Lambda & nuclear-gradient pullback**:
   - Exploits the exact algebraic cancellation of uncoupled geminal `B`, `X`,
     and occupied `V` terms from `ΔE = E(CCSD-F12b) - E(MP2-F12)`.
   - Streams all 4-virtual particle-particle ladder contractions in primal,
     Lambda-GMRES, and parameter pullback through build-time AOT
     `ucc_df_ladder_{primal,tau_vjp,factor_vjp}` (`generated_f12_ucc_df_ladder_cpu.hpp`).
   - Streams all projected `V_sp` couplings and reverse-mode cotangents through
     build-time AOT `cc_f12_v_tile` / `cc_f12_v_tile_vjp` (`generated_f12_ccsd_v_tile_cpu.hpp`).
   - For UHF, packs only independent antisymmetric coordinates `(i < j, a < b)`
     for `t2aa` and `t2bb` in the Lambda-GMRES vector so the transpose Jacobian
     is strictly nonsingular even on small or empty same-spin blocks (`oa < 2` or
     `va < 2`).
   - Spin-blocked UHF `(T)` (`aaa`, `aab`, `abb`, `bbb`) evaluates forward
     energies, per-occupied-spin-orbital partitions for `(T+)`, and exact
     reverse-mode cotangents using BLAS GEMMs over `O(V^3)` per-triple scratch
     buffers (never materializing `O(O^3 V^3)` `T3`), populating the 16-slot
     telemetry buffer with trailing `(T1, D1, max|t1|, max|t2|)` diagnostics.
   - Köhn `(T)-F12` remains explicitly closed-shell and energy-only per #3202.
4. **Open-shell UHF `ΔCV`, `ΔSR`, and focal assembly**:
   - Added DF-UHF + frozen-core DF-UMP2 energy and coupled-CPHF force drivers in
     `src/posthf/f12_corrections.cpp` for `compute_delta_cv_df_mp2_cpu` and
     `compute_delta_sr_df_mp2_cpu` (supporting both Full X2C-1e and DLU-X2C-1e
     plus mixed heavy-atom scalar ECPs).
   - Enabled analytic `ΔCCSD-F12b` + `(T)`/`(T+)` forces in `execute_f12_focal_cpu`
     and extended `F12FocalSlotContinuityState` / `evaluate_focal_richardson_fd_forces_cpu`
     to validate occupied-subspace SVD overlaps for both $\alpha$ and $\beta$ spin channels.

## Rejected alternatives

- **Materializing dense `gvvvv` or `T3` tensors**: rejected because it violates
  the bounded-memory `O(V^2)` / `O(V^3)` streaming contract and would break on
  production basis sets.
- **Solving UHF Lambda in full redundant `[oa, oa, va, va]` space**: rejected
  because symmetric `t2aa`/`t2bb` components lie in the nullspace of the
  antisymmetric residual Jacobian `A^T`, causing GMRES stagnation.
- **Porting fork Python orchestration**: rejected per #3532 architecture
  invariants; all production kernels live in native C++ and build-time TensorIR AOT.

## Invariants

- Zero dense `O(V^4)` ERI or `O(O^3 V^3)` `T3` allocation in primal, Lambda, or
  nuclear-gradient stages.
- Exact closed-shell invariance: running UHF (`unrestricted = true`) on a
  closed-shell singlet must reproduce RHF on every energy (`< 1e-10 Eh`) and
  every analytic force component (`< 1e-9 Eh/bohr`).
- `KohnTf12EnergyOnly` must continue rejecting `compute_forces = true` and
  open-shell UHF inputs with `std::invalid_argument`.
- `generativeqc_df_mp2_f12_{energy,forces}_v1` C ABI must continue returning
  `GENERATIVEQC_STATUS_NOT_IMPLEMENTED` for `multiplicity != 1`.

## Evidence

Verified in `tests/native/test_f12_3530.cpp` (`generativeqc_f12_3530_tests`):
- RHF `H2O` `DF-CCSD-F12b(T)/(T+)` analytic vs 4-point Richardson FD:
  `ΔCCSD-F12b = 1.99e-11`, `(T) = 8.11e-13`, `(T+) = 5.99e-11`, `TOT = 9.91e-10 Eh/bohr`.
- Full RHF `H2O` CBS + `ΔCCSD-F12b` + `(T+)` + `ΔCV` + `ΔSR` focal analytic vs FD:
  `1.85e-09 Eh/bohr`.
- Closed-shell `H2O` RHF vs UHF invariance:
  `dE_tot = 4.12e-13`, `dE_CV = 6.94e-18`, `dE_SR = 2.13e-13`,
  `max_dF_cc = 9.08e-13`, `max_dF_focal = 1.46e-12`.
- Independent PySCF 2.14.0 oracle on open-shell `H2O+` doublet:
  `dHF = 2.84e-14`, `dUMP2 = 4.75e-13`, `dDCV = 1.66e-15`, `dUCCSD = 1.75e-11`,
  `d(T) = 1.15e-13 Ha`.
- Open-shell `H2O+` doublet `ΔCV` (`5.45e-15`), `ΔSR` Full-X2C (`4.31e-10`) and
  DLU-X2C (`3.34e-10`), and full UHF focal assembly (`8.41e-10 Eh/bohr`,
  $\alpha$+$\beta$ `min_sigma = 1.00`).
- Open-shell `OH` doublet `DF-UCCSD-F12b(T)/(T+)` analytic vs FD:
  `ΔCCSD-F12b = 4.48e-11`, `(T) = 1.82e-13`, `(T+) = 4.02e-12`, `TOT = 2.08e-10 Eh/bohr`.
- Heavy-ECP open-shell `HBr+ (ECP10MDF)` `DF-UMP2-F12` (`2.84e-09`) and
  `ΔSR (DLU-X2C + ECP10MDF)` (`5.65e-10 Eh/bohr`).

## Consequences

- `f12_ccsd_uhf.cpp` and `f12_molecular_uhf.cpp` add complete native CPU UHF
  coverage while keeping RHF paths lean and zero-overhead.
- CUDA AOT headers for `mp2_f12_{same,opp}_spin` are now generated at build time,
  ready for future device-resident UHF MP2-F12 dispatch.

## Revisit when

- Adding device-resident CUDA dispatch for open-shell UHF `MP2-F12`, `CCSD-F12b`,
  or a `v2` C ABI supporting open-shell F12 calculations.

## References

- Issue #3530, Tracking Issue #3532
- `src/posthf/f12_molecular.{hpp,cpp}`, `src/posthf/f12_molecular_uhf.cpp`
- `src/posthf/f12_ccsd.{hpp,cpp}`, `src/posthf/f12_ccsd_uhf.cpp`
- `src/posthf/f12_corrections.{hpp,cpp}`, `src/posthf/f12_focal.{hpp,cpp}`
- `tests/native/test_f12_3530.cpp`
