# Decision: Probe the HOMO->LUMO rotation of converged CUDA RKS states and restart downhill

Status: implemented
Date: 2026-12-08

## Problem

A strict-FP64 CUDA RKS solve can converge to an aufbau internal saddle: the
density is stationary, the orbitals are aufbau-filled and the residual,
canonical-density and energy gates all pass, yet a single occupied/virtual
rotation lowers the energy. On Transition1x `C3H3NO3/rxn6966:201`
(wB97X/6-31G(d), `def2-universal-JKFIT`, Treutler level 5) the cold Huckel
guess with the #3599 DIIS policy converges to such a state 0.1098 Eh above the
ground state, for both DF and Direct exchange; levels 3, 4, 6 and 7 reach the
ground state. The saddle's frontier gap (0.195 Eh) is ordinary, so no gap or
occupation heuristic flags it.

Independent GPU4PySCF energies on the captured GQC density show the negative
direction is the canonical HOMO->LUMO rotation of F[D]
(dE(0.1 rad) = -9.6e-4 Eh; the ground state gives +1.26e-3 Eh, and the
HOMO-1->LUMO and HOMO->LUMO+1 rotations are uphill at the saddle). SCF
restarted from 0.1 or 0.3 rad falls back into the saddle; from 0.6 rad it
reaches the ground state.

## Decision

1. After an RKS attempt finishes (energy and forces final, final-state token
   valid), `CudaKsPlan::probe_frontier_rotation` evaluates
   `E[D(theta)] - E[D]` with
   `D(theta) = D + 2 (c c^T - h h^T)`, `c = cos(theta) h + sin(theta) l`,
   where h/l are the canonical HOMO/LUMO columns of the accepted F[D].
   The energy uses the SCF's own strict operators: `enqueue_primary_jk`, the
   range correction, the device-fused XC replay and the `diagnostics` kernel.
2. Probe densities and saved outputs borrow the idle DIIS history
   (`fock_history`, `residual_history`, at least three slots). J, K, K_lr and
   the XC potential/totals/error are saved and restored, the resident J/K
   source census is advanced as in `profile_fixed_density_components`, and the
   final DF occupied-projection lease is revoked so its consumers take their
   fallback. Energy and forces are final before the probe runs, so a stable
   state keeps its energy, forces and token.
3. `methods/ks_frontier_stability.hpp` holds the policy: probe 0.1 rad,
   threshold 1e-6 Eh; a downhill state is line searched at {0.3, 0.6, 0.9}
   rad, the two lowest rotated densities seed restarts (at most three), and
   the discarded saddle's energy becomes a ceiling. A restarted state is
   accepted only when it is strictly below the ceiling and its own probe is
   not downhill; otherwise the item fails closed with `NUMERICAL_FAILURE`, its
   final state and warm record are invalidated, and nothing is published.
4. The warm candidate moved into the discarded state's warm record is returned
   before a restart, so only the accepted state publishes a warm start.
5. `KsExecutionSelection` gains `frontier_probe_energies`,
   `frontier_restarts`, `frontier_discarded_iterations`,
   `frontier_discarded_fock_builds` and `frontier_outcome`
   (0 not probed, 1 stable, 2 lower stable state after restart, 3 probe
   unavailable). `GENERATIVEQC_CUDA_KS_FRONTIER_PROBE=0` disables the probe.

Stopping tolerances, residual and canonical-density proofs, iteration budgets
and the DIIS policy are unchanged.

## Rejected alternatives

- **Full orbital Hessian / Davidson stability analysis**: correct but needs a
  response-kernel path for every XC route; the one-direction energy probe uses
  only operators the SCF already validated, and the measured saddle's negative
  mode is 97-99% HOMO->LUMO.
- **Restarting from the 0.1 rad probe density**: falls back into the saddle
  under DIIS (measured); the line search picks a seed past the barrier.
- **Changing the cold guess or DIIS policy for this geometry**: the saddle is
  reached through an ordinary path, and a different guess only moves which
  geometries are affected.

## Invariants

- A stable state is published as without the probe: energy and forces are
  computed before it, the token is unchanged, and later requests on the same
  owner agree with probe-off runs within the solver's run-to-run
  reproducibility (separate cold solves already differ by up to ~2e-13 Eh and
  ~5e-11 Eh/Bohr, so bitwise equality across processes is not a usable check).
- A restarted state replaces the original only when strictly lower and itself
  not downhill along its own frontier rotation; never publish the higher state.
- The probe never publishes a density generation or touches staged D/W leases.

## Evidence

H100 80GB HBM3, CUDA 12.9, g++-12, Release, `sm_90`, wB97X/6-31G(d),
`def2-universal-JKFIT`, default cold start; probe on vs
`GENERATIVEQC_CUDA_KS_FRONTIER_PROBE=0` on the same build:

- `C3H3NO3/rxn6966:201`, Treutler 3-7, DF and Direct: the L4/L5 saddles
  (-396.21321 Eh, 31-37 iterations) are rejected and restarted once to the
  ground state (5 probe energies, 15 iterations). L5 DF lands 3.6e-9 Eh from
  GPU4PySCF 1.9.3, and L5 Direct matches the MINAO-guess ground state.
  L3/L6/L7 are stable and unchanged.
- The two #3599 structures (`C6H8O/rxn6795:56`, `C7H12/rxn9584:663`), DF and
  Direct, L3 and L5: stable, unchanged iterations, DF within 3.2e-10 Eh of
  GPU4PySCF 1.9.3.
- Transition1x tune block (12 reactions, cold E+F, off/on/off per
  configuration in one process): 274 DF configurations at L3 and at L5, and
  59 Direct configurations at L3 and at L5. All are stable, with identical
  iterations. Probe on vs off differ by at most 4.5e-13 Eh and 7.0e-10 Eh/Bohr,
  and the two probe-off solves by up to 5.1e-13 Eh and 2.6e-10 Eh/Bohr, with
  the same median. Wall-time overhead on stable states (one probe energy):
  DF L3 +1.6% (+4.7 ms per configuration), DF L5 +2.8% (+14 ms), Direct L3
  +3.9% (+112 ms), Direct L5 +4.0% (+122 ms).
- A restarted saddle at L5 costs 1.05 s -> 1.39 s (DF) and 5.7 s -> 8.9 s
  (Direct) for the whole item.

## Revisit when

- An orbital-Hessian stability analysis exists for CUDA RKS, or UKS/ROKS and
  nonlocal-correlation routes need the same guard.
- A measured saddle has a negative mode that is not dominated by the frontier
  pair.

## References

- `src/dft/cuda_ks.cpp` (`evaluate_frontier_rotation`)
- `src/dft/cuda_ks_kernels.cu` (`frontier_rotation_density_kernel`)
- `src/methods/ks_frontier_stability.hpp`
- `src/methods/dft_method.cpp` (`frontier_followup`)
- `tests/python/test_ks_frontier_stability_policy.py`
- `tests/python/test_ks_frontier_stability_cuda.py`
