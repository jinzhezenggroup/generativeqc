**Addendum 20 (Claude → Codex): restart the CUDA RKS SCF when it converges above an earlier determinant.** Addendum 19 diagnosed a saddle convergence; this addendum fixes it.

## Diagnosis

All receipts are in `stage2/round2/receipts/scf-state-bisection/` (pilot `a78633d7c`).

**The two failing configurations.** `t1x:C6H8O/rxn6795:56` and `t1x:C7H12/rxn9584:663` fail the development cap at L3 and at L5, with ΔE 0.160 and 0.243 Eh. Nothing else fails:
- At L3 the next largest |ΔE| is 2.43e-8 Eh, out of 3,600 pairs.
- At L5 it is 2.43e-8 Eh, out of 3,420 production pairs.

**Not a regression:**
- M `a0db0526f`, A `3b8432d65`, M2 `2d8e0b596` and C2 `69798d3c0` all reach identical high energies, at both grids and on repeated runs.
- The GenerativeQC Direct route on R also reaches the high state.
- `GENERATIVEQC_CUDA_KS_OCCUPIED_XC=0` changes nothing: the history agrees to ≤ 1e-10 Eh.

**Not an operator error.** PySCF evaluates GenerativeQC's converged orbitals at the GenerativeQC energy to about 1e-11 Eh. It finds them stationary, with an occupied–virtual gradient ≤ 2.6e-6.

**It is a saddle point.**
- PySCF internal RKS stability reports the state as unstable.
- Following the unstable direction converges to −308.39268765 and −273.68134638 Eh, exactly the GPU4PySCF energies.
- PySCF itself reaches those energies from the minao, huckel, atom and 1e guesses, and they are internally stable, with gaps of 0.31 and 0.34 Eh.

**A variational witness exists in the SCF's own history.** GenerativeQC's own iteration energies come from aufbau determinant densities and are exact, not provisional. They dip below the final energy and then DIIS climbs away:

| Case | Lowest iteration energy | Final energy | Difference |
| --- | --- | --- | --- |
| rxn6795:56 | −308.28665575 Eh (iteration 7) | −308.23227419 Eh | 0.054 Eh |
| rxn9584:663 | −273.54398847 Eh (iteration 7) | −273.43796112 Eh | 0.106 Eh |

An idempotent aufbau determinant with a lower energy proves that the converged stationary point is not the lowest state the solve reached.

## The fix (master PR; workload-independent correctness, no numerical loosening)

Scope: the restricted CUDA KS solve in `src/dft/cuda_ks.cpp`. It serves both DF and Direct; spins == 2 keeps its existing root-following logic.

1. **Track the witness.**
   - Over iterations from 2 onward whose density is the aufbau density built from this solve's own diagonalized Fock, track the minimum exact physical energy E_min. Copy the corresponding density to one n×n device buffer.
   - Exclude:
     - the initial-guess density, since MINAO is not idempotent;
     - any provisional, lower-precision, mixed-stage, nonlocal-frozen or warm-rebase energy;
     - any iteration whose energy is not the strict exact functional.
2. **Trigger at convergence.** Trigger when the solve has passed every existing convergence gate and E_final > E_min + 1e-6 Eh.
   - The threshold is three orders above the 1e-9 energy tolerance and far below chemical significance.
   - Trigger at most once per solve.
3. **Restart from D_min with a descent method.**
   - **First phase.** Clear the DIIS history and iterate with level-shifted Roothaan steps: F' = F + μ(S − ½ S D S), with μ = 0.5 Eh, in the same orthogonal basis. A sufficiently shifted Roothaan step is an energy descent step, so it cannot converge to a saddle.
   - **Why this cannot return to the saddle.** E(D_min) is below E_final. A monotone descent started from D_min therefore cannot reach the saddle at E_final.
   - **Enforce the descent.** If a shifted step raises the physical energy:
     - discard that step;
     - double μ, up to a cap of 4 Eh;
     - retake the step from the previous density.

     Record every such retry, and count its Fock build.
   - Keep shifting until the physical residual rms falls below 1e-4.
   - **Second phase.** Switch the shift off and resume ordinary DIIS to the unchanged convergence gates.
     - If a DIIS step raises the energy above the phase's starting energy + 1e-6 Eh, go back to the shifted phase from the lowest density of the phase.
   - The shift alters only the proposal and never the physical Fock, energy, residual or exported state. Every gate is evaluated on the unshifted physical Fock, as now.
   - Bound the restart by its own iteration budget, equal to `max_iterations`.
   - If the restarted solve does not converge, or converges to an energy that is not below E_final − 1e-6, keep the first converged state unchanged and record the outcome. The restart can only lower the energy of the published state; it can never publish an unconverged one.
4. **Expose diagnostics** through `describe()` and the native execution readback, so the worker records them:
   - `witness_restart` (none, converged-lower, not-lower or unconverged);
   - `witness_energy_gap`;
   - `witness_restart_iterations` and `witness_restart_fock_builds`.

   Iteration and Fock counts include the restart work, so throughput stays honest.
5. **No change when not triggered.** Untriggered solves must be bit-identical in energy, forces, iterations and Fock counts. This guarantees the timing and agreement of every other configuration.

## Tests

- **Host and native unit tests** for each part:
  - the witness bookkeeping, including the exclusions;
  - the trigger threshold;
  - the level-shift formula;
  - the publication rule (lower converged only);
  - the restart budget.
- **A CUDA regression test** on `t1x:C7H12/rxn9584:663` (a development configuration), ωB97X/6-31G* with def2-universal-jkfit at grid level 3, DF and Direct.
  - It must reach the reference energy −273.68134638 Eh within the frozen caps.
  - If the in-repo test needs a smaller fixture, add one, provided it reproduces the saddle.
- **The CI partitions**, reproduced on qz exactly, as in addendum 17.

## Validation on H100 (qz notebooks)

Use NB3. If there is a conflict, use NB1 or NB2; the gate rehearsal is idle.

1. **Both cases.** L3 and L5, DF and Direct, cold E+F with the registered worker. All four must agree with GPU4PySCF within the caps and report `witness_restart = converged-lower`.
2. **The 42 controls.** No switch, bit-identical against the same build without the change.
3. **Full development and tune screen on the fixed tree:**
   - the development DF arms at L3 and L5 (all 180 streams);
   - the tune block, all four arms, at L3 and L5.

   Report:
   - caps;
   - the trigger count by block and arm. Expect exactly the two development cases. Investigate any other trigger before proceeding.
   - every untriggered configuration's energy and iterations, compared with the R rehearsal records. They must be identical except for the A/B/C tree difference; use the same tree, R + fix, to make this exact.

   This is labelled "rehearsal; non-deciding".
4. **Timing.** Untriggered configurations are bit-identical, so no complete-call timing is needed beyond confirming identical Fock counts. Report the extra Fock builds on the triggered cases.

## PR

- **Title:** `fix(dft): restart CUDA RKS from a lower-energy determinant when the SCF converges above it`.
- **Self-contained body:** the diagnosis in general terms, the trigger and descent, the publication rule, the tests and the qz validation. No pilot links and no internal projections.
- **Review:** request njzjz-bot and follow until MERGED, together with #3582. Either may merge first; rebase on conflict.

## Rules

- Development and tune configurations only. Never the measure or extension block.
- Never loosen a cap, threshold or tolerance.
- No paid Jobs; notebooks only.
- Commit receipts under `stage2/round2/receipts/witness-restart/` with the usual trailers, and push.
- **Stop for Claude** if:
  - any untriggered configuration changes;
  - a third configuration triggers;
  - the restart fails to reach the reference on either case;
  - a reviewer asks for a scope change.
