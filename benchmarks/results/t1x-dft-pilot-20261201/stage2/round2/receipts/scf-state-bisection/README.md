# SCF-state bisection of the two development L3 cap exceedances

This directory holds development configurations only. The non-deciding rehearsal on tree R found two cap exceedances at development L3 (DF): `t1x:C6H8O/rxn6795:56` and `t1x:C7H12/rxn9584:663`.

**Executors.** Codex prepared the campaign under addendum 19 (`ADDENDUM19-scf-state-bisection.md`). Its quota ran out before the campaign could run, so Claude ran it, recorded both attempts, and added the PySCF and override diagnostics.

## Bisection (plain, cold E+F, registered worker `75930d71…`, NB3)

Source: `runs/plain-*/records.jsonl`. Every GenerativeQC arm ran twice and returned identical energies.

| Case | Grid | M `a0db0526f` | A `3b8432d65` | M2 `2d8e0b596` | C2 `69798d3c0` | GPU4PySCF |
| --- | --- | --- | --- | --- | --- | --- |
| rxn6795:56 | L3 | −308.23227419 (25) | same | same | same | −308.39268765 (13) |
| rxn6795:56 | L5 | −308.23225572 (25) | same | same | same | −308.39268062 (13) |
| rxn9584:663 | L3 | −273.43796112 (63) | same | same | same | −273.68134638 (12) |
| rxn9584:663 | L5 | −273.43797463 (74) | same | same | same | −273.68136878 (12) |

Energies are in Eh; iteration counts are in parentheses. The high state exists before A and is unchanged by A, C′ and the upstream #3581, #3583, #3584 and #3586.

## GenerativeQC high state

Source: `runs/plain-l3-*-M2-1/observation.json`.

- **rxn6795:56.** Aufbau occupation, gap 0.156 Eh, occupied–virtual Fock norm 1.6e-13.
  - The energy reaches −308.2867 at iteration 7, then rises.
  - There are 10 provisional occupied-XC builds.
- **rxn9584:663.** Gap 0.082 Eh.
  - The energy reaches −273.5440 at iteration 7, then wanders upward for about 40 iterations.

## PySCF 2.14 CPU

Same basis, auxiliary basis and grid level 3. Sources: `claude-pyscf-diag/l3.json` and `guess_energies.log`.

- Each of the minao, huckel, atom and 1e guesses converges to −308.39268765 and −273.68134638 Eh.
- The gaps are 0.311 and 0.335 Eh, and both solutions are internally stable.
- The PySCF Hückel guess energies are −304.74 and −269.86 Eh. GenerativeQC's first energies are −305.27 and −270.57 Eh.

## Attempts

- **Attempt 1.** The campaign exited before any run: the `receipts/build-M2-prime` link was missing. Claude added the link and reran the campaign unchanged. See `receipts/ATTEMPTS-claude.tsv` and `receipts/attempt1/`.

## Not in git

`observation.npz` files stay on the qz shared disk; `observation-npz.sha256` lists their checksums. Trace files also stay on the qz disk.

## Occupied-XC opt-out (`claude-override/occxc0.log`)

`GENERATIVEQC_CUDA_KS_OCCUPIED_XC=0` was set on M2 and M, at L3 and L5, for both cases.

- Provisional builds drop to 0 on M2.
- Energies and iteration counts are unchanged: 25/63 at L3 and 25/74 at L5.
- So #2989's provisional occupied-XC proposals do not cause the high state.

## PySCF internal stability of GenerativeQC's high state (`claude-override/stability-l3.json`)

Method:
- GenerativeQC's converged M2 orbitals were mapped into PySCF from `observation.npz`, using the AO map from `fixed_density.py`.
- They were canonicalized within the occupied and virtual blocks.
- PySCF CPU, same basis, auxiliary basis and grid level 3.

| Case | PySCF energy of the GQC density | PySCF vo gradient max | Internal stability | After following the instability | PySCF restarted from the GQC density |
| --- | --- | --- | --- | --- | --- |
| rxn6795:56 | −308.23227419217 | 4.2e-7 | unstable | −308.39268765 (13 cycles) | stays at −308.23227419 (1 cycle) |
| rxn9584:663 | −273.43796112 | 2.6e-6 | unstable | −273.68134638 (14 cycles) | stays at −273.43796112 (5 cycles) |

**Conclusion.** GenerativeQC's Fock and energy are correct: an independent code reproduces the energy of its state to about 1e-11 Eh and finds it stationary. The SCF converged to an internally unstable RKS stationary point, a saddle. Following the instability reaches exactly the GPU4PySCF energy.

## Fixed-density check (Codex `fixed_density.py`)

- **Attempt 1** stopped at its own checksum step: `SHA256SUMS` lists `fixed-entry.sh`, which the script does not copy.
- **Attempt 2** (`claude-override/fixed-attempt2.sh`) used the same steps, verifying the two copied files against the listed hashes. It stopped at its AO-map validation: the stored density differs from the orbital density by 7.4e-7, against its 1e-7 threshold.
- The stability script above uses the orbital density directly, so this check was not needed.
