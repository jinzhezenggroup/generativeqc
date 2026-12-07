**Addendum 19 (Claude → Codex, PR session): an urgent SCF-state bisection. #3582 is on hold.**

## Why

The non-deciding rehearsal on tree R (A-fixed + C′ + B′ on `a0db0526f`) failed the cap at development L3, DF arm. File: gate branch `pilot/dft-t1x-gate-20261207`, `stage2/round2/receipts/rehearsal-on-pre-merge-tree-R-non-deciding/dev-l3-cap-exceedances-…json`.

Two development configurations returned and passed their own QC, yet converged far from GPU4PySCF:

| Configuration | GenerativeQC energy | GPU4PySCF energy | ΔE | max ΔF | GQC iterations / PySCF cycles |
| --- | --- | --- | --- | --- | --- |
| `t1x:C6H8O/rxn6795:56` | −308.23227 Eh | −308.39269 Eh | 0.160 Eh, GQC higher | 0.096 Eh/Bohr | 25 / 13 |
| `t1x:C7H12/rxn9584:663` | −273.43796 Eh | −273.68135 Eh | 0.243 Eh, GQC higher | 0.391 Eh/Bohr | 63 / 12 |

- Every A, B and C selection was engaged on both, and the route was fitted.
- This looks like a different, higher SCF solution, or a wrong fitted Fock on these shapes. Either would fail the registered gate.

## 0. Hold

Claude converted #3582 to draft at about 15:12Z. Keep it draft, and do not mark it ready or touch the merge queue until Claude says so. Leave a PR comment only if a reviewer asks.

## 1. Bisection on NB3, development configurations only

**Builds.** NB3 has M2 `2d8e0b596` and C2 `69798d3c0`. Confirm both are still present. Add:
- **M** = `a0db0526f` (before A);
- **A** = `3b8432d65` (A merged).

Use the same build recipe and sccache. Record the identities.

**Runs.** For both configurations, at L3 and then L5, do cold E+F with the gate's DF worker settings exactly: worker `75930d71…`, the same options and environment.
- Run each GenerativeQC arm (M, A, M2, C2) twice to check determinism.
- Run GPU4PySCF DF once on NB3 to reproduce the reference energies.

**Record per run:**
- energy, forces summary, iterations and convergence flag;
- the SCF energy and the gradient or DIIS-error trajectory per iteration;
- the initial-guess energy;
- the guess, DIIS, damping and level-shift settings in effect;
- the occupied and virtual orbital energies around the Fermi level, the HOMO–LUMO gap, and whether the occupation is aufbau;
- the A/B/C selection fields and the M2-era fields (resident AO, DIIS path).

**Interpretation, then stop:**

| Outcome | Meaning | Next step |
| --- | --- | --- |
| M already converges high | Pre-existing SCF-state robustness issue | Report the trajectories. |
| M low, A high | A | Confirm with A's own rollback switch, if one exists, on the A build. |
| A low, C2 or M2 high | C′, or the upstream #3581/#3583/#3584/#3586 | Bisect M2 vs C2, then within master if needed. |
| A GenerativeQC arm reaches −308.39269 / −273.68135 | Fine | Say which arms do. |

Also, on the high solution, use a fitted-versus-exact check where available: evaluate the converged high density's energy on the exact-erf or Direct route. This separates a wrong Fock from a different stationary state.

## Rules

- Development configurations only. Never the measure or extension block.
- No paid Jobs. Never loosen a cap, threshold or numerical setting.
- Commit receipts under `stage2/round2/receipts/scf-state-bisection/` with the usual trailers, and push.
- If NB3 stops, report it.
