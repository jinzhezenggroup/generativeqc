# Final-master checks on F (addendum 21, PR-session part)

F is `5f8269e5c630855e07bde02e06caedecb14d4ffb`. All device work ran on NB3, `qb-prod-gpu046`, 1×H100. The controller was written by Codex (`gpt-6.2-sol`), which reached its usage limit at 01:33Z. Claude reviewed both scripts before they ran, watched the run, and wrote this receipt. Numbers come from `nb3/` and from the reductions in `reduced/`.

| Window (UTC, 2026-12-08) | Step | Exit | H100 card-hours |
| --- | --- | --- | --- |
| 01:16:02–02:03:46 | build F | 0 | 0.796 |
| 02:04:00–02:07:43 | 42-call qualification | 0 | 0.062 |
| 02:07:43–02:10:17 | two development cases | 0 | 0.043 |

## 1. Touched-path comparison

See [SOURCE-COMPARISON.md](SOURCE-COMPARISON.md). Each difference between F and the qualified A and C2 trees comes from a merged upstream PR: #3582, #3584, #3585, #3587, #3595, #3596 or #3599.

## 2. 42-call qualification on F

42/42 PASS under the frozen DF caps of 4e-8 Eh and 5e-5 Eh/Bohr.

**Selections.** These match the qualified C2 record on every call: routes, ranks, stored rows, panels, tiles, the XC provider, resident AO, A/C engagement and the refusal trace. There are zero selection differences and zero trace issues.

| Grid | Calls | max \|ΔE\| vs oracle (Eh) | max force component (Eh/Bohr) | Iterations C2 → F | Fock builds C2 → F |
| --- | --- | --- | --- | --- | --- |
| L3 | 21 | 6.27e-9 | 6.93e-6 | 278 → 287 | 278 → 287 |
| L5 | 21 | 6.27e-9 | 6.99e-6 | 278 → 287 | 278 → 287 |

**Iteration changes.** The +9 iterations on each grid (+3.2%) come from #3599: the cold iteration-0 Fock no longer enters DIIS, and the DIIS metric is orthonormal. Per call the change runs from −1 to +2. The per-call values are in [`reduced/CONTROL-DELTAS.tsv`](reduced/CONTROL-DELTAS.tsv).

## 3. The two development saddle cases on F

The run used the registered worker `75930d71…`, cold E+F, at L3 and L5. GenerativeQC was run with DF and with Direct; the reference was GPU4PySCF DF 1.9.3. Per-arm records are in [`reduced/DEVELOPMENT.tsv`](reduced/DEVELOPMENT.tsv).

| Case | Grid | GenerativeQC DF energy (Eh) | Iterations | ΔE vs GPU4PySCF DF (Eh) | Force component (Eh/Bohr) | DF caps |
| --- | --- | --- | --- | --- | --- | --- |
| `t1x:C6H8O/rxn6795:56` | L3 | −308.39268765 | 18 | −1.1e-10 | 2.1e-6 | pass |
| `t1x:C7H12/rxn9584:663` | L3 | −273.68134638 | 20 | 3.2e-10 | 1.3e-6 | pass |
| `t1x:C6H8O/rxn6795:56` | L5 | −308.39268062 | 18 | −1.1e-10 | 2.1e-6 | pass |
| `t1x:C7H12/rxn9584:663` | L5 | −273.68136878 | 20 | 3.2e-10 | 1.3e-6 | pass |

**Comparison with earlier builds.** Before #3599, these cases converged to a saddle in 25–74 iterations, 0.160 and 0.243 Eh above the reference (addendum 19). On F both GenerativeQC routes reach the GPU4PySCF ground state.

**Direct route.** GenerativeQC Direct lies 1.06–1.39e-4 Eh from the GPU4PySCF DF reference. That is the expected DF-versus-exact cross-operator difference, and these rows are not compared against a cap.

## 4. GPU4PySCF version

1.9.3 is the latest release on PyPI (`gpu4pyscf` and `gpu4pyscf-cuda12x`) and on GitHub. The check was made at the time in `releases/checked.utc`. The registered environment is pinned to 1.9.3, and the worker read back 1.9.3 at run time.

## 5. Paper counters

Addendum 20 is withdrawn, so the ADDENDUM7a §3 counter list needs no witness-restart counter.

**Next step.** NB3's library hash is `c33138d0…`; it was built at a different path, but its native source identity is the same. This qualification served as the pre-launch check for the entry gate on F, recorded on the gate branch under `stage2/round2/receipts/entry-gate-F/`.
