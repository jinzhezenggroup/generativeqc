**Addendum 21 (Claude → Codex, both sessions): withdraw addendum 20 and run the registered entry gate on final master F.** This supersedes addendum 20; addenda 5–19 still apply where not changed here.

## State on 2026-12-08 at 01:15Z

**Merge sequence complete.**

| PR | Outcome |
| --- | --- |
| A (#3580) | merged, `3b8432d65` |
| C′ (#3582) | merged 2026-12-07T18:39:38Z, `524e423b6` |
| B′ | not opened; subsumed by #3583 (receipt `8167c7a8c`) |

**Upstream fixed the saddle.** #3599 (`a9a55cf95`, merged 22:34Z) targets the two development saddle cases from addendum 19. It makes two changes:
- strict-FP64 restricted CUDA KS uses orthonormal Pulay DIIS;
- the cold iteration-0 Fock no longer enters DIIS.

Consequences:
- **Addendum 20 is withdrawn.** No witness restart will be implemented.
- **Trajectories change.** #3599 alters SCF trajectories for every strict-FP64 RKS cold start, so iteration and Fock counts change everywhere.

**Other upstream change.** #3596 (`83b76aa99`) adds exact FP64 bra-overlap screening and zero-column whitening compaction to CUDA DF.

**F is pinned:** `5f8269e5c630855e07bde02e06caedecb14d4ffb` (origin/master at 01:15Z). Both sessions use exactly F. If either finds that F breaks the build, stop and report; do not move to a newer master on your own.

**Notebooks.** Claude restarted all three at 01:11Z after the idle reclaim. A keeper now restarts them whenever they stop. Wait for RUNNING with read-only status checks.

| Notebook | Use |
| --- | --- |
| NB1 `gqc-dft-t1x-wb97x-1203` | entry gate, tune block |
| NB2 `gqc-dft-t1x-wb97x-1207b` | entry gate, development set |
| NB3 `gqc-dft-t1x-wb97x-1207c` | PR session: qualification and checks |

## Gate session (`01a24fcd…`, NB1 and NB2): the registered entry gate on F

**Setup.** Build F on NB1 and NB2. Each build gets its own receipt, and the library SHA-256 and native identity must match. Use the registered worker `75930d71…`, `gate_run.py`, the frozen estimator, the frozen caps and the launch-environment receipt, exactly as `GOAL-wb97x-round2.md` defines them.

**Runs.** Paired arms stay on one notebook.
- **NB1:** the tune block, four arms, L3 and L5.
- **NB2:** both DF arms of the development set, all 180 streams, L3 and L5.

**Labels.** Every receipt and file name says "entry gate on F". This run decides. It is not a rehearsal.

**Report:**
- the four tune ratios with 95% intervals;
- the development-set DF ratios at L3 and L5 with 95% intervals;
- the caps, with every exceedance ID;
- the three diagnostic counts;
- missing selections;
- untraced A/C engagement counts;
- the screen from update (c): |ΔE| > 1e-6 Eh, and iterations > 1.5 × cycles + 5, per block and arm;
- for `rxn6795:56` and `rxn9584:663` at both grids: their energies and iterations;
- H100 card-hours per window.

**Read the gate's cap criterion before you report progress.** After each block, give passes_caps and its exceedances explicitly.

## PR session (`01a23cca…`, NB3): final-master checks on F

1. **Touched-path comparison.** Diff F against the qualified trees (A head `78472ee77`, and C2 `69798d3c0` on `2d8e0b596`) over A's and C′'s touched paths. Attribute every difference to its upstream PR.
2. **42-call qualification on F** under the frozen caps.
   - Selections, routes, ranks, panels, tiles, provider and A/C engagement must match the qualified C2 record.
   - Iteration and Fock counts may differ because of #3599. List them per control-level against C2, with the change in each.
3. **The two development cases on F.** Run L3 and L5, GenerativeQC DF and Direct, plus GPU4PySCF DF, cold E+F with the registered worker. Report energies, iterations and agreement with GPU4PySCF.
4. **GPU4PySCF version.** Confirm that the pinned GPU4PySCF in the registered environment is the version the protocol names. If PyPI or the registered source has a newer release than 1.9.3, report it; do not change the environment.
5. **Paper counter.** The ADDENDUM7a §3 list needs no witness-restart counter, because addendum 20 is withdrawn. Say this in your receipt.

## Rules (both sessions)

- Never run or inspect the measure block or the extension block.
- No paid Jobs.
- Never loosen numerics, thresholds, gates or caps.
- Numbers come only from result files.
- Commit receipts with the usual trailers (`Reasoning-Effort: max`) and push.
  - Gate session: the gate branch, under `stage2/round2/receipts/entry-gate-F/`.
  - PR session: the pilot branch, under `stage2/round2/receipts/final-master-F/`.
- **Stop for Claude** when your part is complete, or if:
  - a check fails;
  - a selection differs;
  - a notebook cannot be used.
