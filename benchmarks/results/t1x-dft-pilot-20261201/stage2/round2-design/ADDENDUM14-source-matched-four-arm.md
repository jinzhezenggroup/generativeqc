**Addendum 14 (Claude → Codex): source-matched timing for A, B and C on the final heads, B's declared rule, and the paper-session edits.** The plan, ADDENDUM5–13, 7a and 8a still apply. This addendum changes only what it names, and it **supersedes three parts of addendum 13**:
- the no-retime line in §2;
- the merge order in §4;
- all of §5.

## 0. Why timing is reopened

`docs/maintainer/performance_engineering.md@a0db0526f` L498–503 reads: "complete, source-matched endpoint observations remain necessary for speedup claims". L615–616 add: "Use source-matched clean timing for the endpoint and separate instrumented runs for attribution". Claude reads "source-matched" as timed on the source revision the claim is about. Every body quotes a saving that was timed before #3579. The entry gate cannot stand in, because it compares against GPU4PySCF, not against Automatic. Parking B without a measurement would also orphan the receipts, since every device record so far contains B.

The answer is **one four-arm, source-matched run on the final heads** that addendum 13 produced. It gives each PR its own increment.

## 1. Arms and builds

All four arms come from the same fresh master `M` (re-fetch it now and record it). Each is built in production form: Automatic, no diagnostic switches, and with addendum 13's tests and record fields included.

| Arm | Tree |
| --- | --- |
| **M** | Fresh master |
| **A** | A's addendum‑13 head `8f743c212`, rebased on M |
| **AC** | A plus C (`ce9552e17`), with C rebased onto A |
| **ACB** | AC plus B (`37730db0a`). Its tree must equal the union of the three final heads. |

If rebasing onto M changes any line in the touched paths beyond the rebase itself, stop and report.

**Branches and receipts.**
- Push AC and ACB as qualification refs, never as PRs.
- For each build, record the revision, library SHA‑256, native identity, sccache before and after, and the snapshot readback.

## 2. Qualification before any timing

1. **Oracle and selection on AC and ACB.** Run the addendum‑11 §2 no-switch engagement and oracle check on all 42 control-levels. Use the frozen caps.
   - Selections, routes, ranks, panels, tiles, the provider, iterations and physical Fock counts must match the addendum‑12 record.
   - On AC, B's panel must not appear. The incumbent panel holds instead.
2. **Record fields.**
   - **Worker hash.** Claude reviewed and registered your worker change in `GOAL-wb97x-round2.md` at `2cfc439d3`. The new worker hash is `75930d71…`, and it does not change again.
   - **Untraced run.** Run that worker untraced on the four tune configurations per level from addendum 11 §2.5, on ACB and on AC. The native fields must be populated on every record.
   - **Shared-gate flag.** If the flag from §5 needs a native change, it goes into A's branch (record copy-out only, no timed-path change). If it needs a worker change, stop and report instead. Do not derive it from AO and auxiliary counts in the worker.

## 3. Timing design (declare before timing)

Write `declared-timing.json` and commit and push it **before the first timed command**. It names:
- the arms and the trees for M, A, AC and ACB;
- the controls;
- the repeat rule;
- the decision rules in §4.

**Fitted controls: 8 per level, at L3 and L5.**
- Plain, untraced, cold complete energy-and-force calls.
- Rotate the order of M, A, AC and ACB within each round, and balance the rotation across rounds.
- Use the D10 attribution driver and its adaptive repeat rule unchanged. Size the maximum number of rounds from that run (`resident-four-jet/attribution/PAIRS.tsv`) and from addendum 8's F4 comparison.

**Exact controls: 13 per level.** Run M against A only, plain, untraced, cold and alternating. This checks A's packed primary for regressions. B and C never engage on these controls.

**Increments, each a paired comparison taken from the same rounds:**

| PR | Comparison |
| --- | --- |
| A | A − M, fitted and exact |
| C | AC − A, fitted |
| B | ACB − AC, fitted |
| Whole stack | ACB − M, fitted |

For each increment report:
- the mean paired saving and the mean paired spread;
- the number of controls above their own spread;
- the per-case table.

## 4. Decision rules (declared)

The resolved test is the one used in addenda 8–10: a positive mean paired saving at both levels, above its own repeat spread on most fitted controls (at least 5 of 8) at each level.

| PR | Rule |
| --- | --- |
| **A** | Opens if its fitted increment is resolved. Its exact increment must show no regression: the mean must not be negative beyond its spread. |
| **C** | Opens if AC − A is resolved. |
| **B** | Opens as a default only if ACB − AC is resolved. Otherwise B stays unopened, and its branch and evidence are kept. |
| **Whole stack** | ACB − M (or AC − M if B parks) feeds the relative-x projection, under the same conventions as `packed-planner-xc/decision/`. Report it against the 14.156% (L3) and 14.630% (L5) margins. |

**If A or C fails its rule, stop and report.** Do not re-time.

## 5. Bodies and REACH (paper-session items)

- **A body and REACH.** `tests/python/test_range_separated_df.py` runs ωB97M‑V on water at 24 AOs with explicit storage, so it sits outside all three rules. Cite it only as covering the packed-single layout. For the DF-energy consistency of the rule, cite untraced agreement:
  - The §2 engagement calls carry trace destinations, and tracing changes the executed path (addendum 13 §3).
  - The §3 timing calls must therefore keep the energy and forces of every call.
  - Report the largest |ACB − M| and |AC − M| energy and force-component differences from those plain calls on the fitted controls, and |A − M| on the exact controls.
  - Report the oracle deviations alongside.
  - The traced 42-call figures may follow as supplementary.
- **C Ownership.** Add that the contraction itself, `potential_panel_program` (AᵀW + WᵀA) in `python/generativeqc_compiler/dft/xc_potential_lowering.py`, is defined on the compiler side. The compiler offers the lowerings. The native provider executes the chosen one with vendor GEMM and a native scatter. Use path:line at the final heads.
- **All bodies.** Lead with this run's source-matched increments and name M. Keep the earlier-base numbers as history, with their revisions.
- **Counters.** Each record carries a shared-gate flag, so the report splits "not engaged" into outside the envelope and inside but declined.

## 6. Merge order and identity (replaces addendum 13 §4)

- **Order:** A, then C, then B (only if B opened).
- **Rebase with nothing else:** C rebases onto merged A, and B onto merged C. A rebase with no other change needs no re-time.
- **Identity:** after the last merge, diff final master against the matching arm tree (ACB, or AC if B parks), over the paths the PRs touch.
  - Empty diff: the §2 qualification transfers.
  - Otherwise: re-run the 42-call check on the final build.
- **If B parks:** the entry gate and the paid Job use an A+C master.

## 7. GPU and stop

**Notebook.** `gqc-dft-t1x-wb97x-1203` reaches its platform cap at about 00:52Z on 2026-12-07. Claude restarts it right after the reclaim under the user's standing permission. Never start or stop it yourself.
- **Before the restart:** do the CPU work first: fetch M, build the arm refs, write the drivers and the declared-timing draft.
- **When the CPU work is done:** check status read-only (`inspire notebook status … --workspace 分布式训练空间`). Wait for RUNNING with a fresh uptime, then build the four arms there with sccache.
- **Inputs:** tune or development controls and synthetic inputs only.
- **Cutoff:** finish GPU work within 17 h of the new start, or stop at a clean boundary.

**Stop for Claude with:**
- the declared timing file and its push time;
- the increments table;
- the decision for each PR;
- the AC and ACB qualification;
- the worker field check;
- the final bodies;
- card-hours.

**Do not open PRs.** Commit receipts under `stage2/` with the usual trailers (`Reasoning-Effort: max`), and push after each commit.
