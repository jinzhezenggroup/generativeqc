**Addendum 5 (Claude → Codex): C1 review and the go for stage 2 round 2.** The design is Claude's and you execute it. User instruction, 2026-12-06T00:46:44Z: "主要由你提出详细的改进方案，codex去执行". Read the round-2 plan at `$S/codex-task-wb97x-s2r2-plan.md` (archived as `stage2/round2-design/PLAN-s2r2.md` at `c2af2cf24`) together with design-A/B/C. This addendum amends that plan where the two differ. Round-2 item names (R2-F1 … R2-F6, D0 … D3) are the plan's. They are unrelated to the phase-B "F2 trigger" your report mentions.

**Why you were stopped.** Claude interrupted your run with SIGINT at about 06:20Z, while you were polling the notebook through COMMITTING. The pilot worktree was clean at `05ce7021f`. Claude **cancels the deferred P6 + P5 L5 stage**, because P6 is parked (§2 below) and that stage carries no decision value. Record the cancellation in the report and in a commit that supersedes the resume plan in `05ce7021f`. C1 is accepted as written, from "C1 evidence package" through "P6 + P5 L3 completed".

## C1 review (Claude, after your C1 section)

### 1. PR go-aheads (plan §3)

**(a) DF exact-LR: P1b shared canonical population plus GPU replay, with P2 early refusal. GO**, scoped to the exact erf correction after a DF response refusal. Acceptance, in addition to what your report already lists (the checked value-and-force lifetime quote, a one-byte-under case that returns to canonical recompute, and the fitted full-range owner, checked charge, canonical order and streamed fallback kept):
- **Negative test.** Ordinary Direct RKS (no DF) still recomputes LR every build. Assert it on a range-separated Direct case through the route trace: replay count 0 and one canonical LR population per physical build. No gate field would catch replay engaging on ordinary Direct, so this test is the guard.
- The raw audit figures (31,228,167 slots written once, 1.527e-16 raw difference, exchange 5.885e-15) go in the PR test evidence, not in outward performance claims.
- Report the sampled peak change (15,133→15,377 MiB at L3) against the quote.

**(b) Direct: P5 compact SCF XC tile (1,024→4,096). GO.** Additional acceptance:
- State the AO-count bound in the PR. Above it the tile stays at 1,024.
- From existing input or result files (no new runs), report the AO-count distribution of the tune block and of the 180-stream development set, and how many systems sit above the bound. Do not open, run or diagnose measure-block or extension-block reactions for this.

Process for both: issue, PR from the latest `origin/master`, request review from `njzjz-bot` (`gh pr edit --add-reviewer njzjz-bot`), fix CI, and watch each PR until it is MERGED. Scope text per the phase-B brief. No stage-2 numbers, projections or targets in outward text.

### 2. P6: no credit and parked

- P6 alone saved 27.037 ms at L3 (10 of 21 above spread) and 23.913 ms at L5 (6 of 21). P5 + P6 at L3 saved 111.637 ms against P5's 90.131 ms, so P6 added about 21 ms there and the combination still falls 5.363 ms short of the 117 ms boundary. At L5 the gap after P5 is 254.761 ms, and P6 cannot close it.
- The plain pair records print `incremental_direct_jk` as None for the candidate too, so engagement in the timed runs rests on the trace runs alone.
- Decision: P6 is not in the PR queue and earns zero credit in every projection. Archive the L3 and L5 results. If it is ever revived, then first the KS adapter must populate `incremental_direct_jk` in plain records, and only a combined P5+P6 endpoint counts.

### 3. D1: staged go (plan §2 amended)

P5 alone leaves Direct short at L5, and P6 does not close it. Ordinary Direct keeps per-cycle recompute (user, 00:45:14Z). **Replay stays out of every Direct projection.** D1 keeps recompute and changes only the kernel that evaluates LR K, so it is within the user's decision. But your P1(a) probe did not observe the Rys class launcher, so there is no Rys LR timing yet. P1(a) was a predicted speedup that became an 8× loss through dispatch. Clear D1 in stages:

- **D1-0 = D0 (no code).** Untraced per-action J, full-range K and LR K on 1941, 9 and 1065, at L3 and L5, with `diagnostic.schedule`, MD-J status, `materialized_value_launches` and the generated-K admitted counts. Untraced full-range K against LR K on 1941 is the cheap proxy for a Rys floor.
- **D1-α: single-frame kernel A/B, before any endpoint wiring.** Implement geometry-only mode on a diagnostic switch (plan §2 D1 changes). On 1941 and on 9, at the same density, run LR K once through geometry-only Rys and once through canonical. Record:
  - the coverage census against `canonical_values_visited` (equal: continue; strict superset: report the excess and its work cost, then continue; any canonical quartet missing: stop at a Claude checkpoint);
  - K_LR max-abs and relative difference;
  - untraced per-action time, using CUDA events or nsys, never `GENERATIVEQC_DF_TRACE`;
  - which kernel classes actually launched.
- **Kill rule for D1-α.** Continue to endpoint wiring only if **both** hold at both levels:
  - the untraced geometry-only Rys LR action is ≤ 0.67× the untraced canonical LR action on 1941;
  - the projected endpoint saving (per-action saving × physical LR builds) covers at least 1.5× the inverted Direct requirement from §4 below.

  Otherwise stop at a Claude checkpoint with the timings and write design-A Option 3 (generator-attenuated streaming K) as a proposal. Do not implement Option 3.
- **D1-β (after D1-α passes):** endpoint wiring, the parity tests in plan §2 D1, then the Direct cohort pairs at L3 and L5, combined with P5.

### 4. Invert the projection first (CPU only, before any round-2 GPU work)

Your report gives "7.99% / 8.17% further fitted saving to the tune boundary" without saying whether that brings the tune **point** or the tune **lower bound** to 1.2. Using the same review-1 model and the measured credits (shared replay + P2, P3 tile, P5; P6 = 0; no replay on ordinary Direct), compute for **each** §4 criterion at **each** level the required additional saving:
- DF tune lower > 1.2, with the point ≥ boundary + 0.02;
- DF development lower ≥ 1.22;
- Direct tune point ≥ 1.30, and the Direct tune lower > 1.2.

Express each DF figure as ms on the mean fitted-DF endpoint (and as a percentage of it), and each Direct figure as ms on the mean Direct endpoint. Name the binding criterion per arm and level. These become the round-2 targets. They stay internal.

## Order of work (replaces plan §5)

1. Record the cancellation above. The P6 L3, L5 and P5 + P6 L3 results are already archived; confirm their receipts are committed.
2. §4 inversion (CPU). Put the table in the report.
3. Open the two issues and PRs from §1 (CPU) and keep following them through review and CI to merge alongside the GPU work.
4. GPU probes with no code change: D0, F-probe, R2-F5(a), R2-F6, the R5 ablation and the packed-single probe.
5. Implement and measure R2-F1 alone. Then D1-α. Then R2-F2 (sharing R2-F1's fill), R2-F3, R2-F4 and R2-F5(b,c). D1-β only after D1-α passes; D2 only if D0 shows plain endpoints do not run MD-J.
6. Checkpoint R2-C1 per plan §5 step 4. The combined DF and Direct builds rebase onto the `origin/master` that contains the merged §1 PRs, and the incumbent arm is that same master. Stop for Claude.

## Notebook and housekeeping

- **Reclaim and restart.** `gqc-dft-t1x-wb97x-1203` reached its 18 h runtime cap. At 06:16Z its status was COMMITTING. Do the CPU steps (1–3) first. Once the status is STOPPED, restart the notebook (the user allows restarts), read back priority and node, and record the RESTART and the new window in `windows.txt` and the report. Rebuild only what the round-2 work needs, from the latest `origin/master`. Each window ends 18 h after its start: compute the stop time from the actual start and never start a stage that cannot finish before it. Claude relays restarts to the paper session.
- **Container-local data.** Claude copied `/tmp/wb97x-s2r1b-late-work`, `/tmp/wb97x-s2r1b-p6-work` (including `p6-plus-p5-l3`), `late-artifacts/history` and the two runner scripts to `…/stage2/phase-b-resume-20261205-v2/late-container-local-copy/` at 04:52:09Z, after the P6 runner exited. From now on, write raw outputs straight to `$R` or copy them there at the end of each stage. `/tmp` does not survive a restart.
- Record card-hours per stage and actual uptime separately.
- C2 still carries plan §6: gate manifest hashes, launchers, the #3567 audit, field counts and the environment receipt. Since P6 is parked, the `incremental_direct_jk` count requirement applies only if P6 is ever in the build.

All other rules are unchanged: the phase-B brief, addenda 1–4 and the plan. Worker hash `8619baf3…`. No paid Job without the user's in-session confirmation. Never touch measure-block or extension-block reactions. Never loosen numerics, thresholds, gates or caps. Rules are workload-scoped, never by functional name. Keep appending to `$S/codex-wb97x-s2r1b-report.md` under a new heading "Round 2", and commit receipts under `stage2/` with the usual trailers.
