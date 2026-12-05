# ωB97X goal, second stage: beat GPU4PySCF on all four measure conditions

> **Amendment, 2026-12-05 03:40 UTC — supersedes the threshold, entry gate and round limit below.**
>
> The user set this session's goal: "四个吞吐比至少下界超过1.2，先优化，达到目标后测试".
>
> Since the original text was committed in `306ebf3b3`, two things were done, and nothing was timed:
> - R\* was computed from the first-round records (`9dd66f600`, R\* = 3.72 for a 1.03 bound, now kept only as a record);
> - the development set was registered (`86aa62382`: 180 off-block streams, 20 configurations each, seed 2026120501).
>
> - **Final goal.** On the single re-measurement of the 60-stream measure block, all four throughput ratios have a 95% lower bound **above 1.2**: DF and Direct, each at L3 and L5. The estimator is unchanged.
> - **Entry gate.** The measure block is re-measured only after all of the following hold on one build ("先优化，达到目标后测试"):
>   1. **Tune block.** On one complete four-arm run at L3 and L5, all four throughput ratios have a 95% lower bound above 1.2.
>   2. **Development set, DF.** The tune block under-samples the exact long-range fallback (1/275, against 16/1,200 in the measure block), so DF also passes a natural-rate check:
>      - Both DF arms are timed on all 180 development streams, with the measure worker, at L3 and L5.
>      - The DF throughput ratio has a 95% lower bound above 1.2 at both levels.
>      - The estimator is the frozen `dataset_estimate` with the development set's own bin weights.
>      - Direct has no route fallback and is gated by the tune block alone.
>   3. **Accuracy.** The frozen caps hold on the tune block and the development set.
> - **Rounds.** The two-round limit is lifted. Rounds continue until the entry gate passes. After each round, claude-fix-paper is still sent the round's data as listed below.
> - Unchanged:
>   - the single re-measurement;
>   - the extension block as an independent check;
>   - isolation from the measure and extension blocks;
>   - the numerics rules;
>   - publication together with the final measurement;
>   - the rule that the final measurement goes in the main text whatever its ratios.
>
> The development set is also used for diagnosis, so passing its DF check is an entry condition only, not a result.

Recorded 2026-12-05 03:30 UTC, before any new timing. Since the first measure block (`measure/RESULTS-wb97x-measure-589b5c1.md`, local commit `aea57dbdf`), nothing new has been timed:
- no new build;
- no tune run;
- no development-set run;
- no trial of master.

This file supplements [GOAL-wb97x.md](GOAL-wb97x.md), whose tune-block goal was met on `589b5c1`. Everything in that file's "Fixed in every round" section still applies.

## Why there is a second stage

The first measure block on `589b5c1` gave these throughput ratios, GenerativeQC over GPU4PySCF, with 95% intervals:

| Grid | DF | Direct |
| --- | --- | --- |
| L3 | 1.017 [0.977, 1.058] | 1.258 [1.209, 1.313] |
| L5 | 1.032 [1.003, 1.060] | 1.247 [1.201, 1.296] |

- **The L3 DF interval contains 1.**
- 16 of the 1,200 production configurations took the exact long-range fallback at both levels. At L3 they cost GenerativeQC 6.16 s each on average and GPU4PySCF 0.90 s.
- The tune block had 1 such configuration in 275, so it understated how often the fallback occurs.

## The user's decisions

Answers given in this session on 2026-12-04/05:
- On what to do with DF next: "先优化回退再重测 (Recommended)".
- On publication: "等最终测量一起公开". The first measurement is published together with the final one, in the same public directory as a `first-round-589b5c1/` subdirectory. It is not published separately now.
- On re-measurement: "测速块只重测一次 (Recommended)".
- On the extension block: "加测扩展块 (Recommended)". The paid Jobs are still confirmed by the user before submission.

The user's words in the paper session, relayed by claude-fix-paper: "可公开，多修两轮优化至全面超越gpu4pyscf". The two-round limit and the all-four-conditions target come from this. Where it differs from an answer in this session (publication timing), the answer in this session holds.

## Final goal (decidable)

Met when, on the re-measurement of the 60-stream measure block, **all four** throughput ratios have a 95% interval lower bound above 1:
- `gqc-df_over_gpu4pyscf-df__throughput` at L3 and L5;
- `gqc-direct_over_gpu4pyscf-direct__throughput` at L3 and L5.

The estimator is the frozen `stream_analyze` `dataset_estimate`: configuration weighting, 10,000 within-bin paired bootstrap draws and seed 20261201.

**Whatever the ratios, the re-measurement goes in the paper's main text.**

## Entry gate for the re-measurement

All of the following must hold on one build:

1. **Tune block.** On one complete four-arm run at L3 and L5, all four throughput ratios have a 95% lower bound above 1. The estimator is `stream/preliminary_estimate.py`.
2. **Development set.** On the timed development set (below), the exact long-range configurations meet a cost bound:
   - The mean GenerativeQC DF time over those configurations, divided by the mean GPU4PySCF DF time over the same configurations, is at most **R\***.
   - R\* is computed once, before any new timing, from the first measurement's records:
     - Scale the 16 exact long-range `gqc-df` times at L3 to R × their paired `gpu4pyscf-df` times.
     - Rerun the frozen estimator.
     - R\* is the largest R that gives an L3 DF lower bound of at least 1.03.
   - The value of R\*, its script and its output are committed before the development set is timed. This projection is internal only and never appears in outward text.
3. **Accuracy.**
   - Engine agreement stays within the frozen caps (DF 4e-8 Eh, Direct 5e-9 Eh, forces 5e-5 Eh/Bohr) on the tune block and the development set.
   - The caps are not raised.

## Rounds

- **At most two rounds.** One round is:
  1. **Diagnose** on the development set, the tune structures and synthetic cases only.
  2. **Fix.** Check for overlapping open issues and PRs. Open an issue and a PR; Codex implements, and njzjz-bot reviews and merges.
  3. **Rebuild** from the latest `origin/master`, which includes #3523, on container-local disk.
  4. **Run the four-arm tune block** at L3 and L5.
  5. **Time the development set** with all four arms.
  6. **Record** the round in `OPTIMIZATION-LOG-wb97x.md`.
- **After each round**, send claude-fix-paper:
  - the build commit and the merged PRs;
  - the four tune ratios with intervals;
  - the count of exact long-range configurations on the development set, and their times.
- **When to re-measure.** The measure block is re-measured once only:
  - as soon as the entry gate passes;
  - or after the second round, whether or not it passed.

  It is never re-measured twice.
- **If the final goal is not met** on that re-measurement, report to the user, who decides whether to continue.

## Development set

- **Sampling.**
  - Reactions are drawn only from outside the measure, tune and extension blocks, with a fixed seed. The list and seed are committed before the first route scan.
  - The 16 exact long-range measure IDs and every measure-block and extension-block reaction are excluded from diagnosis and development.
  - The tune structure `t1x:C6H12O/rxn5941:1941` may be used.
- **Route scan.**
  - The scan is untimed and finds the configurations that take the exact long-range route on the current build. The scan also gives an independent estimate of the fallback rate.
  - If the refusal can be decided from the metric alone, without SCF, the scan may run on CPU. A GPU replay must confirm the classification on a subset.
- **Timed set.** It contains every exact long-range configuration found, plus fitted-route configurations from the same reactions. It is timed with all four arms, in the same way as the measure worker.

## Extension block as an independent check

- The 48 extension streams, 8 per atom-count bin, have never been run for ωB97X or ωB97M-V. As checked on 2026-12-05:
  - none of the 48 reactions appears in any input stream list, ID list or `geometries.json` (`inputs/t1x-v2`, `t1x-v3`, `t1x-v3-protocol`, `t1x-v3-short`);
  - none appears as a run-directory name under `runs/`, `fix-memjump-20261203/`, `diag-memjump-20261203/`, `wb97x-20261203/`, `build-589b5c1/` or `prep-replay-20261203/`. The positive control `C2H3N3O2__rxn8550` matched 38 directories.
  - Their reaction IDs do not appear in any file under those trees, nor in `analysis/`, `packed-measure-9d0b83c/` or `export*`. Compressed `.xz` files were searched too.
- Its registered role was to extend the measure block when an interval was too wide. **It is now an independent check:**
  - It is measured once, together with the measure re-measurement, on the same build, with the same four arms, frozen gates, caps and estimator.
  - It is reported separately. The combined 108-stream estimate is a secondary result.
  - The final goal is decided on the 60-stream measure block only.

## Numerics

The following are not loosened:
- the method (basis and auxiliary snapshots, grids, analytic forces with grid response, no NLC);
- stopping thresholds and precision;
- QC gates and caps.

In particular, the metric-response guard that triggers the exact long-range fallback is not relaxed. A change to how the long-range metric response is solved must show, against an independent oracle, that energies and forces stay within the frozen caps on the development set.

## Publication

The final measurement and this first measurement are published together in one PR under `benchmarks/results/t1x-wb97x-h100-<date>/`, with the layout of `t1x-wb97mv-h100-20261203`.
- `label_comparison` and `optimization/` are added.
- `window_check` is included only if the activity scan finds an overlap.
- The README states which measurement is which. It keeps the tune-versus-measure table and the 16/1,200 versus 1/275 sentence. It marks every paired-removal result as post hoc.
