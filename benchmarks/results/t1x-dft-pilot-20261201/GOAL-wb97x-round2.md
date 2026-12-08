# ωB97X goal, second stage: beat GPU4PySCF on all four measure conditions

> **Amendment, 2026-12-06 23:50 UTC (committed 23:50:42Z as `136cc0409`; reviewed and confirmed by Claude in `2cfc439d3`, committed 2026-12-07 00:08:50Z): untraced selection fields in the measure worker.** The confirmation time first written here, ~00:15Z, was later than its commit and has been corrected. Registered before the entry-gate round, the measure re-measurement and the extension block.
>
> **Why.** ADDENDUM7a §3 (paper session) requires engaged and not-engaged counts for each new route, by printed arm and grid. Addenda 12 and 13 extend this to A, B and C. The earlier counts came from trace runs. Tracing changes the executed path and cannot be used on timed calls.
>
> **What changes.** GenerativeQC `describe()` in `stream/dft_stream.py` gains two diagnostic fields, read with `getattr` in the same way as the 07:34 amendment's fields:
> - `range_exchange_route`;
> - `native_ks_execution`, the native execution-selection copy-out.
>
> They are None where the build does not provide them. `describe()` runs after the timed `engine_interval`. No timed worker code, input, arm, setting, cap or estimator changes. The values these fields read come from a native copy-out in the compact storage library change (PR A).
>
> **Copy-out cost** (added 2026-12-07, before the gate round). That copy-out runs inside the timed `singlepoint` call: one ctypes call that copies 160 bytes of host state, with no device synchronization. On qz CPU, warm calls through ctypes and dictionary decoding measured 5.276 µs median, 8.880 µs p99 and 46.012 µs at most (`stage2/round2/receipts/source-matched-four-arm/CPU-PREPARATION.md`, `copy-out-qz.json`). Every GenerativeQC endpoint timed from that library on, including the source-matched comparison, includes it.
>
> The decoder `stream/ks_execution_readback.py` is used only by the report, not by the worker.
>
> **New worker.** SHA-256 `75930d71ef69cc03e081812f8f733f42d6114d24a24f1ec5e563e522febb44a2`. It supersedes `8619baf3…`, which was named in the 07:34 and 15:32 amendments. The entry-gate round, the measure re-measurement and the extension block all use this one script. The worker is not changed after the gate round.
>
> **Gate and counts.**
> - The gate counts a missing execution selection on a GenerativeQC record as a diagnostic failure. This is stricter than before and loosens nothing.
> - Final-report counts come from the untraced worker records. Missing records and non-returns are listed by ID. The measure block is executed once.

> **User decisions, 2026-12-06 (recorded verbatim from the dft-t1x session transcript).**
>
> 1. **2026-12-06T00:45:14Z.** Claude asked whether ordinary Direct should keep the long-range erf four-centre integrals resident in GPU memory and replay them each SCF cycle instead of recomputing them. The C1 off-block control saved about 3.5 s per configuration within caps; the paper and SI texts are silent on storage. The user chose the option labelled **"暂不采用，先试 P5/P6 (Recommended)"**.
>    - Ordinary Direct keeps per-cycle recomputation. The replay control stays information-only, and no build or default may admit replay on ordinary Direct.
>    - P5 (compact Direct XC) comes first, then P6 (incremental ΔD J/K for range-separated Direct). Claude asks the user again only if both fall short.
> 2. **Same answer.** When asked who executes while Codex was over its usage limit, the user wrote: "codex额度重制了，继续".
> 3. **2026-12-06T00:46:44Z.** "主要由你提出详细的改进方案，codex去执行". Claude designs the detailed optimization plan; Codex executes and measures.
> 4. **2026-12-06, about 07:29Z (answer logged 07:29:07Z).** P5 and P6 had fallen short. Claude then asked again, adding facts the paper session found. `docs/user/application_precision.md` at master `12b414de5` (L499–503), and at the measurement builds and pins of the printed HF/DFT results it checked, says the CUDA KS scheduler can retain geometry-invariant J/K integrals and reuse them across SCF iterations within the existing memory/lifetime guards. A code path for this exists. Whether any printed run used it is unverified. The user chose the option labelled **"D1 先做，不过就用回放 (Recommended)"**.
>    - D1 goes first: LR through the existing Rys engine in geometry-only mode, with per-cycle recompute, under ADDENDUM5's staged kill rule.
>    - If D1 fails its kill rule, or D1-β then leaves Direct short, Claude adopts retain + replay of the exact LR erf integrals for ordinary Direct without asking again. Conditions:
>      - it extends the documented retention default under the same memory/lifetime guards, with recompute on refusal;
>      - the SI conditions row states it.
>    - This replaces the "no build or default may admit replay on ordinary Direct" line of item 1 from this point.
>    - *Premise correction (paper session, 2026-12-06):* item 1's "the paper and SI texts are silent on storage" was correct but incomplete. The user documentation sentence above was not in that search.

> **Amendment, 2026-12-05 15:32 UTC: gate-round acceptance of the diagnostic fields, and a launch environment receipt.** Registered before the entry-gate round, the measure re-measurement and the extension block. The paper session proposed both. The worker does not change; its SHA-256 stays `8619baf35b4386dce74acd89f28ba0fb04f68c9667f2a679d6ba8539c7a2b2de`.
>
> 1. **Diagnostic-field acceptance, read from the entry-gate round.** Count over all GenerativeQC records of the entry-gate round (same build, same worker hash, both arms, the real stream settings):
>    - the records where any of the three stage counters is None;
>    - the records where `fock_builds` is None;
>    - the records that carry `diagnostic_errors`.
>
>    All three counts must be 0. They go into the gate-round report. A nonzero count is reported as found, and the worker is not changed.
>
>    *Tightened 2026-12-06 01:08 UTC (committed 01:08:57Z as `a17ca67e4`), before any gate round:* a nonzero count **fails the entry gate**. This matches `gate_run.py` at `c5c62fb43`, which folds the three counts into `pass`. The 589b5c1 smoke check (water, Direct, energy only) records the old build's values; it is not this acceptance.
> 2. **Launch environment receipt.** At the launch of the entry-gate round, the measure re-measurement and the extension block, the launcher writes into its receipt the variables of the timed process's effective environment that match `GENERATIVEQC_*`, `GPU4PYSCF_*`, `PYSCF_*`, `CUPY_*` or `CUDA_*`, with their values.
>    - `GENERATIVEQC_*`, `GPU4PYSCF_*` and `PYSCF_*`: only the launcher's configured variables may be present.
>    - `CUPY_*` and `CUDA_*`: only the launcher's configured variables and the container's own baseline, recorded before the launcher sets anything, may be present.
>
>    Any other variable in these families stops the launch before timing. The receipt is written by the launcher or its wrapper; the registered worker stays as it is.

> **Amendment, 2026-12-05 07:34 UTC (committed 07:34:26Z as `00d8a283d`): diagnostic fields in the measure worker.** This was registered before the entry-gate round and before any re-measurement. The time first written here, ~07:45, was later than the commit and has been corrected.
>
> The paper session asked for these fields so that the final records can verify the Fock-count wording themselves. `stream/dft_stream.py` (currently SHA-256 `26be517d…`) gains diagnostic fields only:
> - **GenerativeQC `describe()`**: `mixed_stage_fock_builds`, `strict_stage_fock_builds` and `post_scf_fock_builds`, read from `value.precision` in the same way as `fock_builds` (`getattr`). They are None where the build does not provide them.
> - **GPU4PySCF**: `level_shift` and `init_guess`, recorded in the same way as `conv_tol`. A `level_shift` of None is the premise of "Fock builds = `cycles` + 1".
>
> Both `describe()` functions run after the timed `engine_interval`; the GenerativeQC call is at L388, the interval at L200. No timed code, arm, setting or estimator changes.
>
> The new worker SHA-256 is `8619baf35b4386dce74acd89f28ba0fb04f68c9667f2a679d6ba8539c7a2b2de`. The entry-gate round, the measure re-measurement and the extension block all use that one script. The worker is not changed after the gate round.

> **Amendment, 2026-12-05 03:36 UTC (committed 03:36:17Z as `8f4cb65a0`) — supersedes the threshold, entry gate and round limit below.** The time first written here, 03:40, was later than the commit and has been corrected.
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
- **Clarified 2026-12-07 at about 04:25Z.** Claude reported that the pilot branch had been on the public repository since 2026-12-06 10:26:36Z, and asked what to do with the remote branch. The user answered: "每次有效果的优化都是允许公开提pr，merge的。我说的最终测量后公开的是最后正式测量结果".
  - Effective optimizations may be opened publicly as PRs and merged.
  - "Published after the final measurement" refers to the final formal measurement results.
  - The remote pilot branch is not deleted.
- On re-measurement: "测速块只重测一次 (Recommended)".
- On the extension block: "加测扩展块 (Recommended)". The paid Jobs are still confirmed by the user before submission.
- **Go-ahead for the formal measurement, 2026-12-08 07:00:47Z.**
  - Context: Claude's preceding report described the planned four single-H100 Jobs (measure L3/L5 and extension L3/L5, about 20–26 H100 card-hours, about 7 h wall), to be submitted after the entry gate passes on all four grids.
  - The user wrote: "允许启动正式的测试".
  - After that, the vehicle changed from Jobs to four dedicated notebooks with the same compute group, image, quota and priority, because of the Job idle-reclaim rule (ADDENDUM22 amendment, `77a0d4466`). The paper session reports this change to the user.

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
  - the count of exact long-range configurations on the development set, and their times;
  - the number of configurations that take the exact long-range route on the new build;
  - the development-set DF throughput ratio at L3 and L5, with 95% intervals. This is criterion 2 of the entry gate.
- **Every PR** records its scope of effect: the functional class, the basis size and the integral mode. This lets the pre-submission re-measurement tell which benchmarks change. Rules take effect by workload, never by functional name, dataset or molecule list.
- **Before the final measurement**, check GitHub and PyPI for a GPU4PySCF release newer than 1.9.3. If there is one, tell the user and claude-fix-paper; the user chooses the reference version.
- "Only one re-measurement" covers this stage. A pre-submission re-measurement of all benchmarks is a separate decision for the user.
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
  - **Precisely:** the 48 reactions and their 960 counted configurations have never been run. However, 8 of the 48 untimed **warm-up** structures have the same coordinates (`coord_sha256` in the manifests) as structures elsewhere, because one reactant appears in several reactions:
    - 3 equal measure-block warm-ups: rxn4766, rxn5893 and rxn6358;
    - 5 equal development-set warm-ups: rxn5111, rxn6347, rxn6358, rxn9219 and rxn9314;
    - 1 equals the tune block's rxn6523 warm-up and one of its counted configurations: rxn9714.

    The same check finds two more coincidences:
    - 5 development-set warm-ups equal measure-block warm-ups;
    - the measure block's rxn0789 warm-up equals the tune block's rxn0782 warm-up and one of its counted configurations.

    No counted configuration is shared between any two of the measure, tune, extension and development blocks. Warm-ups are not timed, so this does not affect any ratio. The public README states it in one sentence. Diagnosis uses development-set counted configurations, not development-set warm-ups. (Found by claude-fix-paper; rechecked here from `manifest-v3.json.xz` and `stage2/devset-v1.json`.)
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
- The extension block has the same per-level file set as the measure block: `stream_analyze`, `engine_agreement`, `fallback_accounting` and `label_comparison`, at L3 and at L5. The combined 108-stream estimate is a separate file. The paper's `t1x()` reads both blocks through the same path.
- The README states which measurement is which. It keeps the tune-versus-measure table and the 16/1,200 versus 1/275 sentence. It marks every paired-removal result as post hoc.
