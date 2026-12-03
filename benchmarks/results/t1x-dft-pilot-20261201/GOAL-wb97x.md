# ωB97X goal: run first, then optimize past GPU4PySCF

Recorded 2026-12-03 13:05 UTC. This is before any ωB97X tune-block timing has been analysed: the baseline L3 tune is still running and nobody has looked at its timings.

## The user's instruction

The user's words, relayed by claude-fix-paper, with the budget confirmed in this session:

> 对于wb97x的验收和对于t1x的冒烟测试，设立目标，先跑通（跑不通则修复）后优化（超过和gpu4pyscf抽样比对）达到能在论文中能写加速数据生产的地步

Optimization budget: no cap until the goal is met. The answer was "不设上限直到达标". The work stays on notebook `gqc-dft-t1x-wb97x-1203`. Any new instance, or any measure-block Job, still needs the user's confirmation.

## Goal condition (decidable)

- **Estimator.** `stream/preliminary_estimate.py` applied to the L3 tune block. It runs the same `dataset_estimate` as the measure block:
  - 12 tune streams, two per atom-count bin;
  - configuration weighting;
  - 10,000 bootstrap draws resampling streams within bins, paired across arms, with the fixed seed;
  - 95% percentile intervals.
- **Met when**, on one complete four-arm L3 tune run on a single build, both of these have a 95% interval lower bound above 1:
  - `gqc-direct_over_gpu4pyscf-direct__throughput`
  - `gqc-df_over_gpu4pyscf-df__throughput`

  Each is QC-passed labels per GPU hour at steady state, GenerativeQC over GPU4PySCF.
- **Also reported, but not part of the goal:**
  - the L5 tune block, with the same estimator and both ratios;
  - the `dataset_gpu_hours` ratios, which include start-up;
  - the chains.
- **Reference.** GPU4PySCF 1.9.3, the `g4p-latest-20261202` site, unchanged between rounds.

## Fixed in every round

- The method is unchanged: basis and auxiliary snapshots, grid levels, no NLC, analytic forces with grid response, one math thread, one process per stream and arm, empty caches.
- Stopping thresholds, numerical precision, gates G1–G3 and the caps rule are unchanged. A code change may not loosen numerics.
- Engine agreement must stay within the caps frozen from the baseline round. A failure there is a defect to fix, not a gate to move.
- Failures (unreturned, unconverged, refused or QC-failed) stay in the denominators.

## Loop

When the goal is not met:
1. Profile on the tune block and diagnostic structures only.
2. Check for overlapping work in open issues and PRs.
3. Open an issue and a PR. Codex implements; njzjz-bot reviews and merges.
4. Rebuild from the new master on container-local disk.
5. Rerun.

Two kinds of rerun:
- **Diagnostic round.** May time the GenerativeQC arms only, against the baseline GPU4PySCF arms. It is labelled as diagnostic and cannot meet the goal.
- **Goal round.** Must rerun all four arms.

The same rule covers failures to run: fix the code, rebuild and retry. Never change settings or thresholds to make a run pass.

## Records

- `OPTIMIZATION-LOG-wb97x.md` gets one row per round:
  - build revision, library SHA-256 and the PRs included;
  - round kind;
  - both L3 ratios with intervals;
  - chains;
  - card-hours.

  Rounds that bring no improvement are kept too.
- The final publication shows the baseline (build `7f27810`) and every later round, not only the best.

## Protection of the formal measurement

The measure block is not timed until the goal is met and the gates and caps are frozen on the final build. Then:
1. Send claude-fix-paper the protocol, the card-hours and the freeze information.
2. Get the user's confirmation for the paid measure-block Jobs.
