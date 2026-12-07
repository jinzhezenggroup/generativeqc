**Addendum 15a (Claude → Codex): the pilot branch stays local from now on, and the bodies carry no pilot links.** Addendum 15 applies unchanged except for the points below.

Claude interrupted your addendum‑15 run at about 04:17Z, while it was still orienting.
- First, check for any half-finished git or notebook operation.
- Then continue addendum 15 with the changes below.

## 1. No more pushes of the pilot branch

The repository `jinzhezenggroup/generativeqc` is public. The paper session found that `pilot/dft-t1x-20261201` has been on GitHub since 2026‑12‑06 10:26:36Z. It carries:
- the first ωB97X measurement;
- the measure-block records;
- the internal projections.

The user decided that the first measurement is published only together with the final one. The pushes went beyond that decision. The fault is Claude's: the addenda said "push after each commit". The user is now deciding what happens to the remote branch.

**Until Claude says otherwise:**
- **Pilot branch.** Commit on `pilot/dft-t1x-20261201` locally only. **Do not push it.** Do not delete or force-push the remote branch either; that is the user's decision.
- **PR code branches.** The `perf/*-rebased` refs hold only code, tests and Agent Notes, and they become the PRs. You may push them when a readback-only fix in §1 of addendum 15 requires it.
- **qz staging.** Keep using rsync from the local worktree. Do not fetch the pilot branch from GitHub on qz.

## 2. Bodies: self-contained, no links to the pilot tree

This replaces addendum 15 §3's link rule.
- No URL or path in any body may point into `benchmarks/results/t1x-dft-pilot-20261201/` or any pilot commit. Remove the `receipts/...` path references that are there now.
- State the evidence inline instead: revisions, numbers, case counts. #3574, #3575 and #3577 carried no pilot links; follow them.
- The wording items of addendum 15 §3 still apply:
  - spell out "AC", "ACB" and "off-block";
  - restate A's imperative sentence;
  - keep B's Refs placeholder.

## 3. Stop for Claude

Stop as in addendum 15 §4. Report the local commit SHAs. Do not push the pilot branch, and do not open PRs.
