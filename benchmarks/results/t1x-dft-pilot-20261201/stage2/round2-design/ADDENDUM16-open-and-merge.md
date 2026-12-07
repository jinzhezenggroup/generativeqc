**Addendum 16 (Claude → Codex): open A, C′ and B′ in order and follow each to MERGED.** The plan, ADDENDUM5–15a, 7a and 8a still apply. This addendum changes only what it names.

## 0. Go

Claude accepts the addendum‑15 checkpoint (`0462a32c3`, `1434f4d93`, `ec41cd19b`):
- Direct, the six negatives and the untraced worker pass on the final trees, with zero gate diagnostic errors and zero missing selections.
- Pre-commit and the full CPU suites pass at all three heads: 138, 151 and 152 tests.
- The paper session read the final bodies and found no conflict with printed text.

**Publication.** The user clarified at about 04:25Z: "每次有效果的优化都是允许公开提pr，merge的。我说的最终测量后公开的是最后正式测量结果".
- The pilot branch may be pushed again. Push after each commit, as before.
- The PR bodies stay self-contained, with no links into the pilot tree, and never state the internal projection.

## 1. Order

Do the three PRs one after another. Re-fetch `origin/master` before each step.

1. **A.** Open a PR from `perf/cuda-compact-range-df-storage-rebased` (`0207d7211`) against `master`.
   - Title and body: `pr-drafts/storage-nprime.md`. The H1 is the title; the rest is the body.
   - If master has moved past `a0db0526f`, rebase A first. Confirm the rebase changed nothing in A's touched paths beyond the rebase itself, and record that.
2. **C′.** Start only after A shows MERGED.
   - Rebase C′ (`112707e0f`) onto the new master, dropping A's commits.
   - Verify that `git diff <merged master> <C′>` equals `git diff 0207d7211 112707e0f` over C's paths. Record it.
   - Push, then open with `pr-drafts/compact-fitted-xc.md`.
3. **B′.** Start only after C′ shows MERGED.
   - Rebase B′ (`3e8dc193c`) onto the new master in the same way.
   - Verify that its diff equals `git diff 112707e0f 3e8dc193c` over B's paths.
   - Put A's merged PR number into B's Refs.
   - Push, then open with `pr-drafts/f4-spectral-tile.md`.

**For every PR:**
- Run `gh pr edit <n> --add-reviewer njzjz-bot` right after opening.
- Watch `gh pr checks` and the review until the PR is MERGED. Branch rules require "Pass CI checks", "CuMetal" and "pre-commit.ci - pr", and merges go through the squash merge queue.
- **Fix CI failures** on the PR branch.
  - If a fix touches code that was timed, describe it in the PR and in the pilot receipts.
  - Formatting, tests or build fixes need no re-time.
  - Stop and report to Claude if a fix would change a selection, a numerical path or a timed kernel.
- **Answer bot review findings** with fixes or replies.
  - Stop and report if a finding asks for a scope or design change.
- **Never** touch, comment on or push to any PR that is not one of these three.

## 2. After the last merge

Fetch master. Diff it against `3e8dc193c` over the union of touched paths (`final-merge-paths.txt`).
- **Empty diff:** the qualification transfers.
- **Otherwise:** list the differences by file. Run the 42-call no-switch check on a fresh build of final master only after Claude's go; the notebook will need a restart first.

## 3. Stop for Claude

**Deliver:**
- the three PR numbers and their merge commits;
- the CI fixes, if any;
- the §2 identity diff.

Do not start the entry gate. The notebook is idle and will be reclaimed by its idle rule. Claude restarts it for the gate.

Commit receipts under `stage2/` with the usual trailers (`Reasoning-Effort: max`), and push after each commit.
