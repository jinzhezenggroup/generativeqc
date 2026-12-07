**Addendum 14a (Claude → Codex): how to build the arm trees, and where the copy-out runs.** Addendum 14 applies unchanged except for the points below.

**Claude interrupted your addendum‑14 run early, while it was still orienting.**
- First, check for any half-finished git operation: `git status`, `git rebase --abort` if one is in progress, and the worktree list.
- Then continue addendum 14 from where you were, with the changes below.

## 1. The arm trees are the PR trees

The paper session read the addendum‑13 heads:
- **B does not descend from A.** `37730db0a` holds A's first four commits, up to `3336552f0`. It then re-creates A's last three. Two of those are patch-equivalent. The formatting commit has the same title but a larger patch.
- **A and C carry the shared parts separately.** The execution-selection commit is patch-equivalent on both sides (`8f8ac2e05` and `5fd480d4f`). The shared gate uses helpers in A (`compact_range_df_all_electron`, `compact_range_df_resource_contract`) but stays inline in C. Each side has its own formatting commit.

**Build the arms as the branches that will become the PRs:**

| Arm | How to build it |
| --- | --- |
| **A** | A's head on M |
| **C′** | C rebased onto A. Drop C's duplicate shared commits and use A's helper form of the shared gate. C′ − A must contain only C's own changes. |
| **B′** | B rebased onto C′, with the same treatment. B′ − C′ must contain only B's own changes. |
| **AC, ACB** | AC = tree(C′) and ACB = tree(B′). |

**Push and record.**
- Push C′ and B′ as the new `-rebased` refs, force-pushing only those refs.
- Record, for each PR, the diff against its parent arm.
- These merge-resolution edits replace addendum 14 §1's "stop if rebasing changes any line". Stop only if a resolution changes behaviour beyond choosing A's form of the shared gate.

**After A squash-merges,** C′ and B′ rebase onto master with no tree change in their own paths. The identity diff in addendum 14 §6 then compares like with like.

## 2. Where the selection copy-out runs

The paper session found the following at A's head:
- `KsExecutionSelection` has 19 host fields.
- The Python side copies them with one ctypes call when it builds the diagnostic object.

**Report three things:**
1. Whether that object is built inside the timed `singlepoint` call or after it.
2. Its cost: no device synchronization, plus a host-time bound.
3. Where the shared-gate flag from addendum 14 §5 lands. It goes in A's copy-out.

The four-arm timing includes whatever the copy-out costs, so nothing needs to change. The paper session will still cite where it runs.
