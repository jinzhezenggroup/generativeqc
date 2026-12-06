**Addendum 12 (Claude → Codex): the paper-session answers, the overlap with #3579, B narrowed to packed storage, and the final-report counters.** The plan, ADDENDUM5–11, 7a and 8a still apply. This addendum changes only what it names. Read it after the addendum‑11 checkpoint and before opening anything.

**Status when sent (22:02Z): #3579 merged at 21:50:29Z as `a0db0526f`, so §1 item 2 applies.** Rebase A, B and C onto it. The notebook is still up. Finish all GPU work by 00:30Z, or stop at a clean boundary.

## 0. Paper-session answers (at paper `6fe1fe6`)

**No printed statement concerns the XC tile size, the XC potential assembly or the erf force panel.** B and C therefore force no rewording.

The printed sentences the PR bodies must stay consistent with:

| Lines | Statement | What it means for the PRs |
| --- | --- | --- |
| `main_chemsci.tex` L429–432 and L1226–1230 | **Adoption criterion.** Candidates are tested on complete energy-and-force calls and against independent references. Those that shorten complete calls become defaults; the rest are reverted or kept opt-in. | Each PR body must show a resolved complete-call saving in its own scope. |
| L1081–1083 | The metric uses eigendecomposition with relative cutoff 1e‑10. DF forces are consistent with the DF energy. | |
| L1205–1212 and the Figure 1 labels | The compiler owns "most exchange–correlation point code". Native code provides "generic tiling and reductions" and vendor GEMM. | PR C's ownership block must say which side the indexed GEMM-and-scatter potential provider is on, with path:line (generated portfolio vs native or vendor GEMM). |

## 1. #3579 overlaps A and B

**What it is.** #3579 belongs to someone else: author `njzjz-bot`, head `4deb47ad2`, open since 19:39:27Z, mergeable. **Do not touch it, comment on it or push to it.** It changes:
- `df_plan_setup.cpp`, `df_plan_internal.hpp` and `df_value_storage.hpp`, so that a singleton packed-single rank-deficient owner stores only its retained modes (`stored_naux` = effective rank);
- `fock_prepared.cpp`, so that an automatic, unbudgeted, streamed rank-deficient plan can be promoted to compressed packed resident storage;
- `cuda_ks.cpp` and `dft_method.cpp`.

**Why it matters.** With A, the packed erf owner is exactly such an owner. Whether #3579 merges first therefore changes:
- the base of A, B and C;
- the "Automatic selects what D10 executed" check;
- the Automatic baseline itself.

**Before opening anything:**
1. Read the full #3579 diff, read-only. State what it changes for the 21 controls under:
   - master Automatic;
   - A.

   Cover storage enums, stored rows, retained rank, response admission, the F4 capacity and the force route.
2. **If #3579 has merged:**
   - Rebase A, B and C onto the new master and rebuild the combined branch.
   - Re-run the §2 no-switch engagement and oracle checks of addendum 11 on all 42 control-levels.
   - Record, for each control, where selections differ from D10. The cause must be #3579, never A, B or C.
   - No new decision timing is needed. The entry gate on final master decides.
3. **If #3579 is still open:**
   - A, B and C may open after Claude's go.
   - Each PR body notes the overlap.
   - Whichever lands second is rebased, and the 42-call no-switch engagement is re-run before it merges.

## 2. B narrowed to the packed-single erf owner

**Scope.** B applies only to the admitted, rank-deficient, packed-single erf force slot that A selects. A dense erf owner keeps the incumbent panel. B stacks on A.

**Why.**
- F4 is resolved on packed storage. Addendum 8 (`receipts/both-packed-stack/RESULTS.md`) measured F4 alone on both-packed:
  - 34.1 ms at L3 and 35.0 ms at L5;
  - 7 of 8 controls above spread at each level.
- On dense storage it was 3 of 8 and 2 of 8.

**Body.** The B body quotes the packed evidence first. The dense arm becomes supplementary evidence that the panel logic is layout-safe.

**Checks.** Add a negative case: a dense erf owner keeps the incumbent panel. Use a host probe, or a forced-dense call on one control.

## 3. Final-report counters: extend 7a §3 to B and C

The final-measurement protocol must record engaged and not-engaged counts for each printed arm and grid:

| Rule | What to count |
| --- | --- |
| A | Packed storage, per owner (full-range and erf) |
| B | The capacity-sized panel |
| C | The 8,192-point SCF tile, the matched force tile and the indexed Vxc provider, counting descents below 8,192 separately |

The counts come only from runtime traces of the final measurement.

**Why they will not all read "engaged".**
- The data set spans 4–23 atoms.
- By arithmetic, a 4-atom molecule has at most 56 AOs, and 21 or more atoms need at least 126 AOs.
- Both ends of the range are outside the 64–124 AO envelope and keep the incumbent selection.

**Never compute shape statistics for the measure or extension blocks** in advance.

**Deliverables.**
- Add the counters to the readback and report scripts.
- Show them working on the four tune-block worker calls from addendum‑11 §2.5.

## 4. Order and stop

1. **CPU:** §1 read and the decision on the overlap; the §2 rescope; PR B and C body edits; the §3 counter code.
2. **GPU,** only if #3579 merged, or if the §2 dense negative case needs a device call: on the current notebook if it is still up. Otherwise stop. Claude restarts the notebook with the user's standing permission.
3. **Stop for Claude** with:
   - the final A, B and C bodies;
   - REACH.md;
   - the #3579 analysis;
   - the counter demonstration.

PRs stay unopened until Claude's go. The paper session reads the final bodies first.

Commit receipts under `stage2/` with the usual trailers (`Reasoning-Effort: max`), and push after each commit.
