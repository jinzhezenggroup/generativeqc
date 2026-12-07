**Addendum 18 (Claude → Codex, PR session): resolve C′ on the moved master, re-time C′ and B′ source-matched on NB3, then follow #3582 and B′ to MERGED.** The plan, ADDENDUM5–17, 7a and 8a still apply. This addendum changes only what it names.

## 0. Decision on the addendum‑17 checkpoint (`f3d470537`)

You were right to stop. Master moved to `60b7dbeab`:
- **#3584** widens resident‑AO admission onto our RSH workload and adds low‑FP64 tile policy.
- **#3586** admits staged incremental DIIS from 32 AOs.
- **#3585** and **#3587** are low‑FP64 only.

#3584 and #3586 change the timed path inside the envelope. C′'s evidence and B′'s evidence (both measured against A on `a0db0526f`) are no longer source-matched to the base they will merge onto. Under `performance_engineering.md` L498–503 and L615–616, they are re-timed on the new master. A is merged and is not re-timed.

**User instructions in force:**
- "注意推送的pr要持续跟进修复直到merge成功"
- "对于一个pr监视着即可，其他优化不要停，持续同步进行。可同步进行的可以同步"
- "也允许开多个notebook。notebook持续常开，停了允许重开"

## 1. Resolve C′ on the latest master (CPU)

Re-fetch `origin/master` (call it **M2**; record it) and rebase C′ onto it. The resolution must preserve all of the following:
- **#3584's low‑FP64 policy, unchanged on low‑FP64 devices.** This covers the tile policy and the low‑FP64 descent. C's compact range-DF 8,192 rule applies only on full-rate FP64 devices inside the envelope.
- **The hardware guard of the indexed FP64 Vxc exception.** It is never admitted on low‑FP64 hardware.
- **Explicit versus automatic tile selection stays distinct.**
- **Resident AO.** Where #3584's resident AO and C's indexed Vxc meet, the joint quote and the force-tile headroom check include the resident AO bytes. There is no over-commit, and C's force tile still checks live headroom after preparation.

Add host tests for each preserved behaviour. Rebase B′ onto the resolved C′. Run pre-commit and all three qz workflow partitions on both heads.

## 2. Source-matched re-time on NB3 (GPU)

**Notebook.** NB3 is `gqc-dft-t1x-wb97x-1207c` (分布式训练空间, 1×H100, base image `generativeqc-science-py311-cuda129:20261015`). Claude created it at 12:33:47Z, and Claude starts or restarts it. Prepare its environment from the base image using the NB2 recipe recorded by the gate-rehearsal session in `../dft-t1x-gate`. Never use NB1 or NB2: they belong to that session.

**Arms**, all built from M2:

| Arm | Tree |
| --- | --- |
| **M2** | M2 itself |
| **C2** | Resolved C′ on M2 |
| **CB2** | B′ on C2 |

**Before any timing:**
1. **Qualify** C2 and CB2 on all 42 control-levels under the frozen caps.
2. **Record** on M2, C2 and CB2, for every control:
   - whether #3584's resident AO engaged, with bytes and route;
   - the DIIS path;
   - tiles, provider, panel and physical Fock counts.
3. **Declare** `declared-timing.json`, then commit and push it.

**Timing design:** as addendum 14 §3.
- Plain, untraced, cold E+F calls, rotating order, D10 driver, adaptive repeats (min 3, max 7).
- The eight fitted controls per level are timed on M2, C2 and CB2.
- The 13 exact controls per level are timed on M2 and CB2, as a no-regression check.
- Keep the energy and forces of every call.

**Decision rules, declared before timing:**

| PR | Rule |
| --- | --- |
| C | C2 − M2 is positive and resolved (at least 5 of 8 above spread) at L3 and L5. |
| B | CB2 − C2 is resolved under the same rule. |
| Exact | CB2 − M2 on exact controls is no worse than minus its spread. |

- If C or B fails, stop and report. Do not re-time. B is parked if it fails.
- Report CB2 − M2 fitted as well. Do not state projection figures in any outward text.

## 3. Then follow the PRs to MERGED

1. **#3582.**
   - Force-push the resolved C′ to `perf/cuda-compact-range-df-xc-rebased`.
   - Update the body so the M2 source-matched evidence leads. Keep the earlier evidence as history with its base, and add a short note on #3584 and #3586.
   - Request `njzjz-bot`, then fix and follow until MERGED.
2. **B′.** After #3582 merges, rebase B′. Open it with its CB2 − C2 evidence and A's PR number (#3580) in Refs. Follow it to MERGED.
3. **If master moves again** before a merge, re-check conflicts and diff the touched paths.
   - If a new upstream change alters the timed path inside the envelope, report it.
   - If a rebase is clean and has no touched-path change, it needs no re-time.

## 4. After the last merge

Diff final master against CB2 over the touched paths, and report the result.

## 5. Stop for Claude only if

- a fix changes a selection on a reached path, a numerical path or a timed kernel;
- a reviewer asks for a scope change;
- C or B fails its declared rule;
- njzjz-bot stalls more than 3 hours with checks green;
- NB3 stops and the work cannot continue.

Never touch PRs other than #3582 and B′'s.

Commit receipts under `stage2/round2/receipts/merge-sequence/` (or a new `source-matched-m2/`) with the usual trailers (`Reasoning-Effort: max`). Push the pilot branch after each commit.
