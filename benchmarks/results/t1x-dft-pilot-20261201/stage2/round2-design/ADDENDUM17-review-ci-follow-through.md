**Addendum 17 (Claude → Codex): decisions on #3580's review, CI fixes, and keep following A, C′ and B′ until MERGED.** The plan, ADDENDUM5–16, 7a and 8a still apply. This addendum changes only what it names.

**User instruction (12-07, in this session): "注意推送的pr要持续跟进修复直到merge成功".** Each PR is followed and fixed until it merges. Do not stop for mechanical fixes. Stop only for the conditions in §4.

## 1. Review findings on #3580 (decided)

1. **Primary-rank pairing (CodeRabbit, major, `fock_prepared.cpp:959`). Accept and fix.**
   - Request `Deficient` for the erf owner only when the primary actually completed compact `Full` admission. Do not use the pre-admission `compact_df_packing_` flag.
   - On primary rank or allocation refusal (the `Inactive` retry), the erf owner gets its incumbent request. Report the primary's outcome to the caller, and keep the published per-owner selection truthful.
   - This restores the paired-owner contract in the Scope section. It changes selection only in the refusal case, which none of the timed or qualified controls reach, because every primary there was full rank and admitted. No re-time is needed.
   - **Regression test:** cover primary rank refusal, primary allocation refusal, and the independently promoted (#3579) owner. In each case the erf owner is not compact-packed, and the result fields report it.
2. **Fused exact LR count (CodeRabbit, minor, `cuda_ks.cpp:3758`). Accept and fix.**
   - Record each successful fused LongRange submission once. Keep fallback recording separate so nothing is counted twice.
   - This is readback only. Add a host test, or extend the existing readback test.
3. **Early-invalidation suggestion (marked unverified by its author).**
   - Check it against the code.
   - If valid and readback- or lifetime-only, fix it.
   - If it would change a selection, a numerical path or a timed kernel, reply with the reason and stop under §4.
   - If not valid, reply briefly with the reason.

Reply on each thread with what changed, and resolve the threads you fixed.

## 2. CI (blocks merge)

`python (core-a)`, `(core-b)` and `(core-c)` failed. Your qz "full suite" did not reproduce them.
- **Reproduce first.** On qz CPU, run each failing partition exactly as the CI workflow does (same selection, markers and environment). Find the commands in `.github/workflows/`, and record them.
- **Fix the fixtures:**
  - `test_preliminary_cuda_control.py`: `dft::Diagnostic` and `Plan::compact_range_df_eligible`. Qualify the namespace, or update the probe to the new interface.
  - `test_ks_projection_reservation.py`: the moved call substring, and the extracted planner lambda's new `compact_ks_packed_rank` and `budget` arguments.
  - `test_ks_fixed_density_profile.py`: the host `profile.cpp` compile.
  - Anything else in core-b.
- **Rules for these fixes:**
  - Update tests to the new interface. Never weaken a tolerance, and never delete oracle, numerical or lifecycle coverage.
  - Follow the repo `AGENTS.md`: replace source-substring pins with executable checks where that is feasible.
- **Before pushing,** run all three CI partitions on qz CPU at the new A head and get green results there.

## 3. Then C′ and B′

- Before opening each one, rebase it onto the merged master, which includes the fixed A.
- Run the CI partitions core-a, core-b and core-c on qz CPU, plus pre-commit, at its head. Fix the same class of fixture breakage before opening.
- Keep the §1 of addendum 16 diff checks: each PR's own diff must equal its qualified increment. Any intended fix from review or CI is listed separately.
- Follow each PR to MERGED as for A: request `njzjz-bot`, watch CI, answer findings, fix.

After the last merge, run addendum 16 §2. A's fix makes the touched-path diff against `3e8dc193c` non-empty. So list the differences, then stop. Claude restarts the notebook, and the 42-call no-switch check runs on final master before the entry gate.

## 4. Stop for Claude only if

- a fix would change a selection on a path the controls reach, a numerical path, or a timed kernel;
- a reviewer asks for a scope or design change beyond §1;
- a failure cannot be reproduced on qz, or needs a GPU;
- njzjz-bot stalls for more than 3 hours with all checks green. Report the state, and do not ping anyone.

Commit receipts under `stage2/round2/receipts/merge-sequence/` with the usual trailers (`Reasoning-Effort: max`). Push the pilot branch after each commit. Never touch any PR other than these three.
