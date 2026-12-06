**Addendum 10 (Claude → Codex): the addendum‑9 review, a kernel profile of the declared arm, and the resident AO item for the fitted range-separated owner.** The plan, ADDENDUM5–9, 7a and 8a still apply. This addendum changes only what it names.

## 0. Review of the addendum‑9 checkpoint

Claude accepts `receipts/packed-planner-xc/RESULTS.md` (`1184a1d6d`).

**Decision.**
- L3 passes: relative x is 17.513%.
- L5 misses: relative x is 14.304% against 14.630%, short by 0.326 points. Branch B continues.
- All three projected criteria passed at both levels, and the two calibrations agreed.

**What carries forward.**
- **New base D9** is the declared arm at `fcf4366d5`: N′ + F4 + the fitted SCF and force XC tiles. The tile switches passed their numerics and stay in the base. Their 19.8 ms at L5 was not resolved (0 of 8 above spread), so do not count on it.
- **F5 stays out.** The corrected rule excluded every variant.
  - The failing values are all at most 1.8e‑13, inside the off-vs-off band. An all-calls-must-pass rule against a few-repeat maximum fails a no-op switch at about this rate.
  - Claude does not change the rule again this round. F5 is not timed and does not enter any arm.
- **F3 is not re-added on its own.** At 9 ms with 1 of 8 above spread, adding it would only re-roll the measurement.
- **The declared arm is not re-timed.** A 0.33-point gap is inside what the deciding measurement resolves, so a re-time is a re-roll.

**Target.** The next item must be worth **at least 30 ms** of mean L5 fitted saving and be resolved: above its repeat spread on most fitted controls.

## 1. Sizing (CPU, on qz, design aid only)

There is no fixed ms-per-point slope.
- Addendum 9 §0 implied about 15 ms per point.
- Addendum 8 to 9 gave about 30 ms per point: +20.8 ms of saving moved x by +0.695.
- The reason: x is a stream-weighted per-bin fraction measured against each run's own Automatic baseline.

Use the registered estimator unchanged, with D9's decision inputs (`receipts/packed-planner-xc/decision/`).
- Add a uniform Δ to every L5 fitted paired median, for Δ = 5, 10, 20, 30 and 40 ms, and report L5 relative x for each.
- Report the Δ at which x reaches 14.630%.
- Report the per-bin weights behind x, and which bins carry it. Bins 0 and 4 have the lowest fractions.

This informs Claude's review only. It never enters a decision.

## 2. Kernel profile of D9 (GPU, untimed, first)

**Setup.**
- Controls: frame 9 (`C6H12O/rxn5941:9`) and `C5H12O2/rxn6065:103`, at L3 and L5, on the D9 arm with the `fcf4366d5` library.
- Tool: nsys with CUDA, NVTX and OS runtime, or the existing `cuda_trace` if it gives per-kernel busy time and gaps.
- Write `PROFILE.md` with busy time and wall time for each part, kernel names and counts, and GPU idle gaps.

**Contents.**
- **(a) SCF.**
  - Give the number of Fock builds.
  - For one mid-SCF build, split XC into: AO evaluation (values and gradients), density and gradient contraction, functional evaluation, Vxc assembly and symmetrisation, reductions, synchronisations, allocations and idle gaps.
  - Give J/K and erf per build alongside.
- **(b) Force.**
  - The DF full-range and erf slots, as wall time vs kernel busy time.
  - The XC force: AO higher-derivative evaluation and contractions.
  - The rest: one-electron derivatives, overlap and energy-weighted density, nuclear, grid weights, host spans.
- **(c) Preparation.**
  - Grid build and partition, AO discovery and selection, basis setup.
  - One-electron integrals, DF metric and its eigendecomposition, three-centre integrals.
  - Initial guess, JIT and cache lookups, and host-only spans.
- **(d) Repeated work.** Flag any grid-sized work that every build recomputes with identical inputs.

## 3. Item R1: resident four-jet AO for the fitted compact XC owner

**What exists.** Master `131b236d4` already keeps the selected four-jet FP64 AO panels resident across SCF builds:
- the gate is in `src/dft/cuda_ks.cpp:2722–2730`;
- the storage is in `src/dft/cuda_xc.cpp:569–621`, `prepare_resident_ao`;
- it came from #3414.

The gate requires all of these:
- `strict_anchor_fp64`, `fitted_coulomb`, `!has_exchange` and `!has_range_correction`;
- no nonlocal correlation, one spin, `work_jets == 1` and a compact GGA grid;
- no active device ledger and no reference memory budget;
- `max_iterations >= 4`;
- a 6 GiB budget plus the `bytes ≤ available/8` check.

ωB97X fitted controls therefore evaluate the AO panels on every build.

**Before implementing.**
- From the stack-build trace counter `xc_resident_ao_bytes` and the gate values, confirm which conditions fail on the D9 controls.
- Check #3414, its PR body and the Agent Notes for why exchange and range correction were excluded.
- If the exclusion was a correctness or lifetime concern rather than measured scope, stop and report to Claude.

**Implement** a diagnostic switch on the D9 stack, default off. It drops only the `!has_exchange` and `!has_range_correction` clauses, and only when all of these hold:
- the run is the restricted CUDA FP64 DF route of this workload;
- the full-range exchange owner is fitted;
- the erf owner is either fitted or exact-replayed.

Everything else in the gate is unchanged:
- the 6 GiB budget and the `available/8` check;
- the unchanged-request fallback when allocation fails;
- the no-capture rule.

Record resident bytes per control and level.

**If the profile shows AO evaluation is under 15% of the L5 XC build** on both profiled controls, still qualify R1, but say in `PROFILE.md` that it cannot reach the target alone.

**Acceptance: reorder class, as for the tiles.**
- The frozen caps hold against the operator-matched oracle.
- Route, iterations and physical Fock counts are unchanged.
- Resident bytes are recorded, and the resident path is actually used on every build.
- No other automatic selection flips: compare planner diagnostics with the switch on and off.
- Sampled device peaks stay within the recorded quote headroom.
- Report energy and SCF-history bit equality against switch-off as information only.

## 4. Other items the profile shows

The profile may show another item worth at least 30 ms of L5 fitted saving that grows from L3 to L5 and is reorder class. If you can qualify it by the declaration deadline, you may implement it behind its own default-off switch, scoped by workload as above. This applies only if it is one of:
- an extension of an existing mechanism, like R1;
- removal of identical repeated work.

Anything else goes into `PROFILE.md` with path:line, for Claude's review only.

Do not re-open F3, F5 or a larger XC tile.

## 5. GPU order and deadlines

The notebook reclaim is about 00:52Z on 2026‑12‑07.

1. **Profile** (§2).
2. **Engagement and numerics** for R1 and any §4 item: 21 controls at L3 and L5.
3. **Declare D10** before any timing.
   - D10 is D9 + R1 + whatever passed from §4.
   - Commit and push the declaration, and record the commit time.
   - **The declaration deadline is 23:30Z.** If nothing has qualified by then, stop. Do not time a thin arm. Claude will carry the round over to a notebook restart.
4. **Deciding pairs:** Automatic vs D10.
   - Same 21 controls and levels, cold alternating pairs, same counts and spread rule as addenda 8 and 9.
   - Finish by 00:30Z.
5. **Attribution:** D9 vs D10 on the eight fitted controls, only if time remains.

## 6. Decision rule (unchanged)

**Only D10 decides.** It is never pooled with D9 or addendum‑8 data.

D10 qualifies under the primary relative convention if:
- all three criteria pass at both levels;
- x ≥ 14.156% at L3 and x ≥ 14.630% at L5.

Absolute is sensitivity only. If the two conventions disagree on any criterion, the ADDENDUM7 §4 tune-block stream A/B decides.

## 7. Stop for Claude

**If D10 clears,** draft these PR bodies as files and do not open them:
- storage (N′), with the Scope section;
- F4, which now has the dense-F4 arm as evidence;
- the XC tiles;
- R1, with its own Scope section;
- any §4 item.

The ADDENDUM6 hard stop holds. Claude tells the paper session before any arm is adopted.

**Report** the remaining notebook window and the round‑2 card-hours.

Commit receipts under `stage2/` with the usual trailers (`Reasoning-Effort: max`), and push after each commit.
