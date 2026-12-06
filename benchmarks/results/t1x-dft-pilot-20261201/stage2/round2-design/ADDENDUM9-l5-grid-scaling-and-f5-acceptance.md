**Addendum 9 (Claude → Codex): the addendum‑8 review, a grid-scaling item for L5, the corrected F5 acceptance and the (N′) planner rule.** The plan, ADDENDUM5–8 and 7a still apply. **First read ADDENDUM8a** at `stage2/round2-design/ADDENDUM8a-storage-rule-variant.md` (`11392f34f`). You have not received it yet. It fixes the storage variant at (N′), drops the other-cohort traces, and requires an explicit auxiliary bound below 1,024. This addendum changes only what it names.

## 0. Review of the addendum‑8 checkpoint

Claude accepts `receipts/both-packed-stack/RESULTS.md` (`e22f0240e`).

**Decision.**
- L3 passes: relative x is 18.469%.
- L5 misses: relative x is 13.609% against 14.630%. Branch B continues.
- Envelope coverage is complete: 275 tune and 3,600 development shapes, with zero uncovered weight.
- #3577 merged as `131b236d4`.

**Why L5 keeps missing.** Every stacked item saves about the same milliseconds at both grids:

| Item | L3 (ms) | L5 (ms) |
| --- | ---: | ---: |
| both | 215 | 217 |
| F4 | 34 | 35 |
| all-on | 249 | 256 |

The parts that grow from L3 to L5 are untouched. On the frame‑9 trace:

| Part | L3 | L5 |
| --- | ---: | ---: |
| XC per build | 34 ms | 89 ms |
| Force outside the two DF slots | 148 ms | 241 ms |
| Preparation | 311 ms | 353 ms |

**Sizing.**
- F4's 35 ms moved L5 x by 2.40 points (10.93 → 13.33), so about 15 ms per point.
- From both+F4, L5 needs 1.30 more points, about 20 ms.
- "both" alone read 11.28% in the split and 10.93% here. The new items should therefore aim for **at least 30 ms** of further L5 fitted saving.

**F3 leaves the deciding stack.** It saved 6 and 9 ms, above spread in 0 of 8 and 1 of 8 cases, which is not enough to support its own PR. The new base is **both+F4**.

## 1. Corrected F5 acceptance (fixed now, before any F5 timed pair)

**Why the rule is corrected.**
- The plan's F5 rule required final forces to be bit-identical.
- The unchanged build fails that test against itself. All 1,366 same-setting repeat comparisons in the addendum‑8 archive had force differences, up to 1.776e‑13 Eh/Bohr.
- So the force clause cannot tell anything apart.
- Claude corrects the test here. No numerical cap changes. This is a post-hoc change to a pre-set rule, and Claude will say so to the user.

**DF.** A switch passes only if all of these hold:
1. Final energy and SCF history are bit-equal to switch-off on every control and level. The archive already shows 42 of 42 for F5(b), F5(c)-core and F5(c)-integrals.
2. Per control and level, the maximum |ΔF| between switch-on and switch-off is no larger than **that control's own** off-vs-off repeat maximum from the same archive.
   - Do not use global maxima: 1.74e‑13 and 1.78e‑13 are too close.
   - Report the per-control table.
3. The frozen caps against the operator-matched oracle hold, and iteration and physical Fock counts are unchanged.

**Direct.** F5 is shared code. In the archive it changed Direct energy and history: 0 of 4 and 1 of 4 were equal.
- Run frames 1941 and 9 at L3 and L5 with the switch off, twice.
- **If the off-vs-off repeats are bit-equal in energy and history:** F5 alters Direct arithmetic and fails as shared code.
- **If they are not:** apply the per-control comparison above to energy, history and forces.

**F5(a).** It is re-examined under the same test. It is no longer out by default.

## 2. The grid-scaling item: XC tiles (CPU first)

**(a) Confirm from the records which tiles were executed.**
- Use the addendum‑8 traces or the CLI JSON.
- Give the SCF XC tile and the XC force tile for each fitted and exact control at L3 and L5 on the stack binary.
- The source has `compact_fitted` reach 4096 through `compact_gradient_scf_tile` (`src/methods/dft_method.cpp:868–912` at master), but there is no receipt.

**(b) If the SCF tile is below 4096 on fitted controls:** find the reason. That admission is the lever.

**(c) If it is 4096:** prototype a diagnostic switch admitting 8192 points for the **fitted** compact owner only.
- Use the same advisory live-memory reserve: 1 GiB plus two four-jet FP64 AO windows.
- Keep the existing 4096, 2048 and 1024 descent.
- Direct keeps P5's 4096 unless it is measured separately.
- For scale: P5's 1024→4096 change saved 90 and 249 ms on Direct. 4096→8192 removes a sixth as many tiles. That is very roughly 15 ms at L3 and 40 ms at L5 [I], if per-tile cost carries over.

**(d) XC force tile.** "Other force" grows by 93 ms from L3 to L5.
- If the fitted XC force tile is smaller than the SCF tile, add a matched-size force-tile switch within the same reserve.

**Acceptance for (b)–(d): reorder class, as for F3.**
- the frozen caps against the oracle;
- unchanged route, iterations and physical Fock counts;
- the tile actually executed, recorded;
- no other automatic selection flips: compare the planner diagnostics with the switch on and off.

## 3. The (N′) planner rule, now on the stack branch (no PR)

**Implement.** Add ADDENDUM8a §1 as an Automatic storage rule behind a diagnostic switch, with default off.

**Engagement check.** On the 21 controls at L3 and L5, it must select exactly what the forced both switch selected:
- storage enums per owner;
- packed pair and generation counts;
- refusal behaviour.

**Negative tests on qz.** Each of these must stay on the incumbent selection:
- no concurrent erf owner (global hybrid and RHF RI‑JK);
- nonlocal correlation;
- 1,024 or more auxiliary functions;
- outside 64–124 AOs or 376–761 auxiliaries;
- an explicit layout or capacity contract;
- a refused packed quote.

The deciding arm in §4 uses this rule, not the forced switch.

## 4. One GPU round before the reclaim

The notebook reclaim is about 00:52Z on 2026‑12‑07. Finish all GPU work by 00:30Z. Work in this priority order.

1. **Direct off-vs-off repeats** for §1: 1941 and 9, L3 and L5. These are short.
2. **Engagement and numerics** for (N′), F5(a), F5(b), F5(c) and the §2 tile switches, on the 21 controls. Include the F5 per-control force table.
3. **Declare the deciding arm before any timing.**
   - Commit a file listing its exact contents: (N′) + F4, plus every item that passed steps 1–2.
   - Push it, and record the commit time before the first timed pair.
4. **Deciding pairs:** Automatic vs the declared arm.
   - Use the 21 controls at L3 and L5 in cold alternating pairs, with the same counts and spread rule as addendum 8.
5. **Increments against both+F4,** for attribution, only if time remains: +F5 set and +tile set.
   - Drop the Automatic-vs-both re-anchor. Do not re-time addendum 8's all‑on arm.
6. **Automatic+F4 on the eight fitted controls,** only if time remains.
   - F4's evidence so far is on packed erf only.
   - The F4 PR must either follow the storage PR or carry this dense-erf arm.

## 5. Decision rule (unchanged, restated)

**The decision** is the declared arm against Automatic, under the primary relative convention. It must pass:
- all three criteria at both levels;
- x ≥ 14.156% at L3 and x ≥ 14.630% at L5.

**Absolute** is sensitivity only. If the two conventions disagree on any criterion, the ADDENDUM7 §4 tune-block stream A/B decides.

## 6. Stop for Claude, with PR drafts ready

Stop at this checkpoint.
- **If the declared arm clears**, have these drafted as files, not opened:
  - **Storage (N′) PR body.** It needs a Scope section with the rule, the auxiliary bound below 1,024, and the conditions it does not reach.
  - **F4 PR body.**
  - **F5 and tile PR bodies,** for whichever items passed.
- **The ADDENDUM6 hard stop holds.** Claude tells the paper session before any arm is adopted.
- **Report** the remaining notebook window and the round‑2 card-hours.

Commit receipts under `stage2/` with the usual trailers (`Reasoning-Effort: max`), and push after each commit.
