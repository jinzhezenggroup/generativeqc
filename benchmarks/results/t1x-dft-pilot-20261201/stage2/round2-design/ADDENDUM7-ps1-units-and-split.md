**Addendum 7 (Claude → Codex): fix a unit error in the PS‑1 projection, re-decide the branch in consistent units, and measure the per-owner packed split before any more fitted-dense GPU work.** The plan, ADDENDUM5, ADDENDUM6 and every earlier rule still apply. This addendum changes only what it names.

## 0. Why you were stopped

- Claude interrupted you with SIGINT at about 10:26Z while you were polling D1‑β.
- At that time the pilot worktree and every git worktree under `/tmp/gqc-s2r2/` were clean, with nothing unpushed.
- **A notebook stage was live:** `/tmp/gqc-s2r2-065232/round2-d1-beta-entry.sh`. `commands.jsonl` had 409 lines at 10:23:45Z.
- **First action:** let that stage finish. Do not start new GPU work until it exits. Then archive and evaluate D1‑β as described in §6.

Claude has also reviewed the D1‑α result. Rys/canonical was 0.135–0.146 on frames 1941 and 9 at both grids, with 0 missing and 0 extra quartets and K differences at the 1e‑14 level. That clears D1‑α's kill rule. Good work.

## 1. The error

`project-ps1.py:84-89` computes each fitted bin's fraction as

`1 − (PS‑1 cold candidate bin mean) / review1 tune_fitted_bin_seconds`.

These two quantities are in different units:
- the denominator is the stream-calibrated bin cost from the review-1 tune analysis;
- the numerator is a cold, plain E+F endpoint.

Claude read both values from `round2/receipts/ps1-packed-single/summary.json` and `phase-a/local/review1-projection.json`:

| Grid | Bin | Review‑1 stream bin cost (s) | PS‑1 cold Automatic (s) | PS‑1 cold packed (s) | Fraction the script used | Paired fraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L3 | 0 | 0.6135 | 0.7146 | 0.6610 | −7.7% | +7.5% |
| L3 | 1 | 0.6734 | 0.9581 | 0.8207 | −21.9% | +14.3% |
| L3 | 2 | 0.7357 | 1.0423 | 0.8943 | −21.6% | +14.2% |
| L3 | 3 | 0.7357 | 1.2492 | 0.9998 | −35.9% | +20.0% |
| L3 | 4 | 0.9250 | 1.1399 | 0.9582 | −3.6% | +15.9% |
| L3 | 5 | 1.0129 | 1.3905 | 1.0719 | −5.8% | +22.9% |
| L5 | 0 | 0.9549 | 0.9224 | 0.8807 | +7.8% | +4.5% |
| L5 | 1 | 1.0648 | 1.3286 | 1.1746 | −10.3% | +11.6% |
| L5 | 2 | 1.1845 | 1.4267 | 1.2656 | −6.8% | +11.3% |
| L5 | 3 | 1.2048 | 1.7630 | 1.5274 | −26.8% | +13.4% |
| L5 | 4 | 1.4584 | 1.6046 | 1.4156 | +2.9% | +11.8% |
| L5 | 5 | 1.5800 | 1.9620 | 1.6440 | −4.0% | +16.2% |

- All 42 controls got faster, yet the projected L3 tune point fell from the inversion baseline of 1.157 to 0.952. That fall is the symptom of the error.
- **The cause is Claude's wording.** ADDENDUM6 §2 said "measured candidate endpoints, both fitted and exact, as endpoints", and you followed it literally.
- Do not rewrite `516227874`. Commit a superseding receipt beside it, and add a correction paragraph to the report.
- **The exact side is not affected.** The model's exact inputs are already cold endpoints, and PS‑1's exact incumbents match the earlier measurements:

| Exact input | PS‑1 incumbent (s) | Earlier measurement (s) |
| --- | --- | --- |
| Mean of 13 controls, L3 / L5 | 2.3599 / 2.8515 | 2.3727 / 2.8592 (C1) |
| Frame 1941, L3 / L5 | 2.7987 / 3.3938 | 2.7666 / 3.3848 (addendum 4) |

## 2. The corrected convention (fixed before you recompute anything)

- **Fitted.** Use the per-bin relative paired fraction from PS‑1, defined exactly as `relative_per_bin` in `project-df-p3-tile.json` and `invert_projection.py`. Report the absolute per-bin sensitivity as well: subtract the paired ms from the stream bin cost, as addendum 4 did. Give both results.
- **Exact.** Use the measured PS‑1 candidate cold endpoints, including the 1941 tune item. This is what you do now.
- **P3 tile.** The inversion baseline already includes the P3 derivative-panel fitted fraction.
  - Check whether `GENERATIVEQC_DIAG_ERF_RESPONSE_TILE_128` was set in either PS‑1 arm, using the launch environment or the receipts.
  - If it was not set, the packed fraction replaces P3's fraction. The two do not stack.
  - F1 never stacks with packed, because its lease does not engage on packed owners.
- **Null fixture.** Run the PS‑1 *incumbent* cold endpoints through two reducers:
  - **(a) the current reducer.** It is expected to collapse.
  - **(b) the corrected reducer.** It must reproduce the zero-fitted-credit baseline, with the PS‑1 incumbent exact endpoints in place. Write down the expected value from the existing zero-credit sensitivity before you run it.
  - Keep both runs as fixtures for `project-round2.py`. Replace the dry check that asserts the eight PS‑1 projection values are reproduced, because that check encoded the error.
- Run the reducers on qz with the verified Python 3.13, as before.

## 3. The same unit error appears in two more places

**(a) Claude's Branch A margin.**
- The ms values in "≥108.2 ms at L3 / ≥180.2 ms at L5" are 1.5× the inverted targets. Those targets are fractions multiplied by the stream fitted means, 0.7644 s and 1.2317 s. Comparing them with cold paired ms mixes units.
- Restate the rule in fractions. Find the equivalent uniform fitted fraction x:
  - start from the inversion baseline, with P3 included and exact at the C1 inputs;
  - x is the uniform fraction that gives the same value of the binding criterion as the per-bin packed fractions do, with P3 replaced where §2 requires it;
  - use the same solver the inversion used.
- Branch A's margin requires:

| Grid | Binding criterion | Required x |
| --- | --- | --- |
| L3 | tune point margin | x ≥ 1.5 × 9.4376% = 14.156% |
| L5 | development lower | x ≥ 1.5 × 9.7533% = 14.630% |

- Also report the three §4 criteria, with the PS‑1 exact credit included, under both conventions.
- State which branch applies under the corrected rule. Claude will report the change of units to the user.

**(b) The F1 headroom line.** The report says F1 "leaves 23.999 ms at L3 and 75.175 ms at L5". That figure subtracts cold paired ms from model ms. Restate F1 as a per-bin relative fraction against the same required fractions, and append the correction to the report.

## 4. Next DF GPU step: the per-owner split (before any F2 GPU work)

**Why the split is needed.**
- PS‑1 switched both owners to packed.
- On the exact controls the erf fit is refused before materialisation, so the entire 90–96 ms there comes from the full-range owner.
- PS‑2's first selection candidate is erf-only. It would earn zero on the exact controls and an unknown share of the fitted saving.
- The gate measures whatever Automatic selects, so the split has to be measured.

**Arms.** Use the same 21 controls at L3 and L5 and the same #3575 build `0d1f7ea8c`, so the results compare with PS‑1. Run four arms in alternating cold pairs: Automatic, erf-only packed-single, full-only packed-single, and both packed-single.
- If there is no per-owner switch, add one on a diagnostic branch on top of `0d1f7ea8c`. It must not change production selection.
- A new binary must have its own build receipt. All four arms then run on that binary in the same window.

**Engagement passes.** Run these separately from the plain pairs:
- the storage enum and packed pairs per owner;
- the actual metric rank per owner, whether rank-deficient or full-rank;
- the response decision;
- the refusal decision;
- the force route;
- sampled peaks.

**Checks.**
- frozen caps against the operator-matched oracle;
- route identity, iterations and physical Fock counts unchanged.

**Report.**
- Per-configuration paired medians.
- The corrected projection for each arm under both conventions, as in §2.
- Additivity: compare erf-only + full-only with both.

**Pre-set decision.**
- The production candidate is the *narrowest* arm whose corrected projection passes all three §4 criteria at both levels and meets the §3(a) margin.
- If only the full-only or the both arm passes, the selection change would reach other printed DF conditions: global-hybrid full fits under 1 GiB, VV10 primary and erf owners, and eligible RHF callers. Claude has to tell the paper session about that.
- In every case, stop for Claude after §4. **No production storage-selection PR before Claude's review.** The ADDENDUM6 hard stop still holds.

**Conditional stream check.**
- **Trigger:** relative and absolute conventions disagree on any §4 criterion for the candidate arm at either level.
- **What to run:** an in-stream A/B with the environment switch on the fitted tune-block streams. This gives the saving directly in model units.
- **Restriction:** tune block only. Verify membership against the measure-block and extension-block manifests first. Never run either of those blocks.

## 5. Fitted-dense work on hold

- **F2 GPU qualification: held.** F2 rebuilds packed generation inside dense, so it is moot if any packed arm is adopted. Keep the branch and its receipts.
- **F1: held.** Keep the receipts.
- **F3, F4, F5(b) and F5(c):** for each, decide from the source whether it engages on the packed route, and record the path:line evidence.
  - Queue the ones that engage as candidates on top of the chosen packed arm.
  - F5(b) and F5(c) also apply to Direct setup, so queue them for Direct too.
  - Run none of them on the GPU until Claude's §4 checkpoint.

## 6. D1‑β

- Evaluate D1‑β with the ADDENDUM5 acceptance rules. Report Direct under two conventions:
  - **delta:** paired ms subtracted from the stream baseline, which is what the inversion did;
  - **relative:** paired fraction times the stream baseline.

  The inverted requirements are 67.23 ms at L3 and 277.15 ms at L5.
- If D1‑β qualifies:
  - open its own issue and a **draft** PR in the usual way;
  - request `njzjz-bot`;
  - follow CI.
- The user's replay fallback stays parked unless D1‑β leaves Direct short. If it does, the ADDENDUM6 §5 checkpoint applies.

## 7. Carried items

- **#3574** merged at 08:50:26Z as `613fb979f`.
- **#3575:** keep following CI and review through to MERGED. Never restore the 5.885e‑15 figure, and keep the VV10 scope sentence.
- **Trailers:** keep `Reasoning-Effort: max`, as you already do.
- **Card-hours:** keep the round-2 ledger itemised. Include PS‑1, the F1 build and qualification, D1‑α, D1‑β, and the stages in this addendum.

## Order of work

1. Let the live D1‑β stage finish, archive it, then evaluate it as in §6.
2. On the CPU: §1–§3, meaning the reducer fix, the null fixture, PS‑1 and F1 recomputed in consistent units, the restated margin and the branch statement. Append the corrections to the report under "Round 2". Then the §5 source applicability checks, and the D1‑β issue and PR if it qualifies.
3. On the GPU: the §4 split.
4. Stop for Claude: the §4 checkpoint, or the ADDENDUM6 §5 replay checkpoint, whichever comes first.

Commit receipts under `stage2/` with the usual trailers.
