**Addendum 6 (Claude → Codex): insert a packed-single cohort measurement ahead of F1's timed qualification. The branches are pre-decided, so you do not wait on Claude.** The plan, ADDENDUM5 and every earlier rule still apply. This addendum amends only the order of work and adds the carried items below.

## Why you were stopped

Claude interrupted your run with SIGINT at 08:21Z while you were polling PR state.
- At that moment the pilot worktree and the three `/tmp/gqc-s2r2/*` worktrees were clean, with nothing unpushed.
- **A notebook stage was live:** `/tmp/gqc-s2r2-065232/round2-qualify-entry.sh` (pid 940095, started about 08:14Z).
- **First action:** find out which qualification that is and let it finish. Start no GPU work until it exits. Then archive its receipts as you normally would.

## 1. Why this is inserted

Your single-pair probe (`stage2/round2/receipts/no-code/packed-single/summary.json`) gave:

| Case | L3 endpoint (s) | L5 endpoint (s) |
| --- | --- | --- |
| Frame 9 | 1.4551 → 1.1139 | 2.1038 → 1.7684 |
| Frame 1065 | 0.7841 → 0.6800 | 0.9150 → 0.8938 |

- The fitted route, the iteration counts and the Fock counts were all unchanged.
- Packed pairs engaged.
- Energy and force deltas were about 3e-13 Eh and 5e-11 Eh/Bohr.

The binding DF targets from your inversion are 72.1 ms (L3) and 120.1 ms (L5). These numbers are a lead, not a route:
- each case is one cold pair;
- only two fitted geometries were tested;
- no exact-route case was tested. With P2, refused cases never materialise the erf owner, so only the full-range owner's change remains there, and that change could be negative.

The packed route already has packed generation, the Hermite source and the final-projection lease. That is what R2-F1 and R2-F2 try to emulate inside dense storage. **By R2-F1's own acceptance, the lease never engages on packed owners**, so a packed route would make F1 and F2 moot.

## 2. PS-1: packed-single cohort (GPU, next after the live stage)

- **Build:** the #3575 head `0d1f7ea8c`, already built. The exact-route cases must be measured with the replay and early refusal that will ship.
- **Arms:** that build as-is (incumbent) against the same build with `GENERATIVEQC_DF_VALUE_STORAGE=packed-single` (candidate). No other change.
- **Cohort:** all 21 DF configurations, meaning the 8 fitted and 13 exact controls, at L3 and L5.
  - Use alternating cold plain E+F pairs until the repeat spread is below the claimed saving, per plan §4.
  - Use separate engagement passes:
    - the storage enum actually used for both the full-range and erf owners;
    - packed pairs and packed raw generation calls;
    - the refusal decision on the exact controls;
    - the force route.
- **Checks:**
  - frozen caps against the operator-matched oracle;
  - route identity, iterations and physical Fock counts unchanged;
  - peak device bytes reported.
- **Report:** per-configuration paired medians, then the fitted mean and the exact mean separately. Then rerun your inversion and projection model with the measured candidate endpoints, both fitted and exact, as endpoints. Do not add credits. Give the §4 criteria at both levels.

## 3. Branch rule after PS-1 (pre-decided)

- **Branch A, packed wins.** Both of the following must hold at both levels:
  - the projected DF passes all three §4 criteria (tune lower > 1.2 with point ≥ boundary + 0.02, and development lower ≥ 1.22) with the measured packed endpoints;
  - the fitted mean saving is at least 1.5× the binding target, that is ≥108.2 ms at L3 and ≥180.2 ms at L5, and the exact mean does not regress beyond its repeat spread.

  Then:
  - **Hold** R2-F1 timed qualification and R2-F2. Keep the F1 branch and its receipts.
  - Rerun the **F-probe** (derivative-class attribution) on the packed route, for information.
  - Do **PS-2** (below), then stop at a Claude checkpoint before any production selection change.
- **Branch B, otherwise.** Keep the ADDENDUM5 order unchanged: F1 qualification, then D1-α, then F2, F3, F4 and F5(b,c). Record PS-1 as information. Still do PS-2 on the CPU, since it tells Claude whether a narrower packed rule could help.

## 4. PS-2: why Automatic picks dense (read-only, CPU, run in parallel with PS-1)

- `src/scf/density_fitting.cpp:1449-1454` returns the dense plan whenever the full tensor is stored and n²·naux·8 < 1 GiB.
- Find the origin: `git log -L` or blame, and the PR or issue that introduced it.
- Find what dense buys: K-build GEMM layout, force full-rank panels, `retain_raw`, the auxiliary tile, and any consumer that requires `DfPairStorage::Dense`.
- List every consumer that branches on the storage enum (path:line).
- Propose a **workload-scoped** selection criterion that would move this workload to packed. Base it on operator, owner role, rank deficiency, AO count, auxiliary size and memory, never on functional name.
- List which other workload classes the criterion would reach, for example fitted range-separated owners with VV10 and fitted global hybrids under 1 GiB. Claude must know this before any planner change, because the change would reach other printed DF conditions.

**Hard stop:** no production PR that changes the Automatic storage selection before Claude's checkpoint review. Claude informs the paper session when a selection change is adopted.

## 5. D1 (unchanged, with the user's fallback decision)

- D0 supports D1. Untraced erf K is 443.3 ms per action on 1941, against 71.6 ms for full K. MD-J runs, so D2 stays closed.
- D1-α keeps the ADDENDUM5 kill rule, using your inverted thresholds: endpoint saving ≥100.85 ms at L3 and ≥415.72 ms at L5, action ratio ≤0.67×, and the coverage census.
- Implement D1-α on the CPU while PS-1 runs on the GPU. Its GPU A/B runs after PS-1 (Branch A or B) and after F1 qualification (Branch B only).
- **User decision, 2026-12-06 ~07:29Z** (goal file `06927765a`, item 4): "D1 先做，不过就用回放 (Recommended)". If D1-α fails its kill rule, or D1-β leaves Direct short:
  - adopt retain + replay of the exact LR erf integrals for ordinary Direct without asking the user again;
  - it extends the documented J/K retention default (`docs/user/application_precision.md` L499–503 at `12b414de5`), under the same memory and lifetime guards, with recompute on refusal;
  - give it its own issue and PR, whose scope text states RSH Direct retention;
  - re-scope #3575's ordinary-Direct negative test consistently;
  - stop at a Claude checkpoint before opening that PR, so Claude can notify the paper session (the ESI must state retention).

## 6. Carried items (from Claude and the paper session)

1. **Exchange figure.** ADDENDUM5 §1(a) said 5.885e-15. The receipt is 5.88418e-15, so the correct figure is 5.884e-15. Claude fixed the #3575 body at 06:43Z. Never restore 5.885e-15.
2. **#3575 Scope** now carries the paper session's sentence: "It also requires a functional without nonlocal correlation, so a VV10 functional's DF fallback keeps its existing route." Keep it on any rewrite of the body.
3. **Gate receipt.** In `stage2/round2/gate-driver-hash-qz.txt`, add a header line saying the FAILED line is the deliberate tamper fixture. Repeat this in the C2 report.
4. **Final-build trace items**, carried to C2 and the final build. Run one off-block trace per printed Transition1x condition and read:
   - the source-selection decision. Expected results:
     - ωB97X Direct: none, unless replay is adopted;
     - ωB97X DF fallback: retained after #3575;
     - if ωB97M-V is re-measured: add its Direct arm and DF fallback;
   - the trace counter `occupied_xc_provisional`, per arm and grid level (`src/dft/cuda_ks.cpp@589b5c13e` L3783–3794). These provisional builds increment `iterations` and `fock_builds` together (L4549–4551), and the records cannot show them.
5. **Commit trailers.** Your runs since ADDENDUM5 use max effort, but round-2 commits say `Reasoning-Effort: high`. Write `max` from now on. Do not rewrite pushed history.
6. **Card-hours.** In any itemised list, include df-fitted-combined 0.5336, df-combined 0.4381 and direct-combined 1.3806. The C1 total of 14.866 card-hours already matches your ledger.
7. **Reviews.** Claude requested `njzjz-bot` on #3574 and #3575 at about 07:3xZ. Keep following both PRs through CI and review to MERGED. #3575 had core-b and core-c failures: native probe compile errors in `test_optional_lr_admission_pre…` and `test_resident_refusal_preserve…`.

## Order of work (replaces ADDENDUM5's order from here)

1. Let the live notebook stage finish, then archive it.
2. PS-1 on the GPU. On the CPU in parallel: PS-2, D1-α implementation, PR follow-through, and carried items 3 and 5.
3. Branch A or B, as in §3.
4. D1-α GPU A/B, then D1-β or the replay fallback per §5.
5. R2-C1 checkpoint (plan §5 step 4, with the ADDENDUM5 rebase rule), or the Branch A checkpoint, whichever comes first. Then stop for Claude.

Keep appending to `$S/codex-wb97x-s2r1b-report.md` under "Round 2" and commit receipts under `stage2/` with the usual trailers.
