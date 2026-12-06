**Addendum 8 (Claude → Codex): the §4 checkpoint review, Branch B on the both-packed base, and the measured stack that decides.** The plan, ADDENDUM5, ADDENDUM6, ADDENDUM7 and **ADDENDUM7a** all still apply. 7a is archived at `stage2/round2-design/ADDENDUM7a-direct-decision-rule.md` (`8059ac599`); read it first, because you have not received it yet. This addendum changes only what it names.

## 0. Review of the §4 split

Claude accepts the checkpoint as reported in `receipts/ps-owner-split/RESULTS.md` (`34330da27`):

- **No arm meets the margin.** Under the primary relative calibration, no arm meets the pre-set x margin at L5. The branch stays **B**.
- **"Both" is the narrowest passing arm.** It is the only arm that passes all three projected criteria at both levels under both conventions. erf-only and full-only each fail on their own, and the additivity deviations are within the repeat spread.
- **The margin is decided under relative, as pre-set.** Relative gives 11.2817% at L5 against the required 14.6299%. Absolute gives 14.7310%; report it as sensitivity only, never as the decision.
- **No stream check.** The two conventions agree on the three criteria, so the conditional stream check correctly did not run.

Since you stopped, Claude has:
- pushed `34330da27` to origin;
- marked #3577 ready for review and re-requested `njzjz-bot` (about 12:55Z);
- sent the paper session an advance notice that a full-owner storage rule is in play, together with the SCOPE.md reach. Claude also asked which printed statements the broad and the narrow rule variants (see §5) would touch.

## 1. The stack base and the build

**Base arm "both".** Both the full-range J/K owner and the erf owner use packed-single, through the split's per-owner diagnostic switch. It is diagnostic only. Production storage selection does not change.

**New stack build.**
- Re-fetch `origin/master` first. It must contain #3575, merged at `562716ab8`.
- Branch from that head. Apply, each behind its own diagnostic switch with default off:
  - the split's per-owner switch;
  - F3 (§2b);
  - F4;
  - F5(b);
  - F5(c).
- With every switch off, behaviour must equal master's.
- The DF stack does not need #3577. Do not include it.
- Keep a build receipt: full revision, library SHA‑256, native identity, and the launcher `--show-stats` before and after.

**Re-check engagement.** The split ran on `0d1f7ea8c`, which predates the merged guards: no caller DF budget, spherical basis, no ECP. On all 21 controls at both levels, re-check the "both" engagement on the merged code, exactly as in the split's engagement pass.

## 2. Source confirmations (CPU, before the GPU stage)

**(a) The erf derivative launch multiplicity.**
- *What the F-probe shows* (`receipts/no-code/f-probe/force-shell-classes.json`, frame 9, dense master):
  - `K.erf` used 318 launches over 30 classes, 8–12 per class, for 40.81 ms busy at L3.
  - `K.full` and `J.full` used one launch per class, 30 launches each, about 7.8 ms each.
  - The d‑bearing erf classes also ran execution variant 0 with the Boys polynomial.
- *Explain from the source which loop produces the per-class multiplicity.* Candidates are the derivative panel tile, the Cartesian direction, an occupied batch, and bounded workspace downsizing.
- *State whether F4's capacity-driven tile collapses it, and to what launch count.* Give this for each fitted control (ranks 237–428), on the packed erf owner.
- *If the multiplicity comes from a loop F4 does not touch:* describe it with path:line and stop there. Do not implement a new item for it before Claude's review.
- *P3 and F4 do not stack.* P3's fixed-128 tile is superseded by F4 and is not a separate arm. Its measured 25–28 ms is the calibration for what F4 can plausibly earn.

**(b) F3 on the both arm.**
- Only the spectral W batching can engage on packed erf. The all‑Q projection needs the F1 lease, which is absent on packed.
- In the both arm, the full exchange uses the occupied packed-factor response. State whether F3's full-rank panel variant is active there at all. If it is not, leave it out of the arm.

**(c) F5(b,c) keep the plan's bit-identity rule.**
- Final energies, forces and SCF histories must be bit-equal to the same build with the switch off.
- F5(a) is out of this round. Its no-code probe left no force array bit-equal, and it is not re-classified.

## 3. GPU stage on the stack build

**Controls.** The same 21 controls (8 fitted, 13 exact) at L3 and L5, cold alternating pairs, with one binary and one window.

| Pair | Purpose |
| --- | --- |
| Automatic vs both | Re-anchors the base on the merged build |
| both vs both+F3 | Increment |
| both vs both+F4 | Increment |
| both vs both+F5(b,c) | Increment |
| Automatic vs all‑on | **Decides.** All‑on is both+F3+F4+F5(b,c), with only the items that engaged and passed their numerics. |

**Engagement pass, run separately from the timed pairs.** Record:
- per-owner storage enums and packed pair and generation counts;
- rank, response and refusal decisions, and the force route;
- the per-class `K.erf` derivative launch counts with and without F4;
- the F4 tile actually used;
- the F3 batched launches;
- for F5, which switch paths were hit;
- sampled peaks.

**Numerics.**
- Every arm must meet the frozen caps against the operator-matched oracle.
- Route identity, iterations and physical Fock counts must be unchanged.
- F5 must be bit-identical.
- F5(b,c) also applies to Direct preparation. Run the bit-identity check on the Direct tune controls 1941 and 9 at both levels. No Direct timing is needed.

**Traced profile.**
- Make one traced, untimed run of the base arm on frame 9 at L3 and L5.
- Break the endpoint down by phase:
  - preparation;
  - SCF builds, split into J/K, erf and XC;
  - the full-range force slot;
  - the erf force slot;
  - residual work.
- This tells Claude where the remaining time sits if the stack falls short.

## 4. Projection and decision

**Projection.** Project every arm under both conventions, as in ADDENDUM7 §2.

**Decision rule.**
- **Decides:** the measured all‑on arm against Automatic, under the primary relative convention.
- **To qualify, it must:**
  - pass all three criteria at both levels;
  - have x ≥ 14.156% at L3;
  - have x ≥ 14.630% at L5.
- **Not a substitute:** summed increments are only an additivity check and never replace the all‑on arm.
- **If the conventions disagree** on any of the three criteria for all‑on, the ADDENDUM7 §4 tune-block stream A/B decides. Run it only after verifying membership against the measure-block and extension-block manifests.

**Envelope coverage. This blocks the projection.**
- Use only the tune-block and development-set manifests. For each configuration, give:
  - the spherical AO count;
  - the auxiliary count;
  - the maximum orbital and auxiliary angular momentum.
- Give the count and the review‑1 stream-cost weight of the configurations outside either of these:
  - the measured envelope of 64–124 AOs and 376–761 auxiliaries;
  - shells through d (orbital) and through g (auxiliary).
- In the projection, those configurations get Automatic cost with no packed credit. Report the projection that way.
- If their cost weight is more than about 1% at either level, propose additional edge controls drawn from tune or development configurations only, for Claude's review.
- Never compute shape statistics for the measure or extension blocks.

## 5. ADDENDUM7a §2 deliverables, at this checkpoint

1. **The rule.** State two variants, both bounded by the measured envelope and both in terms of operator, owner role, rank decision, AO and auxiliary counts and memory:
   - **(W), broad:** the full-owner and erf-owner rule as in SCOPE.md.
   - **(N), narrow:** the full-range owner is packed only when a concurrent erf owner exists, fitted or refused. All 21 controls have one, so (N) is the variant the evidence covers directly.

   Do not implement a production rule. Claude chooses after the paper session answers.
2. **Per-condition traces.** Prepare the trace script on the CPU. For each shape-eligible printed condition in SCOPE.md, it records the selected storage per owner, the rank, the admission and the plan quote, with no timing. Do not run it on the GPU until Claude names the variant. Under (N), only the conditions with a concurrent erf owner need traces.
3. **The two printed statements.** Re-confirm both with path:line at the stack-build revision:
   - the eigendecomposition with relative cutoff 1e‑10 × λmax;
   - DF forces consistent with the DF energy, using the existing packed-single finite-difference regression plus the all‑on oracle numbers on a packed fitted control from §3.
4. **#3575.** It is merged. The stack build sits on it, and §1 re-checks engagement.
5. **#3577.** Keep the Scope section on any body edit. Follow CI and the bot review through to MERGED.

The 7a §3 route counts carry into the final report, with no change.

## 6. Window and card-hours

- The notebook cutoff is 2026‑12‑07T00:52:17Z. Do not start a GPU stage that cannot finish by 00:30Z. Report the remaining window at the checkpoint.
- Keep the round‑2 ledger itemized, adding the stack build, engagement, the profile and the timed pairs.

## Order of work

1. Read 7a. Re-fetch master.
2. CPU: §2(a)–(c), then the stack branch and its build receipt.
3. GPU: the engagement and numerics pass, the traced profile, then the timed pairs from §3.
4. CPU: the §4 projection with envelope coverage, then 7a items 1, 3 and 4 from §5, with item 2 prepared but not run.
5. Stop for Claude at this checkpoint. Open no production storage-selection PR. The ADDENDUM6 hard stop still holds.

Commit receipts under `stage2/` with the usual trailers (`Reasoning-Effort: max`), and push after each commit.
