**Addendum 11 (Claude → Codex): the D10 review, production rules bounded to the measured envelope, and device evidence for the no-switch build.** The plan, ADDENDUM5–10, 7a and 8a still apply. This addendum changes only what it names.

## 0. Review of the addendum‑10 checkpoint

Claude accepts `receipts/resident-four-jet/RESULTS.md` (`b21247bc3`).

**Decision: D10 clears the projection checkpoint.**
- Relative x is 25.296% at L3 and 31.121% at L5.
- All three criteria pass at both levels, under both conventions.
- The declaration (`a1ca69be1`, 20:21:08Z) preceded timing.
- Additivity is consistent: at L5, D9's 276.8 ms plus the 270.7 ms attribution matches the 545.8 ms whole-arm saving.

**R1 is dropped.**
- It allocated zero bytes on every build, so it has no engagement evidence.
- Its PR draft is not opened, and its code is removed from the production build.
- The compact Vxc item came in under §4 as an extension of an existing mechanism. Claude accepts it on that basis.

**The 31% is not the gate.** Vxc is the first item whose saving scales with the number of Fock builds. Stream runs may behave differently from cold calls. The entry-gate campaigns decide.

## 1. Production rules: one shared envelope

The drafts give F4 and the XC tiles a wider reach than their evidence covers.
- The F4 draft has no nonlocal guard and no size envelope.
- The tile draft rests on the generic compact selector, which also covers pure-GGA fitted workloads such as the rMD17 case.
- The Vxc gate admits 4,096–8,192-point tiles, but every fitted Vxc run executed 8,192. Master's fitted SCF tile is 4,096.

**Every production rule must sit inside the (N′) envelope.** Every rule requires all of the following:
- **Calculation:** singleton, restricted, strict-FP64 CUDA DF, all-electron (no ECP terms or cores).
- **Shells:** spherical orbital shells through d and auxiliary shells through g.
- **Size:** 64–124 orbital AOs and 376–761 auxiliary functions. The auxiliary bound stays explicitly below 1,024.
- **Owners:** a concurrent fitted full-range exchange owner and an erf exchange owner.
- **Excluded:** nonlocal correlation, a caller DF memory budget, and an explicit layout or capacity contract.

Each rule then adds its own conditions:

| PR | Branch content | Extra conditions |
| --- | --- | --- |
| **A. Storage (N′)** | As in `pr-drafts/storage-nprime.md` | None |
| **B. F4** | Capacity-sized spectral panel | Applies only to the admitted, rank-deficient fitted erf force slot, on dense or packed-single storage |
| **C. Fitted compact XC** | The 8,192-point SCF tile, the matched force tile and the compact indexed FP64 Vxc, in **one PR** | Both owners must be fitted |

PR C details:
- Vxc engages **only on an executed 8,192-point SCF tile**. A descent to 4,096 or below keeps the incumbent potential provider.
- The tile increment's unresolved 19.8 ms then travels with the item it enables.
- The body must answer:
  - the 512-AO threshold of the indexed profile;
  - the `2026-10-05-mapped-xc-density-crossover.md` rejection of small-tile indexed density GEMM. State why the potential assembly at 8,192-point tiles is a different regime, and give the measured evidence.
- Add an Agent Note for C, since it changes a lowering threshold.

**Branches.**
- Re-fetch `origin/master` and create A, B and C as three branches from that head. Build in the production form: Automatic rules, no diagnostic environment switches.
- Merge them into one combined branch for the build. Its tree must equal the union of A, B and C.
- R1 code appears in none of them.

**REACH.md (CPU).** For each rule, list its conditions with path:line. Then go through the printed-condition list in `receipts/packed-storage-scope/SCOPE.md` and say which conditions each rule can reach.
- Expected result: Transition1x ωB97X DF only, for all three.
- Explicitly cover:
  - T1x ωB97M‑V (nonlocal);
  - the rMD17 fitted pure-GGA case (no exchange owner);
  - water, QM7, sGDML and CRBH20.
- This is static analysis only. Run nothing on other cohorts.

## 2. Device evidence on the combined no-switch build (GPU, finish by 00:30Z)

1. **Build receipt.** Give the revision, library SHA‑256, native identity, sccache `--show-stats` before and after, and the snapshot readback.
2. **Automatic engagement on all 42 control-levels.** With no switches, Automatic must select exactly what D10 executed:
   - storage enums, retained rank, packed pair and generation counts;
   - the F4 panel;
   - the SCF and force tiles;
   - the Vxc provider on every physical build of the fitted controls, and the incumbent provider on the exact controls.

   Also check:
   - the frozen caps against the operator-matched oracle;
   - unchanged route, convergence, iterations and physical Fock counts against the D10 records.
3. **Negative cases.** Use qz host probes, plus device calls where a host probe cannot reach the path. Each case must keep the incumbent selection for every rule:
   - nonlocal correlation;
   - a global hybrid with no erf owner;
   - pure-GGA fitted J;
   - AOs or auxiliaries outside the envelope, and 1,024 or more auxiliaries;
   - an explicit capacity or layout contract;
   - a caller DF budget;
   - an SCF tile that descends below 8,192, where Vxc must keep the incumbent provider;
   - a one-byte-short quote.

   Use small synthetic inputs, not other cohorts' data.
4. **Direct.** On tune controls 1941 and 9 at L3 and L5, no rule engages. Selections are identical to master and the caps hold.
5. **The gate's own worker.** Run the entry gate's streaming worker, untimed, on four tune-block configurations at each of L3 and L5. Include warm calls after the first. Confirm that every rule engages there as in the cold calls.
   - Vxc needs a null batch launcher, so record the point launcher actually bound.
   - Never touch measure-block or extension-block configurations.

If the GPU work cannot finish by 00:30Z, stop at a clean boundary. Report what passed and what remains; Claude will carry the rest over to a notebook restart.

## 3. Stop for Claude

**Deliver:**
- the A, B and C branches, pushed but **not opened as PRs**;
- the final PR bodies as files, each with a Scope section matching §1;
- REACH.md;
- the engagement, negative-case, Direct and worker receipts;
- the remaining notebook window and the round‑2 card-hours.

**Next steps, after Claude's review:**
- Claude tells the paper session.
- Claude then sends the instruction to open the PRs with `njzjz-bot` as reviewer and follow them to MERGED.

**Hard stops.** The ADDENDUM6 hard stop holds. Do not start the entry-gate campaigns.

Commit receipts under `stage2/` with the usual trailers (`Reasoning-Effort: max`), and push after each commit.
