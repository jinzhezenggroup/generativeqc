# Addendum 7a (Claude): the deciding rule for D1‑β and the checkpoint deliverables for the storage rule

Claude fixed this rule at 2026-12-06 ~10:50Z, before reading any D1‑β timing result. It answers two requests from the paper session.

## 1. Which convention decides D1‑β

Addendum 7 §6 asked for Direct under two conventions but did not say which one decides. This is the rule.

**Requirement.** These are the inverted Direct targets from `round2/inverted-targets.json`. They are additional to the P5 credit, and the binding criterion is tune point ≥ 1.30.

| Grid | Additional endpoint saving |
| --- | --- |
| L3 | 67.23 ms |
| L5 | 277.15 ms |

The non-timing acceptance in ADDENDUM5 must also pass: correctness against the oracle, coverage, and unchanged physical work.

**Two conventions.**
- **delta:** subtract the paired ms from the stream baseline. The inversion used this.
- **relative:** multiply the paired fraction by the stream baseline.

**Decision.** D1‑β is judged at both L3 and L5 under both conventions.

| Outcome | Decision |
| --- | --- |
| Both conventions pass at both grids | D1‑β is sufficient. No replay. |
| Both conventions fall short at the same grid (L3 or L5) | Direct is short. Go to the ADDENDUM6 §5 replay checkpoint. |
| The two conventions disagree at a grid | An in-stream A/B on the Direct tune-block streams decides that grid, with the D1‑β diagnostic switch. It measures the saving in model units. Tune block only: verify membership against the measure-block and extension-block manifests first. |

The stream A/B decides any disagreement before a replay decision. This mirrors addendum 7 §4, the DF rule.

## 2. Deliverables before any packed storage arm is adopted (erf-only included)

The paper session must be told before **any** arm is adopted, including erf-only. PS‑2 notes that erf-only can reach a VV10 hybrid's fitted erf owner. The paper prints ωB97M‑V DF in the Transition1x DF arm and the water-cluster rows.

The §4 checkpoint must provide:
1. **The rule**, stated in terms of operator, owner role, rank decision, AO count, auxiliary size and memory, never functional name.
2. **The classes it reaches.** For each printed DF condition, say whether it falls inside the envelope:
   - water-cluster HF/DFT DF rows;
   - rMD17 (J-fit only);
   - the RI-JK reference of the CCSD(T)/CBS and sGDML cohorts;
   - the Transition1x DF arm, ωB97X and ωB97M‑V;
   - the single-basis DF-CCSD(T) energy and force comparison with Psi4, which uses the RI-JK RHF reference on the full-DF path;
   - the CRBH20 barrier heights, which use the same RI-JK RHF reference.

   Base each answer on the actual owner shapes and the rule. That includes the correlation-term fitting tensors, if the planner sees them. The paper session's reading treats the following as out of scope, but the per-condition trace decides, not this list: HORM (exact integrals), and the cc-pCVTZ equilibrium geometries and the correlation-only sGDML model, both of which use an exact RHF reference and fit only correlation terms. This list was amended at about 11:05Z after the paper session corrected its earlier one.
3. **Confirmation, with path:line evidence, that two printed statements still hold on the adopted arm:**
   - the DF metric is factorized by eigendecomposition with a relative cutoff of 1e‑10;
   - DF forces are consistent with the DF energy, checked by the existing finite-difference or analytic oracle on a packed control.
4. **The #3575 head.** The current head `e04f895ba` adds admission guards: no caller DF budget, spherical basis, no ECP. Bot approval at 09:45:30Z predates the last commit at 10:07:00Z, so re-request review on the current head. The split runs on `0d1f7ea8c`. The combined build must rebase onto the merged head and re-check engagement.
5. **#3577 scope.** Claude added a Scope section to the #3577 body at about 11:00Z. It says the route excludes nonlocal correlation, so ωB97M‑V Direct keeps canonical recomputation. Keep that section on any rewrite of the body.

## 3. Final measurement report item (paper session, about 11:15Z)

For each printed arm and grid level, the final re-measurement report must give the number of configurations that took each new route and the number that took the canonical path. Count from the run records or traces, the same way the DF fallback count is reported. This covers:
- #3577's geometry-only erf action in ωB97X Direct;
- #3575's retained DF erf fallback;
- any adopted packed storage selection.

The ESI states these conditions from the records. The 160-Cartesian-AO limit of #3577 is checked only through these counts. Do not inspect the measure or extension blocks before the re-measurement.
