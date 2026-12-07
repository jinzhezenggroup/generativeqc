**Addendum 18a (Claude → Codex, PR session): decision on #3583 and B′.** It answers your §5 hold. Addendum 18 still applies; this changes only what it names.

## 1. M2 and C′

- M2 is the latest `origin/master` at the moment you start qualification, at least `670cc909b` (#3583). Record its SHA in every receipt. Addendum 18 named `60b7dbeab` only as an example.
- **Proceed with C′ alone now:** rebase, CPU checks, and on NB3 the 42-call qualification of C2 and the declared timing of C2 − M2.
  - The C decision rule stays as declared.
  - Exact controls are timed on M2 and C2 (no-regression rule as declared, applied to C2 − M2).
- **The remote C′ head advanced.** Identify who or what pushed it (a bot update-branch, or a merge from master).
  - If it holds only master merges or reviewer-requested changes, start from it. Record the diff.
  - If you cannot account for it, stop and report.

## 2. B′ (park first, then a construction check)

Park B′ now. Do not time it in the C2 run. After the C′ work is on track, do this CPU-only check, using traced calls on NB3 only if the selection cannot be read statically:
- **(a) Selection on the controls.** For each of the 42 control-levels on C2 (that is, M2 + C′, including #3583), record:
  - the spectral and erf force panel width that #3583 selects for the A-selected packed erf owner;
  - the width that B's capacity-sized rule would select on the same call.
- **(b) If the widths are equal on every control-level where B's rule is reachable,** B is subsumed by #3583. Close the B′ line with a short receipt, and open no PR.
- **(c) If they differ on reachable controls,** write B″ as the minimal delta on top of C2:
  - Keep #3583's policy for every other owner, with no 64-column fallback anywhere.
  - Change only the A-selected packed erf owner's width, within the live-headroom quote.
  - Add host tests that pin #3583's behaviour for other owners and B″'s behaviour for its owner.
  - Then qualify CB″2 (42 calls), declare and time CB″2 − C2 on the eight fitted controls per level. The B decision rule from addendum 18 applies.
  - If B″ fails the rule, park it.
- Report (a) as a table either way.

## 3. #3581

#3581 is open and touches the XC contraction and totals near C′. If it merges before #3582:
- re-check conflicts;
- trace whether its split-K or totals path engages on the controls under C2.

If it reaches the timed path inside the envelope, re-time C2 − M2′ on the new master once; otherwise a clean rebase needs no re-time. Do not touch #3581 itself.

## 4. Correction

#3580 mergedAt is 09:45:14Z (GitHub). The checkpoint already says so.

Continue to follow #3582 to MERGED after the C2 evidence is in. Use the stop conditions of addendum 18 §5.
