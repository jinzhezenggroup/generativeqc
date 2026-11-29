# Decision: Price canonical CUDA r²SCAN+rVV10 forces by native capacity

Status: implemented
Date: 2026-11-29

## Problem

The prepared r²SCAN+rVV10 force consumer already supports all-electron
FP64 Direct and DF-J on CUDA. The batch planner still rejected the force
request rather than composing the existing provider receipts.

## Decision

Admit the canonical r²SCAN+rVV10 force request only with a stationary
capacity receipt for every item. Query the receipt with the selected
provider descriptor and compose it with the corresponding Direct or DF-J
Fock envelope. Preserve the cached and minimum stationary workspace tiers
and price distinct XC and rVV10 grids from their actual ragged dimensions.

Do not reuse the ωB97M-V radial exchange receipt for DF-J or report the
generic staged-force bound as a fallback. A missing native receipt leaves
the whole request unqualified. This cutover changes resource admission,
not the force equations or the set of native force providers.

## References

- #2227 (R2), #3210 (native force owner), #3213 (fitted ωB97M-V budgeting).
