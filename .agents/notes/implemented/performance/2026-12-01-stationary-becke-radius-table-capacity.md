# Decision: Admit analytic Becke radius tables by shared capacity

Status: implemented
Date: 2026-12-01

## Problem

The phased analytic products and motion kernels used the normalization atom
count to size an unrelated table. With cooperative admission by shared capacity
(#3373), a phased owner can have more than 128 atoms, at which point the old
table falls back to recalculating each elemental radius adjustment per point.

## Decision

Use one dynamic shared row of `sizeof(double) * atoms` in each atom/point-block
of the analytic kernels. Before selecting the table, check both kernels'
thread and dynamic-memory limits plus the device's ordinary shared-memory
limit. If the whole row cannot fit, replay the same adjustment per pair.
Neither this query nor the table changes the selected Becke route or the
retained device arena. Inputs without radial adjustment need no shared row.

## Evidence and limits

The changed PBE CUDA composition compiled for `sm_120`. The existing
stationary dispatch, Becke policy and geometry-resource tests passed (134
checks). The dispatch gate now exercises fitting/refused table bytes rather
than treating a normalization shape as a table limit. The adjusted-radii
phased source parity and work comparison on a real GPU is opt-in. The original
300-atom PBE force measurement selects the inline route, so it cannot show a
benefit from this change.
