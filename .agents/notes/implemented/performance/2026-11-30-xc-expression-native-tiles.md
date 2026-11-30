# Decision: Tile standalone custom XC batches at the native ABI boundary

Status: implemented
Date: 2026-11-30

## Problem

The standalone custom XC evaluator refused an entire input above 65,536 points,
even though each point and its derivative rows are independent. Callers had to
slice the grid and assemble outputs themselves.

## Decision

Keep the native limit as a tile size, not as public request admission. The
Python runtime snapshots each two-row input slice and reuses one packed output
tile; smaller requests still fill the final scratch directly. Publish a single
immutable result only after every tile succeeds. A later input or arithmetic
failure discards all pending rows, including successful earlier tiles.

Removing the bound inside the compiled artifact would change artifact identity
and remove an existing ABI check without helping returned-result storage. A
streaming result would be a different public contract. The assembled result and
detached publication necessarily scale with the number of requested points;
per-tile FP64 staging remains bounded. Graph, coefficient and source budgets,
floating-point operations, SCF admission and compiler artifacts are unchanged.

## Evidence

In a local CPU check against the same compiled polynomial artifact, the old
runtime refused 1,048,595 noncontiguous two-spin points. The new runtime executed
17 tiles and returned all six rows; the maximum absolute error from independent
analytic polynomial values and derivatives was 4.45e-16. A NaN and a finite
value causing polynomial overflow, each in the last tile, raised without
altering a previously published result. The existing ABI-boundary test now
crosses the tile boundary by one point; the old oversized-rejection parameter
was removed. The million-point check is not part of default CI.

This supersedes the per-request batch bound of
[the standalone native XC design](../architecture/2026-10-20-xc-user-expression-native-point.md).
