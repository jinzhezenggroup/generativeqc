# perf(cuda-df): size the compact packed erf force panel from capacity

Use a larger auxiliary panel in the occupied spectral force response
when the existing force workspace can hold it. The contraction
continues to differentiate the original retained auxiliary subspace.

## Complete-call evidence

On packed-single H100 controls, alternating complete energy-and-force
calls saved mean paired 34.147 ms and 35.030 ms at the two grid levels.
Seven of eight fitted controls at each level exceeded their own repeat
spread. The stationary route, physical work counts and independent
energy and force comparisons passed. The dense runs are supplementary
layout evidence. They resolved a gain in three and two of eight controls,
respectively.

The packed timing comes from `receipts/both-packed-stack/` on
`de081a8dd`, based on `562716ab8` with #3575, before #3577 and #3579.
#3579 changed the fitted erf force kernel through bounded shell screening
and the Hermite metric derivative. The panel timing predates that change.
The rebased combined build `2dd4c24db` verified panel selection and
independent oracle accuracy only.

## Scope

The rule stacks on the compact paired-owner storage policy. It applies
to singleton, restricted, strict-FP64 CUDA DF with all-electron
spherical orbital shells through d and auxiliary shells through g,
64–124 orbital AOs and 376–761 auxiliary functions. The auxiliary
limit is explicitly below 1,024. A concurrent fitted full-range
exchange owner is required. Only the admitted rank-deficient erf
slot selected by that policy as packed-single can use the larger panel.

Dense storage, independent streamed promotions and exact corrections
keep the incumbent panel or response route. Explicit layout or capacity
contracts, caller DF budgets, nonlocal correlation, Direct, unrestricted
and out-of-envelope calls keep their existing selection. The existing
force workspace quote, panel limit and allocation retry remain in force.
The metric eigensolve, relative 1e-10 cutoff and DF energy derivative
remain unchanged.

#3579 reduces the stored height of the fitted packed erf value.
The force still uses the full-space response of the same retained
subspace. The panel is bounded from that response workspace.

## Validation

The rebased Automatic H100 build used 376- or 512-column panels for the
admitted packed erf controls and passed the independent energy and force
checks. On a forced-dense fitted control, the device trace recorded the
incumbent 64-column panel and no compact-panel admission. A host test
also checks that upstream streamed promotion alone does not enable B.

## Tests

- `tests/python/test_df_response_tile_budget.py` adds an executable
  case backed by `tests/native/compact_erf_panel_probe.cpp`. It exercises
  selection on the A-selected owner, the incumbent for dense, independently
  promoted, full-range and exact slots, the workspace bound, ledger and
  allocation retry, and the executed-panel result field.
- The existing response-capacity and numerical tests keep their coverage.
  The inherited optional-LR refusal probe uses the singleton and packing
  fixture from A.
  The qz pre-commit and pytest commands and results are in
  `receipts/pr-tests/B/`.

## Refs

#3520, #3575, #3579

<!-- Insert the merged compact paired-owner storage PR (A) here before opening. -->

🤖 Generated with [Claude Code](https://claude.com/claude-code)
