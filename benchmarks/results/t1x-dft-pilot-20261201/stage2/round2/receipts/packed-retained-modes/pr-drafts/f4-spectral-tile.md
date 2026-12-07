# perf(cuda-df): size the compact packed erf force panel from capacity

## Complete-call evidence

Cold, untraced complete energy-and-force calls on packed-single H100
controls outside the evaluation cohorts (off-block) compared the tile
and Vxc change on top of storage selection, `112707e0f` (AC), with
the force panel change on top of AC, `3e8dc193c` (ACB). Both were built
on master `a0db0526f`. The panel saved a mean 38.362 ms at L3
and 38.449 ms at L5 across paired medians. The mean repeat spreads were
31.402 and 20.472 ms. Five and six of eight fitted controls exceeded
their own spread, respectively. Energies matched in every timed pair.
The largest force-component difference was 1.563194e-13 Eh/Bohr.
The independent oracle maxima were 6.239731e-9 Eh and 4.796854e-6
Eh/Bohr. The stationary route and physical Fock counts stayed the same.

Earlier packed timing saved 34.147 and 35.030 ms on `de081a8dd`,
based on `562716ab8` with #3575, before
#3577 and #3579. Seven of eight controls exceeded repeat spread at each
level. The dense runs supply supplementary layout evidence and resolved
a gain on three and two of eight controls, respectively. #3579 changed
the fitted erf force kernel through bounded shell screening and the
Hermite metric derivative. That historical timing predates the change.
The earlier combined build `2dd4c24db` verified panel selection and
oracle accuracy. The source-matched timing above includes #3579.

Use a larger auxiliary panel in the occupied spectral force response
when the existing force workspace can hold it. The contraction
continues to differentiate the original retained auxiliary subspace.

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

The final H100 build used a 376-column panel on one fitted control and
512 columns on seven at each grid. Its AC parent used 64 columns
throughout. The separate forced-dense check on `2dd4c24db` recorded the
64-column panel with no compact-panel admission. A host test checks
the upstream streamed promotion path separately.

## Tests

- `tests/python/test_df_response_tile_budget.py` adds an executable
  case backed by `tests/native/compact_erf_panel_probe.cpp`. It exercises
  selection on the A-selected owner, the incumbent for dense, independently
  promoted, full-range and exact slots, the workspace bound, ledger and
  allocation retry, and the executed-panel result field.
- The existing response-capacity and numerical tests keep their coverage.
  The inherited optional-LR refusal probe uses the singleton and packing
  fixture from A.
- At `3e8dc193c`, pre-commit passed on all changed files and the affected
  qz CPU suite passed 152 tests. The suite skipped 48 CUDA-device cases.

## Refs

#3520, #3575, #3579

Compact paired-owner storage A is `0207d7211` in the qualification chain.
<!-- Insert the merged compact paired-owner storage PR (A) here before opening. -->

🤖 Generated with [Claude Code](https://claude.com/claude-code)
