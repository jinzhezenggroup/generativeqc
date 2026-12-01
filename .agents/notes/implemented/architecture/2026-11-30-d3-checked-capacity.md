# Decision: Admit production D3 by checked capacity

Status: implemented
Date: 2026-11-30

The 4,096-atom constant rejected a single item even when its linear workspace
fit comfortably. Keep the old ragged workspace and publication contract
([previous decision](2026-09-19-d3-ragged-workspace.md)), but enforce the actual
limits: three Cartesian components per atom in the uint32 replay descriptor,
uint32 ragged offsets, `size_t` byte extents and the caller's numeric lease.
KS retains distinct owners so its aggregate inventory is checked separately,
including the equal-share budget product. Host Hessian columns still check
both their allocated pair storage and semantic work budgets.

The prior constant was not a cut-off or a prediction of evaluation work. No
cut-off, traversal, numerical approximation, or scientific size dependence
is changed. Large unscreened pair/ATM evaluations can still be expensive.
