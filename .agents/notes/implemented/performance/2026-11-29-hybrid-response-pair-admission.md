# Decision: Admit hybrid Direct response rows by their actual work and layout

Status: implemented
Date: 2026-11-29

The optional exchange row lease originally stopped at 96 public AOs, even
when the exact canonical source was complete and the byte and product budgets
covered the rows. This is independent of whether the enclosing Hessian/grid
owner admits the molecule. The row builder uses one CUDA `grid.y` entry per
lower-triangle AO pair, so enforce that launch bound rather than a molecular
dimension cutoff. Keep the full-range and unscreened source requirements,
checked arithmetic, aggregate byte and product limits, and canonical replay
when the lease cannot be retained.

The 104-AO Slurm RTX 5090 regression reproduces refusal with the old predicate.
With the new admission both raw J and raw K match independent libcint for a
nonsymmetric density at the existing `3e-13` absolute and relative gates. Short
byte and product budgets leave the canonical allocation untouched. The other
three existing pair cases pass. This tests the response action, not complete
Hessian profitability; outer grid, response, and dense solver budgets are
unchanged. See [the original pair schedule](2026-11-24-direct-hessian-scaling-cliffs.md).
