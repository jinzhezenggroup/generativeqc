# Select packed DF storage for compact fitted range-separated RKS

Keep the full-range J/K tensors and the admitted erf tensor in the existing
packed-single layout when a checked owner group can carry it through SCF and
stationary forces. The prepared owners retain their layout and radial route
for replay. Metric factorization, the relative cutoff and the response
decision remain the same. An erf response refusal keeps the packed primary
owner and the existing exact correction.

## Scope

The rule covers singleton restricted strict-FP64 CUDA DF with all-electron
spherical orbitals through d and auxiliaries through g, 64–124 orbital AOs
and 376–761 auxiliary functions. The explicit upper auxiliary bound is
below 1,024. The full-range owner requires a concurrent erf exchange
owner and a full-rank fit. The erf owner requires an admitted,
rank-deficient response. Automatic must otherwise keep a dense tensor.
The combined value-and-force quote covers both owners and their final
occupied projection. Capacity refusal preserves the incumbent plan.

Standalone RI-JK and global-hybrid fits, nonlocal correlation, direct
integrals, unrestricted and fleet calls, and explicit layout or capacity
contracts keep their existing selection. Shapes outside the envelope use
the incumbent planner. The eigendecomposition uses the existing
relative cutoff of 1e-10 × λmax.

## Validation

Compare both radial owners, retained rank, packed pair and generation
counts, refused-owner behavior and the stationary route. Cover the shell
and size boundaries, explicit capacity and a one-byte-short group quote
in the host probe. The packed-single centered-displacement regression
in `test_range_separated_df.py` covers consistency with the fitted energy.
Off-block H100 checks preserve physical work and pass independent energy
and force comparisons on fitted and exact-correction controls.

## Refs

#3520, #3575

🤖 Generated with [Claude Code](https://claude.com/claude-code)
