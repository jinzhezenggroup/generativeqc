# Size the CUDA fitted erf force panel from its response capacity

Use the largest verified spectral derivative panel that fits the existing
response allowance. The contraction uses the original retained subspace,
metric-response terms and force reduction. A smaller bounded panel
remains available when a proposed panel exceeds the allowance.

## Scope

This is the rank-deficient fitted erf exchange force slot of restricted
strict-FP64 CUDA calculations. Both dense and packed-single layouts can
use it. The endpoint checks cover all-electron spherical orbitals through d,
auxiliaries through g, 64–124 orbital AOs and 376–761 auxiliary functions.
Full-range slots, exact radial corrections, direct integrals and
unadmitted workloads keep their existing scheduling.

## Validation

The dense-storage H100 control confirms the executed spectral panel
increased from 64 to 376 or 512 in all 16 comparisons. On both layouts,
check the executed panel, one-byte-short fallback, work and rank, and
energy and analytic forces against the same operator-matched oracle.
The standalone dense endpoint saving was resolved on three of eight
and two of eight controls at the two tested grids. The combined timing
records the panel in the full endpoint stack.

## Refs

#3520, #3575

🤖 Generated with [Claude Code](https://claude.com/claude-code)
