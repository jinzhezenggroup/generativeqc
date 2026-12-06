# Size the compact fitted erf stationary force panel from capacity

Use more auxiliary columns per pass in the occupied spectral response
when the existing force workspace can hold them. This reduces repeated
three-centre derivative launches and differentiates the original retained
subspace. The allocation retry reduces the panel under tighter headroom.

## Scope

Singleton, restricted, strict-FP64 CUDA DF with all-electron spherical
orbital shells through d and auxiliary shells through g. The range is
64–124 orbital AOs and 376–761 auxiliary functions, explicitly fewer than
1,024 auxiliaries. A fitted full-range exchange owner and a concurrent
fitted erf owner are required.

Only the admitted rank-deficient erf stationary force slot can use the
larger panel, on dense or packed-single values. The existing workspace
quote and panel limit apply. Exact corrections, full-rank responses,
unrestricted, Direct and fleet calls, nonlocal correlation and explicit
caller DF budgets, layout or capacity keep the incumbent panel.

## Validation

Dense and packed H100 controls exercised the larger panel. The executed
width, physical work and analytic force are checked against the incumbent
retained-subspace route and the matched independent force oracle. Host
probes cover the common scope. The existing bounded response retry retains
the smaller panel when a proposed allocation exceeds the allowance.

The no-switch H100 fitted controls used the same 376- or 512-column
spectral panel as the capacity qualification. The exact correction
retained its established force owner. The operator-matched energy and
force checks passed across the control set.

## Refs

#3520, #3575

🤖 Generated with [Claude Code](https://claude.com/claude-code)
