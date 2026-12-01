# Decision: Authenticate VV10 alongside the compiled host semilocal point

Status: implemented
Date: 2026-11-29

The exact host recipe matches both its semilocal parameters and the full VV10
specification. Preserve pure B97M-V with no exact exchange, and retain both
range contributions for ωB97X-V and GAS22. Only the named compiled points
select this path; the bulk point-only providers and CUDA remain unchanged.

The CPU SCF and analytic forces share the molecular VV10 density domain and
the resolved, independently movable nonlocal grid. Meta-GGA points retain
tau and return the weak-form derivative coefficient v_tau/2; a live Laplacian
would reject the lowering instead of being replaced by zero.

The independent PySCF/Libxc/libcint LiH and LiH+ comparisons use separate
same-level XC and VV10 grids. All six energy/analytic-force cases and their
reconverged displacement checks passed.
