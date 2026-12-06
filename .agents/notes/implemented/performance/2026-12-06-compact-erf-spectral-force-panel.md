# Capacity-sized compact erf spectral force panels

Status: implemented
Date: 2026-12-06

On a compact restricted strict-FP64 all-electron CUDA DF owner, an admitted
rank-deficient fitted erf force slot can use more auxiliary columns
per pass. The larger panel reduces repeated integral-source launches.
This covers dense and packed-single storage and respects the existing
force quote, the kernel's panel limit and the allocation retry. Each
response still differentiates the original retained subspace.

The envelope is singleton spherical orbitals through d (64–124 AOs)
and spherical auxiliaries through g (376–761 functions and fewer than
1,024), with concurrent fitted full-range exchange and fitted erf
exchange. Nonlocal correlation and explicit resource and layout
contracts retain the incumbent panel. Full-rank and exact-response
providers retain their existing consumers.

Dense and packed H100 qualification checked the executed auxiliary
panel, work and stationary route against the independent force oracle.
The independent scalar and force response tests continue to cover
the relative metric cutoff and rank decisions.
