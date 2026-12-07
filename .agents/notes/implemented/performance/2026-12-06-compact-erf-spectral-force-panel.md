# Capacity-sized compact erf spectral force panels

Status: implemented
Date: 2026-12-06

On a compact restricted strict-FP64 all-electron CUDA DF owner, an admitted
rank-deficient fitted erf force slot can use more auxiliary columns
per pass. The larger panel reduces repeated integral-source launches.
This requires a packed-single layout selected by the compact paired DF
storage policy. The existing force quote, the kernel's panel limit and
the allocation retry still bound the executed panel. Each
response still differentiates the original retained subspace.

The envelope is singleton spherical orbitals through d (64–124 AOs)
and spherical auxiliaries through g (376–761 functions and fewer than
1,024), with concurrent fitted full-range exchange and fitted erf
exchange. Nonlocal correlation and explicit resource and layout
contracts retain the incumbent panel. Full-rank and exact-response
providers retain their existing consumers.

Packed H100 controls resolved complete-call savings of 34.147 ms and
35.030 ms at the two tested grid levels, with seven of eight controls
above repeat spread at each level. Dense controls qualified the panel
arithmetic as supplementary evidence. They retain the incumbent panel
in Automatic. The independent force comparisons used the same retained
auxiliary subspace.
The independent scalar and force response tests continue to cover
the relative metric cutoff and rank decisions.
