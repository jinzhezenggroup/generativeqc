# Decision: Share one CPU exact-LR stationary derivative traversal

Status: implemented
Date: 2026-12-01

Direct and mixed fitted CPU range forces use the same bounded canonical AO
quartet traversal and the same packaged erf derivative leaf. The traversal
folds ordered exchange cotangents into the existing ERI orbit, rather than
replaying the recurrence over symmetry-equivalent ordered quartets. The
prepared caller lends its existing AO basis and resolves the spin convention,
omega and coefficient; the derivative leaf owns neither model selection nor
the density state. Do not reconstruct the AO frame to quote or run the leaf.

Where a primary integral gradient is still live during exact LR composition,
reserve its retained output before admitting the LR page. The receipt reports
the maximum live modeled stage capacity, not physical memory or opaque
recurrence scratch. Explicit fitted LR continues to use its own provider.

The canonical kernel returns the long-range correction to the native
full-range baseline. That correction is *not* the diagnostic long-range
exchange component; the latter has the full long-range coefficient, while the
short-range component has the independent erfc operator. Keep separate
component-level acceptance before removing the remaining Python route.

Acceptance: linked native stationary-integral CTest, independent complete
RKS/UKS range-hybrid energy/gradient probes, and adjacent projected and fitted
source regressions. See #2227.
