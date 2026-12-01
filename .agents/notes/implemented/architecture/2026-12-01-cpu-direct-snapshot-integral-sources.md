# Decision: Borrow Direct CPU derivative sources from the live KS snapshot

Status: implemented
Date: 2026-12-01

The stationary compatibility controller can borrow the already prepared CPU
Direct SCF owner rather than build a second derivative traversal from exported
density data. Admit supported full-range semilocal/global-hybrid cases through a
token-checked native storage quote. Keep bounded compatibility when a context
or package lacks the native source, but do not retry after a quoted source fails.

Publish ionic Hcore, Pulay, Coulomb and (where applicable) exact exchange as
distinct components. Hcore excludes the residual ECP local/nonlocal terms:
those and the nuclear pair gradient are separately owned and must not be added
twice. The prepared owner counts screened shell and primitive work independently
from the controller's nuclear-pair records. Keep the conservative legacy work
admission ceiling for the diagnostic rather than using the smaller observed
number of screened evaluations to admit more work.

The quote covers owned source and weight buffers, not opaque recurrence scratch
or physical memory. The compatibility controller reserves caller output and
keeps the other source budgets; the native entry point publishes no arrays or
work receipt on short capacity or stale state.

Acceptance: native ECP component decomposition and linked CPU RKS/UKS independent
PySCF force comparison, exact/short native quote, and stale no-publication.
Range-separated, VV10, fitted, CUDA and general response remain separate paths.
See #2227.
