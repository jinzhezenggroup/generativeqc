# Decision: Require native KS snapshot proofs

Status: implemented
Date: 2026-11-29

The legacy snapshot compatibility path substituted strict tolerance, a Direct
Fock provider, or the primary grid when an older loaded library did not expose
the corresponding proof. A requested setting or an absent entry point cannot
describe the producer of a live snapshot. In particular, absence of a nonlocal
grid export must not be interpreted as the producer explicitly using one grid.

Python now requires the existing token-checked native proofs for the actual
stationarity allowance, Fock provider, and independent grid presence. A CUDA
snapshot without ECP records also requires all-electron proof; absence of an
ECP suffix is not sufficient. The existing native wire layouts and scientific
domains are unchanged. A native result stating there is no separate quadrature
still aliases the primary grid, and a failed acquisition releases the snapshot.

This retires legacy ABI guesses, not the bounded storage fallback or the
remaining Python projections of snapshot and grid data. Keep tests for stale
leases and missing proofs separately from numerical endpoint qualification.

Related: #2227 (R6).
