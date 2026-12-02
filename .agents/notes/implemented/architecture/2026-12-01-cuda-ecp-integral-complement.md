# Decision: keep residual ECP outside the prepared Direct Hcore row

Status: implemented
Date: 2026-12-01

The compatibility endpoint publishes local and nonlocal residual ECP separately.
The generic CUDA one-electron bridge includes the residual operator in Hcore,
so it cannot replace the old AO kinetic/effective-attraction row. Instead a
private snapshot entry point borrows the prepared Direct pair (ionic charges,
no residual ECP) and retained J/K sources under the accepted token. The existing
all-electron entries and nine-source ECP reduction retain their contracts.

An absent package symbol, unavailable retained derivative owner, or insufficient
optional capacity keeps the bounded AO task route. An execution failure or an
invalid publication does not silently select it. The separated complement makes
no claim that the grid schedule, ECP work, or snapshot export is native-owned.
