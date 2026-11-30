# Decision: Budget the production D4 EEQ workspace

Status: implemented
Date: 2026-11-29

The standalone and named production D4 correction formerly rejected any
molecule above 256 atoms, even when its complete energy and force workspaces
fit. The same cutoff was duplicated in resource queries and the compiler's
production assembly. The fixed LU pivot arrays were a genuine prerequisite
for that cutoff; removing only the admission checks would overrun them.

Store the pivot history in the charged EEQ workspace. Every pivot is a signed
integer exactly representable by binary64, so this changes neither the pivot
order nor the charge, gradient or force equations. The CUDA CTA keeps only
the current pivot in shared memory. Sizing still accounts for the quadratic
LU and charge responses, and allocation and planning share the same index
and byte checks. The CUDA fixed-charge pair scheduler retains its actual
signed triangular-index and unsigned ragged-offset constraints.

Do not treat this change as qualification of the distinct directional D4
Hessian provider, whose scratch and arithmetic are unchanged. Retain the
standalone fixed-charge qualification fixture and its bound as an oracle,
not a production energy/force policy.

`tests/python/test_d4_production.py` includes a 258-atom PBE-D4 energy and
force regression against dftd4 3.7.0 with an exact and one-byte-short lease.
The case is a capacity fixture, not a performance or benchmark claim.
