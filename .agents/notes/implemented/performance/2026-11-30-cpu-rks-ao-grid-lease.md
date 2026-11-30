# Decision: Budget CPU RKS AO grid residency with serialized workspace

Status: implemented
Date: 2026-11-30

## Problem

The CPU PBE restricted solver reevaluated AO jets every Fock build above an
independent 64 MiB ceiling. Removing only the runtime ceiling made the Python
observer reject the endpoint: neither the planned peak nor native shared host
admission had reserved the newly retained values.

## Decision

Use the same exact allowance in the shape-only fleet quote, in preparation's
shared host lease, and in the immutable native KS options. A complete cache
is retained for just the current solve. The planner prefers it when the
serialized peak fits; otherwise it can select the ordinary tiled route.
Setup and analytic forces do not coexist with the AO cache, so only an increase
of the serialized peak needs new host capacity. An execution-only force
upgrade cannot change the prepared allowance in place. Large allocations also
check physical host headroom and can fall back on allocation failure.

Keep the old conservative estimate for metadata-only requests and the v1
fleet and descriptor prefixes: they cannot communicate a selected allowance.
The new native bridge preserves shape validation, packed/DF/force eligibility,
and transactional publication. No XC, AO, Fock, or force mathematics changed.

## Evidence

A 4-He FP64 PBE energy-and-forces fixture uses 8 AOs and 276,480 points;
the AO cache is 70,778,880 bytes. The resident endpoint fits at 80,991,696
modeled bytes; one byte below selects streaming, which fits at 77,181,696
bytes (one byte below that refuses admission). Sampled host peaks were
80,777,760 and 12,369,280 bytes respectively, not process RSS or complete
endpoint peaks. Three matched cold solves retained 8 SCF iterations and 10
Fock builds per arm; the complete endpoint medians were 3.761 s resident and
4.874 s streamed. Energies and all 12 force components matched exactly in all
three pairs and matched the pre-change streamed endpoint. The existing native
capacity test now exercises an over-64-MiB exact fit and one-byte-short quote;
its executable and the Python CI case inventory are unchanged in size.
