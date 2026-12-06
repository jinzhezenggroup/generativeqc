# Decision: geometry-only Rys recomputation for exact Direct KS erf exchange

Status: implemented
Date: 2026-12-06

## Decision

Cold restricted FP64 Direct KS can evaluate its separate exact erf exchange
with the existing shell-class Rys launch on a single all-electron spherical
geometry through d and up to 160 Cartesian AOs. The optional owner retains the
mirrored canonical AO bounds and checked shell topology for that geometry.
The kernels recompute the retained values on every physical Fock build.

The shell maxima give a conservative traversal of the canonical AO predicate.
The kernel skips density-dependent screening and primitive pruning for this
route and keeps the existing canonical cutoff. The same physical operator
feeds SCF and the final proof. The exact derivative still uses its existing
stationary owner.

## Resource and fallback boundary

Reserve the topology alongside the pending force workspace. Keep the
canonical recurrence when the topology cannot be admitted, for explicit
resource-controlled calls, or outside the qualified workload. The existing
generated-Rys opt-out also disables this route on subsequent actions using
an already prepared owner. A later force request can reclaim the optional
topology after the stream drain, keeping the final-state token and its
stationary consumers intact.

Avoid caching the quartic erf value inventory for ordinary Direct. Fitted
range corrections have a separate ownership policy and retain their existing
route. Density-bounded shell screening and primitive omission would change
which contributions enter this action.

## Qualification

Matched-density comparisons tested the canonical quartet inventory and
exchange matrix with two erf parameters. Paired energy-and-force calls checked
the independent oracle, unchanged physical build counts and sampled device
memory. The published opt-in spherical d test exercises both the geometry Rys
and canonical recomputation paths with the same endpoint.

## References

- Issue #3576
