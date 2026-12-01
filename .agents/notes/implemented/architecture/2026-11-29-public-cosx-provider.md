# Decision: Publish COSX as an explicit KS exchange provider

Status: implemented
Date: 2026-11-29

Issue #1990 publishes the existing CUDA RI-J/COSX-K model without changing
default exchange selection or the compiler-owned PBE0 MethodIR identity. The
versioned provider is an execution descriptor; the resolved Fock strategy
carries the complete, separate COSX grid and fitting/screening contract into
the final-state token. The Python model/cache payload also includes the explicit
provider version, so ordinary PBE0 cannot share a COSX identity.

The native prepared KS owner borrows the RI-J plan already owned by COSX and
uses the existing host-controlled PBE0 RKS/UKS drivers. Retaining order-one
capacity at preparation avoids an energy/force swap of grid or approximation.
Force assembly uses the checked physical final state, the existing native
one-electron/Pulay/nuclear and PBE grid derivatives, and that same prepared
RI-J/COSX response. It does not use exact or fitted exchange derivatives as a
fallback. A request for a force that fails must not publish a new warm seed.

Both COSX stages now plan their grid arena through the shared CUDA grid
storage authority. Their former private size formula missed the local grid
panel introduced by the shared owner and was rejected at runtime, including
on the existing internal COSX endpoints.

The coarse reference COSX grid is a precise initial scientific domain, not an
accuracy recommendation or evidence of a performance gain. Grid/fitting
variants and any default promotion need separate numerical and performance
qualification. The GPU endpoint tests use cold displaced energy finite
differences rather than comparing to a different exchange approximation.

The [global-hybrid binding](2026-11-29-cosx-global-hybrid-binding.md) supersedes
the PBE0-only admission described here.
