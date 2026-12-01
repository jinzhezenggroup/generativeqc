# Decision: Share named KS graph and grid authority with resource quotes

Status: implemented
Date: 2026-12-01

## Decision

For a standalone KS resource quote with a selected native library, use its v3
named graph receipt and backend execution-policy query before computing resource
shapes. A linked quote and a named Calculator should size the same electronic
method and grid from the same authority. No CUDA context or scientific array is
needed for the binding. The existing resource providers still own capacity and
property admission.

Bind the resource schedule to the semilocal primitive's canonical semantic
payload rather than its display label or declaration order. This lets a
portable option snapshot and authenticated receipt describe the same linked
quote. It changes the resource digest; old quotes must be refreshed, not
accepted under the new digest. Public `KsOptions` serialization is unchanged.

## Invariants

Explicit grids and accuracy continue through the native policy query; explicit
scientific composition and dynamic Libxc continue through their existing
compiler validation. A malformed or refused native receipt does not trigger an
offline retry. A genuine miss, absence of the v3 ABI, and an explicitly offline
quote retain the portable planner and its existing eligibility checks.

Refs #2227 (R5).
