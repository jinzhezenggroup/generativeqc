# Decision: Bind named KS options to the authenticated graph

Status: implemented
Date: 2026-12-01

## Decision

After the selected library authenticates a built-in Libxc alias's KS graph,
construct its default functional projection from that graph. A registered
`libxc-rks:PBE0` alias is a named method, not a new request for dynamic Libxc
lowering. Apply explicit execution options without reclassifying that alias.
Stable selectors still bind their published functional declarations against the
authenticated graph so stationary and response consumers see the same identity.

## Invariants

The native lowerer and named-method composition gates still apply. A discovered
method rejects caller-owned composition, including a same-family replacement.
Stable carriers retain their existing customization boundary. A native catalog
miss, an older library without graph discovery, or an offline request retains
the existing compiler resolution path, including exact dynamic Libxc matching.

## Evidence

The named-registry regression denies access to the offline alias index and
selector/default resolvers while constructing and running CPU PBE0 with an
explicit grid. On that grid it checks the authenticated graph identity,
rejects caller-owned composition, and compares energy with independent PySCF.

Refs #2227 (R5).
