# Decision: Require native seed sizing for linked planning

Status: implemented
Date: 2026-11-29

The MINAO and Hückel bounds in an accepted resource plan must come from the
same native provider that will prepare the initial density. A loaded image
without the corresponding size query cannot make that promise. Reject at
planning rather than substitute the portable formula for an obsolete ABI.
Library-free formulas remain available for independent capacity analysis only.

An unavailable sizing interface is distinct from the existing native Hcore
policy for an ineligible or failed seed. This change leaves that policy, the
seed formulas, serialization, and exact-budget acceptance for current images
unchanged. See `docs/maintainer/resource_planning.md` and #2227 (R2/R6).
