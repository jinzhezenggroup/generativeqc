# Decision: Reuse the prepared CPU VV10 force source in compatibility execution

Status: implemented
Date: 2026-11-30

## Problem

CPU compatibility forces launched a second host VV10 pair provider and
scheduled total-density AO features and pullbacks, grid point scatter, and
Becke weight tangents in Python. The native prepared method already owns
this same physical derivative and its converged state.

## Decision

The CPU compatibility path borrows the live prepared method's pair plan,
nonlocal quadrature and spin density through the private KS snapshot bridge.
The same native derivative implementation can publish AO-center,
moving-point, and Becke blocks instead of immediately summing them. That
keeps the authoritative source graph and reduction unchanged. An AO on the
grid owner contributes to both separated blocks even though the two terms
cancel in the native combined gradient.

Only the authenticated molecular VV10 density domain is selected here.
Missing symbols and unsupported source domains retain the checked
compatibility consumer; stale tokens, failed allocations and numerical
errors do not. No partial results are published through the bridge.

## Invariants

- Pair parameters, coefficient, grid (including a distinct nonlocal grid),
  and active-point policy must come from the live final-state owner.
- Sum UKS spin densities for VV10. Use the existing generated pair kernel
  and native Becke derivative; do not introduce another scientific owner.
- Admit simultaneous native feature, AO tile, pair/Becke transient and
  publication buffers before the compatibility force receives the result.

## Evidence

The targeted checks compare each compact derivative with the former host
orchestration, compare RKS/UKS complete forces with fresh displaced-energy
calculations, require the native route with the Python geometry helper
disabled, and check no writes on bad shape, small budget and replay.

## Consequences

The admitted CPU compatibility route no longer builds a second VV10 pair
plan or runs Python VV10 geometry. The semilocal XC pullback and other
remaining compatibility sources still have independent migration gates.
