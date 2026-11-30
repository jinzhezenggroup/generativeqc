# Decision: Resolve shared CUDA seed policy in one native query

Status: implemented
Date: 2026-11-29

Python supplies per-system elements and effective ECP facts, but the native
policy decides whether the already selected provider can be used by an entire
CUDA fleet. This fleet currently has one shared seed descriptor: any
ineligible item leaves all items on Hcore, not a different provider.

Reuse the existing native MINAO and Hückel admission rules rather than adding
new policy or population checks. The fleet query validates the shared model
facts and all member inputs before publishing a result. It allocates no owner
and does not waive preparation or seed-budget checks. CPU automatic
per-item transport and explicit guesses do not use this query.

Refs #2227 (R4).
