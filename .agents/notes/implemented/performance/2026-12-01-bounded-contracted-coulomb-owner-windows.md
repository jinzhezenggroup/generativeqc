# Decision: Bound contracted Coulomb owner scratch by the live window

Status: implemented
Date: 2026-12-01

## Problem

The frozen Coulomb Hessian contract admitted at most 8 Mi potential output
owners. That was a memory policy for a dense host cursor, not a limit on the
number of owner incidences a source window can produce. It rejected intact
screened source certificates even when their window and output buffers fit.

## Decision

Keep the linear dense-cursor builder within its established 32 MiB per-builder
domain. Above it, sort the emitted `(owner, record)` incidences of the live
window and derive CSR boundaries from that order. A source group emits at most
16 Hessian and 8 Fock incidences. The sparse builder does not scale with the
number of absent owners. Reuse the allocations across windows.

The record order within each owner is increasing in the existing source visit,
so sorting preserves the order seen by the owner's floating-point fold. Owners
write disjoint output elements; reordering them cannot change an accumulation.
Keep the actual 32-bit owner-key bound, source certificate, work ceilings and
device arena checks unchanged. There is no change to the mathematical source.

## Qualification

An isolated host probe compared dense and sparse incidence ordering. RTX 5090
Slurm jobs 12811 and 12819 crossed the old atom-squared boundary with a
3,072-center sparse fixture. The strict run required the contracted route,
visited 28 certified source groups in six integral launches, and agreed with
the per-direction replay within 1e-13. This is a consumer/component test, not
qualification of all large shell-pair domains or a complete Hessian speedup.
