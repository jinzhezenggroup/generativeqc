# Decision: Qualify standard Direct CPU global-hybrid host leases

Status: implemented
Date: 2026-11-29

## Decision

Extend the [PBE0 RKS lease](2026-11-29-direct-cpu-pbe0-host-lease.md) to
PBE0 UKS and B3LYP RKS/UKS. Match exact native catalog graph and spin identities;
neither a method carrier nor its exchange fraction authenticates this lease.
Both J and K use the same full-range ERI allocation, and the existing native
inventory already sizes retained state and scratch by spin channel. Prepared
force capability remains a separate gate before publication. Fitted, packed,
ECP, corrected, custom/unlisted and range-separated models remain outside.

An explicit energy-only hybrid quote bounds replay and does not change the
no-argument default. It cannot fund force execution, including without a
shared pool. This is a modeled inventory and not a process memory bound.

## Evidence

The energy/force matrix exercises exact limits and one byte short, warm replay,
release, and endpoint finite differences with Python force substitution
disabled. Independent PySCF water calculations cover both spin forms of both
models at `2e-8 Eh` and `3e-7 Eh/bohr`. The CPU resource and Hessian SDK CTests
cover the shared layout and adjacent derivative owner.

## References

#2227; #3229; `docs/user/ks_options.md`.
