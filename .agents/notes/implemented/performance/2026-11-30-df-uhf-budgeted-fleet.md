# Decision: admit explicitly budgeted CUDA DF-UHF fleets

Status: implemented
Date: 2026-11-30

## Problem

The CUDA DF fleet inventory rejected UHF at 17 orbital or 129 auxiliary AOs
even with a positive caller budget. Separately, the UHF compact driver could
not report Fock assembly work from device graph replay or a completed compact
attempt discarded before a host restart.

## Decision

Use the same checked generated-source planning route for explicitly budgeted
RHF and UHF. The native planner already reserves a two-spin upper bound for
DIIS, final snapshots and validation. Keep the small unbudgeted domain, the
preparation and response floors, and the integer and launch bounds. Do not
enable the RHF-only automatic occupied route or widen the tuner domain.

Count a joint alpha/beta assembly as one Fock build per bucket member. The
assembly kernel advances the stream-owned counter whether launched directly
or replayed. The final selector adds its own physical evaluations. An attempt
with no trustworthy counter receipt cannot publish a complete total.

## Qualification

A compiled host resource query admits two 96/160 orbital/auxiliary AO UHF
members with a 512 MiB sub-budget and rejects an unbudgeted or one-byte
request. Offline RTX 5090 run 12762 exercised cold and warm OH (one and two
members), with the same spherical orbital and archived auxiliary basis on an
independent PySCF fitted reference. The measured cold/warm counts were 21/3
for 20/2 iterations. The maximum differences were 4.3e-14 Ha and 2e-10
Ha/Bohr. The run used source-matched replacement objects on a local CUDA
link anchor; it was not a fresh full-library rebuild. No default CI
workload was added.
