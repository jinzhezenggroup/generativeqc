# Decision: charge optional raw DF Hermite E to actual capacity

Status: implemented
Date: 2026-11-30

## Problem

Packed CUDA density fitting could regenerate raw integrals with the generic
source even when its admitted value envelope could hold prepared Hermite E.
The optional owner independently clamped both host and device to 256 MiB.
Its Cartesian orbital-pair transforms can exceed that cap with far smaller
host metadata; neither number is a CUDA indexing or validity limit.

## Decision

Keep the caller's device remainder and bounded host preflight, but remove the
additional fixed cap. A shared census covers both layouts and the public
component intervals, so a reservation agrees with the materializer. In the
existing automatic long-range staging tradeoff, quote the complete device and
host footprints before replanning. Only interchangeable value staging can
give way; retain full B storage, pair representation, occupied projection
rank and the independent response allowance. Explicit mapping/math/storage
choices, eligibility by angular class and geometry identity are unchanged.
Capacity refusal or allocation failure leaves the generic source usable.

## Evidence

- A 240 Cartesian AO topology needs 324,405,248 device bytes and a 3,500,456-byte
  host preparation envelope. Exact caps admit the census; shortening either
  by one byte refuses it. The old fixed cap refuses this topology.
- Slurm 12657 on RTX 5090: all 360 existing opt-in raw Hermite checks pass,
  including independent libcint comparisons, replay and rollback.
- Slurm 12659, WB97M-V energy and analytic forces, 24 synthetic He centers,
  264 Cartesian AOs, 48 fitting AOs, explicit single packed B: old source
  refused both radial operators; new source retains 328,620,320 device bytes
  and quotes a 4,754,600-byte host envelope per operator. Both arms take
  11 SCF iterations and 11 Fock builds. Differences are 5.7e-14 Eh and
  1.2e-15 Eh/Bohr maximum; traced endpoint time is 2.74 s in both arms.
- Slurm 12660, 64 synthetic He centers, 704 Cartesian AOs, 320 fitting AOs,
  automatic storage and a 12 GiB declared DF budget: the same rank-64 packed
  plan and response allowance now admit 2,279,157,120 device bytes and a
  33,033,000-byte host envelope per radial operator. Both arms take 19 SCF
  iterations and 19 Fock builds; differences are 3.2e-13 Eh and 3.1e-12 Eh/Bohr
  maximum. Traced complete endpoint time is 13.72 versus 13.64 s, not evidence
  of a speedup. Each He has one s and one four-primitive f orbital shell;
  fitting uses five single-primitive s shells.
- Slurm 12661, same automatic fixture at 11 GiB: direct admission still
  refuses full-range E, but long-range E fits after staging is replanned.
  It retains rank 64, packed B, and the original 1,181,116,006-byte response
  allowance. The long-range value peak (4,723,282,433 bytes) stays within its
  4,724,464,026-byte budget. The traced pair keeps 19 iterations and 19 Fock
  builds with maximum differences of 4.3e-13 Eh and 1.7e-12 Eh/Bohr.
  Three alternating-order untraced pairs give 13.11 s baseline and 12.63 s
  candidate medians, with the same work counts in every run.

These are off-CI checks. The gate is executable capacity and preserved endpoint
semantics, not universal acceleration: E preparation and residence are not
free, and the benefit depends on reuse and the integral workload.

## References

- [Original prepared Hermite decision](2026-10-22-prepared-hermite-raw-df.md)
- [Long-range DF reuse](2026-11-02-long-range-df-reuse.md)
