# Decision: Reuse expensive full-range shell ERIs within a bounded CPU cache

Status: implemented
Date: 2026-11-30

## Problem

Dense and eightfold-packed AO ERIs both retain quartic storage. Evaluating
all surviving shell quartets on every SCF iteration avoids that storage but
repeats expensive density-independent primitive contractions.

## Decision

Build shell-pair Schwarz bounds in the public AO representation. Visit live
shell quartets in a fixed order and contract their FP64 AO symmetry orbits
directly into J and K, reusing the existing Cartesian recurrence and shell-local
spherical projector. Cache whole orbit blocks, prioritizing logarithmic
primitive-pair product buckets without per-quartet metadata. Bucket selection
does not change reduction order. Bound the extra ranking pass on large live
domains with a prefix fallback; failed cache allocation replays uncached.

## Invariants

- This is an explicit full-range CPU KS value source, not an admission change
  for packed ERIs, host leases, DF, range separation, or derivative tensors.
- The native batch divides its aggregate cache cap across simultaneous owners.
  Geometry replay drops the old source before constructing the replacement.
- Keep the same cache-independent Schwarz threshold and reduction across visits.
  The numerical value cache cap excludes metadata and scratch; it is not RSS.

## Evidence

The spherical projection suite compares dense and streamed restricted and
unrestricted J/K on mixed s/p/d/f Cartesian and spherical fixtures, verifies
exact cold/cache-replay orbit order, and injects optional cache allocation failure.
For planar naphthalene (166 Cartesian AOs, B3LYP/6-31G(d), grid 3), with a
224 MiB value cache, the first native J/K build evaluates 85,485,835 primitive
quartets and a replay evaluates 6,695,179. The browser's WASM build with this
cache and bounded GGA panels converges in 16 iterations and 18 Fock builds,
with 281.56 MiB of linear memory and an energy within 2.6e-7 Eh of PySCF 2.14.

## Revisit when

Measure compact and diffuse systems before changing the default native policy.
A cache confines retained values but does not bound the quartic worst-case work;
dense can be faster on systems that have enough memory.
