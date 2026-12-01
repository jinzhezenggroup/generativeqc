# Decision: Admit precision warm histories as one native transaction

Status: implemented
Date: 2026-11-30

## Problem
Auditing a prepared precision fleet releases its live candidate context before
creating an independent FP64 context. Separately held snapshots allowed an
optional history to be dropped before a replacement was admitted or exported.

## Decision
The selected native library owns a fleet snapshot and one ordinary audit slot
per input. A slot can only restore its own solver/topology identity, including
its prepared reference geometry. The stricter fallback has no slot and stays
cold. Host validation scratch and the Python warm metadata are accounted for
separately from the numeric cap; Python still constructs the contexts.

The numeric limit covers all live snapshots plus the incoming capture envelope,
even when replacing a snapshot. Optional captures reserve the candidate's full
next envelope when its actual retained snapshot uses less. This avoids
evicting auditors to make room for a candidate export that can fail in the
provider. A tighter effective host budget explicitly retires optional histories
before candidate reconstruction; an undersized candidate-only budget refuses
reconstruction without dropping history.

## Evidence
`test_warm_seed_snapshot.cpp` exercises exact/one-byte-short paired capacity,
role and identity isolation, provider refusal, and failed restore. The Python
precision batch tests exercise lifecycle, frozen history, optional replacement
refusal and complete endpoint work reporting.

## References
#2227 R4; `src/api/precision_paired_seed_lease.hpp`.
