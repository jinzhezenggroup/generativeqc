# Decision: Lease CUDA fitted semilocal KS host storage natively

Status: implemented
Date: 2026-12-01

## Decision

Extend the existing CUDA KS host inventory to strict FP64 DeviceFused
LDA/PBE RKS with density-fitted full-range Coulomb and no exchange,
correction, or seed. Price the actual orbital and shared auxiliary (or the
implicit orbital-as-auxiliary basis) with the same resolved device cap and
native fitted capacity policy used in preparation. The provider retains its
first-order DF source for both energy and force plans. Force admission adds
the stationary AO map and output plus native one-electron derivative staging.

## Invariants

- Native host capacity, not a Python quote, authorizes preparation. A
  one-byte-short pool must refuse before device allocation with no change to
  the live ledger. Closing the batch returns both retained and workspace bytes.
- Fleet templates coexist; a replaced item's provider is retired before its
  successor is built. Charge a bounded workspace rather than two live providers.
- Preserve existing Direct admission, including its representation-aware
  through-f boundary. Do not admit Direct PBE0, corrected or hybrid fitted
  paths, or a per-item auxiliary API as part of this change.
- The lease does not change numerical capabilities. The linked force profile
  and fitted provider must both admit the scientific endpoint.

## Evidence and revisit conditions

The focused tests check the canonical admission tuple, native quote response
to auxiliary topology, and exact/short host capacity and four-stage device
replay against independent PySCF. Earlier implementation receipts on node4
(2287 and 2291) motivated this design; they are not qualification of the
replayed source. Extend model or auxiliary coverage only after the additional
provider, correction, and replacement lifetimes have bounded ownership.

Refs #2227 (R2).
