# Decision: batch nuclear repulsion in the CUDA compatibility controller

Status: implemented
Date: 2026-12-01

The remaining CUDA compatibility endpoint used to synchronize a device launch
for every nuclear pair from Python. Reuse the composite path's batched native
owner instead. It receives one FP64 vector of effective nuclear charges,
including any ECP core subtraction, and traverses the same unordered pairs in
atom-major order. The native page gate and the endpoint receipt still charge
every pair. The per-atom vector uses existing device scratch; this is not a
change to the memory bound, recurrence, or numerical accumulation order.

The individual-pair interface remains available for low-level diagnostics.
Production coverage checks the CUDA nuclear component against an independent
reference with scalar Python submissions disabled. Capacity reports record
the actual batch implementation as provenance rather than pinning the removed
Python loop.
