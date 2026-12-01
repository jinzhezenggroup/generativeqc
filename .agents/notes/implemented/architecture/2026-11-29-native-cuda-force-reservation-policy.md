# Decision: Native CUDA compatibility-force reservation policy

Status: implemented
Date: 2026-11-29

The CUDA resource quote and the Python compatibility consumer must reserve the
same maximum ordinary force arena. Keep its Direct/fitted atom crossovers, ECP
boundary, and host/device bytes in one native shape-only query. The query is
available without CUDA and performs no device admission or allocation. A
missing native rule cannot authorize a force resource plan.

The planner quotes the maximum reservation across the serialized fleet. The
executing item queries its selected native library with the provider and
Hamiltonian already selected by the consumer. Explicit diagnostic budgets stay
caller-owned; the expanded tile hint cannot raise either byte limit. The
optional dry admission search still tries a smaller tile if needed.

This only migrates the ordinary compatibility reservation and the associated
expanded envelope; composite and native scientific force capacities are not
replaced by this policy. The exact byte/crossover behavior is covered by the
CPU-loadable interface's boundary tests and the CUDA endpoint regression.

Related: #2227 (R2 / R6).
