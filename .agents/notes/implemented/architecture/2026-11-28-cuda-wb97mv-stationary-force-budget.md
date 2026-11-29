# Decision: Quote native Direct CUDA ωB97M-V force workspace

Status: implemented
Date: 2026-11-28

An atom-dependent secondary grid cannot be priced from the XC point count
alone. The v2 stationary metadata query accepts the ordered atomic numbers and
uses the same point-count rules as preparation. Preserve the shape-only v1
contract for clients that do not need to describe a distinct ragged grid.

The Direct all-electron FP64 planner requires a receipt for every system and
retains the matching force product through accepted-state replay. The minimum
tier bounds each controller without retiring the forward owners. Do not use
this stationary receipt to admit a fitted full-range or long-range Fock owner;
those providers need their own bounded inventory.

The isolated `6b1c07812`-based build passed Slurm jobs `12339` and `12340`
on an RTX 5090. The heterogeneous Direct RKS fleet rejected one byte below
the minimum device quote. At the exact budget it replayed cold, warm and
displaced states without staged Python force execution; the displaced water
agreed with independent PySCF to `2e-8 Eh` and `3e-7 Eh/Bohr`. The adjacent
CUDA regression passed 115 tests; one CPU-only unbuilt-profile check was not
applicable to the CUDA-enabled build.

After integration with #3209 (`80cfb0abb`), the incremental CUDA 12.9
sm_120 library and CLI links succeeded. Slurm job `2131` on `node4`
(RTX 5090) repeated the exact-budget endpoint and adjacent fleet, force and
shared-host-pool regressions: 120 passed, 1 deselected.

See #2227 (R1/R2).
