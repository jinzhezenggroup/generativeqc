# Decision: Admit fitted CUDA LDA and r²SCAN through native force receipts

Status: implemented
Date: 2026-11-29

The fitted LDA and r²SCAN energy selector rejected analytic force plans before
querying the linked native stationary product. Reuse the fitted Fock and
stationary fleet composition for canonical FP64 all-electron RKS and UKS with
these products. Unlike the older fitted PBE/PBE0/B3LYP contracts, absence of a
native stationary receipt for any item is not permission to use a generated
force or a force-free Fock quote. Keep the bounds for ECP, precision,
composition, XC scheduling and auxiliary angular domain unchanged.

Before the change, all four LDA/r²SCAN metadata controls were refused at the
Python transport selector. After it, the native fleet composer accepts complete
receipts and rejects incomplete fleets; the existing PBE compatibility control
still passes. Slurm job `2163` (node4 RTX 5090) passed 16 checks: six planning
controls and ten exact/one-byte-short, cold/warm/displaced device endpoints.
The latter include LDA and r²SCAN RKS/UKS and the prior fitted PBE/PBE0/B3LYP
matrix. PySCF 2.14.0 / Libxc 7.0.0 independently included the moving-grid and
auxiliary-basis derivatives (`2e-8 Eh`, `3e-7 Eh/Bohr`). The allocated node
verified the planner, test inputs and unchanged ordinary stationary library by
SHA-256. No Python force fallback was allowed. See the [fitted CUDA stationary
composition decision](2026-11-29-ordinary-fitted-cuda-force-budget.md).
