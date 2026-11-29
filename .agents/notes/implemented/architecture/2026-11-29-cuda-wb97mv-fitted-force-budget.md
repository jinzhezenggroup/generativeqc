# Decision: Compose fitted CUDA ωB97M-V force and radial Fock receipts

Status: implemented
Date: 2026-11-29

The Direct stationary receipt prices an accepted-grid force controller, not
the SCF Fock provider. Use the fitted descriptor for the stationary admission
check, and compose its receipt with the existing native radial Fock inventory.
The latter covers full-range fitted J/K and an independent long-range owner.
For automatic selection it bounds fitting and exact retry as mutually exclusive
transactions. Avoid inventing another charge for long-range exchange in Python
or using the Direct descriptor to claim a fitted force capability.

Slurm job `2133` on `node4` (RTX 5090) qualified the Python planner against
the unchanged Direct-budget CUDA 12.9 sm_120 library. The native endpoint
rejected one byte below the minimum quote and ran cold, warm, and displaced
replay at the quote without staged Python forces: exact LR and fitted LR
RKS, and automatic LR RKS/UKS. Displaced values passed independent PySCF
gates of `2e-8 Eh` and `3e-7 Eh/Bohr`. The native shape tests check the
automatic capacity envelope independently of those endpoint fixtures.
The broader force/resource/host-pool regression passed 124 tests on `node4`
in Slurm job `2134`; the CPU-only unbuilt-profile case was deselected.
After #3212 incorporated the merged rVV10 binding, the independently linked
CUDA 12.9 sm_120 library from `45f8a1426` passed the expanded suite on
`node4` in Slurm job `2136`: 128 passed, 1 deselected.

See #2227 (R2) and #3212 (Direct stationary and ragged-grid receipt).
