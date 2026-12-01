# Decision: Use the variational Minnesota point on the host

Status: implemented
Date: 2026-11-29

The CPU RKS and UKS SCF drivers and their stationary gradient consumer use
the same generated M06-2X and MN15 energy-derived point. The existing CUDA
variational expression owns the flat-gradient algebra, density and kinetic
continuations; neither the incumbent CUDA work-density path nor its dispatch
policy changes. Exact exchange remains in the common full-range Fock owner.

Use the shared variational domain number and authenticate that number, the
functional code and the spin-normalized exact-exchange fraction when publishing
a host final state. The adapter only converts the tau derivative to the native
weak coefficient. It does not add host second derivatives or claim a separate
dispersion model.

All four LiH/LiH+ STO-3G RKS/UKS cases agree with independently converged
PySCF/Libxc energies and gradients and with total-energy displacement checks in
`tests/python/test_cpu_split_hybrid_forces.py`.
