# Decision: CPU FP64 LDA DF-J with scalar ECPs

Status: implemented
Date: 2026-11-29

LDA RKS/UKS shares the prepared CPU scalar-ECP and streamed DF-J derivative
owners already used by PBE. Only the full-range Coulomb term is fitted;
the ECP potential and its force remain in the orbital one-electron
Hamiltonian. Auto must resolve to the CPU FP64 Coulomb-only fitted provider
before it can borrow that owner. ECP-free explicit auxiliary input, angular
bounds, bounded setup, and refusal of materialized fitted derivatives remain
mandatory. Fitted exchange, corrected and custom profiles, higher
derivatives, and ECP under a shared CPU DF host lease are outside this admission.

The independent PySCF force tests in `test_ecp_stationary_cpu.py` compare
Cartesian and spherical LDA/PBE in both spin channels and both fit selectors,
with moving-grid and auxiliary-center response enabled. They also verify
native routing and the actual fitted-J/absent-K receipt from the live state.
This extends the [previous PBE decision](2026-11-29-cpu-auto-pbe-df-j-ecp.md).

Refs #2227 (R1/R6).
