# Decision: Admit Cartesian d shells for the staged CUDA expression force

Status: implemented
Date: 2026-12-02

## Decision

For #3423, use the existing native Cartesian through-d geometry and Direct
integral owners with the explicitly compiled user XC point. The staged
consumer owns moving AOs, weights and the force assembly. The point supplies
only the original expression's energy and feature derivatives. Preparation
continues to bind an architecture-matched point and a packaged stationary
consumer whose ingredient layout and spin agree; none is compiled by SCF.

Widen only Cartesian user expressions. Named automatic programs and spherical
user expressions keep their existing angular limit. The shared selector still
requires strict FP64, Direct Coulomb, all electrons, a three-iteration grid
partition and the existing complete-source capacity and generation checks.
The absence of a matching force consumer is not an instruction to run on CPU.

## Qualification

The CUDA expression tests reuse a two-center all-electron s/p/d Cartesian
basis at two genuinely different geometries. LDA and GGA RKS plus meta-GGA
UKS check the stationary device receipt, CPU energy/force and physical Fock
parity, and a reconverged directional energy difference. The same test refuses
a real nonmatching architecture artifact and a spherical d force request.
The existing s/p test matrix is retained unchanged.
