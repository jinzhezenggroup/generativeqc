# Follow a focal UHF root across a nuclear displacement

Status: implemented
Date: 2026-12-15

## Problem

The focal CH₂O₃ center and negative displacements converged to one triplet determinant. Cold UHF at both positive displacements found a different determinant. The primary bare DF-HF energy changed by about 0.0004 Eh between the two branches, even though the original calculation checked orbital stability and used the same occupations. The resulting Richardson force tested a discontinuous energy curve.

## Decision

An explicit energy-only focal entry point replays the native primary DF-UHF at a caller-supplied center geometry using the calculation's OBS and JK bases. It checks the replay against the center's bare DF-HF energy and both spin HOMOs. It projects the converged alpha and beta occupied spaces onto the displaced basis and initializes the ordinary primary calculation from those densities. It verifies the overlap of the converged displaced occupied spaces with the reference and fails the request if either spin leaves the selected branch.

Both the fused primary and high-CCSD path and the standalone primary path use the shared DF-UHF solver controls. The ordinary v1 and v2 entry points continue to choose their primary reference independently.

The explicit reference entry point requires zero caller host and device budgets. The additional center reference SCF and projection have no capacity plan for caller-supplied limits.

## Invariants

The reference changes the initial determinant for the displaced SCF. The native SCF convergence criteria, internal stability policy, correlation model, and CABS and frozen-core controls are taken from the original focal request. The heavy UHF validation compares the observed CABS ranks, occupations, and the resolved frozen indices to the analytic center and retains the original strict finite-difference threshold. Every registered point must supply its own primary occupied-space continuity receipt. The other slots use the ordinary cross-basis warm starts from the displaced primary solution. A sampled orbital stability result may remain inconclusive.

## Evidence

`generativeqc_f12_3602_part1_contract_tplus_abi_tests` exercises the center and four projected energy points through their public entry points, the fused slot, the strict Richardson force comparison, and identity and continuity rejection.

The original branch split was observed on an open-shell triplet CH₂O₃ finite-difference geometry.
