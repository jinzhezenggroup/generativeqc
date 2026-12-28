# Decision: Share fitted quantities across Fock derivatives

Status: implemented
Date: 2026-12-14

## Problem

The closed-shell force applies the response density P on the AO
index of a three-center tensor T. The auxiliary metric J acts on
another index. Computing the exchange metric derivative from a
separate solve on PT amplifies rounding of this signed product.
A converged orbital response can still have a large torque along
a rigid rotation. On a diffuse anion the Q-level ordinary MP2
term accounted for most of this error.

## Decision

Use the existing fitted tensor F = J⁻¹T and PF from the three-center
derivative. The exchange contribution to the full-rank metric
derivative is sym((PF) Fᵀ), with auxiliary indices on the outside.
Keep the separate spectral derivative for a truncated fit. Sum
the signed charge and one-electron contractions with compensation.

In both spin cases keep the forward AO Coulomb operator for the
coefficient response. In the stiff frame keep both words of H+J.
In a regular frame retain J after its forward reduction. Symmetrize
only the private response copy. Reserve the storage in the host
budget before panel planning. Energy-only calls need no retained copy.

## Evidence and exclusions

Perturbing the ordering of the full-rank fit on an independent N₃⁻
response density changed its exchange metric torque by several
billionths of a hartree. The two gradient assembly modes on L20
agreed within 6e-12 hartree/bohr after the skeleton correction.
This measures the combined correction. Rigidity alone cannot test
an internal distortion. Both force modes still require signed
two-step energy differences with unchanged rank and basis.

## Revisit when

Any replacement must retain force linearity under component weighting,
the spectral derivative on a restricted fit, and the panel budget.
