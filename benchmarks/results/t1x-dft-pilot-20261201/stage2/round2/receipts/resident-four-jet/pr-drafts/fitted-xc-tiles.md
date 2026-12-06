# Extend automatic XC tiling for compact fitted CUDA endpoints

Allow an 8,192-point SCF tile for the qualified fully fitted compact
gradient-dependent owner with sufficient device headroom. When the
force tile is automatic, it can match the SCF tile that actually fit.
The existing 4,096, 2,048 and 1,024 descent remains available. Both
choices retain the advisory 1 GiB reserve and two four-jet FP64 AO windows.

## Scope

The existing compact workload selector covers restricted strict-FP64
CUDA DF with gradient-dependent semilocal XC, up to 128 AOs and 65,536
through 1,048,576 grid points. The range-separated H100 qualification uses
spherical through-d orbitals and through-g auxiliaries. The enlargement
requires the fitted response route. Direct, exact radial correction,
nonlocal and explicitly planned calls retain their existing tile choices.
Allocation refusal continues to the bounded incumbent tile.

## Validation

Record both executed tiles, grid points, iterations, physical Fock counts
and resource selection. The H100 fitted controls ran with 8,192 points
in both slots and stayed within the operator-matched energy and force
caps. The isolated tile increment at the larger grid remained within
repeat spread on all eight controls. The complete stack has a separate
plain E+F comparison.

## Refs

#3470, #3522, #3574

🤖 Generated with [Claude Code](https://claude.com/claude-code)
