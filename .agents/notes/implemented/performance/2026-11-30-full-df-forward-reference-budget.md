# Decision: Separate full RI-JK preparation headroom from its retained charge

Status: implemented
Date: 2026-11-30

## Problem

The full-DF correlated method cut the forward RI-JK allowance to 4 GiB per
side even if the endpoint had room. The planner could refuse mandatory metric
factorization storage or fall back to a smaller value plan. Carrying a larger
declared allowance unchanged into correlation would create the opposite
problem: scratch that never existed could crowd out the correlated solve.

## Decision

Keep the existing partition of at most one quarter of the endpoint budget per
side for the forward DF planner, without the absolute clip. Keep all of the
planner's independent shape, numerical and provider checks. Once the plan is
built, the forward receipt records its host and device resident bounds,
including lazy SCF storage. Carry those bounds plus the separately owned
prepared cache and geometry/frame copies. Do not charge the unused allowance
or expired metric setup workspace against subsequent consumers. The published
physical reference is charged by its existing caller, not by the value plan.

## Evidence

Manual RTX 5090 A/B (job 12582, final rerun 12583): full RI-JK MP2 energy and
RHF companion, H2 at z = ±0.713 Bohr, 3-21G (4 AO), and four uncontracted
auxiliary s functions on each H with exponents 0.16, 0.47, 1.2, and 3.6, each
repeated 700 times (5,600 auxiliary functions total). At 28 GiB the old build
refused before SCF. The new build completed in 1.74 s with five SCF iterations,
resident J/K and a shared correlation source (zero source reconstructions).
The retained reference charge was 509,919,699 bytes, not the ~14 GiB declared
host/device envelope. At an explicit 16 GiB endpoint cap the same fixture still
refused before SCF; the configured limit is not bypassed.

Uniform duplication preserves the fitted Hamiltonian and the relative metric
cutoff. PySCF with the equivalent compact auxiliary basis reproduced both
energies within 3.8e-14 Ha. Three existing opt-in full-DF MP2/CCSD(T) energy
and force tests also passed; no default CI work was added.
