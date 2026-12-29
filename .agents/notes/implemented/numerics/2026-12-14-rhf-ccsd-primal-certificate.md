# Decision: Certify RHF CC amplitudes before post-CC energies

Status: implemented
Date: 2026-12-14

## Problem

The stopping energy monitors the CCSD iteration. The F12b
back-coupling and ordinary triples contractions use the resulting
amplitudes only after the solve. Their directional derivatives can
remain significant even when the change in the CCSD energy is tiny.
A per-amplitude RMS criterion also admits larger errors as the number
of amplitudes increases. Signed energy differences with a step of
0.0008 bohr resolve errors of a few trillionths of a hartree.

## Decision

Keep the energy and RMS tests and require the unscaled FP64 residual
norm to fall below 1e-12. Use the same readiness condition for
returning to the FP64 certificate from an anchored mixed-precision
iteration. Only the full FP64 evaluation can accept the solution.
Apply this to the same solver for energies and analytic forces.

## Evidence and cost

The previous H2O force center exceeded the new residual limit.
The molecular test now reconstructs the L2 norm from the reported
RMS and the actual active dimensions at centers and displacements.
The tighter threshold can cost additional iterations, especially for
a small gap. The residual alone does not establish the finite
difference accuracy or suitability of a single-reference label.
