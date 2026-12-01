# Decision: Size GFN2 tridiagonal solves by launch capacity

Status: implemented
Date: 2026-11-30

## Problem

CUDA 12.9's vector-mode `XsyevBatched` does not support stream capture above
512 orbitals. The alternate singleton tridiagonal route stopped at 1024
orbitals, even though the inverse-iteration kernel could launch with more
shared memory. Beyond the cutoff, a toolkit-only check could still advertise
the vector-mode batched solver as capturable.

## Decision

Read the compiled inverse-iteration kernel's configured dynamic shared-memory
capacity once on the setup device. Its per-block pivot scratch is exactly one
double per orbital. Workspace admission and vector dispatch use the same
setup-owned capacity, with no device queries during graph recording or
replay. Do not mutate the kernel's shared-memory configuration or add global
per-eigenvector scratch just to extend this route. Keep checked matrix and
provider workspace sizing, the 513-orbital automatic crossover, and the
automatic singleton rule. Values-only solves are unaffected.

When an automatic large bucket falls back to vector-mode `XsyevBatched`,
the SCC plan declares that an uncaptured segment is required. Explicitly
forcing an inadmissible tridiagonal vector solve rejects the shape instead of
silently changing providers. The scope is capture eligibility, not a claim
that tridiagonal solves are faster for every admitted spectrum or system size;
cluster reorthogonalization can still be expensive on dense clusters.

## Evidence

On an RTX 5090 with CUDA 12.9, the compiled kernel reported 49,152 bytes of
dynamic shared memory. A manual Slurm probe instantiated device-launchable
graphs and replayed them twice at 1024, 1025 and 1536 orbitals. It compared
eigenvalues with the analytic spectra of two independent tridiagonal Toeplitz
blocks (including repeated eigenvalues). The maxima across the six results
were 4.45e-16 for eigenvalues, 7.40e-14 for the eigenpair residual, and
2.71e-11 for the orthogonality defect. The workspace query rejected one
orbital beyond the measured launch capacity, and a forced solve rejected
an insufficient pivot allowance. The existing host probes were reused; no
larger run is part of default CI.
