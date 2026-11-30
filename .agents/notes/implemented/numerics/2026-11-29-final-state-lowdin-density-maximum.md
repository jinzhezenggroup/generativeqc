# Decision: Use the Löwdin density maximum for requested final-state canonicality

Status: implemented
Date: 2026-11-29

## Problem

A user-approved H100 diagnosis used the TEMPO radical doublet with UKS
ωB97M-V/def2-TZVPD (572 AO), complete RI-J/K with def2-universal-JKFIT,
XC Treutler(4), and VV10 Treutler(3). Each spin had an AO density maximum
near 3.1e-8 and an AO density RMS near 2.6e-10. The MO canonical error was
near 1e-10 and the AO commutator maximum near 2.9e-10. Up to four extra
physical-Fock closure iterations left the AO maximum at 2.9e-8 to 3.1e-8,
consistent with a noise floor. Energy-only evaluation succeeded and agreed
with GPU4PySCF to 1e-8 Eh. The force proof rejected the state. RKS
def2-TZVPD water clusters passed under the original gate.

## Decision

Apply the same elementwise maximum to the density difference expressed in
the symmetric Löwdin metric. This measures the error in orthonormal
coordinates, where near-dependent AO directions have their physical metric
weight. A prepared symmetric orthogonalizer supplies the root via R = S X.
The two legs use R and its transpose to preserve the congruence in finite
precision. Detached host proofs can form the root once from the overlap
spectrum. The existing 1e-10 overlap cutoff rejects the basis below the
threshold. The accepted proof has full rank and discards no directions.

The reconstruction threshold stays 1e-8 in the absence of a stationarity
allowance. With an allowance it is still the smaller of that allowance and
the requested density tolerance. A canonical fixed-point probe applies the
same metric with its existing tolerance. The value preserves the established
absolute resolution in an orthonormal basis, including the identity case.
Loosening the AO threshold or iterating past the observed floor would couple
admission to the basis conditioning or add closure work.

## Invariants

The AO reconstruction and fixed-point RMS, noncanonical fixed-point
maximum, AO commutator, electron trace, idempotency, eigenframe and MO
canonical errors, energy, response eligibility, and correction limits keep
their existing policy. Device proofs retain the root and transformed
difference on device and stage the existing compact packets. Both CUDA
workspaces charge one additional square matrix.

## Evidence and revisit conditions

The native tests specify analytic diffuse-direction and amplified-direction
defects, identity-metric verdicts, and host/CUDA acceptance. H100 qualification
of this change is pending. Rerun the exact TEMPO endpoint and the RKS water
controls with the pinned physical model and grids. Compare complete forces
against an independently converged same-grid reference and record endpoint
time, added product work, and the proof diagnostics. Revisit if those force
comparisons fail, host and CUDA disagree outside a rounding neighborhood of
the unchanged limit, the extra matrix or products materially affect endpoint
capacity or time, or the overlap policy begins admitting a reduced subspace.

## References

- [Final-state acceptance contract](../../../../docs/developer/df_final_state.md)
- Source baseline `99443e1d8`
