# Decision: Size the full-DF frame derivative from its endpoint budget

Status: implemented
Date: 2026-11-30

## Problem

The full RI-JK HF nuclear response reserved half the remaining correlated
endpoint budget, then clipped that reservation to 1 GiB. The derivative bridge
uses separate host and device ceilings, so this in turn restricted each side to
512 MiB. Tiling cannot make the rank-truncated dense derivative fit once its
fixed metric and fitted-response panels alone exceed the device ceiling.

## Decision

Remove only the absolute clip. Keep half the remaining capacity for prepared
contraction bindings and optional inverse setup, and keep the equal split of
the derivative reservation between host and device. The derivative's actual
budget, rank checks, allocation and tile checks remain independent of that
reservation. In particular, a reservation states an upper bound, not a claim
that its full size is allocated. Do not replace a rejected RI-JK derivative
with the derivative of a four-center Hamiltonian.

## Evidence

Manual RTX 5090 A/B (`srun` job 12578): full RI-JK MP2 energy and force with
the RHF companion, 24 GiB endpoint cap, H2 at z = ±0.713 Bohr, 3-21G (4 AO),
and four uncontracted auxiliary s functions per H (exponents 0.16, 0.47, 1.2,
3.6) each repeated 520 times (4,160 auxiliary functions total). The repeats
cross the storage threshold without imposing a large correlation workload.
The old build refused fixed storage with its 536,870,912-byte device ceiling.
The new build completed in 6.64 s, with four DF nuclear derivative passes at
555,768,608 bytes of device scratch per pass. Each pass processed 17,305,600
metric and 66,560 three-center derivative weights. There is no successful old
endpoint timing to compare.

Uniformly duplicating the auxiliary functions scales the nonzero metric
spectrum uniformly without changing the projected interaction. The independent
PySCF oracle used the unduplicated auxiliary basis and reconverged the
displaced energies. The maximum error across the two energies was 3.6e-14 Ha;
the maximum force error along the bond was 1.63e-12 Ha/Bohr, using central
differences at 0.001 and 0.0005 Bohr extrapolated to zero step.
