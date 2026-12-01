# Decision: Match CUDA r2SCAN stationary admission against the linked catalog

Status: implemented
Date: 2026-12-01

Use the existing selected-backend catalog match for the electronic r2SCAN and
complete r2SCAN-3c graphs instead of resolving a second canonical MethodIR in
the facade. Compare spin and full semantic identity: an r2SCAN-3c match must
include its defining corrections, not merely the electronic recipe or name.
The restricted composite keeps its unsuffixed selector. An advertised catalog
miss rejects the match; only a library without catalog lookup uses the legacy
resolver. This does not change the variational-domain gate, basis admission or
detached correction routing.

Regression coverage includes both spins, altered functional coefficients and
altered correction definitions. The linked CUDA qualification additionally
checks the four real catalog registrations and the public composite endpoint.
On the same CUDA library, the independent r2SCAN-3c analytic suite passed
for both spins, with maximum total energy and force errors of 4.10e-13 Eh
and 1.14e-10 Eh/Bohr. Twelve paired public endpoints per spin (cold, warm,
changed geometry, warm again) preserved item work counts and numerical
outputs. Median changed/control wall ratios were 0.997 RKS and 1.002 UKS;
this is scoped to the tested endpoint and does not establish memory parity.
