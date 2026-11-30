# Decision: Admit restricted PBE0 in the shared Direct CPU KS lease

Status: implemented
Date: 2026-11-29

## Decision

Recognize only the native named restricted PBE0 identity, in addition to the
existing semilocal whitelist. The ordinary dense Direct provider retains one
full-range ERI array; PBE0 contracts J and K against that same array. Its
prepared stationary force sources already share the existing spin-aware frame,
orbital/XC workspace and bounded shell derivative envelope. Admission does not
replace the independent prepared force capability check or change either source.

Ordinary native Direct PBE0 RKS honors an explicit energy-only quote without
changing the unqualified or no-argument planning defaults. A prepared
energy-only plan defaults to energy replay and rejects an explicit force
request rather than allocating unquoted derivative storage.

## Boundaries and validation

Keep fitted, packed, ECP, range-separated, nonlocal, corrected and non-FP64
contexts outside this lease. Do not infer qualification for another functional
or spin from this inventory. The runtime reservation is not an RSS cap.
`test_native_direct_cpu_ks_host_pool.py` checks the exact and one-byte-short
limits, warm replay, release, and a finite-difference force; the independent
PySCF check in `test_treutler_endpoints.py` uses separately built quadrature,
SCF, and analytic gradients on water, and forbids Python force substitution.

## References

#2227; #3225; `docs/user/ks_options.md`.
See the [standard hybrid extension](2026-11-29-direct-cpu-global-hybrid-host-leases.md)
for the additional identities qualified after this decision.
