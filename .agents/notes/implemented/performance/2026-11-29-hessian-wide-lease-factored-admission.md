# Decision: Admit HORM-size dense CUDA Hessians under the explicit wide lease

Status: implemented
Date: 2026-11-29

## Problem

The pre-#3342 H100 pilot refused all 16 HORM cases under the explicit wide
dense profile. The initial affine nuclear grid work exceeded `2^34` terms.
The 65–96 AO factored retry now admits 36160-type grids under #3342, which
sizes the required adjoint allowance from the shared grid arena. Samples 24151
and 6482 still exceed the factored affine-term limit. Sample 946 clears the
grid retry and needs 151,036,320 spatial AO jet values against a geometry cap
of 134,217,728. The ordinary exact J/K canonical census exceeded the 100,000
source limit, and the screened retry returned an empty certificate.

## Decision

Apply #3342's shared-grid adjoint allowance in the restricted 65–96 AO
semilocal grid retry. Under the explicit wide dense lease, raise the factored
affine-term limit to `2^37` and the moving-geometry limits to `2^29` jet values
and `2^31` AO primitive terms.

Exact J/K preparation uses the ordinary caps first. An eligible dense-only
canonical source refusal takes the existing screened retry with its omission
certificate and replay bounds. If those routes do not admit J/K, the explicit
wide lease can retry unscreened for full-range Direct on the 65–96 AO factored
grid retry. This last attempt widens the complete canonical census and the
primitive, projection and reduction bounds. It uses 4096-source tiles, a
384 MiB batch workspace cap and a 96 MiB projection tile cap.

## Invariants

The wide lease preserves either successful ordinary route, including certified
omissions and replay. The wider unscreened caps apply only to the full-range
Direct fallback on the factored grid retry. A successful screened plan owns
its frozen table and its arena charge. Before attempting the wide fallback
after a screened refusal, release the unused table and return its charge.
The existing planners enforce work and memory bounds, select bounded fallbacks
and refuse requests that exceed them. All routes use the same numerical methods,
physical checks and response tolerances.

## Rejected alternatives

- A Cartesian basis changes the orbital space and the matched spherical
  calculation. The certificate builder returns an empty set for spherical
  bases. The derivative envelope covers s and p shells, so it supplies no
  bound for a pair containing a d shell in the Cartesian representation.
- Wider source tiles, a 2 GiB batch workspace, a 512 MiB projection cap and
  a 512 MiB frozen-exact cap increased sample 946 endpoint time from 53.7 s
  to 65.2 s in the batching follow-up. Exact primitive work rose 48.6%,
  exactly the census without anchor recovery. The larger caps most likely
  admitted retained window sources, which refuse the source-major dense sweep.
  The receipt does not record the route.

## Evidence

The pilot ran on one H100 with B3LYP/6-31G* spherical, Direct FP64 and the
Treutler level-3 grid. The 16 cases span 8–15 atoms, 72–96 AOs and roughly
99,000–169,000 grid points. The calculator request used `device_bytes=64 GiB`,
`grid_budget_bytes=32 GiB` and `integral_budget_bytes=16 GiB`. Python resolves
the native device cap from that lease.

Master `bf0b29d30`, which includes #3342 and #3340, admits 0 of 16 cases. Five
stop at moving-grid geometry admission and eleven at the factored affine-term
limit. This change admits all 16 at the same base. Warm SCF plus Hessian takes
53.7 s for 946 and 228.8 s for 24151, and 53.7–228.8 s over the cohort. Without
the lease, both builds refuse 946, 36160, 24151 and 6482 at the same gates.

The raw Hessians match the original pre-rebase branch (`330c6ca10` on
`5ed5fd4b5`) to at most `2.4e-13 Eh/bohr^2`, with identical work counters. That
branch was compared with GPU4PySCF 1.9.0 on the same card with matched settings
(`cphf_grids = grids`, `grid_response = True`, `conv_tol_cpscf = 1e-10`):

- Per case, the maximum absolute Hessian difference ranged from `1.65e-7` to
  `1.94e-6 Eh/bohr^2`.
- Raw asymmetry was at most `3.8e-10`, and the translation residual at most
  `4.9e-10`.
- There was no OOM. Sampled peak device use was below the lease.

These measurements support admitting the tested shapes. They are not a
performance result.

The 37 other pilot molecules have more than 96 spherical AOs. They stay refused
at grid admission because the 97–256 AO wide route admits PBE and r2SCAN only.

## Revisit when

Revisit the census and tiling policy when there is a certified d-shell
derivative envelope with spherical projection bounds, or when source-matched
endpoint measurements identify a cheaper bounded exact schedule that meets the
same numerical gates.

## References

- [Required XC adjoint capacity (#3342)](2026-11-30-required-grid-adjoint-capacity.md)
- [Native CUDA Hessian admission](../../../../docs/developer/dft_hessian.md)
- [Performance qualification](../../../../docs/maintainer/performance_engineering.md)
