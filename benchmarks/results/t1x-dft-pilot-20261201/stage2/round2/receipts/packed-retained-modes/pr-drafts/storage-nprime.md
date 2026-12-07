# perf(cuda-df): select packed-single storage for compact range-separated DF

## Complete-call evidence

Cold, untraced complete energy-and-force calls on H100 compared
`0207d7211` with master `a0db0526f`. Packing saved a mean 217.967 ms
at L3 and 215.347 ms at L5 across fitted paired medians. The mean
repeat spreads were 24.212 and 48.936 ms, with all eight controls
above their own spread at each level. On the exact-erf correction
controls, the packed primary saved 94.404 and 85.004 ms, with 12 of
13 controls above spread at each level. The same calls passed the
independent operator-matched checks and preserved the route,
convergence and physical Fock counts.

An earlier diagnostic comparison measured 215.185 and 217.088 ms
for packing both radial owners. It
used `de081a8dd` on base `562716ab8` with #3575, before #3577 and
#3579.

#3579 compresses the retained rows of a resident packed rank-deficient
erf tensor and can promote an unbudgeted streamed fit. This rule
selects packed-single for an otherwise dense resident fit. The two
mechanisms share the existing metric eigensolve, cutoff and response.

Keep the full-range J/K tensors and the admitted erf tensor in the existing
packed-single storage when the two owners fit through SCF and stationary
forces. The stored layout follows the prepared owner. A fitted erf response
refusal preserves the primary fit and the existing exact correction.
The selection copy-out also publishes the executed Direct geometry-only
Rys count in ordinary results. It copies host state without device
synchronization.

## Scope

Singleton, restricted, strict-FP64 CUDA DF with all-electron spherical
orbital shells through d and auxiliary shells through g. The range is 64–124
orbital AOs and 376–761 auxiliary functions, with an explicit limit below
1,024. A fitted full-range J/K owner must have a concurrent erf exchange
owner. The primary proposal requires full rank. The erf proposal requires
admitted rank-deficient response.

Automatic considers packed-single when its existing plan would retain a
full dense tensor. The joint quote includes the primary and the larger of
the fitted or exact correction, stationary response and the final occupied
projection. Quote, rank or allocation decline leaves the incumbent
selection or the original exact correction, as appropriate.

Nonlocal correlation, a caller DF budget, explicit layout or capacity,
Direct, unrestricted and fleet calls, standalone RI-JK, global hybrids
and out-of-envelope shapes keep their existing selection. The metric uses
the same eigendecomposition, 1e-10 × λmax cutoff and response
decision.

## Validation

The host probes cover the shell and size boundaries, the explicit contracts
and a one-byte-short joint quote. On H100 controls outside the evaluation
cohorts (off-block), we compared storage selection for both radial owners,
retained rank, packed generation, exact-correction reuse and analytic
forces. The existing packed-single centered-displacement
regression on ωB97M-V water at 24 AOs with explicit storage covers the
packed-single layout. That case sits outside this Automatic rule.

The earlier combined Automatic H100 build `2dd4c24db` used traced
selection and oracle checks. It selected packed-single for both
admitted radial owners and stored the erf retained modes. On response
refusal, it materialized the fitted primary and used the established
exact correction and force.

The following maxima come from the plain timed energy and force
records on master `a0db0526f` (M), storage selection `0207d7211` (A),
the tile and Vxc change on top of A `112707e0f` (AC), and the force
panel change on top of AC `3e8dc193c` (ACB). Each oracle column covers
both arms of its pair.

| Comparison, both levels | Plain ΔE (Eh) | Plain ΔF (Eh/Bohr) | Oracle ΔE (Eh) | Oracle ΔF (Eh/Bohr) |
| --- | ---: | ---: | ---: | ---: |
| AC vs M, fitted | 7.617018e-11 | 8.171197e-11 | 6.245415e-9 | 4.796858e-6 |
| ACB vs M, fitted | 7.617018e-11 | 8.170609e-11 | 6.245415e-9 | 4.796858e-6 |
| A vs M, exact | 7.389644e-13 | 2.273204e-11 | 1.626290e-10 | 5.102476e-6 |

Untimed checks on `3e8dc193c` reproduced master selection on all four
Direct control-levels and six synthetic exclusions. The Direct copy-out
matched the executed Rys counts on every control. Direct oracle maxima
were 1.502372e-10 Eh and 4.728341e-6 Eh/Bohr. All 16 ordinary stream
records published the execution selection and route, covering Direct,
fitted DF and the exact correction after DF response refusal.

## Tests

- New `tests/python/test_compact_range_df_storage.py` compiles
  `tests/native/compact_range_df_storage_probe.cpp`. It exercises the
  size and shell limits, all-electron and resource contracts, required
  owner pair, primary rank, checked quote overflow, and the one-byte-short
  fallback. It also checks how the ordinary result distinguishes an absent
  fitted owner, a dense owner and the submitted exact erf action.
- `tests/python/test_lr_df_admission_failures.py` updates the host
  fixture for the singleton plan and optional packed-rank argument.
  The existing refusal, cap and cleanup assertions still execute.
- The existing range-separated DF, compact-admission and storage
  regressions retain their current tolerances.
- At `0207d7211`, pre-commit passed on all changed files and the affected
  qz CPU suite passed 138 tests. The suite skipped 48 CUDA-device cases.

## Refs

#3520, #3575, #3579

🤖 Generated with [Claude Code](https://claude.com/claude-code)
