# perf(cuda-df): select packed-single storage for compact range-separated DF

Keep the full-range J/K tensors and the admitted erf tensor in the existing
packed-single storage when the two owners fit through SCF and stationary
forces. The stored layout follows the prepared owner. A fitted erf response
refusal preserves the primary fit and the existing exact correction.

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

## Complete-call evidence

On H100, alternating cold fitted energy-and-force calls measured
215.185 ms at L3 and 217.088 ms at L5 of mean saving across paired
medians when packing both radial owners. All eight fitted controls
at each level exceeded repeat spread. Each comparison passed the
independent operator-matched checks with the same route, convergence
and physical Fock counts. These timings come from the Automatic
versus both-packed comparison in `receipts/both-packed-stack/`.
The diagnostic binary `de081a8dd` used base `562716ab8` with #3575,
before #3577 and #3579.

#3579 compresses the retained rows of a resident packed rank-deficient
erf tensor and can promote an unbudgeted streamed fit. This rule
selects packed-single for an otherwise dense resident fit. The two
mechanisms share the existing metric eigensolve, cutoff and response.

## Validation

The host probes cover the shell and size boundaries, the explicit contracts
and a one-byte-short joint quote. Compare both owners, rank, packed
generation, exact-correction reuse and the analytic force on registered
off-block H100 controls. The existing packed-single centered-displacement
regression on ωB97M-V water at 24 AOs with explicit storage covers the
packed-single layout. That case sits outside this Automatic rule.

The rebased combined Automatic H100 build `2dd4c24db` was used for
selection and oracle checks only. It selected packed-single for both admitted
radial owners and stored the erf retained modes. On response refusal, it
materialized the fitted primary and used the established exact correction
and force. The rank, route, physical work and independent energy and
force checks passed on both grids.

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
  regressions retain their current tolerances. The qz pre-commit and
  pytest commands and results are in `receipts/pr-tests/A/`.

## Refs

#3520, #3575, #3579

🤖 Generated with [Claude Code](https://claude.com/claude-code)
