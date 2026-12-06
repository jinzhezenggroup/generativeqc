# Select packed-single storage for compact CUDA range-separated DF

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
216.886 ms and 216.091 ms of mean paired saving when packing both
radial owners at the two grid levels. All eight fitted controls
at each level exceeded repeat spread. Each comparison passed the
independent operator-matched checks with the same route, convergence
and physical Fock counts.

#3579 compresses the retained rows of a resident packed rank-deficient
erf tensor and can promote an unbudgeted streamed fit. This rule
selects packed-single for an otherwise dense resident fit. The two
mechanisms share the existing metric eigensolve, cutoff and response.

## Validation

The host probes cover the shell and size boundaries, the explicit contracts
and a one-byte-short joint quote. Compare both owners, rank, packed
generation, exact-correction reuse and the analytic force on registered
off-block H100 controls. The existing packed-single centered-displacement
regression covers consistency with the DF energy.

The rebased Automatic H100 build selected packed-single for both admitted
radial owners and stored the erf retained modes. On response refusal, it
materialized the fitted primary and used the established exact correction
and force. The rank, route, physical work and independent energy and
force checks passed on both grids.

## Refs

#3520, #3575, #3579

🤖 Generated with [Claude Code](https://claude.com/claude-code)
