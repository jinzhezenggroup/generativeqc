# Decision: Separate the closed-shell control from the broken branch

Status: implemented
Date: 2026-12-02

Issue #1827 is scoped to an executable CPU PBE/STO-3G pilot rather than a full
reaction dataset. H₂ demonstrates two determinants at the same charge and
multiplicity with an inexpensive independent reference and a visible branch
split. The 2.8-bohr control is not a data point in the broken curve. The
runner demands refusal on a cross-regime seed, restarts explicitly at 3.6 bohr,
and uses qualified continuation only within the broken segment. The refusal
does not locate the bifurcation or determine the exact reason for every later
continuation failure.

Use identical fixed-policy molecular quadrature for both implementations, but
solve PySCF from its own branch seeds. Rebuild the moving quadrature at both
displacements and compare two finite-difference steps; a fixed-grid difference
would omit moving-grid forces. The endpoint E/F/spin and neighbor force-work
checks answer different questions, so passing one does not waive the other.

Hybrid real-internal stability is outside this native interface. Do not infer
UCCSD(T)/QZ* acceptance from this pilot or from component availability. A
development H₃ exchange trial with the physical correlation-consistent bases
hit conventional endpoint resource admission and showed an unresolved DZ
force difference in a preliminary independent comparison. Revisit that track
only with source-matched reference/force gates for every constituent and a
bounded runnable endpoint; do not substitute smaller basis spaces under the
published target's name.

Reproduction: `benchmarks/README.md`, PBE H₂ dissociation.
