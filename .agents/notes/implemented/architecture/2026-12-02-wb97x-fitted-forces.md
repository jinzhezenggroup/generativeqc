# Decision: Bind WB97X RKS analytic forces to both fitted radial owners

Status: implemented
Date: 2026-12-02

The native stationary controller already accepts separate full-range and erf
DF gradient sources. Use the prepared radial operators from the converged
energy to form the SR and LR exchange gradients. Each fit retains its own
first-order three-center and metric response. The LR owner may borrow the final
occupied factor, while the full-range projection stays with its own provider.

The allocation-free force quote combines the representation-aware stationary
capacity and both fitted-provider envelopes. Its admitted shape is all-electron
spherical orbital shells through d, a spherical explicit auxiliary through g,
and strict-FP64 RKS on the fused order-3 grid. The actual prepared force requires
both metrics to admit response at their configured cutoff. Geometry replay
rechecks that capability on the rebuilt owners. Energy remains usable when a
metric cannot be differentiated.

The opt-in CUDA regression uses spherical water/6-31G(d) with the complete
def2-universal-JKFIT auxiliary. It checks native minimum-capacity replay and
geometry replacement with the CUDA allocation ledger, without Python force
orchestration.

[The WB97X LR metric-response fallback decision](2026-12-03-wb97x-lr-metric-response-fallback.md)
adds an exact LR route on initial preparation when only erf response is refused.
