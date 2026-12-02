# Decision: Native ownership of automatic recycled RHS scheduling

Status: implemented
Date: 2026-12-02

## Problem

The built-in CPU RKS LDA/PBE response path selected the recycled multi-RHS
strategy by default, but Python still owned rank assessment, per-RHS admission,
projection/update sequencing, and the loop that invoked the native single-RHS
GMRES owner. The existing native recycle-vector owner therefore did not close
the production controller lifecycle.

## Decision

Add a synchronous additive C ABI that owns the automatic recycled schedule for
eligible host FP64 requests. The native response owner now runs RHS rank
diagnostics, bounded workspace admission, recycle projection/replacement, and
the ordered per-RHS GMRES loop. Existing method/operator callbacks and lease
validation remain borrowed Python callbacks; no physical equations, symmetry,
or device execution are inferred by this generic CPU controller.

Automatic native admission is limited to C-contiguous aligned FP64 data, a
host operator with no resident/device workspace, no caller-supplied recycle
space, no solution consumers, and either no preconditioner or the qualified
diagonal preconditioner. Explicit recycle ownership, resident/device engines,
foreign layouts, and consumer callbacks retain the previous bounded schedule.
An older library without the additive symbol also retains that compatibility
path; once the symbol is selected, any native failure propagates without retry.

## Invariants

- Every solve keeps the existing nonsymmetric GMRES equations and true-residual
  convergence gate; recycling changes only the initial guess and retained
  numeric vectors.
- The call-local recycle owner retains no input/callback pointers and is
  destroyed before return. Publication copies expire independently of native
  staging and recycle storage.
- The caller's immutable RHS allocation is charged before native entry. Native
  numeric admission covers rank workspace, staging, recycle projection and
  replacement reservations, active GMRES storage, and retained solution/basis
  publications. Physical operator/provider storage and callback bookkeeping
  remain separately accounted.
- Reference/model validation runs at native sequence boundaries, including
  zero-action and workspace-refused requests.
- The RHS rank diagnostic uses the shorter matrix axis for Jacobi sweeps and
  keeps the absolute singular-value cutoff. Pair norms and normalized inner
  products keep a large unrelated RHS from hiding dependent small columns by
  underflow. Transposition does not change the workspace reservation.
- Missing additive ABI is compatibility; a selected ABI's rejection is not a
  reason to retry Python numerical work.

## Evidence

- Native response SDK execution covers a nonsymmetric exact solution, an
  independent true-residual check, rank-deficient/zero RHSs, recycle reuse,
  workspace refusal before physical actions, invalid ABI/initial-guess refusal,
  and publication-failure summary rollback.
- Targeted Python response cohort on master `8af041c4d`: 246 passed across the
  recycled/sequential controllers, recycle-owner, Krylov, and operator tests.
- Public Python LDA-RKS HVP path: one native recycled-controller call, no
  Python per-RHS `solve` loop, true residuals below `1e-9`, and HVP values
  matching the independent blocked response path within `2e-8` Hartree/Bohr².
- The native SDK test passed after compiling `c_api_response.cpp` with
  `sccache 0.16.0` and linking the isolated object against the existing CPU
  library. Public endpoint validation used a temporary C API overlay
  (`059db68ffa70131d1889f42b9c9656458c383b253a903ce5b31ff95771ed87c4`)
  over the read-only combined library
  (`9483284dd68be3abce96c2f0cd34c67e8a3097d1520ee51d3756f8dce3989be5`).
  The HVP gate passed for built-in LDA-RKS; its PBE parameter is deliberately
  skipped by the focused test. No shared source or build artifacts were modified.

## Consequences

Python retains scientific callback execution and data marshalling, while the
native response owner now controls the complete recycled solve schedule. The
new workspace summary is a response-numeric bound, not a whole physical
endpoint memory receipt. No speedup is claimed by these correctness tests.

## Revisit when

Broaden admission only after the relevant provider/resident lifecycle and
whole-endpoint resource budgets have explicit qualification. Benchmark any
performance claim over complete public endpoints with matched scientific work.
