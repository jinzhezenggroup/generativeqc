# Prepared KS execution policies

These rules describe how a prepared KS owner schedules and retains work after
[model and grid selection](../user/ks_options.md). The options apply to the
same discrete electronic model; see [KS diagnostics](ks_diagnostics.md) for
resolved tiles, final-state checks and executed iteration work.

## SCF and force tile policies

`KsOptions.tile_points=None` (the default) selects SCF AO/grid/XC panels during
native preparation. Ordinary CUDA semilocal XC, including direct/global-hybrid
and unrestricted calculations, uses **1024 points** without a local profile,
minimum system size or GPU FP64-throughput restriction. CPU retains 256.

For device-fused strict-FP64 restricted pure GGA with density fitting,
an unconstrained CUDA calculation uses 2048 SCF points when the grid has
at least 524288 points, the basis has at most 256 AOs, and a full-rate FP64
matrix device has at least 1 GiB free. This doubles the points per SCF
launch while keeping each four-component AO panel within 16 MiB.
For repeated strict fitted GGA evaluations on the same geometry, the CUDA
owner can retain the selected FP64 AO values and derivatives on device.
This requires the full set of panels to fit both a 6 GiB allowance and
one eighth of currently free device memory. Tighter capacity uses the
same tile evaluator at each iteration.

Numeric capacity promises, active resource ledgers and reference-memory budgets
also retain 256. An automatically enlarged owner that cannot allocate storage
retries preparation once at 256; other failures propagate. A positive integer
always preserves the explicit SCF request.

Larger automatic nonlocal CUDA SCF tiles require unconstrained, device-fused FP64 RKS
with gradient-dependent XC, full-rate FP64 matrix acceleration and at least
1 GiB of free device memory. Below 512 AOs, Direct and fitted owners use
1024 SCF points at any grid size within this domain, with no application
precision budget. Their automatic force tile stays at 256. At 512 AOs and
524288 grid points or above, fitted owners use 512 SCF points and Direct owners
use 1024 SCF points when the force tile is also automatic. Other nonlocal
SCF owners default to 256. The SCF tile sizes AO panels on both XC grids when
separate quadratures are used. Resident VV10 pair work is scheduled independently.

`force_tile_points` independently bounds CUDA stationary-force batches. An
explicit bound is a positive signed 32-bit point count, subject to the force
owner's working-storage and work limits. When omitted, an explicit SCF tile is
inherited. With automatic SCF,
ordinary CUDA semilocal XC defaults to 1024 force points, including the
compact fitted GGA schedule with 2048 SCF points.
Nonlocal large strict-FP64, gradient-dependent RKS owners, both Direct and
density-fitted, independently use 1024 force points on compute capability 8 or newer.
This requires the same AO/grid
size and free-memory thresholds, all-electron basis shells through d, at least 48
atoms, native stationary admission and no resource promise. Other owners use
256. An automatic force owner that exceeds an allowance or cannot allocate
storage drains its controller and retries once at 256 with the same final-state
token. Explicit bounds never silently shrink. CPU execution uses the SCF tile.
Neither control changes quadrature, precision or screening thresholds.
The native stationary force executor may retain phased Becke pair panels when
the chosen tile fits its device budget and CUDA launch limits. This does not
require the small-system cooperative kernel to be available. If the panels do
not fit, the same force uses the bounded geometry path.

An explicit force tile can still differ from the SCF tile:

```python
options = KsOptions(
    grid=GridSpec(radial_points=48, angular_polar=16, angular_azimuth=32),
    tile_points=256,
    force_tile_points=1024,
)
```

Larger tiles reduce submission/map counts but can include more local AO
summands. They are not universally faster, and map reservation bytes are not
complete endpoint peak memory. The complete force arena and nonlocal sub-budget
still apply; a request below the required memory fails admission. When the
composite CUDA force owner uses separate grids, the semilocal grid is admitted
by the combined capacity plan, while the dense pair-work bound applies only
to the grid used for VV10/rVV10. A tile bound
may be clamped to the available grid point count. Explicit SCF tiles are preserved. Generated CUDA fallback owners also
honor an explicit force tile; without one they retain their existing force
planner. C and C++ callers set `generativeqc_ks_options.force_tile_points` or
`KsGrid.force_tile_points`; zero selects the force policy described above.
For the SCF tile, C/C++ zero requests automatic selection.
Resource budgets and the existing dense/local-AO admission remain authoritative.
Use a new prepared owner when changing the tile, and inspect the actual
`ks_diagnostic.tile_points` rather than assuming the requested route ran.

See [complete tile qualification](../maintainer/pbe0_xc_tile_qualification.md)
for paired E+F validation and the limits of the retained configuration evidence.

## Compatibility forces on CPU

When an all-electron Direct CPU calculation uses the compatibility force
consumer, its checked numeric inventory must fit the 256 MiB additional host
budget before state export. Orbital angular support and the primitive and grid
work budgets still apply; passing the host quote alone does not admit execution.

## CUDA Direct integral forces

Full-range exact-Direct FP64 force workers use generated relative-coordinate
responses by default for angular orders one through five, including separate
and combined J/K and RKS/UKS sources. Unset, empty, `1` and `relative` select
this arithmetic; `GENERATIVEQC_DIRECT_WEIGHTED_FORCE_RESPONSES=0` or an unknown
nonempty value retains the nuclear-coordinate rollback. `ssss`, FP32 and
long-range roots are unchanged. See the
[compiler and finite-fallback contract](../developer/weighted_eri.md#relative-coordinate-force-responses).

Eligible pure-Coulomb sources also use exact complete-pair projection by
default. `GENERATIVEQC_DIRECT_FORCE_PAIR_SEPARABLE=0` disables only that
preference; see its [admission and prepared-identity contract](../developer/weighted_eri.md#complete-pair-direct-force-projection).

Independently, qualified full-range exact-Direct restricted FP64 force producers
with at least 384 public AOs automatically request relative-response order-six
reuse and guarded pure-J density-first contraction in orders six/seven. The
method authenticates the actual J/K source and resident final-density token,
not a functional name. Pure J permits independent D4/gCP terms; nonzero
exchange, bilinear seeds and partial AO masks retain component contraction.
The WB97M-V Direct owner also qualifies: its full-range J plus exact global-hybrid
K traversal uses the same schedule while its long-range K correction keeps its own
traversal. HF, UKS, fitted, ECP, other RSH, other nonlocal and D4-hybrid consumers
keep their previous order-six/seven defaults. All resource and
derivative-capability guards remain.

`GENERATIVEQC_DIRECT_SPD_FORCE_DOMAINS=0` forces the incumbent schedule.
Explicit `=1` or `=spatial-reuse` selects the earlier spatial consumer;
`=relative-reuse` shares relative responses without density-first contraction,
and `=relative-density` also requests the guarded factorization. No selector
bypasses admission. Unset or empty selects the automatic policy; other values
retain the incumbent. Both independent preferences are captured when preparing
the force owner, so changing either requires a new prepared owner. Screening,
source/atom accumulation, order-eight and mixed-f fallback semantics remain.

See the [order-six/seven default decision](../../.agents/notes/implemented/performance/2026-10-17-direct-force-default-promotion.md)
and [low-order default decision](../../.agents/notes/implemented/performance/2026-10-17-weighted-relative-force-responses.md)
for qualification boundaries and retained alternatives.

## CUDA final-state validation

Native CUDA KS automatically requests resident final-state matrix products
for these strict-FP64 restricted producers:

- Full-range exact-direct global hybrids with at least 384 AOs. The signed
  exchange coefficient and Direct J/K operators, not a functional name such as
  PBE0 or B3LYP, determine eligibility.
- All-electron full-range Coulomb-only models using exact-direct or
  density-fitted J with at least **544 AOs**.
  This includes eligible r²SCAN-3c owners; their separate D4/gCP corrections
  remain part of the complete endpoint. The stationary-energy repair and its
  source-matched complete-endpoint qualification replace the temporary
  1088-AO exact-direct hold; the historical failed cohort remains rejected.

Resource and live-generation checks still require the matrix-library handle,
charged packets and no previously published stationary W/total-D lease. Smaller
pure-J owners, UKS, fitted-exchange, RSH, ECP, nonlocal, mixed and unclosed
incremental consumers are not admitted by the new pure-J policy.

`GENERATIVEQC_CUDA_KS_DEVICE_FINAL_VALIDATION=0` forces the reference route.
Explicit `=1` requests the resident route outside the automatic scope, but does
not bypass resource, identity, lease or numerical gates. Unset selects the
automatic policy; other values are errors. This changes only execution of the
shared strict proof: scientific acceptance gates, dense host exports and the
orbital-energy expression for KS weighted density remain unchanged.

Ordinary strict-FP64 all-electron exact-direct pure-J CUDA KS can hold an
already stationary density while rebuilding the complete physical F[D] to
confirm a failed energy gate. Density change and both physical residual norms
must already pass their original thresholds. The fresh energy must still pass;
this neither replays a cached energy nor changes convergence or iteration limits.

See the [default-selection decision](../../.agents/notes/implemented/performance/2026-10-11-default-pbe0-resident-final-validation.md)
and [stationary pure-J energy confirmation](../../.agents/notes/implemented/numerics/2026-10-16-stationary-pure-j-energy-confirmation.md)
for their evidence and limits.

(ks-incremental-jk)=
## Incremental Direct J/K

When both incremental selectors are **unset**, normal CUDA Standard FP64
full-range Direct global hybrids automatically select bounded incremental
J/K proposals for an eligible cold or moved solve. The hybrid domain starts at
64 public AOs and 2 atoms and requires an
all-electron restricted through-d basis, the canonical default grid and
qualified energy `1e-9`, density `1e-5` and screening `1e-12` controls.
The real Direct producer and complete physical/canonical final-state proof
remain authoritative. A moved solve qualifies when the prepared batch
materializes its own last converged resident density before rebuilding for
the new coordinates. The first Fock builds a full-density anchor at the new
geometry, and the solve establishes a fresh physical energy history.
Restricted pure-Coulomb PBE and r2SCAN owners (including r2SCAN-3c) also admit
this cold policy from 512 public AOs and 48 atoms under the same
all-electron, through-d, default-grid, FP64 and resource guards. They use the
existing bounded proposal controller and retain the full-density energy pair
and canonical closure. There is no fixed upper atom or AO cutoff for either
operator. Automatic mode uses incremental storage only when it fits in at most
one sixteenth of the observed free device memory remaining after the known
ordinary SCF and XC arenas. If it does not fit, or its arena allocation fails,
the solve retains ordinary full-density builds.
Native initial guesses, including the default Hückel guess, remain cold solves;
supplying their density internally does not make them imported warm states.

Same-owner frozen-density Warm retains its one-full-Fock proof. Imported
seeds, an active public resource ledger, Fast, DF, UKS, range/nonlocal
and hybrid D4 owners, strict custom settings and unqualified geometry/size/resource
domains keep the previous execution. Pure-Coulomb D4 composition does not
change the eligible electronic operator. Set
`GENERATIVEQC_KS_INCREMENTAL_DIRECT_JK=0` (or `off`) to turn off the
automatic choice; a present legacy selector also prevents automatic
admission. Explicit `1/on` retains the broader experimental capability checks
and the existing OR semantics between both selectors. Timing an incumbent
control therefore requires an explicit `0`, not merely an unset selector.

Fast retains its application precision policy and strict final-state validation;
DF retains its fitted J/K provider. Neither automatically selects this Direct
incremental controller. Explicit incremental `1/on` still rejects these
incompatible precision/provider combinations rather than overriding their
scientific contract.

When the final-state proof requires canonical orbitals, it checks the largest
element of the reconstructed density difference in the symmetric Löwdin metric.
The AO density RMS and physical commutator still have their own limits. See
[the final-state contract](../developer/df_final_state.md) for the tolerance
and overlap policy.


The benchmark-only `GENERATIVEQC_KS_INCREMENTAL_DIRECT_JK=1` (or `on`)
selector is not supported by public KS resource planning. The current inventory
does not account for its additional anchor/delta storage and final-closure
history. `estimate_ks_resources` and `Calculator.estimate_resources` return an
unsupported plan; `require_feasible()`, budgeted execution, and preparation with
an ordinary precomputed plan reject it before native preparation. The legacy
`GENERATIVEQC_PBE0_INCREMENTAL_DIRECT_JK` selector has the same planning limit.
Both switches must be unset, `0`, or `off` for ordinary resource planning;
setting the generic switch to `off` does not override an enabled legacy switch.
Other spellings are invalid, matching native validation.

Explicit experimental execution without a `resource_budget` or `resource_plan`
remains available under the native strict-FP64 exact-direct CUDA eligibility
checks. It has no whole-calculation capacity guarantee. CPU, mixed-precision,
and density-fitted execution remain excluded from incremental mode, and the
legacy selector retains its PBE0 RKS restriction. The public planning guard is unchanged: automatic admission refuses an active
resource ledger rather than allocating unaccounted incremental anchor/closure
storage.

Explicit screened incremental builds outside the bounded Standard proposal
policy retain the last full-density J/K anchor: every
delta is relative to that density, and does not replace the anchor with another
screened reconstruction. This prevents screening omissions from accumulating
through a chain of delta builds without forcing full/delta alternation. The
`GENERATIVEQC_KS_INCREMENTAL_DIRECT_JK_REBUILD_INTERVAL` control sets the maximum
number of delta builds between full refreshes (default 8; 0 disables periodic
refresh). The optional density-RMS gate can still request an earlier full build.
Unscreened exact-linear providers may advance the anchor after each delta.
The `anchor_updates` diagnostic counts those advances, not fixed-anchor deltas.
This explicit fixed-anchor policy remains opt-in and is not a speedup guarantee.
The guarded automatic hybrid KS owner retains its qualified rolling-anchor policy:
at most one delta per full build when proposals are disabled, or the bounded
proposal chain described below when they are enabled.

Incremental solves return to full-density J/K builds once the density-change and
physical-residual gates are satisfied, even if the energy-change gate is not yet
satisfied. This full-density energy refinement keeps the original DIIS history
and convergence tolerances; it prevents differing full/ΔD screening omissions
from blocking the energy gate indefinitely. Strict full-density physical
finalization remains mandatory. Energy convergence requires two consecutive
full-density builds. For ordinary RKS, the qualifying full-density build is
already the final physical audit; UKS and ECP retain their separate corrective
closure. A fresh solve resets this refinement phase.

All-electron RKS owners on the default grid that qualify for Standard stopping
and complete resident final-state validation can use bounded screened ΔD
proposals. ΔD admission inherits the Standard model and resource guards.
These proposals retain their rolling anchors. The requested rebuild interval
bounds each proposal chain, capped at eight;
zero also selects this finite cap. These operators only propose SCF steps:
screening tolerances are not an accumulated-error certificate. Acceptance still
requires two consecutive full-density energies and the complete physical and
canonical-state proof. The density-change and RMS gates can start full-density
refinement before the AO maximum passes; all gates remain required to finish.
`GENERATIVEQC_KS_INCREMENTAL_PROPOSALS=0` restores the ordinary screened refresh
cadence while retaining the final-state and warm policies; `1` or unset enables
proposals for eligible owners. Other values are errors. Explicit strict
tolerances and owners lacking the required proof retain their ordinary
incremental policy.

Eligible proposals can also use a coarser `1e-9` J/K screening cutoff for at most
the first eight delta builds of a solve, across periodic refreshes. This applies
only to an already screened source whose prepared cutoff is tighter, with MD-J
and, when needed, generated full-range K available. Existing conservative
producer caps, including the MD-J error cap, remain in force. Unsupported providers fall
back to the prepared cutoff. The prepared source is immutable: full builds,
warm calls, final physical proof and analytic forces use the original cutoff.
The proposal cutoff is a convergence heuristic, not an accumulated-error bound.
`GENERATIVEQC_KS_INCREMENTAL_COARSE_SCREENING=0` disables this extra screening
while preserving bounded delta proposals; `1` or unset enables it, and other
values are errors. Other eligible domains require the explicit incremental selector.

For all-electron RKS without range or nonlocal contributions, a validated
density reused internally at the same
geometry follows the ordinary full-density warm path, including its energy
history. Diagnostics therefore report incremental mode as requested but
inactive on that call. Clearing the warm state restores cold initialization.
A changed geometry uses the prepared solver's seed-specific admission above.

## Model binding

When the installed native catalog binds a built-in alias such as
`libxc-rks:PBE0`, Python takes its default functional from the authenticated
KS graph. A changed grid or tile keeps that graph. A recognized alias rejects a
caller-supplied composition; stable native selectors keep their own published
functional declarations and validate them against the bound graph. Catalog
misses, older libraries without graph discovery, and offline requests resolve
through the compiler. An inconsistent native graph receipt raises an error.

The complete options are included in resource identity and Python prepared
model identity. Resource estimates use the actual grid dimensions and tile,
including native radius-table storage. A replaced functional/grid/tile model
requires a new prepared object before a warm density, DIIS history, or cached
physical result can run. Compatible coordinate changes keep the existing
native rebuild and spin-normalization path.

The C ABI appends a nullable `ks_options` pointer to
`generativeqc_method_descriptor`. A missing tail field or `NULL` selects defaults.
`generativeqc_ks_options_version()` reports support without creating a context.
Version 1 is the original grid/tile prefix, version 2 adds explicit semilocal
scales/full-range exchange, and version 3 adds the XC execution schedule. Version
4 appends the compiler-resolved self-consistent execution selector: spin-channel
count and semilocal primitive family. The complete v3 layout, including its
trailing padding, is preserved before the v4 fields. Modern Python callers derive
those v4 fields from `MethodIR -> KsExecutionPlan`; native CPU/CUDA execution no
longer chooses RKS/UKS or the LDA/PBE/r2SCAN family from the public method ID. Old
v1/v2/v3 callers retain a narrow legacy selector fallback. The PBE-D4 correction
is retained in the snapshotted plan alongside the semilocal execution selector.

Python negotiates the highest supported descriptor version. Composition and
host-unfused scheduling still fail closed when an older library cannot represent
them. For the append-only ABI rationale, see the
[compatibility decision](../../.agents/notes/implemented/compatibility/2026-09-21-ks-v4-append-only.md).

Use the [KS grid descriptors](../reference/ks_grid.md) for grid counts,
version-specific fields, and radius tables. An explicit SCF tile is positive;
zero requests automatic sizing. Preparation copies
the descriptor and all pointees. Caller storage can be released or modified as
soon as prepare returns. Other method families reject an attached KS option.
Older libraries remain usable for default KS models; Python rejects custom
options if the version query is unavailable.
