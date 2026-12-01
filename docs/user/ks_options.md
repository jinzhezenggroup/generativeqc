# Prepared semilocal KS model options

`Calculator(method="lda-rks" | "pbe-rks" | "lda-uks" | "pbe-uks",
ks_options=...)` snapshots a `KsOptions` object for CPU and CUDA.
All supported KS compositions default to level-3 Treutler/Ahlrichs radial,
Lebedev angular and NWChem-pruned grids, with Treutler radius-adjusted Becke
partitions. For VV10/rVV10, an omitted nonlocal grid stays at Treutler level 3
even when the XC grid is tightened to level 4; default level-3 XC/VV10 grids
still share their storage. Explicit `GridSpec` v1--v3 XC prescriptions retain
their previous shared-grid behavior unless a distinct nonlocal grid is given. The existing compiler
`FunctionalSpec` and `GridSpec` are reused, with an explicit native SCF
tail/spin domain; a second functional catalog is not introduced.

```python
from generativeqc import Calculator, GridSpec, KsOptions, ResourceBudget

options = KsOptions(
    grid=GridSpec(
        radial_points=64,
        angular_polar=20,
        angular_azimuth=40,
        element_radii=((1, 1.3), (8, 0.9)),  # Bohr, indexed by element
    ),
    tile_points=128,
)
calculator = Calculator(
    method="pbe-rks",
    device="cuda",
    ks_options=options,
    resource_budget=ResourceBudget(host_bytes=1 << 30, device_bytes=1 << 30),
)
print(calculator.ks_options.to_payload())
```

For linked, all-electron FP64 CPU LDA/PBE RKS/UKS, `density_fitting="cpu"`
and `density_fitting="auto"` share the native DF-J force path when Auto
selects that CPU provider. Both support `ResourceBudget(host_bytes=...)`
for energy or energy plus forces.
Use `properties=("energy", "forces")` to quote the force plan, which requires
native prepared derivatives and `ks_export=True` for batch replay. An energy
plan cannot be upgraded to forces. Native preparation checks the modeled host
capacity against the actual orbital and auxiliary systems and retains the
admitted property set for replay. It does not cap whole-process RSS.
The native inventory uses the actual
auxiliary basis, including the same-as-orbital default. One explicit auxiliary
basis currently requires one system per plan. These plans exclude guesses,
corrections, materialized DF derivative diagnostics and second derivatives.

Use `HostResources(maximum_bytes)` with `Calculator.prepare_batch(...,
resource_plan=plan, host_resources=pool)` to share an effective modeled cap
across independent prepared batches in this domain. Each plan still must pass
its own admission; the shared cap additionally covers the sum of all live
retained reservations plus the largest workspace. Setup and replay using the
same cap serialize that workspace, even across different contexts. Different
caps provide no aggregate guarantee. `pool.snapshot()` reports modeled bytes,
not live allocator measurements. Destroying a batch frees its reservation;
closing `pool` only closes the metadata handle and does not revoke live leases.
The same reservation is available to C and C++ single-system and fleet
preparation through the named KS descriptor. Checkpoint/export or other
operations outside the energy/force plan have no capacity guarantee from it.

Prepared batches can also share a host lease for all-electron, strict-FP64,
Direct CPU LDA, PBE, PBE0, and B3LYP RKS/UKS energy plans, including plans
that explicitly request native analytic forces. Pass the matching `ResourcePlan`
and a `HostResources` pool to `Calculator.prepare_batch`; quote force capacity with
`properties=("energy", "forces")`, and use `ks_export=True` for force replay.
An energy-only lease cannot be promoted to forces. Native preparation
recomputes retained and workspace capacity from the actual systems, checks the
per-plan and shared limits, and verifies prepared force capability before
returning. Live leases add retained capacity and share the largest workspace;
preparation and replay serialize that workspace. This modeled reservation
does not cap process RSS.

Ordinary named D4 versions of PBE, PBE0, and B3LYP RKS/UKS add the retained D4
capacity to the same lease, with a separate equal-share dispersion cap. The
budgeted owner cannot create a separate compatibility force correction.
This Direct lease excludes fitted or packed ERIs, ECPs, other hybrids and range
exchange, nonlocal or other dispersion corrections, preliminary guesses, and
incremental Direct J/K. Missing native preparation or force support fails
closed instead of falling back.

The Python batch interface also accepts a shared `HostResources` pool for
all-electron Direct FP64 CUDA LDA/PBE RKS and UKS with through-d shells,
device-fused XC and `initial_guess=None`. Use an explicit resource plan for
`properties=("energy",)` or `properties=("energy", "forces")` and pass it to
`prepare_batch` with the pool. Force plans require native analytic-force
support for every prepared system; an energy-only plan cannot be upgraded to
forces. Force-capable leases charge the native Direct Fock host envelope, the
native stationary AO-map host capacity, and the aggregate force-output extent.
The native owner checks host capacity before copying batch topology or creating
device providers. Hessians, fitted Fock, corrections, response, and compatibility
Python force evaluation are outside this lease.

Budgeted all-electron FP64 CUDA ωB97M-V forces require a native stationary
capacity receipt for every item. Direct and CUDA density-fitted full-range
J/K are supported, with exact, fitted or automatic independent long-range
exchange for the fitted provider. Automatic planning bounds the fitted path
and exact retry without reserving two simultaneously live range providers.
The stationary receipt supports independent atom-dependent XC and VV10 grids
and admits cached or minimum native force workspace.

Budgeted all-electron FP64 CUDA r²SCAN+rVV10 RKS and UKS forces use the
same stationary receipt contract with Direct or density-fitted Coulomb.
The plan includes the separate nonlocal grid and admits cached or minimum
native force workspace only when a receipt is available for every item.

For budgeted ordinary FP64 CUDA density-fitted PBE, PBE0 and B3LYP forces,
the planner uses native stationary workspace only when all items have a
linked stationary receipt. It still includes the fitted Fock envelope. A
missing stationary receipt retains the existing compatibility budget rather
than treating a Fock quote as force admission. This does not extend shared
CUDA host-pool admission to derivatives.

Budgeted all-electron FP64 CUDA fitted LDA and r²SCAN forces also use the
native stationary and fitted Fock receipts. Unlike PBE, PBE0 and B3LYP, these
two fitted models reject a force plan if any prepared shape lacks a native
stationary receipt; a fitted energy quote does not authorize a force fallback.

An omitted functional resolves to `LDA_X+LDA_C_PW` or
`GGA_X_PBE+GGA_C_PBE`, with unit coefficients. RKS resolves an unpolarized
composition; UKS resolves a polarized one. An explicit `FunctionalSpec` must
match those components, coefficients and spin convention. Different names
for an identical composition are descriptive; changed coefficients, exact
exchange, range separation or unsupported domain policies are rejected before
native loading. These energy methods do not advertise arbitrary functional
mixtures or hybrid support.

The effective native domain is
`semilocal-scaled-v1/pbe-spin-c2-1e-18`, documented in
[the SCF domain contract](../developer/xc_scf_domain.md). `FunctionalSpec` retains its
independent interior-reference provenance; that provenance does not silently
replace the native SCF boundary policy. The resolved options record both.
The functional's required ingredients determine AO order: LDA needs values,
GGA needs values and first spatial derivatives. SCF requires scalar energy
and its first derivative for the potential, even for an energy-only output.
Neither route computes tau or higher AO jets.

Completed results expose the resolved grid and physical iteration records in
[`ks_diagnostic`](../developer/ks_diagnostics.md).

Use `GridSpec.treutler(level=3)` to select the default family explicitly;
levels 0--9 are supported for H--Lr. `grid_accuracy="tight"` selects level 4
for XC, but leaves an omitted VV10/rVV10 grid at level 3. Supplying a nonlocal
grid explicitly always takes precedence; supplying the same level-4 grid for
both opts back into the shared-grid path. When an explicitly selected
Treutler XC level differs from 3, omitted VV10 uses level 3 too.
The grid prescriptions are identical for energy and force requests.
Native CUDA Hessian/HVP supports independent grids for the qualified nonlocal
models described in [the Hessian guide](../developer/dft_hessian.md). Other
coupled-response paths and explicit resource-ledger planning do not yet support
independent grids. Fixed element tables
and shell pruning do not depend on geometry or density; points move with their
owner atoms and analytic responses differentiate the adjusted partition.
PySCF is not required at runtime. The pinned numerical tables are from
PySCF 2.14.0; see [third-party notices](../../THIRD_PARTY_NOTICES.md).

Point counts depend on the element. Use `spec.point_count(atomic_numbers)`
instead of `points_per_atom` for this family. No zero-weight alignment padding
is added. Signed Lebedev weights are preserved.

`GridSpec(...)` still constructs an explicit legacy tensor grid. Versions 1
and 2 use rational-Legendre radial and Legendre-trapezoid angular rules, with
an equal-radius Becke partition; version 3 adds `radial-v1` angular pruning.
Their element radii scale radial points and Jacobians. These legacy grids
remain available for reproducibility and elements outside the new table.
Both unpruned and pruned grids support the same radial and polar Legendre
orders (1–512). Azimuth rings require at least three points and must fit the
descriptor's `uint32_t` field. Larger grids still have to fit the full point
count and resource budgets; pruning does not silently clip either axis.

The native descriptor layout is unchanged. Version 4 stores level in
`radial_points` and requires both angular fields to be zero. A null radius
table selects the pinned Bragg radii; an explicit table supplies partition
radii, while radial nodes and pruning retain the pinned element rules.
`KsGrid{}` and omitted native KS options select version 4, level 3.

Changing the grid changes the discrete energy. Changing `tile_points` changes
the schedule, capacity and FP64 reduction order. With local-AO maps, larger
block unions can also admit additional AO tail work; complete numerical gates
remain necessary even though the grid and cutoff are unchanged.

(treutler-grid-values)=
## Grid descriptor helper values

`GridSpec.treutler(level=3)` returns a frozen version-4 descriptor with pinned
partition radii for H--Lr. Its level must be a Python integer from 0 through 9.
The `level` property returns that integer for version 4 and `None` for legacy
descriptors; it is not a radial-node count.

`spec.point_count(atomic_numbers)` consumes an iterable and returns the total
integer point count without constructing quadrature. Version 4 uses each
element's shell sizes; legacy versions count the entries with their uniform
per-atom prescription. `spec.atom_offsets(atoms)` consumes atom objects exposing
`atomic_number` and returns an immutable tuple of atom-major prefix offsets,
starting at zero and ending at the total point count. Empty inputs yield zero
points and the offset tuple `(0,)`.

`spec.partition_radii(atoms)` returns an immutable tuple of per-atom partition
radii in Bohr for version 4, preserving atom order and explicit radius overrides.
It returns `None` for legacy equal-radius partitions. These helpers do not use
coordinates, charge or spin, and do not construct a molecular grid.

(treutler-grid-errors)=
## Grid descriptor helper errors

The Treutler constructor rejects non-integer levels, including booleans, and
levels outside 0--9 with `ValueError`. Version-4 point counting and offsets
likewise reject atomic numbers that are not Python integers in 1--103 with
`ValueError`. Atom-based helpers require objects exposing `atomic_number`.
For an explicitly constructed version-4 descriptor with an incomplete radius
table, `partition_radii` raises `KeyError` when a requested element is absent;
it does not invent a radius. The `level` property has no additional validation
or failure branch after descriptor construction.

(treutler-grid-ownership)=
## Grid descriptor helper ownership

The constructor returns an independent frozen descriptor. Counts, levels,
offsets and per-atom radii are immutable Python values with no borrowed native
storage or device lifetime. Input iterables are consumed by the corresponding
helper but are not retained or mutated. The helpers require no native library,
GPU, or PySCF installation; numerical tables belong to the installed package.

(angular-pruning)=
## Angular pruning

The legacy `radial-v1` policy is selected explicitly:

```python
from generativeqc import GridPolicy, GridSpec

current = GridSpec.treutler(level=3)
legacy = GridPolicy(pruning="radial-v1").resolve("pbe-rks")
unpruned = GridPolicy(pruning="none").resolve("pbe-rks")
```

Version 3 requires a finite positive radial scale for every element actually
used. For an isolated angular-pruning experiment on a fixed v2 grid, use
`replace(unpruned, version=3, pruning="radial-v1")` instead; this differs from
selecting the legacy policy's radial/angular maxima. Custom radial
counts, radii and angular orders remain explicit inputs.
Maximum version-3 orders are 128 polar and 512 azimuth points. Unsupported
prescriptions fail validation rather than silently disabling pruning. Native
C/C++ callers select the same contract with `grid_version=3` / `KsGrid.version=3`
and explicit element radii; the descriptor layout is unchanged.

For increasing radial index `i`, define `u=(i+1/2)/radial_points`:

| Radial rank | Angular orders relative to the requested maximum |
| --- | --- |
| `u < 1/5` | Quarter polar and azimuth orders |
| `1/5 <= u < 1/3` | Half orders |
| `1/3 <= u <= 3/4` | Full orders |
| `3/4 < u <= 6/7` | Half orders |
| `u > 6/7` | Quarter orders |

Reduced orders round upward, with at least one polar and three azimuth points.
Each shell uses its own complete Gauss-Legendre × periodic-trapezoid rule with
the corresponding integration weights. This is an original table-free policy,
**not NWChem/Lebedev pruning**. Element radii scale the physical shell positions;
the angular schedule depends only on integer radial rank. Consequently the exact
point count can be planned without constructing quadrature, and topology stays
fixed as nuclei move. CPU and CUDA materialization, atomic-measure exports,
resident ownership and moving-grid weight response use that same shell order.
Other method/backend force-admission restrictions are unchanged.

Pruning removes constructed points; it does not change a density cutoff or imply
that an existing density-screened VV10 pair domain shrinks by the same fraction.
Changing pruning changes the discrete energy and its analytic forces. Qualify
the chosen method, basis and geometry class before using it for a production
comparison. With the independent PySCF reference dependencies installed, run:

```console
python -m benchmarks.grid_policy_convergence --include-pruning --output .artifacts/grid-pruning-convergence.json
```

This CPU oracle checks LDA/PBE energy and grid-responsive analytic gradients
against a dense grid whose stability is checked against a denser grid. Pruned
standard/tight profiles must meet the unchanged unpruned accuracy gates while
reducing point counts. It is not a VV10, large-system or GPU performance claim.
The existing matched-grid runners retain `--grid-pruning auto`: LDA/PBE select
the legacy `radial-v1` policy for both native and GPU4PySCF; other methods use
unpruned diagnostic grids. `--grid-pruning none` selects
the retained unpruned policy. Explicit `--grid NR NP NA` counts preserve the
historical one-Bohr radial scales. `README_BENCHMARK_GRID_PRUNING` forwards this
choice through `benchmarks/run_readme_dft_benchmarks.sh`.

For the legacy angular-pruning comparison, use
`python -m benchmarks.grid_pruning_gpu --atoms 96 --output .artifacts/pruning96.json`
inside a finite Slurm GPU allocation with a source-matched Release library and
GPU4PySCF installed. This runner uses GPU4PySCF's **own NWChem-pruned grids**,
not the native angular rules. It checks dense-reference stability and both
engines' complete energy/force results before selecting among timed candidates.
The energy budget scales per water unit; maximum force budgets do not scale
with system size. Qualification also reserves margin for the observed
dense-reference variation; that variation is not a rigorous error bound.
Raw samples, failed candidates, work counts and independent
reference results are retained. Publishing a README production ranking still requires
the [complete endpoint and accuracy qualification](../maintainer/performance_engineering.md#readme-production-comparisons).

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

Nonlocal CUDA calculations retain their separate policy for large device-fused,
strict-FP64 RKS with gradient-dependent XC on full-rate FP64 matrix devices,
requiring at least 512 AOs, 524288 grid points and 1 GiB free device memory:
density-fitted owners use 512 SCF points and Direct owners 1024. Other nonlocal
owners, including low-rate FP64 devices, retain 256.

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

## Prepared identity and ABI

When an all-electron Direct CPU calculation uses the compatibility force
consumer, its checked numeric inventory must fit the 256 MiB additional host
budget before state export. Orbital angular support and the primitive and grid
work budgets still apply; passing the host quote alone does not admit execution.

### CUDA Direct integral forces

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

### CUDA final-state validation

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

### Guarded automatic incremental Direct-J/K and resource budgets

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

### Model binding

The complete options are included in resource identity and Python prepared
model identity. Resource estimates use the actual grid dimensions and tile,
including native radius-table storage. A replaced functional/grid/tile model
requires a new prepared object before a warm density, DIIS history, or cached
physical result can run. Compatible coordinate changes keep the existing
native rebuild and spin-normalization path.

The C ABI appends a nullable `ks_options` pointer to
`generativeqc_method_descriptor`. A missing tail field or NULL preserves defaults.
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

Explicit options require complete nonzero grid counts and a positive tile size.
Optional element radii are a 119-entry positive finite array indexed by atomic
number (entry zero is unused); NULL/zero selects unit radii. Preparation copies
the descriptor and all pointees. Caller storage can be released or modified as
soon as prepare returns. Other method families reject an attached KS option.
Older libraries remain usable for default KS models; Python rejects custom
options if the version query is unavailable.
