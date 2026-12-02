# Prepared KS resource plans

Use [`Calculator.estimate_resources`](../reference/api.md) with the same
method, model options and properties as the prepared calculation. The
[resource planning guide](resource_planning.md) defines the general capacity and
lifetime contract; the domains below describe the named KS paths that add
force or shared-host reservations. Numeric capacity covers the modeled arrays,
workspace and retained state; use separate measurements for process RSS.

## CPU density-fitted LDA and PBE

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

### Share a CPU fitted host cap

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

## Direct CPU KS

Prepared batches can share a host lease for all-electron, strict-FP64,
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

## Direct CUDA KS

The Python batch interface accepts a shared `HostResources` pool for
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

## CUDA stationary forces with an explicit budget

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
