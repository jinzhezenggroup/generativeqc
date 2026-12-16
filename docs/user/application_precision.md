# Application precision and explicit audits

`PrecisionCalculator(...)` and `PrecisionPolicy()` default to Standard,
the same optimized FP64 endpoint used by the README benchmark. Omitted
convergence, initial-guess, grid and scheduling controls use the ordinary
`Calculator` defaults; no benchmark-only environment selector is required.
The method, orbital/auxiliary bases and Direct/DF mode still define the model
and must match the plotted case when reproducing it.

`PrecisionCalculator(policy="standard")` runs one optimized FP64 endpoint,
while `PrecisionCalculator(policy="fast")` permits qualified approximations
from an application error budget: supported routes can use FP32 arithmetic,
relaxed stopping limits, or both, without asking users to select kernels.
Fast need not execute approximate work or be faster on every input.

Standard and Fast are **precision presets, not separate optimization paths**.
An explicit `PrecisionPolicy(..., budget=TargetErrorBudget(...))` is accepted
with either preset. After defaults resolve, native admission uses the actual
energy/force allowances, explicit SCF convergence and screening ceilings, model,
provider and resource capabilities—not the profile name. Equal resolved targets
select the same arithmetic, provisional operators, fallback and publication
policy. Fast supplies a default relaxed budget; Standard without a budget keeps
its optimized FP64 default. A tighter explicit Fast budget cannot borrow the
default relaxed allowance, and a Standard request with that relaxed budget can
use every route admitted for the equivalent Fast request.

References to Fast-qualified routes below describe that preset's default
allowance, not a profile-only eligibility rule.

Application error allowances and SCF stopping tolerances remain distinct.
Explicit solver tolerances are never silently loosened; a loose scalar SCF
tolerance alone does not authorize an inferred force-error allowance or FP32
gradient. Explicit `target` continues to request a complete independent audit,
regardless of preset or budget.

Both profiles use the same candidate execution, native scheduling and publication
pipeline. Construction resolves the model, basis snapshots and native library
once. Arithmetic selection reuses that snapshot and reruns the ordinary
capability, transport and initial-guess checks before publishing the calculator;
rejected optional configurations restore the complete strict configuration.
Successful unaudited scalar calls retain their candidate's native
workspace for subsequent calls in either profile. `clear_cache()` releases it;
execution/publication failures and transitions to an independent audit also
release candidate residency. Precision policy changes arithmetic admission and
evidence, not this resource lifetime. Prepared batches likewise use the same
policy owner and retain their independently managed `close()` lifetime.

Shared drivers are not a dtype-only parity guarantee. Fast can also change SCF
stopping and provisional screening, and its required fallback/audit work may add
complete solves. Strict FP64 SCF/force owners share the optional native numeric
reservation and automatic force-tile admission even with a nonzero application
budget. These decisions use the selected force qualification, not the mere
presence of a budget. Mixed derivative scratch remains outside the strict fleet
reservation; existing bounded admission, explicit tile overrides, complete-model
checks and resource-constrained tile fallbacks still apply. VV10 fixed-anchor
reuse shares implementation and the automatic AO floor in both profiles.
Scientific/precision/resource admission still applies independently; budget
presence alone is not sufficient admission.
Equal FP64 arithmetic alone therefore does not establish identical
internal schedules, work counts, memory requirements or endpoint cost.

`policy="fp64"` remains a backward-compatible name for Standard: both use
identical controls and execution, and the serialized `profile` preserves the
name requested by the caller for compatibility. The native CLI
`--precision fp64|auto` and low-level `Calculator(precision="fp64"|"auto")`
select arithmetic rather than these application profiles; `auto` is **not**
an alias for Fast. Neither profile changes the molecular model.

When Fast has no admitted approximation, a completed native CUDA Standard
endpoint can return as `strict_standard_fallback` without a duplicate solve or
prepared-owner rebuild. This requires strict arithmetic and Standard-or-tighter
solver controls, with the default-or-looser budget and no explicit target.
The result retains Standard's final-state checks; it does not claim measured
observable error or mixed work. Explicit targets and tighter budgets keep their
independent audits. Direct HF can retain its physically validated final Fock on
both cold and warm calls; the initial seed does not determine fallback admission.
Legacy fitted-HF work counters remain unknown.

On an unchanged geometry, a prepared warm density may already satisfy the
selected physical checks. Fast can then return after a fresh FP64 Fock and
audit with zero mixed SCF builds (`qualified_budget_fock_strict_warm`). Inspect
the gradient ledger separately: zero mixed SCF work does not imply FP64 forces.
Compare cold and moved-geometry endpoints as well as warm replay when evaluating
the value of relaxed convergence. Compare complete energy and force errors;
similar energies or identical pass/fail statuses do not establish equal accuracy.

These profile names do not prescribe a common convergence threshold for every
method. Correlated calculations have canonical-reference and response requirements;
the [CBS convergence policy](ccsdt_cbs.md#convergence-profiles) has separate controls
and allocates the composite budget across its extrapolation coefficients.
CBS Standard uses routine budget-scaled convergence, while its `tight` preset
retains the original strict controls. The CBS `fast` name remains a compatibility
alias for its routine allowance; this does not change HF/DFT Fast.

## Budget-selected Fock

Every supported native CUDA XC composition uses the same shared Direct-Fock precision
policy. Admission depends on executable operator capabilities, not a functional
name, canonical exchange fraction or MethodIR identity. The current restricted,
all-electron Direct consumer admits **FP32 J and full-range K recurrence** with
at least 24 AOs, at least two atoms and shells through d. There is no fixed AO
or atom-count upper limit in this precision policy; native dimension validation
and actual resource admission still apply. It uses the requested supported
quadrature unchanged; the J/K precision decision does not require a particular grid.
Its budget floors are `1e-5` Eh energy, `1e-4` Eh/bohr maximum force and
`3e-5` Eh/bohr RMS force when requested. This domain is independent of the
384-AO mixed-gradient limit, which remains unchanged. Admission is not a
per-system observable-error certificate; explicit audits retain their contract.

Default candidate controls are `1e-6` energy, `1e-4` density/stationarity and
`1e-10` screening. Explicit stricter caller controls remain stricter. Only a
verified module-level native Fock capability permits this selection; older
libraries, unsupported providers and tighter budgets retain strict controls.
Pure semilocal models use generated strict J when it is faster than generic
mixed recurrence; their admitted XC/density contractions still follow the
budget schedule. They do not invent K work. Hybrid models share the
same full-range K consumer, including the full-range projection of a short-/long-
range decomposition. Compatible exact SR/LR K consumers also lower their shared
Cartesian recurrence, keeping radial moments in FP64. VV10/rVV10 lower bounded
pair algebra to FP32, while local scales, coordinate differences, weighted
contractions and reductions stay FP64. Pairs outside the admitted numeric domain
use the unchanged FP64 closure, without clipping inputs or dropping grid points.
These choices belong to the shared operator modules, not functional-name rules.
SR/LR K uses FP32 in both the optional whole-shell consumer and its bounded
canonical-AO fallback; both report executed mixed recurrence work.
Post-SCF corrections retain their existing arithmetic and complete-model checks;
they do not select the recurrence precision of electronic J/K. Cached primitive
preparation, whole-shell contraction/scatter, XC point algebra, eigensolution
and global accumulation retain FP64. Shared XC density and potential matrix
products use FP32 inner arithmetic in admitted physical Fast-Fock layouts,
including their existing compact and indexed schedules. Their panels and
physical outputs remain FP64; potential contributions accumulate across point
tiles in FP64. Binary column normalization preserves representable density
tails without clipping inputs or moving their dot products back to FP64.
Strict refinement and response consumers keep strict products. The bounded
canonical-AO value fallback uses its
existing FP32 scalar policy for primitive and contracted values:
this is **not an all-FP32 calculation**. An admitted phase-local integral source
uses FP32 recurrence and FP32 storage, with FP64 density products and compensated
scatter. Its immutable geometry/operator/precision identity prevents strict
consumers from borrowing it. Ordinary full-range proposals admit at most twelve
mixed iterations before bounded FP64 physical refinement; the nonlocal outer
schedule has the separate bounded proposal budget described below. At the admitted `1e-4` stationarity
ceiling, consecutive fresh FP64 physical Focks and authenticated final-state
validation replace an additional fixed-point SCF sweep. Export still constructs
the current physical-Fock projector and checks its density defect against the
selected allowance. Stricter density controls retain corrective closure.
Final physical checks run in FP64 against the selected relaxed tolerances;
electron trace, idempotency and canonical diagonalization checks stay strict.
Relaxed candidates retain FP64 force arithmetic, not the independent
strict-density mixed-gradient qualification described next.
Where the complete generated graph and molecular shape already qualify a native
prepared force consumer, budget-selected Focks reuse that consumer in FP64 rather
than repeating Python derivative preparation. Admission also checks the actual
Direct-Fock module capability and finite SCF controls no looser than
`1e-6` energy, `1e-4` density and `1e-10` screening. Final-state tokens, model
identity and resource-capacity checks still apply. Unsupported complete graphs
retain their existing bounded force consumer. Relaxed SCF controls do not
authorize mixed-gradient arithmetic or its additional resident-grid capacity.

An admitted endpoint reports `qualified_budget_fock` and consecutive final FP64
Fock checks. Its ledger requires positive FP32 `coulomb_j` and recurrence work,
or a pure semilocal graph with strict FP64 J and executed budget-selected XC or
density contractions. Positive
mixed `exchange_k` work is additionally required when the native full-range
projection contains K. Separate range K contributes executed recurrence evidence;
VV10 reports mixed pair work only after at least one FP32 pair actually executes,
and retains strict records when pair-domain fallback is used. Nonlocal exact-key
reuse includes arithmetic identity, so FP32 results cannot certify strict closure.
The operator census reports XC matrix products independently of XC point
algebra: FP32 density products have FP32 reduction, while FP32 potential
products have FP64 inter-tile reduction. Both retain FP64 storage. A mixed
matrix product does not imply mixed XC point or analytic-force arithmetic.
Module qualification is not a
measured per-call observable error or a
universal force-error bound. Explicit targets still request a separate complete
FP64 audit. Numerical failures retain the failed attempt with unknown work
counts rather than invented zeros, then use bounded strict fallback/audit solves.
Prepared fleets use a native typed status decision: only
`STATUS_NUMERICAL_FAILURE` under the budget-Fock policy may select one strict
FP64 retry. Resource, invalid-input and other native failures keep their
original status and do not allocate a replacement owner. A missing native
candidate-action query refuses prepared-fleet work.

Optional source residency follows the existing bounded cold/size, memory and
free-device-capacity gates. Automatic range sources can retain complete angular
buckets that fit the allowance, streaming the remaining buckets. Disabling
residency or refusing all buckets retains uncached recurrence. Full/SR/LR sources share bounded
angular-bucket selection; unselected FP32 buckets execute mixed recurrence
rather than silently selecting strict arithmetic. Before strict refinement the mixed
lease is audited and retired, then a separate FP64 source may be admitted. The
two quartic caches do not overlap. For full-range through-d hybrids with a
generated strict provider, automatic selection streams the short strict tail
when application-budget stationarity is active, avoiding a second quartic
construction. Mixed proposals retain their bounded cache. Explicitly tighter
stopping controls, forced residency and range operators retain their existing
admission policy. Failed mixed proposals retire their source
without certifying it and retry the strict target. Completed construction is
counted once; replay reports mixed-source J/K work but no new recurrence work.

For eligible Standard and Fast WB97M-V restricted exact-Direct solves,
`GENERATIVEQC_KS_FIXED_ANCHOR_DELTA=1` explicitly selects fixed FP64 J/K/range-K
anchors in the cold nonlocal outer schedule. Explicit `0` disables reuse.
Unset selects automatic reuse for eligible outer solves at 192 or more AOs whose
actual energy/density/screening targets are at least `1e-6`/`1e-4`/`1e-10`.
There is no fixed upper AO ceiling. Smaller owners and tighter targets remain
opt-in. The same target predicate applies to strict FP64 and budget arithmetic;
it never reads a public profile or uses budget presence as a profitability test.
The size and target floors are not a
measured-size whitelist or a claim of profitability for every larger shape.
Provisional initializer and frozen-VV10 iterations evaluate linear operators on the total
current-minus-anchor density and reconstruct their full matrices in FP64.
Every full target refreshes the anchor with full-density FP64 J/K; nonlinear
XC and VV10 still consume total density. Delta iterations do not advance the
anchor. Final physical checks and the selected convergence tolerances are
unchanged: this does not promise FP64-mode observable accuracy.

The anchor lease is optional, allocated after mandatory preparation and included
in the native state capacity. It requires five additional FP64 AO matrices and
one scalar. Device allocation failure keeps the ordinary selected-precision path; host
reservation and non-allocation errors remain explicit failures. At a pressured
force handoff the idle anchor is retired before optional ERIs; density, stationary
weights, XC, the final-state token and the warm seed remain valid. Subsequent
warm and cold solves on that owner use the incumbent route without reallocating anchors.
Both policies use the same FP64 anchor implementation and complete-model/provider
guards. When selected, strict FP64 WB97M-V single-spin exact-Direct VV10 owners
use provisional anchor reuse without relaxing their tolerances, narrowing arithmetic or changing
final physical closure.
Strict AUTO requests alone are not admission. Other models, DF/UKS, public
resource-ledger owners, device chunks and same-owner warm replays retain their
incumbent path. The selector replaces `GENERATIVEQC_KS_FAST_ANCHOR_DELTA`; no
compatibility alias is retained.
`GENERATIVEQC_KS_FIXED_ANCHOR_DELTA=0` disables the optimization before preparation;
unset uses the same target and 192-AO automatic floors for both eligible precision routes.
Explicit `1` never forces unsupported domains. The selector is part of new
checkpoint execution identities.
The native C++ transfer diagnostics retain their `fast_anchor_builds` and
`fast_delta_builds` member names and count the shared strict route as well.
These counters are not exposed by Python's public KS transport diagnostics;
public-endpoint qualification must obtain separate execution-work evidence.
There is no universal iteration-count or speed guarantee.

The shared nonlocal initializer and frozen-potential proposal stages also admit
budget-selected mixed Focks. Provisional residuals never certify the target.
The initializer retains its eleven-step cap; additional mixed budget belongs to
the complete target's frozen-potential proposal, capped at sixteen inner steps.
The shared total proposal cap is at most twenty-nine mixed iterations and always
reserves two iterations for fresh strict targets when the caller's limit permits.
Finishing the frozen-potential proposal hands off to strict target evaluation,
not another mixed pair sweep that would immediately be discarded.
Strict refinement leaves the frozen/seed stage,
invalidates nonlinear history and evaluates fresh complete FP64 target Focks.
Bounded FP32 VV10 pair closures reuse the compiler's rational derivatives and
energy denominator, rather than losing those optimizations when lowering to float.
Mixed packets retain each point's immutable FP32 scale eligibility during partner
rotation; pair-distance eligibility is still checked for every physical pair.
The domain, FP64 weighted reductions and strict fallback remain unchanged. Strict
packets use a separate specialization without the mixed admission state.

Arithmetic admission is not a speedup guarantee. Compare complete energy/force
endpoints against the optimized FP64
path without disabling that reuse. `benchmarks/pbe0_fast_fock.py` retains first
calls, alternating repeats, executed J/K work and independent observable gates.

## DF XC proposals

Default-grid CUDA DF PBE/r2SCAN RKS, including canonical r2SCAN-3c, have a
separate `df-xc-budget-v1` capability. With 24–1200 orbital AOs, 2–96 atoms,
shells through d and the default level-3 Treutler grid, Fast can use the shared
FP32 XC matrix products during bounded SCF proposals. DF J, metric solves,
XC point algebra and final physical Focks remain FP64. This does not advertise
mixed DF integrals. The proposal uses the same budget floors, candidate control
ceilings and strict final validation described above; explicit tighter controls
remain tighter. Hybrids, nonlocal models, UKS, other grids and older libraries
keep their existing DF SCF policy.

The complete-model gradient qualification at 96–1200 AOs can combine this
proposal with mixed semilocal geometry. Its separate identity is
`<method>-df-rks-treutler-xc-budget-fp32-v1`, and it requires the live final
snapshot's authenticated force allowance. DF integral/metric response, moving
grid response, corrections and reductions remain FP64. Smaller admitted SCF
models keep strict gradients. Cold receipts require actual mixed XC work and
consecutive strict final builds; frozen warm receipts require a fresh strict
Fock/audit bound to the returned state. Explicit observable targets still audit.

## Strict-Density Gradient Routes

All-electron CUDA
RHF and RKS with exact full-range J/K admit mixed stationary gradients at the
FP64-converged density in the following bounded domains (through d shells,
2–48 atoms):

| Complete electronic model | AO domain |
| --- | ---: |
| PBE0 | 24–384 |
| PBE, B3LYP, r2SCAN | 24–96 |
| RHF | 24–96 |
| M06-2X (2–32 atoms) | 24–96 |
| Canonical r2SCAN-3c, defining def2-mTZVPP basis | 24–96 |

Canonical r2SCAN-3c retains its existing FP64 D4 and native CPU gCP corrections;
only its electronic derivative work is narrowed. Both corrections are included
in the returned energy/forces and endpoint timing. This is not all-GPU 3c.

CUDA density-fitted PBE/PBE0/B3LYP/r2SCAN/M06-2X RKS also select mixed semilocal
geometry with orbital shells through d. Default Treutler/Lebedev/NWChem
level-3 grids use a separately qualified domain of 96–1200 AOs and 2–96 atoms;
smaller default-grid inputs keep the strict path because conversion costs do
not reliably amortize. The original explicit `GridSpec(24, 8, 16)` and
`GridSpec(48, 16, 32)` domain remains 24–96 AOs and 2–12 atoms (unit radii,
three Becke passes). The default-grid record is
`<method>-df-rks-treutler-budget-fp32-v1`; legacy tensor grids retain their
original qualification identifiers.
Canonical r2SCAN-3c DF uses the same domain with its defining def2-mTZVPP basis
and unchanged FP64 D4/native CPU gCP corrections. Its electronic precision
record identifies r2SCAN DF; complete-model qualification also requires both
successful correction results at the current geometry.
This domain requires native DF J and, for hybrids, DF K with the default
`1e-10` metric threshold. The complete canonical MethodIR is checked, not merely
the XC name. Changed exchange compositions, arbitrary corrected DF, mixed
full-range J/K providers, COSX and UKS retain the audit fallback. WB97M-V has
the separate complete-model domain below.
In this strict-density fitted path **only semilocal geometry arithmetic narrows**: SCF, AO
generation, one-electron/Pulay sources, DF integrals and metric response, and
global reductions remain FP64. The direct-path AO/integral narrowing described
below does not apply to DF. This support does not promise a speedup for every
system or complete singlepoint.
Outside the separately qualified DF XC proposal domain, energy-only requests
have no admitted mixed operator. Eligible strict native endpoints use the
Standard fallback; explicit targets still request an audit.

CUDA DF RHF has a separate native shell-derivative candidate: 24–96 orbital
AOs, up to 512 auxiliary AOs, 2–12 atoms, orbital shells through d and auxiliary
shells through f. It requires the full-rank metric at the default `1e-10`
threshold and a verified strict final density. Only the ordinary shell schedule
narrows; the policy does not replace a faster generic schedule merely to report
FP32 work. Small generic-only and rank-reduced cases retain strict execution;
tighter-budget requests retain the independent audit. Numerical qualification
does **not** establish general HF-DF acceleration.
The cost-selected candidate narrows shell polynomial/Rys algebra and compensated
local FP32 contraction only when an orbital bra shell has angular momentum at
least two. Pairs of s/p-only orbital shells retain FP64. SCF, Gaussian/Boys/Rys
preparation, response weights, metric and
generic derivatives, one-electron/Pulay terms and global accumulation stay FP64.

Direct and density-fitted canonical WB97M-V RKS select mixed semilocal geometry with 24–96 AOs,
2–12 atoms, through-d orbital shells and explicit `GridSpec(48, 16, 32)`.
Its complete range-exchange/VV10 MethodIR and molecular VV10 density policy
must match. Direct uses exact J/K; DF uses fitted full-range J/K with the
default `1e-10` metric threshold and **exact long-range exchange**, including
the matching analytic derivative. Within this separate strict-density gradient
route, SCF, AO production, integral/metric response, VV10 pair evaluation,
nonlocal geometry and global reductions remain FP64. The application facade
selects strict SCF for this route's nonlocal candidate; this does not restrict
the module-selected Fast-Fock route above. An accepted AUTO keyword alone is
not evidence of mixed SCF execution.
Coarse grids, modified range/nonlocal compositions and energy-only
requests retain the audit fallback. No universal endpoint speedup is promised.

The separate
provisional XC warmup covers local restricted PBE-family calculations with
24–256 AOs. Outside these and the budget-Fock domain, the explicit FP64 audit
fallback remains.
This is not a global all-FP32 switch.

The AO limit is an admission boundary, not a performance crossover: larger
systems do not automatically use more FP32. Outside this domain, Fast can cost
two complete FP64 energy/force endpoints because of the audit. Use `policy="fp64"`
for one strict endpoint when an observable-budget audit is not required; inspect
`precision_validation.solves` and native precision work rather than inferring
acceleration from the preset name.

Where the separate local direct XC warmup is admitted, Fast narrows AO evaluation, PBE
exchange and correlation point algebra, supported density
and potential matrix products and local point-total sums. Matrix inner sums
use FP32, not FP32 inputs multiplied in FP64. Global arrays and inter-tile sums
stay FP64. Non-admitted point tails and small/non-tiled contractions retain
FP64. Exact SCF J/K, eigensolution, DIIS, physical residuals and final SCF refinement
remain FP64. Fast does not change the basis, grid,
screening, initial guess or final convergence criteria.

Admitted direct local gradients use FP32 weighted ERI derivative algebra and primitive sums
for orders 0–5, AO jets, density projection/features, interior PBE X/C, AO
pullbacks and point-local Becke forward/reverse sums. Global force reductions,
one-electron/Pulay sources, Boys evaluation, normalization, higher orders and
unsafe tails retain FP64. Nonfinite weighted tasks retry before scatter; a
numerical grid/geometry failure retries the complete gradient once in FP64 at
the same authenticated final density. Optional FP32 grid storage has a bounded
FP64 fallback. No density clipping or CPU reference work enters production.
For B3LYP, r2SCAN and M06-2X, the generated interior XC component graphs also use actual
float parameters, intermediates, elementary functions and outputs. Their shared
work-input conditioning and Cartesian conversion remain FP64; guarded tails
and poorly conditioned points execute the strict graph.
RHF narrows only selected native weighted schedules: generated AOT force
consumers that do not receive the arithmetic request still execute FP64.
Positive task counts are not evidence of all-FP32 integral coverage.

The gradient budget is independent of SCF AUTO admission. A method may retain
entirely FP64 SCF and still execute qualified FP32 derivatives. Ordinary
`Calculator(precision="fp64")` without an application request remains strict.
The private versioned transport can carry HF/KS and DF requests, but transport
availability alone does **not** qualify arithmetic: fitted and nonlocal Fast
endpoints require complete-model evidence. HF DF outside the shell domain and
corrected/range-separated DF outside the canonical models above still need
integration and qualification. Bounded support
does not cover every size or supported DF row in the README benchmarks.
M06-2X uses strict SCF for both energy and force requests; its native SCF owner
does not support AUTO. Budget-admitted derivatives remain independent of that
SCF restriction.

Automatic initial guesses follow ordinary FP64's native Modified Huckel policy
(MINAO on older compatible libraries). Explicit MINAO and Huckel retain their
strict FP64 preparation and resource admission; `initial_guess=None` keeps Hcore. Ordinary
`Calculator(precision="auto")` does not inherit this application-only MINAO
admission. No reference density or extra reference SCF prepares Fast's seed.

```python
from generativeqc import GridSpec, KsOptions, PrecisionCalculator, PrecisionPolicy
from generativeqc.force_aware_numerics import TargetErrorBudget

calculator = PrecisionCalculator(
    method="pbe0-rks", basis="def2-svp", device="cuda",
    ks_options=KsOptions(grid=GridSpec(48, 16, 32)),
    initial_guess=None,
    policy=PrecisionPolicy("standard", budget=TargetErrorBudget(
        energy_abs=1e-5, force_max_abs=1e-4, force_rms=3e-5,
    )),
)
```

The explicit budget above selects the same execution with `"standard"` or
`"fast"`; it is not a Fast-only capability. `budget` reuses the adaptive
numerical policy's energy/force allowances; users do not select kernels. The
native admission floors are `1e-6` Eh energy,
`1e-5` Eh/bohr maximum force component, and `3e-6` Eh/bohr RMS if requested.
Tighter allowances or unsupported domains do not silently inherit ordinary
AUTO: they select FP64 and a measured fallback audit. Fast uses the published
native FP64 stopping criteria on these strict-density routes. The separately
admitted budget-Fock route uses the relaxed physical gates described above.

An admitted mixed-force result reports `qualified_mixed_gradient` and
`gradient_admission="<model>-rks-budget-fp32-v1"` (or `rhf-budget-fp32-v1`). Warmup-only results and complete
FP64 gradient retries report `qualified_strict_final`. Each includes its requested
budget, executed precision work, and FP64 final-SCF checks. This is empirical
qualification plus strict final refinement, **not a measured per-call
observable error, mathematical bound, electronic-root or stability test**.
It never reports `observed_met` without an actual reference endpoint.
KS single-point plans are released after each call; repeated calls start fresh
SCF solves.
Approximate work and retained proposal history are bounded; failed mixed work
retries in FP64, and all final physical convergence checks use FP64 operators.

`result.precision["gradient"]` distinguishes attempted FP32 grid/geometry points,
weighted derivative dispatch, complete-gradient retries and returned arithmetic.
Version 2 also reports the execution owner's complete-model qualification.
For canonical 3c, this native record identifies the electronic r2SCAN model;
`precision_validation.gradient_admission` identifies the qualified full 3c
composition, and `result.dispersion` retains both correction results. An
electronic qualification alone does not admit arbitrary corrected methods.
Version 3 adds an explicit collection flag and per-item weighted task,
primitive/source and strict-task-retry counts. Direct RHF reports these actual
counts, without fabricating XC grid work. Its existing weighted order-0..5
consumers narrow local recurrence/contraction arithmetic; unselected schedules,
higher orders, integral geometry, density weights, Boys moments, one-electron/Pulay
terms, global accumulation and final SCF remain FP64. This is not all-FP32 HF.

DF RHF uses the distinct `rhf-df-shell-budget-fp32-v1` qualification and
`weighted_fp32_consumer="df-shell-polynomial-and-rys"`; its
`weighted_fp32_orders` is empty because it is not the direct order-0..5 owner.
Its task census includes complete pre-scatter FP64 replays. Primitive counts
describe prepared products, not pure-FP32 operations or FLOPs. A corrected
strict final density can authorize a candidate without reusing SCF factors.
The cost-selected native dispatch additionally reports
`df_shell_sp_bra_contractions` in `fp64_components`. Historical all-class
dispatch records do not receive this label from newer Python readers.

Version 4 is owned by the Python stationary CUDA consumers, not the native SCF
census. It records complete-model qualification, authenticated state/plan identity,
actual attempted/returned FP32 geometry points, numerical retries and strict
components. Geometry points count candidate enqueues; guarded XC tails may
widen and are not counted as proven float interior graphs. The composite owner
counts only its semilocal candidate; nonlocal geometry and pair work are not
relabeled as FP32. No FP32 AO/grid storage is claimed for DF or WB97M-V.
Missing optional geometry transport uses a separately
reported strict capability fallback; numerical failures after actual mixed work
permit one whole-gradient strict retry. Driver, allocation and stale-state
errors do not become numerical retries. Failed or energy-only batch items never
inherit a previous force record. Both singlepoints and the public prepared
precision fleet retain this per-item provenance.
A verified gradient does not invent a complete SCF operator inventory when
the SCF schedule does not supply one; those completeness flags remain separate.
For uninstrumented KS timing calls, per-task weighted retry counts are unavailable,
not zero; they require separate intrusive qualification. A float64 result array does not
mean that its intermediate arithmetic was FP64. For a **measured per-call**
energy/force allowance, supply `target=TargetAccuracy(...)`: the full FP64
comparison and, if necessary, verified fallback are included in its cost.

`PrecisionCalculator(policy="standard")` runs **one strict FP64 endpoint**, without
an unconditional second SCF/force solve. The CUDA KS scheduler can retain
geometry-invariant J/K integrals and reuse them across SCF iterations, within
the existing memory/lifetime guards. This exact optimization also benefits
ordinary `Calculator`: FP64 is not faster arithmetic withheld from FP64 users.
For pure-J through-d models with an available generated strict provider, automatic
selection retains that provider instead of preparing a quartic integral cache.
Fast can still narrow its other admitted operators; explicit residency requests
retain their capacity checks.
The native force executor and cooperative scheduling also benefit ordinary FP64
PBE0/PBE/B3LYP/r2SCAN RKS through 32 atoms in each qualified AO domain. Larger d-shell strict
calculations retain their faster phased executor. Fast comparisons must use this
already-optimized strict baseline, not withhold scheduling improvements from it.
It does not imply FP32 execution or promise a speedup for every workload.

Standard (or `fp64`) without `budget` or `target` reports `strict_fp64`, with `target=None` and no measured
errors. Native convergence/final-state checks are retained, but **no independent
observable-budget audit is claimed**. Shared public SCF defaults are `1e-9`
energy change, `1e-5` density change and `1e-12` screening, independent of backend,
spin, ECP, model or grid. `Calculator`, native mean-field descriptors, `FockPlan.solve`
and the CLI share these convergence defaults. Explicit tighter controls are preserved;
post-HF references, response solves and Hessian endpoints retain their stricter
method-owned requirements. A compatible native default-policy query is required.
GFN2-xTB is an SCC method with no GPU4PySCF counterpart and retains its own
`1e-10` energy and `1e-8` density defaults.

The energy default matches GPU4PySCF's `conv_tol=1e-9`. GPU4PySCF's ordinary SCF
test additionally requires an MO-gradient norm below `sqrt(conv_tol)` (about
`3.1623e-5` at the default); its density change is diagnostic, not a stopping
threshold. Qualified restricted CUDA owners use that same SCF candidate test;
their physical final-state gates remain separate native conditions, not a
relabeling of that MO-gradient norm. Other owners retain density-based stopping. These
shared settings do not imply identical SCF trajectories or iteration counts.
Neither FP64 arithmetic nor solver thresholds bound observable energy/force error.

With the AO-commutator policy, eligible energy-only CUDA RHF
owners cap the physical AO
commutator at `1e-5`. Direct CUDA RHF's explicit strict analytic-force policy
uses the `1e-8` ceiling, capped by the requested density tolerance; its default
orbital-gradient policy is described below. KS must also
pass its complete canonical final-state proof before accepting convergence;
a rejected proof continues SCF without publishing a warm seed. Either tighter
energy or density controls restore the strict physical residual ceiling.
Trace, idempotency, ownership and force-token checks remain mandatory.
Shared defaults do not grant physical-owner qualification: other owners retain
their stricter physical ceilings, including UHF's final-state requirements.
This AO norm is different from GPU4PySCF's orbital-gradient norm. Qualification
compares complete energies and forces against independent, tightly converged
same-grid/same-fitted-model references. It does not remove quadrature or fitting
error, and it does not turn a failed dense-reference comparison into a pass.
For an explicit stringent request, use e.g. `energy_tolerance=1e-12` and
`density_tolerance=1e-10`.

Standard all-electron FP64 **Direct and DF CUDA RHF default to orbital-gradient
convergence**, matching the norm and threshold used by default GPU4PySCF.
The SCF candidate uses `|delta E| < energy_tolerance` and
`||2 C_vir^T F[D] C_occ||_F < sqrt(energy_tolerance)`. The physical Fock
must belong to that same determinant; a DIIS-extrapolated Fock cannot supply
the norm. The implementation evaluates `X^T(FDS-SDF)X/sqrt(2)` in the existing
scratch storage. Screening, FP64 arithmetic, initial guess, final-state ownership
and complete force evaluation remain in effect. Density change is diagnostic,
not an additional orbital-policy candidate gate. Direct force finalization uses
the same gradient norm; DF retains its separate complete physical-state proof,
including its existing final AO-commutator, density/projector, trace,
idempotency, canonicality and response-token checks. Requested canonicality
uses the [Löwdin density maximum](../developer/df_final_state.md) for its
reconstruction and projector comparisons.
Either tighter energy or density controls restore the historical strict
physical gate regardless of the default or explicit orbital request, including
stricter audit solves; the default must not weaken their reference calculation.

Set `GENERATIVEQC_CUDA_RHF_CONVERGENCE=strict` before preparing the owner to
retain the historical AO-maximum force-stationarity contract. Unset or empty
selects the owner-bound default. UHF, ECP, mixed arithmetic,
application-budget/Fast owners and physical-reference exports retain their
strict gates by default. Explicit `orbital-gradient` requests reject these
unsupported owners rather than inherit an unqualified stopping policy.
The compact DF RHF owner uses the same control when physical DIIS residual
storage is available; no-DIIS execution retains strict stopping. DF transforms
only the stopping residual after DIIS has retained its AO history, preserving
the proposal trajectory. Both owners treat density change as diagnostic under
orbital policy and require the exact energy threshold without a roundoff margin.
KS has a separate convergence control. The
request is part of CUDA resource/checkpoint identity. Prepared resource plans
reject a changed request. Compact DF graphs rebuild when the effective stopping
policy or numerical controls change; Direct captured plans reject a changed
policy. Unknown values
fail rather than select a looser policy.
This is **not** a promise of `1e-7` maximum-force accuracy: compare complete
energies/forces with independent references and disclose the selected numerical
policy. GPU4PySCF needs no convergence or other default-setting changes. Equal
norm thresholds do not imply equal iterations, algorithms or force errors.

Qualified all-electron FP64 restricted CUDA PBE/PBE0/B3LYP/r2SCAN/M06-2X,
including the electronic component of r2SCAN-3c, and canonical WB97M-V use the
molecular GPU4PySCF-style **energy AND orbital-gradient** SCF candidate test on
default and explicit grids, including independently selected WB97M-V XC and
VV10 grids. The test requires `|delta E| < 1e-9` and
`||2 C_vir^T F[D] C_occ||_F < sqrt(1e-9)`. Density change remains diagnostic,
not an extra SCF candidate gate. The native owner evaluates this norm from
`X^T(FDS-SDF)X/sqrt(2)` with `X^T S X = I`, without equating AO RMS or AO maximum
thresholds to MO thresholds. Consecutive fresh full-target energy history,
the complete canonical publication proof, electron trace/idempotency and force
token checks still apply; frozen/provisional VV10 operators cannot publish.
The final proof retains the Standard `1e-5` density/stationarity ceilings, so
matching SCF candidate thresholds does not imply identical algorithms or cycle
counts. Either explicit tighter energy/density request restores the historical
strict KS gates (including strict VV10 inner tolerances for WB97M-V).
The default candidate test is the same for energy-only and energy+force calls;
requesting forces does not silently tighten SCF. Full-range physical-reference
exports retain their stricter contract. Set
`GENERATIVEQC_CUDA_KS_CONVERGENCE=strict` before preparing an owner to keep the
historical AO/density stopping policy on any grid with the same public default
E/D controls.
Unset or empty selects the qualified default; other values fail closed. This
control participates in CUDA resource and checkpoint identity. It is independent
of `GENERATIVEQC_CUDA_RHF_CONVERGENCE` and does not change GPU4PySCF settings.
Neither the default nor matched SCF thresholds promise `1e-7` force repeatability;
use an explicit stringent request and independent validation for that task.
CPU, UKS, custom models, mixed arithmetic, chunked owners and owners missing
validation resources retain the bounded conservative path.

Supplying an explicit `TargetAccuracy`, including with Fast or FP64, requests a complete
same-backend comparison. Balanced, Strict and `audit_auto` also request these
experimental audits and cost two or three complete endpoints. A custom budget
is never silently dropped to improve a timing. `Calculator.target_accuracy`
behavior remains unchanged.

```python
from generativeqc import PrecisionCalculator

calculator = PrecisionCalculator(
    method="pbe0-rks", basis="def2-svp", device="cuda", policy="standard",
)
```

```python
from generativeqc import PrecisionCalculator, PrecisionPolicy
from generativeqc.accuracy import ObservableTarget, TargetAccuracy

policy = PrecisionPolicy(
    "balanced",
    target=TargetAccuracy((
        ObservableTarget("energy", "absolute", "Eh", absolute=1e-7),
        ObservableTarget("forces", "max_abs", "Eh/bohr", absolute=1e-5),
        ObservableTarget("forces", "rms", "Eh/bohr", absolute=3e-6),
    )),
)
calculator = PrecisionCalculator(method="pbe-rks", basis="sto-3g", policy=policy)
result = calculator.singlepoint([("H", (0, 0, -0.7)), ("H", (0, 0, 0.7))])
print(result.precision_validation.to_dict())
```

The preset names are case-insensitive. Standard is the facade and policy-object
default. Select `policy="balanced"`, `policy="strict"`, `policy="audit_auto"`
or an explicit target to request the separate comparison endpoints and their cost.
Providing `target` replaces all preset audit requirements, so energy-only audits
use a target containing just energy. `properties` must include every explicit
target observable and energy; by default these are requested automatically.
Without a target, Fast defaults to energy and forces; requesting only energy
does not create a force-error measurement.

## Prepared fleets and frozen replays

`PrecisionCalculator.prepare_batch(...)` uses a persistent native fleet, not a
loop over scalar `singlepoint` calls. Its coordinate units, fixed topology,
input ordering and `properties` selection follow ordinary `PreparedBatch`.
Preparation selects a candidate capable of the facade's complete observable
set: if AUTO lacks forces, that prepared plan uses strict SCF, while qualified
FP32 derivative consumers remain available. This does not change subsequent
scalar energy-only AUTO selection.

```python
atoms = [("O", (0, 0, 0)), ("H", (0, 1.43, 1.10)), ("H", (0, -1.43, 1.10))]
with calculator.prepare_batch([atoms], warm_start=True) as batch:
    cold = batch.execute(strict=True)
    batch.set_warm_start_updates(False)
    warm = batch.execute(strict=True)
    print(warm.items[0].precision_validation.to_dict())
    print(warm.precision_validation)
```

Qualified Fast and untargeted Standard (FP64) retain the native plan and its own warm
densities, without seed exports or extra audits. Audited items trigger bounded
host staging of **candidate-owned** seeds and release the candidate device plan
before constructing independent FP64 auditors. The next call lazily
rebuilds the candidate plan and restores only those seeds. An auditor's density
never becomes a candidate seed, even when its energy/forces replace a rejected
candidate. Native restoration validates the source density/overlap and reruns
SCF at the requested target coordinates. Frozen seeds retain their original
source coordinates across movement and audits.
Auditors retain only their own same-geometry, same-control density proposals;
every audit still reruns SCF and recomputes the requested observables. Tighter
fallback verification starts cold. Freezing updates freezes both independent
histories. Geometry or control changes discard the affected audit seed.
Source-overlap validation uses native host work and bounded CUDA eigensolvers
for CUDA HF/KS; its cost is included in resume time. The existing physical
admission gates and near-asymmetric host fallback remain unchanged.

An admitted application-XC warmup does not perturb a converged resident seed
merely to execute FP32 work again. Same-model resident replays begin in FP64 and
must pass the unchanged physical convergence gates; their stationary gradient
can still use budget-selected FP32. Cold, external and geometry-rebuilt seeds
retain the admitted mixed warmup. Arithmetic records describe what ran: a strict
warm SCF does not claim mixed SCF work or a refinement that did not occur.

`maximum_seed_bytes` (default 256 MiB) caps combined candidate/auditor numeric
seed staging. The bound is
checked conservatively for all prepared slots **before** the native query can
materialize resident densities. Staging and validation scratch must also fit
the current `ResourcePlan`'s host headroom; auditors reserve that host storage
from the same budget, including an explicitly supplied resource plan.
Prepared precision requires the selected native runtime's complete warm-seed
capacity, byte admission, capture, restore, read and destroy protocol. Missing
support rejects preparation or execution; Python does not reconstruct AO/spin
bounds or copy legacy descriptors as an older-library fallback.
Unavailable candidate seed transport or insufficient candidate headroom fails
the affected audited items. Optional audit history falls back to a complete
cold audit when its storage cannot fit or the supported runtime refuses that
optional seed domain; an incomplete installation is not such a refusal.
`warm_start=False` still requires the current protocol but materializes no seed
storage. `clear_warm_starts()` clears both suspended histories.

Each item carries a schema-2 `PrecisionValidation`. Shared candidate time and
per-item endpoint time are `None`, not an invented division of fleet latency.
`BatchResult.precision_validation` owns actual candidate, resume, suspension,
audit-attempt and complete endpoint timings, candidate precision evidence and
execution-owned Fock counts. Audit-attempt duration includes its setup and any
first-audit suspension; the duration breakdowns overlap and must not be summed.
Complete endpoint time excludes initial facade/batch construction, which must
be added for cold comparisons. Failed audits retain their attempt/error record;
unknown work counts remain `None`.

(python-precision-values)=
## Allowances, norms and evidence

| Preset | Energy allowance (Eh) | Max force-component allowance (Eh/bohr) | RMS force-component allowance (Eh/bohr) | Candidate SCF |
| --- | ---: | ---: | ---: | --- |
| Fast | `1e-5` | `1e-4` | `3e-5` | Budget-selected Direct modules or strict-density gradients; eligible Standard fallback, otherwise FP64 audit |
| Standard (`fp64` alias) | No implicit budget audit | No implicit budget audit | No implicit budget audit | Optimized FP64, one endpoint unless an explicit target is supplied |
| `audit_auto` | `1e-5` | `1e-4` | `3e-5` | Native AUTO on admitted CUDA models; FP64 otherwise |
| Balanced | `1e-7` | `1e-5` | `3e-6` | FP64 |
| Strict | `1e-9` | `1e-7` | `3e-8` | FP64 |

These are selectable **allowances**, not measured accuracy promises or
universal chemistry thresholds. Screening or coarse optimization may tolerate
larger errors; labels for AI training must use their own accuracy requirements.
Set force-error allowances well below the actual optimizer stopping thresholds.
Maximum absolute Cartesian component and RMS over all `3*Natom` components are
different from maximum atomic gradient length and RMS of atomic lengths.

When an audit is requested, every norm must pass independently. A requirement resolves to
`absolute + relative * reference_norm`; a zero reference norm supplies no
relative allowance. Values and force differences must be finite, and force
arrays must have identical `(Natom, 3)` shapes. Coordinates are Bohr, energy is
Hartree, and forces are negative energy gradients in Hartree/Bohr.

`Result.precision_validation` records the profile, selection budget, requested target, actual
scientific-model identity, measured errors and allowances, rejected-candidate
errors, fallback reasons, solve roles, requested precision, backend, solver
controls, iterations, force evaluations and complete `singlepoint` wall time.
Fock-build counts are included only when execution reports valid counters;
missing counts remain `None`. `Result.precision` retains the native arithmetic
and operator-work evidence for the returned endpoint. Requesting AUTO is not
evidence that FP32 actually ran.

An audited success has status `observed_met`. It measures agreement with the stricter
reference, whose own uncertainty remains unresolved. It does not certify an
absolute error, identify the intended electronic root, or test stability.
The identity fixes geometry, basis/representation, electron/spin state,
functional/composition, quadrature/domain, auxiliary basis and fitted metric.
Changing these cannot count as a precision audit of the same target.

## Verification and cost

Each audited call executes a complete candidate and an independent FP64 reference,
including every requested force contribution. Reference energy, density and
screening controls are capped at `1e-12`, `1e-10` and `1e-14` respectively;
tighter caller controls remain in effect. These controls are a reference
recipe, not a conversion from force error to SCF residual.

If any norm exceeds its allowance, the candidate is discarded. The FP64
reference can be returned only after agreement with one additional FP64 solve
with controls tightened by another factor of ten. There are at most three
completed endpoints. The report retains the rejected comparison as well as
the successful returned-endpoint comparison.

An explicit-target or audit-profile call costs two full
endpoints, or three after rejection. Its wall time includes audit/fallback
construction, model checks and resource release, but excludes facade
construction and Python import. Audit profiles make no acceleration claim. Reusing error
estimates across geometries or skipping intermediate audits requires separately
qualified error/conditioning evidence; this facade does neither.

(python-precision-backends)=
## Arithmetic and supported endpoints

The facade supports all-electron HF and KS single points and prepared fleets within the underlying
calculator's admitted property domain. CPU is supported; CUDA calls and FP64
audits remain on the selected CUDA device. Unsupported AUTO constructor domains
or requested properties fall back to the same model's FP64 calculator. An
energy-only request can still use AUTO when its force consumer is unavailable.
`audit_auto` uses the existing native
SCF AUTO policy with its FP64 refinement. It is distinct from Fast's
budget-selected XC warmup. FP64, Balanced and Strict keep SCF in FP64.

For CUDA KS, ordinary AUTO is **not all FP32**. Its schedule admits FP32 computation
with FP64 accumulation for Coulomb J, and for density contractions only where
the selected layout is qualified. Exact exchange K, XC point algebra and
reductions remain FP64; strict refinement restores FP64 throughout the schedule.
The mixed J implementation narrows ERI recurrence arithmetic, not all of J:
Gaussian preparation, density products and primitive sums also retain FP64.
Inspect execution-owned operator records rather than interpreting the AUTO
name or effective-bits summary as a uniform arithmetic type. The native SCF
census is not an instruction-level census of the analytic gradient.

Only the bounded complete models in the table above currently admit
application-selected FP32 gradients. `gradient_admission` and native work
records distinguish them from warmup-only and audited FP64 paths. Unqualified DF models, WB97M-V,
larger bases and other spin domains do not acquire a gradient route merely
from a looser allowance.

The facade does not expose correlated methods, ECP, Hessians,
response or an optimizer/MD driver. A successful single-point audit does not
qualify TS/IRC branches, small-curvature Hessian modes or NVE trajectories.
NVE admission additionally needs energy-drift, force/energy consistency,
continuity and sampling tests. The underlying native geometry optimizer is
unchanged by this Python facade.

## Reproducing and qualifying comparisons

The existing benchmark runners (`benchmarks/pbe0_precision.py`,
`benchmarks/pbe0_fast_fock.py`, `benchmarks/pbe0_fast.py` and
`benchmarks.readme_dft --policy fast`) produce the evidence behind a Fast claim.
The qualification rules, exact commands, timing scope and the limits of a
reported ratio are owned by
[Application precision qualification and reproduction](../maintainer/application_precision_qualification.md).

Two rules matter when reading this page's guarantees:

- a runnable benchmark is not qualification of every method or size, and
- runner support is not proof that FP32 arithmetic ran.

(python-precision-errors)=
## Failure behavior

The selected runtime must provide the shared precision-controls and
precision-admission queries used by Fast, and the precision execution and
observable-comparison owners used by every profile. Missing required support is an
installation error with an update/rebuild diagnostic; it does not authorize
Python selection or an implicit FP64 audit. Unsupported numerical domains with
a current policy still retain their explicit strict/audit paths. This protocol
requirement does not qualify a model, provider or derivative domain, and explicit
observable targets continue to incur their independent endpoint audit.

Invalid policy types, requirements, properties or molecular inputs raise
`TypeError`/`ValueError`; unsupported scientific domains raise
`NotImplementedError`. Native nonconvergence, allocation/execution failures,
nonfinite observables and mismatched reference models propagate without a
successful result. They are not reclassified as an in-budget endpoint.
FP64 propagates the same native failures; it does not convert a failed solve
into a successful precision report. Invalid/nonfinite solver controls are
rejected before applying FP64's convergence ceilings.

When a converged FP64 fallback still disagrees with its tighter verification,
`PrecisionBudgetError` carries `.validation` with `observed_unmet`, measured
norms and all completed work. It does not carry a publishable partial result.
Extremely small caller solver controls that underflow during tightening are
rejected. `precision` and `target_accuracy` constructor arguments are rejected
here: use the policy target to express the application requirement.

Prepared execution with `strict=False` isolates failed candidate/audit items:
their energy is unusable and their forces are `None`; successful neighbors
remain available. Failed audited items do not retain usable precision evidence
from the candidate. `strict=True` raises after processing all peers, without
rolling back their warm proposals. Whole-fleet preparation, malformed coordinate
layout, diagnostic-query and resume failures raise in either mode. Coordinate
updates are snapshotted once so candidates and auditors see the same geometry.
Numerical failures of a budget-Fock proposal get the same bounded strict retry
as scalar execution. Its failed attempt remains in the work report; unavailable
counts remain unknown. Input and resource failures do not trigger this retry.

(python-precision-ownership)=
## Ownership and concurrency

Policies and report records are frozen. Targets own immutable requirements;
`to_dict()` returns detached data. Calculator inputs are snapshotted through the
native facade, including resolved local basis and KS settings. Calls on one
instance serialize; use independent instances for concurrent execution.

The selected native library owns candidate configuration attempt order,
including property-specific FP64 reconstruction, the model-default/caller
control merge, and the strict audit and verification recipe. The native
prepared KS and HF auditors (CPU and CUDA, covering Direct, fitted,
corrected, scalar ECP, energy-only, and `auto`-candidate plans) use that
same reference recipe. Independent reference
and property-fallback facades retain the candidate's selected library.

The selected native library also owns the bounded per-item candidate, eligible FP64
retry, classification, release, independent audit and tighter verification order.
For prepared fleets the native controller resumes the candidate for the
candidate-batch event and selects the single suspension before the first
independent retry or audit. A failed suspension is not retried for later
items; affected items receive the original error and qualified peers can
still publish. Its synchronous callback protocol is documented in the
[native API reference](../reference/native_symbols.md). A missing or refused
controller does not select a Python schedule. Only an eligible initial numerical
candidate failure can request the single FP64 retry; cancellation, input,
allocation and audit failures do not request it. A completed controller receipt
is not evidence that an observable budget passed: an unmet tighter verification
still raises `PrecisionBudgetError`.

The selected native observable-comparison owner measures energy absolute error,
maximum Cartesian force error and RMS over all 3N force components, including
reference norms and absolute-plus-relative allowances. The RMS reduction scales
before squaring and compensates accumulation; it does not reproduce a particular
NumPy/platform summation bracket. Acceptance remains the inclusive declared
`difference <= allowance`, without added slack. Nonfinite/overflowing inputs,
differences or allowances reject instead of producing a successful report.

The required native candidate classifier also interprets the incumbent gradient
receipt schemas/owners, binds complete r2SCAN-3c correction evidence to its own
canonical restricted model identity, and selects qualified Fock/gradient,
strict-final, Standard fallback or independent-audit publication. Explicit
targets always audit. Missing census is not zero work; a gradient qualification
does not replace the required strict final-state or attempted-work evidence.
Missing/refused classifier support is an installation error, not permission to
choose a Python admission policy.

Python adapts the existing electronic owners to these operations, validates array
shape/representation, transports detached diagnostics and publishes native
classification/measurement receipts. Existing gradient producers still own
their actual model/provider/basis/budget eligibility and physical state binding.
For prepared independent audits, a native typed query selects whether a matching
audit seed is restored, kept unused for a cold fallback verification, or dropped
as stale. Python continues to own snapshots, solver callbacks, seed staging and
cleanup; no seed storage crosses between candidate and auditor owners. These
bounded native contracts are not a standalone native precision endpoint, SDK/CLI
parity, or a new scientific qualification.

Endpoint workspaces are released before starting the next audit owner, so a
retained candidate does not double the resident resource budget. Returned
arrays retain the ordinary `Result` ownership contract and outlive those
workspaces. `clear_cache()` remains available and serializes with active calls.
Frozen `Result` fields do not make force arrays or native evidence dictionaries
recursively immutable.

Prepared plans require context-managed lifetime or explicit `close()`.
`PrecisionCalculator.clear_cache()` releases scalar caches, not independently
owned prepared plans. The precision wrapper exposes replay, warm-update control,
warm clearing and detached metadata/transport; ordinary native checkpoint and
cross-basis projection APIs are not promoted through this wrapper.
