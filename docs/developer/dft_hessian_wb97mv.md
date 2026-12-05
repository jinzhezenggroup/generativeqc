# WB97M-V compiler-AD molecular Hessian execution

This page continues [DFT Hessian and HVP execution](dft_hessian.md) with the
WB97M-V compiler-AD molecular execution, native AOT package selection,
CLI composition, and CUDA/ECP ownership contracts.

The C++ CLI and public CUDA `Calculator.hessian*` numerical path use the linked
native AOT stationary owner described below. The CLI needs no Python runtime.
The Python frontend only validates/marshals inputs, prepares the native SCF batch
and publishes the detached final result; it needs neither CuPy nor a runtime
compiler for this numerical path. A library without the linked AOT package
fails before SCF preparation, rather than selecting the legacy Python owner.

`generativeqc.composite_rks_hessian` binds the complete twelve-source WB97M-V
RKS/UKS plan to one converged native state for CPU/development consumers. It reuses
`StationarySecondOrderExecutor` for CPU transactional source coverage and the
installed implicit CPKS nuclear-response solver. Its low-level CUDA development
owner in `generativeqc.cuda_composite_hessian` is not the production public CUDA
route. The public route enters `generativeqc._native_hessian`, which calls
`generativeqc_ks_hessian_cuda_v2` without creating/exporting a KS snapshot or
constructing Python AO/CPKS providers. None of these paths differentiates SCF
iterations, reconverges displaced geometries, or calls a reference engine.

The independent GPU4PySCF comparator configures its SCF, NLC and CPHF response
with the same moving atomic quadrature. Setting only `grids` and `nlcgrids`
leaves a separate default SG1 CPHF grid and does not compare derivatives of the
stated discretized model. Reference receipts record the response-grid policy
and actual point count. The full raw-matrix acceptance gate remains unchanged;
matching a quadrature does not establish chemical grid convergence.

`generativeqc_compiler.method.stationary_grid_second` generates the AO `rho`, Cartesian
density gradient and `tau` JVPs and mixed JVPs with TensorIR. The scalar Graph
generates the semilocal feature Hessian, weighted VV10 pair gradient/JVP and
nuclear-repulsion HVP. The shared nonlocal-pair owner supplies the VV10 primal;
both moving pair legs, local scales, beta term and quadrature measures are
included. The semilocal owner supplies the pinned WB97M-V work thresholds and
smooth long-range expression. Worker floors and the `rho >= 1e-10`,
`|weight| > 1e-14` VV10 active set retain the native fixed-branch convention. These are local derivatives,
not derivatives of a discontinuous change of grid or active set.

The nuclear RHS includes J, both range-exchange operators, semilocal XC,
self-consistent VV10, AO/grid motion and Becke weights. The same full
interaction map enters every CPKS action, including the metric-density RHS.
The binding audits its reconstructed Fock against the native SCF Fock before
response. Density and energy-weighted-density relaxation feed the generated
integral-weight JVPs and overlap/Pulay source exactly once. SR/LR second
integrals use the existing geometry-factored integral AD with modified Boys
moments, not a full-Coulomb substitution. The factorized four-center, metric
and three-center leaves bind omega from the accepted operator and hold it
fixed during geometry differentiation. The expanded schedules remain fixed
to the omega advertised by their leaf signatures.

Public `Calculator.hessian_vector_product()` and `Calculator.hessian()` admit
the canonical WB97M-V graph with RKS or UKS, CPU or CUDA, direct or DF,
all-electron or scalar semilocal ECP Hamiltonians, and Cartesian or real
spherical AOs through f in strict FP64. CPU DF requires full rank and exact LR
exchange. On CUDA, the fitted response follows the actual primary and LR
providers of the accepted SCF state; an inadmissible fit is never replaced
by an exact integral model. The full-matrix owner uses scalar columns
(`block_size=None` or `1`). The default `strategy=None` resolves to native
`"scalar"` on CUDA and `"recycled"` on CPU. Explicit recycling/block requests
on CUDA fail rather than mislabeling independent solves. The raw matrix is
neither symmetrized nor projected. Native results expose immutable `value` or
`matrix` arrays and detached scalar/work diagnostics; source-component panels
are aggregate-only and stay on device. CPU/development result types are unchanged.
`grid_budget_bytes` bounds numeric AO/grid and AD tile workspace;
`max_nonlocal_pairs` separately bounds the ordered active pairs **per grid
action**, not the complete Hessian's work. Default limits are 128 MiB and
16,777,216 pairs. Integral and output/publication budgets remain independent.
Compiler processes, Python object metadata, BLAS-private workspace and borrowed
SCF/native-provider storage are outside those grid bounds. A fine/default grid
can exceed the pair cap; callers must choose and converge their quadrature and
explicitly increase the cap if appropriate. Reducing a tile does not reduce
quadratic pair work. This is a bounded implementation, not a scaling claim.

The CUDA frontend forwards GMRES relative/absolute tolerances, restart, iteration,
reorthogonalization and workspace limits. Native GMRES checks true residuals
itself; nondefault Python stagnation, residual-frequency or breakdown controls
are explicitly unsupported, not silently discarded. Response storage plus
caller device input/output has a default 2 GiB endpoint cap. A dense Hessian
with at least 4 GiB of grid allowance, 3 GiB of integral allowance, and an
explicit aggregate or per-device `ResourceBudget` can use the available device
lease beyond that default. Host staging
and immutable publication share the output budget. `cache` remains a CPU/development
compatibility argument and does not activate compilation on CUDA.
The native Hessian bridge respects a device ledger already owned by its prepared
batch. Response allocations share that ledger with the retained SCF buffers;
the endpoint also keeps its independent limits and cannot consume capacity
promised to another native provider. The public `ResourceBudget` planner does
compose SCF and Hessian requests for models already covered by the CUDA KS
inventory. It conservatively overlaps the declared SCF peak with the host
direction, output staging/publication and a hard device response allowance
that includes terminal input/output. The allowance is bounded by both effective
device budgets when present, after reserves and overlapping owners; the default
endpoint cap stays in force unless the dense opt-in above lifts it.
Native admission still checks the actual response workspace against that
allowance. Successful calls report the plan and native allocation ledger in
`diagnostics["resources"]`; these are not measurements of total process RSS,
CUDA context memory or library-private storage. Models without a qualified KS
inventory and libraries without the shared Hessian ledger ABI reject a public
budget before SCF. The fitted Hessian budget domain covers canonical strict-FP64
LDA, PBE, PBE0, B3LYP, and r²SCAN RKS/UKS with `density_fitting="cuda"` and
device-fused XC. The planner admits orbital shells through f, including
scalar-semilocal orbital ECPs, and auxiliary shells through g, subject to the
linked stationary package. The native ECP inventory bounds one-electron setup
before the fitted source becomes live. A supplied auxiliary basis must have no
ECP terms and is supported for a single system. This energy-only preparation
inventory does not expand the domain of budgeted force requests.
Full-range hybrids reserve their K matrices and, for RKS, the fitted occupied
projection.

The cold Direct r²SCAN RKS reference for a budgeted dense CUDA Hessian can
reuse exact ERI values across SCF iterations. This optional cache is admitted
within the standard Direct source policy and the ledger's unpromised capacity;
it cannot spend memory promised to the Hessian. An unavailable cache keeps the
incumbent exact Direct build. Any retained values are audited and released
before the converged reference is handed to the response owner.

The nonlocal inventory covers Direct and fitted r²SCAN+rVV10 and WB97M-V with
orbital bases through f and fitted auxiliary bases through g, subject to the
linked stationary package. Both models admit scalar-semilocal orbital ECPs;
the auxiliary basis has no ECP potential. Shared and independent order-3 grids
retain the native `nonlocal_memory_budget_bytes` check against the actual CUDA
VV10 arena.
For WB97M-V and explicit range-separated PBE, Direct SCF shares its Fock
owner across radial operators. With fitted SCF, the LR provider is constructed
later, while the primary provider and grids remain live. The planner charges
one-electron setup in both radial construction phases, including ECP setup
where supported, and reserves any late excess separately. The fitted/Direct
LR policy is part of the plan identity; `auto` bounds both the dual-fitted
transaction and its fully retired exact-LR retry without charging them as
simultaneous owners. These energy-only inventories do not authorize force
requests.

Auxiliary g preparation uses a source-only KS DF handle for **values**, not a
generic g orbital/HF/first-derivative capability. The native stationary owner
separately authenticates the canonical composition, live accepted state,
actual DF provider and complete linked derivative selectors. Neither this role
nor a successful SCF authorizes a missing derivative package.

## Native AOT package selection

`GENERATIVEQC_ENABLE_HESSIAN_AOT_LEAVES=ON` builds the selected
`generativeqc_hessian_aot` static library and, with native tests enabled, the
standalone `generativeqc_hessian_aot_probe` executable. Python/compiler AD runs
at build time only. The linked CUDA callbacks in `src/dft/hessian_aot.hpp` take
borrowed device pointers and a borrowed stream; they neither compile, allocate,
synchronize, launch an interpreter nor select a CPU numerical fallback.

With `GENERATIVEQC_HESSIAN_AOT_INVENTORY` empty (the default), CMake completes
all ordered orbital-through-f and auxiliary-through-g integral tiles with the
factorized schedule at configure time. The resolved inventory is written to
`generated/hessian_aot/inventory.json` in the build directory. An explicit
inventory overrides this selection, including in an existing CMake cache;
set `-DGENERATIVEQC_HESSIAN_AOT_INVENTORY=` to restore the complete default.

`manifests/hessian_aot_development.json` is a **partial development inventory**,
not a production method/basis capability manifest. It selects the existing
through-f/order-three normalized AO evaluator, RKS/UKS semilocal energy/gradient/
feature-Hessian graphs, coefficient pullbacks/JVPs, VV10 pair gradient/JVP,
mixed Becke/norm/ratio/log primitives, nuclear HVP and ECP radial/harmonic leaves.
Its integral entries explicitly select S/T/V, full/SR/LR ERI and raw DF metric/
three-center component tiles. It does not cover all s/p/d/f shell products.
Missing names fail with `cudaErrorNotSupported`, without JIT or a fallback.

An inventory may explicitly select `"integral_schedule": "factorized"` for
ERI and raw DF leaves. The compiler reuses its canonical one-dimensional
subset/Wick pair coefficients and Cartesian Coulomb states, differentiates
these factors with the existing scalar AD, and emits their product assembly.
One shared CUDA factor library covers orbital-through-f and auxiliary-through-g;
groups of at most 256 host-only metadata entries retain exact component selectors
and the established callback ABI. Scientific program identities do not change
with this schedule; executable/source identities still distinguish builds.
One-electron and scalar/AO leaves keep their existing lowering. The explicitly
selected partial development inventory retains the expanded schedule; missing linked factors
never request runtime compilation or an approximate fallback.

The finite full integral selection can be generated before compilation:

```bash
python tools/complete_hessian_aot_inventory.py \
  --inventory manifests/hessian_aot_development.json \
  --families overlap kinetic nuclear_attraction eri three_center_eri coulomb_metric \
  --max-angular 3 --max-auxiliary-angular 4 --integral-schedule factorized \
  --df-long-range \
  --output build/hessian-full.json
```

Select that file with `-DGENERATIVEQC_HESSIAN_AOT_INVENTORY=<absolute-path>`
to retain an external selection equivalent to the complete default.
Enumeration, source emission and a passing primitive gate do not by themselves
qualify a complete compiled package or a molecular endpoint. The factorized
schedule preserves ordered FP64 radial contraction, but changes factoring
within each primitive and therefore has independent libcint value/gradient/JVP
gates. Its internal DF unit-Gaussian slots are compile-time explicit: every
physical primitive exponent remains strictly positive. The ordinary four-center
geometry binder continues to reject zero exponents. Native scratch bounds do
not imply that compiler-generated CUDA local/stack storage is free; inspect
compiled resource usage and complete endpoint behavior before performance claims.

Scalar panels use `[field,lane]` FP64 layout with input order in the native
descriptor. Integral records use `[exponents,center_xyz,primitive_scale]`; output
is `[component,value/gradient/gradient-JVP]` with all mathematical centers
retained. Attraction uses unit nuclear charge, so the native record scale must
include the actual charge and radial contraction weights. Component normalization
belongs to the enclosing public projection (or the scale for a single-component
consumer), exactly once; raw leaves do not normalize Cartesian components.
The caller must initialize the device error flag, keep buffers/stream alive and
discard all results after any nonzero error. Scientific descriptor identities
authenticate logical programs, not executable bytes or a converged SCF state.

The same opt-in library includes the generic native solver in
`src/response/cuda_gmres.hpp`. Its linked CUDA kernels keep Arnoldi vectors,
scaled norms, modified Gram-Schmidt projections, Hessenberg/Givens coefficients,
triangular solves and candidate/true-residual arithmetic on the device. A
bounded CUDA conditional graph evaluates termination on the device. A checked
scalar solve reads a setup status and a terminal receipt, not a checkpoint per
iteration. The operator callback enqueues capturable work on the borrowed
stream; the number of capture callbacks is not the executed action count.
Optional signed right preconditioning divides by the supplied diagonal;
entries at or below the requested gap floor fail. Projected convergence and
happy breakdown never bypass the true unpreconditioned residual gate.

The caller supplies the native CUDA operator, a borrowed stream and the exact
admitted workspace. Unless an explicit seed is passed, the initial iterate is
zero. Admission checks options, arithmetic overflow, byte budget,
alignment and nonaliasing before GPU work. There are no solver allocations or
runtime compiler/interpreter dependencies. On numerical failure, exhausted
iterations or a failed operator, the public solution remains unchanged. This
generic solver alone does **not** implement physical CPKS.

The opt-in library also supplies `src/response/cuda_cpks.hpp`: a native RKS/UKS
response controller using this GMRES and AOT TensorIR maps from
`generativeqc_compiler.method.ks_cpks`. It passes both UKS density blocks to a
single native induced-Fock callback. Metric motion, RHS/action and D/W response
are linked CUDA maps; D and W tangents are generated by compiler AD. W uses a
full occupied energy-matrix tangent, retaining off-diagonal occupied response
at same-space degeneracy. Empty/full spin populations are supported. The narrow
dynamic lowering binds full index-space identities, not witness sizes, checks
all retained primal/AD definitions and refuses unqualified primitives. It is a
materializing correctness schedule, not an optimized GEMM performance claim.

The WB97M-V grid generators additionally select checked single-consumer map
and contraction-epilogue fusion. A contraction is never duplicated by fusion.
Single-axis grid reductions use a deterministic 128-lane FP64 tree, including
one cooperative block per output element for AO-potential reductions. This
changes summation order, not precision; independent grid and complete-matrix
acceptance gates still apply. Other affine-lowering consumers retain the
materializing/ordered schedule unless they explicitly select these options.

Full native CUDA Hessians may retain a bounded CPKS operator in occupied–virtual
space. A complete builder projects compatible local XC and integral operators
directly into that space. The bounded unit-rotation builder otherwise uses
physical native CUDA actions, with a partial XC seed when available. Columns
not accepted from a factor proposal use GMRES with the requested controls. The
final physical Fock recomputes the compiler-generated stationarity residual,
which must pass the original unpreconditioned tolerance before D/W publication. A cached
matvec residual alone cannot qualify a solution. The cache borrows the exact
live frame/provider/device/stream and must be reset before replacing them.
The unit-column cache remains subordinate to its response and aggregate budgets.
When the FP64 complete projection passes its separate grid and integral work
checks, the matrix can use the remaining aggregate device lease. A complete
Direct builder that cannot retain its rows or scratch can use a unit-column
cache only if it independently fits the replay work and memory bounds.
Otherwise the matrix lease is released. A bounded FP64 Cholesky factor may
propose a starting solution but does not replace the residual gate. Setting
`max_resident_cpks_bytes` to zero, insufficient capacity or an optional
allocation failure retains ordinary
physical GMRES. For the strict
FP64 Direct Cartesian LDA/PBE RKS domain, the default dense solve reuses one
stream-bound graph with or without the cached operator. The per-column true
residual and physical CPKS audits feed an aggregate device receipt; the host
does not download per-column response panels. Standalone native
HVP frontends prepare an action-only owner: it reserves neither a dense private
candidate nor repeated-RHS storage. It still stages and validates each vector
before publication. A dense call on that owner is rejected without starting
response work or modifying output.

The opt-in `fp32-proposal` layout encodes each FP64 unit-rotation action into
one float column. Only the resident operator coefficients narrow; matvec
accumulations, Krylov vectors, induced Fock and curvature stay FP64. The
projected solve can spend at most half the configured iteration limit, capped
at twelve iterations, before handing off a private seed (or no seed) to the
physical operator. The original RHS determines strict tolerance in both the
seeded and zero-start cases. After convergence, the reconstructed derivative
density still passes the full physical stationarity check before publication.

The one-electron owner can replay independent precompiled primitive chains on
bounded internal CUDA streams, then fold their results in the original order.
The moving-grid owner can replay its immutable mixed affine schedule. Both
stage caller inputs into owned arena slots and retain the original numerical
and live-source publication gates. Graph resources are prepared in advance;
actions neither compile nor allocate. Explicit disables, insufficient arena
capacity and unavailable optional graph resources retain scalar CUDA launches.
These are bounded CUDA schedules, not CPU or reference-engine fallbacks.

The caller supplies a live-reference authenticator, coupled **native CUDA**
Fock provider, borrowed stream and exact bounded arena. Inputs and induced
Focks must be finite/symmetric; they are checked rather than silently repaired.
D/W outputs remain untouched on failed admission, authentication, numerical
checks, provider calls or exhausted GMRES. Publication follows a second live
authentication and true-residual acceptance. A device failure during final
copies invalidates both outputs. No numerical intermediate reaches the host.

`CudaKsPlan::prepare_resident_final_orbital_frame` separately exposes the complete
resident C/epsilon/D/F/S frame after the existing canonical physical-state proof.
Its column-major C and spin occupations are explicit, and cached leases submit
no new GPU work. Stale tokens and failed proof never publish a binding, and
preparation rejects capture before submission.
Borrowers must keep the owner alive and reacquire the exact token-bound pointers
before execution/publication; a copied binding is not a lifetime proof.
The private prepared-batch port exposes preparation and zero-transfer reborrowing
separately. `src/response/cuda_ks_cpks_reference.hpp` adapts that actual live
batch/item/token to the CPKS callback, checking all bound pointers, dimensions,
producer stream and current CUDA device. It cannot be moved while borrowed.

`CudaKsPlan::resident_final_grid` borrows that same accepted density together
with the actual XC owner's immutable packed AoBasis and quadrature. It requires
canonical preparation and returns no binding for stale tokens or a host-unfused
owner without a resident XC plan. The private prepared-batch grid-reference port
and `src/dft/cuda_ks_grid_reference.hpp` retain this live ownership boundary:
the nonmovable adapter reborrows every pointer, extent, stream and device before
grid execution/publication. Neither detached snapshots nor copying identity
labels authorize reuse. The batch must outlive the adapter and every consumer,
with no concurrent batch calls. This storage lease is intentionally functional-
neutral; evaluating WB97M-V at another model's density does not authorize a
stationary WB97M-V response. The complete molecular provider must also validate
the physical functional, exact/fitted exchange and VV10 model identity.

`src/dft/cuda_wb97mv_grid.hpp` supplies the separate native fixed-grid
WB97M-V semilocal plus bilateral VV10 density-response component. It borrows
validated packed AoBasis, immutable device quadrature and the exact reference
density under a live authenticator. RKS uses total D; UKS retains both physical
spin blocks, including semilocal cross-spin and total-density VV10 coupling.
Scalar coefficient/JVPs reuse compiler AD and the incumbent Libxc work policy;
the AO potential is the TensorIR density adjoint of the existing feature map.
Signed/indefinite directions never require an occupied/PSD factorization.

The caller-owned arena includes the complete dense first-AO-jet panel, retained
fields, staged potentials, map scratch and bounded pair tiles. The reference
fixes VV10's density mask on **both** legs, and its active-count squared must
fit the separate ordered-pair work limit before pair work starts. Tile capacity
does not bound total work. Native work receipts distinguish reference pairs,
response pairs and attempted response actions. Calls reject capture and fence
at finite/symmetry/authentication gates; failed actions do not publish outputs.
The retained native value potential and its response are qualified against
independent Libxc potentials plus a real-space VV10 oracle, including displaced
potential differences, real-spherical d/f records and unequal spin densities.
Exact empty-spin acceptance uses the original pinned upstream Maple C in
libquadmath and an explicit displacement-convergence study; binary64 Libxc
has the previously diagnosed Stoll cancellation at that boundary. The oracle
is test-only, never a runtime fallback.
The live molecular probe additionally starts with actual native WB97M-V
RKS/UKS SCF owners and executes canonical preparation, grid response and stale
publication rejection with Python/compiler paths unavailable. Arbitrary signed
density directions use isolated Libxc reference handles without optional FHC
projection, matching the declared unprojected density-kernel extension; default
handles remain untouched. Separate PSD displaced-density paths keep unmodified
default Libxc and independently qualify physical indefinite tangents. Both use
the same value/response gates as the standalone component. These tests cover
the live fixed-grid component only, not a complete molecular Hessian.
This is a correctness-first dense component, not a scaling/performance claim.
The grid adapter alone authenticates basis/grid/density storage, not a complete
physical model. `src/dft/cuda_ks_wb97mv_response.hpp` now supplies the enclosing
live-owner physical induced-Fock component. It verifies the entire native
WB97M-V identity, spin populations, primary approximation and exact LR
correction, then reconstructs **the actual accepted F** from H, full-range J/K,
exact LR exchange and the retained semilocal/VV10 value potential before exposing
an action. Copied labels do not replace reborrowing the actual source pointers.
The host-only `CudaKsResidentFockBinding` is available only after scalar canonical
validation, and is revoked by a new solve just like the orbital/grid leases.

Exact J/K and LR actions use an independent, unscreened canonical Direct source
on the borrowed producer stream, with caller-owned compensation and census
planes. Geometry-only screening makes the operator linear for arbitrary signed
directions. The primary SCF source's scratch/caches are not replayed or mutated.
For a dense restricted Direct Hessian, repeated induced actions may lease
row-major FP64 Coulomb and, for full-range hybrids, even exchange panels over
unordered public AO pairs. Preparation first audits the reference Fock through
the canonical route. The optional layout requires complete unscreened resident
integrals, no AO projection, and enough byte and per-action product capacity.
An antisymmetric density component contracts the complementary exchange term
from the same Coulomb rows, so admission charges its worst case without storing
a third panel. Byte, work, or allocation refusal keeps the canonical replay.
This lease is not used by standalone HVPs, DF, UKS, range-separated exchange,
or ordinary energy and forces. The CLI reports its retained bytes and aggregate
product bound separately from exact integral evaluations.
The dense-only FP64 builder also accepts those rows in the canonical AO
frame, provided fixed-point XC exposes compatible transition features and
the row build and two tiled half transforms fit the declared work and memory
bounds. For spherical orbitals it transforms only the MO coefficients and
keeps an independent canonical physical AO replay. The projection contracts
the signed full-range `J + exchange_coefficient * K` specified by the accepted
Fock graph. This path does not project fitted exchange, range corrections, or
nonlocal XC.
For admitted single-system DF sources, a read-only source seam borrows
the immutable raw-integral source and actual whitening operator. Raw values are
generated directly into separate response storage without device switching or
revoking occupied-projection leases. For pure Coulomb, the compiler contracts
the spin-summed density with raw three-centers, applies `W` and `W^T` to that
auxiliary vector, then projects it back into AO space. At fixed geometry this
also works with the accepted truncated `W`. The exchange maps instead reuse
prewhitened AO-pair panels for the density VJP of the fitted energy. Fitted LR
exchange, when selected, uses its own erf source and whitening; it is never
substituted by full-range exchange. The maps accept indefinite density
directions without an occupied-factor approximation. Missing raw sources or
device whitening and mixed primary approximations fail closed.

Device bytes, conservative Direct ERI work, scalar IR visits and padded
FP64 matrix-product slots have separate checked bounds. The compiler lowers
eligible two-panel contractions to shared-memory CUDA tiles and charges the
padded shape, including tail tiles. Small contractions use the scalar map;
both schedules include their AD primal validation dependencies. Temporary
slots are reused after their last stream consumer; published results stay
live until the final finite-value gate. Optional canonical Direct storage is an
explicit admission requirement, not permission for a density-screened fallback.
No endpoint performance claim follows from this schedule. Preparation allocates;
actions do not allocate, compile, run Python/CPU contractions or switch devices.
They support the coupled `solve_cuda_cpks` callback and reauthenticate before
publication. Real molecular RKS/UKS Direct/DF tests exercise both the physical
action and CPKS D/W responses with Python/compiler paths unavailable. Independent
PySCF raw/full-range/LR integrals, Libxc/VV10 potential differences and displaced
generalized-eigenprojector dense solves provide numerical acceptance; the
synthetic displaced-SCF tests remain separate regression coverage.

The standalone CUDA grid response can also take explicit rVV10 parameters.
Its fixed and moving schedules differentiate the same ordered-pair energy,
including the kappa-dependent Gaussian prefactor, both pair legs and the local
beta term. The molecular active set and ordered-pair cap have the same contract
as for VV10. An explicit standalone parameter set does not authorize a new
molecular composition. The native r²SCAN+rVV10 binding below authenticates
the accepted SCF model and its actual quadrature before setting these options.

`src/dft/cuda_grid_geometry.hpp` supplies the separate native moving-grid
**geometry source**. It caches ordinary AO spatial jets through order three
from the existing AOT Gaussian AD and returns first/mixed-second geometry
responses for the value/gradient prefix. Its build-time Taylor AD uses
point-owner motion minus basis-center motion, including the correct mixed
spatial multiplicities for Cartesian and real-spherical records.

Moving Becke weights borrow the actual immutable CUDA pre-partition atomic
measure, owner ordering and partition policy through `CudaKsGridReference`.
Host-only quadratures retain fixed-grid capability but do not acquire moving
geometry by dividing partitioned weights or rebuilding a CPU quadrature.
Preparation verifies the supplied primal partitioned weights in dimensionless
partition units, using the actual atomic measure to account for far-radial
roundoff amplification. A zero atomic measure requires a zero reference weight.
Scalar norm,
ratio, smooth switching and mixed product derivatives are compiler-generated;
native traversal retains common binary scaling for the entire four-component
product jet. Exact-zero factors need no division by a factor. Pair-center jets
are prepared once per action and reused across bounded point tiles, without
atom-count-specific compilation. A matching completed stationary-force owner
can lend its FP64 center distances and unit separations. The moving-grid owner
still generates the directional and mixed tangents, and a force reset revokes
the lease. The force tiles and lower-order active-AO masks do not qualify as
order-three collocation caches. Point-pair visits and cached/output AO values
have checked semantic-work bounds independent of the workspace bound. A separate
conservative Gaussian primitive/polynomial-term bound admits preparation work;
small AO outputs alone do not bound contraction cost. Packed basis indices,
primitive ranges/exponents and supported polynomial records are device-validated
before the existing trusted AO leaf or nuclear-direction indexing executes.

The caller supplies one arena. The standalone `mixed()` path stages disjoint
AO/weight outputs, finite-checks them and reauthenticates before publication on
the original ordinary stream. The stationary Hessian borrows the same checked
panels on that stream instead of allocating and copying a second set. Capture,
coincident centers, multiatom point-center norm singularities,
invalid primal measures/weights and revoked owners reject. One-atom quadratures
need no norm differentiation and allow a point at the center. A CUDA error
during final publication invalidates both outputs. Independent polynomial
Gaussian and displaced extended-precision Becke-value tests cover mixed
derivatives, translation/swap symmetry and actual native RKS/UKS Direct/DF
grid ownership with Python/compiler paths unavailable.

The mixed action also lends `[left/right,point,xyz]` motion gathered from the
actual owner-atom directions on CUDA. Any prepare/mixed attempt, including a
rejected attempt, expires the borrowed panels and motion lease.

If all order-three AO jets do not fit, the moving-geometry arena can retain
an immutable prefix of grid points and use the same generated evaluator for
the remaining points in contiguous replay tiles. The full mixed output still
has to fit. When an independent VV10 geometry owner shares the budget, the
first geometry retains either the full jets or only replay scratch, leaving
the unused bytes available to the second owner. Before the action, the
endpoint admits all `3N+1` mixed passes for an HVP (or `3N*(3N+1)` for the
full matrix) against a separate `2^33` conservative primitive/polynomial
bound, charging only the points that are replayed. There is no host or
lower-precision fallback. The CLI reports arena bytes and separate resident
preparation and replay work bounds; these are not measured flop counts.

`CudaWb97mvGridResponse` now has an opt-in `nuclear_response` arena layout.
`prepare_nuclear_direction` consumes AO, measure, point and signed RKS/UKS
density directions and publishes the moving grid Fock derivative. It copies
right-direction inputs and caches the complete semilocal/VV10 field-partial
JVP once. `nuclear_mixed` combines those retained partials with compiler-AD
left/mixed AO features and moving weights into a device scalar. Both moving
VV10 legs, coordinate and weight partials, the local beta term and physical
tau cotangents participate. No VV10 pair traversal repeats per left coordinate.
Zero right density gives the frozen nuclear grid Fock; nonzero right density
includes its total directional response. This is not the integral Fock or a
complete stationary Hessian.

For a wide, dense Hessian, the frozen grid can also retain four density–AO
product panels. Their actual size is charged to both the grid lease and the
remaining device budget after the other retained response maps. If either
budget is too small or the allocation is refused, the grid uses the existing
uncached contraction.

The ordinary fixed-grid layout remains the default and incurs no nuclear
storage or traversal. Nuclear admission separately bounds caller arena bytes,
ordered pair evaluations and compiler-counted materialized affine term visits,
including AD primal dependencies. All execution stays on the authenticated
original device/ordinary stream, without allocations, runtime compilation or
host numerical contraction. Any prepare/apply/right-direction attempt expires
the armed right cache. Validation, alias, capture, finite-value and live-owner
gates precede transactional publication. Independent Libxc/real-space VV10
value/potential differences qualify synthetic s/p/spherical d/f data and actual
native RKS/UKS Direct/DF geometry. Arbitrary signed molecular directions use
separate upstream Libxc handles without its optional FHC PSD projection;
interior positive-definite cases retain the default unmodified oracle.

`src/integrals/cuda_one_electron_response.hpp` supplies a separate native
compiler-AD overlap and `T + effective-point-charge attraction` nuclear source.
It consumes the actual normalized AoBasis packing, including Cartesian
component normalization and real-spherical expansions through f. Primitive
coefficients contain radial normalization only; public projection coefficients
are applied exactly once on CUDA. The method supplies finite symmetric core/
overlap weights and their right-direction responses, including signed weights.
The source publishes core/overlap values and directional matrices together with
weighted nuclear gradient/HVP vectors. It retains every mathematical center
until deterministic physical-atom scatter, including coincident centers.

The caller provides a bounded arena and a live basis/effective-charge
authenticator. Host preparation selects integer shell topology and linked
program descriptors only. Actions build radial records, evaluate AD leaves,
project public matrices and contract derivatives on CUDA, without allocation,
runtime compilation, Python or CPU numerical contraction. The linked inventory
must cover every required ordered Cartesian component exactly once; missing,
overlapping or malformed closure fails before CUDA work. Independent limits
bound jobs, primitive-component evaluations, public projection terms and arena
bytes. `projection_terms` is the conservative nine polynomial-term products per
public AO pair/component/radial tile, not an endpoint timing. A radial tile in
`[1,64]` bounds storage but does not reduce primitive work. All six outputs are
private until finite/symmetry and live-owner reauthentication gates pass. Failures
before publication leave them unchanged; a CUDA publication failure invalidates
all six. Actions reject aliases, foreign streams/devices and stream capture.

`src/dft/cuda_ks_one_electron_response.hpp` connects this source to an actual
canonical native KS batch. Integer topology/effective charges come from the
prepared Fock owner's normalized System; basis storage comes from the live grid
binding. Independent arena/charge storage never overwrites provider scratch.
Both bindings are reborrowed on every action and before publication. ECP core
removal is retained, but **residual local/nonlocal ECP projectors are not included**.
The adapter does not invent spin/HF factors or supply stationary D/W policy.

The partial development inventory is intentionally unchanged. A complete
one-electron closure can be generated **at build time** with
`tools/complete_hessian_aot_inventory.py --families overlap kinetic nuclear_attraction
--max-angular 3 --inventory manifests/hessian_aot_development.json --output <inventory.json>`,
then selected with `-DGENERATIVEQC_HESSIAN_AOT_INVENTORY=<absolute-inventory-path>`.
`tests/python/test_native_one_electron.py` compares all ordered s/p/d/f public
matrices, first directions and weighted mixed response with independent displaced
libcint/PySCF values. The standalone probe starts from the native System
normalizer/AoBasis; actual RKS/UKS Direct/DF owner tests also compare primal H/S
with the accepted native frame and verify revocation without publication.

For canonical Cartesian monomial records and contiguous generated component
blocks, each native AO pair uses only its matching integral component. Device
preparation checks the monomials and their order before accepting the quoted
schedule. Projection work counts the selected components; spherical expansions
and noncontiguous component blocks retain the general contraction.

`src/dft/cuda_wb97mv_nuclear_jk.hpp` supplies the separate native ordered-quartet
J/K nuclear source. Compiler TensorIR VJP/JVP generates the RKS/UKS energy,
integral weight and its right-density response, four density-incidence Fock
contributions, and frozen-density nuclear Fock motion. The exact operator uses
full-range primary plus exact LR correction; individual Coulomb/SR/LR parts are
available for independent qualification. Signed symmetric D and dD are allowed.
Fock nuclear motion holds D fixed, while the stationary mixed nuclear vector
retains right dD; consumers must not double count CPKS relaxation.

The mandatory bounded shell-quartet cache stores raw value/twelve gradients/
twelve gradient JVPs once per primitive component. Through f its maximum is
25*10,000 FP64 values, not a molecular ERI tensor. Public Cartesian/spherical
polynomial terms gather this cache instead of repeating integral work for every
public quartet or left coordinate. Native deterministic incidence/physical-atom
reductions publish energy, Fock, frozen-density Fock direction, weighted gradient
and HVP jointly after finite/symmetry/live-owner gates. Separate primitive,
projection-term, reduction-term and arena budgets fail before execution; actions
allocate nothing, execute no Python and perform no CPU numerical contractions.

The native source additionally admits an optional last-direction resident jet
pool, bounded by `CudaWb97mvJkOptions.max_resident_integral_bytes` (64 MiB by
default) and the existing arena/aggregate device budgets. Zero disables the
persistent pool; insufficient capacity can select canonical tiled streaming.
All mandatory DF/ECP storage is reserved before this optional pool. Reuse requires
an authenticated immutable basis lease and an exact device comparison of every
right-direction coordinate. Pointer equality is insufficient: jets include the
right-direction HVP. Current D/dD are always reprojected, so frozen-density RHS
and relaxed contractions can share jets without sharing density-dependent
results. The pool stores one source per ERI eightfold shell-symmetry class;
projection permutes both Cartesian component strides and gradient/HVP center
slots back to each ordered group. Per-quartet streaming retains the fully ordered source.
Work admission remains conservative against the ordered upper bound, while
receipts count the actually selected builds. Reprepare or a failed cache rebuild
invalidates reuse. One CTA performs
the ordered incidence reductions with barriers; physical-atom and energy outputs
are disjoint, with no floating-point atomics or changed public reduction order.
Symmetry-related primitive accumulation can differ at FP64 roundoff and remains
subject to the same independent scientific acceptance gates.
CLI work receipts expose `exact_integral_source_builds`,
`exact_resident_integral_hits` and `exact_resident_integral_bytes` alongside actual
primitive-component evaluations. Residency is not a multi-RHS solver or a
guarantee of endpoint speedup.

For a streamed dense frozen table, the exact J/K owner can build sparse lists
of active Fock and HVP owners for each projection interval and right atom. It
uploads each window's lists once and reuses them for its three Cartesian axes.
Projection emits only the frozen fields. Small groups can fold them in shared
memory. Larger windows use the existing arena projection slot for the field
planes and one FP64 partial per incidence. Fock incidences sum in lexicographic
rest-AO order. HVP incidences sum in quartet-then-center-slot order, combining
repeated slots for the same atom. This covers spherical d as well as larger
Cartesian or spherical groups with complete linked integral coverage.

Each nonempty segment has one output-owning warp. The compacted entries retain
group and incidence order and use a fixed FP64 warp tree. Segment owners are
32-bit output indices and partial references are 32-bit run-relative offsets.
A window with a common anchor subtracts the same segment increment from the
omitted translation column.
Compaction can change roundoff relative to generic reduction. Checked offsets,
the batch and workspace allowances, and `max_frozen_owner_bytes` bound the
device lists and simultaneous host staging. If list construction is refused,
the window uses the generic reducer with the same integral source and projection
intervals. The frozen table is private until the enclosing transaction succeeds.

`src/dft/cuda_ks_wb97mv_nuclear_jk.hpp` binds actual accepted D and normalized
basis/topology from live KS grid/Fock owners. It shares complete WB97M-V model
admission with the induced-Fock provider. **DF owners admit only the exact LR
correction here**; fitted primary J/K nuclear response remains separate and is
never silently replaced by exact integrals. All ordered requested integral
components must already be linked. Build-time closure can be selected with
`tools/complete_hessian_aot_inventory.py --families eri --max-angular <0..3>
--radials full_range long_range short_range`; generation/admission alone is not
numerical angular qualification. `tests/python/test_native_wb97mv_nuclear_jk.py`
qualifies s/p/d numerical components, resident/streaming/budget fallback parity
and actual RKS/UKS Direct/DF owner lifetimes;
injected CUDA-free closure tests additionally check largest through-f storage
and work admission, not through-f integral numerics.

`src/dft/cuda_wb97mv_df_response.hpp` supplies native fitted radial
algebra from the stationary DF TensorIR programs. Reference maps return
energy, spin Fock and raw three-center/metric cotangents. Response maps return
frozen-D Fock motion and source-weight JVPs retaining dD, dA and dM. Full-rank
pure Coulomb retains only the fitted auxiliary charge `x = M^-1 (A:D)` in
addition to raw values and weights. The frozen-density tangent applies
`W^T W` to `dA:D - dM x`; the source-weight tangent also includes `A:dD` in
the solve and differentiates the external density leg. There is no explicit
inverse or fitted AO-pair panel on this path.

For exchange the native arena retains the fitted panel `B = A M^-1` and spin
panels `D B`. Its full-rank tangent uses `dB = (dA - B dM) M^-1`, rather than
forming the dense inverse tangent. The exchange Fock tangent reuses the same residual, and
the metric-weight tangent contracts one leg of the differentiated auxiliary
Gram and adds its transpose. The full-rank schedule consumes the residual in
the frozen Fock before building the dressed fitted tangent, reducing the number
of large live buffers. The physical inverse respects the actual whitening
orientation `W^T W`; no occupied-density, frozen-metric or symmetric-W assumption
is made. Generic compiler contraction planning runs before both
emission and work counting: all scheduled nodes, including AD validation
dependencies, avoid quartic-orbital or quartic-auxiliary contraction work and
quartic intermediates. Preparation and action terms are counted separately;
the retained panels and the largest map's scratch are both charged to the arena.
Arena, scalar-term, and tiled-product bounds fail before work.

For a separated truncated branch, define `V = f(M)` with `f(λ) = 1/λ`
on the retained roots and `f(λ) = 0` on the discarded roots. The induced
density response still uses the fixed `V = W^T W`. The nuclear direction uses
`δV = Df(M)[δM]`; fitted maps supply `G = ∂E/∂V` and `δG`. The raw metric
weight is `Df(M)[G]`, and its direction is `Df(M)[δG] + D²f(M)[δM,G]`.
The spectral maps reuse the SCF frame and analytic first and second divided
differences. They include rotation between retained and discarded eigenspaces,
without inverse gaps between roots in the same branch. For pure Coulomb,
`G = (A:D)(A:D)^T/2` is rank one: apply `δV` directly to `A:D` and reuse
the rotated `δM` for the metric pullback. The two ordered contributions to
`D²f(M)[δM,G]` are transposes, so both paths contract one leg and add its
transpose in the eigenbasis before rotating back. Exchange caches `QᵀGQ`,
shares `QᵀδM Q` with the inverse tangent, and combines the two terms of the
moving pullback before one return rotation. The dense rotations use the
generated matrix-product schedule. The `δB = δA V + A δV` solve acts on
unique, symmetrized AO pairs; the result expands to both AO orientations
before the spin contractions. In the exchange three-center cotangent the
two density-motion legs are transposes, so one leg plus its transpose
supplies both. Computing the dependencies of `δG` first and allowing
lane-local adds to overwrite dead scratch operands reduces the arena
without publishing partial outputs. No dense spectral derivative tensor
or new eigendecomposition is formed. Admission charges packing, expansion,
scalar visits and padded matrix products to their respective bounds.

`src/dft/cuda_ks_wb97mv_df_response.hpp` borrows actual accepted D, raw integral
source, whitening and the accepted sorted eigensystem for each fitted radial
provider. It prepares retained raw public A on the
original stream without borrowing or revoking occupied-projection/J/K scratch.
The single device-byte bound includes retained A and all algebra storage.
Full-rank admission requires the smallest metric eigenvalue to exceed
`max(1.1 * relative_cutoff, 64 * eps) * largest_eigenvalue`. For a truncated
source each normalized eigenvalue must be separated from the relative cutoff
by more than `max(0.1 * relative_cutoff, 128 * eps)`; roots below
`-128 * eps` times the largest root are rejected. Cutoff-unstable metrics fail
without Direct substitution. Signed symmetric dD
is accepted. Immutable reference weights are retained; actions allocate nothing,
use no Python/CPU numerical contraction and reauthenticate before all seven
outputs are published. Raw dA/dV are supplied by a separate integral consumer;
this algebra adapter does **not** supply nuclear derivatives itself.

`tests/python/test_wb97mv_df_response_compiler.py` checks the compiler maps
against independent expanded fitted ERIs and source derivatives, including a
nonsymmetric whitening gauge. `tests/python/test_native_wb97mv_df_response.py`
compares the compiled maps at runtime-sized signed RKS/UKS shapes and actual KS
owners against independent NumPy/libcint values, and exercises finite,
symmetry, alias, capture, stream, cutoff, resource and revocation gates.

`src/integrals/cuda_df_nuclear_response.hpp` supplies a separate bounded two-pass
raw DF nuclear source. The first pass publishes full ordered public A, V and
their geometry directions. After inverse/Fock/weight AD and right density
response, the second pass contracts fixed/moving raw cotangents into a nuclear
gradient and its HVP. Compiler AD remains the derivative authority; the native
owner gathers actual normalized primitives, caches one shell's mathematical
center derivatives and applies fixed public expansions exactly once. No global
coordinate-major derivative tensor or fitted four-center tensor is retained.
All coincident mathematical-center incidences survive deterministic scatter.

`src/scf/cuda_density_fitting_basis.hpp` exposes only the actual immutable DF
basis arrays and six-term-capable auxiliary-g projection ABI, not mutable
integral/J/K scratch. `src/dft/cuda_ks_wb97mv_df_nuclear.hpp` binds this source to
the actual accepted RKS/UKS WB97M-V DF owner, integer normalized orbital and
auxiliary topology, original stream and full live-state identity. Actions stage
all outputs and reauthenticate before publication. Both passes explicitly
charge primitive-component evaluations and repeated component-tile radial
records; conservative reduction bounds include primitive-field sums, cache
accumulation, projection and physical-center scatter. These receipts are not
FLOPs or complete-endpoint timings.

The AOT inventory builder accepts `--max-auxiliary-angular 4` independently of
the orbital-through-f bound. A native consumer requires complete nonoverlapping
linked tiles for every actual ordered shell class and fails closed otherwise.
Admission/generation support does not imply numerical qualification of the full
f/f/g closure. `tests/python/test_native_df_nuclear_response.py` compares raw
values, first derivatives and weighted HVPs with independently normalized
Cartesian libcint sources and independently applied Cartesian/spherical
projections. Its actual RKS/UKS source/inverse/moving-weight chain remains a
component test, not a stationary Hessian.

The default Hessian AOT inventory includes fitted long-range leaves. To include
them in an explicit inventory, add `--df-long-range` to
`tools/complete_hessian_aot_inventory.py` with both DF families selected.
This adds fixed `omega=0.3 bohr^-1` erf-Coulomb metric and three-center tiles
alongside the full-range tiles. The raw two-pass consumer checks the requested
range against the borrowed DF source and exact linked closure. Set
`GENERATIVEQC_HESSIAN_TEST_LONG_RANGE_DF=1` in the raw-probe Slurm tests to run
the independent long-range s/p and f/g checks. The fitted response component
also has exchange-only compiler graphs for RKS/UKS; they do not introduce a
second Coulomb contribution. `test_fitted_long_range_stationary_hessian`
independently rebuilds both metrics at every displaced geometry and reconverges
the determinant before taking energy differences. The optional displaced-force
test also requires linked `wb97mv_rks` and `wb97mv_uks` stationary force profiles
and `GENERATIVEQC_HESSIAN_TEST_WB97MV_FORCES=1`.

`src/integrals/cuda_ecp_nuclear_response.hpp` supplies a separately bounded
residual-ECP nuclear source. Build-only `integral.ecp_fixed_grid` freezes the
incumbent coarse/refined quadratures; radial potentials and the sixteen real
s/p/d/f projectors retain the existing compiler graphs. Each ECP-center radial
layer collocates ten spatial AO jets once and retains their fixed harmonic
projections. Compiler AO Taylor AD and the stationary AO bilinear VJP/JVP supply
local/nonlocal matrices, frozen-density geometry directions, total-density
gradients and joint geometry/density HVPs. The weighted pullback reduces
quadrature rows by AO and Cartesian axis, then gathers the compact gradient
and HVP contributions with opposite signs to the ECP center and AO owner.
An AO on the ECP center has no relative motion. This uses six doubles per AO
and a fixed FP64 reduction order, without replaying the jet contraction for
each left atom or retaining a coordinate-major derivative tensor. The Coulomb
tail remains in the separate effective-charge attraction and nuclear-repulsion
sources.

`src/dft/cuda_ks_wb97mv_ecp_nuclear.hpp` binds this residual source to actual
accepted WB97M-V RKS/UKS Direct/DF owners. It borrows normalized native AO basis
and physical spin densities, stages immutable normalized residual terms once,
and uses generated CUDA spin sums for D/dD without occupancy/half factors.
All staged terms, sums and scratch count against the explicit device budget;
source work receipts distinguish collocation, harmonic projection, affine work
and conservative reduction bounds. Actions reauthenticate the complete model,
canonical frame, source identity and original stream. Both quadratures must
pass the incumbent matrix/derivative convergence policy before any of the four
outputs is published. Finite, symmetry, resource, alias, stream, capture or
revocation rejection preserves all outputs; a CUDA publication fault may leave
partial copies. The source does not mutate ordinary J/K or occupied projections.

`tests/python/test_native_ecp_nuclear_response.py` independently qualifies
local/projector matrices and physical first derivatives with libcint, validates
the analytic oracle against displaced energies, and checks moving-density HVPs
against displaced analytic gradients at two steps. Synthetic Cartesian and
real-spherical through-f and multicenter sources complement accepted RKS/UKS
Direct/DF s/p owner fixtures. Nonconvergent quadrature must fail without
publication. These are source/component gates, not complete stationary molecular
Hessians or complete-endpoint speed measurements.

## Native stationary composition and CLI

`CudaKsWb97mvHessian` binds the actual accepted native state and composes H/S,
exact or fitted primary J/K, its accepted exact or separately fitted LR correction,
residual ECP, moving XC/VV10/Becke
and nuclear-repulsion sources around one native coupled-spin CPKS solve per
right direction. Reference W reuses the primal of `method.ks_cpks`'s existing W
JVP. Compiler TensorIR owns physical D/W spin totals, negative overlap weights,
frozen nuclear Fock assembly, pair-incidence signs/reductions and final sums.
Native code owns only resource/lifetime/traversal and finite/publication gates.

The linked integral emitter assigns one CUDA block to each raw component and
evaluates up to 64 independent primitive records concurrently. Shared storage
holds scaled fields until one lane contracts them in the original radial order;
this is not a reassociated tree sum or floating-point atomic reduction. Longer
record lists stream successive bounded batches, and every lane participates in
the failure barrier before a component can publish. The derivative graphs,
normalization, shell/AO projections and global workspace contract are unchanged.

The frozen pass uses zero density/weight motion. After converged CPKS, the
second source pass includes solved dD/dW. DF retains dA/dV across that boundary,
reruns the full inverse/source-weight AD with dD, then contracts the raw source.
With fitted LR, the second radial owner retains its own raw panels, inverse,
cutoff and weights across that boundary. Both fitted frozen Fock derivatives
enter the same CPKS RHS; both moving-weight contractions enter the same HVP.
Neither fitted source is replaced with Direct J/K. Nuclear grid preparation
traverses VV10 pairs once per right density direction; left-coordinate mixed
contractions reuse its retained JVP and cached spatial AO jets. Pair incidence
gathering uses O(atoms squared) work rather than scanning all pairs per atom.

For independent XC/VV10 meshes, the linked Hessian authenticates both SCF
quadrature leases against the same canonical density. The semilocal owner
does not allocate or traverse the pair domain. The VV10 owner moves its own
AO jets, weights and point coordinates, with the bilateral active set frozen
at the central state. The fixed-density nuclear Fock panels are summed before
CPKS, the two induced panels are summed at each trial density, and the mixed
contractions are summed after the same solved density response. No second
CPKS solve is introduced. Both owners fit within the aggregate device budget;
the two geometry layouts share the geometry cap, and the two XC layouts share
the grid-response cap. Admit mandatory tiles before growing optional storage.

Full Hessians may additionally retain frozen exact J/K Fock derivatives and
frozen HVP columns under the aggregate byte budget and any explicit native
`max_frozen_exact_bytes`. Without an override, ordinary grids retain their
smaller cache target. A larger wide-grid cache uses spare capacity unless the
screened dense-only source requires it, in which case the columns are reserved
before that source is admitted.
For anchored windows with a complete factorized full-range s/p/d ERI closure,
the dense frozen sweep can evaluate one mixed jet per canonical primitive
component. It shares the geometry, Boys moments and Hermite factors across the
incident right atom-axes, contracts the fields in the original FP64 radial
chunk order, and retains only the current window's contracted jets. The same
AO projection and local fold read the selected right lane for each column.
Each projected increment also contributes its negative to the window's
omitted right-atom column.

The mixed layout reuses the invalidated directional jet slot and charges the
remaining jets and descriptors to the exact arena and batch caps before use.
Windows outside those caps, higher angular classes and non-full-range operators
use the per-column schedule. Omission-certified sources retain their certified
schedule. A mixed-layout allocation refusal can replan before binding the
arena. A producer failure after writes rejects the private table transaction.

Because exact J/K energy is quadratic in the signed spin densities, its solved
density contribution is the contraction `F_R(D) : dD`. This retains only
`3N * spin * AO^2 + (3N)^2` FP64 values, not four-index derivative jets. Standalone
HVPs do not construct this cache. Zero capacity, insufficient aggregate storage
or optional allocation failure preserves the original directional source passes.
DF uses this cache only for its exact LR correction; fitted-primary AD is unchanged.

Full Hessians may separately retain Cartesian core and overlap derivatives.
On a wide grid the default admits that cache by its actual size and the
remaining device lease. Larger wide-grid caches use slack after other optional
providers have been considered; ordinary grids retain their smaller defaults.
An explicit native `max_frozen_core_bytes` limits either layout. Zero,
insufficient capacity and allocation refusal keep the directional
one-electron replay.

In CLI receipts, `exact_primitive_components` counts primitive/component
visits, including one visit for all emitted lanes in a mixed primitive.
`exact_primitive_geometry_evaluations` counts geometry/Boys binds in the
ordinary ERI schedules, with separate accounting for prepared-geometry fills.
`exact_frozen_mixed_right_lanes` counts emitted 12-field primitive JVP vectors.
The mixed-window and source counts and extra arena bytes are available in CLI
receipts and in the dense operation's CUDA component trace.

The exact nuclear source admits a bounded canonical-source tiled schedule when
the complete ordered schedule exceeds its group, work or arena bound, or when
requested last-direction residency does not fit and tiling reduces primitive work.
When the tiled plan cannot satisfy its budgets, a legal per-quartet streaming
plan remains available; no host numerical fallback is introduced. Each tile
expands the distinct eightfold shell permutations with explicit Cartesian and
derivative-slot mappings, using the same linked compiler-AD leaves. Only one
tile resides on device. Adaptive subdivision preserves source reuse rather than
silently falling back to eightfold primitive replay. `max_source_groups` and all
primitive/projection/reduction bounds apply to the complete action, not per tile;
`max_groups` continues to bound a resident ordered tile. Shared publication
storage is reserved before admitting tile scratch. Disabling `source_tile` keeps
the original fail-closed ordered admission. Diagnostics expose source groups,
streaming tiles, source builds and frozen derivative contractions.

Dense restricted semilocal Hessians with 65–96 AOs can retry the grid planner
with factored adjoints when the initial layout is refused. The required nuclear
adjoint allowance uses the shared grid workspace capacity (#3342) for both
profiles. The ordinary retry retains the `2^34` affine-term limit. The explicit
wide dense profile requires at least 8 GiB of aggregate response capacity,
4 GiB of grid-response capacity and 3 GiB of exact-integral capacity. For the
retry it raises the affine-term limit to `2^37` and permits moving geometry up
to `2^29` spatial jet values and `2^31` AO primitive terms.

On the same retry with full-range Direct J/K, exact preparation tries the
ordinary caps first, then the existing certified dense-only route on an
eligible canonical source refusal. If neither admits the shape, the wide
profile can retry unscreened with `2^22` canonical sources and ordered groups,
`2^36` primitive component evaluations and projection terms, and `2^37`
reduction terms. Batching uses 4096-source tiles, with 384 MiB of batch
workspace and 96 MiB for the projection tile. The existing grid, integral and
aggregate arenas still bound all allocations.

Moving-grid preparation can admit the actual shell-derived AO primitive and
polynomial incidences instead of multiplying every AO by every primitive in the
molecule. The tighter bound is checked against device AoBasis records before
the first AO jet evaluation. Callers without this topology retain the generic
conservative bound, and understated metadata fails without publication.

All independent owners, generated scratch, staged values and complete Hessian
storage share an aggregate response-byte bound. Actions allocate nothing. CUDA
success and CPKS convergence are checked separately; one failed column prevents
whole-matrix publication. Raw Hessian symmetry is checked, not repaired.
CLI commands require CUDA FP64 and linked closure, and never start Python/JIT.
Their complete model is serialized from MethodIR at build time. Obsolete worker
options are rejected, as is CPU CLI execution rather than silently retaining a
Python fallback. The public Python CUDA API marshals inputs to this same native
owner; CPU and low-level development APIs remain separate consumers.

`test_native_wb97mv_stationary.py` uses independently reconverged libcint/Libxc
and direct-space VV10 values at two displacement steps. The native child has
interpreter/compiler discovery paths unavailable; other tests exercise actual
compiled CLI input/publication. These small-grid gates are not grid convergence,
exhaustive molecular coverage or GPU4PySCF endpoint-speed evidence. The default
Hessian AOT package supplies the factorized orbital-f/auxiliary-g integral
closure, including both Coulomb and erf DF sources. The
`test_fitted_long_range_f_g_ecp_full_hessian` regression tests complete
WB97M-V matrices at that combined angular boundary, not just directional
actions or leaf availability. It does not qualify higher shell orders or
establish that the high-angular endpoint is fast at production sizes.

For a source build with a verified compiler-cache launcher configured:

```bash
cmake -S . -B build/cuda-release \
  -DGENERATIVEQC_ENABLE_HESSIAN_AOT_LEAVES=ON
cmake --build build/cuda-release --target \
  generativeqc_hessian_aot_probe generativeqc_cuda_gmres_probe \
  generativeqc_cuda_cpks_probe generativeqc_cuda_wb97mv_grid_probe \
  generativeqc_ks_wb97mv_grid_probe \
  generativeqc_cuda_grid_geometry_probe \
  generativeqc_cuda_ecp_nuclear_probe \
  generativeqc_ks_resident_frame_tests
srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 --time=00:10:00 \
  env GENERATIVEQC_HESSIAN_AOT_PROBE="$PWD/build/cuda-release/generativeqc_hessian_aot_probe" \
  PYTHONPATH=python:. python -m pytest -q tests/python/test_hessian_aot_cuda.py
srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 --time=00:10:00 \
  env GENERATIVEQC_CUDA_GMRES_PROBE="$PWD/build/cuda-release/generativeqc_cuda_gmres_probe" \
  PYTHONPATH=python:. python -m pytest -q tests/python/test_cuda_gmres.py
srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 --time=00:10:00 \
  env GENERATIVEQC_CUDA_CPKS_PROBE="$PWD/build/cuda-release/generativeqc_cuda_cpks_probe" \
  PYTHONPATH=python:. python -m pytest -q tests/python/test_ks_cpks.py
srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 --time=00:10:00 \
  env GENERATIVEQC_CUDA_WB97MV_GRID_PROBE="$PWD/build/cuda-release/generativeqc_cuda_wb97mv_grid_probe" \
  PYTHONPATH=python:. python -m pytest -q tests/python/test_wb97mv_native_grid.py
srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 --time=00:10:00 \
  env GENERATIVEQC_KS_WB97MV_GRID_PROBE="$PWD/build/cuda-release/generativeqc_ks_wb97mv_grid_probe" \
  PYTHONPATH=python:. python -m pytest -q tests/python/test_wb97mv_native_grid.py \
  -k live_molecular
srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 --time=00:10:00 \
  env GENERATIVEQC_KS_WB97MV_GRID_PROBE="$PWD/build/cuda-release/generativeqc_ks_wb97mv_grid_probe" \
  PYTHONPATH=python:. python -m pytest -q tests/python/test_wb97mv_native_fock.py
srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 --time=00:10:00 \
  env GENERATIVEQC_CUDA_GRID_GEOMETRY_PROBE="$PWD/build/cuda-release/generativeqc_cuda_grid_geometry_probe" \
  GENERATIVEQC_KS_WB97MV_GRID_PROBE="$PWD/build/cuda-release/generativeqc_ks_wb97mv_grid_probe" \
  PYTHONPATH=python:. python -m pytest -q tests/python/test_native_grid_geometry.py
srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 --time=00:10:00 \
  env GENERATIVEQC_CUDA_WB97MV_GRID_PROBE="$PWD/build/cuda-release/generativeqc_cuda_wb97mv_grid_probe" \
  GENERATIVEQC_KS_WB97MV_GRID_PROBE="$PWD/build/cuda-release/generativeqc_ks_wb97mv_grid_probe" \
  PYTHONPATH=python:. python -m pytest -q tests/python/test_wb97mv_nuclear_grid.py
srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 --time=00:05:00 \
  build/cuda-release/generativeqc_ks_resident_frame_tests
srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 --time=00:30:00 \
  env GENERATIVEQC_CUDA_ECP_NUCLEAR_PROBE="$PWD/build/cuda-release/generativeqc_cuda_ecp_nuclear_probe" \
  GENERATIVEQC_KS_WB97MV_GRID_PROBE="$PWD/build/cuda-release/generativeqc_ks_wb97mv_grid_probe" \
  PYTHONPATH=python:. python -m pytest -q tests/python/test_native_ecp_nuclear_response.py
```

For the exact empty-spin grid tests, also set
`GENERATIVEQC_WB97MV_WIDE_ORACLE` to the independent upstream quad executable
emitted by `tools/qualify_wb97mv_tail.py::oracle_source` from the pinned archive
and built with a verified compiler cache. Without it those boundary cases are
explicitly skipped, not qualified. No quad/Python oracle runs in production.

The Python test driver supplies independent quadrature/Libxc/real-space oracles;
numerical leaves and response components execute in standalone native processes,
including tests with unavailable Python paths and an empty executable search
path. These validate components, not a complete stationary molecular endpoint.
These component receipts do not themselves qualify the native stationary
composition, complete integral closure or production CLI. Run the independent
molecular and actual CLI/public-frontend gates for the selected linked inventory;
component tests alone cannot establish complete endpoint speed.

## CPU/development representation, spin and fitting

The following Python owners serve CPU and explicit low-level development calls.
Public CUDA calls instead use the native stationary owner described above,
including its independent orbital/auxiliary layouts and linked through-g
auxiliary admission.

`generativeqc.hessian_basis` reads native normalized AO expansion records
to construct a fixed Cartesian/public map. Integral densities and cotangents
are pulled back to Cartesian derivative workspaces; operators are projected
back. SCF, quadrature and CPKS remain in the original spherical variational
space. No angular map is fitted from grid values.

`generativeqc.spin_stationary` solves coupled alpha/beta CPKS, retaining
cross-spin Coulomb and functional kernels, 1/0 spin occupations, and empty
occupied/virtual blocks. The nuclear RHS includes the canonical metric
connection with `(epsilon_a + epsilon_i)/2`; metric density and
energy-weighted-density response enter every nuclear column.

The prepared RSH-DF approximation is **fitted full-range J/K with short fraction
0.15, plus exact LR exchange with fraction 0.85**, not separately fitted SR
exchange. The reported SR source is fitted full-range exchange minus its exact
LR part; the LR source retains fraction 1. `integral.df_second` differentiates
the existing physical two-/three-center Hermite/Boys primals. TensorIR VJP/JVP
programs in `method.stationary_df_second` generate energy cotangents, Fock
response and full-rank inverse-metric response. A second native/AD Fock audit
checks the fitted primal before executing nuclear response.

DF keeps bounded dense three-center and metric sources, never a global
coordinate Jacobian or a fitted four-center tensor. `integral_budget_bytes`
also bounds these sources and remaining TensorIR execution workspace;
compiler/library/metadata and borrowed native-provider storage remain separate.
The CPU auxiliary AO adapter currently supports through f. Rank-truncated metrics
and metrics within 10% of the native relative cutoff fail explicitly: freezing
retained eigenvectors or silently using exact integrals is not permitted.

## ECP and CUDA ownership

The native CUDA stationary owner and public frontends admit canonical
LDA/PBE/PBE0/B3LYP for both spin layouts: Direct or cutoff-separated CUDA DF, each
with all-electron or scalar semilocal ECP integrals. The owner authenticates
the converged semilocal model and the Coulomb-only or full-range hybrid Fock
operator before binding the fixed and moving grid response and the matching
compiler-generated nuclear source.
The grid reuses the scaled LDA/PBE SCF point evaluator and its directional
response. B3LYP differentiates the existing production potential over the
physical density/gradient inputs, with an exact tangent specialization for
an empty spin block. These branches differentiate the quadrature measure
without allocating or traversing VV10 pairs. The fully fitted model has no
exact nuclear quartet source: the fitted TensorIR maps use the live Fock
model's exchange fraction, or a Coulomb-only schedule for a pure functional.
With an ECP, the fitted primary still supplies only the two-electron response;
the effective-charge core and residual scalar ECP responses enter separately,
just as in the Direct model. Noncanonical global hybrid compositions are not
admitted. A linked inventory must cover the actual basis and operators; small
independent molecular fixtures make no performance or grid-convergence claim.

Canonical r²SCAN and r²SCAN-3c use an energy-derived continuation for admitted
fused, strict-FP64 NVIDIA CUDA calculations when native stationary force
support is built. Selection takes place before SCF, independent of the requested
properties or whether the Hessian package is present. It requires three Becke
partition iterations and the native force orbital inventory (through d for
Direct, through f for DF). AUTO, application precision budgets and host-unfused
execution retain the incumbent point policy. The separate SCF domain
(`0x52325302`, `r2scan-energy-derived-c2-v1`) binds the matching force and grid
Hessian action; an incumbent r²SCAN state is not interchangeable. The legacy
Python bridge can export variational arrays and quadrature explicitly for
reference comparisons but cannot evaluate derivatives in that domain.

The canonical r²SCAN+rVV10 composition selects the same variational
semilocal domain before SCF and additionally binds the MolecularV1 active
set to the shared or independent nonlocal quadrature. The accepted state pins
the rVV10 variant, damping constants and weight, with no exact or range
exchange. The fixed-density response and moving-grid Hessian both consume
that full identity. Scalar semilocal ECPs use the same effective-charge core
and residual-ECP response as bare r²SCAN; they do not change the rVV10 active
set policy. Host-unfused and mixed-precision execution are not admitted, and
the composition does not inherit the bare r²SCAN force binding.

With `GENERATIVEQC_ENABLE_HESSIAN_AOT_LEAVES=ON`, the Python and `hessian`/`hvp`
CLI entry points admit canonical RKS/UKS, Direct or cutoff-separated CUDA DF. The
complete named r²SCAN-3c path checks its method-owned spherical basis and
stages D4-BJ/ATM/EEQ and gCP Hessian actions before publication. The Python
`ResourceBudget` accounts for the retained D4 and gCP owners alongside the
SCF and stationary response. The correction-specific cap must also cover
both owners; gCP action scratch uses the Hessian arena, not a second gCP plan.
This requires a native CUDA gCP inventory and does not enable CPU composite
budgeting. The CLI reports
`correction_directions` and the actual SCF domain version. Build
`generativeqc_ks_wb97mv_hessian_probe` and run `test_native_wb97mv_stationary.py
-k 'r2scan_cuda_molecular_hessian or r2scan3c_cuda_complete_hessian'` under finite
Slurm `srun` with `GENERATIVEQC_KS_WB97MV_HESSIAN_PROBE` pointing to the probe.
The independent oracle reconverges the projected energy at each geometry and
adds independent D4 and gCP energies for the composite. PySCF, Libxc and the
upstream `dftd4` Python binding are test dependencies, not runtime fallbacks.
For both frontends run `test_wb97mv_hessian_cli_cuda.py -k r2scan`, with
`GENERATIVEQC_LIBRARY` and `GENERATIVEQC_WB97MV_CLI` selecting the matching
library and executable and `GENERATIVEQC_WB97MV_HESSIAN_CUDA_TEST=1`.

The native stationary endpoint also borrows D3 tables and atomic numbers from
the authenticated primal owner. Each direction runs three ordered device
phases: coordination and reference-weight derivatives, pair/ATM response and
CN cotangents, then the CN pullback and composition with the private electronic
candidate. The Hessian arena holds only linear D3 scratch and a single action,
not D3 pair tables per molecule or a separate dense Hessian. The numerical
publication gate rejects a hard cutoff boundary or nonfinite response. For
the public component oracle run `test_wb97mv_hessian_cli_cuda.py -k d3_cuda_complete_hessian`
with the upstream `dftd3` Python binding and the same Slurm setup. Subtracting
the bare electronic matrix isolates D3 for comparison with independent
displaced D3 gradients; it does not independently requalify the electronic part.

Standard D4(BJ-EEQ-ATM) correction admission follows the same separation:
authenticate the converged electronic provider first, then borrow the native
standard-profile D4 plan and its actual total molecular charge. Neither the
spin occupation convention nor the exchange approximation changes this
geometry-only action. The separate r²SCAN-3c profile still requires the
method-owned basis, matching variational SCF domain, and native gCP provider.
Run `test_wb97mv_hessian_cli_cuda.py -k named_d4_cuda_complete_hessian` with
`dftd4` for the standard-profile component oracle.

The CUDA Hessian owner requires the accepted token's strict physical Fock
proof. This proof excludes lower-precision operator phases, retained mixed
proposals, and provisional nonlocal targets. The configured integral-provider
precision is not proof of how the final operator was built. Once a compatible
AUTO solve produces a fresh strict frame, generation and model authentication
are the same as for an explicitly strict solve. No extra SCF or model switch
is performed in the response endpoint.

The C++ executable provides native `hessian`/`hvp` commands. Their Python-free
runtime, linked AOT build selection, controls and examples are
owned by [the native CLI guide](../user/native_cli.md#compiler-ad-dft-hessian-and-hvp).

The linked native owner amortizes fixed-geometry induced Fock actions with
optional, independently owned strict FP64 full-range/LR integral sources. Radial
operators have distinct immutable leases; DF retains its fitted primary source
and caches only the exact LR correction. Composite preparation reserves every
mandatory consumer before admitting these optional sources. Their values and
provider metadata are charged to the aggregate response budget; disabling
residency or insufficient capacity retains the compensated exact replay.

For small public shell products, the optional nuclear-integral schedule batches
independent primitive chunks sharing a linked compiler selector. Compact records
retain exponents and radial scale while borrowing immutable molecular positions.
The compiler-emitted adapter reconstructs the ordinary primitive record, without
changing its AD expression. Projection runs across independent shell groups;
sparse single-owner reductions retain the original group/incidence summation
order, including coincident centers. Projected public quartets reuse an ordered
shell-group tile, capped by `max_batch_projection_bytes` (16 MiB by default) and
the remaining arena. They do not require a full public-quartet tensor to fit.
CSR lists are group ordered, permitting binary searches for each tile's interval;
each output carries its existing FP64 sum across tiles without reassociation.
Large public shell products, missing batch
bindings and insufficient workspace retain the ordered streaming schedule.
All optional storage remains inside the existing integral and aggregate budgets;
batching does not relax component, group, projection or reduction work limits.

Per-action moving Becke geometry uses a 1024-point tile cap to expose independent
points across several CTAs.
The complete per-tile distance/product/exponent scratch is included in checked
workspace admission. Explicit smaller `CudaGridGeometryOptions::point_tile`
values retain the same pointwise AD and summation order.

With resident AO jets, the batched column can launch eligible grids of up to
32 atoms and `INT_MAX` points along grid X. The tiled column is preferred
for eligible grids above 32 atoms or 65,535 points when its optional workspace
fits. For up to 36 atoms it launches successive shared-memory tiles of up to
65,535 points; larger atom counts use bounded global scratch. If the tiled
workspace does not fit, an eligible grid can still use batched rows. The tiled
column is also limited to `INT_MAX` points.
The tiled column queues scaled repairs across the entire grid within the
configured pair-work budget. If the column cannot be admitted, the Hessian uses
per-action geometry. If an admitted column exhausts its repair queue, the dense
Hessian drains and discards the private attempt, then retries once without the
cached column. Other failures do not retry, and no intermediate matrix is
published.

Native VV10 response uses a 256-point pair-tile cap (clamped to the grid extent
for storage). Smaller explicit `CudaWb97mvGridOptions::pair_tile_points` values
retain the low-memory schedule. Both schedules evaluate the same complete
reference-screened ordered-pair domain. CLI diagnostics distinguish native SCF,
response preparation and Hessian execution through the final host matrix copy;
owner-accounted bytes are not total device-memory usage.

`generativeqc.ecp_hessian` differentiates the actual residual local potential
and nonlocal harmonic projectors with TensorIR mixed AO/density JVPs. Both
AO-center and ECP-center motion are included. One radial layer is streamed,
using the native coarse/fine ECP quadrature policy; every HVP must pass the
retained absolute coarse/fine gate. Effective nuclear charges are used in
attraction and nuclear repulsion, without subtracting the ECP tail twice.

The explicit low-level `cuda_composite_hessian` development owner uses a
**device-resident numerical endpoint**, requiring the optional
`generativeqc[cuda-hessian]` dependency. This is not the public CUDA frontend or
CLI: those use the linked native owner and need neither CuPy nor snapshot export.
In this development owner, the converged native snapshot is uploaded once.
AO jets, moving Becke partitions, scalar functional/VV10 AD, first and
second direct/DF integral AD, spherical pullbacks, ECP projectors, CPKS vectors,
the Hessenberg least-squares problem and D/W reconstruction remain on one CUDA
stream. Scientific derivatives are generated from the existing scalar Graph and
TensorIR, not CuPy differentiation. CuPy supplies resident storage and CUDA
linear algebra. The compiler package never imports CuPy during generation.
The native SCF preparation contract is unchanged: the resident contract covers
the Hessian/response numerical stage beginning at the converged snapshot, not
an assertion that native input/pre-SCF preparation has no host numerical work.

Host code enumerates fixed shells/layouts, constructs fixed quadrature constants,
compiles kernels, validates provenance and makes scalar stopping decisions.
Discrete branch metadata may be downloaded; intermediate density, Fock, AO and
derivative panels are not. A full matrix retains its columns on the device until
publication. Diagnostics report `execution_residency="device-resident"`, CUDA
placement for every derivative provider, source/primitive work and pair counts.
The endpoint never silently substitutes the old host AD or changes the declared
fitting/Hamiltonian approximation. Missing dependencies, resource violations,
response failure and quadrature failure raise before publication.

Primal exact ERIs may use explicitly reserved resident dense storage to reuse
them across CPKS actions. When that reserve does not fit, a bounded device-only
shell-streamed J/K action is selected instead. Integral derivatives always stream
at most 16 components and 64 radial products, with shell-local compiler-generated
stationary weights; no coordinate Jacobian or derivative ERI tensor is retained.
This conservative schedule is not a performance/scaling claim. Numerical arrays
use an endpoint-owned CUDA memory pool with an aggregate cap derived from the
integral, grid, response and publication budgets; native SCF/provider storage,
CUDA modules, compiler processes and linear-algebra handles remain separate.

Tests in `tests/python/test_wb97mv_hessian.py` check a complete raw H2 Hessian,
all-column reconverged-force differences, translation/symmetry and an asymmetric
s/p water HVP with orbital relaxation. Compiler tests independently check VV10
against the real-space reference, nested feature JVPs, nuclear pairs, and native
SR/LR second integrals through f against interval-quadrature gradient oracles.
Additional gates in `test_wb97mv_uks_hessian.py`, `test_hessian_basis.py`,
`test_wb97mv_df_hessian.py`, `test_wb97mv_ecp_hessian.py`, and the Slurm-only
`test_wb97mv_hessian_cuda.py` cover coupled spin, representation maps, fitted
raw matrices, ECP channels, reconverged energy/force differences and combined
CUDA execution. Finite differences and reference evaluators are test oracles only.
