# Native semilocal XC device boundary

`dft/cuda_xc.hpp` supplies the ordinary-stream fixed-density LDA/PBE RKS/UKS
component. It consumes current device density matrices and returns device XC
energy/electron totals, potential matrices and a numerical-error flag.
`dft/cuda_ks.hpp` composes it into native ordinary-stream SCF; the registered
method adapter exposes CPU/CUDA single-system and native prepared ragged energy
execution. The public method resource plan accounts for preparation and
execution with one persistent ledger; see
[resource planning](../maintainer/resource_planning.md).

## Ownership and data movement

`cuda_xc_layout` returns an exact explicit device-memory request. The method
ResourcePlan supplies that arena; XC performs no device allocation and accepts
no separate user memory budget. `CudaXcPlan` borrows the arena and stream, which
must outlive it. Its destructor drains the stream before the caller releases
either resource. Concurrent calculations use independent plans and arenas.

The molecular quadrature remains an explicit immutable input with host exports
for derivative/reference consumers. Native CUDA preparation also retains the
exact generated points and weights on their source device. Device-fused XC
validates that lease against its current device and point count, keeps the
lease's lifetime token, and borrows its pointers directly. Only packed basis
data is uploaded during XC setup; points and weights are not re-uploaded and do
not occupy a duplicate region in the XC arena. Host-unfused execution retains
the existing host-only behavior. Quadrature preparation and its single host
export remain part of complete calculation cost.

Every `enqueue` consumes a strictly newer density generation, invalidates the
old result view, clears its outputs/error and rebuilds the full XC contribution.
It does not allocate, transfer host data or synchronize. Device density producers
must enqueue on the same stream, or establish an explicit event dependency.
`read_scalars` downloads only energy, both spin populations and the numerical
status. `download_potential` is an explicit user/reference output operation.
Transfer counters distinguish setup H2D from these requested D2H operations
and count their synchronization boundaries. The surrounding method must also
account for its density input, one-electron setup, J provider and final outputs.

Curated, composed-hybrid and automatic Libxc point providers share one prepared
`CudaXcPointBinding`. Preparation resolves the ordinary and qualified batch
launchers together, preserving the selected PBE specialization if its environment
policy later changes. A null batch launcher retains the bounded one-tile path;
the existence of a raw automatic AOT batch kernel does not grant production
batching. Automatic scientific descriptors remain attached for provenance.
Curated domains, fused component algebra, response and precision qualifications
retain their existing owners; this common execution binding does not substitute
Libxc work-domain rules for a curated numerical model.

The geometry, basis, grid and functional are immutable within a plan. Changes
require a new plan. This device component itself currently supports exactly the
LDA_X+LDA_C_PW and PBE_X+PBE_C compositions, with the
[versioned SCF point-domain policy](xc_scf_domain.md). It is a fixed-density
energy/potential consumer: neither a meta-GGA nor a force capability follows
from these interfaces. Analytic-force promotion is a separate prepared-owner
contract described in
[Architecture decisions](architecture.md#executable-method-boundary).

## Numerical path

Strict-FP64 integration retains three published totals and three private
rounding-correction words for XC energy and the two spin populations. One full
32-thread warp reduces each channel with lane-local compensated sums and a
fixed tree that merges both words. Corrections survive point-batch boundaries;
only the final fold publishes the existing three-double result. All three low
words are cleared with the totals at each enqueue and charged by the exact
arena request (24 extra bytes), with no new full-grid storage or device
allocation. Dense, compact, indexed and retained fallback consumers share this
reduction. Existing FP32 contraction schedules keep their original accumulation.
The point algebra, Vxc matrix and SCF convergence thresholds are unchanged;
this is an accuracy improvement, not a bitwise-reproducible SCF contract.

### Occupied density certificates

An authenticated occupied-frame lease identifies the canonical coefficients
that formed the stored density; it does not prove floating-point equality of
the matrix and reassociated factor contractions. The generated strict-FP64
four-jet consumer accumulates outward-rounded absolute dot bounds as a
roundoff prefilter for rho, each gradient and tau separately. This prefilter
does not authorize a nonzero feature discrepancy: there is no qualified
point-program/domain sensitivity contract that turns its internal budget into
an XC energy, potential or force bound.

Every exact-mode occupied invocation also evaluates the original stored-D
features in registers with the retained built-in matrix arithmetic. A candidate
is used only when all five finite features are bitwise identical, including
the sign of zero. Otherwise the original-D vector is used. Identical inputs
to the unchanged point program require no Lipschitz assumption, including at
branches, small densities and singular boundaries. This is a conservative
restriction, not an accelerated sensitivity certificate.

Projection and absolute-bound panels share dead matrix-product scratch only
when `2 * occupied_rank <= active_ao_count`. Other tiles retain the existing
matrix schedule. A refused point consumes the original stored density with
the current half-before-add symmetrization, ordered explicit FP64 FMA and
scalar/warp feature reduction. It neither reconstructs D from coefficients nor
applies the RKS occupation factor a second time. Missing bounds fail closed;
genuine original-matrix errors are still reported. No extra global allocation
or host oracle is introduced.

Exact verification is not the production acceleration mechanism. By default,
the native owner may lend a **provisional** frame during a bounded initializer
stage. Unset and exact `GENERATIVEQC_CUDA_KS_OCCUPIED_XC=1` enable automatic
admission; `0` and other explicit values retain matrix-only work.
Cheap finite projection/feature,
coefficient-range and capacity checks guard this proposal, not its downstream
physical accuracy. Admitted points skip original-D evaluation and absolute-dot
certificate work; refused points still consume the live matrix. The original
exact-mode `2^-45` prefilter and bitwise verification
remain unchanged for lower-level nonprovisional calls.
Provisional LDA and tau-meta-GGA projection needs only one scratch panel and
requires `occupied_rank < active_ao_count`. GGA instead projects only values
and reconstructs their rank-factorized action during the AO-row feature
reduction, sharing the compiler's original rho/gradient bilinears. Its two
contractions require `2 * occupied_rank < active_ao_count`; four separate GGA
jet projections would replace one dense product with four and are not used.
The exact five-feature certificate is not generalized to other families.
It neither reserves nor forms a pointer to the unused absolute-bound panel.

`StrictAudit` rejects provisional frames before submission. The KS owner
retires the provisional stage before it can publish convergence, resets the
energy epoch and rebuilds the original stored-D target under the
unchanged energy, density, residual and final canonical gates. A failed
proposal retries the same D strictly. Final-state and force consumers never
receive provisional features. Canonical frame generations, scratch lifetimes,
AO maps, capacity fallback and strict precision admission remain mandatory.
Prior DIIS entries may predict new densities, never certify physical results;
the bounded chronological ring replaces them with fresh strict entries. Do not
clear the new strict predictor merely because six strict sweeps elapsed. A previous
residual RMS at most `1e-4` avoids candidate admission for near-stationary inputs
and starts the strict energy epoch before the convergence tail. No energy,
density, residual, canonical or force acceptance tolerance is relaxed. Nonlocal,
response, lower-precision and unsupported ingredient layouts keep matrix work.
See [execution and handoff](xc_contractions.md#explicit-native-execution), the
[audited-proposal decision](../../.agents/notes/implemented/performance/2026-11-04-occupied-xc-audited-proposals.md), the superseded
[matrix-fallback decision](../../.agents/notes/implemented/performance/2026-11-04-occupied-xc-production-matrix-fallback.md),
[exact-identity restriction decision](../../.agents/notes/implemented/numerics/2026-11-04-occupied-xc-exact-identity.md)
and earlier [roundoff-certificate proposal](../../.agents/notes/proposed/2026-11-04-occupied-xc-stored-density-certificate.md).

### Budget-Fock matrix products

The shared physical density/potential consumer can select FP32 inner products
independently of point algebra and total summation. Application Fast-Fock
admission prepares this capability before evaluation; ordinary strict and
response consumers retain their strict defaults. Selection uses executable
layout/ingredient capabilities, not functional names. Existing indexed,
compact and ragged schedules are retained.

Density AO columns use a per-column binary scale before their FP32 dot
products, restoring that scale into FP64 physical storage afterward. This
preserves representable tiny tails without a density floor or a hidden strict
recomputation. Potential panels also retain FP64 storage; their tile-local
products and sums narrow, while inter-tile scatter and compensated point totals
remain FP64. The precision census therefore reports separate matrix-product
reduction signatures rather than inheriting the point evaluator's dtype.

The existing one-sided diagonal schedule is available to both scalar types.
Its FP32-only operand guard prevents half-panel doubling overflow and otherwise
retains the original two-legged FP32 contraction; the strict schedule and its
guard are unchanged. Invalid arithmetic remains an explicit numerical failure,
not a clipped density or a successful Fast result after strict recovery.

### Experimental automatic AOT plumbing

`GENERATIVEQC_ENABLE_AUTOMATIC_XC_CUDA_AOT=ON` builds static ordinary E/vxc
entries from the common structural automatic registry. It is off by default;
the disabled registry returns no automatic entries. An enabled library can
prepare public automatic semilocal and registered global-hybrid RKS/UKS energy endpoints through the
ordinary native KS owner. The contract is strict-FP64, device-fused, all-electron
execution with J and, for a global hybrid, matching full-range K. Missing static providers fail with a build-option
diagnostic; there is no CPU fallback or runtime NVCC/Maple/Libxc.
With `GENERATIVEQC_ENABLE_NATIVE_STATIONARY_CUDA=ON` and a matching linked force
profile, explicit analytic forces use the same native prepared owner. The force
envelope is strict FP64, device-fused, all-electron s/p orbitals, direct J/K
and three Becke partition iterations. Preparation and resource planning query
the same exact model/domain/spin binding. Missing force artifacts and unsupported
shapes fail explicitly; automatic methods keep energy-only default outputs.
Hessian/HVP, Laplacian/current ingredients, nonlocal and range-exchange additions
do not follow from this semilocal force contract.
Automatic CUDA UKS additionally requires nonzero occupations in both spin
channels. Empty-spin requests fail at preparation with an explicit physical-birth
derivative diagnostic; native construction and detached final-state validation
enforce the same boundary. Libxc raw work-domain coefficients at an empty spin
are not the derivative of its original-density-weighted, clipped energy under a
spin birth. Fixed-density point/XC execution retains that raw-work contract.
This admission restriction does not change the CPU or curated CUDA KS domains.

For bounded packages, set `GENERATIVEQC_AUTOMATIC_XC_CUDA_FUNCTIONALS` to a
semicolon-separated list of exact structural registration names, for example
`"LDA_C_VWN_4;GGA_X_APBE;MGGA_X_LTA"`. Both CUDA and the automatic AOT option
must be enabled; a selected package cannot use the CPU-only compiler fallback.
An empty list preserves the full-catalog opt-in behavior, while the AOT option
remains off by default. Selected entries retain their original codes and
canonical mathematical identities. Packaged source identities record their
actual entry-point sets, shared workers and immutable parameter bindings. Omitted entries
have no executable dispatch case and return a null static descriptor.
Unknown/unrepresentable names fail before generation writes outputs; duplicate
or reordered requests do not change structural shard order. Regeneration
rewrites all shards, removing omitted dispatch cases from shrinking packages.
Selection controls installed artifact content, not scientific admission,
public capability promotion or a complete persistent binary-cache dependency
closure.

`GENERATIVEQC_STATIONARY_AOT_PROFILES=auto` follows the selected automatic energy
package for native RKS/UKS force profiles. An explicit profile list bounds the
force package further; an empty list omits forces. Automatic profile names are
`libxc_<native-code>_rks` and `libxc_<native-code>_uks`. They require the matching
energy provider. Automatic forces do not add legacy Python s/p or s/p/d DSOs;
the native package shares its integral primitives and source reduction kernels.
Automatic profiles default to staged point evaluation followed by a shared
force consumer. Consumers are compiled per ingredient/spin/derivative ABI,
strict precision, partition and geometry schedule, rather than per registration.
`xc/automatic_cuda_package.py` deduplicates point workers only when the exact
emitted mathematics, work domain, outputs and execution ABI agree. Registration
codes, canonical expression identities and capability evidence remain separate.
For example, the unpolarized VWN 1–4 bodies share an executable; their polarized
bodies do not. Similar formulas with different work floors do not share.

The shared `DevicePointValue` tile is charged inside the existing stationary
arena. Its producer consumes the grid's physical `[2,5,points]` feature layout
and writes energy, density derivatives, Cartesian gradient derivatives and the
existing half-vtau coefficients. It reads only the declared ingredients. The
producer and geometry consumer use the same borrowed stream and retained owner;
no host repacking, transfer or CPU evaluation is inserted. Sticky producer
errors prevent consuming stale point values. The minimum-workspace schedule
also charges the point tile and remains an explicit bounded alternative.
Geometry still forms the Becke cotangent from the point energy and raw weight.
A resident XC tile alone cannot authorize skipping partition response: bounded
geometry contracts it inline, while phased geometry publishes its seed to the
existing partition kernels.

`GENERATIVEQC_AUTOMATIC_FORCE_FUSED_PROFILES` is an explicit semicolon-separated
subset of the selected automatic force profiles. Those entries retain static
fused point/geometry code. Package qualification compares complete cold, warm
and moved SCF+E+F endpoints against the per-functional AOT incumbent; the default
selection must remain within 5% median regression. Select a fused specialization
when measured staged cost breaches that gate, retaining its compile/size cost.
Generation and compiler-cache use are build-time operations. Ordinary installed
execution never generates code or runs a compiler, Libxc, Maple or PySCF.

Executable source identities are not persistent binary-cache keys. CMake tracks
generator/scientific inputs and compiler depfiles, and the verified compiler
cache owns command/toolchain/header invalidation. Final installed receipts bind
actual loaded library bytes. The explicit offline
[CUDA closure collector](libxc_cuda_aot_closure.md) retains its narrower admitted
whole-program domain; unsupported native package targets/device-link recipes
cannot be published through that object store as reusable closures. Incomplete
closure assertions remain fail closed.

The compiler's `xc/automatic_point.py` owns canonical CPU/CUDA point science and
work policy. `dft/xc_point_cuda.py` owns their common physical-spin traversal and
coefficient ABI. The static `CudaXcPointProgram` descriptor binds library-owned
callbacks, semantic/source identities, ingredient mask and feature width.
`CudaXcPlan::point_program()` exposes that immutable execution identity without
turning it into an installed artifact/cache key or a resource admission claim.
Automatic entries reuse the existing AO, density-feature and potential kernels
with strict FP64 and the bounded one-tile fallback. They do not inherit curated
mixed precision, response, local-AO selection, batching or graph qualification.
The KS owner also keeps automatic programs on ordinary single-iteration streams
rather than admitting curated device chunks, graph replay or incremental J.
CPU/CUDA resolve the same MethodIR and bind the same canonical expression and
work-domain identity. The code-scoped KS resource inventory v2 obtains the
actual static ingredient/feature widths, including tau; it never substitutes a
same-family LDA/PBE shape. When a force binding is linked, the planner includes
its derivative sources and retained consumer with cached and minimum workspace
alternatives. The prepared item still owns final shape admission.
Automatic RKS and UKS audit the current physical F[D] and its unextrapolated
canonical density before publishing convergence. The requested density and
energy gates remain intact. A rejected proof continues DIIS within the original
iteration budget; it does not perturb an accepted state through a potentially
unstable fixed-point correction. Detached snapshots and force weights retain
their separate token-bound physical/canonical validation.

The default-on `GENERATIVEQC_CUDA_XC_EQUAL_SPIN` selector also applies to every
structurally registered automatic provider (`0` restores the old path).
Its RKS-only sibling shares scalar work after polarized differentiation,
leaving independent sigma-ab and all work-domain floors/clamps unchanged.
UKS and the explicitly disabled arm retain the original body; both arms keep the existing 128-thread automatic schedule and
bounded traversal. The descriptor's exact source identity covers both bodies
and the selector. This does not add response support, installed variants,
public backend admission, or resource/performance qualification. See
[equal-spin qualification](../maintainer/xc_equal_spin_qualification.md).

`GENERATIVEQC_SHARE_AUTOMATIC_XC_CUDA_PARAMETERS` defaults to `ON` when CUDA and
automatic XC AOT are enabled. The default
`GENERATIVEQC_AUTOMATIC_XC_CUDA_PARAMETER_POLICY=discover` shares workers across
structurally compatible registrations in the selected catalog. Set the policy to
`qualified` to restore the prepared-coefficient KTBM selection, or the sharing
option to `OFF` to retain
literal specialization; the standalone generator provides `--no-share-parameters`
for the same fallback. Automatic XC AOT itself remains opt-in. Existing CMake
caches preserve their saved policy; set
`-DGENERATIVEQC_AUTOMATIC_XC_CUDA_PARAMETER_POLICY=discover` to adopt the new default
in a build directory that previously cached `qualified`.

Scalar mathematical coefficients and their fixed products are prepared after
differentiation using the existing Graph algebra, before equal-spin projection.
An immutable host table supplies one row by value in CUDA launch parameter space;
fixed offsets avoid dynamic device-table addressing, and concurrent launches
never mutate shared coefficient state. The restricted batched adapter explicitly
pairs physical inputs after the host proves RKS, exposing the same input equality
to CUDA optimization as to the mathematical Graph. It reuses the restricted
mathematical body and replaces its existing batched kernel instantiation.
The ordinary general entry marks its immutable parameter row
`__grid_constant__`; restricted and batched entries retain their distinct storage
ABIs. This replaces an instantiation and preserves four energy kernels per group.
Polarized partial derivatives and runtime tile/output layouts retain their
existing contracts. Density thresholds,
work-domain guards, physical derivative conventions and spin layouts remain
part of the compiled contract. Both general and equal-spin parameterized bodies,
ordered parameter names and complete point layouts must agree before sharing.
Other families and singleton selections retain their specialized point emitters
under the qualified policy.
This controls executable reuse, not functional admission or supported products.

The default `discover` policy analyzes the entire selected structural catalog.
After ordinary literal specialization and differentiation, it lifts arithmetic
constants and compares both complete spin bodies and execution ABIs, without a
source-entry or functional-name restriction. Predicate dependencies, fixed powers,
zero terms, binary scaling constants and existing CSE remain specialized.
Coefficients common to a group become literals again; equal coefficient columns
share one launch slot. LDA retains separate unpolarized RKS and polarized UKS
contracts, even when the equal-spin optimization is disabled. Groups exceeding
the portable launch-data budget and unmatched/singleton bodies remain specialized.

Structural compatibility does not establish universal point or complete-endpoint
performance. Default discovery is qualified on NVCC 12.9.1 / SM120; retain the
explicit `qualified` and literal fallbacks when qualifying other toolchains or
devices. This policy does not enable the automatic AOT master switch or change
functional, derivative or public method admission. The standalone generator uses
the same default and accepts `--parameter-policy qualified` for rollback. A report
shows both compatible candidates and the workers actually selected:

```bash
python tools/generate_libxc_semilocal_cuda_registry.py \
  --output-directory .cache/xc-cuda \
  --sharing-report .cache/xc-cuda-sharing.json
```

The report includes coefficient ABI sizes, exact contract identities, selection
status, retained specializations and energy point-kernel counts, including exact
literal alias reuse. Staged force entries are excluded from that count. See the
[structural default decision](../../.agents/notes/implemented/performance/2026-10-28-xc-structural-default.md)
for qualification, rejected alternatives and the earlier discovery and paired-input
experiments. Report `default_qualified` denotes eligibility under this build
policy; it does not certify another GPU or expand public functional admission.

Each registration retains its canonical coefficient-bound mathematical identity
for CPU/CUDA admission. Its source identity authenticates the shared worker's
complete source and immutable parameter table, plus its own selected row and
host validation wrapper. One CUDA shard owns the worker; other shards call its
private host launchers, so no cross-translation-unit device linking is needed.
The GPU sees one uniform parameter row per launch and has no per-point
functional switch. Host registration wrappers include only descriptor headers,
without emitting unrelated tensor conversion kernels.

When a parameterized registration also belongs to the selected force package,
the same immutable coefficient row supplies its staged physical point producer.
The descriptor advertises that callback only for packaged force spins; ordinary
energy-only registrations retain a null stationary callback. LDA RKS keeps its
total-density differential, while GGA/MGGA force tiles retain both polarized
physical derivatives even when energy evaluation uses the equal-spin shortcut.
The source identity binds the callback availability and shared executable key
separately from the registration's canonical mathematical identity.

The [default-promotion decision](../../.agents/notes/implemented/performance/2026-10-28-xc-prepared-parameters.md)
links the numerical, complete-SCF and point-kernel evidence on NVCC 12.9.1 / SM120.
It does not establish performance on every architecture. Explicit specialization
remains available for qualification on other toolchains and devices.

Build `generativeqc_dft_cuda_tests` with the option enabled. Inside a finite
Slurm GPU allocation, set `GENERATIVEQC_AUTOMATIC_CUDA_XC_EXECUTABLE` to that
binary and run `tests/python/test_libxc_automatic_cuda_xc.py`. The independent
PySCF 2.14.0 / Libxc 7.0.0 gate checks both physical spin layouts, partial tiles,
fixed-density XC energy/potential, replay, density directions and changed
geometry. This is not an SCF, analytic-force or installed-bundle qualification.

For the public ordinary-stream SCF gate, build the native library with the
option enabled, set `GENERATIVEQC_LIBRARY` to that library and
`GENERATIVEQC_AUTOMATIC_CUDA_KS_TEST=1` inside a finite Slurm allocation, and run
`tests/python/test_libxc_automatic_cuda_ks.py`. It compares cold, warm
recomputation and changed-geometry RKS/UKS with pinned PySCF/Libxc on exported
exact grids using explicit Hcore seeds and an asymmetric H4/STO-3G fixture,
checks physical density/Fock and energy directions, and records
complete endpoint timings and J-only semantic work. Optional
`GENERATIVEQC_AUTOMATIC_CUDA_KS_EVIDENCE_DIR` retains source/binary-bound receipts.
These are qualification data, not an installed bundle or a positive user list.

For automatic analytic forces, set `GENERATIVEQC_AUTOMATIC_CUDA_FORCE_TEST=1`
inside a finite Slurm allocation and run
`tests/python/test_libxc_native_cuda_forces.py`. Its full-vector, moved/replay,
p-orbital and resource/lifecycle cases compare with reconverged native energies
and independent pinned PySCF/Libxc energies on the exported moving grids.
Open-shell tau cases additionally measure populated near-iso-orbital and
low-density grid points. Failed SCF never authorizes force output.

The explicit `generativeqc.automatic_artifacts.read_automatic_artifact_diagnostic`
query binds the current successful native token to its actual static point and
force descriptors. It reports source/plan identities, loaded-module SHA-256,
workspace and retained-owner work. The `minimum-workspace` reason identifies
the actually selected bounded geometry schedule; `none` identifies cached
geometry execution. Work fields are retained-controller counters, not a
whole-endpoint accounting of every failed SCF attempt. A later energy solve clears completed-force
work; failures cannot borrow a prior force receipt. The mapped library inode
must remain immutable while loaded; atomic replacement is detected on Linux.
The optional diagnostic hashes library files and is outside ordinary endpoint
execution. It does not infer register pressure from workspace sizes.
`tools/audit_native_automatic_aot.py` joins these receipts with matching generated
sources, objects and `cuobjdump` register/stack/local/shared counters under explicit
resource limits. This offline evidence supplements numerical endpoint gates.
Diagnostic v2 additionally records the shared consumer and both point executable
identities, the actual callback modules, and point tile bytes/launches/points.
The original v1 extents remain available to older readers. ELF base mappings
authenticate both read-only and BSS registration storage, as well as callbacks.

`tools/census_native_automatic_aot.py` measures the active compile inventory,
linked and installed device images, kernel counts and cubin/ptxas resources.
Supply cold/cache-hit measurements and complete endpoint evidence separately;
archive bytes do not describe installed library size. Its capability output uses
the existing Lane-F `compiled-cuda` envelope and cannot grant molecular forces
or unsupported derivative, spin, angular, exchange or precision capabilities.
The [shared AOT qualification](../../benchmarks/results/shared-automatic-aot-20261027/README.md)
contains the bounded/full package comparison and an explicit offline verifier.

### Curated execution

The native generated grid translation unit reuses the existing through-f AO
kernel and generated D/C ingredient bilinears. LDA retains one AO/value feature
per spin; PBE retains value and three ordinary spatial derivatives. Neither
requests tau, D times derivative-AO panels, or higher AO jets.

The sequence is AO -> D times AO -> density/gradient -> shared point energy
and Cartesian potential coefficients -> weighted E/V reductions. The AO
traversal, dense D*AO/density-feature contractions, resident point-domain XC
coefficient algebra, symmetric-potential assembly and scalar-total reductions
are emitted by `generativeqc_compiler.dft.ao_cuda`; the resident header owns density
validation and launch/runtime scheduling only. The emitted point evaluator
differentiates the same stable energy used by the CPU
consumer; no separate singular sigma chain rule or CPU XC call is inserted.
Matrix assembly applies weights once, retains both differentiated AO legs, and
does not double the scalar term. All symmetric matrix cross terms are retained.

The compiler emits five bounded point consumers: physical LDA/PBE/r²SCAN and
signed LDA/PBE response. A plan resolves its immutable `(functional, response)`
key to an emitted launcher during preparation. Spin layout remains an argument;
CUDA KS intersects its shared `ExecutionPrecisionSchedule` with the selected
XC layout's capabilities before each iteration. A local AO layout keeps density
contraction strict FP64 while independently qualified Direct J may retain lower
precision. The filtered schedule preserves region names, surviving arithmetic
directives and qualification metadata. Strict refinement restores every region
to FP64; the requested schedule remains reusable for subsequent iterations.

The density portfolio also contains a strict-FP64 materialized matrix-panel
candidate. It emits `0.5*D + 0.5*D.T` from the shared scalar graph once per
physical evaluation, then reuses that factor across all point/jet panels.
The shared tensor provider owns GEMM, finite publication and resource lifetime.
Qualification requires a separate 96 MiB provider allowance, exact spin-matrix
cache bytes, and 16 KiB host reservation. A budget alone does not select it;
dense execution remains generated by default. Mixed arithmetic and
signed response retain their existing bindings. The explicit native
`--density-provider` and `--density-provider-benchmark` commands exercise the
candidate and its complete fixed-density XC endpoints.

An independent indexed candidate gathers the same symmetric density graph over
each nonempty local AO map, then contracts compact `[spin, active, active]`
factors with the existing mapped point/jet panel. It preserves the local domain
and reuses one global-capacity cache and handle; it allocates and selects nothing
per tile. Empty maps retain the generated zero-domain operation. AO discovery
invalidates an earlier dense provider, so callers must prepare again after
discovery to admit the indexed recipe. Dense qualification cannot promote the
indexed candidate, whose gather costs need separate endpoint evidence. The
native `--indexed-density-provider` gate covers scalar oracles, changed captured
inputs, explicit and discovered maps, independent CPU E/V and resource fallback.
`--indexed-density-benchmark ORIGINAL_INPUT MOVED_INPUT` compares generated and
indexed execution on complete water-cluster grids. It reports map discovery,
provider setup, cold/warm XC endpoints and gather/work counts separately; its
positive diagnostic density and fixed-density scope do not qualify SCF/forces.

Native KS additionally qualifies the indexed strict-FP64 recipe for large local
meta-GGA panels on FP64-matrix-capable hardware: compute major at least eight,
positive single/double throughput ratio at most two, at least 512 AOs,
`2^19` grid points and four density-product jets. No GPU product name is used.
The same indexed density and potential schedules are requested by default for
restricted PBE-family (including PBE0) and B3LYP one-jet panels at these AO,
grid and hardware thresholds. UKS and other one-jet functionals retain their
incumbent. `GENERATIVEQC_CUDA_XC_GGA_GEMM=0` rolls back both GGA matrix
providers; unset or `1` cannot bypass any method, capability or resource gate.
Other values are errors. This does not change grids, convergence, precision,
exact-exchange or analytic-force semantics. The GGA qualification covers static
96-atom Direct/DF endpoints, independent dense/CPU references and RTX5090
protection, not universal profitability for every eligible molecule. See the
[GGA decision and evidence](../../.agents/notes/implemented/performance/2026-11-08-gga-indexed-matrix-default.md).
Any lower-precision schedule, active public resource ledger or explicit reference
memory budget retains the incumbent. Admission reserves at most 128 MiB of
additional unpromised device capacity for the 96 MiB provider allowance and exact
spin-matrix cache; insufficient capacity or an optional allocation refusal keeps
the generated mapped contraction. This is not a full grid-by-AO cache.

`GENERATIVEQC_CUDA_XC_DENSITY_GEMM=0` disables this automatic request. Unset or
`1` permits it only inside the same hardware/work/resource gates; other values
are errors. The qualified handle uses cuBLAS default math only for typed FP64
`Dgemm`, without FP32/TF32 conversion. Other handles retain their existing math
policy. The original symmetric-D graph, AO labels, occupied-feature witness,
strict physical handoff, point algebra, convergence and analytic-force algorithm
are unchanged. Optional trace counters expose the actual density provider/cache
charges separately from potential charges and logical matrix FMA pairs.

`--qualified-indexed-density-provider` exercises the production qualification
without test-only offers, against independent full-AO CPU bilinears for PBE and
r2SCAN, both spins, changed densities, full/noncontiguous/empty maps and bounded
resource refusal. Complete r2SCAN-3c cold and own-density warm endpoints on A100
and RTX5090 additionally qualify the scoped default; these static samples do not
establish profitability or grid-converged accuracy for every eligible workload.
See the [decision and evidence](../../.agents/notes/implemented/performance/2026-11-07-r2scan-indexed-density-gemm.md).

Native KS callers can supply `CudaXcPreparationBudget` from their enclosing
resource plan. Both host and device reservations must be admitted before
optional density preparation. KS reports the exact explicit cache under XC
device storage, the library allowance under provider storage, and binding
metadata under retained host storage. The matrix cache also participates in
the shared numeric allocation ledger, including budget failure and teardown.
Explicit/public resource promises do not automatically acquire the unpromised
indexed provider described above. Native
`generativeqc_ks_cuda_tests --density-provider` exercises complete PBE0 cold,
warm and changed-geometry solves with independent CPU energy/density gates.

AO precision does not change the FP64 point algebra. The selected consumer calls
the same canonical point implementation with constant functional/consumer facts,
so CUDA compilation can remove unrelated algebra before register allocation.
Physical PBE uses a compiler-selected 32-thread point block; the other consumers
retain 128 threads. The point tile and arena remain unchanged. Native code binds
its buffers to the retained launcher; graph replay retains that entry.
Unsupported functional/response pairs fail during preparation. See the
[consumer specialization decision](../../.agents/notes/implemented/performance/2026-09-23-xc-point-consumers.md).

The PBE physical and admitted signed-response point entries also have an
experimental family-specialized lowering of the same canonical point algebra.
`GENERATIVEQC_CUDA_XC_PBE_POINT_SPECIALIZATION=1` selects it when an owner is
prepared; `0` or an unset value keeps the generic entry. Other families keep
the generic entry. Invalid switch values fail when preparing a PBE owner. Batched PBE
points inherit the prepared physical entry's identity, including after a
changed-geometry owner is prepared. This switch does not change point tiles,
batch admission, AO maps, precision, or the independent exact-exchange J/K
provider. It is not a performance default pending source-matched device and
complete-endpoint qualification.

For RKS physical evaluations, the default-on
`GENERATIVEQC_CUDA_XC_EQUAL_SPIN` policy already binds the admitted functional.
Both PBE family-switch settings then share that method-bound equal-spin
consumer. Disabling equal-spin exposes the ordinary generic versus specialized
PBE comparison; UKS and supported response keep their separate family policy.
No duplicate equal-spin kernel is introduced by the PBE switch.

The compiled host policy contract applies the independent 97-point SCF gate to
ordinary consumers. The shared subnormal-ratio repair also applies the wider
87-point independent gate to ordinary and equal-spin physical consumers and the
bound PBE0 entry at the original strict tolerance. Every emitted RKS/UKS,
generic/specialized and serial/batched route must satisfy that oracle; policy
parity alone does not establish independent accuracy. Original failing receipts
retain their old source identity. Signed-response tail qualification separately
uses derivatives of the original energy at 450/550 decimal digits.
The retained report is `.artifacts/pbe-point-policy-contract-report.txt`.

The point-family campaign uses schema v3 and fixes `--equal-spin` identically
for both RKS arms. Its default `0` is an explicit opt-out diagnostic, while `1`
records that the physical family difference is superseded. Both retain the same
tile/map/reduction/workspace/precision contracts and full E+F evidence gates.
The v1/v2 readers preserve historical evidence. Requested policy fields do not
substitute for actual GPU consumer identity or production endpoint qualification.
Current promotion requires explicit v3 producer/policy provenance; relabeling
or stripping fields cannot turn a shared equal-spin or unknown legacy consumer
into promotion evidence.

The producer requests a fixed 256-point force tile through the selected Python
force composition entry before active-AO policy resolution and execution. It
requires an integer `grid_tile_points_requested=256` and an `explicit` schedule
in each actual force receipt. A prepared native-force route that bypasses that
entry is unsupported by this campaign unless it supplies the requested receipt;
the producer cannot reuse a previous call's work. Normal public force calls
retain their budget-selected policy. A fixed request does not establish phased
route support: the independent consumer still requires the original absolute
phase/work counts and complete endpoint qualification.

The producer retains constructor, owner preparation and initial E+F timestamp
segments, their own-work sum, observed span and excluded interleaving/provenance
gaps. Preparation/setup durations retain their earlier meanings. Moved setup
measures coordinate rebuilding inside execute without charging the initial
constructor again. These segments do not provide continuous cold wallclock
qualification; the consumer independently checks their types and totals.

`benchmarks/pbe0_xc_cold_pairs.py` separately measures fresh-process cold E+F.
Each observation starts a new interpreter, CUDA context, Calculator, owner and
density. Primary wallclock runs from process launch through successful process
completion, including provenance collection and cleanup. Synchronized E/F
delivery is retained as a separate interval and cannot replace full cold time.
The explicit `--sdk-source`, loaded library, complete native identity, worker,
consumer, basis and independent reference are frozen for the campaign. The
collector may be newer than the SDK; its independent consumer is loaded from
the collector tree, while production modules come from the frozen SDK.
Output must be a new file; existing files and input aliases are rejected before
collection. Collector and consumer refuse Python's `-O`/`-OO` modes so required
validation cannot be optimized away. Journal errors preserve the primary failure.
CLI admission protects the historical results trees of both collector and SDK
before allocation checks, provenance or scientific imports.
Deploy the collector with its sibling `_retention.py`; its hash is frozen with
the independent tools, without editing the SDK checkout.

The cold consumer requires original 48/96-atom vectors at `1e-8 Eh` and
`1e-7 Eh/bohr`, fixed SCF/force256, the original absolute phased work, converged
full FP64 single-stage PBE0 histories, observed J/K work and equal semantic work
between arms. Actual precision, operator timeline and cold restart provenance
are checked. A newly generated native MINAO/Hückel density is a supported cold
guess; `initial_density_used` alone does not identify warm replay. Retained,
retried or provisional solves are rejected. Unknown J/K work is incomplete
evidence. Five complete pairs per
geometry are required; `--feasibility --repeats 1` only audits readiness and
cannot establish cold profitability. Both geometries start fresh owners; a
fresh solve at moved coordinates is distinct from the retained-owner moved
campaign. Failed children retain negative receipts and are reaped. Profiling
runs separately from clean timing; this tool does not collect dynamic traffic.

`verify_point_family_pairs` audits independent E/F vectors and fixed work even
when the measured specialization has no significant endpoint improvement. Its
successful evidence audit does not qualify a performance default. Promotion
requires the additional `require_improvement=True` gate for both warm and moved
replays, along with the remaining source-matched device and cold endpoint gates.

### Bounded independent point submissions

Ordinary native KS defaults to bounded batching of independent XC point domains:
it requests up to 32 original tiles within an **additional** per-owner device
allowance of 32 MiB times the larger of the AO and density-product jet counts:
32 MiB when both have one jet, and 128 MiB when either has four jets. GGA keeps
four AO jets even though its density product needs only one, so its retained
AO panels receive the same capacity as other four-jet consumers. Selection
uses these panel dimensions independently of the functional name. The admitted
count may be smaller. `GENERATIVEQC_CUDA_XC_BATCH_TILES=N`
overrides the request; zero or one explicitly retains the one-tile executor.
`GENERATIVEQC_CUDA_XC_BATCH_BYTES` overrides the additional allocation cap; zero
also retains the incumbent; an explicit byte cap is never scaled by the jet count.
If the automatic larger allowance cannot retain a batch, preparation retries the
original 32-MiB allowance before falling back to one tile. This scheduling policy does not prune or specialize
the canonical scientific point source.

Public `resource_budget` and `resource_plan` execution retains one-tile XC under
the active native device ledger. Its current inventory reserves incumbent storage,
later fleet owners and force workspace, with no separate optional-panel allowance.
Unused ledger capacity therefore cannot fund point batches. This also applies to
an explicitly supplied `ResourceBudget()` with unlimited user caps and to explicit
batch environment overrides. Ordinary calls without a public resource ledger
retain the default bounded batching above; budgets and their estimates are not
silently enlarged.

The compiler's `xc_point_batch_cuda.py` prepares a bounded residency plan from
the original tile domains and selected AO counts. Admission reduces the requested
batch size until complete retained panels fit; tiny domains, response, mixed
arithmetic, insufficient allowance, and allocation rejection retain a bounded
fallback, ultimately the one-tile executor. No device model or molecule-size whitelist is used.
Prepare maps and arithmetic bindings first. Preparation is forbidden during
capture or after evaluation; a retained batch also prevents later map discovery
or a mixed-density rebind. Changed geometry creates and qualifies a new owner.

Each group retains compact AO panels, but reuses the existing density-product
and potential scratch. Features, coefficients and three-channel point totals
have bounded tile-local channel-major slots, with a compact final partial tile.
A single point launch spans all group points using the canonical FP64 consumer
and the existing 32-thread physical-PBE or 128-thread other-consumer blocks.
Empty/noncontiguous/full AO maps remain independent; no union restores dense AO
work. No AO, jet, density or contraction arithmetic is repeated, and no point
gathers, descriptor transfers or extra stream fences are added to evaluation.
Vxc contractions/scatters and scalar reductions execute in the original tile
order on the original stream, rather than using concurrent matrix atomics.

For an admitted batch of `N` tiles, point submissions per Fock change from
`ceil(npoint/tile_points)` to `ceil(npoint/(N*tile_points))`; AO, density and Vxc
submission counts do not decrease. Record that distinction when interpreting
profiles. Retained/peak device storage includes the original arena **plus** the
optional AO and feature-slot allocation reported by `point_batch_plan()` and
charged to the numeric resource ledger/KS XC resource diagnostic. Preparation
includes planner traversal and allocation; there is no per-evaluation allocation
or retained host descriptor vector. Memory boundedness alone is not evidence
of endpoint profitability.

`generativeqc_dft_cuda_tests --point-batches` compares independent CPU E/V
references, both spins, ragged/empty/high-occupancy maps, tails, scaled PBE,
bitwise ordered accumulation, captured changed densities and bounded-memory
fallback. Run real-device gates only under a finite Slurm allocation. For
fixed-density XC work/memory census, `--point-batch-benchmark ORIGINAL MOVED`
on the same native executable reports preparation and six interleaved E/V
samples; those diagnostic densities do not qualify complete SCF/force timing.
For complete interleaved warm and moved-warm PBE0 E+F populations, use
`python -m benchmarks.pbe0_xc_tile_pairs --point-batch-tiles 32` with the usual
basis/reference/output arguments. This keeps both arms' SCF/force tiles at 256
and reapplies the arm's policy when geometry rebuilds the owner. Both comparison
arms explicitly set their policy, so a changed default cannot contaminate the
one-tile baseline. Compiled-resource evidence includes both the batched point
kernel and its retained fallback for multi-tile automatic execution. The
[default decision](../../.agents/notes/implemented/performance/2026-10-07-xc-point-batch-default.md)
records complete cold/warm/moved E+F evidence and remaining diagnostic limits;
the [capacity decision](../../.agents/notes/implemented/performance/2026-10-15-xc-point-capacity-by-work-shape.md)
qualifies the per-density-jet allowance and bounded retry. Source-specialization/composed
ablations belong to a separate source-specialization arm.

**Resource-guarded compact contractions (default).**
Ordinary native KS additionally requests batched mapped
density products, density features, weighted AO panels and local Vxc
contractions. The compiler keeps each original active-AO map throughout; it
does not union maps or expand intermediate AO/density tensors to the full
basis. Only the final public potential is full-basis. A compact group needs at
least two tiles, with each nonempty tile having 32–1024 active AOs and at least
32 points. Empty tiles remain legal. Other original groups keep point-only
batching; one large or tiny AO domain does not disable independent small groups.
Response, mixed arithmetic and optional library-provider
execution retain their existing paths. `GENERATIVEQC_CUDA_XC_COMPACT_BATCH=0`
disables compact contractions while preserving point batching. The small-domain
bound is a resource/launch constraint, not a universal profitability
threshold. The automatic compiled-resource envelope includes every compact
stage and its retained fallback; explicit incumbent-only evidence cannot qualify
automatic execution.

The candidate reuses the incumbent FP64 bodies but masks density output-tail
lanes and non-authoritative/padded Vxc pairs while all lanes continue to reach
shared-memory barriers. Authoritative reduction order, coefficients, weights
and selected scientific summands are unchanged. Large groups use unique owners
of global AO row strips for the upper triangle and its symmetric mirrors;
each matrix element retains the original tile and addition order without
floating-point atomics. Small groups use one CTA per spin for
ordered scatter; consecutive equal AO maps keep the running potential in
registers and write once per map group, preserving every per-tile addition.
Different overlapping maps are separated by a block barrier, never atomics.
For `G` compact groups, density/features each submit `G` kernels and weighted
panels/local Vxc/scatter each submit `G`. The incumbent submits density and
Vxc once per nonempty tile, weighted panels once per tiled-contraction tile,
and features once per tile, including empty tiles. AO collocation still submits
once per nonempty original tile. Noncompact groups
retain the original density/feature/Vxc submission counts; the native work census
reports actual `compact_groups`, `compact_tiles` and `compact_nonempty_tiles`.

`GENERATIVEQC_CUDA_XC_RAGGED_BATCH=0` restores the original 32–128-AO admission.
Unset or a nonzero value permits larger groups within the exact launch and byte
limits, including more than 1024 selected AOs when they fit. Density/panel/potential
launches use each group's actual maximum extent and include every cross-block term.
The existing additional byte cap includes retained panels, local potentials,
features and descriptors; shrinking groups and bounded fallbacks remain active.
Preparation trace `cuda_xc_batch_plan` reports `compact_large_tiles` separately
from execution counts. The [default decision](../../.agents/notes/implemented/performance/2026-10-12-ragged-xc-default.md)
retains complete-endpoint evidence and its cold/moved versus warm limitations.

Retained work panels, compact local matrices and immutable device descriptors
share the same **additional** XC byte cap as point batching. Descriptors are
uploaded once during preparation; transient host descriptor staging is bounded
by that cap and drained before destruction. Evaluation and capture allocate
nothing and upload no descriptors. Unsupported shapes or insufficient compact
workspace preserve point-only batching; an optional allocation failure retains
the one-tile executor. Public resource-ledger execution still admits no optional
batch allocation. Report actual `point_batch_plan().compact` and bytes, not just
the requested environment switch.

`--point-batches` also covers the compact candidate with independent CPU E/V,
empty/overlapping maps, partial tiles, both spin layouts, density replacement,
canaries and graph replay. `--compact-batch-benchmark ORIGINAL MOVED` reports
fixed-density preparation, actual contraction/scatter submissions and retained
storage. For complete E+F pairs, add `--compact-xc-batches` to the existing
`benchmarks.pbe0_xc_tile_pairs --point-batch-tiles 32` command. The benchmark
resets and restores this control separately for both arms, including moved-owner
rebuilds. Both compact benchmark arms use the same point-batch request so only
the compact contraction policy differs. Complete E+F qualification includes
12-atom small-AO and 48/96-atom larger domains. Numerical, sanitizer, resource
and complete-endpoint gates remain required when extending the admitted domain;
host simulation or reduced launch counts do not establish speedup. See the
[compact-batch decision](../../.agents/notes/implemented/performance/2026-10-08-xc-compact-contraction-batches.md).
The [default decision](../../.agents/notes/implemented/performance/2026-10-08-xc-compact-batch-default.md)
records complete cold/warm/moved E+F evidence and the larger-domain noise boundary.

The resident contraction block is currently compiler-emitted maintained CUDA
text, not a complete typed grid/XC IR lowering. The native header's runtime-only
ownership classification does not remove this remaining scientific-text owner.
See the [ownership decision](../../.agents/notes/implemented/architecture/2026-09-20-resident-xc-emitted-text.md)
for the preserved native/JIT boundary and the condition for replacing it.

RKS input is the total density. The point layer receives half in each spin and
the returned single potential uses the corresponding total-density chain rule.
UKS input is `[alpha,beta,AO,AO]` with independent spin densities and potentials.
E/V outputs remain in public normalized Cartesian or real spherical AO order.

The current dense reduction is a correctness baseline. It has no point-by-AO-
by-AO tensor, but it does not yet use the promoted local-dense or GEMM potential
contractions. The ownership ledger counts this numerical glue conservatively;
neither a scientific-code retirement nor a performance advantage is claimed.

## Direct J connection

`scf/cuda_direct_jk_device.hpp` exposes the direct-J/K provider's ordinary stream and
an enqueue operation over caller-owned device density/J/K arrays. It reuses
the existing operator validation and contracted-ERI kernel, with device finite
checks and no success-path staging or synchronization. This lets a method use
one stream for matrix production, J and XC without inheriting the HF graph
layout. `CudaKsPlan` uses this seam directly, with an exact state arena charged
through the shared device ledger. It reuses the existing matrix, DIIS, eigensolver
and density kernels, keeps current physical Fock and proposal state separate,
and reads one scalar diagnostic record per iteration. Convergence returns the
current evaluated density; only converged states replace the resident warm
cache. An energy-only public call omits final matrix export. Full public planning
of this seam remains separate integration work.

Strict-FP64 restricted resident VV10 solves use bounded native initialization
before the ordinary physical target tail. The initializer first solves a
semilocal/range-exchange proposal problem, then refreshes complete VV10 anchors
between fixed-potential inner solves. Transported densities start with a target
anchor. Provisional and full-target iterations share the caller's main SCF
iteration budget; initialization gets no separate allowance. The existing ECP
physical-final-closure policy retains its separate bound of four correction
iterations. Only consecutive complete target evaluations passing the active
physical convergence policy and canonical final-state checks can publish a
successful state or forces. An already stationary target density is held for a further
physical energy confirmation, instead of applying another sub-tolerance update.

The existing qualified FP64 Standard full-Direct WB97M-V owner uses spin RMS,
rather than the AO-element maximum, only to end provisional initializer/frozen
solves at their existing tolerance. This does not change physical target energy
or MO-gradient convergence, canonical density/force checks, fresh energy epochs,
CDIIS resets or finite proposal/total budgets. Strict/tighter, fitted, mixed and
other unqualified owners retain AO-maximum proposal control. Set
`GENERATIVEQC_VV10_RMS_HANDOFF=0` to restore that control explicitly; `1` cannot
bypass owner qualification. No GPU model or molecule-size branch is involved.

Qualified strict Standard WB97M-V owners, Direct and fitted, also skip the
semilocal/RSH-only initializer for a native cold guess: the first target
evaluation anchors VV10 on the guess density, exactly as transported densities
already do, and frozen-VV10 inner solves follow. The initializer's DIIS history
would otherwise be discarded when VV10 enters. On H100 water-96 Direct this
replaces 16 molecular Focks (11 provisional) by 13 (8 provisional) with the same
four SCF pair sweeps. Mixed, budget, strict and other unqualified owners keep
the initializer. Set `GENERATIVEQC_VV10_COLD_SEED_STAGE=1` to restore it
explicitly.

Resident warm replays and unsupported spin, precision, incremental-J/K or
budget cases retain their existing solve. A caller-selected device chunk also
keeps its existing solver. Set `GENERATIVEQC_VV10_FROZEN_POTENTIAL_SEED=0` to
select the ordinary full-target fallback explicitly. Provisional history scopes
and actual VV10 pair-work receipts distinguish initialization from accepted
physical work; initialization is never a cached convergence result.
Disabling initialization also withholds its automatic resident-LR source lease;
that selector alone is not a resource-matched SCF operator-sequence benchmark.

Strict-FP64 restricted VV10 initialization automatically admits bounded
screened s/p/d range-ERI storage on grids of at least 65536 points, subject to
the existing reuse threshold, a 16 GiB value ceiling and complete host/device
admission. Cold and transported-density initialization can prepare a lease;
a retained warm call only reuses its audited immutable-geometry lease. It never
builds a new quartic source for one Fock. `GENERATIVEQC_KS_RANGE_RESIDENT_VALUES=0`
selects ordinary Direct evaluation; explicit `1` retains the separately selected
experimental capacity domain. The existing bucket mask and byte ceiling remain
explicit controls. The primary full-range J/K may be Direct or fitted; an
independent strict Direct correction owns the range values. Both providers'
host storage is charged, and omitted buckets retain ordinary exact execution.
Capacity refusal, unsupported angular classes,
lower-precision, incremental and externally budgeted device-ledger paths retain
their existing providers.

The lease binds geometry, radial operator and omega. It supplies only matching
raw range K; primary full J/K and derivative owners remain independent.
Successful solves rebase warm energy metadata with both incumbent exchange
terms before optional values are retired. An authenticated unchanged fitted
primary retains its current J/K and final occupied projection during a range-only
rebase. This preserves the physical replay gates and counts the operators
actually executed.

### Temporary ERI disk spill

Eligible cold strict LR KS sources automatically back buckets omitted from both
GPU and RAM with a temporary local file. `GENERATIVEQC_KS_RANGE_DISK_MAX_BYTES`
defaults to at most 64 GiB and one quarter of local available disk space.
Full-range sources retain Direct by default because qualified local-NVMe replay
is slower than their recurrence; a positive `GENERATIVEQC_KS_DISK_MAX_BYTES`
enables controlled full-range experiments. Explicit `0` disables that tier; the matching
`DISK_BUCKET_MASK` controls restrict selected buckets. The directory follows
the platform temporary-directory setting (including `TMPDIR`), overridden by
`GENERATIVEQC_ERI_TMPDIR` when set. An unavailable directory or an empty explicit
override disables optional spilling. RAM filesystems and common network
filesystems are refused. Complete GPU residency creates no temporary file.

The file is physically preallocated and immediately unlinked, so its owning
descriptor controls lifetime and cleanup. Disk values share the RAM tier's
bounded pinned/device staging pairs. Creating a new staging owner must fit
both numeric/device admission and available job RAM. Setup I/O refusal retains
GPU/RAM and exact Direct; replay read failure returns an error instead of
publishing a partial J/K. Geometry/precision changes retire the owner, and
range disk control changes invalidate warm reuse.

Construction flushes and advises file-page eviction; consumed read ranges are
also advised for eviction. These OS hints do not guarantee physical I/O.
`disk_source_value_bytes`, `disk_source_build_write_bytes`, `disk_cached_values`
and `disk_read_bytes` expose logical work; event traces add `*_disk_replay/`
regions. Benchmark receipts report process-wide physical I/O separately.
This is ephemeral reuse within one calculation, not persistent SSD caching.
See the [disk decision](../../.agents/notes/implemented/performance/2026-10-25-temporary-eri-spill.md).

### Full-range host ERI backing

Admitted cold strict global-hybrid KS sources (including PBE0/B3LYP) use the
same bounded pageable tier for full-range ERIs. `GENERATIVEQC_KS_HOST_MAX_BYTES`,
`GENERATIVEQC_KS_HOST_TILE_BYTES`, and `GENERATIVEQC_KS_HOST_BUCKET_MASK` are the
full-range counterparts of the LR controls below. Unset capacity selects at most
32 GiB and one quarter of available machine/cgroup headroom; explicit zero
retains the previous GPU/Direct policy. These controls do not enable RHF graphs,
mixed-storage sources or DF primary integrals.

Full GPU residency keeps priority. With host backing enabled, unmasked GPU
selection fits whole buckets to the existing device ceiling before admitting
omitted buckets in RAM. Explicit `GENERATIVEQC_KS_RESIDENT_BUCKET_MASK` stays
authoritative. Both spin channels share immutable ERIs while J consumes total
density and K keeps separate spin densities. Geometry/precision changes retire
the phase source; force kernels still evaluate derivative integrals.

Full-range diagnostics use `cuda_full_eri_action` and `full_direct_recompute/`,
`full_gpu_replay/`, `full_host_replay/` bucket regions with the same work and
transfer counters as LR. Profiled wall times remain separate from complete
endpoint timing. The [consumer decision](../../.agents/notes/implemented/performance/2026-10-25-full-range-host-eri.md)
records candidates that need separate ownership/scheduling qualification.

### Experimental pageable LR ERI backing

`GENERATIVEQC_KS_RANGE_HOST_MAX_BYTES` bounds the additional pageable FP64
cache for admitted cold strict long-range sources. Unset selects the smaller of
32 GiB and one quarter of available host memory, respecting Linux cgroup/job
limits and usage at every ancestor. Unknown capacity disables automatic host
storage. Set `0` to disable it or a byte count for an explicit ceiling. The
ceiling includes pageable values, two pinned staging tiles and host descriptors;
`GENERATIVEQC_KS_RANGE_HOST_TILE_BYTES` caps each tile (default 256 MiB, positive
and divisible by eight). Tiles shrink to fit the host and complete consumer
allowances, available device capacity, and eligible ERI inventory. This leaves
room for values and descriptors without evicting GPU buckets. Two equally sized
device tiles are charged to the complete consumer budget; diagnostic traces
report the actual staging bytes. Temporary-file replay uses the same tile
ceiling with its own numeric staging allowance.
The host tier requires an admitted GPU source; a refused source retains Direct.

`GENERATIVEQC_KS_RANGE_HOST_BUCKET_MASK` optionally restricts eligible omitted
buckets (default all 28). Whole buckets fit in descending angular order. This
is a cost proxy, not a measured transfer-versus-recompute model. Unselected or
unaffordable buckets retain exact Direct. Allocation refusal discards only the
host tier; driver and numerical failures propagate. Values retain the owner's
geometry, basis, radial operator, omega, screening and precision identity.
Changing any host control retires the lease before warm reuse. Mixed sources,
CUDA graph capture, persistent storage and CPU integral production are excluded.
Temporary disk spill is a separate tier governed by the controls above.

Eager replay copies sequential pageable tiles to pinned storage, then uses a
separate stream for H2D. Events protect both pinned and device buffer reuse;
contraction and FP64 compensation remain on the consumer stream. Destruction
drains both streams before releasing metadata. Setup builds and finite-audits
only the selected missing values through the same canonical CUDA recurrence.

With `GENERATIVEQC_DF_PROGRESS_TRACE`, preparation reports host value/capacity
and D2H bytes. Each `cuda_eri_source_action` reports GPU/host coverage, H2D
bytes and Direct values at the preparation threshold. These are submitted work
observations; a successful final census audit establishes completion. A tighter
consumer threshold can reduce Direct evaluations. Enqueue journal durations
include host scheduling and are **not** GPU integral timings. Use a separate
Nsight Systems run to measure recurrence kernels, transfers and overlap; keep
profiled wall times separate from unprofiled complete E+F observations.
`GENERATIVEQC_DF_TRACE` also records each `cuda_lr_eri_action` with CUDA-event
regions `lr_direct_recompute/<bucket>`, `lr_gpu_replay/<bucket>` and
`lr_host_replay/<bucket>`, plus actual
canonical visits and recurrence evaluations. The host region includes tile
staging/waits and contraction; Nsight separates DMA from compute. Both trace
environment variables must be unset for unprofiled endpoint timing.

`benchmarks/host_eri_cache.py` wraps the ordinary endpoint driver for fresh-process
Direct/GPU/GPU+RAM comparisons, including the 96/108-atom fixtures. Run all tiers
from one binary on the same Slurm GPU, interleave repeats, retain source/patch
and binary hashes, compiler-cache receipts, input identity, raw forces, SCF/Fock
counts and journals. Independent observable gates and unchanged-work endpoint
measurements are required before claiming a benefit or changing defaults.

## Prepared ragged execution

`KsPreparedBatch` owns one compatible KS plan per input item. CUDA execution
submits every active item stream before reading any iteration's scalar record.
Converged and failed items leave the active schedule independently. CPU items
use the same scientific KS routines serially. Results and diagnostic queries
retain input order; this schedule does not inherit an HF graph layout.

An omitted coordinate entry selects the original prepared geometry. A changed
geometry reconstructs that item's basis/grid/J/KS owner and starts fresh DIIS.
Before releasing a CUDA owner, its last successful density is downloaded only
if a compatible seed has not already been exported. The old owner is released
before the new one is allocated, avoiding two complete live device plans for
one slot. The seed is normalized in the target overlap, separately for each
spin. A rejected or nonconverged warm solve gets one cold retry. Malformed
geometry and failed solves preserve the previous successful seed.

Normal energy-only replays leave warm densities resident. Explicit snapshot
export and geometry rebuilds are distinct transfer boundaries. The legacy
`*_hf_warm_state` buffer APIs also represent KS densities using the same total
RKS or alpha/beta UKS convention; they export scientific seeds, never cached
convergence. Imports validate the source metric and all supplied items before
changing any seed. Missing import entries preserve neighbors. Frozen warm
updates keep the same seed even across successful or changed-geometry solves;
clearing seeds while frozen prevents later solves from creating replacements.

The additive `generativeqc_batch_get_scf_diagnostic` query returns density-update and
physical-commutator RMS values without changing the legacy result array stride.
Unavailable and failed items report absence, including after a rejected replay.
Python batch calls default to the context's advertised observables, so an
energy-only KS context requests energy and rejects an explicit force request,
while an admitted force context may request both. HF retains its
energy-plus-force default.

## SCF local AO selection

The split-hybrid capability manifest admits both M06-2X and MN15 for physical
FP64 local AO execution. This admission does not enable mixed density/AO
arithmetic or response. The shared resource and map rules below apply equally
to source-derived and built-in point programs.

Geometry-bound AO discovery is requested automatically for device-fused XC
layouts whose compiler-emitted point program and physical FP64 layout support
local AO selection. The XC owner determines legality; SCF does not add a
functional-name, spin, exact-exchange, range-separated, fitted-provider or
nonlocal-correlation whitelist. The enclosing KS composition must still be
supported by its own owners. Response, already-local and unsupported point
program layouts do not admit discovery.
`GENERATIVEQC_CUDA_KS_ACTIVE_AO=0` explicitly disables selection for debugging;
`=1` explicitly requests it and rejects layouts that cannot select local maps.
Invalid switch values are rejected. An automatic request keeps dense execution
when the layout or execution schedule does not support selection.

Public `resource_budget` and `resource_plan` execution retains dense AO work
under the active native device ledger: its inventory reserves dense XC, later
fleet owners and force workspace, with no separate optional-map allowance.
Unused ledger capacity cannot fund retained maps. This includes an explicitly
supplied unlimited `ResourceBudget()` and `GENERATIVEQC_CUDA_KS_ACTIVE_AO=1`;
the explicit request still rejects an incompatible layout. Unbudgeted selection
and `=0` are unchanged. Plan decisions report this budget fallback; the AO work
diagnostic preserves `requested` separately from `selected` and reports dense
work with no discovery when a requested map is not admitted.

Selected physical layouts propagate back from the XC owner. The shared
iteration precision schedule intersects that layout's arithmetic capabilities:
local density contraction remains FP64 while independently qualified Coulomb J
may retain its lower-precision directive. A whole-schedule FP64 veto would
incorrectly couple these independent operations.

Execution capability is not a profitability certificate or a numerical
qualification of the AO cutoff for every complete KS composition. Automatic
selection follows the shared capability policy; performance in the additional
domains is unmeasured. Use the complete-endpoint qualification described in
[performance engineering](../maintainer/performance_engineering.md) for claims
and further tuning. Frozen PBE0/WB97M-V receipts establish only their recorded
scientific, source, precision and device scope; they are not current-head or
generic-family performance evidence.

The prepared XC owner discovers AO value/first-derivative support at cutoff
1e-16. Existing compiler-generated contractions gather local density entries
and scatter the potential into the global matrix. Maps persist within that
geometry/grid owner; rebuilding coordinates or the grid requires new discovery.
Host/device resource admission can still retain dense execution, so read
`generativeqc_batch_get_ks_ao_selection_diagnostic_v1` to determine whether
selection actually occurred and inspect actual AO work and XC build counts.
This policy does not select local force AO maps or change Becke response.

`GENERATIVEQC_CUDA_KS_AO_DISCOVERY=host|device` selects the discovery schedule
at geometry preparation; `host` remains the default. The experimental `device`
schedule evaluates the same generated AO jets and `abs(jet)>1e-16` predicate,
then compacts sorted IDs on the device. It downloads CSR offsets and the error
status once per bounded chunk (at most 128 tiles). It reuses dead XC scratch
and the already admitted worst-case map storage; it adds no device allocation.
Both schedules publish only after validation and drain outstanding borrowers
on exceptions. Resource refusal retains the existing dense route.

The optional `GENERATIVEQC_DF_PROGRESS_TRACE` preparation trace reports
`cuda_xc_ao_discovery` with observed tiles, chunks, synchronization count,
transfer bytes, AO jet work and active counts. These are discovery-only counts;
frozen-geometry XC calls reuse the map. The public v1 AO-work ABI is unchanged.
Use separate clean complete endpoints for timing, including geometry preparation.

The targeted `generativeqc_dft_cuda_tests --pbe0-local-ao` gate compares
scaled-PBE E/V with independent CPU integration and checks empty maps and
bounded admission. It does not establish complete PBE0 SCF/force accuracy or
performance. Qualify cold, warm and changed-geometry energy/force endpoints
before promotion, counting discovery in setup rather than amortizing it away.

## Validation

`generativeqc_dft_cuda_tests` checks the actual device-buffer pipeline against CPU
full-matrix integration, the independent H2 fixture, spin-resolved finite
differences, empty spin/vacuum tails, partial tiles and Cartesian/spherical f
shells. It checks a density changed by a device kernel without re-upload,
generation rejection, same-shape stale grid rejection, independent-stream
failure isolation/recovery and exact arena bounds.

All real-GPU invocations use finite Slurm allocations. Fixed-density results,
point-domain checks, full SCF, replay, changed geometry and batching must remain
distinct evidence until the corresponding native consumers are verified.

`generativeqc_ks_cuda_tests` independently rebuilds returned SCF densities with the
CPU providers, exercises resident replay and changed-geometry normalization,
and rejects stale grids and failed warm-state replacement. The registered
C API tests cover both spins/functionals on the actual CUDA backend and reject
forces. `tests/python/test_dft_scf.py` compares CPU/CUDA stable small endpoints
against two independently converged PySCF guesses on the identical grid.
`tests/python/test_dft_batch.py` separately exercises public ragged replay,
geometry rebuilds, per-item failures, frozen/cleared/imported seeds, ABI
diagnostics and method-specific derivative requirements. Resource budget
boundaries and ledger lifetime are separately covered by
`tests/python/test_ks_resources.py`. These are endpoint and lifecycle gates, not
evidence of complete-endpoint workload or profitability; that evidence follows
[Performance engineering](../maintainer/performance_engineering.md) and
[Evidence retention](../maintainer/evidence_retention.md).
The CUDA batch cases also pass Compute Sanitizer memcheck with full leak
checking: zero errors and zero bytes leaked.

An admitted radial source survives fixed-geometry warm replay by default.
`GENERATIVEQC_KS_RANGE_RESIDENT_REPLAY=0` retires it before the next solve.
Changing range selection, bucket mask or byte ceiling also retires the lease.
A force-memory eviction restores the incumbent provider; separate energy
baselines preserve the original convergence checks in both cases. Every call
still evaluates the physical Fock, convergence gates, derivatives and force
assembly.

The incumbent warm-energy anchor is deferred by default for strict FP64 RKS
with an audited replayable range source and either fully fitted J/K with an
exact warm AO factor or full Direct with its accepted dense warm density.
For energy-and-force
requests, the already planned additional force envelope must fit available
device memory; otherwise the eager anchor remains in place. Selection uses
resource requirements, with no GPU-model condition. Setting
`GENERATIVEQC_KS_RANGE_LAZY_WARM_ENERGY=0` restores eager preparation.
Unset and `1` select this guarded default; other explicit values
conservatively retain eager preparation. Both seed representations use the same
source, precision, XC and force-headroom guards. Partially fitted and unsupported
owners retain the eager path.

If a later replay loses its source, preparation restores the frozen warm density
and, when applicable, factor and rebuilds their matching incumbent energy using
their own saved XC scalars. This extra Fock action appears in the `preparation`
precision phase and the ordinary public work census. Current final-state force
leases remain untouched during eviction. Explicit and transported seeds cannot
inherit the source owner's deferred anchor. Performance validation must inspect the first
warm call and the whole lifecycle separately from a pooled warm median.

`GENERATIVEQC_KS_INTEGRAL_RESPONSE_REUSE=1` is a default-off Direct RSH force
experiment in the host-snapshot integral-response consumer. A token-authenticated
host snapshot may reuse only the two-electron response when every density bit
agrees within the same immutable prepared owner.
It adds no host density export. The one-electron and Pulay responses still run
with the current resident D/W. Optional key/result storage is capped at 64 MiB
and one quarter of the caller allowance; budget refusal, allocation failure and
explicit disable preserve the ordinary derivative path. This control is not
qualified for default selection.

`GENERATIVEQC_KS_GEOMETRY_RESPONSE_REUSE=1` separately enables exact-density
retention of completed semilocal/nonlocal and nuclear geometry components in
the Python composite prepared owner. Current native integral and Pulay sources
still execute. Geometry/operator/grid changes, failures and explicit disable retire
the key; active-AO experiments and explicit stationary execution controls bypass
retention. FP32 semilocal geometry requests also bypass retention so Fast
precision receipts describe fresh work. Capability fallback and numerical retry
still compute strict geometry; later strict requests may reuse that result.
Its host allowance includes
comparison scratch, is capped at 64 MiB and one quarter of the host budget, and
uses only remaining admitted capacity. Hits report zero executed geometry and
pair work. This control is also default-off pending endpoint qualification.

Neither selector controls the native prepared stationary-force endpoint. Public
force routing queries each prepared item's native capability and uses that owner
when available; the Python compatibility consumer remains for linked libraries
or contexts without native force capability. Native stationary profiles are built
by default with stationary force AOT, and the standalone CLI preset explicitly
enables them. Qualify the actual selected owner before attributing endpoint gains
to either selector. `tests/python/test_response_reuse_routing_cuda.py` compares
unset/off/on and composed controls against independent current-domain energies,
forces and reconverged energy differences on both routes. The isolated cache tests
explicitly select compatibility execution; those hits are not native-default
performance evidence.

The native stationary and standalone VV10 force owners retain exact force seeds
within their immutable geometry, quadrature and parameter lifetime. Before
reusing them, the device compares all seven density-dependent pair ingredients
bitwise, including finite values and prior/current error status. The current AO
and moving-grid force assembly still executes with the current density features.
Schedule changes, explicit disable, errors and owner replacement prevent reuse.
`GENERATIVEQC_VV10_COMPONENT_REUSE` defaults to this comparison at 65,536 grid
points; `1` also admits smaller fixtures, and other nonempty values disable it.
There is no GPU-model restriction.

The native stationary owner adds no device allocation or capacity tier. Its
existing pair workspace retains the key after those scratch rows become dead,
and its existing force-seed buffer retains the result. The unused scalar energy
slot following the six force-seed rows holds the comparison predicate; scalar
pair energy uses the dead energy-term scratch before the key is stored. Both
cached and minimum-capacity owners can reuse exact seeds without displacing
geometry or AO maps. Disabled selectors, absent/unequal keys and refused
scientific domains retain the complete pair sweep.
The `stationary_force` trace records `nonlocal_pair_key_comparisons`,
`nonlocal_pair_cache_hits` and `nonlocal_pair_sweeps` for each complete force call.
Use `tests/python/test_native_stationary_nonlocal_reuse_cuda.py` with
`GENERATIVEQC_TEST_WB97MV_CUDA=1` in a finite GPU allocation for independent
energy/force, movement, failure, schedule and capacity gates. Complete endpoint
timing must run separately with tracing disabled.

The native stationary owner also shares strict-FP64 AO derivative panels and
density jets between semilocal and VV10 geometry when their device, exact point
pointer/span, atom-prefix/radius topology and points-per-atom match. It prepares
VV10 seeds from the authenticated final SCF features on the first valid grid
view's stream; fresh grid owners need not have a view before that evaluation.
Both geometry consumers enqueue on that stream before the next panel generation
overwrites storage. Each model retains its own weights, atomic weights and source
slots. No new resident panel allocation or resource tier is introduced, including
for minimum-capacity owners. Exact-key pair reuse and its failure invalidation
remain independent of panel sharing.

Unset, empty or `1` for `GENERATIVEQC_STATIONARY_SHARED_GRID` enables this guarded
default; other nonempty values, distinct grids/topologies and mixed grid or
geometry precision retain the bounded two-pass path. The `stationary_force`
trace reports `shared_nonlocal_grid` alongside executed grid/projection work.
For automatic recipes, the automatic-artifact diagnostic exposes cumulative
force-owner grid work without enabling intrusive timing traces; subtract adjacent
receipts for per-call work. Curated recipes such as WB97M-V are not admitted by
that ABI. Their trace-based work diagnostics must remain separate from clean
timings, since DF tracing can disable optional MD-J.
`tests/python/test_stationary_shared_grid_cuda.py` qualifies complete
independent E/F and fallback behavior in a finite GPU allocation. Work reductions
do not imply proportional complete-endpoint speedups or quadrature convergence.

The explicit `GENERATIVEQC_VV10_PAIR_SCHEDULE=parallel-wide` experiment uses
eight rows per lane and retains row inputs for admitted VV10 domains with at
least 65,536 active points. Smaller domains use the existing four-row schedule.
Both branches select using the device count without a host synchronization;
numerical admission, output ownership, ordered fallback and FP64 roots are
unchanged. This experiment requires separate complete-endpoint qualification.

The automatic VV10 pair schedule uses the rotating-partner packet kernel for
admitted molecular domains with at least 65,536 grid points on any CUDA target
supported by the build. There is no sm_120 whitelist: the generated schedule uses
FP64 atomics and warp shuffles, not architecture-specific instructions. Smaller
grids and refused numerical/output leases retain the ordered
fallback. `GENERATIVEQC_VV10_PAIR_SCHEDULE=parallel-packet` explicitly selects the
packet route, including small qualification fixtures; `parallel` restores the
previous four-row bilateral schedule and `ordered` forces the ordered fallback.
Unset and empty selectors both use automatic selection.
The persistent grid-stride pair kernels statically interleave a fixed tile-pair
inventory, so their grid is one resident wave: the executing device's
multiprocessor count times the compiled kernel's occupancy. A larger grid would
leave a partial second wave running alone. `GENERATIVEQC_VV10_PAIR_GRID=fixed`
restores the historical 680-block grid (one wave of four blocks on a 170-SM
RTX 5090); `resident` selects the default explicitly.
Within that admitted packet route, strict FP64 SCF feature sweeps specialize
away mixed-pair admission and unused per-pair arithmetic counters. A requested
arithmetic census selects a counted specialization instead. The compiler-owned
feature closure shares the energy reciprocal: for `phi = -3/(2*D)`, its common
denominator derivative is `-phi/D`, rather than `(2/3)*phi*phi`. Both use the
same correctly rounded FP64 reciprocal; the changed derivative rounding has a
separate lowering identity and independent numerical acceptance gates.
The explicit `parallel-packet` selection retains the previous feature closure;
`parallel-packet-reciprocal` explicitly selects the SCF specialization, including
small qualification fixtures. Geometry, mixed-pair arithmetic, CPU/rVV10 and
refused-domain paths retain their existing closures. Selector changes still
invalidate density-dependent pair reuse. No points, pairs, convergence checks,
precision, workspace or synchronization are removed from the scientific contract.
Each warp loads 32 adjacent compact partners and rotates their
inputs and bilateral FP64 partials through all lanes. After 32 steps each
partner returns to its original lane for publication. Four rows per lane keep
the 128-row tile size and scalar pair work unchanged; no extra workspace, host
count read, allocation or synchronization is introduced. Padded lanes still
participate in every shuffle. Numerical/output-lease admission, positive-zero
response, exact-component reuse and ordered fallback retain their contracts.
The changed reduction order retains independent numerical and complete-endpoint
qualification requirements. This is a scheduling change, not a scientific
approximation or a claim that all large molecular populations complete within
their benchmark limits. See
`.agents/notes/implemented/performance/2026-10-15-vv10-packet-default.md` for the
promotion decision, measured scope and unresolved 96-atom endpoint boundary, and
`.agents/notes/implemented/performance/2026-10-15-vv10-packet-portable-default.md`
for architecture-independent selection. Hardware admission is not a claim of
measured speedup on every supported architecture.
