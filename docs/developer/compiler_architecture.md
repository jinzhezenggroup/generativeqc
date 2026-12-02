# Scientific compiler ownership

`python/generativeqc_compiler` is the importable scientific compilation subsystem.
It is installed beside `generativeqc`, whose public molecular API and native-library
selection remain separate. `tools/generate_*.py` and benchmark/reproduction
commands are clients of these packages. Source generation does not import the
public runtime, load `libgenerativeqc`, probe a GPU, or import PySCF, Torch or CuPy.
NumPy remains the existing dependency for recurrence/reference arithmetic.

| Owner | Responsibility | Allowed compiler dependencies |
| --- | --- | --- |
| `integral` | IntegralIR, scalar algebra, recurrence lowering, integral schedules and promotion | `common` |
| `tensor` | TensorIR, AD, optimization, planning, tensor CUDA emission/execution | `common` |
| `cc` | Production RCCSD energy/residual scientific inventory and TensorIR construction | `tensor`, `common` |
| `mp2` | Production canonical restricted MP2 TensorIR energy equations | `tensor`, `common` |
| `array_api` | Bounded symbolic array frontend that lowers ordinary array expressions directly to TensorIR; no method/runtime policy | `tensor` |
| `dft` | Discrete grids, AO jets, density ingredients, prepared tile execution and TensorIR panel contractions | `common`, `tensor`; designated scalar clients also use the existing IntegralIR scalar algebra/emission |
| `xc` | Audited functional expressions, derivatives, point coefficients and XC execution | `common`, `integral`, `dft` |
| `method` | Canonical MethodIR, stationary-gradient source plans and implicit-solve derivative rules; no solver/runtime policy | `common`, `xc`, `tensor` |
| `common` | Backend/target contracts, finite compiler processes, artifacts, hashes, resources and evidence | none of the scientific or user-runtime packages |

The compiler owns mathematical IR and lowering. The compiler-internal
[array frontend](array_api_frontend.md) sits strictly above TensorIR: it may
construct ordinary TensorIR nodes/programs, but TensorIR does not import the
frontend and no frontend-only node survives lowering. It retains TensorIR's
index-space, representation, symmetry, exact-coefficient and AD semantics
rather than replacing them with shape-only array semantics. The architectural
rationale is recorded in the
[Array API frontend note](../../.agents/notes/implemented/architecture/2026-09-20-array-api-tensorir-frontend.md).

`method` is the composition front end above XC/TensorIR; representability
there does not imply runtime support.

The shared `integral.expr.Graph` keeps rational coefficients exact through
constant identity checks, multiplication simplification and symbolic
differentiation. `is_constant(expr, value)` interprets a rational payload's
query using `constant`'s source-literal convention (finite float literals use
their decimal spelling). Normalization distinguishes input types so a float
and its equal binary Fraction cannot seed each other's cached coefficient.
Both the constant lookup and scalar value numbering preserve payload type;
an exact rational and an equal approximate float remain separate nodes.
For a stored approximate float payload it compares the represented value
directly, including exact comparison against rational queries. Neither a
non-unit rational rounding to binary64 one nor a nonzero
rational rounding to zero is a neutral/annihilating coefficient. Scalar
evaluation and emitted FP64 literals still round to binary64; preserving an
exact coefficient does not qualify arbitrary user expressions for native
SCF, forces or CUDA execution.

The generated bulk Libxc catalog records the shared scalar owner as a
canonical producer input. Source-registry verification rejects a stale
catalog/product record when that owner changes, even if the old catalog and
its output digest still agree. Regenerate through `tools/import_libxc_bulk.py`
while preserving pinned upstream sources and the existing admission cohort.

The [implicit-response primitive](implicit_response.md) emits ordinary TensorIR
JVP/VJP/RHS/source programs without importing the runtime solver.
`src/integrals`, `src/tensor` and `src/dft` own the corresponding native interfaces, runtime allocation and
execution templates; method and SCF code consume these interfaces. A compiler
package move does not promote a new scientific capability or retire a native
fallback. Native scientific ownership and retirement are tracked by the
[CUDA ownership ledger](../maintainer/cuda_ownership.md).

The compiler also owns the [shared iteration-invariant proof and symbolic native
arena schedule](iteration_reuse.md) as well as the canonical dynamic-shape
TensorIR CPU/CUDA lowering backend in `tensor.native_dynamic` (backed by
`native_dynamic_common`, `native_dynamic_cpu`, and `native_dynamic_cuda`).
RCCSD, UCCSD, DF-CCSD, DF Lambda, occupied triples, DF-AO, and RHF frame
response generators import that shared backend directly rather than reaching
into `tools/generate_rccsd_native.py`; CC-specific iteration/Jacobi helpers live
in `cc.native_support`, and canonical denominator codegen lives in
`method.cc_denominators`. Native owners retain complete-budget admission,
allocation, epoch invalidation, solver state, failure handling, and output
publication. Shared provider-source batching in `common.source_reuse` remains a
distinct ordered traversal optimization; it is not proof of cross-iteration
numeric validity. The ownership decision and overlap audit are retained in the
[symbolic arena Agent Note](../../.agents/notes/implemented/architecture/2026-10-10-compiler-symbolic-native-arena.md).

`dft.ao.NativeAO` is an explicit adapter to the existing normalized native
basis ABI. Its runtime imports occur only during preparation. Likewise,
`dft.grid.owned_atoms` uses the public Atom conversion only when accepting
molecular input, and the fixture adapter constructs public shell records only
when requested. These three narrow exceptions are enumerated by the dependency
check. No SCF policy belongs in generic compiler code.

AO CUDA lowering borrows the same scalar graph and emitter as XC. Those two
neutral modules retain their historical IntegralIR paths; the dependency check
allows only these exact imports from `dft.ao_cuda`, without permitting DFT to
depend on integral recurrence or method scheduling. This avoids a second
scientific algebra implementation.

`integral.scalar_python` lowers validated scalar DAGs to cached straight-line
Python/array arithmetic. Its exact monomial collection is only contraction
lowering, not a second differentiation algebra. `method.scalar_graph_ad`
bridges admitted rank-zero FP64 TensorIR energies to Graph and differentiates
the actual energy before collecting coefficients. Qualified factor orders
control floating-point evaluation only: they cannot supply an independent
potential coefficient or exponent. GFN onsite cubic and symmetric spin
potentials use this path; COSX product JVPs and AO cotangents use TensorIR AD.

## Shared nonlocal pair lowering

`method.nonlocal_pair` owns the scalar VV10/rVV10 local-scale and pair primals.
`method.nonlocal_pair_ad` applies the shared Graph AD engine and rebinds its
results into scalar TensorIR. The build generates
one `generated_nonlocal_pair_native.hpp` for CPU and CUDA consumers, preserving
the separately qualified CPU/CUDA FP64 local-scale operation orders. Requested
output roots determine the generated arithmetic; their explicit dependency-first
emission schedule keeps the energy producer ahead of derivative consumers.
Runtime policy determines which roots must remain observable for numerical-failure
compatibility. CUDA VV10 feature consumers retain a bounded rational derivative
closure that reuses the ordered energy denominator, reducing feature and radial
closures to one FP64 division. Its general admission is nonnegative squared
distance at most 2^32 and positive omega/kappa in [2^-32, 2^32]. Outside that
domain, the original ordered closure preserves exceptional behavior.

Molecular VV10 feature consumers can prevalidate the complete observable grid
with one device scan. Bounds on coordinates, local scales, row derivatives,
weights, point count and coefficient imply the scalar and row-contraction
domains for every pair. A successful predicate selects a separately versioned
unit-reciprocal energy closure plus ordered omega/kappa partial sums; generated
row-feature TensorIR applies the local-scale chain once per row. Both energy
and feature summation rounding are independently qualified. Unsupported grids
retain the existing energy root and one-pass per-pair chain without replay.

The preflight borrows dead compaction-offset storage after scatter on the same
stream. Two specialized row launches read its predicate and exactly one
traverses pairs. There is no new retained allocation or host synchronization.
Negative weights and positive-zero active rows remain live. CPU, unmasked
primitive and rVV10 consumers keep their original arithmetic. WB97M-V uses VV10.

The CPU raw rVV10 and CUDA preconditioned rVV10 representations remain explicit
lowering choices. They retain their established ordered FP64 arithmetic rather
than exchanging raw and preconditioned parameters silently. The shared scalar
C++ emitter's opt-in native-sum and caller-owned-check modes preserve the native
signed-zero and exceptional-arithmetic contract. Other callers retain checked,
transactional output publication by default.

Positive-denominator logarithmic factorization avoids squaring underflowed
denominators in the ordered fallback. Bounded rational closures differentiate
the energy's implicit residual and reuse its evaluated denominator or energy.
An inverse-kappa stretch derives preconditioned rVV10 feature responses without
reconstructing unscaled parameters. Local-scale positive rational products are
an explicitly qualified lowering, not a change to the general Graph IEEE
defaults. General and admitted row/weight product rules are generated from
their density/measure primals. Frozen exceptional-domain checks and independent
high-precision primal differentiation qualify these schedules.

Native runtimes still own scale storage, traversal, residency, reduction,
screening and failure reporting. In particular, CPU exact-zero-weight admission
and CUDA density-screened negative-zero row markers are distinct policies;
sharing pair expressions does not make those predicates interchangeable.
The independent fixed-grid Python reference remains outside production codegen.

## Lowering and tuning modules

`integral.cuda_emitter` exposes the generic CUDA shell interface directly from
`integral.lowering`. Consumers of specialized lowering helpers import their
implementation owner:

- `selection`, `algebra` and `common` handle validation, structured expression
  emission and shared CUDA support.
- `fock`, `fock_component` and `fock_tiled` own Fock consumer families.
- `force_packed`, `force_rys_thread`, `force_rys_component`,
  `force_rys_uniform`, `force_resident` and `force_subgroup` own force schedules.
- `dispatch` assembles the common kernel envelope and selects consumers;
  `legacy` retains only the still-used resident-PPPS compatibility adapter. Historical
  DPPP convenience wrappers were retired after tests and production callers migrated
  to the generic fused-shell APIs.

Consumer modules depend on shared emission/algebra helpers. Shared helpers do
not call back into dispatch. Recurrence mathematics is still represented by
the existing IR and scalar graph; splitting files introduces no new equations.

`integral.tuning.cli` is the tuning entry point. `analysis` estimates
candidate structure, `policy` enumerates/promotes schedules, `emission` writes
candidate source, `manifest` serializes promotion records, `resources` applies
resource gates, `process` handles external processes, `inputs` normalizes input,
`driver` coordinates a run, and `cli` parses arguments. After the caller's
candidate bound, policy groups packed schedules that differ only in algebra
ordering; emission hashes unsuffixed generated CUDA only for those groups and
removes byte-identical no-op variants while retaining protected
production/resource baselines. This is compile-work deduplication, never a
profitability or promotion decision. The type-only reference from analysis to
policy is guarded by `TYPE_CHECKING`.

Generic CUDA targets, compilation, parsed resource records, artifact handles,
metrics and preparation synchronization are owned by `common`. Static
`CudaTargetInfo` catalog entries contain architecture-level limits only; concrete
device topology such as SM count is unknown until a runtime probe enriches the
target. Generic scheduling APIs require an explicit target or architecture
instead of silently selecting `sm_120`. Measured production and local profiles
may still record device topology as qualification provenance. Native context
and tuning probes share `runtime/cuda_device_facts`: each call reads current
device resource attributes. NVIDIA/Linux may use metadata functions from the
already loaded driver for the name and memory size; missing interfaces and
other providers retain the complete property-query fallback. Device ordinals
and resource facts are never cached across owners. The rationale is
retained in
`.agents/notes/implemented/compatibility/2026-09-20-explicit-cuda-target-topology.md`.

Integral and TensorIR execution no longer depend on one another's runtime
classes. DFT and XC use that same artifact cache and allocation lock. The public
global resource planner and local-profile hashing/atomic-JSON helpers are re-exported
from their original `generativeqc` APIs; their implementations are not duplicated. Shared evidence
and timing helpers do not import benchmark command modules.

## ProgramIR storage overlays

`common.program_storage` binds physical alias, effect and ownership-transfer
facts to an immutable `ProgramIR` without moving allocation policy into the
scientific graph. Donation is explicit and fail-closed: the donor must be a
compiler-owned physical owner at its final use, the recipient must be produced
by the same call with equal capacity in the same memory space, and opaque
provider effects cannot participate.

The packed polarized PBE CPU XC tile is the first native provider consumer of
this ownership-transfer contract. Its `vxc` call donates the complete scalar-XC
row owner to the equal-sized compact coefficient output. The generated native
coefficient loop preloads every feature-gradient scalar before writing any
coefficient row, so the declared overlap is alias-safe. Unsupported layouts,
including current LDA/meta-GGA row-count mismatches, keep separate owners rather
than silently forcing an in-place path.

## Workload specialization contract

`common.specialization` is the pure, backend-neutral selection contract. It is
not wired into production DF or benchmark dispatch yet; those adapters remain
separate work. The module contains no measured thresholds or method policy.

- `WorkloadSignature` contains a consumer kind and named scalar workload facts.
  `TargetCapabilities` wraps the existing `TargetInfo` plus explicit capability
  and resource facts. Unknown facts are omitted, not guessed; product names,
  UUIDs and benchmark identities stay in the existing provenance records.
- `CompilationIdentity` references the existing scientific and compiler hashes.
  The compiler identity owner must include relevant source, IR/generator/ABI
  versions, toolchain and compile options. `ImplementationProfile` references
  the original artifact key, schedule hash and versioned tuning-profile hash.
- A `SpecializationGuard` is a conjunction of declarative equality or inclusive
  lower/upper bounds. Equality distinguishes booleans, integers and floats;
  bounds accept finite numbers, not truthy strings or booleans. Missing facts
  fail the predicate. Input pairs are copied, sorted and kept immutable.
- Correctness and performance guards are independent. A missing performance
  guard means **not promoted**. A present guard asserts a qualification supplied
  by the existing evidence owner; the selection module does not create evidence
  or relax numerical/resource gates. Even a matching performance guard cannot
  bypass correctness or scientific/compiler identity checks.

`select_specialization(workload=..., target=..., identity=..., profiles=...,
fallback=...)` chooses the first eligible promoted implementation in caller
priority order. Callers that require a promoted implementation pass
`fallback=None`; a miss is then `unsupported` instead of a silent downgrade. If
an explicit fallback is supplied, it must pass its own identity and correctness
checks. `unsupported` means no supplied implementation is eligible, not proof
that the mathematical method is impossible. There is no implicit CPU execution
or compilation on a miss.

The result exposes the original selected artifact and a detached JSON diagnostic
record with profile/schedule/scientific/compiler identities and separate rejection
reasons. `selection_key` uses the existing canonical hash over the versioned
request, ordered profiles, guards and fallback. It changes after relevant
workload, capability, identity, schedule, profile or priority changes, while
nearby workloads can still select the same artifact. Persist the input records
with the decision when retaining evidence. **The selection key is not an
executable cache key**: existing loaders retain compatibility, ownership and
binary-integrity checks and may reject an artifact selected from stale metadata.
No cache layout or existing hash algorithm is replaced.

CPU-only contract tests are in `tests/python/test_specialization.py`. Synthetic
guard domains are not CUDA qualification or performance evidence. Rationale and
consumer migration boundaries are recorded in the
[specialization contract note](../../.agents/notes/implemented/architecture/2026-09-19-specialization-contract.md).

## Checkout and installed usage

With the existing NumPy dependency available, CMake can run the generator
scripts directly from an uninstalled checkout. Each script bootstraps the
explicit `python/` package root; compiler libraries never manipulate `sys.path`.
CMake and `generativeqc.autotune.source_identity` expand the same
`cmake/GenerativeQCSourceIdentity.json` inventory. CMake retains `CONFIGURE_DEPENDS`
for recursive groups so adding or removing a covered source reconfigures the
build before the compatibility hash is reused.

Generated-source invalidation is intentionally narrower than that complete
compatibility identity. The shared codegen runner records repository-local
Python modules actually loaded by each successful generator invocation and emits
a Make/Ninja depfile. Explicit manifests, parameter files and other non-imported
inputs remain ordinary CMake dependencies. An unrelated compiler edit can
therefore refresh the complete source identity without forcing every generated
family to run again.

The wheel includes the integral manifests, required native templates and their
transitive local headers, plus the audited Libxc source and license provenance from
`upstream/libxc/7.0.0`. The generated compatibility manifests retained
under `manifests/libxc/7.0.0` remain package assets; the source snapshots are
included in the sdist for offline regeneration.
`pyproject.toml` configures scikit-build-core to package the CMake-installed native
library and copy canonical JIT inputs through `wheel.force-include`, without
importing either Python package; there is no second editable native source tree.
`common.paths` resolves each input by its stable repository-relative name in a
checkout or wheel. Independent numerical fixtures remain checkout inputs.

Ordinary user calculations do not import tuning/reference dependencies. User
autotuning still requires a matching source checkout, CUDA toolkit and the
existing optional PySCF validation dependency. A wheel may drive a byte-identical
checkout: the complete loaded compiler inventory must match before tuning.
An already imported, different compiler is rejected instead of loading a second
set of IR classes via path manipulation.

## Identities and compatibility

IntegralIR/TensorIR mathematical serialization and equation hashes, schedules,
and generated integral source are unchanged by the move. Source compatibility inventories necessarily
change because they now hash the first-class source paths and all nested leaves.
Tensor artifact and XC emission contracts explicitly use layout version **2**.
XC's expression hash already includes the exact expression-module bytes, so
its import changes intentionally alter provenance. The emitted source includes
the versioned contract identity; changing it does not change the scalar graph
or arithmetic. Across all seven functionals, both spin modes, orders 0–2 and
three schedules, 126 emitted XC variants differ only on the identity line.
Twelve TensorIR example/schedule sources remain exactly identical. Both installed and checkout compiler
inventories use the same logical paths, without absolute installation paths,
timestamps, bytecode or compatibility shim bytes. Old artifacts must be rebuilt;
binary content verification and numerical promotion gates are unchanged.


The compiler now has a single import surface under python/generativeqc_compiler.
The former tools/generativeqc_codegen, tools/generativeqc_tensor, tools/generativeqc_xc and
tools/generativeqc_dft forwarding packages were removed rather than retained as
compatibility aliases. Repository generators and tests import canonical owners
directly; generated-artifact identities therefore contain no shim bytes.

The production RCCSD energy/residual and canonical MP2 energy equations are
owned by `generativeqc_compiler.cc` and `generativeqc_compiler.mp2`. Repository
tools import those owners directly. Response and Hessian consumers likewise
import the installed `generativeqc.response_*`, `generativeqc.stationary_nuclear`,
`generativeqc.second_order` and `generativeqc.rks_hessian*` modules. Production
selection, profile, emission and bundle consumers import the corresponding
`integral.production_*` owner. Native semilocal execution metadata belongs to
`generativeqc_compiler.dft.native_semilocal`; range derivative AOT generation uses
`integral.derivative_aot_registry`.

The project has no released compatibility contract. Obsolete import paths and
renamed callables are removed when repository consumers migrate. Mathematical
identity checks and rebuilds for changed compiler inputs remain required.

## Structural verification

Run `python tools/check_compiler_structure.py` to check import directions, or
add `--json` for a module-size/dependency inventory. The same check is a
pre-commit hook. Tests also import every compiler module in a fresh process
that rejects runtime/reference imports, check legacy module identity, and run
an uninstalled generator from an unrelated working directory.

The decomposition/package-migration rationale, historical module sizes,
byte-identical generation evidence, timing observations, and regression counts
are preserved in the
[compiler package ownership note](../../.agents/notes/implemented/architecture/2026-09-15-compiler-package-ownership.md).
Those measurements are migration evidence rather than a current runtime
performance claim. Raw run logs and generated build products belong in ignored
`.artifacts/`, according to the [evidence retention policy](../maintainer/evidence_retention.md).


## Stationary semilocal gradient plans

`generativeqc_compiler.method.StationaryGradientPlan` combines a resolved semilocal
MethodIR with an explicit `StationaryMeanField` envelope. The envelope declares
all-electron/direct full-range Coulomb, fixed integer occupations, real FP64,
the XC point model and a stable differentiable grid branch. An XC graph alone
cannot supply the Hamiltonian or overlap constraint.

The implemented compiler/diagnostic path provides:

- bounded ordered-element one-electron, Coulomb and overlap/Pulay objectives;
  TensorIR VJP generates their source weights with an exact unit seed;
- generated contractions with provider-supplied derivative tiles, without a
  global four-AO-index cotangent; restricted densities already include occupation
  two, while unrestricted Coulomb uses the total alpha/beta density;
- a strict component reduction requiring AO-center XC, physical grid motion,
  partition-weight response, one-electron, J, Pulay and nuclear sources once each.
  XC functional coefficients are applied upstream, not again in the reduction.

`integral_block(source, terms=..., coordinates=...)` takes **full ordered**
AO-pair/quartet tuple data. It does not infer packed symmetry multiplicities or
atom mappings. Its `objective`, `weights` and `contraction` are ordinary TensorIR
programs; the existing CPU interpreter and CUDA planner/emitter consume the same
equations. CUDA source generation is not hardware execution qualification.
`reduce_diagnostic` checks complete input coverage, shapes, FP64, finite values
and the interpreter's logical byte budget; it is not a public force endpoint.

Plan identity includes method/envelope semantics, not descriptive aliases or
live solve epochs. Block identity additionally includes generated equation hashes
and shapes. The existing CUDA planner owns schedule/target identities. Native
state leases remain runtime-owned and must be checked before and after execution;
this compile-time plan neither creates nor renews a lease.

**Still unavailable:** live native gradient/provider binding,
complete CPU/CUDA molecular gradients, native XC/grid derivative integration and
public DFT forces. `require_native_endpoint` rejects both backends explicitly.
The existing `StationaryDerivativeContract` gates remain unchanged; detached or
stale arrays cannot gain force capability by constructing a plan. Hybrid, ECP,
DF, meta-GGA and unsupported occupation requests do not inherit this capability.

Tests: `tests/python/test_stationary_gradient_plan.py`. Rationale:
[generated stationary source composition](../../.agents/notes/implemented/architecture/2026-09-19-stationary-gradient-plan.md).
