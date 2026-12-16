# Array API frontend for TensorIR

A bounded symbolic array frontend is owned by the compiler.
Normal array expressions are captured once and lowered to the existing TensorIR;
TensorIR remains the scientific IR and keeps the stronger quantum-chemistry type
system. The compiler owner remains `generativeqc_compiler.array_api`, while
advanced users access the curated experimental facade at
`generativeqc.experimental.array_api`.

The public eager namespace implements Array API 2025.12 on CPU. Concrete `Array`
objects are NumPy storage views with standard discovery, scalar/index/operator
semantics, all thirteen dtypes and the `linalg`/`fft` extensions. The
`array-api-compat` adapter supplies standardized NumPy function semantics; local
adapters implement Python-valued `finfo` attributes and the IEEE exceptional
cases where NumPy differs. It is an execution dependency, not an independent
scientific oracle. Upstream qualification is described in the
[conformance gate](../maintainer/array_api_conformance.md).

The **symbolic compiler is not a conforming namespace**. `SymbolicArray` deliberately
does not implement `__array_namespace__`, and capture cannot fall through to
NumPy for unsupported functions, including no-operand creation calls. Generic
eager conformance must not weaken exact scientific constants, domain identity,
finite interpreter gates, native dtype admission or resource limits.

## Layering

```text
generativeqc.experimental.array_api
        |                  |
        v                  v
CPU Array / NumPy       symbolic capture
        |                  |
array-api-compat            v
compiler-owned SymbolicArray / namespace
        |
        v
existing TensorIR nodes
        |
   +----+----+
   |         |
   AD      CPU/CUDA lowering
```

MethodIR, IntegralIR, ProgramIR, stationary/implicit solves and integral
providers retain their existing ownership. The frontend does not turn ERI,
J/K, XC, SCF iteration or eigensolvers into generic array primitives.

## Preserved scientific semantics

A `SymbolicArray` wraps an ordinary TensorIR node. Therefore capture preserves:

- AO / occupied / virtual / auxiliary / batch / spin index-space identity;
- selected index ranges and ordered gathers;
- orbital representation and declared symmetry;
- exact rational compile-time coefficients;
- input/parameter role and differentiability;
- TensorIR logical identity, serialization, optimization and JVP/VJP behavior.

The public facade has two deliberately different scientific modes and two
execution modes. Generic arrays use ordinary shape semantics, including
broadcasting, whether evaluated eagerly through the NumPy reference namespace or
captured by `compile`. Scientifically annotated arrays keep TensorIR domain identity:
equal numerical shapes do not make AO/occupied/virtual/auxiliary domains
compatible.

## Bounded compiler subset

The following contracts describe capture, not the standard eager surface.

| Surface | Initial contract |
| --- | --- |
| `+ - * /` | Generic arrays use shape broadcasting; scientific arrays require compatible TensorIR domains |
| unary `-` | Exact coefficient lowering |
| `pow/exp/log/sqrt` | Existing TensorIR real-valued contracts |
| `sum` | Explicit reduction, generic `keepdims`, no implicit dtype conversion |
| `permute_dims`, `.T`, `.mT` | Array-style axis and matrix transpose, including 2025.12 signed axis positions |
| `reshape` | Shape-only for generic arrays, including one `-1`; scientific arrays require explicit target metadata |
| `expand_dims/squeeze` | Static singleton axis insertion/removal (including signed and multiple axes); scientific dimensions need explicit typed TensorIR metadata |
| `moveaxis/flip` | Signed-axis reorder through transpose; generic flip through static gather up to 65,536 indices per reversed axis |
| `broadcast_shapes/broadcast_arrays` | Static integer-shape calculus / individual explicit generic broadcasts; each input retains its dtype |
| `broadcast_to` | Shape-only for generic arrays; scientific arrays require explicit indices/axis map |
| `concat/stack` | Static list or tuple of up to 64 generic arrays; disjoint copies and reshape; first-order differentiation of real inputs |
| `tile` | Generic bool/float32/float64 arrays; static tuple of nonnegative Python integers, padding shape or repetitions with leading ones; scalar, empty and rank-64 inputs use reshape/broadcast without enumerating positions; native dtype/byte/work limits remain in force |
| indexing | Generic integer/slice/newaxis/ellipsis; scientific mode retains strict rank-preserving slices |
| `take` | Static integer-tuple gather along one axis; negative positions count from that axis end; `axis=None` selects the sole axis of a one-dimensional input |
| `tensordot/vecdot` | Static generic real contractions through TensorIR einsum; equal contracted extents; at most 52 labels; vecdot broadcasts remaining axes; annotated scientific domains require explicit einsum |
| `linalg.diagonal/trace/outer` | Static real gather, reduction and broadcast product; matching index domains and zero offset for annotated diagonals |
| `matmul`, `@` | Vector/matrix/batched generic arrays; scientific annotated path remains strict |
| `asarray` | CPU bool/float32/float64 compiler inputs; no silent external-device transfer |
| `astype` | Explicit float32/float64 conversion through an existing TensorIR `cast` (or NumPy eager); native physical copy/alias guarantees are not independently claimed |
| `can_cast/result_type/isdtype/finfo` | Limited real-floating and Boolean-identity queries; no integer/complex families or Boolean/numeric promotion |
| `zeros/ones/full` | Static shapes, finite float32/float64 or Boolean values; symbolic creation uses one exact scalar + TensorIR broadcast; integer defaults remain unsupported |
| `zeros_like/ones_like/full_like` | Generic arrays only, preserve shape/dtype by default; scientifically annotated axes require an explicit typed TensorIR construction |
| `compile` | Shape/dtype-specialized TensorIR with bounded native CPU, explicit CUDA, or opt-in reference execution; differentiable inputs are explicit |
| `einsum` | GenerativeQC extension lowered to existing TensorIR einsum |
| dtype promotion | Generic float32/float64 operands promote to float64, using explicit TensorIR casts before ordinary binary arithmetic, matmul, tensordot, vecdot and einsum; scientific typed arrays remain strict |
| dynamic Python control flow | Not supported |

Scientifically annotated arrays keep the exact scalar spelling contract:
`int`, `Fraction`, or a rational string. Generic public arrays additionally
accept finite Python float literals; capture converts each literal to the exact
binary rational represented by that Python float so eager/compiled array syntax
does not require special coefficient spelling. Negative-zero float literals
fail closed because the exact rational constant representation cannot preserve
their sign.

Eager functions and array operators reject implicit foreign DLPack/CUDA transfers
before calling array hooks, including nested host containers. CPU `from_dlpack`
is an explicit standard handoff; the existing `import_dlpack` extension retains
its same-device consumer-owned contract. Eager functions support standard IEEE
domains and reduction dtype/copy controls. TensorIR capture and its interpreter
retain their finite/domain checks, static gathers and exact scalar rules.
Eager `einsum` and `slice` are nonstandard scientific extensions and retain the
bounded compiler contract rather than broadening their existing notation/domain
semantics. Generic float32/float64 captured operands promote through explicit
TensorIR casts, while scientific annotated domains reject implicit precision
changes.

### Dtype and derivative policy

The symbolic dtype contract is intentionally not the standard eager type
system. Booleans are typed data for admitted operations, never differential
variables or implicit real operands. Integer and complex array data are not
admitted; static axes, indices and exact integer/rational coefficients are not
integer arrays. Generic real promotion and `astype` use explicit TensorIR cast
nodes; a backend without that cast rejects the program. IEEE infinities and
NaNs remain eager-only. Captured real-valued operations must stay in their
finite numerical domain, and signed zero is preserved where the operation
requires it. Scientific inputs remain stricter: matching extents do not imply
matching domains, and implicit precision changes are forbidden.

First-order JVP/VJP is qualified per operation and backend. Do not infer support
for nested transforms from first-order coverage. The explicit forward-over-
reverse HVP route remains limited to the admitted graph and molecular analytic
providers; arbitrary nested transforms and higher-order selection are not part
of the symbolic contract. Expanding these boundaries requires independent
numerical gates and native resource/ABI admission, not only eager parity.

Generic public inputs are assigned compiler-owned anonymous array dimensions
whose identity is intentionally shape-based. This lets ordinary broadcasting,
reshape, indexing, transpose and matmul lower to explicit TensorIR view/
contraction nodes. Scientific inputs are different: integer extents alone never
define AO/occupied/virtual/auxiliary meaning. Their reshape/broadcast operations
continue to require explicit metadata, and TensorIR still rejects equal-sized
but scientifically distinct populations.

Internal compiler consumers continue to import
`generativeqc_compiler.array_api.namespace` explicitly. The public facade
re-exports the same canonical operations rather than constructing a second IR
or mathematical identity. The restricted conventional and density-fitted MP2
energy and response expressions use that compiler namespace for slicing and
contractions. They retain exact ordered sums, canonical outputs and existing
native method owners; no MP2 solver policy moves into the frontend. Symbolic
`SymbolicArray` still does not make a versioned Array API conformance declaration.

## Public experimental example

```python
from generativeqc.experimental import array_api as xp

@xp.compile
def observable(C, occupation, O):
    density = (C * occupation) @ C.T
    return xp.sum(density * O)

value = observable(C, occupation, O)
program = observable.lower(C, occupation, O)
```

No TensorIR type declarations are needed on this ordinary path. The same
namespace functions execute eagerly when given NumPy-backed arrays and lower to
symbolic TensorIR when `compile` supplies `SymbolicArray` inputs. The concrete
shape/dtype signature constructs a cached generic TensorIR specialization.
Creation inside the trace uses context-local capture admission (reset even on a
failed trace); creation outside a trace stays eager. Uniform symbolic arrays are
broadcasts of one exact scalar, not size-proportional constant payloads.
`lower` exposes the ordinary compiler-owned `Program`; there is still no
frontend-only runtime node or second mathematical IR. Inferred inputs are
non-differentiable by default; `@xp.compile(differentiable=("x", ...))` promotes
only the named inputs to differentiable TensorIR parameters for JVP/VJP use. The
default compiled-call backend is the native float64 CPU TensorIR compiler.
Reference interpretation is opt-in. CUDA uses the existing planner and prepared
executor with explicit host staging. Public grad/value_and_grad/JVP/VJP generate
canonical derivative Programs using linearize/transpose_program, never the
reference AD evaluator on native paths. Combined primal/derivative endpoints
share SSA nodes before ordinary backend preparation. Runtime adapters bind
arguments, validate seeds, cache owners and package outputs; they own no
derivative rules. Explicit input TensorSpecs preserve scientific domains.

## Native SCF adoption

The CPU SCF density and energy-weighted-density production helpers are generated
at build time from the validated `array_api.scf -> TensorIR` topology. The
dynamic native lowering preserves the existing AO/orbital storage contract and
the legacy FP64 product/accumulation order, including the exact density witness
used by occupied density-fitting exchange. Python tracing is therefore absent
from the SCF iteration hot path.

This cutover covers CPU density construction and its compact occupied-factor
consumer. The same generated header also consumes the canonical TensorIR
`diis_gram_program` and `diis_extrapolation_program` equations for CPU
production DIIS. Only the pure residual Gram and Fock-history contraction move
to generated scientific ownership: chronological history mutation, optional
metric normalization, the augmented pivoted solve, dependent-history retirement,
and fallback semantics remain native solver policy. The specialization preserves
the historical FP64 reduction order.

Normalized KS DIIS uses partial-pivot forward elimination and back substitution,
then validates the affine coefficient constraint `sum(c) = 1` with the shared
CPU/CUDA policy in `solver/diis_affine.hpp`. Nonfinite or
inaccurate affine solves retire the oldest history and retry; at two histories,
failure retains the current Fock. This acceptance check applies to every
normalized reduction route and leaves SCF convergence tolerances unchanged.

Restricted CUDA HF and CUDA KS automatically admit the separately charged
physical-slot Gram cache for at least 512 AOs and a history capacity of at least
two, using the ordered reducer. Smaller owners and unrestricted HF keep the
serial schedule. HF resource admission and cached-plan invalidation use the same
selection as execution; enabling reuse does not add an uncharged allocation.
`GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM=0` restores serial DIIS; `1` explicitly
admits the cache for either HF or KS with a usable history. With
`GENERATIVEQC_SCF_INCREMENTAL_DIIS_GRAM_REDUCTION` unset or set to
`cooperative`, an explicit `1` retains the cooperative pending-row reducer. Setting that
subordinate selector to `ordered` instead uses a generated scalar-order FP64 dot
from the canonical `diis_gram_program`. At 512 AOs or more, a separate pending-row
grid loads contiguous operand tiles into shared memory while one lane continues
the same scalar accumulator across tiles. The following update uses a full CTA
for history copies and elementwise extrapolation, retaining each output's
generated coefficient order and the lane-zero solve. CTA-wide broadcasts and
barriers preserve history and solve ownership. Smaller ordered owners refresh the row
inside the update kernel. The ordered route performs no dot on insertion one and establishes
that prior diagonal on insertion two. It borrows the same charged cache as the
cooperative route; neither selection adds a second cache. The reduction selector
is ignored when incremental DIIS is disabled or history capacity is below two.
Invalid active reducer values fail both resource admission and execution.

The reducer is part of prepared history ownership: HF rebuilds its cached plan
when either selection changes; a KS plan retains its constructor-selected route.
Reset both count and head to zero before changing routes because cached old-old
entries retain the numerical identity with which they were formed. Normalization,
retirement, the augmented solve and Fock mixing remain native solver policy.
Optional caller-owned counters measure actual ordered vector-dot work; they are
not public endpoint diagnostics or timing claims.

CUDA density and history extrapolation retain their existing device owners.
The compiler ownership and reduced vector work do not establish an endpoint
speedup or add an Array API conformance claim.

## Ownership

`generativeqc_compiler.array_api` remains the compiler owner above
`generativeqc_compiler.tensor`. Its dependency direction is deliberately one-way:
the frontend may import TensorIR, while TensorIR cannot import the frontend.
`generativeqc.experimental.array_api` owns public dispatch and the explicit CPU
eager adapter. Its private symbolic adapter forwards to that compiler owner;
no new mathematical IR or native backend is introduced. Capability inspection
separates `eager_functions`/`eager_dtypes` from `compiled_functions` and the
compiler-owned operation matrix. TensorIR remains usable by hand-built/generated
equations, and eager storage/protocol changes stay out of mathematical IR identity.

The design rationale, rejected alternatives and invariants are retained in the
[Array API frontend architecture note](../../.agents/notes/implemented/architecture/2026-09-20-array-api-tensorir-frontend.md).
The public-preview boundary is recorded in the
[experimental Array API note](../../.agents/notes/implemented/architecture/2026-10-07-experimental-array-api-public-preview.md).

The build-time SCF cutover is a checked specialization, separate from the
primitive-based native TensorIR compiler used by public array functions.
Its topology, FP64 order and source-identity contract are recorded in the
[native specialization note](../../.agents/notes/implemented/architecture/2026-09-20-native-array-scf-specialization.md).
