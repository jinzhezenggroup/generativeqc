# Arbitrary weighted ERI derivatives

The external-weight consumer computes the derivative of
`sum W[i,j,k,l] (ij|kl)` for fixed, arbitrary real weights. A correlated
cotangent need not factor into HF densities. Weight response belongs to the
caller's Lagrangian/response calculation. The native API never creates a
density and performs no magnitude screening; it skips exact zeros only.

## Execution-path inventory

This inventory follows the actual dispatch in `src/scf/cuda_rhf.cpp`, the
direct CUDA kernel modules under `src/scf/cuda/direct_*.cu`, the
architecture registry, and the force queue implementations. Mathematical
source emission alone does not select a production route.

Fixed generated Fock dispatch bounds packed worker grids by the compiler's
task-claim width: one warp consumes 32 independent shell tasks. Other schedule
families retain their existing conservative grid bound. This metadata follows
the value schedule when force and Fock schedules differ; it does not change the
task domain or screening. See the
[packed-grid rationale](../../.agents/notes/implemented/performance/2026-09-23-packed-fock-claim-grids.md).

| Consumer/class | Execution | Selection |
| --- | --- | --- |
| HF, at most 16 public AOs | Persistent ERI values and their native force path | AO cutoff; outside the direct psss route |
| Direct HF psss Fock | Compiler-generated multi-output value lowering for both fixed-topology and bounded streaming execution | The production psss row covers fixed and bounded Fock; a shared generic order-one fallback covers availability gaps in generated exact-class execution |
| Direct HF psss force | Generated force-only weighted-ERI expression over the existing native primitive-pair scheduler | Compiler-generated mathematics is unconditional; resident/fixed/paged scheduling remains native, and no handwritten weighted derivative formula or route selector remains |
| Direct HF psss resident force | Resident bra pairs and primitive-length descriptors | `GENERATIVEQC_PSSS_RESIDENT_BRA`, fixed-topology queue only; the generated expression uses the same resident pairs and canonical-orientation scales. Topologies whose quartet count requires bounded streaming do not build its task table |
| Bounded direct psss force | Lossless paged exact-class consumer | `GENERATIVEQC_BOUNDED_DIRECT_STREAMING=force` or topology limits; uses the same weighted expression, retains page traversal |
| Direct HF ssss force | Generated force-only weighted-ERI expression over the native primitive-pair cache | Generated mathematics is the unconditional production path; the qualified bounded/packed native scheduler remains, and no handwritten `ssss` derivative body or runtime selector remains |
| Direct HF psps/ppss | Common generated production kernels | Manifest, signature policies and queues are retained |
| Direct HF PPPS/DSPS/DPSS/FSSS force | Generated force-only Weighted IntegralIR over the existing compact order-three queue | Compiler-generated mathematics is unconditional for the native order-three route; generated-AOT mask ownership remains disjoint, while screening, density folding and atom scatter stay native |
| Other direct HF classes | Manifest-selected generated kernels plus validated native fallbacks | Registry selects by architecture, consumer and class |
| External psss weights | Generated precontracted Hermite DAG | One primitive record carries all x/y/z weights; optional independent fallback |
| External unmigrated s/p/d/f weights | Unscreened Hermite/Dual3 primitive fallback | One explicit component per record, with the caller's actual external weight |

For forces, total angular order zero/one has no generic AO-quartet scientific fallback.
The fixed, resident, and bounded dispatchers consume generated `ssss_force` /
`psss_force` through their exact shell tasks, and
`contract_two_electron_force_quartet_subtile` rejects `AngularOrder < 2` at
compile time, and `direct_native_order01_gradient.cuh` does not exist.

### Bounded Direct-HF coverage and diagnostics

The bounded Fock route covers canonical s/p/d/f classes. Generated and native
streaming consumers own their registered classes; remaining classes use the
existing exact recurrence through a fixed-capacity hierarchical queue. Its Fock
entry point is distinct from the force entry point: Fock-style screening does
not imply Fock output. The scalar Fock pass handles total orders zero and two;
the generic value pass retains uncovered order one and includes order three,
notably `(f s|s s)`.
The force pass independently retains its order-three shell consumer.

`GENERATIVEQC_BOUNDED_DIRECT_STREAMING=force` selects this schedule explicitly. Normal
execution selects it when the fixed descriptor grid or its memory budget would
be exceeded. Neither mode restores a topology-sized descriptor allocation.

`GENERATIVEQC_DIRECT_TILE_VALIDATION=validate` is a structural diagnostic. It reports
`NOT_IMPLEMENTED` for the numerical endpoint after descriptor validation; its
output is never an SCF energy/force result. Unset it for numerical qualification.
The allocated-GPU regression suite is
`tests/python/test_bounded_direct_high_l_cuda.py`, including independent
PySCF/libcint energies and analytic forces. See the
[bounded coverage rationale](../../.agents/notes/implemented/compatibility/2026-09-22-bounded-high-l-fock.md).

The existing [component ledger](../../benchmarks/results/rtx5090-0b6a573-issue-41-current-head-component-ledger.json)
measured psss as the largest exact force class, 137.054 ms per replay, on its
384-AO workload. That measurement motivated the bounded high-`l` schedule; its
timings are historical and are not claimed as current candidate results.

## Weight and permutation contracts

`python/generativeqc_compiler/integral/eri_weights.py` exposes three explicit adapters:

- `fold_dense_eri_weight` sums every *distinct* ordered weight in the eightfold
  ERI orbit. Same AO indices and same pairs reduce the orbit size. Multiplying
  an arbitrary single weight by eight is invalid.
- `fold_normalized_pair_weight` consumes a full, possibly nonsymmetric matrix
  `Z[I,J]` over triangular pairs. With `s[I]=1` for a diagonal AO pair and
  `sqrt(2)` otherwise, `T[I,J]=s[I]*s[J]*(ij|kl)`. An off-diagonal pair-pair
  contributes `s[I]*s[J]*(Z[I,J]+Z[J,I])`; a diagonal contributes once.
- `hf_eri_weight` is an optional explicit RHF/UHF adapter. Generic execution
  never calls it implicitly.

Orbit folding is directly valid for physical-atom derivatives. Reordering a
raw shell-center derivative also requires reordering the center slots. Four
shell slots stay independent through differentiation and translation recovery,
even when they belong to one physical atom. The response adapter then adds
their derivatives to the requested, sorted physical-atom rows.

## Generator and native boundary

`build_weighted_eri_ir` describes external weights without a direct-HF consumer.
`build_weighted_eri_kernel` shares the existing pair expansions and Coulomb
recurrences, precontracts the Hermite coefficients, factors the scalar, and
then differentiates it with explicit geometry leaf responses. This preserves
psss's combined weighted PA/PQ sums instead of differentiating and cloning
three component recurrences. A lowering accepts at most 64 explicitly selected
Cartesian components; larger classes must be partitioned without truncation.

### Relative-coordinate force responses

`build_weighted_eri_kernel(..., derivative_basis="relative")` differentiates
the same fixed-weight scalar in `A-B`, `C-D` and `P-Q`, where `P` and `Q` are
the exponent-weighted product centers. Only the `P-Q` response differentiates
the Coulomb/Boys ladder. A constant exponent-fraction Jacobian recovers the
independent nuclear responses; translation recovers the dependent center.
The public builder default remains `"nuclear"` for arbitrary-leaf consumers.

Native full-range Direct FP64 low-order force workers use the generated
relative roots for angular orders one through five by default, including
separate and combined J/K sources. The bounded long-range order-four/five
shell-weighted consumer also uses relative roots; `ssss`, FP32 and the existing
long-range order-zero-through-three workers retain their original roots.
Component partitions, primitive-pair preparation,
screening and source/atom accumulation semantics are unchanged. Every source's
primitive reduction must be finite before any atom scatter; a declined
relative attempt retries the original nuclear FP64 worker once.

`GENERATIVEQC_DIRECT_WEIGHTED_FORCE_RESPONSES=0` selects the nuclear rollback;
unknown nonempty values also select it. Unset, empty, `1` and `relative` select
relative responses. The prepared owner captures this arithmetic preference
independently of the order-six/seven schedule, method and Fock policy. Changing
the selector requires a new owner.

### Complete-pair Direct force projection

Full-range strict-FP64 pure-Coulomb force sources automatically try exact
complete ordered-pair projection for PPPP, DSPP, DSDS, DPPS, DPPP, DPDS and
DDPS. The compiler contracts the existing weighted-ERI graph with the outer
product of the two external pair weights before differentiating. This is
neither density fitting nor a density approximation. Same-shell and same-pair
triangles retain their symmetry factors.

Admission requires relative responses, no seed/exchange contribution, and a
complete AO Schwarz mask. Each source must pass every finite check before
publishing any force; a numerical decline retries the strict nuclear worker
once. Unsupported classes, arbitrary weights, exchange, FP32 and long-range
sources retain their existing routes. No GPU-model dispatch is used.

`GENERATIVEQC_DIRECT_FORCE_PAIR_SEPARABLE` is captured by the prepared owner
and included in resource/restart identity. Unset or `1` enables this preference;
`0`, empty and unknown values disable it without disabling relative responses.
Changing it requires a newly prepared owner. The old experimental selector is
not an interface. See the [qualification and retained limitations](../../.agents/notes/implemented/performance/2026-11-06-direct-complete-pair-projection.md).

### Long-range shell-weighted responses

The canonical omega=0.3 Direct RSH owner uses the existing arbitrary-weight
shell graphs for long-range PPPP, DSPP, DSDS, DPPS, DDSS, DPPP, DPDS and DDPS
force tasks. It precontracts the exact screened AO exchange weights before
evaluating each primitive's geometry and screened Boys ladder. Unlike pure-J
pair projection, this route does not assume separable weights or a complete
Schwarz mask. At fixed rho and omega the screened moments satisfy
`dF_n(T)/dT = -F_(n+1)(T)`, so the same relative-coordinate graph applies.

The shell worker consumes each supported queued task once and its warp fallback
skips only those consumed classes. Unsupported f-containing classes, higher
orders, short range and the existing low-order LR workers keep their bounded
routes. This does not broaden the RSH owner's omega admission or change grids,
screening, density factors, source coefficients or physical-atom folding.

`GENERATIVEQC_DIRECT_LR_WEIGHTED_FORCES` is captured by the prepared owner and
included in resource/restart identity. Unset or `1` selects shell weighting;
`0`, empty and unknown values select the previous per-AO consumer. The separate
relative-response selector still requests nuclear coordinates, and a nonfinite
relative reduction retries the strict nuclear weighted graph before atom scatter.
Changing it requires a newly prepared owner. See the
[qualified default and retained integration failures](../../.agents/notes/implemented/performance/2026-11-06-lr-weighted-direct-forces.md).

### Native streaming boundary

`prepare_weighted_eri_stream` consumes a `BlockRequest` and a bounded weight
provider callback. Full, padded and partial public layouts are supported. For
spherical shells, callers supply `(ncart,npublic)` projection matrices; weights
are pulled back on the host before streaming. Input primitive coefficients
include radial normalization, and Cartesian angular factors are applied once.
The provider is called once and its numerical weights are frozen. There is no
primitive-product array. A new geometry needs a newly prepared stream.

The internal C++ entry point is
`generativeqc::scf::contract_cuda_weighted_eri_primitives`, declared in
`src/scf/cuda_weighted_eri.hpp`. Link against a CUDA-enabled GenerativeQC library.
It accepts a bounded span of 208-byte primitive records and returns one
104-byte result per output tile: the explicitly scaled weighted scalar and
four three-component derivatives. Callers can stream multiple spans and add
the returned contributions; each call initializes its own output to zero.
This is an internal correlated-gradient integration boundary, not a new
Calculator method or a complete correlated-gradient implementation.

The input kind identifies either one explicit s/p/d/f Cartesian component or
the full canonical psss x/y/z weight vector. `generated=false` evaluates both
kinds through the independent native fallback. Unit-weight component records
provide raw diagnostics without a full derivative tensor. Nonfinite inputs,
unsupported angular momenta, invalid output indices, and insufficient numeric
budgets fail explicitly. CPU-only builds return `NOT_IMPLEMENTED`.

Capability queries use `backend="cuda_weighted_eri"` for this boundary.
Legacy `backend="cuda"` still rejects arbitrary weights, so an HF emitter
cannot accidentally accept them. Shell slots and operator centers must both
follow `(0,1,2,3)`; physical atom indices may repeat.

## Memory, placement and screening

The host adapter checks its conservative numeric peak before copying primitive
lists, invoking the provider or allocating the full bounded public tile. It
counts weight storage, projection matrices, pullback intermediates, primitive
lists, angular/weight metadata and a yielded record. Python object overhead
and caller-owned caches outside those inputs are excluded.

The native budget separately includes returned host results, device results,
and one reused device upload buffer. Capacity changes only chunk boundaries;
all records are consumed. Caller-owned record spans, CUDA runtime allocations
and implicit kernel stacks are excluded and must be budgeted separately.
The generic fallback has larger implicit stacks than the generated psss path.
Neither diagnostic is a process-RSS or total-GPU-memory guarantee.

No density-derived screen applies to external weights. Introducing a nonzero
threshold would require a conservative bound on the external weights and
derivative integrals, including an accumulated error budget. Existing HF
screening and the distinct Fock/force task domains remain in their own callers.

## Validation and promotion

The independent small-block checks cover all AO equality patterns, arbitrary
nonsymmetric weights, normalized pairs, raw/fused derivatives, coincident
centers, public spherical transforms, and three finite-difference step sizes.
Only representative f shells are used here; the complete f-shell matrix is
covered by the separate f-shell validation protocol.

Run `tools/screen_weighted_eri.py --nvcc /path/to/nvcc --cuda-target sm_90 --output /tmp/weighted-screen` to compile the materialized and inline-single-use
candidates. Choose a target supported by the local CUDA compiler. Both consume all runtime inputs and write all thirteen outputs.
The native numerical driver is `tools/validate_weighted_eri.py`, paired with
the manual CMake target `generativeqc_weighted_eri_probe`. It checks mixed output tiles,
both execution routes, multiple upload capacities, raw unit weights, repeated
geometries and libcint center derivatives.

`tools/validate_weighted_eri_endpoints.py` compares complete RHF/UHF cluster
energies and forces with fresh plans, fixed/resident/paged scheduling, mixed
batches, cold and warm phases, and explicit changed-geometry replays. Separate
fixed-queue profile runs require nonzero psss primitive work. Native class
counters do not cover paged queues; their endpoints are compared separately. Its optional baseline library
checks the previous binary as well as the retained expression in this binary.

Every numerical GPU run, profiler, sanitizer and endpoint benchmark must use
the Slurm `main` partition, `--gres=gpu:5090:1`, and a finite `--time`.
The generated psss policy remains opt-in. A resource-safe or mathematically
correct candidate is promoted only after non-regressing molecular endpoint
evidence; the old component-cloning candidate and its rejection remain
documented in [shell_codegen.md](shell_codegen.md). The current retirement
candidate removes two structural costs that were present in the archived 72-run
comparison: it emits only the nine independent force roots consumed by Direct HF
and resolves native/generated selection once per shell task rather than once per
primitive quartet. The archived timing ratios therefore remain historical evidence,
not qualification of this revised candidate; promotion still requires a fresh
matched endpoint/resource run.

The final [RTX 5090 evidence](../../benchmarks/results/weighted-eri-144/README.md)
includes native libcint agreement, memory-sanitizer results, resource records,
and 72 complete RHF/UHF endpoint runs. The new candidate remains opt-in because
its endpoint time ratios cross one.
