# Python calculation and result contracts

These contracts accompany the signatures and member documentation in the
[Python API](api.md). Each operation's docstring supplies its narrower options;
shared conventions here do not enlarge the admitted scientific domain.
[Capability interpretation](capabilities.md) distinguishes selector discovery,
contextual public support and compiler representation.

(python-calculation-values)=
## Calculation inputs, outputs and units

`Calculator.singlepoint` accepts a nonempty iterable of `Atom` records or
`(element, position)` pairs. Elements are symbols or atomic numbers; positions
have exactly three finite real coordinates in Bohr. Charge is the integer ionic
charge and multiplicity is the positive integer `2S + 1`; electron count and
spin must be consistent with the method. Boolean values are not integer nuclear
identities. A basis is a supported selector, local canonical JSON path,
`BasisSet`, or explicit `Shell` sequence. A shell's atom index is zero-based;
its angular momentum and primitive exponents/coefficients describe the actual
basis. Basis-free methods reject an unrelated Gaussian basis.

Energy is a scalar in Hartree. Requested forces have shape `(natoms, 3)` in
input atom order, in Hartree/Bohr, with `F = -dE/dR`. Energy-only execution
returns `forces=None`. `properties` is an iterable of names containing
`"energy"`, optionally `"forces"`; a bare string is invalid. The defaults are
context-dependent and documented by `singlepoint`; explicitly choose the
properties your application requires. SCF `energy_tolerance` is in Hartree;
`density_tolerance` concerns the density iteration metric, not an energy-error
bound. Correlated energy tolerances and denominator thresholds use Hartree;
residual tolerances concern the named residual equations. Memory options ending
in `_bytes` are integer byte capacities, never atom counts.

For finite molecular inputs, `hessian` returns a detached record with a raw
Cartesian `(3*natoms, 3*natoms)` analytic matrix in Hartree/Bohr², and
`hessian_vector_product` accepts a finite real direction of shape `(natoms, 3)`
and returns a detached record whose `value` has shape `(natoms, 3)`, containing
that matrix applied to the direction; no rotational/translational projection or
post-hoc symmetrization is implied. For periodic `Cell` inputs on admitted
methods with analytic periodic forces, both endpoints evaluate centered
directional differences of native analytic periodic forces at fixed cell:
`hessian_vector_product` returns an unprojected directional derivative, whereas
`hessian` returns a `PeriodicForceConstants` record whose default `matrix`
applies symmetrization and translational acoustic sum-rule projection (raw
symmetry and ASR residuals are reported on `raw_symmetry_error` and
`raw_asr_residual`, and unprocessed periodic force constants are available via
`periodic_force_constants(..., symmetrize=False, project_acoustic_sum_rule=False)`).
`hessian_vector_products` accepts a nonempty `(nrhs, natoms, 3)` panel
and returns direction and action arrays of the same shape and order. The linked
CPU KS owner uses one accepted state and does not form a dense Hessian. Byte
and work limits apply to the whole panel, and the result is published only if
every action succeeds. This panel API does not fall back on older libraries or
other backends. See the [energy/force/Hessian conventions](../learn/energy-force-hessian.md).

(python-calculation-errors)=
## Calculation failure and publication

Python validation raises `TypeError` for malformed types and `ValueError` for
invalid geometry, electron state, controls or requested properties. Unsupported
execution combinations raise `NotImplementedError` or the specific validation
exception reported by their admission boundary. Loading a missing or
incompatible native library can raise `OSError` or `RuntimeError`.
Native non-success statuses, including nonconvergence, become `RuntimeError`;
native not-implemented becomes `NotImplementedError`. Resource-aware execution
can raise `MemoryError` with attached resource diagnostics. A failed
`singlepoint` call does not return a partially valid `Result`. In particular,
native diagnostic writes on nonconvergence are not a successful Python result.
Failures while obtaining mandatory diagnostics also abort publication.

A force request can fail after electronic energy converges. The composed
single-system path raises rather than returning an energy-only success for a
failed force request. Hessian/response admission, convergence and byte-budget
failures likewise do not publish a partial Cartesian derivative as success.

All DFT `singlepoint` output selections use the same prepared-batch SCF owner
and optimization selection. Energy-only omits the stationary derivative
consumer; it does not select an independent SCF implementation. Derivatives
consume that owner's token-verified final D/W, resident quadrature and qualified
integral sources. XC response borrows the same resident D/grid without a second
final-state export or density upload. Missing XC geometry jets and two-electron
derivative integrals still require their proper derivative computations; a
cached potential or ordinary ERI value is not a substitute.

(python-calculation-ownership)=
## Calculation lifetime and concurrency

Calls are synchronous at the Python boundary: returned numerical arrays are
ready to consume. Single-point forces are copied out of native output storage;
temporary systems and calculation handles are released before return. Returned
records remain usable after the call. Frozen dataclasses do not imply that all
contained NumPy arrays or dictionaries are recursively immutable; copy them
before changing data that another consumer shares.

A calculator may retain native workspace between calls. `clear_cache()` waits
for its retained single-point transaction owner and releases that workspace;
later calls can rebuild it. Prepared batches have separate owners and are not
closed by this operation. Where a retained single-point context exists, its
lock serializes single-point execution and cache clearing. This does not grant
a general guarantee for concurrent changes to calculator configuration or for
sharing prepared batches. Keep configuration fixed during use and use separate
calculators/plans for independent concurrent operations.

(python-calculation-backends)=
## Calculation admission and precision

The [generated method catalog](../public_methods.md) discovers selectors.
`Calculator.capabilities` is the contextual property boundary after method,
backend, basis, spin, precision, density fitting, ECP and grid choices.
`method_capabilities(name)` is a backend-neutral registry query; it loads the
native registry and is not a probe proving a requested device/context works.
Its public discovery cache does not determine a `Calculator`'s registry view:
the calculator queries its already-selected native library and verifies the
canonical carrier with the installed named-method ABI. A library without that
lookup must be replaced with a matching native build. A missing or failed
lookup/query or inconsistent publication does not rediscover a default library
or fall back to a numeric-ID-only query or cached/Python capability metadata.
Public aliases, explicit compiler compositions and later contextual admission
remain separate.
For named KS selectors represented by the native program catalog, registry
discovery obtains the public carrier without rebuilding a compiler graph.
Corrected programs can have a different registry carrier from their preparation
carrier. A catalog miss retains explicit discovery for other selectors; a
missing or failed query is not a miss. Built-in aliases in the `libxc:`
namespace are first claimed by the selected native registry; a catalog miss
retains automatic Libxc compiler discovery and its energy-only capability
boundary.
For CPU and CUDA KS selectors present in the shared native catalog, the
selected library resolves the default graph for that backend, including public
LDA, D4 and composite aliases. Python attaches a detached `MethodIR` view and
verifies its identity; explicit functional or composition options on stable
carriers still undergo their normal validation. The same backend-bound query
supplies the facade carrier and correction role for represented named programs.
A detached D3/D4 role selects the separate electronic view and qualifies only
the correction shape for later budget planning; it does not admit provider
layouts, derivatives, or a particular capacity. Intrinsic PBE-D4 and
basis-bound r2SCAN-3c remain distinct. Only a successful catalog miss retains
the explicit compiler route. Selected graph construction requires v3; missing
protocols or native errors do not reconstruct the graph through Python.
Identity-only queries may use the current smaller native identity receipts.

For a default named graph, the installed catalog resolves implicit
standard/tight XC quadrature and the default independent VV10 level when the
primary Treutler level changes. CPU uses the CPU-only v1 policy query; CUDA
uses the additive backend-bound v2 query without widening v1. Explicit primary
and nonlocal prescriptions take precedence; explicit legacy tensor grids
retain their shared default. The exact binding supplies the catalog's SCF
tail/spin input domain and reports whether the nonlocal memory allowance
applies. A conflicting explicit domain is still rejected. Runtime CUDA domain
specializations remain selected by native execution under their own gates;
the facade receipt does not perform that admission. These queries do not grant
new methods, endpoints, or resource capability. This is Python facade policy,
not a change to the SDK's shared-by-omission grid or to derivative admission.
Older native libraries without the optional backend-bound projection retain
the compiler grid policy.
Neither record bypasses per-system or convergence checks. `second_order_capabilities`
is distinct from first-order properties. Public `hessian`/HVP admission is the
method-, basis- and backend-specific domain listed in [Supported methods](../user/hessians.md#supported-methods).
On CUDA, canonical LDA/PBE/PBE0/B3LYP and WB97M-V RKS/UKS admit Direct or
CUDA density fitting, with or without scalar semilocal ECPs.
Per-geometry numerical gates still apply. The native CUDA Hessian uses compiler automatic
differentiation and implicit CPKS, not numerical differentiation of displaced
forces. `grid_budget_bytes` bounds the numeric grid workspace;
`max_nonlocal_pairs` is a separate per-action cap on ordered WB97M-V pairs and
may reject a fine/default grid. See the
[DFT Hessian execution contract](../developer/dft_hessian.md) for
the fixed-branch, resource and qualification scope, including the explicit
device-resident CUDA numerical contract with a linked native AOT package, explicit
resource/response/quadrature failure gates, and rejection of cutoff-unstable
DF metrics. Separated truncated CUDA metrics are differentiated on their
retained branch.
Public CUDA Hessian/HVP calls need neither CuPy nor a runtime compiler; the
`cuda-hessian` extra is retained for the separate low-level development owner.

A precision option selects an admitted numerical policy. It does not certify
observable accuracy or silently enable an unsupported method/derivative.
`TargetAccuracy` separates a requested observable tolerance from iteration
convergence; without suitable evidence, a completed calculation can remain
`unverified`. A resource estimate does not guarantee that the operating system,
driver or other processes can provide memory at execution time. Refer to the
[resource planning contract](../maintainer/resource_planning.md) for allocation
scope and exclusions.

(python-batch-values)=
## Ragged batches and prepared topology

`prepare_batch` and `batch_singlepoint` take a nonempty sequence of nonempty
systems in the single-point atom format. `charges` and `multiplicities` have one
entry per system; omitted values mean zero and one respectively. A prepared
batch fixes atom ordering/counts, charge, multiplicity and scientific model.
`execute(coordinates)` accepts one real `(natoms_i, 3)` array per prepared item,
or `None` entries to retain stored coordinates. The outer `None` keeps all
stored coordinates. Coordinates use Bohr. Shape/layout errors detected by
Python fail before native replay; native atom-count/nonfinite-coordinate
admission can produce an individual item failure.

Both `batch_singlepoint` and `PreparedBatch.execute` accept `properties`.
Omit it to use the method defaults. Pass `properties=("energy",)` to skip
force evaluation or `properties=("energy", "forces")` to request analytic
forces explicitly. The latter is required for differentiation when the
method defaults to energy only.

Outputs retain input order and each force array keeps its own `(natoms_i, 3)`
shape. No largest-system padding is introduced. `BatchResult.energies` is a
fresh float64 `(nsystems,)` array with NaN in failed slots. An individual failed
record may still contain native scalar diagnostics: inspect `succeeded` before
consuming its energy. Forces are `None` for failed or energy-only items.

CPU DFT batches default to `ks_export=True`, retaining the certified stationary
state required by force, Hessian and response consumers. Set `ks_export=False`
only for energy-only use: the same native SCF owner retains its ordinary physical
convergence and occupation-stabilization rules, but no derivative snapshot is
published and force requests are rejected. Explicit `singlepoint(...,
properties=("energy",))` CPU DFT calls select this energy-only mode automatically.
SCF convergence alone is not a certificate of an exportable canonical projector.

`PreparedBatch.hessian_vector_products(index, directions, coordinates=...)`
uses the current verified CPU KS state of one item without running SCF. It
returns the same immutable action panel as `Calculator.hessian_vector_products`.
Use the original input index and a nonempty real `(nrhs, natoms_i, 3)` direction
array. `coordinates=None` authenticates the original prepared geometry; after
moving an item, pass its exact accepted `(natoms_i, 3)` coordinates in Bohr.
The operation retains the fleet and composes the action's numerical floor with
any selected resource reservation, without replanning the primal or publishing
partial actions. It requires an exportable, accepted state and linked CPU KS
second-order sources. Missing, failed or stale state is not retried through SCF.

(python-batch-errors)=
## Batch failures and strict mode

Malformed outer lengths, property selections, closed handles and changed
prepared model identities raise before a result is published. Whole-call
native/query failures raise just as in the single-point boundary. With
`strict=False`, item failures are returned alongside successful neighbors;
`status`, `status_message`, `failure_indices` and `succeeded` describe the result.
For a native failure, `status_message` gives the generic status text and
`status_detail` holds the item's native detail when available. `status_detail`
is `None` for successful native items and when the library supplies no detail.
External correction and generated force failures after a successful native replay
keep their descriptions in `status_message`. `strict=True` calls
`raise_for_failures()` after replay, which raises `RuntimeError` if any item
failed and appends available detail in parentheses after each item's status
message. Successful neighbors may already have updated warm-start state.

Checkpoint load validates corruption before applying any seed. Exact restart
is the default; `allow_warm` and non-strict compatibility behavior are described
by `load_checkpoint`. Loaded/projected densities are proposals, not a claim of
convergence. `PreparedBatch.initialize_from` only installs compatible projected
seed densities; the caller must subsequently call `execute` to solve the target.
`projected_singlepoint` performs that target solve itself with `strict=True`,
using its explicit cold-start fallback on incompatible source seeds.

(python-batch-ownership)=
## Batch ownership and concurrency

`PreparedBatch` retains its calculator and independent native context, plan and
warm-state owners. Preparation copies native system data; callers do not retain
temporary native system handles. Result arrays/records outlive the plan.
Use `with calculator.prepare_batch(...) as batch` or call `close()` to release
resources promptly. Repeated close is safe; execution and native diagnostic
queries after close raise. Finalization is best-effort cleanup, not a substitute
for deterministic close.

A prepared batch is not concurrently re-entrant. Execution, HVP, checkpointing,
projection, warm-start controls, diagnostics and close must not race on one
plan. Use separate prepared plans for concurrent callers. Successful executions
can update warm densities. `set_warm_start_updates(False)` freezes existing
seeds; it does not make the owner thread-safe or disable warm starts.

(python-batch-backends)=
## Batch capabilities and profiling

Preparation requires contextual `supports_batch`. Property selection uses the
calculator's contextual support and rechecks scientific/derivative resource
admission when needed; changing requested outputs does not change topology or
scientific identity. Repeated force calls may rebuild response caches.
For KS forces, the native prepared owner decides admission per item. An
admitted item stays native even when a neighbor uses a qualified compatibility
consumer. A missing native capability query or missing selective execution for
a mixed batch raises before replay; it does not reroute the whole batch.
A caller-supplied resource plan must match the prepared systems/model/budget.
Shell-class and inactive-eigensolver profiling are opt-in CUDA diagnostics;
requesting an unenabled profile raises. Their collection can copy data and
synchronize, so these queries belong outside normal endpoint timing. Prepared-owner profiles may remain from an earlier successful replay when a
later call is rejected before that owner runs. Transport counters can be
cumulative. Interpret each record's status, scope and evidence/completeness
fields; query availability alone does not establish fresh execution or capability.

(python-results-values)=
## Results, diagnostic records and units

`Result` and `BatchItemResult` distinguish iteration convergence from physical
stationarity and observable accuracy. `energy_change` is in Hartree;
`density_rms` is a density-update metric; `physical_residual_rms`, when present,
is the physical commutator residual. `spin_squared`, when present, is the
dimensionless mean-field spin-squared expectation value `<S^2>` (`0.0` for
converged restricted RHF/RKS and `S_z(S_z+1) + N_beta - Tr(D_a S D_b S)` for
converged unrestricted UHF/UKS, also mirrored on `KsDiagnostic.spin_squared`).
Absence (`None`) means that diagnostic was
not supplied, not zero error. `CorrelationResult` energy components and
minimum absolute denominator are in Hartree; count fields are counts, byte
fields capacities or transfer volumes as named, and `_ms` timing fields are
milliseconds. Converged coupled-cluster results on direct single-point and prepared-batch
endpoints also expose dimensionless singles-amplitude diagnostics
(`t1_diagnostic`, `t1_norm`, optional unrestricted `t1_alpha_norm` /
`t1_beta_norm`, integer `correlated_electrons`, and structured
`CcSinglesDiagnostic` in `singles_diagnostic`); MP2/UMP2, non-converged CC
calculations, and native composite CBS component `CorrelationResult` snapshots
leave these fields `None`. Execution backend, precision and equation/operator identities
describe the selected/executed path on a successful call. Failed batch items
can instead expose prior owner diagnostics or conservative/default/empty
precision, incremental or work records. For example, an MP2/UMP2 nonconvergence
exception can precede completed result assignment while diagnostic queries still
succeed. KS/correlation records from a completed solve can also survive a later
output-buffer rejection. Item status and record evidence/completeness govern
interpretation: availability alone is not proof of a completed solve, fresh
measurement or numerical acceptance.

KS energy-component records use Hartree, iteration records retain their named
SCF residuals, and transport records describe the bound XC execution path.
Batch shell/eigensolver/DF metric records are profile or conditioning evidence,
not an extra solve. `_bytes` means bytes; `_seconds` means seconds; counts are
integer semantic events. Source field annotations and each record's docstring
are authoritative for optionality and ordering.

For CUDA KS, `Result.fock_builds` exposes the physical Fock work reported by
the native solve owner. A scalar execution uses its KS diagnostic, and a
prepared execution carries the batch item's execution-local total into any
derived Result. The precision mapping separately records
`mixed_stage_fock_builds`, `strict_stage_fock_builds` and `post_scf_fock_builds`
when the native stage census is complete. Unavailable values are `None`.
Stage counts describe the reported precision execution. A retry-aware total
can include earlier work outside that stage receipt. Iterations and physical
Fock builds are separate quantities.

Opt-in single-point `Result.dipole` is xyz in e*Bohr about the coordinate origin;
`dipole_debye` returns a detached Debye conversion. `charges` and `lowdin_charges`
are atom-ordered Mulliken and Lowdin partial charges in elementary-charge units.
`density` owns total and optional alpha-minus-beta AO density matrices and
supports point sampling and Cube export. Unrequested fields are `None`. See
[electronic properties](../user/electronic_properties.md) for the scientific,
backend and supported-domain contracts.

(python-results-ownership)=
## Result ownership

Result records expose Python scalars, tuples, NumPy arrays and diagnostic
mappings. No public result is a permission to dereference a native handle after
its owner closes. Arrays copied/published by calculation and batch endpoints
remain valid after close. Dataclass freezing only prevents rebinding fields;
treat nested arrays and mappings as shared read-only data unless an individual
operation explicitly returns an immutable snapshot or a detached copy.
Serializing/inspecting a record is not synchronization for a concurrently
executing owner. Check status before consuming batch or correction data.

(python-torch-values)=
## Torch shapes, units and derivatives

`energy` accepts a real floating-point Torch tensor of shape `(natoms, 3)` in
Bohr and matching exact integer atomic numbers. It returns a scalar tensor in
Hartree with the coordinate tensor's dtype/device. `batched_energy` accepts a
nonempty sequence of ragged `(natoms_i, 3)` tensors with a common dtype/device,
matching atomic-number sequences and per-system charges/multiplicities. It
returns `(nsystems,)` energies. Defaults are neutral singlets and a CPU RHF
STO-3G calculator if none is supplied.

Backward returns `dE/dR = -forces`, in Hartree/Bohr, multiplied by the upstream
energy cotangent. Gradients are only with respect to coordinates. Atomic
numbers, charge, multiplicity, calculator options and prepared topology are
not differentiable inputs. Differentiable backward (`create_graph=True`) and
double backward require `"hvp"` in the executing calculator's contextual
`second_order_capabilities`. The second backward uses that native analytic HVP,
including the outer loss's chain rule. Unqualified methods remain first order.
Use `torch.autograd.grad(gradient, coordinates, grad_outputs=direction)` for an
HVP, or `torch.autograd.functional.hessian(..., vectorize=False)` for a matrix.
Third derivatives, `torch.func` transforms, vectorized backward, and Torch's
`functional.hvp` double-backward trick are outside this interface's contract.

`integral_energy(coordinates, exponents, coefficients, owner)` separately binds
an experimental `IntegralHF` owner. All three inputs are FP64 tensors on one
device. Shapes, Bohr coordinates, positive exponents and signed raw coefficients
follow the [integral AD contract](../user/experimental_array_api.md#integral-ad-values-and-ownership).
It differentiates all three inputs; `derivative_order=2` enables joint double
backward, including mixed blocks. Logarithmic exponents can be composed with
ordinary Torch `exp`. A retained converged state supplies the second derivative;
no dense parameter Hessian is assembled.

(python-torch-errors)=
## Torch failure behavior

Invalid tensor types/dimensions, mismatched identities, inconsistent batch
dtype/device or noninteger identity values raise `TypeError`/`ValueError`.
Calculator admission/execution exceptions propagate. Batched forward always
uses strict batch execution, so an item failure raises and no energy tensor is
published. Unsupported derivative orders raise `RuntimeError` rather than
silently producing zero force derivatives. A supplied prepared batch must have
exactly the provided atom numbers, charges and multiplicities.

(python-torch-ownership)=
## Torch staging and lifetime

The wrapper explicitly detaches coordinates and stages them on the host;
batched forward converts them to CPU float64 before NumPy conversion, including
Torch dtypes without a NumPy representation. Single forward transfers non-CPU
coordinates to CPU before constructing atom values. This is not a zero-copy
CUDA-coordinate ABI. Energies and saved force tensors are then returned/copied
to the input tensor's dtype/device. Casting to a lower-precision Torch dtype
does not change the native method's numerical policy.

Saved detached force tensors belong to the autograd context and support its
first-order backward after forward returns. Qualified native second backward
calls the same calculator's public HVP at the saved geometry; it can perform a
fresh SCF/response solve. Configuration must remain fixed throughout the graph.
Changing the calculator model after forward raises before a second derivative
can combine the saved energy/forces with a different response model.
The integral wrapper instead retains its independently owned stationary state,
which survives closing the original owner and is released with the graph.
Saved-input version checks reject in-place input mutation. Neither wrapper
differentiates SCF iteration history. Do not mutate coordinate
inputs while forward runs. Caller-owned prepared batches remain open and keep
their warm state; the wrapper does not take ownership of closing them. Their
non-reentrancy also applies to concurrent Torch forwards.

(python-torch-backends)=
## Torch backend boundary

PyTorch is optional and imported only when this module is selected. The tensor's
device determines result placement, not the native calculator backend: a CUDA
input tensor can use a CPU calculator after host staging. A supplied calculator
must admit both energy and analytic forces for the requested context. Single and batched
forward request both explicitly, including on methods whose native default is
energy only. The wrapper does not add force capability. A supplied prepared batch owns execution
and topology admission. Native second-order admission follows the calculator;
integral second order follows the explicit owner's derivative order and backend.
A CUDA tensor alone does not authorize CUDA scientific execution.

(python-periodic-values)=
## Periodic cell, metadata and stress conventions

`Cell` represents an immutable 3-D periodic atomic system independently of
`Calculator` method identity. Direct lattice vectors `a`, `b`, and `c` are
stored as finite, nonsingular, right-handed `(3, 3)` rows in Bohr such that a
fractional row vector `u` maps to Cartesian coordinates via `u @ lattice`, and
reciprocal lattice rows satisfy `A @ B.T = 2*pi*I`. Atom positions remain
unwrapped Cartesian Bohr coordinates in input order; constructing or updating a
`Cell` never implicitly wraps or reorders atoms. `charge` is an integer and
`multiplicity` is a positive integer `2S + 1`.

`KPointSampling` records Brillouin-zone sampling in fractional coordinates of
the reciprocal lattice with strictly positive weights summing to `1.0` within
`1e-12`. `OccupationMetadata` records both the occupation scheme (`fixed`,
`fermi_dirac`, `gaussian`, `methfessel_paxton`) and the differentiated
thermodynamic objective (`internal_energy`, `mermin_free_energy`, or
`extrapolated_zero_smearing`). `StressConvention` freezes the single public
Cauchy stress convention: `sigma_ab = (1 / V) * dE / d_eps_ab` in
`Hartree/Bohr^3` under infinitesimal homogeneous strain `A' = A @ (I + eps^T)`,
so positive tensile strain increasing energy produces positive stress and
hydrostatic pressure is `P = -(1 / 3) * Tr(sigma)`. `PeriodicMetadata` binds
the executed direct lattice, volume, canonical `cell_identity`, `kpoints`,
`occupations`, `periodic_backend`, optional `stress_convention`, and optional
`energy_components` mapping decomposed periodic energy terms in Hartree, plus
the non-energy Ewald splitting parameters `ewald_alpha_es2` and
`ewald_alpha_aes2` in inverse Bohr (`Bohr^-1`; not every entry in the mapping
is an energy).

`PeriodicCapabilities` and `MethodCapabilities.periodic` report endpoint-specific
periodic admission across dimensionality, properties (`energy`, `forces`,
`stress`), backends (`cpu`, `cuda`), Gamma-only versus general k-points,
metallic occupations, and exact exchange. Finite molecular calculations leave
`Result.stress`, `Result.periodic`, `BatchItemResult.stress`, and
`BatchItemResult.periodic` unset (`None`).

(python-periodic-errors)=
## Periodic validation and fail-closed admission

Invalid types, boolean atomic numbers or counts, complex coordinates, or
non-finite, singular, or left-handed lattices raise `TypeError` or `ValueError`.
Non-Bohr lattice units raise `ValueError`. Partial periodic boundary conditions
(`pbc != (True, True, True)`) raise `NotImplementedError` rather than being
silently coerced to 3-D periodicity. `Cell` is intentionally non-iterable so it
cannot be silently unpacked as a finite atom list.

Currently, CPU and CUDA `gfn2-xtb` admit neutral 3-D Gamma-only `energy`,
analytic `forces`, and analytic Cauchy `stress` calculations through
`Calculator.singlepoint` and `PreparedBatch` (with Fermi-Dirac occupations at
300 K targeting Mermin free energy). CPU and CUDA FP64 periodic Gaussian DFT
admits curated `pbe-rks`, `r2scan-rks`, global hybrid `pbe0-rks`, screened
range-separated hybrid `hse06-rks`, spin-polarized `pbe-uks`, `r2scan-uks`,
`pbe0-uks`, and `hse06-uks`, plus compiler-imported semilocal and full-range
global-hybrid functionals (e.g., `lda-rks`/`lda-uks`, `blyp-rks`, `bp86-rks`,
`scan-rks`, `b3lyp-rks`/`b3lyp-uks`, `libxc:` automatic semilocal components),
optional periodic scalar effective core potentials (local and semilocal
nonlocal angular-momentum projectors with analytic forces and Cauchy stress),
and optional periodic lattice-summed dispersion corrections (`D3(BJ)`, `D3(0)`,
and 3-D Ewald `D4-EEQ`, e.g. `pbe-d3(bj)-rks`, `pbe-d4-rks`, `pbe-d4-uks`,
`r2scan-d4-rks`, `b3lyp-d4-rks`, `pbe0-d4-rks`). Admitted periodic DFT methods
support neutral 3-D Gamma-only and general Brillouin-zone k-point
(`KPointSampling.gamma_centered`, `KPointSampling.monkhorst_pack`, and
`KPointSampling.explicit` for semilocal functionals and screened hybrids
`hse06-rks`/`hse06-uks` with finite $G = 0$ screened exchange; uniform 3-D
meshes for global hybrids such as `pbe0-rks`/`pbe0-uks` and
`b3lyp-rks`/`b3lyp-uks` with Ewald/Madelung $G = 0$ singularity treatment)
`energy`, analytic atomic `forces`, and analytic Cauchy `stress` calculations
through `Calculator.singlepoint(..., kpoints=..., occupations=...)`, supporting
both fixed occupations (targeting internal energy) and metallic smearing
(`OccupationMetadata.fermi_dirac`, `OccupationMetadata.gaussian`, and
`OccupationMetadata.methfessel_paxton` targeting the variational Mermin free
energy, including odd-electron and fixed-spin magnetic metallic unit cells),
using Ewald-split one-electron operators (with periodic ECP residuals when
present), bounded range-separated periodic Gaussian density fitting (Coulomb,
full-range exact exchange, and screened short-range $\operatorname{erfc}(\omega r)/r$
exact exchange), and periodic Becke unit-cell quadrature over the shared
compiler-owned CPU and CUDA XC evaluators. `Calculator.converge_periodic_state`
converges an immutable reusable `PeriodicState` handle supporting repeated
non-SCF `band_structure` evaluation (along `KPointSampling.band_path` or
explicit k-point lists, with Mulliken atom projections and spin-resolved
`eigenvalues_alpha_eh` / `eigenvalues_beta_eh` for UKS states) and
`density_of_states` evaluation (total DOS, analytic integrated DOS, and
atom-projected PDOS with Gaussian or Lorentzian broadening on the SCF or a
denser non-SCF k-mesh) across CPU and CUDA for all admitted periodic DFT
methods. Fixed-cell periodic atomic relaxation
(`generativeqc.geometry.optimize_geometry` accepting `Cell`) and variable-cell
enthalpy optimization (`generativeqc.geometry.optimize_cell` with
`CellOptimizationOptions` and `CellOptimizationResult`) compose directly on top
of analytic periodic forces and Cauchy stress across CPU and CUDA for admitted
periodic methods. Fixed-cell periodic atomic Hessian-vector products via
centered differences of native analytic periodic forces
(`Calculator.hessian_vector_product`, unprojected), Γ-point and supercell force
constants (`Calculator.hessian`, applying default symmetrization and
translational ASR projection, and `Calculator.periodic_force_constants`, where
raw or projected force constants can be selected explicitly), Wigner-Seitz
minimum-image dynamical matrices `D(q)`, phonon dispersion
(`Calculator.periodic_phonons`), phonon DOS, and harmonic vibrational
thermodynamics are admitted on CPU and CUDA for periodic methods with analytic
forces. Periodic Coupled-Perturbed Kohn-Sham (CPKS / Sternheimer) atomic
Hessian-vector products (`PeriodicState.cpks_hvp` and
`Calculator.periodic_cpks_hvp`, returning `PeriodicCpksHvpResult` via analytic
matrix-free Sternheimer orbital/density response without displaced SCF re-solves
plus fixed-density directional contractions) and $\Gamma$-point DFPT
(`q = (0, 0, 0)`) are admitted from converged closed-shell fixed-occupation
periodic RKS CPU and CUDA SCF states (including hybrids, ECPs, and D3/D4
dispersion). Nonzero-$\mathbf{q}$ primitive-cell DFPT (`PeriodicState.dfpt_qpoint`,
`PeriodicState.dfpt_dynamical_matrix`, `PeriodicState.dfpt_phonons`,
`Calculator.periodic_dfpt_dynamical_matrix`, and
`Calculator.periodic_dfpt_phonons`, returning `PeriodicDfptQPointResult` /
`PeriodicPhononResult` directly on the primitive unit cell without supercell
expansion) currently requires all-electron semilocal periodic RKS without
dispersion (hybrids, ECPs, and dispersion-corrected methods fail closed with
`NotImplementedError`). Both periodic CPKS HVP and primitive-cell DFPT execute
linearized Coulomb ($J$) and periodic $f_{\text{xc}}$ kernel applications on
CUDA when invoked from a CUDA `PeriodicState` (reporting
`periodic_backend="cuda"`) and on CPU when invoked from a CPU `PeriodicState`
(reporting `periodic_backend="cpu"`). Nonzero-$\mathbf{q}$ primitive-cell
DFPT includes analytic moving-grid and Becke partition-weight nuclear
derivatives alongside analytic one-electron and RS-GDF skeleton derivatives.
Under `device="cuda"`, periodic Gaussian DFT executes SCF Fock builds, DIIS,
eigensolves, XC integration/derivatives, periodic D3(BJ)/D3(0)/D4-EEQ
dispersion, ion-ion Ewald force/stress derivatives, and linearized CPKS/DFPT
kernel contractions on CUDA while one-electron, RS-GDF, and ECP integral setup
and non-Ewald/non-XC nuclear/strain derivative assembly execute on the CPU host. Periodic DFT `PreparedBatch`, charged cells, spin-polarized
(`multiplicity > 1`) cells on RKS methods, unsmeared odd-electron cells on RKS
methods, non-uniform k-point meshes for full-range global hybrids, nonlocal
VV10 correlation, composite 3c/gCP dispersion profiles, double-hybrid PT2,
unadmitted range-separated hybrids (`cam-b3lyp`, `wb97m-v`), mixed
periodic/molecular batches, and non-admitted endpoints
(`singlepoint_components`, `check_stability`, and
`PrecisionCalculator`) raise `NotImplementedError` before native allocation or
SCF work begins. Explicit `ResourceBudget` planning (`Calculator.estimate_resources`)
accepts periodic `Cell` inputs (with optional `kpoints` and `occupations`) on
admitted CPU and CUDA periodic methods and returns a `ResourcePlan` whose
`status` is `"infeasible"` (without raising) when the requested host, device,
or density-fitting budget is exceeded; budgeted `Calculator.singlepoint` invokes
`plan.require_feasible()` and raises `MemoryError` before native periodic
allocation when the plan is infeasible.

(python-periodic-ownership)=
## Periodic record ownership and cache identity

`Cell`, `KPointSampling`, `OccupationMetadata`, `StressConvention`,
`PeriodicCapabilities`, `PeriodicMetadata`, `BandStructureResult`, and
`DensityOfStatesResult` are frozen records whose array
accessors (`positions`, `lattice_matrix`, `reciprocal_lattice`) and
`to_payload()` methods return fresh detached copies. `PeriodicState` retains
an isolated converged native SCF handle (use as a context manager or call
`close()`) and exposes read-only non-SCF `band_structure`, `density_of_states`,
`cpks_hvp`, `dfpt_qpoint`, `dfpt_dynamical_matrix`, and `dfpt_phonons` queries
tagged with `state_identity` without mutating the converged SCF state. `Cell.identity` tracks
scientific equality (geometry, lattice, PBC, charge, spin), while
`Cell.prepared_identity` also includes monotonic `geometry_generation` and
`cell_generation` counters updated by `with_positions` and `with_lattice`.
