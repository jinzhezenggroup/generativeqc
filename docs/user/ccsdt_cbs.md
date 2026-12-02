# MP2-assisted CCSD(T)/CBS energy and forces

`CCSDTCBSCalculator` composes native HF, MP2 and CCSD(T) calculations. It uses
two larger bases for MP2 extrapolation and one smaller basis for the
CCSD(T)−MP2 correction. It does **not** run CCSD(T) in both larger bases, or
use a reference package or finite differences as a production force backend.
The selected native extrapolation plan also owns final energy and force
composition (`generativeqc_cbs_compose_v1`). It publishes the total and all
three contributions together; Python does not reconstruct the composite when
native composition is unavailable or refuses a result.

## Run the workflow

Supply checked local [canonical basis records](external_basis.md), with explicit
cardinal numbers from one consistent family. For example, TZ/QZ MP2 plus a DZ
correction:

```python
from generativeqc import CBSBasis, CCSDTCBSCalculator, load_basis

workflow = CCSDTCBSCalculator(
    (CBSBasis(load_basis("cc-pvtz.json"), 3),
     CBSBasis(load_basis("cc-pvqz.json"), 4)),
    correction_basis=load_basis("cc-pvdz.json"),
    device="cuda",
    calculator_options={"correlation_memory_budget_bytes": 2 << 30},
)
result = workflow.singlepoint(
    [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.4))],
    properties=("energy", "forces"),
)
print(result.energy, result.forces)
print(result.hf_energy, result.mp2_correlation_energy, result.delta_ccsdt_energy)
for component in result.components:
    print(component.roles, component.elapsed_seconds, component.result.correlation)
```

The example presupposes that those local records exist and their native
operator/derivative domains are admitted; names do not download basis data or
promise an executable GPU domain. Use `import_bse` for an explicit local BSE
conversion. The bundled named-basis subset is not a complete CBS basis library.
If `correction_basis` is omitted, the lower MP2 basis is also the correction
basis and its MP2 result is reused. The same reuse applies when the explicitly
supplied correction record has either MP2 basis's full identity.

Set `properties=("energy",)` to omit all analytic forces. The default requests
both energy and forces. Ionic charge is passed identically to every component;
singlets use RHF/MP2/CCSD(T), while higher multiplicities select
UHF/UMP2/UCCSD(T). See the open-shell limits below before requesting radicals
or high-spin ions.

## Open-shell energy and forces

Set `multiplicity` to the spin multiplicity (`2S + 1`). The default includes
analytic forces; energy-only execution remains available. A hydrogen doublet can use:

```python
workflow = CCSDTCBSCalculator(
    (CBSBasis("sto-3g", 2), CBSBasis("def2-svp", 3)),
    device="cpu",
)
result = workflow.singlepoint(
    [("H", (0.0, 0.0, 0.0))], multiplicity=2, properties=("energy",)
)
```

This small named-basis pair demonstrates the API, **not** a systematic CBS
sequence. Use a consistent basis family and suitable cardinals for scientific
extrapolation. Charge and multiplicity are validated and passed unchanged to
every basis group; `basis_metadata` records them and the selected
`spin_reference`. A singlet still selects the restricted model; multiplicity
alone does not request a broken-symmetry open-shell singlet.

Open-shell CBS supports conventional or explicitly fitted,
real-FP64 energy and analytic-force endpoints on CPU/CUDA. Explicit CBS
auxiliary bases on CPU currently admit correlation-fitted UHF/UMP2/UCCSD(T)
with a conventional UHF reference only; restricted fits and fitted HF references
remain outside that CPU path. CUDA retains its existing fitted modes. The
correction basis inherits native UCCSD(T)'s s/p/d, numeric memory and scalar-work
admission, without a fixed AO-count cutoff.
The finite work policy and explicit override are documented under
[correlated resource controls](correlated_methods.md#control-cost-memory-and-convergence).
The larger UMP2 bases retain their own native limits. Scalar ECPs follow the
Hamiltonian contract below; frozen core is not substituted or silently
downgraded. Unsupported native initial-guess
or screening controls also remain errors.

## Scalar ECP references

Orbital `BasisSet` snapshots may contain supported scalar semilocal Gaussian
ECPs on CPU/CUDA, for restricted singlets and unrestricted higher multiplicities.
The removed core sets valence occupations and ionic charges; nuclear repulsion
uses those same charges. The local/nonlocal residual enters the reference
Hamiltonian and every correlated one-electron response exactly once. First
forces include basis-center and ECP-center motion, orbital response and Pulay
terms; they are analytic, not production numerical differences.

Every atom must have identical core counts and scalar potential parameters in
the low, high and correction orbital bases. Mixing all-electron and ECP records,
different removed cores or different potentials raises `ValueError` before any
native endpoint starts. JSON formatting and unused element records do not change
this comparison. `basis_metadata["ecp_core_electrons"]` records the per-atom
removed core. All **remaining valence electrons** are correlated: the ECP core
is not an additional frozen-core approximation.

Explicit CUDA auxiliary bases retain the same correlation-only/full-DF policy;
they approximate the electron interaction, never the ECP operator. The checked
two-grid ECP convergence gate, angular limits and conservative numeric-workspace
reservation remain mandatory. An unsupported potential, unconverged reference,
response failure or resource refusal returns no partial composite. Standalone
HF/DF and other method-specific ECP admission is not enlarged by this workflow.
See [scalar ECP conventions and qualification](ecp.md).

The independent correlation qualification uses the physical LANL2DZ Na potential
with compact test-only Na/H valence bases, including nonzero unrestricted triples,
charged singlets and empty-beta triplets. These records qualify implementation,
not a systematic CBS family or arbitrary heavy-element accuracy. Supply a
consistent ECP/basis family and scientifically meaningful cardinals yourself.

Native unrestricted owners retain strict stopping ceilings even under
`policy="standard"` or `"fast"`; they do not admit the restricted relaxed
convergence transport. Explicit tighter tolerances are preserved.
`convergence` records `selected="strict_fp64"` and
`reason="unrestricted_strict_convergence"` for this path rather than claiming
relaxed native execution.

The model is `UHF(limit) + UMP2-correlation(limit) + [UCCSD(T)-UMP2](small)`,
with the same geometry-independent weights as the restricted workflow.
Each basis group shares one converged physical UHF reference and selected
interaction owner. Fitted correlation retains a conventional reference by
default; `hf_reference="df"` selects fitted UHF J/K as well. Integral, metric,
orbital and CC responses match that choice. See the explicit CUDA hybrid and
dense fitted-resource contract in [unrestricted CC](unrestricted_cc.md).
The correction-basis UMP2 phase finishes before the CC
workspace is allocated; it currently performs its own bounded transformation
rather than borrowing restricted CC MO blocks. All requested components must
succeed before any group or complete `CBSResult` is published.

<a id="fast-convergence"></a>

## Convergence profiles

`CCSDTCBSCalculator` defaults to `policy="standard"`: budget-scaled SCF,
CCSD, Lambda and orbital-response convergence. `policy="tight"` retains the
original strict CBS stopping limits. `policy="fp64"` uses those same strict
limits with all-FP64 preconvergence. Tight is a CBS-only preset; the HF/DFT
`PrecisionCalculator` profiles are unchanged.

`policy="fast"` remains a compatibility name for Standard's default allowance.
It is not an additional faster tier. Existing
`PrecisionPolicy("fast", budget=TargetErrorBudget(...))` calls retain their
custom allowance. Explicit target audits and other precision presets are not
implemented for CBS. To recover the old Standard convergence, select `tight`;
to recover its original FP64 schedule as well, select `fp64`.

The independent `preconvergence` option selects bounded auxiliary FP32 warmup
for CUDA DF-CCSD and Lambda. Final CCSD/Lambda solves and independent checks,
triples and analytic force response use FP64. The selected Hamiltonian, basis
groups and complete analytic-force work are preserved. Budget-scaled stopping
applies to conventional CPU/CUDA CBS and both CUDA DF reference models;
CPU and conventional CCSD keep FP64 arithmetic.
Unrestricted CBS also retains its strict FP64 owner, including explicit mixed
preconvergence requests: result metadata records the request separately from
`preconvergence_selection="fp64"`; it never invokes the restricted mixed owner.

| Request | Final convergence | Auxiliary preconvergence |
| --- | --- | --- |
| `policy="standard", preconvergence="mixed"` | Budget-scaled | Bounded mixed request |
| `policy="standard", preconvergence="fp64"` | Budget-scaled | FP64 |
| `policy="tight", preconvergence="mixed"` | Strict | Bounded mixed request |
| `policy="tight", preconvergence="fp64"` | Strict | FP64 |

`preconvergence="auto"` is the default. Admitted Standard/Fast CUDA DF calls
request mixed warmup. Tight fitted CUDA energy+force owners request it with at
least 9 occupied and 48 virtual orbitals; energy-only Tight calls use the
existing CCSD domain of at least 9 occupied and 128 virtual orbitals. Smaller
Tight endpoints retain FP64 because conversion and a fresh strict iteration
can offset the savings. An explicit mixed request bypasses these shape gates,
but never the resource/provider checks or final numerical requirements.

Older libraries without the independent execution capability retain their
legacy schedule for `auto` and report
`preconvergence_fallback="native_execution_transport_unavailable"`. Explicit
`mixed` or `fp64` selections on fitted Standard/Tight/Fast require that
capability. Mixed selection requires auxiliary bases. `policy="fp64"` rejects
an explicit mixed request. Libraries without correlated convergence transport
reject budget-scaled Standard/Fast before execution; they cannot silently
substitute a different stopping policy. DF budget-scaled calls also require
native precision telemetry.

```python
workflow = CCSDTCBSCalculator(
    (CBSBasis(load_basis("cc-pvdz.json"), 2),
     CBSBasis(load_basis("cc-pvtz.json"), 3)),
    auxiliary_bases=(load_basis("cc-pvdz-jkfit.json"),
                     load_basis("cc-pvtz-jkfit.json")),
    hf_reference="df",
    device="cuda",
    calculator_options={"correlation_memory_budget_bytes": 32 << 30},
)
result = workflow.singlepoint(atoms)
print(result.convergence)
```

For strict convergence, add `policy="tight"`. For a custom smaller allowance,
import `PrecisionPolicy` and `TargetErrorBudget` and pass
`policy=PrecisionPolicy("fast", budget=TargetErrorBudget(5e-6, 5e-5, 1.5e-5))`.

The default composite allowance is `1e-5 Eh` energy, `1e-4 Eh/Bohr` maximum
force error and `3e-5 Eh/Bohr` RMS force error. Explicit allowances take
precedence, and an omitted RMS stays omitted. The native planner combines the
coefficients of reused MP2 components, then divides each allowance by the L1
norm of the resulting coefficients. This accounts for extrapolation
amplification without assuming cancellation. For default DZ/TZ extrapolation
with a DZ correction that sum is approximately `4.196866`.

Python CBS planning queries
{ref}`generativeqc_cbs_solver_policy_query_v1 <native-c-generativeqc-cbs-solver-policy-query-v1>`,
which allocates the budget using the native correlated stopping policy, merges
explicit caller controls, and returns the configured restricted and unrestricted
solver tolerances, effective limits and default iteration counts. The earlier
{ref}`generativeqc_cbs_convergence_query_v1 <native-c-generativeqc-cbs-convergence-query-v1>`
remains the standalone allocation query. Standalone `Calculator` validates CC ceilings using
`generativeqc_correlation_convergence_query_v1` on its selected library before
creating a context. Planning also requires an installed native runtime: it uses
the normal native loader and never computes stopping limits in Python. A library
without this query must be rebuilt or updated; a refused query or malformed
receipt is an error rather than permission to rediscover another library. This does not replace the
separate native convergence-transport capability required for actual execution.

The component allowance selects a scale `s`: the minimum of one and its
energy/max-force/RMS ratios to `1e-5`, `1e-4`, `3e-5`, respectively (omit the RMS
ratio when unspecified). The following ceilings apply:

| Control | Standard ceiling | Tight default |
| --- | ---: | ---: |
| Reference SCF energy change | `max(1e-11, s * 1e-8)` | `1e-12` |
| Reference SCF density change | `1e-11` | `1e-11` |
| CCSD energy change | `1e-8` | `1e-12` |
| CCSD residual maximum | `min(1e-7, max(1e-9, s * 1e-6))` | `1e-10` |
| Lambda residual | `max(1e-9, s * 1e-7)` | `1e-9` |
| Response absolute solve tolerance | `max(1e-12, s * 1e-8)` | `1e-12` |
| Independent CC orbital residual | `max(1e-10, s * 1e-7)` | `1e-10` |
| Complete CC orbital stationarity | `max(1e-8, s * 1e-6)` | `1e-8` |

Explicit tighter SCF/CC values in `calculator_options` take precedence. Below
`s=1e-3`, budget-scaled policies retain strict convergence and report
`component_budget_requires_strict`. Tight CBS energy/residual defaults
(`1e-12`/`1e-10`) are tighter than standalone
`Calculator(method="ccsd(t)")` defaults (`1e-11`/`1e-9`), which are unchanged.
All CBS profiles cap the SCF density tolerance at `1e-11` to preserve the
physical reference export contract, including at stretched geometries.
Use `result.convergence["limits"]` for effective controls. With default
DZ/TZ weights, Standard's `s` is about `0.238273`; the independent `1e-7`
CCSD residual cap is tighter than its budget-scaled value of about `2.38e-7`.
The same cap applies to Fast, including custom allowances. Stabilized energy
alone does not ensure a sufficiently small physical residual.

Stopping thresholds do not estimate the accuracy of CCSD(T) or of the CBS
approximation. The energy-change threshold controls CCSD iteration; the
conventional `(T)` correction is noniterative. Tightening it cannot remove
basis, fitting or correlation-model errors. Force calculations additionally
require converged Lambda and orbital response. The allowance-to-tolerance
mapping is empirical, not a per-call observable certificate or a mathematical
error bound. No duplicate strict endpoint is run to estimate the error.
Validate representative molecules against Tight or an independent reference
when choosing an allowance, especially for sensitive relative energies or
numerical derivatives. Static energy/force qualification does not establish
frequency accuracy, force continuity or long-time energy conservation.

RHF convergence does not guarantee the lowest or a stable electronic state.
Different initial guesses can reach different stationary branches, especially
at stretched bonds. Compare numerical tolerances on the same branch and check
reference stability separately; tighter CCSD convergence cannot resolve a
different HF state. The [retained qualification](../../benchmarks/results/cbs-routine-standard-20261025/README.md)
includes an independently matched stretched-N2 branch and its original
default-reference mismatch.

Conventional CUDA correlated references use scale-normalized DIIS, including
scalar-ECP references. This preserves useful small-residual history without
relaxing energy, density or physical-stationarity gates. Cold restricted
references also bound initial charge sloshing: during at most 32 iterations, an
undamped density proposal with RMS change above `0.1` is half-mixed with the
current density and its DIIS history is retired. Acceptance and reported density
changes always use the undamped proposal; warm references keep their existing
schedule. A rejected reference reports its SCF status, stopping reason, iteration
count, energy change, density change and last evaluated physical commutator RMS;
no correlated result is published. The final exported canonical reference is
checked independently.

Conventional CCSD(T) analytic forces right-precondition the physical orbital
response with the diagonal of the independently checked positive-definite
physical Hessian. Acceptance still requires the original unpreconditioned
residual and a separate dense-action residual check. A failed solve reports
its stopping reason, iterations, restarts, true residual and requested
tolerance; it does not publish partial forces or a partial CBS composite.

To isolate scheduling from stopping policy, compare the four combinations
above at the same geometry, basis, resource budget and endpoint. FP64 final
arithmetic checks the selected limits; it does not restore Tight convergence.
An allowance is a ceiling rather than a target error: an easy case can agree
much more closely. Correlated reference controls should not be replaced by
HF/DFT thresholds without validating the complete E+F endpoint.

Fresh physical residual replays gate publication using the selected limits.
Reference canonical-frame checks, denominator/gap safeguards, nonfinite
rejection, iteration limits and resource checks remain active. The SCF density
ceiling preserves the post-HF canonical-reference contract. Integral screening
is unchanged. DF-CCSD warmup switches to FP64 at a residual of at least 100 times
the selected CC residual ceiling, or after at most 24 warmup evaluations, and
clears mixed DIIS history. Resource/provider refusal retains the bounded FP64
path; numerical failures remain visible. Lambda uses at most 16 FP32 warmup
iterations with a `1e-6` handoff tolerance, then starts a fresh FP64 GMRES solve
with empty Krylov history. Its independent transpose audit and parameter/factor
derivatives remain FP64. The auxiliary batch retains the ordinary Q32 ceiling;
memory admission may reduce it.

`result.convergence` records the requested policy, selected route, composite
and component allowances, coefficient sum, effective limits and preconvergence.
Budget-scaled Standard/Fast reports `selected="relaxed"`; strict convergence
with mixed warmup reports `"strict"`, and strict FP64 execution reports
`"strict_fp64"`. These values describe execution, not an accuracy audit.
`preconvergence_selection` records the native request after shape admission,
before possible resource refusal. `arithmetic_request` records that request;
`arithmetic` reports `"mixed"` only when CCSD or Lambda FP32 GEMMs actually
executed, otherwise `"fp64"`. `lambda_arithmetic_request` and
`lambda_arithmetic` record Lambda separately; energy-only calls report
`"not_requested"`.

Component `cc_performance` records admission/refusal, evaluations or iterations,
GEMMs and casts. DF force endpoints also expose Lambda, source-response and
orbital phase times, actual auxiliary batch and numeric/device capacities.
Lambda action counts exclude its separate independent audit. Capacities are
not measured peak VRAM. Unavailable telemetry is `None`, distinct from measured
zero. Native diagnostics retain measured residuals and iteration counts.
Private correlated-budget transport rejects prepared batches and legacy RI-MP2.

## Correlation-only DF-CBS on CUDA

Supply `auxiliary_bases=(low_fit, high_fit)` to select **DF-MP2 correlation**
extrapolation and a **DF-CCSD(T)−DF-MP2** correction. The reference is still
conventional exact RHF in every orbital basis; this is not a DF-HF composite.
When the CUDA reference uses nonresident direct integrals, preliminary FP64
iterations use Schwarz and density-weighted J/K screening. The same plan then
clears its operator-dependent DIIS history and reconverges with unscreened FP64
integrals before publishing the reference. Final convergence and physical-frame
checks are unchanged; this does not introduce a screened reference into the
correlation energy or analytic forces. Resident-integral routes retain their
existing execution policy.

For a distinct correction orbital basis, also supply
`correction_auxiliary_basis`. For example, with checked local records:

```python
workflow = CCSDTCBSCalculator(
    (CBSBasis(load_basis("cc-pvdz.json"), 2),
     CBSBasis(load_basis("cc-pvtz.json"), 3)),
    auxiliary_bases=(load_basis("cc-pvdz-ri.json"),
                     load_basis("cc-pvtz-ri.json")),
    device="cuda",
    calculator_options={"correlation_memory_budget_bytes": 2 << 30},
)
result = workflow.singlepoint(atoms, properties=("energy", "forces"))
```

The lower basis is the default correction basis, so this example executes two
native groups, not six standalone calculations. Each group owns one converged
RHF reference. The correction group retains one original whitened DF source,
metric and MO frame through both correlation consumers. Its MP2 companion
does not repeat SCF, three-center integrals, metric factorization or MO source
construction, and does not solve CC or Lambda. HF forces use the same stationary
reference. Method-specific orbital response solves remain separate.

Equal orbital basis identities must share the same auxiliary identity. These
identities are snapshots, not mutable file names. Different orbital bases do
not share orbitals or integral factors. Native DF source, metric-rank,
derivative, convergence and budget checks still apply. Analytic forces include
auxiliary-center and metric derivatives as well as the exact RHF response.
This correlation source/nuclear sink admits orbital shells through f and
auxiliary shells through g, including spherical fitting bases used with TZ.
This scoped admission does not widen generic CUDA DF exports or orbital g.
There is no inherited conventional 12/56-AO force cutoff on this DF owner, but
this is not an unlimited-size admission promise: the source retains
`O(nAO² naux)` values and MP2's generated energy/response scratch is
`O(nocc² nvir²)`. A representative QM7 molecule needs actual basis/auxiliary
counts and endpoint qualification; atom count alone does not establish fit.

Standalone same-reference DF-MP2 is selected with
`Calculator(method="mp2", density_fitting="correlation_cuda", device="cuda",
auxiliary_basis=..., correlation_memory_budget_bytes=2 << 30)` and an explicit
`singlepoint(..., properties=("energy", "forces"))` request. This DF owner
requires a positive explicit correlation budget; standalone DF-MP2 defaults
to energy-only. The older `density_fitting="cuda"` RI-MP2 selector
keeps its DF-HF reference and energy-only CUDA contract; it is not silently
reinterpreted. Correlation-only DF-MP2 currently supports single-point/groups,
not prepared batches or CPU fallback.

## Full DF-HF/RI-JK CBS on CUDA

Add `hf_reference="df"` to the workflow with explicit `auxiliary_bases` to
use a stationary RI-JK reference throughout, not merely a DF initial guess.
The same RI operator supplies the orbital-response actions and final residual;
analytic forces include the three-center, auxiliary-metric, nuclear-center,
orbital and Pulay derivatives. No four-center RHF audit is substituted into
this different Hamiltonian. Allocation failures do not silently change it.

Each supplied auxiliary record currently serves **both JK and correlation**.
Choose and validate a fitting basis suitable for both purposes; using an
MP2-RI basis for HF is a separate fitting approximation, not automatically
equivalent to a JK-fit basis. Separate JK-fit and correlation-fit records
within one orbital-basis group are not yet supported. The old default
`hf_reference="exact"` preserves the correlation-only model and its results.
The returned `basis_metadata["hf_reference"]` distinguishes the models.

The native SCF RI-JK plan, its metric and factors stay alive through all
same-basis HF/MP2/CCSD(T) companion responses. Correlation retains its own
MO-source owner shared by the correlation consumers. Its construction does
not yet borrow SCF's AO factors; this is not a claim of a single factor build
across SCF and correlation. Different orbital-basis groups remain sequential.

Standalone full-DF analytic E+F uses
`Calculator(method="mp2", density_fitting="full_cuda", device="cuda",
auxiliary_basis=..., correlation_memory_budget_bytes=2 << 30)`;
`method="df-ccsd(t)"` accepts the same selector. This is distinct from legacy
`density_fitting="cuda"` RI-MP2. Full DF currently supports restricted and
unrestricted single points and same-basis groups, not prepared batches or CPU fallback.
The unrestricted UMP2/UCCSD owners also admit an explicitly requested native
CPU-reference context with these fitting selectors; results report
`cpu_reference`. This separate reference domain never substitutes CPU work for
a requested CUDA context. The restricted full-DF owners remain CUDA-only.
The restricted full-DF closure admits orbital shells through **g (`l=4`)** and
complete fitting bases through **h (`l=5`)**, for both energies and first
analytic nuclear derivatives. This includes unmodified heavy-atom
aug-cc-pVQZ/aug-cc-pVQZ-JKFIT records; shells are never truncated. Select
`hf_reference="df"` for CBS, or `density_fitting="full_cuda"` for standalone
MP2/DF-CCSD(T), with FP64 and an explicit complete correlation budget.
The bounded generated polynomial consumer owns the higher classes; optional
f/f/g Hermite storage and shell-specialized response schedules are not assumed
to cover g orbitals or h auxiliaries. Their resource/domain refusal retains
the complete generic source and weighted nuclear sink.

Native unrestricted CUDA DF Fock plans and resident single/bucket UHF execution
reject orbital g before one-electron or fitting-source preparation. This consumer
gate does not narrow the shared integral source used by qualified restricted full DF.

This does **not** admit conventional four-center orbital-g CUDA HF/correlation,
DFT orbital g, or higher derivatives. Heavy-atom aug-cc-pV5Z additionally needs
orbital h and auxiliary i (`l=6`), which remain explicit errors. QZ support is
not Q/5 qualification. Inspect `basis_capability_report` for the actual route
before planning a larger basis. The independent allocated regression gates in
`tests/python/test_full_df_cbs_native.py` cover complete augmented-QZ component
energies/forces and two-step reconverged finite differences, plus T/Q CBS
composition with separate DZ and TZ corrections. Retain the component values,
actual extrapolation weights, basis identities and root/resource diagnostics;
a CBS result is not a certified estimate of basis incompleteness.

Optional heavy-atom Q/5 anchors require a separate staged extension:

1. Extend the shared compiler algebra and native packing to orbital h/auxiliary
   i, including all S/T/V, three-center and metric values, spherical transforms
   and their first nuclear derivatives. Independently check the new raw blocks
   and raised-moment bounds before admitting a molecular route.
2. Qualify complete full-DF RHF/MP2 E/F with reconverged same-root references,
   two finite-difference steps, metric-rank diagnostics and bounded resource
   refusal, using the unmodified 5Z basis and fitting records.
3. Separately qualify CCSD(T), Lambda/orbital response and weighted force sinks,
   then Q/5 CBS composition with retained absolute components and actual weights.
   Record complete endpoint time, sampled device memory and semantic work;
   retain explicit h/i rejection until these gates pass.

Unrestricted fitted components admit orbital shells through f and auxiliary
shells through g for both values and analytic response, including unmodified
Na def2-universal-JKFIT and B cc-pVTZ-JKFIT auxiliaries. See the
[unrestricted fitting contract](unrestricted_cc.md) for diagnostic value-policy
restrictions and the retained bounded coordinate-derivative staging.

The positive `correlation_memory_budget_bytes` bounds complete numeric
capacity, including simultaneous host/device owners and a conservative retained
RI-JK allowance. It is not a measured GPU-memory peak. A budget refusal does
not authorize switching to exact RHF, omitting Lambda/response, or publishing
energy-only work as complete E+F. Choose an explicit allowance appropriate to
both the endpoint and available device memory.

(python-cbs-values)=
## Scientific model and values

For cardinals $X<Y$ and small basis $S$, the model is

```{math}
E = E_{\mathrm{HF}}^{\mathrm{limit}}
  + E_{\mathrm{corr,MP2}}^{\mathrm{limit}}
  + E_{\mathrm{CCSD(T)}}^S-E_{\mathrm{MP2}}^S.
```

MP2 **correlation** energy, not total MP2 energy, uses
$E_{\mathrm{corr}}(X)=E_{\mathrm{corr}}^{\mathrm{limit}}+A X^{-p}$.
The default is $p=3$. Its low/high weights are

```{math}
(w_X,w_Y)=\left(-\frac{X^p}{Y^p-X^p},\frac{Y^p}{Y^p-X^p}\right).
```

HF is handled separately. The default `hf_extrapolation="exponential"` uses
$E_{\mathrm{HF}}(X)=E_{\mathrm{HF}}^{\mathrm{limit}}+B e^{-\alpha X}$,
with fixed `hf_exponent=1.63`. Writing $r=e^{-\alpha(Y-X)}$, its weights are
$(-r/(1-r),1/(1-r))$. `hf_extrapolation="highest"` instead uses HF in basis
$Y$, with weights $(0,1)$; it is explicitly a highest-basis approximation,
not an independently extrapolated HF limit. `correlation_exponent` and
`hf_exponent` are caller-selected model inputs, not geometry-fitted parameters.
These are conventional extrapolation forms, not universal error guarantees;
see Helgaker et al., *J. Chem. Phys.* **106**, 9639 (1997), and the
[Psi4 CBS scheme definitions](https://psicode.org/psi4manual/master/cbs.html).

Every component uses the same geometry, charge, spin and all-electron or matching
scalar-ECP Hamiltonian, with the full remaining occupied space correlated. The default uses
exact correlation integrals; explicit auxiliaries select correlation DF, while
`hf_reference` selects exact or RI-JK reference response. Final physical checks
and response use FP64; the [preconvergence policy](#convergence-profiles) can
select bounded FP32 DF-CCSD/Lambda warmup independently of stopping limits.
Additional frozen-core variants are not admitted. Open-shell energies use the
unrestricted model and limits described above. Cardinals must be increasing integers, the larger
bases must have distinct identities, and all bases must have the same AO
representation. Cardinal numbers are explicit declarations; an arbitrary
record is not certified as a systematic CBS family merely by labeling it TZ.

Because the weights are geometry independent, the analytic force is

```{math}
\mathbf F=\mathbf F_{\mathrm{HF}}^{\mathrm{limit}}
  +\sum_{K=X,Y}w_K(\mathbf F_{\mathrm{MP2}}^K-\mathbf F_{\mathrm{HF}}^K)
  +\mathbf F_{\mathrm{CCSD(T)}}^S-\mathbf F_{\mathrm{MP2}}^S.
```

Do not use extrapolated energy with only the larger MP2 force. Do not refit
exponents at each geometry without their derivatives. Same-basis components
execute as one native group: MP2 supplies an HF companion, and CCSD(T) supplies
MP2 and, when needed, HF companions. Each group shares its converged canonical
RHF or UHF reference and orbitals. In the conventional model they also share the exact
AO interaction owner. In the restricted model, the correction-basis
MP2 energy and initial force adjoint also borrow the already transformed CC
OVOV block. Its remaining orbital-RHS, relaxed-weight and response-operator
reads borrow a complete six-block CC ERI symmetry cover when admitted, rather
than repeating AO-to-MO transformations. Equal method/basis identities still
contribute only once per call.

The other conventional CUDA MP2 E+F groups can build the same six-block symmetry cover once
from their own exact device-readable RHF source. This optional cache is admitted
only when it uses at most one quarter of the remaining correlation phase budget,
its construction fits, and the full force consumer fits alongside it. Otherwise
the existing bounded force path reconstructs tiles. Only memory failures trigger
that fallback; numerical errors propagate. Cache production runs on CUDA, but
its returned MO blocks and some response orchestration retain host storage.

Coordinates use Bohr, energy Hartree, and force Hartree/Bohr with shape
`(natoms, 3)` and sign `force = -gradient`. `CBSResult` exposes the three energy
and force contributions, fixed weights, actual completed native components,
basis identities/cardinals, native `execution_groups` and endpoint timing. Each component records its
combined coefficient and native diagnostics; the weighted total components
equal the composite. All force fields are `None` for energy-only calls.
Component timings identify their containing group and are **not additive**;
use `execution_groups` for non-overlapping group times. Companion convergence
fields describe the completed group, not an additional standalone method solve.
Convergence of every component is necessary but does not certify CBS model
accuracy. No basis-error certificate is manufactured from SCF convergence.

(python-cbs-errors)=
## Errors and publication

Malformed cardinals, representations, extrapolation parameters, occupations,
properties and unsupported calculator options fail with validation errors.
Unsupported Hamiltonians/spin domains fail explicitly. Local basis reads retain
their filesystem/checksum errors. Native method, basis, derivative, memory,
stationarity, response and convergence failures propagate without a partial
`CBSResult`; a successful subset is not a successful composite. Nonfinite
energies/forces or a component executing on the wrong backend also reject.
Previously returned results remain independent of a later failed call.

`calculator_options` supplies common native SCF/CC convergence, screening,
initial-guess and workspace/resource controls. Defaults tighten SCF energy and
density tolerances to `1e-12`/`1e-10`, CC energy/residual tolerances to
`1e-12`/`1e-10`, with 200 SCF and 150 CC iterations. It cannot override component
methods/bases, precision, frozen core or density fitting. Native admissibility
checks still apply to these controls. `Calculator.singlepoint_components` also
exposes same-reference groups directly for conventional, full and correlation-only
DF MP2/CCSD(T), and native CPU/CUDA UMP2/UCCSD(T) energy/force endpoints.
An unrestricted owner defaults to a `uhf` companion; UCCSD(T) also accepts
`companions=("uhf", "ump2")`. Restricted companion names are not aliases for
unrestricted methods.

(python-cbs-ownership)=
## Ownership and concurrency

The installed native runtime owns extrapolation weights and the six focal-point
coefficients through
{ref}`generativeqc_cbs_extrapolation_query_v1 <native-c-generativeqc-cbs-extrapolation-query-v1>`.
It also assigns basis groups, component methods, fitting modes and role
coefficients through
{ref}`generativeqc_cbs_schedule_query_v1 <native-c-generativeqc-cbs-schedule-query-v1>`.
Construction queries both plans and the convergence policy from the same
normally selected host library, including for CUDA workflows. Missing support,
a native refusal or a malformed receipt rejects construction before electronic
execution; Python does not reconstruct fallback plans.

The C API also exposes
{ref}`generativeqc_cbs_execute_v1 <native-c-generativeqc-cbs-execute-v1>` for
callers that already own validated native system and method descriptors. The
Python `CCSDTCBSCalculator` uses this sequential transaction for conventional
CPU and CUDA RHF/UHF CBS without an external `ResourceBudget`. It consumes the native
schedule, prepares and releases one group owner at a time, copies fixed and
variable-length diagnostics before release, and publishes only a complete
native composition. Existing per-group convergence and correlation-memory
budgets remain in force. It also admits CPU correlation-fitted open-shell
UHF/UMP2/UCCSD(T) groups with a conventional UHF reference; this path uses the
same sequential native transaction and retains the auxiliary-basis identities
in result metadata. CUDA fitted workflows without an external `ResourceBudget`
use that same transaction for conventional or fitted HF references. The
convergence receipt distinguishes a mixed CC/Lambda request from measured FP32
execution, including when the native owner declines the warmup.

CPU fitted CBS does not admit restricted fitted CCSD(T) or fitted HF references.
The facade rejects external `ResourceBudget` objects before starting electronic
execution. `correlation_memory_budget_bytes` continues to bound modeled per-group
correlation storage; it is not a whole-transaction resource guarantee. Basis identity/family attestations
still belong to the caller, and this API does not certify CBS accuracy or add a
CLI workflow.

`CBSBasis` snapshots local records at construction. Modifying a file or the
caller-owned options dictionary does not change an existing workflow. Keep the
workflow's configuration fixed during use. One workflow serializes its calls;
use separate instances for concurrent execution.

Native basis groups execute sequentially and release their retained single-point
storage in `finally`, including failed calls. Only one native endpoint owner is
retained at a time. The Python workflow retains owned basis data and completed
result/force diagnostics, not the several bases' CUDA executables. Published
arrays outlive cleanup and are separate from the composite force storage.
Frozen dataclasses do not recursively freeze their NumPy arrays or mappings.

Within a group, CC-only blocks/amplitudes are retired after its complete E+F
replay. Only an admitted six-block MO cache, reference/source and published primary outputs stay
live beside the companions. Every companion admission charges these live
reservations. A memory-only fallback can release optional MO/source/plan
residency and reconstruct bounded tiles; numerical failures are never retried
through a different scientific model. Different-basis orbitals/integrals are
not interchangeable. MP2 and CC retain separate method-specific adjoint/Lambda
and orbital-response solves; this is not a shared multi-RHS response solver.

Native budgets apply independently to each **group**, not to total process RSS,
Python storage or a scheduler-wide device reservation. Planned/measured peaks
are available in each native result and must not be added or confused with a
measured whole-workflow allocation peak. This policy trades retained prepared-
plan warm reuse for bounded sequential ownership; it does not claim a fully
resident multi-basis GPU workflow.

(python-cbs-backends)=
## Backends and qualification

Select `device="cpu"` or `device="cuda"` explicitly; there is no CPU fallback
when CUDA is requested. `executed_backend` retains the native backend spelling
(`cpu_reference` or `cuda`). Chemistry, force-domain and resource support are
inherited from each actual native component, not broadened by composition.
In particular, legacy DF-HF CUDA RI-MP2 forces remain unsupported, and the small
CCSD(T) force calculation must fit its actual native domain. The explicit
correlation-only DF owner is separate from conventional force admission. This orchestration
does not remove remaining host staging or improve the asymptotic MP2 response
algorithm. Optional MO caching reduces repeated transformations, not the
method-specific response work or its domain limits.

`tests/python/test_cbs_open_shell_native.py` independently reconstructs the
input basis shells in PySCF and qualifies every unrestricted component and
the full composite for neutral doublets and charged, empty-beta triplets.
Its compact synthetic basis pair qualifies composition, not CBS predictive
accuracy. Energy acceptance is `1e-8` Hartree for Tight and `1e-7` Hartree for
Standard. Separate tests retain atomic all-or-nothing publication on CC or
UMP2-companion failure and reject spin-incompatible companion names.

Independent reference data live under `tests/reference_data/cbs/`. H2 uses the
physical spherical cc-pVDZ/cc-pVTZ sequence. A separate water **synthetic pair**
tests the composition with nonzero triples; it is not evidence of predictive
CBS accuracy for water. Both reference composites are checked against
independently reconverged displaced energies. The public native acceptance
gates are `1e-9` Hartree for energy, `2e-6` Hartree/Bohr for force and composite
directional derivatives, and every constituent endpoint is checked separately.

The restricted conventional iodine-ECP regression in
`tests/python/test_conventional_ecp_cbs_regression.py` uses checksum-pinned
CH3IN2, H2IO(-) and CH2ClI geometries, spherical cc-pV(D,T)Z-PP on iodine,
cc-pV(D,T)Z on the other atoms, and the matching 28-electron scalar ECP.
It retains the original 43-GiB numeric budget and native stopping limits.
Physical HF/orbital-response regressions and complete CBS qualification are
separate tests: passing an originally failing step does not qualify the whole
energy-and-force endpoint. Complete acceptance checks all five component
energies and forces, the composite, zero net force, and independent PySCF
directional energy differences at both `2e-4` and `6e-5` Bohr. Its absolute gates
are `3e-8` Hartree per component, `9e-8` Hartree for CBS energy, `3e-7`
Hartree/Bohr for directional force and `3e-8` Hartree/Bohr for net force.
These cases qualify that implementation/input domain, not arbitrary elements,
bases, geometries or predictive CBS accuracy.

Run each long case in its own finite GPU allocation; the opt-in test also
requires `SLURM_JOB_ID`. For example, on a cluster exposing `gpu:pro6000`:

```bash
srun --partition=main --gres=gpu:pro6000:1 --nodes=1 --ntasks=1 \
  --time=04:00:00 env GENERATIVEQC_ECP_CBS_3034_CUDA_TEST=1 \
  python -m pytest -q \
  'tests/python/test_conventional_ecp_cbs_regression.py::test_reported_complete_ecp_cbs_force[hf_tz]'
```

Repeat with `hf_dz` and `response_dz`; preserve the Slurm-assigned CUDA device
visibility and use the same source-matched CUDA library for all three cases.

Run CPU contracts with `pytest tests/python/test_ccsdt_cbs*.py`. CUDA qualification
requires `GENERATIVEQC_CBS_CUDA_TEST=1` and a real Slurm allocation. The
physical H2 DZ/TZ **CPU force** replay is opt-in through
`GENERATIVEQC_CBS_LARGE_TEST=1`; routine CPU CI checks its energy and the water
algebra E+F case, while allocated CUDA qualification checks both full E+F cases.
The endpoint
benchmark `benchmarks/ccsdt_cbs_endpoint.py` times the **whole** workflow,
including component construction, SCF, correlation, analytic forces and owner
cleanup, and optionally records an untimed semantic-work replay. Timed replay
samples are not advertised as retained prepared-batch warm calls.

```bash
srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 \
  --time=00:15:00 python benchmarks/ccsdt_cbs_endpoint.py \
  --device cuda --case h2-dz-tz --oracle --work --repeats 1 \
  --output .artifacts/ccsdt-cbs-h2.json
```
