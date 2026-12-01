# Scalar Gaussian ECP baseline

The supported model is the scalar semilocal BSE/NWChem convention. For an
atom with removed core count `Nc`, the ionic charge is `Q = Z - Nc`. The
Hamiltonian contains the Coulomb attraction `-Q/r`, the local residual and
the nonlocal projector differences. Nuclear repulsion is `sum Q_A Q_B/R_AB`;
the electron count is `sum Q_A - molecular_charge`. Atomic number remains
the nuclear identity. Neither the Coulomb tail nor removed electrons are
included a second time in the residual integrals.

The highest supplied angular channel is local. Each lower channel denotes
`U_l - U_local`, with radial terms `c r^(n-2) exp(-alpha r^2)`. The nonlocal
operator sums normalized real spherical projectors over `m = -l..l`. Orbital
normalization and Cartesian/spherical ordering come from the ordinary basis
layer. Supported orbitals are s/p/d/f in Cartesian and real spherical layouts;
projectors are s/p/d/f, local labels at most g, and radial powers 0..4. Unknown
parameter fields, multiple coefficient rows, spin-orbit formats and higher
angular momenta are rejected. Parameter import performs no online lookup.

System creation checks the ECP metadata but does not impose a separate fixed
atom or AO limit. A valid system handle does not guarantee that every operation
will run: CPU and CUDA consumers enforce the workspace, work or index bounds
of the requested operation, including any method-specific eligibility rules.

## Interfaces and derivatives

`generativeqc_system_create_ecp` is a separate C ABI extension; existing descriptors
retain their layout. It owns core counts and atom-mapped terms.
`generativeqc_system_ecp_integrals` exports local and nonlocal matrices separately,
followed by atom-major xyz derivative matrices for each component.

```python
from generativeqc import Calculator, load_basis
from generativeqc.ecp import ecp_integrals

basis = load_basis("owned-basis-and-ecp.json")
raw = ecp_integrals(atoms, basis)
gradient = raw.contract(arbitrary_real_ao_weights)
refined = ecp_integrals(atoms, basis, radial_points=224, polar_points=44)
print(raw.quadrature_difference(refined))
result = Calculator(basis=basis, device="cuda").singlepoint(atoms)
```

`contract` is the full AO dot product, including nonsymmetric fixed weights,
with no implicit occupancy factor. Its result is an energy derivative; API
forces have the opposite sign. The public raw contraction uses NumPy. The
HF CUDA adapter contracts total RHF/UHF density on the device, combining
ECP derivatives with the existing kinetic, effective-charge attraction,
overlap-Pulay, two-electron and ionic-repulsion derivatives.

IntegralIR records two Gaussian shell slots and a distinct physical ECP
center. Its schema version 4 preserves radial/projector terms and the shared
RawBlock/WeightedDerivative contracts. Generated Gaussian component DAGs
differentiate basis centers analytically before emitting device arithmetic.
`integral/ecp_projector.py` now owns the residual radial integrand, angular
projection reductions and local/nonlocal pair contractions. Radial expressions
include the volume measure (`r^2` cancels the operator's `r^-2`); bilinear
derivatives are differentiated from the value expression. The same generated
C++ header runs in native host tests and both production CPU/CUDA adapters.
ECP-center derivatives use generated `dC = -(dA+dB)` after the angular
reduction and before physical atom accumulation, including coincident A/B/C
cases. Value-only calls do not read derivative slots.

CPU uses one radial layer. CUDA batches up to four layers for at most 16 public
AOs and 44 polar points; larger domains retain one layer. Each AO pair
accumulates layers in ascending radial order. This matches the preceding
production path's one-layer launches on the same stream; the old internal
kernel's unused multi-layer thread mapping is not the ordering contract.
The checked-grid CPU adapter in `src/integrals/ecp.cpp` calls the same generated arithmetic.
It prepares radial potentials once per center/layer, skips zero-potential layers,
and reuses projected AO jets across triangular pairs. The original independent
CPU algorithm is retained in `tests/native/ecp_reference.cpp`, linked only into
the native qualification executable. Production does not call that oracle. The compiler also owns ECP-centered node displacement,
normalized AO primitive/component accumulation, local/nonlocal hcore addition
and the full AO fixed-weight derivative contraction with the energy-to-force
sign. The CUDA adapter supplies total RHF/UHF density without an extra occupancy
factor. Component/primitive/AO reduction order and FP64 storage are unchanged.
`integral/ecp_grid.py` owns the production host Gauss-Legendre recurrence,
mapped radial Jacobian, sphere coordinates/weights, real s/p/d/f harmonics and
Cartesian component coefficient normalization. Scalar arithmetic uses the
common DAG; finite root/grid loops are compiler-emitted host schedules.
Trigonometric operations call the host standard library. The independent CPU
oracle retains its own nodes, harmonics and normalization; its integral path
does not call the generated grid wrapper. The existing grid limits, Newton
stopping policy, node order and append semantics are preserved.

`integral/ecp_policy.py` owns the fixed coarse/refined grid orders and the
finite absolute-error acceptance predicate. Generated host/device checks reject
nonfinite inputs and accept equality at the unchanged value/derivative limits.
The HF/KS resource inventory reads the same refined-grid dimensions. Shape-only
CPU admission reserves the larger of checked-grid storage and analytic Gaussian
storage, including a compiler-enforced scratch cap, compensated derivative
outputs and publication. CUDA retains its checked-grid tile bound. Raw exports
still use caller-selected grids; only complete-method execution applies this gate.
CPU raw diagnostics accept 16–1536 radial and 8–192 polar points. CUDA raw
diagnostics retain 16–512 radial and 8–96 polar points. These larger CPU
diagnostic limits do not change complete-method SCF/force quadrature, its
acceptance tolerances, or Hessian admission. A denser raw matrix is not a
replacement for the Hamiltonian used by a converged electronic state.

The CUDA adapter retains allocation, launches, indexing, symmetry/physical-atom
scatter, shared basis expansion metadata and failure handling. It is classified
as runtime after the scientific operations and convergence admission have moved
to generated helpers. This is an ownership reclassification of retained adapter
code, not deletion of the adapter or of hundreds of scientific code lines. The
independent CPU implementation and its convergence policy remain a test oracle;
the production CPU provider now consumes the generated policy. See the [ownership audit](../../.agents/notes/implemented/architecture/2026-09-19-ecp-generated-policy.md).

Orbital f uses the existing Gaussian DAG, generated component normalization and
molecular real-spherical expansion. The compiler-owned orbital limit also
defines the native ECP constructor boundary. The Python preflight applies the
same limit to both ECP atoms and all-electron atoms in mixed systems. Component
dispatch checks the angular powers before encoding them, so unsupported g
components cannot alias supported lower components. This orbital extension
does not itself expand projector channels, radial powers, element families or methods.

The separate projector extension includes seven orthonormal real f harmonics
(slots 9..15) and compiler-owned f-channel reductions. The native constructor
uses the emitted projector bound; BSE/NWChem local labels may extend through g
so that f is a nonlocal difference. This local label does not enable g orbitals
or g projectors. Each staged radial layer contains 16 projected jets per AO.
CPU stages one layer; CUDA stages up to four within the bounded schedule
described above. The resource inventory includes this projection storage.
Synthetic signed f-channel parameters qualify this operator capability without
claiming a physical heavy-element parameter family.

See the [AO/weight ownership decision](../../.agents/notes/implemented/architecture/2026-09-16-ecp-ao-weight-consumers.md)
for the reduction-order and oracle rationale.
The [host-grid ownership decision](../../.agents/notes/implemented/architecture/2026-09-17-ecp-host-grid.md)
records the quadrature boundary and independent moment/addition-theorem gates.
The [orbital-f decision](../../.agents/notes/implemented/numerics/2026-09-17-ecp-orbital-f.md)
records the separate orbital/projector bounds and f qualification gates.
The [f-projector decision](../../.agents/notes/implemented/numerics/2026-09-18-ecp-f-projectors.md)
records the harmonic/storage extension and its independent operator gates.

## Mixed-family physical centers

The bounded NaK qualification combines LANL2DZ Na and Stuttgart RLC K
orbital/ECP records in one 16-AO spherical calculation. Both physical atoms
carry distinct ECP terms, removing 10 and 18 core electrons respectively.
Independent per-center operator blocks, all-center derivatives, atom/AO
permutations, direct RHF/UHF complete forces and budgeted geometry replay
test that parameter and core-count mappings follow their physical atoms.
Na has a nonzero local residual; K has a zero local residual and nonzero
nonlocal projectors. Effective ionic charges supply the Coulomb tails once.

See [the mixed-center qualification](../../benchmarks/results/ecp-multicenter-171/README.md)
for exact parameters, geometries, acceptance gates and reproduction. This
bounded evidence does not establish general mixed-family coverage or new
methods, angular limits or resource inventories.

## Numerical and execution boundaries

CPU checked one-electron execution specializes residual operators whose terms
all have radial power two, with local and s/p/d projector channels and s/p/d/f
orbital shells. The compiler generates their analytic Gaussian integrals and
center derivatives from one scalar Graph. Primal matrices and first derivatives
therefore use the same operator, without a radial/angular discretization. The
native executor groups common ECP centers/exponents, reuses primitive radial
frontiers across channels, and checks explicit workspace and generated-block
work bounds before execution. Cartesian and real-spherical conventions are
unchanged. This CPU specialization does not admit new public Hessian methods or
change CUDA execution.

The native CPU direct stationary force contracts the analytic ECP pair jets
with the converged AO weights before physical-atom accumulation. Its ECP
workspace no longer includes all coordinate-by-AO matrices; those are still
available from the raw ECP diagnostic. For operators outside the analytic
specialization, the same force consumer reserves the checked-grid workspace
and retains the original coarse/refined validation. The stationary source
budget remains separate from the resident SCF storage and total process RSS.

Other supported powers/projectors retain the checked-grid fallback. It uses
Gauss-Legendre radial nodes mapped by `r=t/(1-t)`, polar Gauss-Legendre nodes
and uniform azimuth. Full direct RHF/UHF checks the
160/32/64 grid against 224/44/88, separately for local/nonlocal matrices
(absolute 2e-9) and derivatives (2e-8), returning the refined result. Failure
rejects the calculation. This is empirical convergence evidence, not a
rigorous error bound for arbitrary exponents/geometries. Raw exports expose
their explicit grids so discretization and CPU/GPU floating-point errors
can be inspected separately.

The CPU grid fallback stages one radial layer of AO values and projections. CUDA stages at most
four in the bounded small-domain schedule, independently of radial grid length.
The final batch uses its actual remaining layers. OOM in optional four-layer
staging retries the original single-layer schedule; other failures propagate.
The shared compiler policy also controls the resource bound, using Cartesian
storage capacity and actual public AO count for schedule selection.
CUDA consumes device hcore/density/force buffers on the borrowed stream;
raw exports additionally transfer output to host. Complete HF uses bounded
two-grid derivative buffers; the resource planner includes this transient
workspace, core-adjusted occupations and ECP parameter identity. GPU memory
uses the shared native allocation ledger. Prepared topology identity includes
core counts, channel parameters and atom mappings; geometry changes rebuild
one-electron terms. The [radial-schedule decision](../../.agents/notes/implemented/performance/2026-09-18-ecp-radial-batching.md)
records ordering, bounded fallback and endpoint qualification.

CUDA HF resource inventory v1 remains limited to at most 16 public AOs (and
its existing DIIS/layout constraints). Orbital-f support does not enlarge that
inventory: larger supported calculations can execute without an explicit
budget, but resource estimation reports `unsupported` and `require_feasible()`
raises. The f budget/replay gate uses a 16-AO spherical fixture; larger f
endpoint measurements qualify numerical execution only.

Direct RHF/UHF and the bounded Python CUDA semilocal DFT path below provide
complete first forces. Standalone HF ECP density fitting remains explicitly
rejected. Native MP2/UMP2 and restricted/unrestricted CCSD/(T), including
same-reference HF/MP2 companions and the [CBS workflow](ccsdt_cbs.md#scalar-ecp-references),
accept supported scalar ECPs for energies and analytic first forces on CPU/CUDA.
Explicit fitted correlation and fitted correlated-reference policies retain
the same ECP one-electron operator and its derivatives; their method-specific
backend, angular and resource limits still apply. Correlation qualification uses
compact Na/H valence records, not an unrestricted heavy-element accuracy claim.
The all-electron accuracy-model schema cannot represent an ECP
Hamiltonian, so ECP `resolved_model()` requests fail explicitly. Complete
LDA/PBE RKS/UKS energy-only calculations use the same ECP Hamiltonian, as
described below. Public CPU/CUDA DFT/ECP forces have their own
bounded qualification below. No broad heavy-element validation follows from support
for the parameter format.

## Semilocal DFT energies

`lda-rks`, `pbe-rks`, `lda-uks` and `pbe-uks` accept supported scalar ECP
basis records on CPU/CUDA for the energy observable. The shared one-electron
provider supplies kinetic energy, effective-charge Coulomb attraction and
the local/nonlocal ECP residual exactly once. Electron populations and nuclear
repulsion use effective ionic charges. XC evaluates the valence density in the
ordinary Gaussian AO basis; it does not reconstruct a core density or apply a
nonlinear core correction. Atomic number still determines grid element identity.

AO capability checks permit values and first spatial jets needed by LDA/GGA
energies. They still validate ECP metadata and angular limits. Higher AO jets,
other DFT methods and fitted models outside the CPU DF-J domain below do not
inherit support.
Complete first forces use the separately qualified CPU/CUDA consumers below.

```python
result = Calculator(method="pbe-rks", basis=basis, device="cuda").singlepoint(
    atoms, properties=("energy",)
)
assert result.forces is None
```

The bounded qualification uses installed PySCF 2.14.0 LANL2DZ Na and STO-3G H:
neutral NaH RKS and the +1 doublet UKS cation, Cartesian/spherical s/p orbitals,
and the declared default GridSpec. Independent Libcint/Libxc solves on identical
grid points and weights check total energy, nuclear/one-electron/Hartree/XC
components, spin electron counts and physical residuals. Different reference
initial guesses must reach the same energy. This is a matched-discretization
gate, not a claim of convergence to the continuum XC integral or validation
of arbitrary ECP/functional combinations.

Exact-budget mixed ECP/all-electron batches check cold/warm execution,
changed-geometry rebuilding, independent displaced energies, failed-item
isolation and restoration. Existing KS resource plans include ECP setup
workspace and preserve ECP parameter/core identity.

Run `pytest tests/python/test_ecp_dft.py`; enable GPU cases only with
`GENERATIVEQC_ECP_CUDA_TEST=1`. `tools/qualify_ecp_dft.py --device cpu --output result.json`
(or `--device cuda`) records source/library identities and eight independently
checked energy endpoints. See the
[decision note](../../.agents/notes/implemented/numerics/2026-09-18-ecp-dft-energy.md)
and [retained evidence](../../benchmarks/results/ecp-dft-171/README.md).

## Stuttgart RLC parameter qualification

The bounded Stuttgart RLC suite uses the installed PySCF 2.14.0
`stuttgart-dz` Na/K orbital and scalar ECP records with STO-3G hydrogen.
The unmodified s/p orbital records give nine molecular AOs. Na removes ten
core electrons and K removes eighteen; both leave ionic charge +1. Neutral
singlet NaH/KH therefore contain two explicit electrons, while their +1
doublet cations contain one. Qualification covers direct RHF/UHF on CPU/CUDA
at the off-axis geometries in `tests/python/test_ecp_stuttgart.py`.

This family has an exactly zero local residual, separate from the nonzero
effective-charge Coulomb attraction, and signed s/p/d projector differences.
The reference loader drops zero local coefficients. The test-only converter
restores the published zero local term (`n=2`, exponent 1, coefficient 0) to
retain the local f channel in the owned schema. Dropping the entire local
channel would incorrectly reinterpret the d projector as local.

The suite pins the combined orbital/ECP parameter hashes, checks separate
Libcint local/nonlocal matrices, compares both quadrature levels and all-center
derivatives at two displacement steps, and checks complete energies/forces
against PySCF. Exact-budget geometry replay checks complete-energy differences
and the CUDA allocation ledger. The supported scope is these parameter records,
states and geometries; other Stuttgart elements, RSC/MDF families, spin-orbit,
DFT/ECP and larger angular domains require separate evidence.

With the pinned reference-test extra and the corresponding native library:

```sh
python -m pytest tests/python/test_ecp_stuttgart.py -q
GENERATIVEQC_ECP_CUDA_TEST=1 python -m pytest tests/python/test_ecp_stuttgart.py -q -k cuda
python tools/qualify_ecp_stuttgart.py --device cpu --output stuttgart-cpu.json
python tools/qualify_ecp_stuttgart.py --device cuda --output stuttgart-cuda.json
```

The report binds parameter, fixture, driver and native-library identities to
matrix/energy/force errors, resource bounds and device observations. Timings
describe single synchronous calls and do not establish a speedup.
See the [qualification decision](../../.agents/notes/implemented/numerics/2026-09-18-ecp-stuttgart-rlc.md)
and [retained evidence](../../benchmarks/results/ecp-stuttgart-171/README.md).

## Bounded heavy-element parameter qualification

The real-parameter qualification covers the installed PySCF 2.14.0 LANL2DZ
Rb, Cs, Au, Br and I orbital/ECP records, paired with STO-3G hydrogen. These
are separate from synthetic high-angular-momentum operator tests. The reference
parameters are consumed only by tests and the qualification driver; normal execution
continues to use caller-owned basis/ECP records without a PySCF dependency.

| ECP element | Atomic number | Removed electrons | Ionic charge | Molecular AO count |
|---|---:|---:|---:|---:|
| Rb | 37 | 28 | 9 | 13 |
| Cs | 55 | 46 | 9 | 13 |
| Au | 79 | 60 | 19 | 23 |
| Br | 35 | 28 | 7 | 9 |
| I | 53 | 46 | 7 | 9 |

The Rb/Cs fixtures use the unmodified s/p orbital records, local f label and
s/p/d nonlocal channels. They cover neutral singlet RbH/CsH (10 explicit electrons)
and their singly charged doublet cations (9 explicit electrons), with direct
RHF/UHF on CPU/CUDA. Br/I use unmodified s/p orbital records and s/p/d
nonlocal channels: neutral singlet HBr/HI have eight explicit electrons, and
the +1 doublet cations have seven. The nuclei are placed off-axis; raw matrix
and derivative gates use two bond geometries per element. Qualification is limited to these
parameter records, states and geometries. It does not establish arbitrary
Rb/Cs/Au/Br/I chemistry, other LANL2DZ elements, other ECP families, spin-orbit physics,
or a relativistic method beyond the supplied scalar potential.

`tests/python/test_ecp_heavy.py` pins the combined orbital/ECP parameter hashes,
checks removed-core/effective-charge bookkeeping, and compares local and
nonlocal matrices separately with Libcint. Both grid levels, all-center
two-step finite differences, arbitrary nonsymmetric AO weights, complete HF
energies/forces, and geometry replay with complete-energy differences must
pass, using a planned budget where supported. The 13-AO Rb/Cs and 9-AO Br/I
fixtures fit the current CUDA resource inventory; their tests check the
allocation ledger against the declared budget.

AuH uses the unmodified s/p/d orbital records with a local g label and real
s/p/d/f nonlocal projectors. The neutral singlet has 20 explicit electrons
(RHF), and the -1 doublet has 21 (UHF). Its f-only Libcint block and all-center
finite differences are checked independently against the difference between
the full potential and the same potential with f coefficients set to zero.
This protects the physical f channel from silent omission or relabeling.
The local g label does not imply a g orbital or nonlocal g capability.

The 23-AO AuH fixture exceeds the CUDA budget inventory's 16-public-AO limit.
Numerical CUDA singlepoints and changed-geometry replay run without an explicit
budget; resource estimation and explicit-budget preparation must reject that
domain. CPU replay retains its planned budget. This qualification does not
extend CUDA resource support or claim a device-memory bound for AuH.
Au uses tighter SCF stopping criteria (`energy_tolerance=1e-12`,
`density_tolerance=1e-10`, at most 200 iterations). The reference must converge
to the same energy from minao, one-electron and atomic initial guesses. The
AuH+ doublet is not qualified: its native SCF solution did not match the
independent references during validation. ECP operator agreement alone does
not establish complete-method agreement for that state.

Run the suite and record a compact endpoint report with:

```sh
python -m pytest tests/python/test_ecp_heavy.py -q
GENERATIVEQC_ECP_CUDA_TEST=1 python -m pytest tests/python/test_ecp_heavy.py -q -k cuda
python tools/qualify_ecp_heavy.py --device cpu --output heavy-cpu.json
python tools/qualify_ecp_heavy.py --device cuda --output heavy-cuda.json
python tools/qualify_ecp_heavy.py --device cuda --elements Au --output gold-cuda.json
python tools/qualify_ecp_heavy.py --device cuda --elements Br I --output halogen-cuda.json
```

Use the pinned reference-test extra and the corresponding `GENERATIVEQC_LIBRARY` as
described below. The report includes parameter identities, matrix/energy/force
errors, exact library and test hashes, planned bounds and the CUDA ledger.
Unsupported Au CUDA plans are recorded explicitly with no claimed peak bound.
Single-call timings are context for reproduction, not performance claims.
See the [qualification decision](../../.agents/notes/implemented/numerics/2026-09-18-ecp-heavy-parameters.md)
for the boundaries and the retained evidence.
The [real f-channel decision](../../.agents/notes/implemented/numerics/2026-09-18-ecp-real-f-gold.md)
records the separate AuH parameter, projector and resource-boundary qualification.
The [halogen qualification decision](../../.agents/notes/implemented/numerics/2026-09-18-ecp-halogen-parameters.md)
records the separate Br/I physical-parameter extension and evidence.

## Reproduction and parameter sources

Install the pinned `reference-test` extra (PySCF 2.14.0), build the CPU or CUDA
library and set `PYTHONPATH=python` and `GENERATIVEQC_LIBRARY` to that exact artifact.
For example, build in Release mode with Ninja:

```sh
cmake -S . -B build-ecp-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DGENERATIVEQC_ENABLE_CUDA=OFF
cmake --build build-ecp-cpu --parallel
cmake -S . -B build-ecp-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DGENERATIVEQC_ENABLE_CUDA=ON -DGENERATIVEQC_ENABLE_AOT_SHELLS=OFF -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build-ecp-cuda --parallel
```

Architecture 120 is the measured RTX 5090 target; select the actual allocated
GPU architecture for other devices. The measurements validate the generic
CUDA build and do not promote an AOT shell profile.

Run `pytest tests/python/test_ecp.py tests/python/test_ecp_ir.py tests/python/test_ecp_validation.py tests/python/test_ecp_f.py tests/python/test_ecp_f_projector.py`; set
`GENERATIVEQC_ECP_CUDA_TEST=1` only on an allocated GPU. The tests use installed
PySCF LANL2DZ Na ECP/orbitals with STO-3G H, asymmetric mixed centers, d shells,
contracted f shells on ECP and all-electron atoms,
Cartesian/spherical layouts, charged open-shell HF, independent ECP center
motion and two finite-difference steps. Synthetic fixtures isolate local and
nonlocal components. Production code never imports PySCF.

The f suite compares all-center derivatives at two displacement steps, including
an independently moving ECP center without its own basis, and nonsymmetric
fixed-weight contractions. Complete RHF/UHF energies and forces are checked
against PySCF for both representations; CUDA additionally checks complete
energy finite differences. Prepared geometry replay is checked under the
planned host/device budget. The native capability test checks f acceptance,
g orbital/projector rejection and acceptance of f projectors through the C API.

`generativeqc_ecp_projector_tests` independently checks the emitted host arithmetic
using a double angular-node sum and the Legendre addition theorem, without
forming the production AO projections. It covers all radial powers 0..4,
local/s/p/d/f channels, signed mixed-exponent terms, center filtering, the
radial origin, and poisoned derivative slots in value-only mode. The Python
ECP suite also compares every radial power and d projectors with Libcint and
finite differences of an independently displaced ECP center on CPU/CUDA.
The f-projector suite includes powers 0..4, signed multi-exponent terms,
all-center finite differences at two steps, nonsymmetric weights, value-only
exports, f-orbital grid refinement, complete Cartesian/spherical RHF/UHF
forces, and budgeted changed-geometry replay with complete-energy differences.

Real numerical parameter tables are read from the test installation and are
not redistributed with the package. PySCF is Apache-2.0; consult its installed
basis-file notices and the original LANL2DZ references before redistributing
those data. User-imported basis records retain their source/version/license
provenance. Synthetic test parameters and this implementation use the
repository's GPL-3.0-or-later license.

`tools/benchmark_ecp.py --device cpu|cuda --output result.json` records matched
NaH matrix/refinement/backend errors, RHF/UHF energies/forces, hardware,
library hash, resource bounds and timing samples. Component endpoint timings
zero the other component's coefficients while retaining the full engine;
they must not be described as isolated CUDA kernel timings or a specialized
schedule promotion.

## Stationary DFT CPU diagnostic

`complete_rks_gradient_diagnostic` can consume a current native CPU scalar-ECP
LDA/PBE RKS/UKS snapshot. The shared compiler plan declares separate local and
nonlocal ECP sources, complete AO/ECP-center motion, effective-charge attraction
and effective-charge nuclear repulsion. Generated TensorIR owns spin-summed
density weights and the complete nine-source reduction. The private snapshot
binds the exact ECP terms/core counts from the energy owner; replay, replacement
and closure revoke its derivative access.

This diagnostic reuses the generated CPU ECP derivative provider. It retains
two dense atom/xyz/AO-pair arrays, then contracts AO-pair tiles. The public CPU
wrapper below additionally enforces numeric capacity and lifecycle gates.
Work admission precedes derivative compilation and ECP execution,
after the caller has prepared the SCF state and exported its snapshot. Defaults
are 2 million primitive records, 1 million XC points, 100 million grid pair
visits (including per-tile center-pair validation), and 200 million ECP
quadrature pair-samples. Both interpreter and compiled consumers enforce these
limits; directional reference grid work includes all `3*natom` traversals.
The CPU dense-provider export is admitted by its byte capacity rather than
fixed atom, AO, primitive or term counts. Pair-samples count both fixed CPU
provider grids, all ECP centers, and triangular AO pairs, including radial
shells that may be skipped. The same work allowance independently bounds
radial scans of all terms for each active center; the CPU provider shares these
radial potentials across AO pairs. A standalone diagnostic without a complete
host budget still limits the ECP provider and its export copies to 256 MiB.
The returned work ledger reports bounds/budgets and checks the executed
primitive count before publication. These are semantic work bounds, not FLOP,
wall-time or total host-memory guarantees.

Qualification covers Cartesian and real-spherical s/p LANL2DZ-Na/STO-3G-H in
`tests/python/test_ecp_stationary_cpu.py`, with independent full-grid-response
PySCF gradients and multistep reconverged energy differences.

See [the stationary ECP decision](../../.agents/notes/implemented/architecture/2026-09-19-ecp-stationary-cpu.md).
The [CPU admission decision](../../.agents/notes/implemented/performance/2026-09-20-cpu-stationary-work-admission.md)
records the work contract and the prerequisites addressed by the public wrapper.

## Public CPU semilocal ECP forces

Python `Calculator` and `PreparedBatch` expose LDA/PBE RKS/UKS first forces
for Cartesian and real-spherical s/p/d scalar-ECP basis records, including
all-electron fragments of those records. The packaged native Direct provider
also admits through-f LDA/PBE and B3LYP RKS/UKS force contexts in both layouts.
The actual prepared provider, not conservative method-level metadata, selects
default force outputs. `properties=("energy",)` skips all derivative work.
An older library without that native capability retains energy-only defaults
for f-shell ECP records and rejects explicit force requests; it cannot enter
the narrower Python compatibility consumer. Standalone all-electron CPU
defaults are unchanged. The native C method registry is unchanged.

CPU FP64 LDA/PBE RKS/UKS also accepts scalar ECPs with Coulomb density fitting
when you select `density_fitting="cpu"` or `density_fitting="auto"` and provide
an explicit ECP-free auxiliary basis. Auto is admitted only when native
preparation resolves to the CPU FP64 full-range Coulomb-only DF-J provider for
plain LDA or PBE; other Auto ECP models remain unsupported. The prepared native CPU owner
used by Python, the SDK and CLI fits only J; the residual ECP operator and
its derivative remain in the orbital one-electron Hamiltonian. The force
includes both orbital and auxiliary-center motion and the metric derivative.
This route uses ordinary streamed fitted derivatives and checks the added
ECP setup workspace before constructing those providers. A qualified CPU DF-J
host-capacity plan includes the ECP setup scratch and retains the one-electron
derivative panels for force replay. Neither other fitted functionals, fitted
exchange, corrections nor higher derivatives inherit this admission.

See the [CPU LDA DF-J ECP decision](../../.agents/notes/implemented/numerics/2026-11-29-cpu-lda-df-j-ecp.md)
for the provider proof and independent endpoint gates.

Plain FP64 PBE0 RKS/UKS also supports scalar ECP energy and analytic first
forces with explicit `density_fitting="cpu"` and an ECP-free auxiliary basis.
Both J and 25% exact exchange use the streamed full-range fit; the ECP operator
and its derivative remain in the orbital Hamiltonian. Orbital and auxiliary
shells must have angular momentum at most f. This PBE0 route does not admit
Auto, host-capacity promises, added corrections, or higher derivatives.

Native force promotion also revalidates derivative resource capacity. An
energy-only plan cannot cover forces merely because the prepared provider
supports them. An insufficient force budget fails before scientific execution;
energy-only replay remains available after failure. Explicit force plans and
successfully promoted plans retain their derivative reservation across later
energy-only replays.
Conservative s/p/d ECP capacity depends on the active systems' shells, so unused
higher-angular catalog entries cannot suppress the force reservation. The
retained ECP catalog identity also preserves this allowance for all-electron
fragments.

Complete through-f public checks use compact Na/H fixtures with f orbitals on
both centers, independently converged states, moving-grid analytic gradients
and multistep energy differences. This does not qualify canonical mixed
Ni/I/Cs def2-ECP force domains or ECP second-order endpoints.

A C++ compiler (`CXX` or `c++`) is required for the retained generated
compatibility consumers; `GENERATIVEQC_STATIONARY_CACHE` selects their cache.

For bases containing d shells, the compiler canonicalizes exact ERI center
symmetries and global Cartesian-axis permutations. Complete s/p/d coverage uses
313 ERI representatives, 362 total kernels in 46 translation units of at most
eight requests. Generated source is capped at 4 MiB per unit and 64 MiB per
program. Every ordered AO/component/primitive weight is still evaluated;
center and axis derivatives are restored before physical-atom scattering.
The primitive work bound includes each public spherical AO's Cartesian
components. Compilation caches retain source/header/toolchain/binary checks
on every load. The existing s/p execution route remains available unchanged.

The d-shell consumer enumerates component and primitive products in a bounded
native runtime using a compiler-owned dispatch table. It reuses the generated
derivative kernels and the existing primitive tile, preserves ordered weights,
and publishes derivatives/work only after successful contraction. The private
diagnostic selector `component_execution="python"` retains the original bounded
enumerator for explicit comparisons; numerical failures do not silently retry.
The host inventory includes immutable label/dispatch arrays and their construction
copies. This changes execution orchestration, not the mathematical kernel count
or the first-call compilation cost.

The same nine-source stationary plan supplies force = -gradient. CPU ECP
derivatives explicitly come from `checked_ecp_integrals`, the same CPU provider
used by ECP energies. Its analytic power-two specialization and retained checked
grid domain follow the numerical boundaries described above. The fallback checks
160/32 against 224/44 quadrature, preserving the energy/derivative convergence
gates. Both numerical paths are compiler-owned; the independent CPU real-space
algorithm is retained only as a test oracle.

The KS planner reserves a 256 MiB additional host staging cap per serialized
force consumer. A conservative inventory covers AO/snapshot copies, both ECP
grids, dense derivative export, generated integral/TensorIR staging and XC/grid
tiles. Admission precedes snapshot export and is rechecked against actual
snapshot metadata before derivative compilation. The domain and work limits
are those of the CPU diagnostic above. Scientific/work rejection is separate
from resource-plan feasibility. Python/compiler objects and processes, loaded
code, compiler-managed stacks, BLAS/runtime internals and allocator overhead
are excluded; this numeric bound is not a process RSS guarantee.

Budgeted batches report inventory and semantic work in `generated_force`,
separate from native SCF observations. Per-item failure publishes no force,
closes snapshots and leaves adjacent items usable; subsequent energy or force
replay can recover. `tests/python/test_ecp_public_cpu.py` checks four methods,
both representations, independent PySCF full-grid-response gradients and
two-step reconverged energy differences, plus mixed batches, geometry replay,
byte/work rejection and snapshot cleanup. Physical qualification is bounded
LANL2DZ Na / STO-3G H, also augmented by one Na d shell of exponent 0.35,
with the 24 x 8 x 16 unpruned XC grid; it is not a claim
for arbitrary ECP families or a performance promotion.

The d-shell cases reuse these gates from `test_ecp_spd_cartesian_cpu.py` and
`test_ecp_spd_spherical_cpu.py`. CI runs all three files in the `ecp-forces`
shard, with separate representation workers and the same 20-minute job cap.
Paired endpoint tests compare Python and native enumeration on the same runner,
including cold prepared batches, warm replay, changed geometry and failure
recovery at the exact planned budget. Their shared compiler cache is already
populated; these cold-batch timings do not measure cold compilation.

See [the CPU public-force contract](../../.agents/notes/implemented/compatibility/2026-09-20-ecp-public-cpu-forces.md).
The [s/p/d scheduling decision](../../.agents/notes/implemented/performance/2026-09-20-spd-cpu-derivative-schedule.md)
records component normalization, work accounting and compilation bounds.
See also the [native enumeration decision](../../.agents/notes/implemented/performance/2026-09-20-cpu-component-streaming.md).

## Stuttgart RLC DFT force qualification

`tests/python/test_ecp_stuttgart_dft.py` applies the complete public force gates
to the pinned PySCF 2.14.0 `stuttgart-dz` Na/K orbital and scalar-ECP records,
with STO-3G H. These are nine-AO s/p NaH/KH fixtures: neutral singlets for
LDA/PBE RKS and +1 doublets for LDA/PBE UKS, in Cartesian and real-spherical
representations. The local residual is zero; the nonlocal s/p/d projectors and
effective-charge Coulomb attraction remain active. Parameter data is read from
the test-only installation and checked against the existing fixture hashes.

CPU and explicitly allocated NVIDIA CUDA runs require independent PySCF
full-grid-response analytic gradients and two reconverged energy-difference
steps. The matched discrete XC grid is explicitly 24 x 8 x 16. PBE mixed
NaH/KH + hydrogen-fragment batches additionally check exact resource budgets,
warm replay, changed geometry and failed-item recovery. CPU cases run in the
`ecp-forces` CI shard; CUDA cases require `GENERATIVEQC_ECP_CUDA_TEST=1` on an actual
allocated GPU. CUDA derivative execution is checked with CPU scientific
fallback entrypoints disabled.

This qualification adds physical parameter-family coverage to the complete DFT
force contract. It does not extend angular, method, ECP-format or resource limits,
and does not establish arbitrary Stuttgart chemistry or basis/grid convergence.
See the [Stuttgart DFT qualification decision](../../.agents/notes/implemented/numerics/2026-09-20-stuttgart-dft-forces.md)
and [retained endpoint evidence](../../benchmarks/results/ecp-stuttgart-dft-171/README.md).

## Public CUDA semilocal ECP forces

The Python `Calculator` and `PreparedBatch` support `energy` plus `forces` for
CUDA FP64 direct LDA/PBE RKS/UKS with Cartesian or real-spherical s/p scalar
ECP basis records.
The default property set includes forces for these records; use
`properties=("energy",)` to avoid derivative evaluation. Higher-angular ECP records remain energy-only. The backend-neutral native C
method registry remains conservative and does not advertise DFT forces.

This route reuses the live energy owner's v5 snapshot and shared nine-source
compiler plan. It binds the actual core counts and ECP parameters, includes
both local/nonlocal center derivatives and effective-charge attraction/nuclear
repulsion, and returns force = -gradient in Eh/bohr. No CPU/PySCF scientific
fallback is used. Changed geometries acquire fresh states; a failed gradient
publishes no force, closes its snapshot, and does not poison neighboring items.

The additional staging bounds are 512 MiB device and 256 MiB host, reserved by
the KS resource plan. CUDA dense export is admitted by its numeric workspace
and is subject to the native index bounds. Admission allows at most 100 million
ECP quadrature pair-samples and separately at most 100 million radial term
visits, 2 million primitive records, 1 million XC points and 100 million grid
pair visits. Work/byte rejection precedes derivative compilation/provider execution;
energy preparation and final-state export occur first. A plan's byte feasibility
does not promise scientific convergence or work admission. Budgeted batch
`resource_diagnostics["generated_force"]` reports successful per-item work and
bounds separately from the native SCF ledger. This includes dense host exports
and does not claim complete residency or performance promotion.

Qualification covers Cartesian and real-spherical LANL2DZ Na / STO-3G H,
neutral RKS and +1 doublet UKS,
with the retained 24 x 8 x 16 unpruned XC grid. It checks independent PySCF
full-grid-response gradients, two-step reconverged energy differences, force
sign/translation, mixed ECP/all-electron cold/warm/changed-geometry batches,
work rejection, snapshot cleanup, failure isolation and recovery. Spherical
records additionally pass through serialized basis loading and are compared
with the equivalent Cartesian public energy/forces for every method. These tests
do not qualify arbitrary elements, parameter families or larger angular domains.
Run `GENERATIVEQC_ECP_CUDA_TEST=1 python -m pytest tests/python/test_ecp_public_cuda.py`
on an allocated GPU with `CUDACXX` and `GENERATIVEQC_LIBRARY` set. See the
[public-force decision](../../.agents/notes/implemented/compatibility/2026-09-20-ecp-public-cuda-forces.md).

## CPU generated-provider qualification

`generativeqc_ecp_cpu_tests` compares the complete generated provider with the retained
independent CPU algorithm, including separate local/nonlocal values and every
physical-center derivative. Its mixed three-center fixtures cover Cartesian and
real-spherical s/p/d/f AOs, powers 0..4, signed multiexponent channels through f,
a basis-free ECP center, coincident basis/ECP centers, nonsymmetric weights,
two-step independent energy differences, geometry replay, both checked grids,
invalid/nonfinite inputs and recovery. An 80-AO case checks the same single-layer
schedule beyond the small stationary-force domain. Existing Python Libcint/HF/DFT
and stationary-gradient tests qualify complete consumers independently.

CPU production and the test oracle retain FP64 and the same ordered radial,
angular, primitive and per-channel reductions. AO metadata uses fixed generated
component records; grid/AO/projection storage remains bounded by one radial
layer. Dense derivative outputs retain their documented layout. No force
capability or physical ECP family is enlarged by this ownership change. See the
[CPU ownership decision](../../.agents/notes/implemented/architecture/2026-09-20-ecp-generated-cpu.md).
