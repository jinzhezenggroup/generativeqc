# Scalar Gaussian ECP qualification and ownership

This page records compiler/provider ownership, bounded physical parameter
qualifications, diagnostic work contracts, and reproduction commands for
scalar Gaussian effective core potentials (ECPs). For user-facing model
conventions and public API usage, see the [ECP user guide](../user/ecp.md).

## Compiler and provider ownership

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
For the authoritative CPU and CUDA raw diagnostic radial/polar grid limits, see
[ECP interfaces and derivatives](../user/ecp.md#interfaces-and-derivatives).
Those diagnostic limits do not change complete-method SCF/force quadrature, its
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

## Semilocal DFT energy qualification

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

The 23-AO AuH fixture uses the prepared Direct HF resource quote on CUDA.
Changed-geometry replay admits against the declared host and device inventory;
CPU replay retains its planned host budget.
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
described in the reproduction section below. The report includes parameter identities, matrix/energy/force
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

## CPU semilocal force scheduling and qualification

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

## CUDA semilocal force qualification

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
