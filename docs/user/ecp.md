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

CPU raw diagnostics accept 16–1536 radial and 8–192 polar points; CUDA raw
diagnostics accept 16–512 radial and 8–96 polar points. These diagnostic grids
do not change complete-method SCF/force quadrature or its acceptance tolerances.

## Numerical and execution boundaries

CPU checked one-electron execution specializes residual operators whose terms
all have radial power two, with local and s/p/d projector channels and s/p/d/f
orbital shells. Primal matrices and first derivatives use the same analytic
Gaussian operator without radial/angular discretization. Other supported
powers and projectors use the checked-grid fallback (Gauss–Legendre radial
nodes mapped by `r = t/(1 - t)`, polar Gauss–Legendre nodes, and uniform
azimuth), checking the 160/32/64 grid against 224/44/88 separately for
local/nonlocal matrices (absolute `2e-9`) and derivatives (`2e-8`) and
returning the refined result. Failure rejects the calculation.

The shape-only CUDA HF resource inventory covers up to 16 public AOs. A
calculator can quote larger Direct CUDA HF calculations, including ECP, from
the prepared topology on a live device; normal orbital and ECP domain checks
still apply. See [resource planning](../maintainer/resource_planning.md) for
the difference between shape-only and prepared capacity queries.

Direct RHF/UHF and the bounded CPU/CUDA semilocal DFT paths below provide
complete first forces. Standalone HF ECP density fitting remains explicitly
rejected. Native MP2/UMP2 and restricted/unrestricted CCSD/(T), including
same-reference HF/MP2 companions and the [CBS workflow](ccsdt_cbs.md#scalar-ecp-references),
accept supported scalar ECPs for energies and analytic first forces on CPU/CUDA.
Explicit fitted correlation and fitted correlated-reference policies retain
the same ECP one-electron operator and its derivatives; their method-specific
backend, angular and resource limits still apply. The all-electron
accuracy-model schema cannot represent an ECP Hamiltonian, so ECP
`resolved_model()` requests fail explicitly. No broad heavy-element validation
follows from support for the parameter format alone.

## Semilocal DFT energies

`lda-rks`, `pbe-rks`, `lda-uks` and `pbe-uks` accept supported scalar ECP
basis records on CPU/CUDA for the energy observable. The shared one-electron
provider supplies kinetic energy, effective-charge Coulomb attraction and
the local/nonlocal ECP residual exactly once. Electron populations and nuclear
repulsion use effective ionic charges. XC evaluates the valence density in the
ordinary Gaussian AO basis; it does not reconstruct a core density or apply a
nonlinear core correction. Atomic number still determines grid element identity.

AO capability checks permit values and first spatial jets needed by LDA/GGA
energies while still validating ECP metadata and angular limits. Higher AO
jets, other DFT methods and fitted models outside the CPU DF domains below do
not inherit support.

```python
result = Calculator(method="pbe-rks", basis=basis, device="cuda").singlepoint(
    atoms, properties=("energy",)
)
assert result.forces is None
```

## Public CPU semilocal ECP forces

Python `Calculator` and `PreparedBatch` expose LDA/PBE RKS/UKS first forces
for Cartesian and real-spherical s/p/d scalar-ECP basis records, including
all-electron fragments of those records. The packaged native Direct provider
also admits through-f LDA/PBE and B3LYP RKS/UKS force contexts in both layouts.
The actual prepared provider, not conservative method-level metadata, selects
default force outputs; `properties=("energy",)` skips all derivative work. An
older library without that native capability retains energy-only defaults for
f-shell ECP records and rejects explicit force requests.

CPU FP64 LDA/PBE RKS/UKS also accepts scalar ECPs with Coulomb density fitting
when you select `density_fitting="cpu"` or `density_fitting="auto"` and provide
an explicit ECP-free auxiliary basis. `auto` is admitted only when native
preparation resolves to the CPU FP64 full-range Coulomb-only DF-J provider for
plain LDA or PBE. The prepared native CPU owner used by Python, the SDK and
CLI fits only J; the residual ECP operator and its derivative remain in the
orbital one-electron Hamiltonian, and the force includes orbital/auxiliary
center motion and the metric derivative.

Plain FP64 PBE0 RKS/UKS also supports scalar ECP energy and analytic first
forces with explicit `density_fitting="cpu"` and an ECP-free auxiliary basis
(orbital and auxiliary shells through f). Both J and 25% exact exchange use
the streamed full-range fit; the ECP operator and its derivative remain in the
orbital Hamiltonian. This PBE0 route does not admit `auto`, host-capacity
promises, added corrections, or higher derivatives.

Native force promotion revalidates derivative resource capacity: an
energy-only plan cannot cover forces merely because the prepared provider
supports them. An insufficient force budget fails before scientific execution,
while leaving energy-only replay available after failure. Retained compatibility
consumers require a C++ compiler (`CXX` or `c++`), using
`GENERATIVEQC_STATIONARY_CACHE` for their cache.

## Public CUDA semilocal ECP forces

The Python `Calculator` and `PreparedBatch` support `energy` plus `forces` for
CUDA FP64 direct LDA/PBE RKS/UKS with Cartesian or real-spherical s/p scalar
ECP basis records. The default property set includes forces for these records;
use `properties=("energy",)` to avoid derivative evaluation. Higher-angular
ECP records remain energy-only. The backend-neutral native C method registry
remains conservative and does not advertise DFT forces.

This route reuses the live energy owner's v5 snapshot and shared nine-source
compiler plan, binds actual core counts and ECP parameters, includes local and
nonlocal center derivatives plus effective-charge attraction and nuclear
repulsion, and returns `force = -gradient` in Hartree/Bohr with no CPU/PySCF
scientific fallback. Changed geometries acquire fresh states; a failed gradient
publishes no force, closes its snapshot, and does not poison neighboring items.

The additional staging bounds are 512 MiB device and 256 MiB host, reserved by
the KS resource plan, with work limits of 100 million ECP quadrature
pair-samples, 100 million radial term visits, 2 million primitive records,
1 million XC points, and 100 million grid pair visits. Work/byte rejection
precedes derivative execution; budgeted batch
`resource_diagnostics["generated_force"]` reports successful per-item work and
bounds separately from the native SCF ledger.

## Qualification, ownership, and reproduction

For compiler/provider ownership, Stuttgart RLC and heavy-element (`Rb`, `Cs`,
`Au`, `Br`, `I`) qualification suites, diagnostic work contracts, reproduction
commands, and decision notes, see
[Scalar Gaussian ECP qualification and ownership](../maintainer/ecp_qualification.md).

### Stuttgart RLC parameter qualification

Moved to [Stuttgart RLC parameter qualification](../maintainer/ecp_qualification.md#stuttgart-rlc-parameter-qualification).

### Reproduction and parameter sources

Moved to [Reproduction and parameter sources](../maintainer/ecp_qualification.md#reproduction-and-parameter-sources).
