# Analytic HF Hessians and HVPs

This is the conventional RHF second-derivative term map, provider boundary and
bounded reference/HVP integration contract. Public Hessian support is specific
to an admitted method, basis, backend and property; it is never implied by
energy or first-force support.
The [DFT Hessian/HVP guide](dft_hessian.md) owns MethodIR source planning and
native DFT second-order execution, while the
[Hessians user guide](../user/hessians.md) and
[Python execution contracts](../reference/python_execution_contracts.md) are the
authoritative references for public `Calculator` Hessian/HVP support.

## Current implementation status

The native tools path consumes a GenerativeQC RHF snapshot and generated
first/second integral derivatives, with native J/K response. In addition to the
tiny dense analytic reference, `rhf_hvp` composes the direct
[second-integral derivative](second_integral_derivatives.md) consumers with one
directional [shared orbital-response](response.md) CPHF solve and shell-local
first-integral relaxation contractions. It returns a complete conventional RHF
`H @ v` without allocating the molecular Hessian or all-coordinate H1/S1
tensors. PySCF remains confined to external comparison oracles.

The HVP keeps the existing `NativeRHFState` admission boundary (all-electron
closed-shell conventional RHF, at most 12 Cartesian AOs/four atoms). Second
integrals and the final relaxation contraction are currently CPU-generated.
Directional H1/S1 and direct J/K may independently use their qualified CUDA
providers. The iterative RHF response operator and Krylov
vectors/orthogonalization may also remain on that direct-J/K CUDA stream via
`response_execution="cuda-resident"`. Nuclear/metric RHS construction and
final D/W reconstruction remain host-side, and the second-integral HVP and
relaxation contractions are still CPU consumers. The result is therefore
a mixed host/device HVP, not an all-device HVP. There is no RHF Calculator Hessian/HVP API or production-size global-memory
claim for this bounded tools path. See
[the matrix-free RHF HVP decision note](../../.agents/notes/implemented/numerics/2026-09-19-rhf-matrix-free-hvp.md).

## Generic DFT HVP planning

The current primitive-typed DFT source inventory, installed second-order
executors, shared response contracts, and qualified public CPU/CUDA DFT
Hessian/HVP domains are documented in
[DFT Hessian and HVP execution](dft_hessian.md) and the authoritative
[Hessians user guide](../user/hessians.md).
Neither a DFT force nor a compiled Hessian constituent alone
establishes complete molecular or public API support.

## Qualified scope and exclusions

This document's scope is the conventional RHF tools path: the tiny analytic RHF
reference and the bounded `NativeRHFState` HVP/Hessian tools remain limited to
all-electron conventional RHF (at most 12 Cartesian AOs / four atoms), and there
is no public `Calculator` RHF Hessian/HVP API.

Separately, public `Calculator` Hessian/HVP endpoints exist for qualified CPU
and CUDA DFT methods—including RKS/UKS, hybrids, dispersion corrections,
density fitting, scalar ECPs, range-separated, meta-GGA, and nonlocal models
where explicitly admitted; see the authoritative
[Hessians user guide](../user/hessians.md#supported-methods),
[Python execution contracts](../reference/python_execution_contracts.md), and
[DFT Hessian and HVP execution](dft_hessian.md).

Explicitly outside this **conventional RHF tools** contract, and left
fail-closed rather than approximated:

- **Unqualified methods or backends** — public `Calculator` second-order
  endpoints never extend beyond their explicitly admitted domains, and raw
  Hessian matrices are never post-hoc symmetrized;
- **One global end-to-end RHF tools memory cap** is not claimed: dense output
  and generated integral work are explicitly bounded, while response/provider
  contracts remain independently bounded and reported;
- **RHF DF, ECP, UHF, or public `Calculator` RHF Hessians** — each requires its
  own complete second-derivative/response chain and is *not* inherited from RHF
  energy or first-force support;
- **All-device RHF tools Hessian/HVP execution** — the selectable CUDA
  integral, response, and final-assembly stages in this RHF tools path remain a
  mixed host/device tools integration, separate from the linked native CUDA DFT
  `Calculator` Hessian endpoints documented in [Hessians](../user/hessians.md).

## What the providers do and do not supply

The two upstream layers are needed here, and both stop short of a molecular
Hessian. Keeping that boundary explicit is the point of this section.

**Second integral derivatives**
(`python/generativeqc_compiler/integral/second_derivatives.py`,
`docs/developer/second_integral_derivatives.md`)

Supplies S/T/V and four-center Coulomb second derivative **integral primitives**
with a fixed external weight, in `raw_hessian`, `weighted_hessian` and
`weighted_hvp` forms. Its own scope note states that external weights,
directions and primitive parameters are fixed, that the provider is unscreened,
and that **electronic response and molecular Hessian assembly are excluded**.

The caller therefore owns, and must fold itself:

- the density and energy-weighted-density values that become the fixed weights;
- every orbit/multiplicity factor — a per-tile weight is not restricted to a
  triangular domain and the provider applies no HF density formula;
- all signs and prefactors (the output name never changes a sign);
- basis-representation conversion for spherical inputs.

**Shared orbital response**
(`tools/generativeqc_response/`, `docs/developer/response.md`)

Supplies the matrix-free CPHF operator (`RHFResponseOperator`), a true-residual
Krylov solver with multi-RHS strategies, and two independent oracles
(`explicit_rhf_response_matrix`, `finite_rotation_jvp`). It constructs **no
right-hand side**: `docs/developer/response.md` assigns nuclear-perturbation RHS
construction to the caller. The Hessian path reuses that operator and adds no
second response solver.

The shared response layer now also has an explicit direct-CUDA J/K adapter,
`CudaDirectJKBackend`; see [response backend boundaries](response.md#backend-boundary).
It does not change this document's CPU-only molecular Hessian scope. Its
AO/MO transforms and Krylov solve remain host-orchestrated, and nuclear
directional RHS, complete HVP assembly and device-resident execution remain
outside this bounded scope.


**First derivatives** (`docs/developer/one_electron_derivatives.md`), used to
build the response RHS:

- one-electron raw tensors, `build_one_electron_derivative_ir(..., weighted=False)`
  yields a `RawBlock` with layout `(center, xyz, *tensor_indices)`;
- four-center ERI first derivatives exist only as a **weighted contraction**
  (`build_weighted_eri_ir`), not as a raw tensor.

## Term map

Writing the closed-shell RHF energy as

```text
E = E_nuc + Tr[P h] + ½ Tr[P G(P)]
G(P)_μν = Σ_λσ P_λσ [ (μν|λσ) - ½ (μλ|νσ) ]
P = 2 C_occ C_occᵀ
W = 2 Σ_i ε_i C_μi C_νi      (energy-weighted density)
```

the Hessian `H_{R R'} = ∂²E/∂R∂R'` splits into a **skeleton** part, taken with
the density and the orbital coefficients held fixed, and a **relaxation** part
carried by the orbital response.

### The two-electron weight, derived rather than inspected

Expanding the two-electron energy once gives

```text
E_2 = ½ Σ_{μνλσ} P_μν P_λσ (μν|λσ)  −  ¼ Σ_{μνλσ} P_μν P_λσ (μλ|νσ).
```

Renaming the dummy indices in the exchange sum so that its ``(ac|bd)`` becomes
``(μν|λσ)`` turns ``P_ab P_cd`` into ``P_μλ P_νσ``, which puts both terms over
the same integral:

```text
E_2 = Σ_{μνλσ} [ ½ P_μν P_λσ − ¼ P_μλ P_νσ ] (μν|λσ)  =  Σ_{μνλσ} W2_μνλσ (μν|λσ).
```

``W2`` is a **four-index** integral weight and is a different object from the
two-index energy-weighted density ``W`` defined above; the two are deliberately
given distinct names so a reader never has to infer which one appears in a
formula. The same distinction applies to the weight slot in the table below,
which is written out rather than abbreviated.

**The outer ``½`` is already inside ``W2``.** Writing the skeleton as
``½ Σ W2 ∂²(μν|λσ)`` on top of this ``W2`` would halve both the Coulomb and the
exchange contribution — the row below therefore carries no further factor. The
folding is implemented as ``two_electron_weight`` in
:mod:`tools.generativeqc_hessian.weights` and checked against a direct
``½ Tr[P G(P)]`` evaluation, so the factor is verified where it is consumed
rather than only asserted here.

| # | Term | Form | Supplier |
|---|---|---|---|
| 1 | Nuclear repulsion | `∂²E_nuc/∂R∂R'` | caller, closed form |
| 2 | One-electron skeleton | `Tr[P ∂²h/∂R∂R']` | `build_one_electron_second_ir`, families `overlap`/`kinetic`/`nuclear_attraction`, `weighted_hessian`, provider weight = `P` |
| 3 | Overlap (Pulay) skeleton | `-Tr[W ∂²S/∂R∂R']` | same provider, `weighted_hessian`, provider weight = `-W` (negated **energy-weighted density**) |
| 4 | Two-electron skeleton | `Σ_{μνλσ} W2_μνλσ ∂²(μν|λσ)/∂R∂R'` with `W2_μνλσ = ½ P_μν P_λσ - ¼ P_μλ P_νσ` (no further factor; see the derivation above) | `build_eri_second_ir`, `weighted_hessian`, provider weight = `W2` |
| 5 | Nuclear-perturbation RHS | `b[i,a]` includes the frozen-P Fock derivative, overlap metric connection, and its induced density/Fock response (defined below) | caller: raw `∂h/∂R` and `∂S/∂R`, weighted ERI first derivatives, and the shared J/K backend |
| 6 | Orbital response | solve `A u = -b` | `RHFResponseOperator` + `solve_many` |
| 7 | Relaxation contribution | `u` combined with first derivatives of h, S, and the ERIs | caller |

Terms 2–4 are the "skeleton": they use the *second* derivatives of the
integrals with the density frozen, and they are exactly the shape the
[second-integral provider](second_integral_derivatives.md) emits. Terms 5–7 are
the "relaxation": they exist because the
coefficients depend on the geometry, and they are what `docs/developer/response.md` hands
to its callers.

**Component separation is a deliverable, not a debugging aid.** Terms 1–4 and
terms 5–7 are accumulated and reported separately, so a missing contribution
shows up as an isolated component error instead of a plausible-looking total.

### The moving AO metric in the nuclear RHS

Nuclear displacements change the AO overlap. The frozen-density derivative
`Cᵀ [h^R + G^R(P)] C` alone is therefore not the CPHF right-hand side.
One explicit convention, shared with the orbital-response layer, is the symmetric metric gauge:
write `C^R = C[-½ S_R + X]`, where `S_R = Cᵀ (∂S/∂R) C`,
`X[a,i] = x[i,a]`, and `X[i,a] = -x[i,a]`. With the MO occupation matrix
`D = diag(2_occ, 0_virt)`, the known metric density response and RHS are

```text
P_metric^R = -½ C (S_R D + D S_R) Cᵀ
b[i,a] = { Cᵀ [h^R + G^R(P) + G(P_metric^R)] C }_ai
         - ½ (ε_a + ε_i) (S_R)_ai
A x = -b
```

Here `G^R(P)` differentiates the integrals at fixed AO density, whereas
`G(P_metric^R)` applies the ordinary J/K map to the known density connection.
The response operator supplies only the remaining rotation-induced density
response. The relaxation assembly must also retain the known metric terms;
neither the overlap second derivative in term 3 nor the rotation solution alone
replaces them. The analytic assembly must check this complete RHS and metric
contribution against displaced references before claiming an analytic Hessian.

## Conventions to pin down, and how

Three layers meet here with independently chosen conventions, which is the
highest-risk part of the analytic Hessian:

- The second-integral provider carries `output_sign` on the consumer and
  `sign` / `prefactor` on the weight descriptor. The output name alone never
  changes a sign.
- The shared orbital-response layer stores vectors in occupied-major/virtual-minor
  order `x[i,a]`.
  The linear solver receives `-b` for the `A x = -b` convention above; the
  sign is applied once at the caller boundary.
- **W** above is the energy-weighted density in the same doubled-occupation
  convention as `P = 2 C_occ C_occᵀ`.

Two further conventions are fixed by position, not by symbol, and must be
carried through assembly explicitly:

- **Hessian axes.** The second-integral provider emits
  `(center_row, xyz_row, center_column, xyz_column)`
  in requested mathematical-center order, *not* physical-atom order. The
  center→atom mapping (which also handles several mathematical centers sharing
  one atom) is applied through the caller's chain rule, and translation recovery
  is already performed inside the generated kernel.
- **Sign of a reported force.** Native forces are `-dE/dR`. The numerical oracle
  below compares against the *gradient*, so the conversion happens once, at a
  named boundary.

These are pinned by component-wise finite-difference checks rather than by
overall numerical agreement, because a wrong sign or factor in one term can
otherwise cancel against another.

## Nuclear response RHS

The nuclear-RHS boundary is ``build_stationary_nuclear_rhs``. It consumes the MO forms
of the frozen Fock derivative, overlap derivative, and the Fock response to
the known metric density connection, then returns ``b[i, a]`` in the
occupied-major/virtual-minor layout required by the response solver. The metric Fock input is
mandatory, and the caller passes ``-b.reshape(-1)`` to solve ``A x = -b``.
``metric_density_response_mo`` exposes the corresponding
``-1/2 (S_R D + D S_R)`` connection with closed-shell occupations.

This keeps the orbital-response solve and AO integral derivative construction
outside the helper; omitting either the metric density/Fock term or the
energy-gap overlap term is rejected by the component tests rather than hidden
inside a default.

## Frozen skeleton assembly

The frozen-skeleton assembly boundary is
``tools.generativeqc_hessian.assemble_frozen_skeleton``. It accepts the nuclear,
one-electron, overlap/Pulay, and folded two-electron second-derivative
components in the canonical ``(atom, xyz, atom, xyz)`` layout, validates that
they are finite and shape-compatible, and returns each component alongside
their raw sum. The overlap component must already carry its negative Pulay
sign, and the two-electron component must already contain the density-folded
``1/2`` and ``1/4`` factors; the assembler applies no hidden prefactors.

The result reports ``includes_response: false``. Orbital-response RHSs and
relaxation terms remain a separate implementation boundary for the complete
analytic Hessian and are not substituted with zero arrays.

## Numerical oracle

The numerical oracle supplies a finite-difference-of-analytic-gradient Hessian: central
differences of the *analytic energy gradient* over nuclear coordinates, at
several step sizes, with no best-step selection. It is clearly labelled a
numerical Hessian and is an oracle and early utility — it does not constitute
analytic Hessian support.

It is independent of the analytic skeleton and relaxation assembly in the useful
direction: it depends
only on the analytic first derivatives, so an error shared between the skeleton
and relaxation assembly cannot hide from it.

## Failure behaviour

Unsupported requests fail explicitly rather than substituting a lower-level
result. A full-Hessian request that cannot be expressed within the provider's
tile bounds is rejected; an unsupported method, basis, or backend combination
is reported as unsupported rather than silently answered with an
HF or energy-only quantity.

## Independent semi-numerical reference

`tools.generativeqc_hessian.reference` supplies a tiny CPU oracle with an independent
dense CPHF solve and finite-difference first/second integral derivatives. It
requires optional PySCF, all-electron closed-shell RHF, Cartesian AOs, at most
18 AOs and four atoms, and a nonzero occupied/virtual gap. Invalid steps,
unsupported molecules, unconverged SCF references and failed response solves
raise errors. It is imported explicitly; importing the Hessian weight/RHS
helpers does not require PySCF.

This reference does **not** supply the analytic provider chain. That integration must consume generated second-integral
blocks and the shared response operator/solver. The dense reference stays
independent so it can test that future implementation. The occupied CPHF block
is fixed by the metric gauge, and its induced density contributes to the virtual
response. `_first_order_mo1_e1_vir_only` implements the equivalent reduced
(nvir, nocc) solve: the known occupied metric response is eliminated into the
right-hand side as `b_v - F_vo b_o`. Independent dense full/reduced regressions
compare orbital response, occupied-energy response and the assembled Hessian
for H2, water and the multi-virtual d-shell fixture. These tests establish the
need to include the occupied metric contribution, not a need to iterate the
redundant full response space.

`System.derive()` differences fresh-molecule integrals. `hessian_components()`
returns nuclear, core, overlap/Pulay, two-electron and relaxation contributions.
With energy-weighted density `W = 2 sum_i eps_i C_i C_i^T`, the full-coordinate
Pulay skeleton is `-Tr[W S_RR]`; the complete coordinate derivative already
includes both AO slots. `hessian_total()` evaluates both atom orders without
symmetrizing the result. Its layout is `(atom, atom, xyz, xyz)` (PySCF convention),
and its units are Eh/Bohr². Transpose to `(atom, xyz, atom, xyz)` before using the
existing skeleton/diagnostic helpers.

Reproduce the reference gates with:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=python:. \
  python tools/hessian_examples.py --case h2,water --output /tmp/hessian-reference.json
```

The driver retains the full basis/geometry and source hashes, compares against
PySCF's analytic Hessian (5e-6 absolute tolerance), total-energy differences
(5e-4), and all three analytic-gradient difference steps (2e-4 each). It also
gates raw symmetry, translation, component sums and the omitted-relaxation
negative case; any failed gate produces a nonzero exit status. H2 uses STO-3G;
water uses a **custom 12-AO O(s,p,d) + H/STO-3G stress basis**, with five occupied
and seven virtual orbitals. The tests additionally cover genuine 7-AO water
STO-3G. No complete-method performance or generated-provider claim is made.

See the [reference-boundary rationale](../../.agents/notes/implemented/numerics/2026-09-17-hessian-reference-boundary.md).

## Bounded native CPU analytic RHF integration

`NativeRHFState` and `analytic_hessian` provide a native-input tools integration
for **at most 12 Cartesian AOs and four atoms**, with a closed-shell, all-electron,
conventional unscreened RHF reference. The supported integral primitives cover
s/p/d/f; end-to-end default tests qualify H2 and STO-3G water, while the 12-AO
custom d-shell case is an explicitly requested slow test. This is not a public
production-size Hessian, CUDA Hessian, DFT/DF/ECP/UHF Hessian, or molecular HVP
capability. Those remain outside this bounded tools domain.

### State and derivative ownership

The calculation side requires no PySCF installation and imports no Hessian
reference oracle. The chain is:

1. `NativeSource` owns the native geometry/basis and integral source.
   `export_rhf` runs the existing native CPU RHF solver and exports a checked
   immutable `ReferenceSnapshot`. Its existing small-system bridge canonicalizes
   the final Fock with NumPy on the CPU and records the measured physical/density
   residuals; it is not a GPU-resident or generated SCF implementation.
2. `NativeRHFState` binds that same snapshot to its live source. Geometry, basis,
   representation, Hamiltonian, electron count, dimension, and source lifetime
   are checked. Hessian helpers do not rerun SCF or manufacture convergence data.
3. `first_order.generated_first_order` obtains S/T/V and ERI first derivatives
   from the existing compiler DAGs. The explicit CPU first-component adapter
   emits bounded Cartesian component subsets and streams primitive contractions
   through the native runtime template. It introduces no new integral recurrence.
4. ERI first derivatives are immediately contracted with the fixed reference
   density into the frozen-Fock perturbation. Nuclear-attraction operator-center
   motion and all basis-center motions are accumulated onto physical atoms.
   No molecular `3N * NAO^4` first-derivative tensor is retained.
5. `build_stationary_nuclear_rhs` constructs the symmetric-gauge RHS, including the
   known metric-density Fock term. `RHFResponseOperator` / true-residual
   GMRES uses `NativeJKBackend`, not the dense AO response oracle.
6. The explicit second-derivative skeleton uses generated second-integral providers.
   Two-electron energy weights are folded per shell quartet rather than stored
   as a molecular four-index tensor. Nuclear repulsion is closed-form.
   Relaxation evaluates every ordered atom/axis pair independently; raw symmetry
   is checked without copying one triangle onto the other.

The known occupied response is `U_ij = -S_ij/2`; the virtual response is
`U_ai = x_ia.T - S_ai/2`. Exact elimination of the known occupied block is
algebraically equivalent to the full redundant reference solve. It is the
occupied metric contribution, not redundant iteration, that must be retained.

### Usage and resource boundaries

```python
from tools.generativeqc_posthf.sources import NativeSource
from tools.generativeqc_hessian import NativeRHFState, analytic_hessian

with NativeSource([(1, (0, 0, 0)), (1, (0, 0, 1.4))], basis="sto-3g") as source:
    state = NativeRHFState.from_source(source, tolerance=1e-12)
    components = analytic_hessian(state)
    hessian = components["total"]  # (atom, atom, xyz, xyz), Eh / Bohr**2
```

The caller owns `source` lifetime and must keep it open while evaluating a
Hessian. State-bound first-order matrices are cached as immutable arrays;
a changed geometry requires a new source/state. Compiler artifacts are cached
under `.artifacts` by default; pass `cache=...` to `from_source` to choose a
separate writable location. A C++ compiler is required for the generated kernels.

First-component records and component outputs have an explicit numeric budget.
The complete tools integration still retains all coordinate H1/S1 and response
vectors, the full molecular Hessian, and the existing tiny native SCF workspace.
It does not claim a global memory-budgeted production assembly or a
matrix-free molecular HVP. Python orchestration and cold compilation can be
expensive; no performance advantage is asserted.

An optional supplied `relax` tensor must be finite, real and exactly
`(natoms, natoms, 3, 3)`. It is a diagnostic component override, not evidence
that a native electronic-response solve occurred. Unsupported state domains and
closed/mismatched sources fail before derivative-provider execution.

### Verification

`tests/python/test_hessian_analytic.py` checks the following separately:

- A fresh-process test blocks imports of PySCF and the semi-numerical Hessian
  reference, and forbids the dense native derivative and dense AO response
  oracles while running the complete native H2 chain.
- Generated frozen-Fock/overlap perturbations are compared against an independent
  native derivative oracle used only on the assertion side.
- The final Hessian and individual components are compared with optional external
  PySCF analytic and finite-difference references at the same exact basis records.
- Three-step directional differences of GenerativeQC analytic forces independently
  test the total Hessian; raw symmetry and per-axis translation identities are
  checked before any presentation operation.
- Wrong relaxation tensors, out-of-domain sizes, unrelated references, repeated
  SCF attempts, and closed sources are explicitly tested. The earlier reduced
  CPHF regression still verifies orbital, occupied-energy and Hessian equivalence.

`tests/python/test_first_derivatives_native.py` separately checks generated
primitive components, Cartesian normalization and coincident-center scatter,
metadata/resource rejection, late-chunk failure isolation, and native output
publication. PySCF-dependent comparisons may skip when the optional oracle is
not installed; the no-oracle native test must not skip for that reason.

See the [native first-order source decision](../../.agents/notes/implemented/numerics/2026-09-19-hessian-native-first-order-sources.md)
for the superseded PySCF-backed integration design and its replacement.

## Directional nuclear RHS and density response

`directional_rhf_response(state, direction, jk_backend="cpu" | "cuda")`
implements one nuclear perturbation without retaining every coordinate's
H1/S1 matrix. The input has shape `(atom, xyz)` and its magnitude is preserved.
The first-integral adapter contracts each shell's mathematical-center gradient
with the corresponding physical direction, including repeated atom slots and
the independent nuclear-attraction center. It accumulates only two `(AO, AO)`
matrices: the frozen-density Fock derivative and overlap derivative.

The same `solve_stationary_nuclear_perturbation` helper now serves this direction and
the existing complete-coordinate CPU Hessian assembly. It includes the known
metric-density Fock response, solves the nonredundant CPHF problem once, and
retains the occupied metric response and full occupied-energy response block.
The returned response includes occupied coefficient derivatives, the complete
AO density derivative and the energy-weighted-density derivative. In
particular, the occupied-energy response cannot be replaced with only its
diagonal or omitted from the latter.

```python
from tools.generativeqc_hessian import NativeRHFState, directional_rhf_response
from tools.generativeqc_posthf.sources import NativeSource

with NativeSource([(1, (0, 0, 0)), (1, (0.1, 0.2, 1.4))]) as source:
    state = NativeRHFState.from_source(source)
    result = directional_rhf_response(
        state, [[0, 0, 0], [0.1, 0.2, 0.3]], jk_backend="cuda"
    )
    dP = result.response.density_derivative
    dW = result.response.energy_weighted_density_derivative
```

This remains a **small-system tools integration** under `NativeRHFState`'s
12-Cartesian-AO/four-atom, all-electron conventional RHF boundary. It does not
remove that size limit, expose a Calculator derivative API or produce `Hv`.
First-integral execution defaults to the existing generated CPU path.
`first_backend="cuda"` plus an explicit `first_compiler` instead runs generated
S/T/V/four-center derivatives, direction contraction, density weighting and
AO-matrix accumulation on CUDA. Direction and density are uploaded once to a
shared accumulator; only the final H1(v)/S1(v) matrices are downloaded.
`jk_backend="cuda"` independently sends all metric/CPHF/final-response J/K
actions to the exact unscreened CUDA provider, without a CPU or DF fallback.
AO/MO transformations and Krylov work still remain host-side, so selecting both
CUDA providers is not a complete GPU-resident response/HVP claim. No performance
promotion or global peak-memory bound follows from those selections. The
[directional CUDA provider](first_directional_derivatives.md) documents its
compiler, ownership, memory and numerical boundaries.
Diagnostics report actual residency, reference/operator identity, the single
RHS/solve, input-matrix storage, solver controls and residuals. The CUDA plan's
retained-allocation budget and the solver workspace budget remain separate.

Direction arrays and published numeric results are detached and immutable.
Invalid directions, wrong state/operator identity, closed sources, failed
provider work and nonconverged or workspace-limited solves do not publish a
partial result. No reference-engine derivative or fresh SCF solve occurs inside
the directional consumer; displaced SCF solves are used only in its independent
finite-difference tests.

`tests/python/test_hessian_directional.py` checks generated inputs against the
independent native integral derivative oracle, three-step finite differences
of frozen Fock/overlap and reconverged density/energy-weighted density, occupied
metric identities, translation/linearity, omitted-metric negatives and failed
call recovery. Device qualification additionally runs
`tests/python/test_hessian_directional_cuda.py` with
`GENERATIVEQC_RESPONSE_CUDA_TEST=1` inside a finite Slurm allocation. It forbids CPU
J/K and all-coordinate/dense-input fallbacks and checks the CUDA-assisted
response against independently reconverged density differences.

The complete conventional-RHF HVP consumes exactly these directional
density/energy-weighted-density responses. `rhf_hvp` uses
`weighted_hvp` programs for the core, overlap/Pulay and two-electron skeleton,
adds the direct nucleus-nucleus HVP, and contracts generated first derivatives
against `D1(v)` / `W1(v)` for electronic relaxation. The result is raw
`H @ v`; no post-hoc symmetry projection is applied. Bilinear symmetry,
parity with the native dense assembly, and independent three-step
reconverged-gradient
checks are in `tests/python/test_hessian_hvp.py`. The native dense assembly
shares the common response solver, so parity alone is not an independent response
gate.

Several directional H1/S1 pairs can be prepared at once. `rhf_hvp_many` binds
them to one shared RHF response operator and
uses `solve_many` with sequential, blocked or recycled strategy.
The solver workspace is combined with a conservative retained numeric-storage
bound; insufficient block budget fails before first-integral work.
With `jk_backend="cuda", response_execution="cuda-resident"`, all three
strategies keep iterative response vectors, block bases and retained recycling
vectors on device. `response_device_budget_bytes` jointly limits the prepared
J/K allocation and response arena; both are charged to the response phase of
`total_budget_bytes` before first-integral work. Diagnostics publish the exact
resident identity, raw transfer/synchronization/action counters and separate
response action/orthogonalization/recycling times. RHS preparation, final
response reconstruction and the independently selected first/second derivative
consumers retain their declared execution. This option also passes through
`rhf_hessian` to its bounded blocks. The opt-in resident block tests and the
consumer benchmark additionally compare complete HVPs with PySCF's analytic
RHF Hessian using identical geometry and shell primitives, independently
converged SCF and external CPHF/integral derivatives (1e-9 maximum absolute
error for H2). Native dense assembly remains a separate parity check. PySCF
is an optional validation dependency, never part of the production endpoint.
See the
[shared resident multi-RHS decision](../../.agents/notes/implemented/numerics/2026-09-20-resident-multirhs-response.md).

rhf_hessian applies canonical atom/xyz unit directions in bounded blocks and
stores each returned Hv as one raw Hessian column. It never silently returns a
diagonal or partial matrix. Full-output storage is reserved before the first
block, raw symmetry is reported without post-hoc symmetrization, and block
diagnostics retain each multi-RHS strategy/workspace/action record. The block
inventory includes transform/validation scratch, stacked components and immutable
publication copies. The full assembler separately charges its canonical-direction
buffer, releases each completed block before starting the next, and reserves the
three-matrix peak of raw-symmetry evaluation (which also covers immutable output
publication). `complete_numeric_peak_bound_bytes` reports the maximum of assembly
and output-publication phases rather than hiding those lifetimes inside the solver
workspace. The default block size is `min(4, 3*natoms)`, including single-atom
states; callers can choose any explicit block size from one through 3*natoms.

These matrix-free HVP paths remain within the declared small-system
conventional-RHF tools domain. The resident response path keeps response
vectors, orthogonalization, operator AO/MO transforms and direct J/K actions on
device under the existing GMRES controller. The CUDA relaxation backend
adds an independently selectable generated CUDA first-integral contraction.
With a host response, `relaxation_backend="cuda"` and an explicit
`relaxation_compiler` upload solved D1/W1 and reference P0 once per direction.
When combined with `response_execution="cuda-resident"`, the converged resident
rotation vector is instead consumed before host publication: the existing
resident RHF response owner reconstructs D1/W1 on device, the generated
first-gradient accumulator imports those two AO matrices device-to-device, and
only the static P0 weight is uploaded from host. Both paths evaluate the same
generated S/T/V/four-center derivative contractions and download only the final
`(natoms,3)` relaxation vector. CPU remains the default and no silent fallback
is permitted.

The frozen-skeleton second-integral HVP consumer is independently
selectable with `second_backend="cuda"` and an explicit `second_compiler`.
It reuses the generated bounded second-derivative runtime: shell primitive and
fixed-weight records are streamed to device storage and S/T/V/four-center second
derivatives are contracted there. The ordinary path publishes only compact
coordinate HVP tiles. With `assembly_backend="cuda"`, those compact tiles are
instead consumed synchronously from device storage and scattered directly into a
bounded molecular HVP accumulator. Generated CUDA relaxation contributes its
final Cartesian vector device-to-device and the nucleus-nucleus HVP is evaluated
in the same accumulator. Scalar and multi-RHS callers therefore publish only the
final HVP, not its five scientific component vectors.

For bounded full Hessians, `assembly_backend="cuda"` copies each validated final
HVP column device-to-device into a column-major matrix owner. Intermediate block
HVPs are not downloaded; after every block succeeds the raw full Hessian is
downloaded once. The raw symmetry check still occurs on the published matrix and
no post-hoc symmetrization is applied. CPU/host assembly remains the default and
all CUDA providers/compilers are explicit; unsupported combinations fail closed.

The installed semilocal RKS HVP/full-Hessian consumer reuses the same
CUDA second-derivative provider as an independently selectable mixed-backend
stage. `second_backend="cuda"` requires an explicit `CudaCompilerAdapter`; the
one-electron, Coulomb and overlap/Pulay fixed-weight second-integral HVP tiles
execute on CUDA and only compact coordinate HVP tiles return to the host.
The response-weight first-integral contractions, CPKS/XC mixed geometry,
nuclear term and molecular assembly remain host-owned here. Therefore
this mixed-backend stage is **not** a complete device-resident CUDA DFT Hessian
(public CUDA `Calculator` DFT Hessians use the linked native AOT endpoints
documented in [Hessians](../user/hessians.md#supported-methods)). CPU remains
the default and CUDA selection never falls
back to the CPU second-integral compiler.
This is a **device-final-assembly** path, not a claim that every Hessian stage is
device-resident. Directional H1/S1 are still published to host, nuclear-RHS and
metric preparation remain host-owned, projected GMRES least-squares/scalars are
host-controlled, and compatibility response publication is retained. Resident
through final assembly is D1/W1 consumption for CUDA relaxation,
compact second-integral HVP outputs, the nuclear HVP, the molecular HVP sum and,
when requested, full-Hessian column assembly. Diagnostics separately report
provider and accumulator storage; they are not a combined SCF/compiler/CUDA
context global peak. Production-size qualification, a public Calculator Hessian
endpoint and DFT Hessians remain separate. See the
[directional response decision](../../.agents/notes/implemented/numerics/2026-09-19-directional-rhf-nuclear-response.md),
[matrix-free HVP decision](../../.agents/notes/implemented/numerics/2026-09-19-rhf-matrix-free-hvp.md),
[bounded block-Hessian decision](../../.agents/notes/implemented/numerics/2026-09-19-rhf-block-hessian.md),
[CUDA relaxation decision](../../.agents/notes/implemented/numerics/2026-09-20-rhf-cuda-relaxation.md),
[CUDA second-integral HVP decision](../../.agents/notes/implemented/numerics/2026-09-20-rhf-cuda-second-hvp.md)
and [CUDA final-assembly decision](../../.agents/notes/implemented/numerics/2026-09-21-rhf-device-final-assembly.md).


For explicit CUDA first-source qualification, add these arguments to the
`directional_rhf_response` example above:

```python
from pathlib import Path
from generativeqc_compiler.common.cuda_adapter import CudaCompilerAdapter
from generativeqc_compiler.common.cuda_target import cuda_target_info

# Select the actual installed toolkit and target; compilation does not probe GPUs.
compiler = CudaCompilerAdapter(Path("/path/to/nvcc"), cuda_target_info("sm_120"))
# Within the live source/state scope:
result = directional_rhf_response(
    state, [[0, 0, 0], [0.1, 0.2, 0.3]],
    first_backend="cuda", first_compiler=compiler, jk_backend="cuda",
)
```

`tests/python/test_hessian_first_cuda.py` checks the generated device sources
against independent native first-integral derivatives and three-step displaced
native Fock/overlap/density/energy-weighted-density differences. It forbids the
CPU first-derivative interpreter, dense derivative inputs and CPU J/K on the
CUDA execution side. `tests/python/test_first_directional_cuda.py` independently
checks a selected f-shell contraction, repeated centers, signed weights, runtime
compatibility, invalid/partial records, nonfinite arithmetic and failed-call
recovery. Run these opt-in tests under a finite GPU allocation with
`GENERATIVEQC_RESPONSE_CUDA_TEST=1` and the selected `nvcc` on `PATH`.

`tests/python/test_hessian_relaxation_cuda.py` separately qualifies the generated
weighted-gradient relaxation consumer on a real NVIDIA device. It compares the
CUDA contraction with the independent CPU shell-local contraction, forbids CPU
relaxation substitution inside a CUDA-selected complete HVP, checks multi-RHS
and full-Hessian composition, and requires zero raw derivative/intermediate
matrix downloads. A matching CUDA Compute Sanitizer memcheck is an additional
runtime gate; it is not a substitute for the numerical comparisons.

`tests/python/test_hessian_second_cuda.py` qualifies the separately selectable
second-integral path. It compares core/Pulay/two-electron HVP components
against the CPU generated provider, forbids construction of a CPU compiler in a
CUDA-selected complete HVP, propagates the backend through multi-RHS/full-Hessian
assembly, and checks that execution reports packed-record uploads and contracted
tile downloads but no raw Hessian/intermediate-matrix downloads.
