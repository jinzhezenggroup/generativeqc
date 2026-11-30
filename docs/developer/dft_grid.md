# Atom-centered grids and spatial AO jets (DFT01)

`generativeqc_compiler.dft` is the compiler-side grid/AO/density interface installed beside the runtime.
It provides CPU quadrature, native CPU/CUDA AO derivatives and spin density
features for later XC/SCF consumers. It registers no DFT method, XC functional,
nuclear gradient or Hessian. Use `PYTHONPATH=.:python` and a built native
library. PySCF is needed only to regenerate independent fixtures.

## Exact grid prescription

`GridSpec(version=1)` records every numerical rule:

| Field | Default meaning |
| --- | --- |
| Radial rule | 48-point Gauss–Legendre in `t∈(0,1)`, `r=R*t/(1-t)` |
| Radial weights | `r² dr = R³*t²/(1-t)^4 dt` |
| Angular rule | 16-point Gauss–Legendre in `cos(theta)` × 32 equally spaced azimuths |
| Angular weights | `w_polar*2π/n_azimuth`, summing to `4π` |
| Element radii | Exactly 1 Bohr; explicit `(atomic_number,R)` overrides |
| Partition | Equal-radius Becke, three compositions of `(3μ−μ³)/2` |
| Coincidence | Pair distances ≤`1e-12` Bohr get equal pair ownership |
| Pruning and screening | Disabled |
| Units and ordering | Bohr; atom, radial, polar, azimuth |

This tensor-product angular rule derives directly from polynomial quadrature;
it is not a Lebedev table. There are no imported angular-table or empirical
radius licenses and no runtime downloads. The partition follows A. D. Becke,
J. Chem. Phys. 88, 2547 (1988), with no heteronuclear radius correction.
Radius overrides change the radial grid, not the partition. All these choices
participate in the identity; an opaque accuracy level is insufficient.

## Production grid policy

`GridSpec(version=1)` remains the exact reference/fixture contract above. Production
KS defaults are resolved separately by the compiler-side `GridPolicy` into a
fully explicit `GridSpec(version=2)` before native execution. Modern LDA and
PBE/GGA use a 54×16×32 standard profile. `grid_accuracy="tight"`, and
the fixed-topology first-derivative profile, use 64×20×40 for LDA and 72×24×48
for GGA. Partition iterations remain three; pruning and screening remain
explicitly disabled so derivative topology does not change under response.

Production radii are the pinned `covalent_radius_bohr` values extracted from
`upstream/xtbloom/2cbdf1db8661ccbd5cb7d3d4bfc868a848cbbff3/gfn1.json`. Their derived-table SHA-256 and upstream revision provenance
is attached only when the complete concrete v2 spec exactly matches a canonical
`GridPolicy` result. A user-constructed or deserialized v2 spec whose points,
radii or topology differ is identified as `explicit-grid-v2` and does not claim
xTBloom upstream provenance. The pinned table currently covers atomic numbers
1–86. A version-2 grid must carry a positive radius for every element it uses;
unsupported elements fail closed instead of silently receiving 1 Bohr.
LDA and PBE/GGA are the qualified version-2 policy families. Explicit
`GridPolicy.resolve` requests for meta-GGA/r2SCAN, VV10 or hybrids fail closed
until separately qualified. The KS options resolver preserves the already
qualified r2SCAN RKS/UKS default as `GridSpec(version=1)` when no explicit grid
is supplied and `grid_accuracy="standard"`. A nonstandard r2SCAN accuracy
profile requires an explicit `GridSpec`; this compatibility path does not
qualify r2SCAN for the version-2 production policy.

The resolved version, point counts, partition controls and complete radius table
enter the KS calculation payload and native snapshot identity. Serialization
therefore preserves the resolved contract rather than only an accuracy label.
Native descriptors that omit KS options retain the historical v1 behavior only
as an ABI/reference compatibility boundary; they are not a second production
policy. Production point counts are guarded by `benchmarks/grid_policy_convergence.py`:
independent PySCF SCF plus analytic grid-response gradients first verify that a
96×32×64 v2 reference is stable against 120×40×80, then bound standard/tight
energy and force error together with their deterministic point-count cost. The
PBE gate also retains the historical 48×16×32 candidate as a negative cost/accuracy
control; the promoted 54×16×32 profile adds radial resolution without the prior
18×36 angular-work expansion. See the [grid-policy decision](../../.agents/notes/implemented/architecture/2026-09-20-production-grid-policy.md).

`MolecularGrid` retains radial/angular topology and streams bounded tiles. It
computes normalized ownership using log products. Coincident atoms share
ownership, avoiding duplicate molecular measure. Points move with their owning
centers, and partition weights are recomputed for every new geometry. Tests
cover far-separated, near-coincident and reordered atoms. Partition of unity
alone is not a quadrature accuracy guarantee.

Native CUDA KS preparation constructs its molecular grid with compiler-generated
CUDA quadrature (`xc/quadrature_cuda.py`). The shared small Gauss–Legendre rules
are host inputs. `integral.quadrature` differentiates the Legendre value recurrence
for Newton slopes and the rational/Treutler primals for radial Jacobians. Native
and Python consumers retain their own order/stopping conventions; Python evaluates
whole radial vectors, and CUDA retains each transform once per atom/radial pair.
First/mixed zero-aware partition products are also generated by Graph AD, using
elementary symmetric zero-factor moments without dividing by zero or constructing
a partition Hessian. Atom-pair separations are computed once per geometry and
point-center distances once per tile, with at most 4096 points per tile. Becke
switches reuse the existing scalar graph; log accumulation retains the scalar
reference's pair orientation and ordering. Versions 1/2, radii, coincidence,
normalization and derivative exports share the same prescription.

The native CPU weight-response traversal also consumes these compiler primals:
cached-norm partials, pair coordinates, radius adjustment, smoothing and
log-normalization responses are generated before native sparse incidence and
reduction. Coincident centers, zero norms and clamped switches retain explicit
admission branches rather than evaluating singular scalar partials.

The native owner retains host coordinates, weights and owners for current export
contracts. Device-fused KS additionally retains the exact CUDA-generated
coordinates, partition weights and atomic measures in one immutable full-grid
allocation of five doubles per point. The generated quadrature still downloads the host export once, but XC borrows the resident
device view directly: it neither uploads those host copies again nor reserves a
second full-grid points/weights region in its private arena. Host-unfused KS does
not retain the device view.

The pure `generativeqc_resource_quadrature_cuda_v1` shape bridge reports the
preparation peak: bounded quadrature scratch plus the resident full-grid
allocation that coexists with it. The legacy KS resource ABI keeps its XC slot
as the borrowed private XC arena plus the complete retained grid owner, preserving
the established three-slot planner without duplicating points/weights or omitting
the atomic measures. Each retained KS item contributes this combined persistent
bound; only setup excess is serialized. The native owner reports private XC and
resident-grid bytes separately. Unsupported inputs or failed normalization throw
without a CPU partition fallback. The ordinary `MolecularGrid` constructor remains the
independent CPU reference.
See the [CUDA quadrature decision](../../.agents/notes/implemented/performance/2026-09-23-cuda-molecular-quadrature.md).

### Independent nonlocal quadrature

The public `KsOptions.nonlocal_grid` controls VV10/rVV10 separately from `grid`.
The [Python contract](../reference/python_contracts.md) owns its supported
endpoints and limits. Preparation compares complete normalized prescriptions;
matching point counts alone never select the shared-grid optimization.

A distinct prescription creates a second immutable molecular-grid owner and
sizes the VV10 plan and density-feature arrays from that owner. CUDA reuses the
qualified zero-scaled PBE GGA transport for the secondary density/AO assembly:
VV10 needs only total rho/grad-rho and their GGA pullback, so this transport adds
no PBE energy and does not require WB97M-V component scaling. The physical XC
rule continues to own semilocal energy, potential and electron diagnostics.
Only the separately integrated nonlocal energy and AO potential are added to
the physical Fock model, propagating errors from either source.

The stationary snapshot authenticates both prescriptions and exports exact
secondary points, weights, atom owners and atomic measures. CUDA forces borrow
the token-bound secondary grid and SCF features; the two geometry traversals
share bounded AO scratch, not collocation tasks or active maps. Their separate
partition-response accumulators use the corresponding partition iteration
count and tolerance. Shared-grid execution retains its incumbent combined pass.
See the [independent-grid decision](../../.agents/notes/implemented/numerics/2026-10-19-independent-vv10-grids.md).

`grid.explicit(max_points=...)` is a guarded small-grid exporter. `ExplicitGrid`
stores exact points, weights, owners, provenance and a verified content hash.
The default `identity_version=1` and version-1 JSON import retain the historical
canonical-JSON SHA256 contract. Opting into `identity_version=2` avoids expanding
the quadrature into Python lists merely to establish internal identity. Native
KS snapshot binding selects this typed version, including its zero-retention
budget fallback. `record()` and `write()` still explicitly materialize JSON;
`read()` verifies either version, without silently translating a saved identity.

Version 2 normalizes finite inputs to immutable C-order FP64 arrays. Its SHA256
input is the ASCII hexadecimal `canonical_hash` of the following metadata,
followed by point, weight, and owner buffers in that order:

- `schema="generativeqc.explicit-grid"`, `version=2`, and `order="C"`;
- `points={"shape": [N, 3], "dtype": "<f8", "unit": "bohr"}`;
- `weights={"shape": [N], "dtype": "<f8", "unit": "bohr^3"}`;
- `owners={"shape": [N], "dtype": "<i4"}`; and
- the frozen JSON `provenance` supplied at construction.

Buffers use little-endian IEEE754 binary64 and signed 32-bit owner integers;
owners must remain in `[0, 2**31-1]`. Construction hashes bounded chunks rather
than another full-grid serialization. Input dtype, layout and endianness do not
alter normalized identity; signed zero does. Identity version is an explicit
compatibility domain: equivalent v1/v2 values have different hashes. A typed
identity never substitutes for validating a current native snapshot. Retained
snapshot reuse still compares every current coordinate, weight and owner, and
native geometry, state epoch and derivative contracts remain independently
checked.

Independent tests pass identical unpartitioned atomic data to PySCF, compare
its native partition weights, then compare every AO/feature on identical
points. Separate refinement tests integrate known Gaussian/Slater functions
and molecular densities approaching `Tr(DS)`. No weight or density
renormalization conceals quadrature error.

## Generated moving-grid response

`generativeqc_compiler.xc.grid_response.grid_response_tiles(grid, center_motion,
tile_points=...)` is a **CPU diagnostic/consumer building block**, not a complete
molecular gradient or a native CPU/CUDA force endpoint. It streams the same raw
atomic quadrature as `MolecularGrid.tiles`, then supplies separate point and
partition-weight directional derivatives. Element radial scales, atom ownership
and the unpruned topology are fixed; every partition center moves independently.

The common scalar `Graph` generates norm, Becke-switch, log-product and normalized
quotient JVPs. The CPU interpreter executes those generated roots. Pair reductions
retain log-domain stability and handle exact-zero product factors without
`0 * infinity`. Storage scales with `tile_points * atom_count`; no full
coordinate-by-grid Jacobian is constructed. Native resource-budget integration,
CUDA lowering and full KS assembly are not supplied by this interface.

Each response tile carries its source grid identity, displacement identity and
pair-branch identity, plus immutable `point_motion` and `weight_motion`. These
contract separately with the XC geometry partials. They do not prove that
an SCF state is current, and must not be relabelled as a complete stationary KS
force. The method consumer still owns the A-stage state gates and the remaining
one-electron/Hartree/Pulay/nuclear assembly.

For a multicenter grid, coincident centers at or below `coincident_tolerance`
and exact point/center collisions are rejected by this first derivative domain;
the existing value-only equal-split rule is unchanged. Pair clipping/zero-factor
branches are recorded. A branch identity is a diagnostic, not a proof that an
arbitrary finite displacement stays smooth: displaced validation must inspect
branch changes separately. There is no differentiation through pruning,
screening, radius changes, topology switches or SCF iteration history.

`tests/python/test_grid_response.py` checks point and center sources against
independent value-only finite differences and a 60-digit Decimal direct-product
oracle. It also checks rebuilt molecular weights, point/weight contractions,
translation, permutations, partial tiles, exact-zero factors, source identities
and fail-closed domains. These small fixtures do not assert broad molecule-scale
performance or authorize any public DFT force capability.

Rationale: [generated Becke response note](../../.agents/notes/implemented/numerics/2026-09-19-generated-becke-grid-response.md).

### Mixed moving-grid response

The Hessian mixed-response path reuses the same scalar graph rather than
differentiating the first-response implementation numerically.
`grid_mixed_response_program` generates the primal, two independent JVPs and
their mixed derivative for norm, ratio, Becke switch and log primitives.
`partition_mixed_response` composes
those roots through the normalized Becke product and keeps exact-zero factors
explicit: zero-, one- and two-zero product branches each use their correct mixed
limit. Left/right interchange is checked directly.

`grid_mixed_response_tiles` streams the corresponding first and mixed
partition-weight motions. Raw atom-centred grid points are affine in their owner
center, so point mixed motion is identically zero; no dense
coordinate-by-grid-by-coordinate tensor is formed. Independent tests compare
the mixed result with the finite difference of the existing analytic first
response on rebuilt molecular grids. This supplies the grid/partition geometric
primitive required by a molecular DFT Hessian; it does not by itself publish the
HVP.

### Semilocal XC Hessian bilinear

For LDA/GGA, `ContractionProgram(..., "geometry").mixed_geometry_directional`
combines the AO geometric JVPs with the existing generated XC feature gradient
and feature Hessian. The left direction is geometric; the right direction may
also carry the CPKS density response. For a discrete energy
`E = sum_g w_g e(z_g)`, it evaluates the mixed chain rule from first/mixed
measure motion, left/right/mixed feature motion and `d2e/dz2`. No third XC
feature derivative is required.

The routine returns the four separately auditable contributions from mixed
measure motion, the two measure-feature cross terms and the feature-mixed term.
It owns neither the CPKS solve nor molecular-grid motion policy: those remain
method-level responsibilities. Meta-GGA is fail-closed here because its
density response has not been qualified.

## AO derivative conventions

`dft.ao_axis` differentiates the complete Cartesian Gaussian primal for both
CPU and CUDA. CPU coefficient schedules retain zero-coefficient IEEE arithmetic,
including nonfinite rejection at extreme finite exponents. CUDA lowers the
radial-free polynomial. Both preserve ordinary, non-factorial Cartesian jets
and reuse the shared radial Gaussian rather than differentiating it anew per
jet. Regenerate the packaged CPU asset with `tools/generate_ao_axis.py`.

`NativeAO` owns normalized shell state after the original system handle is
released. Primitive normalization and real-spherical transformations come
from `src/molecule/basis.cpp`. Cartesian AOs use CCA/libcint order; spherical
d/f AOs use the existing PySCF real-harmonic order. Public through-f bases are
supported; higher angular momenta fail explicitly.

Output is `[jet,point,AO]`. `jet_indices(order)` enumerates ordinary spatial
derivatives through order zero, one, two or three:

```text
0: value
1: x, y, z
2: xx, xy, xz, yy, yz, zz
3: xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz
```

There is no factorial scaling. Mixed derivatives occur once; contractions
with a full symmetric Hessian must supply off-diagonal multiplicities.
Spatial differentiation holds centers fixed. Moving a basis center at a fixed
point gives minus its spatial derivative. Moving a grid owner translates its
points. Physical-atom motion can affect both and the partition.
`directional_ao_jets` applies the exact relative-coordinate chain rule to
existing jets without materializing an AO Jacobian. It consumes one additional
spatial derivative order, so LDA/GGA Hessian geometry can use the existing
through-order-3 native jet domain. The grid building blocks above supply
point/partition first and mixed motion; complete stationary HVP assembly remains
a method-level responsibility.

The compiler differentiates the Gaussian primal, then collects polynomial
coefficients for CPU or removes the common radial factor for CUDA. Powers can
reach six for differentiated f functions without exposing a new public basis
angular momentum. Exact exponential underflow contributes zero. No AO
magnitude cutoff is applied, and nonfinite outputs fail explicitly.

The host `AoBasis` evaluator groups adjacent selected records sharing an atom
and primitive range, in chunks of at most ten components. Each group reuses
displacement, radial exponentials and requested axis polynomials while retaining
each jet's primitive/expansion-term accumulation and axis multiplication order.
Scratch is bounded by the through-f/order-three domain, independent of grid and
molecule size; no full-grid cache is required. Indexed selections are applied
before grouping, so omitted AOs are not evaluated to fill a shell. The same
evaluator serves RKS, UKS and spatial derivative consumers.

Conservative pre-AO region envelopes use the same Gaussian primal's sparse AD
coefficient operator. Absolute contributions are propagated before cancellation;
they are not replaced by absolute coefficients of a simplified final jet.
Upward-rounded products/sums, downward-rounded Gaussian exponents, underflow
guards and overflow-retain admission remain separate from polynomial AD.
CUDA compresses the bounded operator into verified affine bands, avoiding
per-coefficient table loads in the discovery kernel.

## Native CUDA AO work reuse

Native CMake builds enable `GENERATIVEQC_CUDA_AO_RADIAL_REUSE=ON` by default.
The generated four-jet (value/gradient) and ten-jet (through-Hessian) kernels
share each primitive's radial exponential and identical one-dimensional axis
derivative expressions. Cartesian/spherical expansion, multiplication and
accumulation order remain unchanged. Both SCF collocation and native force
grids use this generated schedule. One-jet and twenty-jet requests retain the
scalar fallback.

Configure `-DGENERATIVEQC_CUDA_AO_RADIAL_REUSE=OFF` to build the scalar schedule
explicitly. Generated-source identities distinguish the two variants. The
Python compiler/JIT API still defaults to the scalar schedule; its explicit
`ao_radial_reuse=True` selector opts into the same reusable kernel family.

## Default spatial XC execution order

Device-fused semilocal KS with resident quadrature and admitted local AO maps
defaults to a private spatial permutation. Large strict-FP64 restricted
owners with semilocal XC, at least four AO jets, 512 AOs and 524,288 points
automatically use tile-aligned spatial bisection on compute-capability 8+
devices with a reported FP32/FP64 throughput ratio greater than two. This includes
pure and global-hybrid GGA/meta-GGA products, regardless of their work-jet count
or exact-exchange fraction. Mixed precision, range-separated, unrestricted,
smaller and full-rate-FP64 owners retain center grouping.
`GENERATIVEQC_CUDA_XC_SPATIAL_ORDER=1` explicitly restores
center grouping; `2` explicitly requests bisection within the existing spatial
storage admission; `0` restores canonical atom/radial/angular execution order.
An explicit reference-memory budget also keeps automatic selection on center
grouping. Nonlocal and public resource-ledger owners retain their existing
order; their additional
consumer/reservation contracts are not qualified by this option.

The center-group execution copy groups points by nearest center along a
deterministic neighbor walk. Bisection instead makes balanced longest-axis
cuts aligned to execution tiles, with original-index ordering inside leaves.
Both permute the exact generated coordinates and weights together,
before discovering AO maps; the quadrature, AO threshold and FP64 policy do not
change. The original resident grid remains alive. Moving-grid force bindings
authenticate that canonical view, including its atomic measures and point-owner
indexing, rather than interpreting sorted indices as atom/radial indices.

Preparation requires explicit host staging and device allowances. The device
copy occupies four doubles per point; its actual bytes join the XC owner's
resource count. The host bound covers reordered staging, two point-index arrays
and four atom-index arrays. Insufficient capacity or device allocation failure
retains canonical execution. Publication is transactional and setup drains
before host staging dies. Replays/captured graphs allocate nothing and keep the
same permutation; geometry changes construct a new owner.

The opt-in native test `generativeqc_dft_cuda_tests --spatial-grid` compares
PBE/r2SCAN, RKS/UKS, tails and changed-density captured replay with an independent
CPU E/V calculation and checks canonical views and exact resource refusal.
Run real-device tests through finite Slurm allocations. The
[spatial-order decision](../../.agents/notes/implemented/performance/2026-10-19-xc-spatial-grid-order.md)
records endpoint qualification and rejected alternatives; the
[default-promotion decision](../../.agents/notes/implemented/performance/2026-10-19-md-j-spatial-defaults.md)
records validation with both enabling selectors unset.

## Density features


An RHF matrix is the **total** density and splits equally into alpha and beta.
Separate spin input has shape `[2,AO,AO]`. Matrices may be arbitrary non-SCF
states; they must be finite, real and symmetric within `atol=1e-12, rtol=1e-10`.
Accepted roundoff asymmetry is symmetrized. Negative diagnostic densities are
preserved; complex data are unsupported.

| Feature | Definition and output layout |
| --- | --- |
| rho | `Σμν Dσμν χμ χν`, `[spin,point]` |
| grad rho | `2 Σμν Dσμν χμ grad χν`, `[spin,point,xyz]` |
| sigma | `(grad rho_a², grad rho_a·grad rho_b, grad rho_b²)`, `[aa/ab/bb,point]` |
| tau | `1/2 Σμν Dσμν grad χμ·grad χν`, `[spin,point]` |

Cross-spin sigma has no extra factor two. `orbital_features` independently sums
supplied occupied/fractionally occupied orbitals without constructing D.
Fixtures also check the Laplacian contraction using second AO derivatives.
The [current-density source contract](density_sources.md) adds checked D/C
provenance, ragged/empty spin channels, local AO restrictions and output pruning
for CPU fixed-input consumers.

`dft.density_bilinear_ad` derives spatial and center responses from the actual
AO Taylor-product primal. Sparse contractions retain caller-owned `D*AO`
products and atom-owned columns; no positive-density factorization is assumed.
Cached straight-line panel schedules avoid interpreting AD metadata per point
or per tile. Sigma JVPs, mixed responses and gradient pullbacks likewise come
from their dot-product primals.

`dft.ao_response_ad` differentiates the AO-density bilinear with independent AO
and density perturbations for semilocal geometry JVPs and mixed directions.
Matrix assembly differentiates its scalar integrand before lowering to GEMMs;
the weighted coefficient remains a shared intermediate, so moving weights and
coefficients do not require separate matrix products. Symmetric-density reuse
exchanges complete AO legs only. Quadrature/mask branches remain fixed by the
caller, and these local responses do not replace a stationary response solve.

## Prepared execution and budgets

```python
from generativeqc_compiler.dft import GridSpec, PreparedGrid

with PreparedGrid(
    atoms, basis="sto-3g", spec=GridSpec(), tile_points=251, budget_bytes=256 << 20
) as grid:
    first = grid.integrate(density)  # spin electron counts and integrated tau
    grid.reconfigure(coordinates=new_coordinates)
    moved = grid.integrate(new_density)
```

`iter_features` exposes bounded tiles to later consumers. All AOs remain active
in the unscreened route; points are tiled. Resident D scales as O(NAO²), tile
jets as O(njet*npoint_tile*NAO), and partition scratch as O(npoint_tile*natom).
A complete molecular grid-by-AO-by-jet array is never required.
`NativeAO.evaluate` additionally supports partial AO slices for validation.

### Resident exact AO maps

`CudaGrid.prepare_ao_map_device_points(..., exact=True)` evaluates the same
through-order sampled-jet predicate as `select_ao_device_points`, including its
strict `abs(jet) > cutoff` boundary. Here **exact** means identical AO labels at
the explicit cutoff, not an unscreened energy/force calculation or an error
certificate. The generated producer shares the radial/axis arithmetic emitter
with collocation, checks every jet for nonfinite values and writes tile bitmasks
instead of a full discovery jet panel. It still evaluates the full point/AO/jet
domain; diagnostics count that work rather than claiming it disappeared.

The private `exact-jets-native-bitmask` force producer reuses the existing
compiler-visible `AoGridBlockLayout` and density gather/contraction/scatter
schedules. Labels stay on device: compact per-tile counts cross the host
boundary once, and same-stream sorted compaction supplies one rebased AO span
per indexed tile. Retained numeric storage is
`4 * tiles * ceil(nao/32) + 16 * (tiles+1) + 8 * nao` bytes, independent of
occupancy. Counts include both the host offset mirror and device offsets.
The existing full-capacity consumer arena remains charged separately.
`ExactAoMapResources` admits this finite numeric owner, not the caller's entire
optional cache allowance. Insufficient headroom reserves zero and keeps dense
execution; unused cache allowance remains available to the integral provider.

Maps bind immutable basis/geometry/grid identities, point order, device,
derivative order and tile shape. An order-1 map cannot serve an order-2 force.
Budget, capability and high-occupancy misses retain the dense domain, and map
admission cannot spend the native integral provider's reserved allowance.
Production producer/crossover selection is unchanged. Use the qualification
runner `python -m benchmarks.readme_pbe0_indexed_becke` with
`--force-producer exact-jets-native-bitmask` to compare complete endpoints.

### Generated Becke atom adjoints

Treutler radius-adjusted partitions use the same bounded phased CUDA
first-derivative schedule as equal-radius partitions. Both pair phases borrow
the immutable elemental radii and evaluate the common coordinate-adjustment
graph, including its chain rule. Ragged atom extents supply point owners;
geometry rebinding refreshes center geometry without changing topology. Phase
storage remains optional, with the bounded cooperative traversal as fallback.
Adjusted partitions retain logarithmic products.

Owners with admitted phase storage evaluate this first derivative by default
on the analytic route: forward mode, without the pair panel. The route reuses
the phased distance phase and the generated `point_pair` switch and coordinate
partials, in four lanes:

1. A (point, X) lane forms P_X = prod_{Y!=X} s_XY in the phased neighbor order,
   as a binary-scaled product of its nonzero factors plus a zero count.
2. One warp per point normalizes by the largest nonzero exponent.
3. A (point, G) lane, for G not the owner, sums dP_B/dG over every B with
   `ds_BG/dG = s'(c1 u_G - c2 e)`, the same expression in both pair
   orientations, and forms `seed * dw/dG`. The u_G and e parts are summed
   separately, and the owner pair is evaluated once more after the loop.
4. One warp per point gives the moving owner `-sum_G`, by translation
   invariance.

Each (points, atom) block tables its atom's elemental radius adjustments
against every neighbor. Owners above `stationary_becke_normalize_max_atoms`
atoms with radii use a fallback instantiation that evaluates the adjustment
per pair.

The single-zero excluded-product derivative is retained, and saturated
switches contribute exact zeros. Each pair is evaluated by both of its atoms
in both the product and the motion lane, so `becke_pair_state_evaluations`
counts two switch states per ordered pair. No logarithm or pair storage is
needed. The phased output layout and `geometry_reduce` are unchanged.

`GENERATIVEQC_STATIONARY_BECKE_ROUTE=analytic|phased` is captured when the
native stationary owner is created. An unset value selects `analytic`, and
`phased` restores the pair phases. Primitive-adjoint selections keep the pair
phases, and binary-scaled products apply only there. `stationary_becke_analytic_metrics_v1`
reports the selected route and the analytic batches, points and switch states.
The phase metrics count analytic batches without pair domains or panels, at
five launches per batch. See the
[decision](../../.agents/notes/implemented/performance/2026-11-19-stationary-becke-analytic-route.md).

On the phased pair route (`GENERATIVEQC_STATIONARY_BECKE_ROUTE=phased`),
equal-radius CUDA first derivatives use binary-scaled Becke products by
default for 96–128-atom owners with center geometry, already-admitted phase
storage, and no primitive-adjoint selection. The lowering retains
ordered switch products as a mantissa and integer exponent instead of sums
of logarithms. It preserves exact-zero factors and the single-zero excluded
product derivative, and uses correctly rounded division rather than an
approximate reciprocal. It does not change SCF quadrature, convergence
tolerances, the canonical switch/ratio AD, or the geometric gather.

`GENERATIVEQC_STATIONARY_BECKE_SCALED_PRODUCTS=0|1` is captured when the native
stationary owner is created; `0` explicitly retains logarithmic products.
An unset control retains the qualified automatic range above. Explicit `1`
has no 128-atom representation cutoff: after the same resource and topology
checks, the maximum row length is bounded by the signed binary exponent range.
Unsupported topology, missing phase storage, and primitive-adjoint scratch
aliases retain the ordinary route without acquiring more storage. Admission and actual launched
batches/points are exposed by `stationary_becke_binary_scaled_metrics_v1`;
older artifacts may omit that optional metrics ABI. This is a first-derivative
lowering, not a Hessian/response representation change. See the
[binary-scaled product decision](../../.agents/notes/implemented/performance/2026-10-12-becke-binary-scaled-products.md).

`GENERATIVEQC_STATIONARY_BECKE_PRIMITIVE=normalized-adjoints` selects an
experimental lowering of the authenticated normalized-product AD
composition. The canonical scalar graph emits the exp pullback with its primal
product already bound and the log pullback without an unused primal logarithm.
Atom adjoints are produced at the normalization boundary and reused by incident
pairs. Exact single-zero and multiple-zero semantics, ordered four-word reverse
and atom gather, moving points and geometry rebinding remain intact. The dead
distance-adjoint field is reused until gather; no additional scratch or launch
is required. Overflow/premature-underflow cuts use the original pair reverse.
For Treutler partitions, pair reverse composes these product adjoints with the
same adjusted-coordinate derivatives as the ordinary phased route.

The default remains `off`. The older `coefficients` experiment and ordinary
phased/generic AD routes remain available; old artifacts lacking the normalized
adjoint ABI retain their ordinary route. This lowering reassociates pullback
arithmetic and requires independent derivative and complete E/F gates. The
qualification runner accepts `--becke-primitive normalized-adjoints`; isolated
kernel timing or producer selection alone does not authorize promotion.

An admitted normalized-adjoint first-derivative owner also skips partition VJP
work for an exactly zero FP64 cotangent. This is not a weight/product cutoff:
point/center distance and owner validation still run, skipped gather outputs
are explicitly zeroed, and AO, external and moving-grid contributions remain
independent. The shortcut requires the geometry separation tolerance to be at
least `1e-12`; smaller tolerances and other derivative routes retain ordinary
execution. It does not apply to Hessians or response.

`GENERATIVEQC_STATIONARY_BECKE_ZERO_SEED=off|on` is a qualification override
configured once before topology installation. Unspecified controls preserve
older artifacts; an explicit override requires the new native capability.
The default primitive selection is still `off`. Work metrics distinguish dense
launched domains from actually evaluated pairs and report elided logical
pair-panel bytes, not hardware transactions. The cumulative device count uses
the existing control allocation; its readback is charged to D2H and
synchronization metrics. See the
[decision and qualification evidence](../../.agents/notes/implemented/performance/2026-10-09-becke-zero-cotangent-elision.md).

CUDA selection is explicit and requires an artifact from
`compile_cuda(CudaCompilerAdapter(...), cache)`, using the shared finite NVCC
adapter and verified native-runtime cache. The source also compiles in the
normal CUDA library/CI. A private stream, cuBLAS handle, normalized basis, two
spin matrices, AO tile, matrix-product panels and outputs remain resident.
AO evaluation, matrix contractions and sigma arithmetic run on device. Grid
construction/partition remains on the host; points upload and features download
explicitly. Validation can request detached AO jets. Ordinary streams are used.

`TilePlan` checks capacities before native GPU allocation/evaluation, charging
basis copies, D validation, points/owners, jets, matrix work, output copies,
partition buffers and radial/angular setup scratch. CUDA adds a 4 MiB explicit
workspace and the established, separately checked 96 MiB cuBLAS allowance.
Actual arena bytes must equal the plan. Host basis/grid setup precedes the
final capacity check; this is not a preflight allocation guard on arbitrary
host topology, although setup scratch is charged. GPU allocation follows the
check.

These are numeric-buffer bounds. Object headers, allocator rounding, internal
BLAS host workspace and CUDA context/modules/stacks are outside scope. Caller
retention of multiple detached tiles or suspended invalidated iterators adds
host memory beyond the single-output publication allowance. Transactional
updates check **old plus replacement**
capacity before allocating replacement GPU state. A tight budget may require
an explicitly larger update budget or closing/recreating the plan. Diagnostics
report the transient overlap separately. This is not a total-VRAM bound.

Geometry, grid rules, basis coefficients, representation, atom order and
explicit charge/spin policy enter identities. Every reconfiguration advances
the generation. Failed updates preserve usable old state. Starting another
iterator invalidates earlier iterators, preventing interleaved GPU density
uploads from contaminating results. Complete integrations serialize per plan.

`PreparedGridBatch` charges summed capacities and preserves explicit ragged
point/AO offsets. Invalid density items fail independently. Use
`batch.reconfigure(index, ...)` to update an item under the fleet budget and
recompute offsets. Plans execute sequentially on private streams; this initial
wrapper does not claim a fused GPU batch launch.

## Validation and reproduction

The [current-density source contract](density_sources.md) adds bounded GPU
D/C routes and an explicit GPU-density/CPU-XC E/V adapter, including
source stamps, availability fallback and composed numeric resource budgets.

`tools/generate_grid_references.py` pins PySCF 2.14.0, with exact geometries,
original coefficients, densities, orbital factors, units and array hashes.
Six fixtures cover H2, asymmetric water, actual Cartesian/spherical f shells,
diffuse and tight exponents. CI loads fixtures without importing PySCF.
PySCF (Apache-2.0) and libcint (BSD-2-Clause) are test references; no external
solver source is copied.

```bash
PYTHONPATH=.:python GENERATIVEQC_LIBRARY=$PWD/build/cpu/libgenerativeqc.so \
  python -m pytest tests/python/test_grid_cpu.py tests/python/test_grid_prepared.py -q

srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 --time=00:10:00 \
  env PYTHONPATH=.:python GENERATIVEQC_LIBRARY=$PWD/build/cpu/libgenerativeqc.so \
  GENERATIVEQC_GRID_CUDA_TEST=1 OMP_NUM_THREADS=1 \
  python -m pytest tests/python/test_grid_cuda.py -q

srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 --time=00:15:00 \
  env PYTHONPATH=.:python GENERATIVEQC_LIBRARY=$PWD/build/cpu/libgenerativeqc.so \
  OMP_NUM_THREADS=1 python tools/validate_grid.py --cuda --cuda-target sm_120 --output /tmp/grid-evidence
```

Here the CPU library supplies normalization; the explicitly compiled artifact
executes CUDA AO kernels and cuBLAS. The evidence CLI separates identical-grid
element gates from quadrature convergence. It records cold setup, fixed replay,
geometry rebuild, ragged throughput, transfers, compilation/resources and
numeric capacities, with repeated interleaved CPU/CUDA samples. It does not
automatically promote a schedule or assert DFT energy/force performance.

The [DFT01 evidence archive](../../benchmarks/results/dft-grid-160/README.md)
preserves the clean scientific revision, raw numerical/timing records,
sanitizer logs, actual loaded-library versions and capacity scope.


## Complete stationary CPU consumer

The generated grid-response building block is consumed by the internal
[complete native-state CPU RKS gradient diagnostic](ks_diagnostics.md#native-cpu-stationary-gradient-diagnostic).
That consumer binds the physical native atomic measures, point coordinates,
D/F/C/W and grid identity, and adds all remaining molecular sources. The grid
module alone is still not a complete gradient, and neither interface enables
public DFT forces or qualifies native CUDA grid-response execution.


An explicit [native CPU grid adjoint](stationary_native_consumers.md) now
consumes the same scalar norm/ratio/log/Becke graphs and raw atomic measures.
It contracts all nuclear coordinates with two pair passes per point instead of
repeating the directional interpreter for each coordinate. Native execution,
component budgets and output failure gates are distinct from full public
DFT-force or CUDA qualification.

### Native weight-direction tiles

`dft::MolecularGrid::weight_direction` exports the analytic nuclear motion of
the exact retained partition weights for a consecutive point tile. Grid points
translate with their owning atoms; element/radial/angular measures and topology
stay fixed. The nuclear direction is atom/Cartesian-major. The implementation
shares its generated norm, ratio, Treutler-adjustment, Becke and normalized-log
derivatives with `contract_weight_derivative`, including coincident-center and
clipping conventions. It neither rebuilds displaced grids nor selects a
reference-engine fallback.

The caller supplies the numeric workspace returned by
`weight_direction_workspace_bytes(count)`. It contains atom-sized partition
derivatives and staged point outputs, rather than a full point/nuclear-coordinate
Jacobian. Retained grid/provider storage, metadata and allocator overhead remain
outside this query. `weight_direction_work(count)` exposes point and atom-pair
visits before execution; every requested point traverses every atom pair.
Bounded scratch therefore does not imply bounded complete-source work. A
complete nuclear owner must compose this census with all other source work.

Outputs publish only after the tile succeeds. Shape/capacity/nonfinite failures
leave them unchanged. Workspace must not overlap inputs, outputs or retained
grid storage; output may overlap the direction but not retained grid storage.
Independent calls may execute concurrently with disjoint work/output buffers
while the borrowed grid remains immutable. This source exports **weight motion
only**, not moving AO jets, frozen XC Fock directions, integral/ECP derivatives
or a complete molecular Hessian/TS endpoint.

The optional native response target composes these tiles with normalized AO
motion and a fixed-density GGA Fock direction; see
[native CPU moving-grid XC source](dft_hessian.md#native-cpu-moving-grid-xc-source)
for its identity, capacity, ownership and qualification boundaries.

## Density-fitted KS energies

The public energy interface can select the shared DF provider with
`density_fitting="auto"` and `auxiliary_basis=...`. See
[`dft_density_fitting.md`](../user/dft_density_fitting.md) for backend, force, budget
and independent-reference acceptance contracts.
