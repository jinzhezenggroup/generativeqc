# KS grid descriptors

Use `GridSpec.treutler()` to select the same quadrature family as the default
molecular KS grid. See [KS options](../user/ks_options.md) for setting the
XC and nonlocal grids on a calculator, and [grid construction](../developer/dft_grid.md)
for the integration and moving-grid equations.

## Grid versions

| Grid | Radial and angular rules | Partition |
| --- | --- | --- |
| Version 4 (`GridSpec.treutler`, `GridSpec.treutler_unpruned`) | Treutler/Ahlrichs radial, Lebedev angular (NWChem pruning or unpruned `(nr, na)`) | Treutler radius-adjusted Becke |
| Versions 1 and 2 (`GridSpec(...)`) | Rational-Legendre radial and Legendre–trapezoid angular | Equal-radius Becke |
| Version 3 | The legacy tensor rules with `radial-v1` angular pruning | Equal-radius Becke |

Version 4 supports NWChem-pruned levels 0–9 (`GridSpec.treutler(level=...)`)
and explicit unpruned `(nr, na)` grids
(`GridSpec.treutler_unpruned(radial_points=75, angular_points=302)`) for H–Lr,
where `nr` is in 1–512 and `na` is any pinned Lebedev point count (6 through
5810). Shell tables and pruning depend on atomic numbers and level (or use the
explicit `(nr, na)` counts uniformly across shells when unpruned). As nuclei
move, points follow their owner atoms and analytic response differentiates the
partition. Signed Lebedev weights are preserved; grid descriptors count points
without alignment padding. The pinned numerical tables come from PySCF 2.14.0;
see the [third-party notices](../../THIRD_PARTY_NOTICES.md).

For legacy grids, the element radii scale radial coordinates and Jacobians.
Radial Gauss–Legendre orders are 1–512. Versions 1 and 2 accept polar orders
1–512 and at least three azimuthal points within `uint32_t`. Version 3 has
stricter angular limits given under [angular pruning](#angular-pruning).
Full point counts and resource bounds apply to all versions.

## Native descriptor

The grid versions share the same ABI layout. For NWChem-pruned version 4, put
the level (0–9) in `radial_points` and set `angular_polar` and `angular_azimuth`
to zero. For unpruned version 4, put the radial shell count (1–512) in
`radial_points`, the pinned native Lebedev angular point count (up to 1454) in
`angular_polar`, and set `angular_azimuth` to zero. A null `element_radii` uses pinned Bragg
partition radii; an explicit table changes the partition radii while keeping
the pinned radial nodes and pruning. The C table has 119 entries indexed by
atomic number, with index zero unused. See
[the C/C++ API](native_api.md#native-ks-grid-descriptor) for the enclosing descriptor.
`KsGrid{}` and omitted native KS options select version 4, level 3.

(treutler-grid-values)=
## Grid descriptor helper values

`GridSpec.treutler(level=3)` returns a frozen NWChem-pruned version-4 descriptor
with pinned partition radii for H--Lr. Its level must be a Python integer from 0
through 9. `GridSpec.treutler_unpruned(radial_points=75, angular_points=302)`
returns a frozen unpruned version-4 descriptor with uniform `(nr, na)`
Treutler/Lebedev quadrature across every atom and pinned Bragg partition radii.
The `level` property returns the integer level for NWChem-pruned version 4 and
`None` for unpruned version-4 or legacy descriptors; it is not a radial-node
count.

`spec.point_count(atomic_numbers)` consumes an iterable and returns the total
integer point count without constructing quadrature. Version 4 uses each
element's shell sizes; legacy versions count the entries with their uniform
per-atom prescription. `spec.atom_offsets(atoms)` consumes atom objects exposing
`atomic_number` and returns an immutable tuple of atom-major prefix offsets,
starting at zero and ending at the total point count. Empty inputs yield zero
points and the offset tuple `(0,)`.

`spec.partition_radii(atoms)` returns an immutable tuple of per-atom partition
radii in Bohr for version 4, preserving atom order and explicit radius overrides.
It returns `None` for legacy equal-radius partitions. These helpers do not use
coordinates, charge or spin, and do not construct a molecular grid.

(treutler-grid-errors)=
## Grid descriptor helper errors

The Treutler constructor rejects non-integer levels, including booleans, and
levels outside 0--9 with `ValueError`. `GridSpec.treutler_unpruned` rejects
non-integer counts (including booleans), radial counts outside 1--512, and
angular counts outside the pinned native Lebedev orders (up to 1454) with
`ValueError`. Version-4
point counting and offsets likewise reject atomic numbers that are not Python
integers in 1--103 with `ValueError`. Atom-based helpers require objects
exposing `atomic_number`.
For an explicitly constructed version-4 descriptor with an incomplete radius
table, `partition_radii` raises `KeyError` when a requested element is absent;
it does not invent a radius. The `level` property has no additional validation
or failure branch after descriptor construction.

(treutler-grid-ownership)=
## Grid descriptor helper ownership

The constructor returns an independent frozen descriptor. Counts, levels,
offsets and per-atom radii are immutable Python values with no borrowed native
storage or device lifetime. Input iterables are consumed by the corresponding
helper but are not retained or mutated. The helpers require no native library,
GPU, or PySCF installation; numerical tables belong to the installed package.

(angular-pruning)=
## Angular pruning

The legacy `radial-v1` policy is selected explicitly:

```python
from dataclasses import replace

from generativeqc import GridPolicy, GridSpec

current = GridSpec.treutler(level=3)
legacy = GridPolicy(pruning="radial-v1").resolve("pbe-rks")
unpruned = GridPolicy(pruning="none").resolve("pbe-rks")
```

Version 3 requires a finite positive radial scale for every element actually
used. For an isolated angular-pruning experiment on a fixed v2 grid, use
`replace(unpruned, version=3, pruning="radial-v1")` instead; this differs from
selecting the legacy policy's radial/angular maxima. Custom radial
counts, radii and angular orders remain explicit inputs.
Maximum version-3 orders are 128 polar and 512 azimuth points. Unsupported
prescriptions fail validation rather than silently disabling pruning. Native
C/C++ callers select the same contract with `grid_version=3` / `KsGrid.version=3`
and explicit element radii; the descriptor layout is unchanged.

For increasing radial index `i`, define `u=(i+1/2)/radial_points`:

| Radial rank | Angular orders relative to the requested maximum |
| --- | --- |
| `u < 1/5` | Quarter polar and azimuth orders |
| `1/5 <= u < 1/3` | Half orders |
| `1/3 <= u <= 3/4` | Full orders |
| `3/4 < u <= 6/7` | Half orders |
| `u > 6/7` | Quarter orders |

Reduced orders round upward, with at least one polar and three azimuth points.
Each shell uses its own complete Gauss-Legendre × periodic-trapezoid rule with
the corresponding integration weights. This is an original table-free policy,
**not NWChem/Lebedev pruning**. Element radii scale the physical shell positions;
the angular schedule depends only on integer radial rank. Consequently the exact
point count can be planned without constructing quadrature, and topology stays
fixed as nuclei move. CPU and CUDA materialization, atomic-measure exports,
resident ownership and moving-grid weight response use that same shell order.
Other method/backend force-admission restrictions are unchanged.

Pruning removes constructed points; it does not change a density cutoff or imply
that an existing density-screened VV10 pair domain shrinks by the same fraction.
Changing pruning changes the discrete energy and its analytic forces.
