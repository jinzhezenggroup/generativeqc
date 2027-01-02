(prepared-semilocal-ks-model-options)=
# Kohn–Sham calculation options

Use `KsOptions` for the XC grid and execution controls of a molecular
Kohn–Sham calculation. The method selector carries the functional and spin
convention; for instance, `pbe-rks` is restricted and `pbe-uks` is unrestricted.
Check [method support](methods.md) when changing the functional, basis, or
backend.

## Calculate energy and forces

This example uses the tighter XC grid on CPU. Omit `ks_options` to use the
method's standard grid, or set `device="cuda"` for a CUDA installation.

```python
from generativeqc import Calculator, KsOptions

calc = Calculator(
    method="pbe-rks",
    basis="sto-3g",
    device="cpu",
    ks_options=KsOptions(grid_accuracy="tight"),
)
result = calc.singlepoint(
    [("H", (0.0, 0.0, -0.7)), ("H", (0.0, 0.0, 0.7))],
    properties=("energy", "forces"),
)
print(result.energy, result.forces)
```

<a id="grid-descriptor-helper-values"></a>
<a id="grid-descriptor-helper-errors"></a>
<a id="grid-descriptor-helper-ownership"></a>
<a id="treutler-grid-values"></a>
<a id="treutler-grid-errors"></a>
<a id="treutler-grid-ownership"></a>
<a id="angular-pruning"></a>

## Choose a grid

The standard XC grid uses Treutler/Ahlrichs radial quadrature, Lebedev angular
quadrature and NWChem pruning at level 3, with a radius-adjusted Becke partition.
`grid_accuracy="tight"` selects level 4 for XC. Pass `GridSpec.treutler(level=...)`
to select another pruned level explicitly, or
`GridSpec.treutler_unpruned(radial_points=75, angular_points=302)` for an
unpruned Treutler/Lebedev `(nr, na)` grid on CPU or CUDA. Use
`spec.point_count(atomic_numbers)` to get the total size of an element-dependent
grid. See the [grid descriptor reference](../reference/ks_grid.md) for supported
levels, elements, descriptor helpers, and [legacy pruning](../reference/ks_grid.md#angular-pruning).

For VV10 and rVV10, an omitted nonlocal grid stays at level 3 when you tighten
or explicitly change the Treutler XC grid. Set `nonlocal_grid` to choose it
independently or set both options to the same grid to share storage. With legacy
`GridSpec(...)` XC grids, an omitted nonlocal grid uses the same prescription as
XC. The grid contributes to both energy and analytic forces; it can change the
result even when the SCF tolerance stays fixed. Independent nonlocal grids have
their own [curvature support limits](../developer/dft_hessian.md).

## Select the functional and exchange

Use [Libxc functional names](libxc.md) for named local and semilocal functionals.
For LDA and PBE, the standard components are `LDA_X+LDA_C_PW` and
`GGA_X_PBE+GGA_C_PBE` at unit coefficients. An explicit `FunctionalSpec` for
those selectors must match the named components, coefficients and spin convention.
For discovered named methods, use `KsOptions` to change execution controls while
keeping the catalog functional. For a user-defined scalar expression, see
[custom XC expressions](../developer/custom_xc_expressions.md#native-cpu-self-consistent-energy-and-forces).

[Density-fitted DFT](dft_density_fitting.md) covers RI-J, RI-JK and explicit
COSX exchange. See [dispersion](dispersion.md) for named corrections and
[application precision](application_precision.md) for precision choices and audits.

## SCF and force tile policies

Leave `tile_points` and `force_tile_points` unset to use automatic sizing.
An explicit SCF tile is also used for forces unless you set `force_tile_points`
separately. Tile sizes change work scheduling and accumulation order; the grid
and screening thresholds stay fixed. See the
[prepared KS execution policies](../developer/ks_execution.md#scf-and-force-tile-policies)
for sizing, retry rules and diagnostics.

<a id="cuda-direct-integral-forces"></a>
<a id="cuda-final-state-validation"></a>
<a id="guarded-automatic-incremental-direct-j-k-and-resource-budgets"></a>
<a id="model-binding"></a>

## Prepared identity and ABI

Create a new prepared calculation after changing the functional, grid, or tiles.
Check the [prepared KS resource plans](../maintainer/ks_resource_plans.md) when
quoting capacity for energies or forces and reusing it across batches. See
[model binding and the C ABI](../developer/ks_execution.md#model-binding) for
option ownership and version negotiation.

The developer guide covers [Direct CUDA forces](../developer/ks_execution.md#cuda-direct-integral-forces),
[final-state validation](../developer/ks_execution.md#cuda-final-state-validation),
and {ref}`incremental Direct J/K <ks-incremental-jk>`.
