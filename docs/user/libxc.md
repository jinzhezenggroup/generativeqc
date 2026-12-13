# Libxc functionals and method recipes

Select an imported Libxc registration by name, or use a catalog recipe such
as PBE0. The registration supplies its own components: `GGA_X_APBE`, for
example, supplies exchange only.

## Select a functional

Use the exact Libxc registration name:

```python
from generativeqc import Calculator

calculator = Calculator(
    method="libxc:GGA_X_APBE",
    basis="sto-3g",
    device="cpu",
)
result = calculator.singlepoint(
    [("H", (0.0, 0.0, -0.7)), ("H", (0.0, 0.0, 0.7))],
    properties=("energy",),
)
```

`libxc:` defaults to restricted KS. The explicit spellings are:

- `libxc-rks:NAME` for unpolarized RKS;
- `libxc-uks:NAME` for polarized UKS.

The same prefixes also accept catalog method recipes. For example,
`libxc-rks:RSCAN0` and `rscan0-rks` select the same method; likewise
`libxc-rks:R2SCAN0` and `r2scan0-rks`. rSCAN0 contains 75% rSCAN exchange,
100% rSCAN correlation and 25% full-range exact exchange. r²SCAN0 uses the
corresponding r²SCAN components and is a different functional.

Existing optimized providers remain preferred when the component graph and
exchange contract match. Thus `libxc-rks:PBE0` keeps the ordinary PBE0 provider,
and `libxc-rks:MN15` keeps the split-hybrid provider. Atomic registrations such
as `GGA_X_PBE` and `GGA_X_B88` are available even when they also participate in
an existing optimized family. An atomic selector never adds a missing X/C partner.

List the currently admitted automatic selectors with:

```console
generativeqc methods --libxc
```

Add `--json` for machine-readable output.

To supply a functional formula instead of a catalog name, see
[custom XC expressions](../developer/custom_xc_expressions.md#native-cpu-self-consistent-energy-and-forces).

## Admission policy

Automatic semilocal admission is structural and default-allow. An imported
registration is available when its Graph can be represented with the currently
supported `rho`, `sigma`, and `tau` ingredients. Neither independent pointwise
fixtures nor molecular qualification receipts are required for execution.
Registrations that require another ingredient are rejected structurally. Adding
another representable Libxc registration does not require adding it to a
positive GenerativeQC method table.

Supported catalog compositions are generated from exact rational MethodSpec
recipes. Their point evaluator sums component E/vxc inside the shared traversal;
full-range exact exchange uses the native J/K owner. No method-specific CUDA
kernel is required. Each component retains its own worker thresholds and
derivatives. Imported representations needing unsupported ingredients,
range-separated exchange or nonlocal correlation still require their respective
execution providers; importing a formula alone does not supply those operators.
The generated range/VV10 recipes bind the exact exchange weights, range parameter,
and VV10 parameters to the point program. For example,
`Calculator(method="wb97x-rks", device="cuda")` selects the complete ωB97X
electronic recipe, not just its semilocal component. It is equivalent to
`libxc-rks:HYB_GGA_XC_WB97X`; use `wb97x-uks` for the unrestricted recipe.
An unprefixed selector needs the spin suffix, so `wb97x` alone is not accepted.

Zero-spin channels, zero gradients, density tails, and zero tau are not encoded
as functional-name exclusions. The compiler applies the pinned Libxc work-domain
policy generically before evaluating the imported interior Graph: density/sigma/
tau work floors, cross-spin sigma bounds, and meta-GGA FHC handling are shared
runtime semantics. The explicit exception hook is reserved for a genuinely
functional-specific defect and is currently empty.

The imported Graph uses its physical spin-density inputs directly for Maple
density-screening predicates. This avoids a rounded inverse `rs`/spin-polarization
conversion accidentally activating an empty-spin branch at the density floor.
Screening remains part of the canonical Graph before symbolic differentiation;
no backend-specific correction is applied to the resulting potential.

## Current execution scope

Automatic CPU and CUDA energy/SCF use the common compiler-owned point
mathematics. Explicit analytic forces execute through the prepared native
stationary owner, with the selected rho/sigma/tau differential, moving-grid
partition response, AO-center derivatives, Pulay terms and Coulomb response.
The installed package must contain the requested provider and derivative artifacts.
CUDA builds, including local source builds, compile the complete structurally
representable automatic Libxc catalog for their selected CUDA architectures by
default, and development builds may opt out of automatic CUDA AOT; see the
[build guide](../developer/build.md) for package overrides. Check the
qualification report below for measured molecular coverage; packaging is not
molecular SCF/force qualification for every registration. Generated range/VV10
recipes also build both spin layouts of the native analytic force by default.
The force includes the exact exchange operators present in the recipe and the
VV10 response, including an independent VV10 grid when requested. Specialized
providers keep their existing products. Energy is the default in one-shot and
prepared calls. To request forces:

```python
calculator = Calculator(method="wb97x-rks", basis="sto-3g", device="cuda")
result = calculator.singlepoint(atoms, properties=("energy", "forces"))
```

CUDA automatic forces currently require strict FP64, device-fused XC,
and three partition iterations. Automatic Libxc semilocal and full-range
global-hybrid programs reuse the shared stationary geometry, scalar ECP
one-electron, and Direct/DF integral owners: Direct forces admit Cartesian and
spherical orbital shells through d (all-electron or scalar ECP) plus
all-electron spherical f shells (Cartesian f Direct forces fail closed), and
explicit `density_fitting="cuda"` forces admit Cartesian and spherical orbital
shells through f (auxiliary through g, with an explicit ECP-free auxiliary when
the orbital basis contains ECPs) when the prepared DF metric passes
fixed-cutoff response validation. Automatic CPU forces similarly support
strict-FP64 Direct and explicit/auto CPU DF orbital shells through f
(all-electron or scalar ECP with an ECP-free auxiliary). Range/VV10 catalog
recipes keep their own basis contract (the canonical WB97X RKS recipe
supports spherical orbital shells through d, including spherical 6-31G(d),
with Direct or [complete RI-J/K](dft_density_fitting.md#cuda-wb97x-rks)).
Prepared replay rechecks the current state and resources. CPU force
admission uses the native resource estimate. An unsupported force request
raises an error.

Backend-neutral `method_capabilities()` remains conservatively energy-only.
`Calculator.capabilities` and the installed native preparation boundary describe
the selected context. Fast/mixed force arithmetic, and automatic
response/Hessian/HVP coverage are not implied by semilocal energy or
first-force success. In particular, the physical empty-spin particle-birth
guard remains active; pointwise boundary agreement does not qualify a
particle-changing molecular continuation.

The generated [native qualification report](../reference/libxc_qualification.md)
records the measured family/backend/spin/product counts and exact blockers.
Its scopes include the executed binary, precision, quadrature, geometries,
independent reference gates and cold/replay/moved lifecycle. These are optional
qualification claims, separate from structural selector admission. A compiled
registration without a molecular receipt is not counted as molecule-qualified.
Unrelated changes do not expire these claims: the catalog tracks dependencies
per registration/backend/product and lists targeted revalidation requirements.
Historical GPU measurements remain evidence for their original binary; inherited
qualification is not a new measurement of a later binary or environment.
Source-bound reruns can restore individual endpoint contexts after conservative
invalidation for newly tracked generator dependencies. They do not retroactively
authenticate an older incomplete census or change runtime selector availability;
the generated report distinguishes historical measurements from currently
reusable qualification.

Recheck the retained evidence against the current checkout without running a
calculation:

```console
PYTHONPATH=python:. python tools/check_libxc_native_catalog.py
```

The [qualification procedure](../developer/libxc_bulk_capabilities.md#native-endpoint-catalog)
describes fresh CPU/CUDA campaigns and evidence updates. Independent PySCF
2.14.0 / Libxc 7.0.0 references are used only by offline qualification tools.

The native method ID used internally is only an ingredient/spin execution
provider. The scientific identity, component name, Graph, compiler work policy, SCF domain
and final state retain the selected Libxc registration. Work-coordinate floors
and clamps are not differentiated through; E/vxc is evaluated at work coordinates
and the energy uses the original physical total density.

Generated recipes use the ordinary native XC matrix assembly, bounded tiles,
equal-spin RKS specialization, compact AO selection and scatter machinery.
Existing specialized providers retain their numerical domains and independently
qualified precision and response paths. Generic recipes currently retain the
strict-FP64 envelope above; they do not inherit mixed precision or response
qualification merely because a component also has a specialized implementation.

## Registration names are literal

A Libxc registration can represent only one component. For example,
`GGA_X_APBE` is an exchange component; selecting it does not silently add a
correlation functional. Use the intended Libxc XC registration when one exists,
or an explicit composed MethodIR when composition support is available. GenerativeQC
does not infer missing X/C partners from a name.
