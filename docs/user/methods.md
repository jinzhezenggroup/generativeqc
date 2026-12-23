# Methods and supported calculations

List the available method names with the native CLI:

```bash
generativeqc methods
generativeqc methods --libxc --json
generativeqc methods --compositions --json
```

The first command lists native methods. `--libxc` shows imported semilocal
functionals, and `--compositions` shows compiler-generated compositions.
The generated [method catalog](../public_methods.md) also includes Python
composite selectors.

To check which properties are available, construct a calculator with your
intended method, basis, backend, and options:

```python
from generativeqc import Calculator

calc = Calculator(method="pbe0-rks", basis="def2-svp", device="cuda")
print(calc.capabilities.supported_properties)
print(calc.capabilities.supported_second_order)
```

See [capability sources](../reference/capabilities.md) for the difference
between a registry entry and a resolved calculator. For RHF and UHF setup,
start with the [quick start](quickstart.md) and [spin-state guide](spin_roots.md).

(conventional-cpu-ump2-energy-and-analytic-forces)=
## Unrestricted MP2 on CPU

`ump2` uses a converged UHF reference and all-electron, unscreened conventional
Gaussian integrals in CPU FP64. The supported calculation uses neither frozen
core nor ECPs.

```python
from generativeqc import Calculator

calc = Calculator(method="ump2", basis="sto-3g", device="cpu")
result = calc.singlepoint([("Li", (0, 0, 0))], multiplicity=2)
print(result.energy)
print(result.correlation)
```

Energy is the default output. Request analytic forces explicitly:

```python
result = calc.singlepoint(
    [("O", (0, 0, 0)), ("H", (0.2, 0, 1.8))],
    multiplicity=2,
    properties=("energy", "forces"),
)
print(result.forces)
```

The force includes orbital response, Pulay terms and same-/opposite-spin
correlation. Spin orbitals remain separate even with equal occupations.
Check that the reference converged to the intended UHF state, especially for
broken-symmetry solutions. A failed response or insufficient numeric budget
raises an error. `result.correlation` includes spin-resolved contributions,
residuals and an estimate of the method's numeric workspace.

Prepared UMP2 calculations can restore compatible two-spin HF density
checkpoints as starting guesses; the target UHF calculation must still
converge. See [checkpoint/restart](checkpoint.md) and the
[MP2 implementation](../developer/mp2.md).

## Restricted correlated methods

`mp2`, `rccsd`, `rccsd(t)`/`ccsd(t)`, and CUDA density-fitted
`df-rccsd(t)`/`df-ccsd(t)` use a restricted HF reference.
Backend, batch, memory and force support differ by selector.
See [restricted correlated methods](correlated_methods.md) and the
[CCSD(T)/CBS workflow](ccsdt_cbs.md).

## Second-order derivatives

Check `calc.capabilities.supported_second_order` before requesting an analytic
Cartesian Hessian or Hessian-vector product. See [Hessians and HVPs](hessians.md)
for the calls, resource arguments, and result shapes.

## Repeated GFN2-xTB calculations

Reuse a `Calculator(method="gfn2-xtb")` for repeated energy and force calls.
It keeps its workspace but starts a fresh SCC solve on each call, even when
coordinates change. Calls on the same calculator are serialized.
`calc.clear_cache()` releases the retained workspace.

## DFT forces

Request analytic forces with `properties=("energy", "forces")`. The method,
basis, and backend determine which force paths are available. Start with
[KS options](ks_options.md) for grids, exchange, precision and an energy-and-force
example. See [r²SCAN-3c](r2scan3c.md), [GQC-Rxn-3c](gqc_rxn3c.md), or
[ωB97M-V on CUDA](wb97mv_cuda.md) for method-specific settings.

## HF force convergence

Direct CUDA HF forces require a final physical-state check beyond the usual
energy and density stopping tests. It may add work at the end of SCF.
See [HF force finalization](../developer/hf_force_finalization.md).
