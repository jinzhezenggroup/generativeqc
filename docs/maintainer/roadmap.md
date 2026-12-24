# Implementation roadmap

The long-term aim is to cover more molecular calculations through the same
native interfaces. See the [method guide](../user/methods.md) for what you can
run today and [validation](validation.md) for how new coverage is qualified.

## Production foundation

Build new methods on the prepared execution, integral providers, and runtime
planning described in the [architecture guide](../developer/architecture.md).

## DFT and derivative coverage

Use shared [XC integration](../developer/xc_integration.md) and
[stationary response](../developer/stationary_problem.md) to extend analytic
gradients and [curvature](../developer/hessian.md). For each new derivative,
identify which grid, exchange, dispersion, nonlocal and ECP terms it includes
and qualify that same mathematical definition on each advertised backend.

## Correlated methods

Extend density-fitted force coverage, open-shell methods, and response with
bounded resource plans. Reuse the physical-reference and integral-provider
contracts from [MP2](../developer/mp2.md), [RCCSD](../developer/rccsd.md),
and [RCCSD(T)](../developer/rccsd_t.md).

## Compiler and backend convergence

Share scientific definitions and derivative programs across CPU and CUDA.
Use [Program IR](../developer/program_ir.md) and the
[compiler architecture](../developer/compiler_architecture.md) to keep target
scheduling, precision and residency choices explicit.

## Broader chemistry

Topics for longer-term work include excited states, multireference methods,
embedding, further GPU-native periodic integral/response coverage, and
relativistic Hamiltonians.

## Promotion gates

Use [validation](validation.md) to establish the supported numerical domain
and [performance engineering](performance_engineering.md) for performance
claims. Retain the source-matched evidence and update the public capability
record once the relevant checks pass.
