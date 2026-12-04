# Custom XC scalar expression contract

`generativeqc.extensions.xc.expression(source, *, name="user-expression", ingredients=("rho",), language="polynomial")`
captures a restricted string declaration once as an immutable `UserExpression`.
Polynomial declarations retain schema `generativeqc.xc-expression.v2` for rho
or v3 for gradient and kinetic-density layouts. The optional semilocal language
uses v4 for every layout.
It accepts neither Python functions nor Array API callbacks, decorators, foreign
`Expr` objects, or caller-owned graphs. The parser does not execute user code and
is not a general security sandbox for arbitrary Python.

```python
from generativeqc.extensions import xc

formula = xc.expression(
    "(rho_a**2 + rho_b**2)/3 - 0.25*rho_a*rho_b",
    name="illustrative polynomial",
)
energy_density = formula.evaluate(rho_a=0.2, rho_b=0.03)
report = xc.inspect(formula)
restored = xc.UserExpression.loads(formula.dumps())
assert restored.identity == formula.identity
```

This polynomial demonstrates the contract; it is not a physically calibrated XC
functional. `evaluate` is a diagnostic CPU point evaluation through the existing
compiler scalar Graph, with no native library or device involved.

(xc-expression-values)=
## Ingredients, units and domain

The base inputs are collinear spin densities `rho_a` and `rho_b`, each
in bohr^-3, both finite and nonnegative. They are independent spin channels;
unpolarized inputs must explicitly supply half the total density in each channel.
Zero total density and zero minority spin are included. There is no clipping,
tail regularization, unit conversion, or implicit spin averaging.

`ingredients=("rho", "sigma")` adds `sigma_aa`, `sigma_ab`, and `sigma_bb`,
the three pairwise Cartesian density-gradient dot products in bohr^-8.
The diagonal products are nonnegative; the cross product may have either sign.
`ingredients=("rho", "sigma", "tau")` additionally adds `tau_a` and `tau_b`,
each equal to `(1/2) sum_i occupation_i |grad(orbital_i)|^2` in bohr^-5.
The molecular runtime derives sigma and tau from the same AO/density state as
rho; it does not accept unconstrained user-supplied grid features. Total `rho`,
vector fields, arrays and undeclared names are rejected.

Output is energy **per volume**, hartree/bohr^3, not energy per particle.
Coefficients carry the corresponding atomic units; dimensional analysis is the
declarant's responsibility. There is no per-particle constructor or conversion
at zero density. Molecular compilation additionally requires the energy density
to vanish when all features are zero.

Point inputs are Python `float` (binary64) or integers converted to binary64;
Boolean and array inputs are rejected. Overflow and nonfinite results fail.
Underflow follows binary64 arithmetic. Polynomial intermediate rounding and
canonical reassociation follow the canonical Graph, without a numerical accuracy
promise across all finite densities. Individual formulas need independent
numerical and scientific qualification; a successful point call grants none.

(xc-expression-errors)=
## Language and bounds

The default `language="polynomial"` supports numeric integer/float literals,
declared feature names, parentheses,
unary `+`/`-`, addition, subtraction, multiplication, division by a nonzero
constant expression, and powers with a constant integer exponent in 0..4.
The conservative declared total polynomial degree must be at most 8, including
subexpressions later eliminated by simplification.

`language="semilocal"` adds `**` and `xp.pow(base, exponent)` with a constant
rational exponent (absolute value at most 4 and reduced denominator at most
1024), division by a proven nonzero expression, and the scalar Array API
spellings `xp.log1p` and `xp.expm1`. The compiler lowers these spellings directly
to existing scalar Graph operations; it never imports or calls a Python `xp`
object. Other calls, arbitrary Python functions, conditionals, indexing,
assignment and globals are rejected in both languages. The semilocal complexity
budget charges the absolute exponent rounded up for noninteger powers and sums
the operands' costs for division; for polynomial expressions it is the degree.

The sign analysis requires a provably nonnegative base for fractional powers,
a positive base for negative fractional powers, and a provably nonnegative
argument to `xp.log1p`. It deliberately rejects some formulas with mathematically
safe but unproven domains. Molecular admission applies the same checks to the
first derivatives at vacuum and at zero minority spin. Thus `rho_a**(4/3)`
is admitted for energy and first derivatives, while `rho_a**(1/2)` is
representable but not a molecular method. A standalone second derivative of
`rho_a**(4/3)` requires positive `rho_a`; a request at zero fails, not clips.
Any nonfinite intermediate in an emitted semilocal program invalidates the point.

Limits are 4096 source characters, 256 AST nodes (including operator/context
nodes), depth 32 with the expression root at depth zero, 512 pre-canonical Graph
nodes, and 256 bits for each exact constant numerator and denominator. These
limits are fixed by the schema. Replay envelopes are limited to 65536 characters.
Generated constants are checked before parent operations can erase or convert
them, including input-dependent syntax that folds to constants.
Nonfinite literals are rejected even in eliminated branches such as `0*1e309`.
Invalid syntax, ingredients, domains, budgets and mismatched replay envelopes
raise `ValueError`; non-string declarations and unsupported point input types
raise `TypeError`. Invalid JSON raises `ValueError` through `JSONDecodeError`.
Integer and rational coefficients remain exact. Float literals first follow
Python binary64 literal parsing, then the scalar Graph's exact shortest-decimal
coefficient convention; this is not arbitrary-precision decimal source parsing.

(xc-expression-ownership)=
## Identity and audit

The compiler-owned adapter reuses `integral.expr.Graph` operations, associative
canonicalization, evaluation, and symbolic differentiation. It introduces no
alternate scientific algebra or derivative engine. `scalar_graph()` returns a
fresh detached graph for compiler research; mutating it cannot change the sealed
formula. It does not confer permission to use that graph in a native method.
Exact coefficient capture does not qualify arbitrary exported Graph derivatives:
existing research AD simplification limits remain outside this contract.

The semantic identity hashes the versioned contract and reachable canonical
nodes with structural postorder indices. Commutative child ordering depends on
operation, exact payload and child structure, rather than allocation history.
Constant-folded isomorphic DAGs therefore share identity.
It includes spin, units, energy convention and finite-domain policy. It excludes
the descriptive name and original source spelling, paths, timestamps and bytecode.
Associatively reordered equal declarations may share identity; v2 is not a
complete polynomial-equivalence solver. Name `PBE` confers no built-in identity
or qualification. Mathematical changes surviving canonicalization change identity.

`to_payload()` and `xc.inspect()` return detached audit copies. Serialization
retains original source, name, canonical payload and semantic identity; `loads`
rebuilds and verifies their relation rather than trusting supplied graph nodes.
Only the corresponding v2/v3 polynomial or v4 semilocal envelope is accepted.
Prototype v1 envelopes and
noncanonical node orderings are rejected, rather than silently rehashed or
reinterpreted; explicitly reconstruct a declaration from its source when needed.
Copying and process replay preserve identity. Audit source provenance is separate
from semantic identity, so equal mathematics may retain different declarations.

(xc-expression-backends)=
## Capability boundary

The sealed declaration's rho-only `evaluate` endpoint is a diagnostic CPU scalar call.
It neither compiles code nor grants native SCF, force, response or CUDA admission.
Explicit compiled CPU point/batch programs use the separate API below;
compilation alone does not qualify a formula scientifically.

(xc-expression-native)=
### Explicit native CPU point/batch programs

`xc.expression_program(formula, order=0|1|2)` builds a separate immutable scalar
derivative recipe. It uses canonical Graph differentiation, associative
canonicalization and small-integer power lowering. Exported graphs and audit
payloads are detached. The declaration's identity and replay semantics remain
unchanged; program identity additionally records the output contract and graph.

```python
from pathlib import Path
import numpy as np
from generativeqc_compiler.common.cpp_adapter import CppCompilerAdapter

program = xc.expression_program(formula, order=2)
native = xc.compile_expression(
    program,
    compiler=CppCompilerAdapter(Path("/usr/bin/g++")),
    cache=Path("/absolute/persistent/compiler-cache"),
)
point = native.point(rho_a=0.2, rho_b=0.03)
batch = native.evaluate(np.array([[0., .2], [0., .03]], dtype=np.float64))
```

Compilation is explicit, standalone CPU C++, using `ScalarCEmitter` and the shared
compiler/cache adapter; it does not load the full native library. A verified
`sccache` (0.16.0+ for runtime JIT) or `ccache` launcher is required on a cache miss.
The compiled artifact records source, toolchain and binary identity. Artifact
hits replay without compiling; source/binary integrity checks remain active.
The current adapter uses the existing Unix-style C++ shared-library toolchain.

`UserExpressionProgram` owns only the immutable mathematical recipe, detached
graphs, output labels and identity. Its `compile(compiler=..., cache=...)` method
returns a hash-verified compiled artifact without loading a DSO or allocating
point buffers. `xc.compile_expression(program, compiler=..., cache=...)` returns
a `NativeUserExpression` owned by the Python runtime, which retains the loaded
library/function and owns input snapshots, output scratch and publication.
The fixed batch loop and pointer/count/finite-domain checks live in
`src/dft/xc_user_expression_point.hpp`; canonical scalar roots are emitted by the
compiler. This introduces no alternate mathematical engine or user callback.
The header is a declared wheel asset. A checked copy is staged beside generated
source under its logical basename, preserving source/header identity across
checkout and installed resolution. Missing assets and corrupt staged source,
header or compiled artifacts fail explicitly. No checkout fallback repairs an
installed package with a missing asset. A cache miss also reports missing or
failed compiler/cache prerequisites instead of choosing an interpreter.

Rows are energy density (hartree/bohr^3), then derivatives in declared feature
order, then the packed row-major upper Hessian. For `n` features, orders zero,
one and two return `1`, `1+n` and `1+n+n*(n+1)/2` rows respectively. Batch input
is a float64 ndarray of shape `(n, npoint)`; noncontiguous inputs are copied.
`point()` takes precisely the named features of the declaration. All rows are
validated even for a constant expression: `sigma_ab` may be signed but must
satisfy the gradient Gram bound, up to a binary64 rounding tolerance. Built-in
XC's separate interior-v1 validation is unchanged.

The Python runtime tiles larger requests into calls of at most 65,536 points,
the compiled ABI limit. For the largest layout (seven features) at order two,
per-tile input snapshot and output scratch contain at most 21.5 MiB of FP64 data.
The result assembly and immutable publication each require storage proportional
to the full output (up to 288 bytes per point each); this is not a streaming
output API. Separate compiler bounds still limit
derivative graphs to 8,192 nodes, derivative exact coefficients to 512 bits and
generated source to 262,144 bytes. Empty batches return the correctly shaped empty
result. Nonfinite or nonphysical input, wrong dtype or shape, resource failures and
nonfinite output fail explicitly. No caller output buffer is accepted: failure in
any tile discards the entire pending result and leaves earlier returned results
unchanged. Successful outputs have detached, read-only byte storage. There is no
interpreter or reference fallback.

Successful compilation establishes a compiled point/batch artifact, and successful
calls establish only those finite pointwise outputs. Independent polynomial
tests exercise the complete endpoints; a custom polynomial is not thereby a
physically calibrated XC functional. `formula.capability()` remains the sealed
declaration's qualification report, separate from an individual compiled artifact.

(xc-expression-method)=
### Native CPU self-consistent energy and forces

Compile explicitly once, then pass the compiled method to `Calculator`:

```python
from pathlib import Path
from generativeqc import Calculator
from generativeqc.extensions import xc
from generativeqc_compiler.common.cpp_adapter import CppCompilerAdapter

# Spin-scaled Slater exchange. This example does not include correlation.
formula = xc.expression(
    "-0.9305257363491002 * (xp.pow(rho_a, 4/3) + xp.pow(rho_b, 4/3))",
    language="semilocal",
)
method = xc.compile_expression_method(
    formula, compiler=CppCompilerAdapter("c++"), cache=Path(".cache/user-xc"),
    spin="unpolarized",
)
calculator = Calculator(method=method, basis="sto-3g")
result = calculator.singlepoint(
    [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.4))],
    properties=("energy", "forces"),
)
```

`spin="unpolarized"` selects RKS (half the total density, gradient and tau per
spin); `spin="polarized"` selects UKS and uses the system's multiplicity.
The energy and automatic feature derivatives enter the physical Fock at **every
SCF iteration**, including the tau weak-form term for generalized KS. Complete
forces include the matching stationary XC response, moving quadrature and
partition weights, overlap/Pulay, one-electron, Coulomb and nuclear terms.
Prepared batch replay uses the same point program after geometry changes.

The CPU molecular domain is POSIX, binary64, all-electron, and subject to
native grid, basis, convergence and stationary work bounds. Both RKS and UKS
admit Direct Coulomb and, for first-order energy and forces, explicit
`density_fitting="cpu"` with an explicit all-electron `auxiliary_basis`
(Cartesian or spherical orbital and auxiliary bases). The prepared native
fitted Coulomb owner supplies the physical J and its analytic metric and
three-center derivative. The compiled XC expression is unchanged: a fit does
not select a named functional or revert to Direct. Automatic fitting, fitted
second-order response, mixed precision, preliminary SCF, and extra
exchange/dispersion are not supported by this API.
Nonfinite features/outputs and negative rho/tau fail without clipping or
publishing successful results. There is no Python SCF callback, post-SCF
substitution, or reference fallback. The explicit C++ compile needs the normal
compiler cache and a trusted local cache directory; the artifact is native code.
Preparation and execution never run the compiler. Built-in selectors keep their
existing AOT path.

For analytic molecular HVPs and dense Hessians, opt in with
`xc.compile_expression_method(..., response_order=2)` and use the resulting
method with `Calculator.hessian_vector_product` or `Calculator.hessian`.
This requires an installed native CPU Hessian owner, an all-electron Direct
FP64 RKS calculation and an original `("rho",)` expression in the bounded
polynomial grammar. The compiler checks vacuum energy and finite derivative
domains, including either spin at zero. No floor replaces a singular
derivative. Nonpolynomial expressions, sigma/tau, UKS and CUDA are not admitted
for molecular second order.

The same explicitly compiled point artifact supplies the physical Fock and
the second-order leaf. The native owner borrows this leaf from the accepted
SCF generation and reuses the existing fixed-grid CPKS, moving-grid XC,
Direct integral and nuclear sources. Dense Hessians assemble scalar columns
from the same owner; there is no displaced production SCF or Python response
fallback. Per-endpoint resource and convergence caps remain enforced.

`method.method_ir` names the original expression, not a built-in functional;
`calculator.ks_options.execution_plan` reports the user-expression lowerer.
`xc.inspect(formula)["capability"]` reports only the sealed declaration: it does
not become a validation receipt for a particular compiled or converged model.
Neither `method.compose(..., xc=formula)` nor a bare `UserExpression` grants
molecular execution. The end-to-end gates in
`tests/python/test_xc_user_expression_scf.py` compare hand-derived XC energy and
physical Fock at the native density and reconverged central differences of
complete forces. The Slater and tail-regularized PBE exchange controls compare
energy, physical Fock and density with separately converged Libxc-backed SCF.
The explicit `1e-24 bohr^-3` density shift in the PBE control makes its
expression differentiable at zero spin; it is neither a silent runtime floor
nor an implementation of PBE correlation.

### Native CUDA self-consistent energy and forces

To target CUDA, pass an explicit compiler in addition to the host compiler:

```python
from generativeqc_compiler.common.cuda_adapter import CudaCompilerAdapter
from generativeqc_compiler.common.cuda_target import cuda_target_info

method = xc.compile_expression_method(
    formula, compiler=CppCompilerAdapter("c++"), cache=Path(".cache/user-xc"),
    cuda_compiler=CudaCompilerAdapter(Path("/usr/local/cuda/bin/nvcc"), cuda_target_info("sm_120")),
)
calculator = Calculator(method=method, basis="sto-3g", device="cuda")
```

CUDA accepts an architecture-matched `sm_120` module and uses the same
strict-FP64, all-electron contract for both RKS and UKS. It admits Direct
Coulomb and explicit `density_fitting="cuda"` with an explicit all-electron
`auxiliary_basis` (Cartesian or spherical orbital and auxiliary bases). For
explicitly compiled user formulas the original features, including an empty UKS
spin, enter the evaluator without Libxc work-density projection. Analytic
forces require a three-iteration grid partition and a packaged staged
stationary consumer for the requested ingredient layout and spin: Direct forces
admit Cartesian and spherical orbital bases through d plus spherical f shells
(Cartesian f Direct forces fail closed), and CUDA DF-J forces admit Cartesian
and spherical orbital bases through f when the prepared DF metric passes
fixed-cutoff response validation (threshold-boundary metrics fail closed). With a
reduced build inventory, an energy-only CUDA calculation can work even when no
force consumer is linked; an explicit force request then raises rather than
running on CPU.

For standalone build qualification, enable automatic CUDA XC AOT and include
`LDA_C_VWN;GGA_X_PBE;MGGA_X_R2SCAN` in
`GENERATIVEQC_AUTOMATIC_XC_CUDA_FUNCTIONALS`. The corresponding staged native
force profiles are `libxc_196615_{rks,uks}`, `libxc_196709_{rks,uks}` and
`libxc_197105_{rks,uks}`. The build ships the shared geometry/integral consumers
through these profiles; the custom expression replaces their point producer
locally and does not use or register any of their built-in mathematics.
