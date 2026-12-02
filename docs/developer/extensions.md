# Programmable extension API

`generativeqc.extensions` is the public, versioned construction surface for advanced
users who need to describe supported quantum-chemistry computations without
writing backend-specific CUDA or C++.

The architectural rule is that built-in and user-defined methods share the same
scientific specs and canonical IR. Built-ins may be AOT-compiled for release;
advanced extensions may explicitly opt into JIT, but AOT/JIT must not change the
method's scientific identity.

GenerativeQC uses a **single-wheel** model. The compiler may ship with the normal
package so advanced capabilities are available without a second distribution.
The important boundary is activation: ordinary built-in calculations use
AOT/native artifacts and must not invoke code emission, compiler subprocesses,
or require a local C++/CUDA compilation toolchain. JIT and autotuning are
explicit on-demand capabilities and may require such a toolchain when requested.

## XC and method composition

```python
from generativeqc.extensions import method, xc

my_xc = xc.compose(
    "my-pbe0",
    {"GGA_X_PBE": "3/4", "GGA_C_PBE": "1"},
    exact_exchange="1/4",
)
my_method = method.compose("my-pbe0", xc=my_xc)
ir = method.resolve(my_method)
```

Coefficients accept integers, rational strings, or `Fraction`; floats are
rejected so scientific identity never depends on approximate spelling.
Equivalent custom and built-in compositions canonicalize to the same
`MethodIR.identity`, while manifest identities retain descriptive names.

`method.verify` checks a resolved method against an explicit backend capability.
Representability and execution support remain separate: constructing an IR does
not imply that energy, gradients, Hessians, or a particular backend are
available.

## Custom XC scalar expressions

`generativeqc.extensions.xc` also exposes a restricted string-based scalar XC
expression surface matching `xc.__all__`:

- `xc.expression` and `xc.expression_program` capture and lower polynomial or
  semilocal energy-density strings (`UserExpression`, `UserExpressionProgram`)
  over `rho`, optional `sigma`, and optional `tau`.
- `xc.compile_expression` compiles a point evaluator (`NativeUserExpression`),
  and `xc.compile_expression_method` compiles a molecular KS method binding
  (`CompiledExpressionMethod`) through explicit opt-in compilation.

See the [custom XC scalar expression contract](custom_xc_expressions.md) for
the grammar, domain checks, bounds, and molecular admission limits.

## TensorIR

`generativeqc.extensions.tensor` exposes a curated backend-neutral TensorIR subset:
typed indices/tensors, immutable programs, serialization, optimization, AD and
the interpreter. `tensor.compile(program, target="cpu", mode="jit")` activates
the host compiler only after TensorIR and resource admission. The explicit
CUDA slice uses `tensor.compile(program, target="cuda", cuda_arch="sm_120")`
and the same TensorIR planner, emitter, cache and prepared executor used by
the experimental Array API. Neither path runs as part of a built-in AOT method.

Use `tensor.compile_capabilities(...)` to inspect the same lowering without
probing or invoking a local compiler. A successful report distinguishes
representation/lowering from independent scientific validation and production
promotion, returns bounded resource requirements, and exposes the exact
compiler-owned `identity` that an equivalent explicit JIT request will use.
CUDA reports the canonical plan identity and the generated source hash with
no device, NVCC, runtime library or cache discovery. Unsupported target/mode/IR
requests return no compile identity. The compiled artifact adds
toolchain-specific cache, static-data and binary provenance.
For strict-FP64 CPU TensorIR JIT, the exact prepared graph and emitted C++ source
determine the compilation identity. Descriptive user provenance (such as a custom
method label or notebook origin) does not trigger redundant compilation when the
source is otherwise identical. Explicit precision provenance, diagnostic pass
bisection and order-preservation controls remain part of the codegen policy, so
different execution contracts cannot silently reuse a compiled artifact. This
does not make user TensorIR scientifically validated or activate JIT automatically.

The CUDA slice admits dense, nonempty FP64 tensors (including rank-zero
scalars): inputs, constants, addition, elementwise multiplication and
exponential, sum reductions and broadcasts. Derivative programs produced by
TensorIR AD are checked against the same admission rules. Other operations,
precision policies and architectures are not admitted. Byte, work and node
bounds cover the selected TensorIR plan, not the CUDA context or external
library overhead. NVCC flag overrides are not supported.

Compilation requires an NVCC toolchain supporting `sm_120` but does not create
a device context. It uses the specified NVCC executable (`compiler`) or the
normal configured toolchain discovery. Cache hits verify artifact identity
and hashes and do not launch a compilation; toolchain provenance is still
checked. Use a trusted local cache. The first `execute` prepares the chosen
visible ordinal (`device=0` by default), which must exactly match `sm_120`.
The matching CUDA runtime libraries must be available to the dynamic loader.
Execution accepts host NumPy FP64 arrays and returns detached host arrays;
the native owner holds device storage, staging and its private stream. Calls
are synchronous. Use a `with` block or `close()` to release those resources.
There is no device-buffer/stream borrowing or silent CPU fallback.

## Current boundary

The public API supports composition of already-audited XC/method primitives,
restricted string-declared custom XC scalar expressions
(`xc.expression` / `xc.compile_expression` / `xc.compile_expression_method`),
and a documented TensorIR subset with explicit CPU and bounded CUDA JIT. It
intentionally does not expose arbitrary Python callbacks, an XC expression
decorator, a third-party plugin loader, or a custom-primitive device ABI. Those features require
separate versioned contracts rather than leaking current compiler internals.
