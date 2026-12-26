"""Opt-in scalar S/T/V/DF/ERI lowering through g; independent of AOT catalogs.

One compilation unit evaluates one explicit Cartesian primitive component.
Inputs are positive exponents followed by operator centers in xyz order.
Outputs are the raw value followed by first center/xyz derivatives. They are
unnormalized, unscreened atomic-unit quantities; contraction and arbitrary
fixed weights belong to the caller. No HF/DF CUDA method promotion is implied.
"""

import typing

from .df_derivatives import build_df_derivative_kernel
from .expr import AlgebraForm, AlgebraOrdering, RematerializationPolicy
from .ir import OperatorFamily
from .one_electron_derivatives import build_one_electron_derivative_kernel
from .scalar_c import ScalarCEmitter
from .shell_class import build_shell_class_component_kernel
from .shell_signature import BasisConvention


def emit_bounded_component(
    integral: typing.Any, components: typing.Any, *, backend: typing.Any = "cpu"
) -> typing.Any:
    """Emit one first-derivative component using the existing scientific DAG.

    There is deliberately no implicit full-shell default. Spherical consumers
    must transform normalized Cartesian results (and pull weights back). CPU
    exports ``evaluate(inputs, outputs)``; CUDA exposes that device function
    for a caller-owned launch. Callers validate finite inputs and positive
    exponents before invocation, as for the existing primitive CUDA kernels.
    """
    if backend not in ("cpu", "cuda"):
        raise ValueError("bounded component backend must be cpu or cuda")
    if integral.derivative is None or integral.derivative.order != 1:
        raise ValueError("bounded components require first-derivative raw IR")
    if any(
        shell.convention != BasisConvention.CARTESIAN
        for shell in integral.signature.shells
    ):
        raise ValueError(
            "bounded components consume Cartesian primitive signatures; "
            "spherical transforms remain caller-owned"
        )
    from .blocks import RawBlock

    if len(integral.contractions) != 1 or not isinstance(
        integral.contractions[0], RawBlock
    ):
        raise ValueError(
            "bounded components expose raw values/gradients; contract weights outside"
        )
    family = integral.operator.family
    df = family in (
        OperatorFamily.COULOMB_METRIC,
        OperatorFamily.THREE_CENTER_ERI,
    )
    if family == OperatorFamily.FOUR_CENTER_ERI:
        if integral.operator.range_separated:
            raise ValueError(
                "bounded four-center components currently support full-range ERIs"
            )
        if integral.recurrence != "subset_wick":
            raise ValueError(
                "bounded four-center components require subset_wick recurrence"
            )
        kernel = build_shell_class_component_kernel(
            integral.spec, components, integral=integral
        )
        names = ["alpha", "beta", "gamma", "delta"] + [
            f"{center}_{axis}"
            for center in ("first", "second", "third", "fourth")
            for axis in "xyz"
        ]
        boys_count = integral.maximum_coulomb_order + 1
    elif df:
        kernel = build_df_derivative_kernel(integral, components)
        exponent_count = len(integral.signature.shells)
        names = [f"exponent_{i}" for i in range(exponent_count)] + [
            f"center_{i}_{axis}" for i in integral.operator.centers for axis in "xyz"
        ]
        boys_count = kernel.boys_count
    elif family in (
        OperatorFamily.OVERLAP,
        OperatorFamily.KINETIC,
        OperatorFamily.NUCLEAR_ATTRACTION,
    ):
        kernel = build_one_electron_derivative_kernel(integral, components)
        names = ["alpha", "beta"] + [
            f"{'abc'[i]}_{axis}" for i in integral.operator.centers for axis in "xyz"
        ]
        boys_count = kernel.boys_count
    else:
        raise ValueError(f"bounded component backend does not support {family.value}")
    graph = kernel.graph
    roots = (kernel.value,) + tuple(x for axes in kernel.gradients for x in axes)
    if len(tuple(graph.topological_order(roots))) > 30000:
        raise ValueError("component exceeds the 30000-node scalar compilation budget")
    variables = {name: f"inputs[{i}]" for i, name in enumerate(names)}
    if family == OperatorFamily.FOUR_CENTER_ERI:
        variables["kPi"] = "3.141592653589793238462643383279502884"
    variables.update({f"boys_{i}": f"boys[{i}]" for i in range(boys_count)})
    emitter = ScalarCEmitter(graph, variables)
    qualifier = 'extern "C"' if backend == "cpu" else "__device__ __noinline__"
    lines = [
        "#include <cmath>",
        f"{qualifier} void evaluate(const double* inputs, double* outputs) {{",
    ]
    has_boys = kernel.boys_argument is not None and boys_count > 0
    if has_boys:
        emitter.emit((kernel.boys_argument,))
        lines += emitter.lines
        emitter.lines.clear()
        max_order = boys_count - 1
        # Evaluate exp(-t) once and use one positive-term series at the highest
        # order followed by stable downward recurrence for small t; for large t,
        # hoist 0.5 / t and compute sqrt/rsqrt once rather than per Boys order.
        lines += [
            f"  const double t = {emitter.reference(kernel.boys_argument)};",
            "  const double decay = exp(-t);",
            f"  double boys[{boys_count}];",
            f"  if (t < {boys_count + 16}.0) {{",
            "    const double two_t = 2.0 * t;",
            f"    double term = 1.0 / {2 * max_order + 1}.0, sum = term;",
            "    for (unsigned k = 1; k < 512; ++k) {",
            f"      term *= two_t / ({2 * max_order + 1}.0 + 2.0 * k);",
            "      sum += term;",
            "      if (term <= sum * 1e-17) break;",
            "    }",
            f"    boys[{max_order}] = decay * sum;",
        ]
        if max_order > 0:
            lines += [
                f"    for (unsigned n = {max_order}; n > 0; --n)",
                "      boys[n - 1] = (two_t * boys[n] + decay) / (2.0 * n - 1.0);",
            ]
        lines += ["  } else {"]
        if backend == "cuda":
            lines += [
                "    const double inv_sqrt_t = rsqrt(t);",
                "    boys[0] = 0.88622692545275801365 * inv_sqrt_t * (isfinite(t) ? erf(t * inv_sqrt_t) : 1.0);",
            ]
        else:
            lines += [
                "    const double sqrt_t = sqrt(t);",
                "    boys[0] = (0.88622692545275801365 / sqrt_t) * erf(sqrt_t);",
            ]
        if max_order > 0:
            lines += [
                "    const double inv_two_t = 0.5 / t;",
                f"    for (unsigned n = 1; n < {boys_count}; ++n)",
                "      boys[n] = ((2.0 * n - 1.0) * boys[n - 1] - decay) * inv_two_t;",
            ]
        lines += ["  }"]
    if backend == "cuda":
        # Recompute per-coordinate ancestors rather than keeping every gradient
        # root live. Each noinline helper is a separate optimization unit; the
        # caller keeps only a scalar result and the shared Boys array live.
        helpers = ["#include <cmath>"]
        for i, root in enumerate(roots):
            scalar_graph, scalar_roots = graph.apply_algebra_form(
                (root,), AlgebraForm.BINARY
            )
            plan = scalar_graph.materialization_plan(
                scalar_roots,
                RematerializationPolicy.inline_single_use_values(),
                AlgebraOrdering.PRESSURE_AWARE,
            )
            scalar = ScalarCEmitter(scalar_graph, variables, plan)
            scalar.emit(scalar_roots)
            helpers += [
                f"__device__ __noinline__ double component_output_{i}(const double* inputs, const double* boys) {{",
                *scalar.lines,
                f"  return {scalar.reference(scalar_roots[0])};",
                "}",
            ]
        boys = "boys" if has_boys else "nullptr"
        lines += [
            f"  outputs[{i}] = component_output_{i}(inputs, {boys});"
            for i in range(len(roots))
        ]
        return "\n".join(helpers + lines + ["}", ""])
    emitter.emit(roots)
    lines += emitter.lines
    lines += [
        f"  outputs[{i}] = {emitter.reference(root)};" for i, root in enumerate(roots)
    ]
    return "\n".join(lines + ["}", ""])
