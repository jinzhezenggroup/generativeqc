"""Backend-neutral scalar code generation for semilocal XC point evaluators.

This module owns the shared FunctionalSpec -> scalar Graph -> derivative roots
path used by AOT CPU and CUDA wrappers. Backend entry points may choose ABI
names and function qualifiers, but they must not rebuild or redifferentiate the
scientific expression independently.
"""

import typing
from fractions import Fraction

from generativeqc_compiler.common.provenance import canonical_hash
from generativeqc_compiler.integral.expr import (
    AlgebraForm,
    PowerLowering,
    ScalarDomain,
)
from generativeqc_compiler.integral.scalar_c import ScalarCEmitter

from .domain import feature_domains
from .equal_spin import EQUAL_SPIN_BINDINGS, equal_spin_roots
from .expression_dispatch import (
    build_energy_expression,
    build_pointwise_energy_expression,
)
from .scan_maple import scan_runtime_policy
from .spec import FunctionalSpec


def build_roots(
    spec: typing.Any,
    outputs: typing.Any,
    *,
    production: bool = False,
    variable_domains: dict[str, ScalarDomain] | None = None,
    pointwise_bulk: bool = False,
) -> tuple[typing.Any, typing.Any, str]:
    """Build requested derivative roots and their canonical expression identity."""

    if type(pointwise_bulk) is not bool:
        raise TypeError("pointwise_bulk must be bool")
    if pointwise_bulk and production:
        raise ValueError("pointwise bulk lowering cannot claim production semantics")
    if pointwise_bulk:
        graph, energy, variables = build_pointwise_energy_expression(spec)
    else:
        graph, energy, variables = build_energy_expression(spec, production=production)
    derivatives = {(): energy}
    for output in outputs:
        for depth in range(1, len(output) + 1):
            key = output[:depth]
            if key not in derivatives:
                derivatives[key] = graph.differentiate(
                    derivatives[key[:-1]], variables[key[-1]]
                )
    roots = tuple(derivatives[output] for output in outputs)
    violations = (
        graph.domain_violations(roots, variable_domains)
        if variable_domains is not None
        else ()
    )
    if not violations:
        graph, roots = graph.apply_algebra_form(
            roots,
            AlgebraForm.FACTORED_NARY,
            power_lowering=PowerLowering.RATIONAL,
            variable_domains=variable_domains,
        )
    reachable = graph.topological_order(roots)
    indices = {index: i for i, index in enumerate(reachable)}
    payload = {
        "spec": spec.to_payload(),
        "outputs": outputs,
        **({"representation": "pointwise-bulk"} if pointwise_bulk else {}),
        "optimization": "domain-preserving-raw" if violations else "after",
        **(
            {
                "variable_domains": {
                    name: domain.value
                    for name, domain in sorted(variable_domains.items())
                }
            }
            if variable_domains is not None
            else {}
        ),
        "nodes": [
            (
                graph.nodes[i].operation,
                [indices[j] for j in graph.nodes[i].arguments],
                str(graph.nodes[i].payload),
            )
            for i in reachable
        ],
        "roots": [indices[root.identifier] for root in roots],
    }
    return graph, roots, canonical_hash(payload)


def polarized_feature_count(spec: typing.Any) -> int:
    """Return the native first-derivative ABI width for one polarized functional."""

    if spec.spin != "polarized":
        raise ValueError("native semilocal lowering requires polarized FunctionalSpec")
    if spec.ingredients == ("rho",):
        return 2
    if spec.ingredients == ("rho", "sigma"):
        return 5
    if spec.ingredients == ("rho", "sigma", "tau"):
        return 7
    raise ValueError(
        "native semilocal lowering requires rho, rho/sigma or rho/sigma/tau FunctionalSpec"
    )


def emit_polarized_semilocal_direction(
    spec: FunctionalSpec,
    *,
    value_type: str,
    function_name: str,
    function_qualifier: str,
    frozen_feature_sets: tuple[tuple[int, ...], ...] = (),
) -> str:
    """Emit a directional vxc action over the production energy's active branch.

    Both input vectors follow the polarized feature order. The emitted return
    value carries the primal needed by moving quadrature, and H_xc times the
    input direction without exposing or storing a point Hessian. A frozen
    subspace is selected only when both its inputs and their directions are
    exactly zero. Specializing the potential before differentiation avoids
    multiplying the singular normal curvature by a zero tangent.
    """
    count = polarized_feature_count(spec)
    features = spec.features[:count]
    outputs = ((), *((row,) for row in range(count)))
    bindings = {name: f"features[{index}]" for index, name in enumerate(features)}
    bindings.update(
        {f"direction_{index}": f"direction[{index}]" for index in range(count)}
    )

    def body(frozen: tuple[int, ...]) -> list[str]:
        graph, roots, _ = build_roots(spec, outputs, production=True)
        if frozen:
            roots = graph.replace_subexpressions(
                roots, {graph.variable(features[i]): graph.constant(0) for i in frozen}
            )
            graph, roots = graph.lower_rational_powers(roots)
        directions = {
            name: graph.constant(0)
            if index in frozen
            else graph.variable(f"direction_{index}")
            for index, name in enumerate(features)
        }
        actions = tuple(
            graph.differentiate(
                root, graph.variable(features[0]), leaf_derivatives=directions
            )
            for root in roots[1:]
        )
        n_roots = len(roots)
        graph, combined = graph.lower_rational_powers((*roots, *actions))
        roots, actions = combined[:n_roots], combined[n_roots:]
        emitter = ScalarCEmitter(graph, bindings, coalesce_branches=True)
        emitter.emit(combined)
        energy, *partials = map(emitter.reference, roots)
        tangent = ", ".join(map(emitter.reference, actions))
        return [
            *emitter.lines,
            f"  return {{{energy}, {{{', '.join(partials)}}}, {{{tangent}}}}};",
        ]

    branches = []
    for frozen in frozen_feature_sets:
        predicate = " && ".join(
            f"features[{i}] == 0.0 && direction[{i}] == 0.0" for i in frozen
        )
        branches.extend(
            [f"  if ({predicate}) {{", *("  " + line for line in body(frozen)), "  }"]
        )
    return "\n".join(
        [
            f"struct {value_type} {{",
            "  double energy_density;",
            f"  double feature_derivative[{count}], directional_derivative[{count}];",
            "};",
            f"{function_qualifier} {value_type} {function_name}(",
            "    const double* features, const double* direction) {",
            *branches,
            *body(()),
            "}",
            "",
        ]
    )


def emit_polarized_semilocal(
    spec: typing.Any,
    *,
    value_type: str,
    function_name: str,
    identity_constant: str,
    production: bool = False,
    declarations: tuple[str, ...] = (),
    function_qualifier: str = "inline",
    pointwise_bulk: bool = False,
    equal_spin_function_name: str | None = None,
    scalar_type: str = "double",
) -> str:
    """Emit polarized LDA/GGA/MGGA E/vxc from the canonical scalar Graph.

    function_qualifier is a backend ABI choice such as inline on the host or
    __device__ inline for CUDA. It does not participate in the mathematical
    expression identity. Every CUDA lowering gets an equal-spin sibling,
    independently of functional identity. It shares already-built polarized
    partials only after paired work inputs have been proven identical.

    ``scalar_type`` selects the parameter/result ABI, intermediate arithmetic,
    constants and elementary functions, not just final result storage. The
    expression identity is mathematical and unchanged; emitted source identity
    distinguishes precisions. Float emission alone is not molecular admission:
    a consumer must qualify its budget and retain the strict boundary fallback.
    """

    if scalar_type not in ("double", "float"):
        raise ValueError("scalar type must be double or float")
    zero = "0.0f" if scalar_type == "float" else "0.0"
    feature_count = polarized_feature_count(spec)
    if feature_count == 2:
        signature = (
            f"{function_qualifier} {value_type} {function_name}(",
            f"    {scalar_type} rho_a, {scalar_type} rho_b) {{",
        )
        prelude = (
            f"  const {scalar_type} sigma_aa = {zero};",
            f"  const {scalar_type} sigma_ab = {zero};",
            f"  const {scalar_type} sigma_bb = {zero};",
            f"  const {scalar_type} tau_a = {zero};",
            f"  const {scalar_type} tau_b = {zero};",
        )
    elif feature_count == 5:
        signature = (
            f"{function_qualifier} {value_type} {function_name}(",
            f"    {scalar_type} rho_a, {scalar_type} rho_b, {scalar_type} sigma_aa, {scalar_type} sigma_ab, {scalar_type} sigma_bb) {{",
        )
        prelude = (
            f"  const {scalar_type} tau_a = {zero};",
            f"  const {scalar_type} tau_b = {zero};",
        )
    else:
        signature = (
            f"{function_qualifier} {value_type} {function_name}(",
            f"    {scalar_type} rho_a, {scalar_type} rho_b, {scalar_type} sigma_aa, {scalar_type} sigma_ab,",
            f"    {scalar_type} sigma_bb, {scalar_type} tau_a, {scalar_type} tau_b) {{",
        )
        prelude = ()

    outputs = ((), *((i,) for i in range(feature_count)))
    graph, roots, expression_hash = build_roots(
        spec,
        outputs,
        production=production,
        pointwise_bulk=pointwise_bulk,
    )
    emitter = ScalarCEmitter(
        graph,
        {name: name for name in spec.features},
        scalar_type=scalar_type,
        coalesce_branches=True,
    )
    emitter.emit(roots)
    references = [emitter.reference(root) for root in roots]
    source = "\n".join(
        [
            f"struct {value_type} {{",
            f"  {scalar_type} energy_density;",
            f"  {scalar_type} feature_derivative[{feature_count}];",
            "};",
            f'inline constexpr const char* {identity_constant} = "{expression_hash}";',
            *declarations,
            *signature,
            *prelude,
            *emitter.lines,
            "  return {" + references[0] + ", {" + ", ".join(references[1:]) + "}};",
            "}",
            "",
        ]
    )
    if equal_spin_function_name is None and "__device__" in function_qualifier.split():
        equal_spin_function_name = f"{function_name}_equal_spin"
    if equal_spin_function_name is None:
        return source
    restricted_roots = equal_spin_roots(graph, roots)
    restricted_emitter = ScalarCEmitter(
        graph,
        {name: name for name in spec.features},
        scalar_type=scalar_type,
        coalesce_branches=True,
    )
    restricted_emitter.emit(restricted_roots)
    restricted_refs = [restricted_emitter.reference(root) for root in restricted_roots]
    restricted_identity = canonical_hash(
        {"expression": expression_hash, "equal_spin_bindings": EQUAL_SPIN_BINDINGS}
    )
    return source + "\n".join(
        [
            f'inline constexpr const char* {identity_constant}EqualSpin = "{restricted_identity}";',
            "// Requires identical paired work inputs; polarized partials are preserved.",
            f"{function_qualifier} {value_type} {equal_spin_function_name}(",
            *signature[1:],
            *prelude,
            *restricted_emitter.lines,
            "  return {"
            + restricted_refs[0]
            + ", {"
            + ", ".join(restricted_refs[1:])
            + "}};",
            "}",
            "",
        ]
    )


def _r2scan_component_program(
    component: str,
) -> tuple[typing.Any, typing.Any, str, typing.Any, dict[str, ScalarDomain]]:
    """Build one raw SCAN-family component over Libxc-sanitized work inputs."""

    spec = FunctionalSpec(
        f"{component}_PRODUCTION",
        ((component, Fraction(1)),),
        spin="polarized",
    )
    outputs = ((), *((i,) for i in range(len(spec.features))))
    work_domains = feature_domains(spec, sanitized_mgga=True)
    graph, roots, expression_hash = build_roots(
        spec,
        outputs,
        production=True,
        variable_domains=work_domains,
    )
    violations = graph.domain_violations(roots, work_domains)
    if violations:
        raise RuntimeError(
            f"{component} remains singular on the declared Libxc work domain: "
            f"{violations[:3]!r}"
        )
    return graph, roots, expression_hash, scan_runtime_policy(component), work_domains


def emit_r2scan_program(
    *,
    value_type: str,
    function_name: str,
    identity_constant: str,
    qualifier: str,
    include_equal_spin: bool | None = None,
    scalar_type: str = "double",
) -> str:
    """Emit r2SCAN with unchanged component-wise Libxc boundary semantics.

    The optional equal-spin sibling applies the same thresholds, work-input
    floors and original-density energy rescaling before sharing scalar work.
    ``scalar_type`` selects component graph arithmetic and result storage;
    work-input conditioning and original-density rescaling remain FP64. A
    float consumer must independently admit its interior domain and retain
    strict evaluation for unqualified tails or nonfinite component results.
    """

    if scalar_type not in ("double", "float"):
        raise ValueError("scalar type must be double or float")
    if include_equal_spin is None:
        include_equal_spin = "__device__" in qualifier.split()
    component_rows = []
    roots_for_component = {}
    for tag, component in (
        ("X", "MGGA_X_R2SCAN"),
        ("C", "MGGA_C_R2SCAN"),
    ):
        graph, roots, expression_hash, policy, work_domains = _r2scan_component_program(
            component
        )
        emitter = ScalarCEmitter(
            graph,
            {name: name for name in work_domains},
            scalar_type=scalar_type,
            coalesce_branches=True,
        )
        emitter.emit(roots)
        roots_for_component[tag] = roots
        references = [emitter.reference(root) for root in roots]
        component_rows.append(
            (tag, component, expression_hash, policy, emitter, references)
        )

    identity = canonical_hash(
        {
            "schema": "r2scan-production/libxc-7.0-work-mgga-v1",
            "components": [
                {
                    "name": component,
                    "expression": expression_hash,
                    "runtime_policy": policy.to_payload(),
                }
                for _, component, expression_hash, policy, _, _ in component_rows
            ],
        }
    )
    lines = [
        f"struct {value_type} {{",
        f"  {scalar_type} energy_density{{}};",
        f"  {scalar_type} feature_derivative[7]{{}};",
        "};",
        f'inline constexpr const char* {identity_constant} = "{identity}";',
        'inline constexpr const char* kR2scanProductionPolicy = "libxc-7.0/work-mgga-v1";',
    ]
    for tag, _, expression_hash, policy, emitter, references in component_rows:
        prefix = f"kR2scan{tag}"
        raw_name = f"{function_name}_{tag.lower()}_raw"
        lines.extend(
            [
                f'inline constexpr const char* {prefix}ExpressionIdentity = "{expression_hash}";',
                f"inline constexpr double {prefix}DensityThreshold = {policy.density_threshold.hex()};",
                f"inline constexpr double {prefix}SigmaThreshold = {policy.sigma_threshold.hex()};",
                f"inline constexpr double {prefix}TauThreshold = {policy.tau_threshold.hex()};",
                f"{qualifier} {value_type} {raw_name}(",
                f"    {scalar_type} rho_a, {scalar_type} rho_b, {scalar_type} sigma_aa, {scalar_type} sigma_ab,",
                f"    {scalar_type} sigma_bb, {scalar_type} tau_a, {scalar_type} tau_b) {{",
                *emitter.lines,
                "  return {"
                + references[0]
                + ", {"
                + ", ".join(references[1:])
                + "}};",
                "}",
                "",
            ]
        )
        if include_equal_spin:
            restricted_roots = equal_spin_roots(emitter.graph, roots_for_component[tag])
            restricted_emitter = ScalarCEmitter(
                emitter.graph,
                emitter.variables,
                scalar_type=scalar_type,
                coalesce_branches=True,
            )
            restricted_emitter.emit(restricted_roots)
            restricted_refs = [
                restricted_emitter.reference(root) for root in restricted_roots
            ]
            lines.extend(
                [
                    f"{qualifier} {value_type} {raw_name}_equal_spin(",
                    f"    {scalar_type} rho_a, {scalar_type} rho_b, {scalar_type} sigma_aa, {scalar_type} sigma_ab,",
                    f"    {scalar_type} sigma_bb, {scalar_type} tau_a, {scalar_type} tau_b) {{",
                    *restricted_emitter.lines,
                    "  return {"
                    + restricted_refs[0]
                    + ", {"
                    + ", ".join(restricted_refs[1:])
                    + "}};",
                    "}",
                    "",
                ]
            )

    wrapper_start = len(lines)
    lines.extend(
        [
            f"{qualifier} {value_type} {function_name}(",
            "    double rho_a, double rho_b, double sigma_aa, double sigma_ab,",
            "    double sigma_bb, double tau_a, double tau_b) {",
            f"  {value_type} out{{}};",
            "  const double total_density = rho_a + rho_b;",
        ]
    )
    for tag, _, _, _, _, _ in component_rows:
        prefix = f"kR2scan{tag}"
        raw_name = f"{function_name}_{tag.lower()}_raw"
        lines.extend(
            [
                f"  if (total_density >= {prefix}DensityThreshold) {{",
                f"    const double work_rho_a = fmax({prefix}DensityThreshold, rho_a);",
                f"    const double work_rho_b = fmax({prefix}DensityThreshold, rho_b);",
                f"    const double sigma_floor = {prefix}SigmaThreshold * {prefix}SigmaThreshold;",
                "    const double work_sigma_aa = fmax(sigma_floor, sigma_aa);",
                "    const double work_sigma_bb = fmax(sigma_floor, sigma_bb);",
                "    const double sigma_average = 0.5 * (work_sigma_aa + work_sigma_bb);",
                "    const double work_sigma_ab = fmax(-sigma_average, fmin(sigma_average, sigma_ab));",
                f"    const double work_tau_a = fmax({prefix}TauThreshold, tau_a);",
                f"    const double work_tau_b = fmax({prefix}TauThreshold, tau_b);",
                f"    const auto raw = {raw_name}(",
                "        work_rho_a, work_rho_b, work_sigma_aa, work_sigma_ab,",
                "        work_sigma_bb, work_tau_a, work_tau_b);",
                "    const double work_density = work_rho_a + work_rho_b;",
                "    out.energy_density += raw.energy_density * total_density / work_density;"
                if scalar_type == "double"
                else "    out.energy_density = static_cast<float>(static_cast<double>(out.energy_density) + static_cast<double>(raw.energy_density) * total_density / work_density);",
                "    for (unsigned i = 0; i < 7; ++i)",
                "      out.feature_derivative[i] += raw.feature_derivative[i];",
                "  }",
            ]
        )
    lines.extend(["  return out;", "}", ""])
    if include_equal_spin:
        wrapper = "\n".join(lines[wrapper_start:])
        restricted_identity = canonical_hash(
            {"expression": identity, "equal_spin_bindings": EQUAL_SPIN_BINDINGS}
        )
        lines.append(
            f'inline constexpr const char* {identity_constant}EqualSpin = "{restricted_identity}";'
        )
        for symbol in (
            function_name,
            f"{function_name}_x_raw",
            f"{function_name}_c_raw",
        ):
            wrapper = wrapper.replace(f"{symbol}(", f"{symbol}_equal_spin(")
        lines.append(wrapper)
    return "\n".join(lines)
