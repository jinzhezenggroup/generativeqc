"""Bounded declaration adapter into the canonical scalar Graph; no execution admission."""

from __future__ import annotations

import ast
import json
import math
from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType

from generativeqc_compiler.common.provenance import canonical_hash
from generativeqc_compiler.integral.expr import Expr, Graph, ScalarDomain

SCHEMA = "generativeqc.xc-expression.v2"
SEMILOCAL_SCHEMA = "generativeqc.xc-expression.v4"
FEATURES = ("rho_a", "rho_b")
FEATURE_CONTRACTS = MappingProxyType(
    {
        ("rho",): FEATURES,
        ("rho", "sigma"): (*FEATURES, "sigma_aa", "sigma_ab", "sigma_bb"),
        ("rho", "sigma", "tau"): (
            *FEATURES,
            "sigma_aa",
            "sigma_ab",
            "sigma_bb",
            "tau_a",
            "tau_b",
        ),
    }
)
MAX_SOURCE = 4096
MAX_AST = 256
MAX_DEPTH = 32
MAX_GRAPH = 512
MAX_DEGREE = 8


def _coefficient(value: Fraction) -> Fraction:
    if max(value.numerator.bit_length(), value.denominator.bit_length()) > 256:
        raise ValueError("coefficient exceeds 256-bit budget")
    if not math.isfinite(float(value)):
        raise ValueError("nonfinite coefficient")
    return value


def require_physical_domain(
    graph: Graph, roots: tuple[Expr, ...], features: tuple[str, ...]
) -> None:
    """Require real-valued primitive domains including vacuum and zero spin."""
    domains = {
        name: ScalarDomain.REAL if name == "sigma_ab" else ScalarDomain.NONNEGATIVE
        for name in features
    }
    violations = graph.domain_violations(roots, domains, require_proof=True)
    if violations:
        error = violations[0]
        raise ValueError(
            f"{error.operation} requires a proven {error.requirement} operand "
            "over the declared features, including vacuum and zero spin"
        )


def _capture(
    source: str, features: tuple[str, ...], *, semilocal: bool
) -> tuple[Graph, Expr]:
    if type(source) is not str:
        raise TypeError(
            "expression requires a string declaration, never a callable or Graph"
        )
    if not source.strip() or len(source) > MAX_SOURCE:
        raise ValueError("expression source must contain 1..4096 characters")
    try:
        tree = ast.parse(source.strip(), mode="eval")
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("invalid bounded scalar declaration") from exc
    pending: list[tuple[ast.AST, int]] = [(tree, 0)]
    count = 0
    while pending:
        node, depth = pending.pop()
        count += 1
        if count > MAX_AST or depth > MAX_DEPTH:
            raise ValueError("expression exceeds AST node/depth budget")
        pending.extend((child, depth + 1) for child in ast.iter_child_nodes(node))
    graph = Graph()
    checked_nodes = 0

    def check_constants() -> None:
        """Bound generated coefficients even when syntax was input-dependent."""
        nonlocal checked_nodes
        for node in graph.nodes[checked_nodes:]:
            if node.operation == "constant":
                if (
                    semilocal
                    and type(node.payload) is float
                    and math.isfinite(node.payload)
                ):
                    continue
                if not isinstance(node.payload, Fraction):
                    raise ValueError("unsupported scalar coefficient payload")
                _coefficient(node.payload)
        checked_nodes = len(graph.nodes)

    def product(left: Expr, right: Expr) -> Expr:
        # Preserve ordinary binary construction and its canonical identity. Only
        # bypass its legacy FP64 unity shortcut for an exact non-unity value.
        for operand in (left, right):
            node = graph.node(operand)
            if (
                node.operation == "constant"
                and isinstance(node.payload, Fraction)
                and node.payload != 1
                and float(node.payload) == 1.0
            ):
                return graph.multiply_many((left, right))
        return left * right

    def power(
        base: Expr, degree: int, value: Fraction | None, exponent: Fraction
    ) -> tuple[Expr, int, Fraction | None]:
        if exponent.denominator == 1 and 0 <= exponent <= 4:
            return (
                base.pow(float(exponent)),
                degree * int(exponent),
                value ** int(exponent) if value is not None else None,
            )
        if semilocal and -4 <= exponent <= 4 and exponent.denominator <= 1024:
            # Use the shared scalar AD/emitter. A fractional exponent is encoded
            # as one binary64 value, not a second rational-power operation.
            result = base.pow(float(exponent))
            require_physical_domain(graph, (result,), features)
            return result, degree * max(1, math.ceil(abs(exponent))), None
        raise ValueError("unsupported power exponent for expression language")

    def visit(node: ast.AST) -> tuple[Expr, int, Fraction | None]:
        constant = None
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if type(node.value) is float and not math.isfinite(node.value):
                raise ValueError("nonfinite literal")
            constant = _coefficient(Fraction(str(node.value)))
            result, degree = graph.constant(constant), 0
        elif isinstance(node, ast.Name) and node.id in features:
            result, degree = graph.variable(node.id), 1
        elif isinstance(node, ast.UnaryOp) and isinstance(
            node.op, (ast.UAdd, ast.USub)
        ):
            result, degree, constant = visit(node.operand)
            if isinstance(node.op, ast.USub):
                result = product(graph.constant(-1), result)
                constant = -constant if constant is not None else None
        elif isinstance(node, ast.BinOp):
            left, ld, lc = visit(node.left)
            right, rd, rc = visit(node.right)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                subtract = isinstance(node.op, ast.Sub)
                if subtract:
                    right = product(graph.constant(-1), right)
                result = left + right
                degree = max(ld, rd)
                if lc is not None and rc is not None:
                    constant = lc - rc if subtract else lc + rc
            elif isinstance(node.op, ast.Mult):
                result, degree = product(left, right), ld + rd
                if lc is not None and rc is not None:
                    constant = lc * rc
            elif isinstance(node.op, ast.Div) and rc is not None and rc != 0:
                result, degree = product(left, graph.constant(_coefficient(1 / rc))), ld
                if lc is not None:
                    constant = lc / rc
            elif semilocal and isinstance(node.op, ast.Div) and rc is None:
                inverse = graph.reciprocal(right)
                require_physical_domain(graph, (inverse,), features)
                result, degree = product(left, inverse), ld + rd
            elif isinstance(node.op, ast.Pow) and rc is not None:
                result, degree, constant = power(left, ld, lc, rc)
            else:
                raise ValueError(
                    "unsupported division, exponent or operator for expression language"
                )
        elif (
            semilocal
            and isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "xp"
            and not node.keywords
        ):
            operation = node.func.attr
            if operation == "pow" and len(node.args) == 2:
                base, degree, value = visit(node.args[0])
                _, _, exponent = visit(node.args[1])
                if exponent is None:
                    raise ValueError("xp.pow requires a constant exponent")
                result, degree, constant = power(base, degree, value, exponent)
            elif operation in ("log1p", "expm1") and len(node.args) == 1:
                arg, degree, _ = visit(node.args[0])
                result = graph.stable_unary(operation, arg)
                require_physical_domain(graph, (result,), features)
            else:
                raise ValueError("unsupported xp intrinsic or argument count")
        else:
            raise ValueError(
                "unsupported syntax or ingredient; allowed features: "
                + "/".join(features)
            )
        if degree > MAX_DEGREE or len(graph.nodes) > MAX_GRAPH:
            raise ValueError("expression exceeds degree/graph budget")
        if constant is not None:
            _coefficient(constant)
        check_constants()
        return result, degree, constant

    try:
        root, _, _ = visit(tree.body)
    except (OverflowError, ZeroDivisionError, TypeError) as exc:
        raise ValueError("constant outside real finite FP64 expression domain") from exc
    graph, (root,) = graph.canonicalize_associative((root,))
    if len(graph.nodes) > MAX_GRAPH:
        raise ValueError("expression exceeds canonical graph budget")
    checked_nodes = 0
    check_constants()
    return graph, root


def _payload(
    graph: Graph, root: Expr, features: tuple[str, ...], *, semilocal: bool
) -> dict:
    graph.node(root)
    keys: dict[int, tuple] = {}

    def structural_key(identifier: int) -> tuple:
        if identifier not in keys:
            node = graph.nodes[identifier]
            children = tuple(structural_key(i) for i in node.arguments)
            if node.operation in ("add", "multiply"):
                children = tuple(sorted(children))
            keys[identifier] = node.operation, str(node.payload), children
        return keys[identifier]

    nodes: list[list] = []
    indices: dict[int, int] = {}

    def visit(identifier: int) -> int:
        if identifier not in indices:
            node = graph.nodes[identifier]
            arguments = node.arguments
            if node.operation in ("add", "multiply"):
                arguments = tuple(sorted(arguments, key=structural_key))
            references = [visit(i) for i in arguments]
            indices[identifier] = len(nodes)
            operation = (
                "fp64"
                if node.operation == "constant" and type(node.payload) is float
                else node.operation
            )
            nodes.append([operation, references, str(node.payload)])
        return indices[identifier]

    root_index = visit(root.identifier)
    payload = {
        "schema": SCHEMA,
        "features": list(FEATURES),
        "spin": "collinear-spin-resolved",
        "energy": "per-volume",
        "units": {"rho": "bohr^-3", "energy": "hartree/bohr^3"},
        "dtype": "float64",
        "domain": "finite nonnegative rho; finite pointwise result; no clipping",
        "language": "rho-polynomial-degree-8; constant-division; powers-0..4",
        "nodes": nodes,
        "root": root_index,
    }
    if features != FEATURES:
        payload.update(
            schema="generativeqc.xc-expression.v3",
            features=list(features),
            domain="finite physical rho/sigma/tau; finite pointwise results; no clipping",
            language="semilocal-polynomial-degree-8; constant-division; powers-0..4",
        )
        payload["units"]["sigma"] = "bohr^-8"
        if "tau_a" in features:
            payload["units"]["tau"] = "bohr^-5"
    if semilocal:
        payload.update(
            schema=SEMILOCAL_SCHEMA,
            domain="finite physical features; proven primitive domains; no clipping",
            language="bounded-semilocal; real-powers; xp.pow/log1p/expm1",
        )
    return payload


@dataclass(frozen=True, slots=True)
class UserExpression:
    """Sealed scalar declaration, distinct from scientifically admitted FunctionalSpec.

    The descriptive name never contributes built-in qualification. Graph exports
    are fresh mutable copies; no caller-owned Graph or Python callback is retained.
    """

    source: str
    name: str = "user-expression"
    ingredients: tuple[str, ...] = ("rho",)
    language: str = "polynomial"
    _canonical: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate all declarations before sealing their canonical graph."""
        if type(self.name) is not str or not self.name.strip() or len(self.name) > 256:
            raise ValueError("name requires 1..256 characters")
        if (
            type(self.ingredients) is not tuple
            or any(type(name) is not str for name in self.ingredients)
            or self.ingredients not in FEATURE_CONTRACTS
        ):
            raise ValueError(
                "ingredients must declare rho, rho/sigma or rho/sigma/tau in order"
            )
        if type(self.language) is not str or self.language not in (
            "polynomial",
            "semilocal",
        ):
            raise ValueError("language must be 'polynomial' or 'semilocal'")
        semilocal = self.language == "semilocal"
        graph, root = _capture(self.source, self.features, semilocal=semilocal)
        object.__setattr__(
            self,
            "_canonical",
            json.dumps(
                _payload(graph, root, self.features, semilocal=semilocal),
                sort_keys=True,
                allow_nan=False,
            ),
        )

    @property
    def features(self) -> tuple[str, ...]:
        """Return the complete ordered spin-resolved feature signature."""
        return FEATURE_CONTRACTS[self.ingredients]

    @property
    def identity(self) -> str:
        """Hash canonical mathematics and contract, excluding name and source spelling."""
        return canonical_hash(json.loads(self._canonical))

    def to_payload(self) -> dict:
        """Return detached declaration and canonical payload for auditing."""
        return {
            "source": self.source,
            "name": self.name,
            "canonical": json.loads(self._canonical),
            "identity": self.identity,
        }

    def dumps(self) -> str:
        """Serialize source, descriptive name, canonical mathematics and identity."""
        return json.dumps(self.to_payload(), sort_keys=True, allow_nan=False)

    @classmethod
    def loads(cls, value: str) -> UserExpression:
        """Revalidate the declaration and its canonical relation on replay."""
        if type(value) is not str or len(value) > 65536:
            raise ValueError("serialized declaration exceeds budget")
        try:
            payload = json.loads(value)
            envelope_hash = canonical_hash(payload)
        except RecursionError as exc:
            raise ValueError(
                "serialized declaration exceeds JSON nesting budget"
            ) from exc
        if type(payload) is not dict or set(payload) != {
            "source",
            "name",
            "canonical",
            "identity",
        }:
            raise ValueError("invalid expression envelope")
        canonical = payload["canonical"]
        features = canonical.get("features") if type(canonical) is dict else None
        ingredients = next(
            (
                key
                for key, names in FEATURE_CONTRACTS.items()
                if list(names) == features
            ),
            None,
        )
        if ingredients is None:
            raise ValueError("invalid expression canonical features")
        result = cls(
            payload["source"],
            name=payload["name"],
            ingredients=ingredients,
            language="semilocal"
            if canonical.get("schema") == SEMILOCAL_SCHEMA
            else "polynomial",
        )
        # JSON identity preserves index types; Python equality aliases True/1/1.0.
        if canonical_hash(result.to_payload()) != envelope_hash:
            raise ValueError("expression declaration/canonical identity mismatch")
        return result

    def scalar_graph(self) -> tuple[Graph, Expr]:
        """Export detached canonical mathematics for compiler research, without admission."""
        payload = json.loads(self._canonical)
        graph = Graph()
        values: list[Expr] = []
        for operation, arguments, value in payload["nodes"]:
            operands = [values[i] for i in arguments]
            if operation == "constant":
                node = graph.constant(Fraction(value))
            elif operation == "fp64":
                node = graph.approximate_constant(float(value))
            elif operation == "variable":
                node = graph.variable(value)
            elif operation == "add":
                node = graph.add_many(operands)
            elif operation == "multiply":
                node = graph.multiply_many(operands)
            elif operation == "power":
                node = graph.power(operands[0], float(value))
            elif operation == "reciprocal":
                node = graph.reciprocal(operands[0])
            elif operation in ("log1p", "expm1"):
                node = graph.stable_unary(operation, operands[0])
            else:
                raise ValueError("unsupported sealed graph operation")
            values.append(node)
        return graph, values[payload["root"]]

    def evaluate(self, *, rho_a: float, rho_b: float) -> float:
        """Diagnostic CPU point only, in hartree/bohr^3; never a SCF callback."""
        if self.features != FEATURES:
            raise NotImplementedError("expression.evaluate is the rho-only diagnostic")
        values = {"rho_a": rho_a, "rho_b": rho_b}
        if any(type(v) not in (int, float) for v in values.values()):
            raise TypeError("point inputs require Python FP64 floats or integers")
        try:
            values = {k: float(v) for k, v in values.items()}
            if any(not math.isfinite(v) or v < 0 for v in values.values()):
                raise ValueError("rho inputs require finite nonnegative values")
            graph, root = self.scalar_graph()
            result = graph.evaluate(root, values)
            if not math.isfinite(result):
                raise ValueError("nonfinite pointwise result")
        except (OverflowError, ZeroDivisionError) as exc:
            raise ValueError("point outside finite FP64 evaluation domain") from exc
        return result

    def capability(self) -> dict:
        """Representation carries no per-expression numerical or endpoint entitlement."""
        return {
            "representable": True,
            "pointwise_validated": "UNQUALIFIED",
            "cpu": {
                "compiled": "UNQUALIFIED",
                "scf": "UNQUALIFIED",
                "forces": "UNQUALIFIED",
            },
            "cuda": {
                "compiled": "UNQUALIFIED",
                "scf": "UNQUALIFIED",
                "forces": "UNQUALIFIED",
            },
        }
