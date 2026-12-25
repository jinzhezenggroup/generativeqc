"""Small symbolic expression DAG with differentiation and structural CSE.

The production CUDA backend cannot afford runtime automatic-differentiation
objects in hot integral recurrences. This module moves that work to code
generation time: expressions are interned into a DAG, differentiated
symbolically, simplified locally, and emitted as scalar temporaries.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from functools import cache, lru_cache
from typing import TYPE_CHECKING, cast

from generativeqc_compiler.common.compiler_work import charge_symbolic_intern
from generativeqc_compiler.common.special_functions import eval_e1_scaled, eval_erfcx
from generativeqc_compiler.common.value_numbering import (
    ValueNumberingDiagnostics,
    ValueNumberTable,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

Coefficient = Fraction | float
Scalar = int | float | Fraction
_TOPOLOGICAL_ORDER_CACHE_LIMIT = 8
_TRANSCENDENTAL_UNARY_OPS = ("atan", "asinh", "erf", "erfcx", "e1_scaled")


def _eval_transcendental_unary(operation: str, value: float) -> float:
    if operation == "erfcx":
        return eval_erfcx(value)
    if operation == "e1_scaled":
        return eval_e1_scaled(value)
    return float(getattr(math, operation)(value))


@dataclass(frozen=True, slots=True)
class Node:
    """One immutable expression node owned by a :class:`Graph`."""

    operation: str
    arguments: tuple[int, ...] = ()
    payload: str | Coefficient | None = None


def _numeric_payload(node: Node) -> float:
    """Extract an exponent only from nodes with a present scalar payload."""
    if node.payload is None:
        raise TypeError("power node requires a numeric exponent")
    return float(node.payload)


def _is_integral_exponent(value: float) -> bool:
    """Match float.is_integer without requiring a float-only attribute."""
    return math.isfinite(value) and math.modf(value)[0] == 0.0


def _real_cbrt(value: float) -> float:
    """Return the real cube root, compatible with Python 3.10+ (``math.cbrt`` is 3.11+)."""
    if hasattr(math, "cbrt"):
        return math.cbrt(value)
    if not math.isfinite(value) or value == 0.0:
        return value
    return math.copysign(abs(value) ** (1.0 / 3.0), value)


def _exact_small_rational_exponent(
    value: float,
    *,
    denominators: tuple[int, ...] = (1, 2, 3, 4, 6),
    tolerance: float = 1.0e-15,
) -> Fraction | None:
    """Match a finite float exponent to a small-denominator exact rational.

    Used by symbolic differentiation to prevent 1-ULP IEEE drift (such as
    ``4.0/3.0 - 1.0 != 1.0/3.0``) from breaking structural CSE, and by
    rational power lowering to factor shared ``sqrt``/``cbrt`` root bases.
    """
    if not math.isfinite(value):
        return None
    if value == 0.0:
        return Fraction(0, 1)
    for denominator in denominators:
        scaled = value * denominator
        numerator = round(scaled)
        if numerator == 0:
            continue
        if abs(value - numerator / denominator) <= tolerance * max(1.0, abs(value)):
            return Fraction(numerator, denominator)
    return None


@dataclass(frozen=True, slots=True)
class SsaValueLifetime:
    """Definition and final-consumption events for one materialized value."""

    identifier: int
    operation: str
    definition_index: int
    last_use_index: int
    use_count: int


@dataclass(frozen=True, slots=True)
class SsaAnalysis:
    """Deterministic use/liveness summary for one ordered set of DAG roots.

    Constants and external variables are not materialized by the CUDA scalar
    emitter, so their dependency edges contribute to operation counts but not
    to the live-value estimate. Root reads are modeled as ordered output events
    after the last arithmetic definition, matching the current emitter shape.
    """

    root_count: int
    reachable_node_count: int
    operation_counts: tuple[tuple[str, int], ...]
    lifetimes: tuple[SsaValueLifetime, ...]
    arithmetic_operation_count: int
    peak_live_values: int

    @property
    def materialized_value_count(self) -> int:
        """Return the number of scalar temporaries emitted for these roots."""

        return len(self.lifetimes)

    @property
    def operation_count_by_kind(self) -> dict[str, int]:
        """Return reachable node counts keyed by deterministic operation name."""

        return dict(self.operation_counts)

    def to_payload(self) -> dict[str, object]:
        """Serialize aggregate static-model fields for tuning artifacts."""

        return {
            "root_count": self.root_count,
            "reachable_node_count": self.reachable_node_count,
            "operation_counts": self.operation_count_by_kind,
            "arithmetic_operation_count": self.arithmetic_operation_count,
            "materialized_value_count": self.materialized_value_count,
            "estimated_peak_live_values": self.peak_live_values,
        }


@dataclass(frozen=True, slots=True)
class RematerializationPolicy:
    """Bounded cost model controlling scalar CSE placement.

    ``inline_single_use`` shortens source-level live ranges without increasing
    arithmetic. ``rematerialize_multi_use`` may additionally duplicate cheap
    operations when their saved live range outweighs the configured operation
    cost. The arithmetic-growth limit prevents nested decisions from causing
    exponential expression expansion.
    """

    name: str
    inline_single_use: bool = False
    rematerialize_multi_use: bool = False
    cheap_operations: tuple[str, ...] = ("add", "multiply")
    operation_costs: tuple[tuple[str, float], ...] = (
        ("add", 1.0),
        ("multiply", 1.0),
        ("reciprocal", 4.0),
        ("cbrt", 6.0),
        ("power", 8.0),
        ("exp", 12.0),
        ("expm1", 12.0),
        ("log", 12.0),
        ("log1p", 12.0),
        ("atan", 12.0),
        ("asinh", 12.0),
        ("erf", 12.0),
        ("erfcx", 16.0),
        ("e1_scaled", 20.0),
    )
    live_range_weight: float = 1.0
    recomputation_weight: float = 1.0
    minimum_lifetime_span: int = 3
    maximum_extra_operation_fraction: float = 0.2

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("rematerialization policy requires a name")
        if self.live_range_weight < 0.0 or self.recomputation_weight < 0.0:
            raise ValueError("rematerialization weights must be non-negative")
        if self.minimum_lifetime_span < 0:
            raise ValueError("minimum lifetime span must be non-negative")
        if self.maximum_extra_operation_fraction < 0.0:
            raise ValueError("operation-growth limit must be non-negative")
        if len(dict(self.operation_costs)) != len(self.operation_costs):
            raise ValueError("operation costs must use unique operation names")
        if any(cost < 0.0 for _, cost in self.operation_costs):
            raise ValueError("operation costs must be non-negative")

    @classmethod
    def materialized_cse(cls) -> RematerializationPolicy:
        """Preserve every structural CSE value as a scalar temporary."""

        return cls(name="materialized_cse")

    @classmethod
    def inline_single_use_values(cls) -> RematerializationPolicy:
        """Inline values that have exactly one source-level consumer."""

        return cls(name="inline_single_use", inline_single_use=True)

    @classmethod
    def pressure_rematerialized(cls) -> RematerializationPolicy:
        """Inline single-use values and selected cheap long-lived CSE nodes."""

        return cls(
            name="pressure_rematerialized",
            inline_single_use=True,
            rematerialize_multi_use=True,
        )

    def operation_cost(self, operation: str) -> float:
        """Return the target-independent relative cost of one operation."""

        return dict(self.operation_costs).get(operation, math.inf)


class AlgebraOrdering(str, Enum):
    """Ordering strategy for materialized scalar definitions."""

    TOPOLOGICAL = "topological"
    PRESSURE_AWARE = "pressure_aware"


class AlgebraFusion(str, Enum):
    """Arithmetic contraction strategy used by scalar lowering."""

    SEPARATE = "separate"
    FMA = "fma"


class AlgebraForm(str, Enum):
    """Associative representation selected before scalar optimization."""

    BINARY = "binary"
    CANONICAL_NARY = "canonical_nary"
    FACTORED_NARY = "factored_nary"


class PowerLowering(str, Enum):
    """Compile-time representation of small integral and rational powers."""

    NATIVE = "native"
    SMALL_INTEGER = "small_integer"
    RATIONAL = "rational"


class ScalarDomain(str, Enum):
    """Scalar input domains used to detect known boundary hazards."""

    UNKNOWN = "unknown"
    REAL = "real"
    NONZERO = "nonzero"
    NONNEGATIVE = "nonnegative"
    POSITIVE = "positive"


@dataclass(frozen=True, slots=True)
class DomainViolation:
    """One operation whose mathematical domain is not proven by assumptions."""

    identifier: int
    operation: str
    requirement: str
    operand_identifier: int


@dataclass(frozen=True, slots=True)
class MaterializationDecision:
    """Explain whether one arithmetic DAG value remains a CUDA temporary."""

    identifier: int
    operation: str
    materialized: bool
    use_count: int
    lifetime_span: int
    operation_cost: float
    estimated_recomputation_cost: float
    estimated_live_range_cost: float
    reason: str


@dataclass(frozen=True, slots=True)
class MaterializationPlan:
    """Deterministic scalar placement plus exact emitted static metrics."""

    policy: RematerializationPolicy
    ordering: AlgebraOrdering
    fusion: AlgebraFusion
    root_identifiers: tuple[int, ...]
    decisions: tuple[MaterializationDecision, ...]
    emission_order: tuple[int, ...]
    fma_operations: tuple[tuple[int, int], ...]
    baseline_arithmetic_operation_count: int
    baseline_materialized_value_count: int
    baseline_peak_live_values: int
    operation_counts: tuple[tuple[str, int], ...]
    arithmetic_operation_count: int
    materialized_value_count: int
    peak_live_values: int

    @property
    def materialized_identifiers(self) -> frozenset[int]:
        """Return arithmetic node identifiers assigned to scalar temporaries."""

        return frozenset(
            decision.identifier for decision in self.decisions if decision.materialized
        )

    @property
    def inlined_value_count(self) -> int:
        """Return the number of canonical DAG values expanded at their uses."""

        return len(self.decisions) - self.materialized_value_count

    @property
    def rematerialized_value_count(self) -> int:
        """Return the number of multi-use DAG values deliberately recomputed."""

        return sum(
            not decision.materialized and decision.use_count > 1
            for decision in self.decisions
        )

    @property
    def reordered_value_count(self) -> int:
        """Return positions changed from the canonical topological order."""

        baseline_order = tuple(
            decision.identifier for decision in self.decisions if decision.materialized
        )
        return sum(
            baseline != emitted
            for baseline, emitted in zip(
                baseline_order, self.emission_order, strict=True
            )
        )

    @property
    def fma_operation_count(self) -> int:
        """Return the exact number of FMA occurrences in emitted expressions."""

        return dict(self.operation_counts).get("fma", 0)

    def to_payload(self) -> dict[str, object]:
        """Serialize compact pre/post placement metrics for tuning artifacts."""

        return {
            "policy": self.policy.name,
            "ordering": self.ordering.value,
            "fusion": self.fusion.value,
            "pre_optimization": {
                "arithmetic_operation_count": (
                    self.baseline_arithmetic_operation_count
                ),
                "materialized_value_count": self.baseline_materialized_value_count,
                "estimated_peak_live_values": self.baseline_peak_live_values,
            },
            "post_optimization": {
                "operation_counts": dict(self.operation_counts),
                "arithmetic_operation_count": self.arithmetic_operation_count,
                "materialized_value_count": self.materialized_value_count,
                "estimated_peak_live_values": self.peak_live_values,
            },
            "inlined_value_count": self.inlined_value_count,
            "rematerialized_value_count": self.rematerialized_value_count,
            "reordered_value_count": self.reordered_value_count,
            "fma_operation_count": self.fma_operation_count,
        }


class Expr:
    """Lightweight handle into one expression graph."""

    __slots__ = ("graph", "identifier")

    def __init__(self, graph: Graph, identifier: int) -> None:
        self.graph = graph
        self.identifier = identifier

    def __add__(self, other: Expr | Scalar) -> Expr:
        return self.graph.add(self, self.graph.coerce(other))

    def __radd__(self, other: Expr | Scalar) -> Expr:
        return self.graph.add(self.graph.coerce(other), self)

    def __sub__(self, other: Expr | Scalar) -> Expr:
        return self.graph.add(self, -self.graph.coerce(other))

    def __rsub__(self, other: Expr | Scalar) -> Expr:
        return self.graph.add(self.graph.coerce(other), -self)

    def __mul__(self, other: Expr | Scalar) -> Expr:
        return self.graph.multiply(self, self.graph.coerce(other))

    def __rmul__(self, other: Expr | Scalar) -> Expr:
        return self.graph.multiply(self.graph.coerce(other), self)

    def __truediv__(self, other: Expr | Scalar) -> Expr:
        return self.graph.multiply(
            self, self.graph.reciprocal(self.graph.coerce(other))
        )

    def __rtruediv__(self, other: Expr | Scalar) -> Expr:
        return self.graph.multiply(
            self.graph.coerce(other), self.graph.reciprocal(self)
        )

    def __neg__(self) -> Expr:
        return self.graph.multiply(self.graph.constant(-1), self)

    def pow(self, exponent: Scalar) -> Expr:
        """Raise this expression to one compile-time scalar exponent."""

        return self.graph.power(self, exponent)


class Graph:
    """Interned expression DAG supporting forward symbolic differentiation."""

    def __init__(self) -> None:
        self.nodes: list[Node] = []
        self._constants: dict[tuple[type[Coefficient], Coefficient], Expr] = {}
        self._variables: dict[str, Expr] = {}
        self._value_numbers = ValueNumberTable[Node]()
        # Nodes are immutable and this graph only appends new nodes, so the
        # reachability/order for an existing ordered root tuple never changes.
        self._topological_orders: dict[tuple[int, ...], tuple[int, ...]] = {}

    def _intern(self, node: Node) -> Expr:
        charge_symbolic_intern()
        # Equal numeric values can carry distinct exact/approximate semantics.
        key = (node, type(node.payload)) if node.operation == "constant" else node
        identifier = self._value_numbers.number_exact_pure(key)
        if identifier == len(self.nodes):
            self.nodes.append(node)
        elif identifier > len(self.nodes):
            raise RuntimeError("scalar DAG value numbering lost dense identifiers")
        return Expr(self, identifier)

    @property
    def value_numbering_diagnostics(self) -> ValueNumberingDiagnostics:
        """Return structural-GVN evidence for this generated scalar DAG."""
        return self._value_numbers.diagnostics

    def node(self, expression: Expr) -> Node:
        self._require_graph(expression)
        return self.nodes[expression.identifier]

    @staticmethod
    @lru_cache(maxsize=None, typed=True)
    def _exact_coefficient(value: Scalar) -> Coefficient:
        """Normalize source scalars without aliasing float and Fraction keys."""

        if isinstance(value, Fraction):
            return value
        if isinstance(value, int):
            return Fraction(value)
        numeric = float(value)
        if not math.isfinite(numeric):
            return numeric
        if numeric.is_integer():
            return Fraction(int(numeric))
        return Fraction(str(numeric))

    def _intern_constant(self, value: Coefficient) -> Expr:
        key = (type(value), value)
        expression = self._constants.get(key)
        if expression is None:
            expression = self._intern(Node("constant", payload=value))
            self._constants[key] = expression
        return expression

    def constant(self, value: Scalar) -> Expr:
        """Intern one exact integer/decimal/rational algebra coefficient."""

        return self._intern_constant(self._exact_coefficient(value))

    def approximate_constant(self, value: float) -> Expr:
        """Intern a float already rounded by non-rational constant folding."""

        return self._intern_constant(float(value))

    def clone_constant(self, node: Node) -> Expr:
        """Copy one constant payload without reclassifying its exactness."""

        return self._intern_constant(self._constant_value(node))

    def variable(self, name: str) -> Expr:
        expression = self._variables.get(name)
        if expression is None:
            expression = self._intern(Node("variable", payload=name))
            self._variables[name] = expression
        return expression

    def coerce(self, value: Expr | Scalar) -> Expr:
        if isinstance(value, Expr):
            self._require_graph(value)
            return value
        return self.constant(value)

    def add(self, left: Expr, right: Expr) -> Expr:
        self._require_graph(left, right)
        if self.is_constant(left, 0.0):
            return right
        if self.is_constant(right, 0.0):
            return left
        left_node = self.node(left)
        right_node = self.node(right)
        if left_node.operation == "constant" and right_node.operation == "constant":
            return self._intern_constant(
                self._constant_value(left_node) + self._constant_value(right_node)
            )
        arguments = tuple(sorted((left.identifier, right.identifier)))
        return self._intern(Node("add", arguments))

    def add_many(self, values: Iterable[Expr]) -> Expr:
        """Build one flattened, constant-folded, deterministically sorted sum."""

        operands: list[Expr] = []
        constant: Coefficient = Fraction(0)
        pending = list(values)
        while pending:
            value = pending.pop()
            self._require_graph(value)
            node = self.node(value)
            if node.operation == "add":
                pending.extend(Expr(self, item) for item in node.arguments)
            elif node.operation == "constant":
                constant += self._constant_value(node)
            else:
                operands.append(value)
        if constant != 0:
            operands.append(self._intern_constant(constant))
        if not operands:
            return self.constant(0)
        if len(operands) == 1:
            return operands[0]
        return self._intern(
            Node("add", tuple(sorted(item.identifier for item in operands)))
        )

    def multiply(self, left: Expr, right: Expr) -> Expr:
        self._require_graph(left, right)
        if self.is_constant(left, 0.0) or self.is_constant(right, 0.0):
            return self.constant(0)
        if self.is_constant(left, 1.0):
            return right
        if self.is_constant(right, 1.0):
            return left
        left_node = self.node(left)
        right_node = self.node(right)
        if left_node.operation == "constant" and right_node.operation == "constant":
            return self._intern_constant(
                self._constant_value(left_node) * self._constant_value(right_node)
            )
        arguments = tuple(sorted((left.identifier, right.identifier)))
        return self._intern(Node("multiply", arguments))

    def ordered_multiply(self, left: Expr, right: Expr) -> Expr:
        """Intern an explicit binary product for order-preserving code emission.

        Unlike symbolic multiplication, this keeps both operands as written,
        even for zero or one. Lower the resulting tree directly: later algebra
        normalizations may legally erase that operational distinction.
        """
        self._require_graph(left, right)
        return self._intern(Node("multiply", (left.identifier, right.identifier)))

    def multiply_many(self, values: Iterable[Expr]) -> Expr:
        """Build one flattened, constant-folded, deterministically sorted product."""

        operands: list[Expr] = []
        constant: Coefficient = Fraction(1)
        pending = list(values)
        while pending:
            value = pending.pop()
            self._require_graph(value)
            node = self.node(value)
            if node.operation == "multiply":
                pending.extend(Expr(self, item) for item in node.arguments)
            elif node.operation == "constant":
                factor = self._constant_value(node)
                if factor == 0:
                    return self.constant(0)
                constant *= factor
            else:
                operands.append(value)
        if constant != 1:
            operands.append(self._intern_constant(constant))
        if not operands:
            return self.constant(1)
        if len(operands) == 1:
            return operands[0]
        return self._intern(
            Node("multiply", tuple(sorted(item.identifier for item in operands)))
        )

    def factor_sum(self, values: Iterable[Expr]) -> Expr:
        """Greedily extract deterministic factors shared by two or more terms.

        Each iteration selects the factor present in the most terms, with the
        lowest graph identifier resolving ties. Replacing that group by one
        product strictly reduces the number of top-level terms, so recursive
        extraction terminates while exposing nested Horner-like structure.
        """

        flattened = self.add_many(values)
        node = self.node(flattened)
        if node.operation != "add":
            return flattened
        terms = [Expr(self, identifier) for identifier in node.arguments]
        occurrences: dict[int, list[int]] = {}
        for index, term in enumerate(terms):
            term_node = self.node(term)
            factors = (
                set(term_node.arguments)
                if term_node.operation == "multiply"
                else {term.identifier}
            )
            for factor in factors:
                occurrences.setdefault(factor, []).append(index)
        candidates = [
            (len(indices), -factor, factor, indices)
            for factor, indices in occurrences.items()
            if len(indices) >= 2
        ]
        if not candidates:
            return flattened
        _, _, factor, grouped_indices = max(candidates)
        grouped = set(grouped_indices)
        remainders = []
        for index in grouped_indices:
            term = terms[index]
            term_node = self.node(term)
            if term_node.operation != "multiply":
                remainders.append(self.constant(1))
                continue
            remaining = list(term_node.arguments)
            remaining.remove(factor)
            remainders.append(
                self.multiply_many(Expr(self, item) for item in remaining)
            )
        inner = self.factor_sum(remainders)
        factored = self.multiply_many((Expr(self, factor), inner))
        remaining_terms = [
            term for index, term in enumerate(terms) if index not in grouped
        ]
        remaining_terms.append(factored)
        return self.factor_sum(remaining_terms)

    def canonicalize_associative(
        self,
        roots: Sequence[Expr],
        *,
        factor_common: bool = False,
    ) -> tuple[Graph, tuple[Expr, ...]]:
        """Rebuild roots with canonical n-ary Add/Mul nodes.

        This pass runs after symbolic differentiation, so it can freely
        reassociate scalar arithmetic without changing derivative ownership.
        Constants are folded within each associative region and every operand
        tuple is sorted by deterministic target-graph identifiers.
        """

        normalized_roots = tuple(roots)
        for root in normalized_roots:
            self._require_graph(root)
        target = Graph()
        rebuilt: dict[int, Expr] = {}

        @cache
        def associative_arguments(
            identifier: int,
            operation: str,
        ) -> tuple[int, ...]:
            """Flatten one complete source-graph associative region."""

            node = self.nodes[identifier]
            if node.operation != operation:
                return (identifier,)
            # Through-f weighted contractions can contain thousands of
            # left-associated terms. An explicit stack preserves the same
            # operand order without depending on Python's recursion limit.
            pending = list(reversed(node.arguments))
            operands = []
            while pending:
                current = pending.pop()
                child = self.nodes[current]
                if child.operation == operation:
                    pending.extend(reversed(child.arguments))
                else:
                    operands.append(current)
            return tuple(operands)

        @cache
        def structural_key(
            identifier: int,
        ) -> tuple[str, tuple[str, str], tuple[object, ...]]:
            """Order equal algebra independently of binary parenthesization."""

            node = self.nodes[identifier]
            if node.payload is None:
                payload = ("", "")
            elif isinstance(node.payload, Fraction):
                # Preserve the historical final-double ordering so exact
                # coefficients do not perturb greedy factor tie-breaks. The
                # rational suffix only resolves distinct exact values that
                # lower to the same double.
                payload = (
                    float(node.payload).hex(),
                    f"{node.payload.numerator}/{node.payload.denominator}",
                )
            elif isinstance(node.payload, float):
                payload = (node.payload.hex(), "")
            else:
                payload = (str(node.payload), "")
            if node.operation in ("add", "multiply"):
                arguments = associative_arguments(identifier, node.operation)
                child_keys = tuple(
                    sorted(structural_key(argument) for argument in arguments)
                )
            else:
                child_keys = tuple(
                    structural_key(argument) for argument in node.arguments
                )
            return node.operation, payload, child_keys

        def visit(identifier: int) -> Expr:
            cached = rebuilt.get(identifier)
            if cached is not None:
                return cached
            node = self.nodes[identifier]
            if node.operation == "constant":
                result = target.clone_constant(node)
            elif node.operation == "variable":
                result = target.variable(str(node.payload))
            elif node.operation == "add":
                source_arguments = sorted(
                    associative_arguments(identifier, "add"),
                    key=structural_key,
                )
                arguments = tuple(visit(item) for item in source_arguments)
                result = (
                    target.factor_sum(arguments)
                    if factor_common
                    else target.add_many(arguments)
                )
            elif node.operation == "multiply":
                source_arguments = sorted(
                    associative_arguments(identifier, "multiply"),
                    key=structural_key,
                )
                arguments = tuple(visit(item) for item in source_arguments)
                result = target.multiply_many(arguments)
            elif node.operation == "reciprocal":
                result = target.reciprocal(visit(node.arguments[0]))
            elif node.operation == "exp":
                result = target.exponential(visit(node.arguments[0]))
            elif node.operation == "cbrt":
                result = target.cbrt(visit(node.arguments[0]))
            elif node.operation in ("log", "log1p", "expm1"):
                result = target.stable_unary(node.operation, visit(node.arguments[0]))
            elif node.operation == "select_le":
                result = target.select_le(*(visit(item) for item in node.arguments))
            elif node.operation in _TRANSCENDENTAL_UNARY_OPS:
                result = target.transcendental_unary(
                    node.operation, visit(node.arguments[0])
                )
            elif node.operation == "power":
                result = target.power(
                    visit(node.arguments[0]),
                    _numeric_payload(node),
                )
            else:
                raise ValueError(f"unsupported operation {node.operation!r}")
            rebuilt[identifier] = result
            return result

        return target, tuple(visit(root.identifier) for root in normalized_roots)

    def domain_violations(
        self,
        roots: Sequence[Expr],
        variable_domains: Mapping[str, ScalarDomain],
        *,
        require_proof: bool = False,
    ) -> tuple[DomainViolation, ...]:
        """Return reachable scalar-domain requirements not proven by inputs.

        The analysis distinguishes an explicit broad input domain (``REAL``)
        from an intermediate whose range is not yet proven (``UNKNOWN``).
        Known endpoint hazards block optimization; an unproven derived range is
        left to the functional/source qualification contract rather than
        pretending lightweight sign propagation is a theorem prover. Admission
        of untrusted formulas can opt to reject unproven derived ranges too.
        """

        normalized_roots = tuple(roots)
        for root in normalized_roots:
            self._require_graph(root)
        assumptions = dict(variable_domains)
        if any(
            not isinstance(value, ScalarDomain)
            for value in cast("dict[str, object]", assumptions).values()
        ):
            raise TypeError("variable domains must use ScalarDomain values")
        memo: dict[int, ScalarDomain] = {}
        violations: dict[tuple[int, str, int], DomainViolation] = {}

        def satisfies(domain: ScalarDomain, requirement: str) -> bool:
            if requirement == "nonzero":
                return domain in (ScalarDomain.NONZERO, ScalarDomain.POSITIVE)
            if requirement == "nonnegative":
                return domain in (ScalarDomain.NONNEGATIVE, ScalarDomain.POSITIVE)
            if requirement == "positive":
                return domain == ScalarDomain.POSITIVE
            if requirement == "greater-than-minus-one":
                return domain in (ScalarDomain.NONNEGATIVE, ScalarDomain.POSITIVE)
            raise ValueError(f"unsupported domain requirement {requirement!r}")

        def require(identifier: int, operand: int, requirement: str) -> None:
            operand_domain = visit(operand)
            if operand_domain == ScalarDomain.UNKNOWN and not require_proof:
                return
            if not satisfies(operand_domain, requirement):
                key = (identifier, requirement, operand)
                violations[key] = DomainViolation(
                    identifier, self.nodes[identifier].operation, requirement, operand
                )

        def constant_domain(value: Coefficient) -> ScalarDomain:
            numeric = float(value)
            if numeric > 0.0:
                return ScalarDomain.POSITIVE
            if numeric == 0.0:
                return ScalarDomain.NONNEGATIVE
            return ScalarDomain.NONZERO

        def visit(identifier: int) -> ScalarDomain:
            cached = memo.get(identifier)
            if cached is not None:
                return cached
            node = self.nodes[identifier]
            children = tuple(visit(item) for item in node.arguments)
            if node.operation == "constant":
                result = constant_domain(self._constant_value(node))
            elif node.operation == "variable":
                result = assumptions.get(str(node.payload), ScalarDomain.UNKNOWN)
            elif node.operation == "add":
                if children and all(
                    item in (ScalarDomain.NONNEGATIVE, ScalarDomain.POSITIVE)
                    for item in children
                ):
                    result = (
                        ScalarDomain.POSITIVE
                        if any(item == ScalarDomain.POSITIVE for item in children)
                        else ScalarDomain.NONNEGATIVE
                    )
                else:
                    result = ScalarDomain.UNKNOWN
            elif node.operation == "multiply":
                if children and all(item == ScalarDomain.POSITIVE for item in children):
                    result = ScalarDomain.POSITIVE
                elif children and all(
                    item in (ScalarDomain.NONNEGATIVE, ScalarDomain.POSITIVE)
                    for item in children
                ):
                    result = ScalarDomain.NONNEGATIVE
                elif children and all(
                    item in (ScalarDomain.NONZERO, ScalarDomain.POSITIVE)
                    for item in children
                ):
                    result = ScalarDomain.NONZERO
                else:
                    result = ScalarDomain.UNKNOWN
            elif node.operation == "reciprocal":
                require(identifier, node.arguments[0], "nonzero")
                source = children[0]
                result = (
                    ScalarDomain.POSITIVE
                    if source == ScalarDomain.POSITIVE
                    else (
                        ScalarDomain.NONZERO
                        if source == ScalarDomain.NONZERO
                        else ScalarDomain.UNKNOWN
                    )
                )
            elif node.operation == "exp":
                result = ScalarDomain.POSITIVE
            elif node.operation == "cbrt":
                source = children[0]
                result = (
                    source
                    if source
                    in (
                        ScalarDomain.POSITIVE,
                        ScalarDomain.NONNEGATIVE,
                        ScalarDomain.NONZERO,
                    )
                    else ScalarDomain.UNKNOWN
                )
            elif node.operation == "expm1":
                result = ScalarDomain.UNKNOWN
            elif node.operation == "log":
                require(identifier, node.arguments[0], "positive")
                result = ScalarDomain.UNKNOWN
            elif node.operation == "log1p":
                require(identifier, node.arguments[0], "greater-than-minus-one")
                result = ScalarDomain.UNKNOWN
            elif node.operation in ("atan", "asinh", "erf"):
                result = ScalarDomain.UNKNOWN
            elif node.operation == "erfcx":
                result = ScalarDomain.POSITIVE
            elif node.operation == "e1_scaled":
                require(identifier, node.arguments[0], "positive")
                result = ScalarDomain.POSITIVE
            elif node.operation == "select_le":
                left_branch, right_branch = children[2], children[3]
                if left_branch == right_branch:
                    result = left_branch
                elif {left_branch, right_branch} <= {
                    ScalarDomain.NONNEGATIVE,
                    ScalarDomain.POSITIVE,
                }:
                    result = ScalarDomain.NONNEGATIVE
                else:
                    result = ScalarDomain.UNKNOWN
            elif node.operation == "power":
                exponent = _numeric_payload(node)
                source = children[0]
                if exponent < 0.0:
                    requirement = (
                        "nonzero" if _is_integral_exponent(exponent) else "positive"
                    )
                    require(identifier, node.arguments[0], requirement)
                elif not _is_integral_exponent(exponent):
                    require(identifier, node.arguments[0], "nonnegative")
                if source == ScalarDomain.POSITIVE:
                    result = ScalarDomain.POSITIVE
                elif exponent > 0.0 and source == ScalarDomain.NONNEGATIVE:
                    result = ScalarDomain.NONNEGATIVE
                elif _is_integral_exponent(exponent) and source == ScalarDomain.NONZERO:
                    result = ScalarDomain.NONZERO
                else:
                    result = ScalarDomain.UNKNOWN
            else:
                raise ValueError(f"unsupported operation {node.operation!r}")
            memo[identifier] = result
            return result

        for root in normalized_roots:
            visit(root.identifier)
        return tuple(violations[key] for key in sorted(violations))

    def replace_subexpressions(
        self, roots: Sequence[Expr], replacements: Mapping[Expr, Expr]
    ) -> tuple[Expr, ...]:
        """Replace exact DAG nodes without rewriting replacement subtrees.

        Replacements belong to this graph and are inserted verbatim, without
        recursively applying this map inside them. Callers own the mathematical
        equivalence and domain proof; this operation itself makes no algebraic
        or floating-point equivalence claim. Rebuilding preserves every node's
        operation and payload, including piecewise branch semantics.
        """
        for source, target in replacements.items():
            self._require_graph(source, target)
        substitutions = {
            source.identifier: target for source, target in replacements.items()
        }
        rebuilt: dict[int, Expr] = {}
        for identifier in self._topological_order_tuple(roots):
            if identifier in substitutions:
                rebuilt[identifier] = substitutions[identifier]
                continue
            node = self.nodes[identifier]
            arguments = tuple(rebuilt[child].identifier for child in node.arguments)
            rebuilt[identifier] = self._intern(
                Node(node.operation, arguments, node.payload)
            )
        return tuple(rebuilt[root.identifier] for root in roots)

    def apply_algebra_form(
        self,
        roots: Sequence[Expr],
        form: AlgebraForm,
        power_lowering: PowerLowering = PowerLowering.NATIVE,
        *,
        variable_domains: Mapping[str, ScalarDomain] | None = None,
    ) -> tuple[Graph, tuple[Expr, ...]]:
        """Return roots in the requested representation without crossing unproven domains.

        Supplying ``variable_domains`` activates conservative boundary analysis.
        If any reachable singular operation is not proven safe, algebraic
        optimization is skipped rather than silently changing its IEEE/domain
        behavior. A production caller should normally sanitize physical inputs
        first, then pass assumptions for those work variables.
        """

        normalized_roots = tuple(roots)
        if variable_domains is not None and self.domain_violations(
            normalized_roots, variable_domains
        ):
            for root in normalized_roots:
                self._require_graph(root)
            return self, normalized_roots
        graph = self
        if power_lowering == PowerLowering.SMALL_INTEGER:
            graph, normalized_roots = self.lower_small_integer_powers(normalized_roots)
        elif power_lowering == PowerLowering.RATIONAL:
            graph, normalized_roots = self.lower_rational_powers(normalized_roots)
        elif power_lowering != PowerLowering.NATIVE:
            raise ValueError(f"unsupported power lowering {power_lowering!r}")
        if form == AlgebraForm.BINARY:
            for root in normalized_roots:
                graph._require_graph(root)
            return graph, normalized_roots
        return graph.canonicalize_associative(
            normalized_roots,
            factor_common=form == AlgebraForm.FACTORED_NARY,
        )

    def lower_small_integer_powers(
        self,
        roots: Sequence[Expr],
        *,
        maximum_absolute_power: int = 4,
    ) -> tuple[Graph, tuple[Expr, ...]]:
        """Rebuild roots with bounded integer powers expanded into scalar ops.

        Positive powers use exponentiation by squaring, so fourth powers need
        two multiplies rather than three. Negative powers reuse the same
        positive addition chain beneath one reciprocal. Non-integral and
        larger powers remain explicit ``power`` nodes for CUDA ``pow``.
        """

        if maximum_absolute_power < 1:
            raise ValueError("maximum absolute power must be positive")
        normalized_roots = tuple(roots)
        for root in normalized_roots:
            self._require_graph(root)
        target = Graph()
        rebuilt: dict[int, Expr] = {}
        powers: dict[tuple[int, int], Expr] = {}

        def positive_power(base: Expr, exponent: int) -> Expr:
            key = (base.identifier, exponent)
            cached = powers.get(key)
            if cached is not None:
                return cached
            if exponent == 1:
                result = base
            else:
                half = positive_power(base, exponent // 2)
                result = target.multiply(half, half)
                if exponent & 1:
                    result = target.multiply(result, base)
            powers[key] = result
            return result

        def visit(identifier: int) -> Expr:
            cached = rebuilt.get(identifier)
            if cached is not None:
                return cached
            node = self.nodes[identifier]
            if node.operation == "select_le":
                left, right, if_true, if_false = node.arguments
                test_left, test_right = visit(left), visit(right)
                # A specialized predicate can make a singular arm unreachable.
                # Resolve it before descending into either arm's arithmetic.
                if target.is_constant(test_left) and target.is_constant(test_right):
                    selected = target.select_le(test_left, test_right, 1, 0)
                    result = visit(
                        if_true if target.is_constant(selected, 1) else if_false
                    )
                else:
                    result = target.select_le(
                        test_left, test_right, visit(if_true), visit(if_false)
                    )
                rebuilt[identifier] = result
                return result
            arguments = tuple(visit(item) for item in node.arguments)
            if node.operation == "constant":
                result = target.clone_constant(node)
            elif node.operation == "variable":
                result = target.variable(str(node.payload))
            elif node.operation == "add":
                result = (
                    target.add(arguments[0], arguments[1])
                    if len(arguments) == 2
                    else target.add_many(arguments)
                )
            elif node.operation == "multiply":
                result = (
                    target.multiply(arguments[0], arguments[1])
                    if len(arguments) == 2
                    else target.multiply_many(arguments)
                )
            elif node.operation == "reciprocal":
                result = target.reciprocal(arguments[0])
            elif node.operation == "exp":
                result = target.exponential(arguments[0])
            elif node.operation == "cbrt":
                result = target.cbrt(arguments[0])
            elif node.operation in ("log", "log1p", "expm1"):
                result = target.stable_unary(node.operation, arguments[0])
            elif node.operation in _TRANSCENDENTAL_UNARY_OPS:
                result = target.transcendental_unary(node.operation, arguments[0])
            elif node.operation == "power":
                exponent = _numeric_payload(node)
                if (
                    _is_integral_exponent(exponent)
                    and 1 <= abs(exponent) <= maximum_absolute_power
                ):
                    integer_exponent = int(exponent)
                    result = positive_power(arguments[0], abs(integer_exponent))
                    if integer_exponent < 0:
                        result = target.reciprocal(result)
                else:
                    result = target.power(arguments[0], exponent)
            else:
                raise ValueError(f"unsupported operation {node.operation!r}")
            rebuilt[identifier] = result
            return result

        return target, tuple(visit(root.identifier) for root in normalized_roots)

    def lower_rational_powers(
        self,
        roots: Sequence[Expr],
        *,
        maximum_absolute_power: int = 12,
        maximum_fractional_numerator: int = 16,
        include_cube_roots: bool = True,
        include_sixth_roots: bool = True,
    ) -> tuple[Graph, tuple[Expr, ...]]:
        """Rebuild roots with bounded integer and fractional powers lowered to shared roots.

        Extends :meth:`lower_small_integer_powers` by factoring half-, third-,
        quarter-, and sixth-integer powers (such as ``±1/2, ±3/2, ±1/4, ±3/4,
        ±1/3, ±2/3, ±4/3, ±5/3, ±7/3, ±8/3, ±1/6`` ubiquitous across
        LDA/GGA/mGGA/hybrid/VV10 XC functionals) over one shared
        ``sqrt`` / ``cbrt`` / ``reciprocal`` basis per base expression.
        Structural CSE inside the rebuilt graph ensures every distinct power of
        the same base reuses the same root evaluation without calling slow
        library ``pow()``.

        When ``include_cube_roots`` is enabled, third-integer powers lower via
        real ``cbrt(base)``, which matches IEEE ``pow(base, p/3)`` for all
        non-negative bases. Note that :meth:`apply_algebra_form` runs
        ``domain_violations(..., require_proof=False)`` (rejecting proven-unsafe
        domains while permitting ``ScalarDomain.UNKNOWN`` derived intermediates);
        callers that require static proof of non-negativity for every derived
        third-root base should check ``domain_violations(..., require_proof=True)``
        or pass ``include_cube_roots=False``.
        """
        if maximum_absolute_power < 1:
            raise ValueError("maximum absolute power must be positive")
        if maximum_fractional_numerator < 1:
            raise ValueError("maximum fractional numerator must be positive")
        normalized_roots = tuple(roots)
        for root in normalized_roots:
            self._require_graph(root)
        target = Graph()
        rebuilt: dict[int, Expr] = {}
        powers: dict[tuple[int, int], Expr] = {}

        allowed_denominators: tuple[int, ...] = (1, 2, 4)
        if include_cube_roots:
            allowed_denominators = (
                (1, 2, 3, 4, 6) if include_sixth_roots else (1, 2, 3, 4)
            )

        def positive_power(base: Expr, exponent: int) -> Expr:
            key = (base.identifier, exponent)
            cached = powers.get(key)
            if cached is not None:
                return cached
            if exponent == 1:
                result = base
            else:
                half = positive_power(base, exponent // 2)
                result = target.multiply(half, half)
                if exponent & 1:
                    result = target.multiply(result, base)
            powers[key] = result
            return result

        def lower_power_node(base: Expr, exponent: float) -> Expr:
            rat = _exact_small_rational_exponent(
                exponent, denominators=allowed_denominators
            )
            if rat is None:
                return target.power(base, exponent)
            p, q = rat.numerator, rat.denominator
            if p == 0:
                return target.constant(1)
            if q == 1:
                if abs(p) > maximum_absolute_power:
                    return target.power(base, exponent)
                if p > 0:
                    return positive_power(base, p)
                return target.reciprocal(positive_power(base, -p))
            if abs(p) > maximum_fractional_numerator:
                return target.power(base, exponent)
            abs_p = abs(p)
            whole, rem = divmod(abs_p, q)
            if p > 0:
                if q == 2:
                    root_pos = target.power(base, 0.5)
                elif q == 4:
                    s2 = target.power(base, 0.5)
                    s4 = target.power(s2, 0.5)
                    root_pos = s4 if rem == 1 else target.multiply(s2, s4)
                elif q == 3:
                    c = target.cbrt(base)
                    root_pos = c if rem == 1 else target.multiply(c, c)
                elif q == 6:
                    c = target.cbrt(base)
                    s6 = target.power(c, 0.5)
                    if rem == 1:
                        root_pos = s6
                    else:
                        root_pos = target.multiply(target.multiply(c, c), s6)
                else:
                    return target.power(base, exponent)
                if whole == 0:
                    return root_pos
                return target.multiply(positive_power(base, whole), root_pos)

            if q == 2:
                root_neg = target.reciprocal(target.power(base, 0.5))
            elif q == 4:
                s2 = target.power(base, 0.5)
                inv_s4 = target.reciprocal(target.power(s2, 0.5))
                root_neg = (
                    inv_s4
                    if rem == 1
                    else target.multiply(target.reciprocal(s2), inv_s4)
                )
            elif q == 3:
                inv_c = target.reciprocal(target.cbrt(base))
                root_neg = inv_c if rem == 1 else target.multiply(inv_c, inv_c)
            elif q == 6:
                c = target.cbrt(base)
                inv_s6 = target.reciprocal(target.power(c, 0.5))
                if rem == 1:
                    root_neg = inv_s6
                else:
                    inv_c = target.reciprocal(c)
                    root_neg = target.multiply(target.multiply(inv_c, inv_c), inv_s6)
            else:
                return target.power(base, exponent)
            if whole == 0:
                return root_neg
            inv_base = target.reciprocal(base)
            return target.multiply(positive_power(inv_base, whole), root_neg)

        def visit(identifier: int) -> Expr:
            cached = rebuilt.get(identifier)
            if cached is not None:
                return cached
            node = self.nodes[identifier]
            if node.operation == "select_le":
                left, right, if_true, if_false = node.arguments
                test_left, test_right = visit(left), visit(right)
                if target.is_constant(test_left) and target.is_constant(test_right):
                    selected = target.select_le(test_left, test_right, 1, 0)
                    result = visit(
                        if_true if target.is_constant(selected, 1) else if_false
                    )
                else:
                    result = target.select_le(
                        test_left, test_right, visit(if_true), visit(if_false)
                    )
                rebuilt[identifier] = result
                return result
            arguments = tuple(visit(item) for item in node.arguments)
            if node.operation == "constant":
                result = target.clone_constant(node)
            elif node.operation == "variable":
                result = target.variable(str(node.payload))
            elif node.operation == "add":
                result = (
                    target.add(arguments[0], arguments[1])
                    if len(arguments) == 2
                    else target.add_many(arguments)
                )
            elif node.operation == "multiply":
                result = (
                    target.multiply(arguments[0], arguments[1])
                    if len(arguments) == 2
                    else target.multiply_many(arguments)
                )
            elif node.operation == "reciprocal":
                result = target.reciprocal(arguments[0])
            elif node.operation == "exp":
                result = target.exponential(arguments[0])
            elif node.operation == "cbrt":
                result = target.cbrt(arguments[0])
            elif node.operation in ("log", "log1p", "expm1"):
                result = target.stable_unary(node.operation, arguments[0])
            elif node.operation in _TRANSCENDENTAL_UNARY_OPS:
                result = target.transcendental_unary(node.operation, arguments[0])
            elif node.operation == "power":
                result = lower_power_node(arguments[0], _numeric_payload(node))
            else:
                raise ValueError(f"unsupported operation {node.operation!r}")
            rebuilt[identifier] = result
            return result

        return target, tuple(visit(root.identifier) for root in normalized_roots)

    def select_le(
        self,
        left: Expr | Scalar,
        right: Expr | Scalar,
        if_true: Expr | Scalar,
        if_false: Expr | Scalar,
    ) -> Expr:
        """Return a lazy piecewise expression using left <= right.

        The inactive branch remains symbolic but interpreters and generated code
        must not evaluate it. Differentiation preserves the predicate and
        differentiates only branch values, matching Libxc's piecewise Maple
        convention away from a join and choosing the left branch at equality.
        """

        left = self.coerce(left)
        right = self.coerce(right)
        if_true = self.coerce(if_true)
        if_false = self.coerce(if_false)
        if if_true.identifier == if_false.identifier:
            return if_true
        left_node = self.node(left)
        right_node = self.node(right)
        if left_node.operation == "constant" and right_node.operation == "constant":
            return (
                if_true
                if float(self._constant_value(left_node))
                <= float(self._constant_value(right_node))
                else if_false
            )
        return self._intern(
            Node(
                "select_le",
                (
                    left.identifier,
                    right.identifier,
                    if_true.identifier,
                    if_false.identifier,
                ),
            )
        )

    def reciprocal(self, value: Expr) -> Expr:
        self._require_graph(value)
        node = self.node(value)
        if node.operation == "constant":
            return self._intern_constant(1 / self._constant_value(node))
        return self._intern(Node("reciprocal", (value.identifier,)))

    def exponential(self, value: Expr) -> Expr:
        self._require_graph(value)
        node = self.node(value)
        if node.operation == "constant":
            return self.approximate_constant(
                math.exp(float(self._constant_value(node)))
            )
        return self._intern(Node("exp", (value.identifier,)))

    def cbrt(self, value: Expr) -> Expr:
        """Build a real cube-root primitive ``cbrt(value)``."""
        self._require_graph(value)
        node = self.node(value)
        if node.operation == "constant":
            return self.approximate_constant(
                _real_cbrt(float(self._constant_value(node)))
            )
        return self._intern(Node("cbrt", (value.identifier,)))

    def stable_unary(self, operation: str, value: Expr) -> Expr:
        """Build a domain-preserving log/log1p/expm1 primitive.

        These are distinct nodes so cancellation-safe source identities survive
        algebra rebuilding and CUDA lowering. No clipping is implicit.
        """
        if operation not in ("log", "log1p", "expm1"):
            raise ValueError(f"unsupported stable unary operation {operation!r}")
        self._require_graph(value)
        node = self.node(value)
        if node.operation == "constant":
            return self.approximate_constant(
                getattr(math, operation)(float(self._constant_value(node)))
            )
        return self._intern(Node(operation, (value.identifier,)))

    def transcendental_unary(self, operation: str, value: Expr) -> Expr:
        """Build an audited smooth transcendental scalar primitive.

        These nodes are intentionally generic algebra operations. Scientific
        domain policy remains with the XC consumer; this layer only owns exact
        chain rules and native scalar lowering.
        """
        if operation not in _TRANSCENDENTAL_UNARY_OPS:
            raise ValueError(f"unsupported transcendental operation {operation!r}")
        self._require_graph(value)
        node = self.node(value)
        if node.operation == "constant":
            return self.approximate_constant(
                _eval_transcendental_unary(operation, float(self._constant_value(node)))
            )
        return self._intern(Node(operation, (value.identifier,)))

    def power(self, value: Expr, exponent: Scalar) -> Expr:
        self._require_graph(value)
        exponent = float(exponent)
        if exponent == 0.0:
            return self.constant(1)
        if exponent == 1.0:
            return value
        node = self.node(value)
        if node.operation == "constant":
            constant = self._constant_value(node)
            if isinstance(constant, Fraction) and _is_integral_exponent(exponent):
                return self._intern_constant(constant ** int(exponent))
            return self.approximate_constant(float(constant) ** exponent)
        return self._intern(Node("power", (value.identifier,), exponent))

    def sum(self, values: Iterable[Expr]) -> Expr:
        result = self.constant(0)
        for value in values:
            result = result + value
        return result

    def is_constant(self, expression: Expr, value: Scalar | None = None) -> bool:
        """Match a coefficient without rounding exact payloads to binary64.

        Rational payloads use the same source-literal interpretation as
        ``constant`` (including decimal float literals). Approximate payloads
        retain their represented float value; a rational query is compared
        exactly rather than rounded to that float.
        """
        node = self.node(expression)
        if node.operation != "constant":
            return False
        if value is None:
            return True
        coefficient = self._constant_value(node)
        if isinstance(coefficient, Fraction):
            return coefficient == self._exact_coefficient(value)
        return coefficient == value

    def differentiate(
        self,
        expression: Expr,
        variable: Expr,
        leaf_derivatives: Mapping[str, Expr] | None = None,
    ) -> Expr:
        """Differentiate one root while honoring custom external leaf rules.

        Boys values are supplied to generated kernels as a short sequence.
        Their derivative rule, ``dF_n(T) = -F_(n+1)(T) dT``, is therefore
        passed through ``leaf_derivatives`` instead of representing the Boys
        evaluator itself inside the algebra DAG.
        """

        self._require_graph(expression, variable)
        variable_node = self.node(variable)
        if variable_node.operation != "variable":
            raise ValueError("the differentiation target must be a variable")
        custom = dict(leaf_derivatives or {})
        memo: dict[int, Expr] = {}

        def visit(identifier: int) -> Expr:
            cached = memo.get(identifier)
            if cached is not None:
                return cached
            node = self.nodes[identifier]
            current = Expr(self, identifier)
            if node.operation == "constant":
                derivative = self.constant(0)
            elif node.operation == "variable":
                name = str(node.payload)
                derivative = custom.get(
                    name,
                    self.constant(1 if identifier == variable.identifier else 0),
                )
            elif node.operation == "add":
                if len(node.arguments) == 2:
                    derivative = visit(node.arguments[0]) + visit(node.arguments[1])
                else:
                    derivative = self.add_many(visit(item) for item in node.arguments)
            elif node.operation == "multiply":
                if len(node.arguments) == 2:
                    left = Expr(self, node.arguments[0])
                    right = Expr(self, node.arguments[1])
                    derivative = visit(left.identifier) * right + left * visit(
                        right.identifier
                    )
                else:
                    derivative = self.add_many(
                        self.multiply_many(
                            visit(argument)
                            if index == differentiated
                            else Expr(self, argument)
                            for index, argument in enumerate(node.arguments)
                        )
                        for differentiated in range(len(node.arguments))
                    )
            elif node.operation == "reciprocal":
                operand = Expr(self, node.arguments[0])
                derivative = -visit(operand.identifier) * operand.pow(-2.0)
            elif node.operation == "select_le":
                left, right, if_true, if_false = node.arguments
                derivative = self.select_le(
                    Expr(self, left),
                    Expr(self, right),
                    visit(if_true),
                    visit(if_false),
                )
            elif node.operation == "exp":
                operand = Expr(self, node.arguments[0])
                derivative = visit(operand.identifier) * current
            elif node.operation == "cbrt":
                operand = Expr(self, node.arguments[0])
                derivative = (
                    Fraction(1, 3)
                    * visit(operand.identifier)
                    * self.reciprocal(current * current)
                )
            elif node.operation in ("log", "log1p", "expm1"):
                operand = Expr(self, node.arguments[0])
                inner = visit(operand.identifier)
                if node.operation == "expm1":
                    derivative = inner * self.exponential(operand)
                else:
                    denominator = operand + 1 if node.operation == "log1p" else operand
                    derivative = inner / denominator
            elif node.operation in _TRANSCENDENTAL_UNARY_OPS:
                operand = Expr(self, node.arguments[0])
                inner = visit(operand.identifier)
                if node.operation == "atan":
                    derivative = inner / (1 + operand.pow(2))
                elif node.operation == "asinh":
                    derivative = inner / (1 + operand.pow(2)).pow(0.5)
                elif node.operation == "erfcx":
                    derivative = inner * (
                        2 * operand * current - 2 / math.sqrt(math.pi)
                    )
                elif node.operation == "e1_scaled":
                    derivative = inner * (current - self.reciprocal(operand))
                else:
                    derivative = (
                        2
                        / math.sqrt(math.pi)
                        * inner
                        * self.exponential(-operand.pow(2))
                    )
            elif node.operation == "power":
                operand = Expr(self, node.arguments[0])
                exponent = _numeric_payload(node)
                rat = _exact_small_rational_exponent(exponent)
                reduced_exponent = float(rat - 1) if rat is not None else exponent - 1.0
                derivative = (
                    exponent * operand.pow(reduced_exponent) * visit(operand.identifier)
                )
            else:
                raise ValueError(f"unsupported operation {node.operation!r}")
            assert isinstance(derivative, Expr)
            memo[identifier] = derivative
            return derivative

        # Preserve derivative rules and operand order without using Python's
        # call stack: high-angular ERIs contain very deep sum chains.
        # Select predicates are structural controls, so only their arms need
        # derivatives (matching the rule above).
        pending = [(expression.identifier, False)]
        while pending:
            identifier, ready = pending.pop()
            if identifier in memo:
                continue
            if ready:
                visit(identifier)  # All recursive lookups now hit memo.
                continue
            node = self.nodes[identifier]
            arguments = (
                node.arguments[2:] if node.operation == "select_le" else node.arguments
            )
            pending.append((identifier, True))
            pending.extend((argument, False) for argument in reversed(arguments))
        return memo[expression.identifier]

    def _topological_order_tuple(self, roots: Sequence[Expr]) -> tuple[int, ...]:
        """Return a cached immutable dependency-first order for ordered roots.

        Graph nodes are immutable and node identifiers are append-only. Once an
        ordered root tuple exists, later interning cannot change any edge in its
        reachable subgraph, so its topological order remains valid for the
        lifetime of the graph.
        """

        normalized_roots = tuple(roots)
        for root in normalized_roots:
            self._require_graph(root)
        identifiers = tuple(root.identifier for root in normalized_roots)
        cached = self._topological_orders.get(identifiers)
        if cached is not None:
            return cached

        visited: set[int] = set()
        order: list[int] = []

        # Explicit DFS keeps source ordering identical to recursive postorder,
        # including shared nodes, while admitting deep generated expressions.
        pending = [(identifier, False) for identifier in reversed(identifiers)]
        while pending:
            identifier, ready = pending.pop()
            if ready:
                order.append(identifier)
            elif identifier not in visited:
                visited.add(identifier)
                pending.append((identifier, True))
                pending.extend(
                    (argument, False)
                    for argument in reversed(self.nodes[identifier].arguments)
                )
        result = tuple(order)
        if len(self._topological_orders) >= _TOPOLOGICAL_ORDER_CACHE_LIMIT:
            oldest = next(iter(self._topological_orders))
            del self._topological_orders[oldest]
        self._topological_orders[identifiers] = result
        return result

    def topological_order(self, roots: Sequence[Expr]) -> list[int]:
        """Return each reachable node once with dependencies first."""

        return list(self._topological_order_tuple(roots))

    def analyze_ssa(self, roots: Sequence[Expr]) -> SsaAnalysis:
        """Return use counts, last uses, and peak materialized live values.

        The topological definition order is the same order consumed by
        :class:`~generativeqc_compiler.integral.cuda.CudaEmitter`. An input remains live
        through the event that defines its final consumer, so the estimate
        conservatively includes both operands and the result of that operation.
        """

        normalized_roots = tuple(roots)
        order = self._topological_order_tuple(normalized_roots)
        definition_index = {identifier: index for index, identifier in enumerate(order)}
        use_counts = {identifier: 0 for identifier in order}
        last_uses = dict(definition_index)
        for consumer in order:
            consumer_index = definition_index[consumer]
            for argument in self.nodes[consumer].arguments:
                use_counts[argument] += 1
                last_uses[argument] = max(last_uses[argument], consumer_index)

        output_begin = len(order)
        for offset, root in enumerate(normalized_roots):
            output_index = output_begin + offset
            use_counts[root.identifier] += 1
            last_uses[root.identifier] = max(last_uses[root.identifier], output_index)

        lifetimes = tuple(
            SsaValueLifetime(
                identifier=identifier,
                operation=self.nodes[identifier].operation,
                definition_index=definition_index[identifier],
                last_use_index=last_uses[identifier],
                use_count=use_counts[identifier],
            )
            for identifier in order
            if self.nodes[identifier].operation not in ("constant", "variable")
        )
        live_deltas: dict[int, int] = {}
        for lifetime in lifetimes:
            live_deltas[lifetime.definition_index] = (
                live_deltas.get(lifetime.definition_index, 0) + 1
            )
            release_index = lifetime.last_use_index + 1
            live_deltas[release_index] = live_deltas.get(release_index, 0) - 1
        live_values = 0
        peak_live_values = 0
        for event in sorted(live_deltas):
            live_values += live_deltas[event]
            peak_live_values = max(peak_live_values, live_values)

        counts: dict[str, int] = {}
        for identifier in order:
            operation = self.nodes[identifier].operation
            counts[operation] = counts.get(operation, 0) + 1
        operation_counts = tuple(sorted(counts.items()))
        arithmetic_operation_count = sum(
            self._node_arithmetic_operation_count(self.nodes[identifier])
            for identifier in order
        )
        return SsaAnalysis(
            root_count=len(normalized_roots),
            reachable_node_count=len(order),
            operation_counts=operation_counts,
            lifetimes=lifetimes,
            arithmetic_operation_count=arithmetic_operation_count,
            peak_live_values=peak_live_values,
        )

    def materialization_plan(
        self,
        roots: Sequence[Expr],
        policy: RematerializationPolicy | None = None,
        ordering: AlgebraOrdering = AlgebraOrdering.TOPOLOGICAL,
        fusion: AlgebraFusion = AlgebraFusion.SEPARATE,
    ) -> MaterializationPlan:
        """Choose scalar CSE values to retain under one bounded cost model.

        Decisions are made from canonical SSA use counts and lifetime spans.
        The returned post-plan operation and liveness metrics are then measured
        from the actual expression expansions that :class:`CudaEmitter` uses,
        including duplicated descendants of a rematerialized value.
        """

        normalized_roots = tuple(roots)
        selected_policy = policy or RematerializationPolicy.materialized_cse()
        baseline = self.analyze_ssa(normalized_roots)
        lifetimes = {item.identifier: item for item in baseline.lifetimes}
        materialized = set(lifetimes)
        reasons = {identifier: "structural_cse" for identifier in materialized}

        if selected_policy.inline_single_use:
            for lifetime in baseline.lifetimes:
                if lifetime.use_count == 1:
                    materialized.remove(lifetime.identifier)
                    reasons[lifetime.identifier] = "single_use"

        if fusion == AlgebraFusion.FMA:
            # Any single-use multiply directly consumed by an add can be
            # contracted into a chained FMA without recomputation, as long as
            # at least one addend remains to seed the accumulator (when every
            # addend is a fusible multiply, leave the last one as the seed).
            for identifier in self._topological_order_tuple(normalized_roots):
                node = self.nodes[identifier]
                if node.operation != "add":
                    continue
                fusible: list[int] = []
                for argument in node.arguments:
                    lifetime = lifetimes.get(argument)
                    if (
                        lifetime is not None
                        and lifetime.operation == "multiply"
                        and lifetime.use_count == 1
                        and len(self.nodes[argument].arguments) >= 2
                    ):
                        fusible.append(argument)
                max_fused = (
                    len(fusible) - 1
                    if len(fusible) == len(node.arguments)
                    else len(fusible)
                )
                for argument in fusible[:max_fused]:
                    materialized.discard(argument)
                    reasons[argument] = "fma_operand"

        if selected_policy.rematerialize_multi_use:
            operation_budget = int(
                baseline.arithmetic_operation_count
                * selected_policy.maximum_extra_operation_fraction
            )
            candidates: list[tuple[float, int, int, int]] = []
            for lifetime in baseline.lifetimes:
                if lifetime.identifier not in materialized:
                    continue
                if lifetime.operation not in selected_policy.cheap_operations:
                    continue
                lifetime_span = lifetime.last_use_index - lifetime.definition_index
                if lifetime_span < selected_policy.minimum_lifetime_span:
                    continue
                operation_cost = selected_policy.operation_cost(
                    lifetime.operation
                ) * self._node_arithmetic_operation_count(
                    self.nodes[lifetime.identifier]
                )
                recomputation_cost = (
                    operation_cost
                    * max(0, lifetime.use_count - 1)
                    * selected_policy.recomputation_weight
                )
                live_range_cost = lifetime_span * selected_policy.live_range_weight
                benefit = live_range_cost - recomputation_cost
                if benefit <= 0.0:
                    continue
                # Higher benefit and longer spans win deterministic ties; a
                # lower identifier keeps source stable across Python versions.
                candidates.append(
                    (
                        benefit,
                        lifetime_span,
                        -lifetime.identifier,
                        max(0, lifetime.use_count - 1),
                    )
                )

            estimated_extra_operations = 0
            accepted: list[int] = []
            for _, _, negative_identifier, added_operations in sorted(
                candidates, reverse=True
            ):
                if estimated_extra_operations + added_operations > operation_budget:
                    continue
                identifier = -negative_identifier
                materialized.remove(identifier)
                reasons[identifier] = "live_range_benefit"
                accepted.append(identifier)
                estimated_extra_operations += added_operations

            # Nested inlining can duplicate more work than the local use-count
            # estimate. Enforce the budget against exact expanded arithmetic,
            # undoing the least valuable accepted decisions first.
            operation_counts = self._emitted_operation_counts(
                normalized_roots, materialized, fusion
            )
            while (
                sum(operation_counts.values())
                > baseline.arithmetic_operation_count + operation_budget
                and accepted
            ):
                identifier = accepted.pop()
                materialized.add(identifier)
                reasons[identifier] = "operation_growth_limit"
                operation_counts = self._emitted_operation_counts(
                    normalized_roots, materialized, fusion
                )
        else:
            operation_counts = self._emitted_operation_counts(
                normalized_roots, materialized, fusion
            )

        fma_operations = self._fma_operations(
            normalized_roots,
            materialized,
            fusion,
        )

        baseline_emission_order = tuple(
            identifier
            for identifier in self._topological_order_tuple(normalized_roots)
            if identifier in materialized
        )
        emission_order = baseline_emission_order
        baseline_plan_peak = self._materialized_peak_live_values(
            normalized_roots,
            materialized,
            baseline_emission_order,
        )
        if ordering == AlgebraOrdering.PRESSURE_AWARE:
            candidate_order = self._pressure_aware_materialized_order(
                normalized_roots,
                materialized,
                baseline_emission_order,
            )
            candidate_peak = self._materialized_peak_live_values(
                normalized_roots,
                materialized,
                candidate_order,
            )
            # A heuristic order is only actionable when the exact model proves
            # it lowers the peak; otherwise retain byte-stable topological code.
            if candidate_peak < baseline_plan_peak:
                emission_order = candidate_order
                peak_live_values = candidate_peak
            else:
                peak_live_values = baseline_plan_peak
        else:
            peak_live_values = baseline_plan_peak
        decisions = []
        for lifetime in baseline.lifetimes:
            lifetime_span = lifetime.last_use_index - lifetime.definition_index
            operation_cost = selected_policy.operation_cost(
                lifetime.operation
            ) * self._node_arithmetic_operation_count(self.nodes[lifetime.identifier])
            decisions.append(
                MaterializationDecision(
                    identifier=lifetime.identifier,
                    operation=lifetime.operation,
                    materialized=lifetime.identifier in materialized,
                    use_count=lifetime.use_count,
                    lifetime_span=lifetime_span,
                    operation_cost=operation_cost,
                    estimated_recomputation_cost=(
                        operation_cost * max(0, lifetime.use_count - 1)
                    ),
                    estimated_live_range_cost=(
                        lifetime_span * selected_policy.live_range_weight
                    ),
                    reason=reasons[lifetime.identifier],
                )
            )
        return MaterializationPlan(
            policy=selected_policy,
            ordering=ordering,
            fusion=fusion,
            root_identifiers=tuple(root.identifier for root in normalized_roots),
            decisions=tuple(decisions),
            emission_order=emission_order,
            fma_operations=fma_operations,
            baseline_arithmetic_operation_count=(baseline.arithmetic_operation_count),
            baseline_materialized_value_count=baseline.materialized_value_count,
            baseline_peak_live_values=baseline.peak_live_values,
            operation_counts=tuple(sorted(operation_counts.items())),
            arithmetic_operation_count=sum(operation_counts.values()),
            materialized_value_count=len(materialized),
            peak_live_values=peak_live_values,
        )

    def _emitted_operation_counts(
        self,
        roots: Sequence[Expr],
        materialized: set[int],
        fusion: AlgebraFusion,
    ) -> Counter[str]:
        """Count arithmetic occurrences after selective expression expansion."""

        fma_by_add: dict[int, list[int]] = {}
        for add_id, mul_id in self._fma_operations(roots, materialized, fusion):
            fma_by_add.setdefault(add_id, []).append(mul_id)

        @cache
        def expression_counts(
            identifier: int,
            emit_materialized_root: bool = False,
        ) -> tuple[tuple[str, int], ...]:
            node = self.nodes[identifier]
            if node.operation in ("constant", "variable"):
                return ()
            if identifier in materialized and not emit_materialized_root:
                return ()
            fused_multiplies = fma_by_add.get(identifier)
            if fused_multiplies:
                counts = Counter({"fma": len(fused_multiplies)})
                remaining = list(node.arguments)
                for fused_multiply in fused_multiplies:
                    remaining.remove(fused_multiply)
                if len(remaining) > 1:
                    counts["add"] += len(remaining) - 1
                for fused_multiply in fused_multiplies:
                    _, factors = self.split_fma_multiply(fused_multiply)
                    extra_muls = len(factors) - 2
                    if extra_muls > 0:
                        counts["multiply"] += extra_muls
                    for argument in self.nodes[fused_multiply].arguments:
                        counts.update(dict(expression_counts(argument)))
                for argument in remaining:
                    counts.update(dict(expression_counts(argument)))
                return tuple(sorted(counts.items()))
            counts = Counter(
                {node.operation: self._node_arithmetic_operation_count(node)}
            )
            for argument in node.arguments:
                counts.update(dict(expression_counts(argument)))
            return tuple(sorted(counts.items()))

        counts: Counter[str] = Counter()
        for identifier in self._topological_order_tuple(roots):
            if identifier in materialized:
                counts.update(dict(expression_counts(identifier, True)))
        for root in roots:
            counts.update(dict(expression_counts(root.identifier)))
        return counts

    def _fma_operations(
        self,
        roots: Sequence[Expr],
        materialized: set[int],
        fusion: AlgebraFusion,
    ) -> tuple[tuple[int, int], ...]:
        """Return ``(add, multiply)`` pairs contracted by scalar lowering."""

        if fusion != AlgebraFusion.FMA:
            return ()
        operations: list[tuple[int, int]] = []
        for identifier in self._topological_order_tuple(roots):
            node = self.nodes[identifier]
            if node.operation != "add":
                continue
            fusible = [
                argument
                for argument in node.arguments
                if argument not in materialized
                and self.nodes[argument].operation == "multiply"
                and len(self.nodes[argument].arguments) >= 2
            ]
            max_fused = (
                len(fusible) - 1
                if len(fusible) == len(node.arguments)
                else len(fusible)
            )
            for argument in fusible[:max_fused]:
                operations.append((identifier, argument))
        return tuple(operations)

    def split_fma_multiply(self, multiply_id: int) -> tuple[bool, tuple[int, ...]]:
        """Split a fused ``multiply`` node into ``(negated, factor_identifiers)``.

        When a 3+-operand product contains a literal ``-1.0`` factor at any
        operand position (e.g., ``e - a * b`` or ``e - a * b * c``), strip one
        ``-1.0`` factor and flag ``negated=True`` so scalar and SIMD emitters
        lower it via unary negation inside ``fma``/``v_fma`` with zero extra
        multiplication.
        """
        arguments = self.nodes[multiply_id].arguments
        if len(arguments) >= 3:
            for index, argument in enumerate(arguments):
                operand = self.nodes[argument]
                if (
                    operand.operation == "constant"
                    and isinstance(operand.payload, (Fraction, float))
                    and float(operand.payload) == -1.0
                ):
                    factors = (*arguments[:index], *arguments[index + 1 :])
                    return True, factors
        return False, arguments

    @staticmethod
    def _node_arithmetic_operation_count(node: Node) -> int:
        """Return scalar instructions represented by one expression node."""

        if node.operation in ("constant", "variable"):
            return 0
        if node.operation in ("add", "multiply"):
            return len(node.arguments) - 1
        return 1

    def _materialized_peak_live_values(
        self,
        roots: Sequence[Expr],
        materialized: set[int],
        emission_order: Sequence[int],
    ) -> int:
        """Measure exact temporary liveness after inline references expand."""

        ordered = tuple(emission_order)
        if set(ordered) != materialized or len(ordered) != len(materialized):
            raise ValueError(
                "emission order must contain every materialized value once"
            )
        definition_index = {
            identifier: index for index, identifier in enumerate(ordered)
        }
        last_uses = dict(definition_index)

        @cache
        def referenced_values(identifier: int) -> tuple[tuple[int, int], ...]:
            node = self.nodes[identifier]
            if identifier in materialized:
                return ((identifier, 1),)
            if node.operation in ("constant", "variable"):
                return ()
            references: Counter[int] = Counter()
            for argument in node.arguments:
                references.update(dict(referenced_values(argument)))
            return tuple(sorted(references.items()))

        for consumer_index, consumer in enumerate(ordered):
            for argument in self.nodes[consumer].arguments:
                for identifier in dict(referenced_values(argument)):
                    last_uses[identifier] = max(last_uses[identifier], consumer_index)
        output_begin = len(ordered)
        for offset, root in enumerate(roots):
            for identifier in dict(referenced_values(root.identifier)):
                last_uses[identifier] = max(
                    last_uses[identifier], output_begin + offset
                )

        live_deltas: dict[int, int] = {}
        for identifier in ordered:
            definition = definition_index[identifier]
            live_deltas[definition] = live_deltas.get(definition, 0) + 1
            release = last_uses[identifier] + 1
            live_deltas[release] = live_deltas.get(release, 0) - 1
        live_values = 0
        peak_live_values = 0
        for event in sorted(live_deltas):
            live_values += live_deltas[event]
            peak_live_values = max(peak_live_values, live_values)
        return peak_live_values

    def _pressure_aware_materialized_order(
        self,
        roots: Sequence[Expr],
        materialized: set[int],
        baseline_order: Sequence[int],
    ) -> tuple[int, ...]:
        """List-schedule ready definitions to free their operands promptly.

        Inlined nodes are transparent: a materialized definition depends on
        every retained value reached through its expanded arguments. Candidate
        priority first minimizes the immediate live-value delta, then favors
        the longest downstream chain so independent subgraphs are not opened
        prematurely. Canonical order resolves all remaining ties.
        """

        @cache
        def referenced_values(identifier: int) -> frozenset[int]:
            node = self.nodes[identifier]
            if identifier in materialized:
                return frozenset((identifier,))
            if node.operation in ("constant", "variable"):
                return frozenset[int]()
            references: set[int] = set()
            for argument in node.arguments:
                references.update(referenced_values(argument))
            return frozenset(references)

        dependencies: dict[int, frozenset[int]] = {}
        consumers = {identifier: set() for identifier in materialized}
        remaining_consumer_events = Counter[int]()
        for identifier in materialized:
            references: set[int] = set()
            for argument in self.nodes[identifier].arguments:
                references.update(referenced_values(argument))
            dependencies[identifier] = frozenset(references)
            for dependency in references:
                consumers[dependency].add(identifier)
                remaining_consumer_events[dependency] += 1
        for root in roots:
            for dependency in referenced_values(root.identifier):
                remaining_consumer_events[dependency] += 1

        canonical_index = {
            identifier: index for index, identifier in enumerate(baseline_order)
        }
        downstream_height: dict[int, int] = {}
        for identifier in reversed(tuple(baseline_order)):
            downstream_height[identifier] = 1 + max(
                (downstream_height[consumer] for consumer in consumers[identifier]),
                default=0,
            )

        unscheduled = set(materialized)
        ready = {
            identifier for identifier in materialized if not dependencies[identifier]
        }
        order = []
        while ready:

            def priority(identifier: int) -> tuple[int, int, int]:
                freed_operands = sum(
                    remaining_consumer_events[dependency] == 1
                    for dependency in dependencies[identifier]
                )
                return (
                    1 - freed_operands,
                    -downstream_height[identifier],
                    canonical_index[identifier],
                )

            selected = min(ready, key=priority)
            ready.remove(selected)
            unscheduled.remove(selected)
            order.append(selected)
            for dependency in dependencies[selected]:
                remaining_consumer_events[dependency] -= 1
            for consumer in consumers[selected]:
                if consumer in unscheduled and dependencies[consumer].isdisjoint(
                    unscheduled
                ):
                    ready.add(consumer)
        if unscheduled:
            raise RuntimeError("materialized expression dependencies contain a cycle")
        return tuple(order)

    def evaluate(self, expression: Expr, variables: Mapping[str, float]) -> float:
        """Evaluate one root for generator tests and finite-difference oracles."""

        order = self._topological_order_tuple((expression,))
        if not any(
            self.nodes[identifier].operation == "select_le" for identifier in order
        ):
            values: dict[int, float] = {}
            for identifier in order:
                node = self.nodes[identifier]
                if node.operation == "constant":
                    result = float(self._constant_value(node))
                elif node.operation == "variable":
                    result = float(variables[str(node.payload)])
                elif node.operation == "add":
                    result = sum(values[item] for item in node.arguments)
                elif node.operation == "multiply":
                    result = math.prod(values[item] for item in node.arguments)
                elif node.operation == "reciprocal":
                    result = 1.0 / values[node.arguments[0]]
                elif node.operation == "exp":
                    result = math.exp(values[node.arguments[0]])
                elif node.operation == "cbrt":
                    result = _real_cbrt(values[node.arguments[0]])
                elif node.operation in (
                    "log",
                    "log1p",
                    "expm1",
                    "atan",
                    "asinh",
                    "erf",
                ):
                    result = getattr(math, node.operation)(values[node.arguments[0]])
                elif node.operation in ("erfcx", "e1_scaled"):
                    result = _eval_transcendental_unary(
                        node.operation, values[node.arguments[0]]
                    )
                elif node.operation == "power":
                    result = values[node.arguments[0]] ** _numeric_payload(node)
                else:
                    raise ValueError(f"unsupported operation {node.operation!r}")
                values[identifier] = result
            return values[expression.identifier]

        values: dict[int, float] = {}

        def visit(identifier: int) -> float:
            if identifier in values:
                return values[identifier]
            node = self.nodes[identifier]
            if node.operation == "constant":
                result = float(self._constant_value(node))
            elif node.operation == "variable":
                result = float(variables[str(node.payload)])
            elif node.operation == "add":
                result = sum(visit(item) for item in node.arguments)
            elif node.operation == "multiply":
                result = math.prod(visit(item) for item in node.arguments)
            elif node.operation == "reciprocal":
                result = 1.0 / visit(node.arguments[0])
            elif node.operation == "exp":
                result = math.exp(visit(node.arguments[0]))
            elif node.operation == "cbrt":
                result = _real_cbrt(visit(node.arguments[0]))
            elif node.operation in ("log", "log1p", "expm1", "atan", "asinh", "erf"):
                result = getattr(math, node.operation)(visit(node.arguments[0]))
            elif node.operation in ("erfcx", "e1_scaled"):
                result = _eval_transcendental_unary(
                    node.operation, visit(node.arguments[0])
                )
            elif node.operation == "select_le":
                left, right, if_true, if_false = node.arguments
                branch = if_true if visit(left) <= visit(right) else if_false
                result = visit(branch)
            elif node.operation == "power":
                result = visit(node.arguments[0]) ** _numeric_payload(node)
            else:
                raise ValueError(f"unsupported operation {node.operation!r}")
            numeric_result = float(result)
            values[identifier] = numeric_result
            return numeric_result

        return visit(expression.identifier)

    def operation_counts(self, roots: Sequence[Expr]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for identifier in self._topological_order_tuple(roots):
            operation = self.nodes[identifier].operation
            counts[operation] = counts.get(operation, 0) + 1
        return counts

    @staticmethod
    def _constant_value(node: Node) -> Coefficient:
        """Return the typed payload of one validated constant node."""

        if node.operation != "constant" or not isinstance(
            node.payload,
            (Fraction, float),
        ):
            raise TypeError("constant node has an invalid coefficient payload")
        return node.payload

    def _require_graph(self, *expressions: Expr) -> None:
        if any(expression.graph is not self for expression in expressions):
            raise ValueError("expressions from different graphs cannot be combined")
