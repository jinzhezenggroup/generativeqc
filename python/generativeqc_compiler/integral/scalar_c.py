"""Structured C-family scalar arithmetic lowering for scientific DAGs."""

from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from .expr import Coefficient, Expr, Graph, MaterializationPlan


def format_constant(value: Coefficient, *, scalar_type: str = "double") -> str:
    """Lower an exact/approximate coefficient to one typed C-family literal."""

    if scalar_type not in ("double", "float"):
        raise ValueError("scalar type must be double or float")
    numeric = float(value)
    suffix = "f" if scalar_type == "float" else ""
    if numeric == 0.0:
        return "0.0" + suffix
    if numeric == 1.0:
        return "1.0" + suffix
    if numeric == -1.0:
        return "-1.0" + suffix
    rendered = f"{numeric:.17g}"
    if scalar_type == "float" and "." not in rendered and "e" not in rendered.lower():
        rendered += ".0"
    return rendered + suffix


class ScalarCEmitter:
    """Emit selectively materialized DAG values with shared CSE state.

    ``coalesce_branches`` shares lazy regions across simultaneous outputs.
    The default preserves established lowering for unqualified consumers.
    """

    def __init__(
        self,
        graph: Graph,
        variables: Mapping[str, str],
        materialization_plan: MaterializationPlan | None = None,
        *,
        scalar_type: str = "double",
        coalesce_branches: bool = False,
    ) -> None:
        if scalar_type not in ("double", "float"):
            raise ValueError("scalar type must be double or float")
        self.graph = graph
        self.variables = dict(variables)
        self.materialization_plan = materialization_plan
        self.scalar_type = scalar_type
        self.coalesce_branches = coalesce_branches
        self.names: dict[int, str] = {}
        self.lines: list[str] = []
        self._temporary = 0
        self._materialized: set[int] = set()
        self._fma_by_add: dict[int, list[int]] = {}

    def fork(self) -> ScalarCEmitter:
        """Start a lexical child scope reusing already emitted definitions.

        A switch/branch emitter can hoist shared pure expressions in its parent
        and lower each alternative independently. Keep temporary numbering above
        the parent's definitions so child declarations cannot shadow their own
        operands. Child emission never changes the parent or sibling CSE state.
        """

        child = ScalarCEmitter(
            self.graph,
            self.variables,
            scalar_type=self.scalar_type,
            coalesce_branches=self.coalesce_branches,
        )
        child.names = self.names.copy()
        child._temporary = self._temporary
        return child

    def emit(self, roots: Sequence[Expr]) -> None:
        normalized_roots = tuple(roots)
        topological_order = tuple(self.graph.topological_order(normalized_roots))
        if any(
            self.graph.nodes[identifier].operation == "select_le"
            for identifier in topological_order
        ):
            if (
                self.materialization_plan is not None
                and tuple(root.identifier for root in normalized_roots)
                != self.materialization_plan.root_identifiers
            ):
                raise ValueError(
                    "materialization plan roots do not match emission roots"
                )
            if self.coalesce_branches:
                self._emit_coalesced_piecewise(normalized_roots)
            else:
                self._emit_piecewise(normalized_roots)
            return
        if self.materialization_plan is None:
            materialized = {
                identifier
                for identifier in topological_order
                if self.graph.nodes[identifier].operation
                not in ("constant", "variable")
            }
            emission_order = topological_order
        else:
            root_identifiers = tuple(root.identifier for root in normalized_roots)
            if root_identifiers != self.materialization_plan.root_identifiers:
                raise ValueError(
                    "materialization plan roots do not match emission roots"
                )
            materialized = set(self.materialization_plan.materialized_identifiers)
            emission_order = self.materialization_plan.emission_order
            self._fma_by_add = {}
            for add_id, mul_id in self.materialization_plan.fma_operations:
                self._fma_by_add.setdefault(add_id, []).append(mul_id)
            # Reordered definitions may reference leaves that occur later in
            # the canonical walk, so initialize every external name first.
            for identifier in topological_order:
                node = self.graph.nodes[identifier]
                if node.operation == "constant":
                    payload = node.payload
                    if payload is None:
                        raise ValueError("constant node requires a numeric payload")
                    self.names[identifier] = format_constant(
                        float(payload), scalar_type=self.scalar_type
                    )
                elif node.operation == "variable":
                    name = str(node.payload)
                    self.names[identifier] = self.variables.get(name, name)
        self._materialized = materialized
        for identifier in emission_order:
            if identifier in self.names:
                continue
            node = self.graph.nodes[identifier]
            if node.operation == "constant":
                payload = node.payload
                if payload is None:
                    raise ValueError("constant node requires a numeric payload")
                self.names[identifier] = format_constant(
                    float(payload), scalar_type=self.scalar_type
                )
                continue
            if node.operation == "variable":
                name = str(node.payload)
                self.names[identifier] = self.variables.get(name, name)
                continue
            if identifier not in materialized:
                continue
            code = self._operation_code(identifier)
            name = f"v{self._temporary}"
            self._temporary += 1
            self.names[identifier] = name
            self.lines.append(f"  const {self.scalar_type} {name} = {code};")

    def _compute_must_eval(
        self,
        order: Sequence[int],
        facts: Mapping[tuple[int, int], bool],
    ) -> dict[int, frozenset[int]]:
        """Return nodes unconditionally demanded by each node under ``facts``.

        A node inside ``must[yes] & must[no]`` of a ``select_le`` is guaranteed
        to execute regardless of which arm is taken, so hoisting it before the
        branch never speculates an inactive or singular arm and preserves exact
        IEEE-754 exception semantics while preventing exponential DAG duplication.
        """
        must: dict[int, frozenset[int]] = {}
        for identifier in order:
            node = self.graph.nodes[identifier]
            if node.operation in ("constant", "variable"):
                must[identifier] = frozenset()
            elif node.operation == "select_le":
                left, right, yes, no = node.arguments
                predicate = (left, right)
                if predicate in facts:
                    arm = yes if facts[predicate] else no
                    must[identifier] = frozenset((identifier,)) | must[arm]
                else:
                    must[identifier] = (
                        frozenset((identifier,))
                        | must[left]
                        | must[right]
                        | (must[yes] & must[no])
                    )
            else:
                demanded = {identifier}
                for argument in node.arguments:
                    demanded.update(must[argument])
                must[identifier] = frozenset(demanded)
        return must

    def _emit_piecewise(self, roots: Sequence[Expr]) -> None:
        """Emit lexical branches so inactive piecewise arithmetic stays unevaluated."""
        order = tuple(self.graph.topological_order(roots))
        order_pos = {identifier: index for index, identifier in enumerate(order)}
        must = self._compute_must_eval(order, {})

        def temporary() -> str:
            name = f"v{self._temporary}"
            self._temporary += 1
            return name

        def visit(identifier: int, indent: str) -> None:
            if identifier in self.names:
                return
            node = self.graph.nodes[identifier]
            if node.operation == "constant":
                if not isinstance(node.payload, (Fraction, float)):
                    raise TypeError("constant node requires a numeric coefficient")
                self.names[identifier] = format_constant(
                    node.payload, scalar_type=self.scalar_type
                )
                return
            if node.operation == "variable":
                name = str(node.payload)
                self.names[identifier] = self.variables.get(name, name)
                return
            if node.operation == "select_le":
                left, right, if_true, if_false = node.arguments
                visit(left, indent)
                visit(right, indent)
                common = must[if_true] & must[if_false]
                if common:
                    for shared in sorted(
                        (item for item in common if item not in self.names),
                        key=order_pos.__getitem__,
                    ):
                        visit(shared, indent)
                output = temporary()
                self.lines.append(f"{indent}{self.scalar_type} {output};")
                self.lines.append(
                    f"{indent}if ({self.names[left]} <= {self.names[right]}) {{"
                )
                parent = self.names.copy()
                self.names = parent.copy()
                visit(if_true, indent + "  ")
                self.lines.append(f"{indent}  {output} = {self.names[if_true]};")
                self.lines.append(f"{indent}}} else {{")
                self.names = parent.copy()
                visit(if_false, indent + "  ")
                self.lines.append(f"{indent}  {output} = {self.names[if_false]};")
                self.lines.append(f"{indent}}}")
                self.names = parent
                self.names[identifier] = output
                return
            for argument in node.arguments:
                visit(argument, indent)
            code = self._operation_code(identifier)
            output = temporary()
            self.names[identifier] = output
            self.lines.append(f"{indent}const {self.scalar_type} {output} = {code};")

        for root in roots:
            visit(root.identifier, "  ")

    def _emit_coalesced_piecewise(self, roots: Sequence[Expr]) -> None:
        """Share simultaneously demanded branches without speculating their arms.

        Differentiation produces several selects with one predicate. Lowering
        each output separately repeats their common primal expressions inside
        distinct lexical scopes. A region's frontier stops at every unknown
        select, so only branches required on *all* paths through that region
        can be grouped. Predicate facts apply only inside the selected arm;
        singular arithmetic in an inactive arm remains unevaluated. Arithmetic
        nodes, operand order and output values are otherwise unchanged.
        """
        order = tuple(self.graph.topological_order(roots))
        order_pos = {identifier: index for index, identifier in enumerate(order)}

        def temporary() -> str:
            name = f"v{self._temporary}"
            self._temporary += 1
            return name

        def region(
            targets: Sequence[int], indent: str, facts: dict[tuple[int, int], bool]
        ) -> None:
            frontier: dict[tuple[int, int], list[int]] = {}
            visited: set[int] = set()
            while True:
                frontier.clear()
                visited.clear()

                def discover(identifier: int) -> None:
                    if identifier in self.names or identifier in visited:
                        return
                    visited.add(identifier)
                    node = self.graph.nodes[identifier]
                    if node.operation == "select_le":
                        left, right, yes, no = node.arguments
                        predicate = (left, right)
                        if predicate in facts:
                            discover(yes if facts[predicate] else no)
                        else:
                            # Predicate expressions can themselves contain
                            # selects; their frontier must precede this group.
                            discover(left)
                            discover(right)
                            frontier.setdefault(predicate, []).append(identifier)
                        return
                    for argument in node.arguments:
                        discover(argument)

                for identifier in targets:
                    discover(identifier)
                if not frontier:
                    break
                predicate, group = next(iter(frontier.items()))
                region(predicate, indent, facts)
                must = self._compute_must_eval(order, facts)
                common: set[int] = set()
                for item in group:
                    _, _, yes, no = self.graph.nodes[item].arguments
                    common.update(must[yes] & must[no])
                common_targets = sorted(
                    (
                        item
                        for item in common
                        if item not in self.names
                        and not (
                            self.graph.nodes[item].operation == "select_le"
                            and self.graph.nodes[item].arguments[:2] == predicate
                        )
                    ),
                    key=order_pos.__getitem__,
                )
                if common_targets:
                    region(common_targets, indent, facts)
                outputs = {identifier: temporary() for identifier in group}
                for output in outputs.values():
                    self.lines.append(f"{indent}{self.scalar_type} {output};")
                left, right = predicate
                self.lines.append(
                    f"{indent}if ({self.names[left]} <= {self.names[right]}) {{"
                )
                parent = self.names.copy()
                for taken, arm in ((True, 2), (False, 3)):
                    self.names = parent.copy()
                    values = [self.graph.nodes[item].arguments[arm] for item in group]
                    region(values, indent + "  ", {**facts, predicate: taken})
                    for identifier, value in zip(group, values, strict=True):
                        self.lines.append(
                            f"{indent}  {outputs[identifier]} = {self.names[value]};"
                        )
                    if taken:
                        self.lines.append(f"{indent}}} else {{")
                self.lines.append(f"{indent}}}")
                self.names = parent
                self.names.update(outputs)

            def finish(identifier: int) -> None:
                if identifier in self.names:
                    return
                node = self.graph.nodes[identifier]
                if node.operation == "select_le":
                    left, right, yes, no = node.arguments
                    selected = yes if facts[(left, right)] else no
                    finish(selected)
                    self.names[identifier] = self.names[selected]
                    return
                if node.operation == "constant":
                    if not isinstance(node.payload, (Fraction, float)):
                        raise TypeError("constant node requires a numeric coefficient")
                    self.names[identifier] = format_constant(
                        node.payload, scalar_type=self.scalar_type
                    )
                    return
                if node.operation == "variable":
                    name = str(node.payload)
                    self.names[identifier] = self.variables.get(name, name)
                    return
                for argument in node.arguments:
                    finish(argument)
                code = self._operation_code(identifier)
                output = temporary()
                self.names[identifier] = output
                self.lines.append(
                    f"{indent}const {self.scalar_type} {output} = {code};"
                )

            for identifier in targets:
                finish(identifier)

        region(tuple(root.identifier for root in roots), "  ", {})

    def emit_assignment(self, expression: Expr, target: str) -> None:
        """Emit one expression and bind its root to an existing C lvalue.

        Binding the root after the assignment lets later expressions reuse the
        stored field directly instead of retaining an otherwise dead temporary.
        This is useful for structured geometry records whose fields form the
        boundary between symbolic algebra and backend storage.
        """

        self.emit((expression,))
        self.lines.append(f"  {target} = {self.reference(expression)};")
        self.names[expression.identifier] = target

    def _operation_code(self, identifier: int) -> str:
        """Lower one arithmetic node using the plan's contraction decisions."""

        node = self.graph.nodes[identifier]
        math_suffix = "f" if self.scalar_type == "float" else ""
        fused_multiplies = self._fma_by_add.get(identifier)
        if fused_multiplies:
            remaining = list(node.arguments)
            for fused_multiply in fused_multiplies:
                remaining.remove(fused_multiply)
            accumulator = (
                self._reference(remaining[0])
                if len(remaining) == 1
                else "(" + " + ".join(self._reference(item) for item in remaining) + ")"
            )
            for fused_multiply in reversed(fused_multiplies):
                multiply = self.graph.nodes[fused_multiply]
                mul_args = [self._reference(item) for item in multiply.arguments]
                if len(mul_args) == 2:
                    lhs, rhs = mul_args[0], mul_args[1]
                else:
                    first_node = self.graph.nodes[multiply.arguments[0]]
                    if (
                        len(mul_args) == 3
                        and first_node.operation == "constant"
                        and isinstance(first_node.payload, (Fraction, float))
                        and float(first_node.payload) == -1.0
                    ):
                        lhs, rhs = f"(-({mul_args[1]}))", mul_args[2]
                    else:
                        lhs = "(" + " * ".join(mul_args[:-1]) + ")"
                        rhs = mul_args[-1]
                accumulator = f"fma{math_suffix}({lhs}, {rhs}, {accumulator})"
            return accumulator
        arguments = [self._reference(item) for item in node.arguments]
        if node.operation == "add":
            return " + ".join(arguments)
        if node.operation == "multiply":
            return " * ".join(arguments)
        if node.operation == "reciprocal":
            return (
                f"{format_constant(1.0, scalar_type=self.scalar_type)} / {arguments[0]}"
            )
        if node.operation in (
            "exp",
            "cbrt",
            "log",
            "log1p",
            "expm1",
            "atan",
            "asinh",
            "erf",
        ):
            return f"{node.operation}{math_suffix}({arguments[0]})"
        if node.operation == "power":
            payload = node.payload
            if payload is None:
                raise ValueError("power node requires a numeric exponent")
            exponent = float(payload)
            if exponent == 0.5:
                return f"sqrt{math_suffix}({arguments[0]})"
            return f"pow{math_suffix}({arguments[0]}, {format_constant(exponent, scalar_type=self.scalar_type)})"
        raise ValueError(f"unsupported scalar operation {node.operation!r}")

    def _reference(self, identifier: int) -> str:
        """Return a leaf/CSE name or recursively expand an inlined value."""

        name = self.names.get(identifier)
        if name is not None:
            return name
        node = self.graph.nodes[identifier]
        if node.operation in ("constant", "variable"):
            raise RuntimeError("expression leaf was not initialized before use")
        if identifier in self._materialized:
            raise RuntimeError("materialized dependency was not emitted before use")
        code = self._operation_code(identifier)
        if (
            node.operation
            in ("exp", "cbrt", "power", "log", "log1p", "expm1", "atan", "asinh", "erf")
            or identifier in self._fma_by_add
        ):
            return code
        return f"({code})"

    def reference(self, expression: Expr) -> str:
        """Return the emitted scalar reference for one expression."""

        if expression.graph is not self.graph:
            raise ValueError("expression belongs to a different graph")
        return self._reference(expression.identifier)
