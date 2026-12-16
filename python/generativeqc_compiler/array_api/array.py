"""Symbolic array values that retain TensorIR scientific semantics."""

from __future__ import annotations

import typing
from dataclasses import dataclass
from fractions import Fraction
from math import prod

from generativeqc_compiler.tensor.ir import Node

ExactScalar: typing.TypeAlias = int | str | Fraction


@dataclass(frozen=True, eq=False)
class SymbolicArray:
    """One symbolic Array-API value backed by an ordinary TensorIR node."""

    node: Node

    def __post_init__(self) -> None:
        """Require a TensorIR Node as the symbolic array value."""
        if not isinstance(self.node, Node):
            raise TypeError("SymbolicArray requires a TensorIR Node")

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the symbolic node's tensor dimensions."""
        return self.node.spec.shape

    @property
    def dtype(self) -> str:
        """Return the symbolic node's tensor dtype name."""
        return self.node.spec.dtype

    @property
    def ndim(self) -> int:
        """Return the number of tensor axes."""
        return len(self.node.spec.indices)

    @property
    def size(self) -> int:
        """Return the product of symbolic array dimensions."""
        return prod(self.shape)

    @property
    def T(self) -> SymbolicArray:
        """Transpose a matrix, rejecting arrays with any other rank."""
        from . import namespace

        if self.ndim != 2:
            raise ValueError("T requires a two-dimensional array")
        return namespace.permute_dims(self, (1, 0))

    @property
    def mT(self) -> SymbolicArray:
        """Transpose the last two axes while preserving leading batch axes."""
        from . import namespace

        return namespace.matrix_transpose(self)

    def __bool__(self) -> bool:
        """Reject use of symbolic array values in Python control flow."""
        raise TypeError(
            "symbolic SymbolicArray values cannot drive Python control flow"
        )

    def __eq__(self, other: object) -> SymbolicArray:  # ty: ignore[invalid-method-override]
        """Build a symbolic Boolean equality value."""
        from . import namespace

        return namespace.equal(self, other)

    def __ne__(self, other: object) -> SymbolicArray:  # ty: ignore[invalid-method-override]
        """Build a symbolic Boolean inequality value."""
        from . import namespace

        return namespace.not_equal(self, other)

    def __gt__(self, other: object) -> SymbolicArray:
        """Build a symbolic Boolean greater-than value."""
        from . import namespace

        return namespace.greater(self, other)

    def __ge__(self, other: object) -> SymbolicArray:
        """Build a symbolic Boolean greater-than-or-equal value."""
        from . import namespace

        return namespace.greater_equal(self, other)

    def __lt__(self, other: object) -> SymbolicArray:
        """Build a symbolic Boolean less-than value."""
        from . import namespace

        return namespace.less(self, other)

    def __le__(self, other: object) -> SymbolicArray:
        """Build a symbolic Boolean less-than-or-equal value."""
        from . import namespace

        return namespace.less_equal(self, other)

    def __and__(self, other: object) -> SymbolicArray:
        """Build a symbolic Boolean conjunction for bool arrays."""
        from . import namespace

        return namespace.logical_and(self, other)

    def __rand__(self, other: object) -> SymbolicArray:
        """Build a symbolic Boolean conjunction with this array on the right."""
        from . import namespace

        return namespace.logical_and(other, self)

    def __or__(self, other: object) -> SymbolicArray:
        """Build a symbolic Boolean disjunction for bool arrays."""
        from . import namespace

        return namespace.logical_or(self, other)

    def __ror__(self, other: object) -> SymbolicArray:
        """Build a symbolic Boolean disjunction with this array on the right."""
        from . import namespace

        return namespace.logical_or(other, self)

    def __invert__(self) -> SymbolicArray:
        """Build a symbolic Boolean negation for bool arrays."""
        from . import namespace

        return namespace.logical_not(self)

    def __add__(self, other: object) -> SymbolicArray:
        """Build symbolic addition with this array as the left operand."""
        from . import namespace

        return namespace.add(self, other)

    def __radd__(self, other: object) -> SymbolicArray:
        """Build symbolic addition with this array as the right operand."""
        from . import namespace

        return namespace.add(other, self)

    def __sub__(self, other: object) -> SymbolicArray:
        """Build symbolic subtraction with this array as the left operand."""
        from . import namespace

        return namespace.subtract(self, other)

    def __rsub__(self, other: object) -> SymbolicArray:
        """Build symbolic subtraction with this array as the right operand."""
        from . import namespace

        return namespace.subtract(other, self)

    def __mul__(self, other: object) -> SymbolicArray:
        """Build symbolic multiplication with this array as the left operand."""
        from . import namespace

        return namespace.multiply(self, other)

    def __rmul__(self, other: object) -> SymbolicArray:
        """Build symbolic multiplication with this array as the right operand."""
        from . import namespace

        return namespace.multiply(other, self)

    def __truediv__(self, other: object) -> SymbolicArray:
        """Build symbolic division with this array as the left operand."""
        from . import namespace

        return namespace.divide(self, other)

    def __rtruediv__(self, other: object) -> SymbolicArray:
        """Build symbolic division with this array as the right operand."""
        from . import namespace

        return namespace.divide(other, self)

    def __matmul__(self, other: object) -> SymbolicArray:
        """Build symbolic matrix multiplication with this array as the left operand."""
        from . import namespace

        return namespace.matmul(self, other)

    def __rmatmul__(self, other: object) -> SymbolicArray:
        """Build symbolic matrix multiplication with this array as the right operand."""
        from . import namespace

        return namespace.matmul(other, self)

    def __pow__(self, exponent: object) -> SymbolicArray:
        """Build a symbolic power through the Array API namespace."""
        from . import namespace

        return namespace.pow(self, exponent)

    def __neg__(self) -> SymbolicArray:
        """Build the symbolic elementwise negative through the Array API namespace."""
        from . import namespace

        return namespace.negative(self)

    def __pos__(self) -> SymbolicArray:
        """Apply the real-valued symbolic positive operation."""
        from . import namespace

        return namespace.positive(self)

    def __getitem__(self, key: object) -> SymbolicArray:
        """Build symbolic indexing through the Array API namespace."""
        from . import namespace

        return namespace._getitem(self, key)
