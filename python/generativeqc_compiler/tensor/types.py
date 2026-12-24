"""Logical tensor types; strides, devices, and allocation policy are not IR.

Index names are equation notation. Space identity, spin, and the selected
half-open range are semantic and cannot be inferred from equal dimensions.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass, replace
from math import prod

MAX_ELEMENTS = (1 << 63) - 1
SPACE_KINDS = frozenset(
    {
        "occupied",
        "virtual",
        "orbital",
        "ao",
        "auxiliary",
        "batch",
        "spin",
        "history",
        "matrix",
        "component",
        "shell",
        "atom",
        "pair",
        "triplet",
        "cartesian",
        "kpoint",
        "qpoint",
    }
)


def checked_size(value: int, name: str) -> int:
    """Use a portable signed-64-bit size contract, rejecting booleans too."""
    if type(value) is not int or not 0 <= value <= MAX_ELEMENTS:
        raise ValueError(f"{name} must be a nonnegative signed-64-bit integer")
    return value


def checked_shape(shape: tuple[int, ...], itemsize: int = 8) -> int:
    """Check dimensions and byte products before any interpreter allocation."""
    for n in shape:
        checked_size(n, "dimension")
    size = prod(shape)
    checked_size(size * itemsize, "tensor byte count")
    return size


@dataclass(frozen=True)
class IndexSpace:
    """An explicitly sized orbital, auxiliary, batch, or spin population.

    ``name`` distinguishes, for example, active occupied and frozen-core
    populations. Optional alpha/beta labels remain part of space identity.
    """

    name: str
    kind: str
    size: int
    spin: str | None = None

    def __post_init__(self) -> None:
        """Validate the space identifier, kind, size, and optional spin label."""
        if not isinstance(self.name, str) or not self.name.isidentifier():
            raise ValueError("space name must be an identifier")
        if self.kind not in SPACE_KINDS:
            raise ValueError(f"unsupported index space kind: {self.kind}")
        checked_size(self.size, "space size")
        if self.spin not in (None, "alpha", "beta"):
            raise ValueError("spin must be alpha, beta, or unspecified")


@dataclass(frozen=True)
class Index:
    """One named axis with a range and optional ordered gather coordinates."""

    name: str
    space: IndexSpace
    start: int = 0
    stop: int | None = None
    selection: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        """Validate the named space range and freeze optional in-range gather indices."""
        if not isinstance(self.name, str) or not self.name.isidentifier():
            raise ValueError("index name must be an identifier")
        if not isinstance(self.space, IndexSpace):
            raise TypeError("index requires an IndexSpace")
        stop = self.space.size if self.stop is None else self.stop
        object.__setattr__(self, "stop", stop)
        checked_size(self.start, "range start")
        checked_size(stop, "range stop")
        if not self.start <= stop <= self.space.size:
            raise ValueError("index range must lie inside its space")
        selection = self.selection
        if selection is not None:
            selection = tuple(selection)
            object.__setattr__(self, "selection", selection)
            if any(type(i) is not int or not self.start <= i < stop for i in selection):
                raise ValueError("gather coordinates must lie inside the index range")

    @property
    def extent(self) -> int:
        """Return the selection length, or the half-open index range length."""
        if self.selection is not None:
            return len(self.selection)
        stop = self.stop
        assert stop is not None
        return stop - self.start

    @property
    def domain(self) -> tuple:
        """Compare axis meanings independently of dummy-index spelling."""
        return self.space, self.start, self.stop, self.selection

    def coordinate(self, local: int) -> int:
        """Map a validated local coordinate back to its mathematical space."""
        return (
            self.selection[local] if self.selection is not None else self.start + local
        )


@dataclass(frozen=True, order=True)
class Symmetry:
    """Declare ``T = sign * transpose(T, permutation)`` (or conjugated when ``conjugate=True``).

    Simultaneous pair exchange for restricted spatial t2 is (1,0,3,2), +1.
    Hermitian Bloch matrices declare ``Symmetry((1, 0), +1, conjugate=True)``.
    Separate occupied/virtual antisymmetries must be declared separately for
    spin-orbital amplitudes; they are never inferred from a rank-four shape.
    """

    permutation: tuple[int, ...]
    sign: int = 1
    conjugate: bool = False

    def __post_init__(self) -> None:
        """Freeze a valid axis permutation, sign (+/-1), and conjugation flag."""
        object.__setattr__(self, "permutation", tuple(self.permutation))
        if any(type(i) is not int for i in self.permutation) or sorted(
            self.permutation
        ) != list(range(len(self.permutation))):
            raise ValueError("symmetry must be a permutation")
        if type(self.sign) is not int or self.sign not in (-1, 1):
            raise ValueError("symmetry sign must be +1 or -1")
        if type(self.conjugate) is not bool:
            raise ValueError("symmetry conjugate must be a Boolean")


@dataclass(frozen=True)
class TensorSpec:
    """Logical shape/order, typed data, symmetry, and parameter/AD contracts.

    The IR is in SSA form: inputs are read-only and each primitive defines a
    new value. Differentiability declares a future AD boundary, not a supplied
    JVP/VJP implementation. Layout packing is a separate explicit mapping.
    """

    indices: tuple[Index, ...] = ()
    dtype: str = "float64"
    symmetries: tuple[Symmetry, ...] = ()
    representation: str = "general"
    role: str = "intermediate"
    differentiable: bool = False

    def __post_init__(self) -> None:
        """Validate unique axes, dtype, representation, role, and compatible symmetries."""
        object.__setattr__(self, "indices", tuple(self.indices))
        if any(not isinstance(i, Index) for i in self.indices):
            raise TypeError("tensor axes must be Index objects")
        if len({i.name for i in self.indices}) != len(self.indices):
            raise ValueError("tensor axis names must be unique; use einsum for traces")
        if self.dtype not in (
            "float32",
            "float64",
            "complex64",
            "complex128",
            "int64",
            "bool",
        ):
            raise ValueError(
                "only float32/float64, complex64/complex128, bool data, and int64 controls are supported"
            )
        if self.representation not in ("general", "restricted_spatial", "spin_orbital"):
            raise ValueError("unsupported orbital representation")
        if self.role not in ("input", "constant", "parameter", "intermediate"):
            raise ValueError("unsupported tensor parameter role")
        if type(self.differentiable) is not bool:
            raise ValueError("differentiable must be a Boolean")
        if self.role == "constant" and self.differentiable:
            raise ValueError("constants cannot be differentiable")
        if self.dtype == "bool" and (
            self.role not in ("input", "constant", "intermediate")
            or self.representation != "general"
            or self.differentiable
            or self.symmetries
        ):
            raise ValueError(
                "bool TensorIR data must be general, non-differentiable, and symmetry-free"
            )
        if self.dtype == "int64":
            if self.role not in ("input", "parameter"):
                raise ValueError(
                    "int64 TensorIR values are immutable runtime control inputs"
                )
            if (
                self.representation != "general"
                or self.differentiable
                or self.symmetries
            ):
                raise ValueError(
                    "int64 TensorIR control inputs must be general, non-differentiable, and symmetry-free"
                )
        symmetries = tuple(sorted(set(self.symmetries)))
        object.__setattr__(self, "symmetries", symmetries)
        for symmetry in symmetries:
            if not isinstance(symmetry, Symmetry):
                raise TypeError("symmetries must be Symmetry objects")
            if len(symmetry.permutation) != len(self.indices) or any(
                self.indices[i].domain != self.indices[j].domain
                for i, j in enumerate(symmetry.permutation)
            ):
                raise ValueError("symmetry cannot exchange different index domains")
            if symmetry.conjugate and self.dtype not in ("complex64", "complex128"):
                raise ValueError(
                    "conjugated (Hermitian) symmetry requires a complex dtype"
                )
        checked_shape(self.shape, self.itemsize)

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the extents of the ordered tensor indices."""
        return tuple(i.extent for i in self.indices)

    @property
    def is_complex(self) -> bool:
        """Return True when this tensor carries complex64 or complex128 scalars."""
        return self.dtype in ("complex64", "complex128")

    @property
    def real_dtype(self) -> str:
        """Return the underlying real floating dtype for float or complex tensors."""
        if self.dtype in ("float32", "complex64"):
            return "float32"
        if self.dtype in ("float64", "complex128"):
            return "float64"
        raise ValueError(f"dtype {self.dtype!r} has no real floating counterpart")

    @property
    def itemsize(self) -> int:
        """Return the tensor dtype size in bytes."""
        return (
            1
            if self.dtype == "bool"
            else 16
            if self.dtype == "complex128"
            else 8
            if self.dtype in ("float64", "complex64", "int64")
            else 4
        )

    @property
    def size(self) -> int:
        """Return the product of tensor dimensions, including one for a scalar."""
        return prod(self.shape)

    @property
    def signature(self) -> tuple:
        """Layout semantics for safe rewrites, excluding names and input roles."""
        return (
            tuple(i.domain for i in self.indices),
            self.dtype,
            self.symmetries,
            self.representation,
        )

    def result(
        self,
        *,
        indices: typing.Any = None,
        symmetries: typing.Any = (),
        differentiable: typing.Any = None,
    ) -> typing.Any:
        """Construct a result type without inventing unproved symmetries."""
        return replace(
            self,
            indices=self.indices if indices is None else tuple(indices),
            symmetries=tuple(symmetries),
            role="intermediate",
            differentiable=self.differentiable
            if differentiable is None
            else differentiable,
        )


def spec_to_payload(spec: TensorSpec, *, logical: bool = False) -> dict:
    """Serialize types; logical identities omit purely notational axis names."""
    return {
        "indices": [
            {
                **({} if logical else {"name": index.name}),
                "space": {
                    "name": index.space.name,
                    "kind": index.space.kind,
                    "size": index.space.size,
                    "spin": index.space.spin,
                },
                "start": index.start,
                "stop": index.stop,
                "selection": index.selection,
            }
            for index in spec.indices
        ],
        "dtype": spec.dtype,
        "symmetries": [
            {
                "permutation": list(s.permutation),
                "sign": s.sign,
                **({"conjugate": True} if s.conjugate else {}),
            }
            for s in spec.symmetries
        ],
        "representation": spec.representation,
        "role": spec.role,
        "differentiable": spec.differentiable,
    }


def spec_from_payload(payload: dict) -> TensorSpec:
    """Reconstruct and revalidate a complete versioned tensor type."""
    if not isinstance(payload, dict) or set(payload) != {
        "indices",
        "dtype",
        "symmetries",
        "representation",
        "role",
        "differentiable",
    }:
        raise ValueError("invalid tensor spec fields")
    for item in payload["indices"]:
        if not isinstance(item, dict) or set(item) != {
            "name",
            "space",
            "start",
            "stop",
            "selection",
        }:
            raise ValueError("invalid tensor index fields")
    return TensorSpec(
        indices=tuple(
            Index(
                item["name"],
                IndexSpace(**item["space"]),
                item["start"],
                item["stop"],
                item["selection"],
            )
            for item in payload["indices"]
        ),
        dtype=payload["dtype"],
        symmetries=tuple(Symmetry(**s) for s in payload["symmetries"]),
        representation=payload["representation"],
        role=payload["role"],
        differentiable=payload["differentiable"],
    )
