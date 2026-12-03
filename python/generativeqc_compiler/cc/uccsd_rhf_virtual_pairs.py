"""Reapply the exact restricted virtual Coulomb ladder with packed pair matrices."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache

from generativeqc_compiler.tensor import (
    Index,
    IndexSpace,
    JVPProgram,
    Node,
    Program,
    TensorSpec,
    VJPProgram,
    add,
    einsum,
    indexed_gather,
    input_tensor,
    linearize,
    reshape,
    scatter_add,
    transpose_program,
)

from .uccsd_df_virtual_ladder import _canonical_tau
from .uccsd_layout import BLOCK_NAMES, UCCSDLayout


@cache
def virtual_pair_coordinates(
    extent: int, *, diagonal: bool
) -> tuple[tuple[int, int], ...]:
    """Ordered representatives shared by Coulomb preparation and repeated actions."""
    offset = 0 if diagonal else 1
    return tuple((i, j) for i in range(extent) for j in range(i + offset, extent))


@dataclass(frozen=True)
class _Pairs:
    index: Index
    full_index: Index
    direct: tuple[int, ...]
    exchange: tuple[int, ...]
    reflection: tuple[int, ...]

    @classmethod
    def create(cls, extent: int, axis: str, *, diagonal: bool) -> _Pairs:
        pairs = virtual_pair_coordinates(extent, diagonal=diagonal)
        direct = tuple(i * extent + j for i, j in pairs)
        exchange = tuple(j * extent + i for i, j in pairs)
        reflection = ()
        if diagonal:
            locations = {pair: k for k, pair in enumerate(pairs)}
            reflection = tuple(
                locations[min(i, j), max(i, j)]
                for i in range(extent)
                for j in range(extent)
            )
        return cls(
            Index(axis, IndexSpace(axis, "pair", len(pairs))),
            Index(axis, IndexSpace("ordered_" + axis, "pair", extent * extent)),
            direct,
            exchange,
            reflection,
        )

    def pack(self, tensor: Node, axis: int) -> Node:
        direct = indexed_gather(tensor, axis, self.direct, self.index)
        reflection = indexed_gather(tensor, axis, self.exchange, self.index)
        half = Fraction(1, 2)
        return add(
            direct, reflection, coefficients=(half, half if self.reflection else -half)
        )

    def expand(self, tensor: Node, axis: int) -> Node:
        if self.reflection:
            return indexed_gather(tensor, axis, self.reflection, self.full_index)
        direct = scatter_add(tensor, axis, self.direct, self.full_index)
        reflection = scatter_add(tensor, axis, self.exchange, self.full_index)
        return add(direct, reflection, coefficients=(1, -1))

    def operator(self, name: str) -> Node:
        return input_tensor(
            name,
            TensorSpec(
                (
                    replace(self.index, name="source"),
                    replace(self.index, name="target"),
                ),
                representation="spin_orbital",
                role="input",
            ),
        )


@dataclass(frozen=True)
class UCCRHFVirtualPairPrograms:
    """A repeated bare ladder with fixed spatial operators for physical T actions."""

    primal: Program
    residual_jvp: JVPProgram
    residual_vjp: VJPProgram


def _packed_same_spin_ladder(
    tau: Node, occupied: _Pairs, virtual: _Pairs, operator: Node
) -> Node:
    matrix = reshape(tau, (occupied.full_index, virtual.full_index))
    block = virtual.pack(occupied.pack(matrix, 0), 1)
    result = einsum("oe,ea->oa", block, operator)
    return reshape(occupied.expand(virtual.expand(result, 1), 0), tau.spec.indices)


def build_uccsd_rhf_virtual_pair_programs(
    layout: UCCSDLayout, *, max_elements: int = 1_000_000
) -> UCCRHFVirtualPairPrograms:
    """Evaluate the RHF bare ladder with symmetric and antisymmetric virtual pairs."""
    if not isinstance(layout, UCCSDLayout):
        raise TypeError("RHF virtual pairs require UCCSDLayout")
    if (layout.oa, layout.va) != (layout.ob, layout.vb):
        raise ValueError("RHF virtual pairs require equal spin populations")
    if layout.oa < 1 or layout.va < 2:
        raise ValueError(
            "RHF virtual pairs require nonempty occupied and virtual pairs"
        )
    occupied = _Pairs.create(layout.oa, "occupied_pair", diagonal=False)
    symmetric = _Pairs.create(layout.va, "virtual_symmetric", diagonal=True)
    antisymmetric = _Pairs.create(layout.va, "virtual_antisymmetric", diagonal=False)
    plus = symmetric.operator("spatial_coulomb_symmetric")
    minus = antisymmetric.operator("spatial_coulomb_antisymmetric")
    tau_aa, tau_ab, tau_bb = _canonical_tau(layout)

    mixed = reshape(tau_ab, (occupied.full_index, symmetric.full_index))
    plus_result = symmetric.expand(
        einsum("oe,ea->oa", symmetric.pack(mixed, 1), plus), 1
    )
    mixed = reshape(tau_ab, (occupied.full_index, antisymmetric.full_index))
    minus_result = antisymmetric.expand(
        einsum("oe,ea->oa", antisymmetric.pack(mixed, 1), minus), 1
    )
    primal = Program(
        {
            "r2aa": _packed_same_spin_ladder(tau_aa, occupied, antisymmetric, minus),
            "r2ab": add(
                reshape(plus_result, tau_ab.spec.indices),
                reshape(minus_result, tau_ab.spec.indices),
            ),
            "r2bb": _packed_same_spin_ladder(tau_bb, occupied, antisymmetric, minus),
        },
        provenance={
            "method": "UCCSD",
            "term": "bare_rhf_spatial_virtual_pairs",
            "version": 1,
        },
    )
    residuals = tuple(primal.outputs)
    return UCCRHFVirtualPairPrograms(
        primal,
        linearize(primal, BLOCK_NAMES, outputs=residuals, max_elements=max_elements),
        transpose_program(
            primal, residuals, inputs=BLOCK_NAMES, max_elements=max_elements
        ),
    )
