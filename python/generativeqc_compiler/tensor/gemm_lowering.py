"""Backend-neutral binary-contraction GEMM matching and lowering contracts.

This module is the single authoritative owner for recognizing direct and
swapped-output matrix multiplications from a :class:`GemmContract`, including
consistent intra-group label permutations across ``(batch, M, N, K)``.

All tensor backends (CUDA static/resident, CUDA dynamic post-HF, CPU JIT,
CPU native dynamic, and runtime-shape AOT) share this analysis instead of
maintaining divergent label-order matchers.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

if typing.TYPE_CHECKING:
    from .cuda_gemm import GemmContract


@dataclass(frozen=True)
class DirectGemmMatch:
    """Proved zero-pack matrix-multiply view of a binary ``GemmContract``.

    When ``swapped`` is ``False``, the output is laid out as
    ``C[batch_order, left_rows, right_cols] = alpha * op(A) @ op(B)`` with
    ``left_rows`` spanning ``M`` and ``right_cols`` spanning ``N``.

    When ``swapped`` is ``True``, the output is laid out as
    ``C[batch_order, left_rows, right_cols] = alpha * op(B) @ op(A)`` with
    ``left_rows`` spanning ``N`` and ``right_cols`` spanning ``M``. Because
    scalar multiplication is commutative and both operands share ``k_order``,
    swapping operands avoids post-GEMM output transposition without changing
    reduction semantics.
    """

    contract: GemmContract
    swapped: bool
    left_trans: bool
    right_trans: bool
    batch_order: tuple[int, ...]
    left_rows: tuple[int, ...]
    right_cols: tuple[int, ...]
    k_order: tuple[int, ...]

    @property
    def ta(self) -> str:
        """BLAS transpose flag (``'N'`` or ``'T'``) for the effective left operand."""
        return "T" if self.left_trans else "N"

    @property
    def tb(self) -> str:
        """BLAS transpose flag (``'N'`` or ``'T'``) for the effective right operand."""
        return "T" if self.right_trans else "N"

    @property
    def kind(self) -> str:
        """Canonical planner tag (``direct-{N,T}{N,T}`` or ``direct-swap-{N,T}{N,T}``)."""
        prefix = "direct-swap-" if self.swapped else "direct-"
        return f"{prefix}{self.ta}{self.tb}"


def match_direct_gemm_axes(
    a_labels: tuple[int, ...],
    b_labels: tuple[int, ...],
    output_labels: tuple[int, ...],
    batch_labels: tuple[int, ...],
    m_labels: tuple[int, ...],
    n_labels: tuple[int, ...],
    k_labels: tuple[int, ...],
    *,
    allow_swap: bool = True,
    preserve_k_order: bool = False,
) -> (
    tuple[
        bool,
        bool,
        bool,
        tuple[int, ...],
        tuple[int, ...],
        tuple[int, ...],
        tuple[int, ...],
    ]
    | None
):
    """Match normalized binary-contraction axis labels to direct/swapped GEMM.

    Returns ``(swapped, left_trans, right_trans, batch_order, left_rows,
    right_cols, k_order)`` or ``None`` when the operand/output axis layouts
    cannot be viewed directly as a matrix multiply without packing.
    """
    b_set = frozenset(batch_labels)
    m_set = frozenset(m_labels)
    n_set = frozenset(n_labels)
    k_set = frozenset(k_labels)
    nb, nm, nn, nk = len(b_set), len(m_set), len(n_set), len(k_set)

    # The output's physical layout fixes the required batch, M, and N orders.
    b_ord = output_labels[:nb]
    if frozenset(b_ord) != b_set:
        return None
    rem_c = output_labels[nb:]
    if frozenset(rem_c[:nm]) == m_set and frozenset(rem_c[nm:]) == n_set:
        m_ord, n_ord = rem_c[:nm], rem_c[nm:]
        swapped = False
    elif (
        allow_swap
        and nm > 0
        and nn > 0
        and frozenset(rem_c[:nn]) == n_set
        and frozenset(rem_c[nn:]) == m_set
    ):
        n_ord, m_ord = rem_c[:nn], rem_c[nn:]
        swapped = True
    else:
        return None

    if a_labels[:nb] != b_ord or b_labels[:nb] != b_ord:
        return None
    rem_a, rem_b = a_labels[nb:], b_labels[nb:]
    sorted_k = tuple(sorted(k_set)) if preserve_k_order else ()

    if not swapped:
        if rem_a[:nm] == m_ord and frozenset(rem_a[nm:]) == k_set:
            left_trans, k_ord = False, rem_a[nm:]
        elif frozenset(rem_a[:nk]) == k_set and rem_a[nk:] == m_ord:
            left_trans, k_ord = True, rem_a[:nk]
        else:
            return None
        if preserve_k_order and k_ord != sorted_k:
            return None
        if rem_b[:nk] == k_ord and rem_b[nk:] == n_ord:
            right_trans = False
        elif rem_b[:nn] == n_ord and rem_b[nn:] == k_ord:
            right_trans = True
        else:
            return None
        return (False, left_trans, right_trans, b_ord, m_ord, n_ord, k_ord)

    # Swapped output C[batch, N, M] = op(B) @ op(A).
    if rem_b[:nn] == n_ord and frozenset(rem_b[nn:]) == k_set:
        left_trans, k_ord = False, rem_b[nn:]
    elif frozenset(rem_b[:nk]) == k_set and rem_b[nk:] == n_ord:
        left_trans, k_ord = True, rem_b[:nk]
    else:
        return None
    if preserve_k_order and k_ord != sorted_k:
        return None
    if rem_a[:nk] == k_ord and rem_a[nk:] == m_ord:
        right_trans = False
    elif rem_a[:nm] == m_ord and rem_a[nm:] == k_ord:
        right_trans = True
    else:
        return None
    return (True, left_trans, right_trans, b_ord, n_ord, m_ord, k_ord)


def match_direct_gemm(
    contract: GemmContract,
    *,
    a_labels: tuple[int, ...] | None = None,
    b_labels: tuple[int, ...] | None = None,
    output_labels: tuple[int, ...] | None = None,
    ignore_singletons: bool = False,
    allow_swap: bool = True,
    preserve_k_order: bool = False,
) -> DirectGemmMatch | None:
    """Match a binary contraction to a zero-pack direct or swapped-output GEMM.

    Parameters
    ----------
    contract:
        Validated :class:`GemmContract` produced by :func:`gemm_contract`.
    a_labels, b_labels, output_labels:
        Optional physical axis label orders (for layout-planned backends).
        Defaults to the logical row-major orders on ``contract``.
    ignore_singletons:
        When ``True`` (static-shape planners), axes of extent ``1`` impose no
        contiguity constraint and are stripped before matching. Symbolic-shape
        dynamic emitters MUST pass ``False`` because a representative extent of
        ``1`` may exceed ``1`` at runtime.
    allow_swap:
        Permit matching ``C[batch, N, M] = op(B) @ op(A)`` when ``M`` and ``N``
        are both non-empty.
    preserve_k_order:
        When ``True``, reject intra-group ``K`` permutations that would alter
        the canonical ``sorted(k_labels)`` reduction order.
    """

    def _norm(labels: tuple[int, ...]) -> tuple[int, ...]:
        if not ignore_singletons:
            return labels
        return tuple(label for label in labels if contract.extents[label] != 1)

    matched = match_direct_gemm_axes(
        _norm(contract.a_labels if a_labels is None else a_labels),
        _norm(contract.b_labels if b_labels is None else b_labels),
        _norm(contract.output_labels if output_labels is None else output_labels),
        _norm(contract.batch_labels),
        _norm(contract.m_labels),
        _norm(contract.n_labels),
        _norm(contract.k_labels),
        allow_swap=allow_swap,
        preserve_k_order=preserve_k_order,
    )
    if matched is None:
        return None
    swapped, left_trans, right_trans, b_ord, left_rows, right_cols, k_ord = matched
    return DirectGemmMatch(
        contract=contract,
        swapped=swapped,
        left_trans=left_trans,
        right_trans=right_trans,
        batch_order=b_ord,
        left_rows=left_rows,
        right_cols=right_cols,
        k_order=k_ord,
    )
