"""Bounded producer/consumer layout choice for the existing CUDA lowering.

This opt-in CUDA slice is qualified for FP64 only. Ordinary FP32 execution
remains available; producer-layout FP32 qualification is separate.

Only internal materialized values may change layout. Inputs, constants, named
outputs and virtual expressions keep their existing ownership/ABI contracts.
A trial jointly assigns both operands and the result of one GEMM, then costs
ALL contractions and generic accesses in the region. Conflicting consumers do
not create extra copies. This is a deterministic heuristic, not a global optimum
or evidence that a statically cheaper plan will execute faster.
"""

from __future__ import annotations

import typing
from dataclasses import asdict, dataclass
from itertools import product

from generativeqc_compiler.common.layout import DenseLayout

from .cuda_gemm import direct_gemm_kind, gemm_contract

MAX_LAYOUT_TRIALS = 256
MAX_LAYOUT_SWEEPS = 4


@dataclass(frozen=True)
class LayoutDecision:
    enabled: bool
    trials: int
    truncated: bool
    changed_steps: tuple[int, ...]
    baseline_conversion_bytes: int
    selected_conversion_bytes: int
    access_penalty_bytes: int

    @property
    def selected_cost(self) -> typing.Any:
        return self.selected_conversion_bytes + self.access_penalty_bytes

    def to_payload(self) -> typing.Any:
        return {
            "schema": "generativeqc.tensor.layout-planning.v1",
            **asdict(self),
            "selected_cost": self.selected_cost,
            "maximum_trials": MAX_LAYOUT_TRIALS,
            "maximum_sweeps": MAX_LAYOUT_SWEEPS,
            "cost_model": "panel-conversion-plus-strided-access-v1",
        }


def conversion_bytes(
    g: typing.Any, schedule: typing.Any, itemsize: typing.Any
) -> typing.Any:
    """Semantic packing/scatter reads+writes, not measured DRAM traffic.

    Include repeated A packing across N tiles and B packing across M tiles.
    cuBLAS's own traffic and cache behavior are not conversion traffic.
    """
    if not g or not min(g.batch, g.m, g.n, g.k):
        return 0
    m_tiles = (g.m + schedule.tile_m - 1) // schedule.tile_m
    n_tiles = (g.n + schedule.tile_n - 1) // schedule.tile_n
    return (
        2 * itemsize * g.batch * (g.m * g.k * n_tiles + g.k * g.n * m_tiles + g.m * g.n)
    )


def select_layouts(
    nodes: typing.Any,
    virtual: typing.Any,
    pinned: typing.Any,
    schedule: typing.Any,
    *,
    alignment: typing.Any,
    disabled_gemm: typing.Iterable[int] = (),
) -> typing.Any:
    """Return legal layouts, lowering kinds and a reproducible cost decision.

    The caller reruns this bounded choice when budget admission shrinks tiles,
    so reported costs and packing capacities describe the actual final schedule.
    """
    layouts = tuple(
        None if virtual[i] else DenseLayout(node.spec.shape, alignment=alignment)
        for i, (node, _) in enumerate(nodes)
    )
    disabled_gemm = frozenset(disabled_gemm)
    contracts = tuple(
        None if virtual[i] or i in disabled_gemm else gemm_contract(n)
        for i, (n, _) in enumerate(nodes)
    )
    leaves = []
    for _, operands in nodes:
        reads = set()
        for child in operands:
            reads.update(leaves[child] if virtual[child] else (child,))
        leaves.append(reads)

    def _step_kind(
        step_idx: int, layout_lookup: typing.Callable[[int], DenseLayout | None]
    ) -> str:
        g = contracts[step_idx]
        if g is None:
            return "none"
        if not schedule.direct_gemm:
            return "packed"
        _, ops = nodes[step_idx]
        return (
            direct_gemm_kind(
                g,
                tuple(layout_lookup(c) for c in ops) + (layout_lookup(step_idx),),
            )
            or "packed"
        )

    def _step_generic_penalty(
        step_idx: int, layout_lookup: typing.Callable[[int], DenseLayout | None]
    ) -> int:
        node, _ = nodes[step_idx]
        if virtual[step_idx] or node.op in ("input", "constant") or contracts[step_idx]:
            return 0
        pen = 0
        for c in leaves[step_idx]:
            lay = layout_lookup(c)
            if lay is not None and not lay.is_c_contiguous:
                pen += nodes[c][0].spec.size * nodes[c][0].spec.itemsize
        out_lay = layout_lookup(step_idx)
        if out_lay is not None and not out_lay.is_c_contiguous:
            pen += node.spec.size * node.spec.itemsize
        return pen

    n_steps = len(nodes)
    conv_by_step = [
        conversion_bytes(g, schedule, nodes[i][0].spec.itemsize) if g is not None else 0
        for i, g in enumerate(contracts)
    ]
    step_kinds = [_step_kind(i, layouts.__getitem__) for i in range(n_steps)]
    step_conv = [
        conv_by_step[i] if step_kinds[i] == "packed" else 0 for i in range(n_steps)
    ]
    step_pen = [_step_generic_penalty(i, layouts.__getitem__) for i in range(n_steps)]

    initial_conversion = cur_conversion = sum(step_conv)
    cur_penalty = sum(step_pen)
    cur_total = cur_conversion + cur_penalty

    # Precompute reverse incidence maps so each layout trial evaluates only
    # the contractions and generic ops touched by its 1-3 mutated steps.
    gemm_affected: list[set[int]] = [set() for _ in range(n_steps)]
    generic_affected: list[set[int]] = [set() for _ in range(n_steps)]
    for i, (node, ops) in enumerate(nodes):
        if contracts[i] is not None:
            for c in ops:
                gemm_affected[c].add(i)
            gemm_affected[i].add(i)
        elif not virtual[i] and node.op not in ("input", "constant"):
            for c in leaves[i]:
                generic_affected[c].add(i)
            generic_affected[i].add(i)

    def _subseq_order(
        current_layouts: list[DenseLayout | None],
        step_idx: int,
        labels: tuple[int, ...],
        group_set: frozenset[int],
    ) -> tuple[int, ...]:
        lay = current_layouts[step_idx]
        if lay is None or lay.order is None:
            return ()
        return tuple(labels[ax] for ax in lay.order if labels[ax] in group_set)

    trials, truncated = 0, False
    if schedule.layouts and schedule.direct_gemm:
        cur_layouts = list(layouts)
        for _ in range(MAX_LAYOUT_SWEEPS):
            changed = False
            # Focus trials strictly on currently-packed contractions with at least
            # one mutable materialized operand/output, ordered by descending
            # conversion traffic so budget truncation protects the heaviest
            # contractions first.
            packed_steps = [
                i
                for i, g in enumerate(contracts)
                if g is not None
                and min(g.batch, g.m, g.n, g.k) > 0
                and step_kinds[i] == "packed"
                and all(
                    cur_layouts[s] is not None
                    for s in (nodes[i][1][0], nodes[i][1][1], i)
                )
                and any(s not in pinned for s in (nodes[i][1][0], nodes[i][1][1], i))
            ]
            packed_steps.sort(key=lambda idx: (-conv_by_step[idx], -idx))
            for i in packed_steps:
                # Re-check because an earlier mutation in this sweep may have
                # already unlocked a direct GEMM for this contraction.
                if step_kinds[i] != "packed":
                    continue
                g = contracts[i]
                assert g is not None
                _, operands = nodes[i]
                b_set = frozenset(g.batch_labels)
                m_set = frozenset(g.m_labels)
                n_set = frozenset(g.n_labels)
                k_set = frozenset(g.k_labels)
                # Derive candidate intra-group label orders from current
                # physical operand/output layouts so pinned operands with
                # permuted group axes still unlock zero-copy direct GEMMs.
                b_cands = tuple(
                    dict.fromkeys(
                        o
                        for o in (
                            g.batch_labels,
                            _subseq_order(cur_layouts, operands[0], g.a_labels, b_set),
                            _subseq_order(cur_layouts, operands[1], g.b_labels, b_set),
                            _subseq_order(cur_layouts, i, g.output_labels, b_set),
                        )
                        if len(o) == len(g.batch_labels)
                    )
                )
                m_cands = tuple(
                    dict.fromkeys(
                        o
                        for o in (
                            g.m_labels,
                            _subseq_order(cur_layouts, operands[0], g.a_labels, m_set),
                            _subseq_order(cur_layouts, i, g.output_labels, m_set),
                        )
                        if len(o) == len(g.m_labels)
                    )
                )
                n_cands = tuple(
                    dict.fromkeys(
                        o
                        for o in (
                            g.n_labels,
                            _subseq_order(cur_layouts, operands[1], g.b_labels, n_set),
                            _subseq_order(cur_layouts, i, g.output_labels, n_set),
                        )
                        if len(o) == len(g.n_labels)
                    )
                )
                k_cands = tuple(
                    dict.fromkeys(
                        o
                        for o in (
                            g.k_labels,
                            _subseq_order(cur_layouts, operands[0], g.a_labels, k_set),
                            _subseq_order(cur_layouts, operands[1], g.b_labels, k_set),
                        )
                        if len(o) == len(g.k_labels)
                    )
                )

                best_assignments: dict[int, DenseLayout] | None = None
                best_total = cur_total
                best_conv = cur_conversion
                best_pen = cur_penalty
                best_gemm_updates: dict[int, tuple[str, int]] = {}
                best_pen_updates: dict[int, int] = {}
                seen_candidates: set[tuple[tuple[int, tuple[int, ...] | None], ...]] = (
                    set()
                )

                for b_ord, m_ord, n_ord, k_ord in product(
                    b_cands, m_cands, n_cands, k_cands
                ):
                    c_normal = b_ord + m_ord + n_ord
                    c_swapped = b_ord + n_ord + m_ord
                    c_orders = (
                        (c_normal,) if c_swapped == c_normal else (c_normal, c_swapped)
                    )
                    a_orders = (b_ord + m_ord + k_ord, b_ord + k_ord + m_ord)
                    b_orders = (b_ord + k_ord + n_ord, b_ord + n_ord + k_ord)
                    for c_order, a_order, b_order in product(
                        c_orders, a_orders, b_orders
                    ):
                        assignments: dict[int, DenseLayout] = {}
                        valid = True
                        for step, labels, order in zip(
                            (*operands, i),
                            (g.a_labels, g.b_labels, g.output_labels),
                            (a_order, b_order, c_order),
                            strict=True,
                        ):
                            required = DenseLayout(
                                nodes[step][0].spec.shape,
                                tuple(labels.index(label) for label in order),
                                alignment,
                            )
                            layout = cur_layouts[step]
                            assigned = assignments.get(step)
                            if (
                                layout is None
                                or (step in pinned and not layout.equivalent(required))
                                or (
                                    assigned is not None
                                    and not assigned.equivalent(required)
                                )
                            ):
                                valid = False
                                break
                            assignments[step] = (
                                layout if layout.equivalent(required) else required
                            )
                        if not valid:
                            continue
                        changed_map = {
                            k: v for k, v in assignments.items() if v != cur_layouts[k]
                        }
                        if not changed_map:
                            continue
                        cand_key = tuple(
                            (k, changed_map[k].order) for k in sorted(changed_map)
                        )
                        if cand_key in seen_candidates:
                            continue
                        seen_candidates.add(cand_key)
                        if trials >= MAX_LAYOUT_TRIALS:
                            truncated = True
                            break
                        trials += 1

                        def _lookup(
                            idx: int,
                            _override: dict[int, DenseLayout] = changed_map,
                        ) -> DenseLayout | None:
                            return _override.get(idx, cur_layouts[idx])

                        aff_gemms: set[int] = set()
                        aff_generics: set[int] = set()
                        for s_idx in changed_map:
                            aff_gemms.update(gemm_affected[s_idx])
                            aff_generics.update(generic_affected[s_idx])

                        delta_conv = 0
                        gemm_updates: dict[int, tuple[str, int]] = {}
                        for g_idx in aff_gemms:
                            new_kind = _step_kind(g_idx, _lookup)
                            new_conv = (
                                conv_by_step[g_idx] if new_kind == "packed" else 0
                            )
                            delta_conv += new_conv - step_conv[g_idx]
                            gemm_updates[g_idx] = (new_kind, new_conv)

                        delta_pen = 0
                        pen_updates: dict[int, int] = {}
                        for u_idx in aff_generics:
                            new_pen = _step_generic_penalty(u_idx, _lookup)
                            delta_pen += new_pen - step_pen[u_idx]
                            pen_updates[u_idx] = new_pen

                        cand_conv = cur_conversion + delta_conv
                        cand_pen = cur_penalty + delta_pen
                        cand_total = cand_conv + cand_pen
                        if cand_total < best_total:
                            best_total = cand_total
                            best_conv = cand_conv
                            best_pen = cand_pen
                            best_assignments = changed_map
                            best_gemm_updates = gemm_updates
                            best_pen_updates = pen_updates
                    if truncated:
                        break
                if best_assignments is not None:
                    for s_idx, new_lay in best_assignments.items():
                        cur_layouts[s_idx] = new_lay
                    for g_idx, (new_kind, new_conv) in best_gemm_updates.items():
                        step_kinds[g_idx] = new_kind
                        step_conv[g_idx] = new_conv
                    for u_idx, new_pen in best_pen_updates.items():
                        step_pen[u_idx] = new_pen
                    cur_conversion = best_conv
                    cur_penalty = best_pen
                    cur_total = best_total
                    changed = True
                if truncated:
                    break
            if not changed or truncated:
                break
        layouts = tuple(cur_layouts)
    changed_steps = tuple(
        i for i, layout in enumerate(layouts) if layout and not layout.is_c_contiguous
    )
    decision = LayoutDecision(
        schedule.layouts,
        trials,
        truncated,
        changed_steps,
        initial_conversion,
        cur_conversion,
        cur_penalty,
    )
    return layouts, tuple(step_kinds), decision
