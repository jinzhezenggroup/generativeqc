"""Generic fused bilinear-spline edge scatter/gather pass for dynamic CUDA TensorIR.

Detects dynamic ``E -> N`` ``runtime_indexed_scatter_add`` forward regions of the
general factorized form::

    Acc[dst_idx[e], m, c] += R_spline(x[e], l_map[m], c) * H_table[h_idx[e], c] * B[e, m]

(with optional ``H_table[h_idx[e], c]`` factor, optional ``l_map`` radial-to-angular
index gather, and arbitrary ``B[e, m]`` angular/directional basis) together with
their matching reverse-mode AD backward sub-DAG producing ``(dx, dB, dH_table)``.

Lowers each matched forward/backward pair into register-resident, zero-HBM-edge-tensor
CUDA kernels that never materialize ``(E, L, C)`` spline outputs or ``(E, M, C)``
message/cotangent tensors in global memory. When the caller provides a CSR
``row_ptr[N+1]`` partitioning ``dst_idx`` (as ``cuda_export.py`` always does),
the kernels run warp-cooperative per-atom CSR loops with zero forward atomics
(or small-``N`` ``Split=4`` parallelism) and L2-cached coalesced ``float4`` spline
loads; when ``row_ptr`` is absent (e.g., arbitrary unsorted graphs in unit tests),
they fall back cleanly to zero-HBM edge-parallel fused kernels.

Applies generically across equivariant and descriptor MLIP families (MACE, NequIP,
SevenNet, Allegro, DeePMD SeA, PaiNN, etc.) without model-specific assumptions.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass
from fractions import Fraction

from .cpu_resident_dynamic_emit import SymDim


@dataclass(frozen=True)
class BilinearSplineScatterMatch:
    """Matched forward/backward bilinear-spline scatter-add region in TensorIR."""

    match_id: int
    fwd_scatter_step: int
    spl_fwd_step: int
    x_step: int
    coeffs_step: int
    dst_idx_step: int
    dst_idx_is_csr_input: bool
    b_step: int
    h_select_step: int | None
    h_table_step: int | None
    h_idx_step: int | None
    h_table_is_dynamic: bool
    h_table_static_rows: int
    l_map: tuple[int, ...]
    n_intervals: int
    lower: float
    inv_step: float
    n_l: int
    n_m: int
    n_c: int
    dtype: str
    bwd_trigger_step: int
    dacc_step: int
    bwd_select_step: int
    spl_bwd_step: int | None
    dx_step: int | None
    db_step: int | None
    dh_table_step: int | None
    absorbed_steps: frozenset[int]
    dacc_layout: str = "contiguous"


def _unwrap_virtual_unary(
    plan: typing.Any, step_idx: int, ops: tuple[str, ...] = ("reshape", "broadcast")
) -> tuple[int, set[int]]:
    """Walk backward through single-input virtual wrapper steps, returning ``(root, visited)``."""
    cur = step_idx
    visited: set[int] = set()
    while cur not in visited:
        st = plan.steps[cur]
        if st.virtual and st.node.op in ops and len(st.inputs) == 1:
            visited.add(cur)
            cur = st.inputs[0]
            continue
        break
    return cur, visited


def _flatten_mul_factors(
    plan: typing.Any, root_step: int
) -> tuple[list[int], set[int]]:
    """Flatten associative ``multiply`` trees (through virtual reshapes) into leaf factors."""
    factors: list[int] = []
    internal: set[int] = set()
    stack = [root_step]
    while stack:
        cur = stack.pop()
        st = plan.steps[cur]
        if st.node.op == "multiply" and len(st.inputs) == 2:
            internal.add(cur)
            stack.append(st.inputs[1])
            stack.append(st.inputs[0])
        elif st.virtual and st.node.op == "reshape" and len(st.inputs) == 1:
            internal.add(cur)
            stack.append(st.inputs[0])
        else:
            factors.append(cur)
    return factors, internal


def _match_spline_radial_factor(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    factor_step: int,
    *,
    n_m: int,
    n_c: int,
    dtype: str,
) -> tuple[int, int, int, tuple[int, ...], int, set[int]] | None:
    """Match ``R_m`` = optional ``gather(axis=1, positions=l_map)`` of ``cubic_spline_1d(deriv=0)``."""
    cur, vis = _unwrap_virtual_unary(plan, factor_step, ("reshape",))
    st = plan.steps[cur]
    l_map: tuple[int, ...] | None = None
    if st.node.op == "gather" and int(st.node.attrs.get("axis", -1)) == 1:
        pos = tuple(int(p) for p in st.node.attrs["positions"])
        if len(pos) != n_m:
            return None
        l_map = pos
        vis.add(cur)
        cur, vis2 = _unwrap_virtual_unary(plan, st.inputs[0], ("reshape",))
        vis |= vis2
        st = plan.steps[cur]

    if st.node.op != "cubic_spline_1d" or int(st.node.attrs.get("deriv", -1)) != 0:
        return None
    if st.node.spec.dtype != dtype or len(st.inputs) != 2:
        return None

    spl_shape = sym_shapes[cur]
    if (
        len(spl_shape) != 2
        or spl_shape[0] != SymDim("E", 1)
        or spl_shape[1].sym is not None
    ):
        return None
    spl_w = int(spl_shape[1].factor)
    if spl_w % n_c != 0:
        return None
    n_l = spl_w // n_c
    if n_l < 1 or n_l > 16:
        return None
    if l_map is None:
        if n_l != n_m:
            return None
        l_map = tuple(range(n_m))
    else:
        if min(l_map) < 0 or max(l_map) >= n_l:
            return None

    x_step, coeffs_step = st.inputs
    x_shape = sym_shapes[x_step]
    if x_shape != (SymDim("E", 1),) or plan.steps[x_step].node.spec.dtype != dtype:
        return None
    c_st = plan.steps[coeffs_step]
    c_shape = sym_shapes[coeffs_step]
    if (
        c_st.node.op not in ("constant", "input")
        or len(c_shape) != 3
        or any(d.sym is not None for d in c_shape)
        or int(c_shape[1].factor) != spl_w
        or int(c_shape[2].factor) != 4
    ):
        return None
    return cur, x_step, coeffs_step, l_map, n_l, vis


def _match_basis_factor(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    factor_step: int,
    *,
    n_m: int,
    dtype: str,
) -> tuple[int, set[int]] | None:
    """Match ``B`` broadcast from ``(E, M)`` (or ``(E, M, 1)``) into ``(E, M, C)``."""
    cur, vis = _unwrap_virtual_unary(plan, factor_step, ("reshape", "broadcast"))
    st = plan.steps[cur]
    sh = sym_shapes[cur]
    if st.node.spec.dtype != dtype:
        return None
    if sh == (SymDim("E", 1), SymDim(None, n_m)):
        return cur, vis
    return None


def _match_h_src_factor(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    factor_step: int,
    *,
    n_c: int,
    dtype: str,
) -> tuple[int, int, int, bool, int, set[int]] | None:
    """Match ``H_src`` = ``runtime_indexed_select(H_table, h_idx, axes=(0,))`` broadcast to ``(E, M, C)``."""
    cur, vis = _unwrap_virtual_unary(plan, factor_step, ("reshape", "broadcast"))
    st = plan.steps[cur]
    if (
        st.node.op != "runtime_indexed_select"
        or tuple(st.node.attrs.get("axes", ())) != (0,)
        or len(st.inputs) != 2
        or st.node.spec.dtype != dtype
    ):
        return None
    if sym_shapes[cur] != (SymDim("E", 1), SymDim(None, n_c)):
        return None
    h_table_step, h_idx_step = st.inputs
    ht_sh = sym_shapes[h_table_step]
    if len(ht_sh) != 2 or ht_sh[1] != SymDim(None, n_c):
        return None
    if plan.steps[h_table_step].node.spec.dtype != dtype:
        return None
    if ht_sh[0] == SymDim("N", 1):
        h_is_dyn = True
        h_static_rows = 0
    elif ht_sh[0].sym is None and int(ht_sh[0].factor) >= 1:
        h_is_dyn = False
        h_static_rows = int(ht_sh[0].factor)
    else:
        return None
    if sym_shapes[h_idx_step] != (SymDim("E", 1),):
        return None
    if plan.steps[h_idx_step].node.spec.dtype != "int64":
        return None
    return cur, h_table_step, h_idx_step, h_is_dyn, h_static_rows, vis


def _collect_consumers(plan: typing.Any) -> list[set[int]]:
    cons: list[set[int]] = [set() for _ in range(len(plan.steps))]
    for idx, st in enumerate(plan.steps):
        for inp in st.inputs:
            cons[inp].add(idx)
    return cons


def _step_depends_on(plan: typing.Any, root: int, target: int) -> bool:
    if root == target:
        return True
    seen: set[int] = set()
    stack = [root]
    while stack:
        cur = stack.pop()
        if cur == target:
            return True
        if cur in seen:
            continue
        seen.add(cur)
        stack.extend(plan.steps[cur].inputs)
    return False


def match_bilinear_spline_scatter_regions(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    *,
    excluded_steps: frozenset[int] = frozenset(),
    uniform_constants: typing.Mapping[int, typing.Any] | None = None,
) -> list[BilinearSplineScatterMatch]:
    """Match all non-overlapping fused bilinear-spline scatter/gather regions in ``plan``."""
    uniform_set = uniform_constants or {}
    consumers = _collect_consumers(plan)
    output_steps = {idx for _, idx in plan.outputs}
    claimed_steps: set[int] = set(excluded_steps)
    matches: list[BilinearSplineScatterMatch] = []

    for fwd_idx, st in enumerate(plan.steps):
        if fwd_idx in claimed_steps or st.virtual:
            continue
        if st.node.op != "runtime_indexed_scatter_add":
            continue
        if tuple(st.node.attrs.get("axes", ())) != (0,) or len(st.inputs) != 2:
            continue
        dtype = st.node.spec.dtype
        if dtype not in ("float32", "float64"):
            continue
        out_sh = sym_shapes[fwd_idx]
        if (
            len(out_sh) != 3
            or out_sh[0] != SymDim("N", 1)
            or out_sh[1].sym is not None
            or out_sh[2].sym is not None
        ):
            continue
        n_m = int(out_sh[1].factor)
        n_c = int(out_sh[2].factor)
        if not (1 <= n_m <= 32 and 1 <= n_c <= 256):
            continue

        payload_step, dst_idx_step = st.inputs
        if sym_shapes[payload_step] != (
            SymDim("E", 1),
            SymDim(None, n_m),
            SymDim(None, n_c),
        ):
            continue
        if sym_shapes[dst_idx_step] != (SymDim("E", 1),):
            continue
        if plan.steps[dst_idx_step].node.spec.dtype != "int64":
            continue

        factors, fwd_mul_internal = _flatten_mul_factors(plan, payload_step)
        if len(factors) not in (2, 3):
            continue

        spl_info = None
        b_info = None
        h_info = None
        unmatched = False
        for f_step in factors:
            if spl_info is None:
                cand = _match_spline_radial_factor(
                    plan, sym_shapes, f_step, n_m=n_m, n_c=n_c, dtype=dtype
                )
                if cand is not None:
                    spl_info = cand
                    continue
            if b_info is None:
                cand_b = _match_basis_factor(
                    plan, sym_shapes, f_step, n_m=n_m, dtype=dtype
                )
                if cand_b is not None:
                    b_info = cand_b
                    continue
            if h_info is None:
                cand_h = _match_h_src_factor(
                    plan, sym_shapes, f_step, n_c=n_c, dtype=dtype
                )
                if cand_h is not None:
                    h_info = cand_h
                    continue
            unmatched = True
            break

        if unmatched or spl_info is None or b_info is None:
            continue
        if len(factors) == 3 and h_info is None:
            continue

        spl_fwd_step, x_step, coeffs_step, l_map, n_l, spl_vis = spl_info
        b_step, _ = b_info
        if coeffs_step in uniform_set:
            continue
        if _step_depends_on(plan, b_step, spl_fwd_step):
            continue

        h_select_step: int | None = None
        h_table_step: int | None = None
        h_idx_step: int | None = None
        h_is_dyn = False
        h_static_rows = 0
        h_vis: set[int] = set()
        if h_info is not None:
            h_select_step, h_table_step, h_idx_step, h_is_dyn, h_static_rows, h_vis = (
                h_info
            )
            if h_table_step in uniform_set or _step_depends_on(
                plan, h_table_step, spl_fwd_step
            ):
                continue

        spl_attrs = plan.steps[spl_fwd_step].node.attrs
        n_intervals = int(sym_shapes[coeffs_step][0].factor)
        lower_f = float(Fraction(*spl_attrs["lower"]))
        inv_step_f = float(Fraction(*spl_attrs["inv_step"]))

        # --- Match reverse-mode AD backward sub-DAG via spl_bwd_step ---
        spl_bwd_candidates = [
            idx
            for idx, cand in enumerate(plan.steps)
            if idx not in claimed_steps
            and cand.node.op == "cubic_spline_1d"
            and int(cand.node.attrs.get("deriv", -1)) == 1
            and cand.inputs == (x_step, coeffs_step)
            and cand.node.attrs.get("lower") == spl_attrs.get("lower")
            and cand.node.attrs.get("inv_step") == spl_attrs.get("inv_step")
        ]
        if len(spl_bwd_candidates) != 1:
            continue
        spl_bwd_step = spl_bwd_candidates[0]

        # Trace spl_bwd_step -> mul_dx -> dx_step (reduce axis=(1,))
        if len(consumers[spl_bwd_step]) != 1:
            continue
        mul_dx_step = next(iter(consumers[spl_bwd_step]))
        mul_dx_node = plan.steps[mul_dx_step].node
        if mul_dx_node.op != "multiply" or len(plan.steps[mul_dx_step].inputs) != 2:
            continue
        if len(consumers[mul_dx_step]) != 1:
            continue
        dx_step = next(iter(consumers[mul_dx_step]))
        dx_st = plan.steps[dx_step]
        if (
            dx_st.virtual
            or dx_st.node.op != "reduce"
            or tuple(dx_st.node.attrs.get("axes", ())) != (1,)
            or sym_shapes[dx_step] != (SymDim("E", 1),)
        ):
            continue

        other_dx_in = (
            plan.steps[mul_dx_step].inputs[1]
            if plan.steps[mul_dx_step].inputs[0] == spl_bwd_step
            else plan.steps[mul_dx_step].inputs[0]
        )
        dr_root, dr_vis = _unwrap_virtual_unary(plan, other_dx_in, ("reshape",))
        dr_node = plan.steps[dr_root].node
        bwd_internal: set[int] = {spl_bwd_step, mul_dx_step} | dr_vis
        if dr_node.op == "scatter_add":
            if (
                int(dr_node.attrs.get("axis", -1)) != 1
                or tuple(int(p) for p in dr_node.attrs["positions"]) != l_map
            ):
                continue
            bwd_internal.add(dr_root)
            dr_m_in = plan.steps[dr_root].inputs[0]
        elif l_map == tuple(range(n_m)):
            dr_m_in = dr_root
        else:
            continue

        dr_factors, dr_mul_int = _flatten_mul_factors(plan, dr_m_in)
        bwd_internal |= dr_mul_int

        # Verify dr_factors == {bwd_select_step, B_bcast, [H_src_bcast]}
        bwd_select_step: int | None = None
        saw_b = False
        saw_h = False
        dr_ok = True
        for f_step in dr_factors:
            # Check basis
            fb_root, fb_vis = _unwrap_virtual_unary(
                plan, f_step, ("reshape", "broadcast")
            )
            if fb_root == b_step and not saw_b:
                saw_b = True
                continue
            # Check H_src
            if h_select_step is not None and fb_root == h_select_step and not saw_h:
                saw_h = True
                continue
            # Check bwd_select_step: runtime_indexed_select(dAcc, dst_idx, axes=(0,))
            f_st = plan.steps[fb_root]
            if (
                bwd_select_step is None
                and f_st.node.op == "runtime_indexed_select"
                and tuple(f_st.node.attrs.get("axes", ())) == (0,)
                and len(f_st.inputs) == 2
                and f_st.inputs[1] == dst_idx_step
                and sym_shapes[fb_root]
                == (SymDim("E", 1), SymDim(None, n_m), SymDim(None, n_c))
            ):
                bwd_select_step = fb_root
                bwd_internal |= fb_vis
                continue
            dr_ok = False
            break

        if (
            not dr_ok
            or bwd_select_step is None
            or not saw_b
            or (h_select_step is not None and not saw_h)
        ):
            continue
        dacc_step = plan.steps[bwd_select_step].inputs[0]
        if sym_shapes[dacc_step] != (
            SymDim("N", 1),
            SymDim(None, n_m),
            SymDim(None, n_c),
        ):
            continue
        dacc_layout = "contiguous"
        if plan.steps[dacc_step].virtual:
            # Unwrap zero-copy virtual reshape / (0,2,1) transpose / (0,2)
            # broadcast views onto their materialized base buffer so cleaner
            # AD graphs without redundant identity adds still fuse into BSS.
            dacc_st = plan.steps[dacc_step]
            dacc_node = dacc_st.node
            if (
                dacc_node.op == "reshape"
                and len(dacc_st.inputs) == 1
                and not plan.steps[dacc_st.inputs[0]].virtual
                and sym_shapes[dacc_st.inputs[0]]
                == (SymDim("N", 1), SymDim(None, n_m), SymDim(None, n_c))
            ):
                if consumers[dacc_step] == {bwd_select_step}:
                    bwd_internal.add(dacc_step)
                dacc_step = dacc_st.inputs[0]
            elif (
                dacc_node.op == "transpose"
                and tuple(dacc_node.attrs.get("axes", ())) == (0, 2, 1)
                and len(dacc_st.inputs) == 1
                and not plan.steps[dacc_st.inputs[0]].virtual
                and sym_shapes[dacc_st.inputs[0]]
                == (SymDim("N", 1), SymDim(None, n_c), SymDim(None, n_m))
            ):
                if consumers[dacc_step] == {bwd_select_step}:
                    bwd_internal.add(dacc_step)
                dacc_step = dacc_st.inputs[0]
                dacc_layout = "transposed"
            elif (
                dacc_node.op == "broadcast"
                and tuple(dacc_node.attrs.get("axes", ())) == (0, 2)
                and len(dacc_st.inputs) == 1
                and not plan.steps[dacc_st.inputs[0]].virtual
                and sym_shapes[dacc_st.inputs[0]] == (SymDim("N", 1), SymDim(None, n_c))
            ):
                if consumers[dacc_step] == {bwd_select_step}:
                    bwd_internal.add(dacc_step)
                dacc_step = dacc_st.inputs[0]
                dacc_layout = "broadcast_m"
            else:
                continue
        bwd_internal.add(bwd_select_step)

        # Find all consumers of bwd_select_step to match db_step and optional dh_table_step.
        # Every path from bwd_select_step must end in dx_step (already matched), db_step,
        # or dh_table_step!
        db_step: int | None = None
        dh_table_step: int | None = None
        bwd_walk_ok = True

        # BFS forward from bwd_select_step along elementwise multiply/reshape wrappers
        # until hitting reduce/scatter_add endpoints.
        def _is_same_spline_factor(
            step_id: int,
            _n_m: int = n_m,
            _n_c: int = n_c,
            _dtype: str = dtype,
            _spl_fwd: int = spl_fwd_step,
            _l_map: tuple[int, ...] = l_map,
        ) -> bool:
            cand = _match_spline_radial_factor(
                plan, sym_shapes, step_id, n_m=_n_m, n_c=_n_c, dtype=_dtype
            )
            return cand is not None and cand[0] == _spl_fwd and cand[3] == _l_map

        def _is_same_b(step_id: int, _b_step: int = b_step) -> bool:
            r_id, _ = _unwrap_virtual_unary(plan, step_id, ("reshape", "broadcast"))
            return r_id == _b_step

        def _is_same_h(step_id: int, _h_sel: int | None = h_select_step) -> bool:
            if _h_sel is None:
                return False
            r_id, _ = _unwrap_virtual_unary(plan, step_id, ("reshape", "broadcast"))
            return r_id == _h_sel

        # Collect all terminal reduce nodes reachable from bwd_select_step (excluding dr_root chain)
        dr_stop = {dr_root, mul_dx_step, dx_step}
        pending_bwd = list(consumers[bwd_select_step])
        seen_bwd: set[int] = set()
        while pending_bwd:
            cur = pending_bwd.pop()
            if cur in seen_bwd or cur in dr_stop:
                continue
            seen_bwd.add(cur)
            cst = plan.steps[cur]
            if (cst.node.op == "multiply" and len(cst.inputs) == 2) or (
                cst.virtual and cst.node.op == "reshape" and len(cst.inputs) == 1
            ):
                bwd_internal.add(cur)
                pending_bwd.extend(consumers[cur])
            elif cst.node.op == "reduce" and tuple(cst.node.attrs.get("axes", ())) == (
                2,
            ):
                # Candidate dB = reduce(dAcc_e * R_m [* H_src], axes=(2,)) -> (E, M)
                if (
                    db_step is not None
                    or cst.virtual
                    or sym_shapes[cur] != (SymDim("E", 1), SymDim(None, n_m))
                ):
                    bwd_walk_ok = False
                    break
                f_list, f_int = _flatten_mul_factors(plan, cst.inputs[0])
                got_dacc = got_r = got_h = False
                ok_db = True
                for ff in f_list:
                    rff, _ = _unwrap_virtual_unary(plan, ff, ("reshape", "broadcast"))
                    if rff == bwd_select_step and not got_dacc:
                        got_dacc = True
                    elif _is_same_spline_factor(ff) and not got_r:
                        got_r = True
                    elif _is_same_h(ff) and not got_h:
                        got_h = True
                    else:
                        ok_db = False
                        break
                if not (
                    ok_db and got_dacc and got_r and (h_select_step is None or got_h)
                ):
                    bwd_walk_ok = False
                    break
                bwd_internal |= f_int
                db_step = cur
            elif cst.node.op == "reduce" and tuple(cst.node.attrs.get("axes", ())) == (
                1,
            ):
                # Candidate dH_e = reduce(dAcc_e * R_m * B, axes=(1,)) -> (E, C)
                # followed by runtime_indexed_scatter_add(dH_e, h_idx_step, axes=(0,)) -> (N, C)
                if (
                    h_select_step is None
                    or not h_is_dyn
                    or dh_table_step is not None
                    or sym_shapes[cur] != (SymDim("E", 1), SymDim(None, n_c))
                ):
                    bwd_walk_ok = False
                    break
                f_list, f_int = _flatten_mul_factors(plan, cst.inputs[0])
                got_dacc = got_r = got_b = False
                ok_dh = True
                for ff in f_list:
                    rff, _ = _unwrap_virtual_unary(plan, ff, ("reshape", "broadcast"))
                    if rff == bwd_select_step and not got_dacc:
                        got_dacc = True
                    elif _is_same_spline_factor(ff) and not got_r:
                        got_r = True
                    elif _is_same_b(ff) and not got_b:
                        got_b = True
                    else:
                        ok_dh = False
                        break
                if not (ok_dh and got_dacc and got_r and got_b):
                    bwd_walk_ok = False
                    break
                bwd_internal.add(cur)
                bwd_internal |= f_int
                # Follow single consumer chain through optional virtual reshape -> runtime_indexed_scatter_add
                c_next = consumers[cur]
                if len(c_next) != 1:
                    bwd_walk_ok = False
                    break
                nxt = next(iter(c_next))
                while plan.steps[nxt].virtual and plan.steps[nxt].node.op == "reshape":
                    bwd_internal.add(nxt)
                    if len(consumers[nxt]) != 1:
                        bwd_walk_ok = False
                        break
                    nxt = next(iter(consumers[nxt]))
                if not bwd_walk_ok:
                    break
                nst = plan.steps[nxt]
                if (
                    nst.virtual
                    or nst.node.op != "runtime_indexed_scatter_add"
                    or tuple(nst.node.attrs.get("axes", ())) != (0,)
                    or len(nst.inputs) != 2
                    or nst.inputs[1] != h_idx_step
                    or sym_shapes[nxt] != (SymDim("N", 1), SymDim(None, n_c))
                ):
                    bwd_walk_ok = False
                    break
                dh_table_step = nxt
            else:
                bwd_walk_ok = False
                break

        if not bwd_walk_ok:
            continue

        # Assemble candidate absorbed set: all forward & backward intermediates strictly
        # inside this region (excluding fwd_scatter_step and the backward outputs).
        absorbed: set[int] = {spl_fwd_step} | spl_vis | fwd_mul_internal | bwd_internal
        # Absorb h_select_step (and its virtual wrappers) if exclusively used inside this region!
        if h_select_step is not None:
            h_only_here = True
            for c_h in consumers[h_select_step]:
                if c_h not in absorbed and c_h not in h_vis:
                    h_only_here = False
                    break
            if h_only_here:
                absorbed.add(h_select_step)
                absorbed |= h_vis

        bwd_outputs = [s for s in (dx_step, db_step, dh_table_step) if s is not None]
        if not bwd_outputs:
            continue
        bwd_trigger_step = min(bwd_outputs)

        # Ensure absorbed does not include outputs or region boundary nodes.
        boundary_steps = {
            fwd_idx,
            x_step,
            coeffs_step,
            dst_idx_step,
            b_step,
            dacc_step,
        } | set(bwd_outputs)
        if h_table_step is not None:
            boundary_steps.add(h_table_step)
        if h_idx_step is not None:
            boundary_steps.add(h_idx_step)
        absorbed -= boundary_steps

        # Exclusivity check: no absorbed step may be a program output or consumed outside.
        allowed_consumers = absorbed | {fwd_idx} | set(bwd_outputs)
        exclusive_ok = True
        for a_s in absorbed:
            if a_s in output_steps or a_s in claimed_steps:
                exclusive_ok = False
                break
            if not consumers[a_s].issubset(allowed_consumers):
                exclusive_ok = False
                break
        if not exclusive_ok:
            continue

        # Topological safety check:
        # 1. All forward inputs must precede fwd_idx.
        fwd_inputs = [x_step, dst_idx_step, b_step]
        if h_table_step is not None:
            fwd_inputs.append(h_table_step)
        if h_idx_step is not None:
            fwd_inputs.append(h_idx_step)
        if any(inp >= fwd_idx for inp in fwd_inputs):
            continue
        # 2. All backward inputs must precede bwd_trigger_step.
        bwd_inputs = [dacc_step, x_step, dst_idx_step, b_step]
        if h_table_step is not None:
            bwd_inputs.append(h_table_step)
        if h_idx_step is not None:
            bwd_inputs.append(h_idx_step)
        if any(inp >= bwd_trigger_step for inp in bwd_inputs):
            continue
        # 3. No overlap with already-claimed steps.
        touch_set = absorbed | {fwd_idx} | set(bwd_outputs)
        if touch_set & claimed_steps:
            continue

        dst_node = plan.steps[dst_idx_step].node
        dst_is_csr = dst_node.op == "input" and dst_node.attrs.get("name") == "dst_idx"

        match = BilinearSplineScatterMatch(
            match_id=len(matches),
            fwd_scatter_step=fwd_idx,
            spl_fwd_step=spl_fwd_step,
            x_step=x_step,
            coeffs_step=coeffs_step,
            dst_idx_step=dst_idx_step,
            dst_idx_is_csr_input=dst_is_csr,
            b_step=b_step,
            h_select_step=h_select_step,
            h_table_step=h_table_step,
            h_idx_step=h_idx_step,
            h_table_is_dynamic=h_is_dyn,
            h_table_static_rows=h_static_rows,
            l_map=l_map,
            n_intervals=n_intervals,
            lower=lower_f,
            inv_step=inv_step_f,
            n_l=n_l,
            n_m=n_m,
            n_c=n_c,
            dtype=dtype,
            bwd_trigger_step=bwd_trigger_step,
            dacc_step=dacc_step,
            bwd_select_step=bwd_select_step,
            spl_bwd_step=spl_bwd_step,
            dx_step=dx_step,
            db_step=db_step,
            dh_table_step=dh_table_step,
            absorbed_steps=frozenset(absorbed),
            dacc_layout=dacc_layout,
        )
        matches.append(match)
        claimed_steps |= touch_set

    return matches


def emit_bilinear_spline_scatter_kernels(
    m: BilinearSplineScatterMatch,
    *,
    prefix: str,
    coeffs_static_off: int,
    h_table_static_off: int | None,
) -> str:
    """Emit forward and backward fused CUDA kernels (both CSR and edge-parallel paths)."""
    mid = m.match_id
    ty = "float" if m.dtype == "float32" else "double"
    is_f32 = m.dtype == "float32"
    n_l, n_m, n_c = m.n_l, m.n_m, m.n_c
    nt = ((n_c + 31) // 32) * 32
    n_warps = nt // 32
    has_h = m.h_table_step is not None
    has_dx = m.dx_step is not None
    has_db = m.db_step is not None
    has_dh = m.dh_table_step is not None

    l_map_init = ", ".join(str(v) for v in m.l_map)
    l_groups: list[list[int]] = [[] for _ in range(n_l)]
    for m_i, l_i in enumerate(m.l_map):
        l_groups[l_i].append(m_i)

    def _spline_eval_block(want_deriv: bool) -> str:
        lines = [
            f"    const double sp_u = (static_cast<double>(xv) - {m.lower!r}) * {m.inv_step!r};",
            f"    const double sp_uc = fmin(fmax(sp_u, 0.0), {float(m.n_intervals):.1f});",
            "    int64_t sp_i = static_cast<int64_t>(floor(sp_uc));",
            f"    if (sp_i >= {m.n_intervals}LL) sp_i = {m.n_intervals - 1}LL;",
            "    if (sp_i < 0LL) sp_i = 0LL;",
            f"    const {ty} sp_dt = static_cast<{ty}>(sp_uc - static_cast<double>(sp_i));",
        ]
        if want_deriv:
            lines.append(
                f"    const bool sp_in = (sp_u >= 0.0 && sp_u < {float(m.n_intervals):.1f});"
            )
        lines.append(f"    {ty} R_l[{n_l}];")
        if want_deriv:
            lines.append(f"    {ty} dR_l[{n_l}];")
        if is_f32:
            lines.append(
                f"    const float4* sp_base = reinterpret_cast<const float4*>(static_arena + {coeffs_static_off}ULL) + sp_i * {n_l * n_c}LL + tid;"
            )
            lines.append("    if (tid < kC) {")
            lines.append("      #pragma unroll")
            lines.append(f"      for (int l = 0; l < {n_l}; ++l) {{")
            lines.append(f"        const float4 sc = __ldg(sp_base + l * {n_c});")
            lines.append(
                "        R_l[l] = fmaf(sp_dt, fmaf(sp_dt, fmaf(sp_dt, sc.w, sc.z), sc.y), sc.x);"
            )
            if want_deriv:
                lines.append(
                    f"        dR_l[l] = sp_in ? fmaf(sp_dt, fmaf(3.0f * sc.w, sp_dt, 2.0f * sc.z), sc.y) * static_cast<float>({float(m.inv_step)!r}) : 0.0f;"
                )
            lines.append("      }")
            lines.append("    } else {")
            lines.append("      #pragma unroll")
            lines.append(
                f"      for (int l = 0; l < {n_l}; ++l) {{ R_l[l] = 0.0f; {'dR_l[l] = 0.0f;' if want_deriv else ''} }}"
            )
            lines.append("    }")
        else:
            lines.append(
                f"    const double* sp_base = reinterpret_cast<const double*>(static_arena + {coeffs_static_off}ULL) + (sp_i * {n_l * n_c}LL + tid) * 4LL;"
            )
            lines.append("    if (tid < kC) {")
            lines.append("      #pragma unroll")
            lines.append(f"      for (int l = 0; l < {n_l}; ++l) {{")
            lines.append(f"        const double* p = sp_base + (l * {n_c}) * 4LL;")
            lines.append(
                "        R_l[l] = fma(sp_dt, fma(sp_dt, fma(sp_dt, p[3], p[2]), p[1]), p[0]);"
            )
            if want_deriv:
                lines.append(
                    f"        dR_l[l] = sp_in ? fma(sp_dt, fma(3.0 * p[3], sp_dt, 2.0 * p[2]), p[1]) * {float(m.inv_step):.17g} : 0.0;"
                )
            lines.append("      }")
            lines.append("    } else {")
            lines.append("      #pragma unroll")
            lines.append(
                f"      for (int l = 0; l < {n_l}; ++l) {{ R_l[l] = 0.0; {'dR_l[l] = 0.0;' if want_deriv else ''} }}"
            )
            lines.append("    }")
        return "\n".join(lines)

    h_param = (
        f", const {ty}* __restrict__ d_H_tab, const int64_t* __restrict__ d_H_idx, int64_t h_rows"
        if has_h
        else ""
    )
    h_load = (
        f"""    const int64_t hi = d_H_idx[e];
    const {ty} hv = (tid < kC && hi >= 0 && hi < h_rows) ? __ldg(d_H_tab + hi * kC + tid) : static_cast<{ty}>(0);"""
        if has_h
        else f"    const {ty} hv = static_cast<{ty}>(1);"
    )

    # Unrolled forward accumulation per m
    fwd_accum_lines = []
    for m_i, l_i in enumerate(m.l_map):
        if has_h:
            fwd_accum_lines.append(
                f"      acc[{m_i}] += (R_l[{l_i}] * hv) * smem_b[{m_i}];"
            )
        else:
            fwd_accum_lines.append(f"      acc[{m_i}] += R_l[{l_i}] * smem_b[{m_i}];")
    fwd_accum_str = "\n".join(fwd_accum_lines)

    # Unrolled backward dot_l[l] = sum_{m: l_map[m] == l} dacc[m] * smem_b[m]
    bwd_dot_lines = []
    for l_i in range(n_l):
        terms = [f"dacc[{m_i}] * smem_b[{m_i}]" for m_i in l_groups[l_i]]
        expr = " + ".join(terms) if terms else f"static_cast<{ty}>(0)"
        bwd_dot_lines.append(f"      const {ty} dot_l_{l_i} = {expr};")
    bwd_dot_str = "\n".join(bwd_dot_lines)

    dx_terms = " + ".join(f"dot_l_{l_i} * dR_l[{l_i}]" for l_i in range(n_l))
    dh_terms = " + ".join(f"dot_l_{l_i} * R_l[{l_i}]" for l_i in range(n_l))

    db_compute_lines = []
    for m_i, l_i in enumerate(m.l_map):
        if has_h:
            db_compute_lines.append(
                f"      {ty} db_v_{m_i} = (tid < kC) ? (dacc[{m_i}] * (R_l[{l_i}] * hv)) : static_cast<{ty}>(0);"
            )
        else:
            db_compute_lines.append(
                f"      {ty} db_v_{m_i} = (tid < kC) ? (dacc[{m_i}] * R_l[{l_i}]) : static_cast<{ty}>(0);"
            )
    db_compute_str = "\n".join(db_compute_lines)

    # Warp + block reduction for dx and db[0..M-1]
    red_lines = []
    if has_dx:
        red_lines.append(
            f"      {ty} dx_v = (tid < kC) ? (({dx_terms}) * hv) : static_cast<{ty}>(0);"
        )
        red_lines.append(
            "      #pragma unroll\n      for (int off = 16; off > 0; off >>= 1) dx_v += __shfl_down_sync(0xffffffffu, dx_v, off);"
        )
    if has_db:
        red_lines.append(db_compute_str)
        for m_i in range(n_m):
            red_lines.append(
                f"      #pragma unroll\n      for (int off = 16; off > 0; off >>= 1) db_v_{m_i} += __shfl_down_sync(0xffffffffu, db_v_{m_i}, off);"
            )
    if n_warps == 1:
        red_lines.append("      if (tid == 0) {")
        if has_dx:
            red_lines.append("        d_dx[e] = dx_v;")
        if has_db:
            for m_i in range(n_m):
                red_lines.append(f"        d_dB[e * kM + {m_i}] = db_v_{m_i};")
        red_lines.append("      }")
    else:
        n_slots = (1 if has_dx else 0) + (n_m if has_db else 0)
        red_lines.append("      if ((tid & 31) == 0) {")
        red_lines.append("        const int wid = tid >> 5;")
        slot_k = 0
        if has_dx:
            red_lines.append(f"        smem_red[wid * {n_slots} + {slot_k}] = dx_v;")
            slot_k += 1
        if has_db:
            for m_i in range(n_m):
                red_lines.append(
                    f"        smem_red[wid * {n_slots} + {slot_k + m_i}] = db_v_{m_i};"
                )
        red_lines.append("      }")
        red_lines.append("      __syncthreads();")
        red_lines.append(f"      if (tid < {n_slots}) {{")
        red_lines.append(f"        {ty} s_tot = static_cast<{ty}>(0);")
        red_lines.append("        #pragma unroll")
        red_lines.append(
            f"        for (int w = 0; w < {n_warps}; ++w) s_tot += smem_red[w * {n_slots} + tid];"
        )
        if has_dx and has_db:
            red_lines.append("        if (tid == 0) d_dx[e] = s_tot;")
            red_lines.append("        else d_dB[e * kM + (tid - 1)] = s_tot;")
        elif has_dx:
            red_lines.append("        d_dx[e] = s_tot;")
        elif has_db:
            red_lines.append("        d_dB[e * kM + tid] = s_tot;")
        red_lines.append("      }")
    red_str = "\n".join(red_lines)

    dh_store = (
        f"""      if (tid < kC && hi >= 0 && hi < h_rows) {{
        const {ty} dh_v = {dh_terms};
        atomicAdd(d_dH_tab + hi * kC + tid, dh_v);
      }}"""
        if has_dh
        else ""
    )

    bwd_out_params = ""
    if has_dx:
        bwd_out_params += f", {ty}* __restrict__ d_dx"
    if has_db:
        bwd_out_params += f", {ty}* __restrict__ d_dB"
    if has_dh:
        bwd_out_params += f", {ty}* __restrict__ d_dH_tab"

    n_slots_red = max(1, (1 if has_dx else 0) + (n_m if has_db else 0))

    def _dacc_load_block(node_expr: str) -> str:
        if m.dacc_layout == "transposed":
            return (
                f"    const {ty}* in_i = d_dAcc + ({node_expr}) * (static_cast<int64_t>(kC) * kM) + tid * kM;\n"
                f"    #pragma unroll\n"
                f"    for (int m = 0; m < kM; ++m) dacc[m] = __ldg(in_i + m);"
            )
        if m.dacc_layout == "broadcast_m":
            return (
                f"    const {ty} dacc_v = __ldg(d_dAcc + ({node_expr}) * kC + tid);\n"
                f"    #pragma unroll\n"
                f"    for (int m = 0; m < kM; ++m) dacc[m] = dacc_v;"
            )
        return (
            f"    const {ty}* in_i = d_dAcc + ({node_expr}) * (static_cast<int64_t>(kM) * kC) + tid;\n"
            f"    #pragma unroll\n"
            f"    for (int m = 0; m < kM; ++m) dacc[m] = __ldg(in_i + m * kC);"
        )

    dacc_load_csr = _dacc_load_block("i")
    dacc_load_edge = _dacc_load_block("dst")

    return f"""
__global__ void __launch_bounds__({nt}) {prefix}bss_{mid}_fwd_csr(
    int64_t n_nodes,
    int split,
    const int32_t* __restrict__ d_row_ptr,
    const uint8_t* __restrict__ static_arena,
    const {ty}* __restrict__ d_x,
    const {ty}* __restrict__ d_B{h_param},
    {ty}* __restrict__ d_Acc) {{
  constexpr int kM = {n_m};
  constexpr int kC = {n_c};
  const int64_t bid = static_cast<int64_t>(blockIdx.x);
  const int64_t i = bid / split;
  const int s = static_cast<int>(bid % split);
  if (i >= n_nodes) return;
  const int tid = threadIdx.x;
  const int32_t beg = d_row_ptr[i];
  const int32_t end = d_row_ptr[i + 1];
  {ty} acc[kM];
  #pragma unroll
  for (int m = 0; m < kM; ++m) acc[m] = static_cast<{ty}>(0);
  __shared__ {ty} smem_b[kM];
  for (int32_t e = beg + s; e < end; e += split) {{
    if (tid < kM) smem_b[tid] = __ldg(d_B + static_cast<int64_t>(e) * kM + tid);
    __syncthreads();
    const {ty} xv = __ldg(d_x + e);
{_spline_eval_block(False)}
{h_load}
    if (tid < kC) {{
{fwd_accum_str}
    }}
    __syncthreads();
  }}
  if (tid < kC) {{
    {ty}* out_i = d_Acc + i * (static_cast<int64_t>(kM) * kC) + tid;
    if (split == 1) {{
      #pragma unroll
      for (int m = 0; m < kM; ++m) out_i[m * kC] = acc[m];
    }} else {{
      #pragma unroll
      for (int m = 0; m < kM; ++m) atomicAdd(out_i + m * kC, acc[m]);
    }}
  }}
}}

__global__ void __launch_bounds__({nt}) {prefix}bss_{mid}_fwd_edge(
    int64_t n_nodes,
    int64_t n_edges,
    const int64_t* __restrict__ d_dst_idx,
    const uint8_t* __restrict__ static_arena,
    const {ty}* __restrict__ d_x,
    const {ty}* __restrict__ d_B{h_param},
    {ty}* __restrict__ d_Acc) {{
  constexpr int kM = {n_m};
  constexpr int kC = {n_c};
  const int64_t e = static_cast<int64_t>(blockIdx.x);
  if (e >= n_edges) return;
  const int tid = threadIdx.x;
  const int64_t dst = d_dst_idx[e];
  if (dst < 0 || dst >= n_nodes) return;
  __shared__ {ty} smem_b[kM];
  if (tid < kM) smem_b[tid] = __ldg(d_B + e * kM + tid);
  __syncthreads();
  const {ty} xv = __ldg(d_x + e);
{_spline_eval_block(False)}
{h_load}
  if (tid < kC) {{
    {ty}* out_i = d_Acc + dst * (static_cast<int64_t>(kM) * kC) + tid;
    const int l_map[kM] = {{{l_map_init}}};
    #pragma unroll
    for (int m = 0; m < kM; ++m) {{
      atomicAdd(out_i + m * kC, (R_l[l_map[m]] * hv) * smem_b[m]);
    }}
  }}
}}

__global__ void __launch_bounds__({nt}) {prefix}bss_{mid}_bwd_csr(
    int64_t n_nodes,
    int split,
    const int32_t* __restrict__ d_row_ptr,
    const uint8_t* __restrict__ static_arena,
    const {ty}* __restrict__ d_dAcc,
    const {ty}* __restrict__ d_x,
    const {ty}* __restrict__ d_B{h_param}{bwd_out_params}) {{
  constexpr int kM = {n_m};
  constexpr int kC = {n_c};
  const int64_t bid = static_cast<int64_t>(blockIdx.x);
  const int64_t i = bid / split;
  const int s = static_cast<int>(bid % split);
  if (i >= n_nodes) return;
  const int tid = threadIdx.x;
  const int32_t beg = d_row_ptr[i];
  const int32_t end = d_row_ptr[i + 1];
  {ty} dacc[kM];
  if (tid < kC) {{
{dacc_load_csr}
  }} else {{
    #pragma unroll
    for (int m = 0; m < kM; ++m) dacc[m] = static_cast<{ty}>(0);
  }}
  __shared__ {ty} smem_b[kM];
  __shared__ {ty} smem_red[{n_warps * n_slots_red}];
  for (int32_t e = beg + s; e < end; e += split) {{
    if (tid < kM) smem_b[tid] = __ldg(d_B + static_cast<int64_t>(e) * kM + tid);
    __syncthreads();
    const {ty} xv = __ldg(d_x + e);
{_spline_eval_block(True)}
{h_load}
{bwd_dot_str}
{dh_store}
{red_str}
    __syncthreads();
  }}
}}

__global__ void __launch_bounds__({nt}) {prefix}bss_{mid}_bwd_edge(
    int64_t n_nodes,
    int64_t n_edges,
    const int64_t* __restrict__ d_dst_idx,
    const uint8_t* __restrict__ static_arena,
    const {ty}* __restrict__ d_dAcc,
    const {ty}* __restrict__ d_x,
    const {ty}* __restrict__ d_B{h_param}{bwd_out_params}) {{
  constexpr int kM = {n_m};
  constexpr int kC = {n_c};
  const int64_t e = static_cast<int64_t>(blockIdx.x);
  if (e >= n_edges) return;
  const int tid = threadIdx.x;
  const int64_t dst = d_dst_idx[e];
  const bool valid_dst = (dst >= 0 && dst < n_nodes);
  {ty} dacc[kM];
  if (tid < kC && valid_dst) {{
{dacc_load_edge}
  }} else {{
    #pragma unroll
    for (int m = 0; m < kM; ++m) dacc[m] = static_cast<{ty}>(0);
  }}
  __shared__ {ty} smem_b[kM];
  __shared__ {ty} smem_red[{n_warps * n_slots_red}];
  if (tid < kM) smem_b[tid] = __ldg(d_B + e * kM + tid);
  __syncthreads();
  const {ty} xv = __ldg(d_x + e);
{_spline_eval_block(True)}
{h_load}
{bwd_dot_str}
{dh_store}
{red_str}
}}
"""


def emit_bilinear_spline_scatter_fwd_call(
    m: BilinearSplineScatterMatch,
    *,
    prefix: str,
    sym_n_id: int,
    sym_e_id: int,
    x_dyn_slot: int,
    b_dyn_slot: int,
    dst_idx_dyn_slot: int,
    acc_dyn_slot: int,
    h_table_dyn_slot: int | None,
    h_table_static_off: int | None,
    h_idx_dyn_slot: int | None,
) -> str:
    """Emit host launch statement for the forward fused bilinear-spline scatter kernel."""
    mid = m.match_id
    ty = "float" if m.dtype == "float32" else "double"
    nt = ((m.n_c + 31) // 32) * 32
    has_h = m.h_table_step is not None
    if has_h:
        if h_table_dyn_slot is not None:
            h_ptr = f"reinterpret_cast<const {ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{h_table_dyn_slot}])"
            h_rows = f"ctx->sym_extents[{sym_n_id}]"
        else:
            assert h_table_static_off is not None
            h_ptr = f"reinterpret_cast<const {ty}*>(ctx->static_arena + {h_table_static_off}ULL)"
            h_rows = f"{m.h_table_static_rows}LL"
        assert h_idx_dyn_slot is not None
        h_idx_ptr = f"reinterpret_cast<const int64_t*>(ctx->dynamic_arena + ctx->dyn_offsets[{h_idx_dyn_slot}])"
        h_args = f", {h_ptr}, {h_idx_ptr}, {h_rows}"
    else:
        h_args = ""

    csr_cond = (
        "ctx->csr.d_row_ptr != nullptr && ctx->csr.n_nodes == n_n && ctx->csr.n_edges == n_e"
        if m.dst_idx_is_csr_input
        else "false"
    )
    return f"""  {{
    const int64_t n_n = ctx->sym_extents[{sym_n_id}];
    const int64_t n_e = ctx->sym_extents[{sym_e_id}];
    {ty}* p_acc = reinterpret_cast<{ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{acc_dyn_slot}]);
    const {ty}* p_x = reinterpret_cast<const {ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{x_dyn_slot}]);
    const {ty}* p_B = reinterpret_cast<const {ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{b_dyn_slot}]);
    if (n_n > 0) {{
      if ({csr_cond}) {{
        const int split = (n_n < 512LL && n_e > 0) ? 4 : 1;
        if (split > 1 || n_e == 0) {{
          cudaMemsetAsync(p_acc, 0, static_cast<size_t>(n_n) * {m.n_m * m.n_c}ULL * sizeof({ty}), stream);
        }}
        if (n_e > 0) {{
          {prefix}bss_{mid}_fwd_csr<<<static_cast<int>(n_n * split), {nt}, 0, stream>>>(
              n_n, split, ctx->csr.d_row_ptr, ctx->static_arena, p_x, p_B{h_args}, p_acc);
        }}
      }} else {{
        cudaMemsetAsync(p_acc, 0, static_cast<size_t>(n_n) * {m.n_m * m.n_c}ULL * sizeof({ty}), stream);
        if (n_e > 0) {{
          const int64_t* p_dst = reinterpret_cast<const int64_t*>(ctx->dynamic_arena + ctx->dyn_offsets[{dst_idx_dyn_slot}]);
          {prefix}bss_{mid}_fwd_edge<<<static_cast<int>(n_e), {nt}, 0, stream>>>(
              n_n, n_e, p_dst, ctx->static_arena, p_x, p_B{h_args}, p_acc);
        }}
      }}
    }}
  }}"""


def emit_bilinear_spline_scatter_bwd_call(
    m: BilinearSplineScatterMatch,
    *,
    prefix: str,
    sym_n_id: int,
    sym_e_id: int,
    dacc_dyn_slot: int,
    x_dyn_slot: int,
    b_dyn_slot: int,
    dst_idx_dyn_slot: int,
    h_table_dyn_slot: int | None,
    h_table_static_off: int | None,
    h_idx_dyn_slot: int | None,
    dx_dyn_slot: int | None,
    db_dyn_slot: int | None,
    dh_table_dyn_slot: int | None,
) -> str:
    """Emit host launch statement for the backward fused bilinear-spline scatter kernel."""
    mid = m.match_id
    ty = "float" if m.dtype == "float32" else "double"
    nt = ((m.n_c + 31) // 32) * 32
    has_h = m.h_table_step is not None
    if has_h:
        if h_table_dyn_slot is not None:
            h_ptr = f"reinterpret_cast<const {ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{h_table_dyn_slot}])"
            h_rows = f"ctx->sym_extents[{sym_n_id}]"
        else:
            assert h_table_static_off is not None
            h_ptr = f"reinterpret_cast<const {ty}*>(ctx->static_arena + {h_table_static_off}ULL)"
            h_rows = f"{m.h_table_static_rows}LL"
        assert h_idx_dyn_slot is not None
        h_idx_ptr = f"reinterpret_cast<const int64_t*>(ctx->dynamic_arena + ctx->dyn_offsets[{h_idx_dyn_slot}])"
        h_args = f", {h_ptr}, {h_idx_ptr}, {h_rows}"
    else:
        h_args = ""

    out_args = ""
    dh_memset = ""
    if dx_dyn_slot is not None:
        out_args += f", reinterpret_cast<{ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dx_dyn_slot}])"
    if db_dyn_slot is not None:
        out_args += f", reinterpret_cast<{ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{db_dyn_slot}])"
    if dh_table_dyn_slot is not None:
        out_args += f", reinterpret_cast<{ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dh_table_dyn_slot}])"
        dh_memset = f"""    if (n_n > 0) {{
      cudaMemsetAsync(
          reinterpret_cast<{ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dh_table_dyn_slot}]),
          0, static_cast<size_t>(n_n) * {m.n_c}ULL * sizeof({ty}), stream);
    }}"""

    csr_cond = (
        "ctx->csr.d_row_ptr != nullptr && ctx->csr.n_nodes == n_n && ctx->csr.n_edges == n_e"
        if m.dst_idx_is_csr_input
        else "false"
    )
    return f"""  {{
    const int64_t n_n = ctx->sym_extents[{sym_n_id}];
    const int64_t n_e = ctx->sym_extents[{sym_e_id}];
{dh_memset}
    if (n_n > 0 && n_e > 0) {{
      const {ty}* p_dAcc = reinterpret_cast<const {ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dacc_dyn_slot}]);
      const {ty}* p_x = reinterpret_cast<const {ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{x_dyn_slot}]);
      const {ty}* p_B = reinterpret_cast<const {ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{b_dyn_slot}]);
      if ({csr_cond}) {{
        const int split = (n_n < 512LL) ? 4 : 1;
        {prefix}bss_{mid}_bwd_csr<<<static_cast<int>(n_n * split), {nt}, 0, stream>>>(
            n_n, split, ctx->csr.d_row_ptr, ctx->static_arena, p_dAcc, p_x, p_B{h_args}{out_args});
      }} else {{
        const int64_t* p_dst = reinterpret_cast<const int64_t*>(ctx->dynamic_arena + ctx->dyn_offsets[{dst_idx_dyn_slot}]);
        {prefix}bss_{mid}_bwd_edge<<<static_cast<int>(n_e), {nt}, 0, stream>>>(
            n_n, n_e, p_dst, ctx->static_arena, p_dAcc, p_x, p_B{h_args}{out_args});
      }}
    }}
  }}"""
