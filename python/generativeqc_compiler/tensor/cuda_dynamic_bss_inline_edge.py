"""Zero-edge-HBM inline-edge fusion for generic ``BilinearSplineScatter`` (BSS) regions.

When a single-hop MLIP (such as GPUMD NEP4/NEP89, classic DeePMD SeA, or any
custom Array-API descriptor potential) has a single ``BilinearSplineScatter``
region whose forward inputs ``(x[e], B[e, M])`` and backward consumer
``(dx[e], dB[e, M]) -> edge_grad[e, 3]`` consist exclusively of pure per-edge
scalar TensorIR operations over ``(edge_vec, dst_type_e, src_type_e)``, this
pass absorbs the *entire* ``E``-axis forward and backward subgraph directly
into two sub-warp edge-batched CSR kernels:

1. ``bss_0_inline_fwd_csr``: loads ``d_x4[i]`` and coalesced ``d_col_idx[e]``
   / ``d_x4[j]``, evaluates ``(x, B[0..M-1])`` in registers across ``kSubW``
   parallel edges, performs L2-cached coalesced ``float4`` cubic-spline loads,
   and accumulates ``Acc[i, M, C]`` directly in registers with zero ``E``-axis
   HBM buffers.
2. ``bss_0_inline_bwd_csr``: loads ``dAcc[i, M, C]`` once into registers,
   computes ``(dx, dB[0..M-1])`` via sub-warp shuffle reductions, runs the
   inlined TensorIR reverse-mode AD ``edge_bwd`` across ``kSubW`` parallel
   edges, and scatters forces ``F_i / F_j`` and virial directly into
   ``ctx->csr.d_f_f32`` / ``ctx->csr.d_virial6``.

Because zero ``E``-axis dynamic slots remain, the host bridge activates
``csr_edge_fused = True`` (zero ``fill_generic_edges`` / ``scatter_edge_grad``,
topology reuse on ``ago > 0``, and persistent whole-step CUDA Graph replay).
In addition, compile-time inspection of the spline table automatically detects
per-degree cutoff radii (e.g., ``rc_angular = 5 Å < rc_radial = 6 Å`` in
NEP89) and zero-padded channels so radial-only edges skip angular basis and
backward derivative computation automatically without model-specific code.
"""

from __future__ import annotations

import struct
import typing
from dataclasses import dataclass
from fractions import Fraction
from math import prod

import numpy as np

from .cpu_resident_dynamic_emit import SymDim

if typing.TYPE_CHECKING:
    from .cuda_dynamic_bilinear_scatter import BilinearSplineScatterMatch

_PURE_EDGE_OPS = frozenset(
    (
        "input",
        "constant",
        "add",
        "multiply",
        "divide",
        "sqrt",
        "power",
        "tanh",
        "exp",
        "log",
        "sin",
        "cos",
        "abs",
        "clip",
        "maximum",
        "minimum",
        "where",
        "compare",
        "cast",
        "stop_gradient",
        "reshape",
        "broadcast",
        "transpose",
        "slice",
        "concat",
        "gather",
        "indexed_gather",
        "scatter_add",
        "reduce",
        "scaled_bilinear",
        "runtime_indexed_select",
    )
)


@dataclass(frozen=True)
class BssInlineEdgeMatch:
    """Zero-edge-HBM inline-edge fusion plan wrapping a single BSS region."""

    bss: BilinearSplineScatterMatch
    edge_vec_step: int
    dst_type_e_step: int | None
    src_type_e_step: int | None
    edge_grad_step: int
    fwd_edge_steps: tuple[int, ...]
    bwd_edge_steps: tuple[int, ...]
    all_absorbed_e_steps: frozenset[int]
    active_c_by_l: tuple[int, ...]
    r_cut_max: float
    r_cut_ang: float
    b0_is_one: bool
    x_is_r_plus_const: bool
    x_eps: float


def _uniform_val_to_float(val: typing.Any) -> float:
    if isinstance(val, tuple):
        if len(val) == 2 and isinstance(val[0], int) and isinstance(val[1], int):
            return float(Fraction(val[0], val[1]))
        if len(val) >= 1:
            return _uniform_val_to_float(val[0])
    return float(val)


def _f32_lit(val: float) -> str:
    if val == 0.0:
        return "0.0f"
    if val == 1.0:
        return "1.0f"
    if val == -1.0:
        return "-1.0f"
    f32 = struct.unpack("<f", struct.pack("<f", float(val)))[0]
    return f"({f32:.9e}f)"


def _tail_shape(sh: tuple[SymDim, ...]) -> tuple[int, ...]:
    """Return static trailing shape after axis 0 (``SymDim('E', 1)``)."""
    return tuple(int(d.factor) for d in sh[1:])


def _unravel(flat: int, shape: tuple[int, ...]) -> list[int]:
    coords = [0] * len(shape)
    rem = flat
    for ax in range(len(shape) - 1, -1, -1):
        dim = shape[ax]
        coords[ax] = rem % dim if dim > 0 else 0
        rem //= dim if dim > 0 else 1
    return coords


def _ravel(coords: typing.Sequence[int], shape: tuple[int, ...]) -> int:
    flat = 0
    for c, dim in zip(coords, shape, strict=True):
        flat = flat * dim + c
    return flat


def _is_e_step(sh: tuple[SymDim, ...]) -> bool:
    return any(d.sym == "E" for d in sh)


def _is_n_step(sh: tuple[SymDim, ...]) -> bool:
    return any(d.sym == "N" for d in sh)


def _is_static_step(sh: tuple[SymDim, ...]) -> bool:
    return all(d.sym is None for d in sh)


def _extract_static_array(
    plan: typing.Any,
    step_idx: int,
    weight_feeds: typing.Mapping[str, typing.Any],
) -> np.ndarray | None:
    node = plan.steps[step_idx].node
    if node.op == "constant":
        vals = node.attrs.get("values")
        if vals is None:
            return None
        arr = np.array([float(Fraction(*v)) for v in vals], dtype=np.float64)
        return arr.reshape(node.spec.shape)
    if node.op == "input":
        name = node.attrs.get("name")
        if name in weight_feeds:
            return np.asarray(weight_feeds[name], dtype=np.float64)
    return None


def _analyze_x_and_spline_cutoffs(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    bss: BilinearSplineScatterMatch,
    *,
    edge_vec_step: int,
    dst_type_e_step: int | None,
    src_type_e_step: int | None,
    weight_feeds: typing.Mapping[str, typing.Any],
) -> tuple[tuple[int, ...], float, float, bool, float]:
    """Inspect spline weights and ``x_step`` to find active channels and per-degree cutoffs.

    Returns ``(active_c_by_l, r_cut_max, r_cut_ang, x_is_r_plus_const, x_eps)``.
    """
    n_l, n_c = bss.n_l, bss.n_c
    coeffs = _extract_static_array(plan, bss.coeffs_step, weight_feeds)
    active_c = [n_c] * n_l
    if coeffs is not None and coeffs.shape == (bss.n_intervals, n_l * n_c, 4):
        for l_i in range(n_l):
            c_blk = coeffs[:, l_i * n_c : (l_i + 1) * n_c, :]
            nz_c = [c for c in range(n_c) if bool(np.any(c_blk[:, c, :] != 0.0))]
            active_c[l_i] = (max(nz_c) + 1) if nz_c else 0

    # Check if x_step is strictly sqrt(sum(edge_vec^2) + eps) + sum(static_table[ti/tj]).
    x_is_r_plus_const = False
    x_eps = 1e-12
    offset_tables: list[np.ndarray] = []

    def _unwrap_scalar(s: int) -> int:
        while plan.steps[s].node.op in ("reshape", "broadcast"):
            if len(plan.steps[s].inputs) != 1:
                break
            s = plan.steps[s].inputs[0]
        return s

    def _match_r_expr(s: int) -> tuple[bool, float]:
        s = _unwrap_scalar(s)
        st = plan.steps[s]
        if st.node.op != "sqrt" or len(st.inputs) != 1:
            return False, 0.0
        arg = _unwrap_scalar(st.inputs[0])
        arg_st = plan.steps[arg]
        eps_val = 0.0
        r2_s = arg
        if arg_st.node.op == "add" and len(arg_st.inputs) == 2:
            c0, c1 = arg_st.node.attrs["coefficients"]
            if c0 == (1, 1) and c1 == (1, 1):
                a0, a1 = (
                    _unwrap_scalar(arg_st.inputs[0]),
                    _unwrap_scalar(arg_st.inputs[1]),
                )
                arr0 = _extract_static_array(plan, a0, weight_feeds)
                arr1 = _extract_static_array(plan, a1, weight_feeds)
                if arr0 is not None and arr0.size == 1:
                    eps_val = float(arr0.reshape(-1)[0])
                    r2_s = a1
                elif arr1 is not None and arr1.size == 1:
                    eps_val = float(arr1.reshape(-1)[0])
                    r2_s = a0
        if eps_val < 0.0:
            return False, 0.0
        r2_st = plan.steps[r2_s]
        if r2_st.node.op != "reduce" or len(r2_st.inputs) != 1:
            return False, 0.0
        mul_s = _unwrap_scalar(r2_st.inputs[0])
        mul_st = plan.steps[mul_s]
        if (
            mul_st.node.op == "multiply"
            and len(mul_st.inputs) == 2
            and _unwrap_scalar(mul_st.inputs[0]) == edge_vec_step
            and _unwrap_scalar(mul_st.inputs[1]) == edge_vec_step
        ):
            return True, eps_val
        return False, 0.0

    # Flatten additive terms of x_step.
    add_terms: list[int] = []
    stack_x = [bss.x_step]
    add_ok = True
    while stack_x:
        cur = _unwrap_scalar(stack_x.pop())
        st = plan.steps[cur]
        if st.node.op == "add":
            if not all(cf == (1, 1) for cf in st.node.attrs["coefficients"]):
                add_ok = False
                break
            stack_x.extend(st.inputs)
        else:
            add_terms.append(cur)

    if add_ok and add_terms:
        r_matches = 0
        other_ok = True
        for term in add_terms:
            ok_r, eps_v = _match_r_expr(term)
            if ok_r:
                r_matches += 1
                x_eps = eps_v
                continue
            st_t = plan.steps[term]
            if (
                st_t.node.op == "runtime_indexed_select"
                and tuple(st_t.node.attrs.get("axes", ())) == (0,)
                and len(st_t.inputs) == 2
                and st_t.inputs[1] in (dst_type_e_step, src_type_e_step)
            ):
                tab = _extract_static_array(plan, st_t.inputs[0], weight_feeds)
                if tab is not None and tab.ndim == 1:
                    offset_tables.append(tab)
                    continue
            other_ok = False
            break
        if r_matches == 1 and other_ok:
            x_is_r_plus_const = True

    # Default cutoffs: huge unless proven tighter from the spline table.
    r_cut_max = 1e6
    r_cut_ang = 1e6
    if (
        x_is_r_plus_const
        and coeffs is not None
        and coeffs.shape == (bss.n_intervals, n_l * n_c, 4)
    ):
        base_vals: list[float] = [0.0]
        for tab in offset_tables:
            base_vals = [b + float(v) for b in base_vals for v in tab]
        base_indices = sorted(
            {round((bv - bss.lower) * bss.inv_step) for bv in base_vals}
        )
        if base_indices and base_indices[0] >= 0:
            max_local_l = [-1] * n_l
            unbounded_l = [False] * n_l
            for k_bi, bi in enumerate(base_indices):
                hi = (
                    base_indices[k_bi + 1]
                    if k_bi + 1 < len(base_indices)
                    else bss.n_intervals
                )
                hi = min(bss.n_intervals, hi)
                if hi <= bi:
                    unbounded_l = [True] * n_l
                    break
                for l_i in range(n_l):
                    blk = coeffs[bi:hi, l_i * n_c : (l_i + 1) * n_c, :]
                    # Verify right-boundary clamped value eval_cubic(coeffs[-1], dt=1.0) vanishes.
                    end_vals = blk[-1].sum(axis=-1)
                    if bool(np.any(end_vals != 0.0)):
                        unbounded_l[l_i] = True
                        continue
                    nz_rows = np.flatnonzero(np.any(blk != 0.0, axis=(1, 2)))
                    if nz_rows.size > 0:
                        max_local_l[l_i] = max(max_local_l[l_i], int(nz_rows[-1]))
            step_h = 1.0 / bss.inv_step
            # Add +1 spline interval safety margin so boundary derivatives are exact.
            cut_l = [
                1e6
                if unbounded_l[l_i]
                else (
                    ((max_local_l[l_i] + 2) * step_h) if max_local_l[l_i] >= 0 else 0.0
                )
                for l_i in range(n_l)
            ]
            if max(cut_l) > 0.0:
                r_cut_max = max(cut_l)
                r_cut_ang = max(cut_l[1:]) if n_l > 1 else r_cut_max

    return (
        tuple(active_c),
        float(r_cut_max),
        float(r_cut_ang),
        x_is_r_plus_const,
        float(x_eps),
    )


def match_bss_inline_edge_csr(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    bss: BilinearSplineScatterMatch,
    *,
    weight_feeds: typing.Mapping[str, typing.Any],
    uniform_constants: typing.Mapping[int, typing.Any],
    static_offsets: typing.Mapping[int, int],
) -> BssInlineEdgeMatch | None:
    """Check whether a single BSS region can absorb the entire ``E``-axis graph."""
    if (
        bss.dtype != "float32"
        or bss.h_table_step is not None
        or not bss.dst_idx_is_csr_input
        or bss.dx_step is None
        or bss.db_step is None
    ):
        return None

    # Locate E-axis inputs and verify no unexpected E-axis inputs exist.
    edge_vec_step: int | None = None
    dst_type_e_step: int | None = None
    src_type_e_step: int | None = None
    allowed_e_inputs: set[int] = {bss.dst_idx_step}
    for inp_i in plan.inputs:
        if not _is_e_step(sym_shapes[inp_i]):
            continue
        name = plan.steps[inp_i].node.attrs.get("name")
        if name == "edge_vec":
            if (
                sym_shapes[inp_i] != (SymDim("E", 1), SymDim(None, 3))
                or plan.steps[inp_i].node.spec.dtype != "float32"
            ):
                return None
            edge_vec_step = inp_i
            allowed_e_inputs.add(inp_i)
        elif name == "dst_type_e":
            if (
                sym_shapes[inp_i] != (SymDim("E", 1),)
                or plan.steps[inp_i].node.spec.dtype != "int64"
            ):
                return None
            dst_type_e_step = inp_i
            allowed_e_inputs.add(inp_i)
        elif name == "src_type_e":
            if (
                sym_shapes[inp_i] != (SymDim("E", 1),)
                or plan.steps[inp_i].node.spec.dtype != "int64"
            ):
                return None
            src_type_e_step = inp_i
            allowed_e_inputs.add(inp_i)
        elif name == "dst_idx":
            if inp_i != bss.dst_idx_step:
                return None
        else:
            return None

    if edge_vec_step is None:
        return None

    # Locate the unique E-axis output: edge_grad of shape (E, 3) float32.
    edge_grad_step: int | None = None
    for out_name, step_idx in plan.outputs:
        if _is_e_step(sym_shapes[step_idx]):
            if (
                out_name != "edge_grad"
                or sym_shapes[step_idx] != (SymDim("E", 1), SymDim(None, 3))
                or plan.steps[step_idx].node.spec.dtype != "float32"
            ):
                return None
            edge_grad_step = step_idx
    if edge_grad_step is None:
        return None

    # Build consumer map.
    consumers: list[set[int]] = [set() for _ in range(len(plan.steps))]
    for idx, st in enumerate(plan.steps):
        for ch in st.inputs:
            consumers[ch].add(idx)

    # Validate every E-axis step outside the BSS internal core.
    bss_core = set(bss.absorbed_steps) | {bss.dx_step, bss.db_step}

    def _validate_edge_step(s: int) -> bool:
        sh = sym_shapes[s]
        if not sh or sh[0] != SymDim("E", 1) or any(d.sym is not None for d in sh[1:]):
            return False
        if prod(int(d.factor) for d in sh[1:]) > 32:
            return False
        st = plan.steps[s]
        op = st.node.op
        if op not in _PURE_EDGE_OPS:
            return False
        if st.node.spec.dtype != "float32":
            return False
        if op == "runtime_indexed_select":
            if tuple(st.node.attrs.get("axes", ())) != (0,) or len(st.inputs) != 2:
                return False
            tab_s, idx_s = st.inputs
            if not _is_static_step(sym_shapes[tab_s]):
                return False
            if tab_s not in static_offsets and tab_s not in uniform_constants:
                return False
            if idx_s not in (dst_type_e_step, src_type_e_step):
                return False
        if op == "reduce" and 0 in st.node.attrs.get("axes", ()):
            return False
        if (
            op in ("concat", "gather", "indexed_gather", "scatter_add")
            and int(st.node.attrs.get("axis", -1)) == 0
        ):
            return False
        if op == "transpose" and int(st.node.attrs["axes"][0]) != 0:
            return False
        return not (
            op == "slice"
            and st.node.attrs["ranges"][0]
            != (
                0,
                st.inputs and plan.steps[st.inputs[0]].node.spec.shape[0],
            )
        )

    # Walk forward edge subgraph from {bss.x_step, bss.b_step}.
    fwd_set: set[int] = set()
    stack = [bss.x_step, bss.b_step]
    while stack:
        cur = stack.pop()
        if (
            cur in fwd_set
            or cur in allowed_e_inputs
            or _is_static_step(sym_shapes[cur])
        ):
            continue
        if not _validate_edge_step(cur):
            return None
        fwd_set.add(cur)
        for ch in plan.steps[cur].inputs:
            if _is_n_step(sym_shapes[ch]):
                return None
            stack.append(ch)

    # Walk backward edge subgraph from edge_grad_step (stopping at dx_step, db_step, inputs, statics).
    bwd_set: set[int] = set()
    stack = [edge_grad_step]
    bwd_stops = allowed_e_inputs | {bss.dx_step, bss.db_step}
    while stack:
        cur = stack.pop()
        if cur in bwd_set or cur in bwd_stops or _is_static_step(sym_shapes[cur]):
            continue
        if not _validate_edge_step(cur):
            return None
        bwd_set.add(cur)
        for ch in plan.steps[cur].inputs:
            if _is_n_step(sym_shapes[ch]):
                return None
            stack.append(ch)

    # Global E-axis closure: EVERY non-virtual E-axis step in plan must belong to
    # allowed_e_inputs | bss_core | fwd_set | bwd_set (and any remaining virtual
    # E-axis views such as broadcast(B) must only be consumed inside that set),
    # and ONLY bss.fwd_scatter_step (and edge_grad_step as output) may bridge out!
    all_e_accounted = allowed_e_inputs | bss_core | fwd_set | bwd_set
    # Fixed-point collect any virtual E-axis views consumed strictly inside the set.
    extra_virt_e: set[int] = set()
    changed = True
    while changed:
        changed = False
        for s, sh in enumerate(sym_shapes):
            if (
                _is_e_step(sh)
                and s not in all_e_accounted
                and s not in extra_virt_e
                and plan.steps[s].virtual
                and consumers[s].issubset(all_e_accounted | extra_virt_e)
            ):
                extra_virt_e.add(s)
                changed = True
    all_e_accounted |= extra_virt_e

    for s, sh in enumerate(sym_shapes):
        if not _is_e_step(sh):
            continue
        if s not in all_e_accounted:
            return None
        for c_s in consumers[s]:
            if c_s == bss.fwd_scatter_step:
                continue
            if c_s not in all_e_accounted:
                return None

    # Topological safety: edge_grad_step must come after bss.dacc_step.
    if bss.dacc_step >= edge_grad_step:
        return None

    # Check if B[0] is literally constant 1.0 (e.g. pow(..., 0) or 0*x + 1).
    b0_is_one = False
    try:
        _chk_stmts, exprs_chk = _emit_scalar_edge_subgraph(
            plan,
            sym_shapes,
            tuple(sorted(fwd_set)),
            edge_vec_step=edge_vec_step,
            dst_type_e_step=dst_type_e_step,
            src_type_e_step=src_type_e_step,
            extra_inputs={},
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            var_prefix="chk",
        )
        # Dry-run backward edge emission so any unsupported static/op fails closed here.
        _emit_scalar_edge_subgraph(
            plan,
            sym_shapes,
            tuple(sorted(bwd_set)),
            edge_vec_step=edge_vec_step,
            dst_type_e_step=dst_type_e_step,
            src_type_e_step=src_type_e_step,
            extra_inputs={
                bss.dx_step: ["g_x_in"],
                bss.db_step: [f"g_b_in[{k}]" for k in range(bss.n_m)],
            },
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            var_prefix="chkb",
        )
        b0_e = exprs_chk[bss.b_step][0]
        if b0_e == "1.0f":
            b0_is_one = True
        else:
            # Also detect constant-1 via TensorIR step definition (e.g. 0 * x + 1).
            b0_s = bss.b_step
            if plan.steps[b0_s].node.op == "concat" and plan.steps[b0_s].inputs:
                c0 = plan.steps[b0_s].inputs[0]
                while plan.steps[c0].node.op in ("reshape", "broadcast"):
                    c0 = plan.steps[c0].inputs[0]
                st0 = plan.steps[c0]
                if st0.node.op == "power" and st0.node.attrs.get("exponent") == (0, 1):
                    b0_is_one = True
                elif st0.node.op == "add" and len(st0.inputs) == 2:
                    # e.g. x * 0 + 1 (require +1 coefficient on the constant-1 operand)
                    add_coeffs = st0.node.attrs.get("coefficients", ())
                    arrs = [
                        _extract_static_array(plan, ch, weight_feeds)
                        for ch in st0.inputs
                    ]
                    for ch_i, arr in enumerate(arrs):
                        other = st0.inputs[1 - ch_i]
                        if (
                            len(add_coeffs) == 2
                            and add_coeffs[ch_i] == (1, 1)
                            and arr is not None
                            and np.all(arr == 1.0)
                            and other in uniform_constants
                            and _uniform_val_to_float(uniform_constants[other]) == 0.0
                        ):
                            b0_is_one = True
                elif (
                    c0 in uniform_constants
                    and _uniform_val_to_float(uniform_constants[c0]) == 1.0
                ):
                    b0_is_one = True
    except (KeyError, ValueError, TypeError, IndexError):
        return None

    active_c_by_l, r_cut_max, r_cut_ang, x_is_r_plus_const, x_eps = (
        _analyze_x_and_spline_cutoffs(
            plan,
            sym_shapes,
            bss,
            edge_vec_step=edge_vec_step,
            dst_type_e_step=dst_type_e_step,
            src_type_e_step=src_type_e_step,
            weight_feeds=weight_feeds,
        )
    )

    all_absorbed = frozenset(
        (fwd_set | bwd_set | bss_core | extra_virt_e) - allowed_e_inputs
    )
    return BssInlineEdgeMatch(
        bss=bss,
        edge_vec_step=edge_vec_step,
        dst_type_e_step=dst_type_e_step,
        src_type_e_step=src_type_e_step,
        edge_grad_step=edge_grad_step,
        fwd_edge_steps=tuple(sorted(fwd_set)),
        bwd_edge_steps=tuple(sorted(bwd_set)),
        all_absorbed_e_steps=all_absorbed,
        active_c_by_l=active_c_by_l,
        r_cut_max=r_cut_max,
        r_cut_ang=r_cut_ang,
        b0_is_one=b0_is_one,
        x_is_r_plus_const=x_is_r_plus_const,
        x_eps=x_eps,
    )


def _emit_scalar_edge_subgraph(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    steps_topo: tuple[int, ...],
    *,
    edge_vec_step: int,
    dst_type_e_step: int | None,
    src_type_e_step: int | None,
    extra_inputs: typing.Mapping[int, list[str]],
    uniform_constants: typing.Mapping[int, typing.Any],
    static_offsets: typing.Mapping[int, int],
    var_prefix: str,
) -> tuple[list[str], dict[int, list[str]]]:
    """Emit SSA FP32 scalar C++ statements for a pure per-edge TensorIR subgraph.

    View ops (``reshape``, ``broadcast``, ``transpose``, ``slice``, ``concat``,
    ``gather``, ``stop_gradient``) resolve purely at compile time with zero
    emitted statements or register copies.
    """
    stmts: list[str] = []
    exprs: dict[int, list[str]] = {
        edge_vec_step: ["dx", "dy", "dz"],
    }
    if dst_type_e_step is not None:
        exprs[dst_type_e_step] = ["ti"]
    if src_type_e_step is not None:
        exprs[src_type_e_step] = ["tj"]
    for k_s, v_exprs in extra_inputs.items():
        exprs[k_s] = list(v_exprs)

    def _get_exprs(s: int) -> list[str]:
        if s in exprs:
            return exprs[s]
        # Static constant / static input tensor.
        sh = sym_shapes[s]
        assert _is_static_step(sh), f"unexpected unresolved dynamic step {s}"
        size = int(prod(d.factor for d in sh))
        st = plan.steps[s]
        dt = st.node.spec.dtype
        if s in uniform_constants:
            val = uniform_constants[s]
            fv = _uniform_val_to_float(val)
            if dt == "int64":
                lit = f"{int(fv)}LL"
            elif dt == "bool":
                lit = "1" if fv != 0.0 else "0"
            else:
                lit = _f32_lit(fv)
            exprs[s] = [lit] * size
            return exprs[s]
        if st.node.op == "constant":
            vals = st.node.attrs.get("values", ())
            out_l: list[str] = []
            for v in vals:
                fv = float(Fraction(*v))
                out_l.append(f"{int(fv)}LL" if dt == "int64" else _f32_lit(fv))
            exprs[s] = out_l
            return out_l
        off = static_offsets[s]
        ctype = "int64_t" if dt == "int64" else "float"
        out_s = [
            f"__ldg(reinterpret_cast<const {ctype}*>(static_arena + {off}ULL) + {k})"
            for k in range(size)
        ]
        exprs[s] = out_s
        return out_s

    def _full_shape_1(s: int) -> tuple[int, ...]:
        sh = sym_shapes[s]
        if _is_e_step(sh):
            return (1, *_tail_shape(sh))
        return tuple(int(d.factor) for d in sh)

    for s in steps_topo:
        if s in exprs:
            continue
        st = plan.steps[s]
        node = st.node
        op = node.op
        a = node.attrs
        out_sh = _full_shape_1(s)
        out_w = int(prod(out_sh))
        dt = node.spec.dtype
        ctype = "int64_t" if dt == "int64" else ("bool" if dt == "bool" else "float")

        if op in ("reshape", "stop_gradient"):
            exprs[s] = list(_get_exprs(st.inputs[0]))
            continue

        if op == "broadcast":
            ch = st.inputs[0]
            ch_e = _get_exprs(ch)
            ch_sh = _full_shape_1(ch)
            b_axes = tuple(int(ax) for ax in a["axes"])
            res: list[str] = []
            for k in range(out_w):
                oc = _unravel(k, out_sh)
                if _is_e_step(sym_shapes[ch]):
                    cc = [oc[ax] for ax in b_axes]
                else:
                    cc = [oc[ax] for ax in b_axes]
                res.append(ch_e[_ravel(cc, ch_sh)])
            exprs[s] = res
            continue

        if op == "transpose":
            ch = st.inputs[0]
            ch_e = _get_exprs(ch)
            ch_sh = _full_shape_1(ch)
            perm = tuple(int(ax) for ax in a["axes"])
            inv = [0] * len(perm)
            for out_ax, src_ax in enumerate(perm):
                inv[src_ax] = out_ax
            res = []
            for k in range(out_w):
                oc = _unravel(k, out_sh)
                cc = [oc[inv[src_ax]] for src_ax in range(len(ch_sh))]
                res.append(ch_e[_ravel(cc, ch_sh)])
            exprs[s] = res
            continue

        if op == "slice":
            ch = st.inputs[0]
            ch_e = _get_exprs(ch)
            ch_sh = _full_shape_1(ch)
            ranges = a["ranges"]
            res = []
            for k in range(out_w):
                oc = _unravel(k, out_sh)
                cc = [oc[ax] + int(ranges[ax][0]) for ax in range(len(ch_sh))]
                res.append(ch_e[_ravel(cc, ch_sh)])
            exprs[s] = res
            continue

        if op == "concat":
            ax_c = int(a["axis"])
            ch_list = st.inputs
            ch_exprs = [_get_exprs(c) for c in ch_list]
            ch_shapes = [_full_shape_1(c) for c in ch_list]
            res = []
            for k in range(out_w):
                oc = _unravel(k, out_sh)
                pos = oc[ax_c]
                cursor = 0
                chosen = "0.0f"
                for ce, csh in zip(ch_exprs, ch_shapes, strict=True):
                    ext = csh[ax_c]
                    if pos < cursor + ext:
                        cc = list(oc)
                        cc[ax_c] = pos - cursor
                        chosen = ce[_ravel(cc, csh)]
                        break
                    cursor += ext
                res.append(chosen)
            exprs[s] = res
            continue

        if op in ("gather", "indexed_gather"):
            ch = st.inputs[0]
            ch_e = _get_exprs(ch)
            ch_sh = _full_shape_1(ch)
            ax_g = int(a["axis"])
            positions = tuple(int(p) for p in a["positions"])
            res = []
            for k in range(out_w):
                oc = _unravel(k, out_sh)
                cc = list(oc)
                cc[ax_g] = positions[oc[ax_g]] if positions else 0
                res.append(ch_e[_ravel(cc, ch_sh)])
            exprs[s] = res
            continue

        if op == "scatter_add":
            ch = st.inputs[0]
            ch_e = _get_exprs(ch)
            ch_sh = _full_shape_1(ch)
            ax_s = int(a["axis"])
            positions = tuple(int(p) for p in a["positions"])
            buckets: list[list[str]] = [[] for _ in range(out_w)]
            ch_w = int(prod(ch_sh))
            for ck in range(ch_w):
                cc = _unravel(ck, ch_sh)
                dst_p = positions[cc[ax_s]]
                oc = list(cc)
                oc[ax_s] = dst_p
                v_e = ch_e[ck]
                if v_e != "0.0f":
                    buckets[_ravel(oc, out_sh)].append(v_e)
            res = []
            for k, terms in enumerate(buckets):
                if not terms:
                    res.append("0.0f")
                elif len(terms) == 1:
                    res.append(terms[0])
                else:
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"const float {vn} = {' + '.join(terms)};")
                    res.append(vn)
            exprs[s] = res
            continue

        if op == "runtime_indexed_select":
            tab_s, idx_s = st.inputs
            idx_e = _get_exprs(idx_s)[0]
            if tab_s in uniform_constants:
                fv = _uniform_val_to_float(uniform_constants[tab_s])
                lit = _f32_lit(fv)
                exprs[s] = [lit] * out_w
                continue
            off = static_offsets[tab_s]
            res = []
            for k in range(out_w):
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(
                    f"const {ctype} {vn} = __ldg(reinterpret_cast<const {ctype}*>(static_arena + {off}ULL) + ({idx_e}) * {out_w}LL + {k}LL);"
                )
                res.append(vn)
            exprs[s] = res
            continue

        if op == "reduce":
            ch = st.inputs[0]
            ch_e = _get_exprs(ch)
            ch_sh = _full_shape_1(ch)
            red_axes = {int(ax) for ax in a["axes"]}
            buckets = [[] for _ in range(out_w)]
            ch_w = int(prod(ch_sh))
            for ck in range(ch_w):
                cc = _unravel(ck, ch_sh)
                oc = [cc[ax] for ax in range(len(ch_sh)) if ax not in red_axes]
                v_e = ch_e[ck]
                if v_e != "0.0f":
                    buckets[_ravel(oc, out_sh)].append(v_e)
            res = []
            for k, terms in enumerate(buckets):
                if not terms:
                    res.append("0.0f")
                elif len(terms) == 1:
                    res.append(terms[0])
                else:
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"const float {vn} = {' + '.join(terms)};")
                    res.append(vn)
            exprs[s] = res
            continue

        if op == "add":
            ch_exprs = [_get_exprs(c) for c in st.inputs]
            coeffs = a["coefficients"]
            res = []
            for k in range(out_w):
                terms_k: list[str] = []
                for ce, cf in zip(ch_exprs, coeffs, strict=True):
                    if cf == (0, 1) or ce[k] == "0.0f":
                        continue
                    if cf == (1, 1):
                        terms_k.append(f"({ce[k]})")
                    elif cf == (-1, 1):
                        terms_k.append(f"(-({ce[k]}))")
                    else:
                        terms_k.append(
                            f"({_f32_lit(float(Fraction(*cf)))} * ({ce[k]}))"
                        )
                if not terms_k:
                    res.append("0.0f")
                elif (
                    len(terms_k) == 1
                    and terms_k[0].startswith("(")
                    and not terms_k[0].startswith("(-")
                ):
                    res.append(terms_k[0][1:-1])
                else:
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"const float {vn} = {' + '.join(terms_k)};")
                    res.append(vn)
            exprs[s] = res
            continue

        if op == "multiply":
            e0, e1 = _get_exprs(st.inputs[0]), _get_exprs(st.inputs[1])
            res = []
            for k in range(out_w):
                a_k, b_k = e0[k], e1[k]
                if a_k == "0.0f" or b_k == "0.0f":
                    res.append("0.0f")
                elif a_k == "1.0f":
                    res.append(b_k)
                elif b_k == "1.0f":
                    res.append(a_k)
                else:
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"const float {vn} = ({a_k}) * ({b_k});")
                    res.append(vn)
            exprs[s] = res
            continue

        if op == "divide":
            e0, e1 = _get_exprs(st.inputs[0]), _get_exprs(st.inputs[1])
            in1_st = plan.steps[st.inputs[1]]
            sqrt_arg_e = None
            if (
                in1_st.node.op == "sqrt"
                and len(in1_st.inputs) == 1
                and (
                    in1_st.inputs[0] in exprs
                    or in1_st.inputs[0] in uniform_constants
                    or in1_st.inputs[0] in static_offsets
                )
            ):
                sqrt_arg_e = _get_exprs(in1_st.inputs[0])
            res = []
            for k in range(out_w):
                if e0[k] == "0.0f":
                    res.append("0.0f")
                elif e0[k] == "1.0f" and sqrt_arg_e is not None:
                    # Fuse 1 / sqrt(x) -> (x > 0) ? rsqrtf(x) : 0 (matches gqc_safe_div at 0).
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(
                        f"const float {vn} = (({sqrt_arg_e[k]}) > 0.0f) ? rsqrtf({sqrt_arg_e[k]}) : 0.0f;"
                    )
                    res.append(vn)
                else:
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"const float {vn} = gqc_safe_div({e0[k]}, {e1[k]});")
                    res.append(vn)
            exprs[s] = res
            continue

        if op == "sqrt":
            e0 = _get_exprs(st.inputs[0])
            res = []
            for k in range(out_w):
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const float {vn} = sqrtf({e0[k]});")
                res.append(vn)
            exprs[s] = res
            continue

        if op == "power":
            e0 = _get_exprs(st.inputs[0])
            exp_val = float(Fraction(*a["exponent"]))
            res = []
            for k in range(out_w):
                if exp_val == 0.0:
                    res.append("1.0f")
                elif exp_val == 1.0:
                    res.append(e0[k])
                elif exp_val == 2.0:
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"const float {vn} = ({e0[k]}) * ({e0[k]});")
                    res.append(vn)
                elif exp_val == -1.0:
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"const float {vn} = gqc_safe_div(1.0f, {e0[k]});")
                    res.append(vn)
                elif exp_val == 0.5:
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"const float {vn} = sqrtf({e0[k]});")
                    res.append(vn)
                else:
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(
                        f"const float {vn} = powf({e0[k]}, {_f32_lit(exp_val)});"
                    )
                    res.append(vn)
            exprs[s] = res
            continue

        if op in ("tanh", "exp", "log", "sin", "cos", "abs"):
            fn_map = {
                "tanh": "tanhf",
                "exp": "expf",
                "log": "logf",
                "sin": "sinf",
                "cos": "cosf",
                "abs": "fabsf",
            }
            e0 = _get_exprs(st.inputs[0])
            res = []
            for k in range(out_w):
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const float {vn} = {fn_map[op]}({e0[k]});")
                res.append(vn)
            exprs[s] = res
            continue

        if op == "clip":
            e0 = _get_exprs(st.inputs[0])
            lo = _f32_lit(float(Fraction(*a["lower"])))
            hi = _f32_lit(float(Fraction(*a["upper"])))
            res = []
            for k in range(out_w):
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const float {vn} = fminf(fmaxf({e0[k]}, {lo}), {hi});")
                res.append(vn)
            exprs[s] = res
            continue

        if op in ("maximum", "minimum"):
            fn = "fmaxf" if op == "maximum" else "fminf"
            e0, e1 = _get_exprs(st.inputs[0]), _get_exprs(st.inputs[1])
            res = []
            for k in range(out_w):
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const float {vn} = {fn}({e0[k]}, {e1[k]});")
                res.append(vn)
            exprs[s] = res
            continue

        if op == "where":
            ec, e1, e2 = (
                _get_exprs(st.inputs[0]),
                _get_exprs(st.inputs[1]),
                _get_exprs(st.inputs[2]),
            )
            res = []
            for k in range(out_w):
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const {ctype} {vn} = ({ec[k]}) ? ({e1[k]}) : ({e2[k]});")
                res.append(vn)
            exprs[s] = res
            continue

        if op == "compare":
            e0, e1 = _get_exprs(st.inputs[0]), _get_exprs(st.inputs[1])
            cmp_map = {
                "eq": "==",
                "ne": "!=",
                "lt": "<",
                "le": "<=",
                "gt": ">",
                "ge": ">=",
            }
            sym_op = cmp_map[str(a["kind"])]
            res = []
            for k in range(out_w):
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const bool {vn} = (({e0[k]}) {sym_op} ({e1[k]}));")
                res.append(vn)
            exprs[s] = res
            continue

        if op == "cast":
            e0 = _get_exprs(st.inputs[0])
            res = []
            for k in range(out_w):
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const {ctype} {vn} = static_cast<{ctype}>({e0[k]});")
                res.append(vn)
            exprs[s] = res
            continue

        if op == "scaled_bilinear":
            ce = [_get_exprs(c) for c in st.inputs]
            res = []
            for k in range(out_w):
                vn = f"{var_prefix}_{s}_{k}"
                args_k = ", ".join(c_l[k] for c_l in ce)
                stmts.append(f"const float {vn} = gqc_scaled_bilinear({args_k});")
                res.append(vn)
            exprs[s] = res
            continue

        raise ValueError(f"unsupported scalar inline-edge op: {op}")

    return stmts, exprs


def emit_bss_inline_edge_kernels(
    im: BssInlineEdgeMatch,
    *,
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    prefix: str,
    coeffs_static_off: int,
    uniform_constants: typing.Mapping[int, typing.Any],
    static_offsets: typing.Mapping[int, int],
    fwd_out_dyn_slot: int,
    bwd_in_dyn_slot: int,
) -> tuple[str, str, str]:
    """Emit zero-edge-HBM sub-warp edge-batched CSR forward/backward kernels and launches."""
    m = im.bss
    n_l, n_m, n_c = m.n_l, m.n_m, m.n_c

    # Choose sub-warp width so every lane holds <= 25..50 accumulators (high occupancy)
    # while eliminating idle lanes for compact channel widths (NEP89 C=6, Si C=11).
    if n_c <= 8:
        sub_w = 8
    elif n_c <= 16:
        sub_w = 16
    else:
        sub_w = 32
    c_iters = (n_c + sub_w - 1) // sub_w
    block_threads = 128 if (128 * n_m * 4 <= 32768) else 64
    sw_per_blk = block_threads // sub_w

    # Emit pure scalar edge_fwd(dx, dy, dz, ti, tj) -> (x_val, B[0..M-1])
    # and optional fast radial-only x_only(dx, dy, dz, ti, tj) -> x_val.
    fwd_stmts, fwd_exprs = _emit_scalar_edge_subgraph(
        plan,
        sym_shapes,
        im.fwd_edge_steps,
        edge_vec_step=im.edge_vec_step,
        dst_type_e_step=im.dst_type_e_step,
        src_type_e_step=im.src_type_e_step,
        extra_inputs={},
        uniform_constants=uniform_constants,
        static_offsets=static_offsets,
        var_prefix="ef",
    )
    x_expr_fwd = fwd_exprs[m.x_step][0]
    b_exprs_fwd = fwd_exprs[m.b_step]

    # Separate radial-only x_step subgraph for skipping angular harmonics when r >= r_cut_ang.
    x_only_set: set[int] = set()
    stk = [m.x_step]
    stops_x = {im.edge_vec_step, im.dst_type_e_step, im.src_type_e_step}
    while stk:
        cur = stk.pop()
        if cur in x_only_set or cur in stops_x or _is_static_step(sym_shapes[cur]):
            continue
        x_only_set.add(cur)
        stk.extend(plan.steps[cur].inputs)
    xonly_stmts, xonly_exprs = _emit_scalar_edge_subgraph(
        plan,
        sym_shapes,
        tuple(sorted(x_only_set)),
        edge_vec_step=im.edge_vec_step,
        dst_type_e_step=im.dst_type_e_step,
        src_type_e_step=im.src_type_e_step,
        extra_inputs={},
        uniform_constants=uniform_constants,
        static_offsets=static_offsets,
        var_prefix="ex",
    )
    x_expr_only = xonly_exprs[m.x_step][0]

    # Emit pure scalar edge_bwd(dx, dy, dz, ti, tj, g_x_in, g_b_in[M]) -> (gx, gy, gz)
    assert m.dx_step is not None and m.db_step is not None
    bwd_stmts, bwd_exprs = _emit_scalar_edge_subgraph(
        plan,
        sym_shapes,
        im.bwd_edge_steps,
        edge_vec_step=im.edge_vec_step,
        dst_type_e_step=im.dst_type_e_step,
        src_type_e_step=im.src_type_e_step,
        extra_inputs={
            m.dx_step: ["g_x_in"],
            m.db_step: [f"g_b_in[{k}]" for k in range(n_m)],
        },
        uniform_constants=uniform_constants,
        static_offsets=static_offsets,
        var_prefix="eb",
    )
    eg_exprs = bwd_exprs[im.edge_grad_step]

    # Compiler-derived radial-only edge backward (g_b_in == 0): constant-zero
    # propagation automatically folds out all angular ops while preserving exact AD
    # semantics (including stop_gradient, scaling, or arbitrary x_step transforms).
    bwd_xonly_stmts, bwd_xonly_exprs = _emit_scalar_edge_subgraph(
        plan,
        sym_shapes,
        im.bwd_edge_steps,
        edge_vec_step=im.edge_vec_step,
        dst_type_e_step=im.dst_type_e_step,
        src_type_e_step=im.src_type_e_step,
        extra_inputs={
            m.dx_step: ["g_x_in"],
            m.db_step: ["0.0f"] * n_m,
        },
        uniform_constants=uniform_constants,
        static_offsets=static_offsets,
        var_prefix="ebx",
    )
    eg_xonly_exprs = bwd_xonly_exprs[im.edge_grad_step]

    can_ang_skip = (
        n_l > 1
        and im.r_cut_ang < im.r_cut_max - 1e-3
        and im.b0_is_one
        and m.l_map[0] == 0
        and all(l_i >= 1 for l_i in m.l_map[1:])
    )
    r_cut_sq = float(im.r_cut_max * im.r_cut_max) if im.r_cut_max < 1e5 else 1e30
    r_ang_sq = float(im.r_cut_ang * im.r_cut_ang) if can_ang_skip else r_cut_sq
    l_groups: list[list[int]] = [[] for _ in range(n_l)]
    for m_i, l_i in enumerate(m.l_map):
        l_groups[l_i].append(m_i)

    # Unrolled forward accumulation for each channel slice ci in 0..c_iters-1.
    def _emit_fwd_accum(ci: int, ang_enabled: bool) -> str:
        lines = []
        for m_i, l_i in enumerate(m.l_map):
            if not ang_enabled and l_i >= 1:
                continue
            if ang_enabled and l_i == 0:
                continue
            b_val = (
                "1.0f" if (m_i == 0 and im.b0_is_one) else f"smem_b[sw_id][k][{m_i}]"
            )
            lines.append(
                f"          acc[{ci}][{m_i}] = fmaf(R_l[{l_i}], {b_val}, acc[{ci}][{m_i}]);"
            )
        return "\n".join(lines)

    # Emit spline evaluation for one l_i and channel c.
    def _emit_l_spline_fwd(l_i: int) -> str:
        ac = im.active_c_by_l[l_i]
        return f"""          if (c < {ac}) {{
            const float4 sc = __ldg(sp_base + {l_i * n_c} + c);
            R_l[{l_i}] = fmaf(sp_dt, fmaf(sp_dt, fmaf(sp_dt, sc.w, sc.z), sc.y), sc.x);
          }} else {{
            R_l[{l_i}] = 0.0f;
          }}"""

    def _emit_l_spline_bwd(l_i: int) -> str:
        ac = im.active_c_by_l[l_i]
        return f"""          if (c < {ac}) {{
            const float4 sc = __ldg(sp_base + {l_i * n_c} + c);
            R_l[{l_i}] = fmaf(sp_dt, fmaf(sp_dt, fmaf(sp_dt, sc.w, sc.z), sc.y), sc.x);
            dR_l[{l_i}] = sp_in ? (fmaf(sp_dt, fmaf(3.0f * sc.w, sp_dt, 2.0f * sc.z), sc.y) * static_cast<float>({float(m.inv_step)!r})) : 0.0f;
          }} else {{
            R_l[{l_i}] = 0.0f;
            dR_l[{l_i}] = 0.0f;
          }}"""

    fwd_l0_spl = _emit_l_spline_fwd(0)
    fwd_lang_spl = "\n".join(_emit_l_spline_fwd(l_i) for l_i in range(1, n_l))
    bwd_l0_spl = _emit_l_spline_bwd(0)
    bwd_lang_spl = "\n".join(_emit_l_spline_bwd(l_i) for l_i in range(1, n_l))

    fwd_body_ci = []
    for ci in range(c_iters):
        c_expr = f"l_sub + {ci * sub_w}" if ci > 0 else "l_sub"
        acc_l0 = _emit_fwd_accum(ci, False)
        acc_lang = _emit_fwd_accum(ci, True)
        fwd_body_ci.append(f"""      {{
        const int c = {c_expr};
        if (c < kC) {{
          float R_l[{n_l}];
{fwd_l0_spl}
{acc_l0}
          if (do_ang) {{
{fwd_lang_spl}
{acc_lang}
          }}
        }}
      }}""")
    fwd_body_str = "\n".join(fwd_body_ci)

    # Backward per-channel accumulation of dx_v and db_v[0..M-1] across c_iters.
    bwd_dot_l0_terms = [
        f"dacc[ci][{m_i}] * {'1.0f' if (m_i == 0 and im.b0_is_one) else f'smem_b[sw_id][k][{m_i}]'}"
        for m_i in l_groups[0]
    ]
    bwd_dot_l0_expr = " + ".join(bwd_dot_l0_terms) if bwd_dot_l0_terms else "0.0f"

    bwd_ang_dot_lines = []
    for l_i in range(1, n_l):
        terms = [f"dacc[ci][{m_i}] * smem_b[sw_id][k][{m_i}]" for m_i in l_groups[l_i]]
        expr = " + ".join(terms) if terms else "0.0f"
        bwd_ang_dot_lines.append(
            f"            dx_v = fmaf(({expr}), dR_l[{l_i}], dx_v);"
        )
    bwd_ang_dot_str = "\n".join(bwd_ang_dot_lines)

    bwd_db_l0_lines = []
    for m_i in l_groups[0]:
        if m_i == 0 and im.b0_is_one:
            continue
        bwd_db_l0_lines.append(
            f"          db_v[{m_i}] = fmaf(dacc[ci][{m_i}], R_l[0], db_v[{m_i}]);"
        )
    bwd_db_l0_str = "\n".join(bwd_db_l0_lines)

    bwd_db_ang_lines = []
    for l_i in range(1, n_l):
        for m_i in l_groups[l_i]:
            bwd_db_ang_lines.append(
                f"            db_v[{m_i}] = fmaf(dacc[ci][{m_i}], R_l[{l_i}], db_v[{m_i}]);"
            )
    bwd_db_ang_str = "\n".join(bwd_db_ang_lines)

    # Sub-warp reduction for dx_v and active db_v[m].
    shfl_dx = (
        f"      #pragma unroll\n"
        f"      for (int off = {sub_w // 2}; off >= 1; off >>= 1) dx_v += __shfl_down_sync(sub_mask, dx_v, off, {sub_w});"
    )
    shfl_db_l0_lines = []
    for m_i in l_groups[0]:
        if m_i == 0 and im.b0_is_one:
            continue
        shfl_db_l0_lines.append(
            f"      #pragma unroll\n      for (int off = {sub_w // 2}; off >= 1; off >>= 1) db_v[{m_i}] += __shfl_down_sync(sub_mask, db_v[{m_i}], off, {sub_w});"
        )
    shfl_db_l0_str = "\n".join(shfl_db_l0_lines)

    shfl_db_ang_lines = []
    for m_i in range(n_m):
        if m.l_map[m_i] == 0:
            continue
        shfl_db_ang_lines.append(
            f"        #pragma unroll\n        for (int off = {sub_w // 2}; off >= 1; off >>= 1) db_v[{m_i}] += __shfl_down_sync(sub_mask, db_v[{m_i}], off, {sub_w});"
        )
    shfl_db_ang_str = "\n".join(shfl_db_ang_lines)

    store_db_l0_lines = [
        (
            f"        smem_b[sw_id][k][{m_i}] = 0.0f;"
            if (m_i == 0 and im.b0_is_one)
            else f"        smem_b[sw_id][k][{m_i}] = db_v[{m_i}];"
        )
        for m_i in l_groups[0]
    ]
    store_db_ang_lines = [
        f"          smem_b[sw_id][k][{m_i}] = db_v[{m_i}];"
        for m_i in range(n_m)
        if m.l_map[m_i] >= 1
    ]

    b_out_assign = "\n".join(f"  out_b[{k}] = {b_exprs_fwd[k]};" for k in range(n_m))
    rad_only_bwd_fast = (
        f"        {prefix}bss_inline_edge_bwd_x_only("
        f"dx, dy, dz, ti, tj, static_arena, g_x_e, gx, gy, gz);"
    )

    # Use pure FP32 spline coordinate arithmetic when n_intervals <= 16384 and lower == 0
    # so consumer GPUs (1/64 FP64 throughput) avoid FP64 pipeline stalls with zero
    # lower-offset cancellation error.
    use_f32_idx = m.n_intervals <= 16384 and float(m.lower) == 0.0
    if use_f32_idx:
        spl_idx_fwd = f"""        const float sp_u = xv * {_f32_lit(float(m.inv_step))};
        const float sp_uc = fminf(fmaxf(sp_u, 0.0f), {float(m.n_intervals):.1f}f);
        int32_t sp_i = static_cast<int32_t>(floorf(sp_uc));
        if (sp_i >= {m.n_intervals}) sp_i = {m.n_intervals - 1};
        if (sp_i < 0) sp_i = 0;
        smem_spi[sw_id][l_sub] = sp_i;
        smem_spdt[sw_id][l_sub] = sp_uc - static_cast<float>(sp_i);"""
        spl_idx_bwd = f"""        const float sp_u = xv * {_f32_lit(float(m.inv_step))};
        const float sp_uc = fminf(fmaxf(sp_u, 0.0f), {float(m.n_intervals):.1f}f);
        int32_t sp_i = static_cast<int32_t>(floorf(sp_uc));
        if (sp_i >= {m.n_intervals}) sp_i = {m.n_intervals - 1};
        if (sp_i < 0) sp_i = 0;
        const bool sp_in = (sp_u >= 0.0f && sp_u < {float(m.n_intervals):.1f}f);
        smem_spi[sw_id][l_sub] = sp_i;
        smem_spdt[sw_id][l_sub] = sp_uc - static_cast<float>(sp_i);
        if (sp_in) flg |= 4u;"""
    else:
        spl_idx_fwd = f"""        const double sp_u = (static_cast<double>(xv) - {m.lower!r}) * {m.inv_step!r};
        const double sp_uc = fmin(fmax(sp_u, 0.0), {float(m.n_intervals):.1f});
        int32_t sp_i = static_cast<int32_t>(floor(sp_uc));
        if (sp_i >= {m.n_intervals}) sp_i = {m.n_intervals - 1};
        if (sp_i < 0) sp_i = 0;
        smem_spi[sw_id][l_sub] = sp_i;
        smem_spdt[sw_id][l_sub] = static_cast<float>(sp_uc - static_cast<double>(sp_i));"""
        spl_idx_bwd = f"""        const double sp_u = (static_cast<double>(xv) - {m.lower!r}) * {m.inv_step!r};
        const double sp_uc = fmin(fmax(sp_u, 0.0), {float(m.n_intervals):.1f});
        int32_t sp_i = static_cast<int32_t>(floor(sp_uc));
        if (sp_i >= {m.n_intervals}) sp_i = {m.n_intervals - 1};
        if (sp_i < 0) sp_i = 0;
        const bool sp_in = (sp_u >= 0.0 && sp_u < {float(m.n_intervals):.1f});
        smem_spi[sw_id][l_sub] = sp_i;
        smem_spdt[sw_id][l_sub] = static_cast<float>(sp_uc - static_cast<double>(sp_i));
        if (sp_in) flg |= 4u;"""

    sub_mask_expr = (
        "0xffffffffu"
        if sub_w == 32
        else f"(((1u << {sub_w}) - 1u) << (lane & ~({sub_w} - 1)))"
    )

    # Choose SMEM-dAcc 1-thread-per-edge backward when atom dAcc fits cleanly in SMEM
    # (eliminates all per-edge warp shuffles, idle channel lanes, and register spills).
    use_smem_dacc_bwd = n_m * n_c <= 512
    bwd_atom_stride = n_m * n_c + (1 if (n_m * n_c) % 4 == 0 else 0)
    if use_smem_dacc_bwd:
        bwd_block_threads = 128
        if 16 * bwd_atom_stride * 4 <= 20480:
            bwd_sub_w = 8
        elif 8 * bwd_atom_stride * 4 <= 24576:
            bwd_sub_w = 16
        else:
            bwd_sub_w = 32
        bwd_sw_per_blk = bwd_block_threads // bwd_sub_w
    else:
        bwd_block_threads = block_threads
        bwd_sub_w = sub_w
        bwd_sw_per_blk = sw_per_blk

    bwd_sub_mask_expr = (
        "0xffffffffu"
        if bwd_sub_w == 32
        else f"(((1u << {bwd_sub_w}) - 1u) << (lane & ~({bwd_sub_w} - 1)))"
    )

    if use_smem_dacc_bwd:
        # Build per-l_i loops for 1-thread-per-edge SMEM-dAcc backward.
        def _emit_smem_dacc_l_loop(l_i: int) -> str:
            ac = im.active_c_by_l[l_i]
            grp = l_groups[l_i]
            if ac <= 0 or not grp:
                return ""
            need_r = any(not (m_i == 0 and im.b0_is_one) for m_i in grp)
            unroll_dir = "#pragma unroll" if ac <= 12 else "#pragma unroll 4"
            dot_terms = [
                f"sd[{m_i * n_c} + c] * {'1.0f' if (m_i == 0 and im.b0_is_one) else f'b_loc[{m_i}]'}"
                for m_i in grp
            ]
            dot_expr = " + ".join(dot_terms)
            gb_lines = "\n".join(
                f"        g_b[{m_i}] = fmaf(sd[{m_i * n_c} + c], R_l, g_b[{m_i}]);"
                for m_i in grp
                if not (m_i == 0 and im.b0_is_one)
            )
            indent = "      " if l_i == 0 else "        "
            lines = [
                f"{indent}{unroll_dir}",
                f"{indent}for (int c = 0; c < {ac}; ++c) {{",
                f"{indent}  const float4 sc = __ldg(sp_base + {l_i * n_c} + c);",
            ]
            if need_r:
                lines.append(
                    f"{indent}  const float R_l = fmaf(sp_dt, fmaf(sp_dt, fmaf(sp_dt, sc.w, sc.z), sc.y), sc.x);"
                )
            lines.append(
                f"{indent}  const float dR_l = fmaf(sp_dt, fmaf(3.0f * sc.w, sp_dt, 2.0f * sc.z), sc.y) * inv_step_eff;"
            )
            lines.append(f"{indent}  g_x_e = fmaf(({dot_expr}), dR_l, g_x_e);")
            if gb_lines:
                for gl in gb_lines.splitlines():
                    lines.append(f"{indent}  {gl.strip()}")
            lines.append(f"{indent}}}")
            return "\n".join(lines)

        smem_l0_loop = _emit_smem_dacc_l_loop(0)
        smem_lang_loops = "\n".join(
            s for l_i in range(1, n_l) if (s := _emit_smem_dacc_l_loop(l_i))
        )
        if use_f32_idx:
            smem_spl_idx = f"""      const float sp_u = xv * {_f32_lit(float(m.inv_step))};
      const float sp_uc = fminf(fmaxf(sp_u, 0.0f), {float(m.n_intervals):.1f}f);
      int32_t sp_i = static_cast<int32_t>(floorf(sp_uc));
      if (sp_i >= {m.n_intervals}) sp_i = {m.n_intervals - 1};
      if (sp_i < 0) sp_i = 0;
      const float sp_dt = sp_uc - static_cast<float>(sp_i);
      const float inv_step_eff = (sp_u >= 0.0f && sp_u < {float(m.n_intervals):.1f}f) ? {_f32_lit(float(m.inv_step))} : 0.0f;"""
        else:
            smem_spl_idx = f"""      const double sp_u = (static_cast<double>(xv) - {m.lower!r}) * {m.inv_step!r};
      const double sp_uc = fmin(fmax(sp_u, 0.0), {float(m.n_intervals):.1f});
      int32_t sp_i = static_cast<int32_t>(floor(sp_uc));
      if (sp_i >= {m.n_intervals}) sp_i = {m.n_intervals - 1};
      if (sp_i < 0) sp_i = 0;
      const float sp_dt = static_cast<float>(sp_uc - static_cast<double>(sp_i));
      const float inv_step_eff = (sp_u >= 0.0 && sp_u < {float(m.n_intervals):.1f}) ? {_f32_lit(float(m.inv_step))} : 0.0f;"""

        do_ang_expr = "(r2 < kAngCutSq)" if can_ang_skip else "true"
        bwd_kernel_code = f"""
template <int kSplit, bool kVirial>
__global__ void __launch_bounds__({bwd_block_threads}) {prefix}bss_inline_bwd_csr(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_col_idx,
    const float4* __restrict__ d_x4,
    const uint8_t* __restrict__ static_arena,
    const float* __restrict__ d_dAcc,
    float* __restrict__ d_f_f32,
    double* __restrict__ d_virial6) {{
  constexpr int kM = {n_m};
  constexpr int kC = {n_c};
  constexpr int kBwdSubW = {bwd_sub_w};
  constexpr int kBwdSwPerBlk = {bwd_sw_per_blk};
  constexpr int kAtomStride = {bwd_atom_stride};
  constexpr float kRcutSq = {_f32_lit(r_cut_sq)};
  constexpr float kAngCutSq = {_f32_lit(r_ang_sq)};

  const int lane = threadIdx.x & 31;
  const int sw_id = threadIdx.x / kBwdSubW;
  const int l_sub = threadIdx.x & (kBwdSubW - 1);
  const unsigned sub_mask = {bwd_sub_mask_expr};

  const int32_t gid = static_cast<int32_t>(blockIdx.x) * kBwdSwPerBlk + sw_id;
  const int32_t i = gid / kSplit;
  const int s = gid % kSplit;
  if (i >= n_nodes) return;

  const int32_t beg = d_row_ptr[i];
  const int32_t end = d_row_ptr[i + 1];
  const float4 xi4 = __ldg(d_x4 + i);
  const int64_t ti = static_cast<int64_t>(__float_as_int(xi4.w));

  __shared__ float smem_dacc[kBwdSwPerBlk][kAtomStride];
  float* sd = &smem_dacc[sw_id][0];
  const float* in_i = d_dAcc + static_cast<int64_t>(i) * (kM * kC);
  #pragma unroll
  for (int idx = l_sub; idx < kM * kC; idx += kBwdSubW) {{
    sd[idx] = __ldg(in_i + idx);
  }}
  __syncwarp(sub_mask);

  float fx_i = 0.0f, fy_i = 0.0f, fz_i = 0.0f;
  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f, v5 = 0.0f;

  // 1-thread-per-edge loop: zero per-edge warp shuffles and zero inner-loop syncs.
  for (int32_t e = beg + s * kBwdSubW + l_sub; e < end; e += kSplit * kBwdSubW) {{
    const int32_t j = __ldg(d_col_idx + e);
    const float4 xj4 = __ldg(d_x4 + j);
    const float dx = xj4.x - xi4.x;
    const float dy = xj4.y - xi4.y;
    const float dz = xj4.z - xi4.z;
    const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
    if (r2 > 1e-12f && r2 < kRcutSq) {{
      const int64_t tj = static_cast<int64_t>(__float_as_int(xj4.w));
      const bool do_ang = {do_ang_expr};
      float xv = 0.0f;
      float b_loc[kM];
      if (do_ang) {{
        {prefix}bss_inline_edge_fwd(dx, dy, dz, ti, tj, static_arena, xv, b_loc);
      }} else {{
        {prefix}bss_inline_edge_x_only(dx, dy, dz, ti, tj, static_arena, xv);
        b_loc[0] = 1.0f;
      }}
{smem_spl_idx}
      const float4* sp_base = reinterpret_cast<const float4*>(static_arena + {coeffs_static_off}ULL) + static_cast<int64_t>(sp_i) * {n_l * n_c}LL;
      float g_x_e = 0.0f;
      float g_b[kM];
      #pragma unroll
      for (int m = 0; m < kM; ++m) g_b[m] = 0.0f;
{smem_l0_loop}
      if (do_ang) {{
{smem_lang_loops}
      }}
      float gx = 0.0f, gy = 0.0f, gz = 0.0f;
      if (do_ang) {{
        {prefix}bss_inline_edge_bwd(dx, dy, dz, ti, tj, static_arena, g_x_e, g_b, gx, gy, gz);
      }} else {{
{rad_only_bwd_fast}
      }}
      fx_i += gx;
      fy_i += gy;
      fz_i += gz;
      atomicAdd(d_f_f32 + static_cast<size_t>(j) * 4ULL + 0ULL, -gx);
      atomicAdd(d_f_f32 + static_cast<size_t>(j) * 4ULL + 1ULL, -gy);
      atomicAdd(d_f_f32 + static_cast<size_t>(j) * 4ULL + 2ULL, -gz);
      if constexpr (kVirial) {{
        v0 = fmaf(-dx, gx, v0);
        v1 = fmaf(-dy, gy, v1);
        v2 = fmaf(-dz, gz, v2);
        v3 = fmaf(-0.5f, fmaf(dx, gy, dy * gx), v3);
        v4 = fmaf(-0.5f, fmaf(dx, gz, dz * gx), v4);
        v5 = fmaf(-0.5f, fmaf(dy, gz, dz * gy), v5);
      }}
    }}
  }}

  #pragma unroll
  for (int off = kBwdSubW / 2; off >= 1; off >>= 1) {{
    fx_i += __shfl_down_sync(sub_mask, fx_i, off, kBwdSubW);
    fy_i += __shfl_down_sync(sub_mask, fy_i, off, kBwdSubW);
    fz_i += __shfl_down_sync(sub_mask, fz_i, off, kBwdSubW);
  }}
  if constexpr (kVirial) {{
    #pragma unroll
    for (int off = kBwdSubW / 2; off >= 1; off >>= 1) {{
      v0 += __shfl_down_sync(sub_mask, v0, off, kBwdSubW);
      v1 += __shfl_down_sync(sub_mask, v1, off, kBwdSubW);
      v2 += __shfl_down_sync(sub_mask, v2, off, kBwdSubW);
      v3 += __shfl_down_sync(sub_mask, v3, off, kBwdSubW);
      v4 += __shfl_down_sync(sub_mask, v4, off, kBwdSubW);
      v5 += __shfl_down_sync(sub_mask, v5, off, kBwdSubW);
    }}
  }}
  if (l_sub == 0) {{
    atomicAdd(d_f_f32 + static_cast<size_t>(i) * 4ULL + 0ULL, fx_i);
    atomicAdd(d_f_f32 + static_cast<size_t>(i) * 4ULL + 1ULL, fy_i);
    atomicAdd(d_f_f32 + static_cast<size_t>(i) * 4ULL + 2ULL, fz_i);
    if constexpr (kVirial) {{
      atomicAdd(d_virial6 + 0, static_cast<double>(v0));
      atomicAdd(d_virial6 + 1, static_cast<double>(v1));
      atomicAdd(d_virial6 + 2, static_cast<double>(v2));
      atomicAdd(d_virial6 + 3, static_cast<double>(v3));
      atomicAdd(d_virial6 + 4, static_cast<double>(v4));
      atomicAdd(d_virial6 + 5, static_cast<double>(v5));
    }}
  }}
}}"""
    else:
        bwd_kernel_code = f"""
template <int kSplit, bool kVirial>
__global__ void __launch_bounds__({block_threads}) {prefix}bss_inline_bwd_csr(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_col_idx,
    const float4* __restrict__ d_x4,
    const uint8_t* __restrict__ static_arena,
    const float* __restrict__ d_dAcc,
    float* __restrict__ d_f_f32,
    double* __restrict__ d_virial6) {{
  constexpr int kM = {n_m};
  constexpr int kC = {n_c};
  constexpr int kSubW = {sub_w};
  constexpr int kCIters = {c_iters};
  constexpr int kSwPerBlk = {sw_per_blk};
  constexpr float kRcutSq = {_f32_lit(r_cut_sq)};
  constexpr float kAngCutSq = {_f32_lit(r_ang_sq)};

  const int lane = threadIdx.x & 31;
  const int sw_id = threadIdx.x / kSubW;
  const int l_sub = threadIdx.x & (kSubW - 1);
  const unsigned sub_mask = {sub_mask_expr};

  const int32_t gid = static_cast<int32_t>(blockIdx.x) * kSwPerBlk + sw_id;
  const int32_t i = gid / kSplit;
  const int s = gid % kSplit;
  if (i >= n_nodes) return;

  const int32_t beg = d_row_ptr[i];
  const int32_t end = d_row_ptr[i + 1];
  const float4 xi4 = __ldg(d_x4 + i);
  const int64_t ti = static_cast<int64_t>(__float_as_int(xi4.w));

  float dacc[kCIters][kM];
  const float* in_i = d_dAcc + static_cast<int64_t>(i) * (kM * kC);
  #pragma unroll
  for (int ci = 0; ci < kCIters; ++ci) {{
    const int c = l_sub + ci * kSubW;
    if (c < kC) {{
      #pragma unroll
      for (int m = 0; m < kM; ++m) dacc[ci][m] = __ldg(in_i + m * kC + c);
    }} else {{
      #pragma unroll
      for (int m = 0; m < kM; ++m) dacc[ci][m] = 0.0f;
    }}
  }}

  float fx_i = 0.0f, fy_i = 0.0f, fz_i = 0.0f;
  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f, v5 = 0.0f;

  __shared__ float smem_b[kSwPerBlk][kSubW][kM];
  __shared__ int32_t smem_spi[kSwPerBlk][kSubW];
  __shared__ float smem_spdt[kSwPerBlk][kSubW];
  __shared__ float smem_dx[kSwPerBlk][kSubW];
  __shared__ uint8_t smem_flg[kSwPerBlk][kSubW];

  for (int32_t e_base = beg + s * kSubW; e_base < end; e_base += kSplit * kSubW) {{
    const int32_t e = e_base + l_sub;
    uint8_t flg = 0u;
    int32_t j = 0;
    float dx = 0.0f, dy = 0.0f, dz = 0.0f, r2 = 0.0f;
    int64_t tj = 0;
    if (e < end) {{
      j = __ldg(d_col_idx + e);
      const float4 xj4 = __ldg(d_x4 + j);
      dx = xj4.x - xi4.x;
      dy = xj4.y - xi4.y;
      dz = xj4.z - xi4.z;
      r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
      if (r2 > 1e-12f && r2 < kRcutSq) {{
        tj = static_cast<int64_t>(__float_as_int(xj4.w));
        const bool do_ang = (r2 < kAngCutSq);
        float xv = 0.0f;
        if (do_ang) {{
          {prefix}bss_inline_edge_fwd(dx, dy, dz, ti, tj, static_arena, xv, &smem_b[sw_id][l_sub][0]);
          flg = 3u;
        }} else {{
          {prefix}bss_inline_edge_x_only(dx, dy, dz, ti, tj, static_arena, xv);
          smem_b[sw_id][l_sub][0] = 1.0f;
          flg = 1u;
        }}
{spl_idx_bwd}
      }}
    }}
    smem_flg[sw_id][l_sub] = flg;
    __syncwarp(sub_mask);
    if (!__any_sync(sub_mask, flg != 0u)) continue;

    for (int k = 0; k < kSubW; ++k) {{
      const uint8_t fk = smem_flg[sw_id][k];
      if (!fk) continue;
      const bool do_ang = (fk & 2u) != 0u;
      const bool sp_in = (fk & 4u) != 0u;
      const int32_t sp_i = smem_spi[sw_id][k];
      const float sp_dt = smem_spdt[sw_id][k];
      const float4* sp_base = reinterpret_cast<const float4*>(static_arena + {coeffs_static_off}ULL) + static_cast<int64_t>(sp_i) * {n_l * n_c}LL;
      float dx_v = 0.0f;
      float db_v[kM];
      #pragma unroll
      for (int m = 0; m < kM; ++m) db_v[m] = 0.0f;
      #pragma unroll
      for (int ci = 0; ci < kCIters; ++ci) {{
        const int c = l_sub + ci * kSubW;
        if (c < kC) {{
          float R_l[{n_l}], dR_l[{n_l}];
{bwd_l0_spl}
          dx_v = fmaf(({bwd_dot_l0_expr}), dR_l[0], dx_v);
{bwd_db_l0_str}
          if (do_ang) {{
{bwd_lang_spl}
{bwd_ang_dot_str}
{bwd_db_ang_str}
          }}
        }}
      }}
{shfl_dx}
{shfl_db_l0_str}
      if (do_ang) {{
{shfl_db_ang_str}
      }}
      if (l_sub == 0) {{
        smem_dx[sw_id][k] = dx_v;
{chr(10).join(store_db_l0_lines)}
        if (do_ang) {{
{chr(10).join(store_db_ang_lines)}
        }}
      }}
    }}
    __syncwarp(sub_mask);

    if (flg != 0u) {{
      const float g_x_e = smem_dx[sw_id][l_sub];
      float gx = 0.0f, gy = 0.0f, gz = 0.0f;
      if ((flg & 2u) != 0u) {{
        {prefix}bss_inline_edge_bwd(
            dx, dy, dz, ti, tj, static_arena, g_x_e, &smem_b[sw_id][l_sub][0], gx, gy, gz);
      }} else {{
{rad_only_bwd_fast}
      }}
      fx_i += gx;
      fy_i += gy;
      fz_i += gz;
      atomicAdd(d_f_f32 + static_cast<size_t>(j) * 4ULL + 0ULL, -gx);
      atomicAdd(d_f_f32 + static_cast<size_t>(j) * 4ULL + 1ULL, -gy);
      atomicAdd(d_f_f32 + static_cast<size_t>(j) * 4ULL + 2ULL, -gz);
      if constexpr (kVirial) {{
        v0 = fmaf(-dx, gx, v0);
        v1 = fmaf(-dy, gy, v1);
        v2 = fmaf(-dz, gz, v2);
        v3 = fmaf(-0.5f, fmaf(dx, gy, dy * gx), v3);
        v4 = fmaf(-0.5f, fmaf(dx, gz, dz * gx), v4);
        v5 = fmaf(-0.5f, fmaf(dy, gz, dz * gy), v5);
      }}
    }}
    __syncwarp(sub_mask);
  }}

  #pragma unroll
  for (int off = kSubW / 2; off >= 1; off >>= 1) {{
    fx_i += __shfl_down_sync(sub_mask, fx_i, off, kSubW);
    fy_i += __shfl_down_sync(sub_mask, fy_i, off, kSubW);
    fz_i += __shfl_down_sync(sub_mask, fz_i, off, kSubW);
  }}
  if constexpr (kVirial) {{
    #pragma unroll
    for (int off = kSubW / 2; off >= 1; off >>= 1) {{
      v0 += __shfl_down_sync(sub_mask, v0, off, kSubW);
      v1 += __shfl_down_sync(sub_mask, v1, off, kSubW);
      v2 += __shfl_down_sync(sub_mask, v2, off, kSubW);
      v3 += __shfl_down_sync(sub_mask, v3, off, kSubW);
      v4 += __shfl_down_sync(sub_mask, v4, off, kSubW);
      v5 += __shfl_down_sync(sub_mask, v5, off, kSubW);
    }}
  }}
  if (l_sub == 0) {{
    atomicAdd(d_f_f32 + static_cast<size_t>(i) * 4ULL + 0ULL, fx_i);
    atomicAdd(d_f_f32 + static_cast<size_t>(i) * 4ULL + 1ULL, fy_i);
    atomicAdd(d_f_f32 + static_cast<size_t>(i) * 4ULL + 2ULL, fz_i);
    if constexpr (kVirial) {{
      atomicAdd(d_virial6 + 0, static_cast<double>(v0));
      atomicAdd(d_virial6 + 1, static_cast<double>(v1));
      atomicAdd(d_virial6 + 2, static_cast<double>(v2));
      atomicAdd(d_virial6 + 3, static_cast<double>(v3));
      atomicAdd(d_virial6 + 4, static_cast<double>(v4));
      atomicAdd(d_virial6 + 5, static_cast<double>(v5));
    }}
  }}
}}"""

    code = f"""
namespace {prefix}bss_inline {{

__device__ __forceinline__ void {prefix}bss_inline_edge_x_only(
    float dx, float dy, float dz, int64_t ti, int64_t tj,
    const uint8_t* __restrict__ static_arena,
    float& out_x) {{
  {chr(10).join("  " + s for s in xonly_stmts)}
  out_x = {x_expr_only};
}}

__device__ __forceinline__ void {prefix}bss_inline_edge_fwd(
    float dx, float dy, float dz, int64_t ti, int64_t tj,
    const uint8_t* __restrict__ static_arena,
    float& out_x, float* out_b) {{
  {chr(10).join("  " + s for s in fwd_stmts)}
  out_x = {x_expr_fwd};
{b_out_assign}
}}

__device__ __forceinline__ void {prefix}bss_inline_edge_bwd(
    float dx, float dy, float dz, int64_t ti, int64_t tj,
    const uint8_t* __restrict__ static_arena,
    float g_x_in, const float* g_b_in,
    float& out_gx, float& out_gy, float& out_gz) {{
  {chr(10).join("  " + s for s in bwd_stmts)}
  out_gx = {eg_exprs[0]};
  out_gy = {eg_exprs[1]};
  out_gz = {eg_exprs[2]};
}}

__device__ __forceinline__ void {prefix}bss_inline_edge_bwd_x_only(
    float dx, float dy, float dz, int64_t ti, int64_t tj,
    const uint8_t* __restrict__ static_arena,
    float g_x_in,
    float& out_gx, float& out_gy, float& out_gz) {{
  {chr(10).join("  " + s for s in bwd_xonly_stmts)}
  out_gx = {eg_xonly_exprs[0]};
  out_gy = {eg_xonly_exprs[1]};
  out_gz = {eg_xonly_exprs[2]};
}}

template <int kSplit>
__global__ void __launch_bounds__({block_threads}) {prefix}bss_inline_fwd_csr(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_col_idx,
    const float4* __restrict__ d_x4,
    const uint8_t* __restrict__ static_arena,
    float* __restrict__ d_Acc) {{
  constexpr int kM = {n_m};
  constexpr int kC = {n_c};
  constexpr int kSubW = {sub_w};
  constexpr int kCIters = {c_iters};
  constexpr int kSwPerBlk = {sw_per_blk};
  constexpr float kRcutSq = {_f32_lit(r_cut_sq)};
  constexpr float kAngCutSq = {_f32_lit(r_ang_sq)};

  const int lane = threadIdx.x & 31;
  const int sw_id = threadIdx.x / kSubW;
  const int l_sub = threadIdx.x & (kSubW - 1);
  const unsigned sub_mask = {sub_mask_expr};

  const int32_t gid = static_cast<int32_t>(blockIdx.x) * kSwPerBlk + sw_id;
  const int32_t i = gid / kSplit;
  const int s = gid % kSplit;
  if (i >= n_nodes) return;

  const int32_t beg = d_row_ptr[i];
  const int32_t end = d_row_ptr[i + 1];
  const float4 xi4 = __ldg(d_x4 + i);
  const int64_t ti = static_cast<int64_t>(__float_as_int(xi4.w));

  float acc[kCIters][kM];
  #pragma unroll
  for (int ci = 0; ci < kCIters; ++ci) {{
    #pragma unroll
    for (int m = 0; m < kM; ++m) acc[ci][m] = 0.0f;
  }}

  __shared__ float smem_b[kSwPerBlk][kSubW][kM];
  __shared__ int32_t smem_spi[kSwPerBlk][kSubW];
  __shared__ float smem_spdt[kSwPerBlk][kSubW];
  __shared__ uint8_t smem_flg[kSwPerBlk][kSubW];

  for (int32_t e_base = beg + s * kSubW; e_base < end; e_base += kSplit * kSubW) {{
    const int32_t e = e_base + l_sub;
    uint8_t flg = 0u;
    if (e < end) {{
      const int32_t j = __ldg(d_col_idx + e);
      const float4 xj4 = __ldg(d_x4 + j);
      const float dx = xj4.x - xi4.x;
      const float dy = xj4.y - xi4.y;
      const float dz = xj4.z - xi4.z;
      const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
      if (r2 > 1e-12f && r2 < kRcutSq) {{
        const int64_t tj = static_cast<int64_t>(__float_as_int(xj4.w));
        const bool do_ang = (r2 < kAngCutSq);
        float xv = 0.0f;
        if (do_ang) {{
          {prefix}bss_inline_edge_fwd(dx, dy, dz, ti, tj, static_arena, xv, &smem_b[sw_id][l_sub][0]);
          flg = 3u;
        }} else {{
          {prefix}bss_inline_edge_x_only(dx, dy, dz, ti, tj, static_arena, xv);
          smem_b[sw_id][l_sub][0] = 1.0f;
          flg = 1u;
        }}
{spl_idx_fwd}
      }}
    }}
    smem_flg[sw_id][l_sub] = flg;
    __syncwarp(sub_mask);
    if (!__any_sync(sub_mask, flg != 0u)) continue;

    for (int k = 0; k < kSubW; ++k) {{
      const uint8_t fk = smem_flg[sw_id][k];
      if (!fk) continue;
      const bool do_ang = (fk & 2u) != 0u;
      const int32_t sp_i = smem_spi[sw_id][k];
      const float sp_dt = smem_spdt[sw_id][k];
      const float4* sp_base = reinterpret_cast<const float4*>(static_arena + {coeffs_static_off}ULL) + static_cast<int64_t>(sp_i) * {n_l * n_c}LL;
{fwd_body_str}
    }}
    __syncwarp(sub_mask);
  }}

  float* out_i = d_Acc + static_cast<int64_t>(i) * (kM * kC);
  #pragma unroll
  for (int ci = 0; ci < kCIters; ++ci) {{
    const int c = l_sub + ci * kSubW;
    if (c < kC) {{
      if constexpr (kSplit == 1) {{
        #pragma unroll
        for (int m = 0; m < kM; ++m) out_i[m * kC + c] = acc[ci][m];
      }} else {{
        #pragma unroll
        for (int m = 0; m < kM; ++m) atomicAdd(out_i + m * kC + c, acc[ci][m]);
      }}
    }}
  }}
}}
{bwd_kernel_code}

}} // namespace {prefix}bss_inline
"""

    fwd_launch = f"""  {{
    const int32_t n_nodes = ctx->csr.n_nodes;
    float* out_acc = reinterpret_cast<float*>(ctx->dynamic_arena + ctx->dyn_offsets[{fwd_out_dyn_slot}]);
    if (n_nodes > 0) {{
      if (ctx->csr.d_x4 == nullptr || ctx->csr.d_row_ptr == nullptr) return -4;
      if (ctx->csr.n_edges == 0) {{
        cudaMemsetAsync(out_acc, 0, static_cast<size_t>(n_nodes) * {n_m * n_c}ULL * sizeof(float), stream);
      }} else if (n_nodes <= 384) {{
        cudaMemsetAsync(out_acc, 0, static_cast<size_t>(n_nodes) * {n_m * n_c}ULL * sizeof(float), stream);
        const int blocks = (n_nodes * 8 + {sw_per_blk - 1}) / {sw_per_blk};
        {prefix}bss_inline::{prefix}bss_inline_fwd_csr<8><<<blocks, {block_threads}, 0, stream>>>(
            n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, ctx->static_arena, out_acc);
      }} else if (n_nodes <= 1024) {{
        cudaMemsetAsync(out_acc, 0, static_cast<size_t>(n_nodes) * {n_m * n_c}ULL * sizeof(float), stream);
        const int blocks = (n_nodes * 4 + {sw_per_blk - 1}) / {sw_per_blk};
        {prefix}bss_inline::{prefix}bss_inline_fwd_csr<4><<<blocks, {block_threads}, 0, stream>>>(
            n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, ctx->static_arena, out_acc);
      }} else if (n_nodes <= 4096) {{
        cudaMemsetAsync(out_acc, 0, static_cast<size_t>(n_nodes) * {n_m * n_c}ULL * sizeof(float), stream);
        const int blocks = (n_nodes * 2 + {sw_per_blk - 1}) / {sw_per_blk};
        {prefix}bss_inline::{prefix}bss_inline_fwd_csr<2><<<blocks, {block_threads}, 0, stream>>>(
            n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, ctx->static_arena, out_acc);
      }} else {{
        const int blocks = (n_nodes + {sw_per_blk - 1}) / {sw_per_blk};
        {prefix}bss_inline::{prefix}bss_inline_fwd_csr<1><<<blocks, {block_threads}, 0, stream>>>(
            n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, ctx->static_arena, out_acc);
      }}
    }}
  }}"""

    bwd_launch = f"""  {{
    const int32_t n_nodes = ctx->csr.n_nodes;
    const float* in_dacc = reinterpret_cast<const float*>(ctx->dynamic_arena + ctx->dyn_offsets[{bwd_in_dyn_slot}]);
    if (n_nodes > 0 && ctx->csr.n_edges > 0) {{
      if (ctx->csr.d_x4 == nullptr || ctx->csr.d_row_ptr == nullptr || ctx->csr.d_f_f32 == nullptr) return -4;
      const bool cv = (ctx->csr.compute_virial != 0);
      if (n_nodes <= 384) {{
        const int blocks = (n_nodes * 8 + {bwd_sw_per_blk - 1}) / {bwd_sw_per_blk};
        if (cv) {prefix}bss_inline::{prefix}bss_inline_bwd_csr<8, true><<<blocks, {bwd_block_threads}, 0, stream>>>(n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, ctx->static_arena, in_dacc, ctx->csr.d_f_f32, ctx->csr.d_virial6);
        else {prefix}bss_inline::{prefix}bss_inline_bwd_csr<8, false><<<blocks, {bwd_block_threads}, 0, stream>>>(n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, ctx->static_arena, in_dacc, ctx->csr.d_f_f32, ctx->csr.d_virial6);
      }} else if (n_nodes <= 1024) {{
        const int blocks = (n_nodes * 4 + {bwd_sw_per_blk - 1}) / {bwd_sw_per_blk};
        if (cv) {prefix}bss_inline::{prefix}bss_inline_bwd_csr<4, true><<<blocks, {bwd_block_threads}, 0, stream>>>(n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, ctx->static_arena, in_dacc, ctx->csr.d_f_f32, ctx->csr.d_virial6);
        else {prefix}bss_inline::{prefix}bss_inline_bwd_csr<4, false><<<blocks, {bwd_block_threads}, 0, stream>>>(n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, ctx->static_arena, in_dacc, ctx->csr.d_f_f32, ctx->csr.d_virial6);
      }} else if (n_nodes <= 4096) {{
        const int blocks = (n_nodes * 2 + {bwd_sw_per_blk - 1}) / {bwd_sw_per_blk};
        if (cv) {prefix}bss_inline::{prefix}bss_inline_bwd_csr<2, true><<<blocks, {bwd_block_threads}, 0, stream>>>(n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, ctx->static_arena, in_dacc, ctx->csr.d_f_f32, ctx->csr.d_virial6);
        else {prefix}bss_inline::{prefix}bss_inline_bwd_csr<2, false><<<blocks, {bwd_block_threads}, 0, stream>>>(n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, ctx->static_arena, in_dacc, ctx->csr.d_f_f32, ctx->csr.d_virial6);
      }} else {{
        const int blocks = (n_nodes + {bwd_sw_per_blk - 1}) / {bwd_sw_per_blk};
        if (cv) {prefix}bss_inline::{prefix}bss_inline_bwd_csr<1, true><<<blocks, {bwd_block_threads}, 0, stream>>>(n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, ctx->static_arena, in_dacc, ctx->csr.d_f_f32, ctx->csr.d_virial6);
        else {prefix}bss_inline::{prefix}bss_inline_bwd_csr<1, false><<<blocks, {bwd_block_threads}, 0, stream>>>(n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, ctx->static_arena, in_dacc, ctx->csr.d_f_f32, ctx->csr.d_virial6);
      }}
    }}
  }}"""

    return code, fwd_launch, bwd_launch
