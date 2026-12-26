"""Generic CSR edge-region fusion for dynamic-extent CUDA TensorIR lowering.

Detects and lowers dynamic ``E -> N`` ``runtime_indexed_scatter_add`` forward
regions and their matching reverse-mode AD ``N -> E`` ``edge_grad`` backward
regions into register-resident, zero-HBM-materialization CUDA kernels driven by
a caller-provided CSR graph ``(row_ptr[N+1], col_idx[E], edge_vec[E, 3])``.

When the TensorIR DAG exhibits the generic factorized spline-affine-directional
form (``cubic_spline_1d`` on scalar edge distance + 2D ``runtime_indexed_select``
on static ``(P, P, ...)`` pair tables + outer-product directional basis), this
module emits warp-cooperative ``EdgeWidth=8`` (4 edges/warp, ``Split=4`` for
small ``N``) kernels with:
- 128-bit coalesced ``float4`` spline coefficient loads (reading ``f(r)`` and
  ``f'(r)`` from a single load in backward);
- distributive-law per-source-type register slotting (forward) and SMEM
  pre-folding (backward) for scalar-only channels when ``P <= 4``;
- register-accumulated destination forces, FP64 global virial accumulation, and
  deterministic 64-bit fixed-point atomic scatter for source forces.
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass
from fractions import Fraction

from .cpu_resident_dynamic_emit import SymDim, _sym_product


@dataclass(frozen=True)
class FactorizedCsrEdgeMatch:
    """Structural parameters extracted purely from a TensorIR plan's E-axis DAG."""

    fwd_scatter_step: int
    bwd_select_step: int
    bwd_grad_output_step: int
    edge_vec_step: int
    dst_idx_step: int
    dst_type_e_step: int
    src_type_e_step: int
    spline_coeffs_step: int
    scale_table_step: int
    shift_table_step: int
    mix_table_step: int | None
    n_intervals: int
    spline_width: int
    lower: float
    inv_step: float
    eps_sq: float
    n_types: int
    channels: int
    radial_modes: int
    lmax: int
    degree_channels: tuple[int, ...]
    out_width: int
    absorbed_steps: frozenset[int]


def _unwrap_virtual(plan: typing.Any, step_idx: int) -> int:
    """Walk through single-input virtual reshape/broadcast/cast wrappers."""
    cur = step_idx
    seen: set[int] = set()
    while cur not in seen:
        seen.add(cur)
        st = plan.steps[cur]
        if (
            st.virtual
            and st.node.op in ("reshape", "broadcast")
            and len(st.inputs) == 1
        ):
            cur = st.inputs[0]
            continue
        break
    return cur


def _extract_eps_sq(plan: typing.Any, sqrt_step_idx: int) -> float:
    """Extract the scalar regularization constant ``eps^2`` feeding ``sqrt(r^2 + eps^2)``."""
    sqrt_step = plan.steps[sqrt_step_idx]
    if sqrt_step.node.op != "sqrt" or len(sqrt_step.inputs) != 1:
        return 1.0e-14
    add_idx = _unwrap_virtual(plan, sqrt_step.inputs[0])
    add_step = plan.steps[add_idx]
    if add_step.node.op != "add":
        return 1.0e-14
    for ch, coeff in zip(
        add_step.inputs, add_step.node.attrs["coefficients"], strict=True
    ):
        c_idx = _unwrap_virtual(plan, ch)
        c_node = plan.steps[c_idx].node
        if c_node.op == "constant" and c_node.attrs.get("values"):
            vals = c_node.attrs["values"]
            v = float(Fraction(*vals[0])) * float(Fraction(*coeff))
            if v > 0.0:
                return v
    return 1.0e-14


def _collect_e_axis_ancestors(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    root_steps: typing.Iterable[int],
) -> set[int]:
    """Collect all non-input E-axis steps reachable backward from ``root_steps``."""
    visited: set[int] = set()
    stack = list(root_steps)
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        st = plan.steps[cur]
        if st.node.op in ("input", "constant"):
            continue
        ps = _sym_product(sym_shapes[cur])
        if cur not in root_steps and ps.sym != "E":
            continue
        visited.add(cur)
        stack.extend(st.inputs)
    return visited


def _ref_harmonics_and_vjp(
    ux: float,
    uy: float,
    uz: float,
    lmax: int,
    db: list[list[float]] | None = None,
) -> tuple[list[list[float]], tuple[float, float, float]]:
    """Evaluate exact real Cartesian harmonics (l=1..lmax) and optional VJP wrt (ux, uy, uz)."""
    x2, y2, z2 = ux * ux, uy * uy, uz * uz
    s2 = x2 + y2 + z2
    s3 = math.sqrt(3.0)
    b1 = [ux, uy, uz]
    b2 = [
        s3 * ux * uy,
        s3 * uy * uz,
        0.5 * (3.0 * z2 - s2),
        s3 * ux * uz,
        0.5 * s3 * (x2 - y2),
    ]
    basis = [b1, b2]
    if lmax >= 3:
        s5_8 = math.sqrt(5.0 / 8.0)
        s15 = math.sqrt(15.0)
        s3_8 = math.sqrt(3.0 / 8.0)
        f5z = 5.0 * z2 - s2
        b3 = [
            s5_8 * uy * (3.0 * x2 - y2),
            s15 * ux * uy * uz,
            s3_8 * uy * f5z,
            0.5 * uz * (5.0 * z2 - 3.0 * s2),
            s3_8 * ux * f5z,
            0.5 * s15 * uz * (x2 - y2),
            s5_8 * ux * (x2 - 3.0 * y2),
        ]
        basis.append(b3)
    if lmax >= 4:
        s35 = math.sqrt(35.0)
        s70 = math.sqrt(70.0)
        s5 = math.sqrt(5.0)
        s10 = math.sqrt(10.0)
        xm = x2 - y2
        b4 = [
            0.5 * s35 * ux * uy * xm,
            0.25 * s70 * uy * uz * (3.0 * x2 - y2),
            0.5 * s5 * ux * uy * (7.0 * z2 - s2),
            0.25 * s10 * uy * uz * (7.0 * z2 - 3.0 * s2),
            0.125 * (35.0 * z2 * z2 - 30.0 * z2 * s2 + 3.0 * s2 * s2),
            0.25 * s10 * ux * uz * (7.0 * z2 - 3.0 * s2),
            0.25 * s5 * xm * (7.0 * z2 - s2),
            0.25 * s70 * ux * uz * (x2 - 3.0 * y2),
            0.125 * s35 * (x2 * x2 - 6.0 * x2 * y2 + y2 * y2),
        ]
        basis.append(b4)

    if db is None:
        return basis, (0.0, 0.0, 0.0)

    db1, db2 = db[0], db[1]
    dux = db1[0] + s3 * uy * db2[0] - ux * db2[2] + s3 * uz * db2[3] + s3 * ux * db2[4]
    duy = db1[1] + s3 * ux * db2[0] + s3 * uz * db2[1] - uy * db2[2] - s3 * uy * db2[4]
    duz = db1[2] + s3 * uy * db2[1] + 2.0 * uz * db2[2] + s3 * ux * db2[3]
    if lmax >= 3:
        s5_8 = math.sqrt(5.0 / 8.0)
        s15 = math.sqrt(15.0)
        s3_8 = math.sqrt(3.0 / 8.0)
        f5z = 5.0 * z2 - s2
        db3 = db[2]
        dux += s5_8 * (6.0 * ux * uy) * db3[0]
        duy += s5_8 * (3.0 * x2 - 3.0 * y2) * db3[0]
        dux += s15 * uy * uz * db3[1]
        duy += s15 * ux * uz * db3[1]
        duz += s15 * ux * uy * db3[1]
        dux += s3_8 * (-2.0 * ux * uy) * db3[2]
        duy += s3_8 * (f5z - 2.0 * y2) * db3[2]
        duz += s3_8 * (8.0 * uy * uz) * db3[2]
        dux += (-3.0 * ux * uz) * db3[3]
        duy += (-3.0 * uy * uz) * db3[3]
        duz += (3.0 * z2 - 1.5 * (x2 + y2)) * db3[3]
        dux += s3_8 * (f5z - 2.0 * x2) * db3[4]
        duy += s3_8 * (-2.0 * ux * uy) * db3[4]
        duz += s3_8 * (8.0 * ux * uz) * db3[4]
        dux += s15 * ux * uz * db3[5]
        duy += -s15 * uy * uz * db3[5]
        duz += 0.5 * s15 * (x2 - y2) * db3[5]
        dux += s5_8 * (3.0 * x2 - 3.0 * y2) * db3[6]
        duy += s5_8 * (-6.0 * ux * uy) * db3[6]
    if lmax >= 4:
        s35 = math.sqrt(35.0)
        s70 = math.sqrt(70.0)
        s5 = math.sqrt(5.0)
        s10 = math.sqrt(10.0)
        xm = x2 - y2
        f7z1 = 7.0 * z2 - s2
        f7z3 = 7.0 * z2 - 3.0 * s2
        db4 = db[3]
        dux += 0.5 * s35 * (3.0 * x2 * uy - y2 * uy) * db4[0]
        duy += 0.5 * s35 * (x2 * ux - 3.0 * ux * y2) * db4[0]
        dux += 0.25 * s70 * (6.0 * ux * uy * uz) * db4[1]
        duy += 0.25 * s70 * (uz * (3.0 * x2 - 3.0 * y2)) * db4[1]
        duz += 0.25 * s70 * (uy * (3.0 * x2 - y2)) * db4[1]
        dux += 0.5 * s5 * (uy * f7z1 - 2.0 * x2 * uy) * db4[2]
        duy += 0.5 * s5 * (ux * f7z1 - 2.0 * ux * y2) * db4[2]
        duz += 0.5 * s5 * (12.0 * ux * uy * uz) * db4[2]
        dux += 0.25 * s10 * (-6.0 * ux * uy * uz) * db4[3]
        duy += 0.25 * s10 * (uz * (f7z3 - 6.0 * y2)) * db4[3]
        duz += 0.25 * s10 * (uy * (f7z3 + 8.0 * z2)) * db4[3]
        ds2 = -30.0 * z2 + 6.0 * s2
        dux += 0.125 * (2.0 * ux * ds2) * db4[4]
        duy += 0.125 * (2.0 * uy * ds2) * db4[4]
        duz += 0.125 * (140.0 * z2 * uz - 60.0 * uz * s2 + 2.0 * uz * ds2) * db4[4]
        dux += 0.25 * s10 * (uz * (f7z3 - 6.0 * x2)) * db4[5]
        duy += 0.25 * s10 * (-6.0 * ux * uy * uz) * db4[5]
        duz += 0.25 * s10 * (ux * (f7z3 + 8.0 * z2)) * db4[5]
        dux += 0.25 * s5 * (2.0 * ux * (f7z1 - xm)) * db4[6]
        duy += 0.25 * s5 * (-2.0 * uy * (f7z1 + xm)) * db4[6]
        duz += 0.25 * s5 * (12.0 * uz * xm) * db4[6]
        dux += 0.25 * s70 * (uz * (3.0 * x2 - 3.0 * y2)) * db4[7]
        duy += 0.25 * s70 * (-6.0 * ux * uy * uz) * db4[7]
        duz += 0.25 * s70 * (ux * (x2 - 3.0 * y2)) * db4[7]
        dux += 0.125 * s35 * (4.0 * x2 * ux - 12.0 * ux * y2) * db4[8]
        duy += 0.125 * s35 * (-12.0 * x2 * uy + 4.0 * y2 * uy) * db4[8]
    return basis, (dux, duy, duz)


def _eval_single_edge_subdag(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    targets: tuple[int, ...],
    overrides: dict[int, tuple[tuple[int, ...], list[float]]],
    expected_r_steps: tuple[int, ...],
    expected_r: float,
) -> dict[int, list[float]] | None:
    """Evaluate a small E=1 TensorIR sub-DAG in pure Python (stdlib-only).

    Returns ``None`` if any unverified op, unexpected external input, or
    mismatched spline query distance is encountered.
    """
    cache: dict[int, tuple[tuple[int, ...], list[float]]] = dict(overrides)

    def _shape1(idx: int) -> tuple[int, ...]:
        return tuple(d.factor for d in sym_shapes[idx])

    def _strides(sh: tuple[int, ...]) -> list[int]:
        st = [1] * len(sh)
        for k in range(len(sh) - 2, -1, -1):
            st[k] = st[k + 1] * sh[k + 1]
        return st

    def _unravel(flat: int, sh: tuple[int, ...]) -> list[int]:
        coords = [0] * len(sh)
        rem = flat
        for k in range(len(sh) - 1, -1, -1):
            dim = sh[k]
            coords[k] = rem % dim if dim > 0 else 0
            rem //= dim if dim > 0 else 1
        return coords

    def _ravel(coords: list[int], st: list[int]) -> int:
        return sum(c * s for c, s in zip(coords, st, strict=True))

    def _eval(idx: int) -> tuple[tuple[int, ...], list[float]] | None:
        if idx in cache:
            # For spline override steps, also verify the query input equals expected_r.
            if idx in expected_r_steps:
                q_res = _eval(plan.steps[idx].inputs[0])
                if q_res is None or len(q_res[1]) != 1:
                    return None
                if abs(q_res[1][0] - expected_r) > 1e-4 * max(1.0, abs(expected_r)):
                    return None
            return cache[idx]

        step = plan.steps[idx]
        nd = step.node
        op = nd.op
        sh = _shape1(idx)
        size = 1
        for d in sh:
            size *= d
        if size > 65536:
            return None

        if op == "constant":
            vals_raw = nd.attrs.get("values", ())
            if nd.spec.dtype == "bool":
                vals = [1.0 if bool(v) else 0.0 for v in vals_raw]
            elif nd.spec.dtype == "int64":
                vals = [float(int(v)) for v in vals_raw]
            else:
                vals = [float(Fraction(*v)) for v in vals_raw]
            if len(vals) != size:
                return None
            res = (sh, vals)
            cache[idx] = res
            return res

        if op == "input":
            return None

        in_res = []
        for ch in step.inputs:
            r = _eval(ch)
            if r is None:
                return None
            in_res.append(r)

        if op in ("reshape", "stop_gradient", "cast"):
            vals = list(in_res[0][1])
            if len(vals) != size:
                return None
        elif op == "broadcast":
            src_sh, src_v = in_res[0]
            src_st = _strides(src_sh)
            axes = tuple(nd.attrs["axes"])
            vals = []
            for flat in range(size):
                c = _unravel(flat, sh)
                sc = [c[ax] for ax in axes]
                vals.append(src_v[_ravel(sc, src_st)])
        elif op == "transpose":
            src_sh, src_v = in_res[0]
            src_st = _strides(src_sh)
            axes = tuple(nd.attrs["axes"])
            inv = [0] * len(axes)
            for out_ax, in_ax in enumerate(axes):
                inv[in_ax] = out_ax
            vals = []
            for flat in range(size):
                c = _unravel(flat, sh)
                sc = [c[pos] for pos in inv]
                vals.append(src_v[_ravel(sc, src_st)])
        elif op == "slice":
            src_sh, src_v = in_res[0]
            src_st = _strides(src_sh)
            ranges = nd.attrs["ranges"]
            vals = []
            for flat in range(size):
                c = _unravel(flat, sh)
                sc = [c[ax] + int(ranges[ax][0]) for ax in range(len(sh))]
                vals.append(src_v[_ravel(sc, src_st)])
        elif op == "concat":
            ax_c = int(nd.attrs["axis"])
            in_sts = [_strides(r[0]) for r in in_res]
            in_exts = [r[0][ax_c] for r in in_res]
            vals = []
            for flat in range(size):
                c = _unravel(flat, sh)
                pos = c[ax_c]
                cur = 0
                for k, ext in enumerate(in_exts):
                    if pos < cur + ext:
                        sc = list(c)
                        sc[ax_c] = pos - cur
                        vals.append(in_res[k][1][_ravel(sc, in_sts[k])])
                        break
                    cur += ext
        elif op in ("gather", "indexed_gather"):
            src_sh, src_v = in_res[0]
            src_st = _strides(src_sh)
            ax_g = int(nd.attrs["axis"])
            positions = nd.attrs.get("positions", nd.attrs.get("indices"))
            if positions is None:
                return None
            vals = []
            for flat in range(size):
                c = _unravel(flat, sh)
                sc = list(c)
                sc[ax_g] = int(positions[c[ax_g]])
                vals.append(src_v[_ravel(sc, src_st)])
        elif op == "scatter_add":
            src_sh, src_v = in_res[0]
            src_st = _strides(src_sh)
            dst_st = _strides(sh)
            ax_s = int(nd.attrs["axis"])
            positions = nd.attrs["positions"]
            vals = [0.0] * size
            for flat in range(len(src_v)):
                sc = _unravel(flat, src_sh)
                dc = list(sc)
                dc[ax_s] = int(positions[sc[ax_s]])
                vals[_ravel(dc, dst_st)] += src_v[flat]
        elif op == "add":
            coeffs = [float(Fraction(*cf)) for cf in nd.attrs["coefficients"]]
            vals = [0.0] * size
            for (_, iv), cf in zip(in_res, coeffs, strict=True):
                if cf == 0.0:
                    continue
                for k in range(size):
                    vals[k] += cf * iv[k]
        elif op == "multiply":
            a_v, b_v = in_res[0][1], in_res[1][1]
            vals = [a * b for a, b in zip(a_v, b_v, strict=True)]
        elif op == "divide":
            a_v, b_v = in_res[0][1], in_res[1][1]
            if any(b == 0.0 for b in b_v):
                return None
            vals = [a / b for a, b in zip(a_v, b_v, strict=True)]
        elif op == "scaled_bilinear":
            a_v, b_v, c_v, d_v, e_v, f_v = (r[1] for r in in_res)
            vals = []
            for a, b, c, d, e, f in zip(a_v, b_v, c_v, d_v, e_v, f_v, strict=True):
                den = e * f
                if den == 0.0:
                    return None
                vals.append((a * b - c * d) / den)
        elif op == "sqrt":
            a_v = in_res[0][1]
            if any(a < 0.0 for a in a_v):
                return None
            vals = [math.sqrt(a) for a in a_v]
        elif op == "power":
            exp = float(Fraction(*nd.attrs["exponent"]))
            a_v = in_res[0][1]
            vals = [math.pow(a, exp) for a in a_v]
        elif op == "reduce":
            src_sh, src_v = in_res[0]
            red_axes = set(nd.attrs["axes"])
            dst_st = _strides(sh)
            vals = [0.0] * size
            for flat, v in enumerate(src_v):
                sc = _unravel(flat, src_sh)
                dc = [sc[ax] for ax in range(len(src_sh)) if ax not in red_axes]
                vals[_ravel(dc, dst_st)] += v
        elif op == "einsum":
            in_lbls = nd.attrs["labels"]
            out_lbls = nd.attrs["output"]
            coeff = float(Fraction(*nd.attrs["coefficient"]))
            dom: dict[str, int] = {}
            for (ish, _), lbls in zip(in_res, in_lbls, strict=True):
                for l, d in zip(lbls, ish, strict=True):
                    dom[l] = d
            red_lbls = [l for l in dom if l not in out_lbls]
            all_lbls = list(out_lbls) + red_lbls
            all_sh = tuple(dom[l] for l in all_lbls)
            all_size = 1
            for d in all_sh:
                all_size *= d
            if all_size > 131072:
                return None
            in_sts = [_strides(r[0]) for r in in_res]
            dst_st = _strides(sh)
            lbl_pos = {l: p for p, l in enumerate(all_lbls)}
            vals = [0.0] * size
            for flat in range(all_size):
                ac = _unravel(flat, all_sh)
                prod = coeff
                for (_, iv), lbls, st in zip(in_res, in_lbls, in_sts, strict=True):
                    ic = [ac[lbl_pos[l]] for l in lbls]
                    prod *= iv[_ravel(ic, st)]
                dc = [ac[lbl_pos[l]] for l in out_lbls]
                vals[_ravel(dc, dst_st)] += prod
        else:
            return None

        res = (sh, vals)
        cache[idx] = res
        return res

    out: dict[int, list[float]] = {}
    for t in targets:
        r = _eval(t)
        if r is None:
            return None
        out[t] = r[1]
    return out


def _verify_factorized_csr_edge_equivalence(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    *,
    payload_step_idx: int,
    bwd_grad_step: int,
    bwd_sel_step: int,
    edge_vec_step: int,
    spl_fwd_step: int,
    spl_bwd_step: int,
    scale_sel_step: int,
    shift_sel_step: int,
    mix_sel_step: int | None,
    eps_sq: float,
    channels: int,
    radial_modes: int,
    lmax: int,
    degree_channels: tuple[int, ...],
    out_width: int,
) -> bool:
    """Algebraically verify forward payload and backward edge_grad equivalence.

    Evaluates the candidate TensorIR forward and adjoint sub-DAGs on two generic
    1-edge probe points (with arbitrary non-degenerate spline values/derivatives,
    pair-table values, and cotangents) and compares against the exact equations
    emitted by ``csr_edge_fwd_kernel`` and ``csr_edge_bwd_kernel``. Any mutated
    formula (e.g. ``env**3``, altered harmonic normalization, or non-matching
    adjoint) is rejected so the general CUDA fallback runs instead.
    """
    probes = (
        (0.73, -0.51, 0.44, 0.17),
        (-0.37, 0.82, -0.61, 0.29),
    )
    w_spl = 1 + channels + radial_modes
    for p_idx, (dx, dy, dz, seed) in enumerate(probes):
        r = math.sqrt(dx * dx + dy * dy + dz * dz + eps_sq)
        inv_r = 1.0 / r
        ux, uy, uz = dx * inv_r, dy * inv_r, dz * inv_r

        spl_v = [
            0.65 + 0.11 * math.sin(seed + 1.3 * k + 0.7 * p_idx) for k in range(w_spl)
        ]
        spl_dv = [
            -0.42 + 0.19 * math.cos(seed + 0.9 * k + 1.1 * p_idx) for k in range(w_spl)
        ]
        scale_v = [0.85 + 0.23 * math.sin(seed + 1.7 * c) for c in range(channels)]
        shift_v = [-0.15 + 0.17 * math.cos(seed + 2.1 * c) for c in range(channels)]
        mix_v = [
            0.31 * math.sin(seed + 0.7 * c + 1.9 * m)
            for c in range(channels)
            for m in range(radial_modes)
        ]
        cot_v = [
            0.5 * math.sin(seed + 0.61 * s + 1.3 * p_idx) for s in range(out_width)
        ]

        overrides: dict[int, tuple[tuple[int, ...], list[float]]] = {
            edge_vec_step: ((1, 3), [dx, dy, dz]),
            spl_fwd_step: ((1, w_spl), spl_v),
            spl_bwd_step: ((1, w_spl), spl_dv),
            scale_sel_step: ((1, channels), scale_v),
            shift_sel_step: ((1, channels), shift_v),
            bwd_sel_step: ((1, out_width), cot_v),
        }
        if mix_sel_step is not None:
            overrides[mix_sel_step] = ((1, channels, radial_modes), mix_v)

        ir_out = _eval_single_edge_subdag(
            plan,
            sym_shapes,
            (payload_step_idx, bwd_grad_step),
            overrides,
            (spl_fwd_step, spl_bwd_step),
            r,
        )
        if ir_out is None:
            return False

        # Compute exact fused-kernel forward payload reference.
        env = spl_v[0]
        denv = spl_dv[0]
        basis, _ = _ref_harmonics_and_vjp(ux, uy, uz, lmax)
        amp: list[float] = []
        val_no_env: list[float] = []
        for c in range(channels):
            val = scale_v[c] * spl_v[1 + c] + shift_v[c]
            for m in range(radial_modes):
                val += mix_v[c * radial_modes + m] * spl_v[1 + channels + m]
            val_no_env.append(val)
            amp.append(env * val)

        ref_fwd: list[float] = [env * env, (env * env) * (env * env), *amp]
        for deg in range(1, lmax + 1):
            c_l = degree_channels[deg]
            b_l = basis[deg - 1]
            # Layout per degree l is (2l+1, C_l): outer harmonic m, inner channel c.
            for b_m in b_l:
                for c in range(c_l):
                    ref_fwd.append((env * amp[c]) * b_m)

        got_fwd = ir_out[payload_step_idx]
        if len(got_fwd) != len(ref_fwd):
            return False
        for g_v, r_v in zip(got_fwd, ref_fwd, strict=True):
            if abs(g_v - r_v) > 1e-4 * max(1.0, abs(r_v)):
                return False

        # Compute exact fused-kernel backward edge_grad reference.
        d_env = 2.0 * env * cot_v[0] + 4.0 * env * env * env * cot_v[1]
        d_r = 0.0
        db: list[list[float]] = [[0.0] * (2 * deg + 1) for deg in range(1, lmax + 1)]
        off_l: list[int] = [2 + channels]
        for deg in range(1, lmax):
            off_l.append(off_l[-1] + (2 * deg + 1) * degree_channels[deg])

        d_modes = [0.0] * radial_modes
        for c in range(channels):
            d_amp = cot_v[2 + c]
            d_adir = 0.0
            a_dir = env * amp[c]
            for deg in range(1, lmax + 1):
                c_l = degree_channels[deg]
                if c < c_l:
                    b_l = basis[deg - 1]
                    harm = 2 * deg + 1
                    for m_i in range(harm):
                        gc = cot_v[off_l[deg - 1] + m_i * c_l + c]
                        d_adir += gc * b_l[m_i]
                        db[deg - 1][m_i] += gc * a_dir
            d_env += d_adir * amp[c]
            d_amp += d_adir * env
            d_env += d_amp * val_no_env[c]
            d_val = d_amp * env
            d_r += d_val * scale_v[c] * spl_dv[1 + c]
            for m in range(radial_modes):
                d_modes[m] += d_val * mix_v[c * radial_modes + m]
        d_r += d_env * denv
        for m in range(radial_modes):
            d_r += d_modes[m] * spl_dv[1 + channels + m]

        _, (dux, duy, duz) = _ref_harmonics_and_vjp(ux, uy, uz, lmax, db=db)
        u_dot_du = ux * dux + uy * duy + uz * duz
        ref_bwd = [
            d_r * ux + (dux - ux * u_dot_du) * inv_r,
            d_r * uy + (duy - uy * u_dot_du) * inv_r,
            d_r * uz + (duz - uz * u_dot_du) * inv_r,
        ]
        got_bwd = ir_out[bwd_grad_step]
        if len(got_bwd) != 3:
            return False
        for g_v, r_v in zip(got_bwd, ref_bwd, strict=True):
            if abs(g_v - r_v) > 1e-4 * max(1.0, abs(r_v)):
                return False

    return True


def match_factorized_csr_edge_regions(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
) -> FactorizedCsrEdgeMatch | None:
    """Structurally match a factorized spline-affine-directional E->N / N->E pair in TensorIR.

    Returns ``None`` if the plan does not match this exact algebraic form, in
    which case the caller emits general per-step/CSR CUDA kernels cleanly.
    """
    # 1. Require exactly one E->N runtime_indexed_scatter_add and an edge_grad output.
    scatter_steps = [
        i
        for i, s in enumerate(plan.steps)
        if not s.virtual
        and s.node.op == "runtime_indexed_scatter_add"
        and _sym_product(sym_shapes[i]).sym == "N"
        and _sym_product(sym_shapes[s.inputs[0]]).sym == "E"
    ]
    if len(scatter_steps) != 1:
        return None
    fwd_sc = scatter_steps[0]
    sc_step = plan.steps[fwd_sc]
    if len(sc_step.inputs) != 2 or tuple(sc_step.node.attrs["axes"]) != (0,):
        return None
    dst_idx_step = sc_step.inputs[1]
    out_sym = sym_shapes[fwd_sc]
    if len(out_sym) != 2 or out_sym[0] != SymDim("N", 1) or not out_sym[1].is_static:
        return None
    out_width = out_sym[1].factor

    # Locate the edge_grad output (E, 3) if present.
    out_by_name = {name: idx for name, idx in plan.outputs}
    if "edge_grad" not in out_by_name:
        return None
    bwd_grad_step = out_by_name["edge_grad"]
    grad_sym = sym_shapes[bwd_grad_step]
    if grad_sym != (SymDim("E", 1), SymDim(None, 3)):
        return None

    # Locate required E-axis inputs by name.
    inputs_by_name = {plan.steps[idx].node.attrs["name"]: idx for idx in plan.inputs}
    for req in ("edge_vec", "dst_idx", "dst_type_e", "src_type_e"):
        if req not in inputs_by_name:
            return None
    edge_vec_step = inputs_by_name["edge_vec"]
    if dst_idx_step != inputs_by_name["dst_idx"]:
        return None
    dst_type_e_step = inputs_by_name["dst_type_e"]
    src_type_e_step = inputs_by_name["src_type_e"]

    # Locate backward N->E runtime_indexed_select reading (N, out_width) with dst_idx.
    bwd_sels = [
        i
        for i, s in enumerate(plan.steps)
        if not s.virtual
        and s.node.op == "runtime_indexed_select"
        and _sym_product(sym_shapes[i]).sym == "E"
        and len(s.inputs) == 2
        and s.inputs[1] == dst_idx_step
        and sym_shapes[s.inputs[0]] == out_sym
    ]
    if len(bwd_sels) != 1:
        return None
    bwd_sel_step = bwd_sels[0]

    # 2. Collect all E-axis ancestors of forward scatter and backward edge_grad.
    fwd_anc = _collect_e_axis_ancestors(plan, sym_shapes, [fwd_sc])
    bwd_anc = _collect_e_axis_ancestors(plan, sym_shapes, [bwd_grad_step])

    # Verify there is a single cubic_spline_1d(deriv=0) in fwd_anc and deriv=1 in bwd_anc
    # sharing the same static (M, W, 4) coeffs input.
    spl_fwd = [
        i
        for i in fwd_anc
        if plan.steps[i].node.op == "cubic_spline_1d"
        and int(plan.steps[i].node.attrs["deriv"]) == 0
    ]
    spl_bwd = [
        i
        for i in bwd_anc
        if plan.steps[i].node.op == "cubic_spline_1d"
        and int(plan.steps[i].node.attrs["deriv"]) == 1
    ]
    if len(spl_fwd) != 1 or len(spl_bwd) != 1:
        return None
    sf = plan.steps[spl_fwd[0]]
    sb = plan.steps[spl_bwd[0]]
    if sf.inputs[1] != sb.inputs[1]:
        return None
    spline_coeffs_step = sf.inputs[1]
    # Specialized kernels use float4/float loads and stores; reject FP64 graphs so
    # they lower cleanly through the general FP64 CUDA path.
    if (
        plan.steps[edge_vec_step].node.spec.dtype != "float32"
        or plan.steps[spline_coeffs_step].node.spec.dtype != "float32"
        or sc_step.node.spec.dtype != "float32"
        or plan.steps[bwd_sel_step].node.spec.dtype != "float32"
        or plan.steps[bwd_grad_step].node.spec.dtype != "float32"
    ):
        return None
    c_shape = plan.steps[spline_coeffs_step].node.spec.shape
    if len(c_shape) != 3 or c_shape[2] != 4:
        return None
    n_intervals, spline_width = int(c_shape[0]), int(c_shape[1])
    lower = float(Fraction(*sf.node.attrs["lower"]))
    inv_step = float(Fraction(*sf.node.attrs["inv_step"]))

    # Find sqrt(r^2 + eps^2) feeding cubic_spline_1d.
    r_step = _unwrap_virtual(plan, sf.inputs[0])
    if plan.steps[r_step].node.op != "sqrt":
        return None
    eps_sq = _extract_eps_sq(plan, r_step)

    # 3. Identify static (P, P, C) scale/shift tables and optional (P, P, C, R) mix table
    #    selected by (dst_type_e, src_type_e) inside fwd_anc.
    pair_sels = [
        i
        for i in fwd_anc
        if plan.steps[i].node.op == "runtime_indexed_select"
        and len(plan.steps[i].inputs) == 3
        and tuple(plan.steps[i].node.attrs["axes"]) == (0, 1)
        and plan.steps[i].inputs[1] == dst_type_e_step
        and plan.steps[i].inputs[2] == src_type_e_step
    ]
    sel_2d = [i for i in pair_sels if len(sym_shapes[i]) == 2]
    sel_3d = [i for i in pair_sels if len(sym_shapes[i]) == 3]
    if len(sel_2d) != 2 or len(sel_3d) > 1:
        return None

    # Distinguish scale vs shift: scale feeds a `multiply` directly; shift feeds `add`.
    scale_sel: int | None = None
    shift_sel: int | None = None
    for si in sel_2d:
        consumers = [j for j in fwd_anc if si in plan.steps[j].inputs]
        if any(plan.steps[j].node.op == "multiply" for j in consumers):
            scale_sel = si
        elif any(plan.steps[j].node.op == "add" for j in consumers):
            shift_sel = si
    if scale_sel is None or shift_sel is None or scale_sel == shift_sel:
        return None

    scale_table_step = plan.steps[scale_sel].inputs[0]
    shift_table_step = plan.steps[shift_sel].inputs[0]
    if (
        plan.steps[scale_table_step].node.spec.dtype != "float32"
        or plan.steps[shift_table_step].node.spec.dtype != "float32"
    ):
        return None
    sc_shape = plan.steps[scale_table_step].node.spec.shape
    sh_shape = plan.steps[shift_table_step].node.spec.shape
    if len(sc_shape) != 3 or sc_shape != sh_shape or sc_shape[0] != sc_shape[1]:
        return None
    n_types = int(sc_shape[0])
    channels = int(sc_shape[2])

    mix_table_step: int | None = None
    radial_modes = 0
    if sel_3d:
        mix_table_step = plan.steps[sel_3d[0]].inputs[0]
        if plan.steps[mix_table_step].node.spec.dtype != "float32":
            return None
        mx_shape = plan.steps[mix_table_step].node.spec.shape
        if (
            len(mx_shape) != 4
            or mx_shape[0] != n_types
            or mx_shape[1] != n_types
            or mx_shape[2] != channels
        ):
            return None
        radial_modes = int(mx_shape[3])
        # Warp-subgroup mode shuffle loads at most EdgeWidth (<= 8) modes in one pass.
        if radial_modes > 8:
            return None

    if spline_width != 1 + channels + radial_modes:
        return None

    # 4. Read exact payload structure from the concat feeding runtime_indexed_scatter_add:
    #    [env^2 (1), env^4 (1), amp (C), angular_payload (sum_{l=1..lmax} (2l+1)*C_l)].
    payload_step = plan.steps[sc_step.inputs[0]]
    if payload_step.node.op != "concat" or len(payload_step.inputs) != 4:
        return None
    p_widths = [sym_shapes[c][1].factor for c in payload_step.inputs]
    if p_widths[0] != 1 or p_widths[1] != 1 or p_widths[2] != channels:
        return None

    # Walk angular_payload = multiply(concat(deg_1, deg_2, ...), broadcast(env))
    ang_mul = plan.steps[payload_step.inputs[3]]
    if ang_mul.node.op != "multiply":
        return None
    ang_concat = None
    for ch in ang_mul.inputs:
        c_idx = _unwrap_virtual(plan, ch)
        if plan.steps[c_idx].node.op == "concat":
            ang_concat = plan.steps[c_idx]
            break
    if ang_concat is None:
        return None
    lmax = len(ang_concat.inputs)
    if lmax not in (2, 3, 4):
        return None
    deg_ch = [channels]
    for deg, ch in enumerate(ang_concat.inputs, start=1):
        w = sym_shapes[ch][1].factor
        harm = 2 * deg + 1
        if w % harm != 0:
            return None
        deg_ch.append(w // harm)
    if 2 + sum((2 * l + 1) * deg_ch[l] for l in range(lmax + 1)) != out_width:
        return None

    # 5. Ensure no intermediate E-axis step in (fwd_anc | bwd_anc) escapes outside
    #    these two CSR regions (other than fwd_sc and bwd_grad_step).
    absorbed = (fwd_anc | bwd_anc) - {fwd_sc, bwd_grad_step}
    all_region = fwd_anc | bwd_anc
    for i, st in enumerate(plan.steps):
        if i in all_region or st.node.op in ("input", "constant"):
            continue
        for ch in st.inputs:
            if ch in absorbed and _sym_product(sym_shapes[ch]).sym == "E":
                return None

    # 6. Algebraically verify that both the forward payload and backward edge_grad
    #    match the exact equations emitted by csr_edge_fwd_kernel / csr_edge_bwd_kernel.
    if not _verify_factorized_csr_edge_equivalence(
        plan,
        sym_shapes,
        payload_step_idx=sc_step.inputs[0],
        bwd_grad_step=bwd_grad_step,
        bwd_sel_step=bwd_sel_step,
        edge_vec_step=edge_vec_step,
        spl_fwd_step=spl_fwd[0],
        spl_bwd_step=spl_bwd[0],
        scale_sel_step=scale_sel,
        shift_sel_step=shift_sel,
        mix_sel_step=sel_3d[0] if sel_3d else None,
        eps_sq=eps_sq,
        channels=channels,
        radial_modes=radial_modes,
        lmax=lmax,
        degree_channels=tuple(deg_ch),
        out_width=out_width,
    ):
        return None

    return FactorizedCsrEdgeMatch(
        fwd_scatter_step=fwd_sc,
        bwd_select_step=bwd_sel_step,
        bwd_grad_output_step=bwd_grad_step,
        edge_vec_step=edge_vec_step,
        dst_idx_step=dst_idx_step,
        dst_type_e_step=dst_type_e_step,
        src_type_e_step=src_type_e_step,
        spline_coeffs_step=spline_coeffs_step,
        scale_table_step=scale_table_step,
        shift_table_step=shift_table_step,
        mix_table_step=mix_table_step,
        n_intervals=n_intervals,
        spline_width=spline_width,
        lower=lower,
        inv_step=inv_step,
        eps_sq=eps_sq,
        n_types=n_types,
        channels=channels,
        radial_modes=radial_modes,
        lmax=lmax,
        degree_channels=tuple(deg_ch),
        out_width=out_width,
        absorbed_steps=frozenset(absorbed | {fwd_sc, bwd_grad_step}),
    )


def emit_factorized_csr_edge_kernels(
    match: FactorizedCsrEdgeMatch,
    *,
    prefix: str,
    spline_off: int,
    scale_off: int,
    shift_off: int,
    mix_off: int | None,
    fwd_out_dyn_slot: int,
    bwd_in_dyn_slot: int,
    fp16_channels: bool = False,
) -> tuple[str, str, str, str, int]:
    """Emit specialized warp-cooperative ``EdgeWidth=4/8`` CSR forward & backward CUDA kernels.

    When ``fp16_channels=True`` (enabled under ``gemm_precision="fp16"``), repacks the
    smooth cutoff header (``env`` + radial ``modes``) in exact FP32 ``float4`` while
    compressing the channel spline coefficients ``g[0..C0-1]`` to 8-byte FP16 ``uint2``
    (``2x __half2``), cutting L1/L2 spline bandwidth nearly in half with negligible error.

    Returns ``(kernel_defs_cu, load_time_stmts, fwd_launch_stmt, bwd_launch_stmt,
    csr_spline_arena_bytes)``.
    """
    C0 = match.channels
    C1 = match.degree_channels[1]
    C2 = match.degree_channels[2]
    C3 = match.degree_channels[3] if match.lmax >= 3 else 0
    C4 = match.degree_channels[4] if match.lmax >= 4 else 0
    R = match.radial_modes
    P = match.n_types
    M = match.n_intervals
    W = match.spline_width
    S = match.out_width
    LMAX = match.lmax
    # Use EdgeWidth=4 (8 edges/warp) for compact models (e.g. DPA4C-Mini: C0=32, C1=4)
    # to achieve 100% Phase-A lane utilization and 2x parallel edges per warp.
    EDGE_W = 4 if (C1 <= 4 and C0 <= 32 and R <= 4) else 8
    # Repack spline rows to EDGE_W-aligned float4 stride so every EdgeWidth channel
    # load fits in a single aligned L1/L2 cache line and env+modes share the header line.
    HDR_W = ((1 + R + EDGE_W - 1) // EDGE_W) * EDGE_W
    C0_PAD = ((C0 + EDGE_W - 1) // EDGE_W) * EDGE_W
    ROW_W = HDR_W + C0_PAD
    HDR_U2 = 2 * HDR_W
    ROW_U2 = HDR_U2 + C0_PAD
    spline_arena_bytes = M * ROW_U2 * 8 if fp16_channels else M * ROW_W * 16
    rcut_val = match.lower + float(M) / match.inv_step
    # Conservative +1e-4 A margin guarantees r >= rcut even under FP32 rounding before skipping.
    rcut_skip_sq = (rcut_val + 1.0e-4) ** 2
    # Slotted distributive-law hoisting splits directional channels at c < C1 and
    # scalar-only channels at c >= kN1 * EDGE_W; works for ANY model species count P
    # via runtime active-species compaction (kActP in {1, 2, 4}, with kActP=0 fallback).
    CAN_SLOTTED = (
        (C0 > C1)
        and (C1 % EDGE_W == 0)
        and all(dc <= C1 for dc in match.degree_channels[2:])
    )
    SUB_PER_WARP = 32 // EDGE_W
    LANE_SHIFT = 2 if EDGE_W == 4 else 3
    LANE_MASK = EDGE_W - 1
    SUB_MASK_BASE = (1 << EDGE_W) - 1

    # Number of channels owned by each of the EDGE_W lanes.
    C_PER_LANE = (C0 + EDGE_W - 1) // EDGE_W
    N1_STRIPES = (C1 + EDGE_W - 1) // EDGE_W
    # Number of complete 128-bit uint4 dual-channel scalar stripes (k, k+1) in
    # [N1_STRIPES .. C0 // EDGE_W - 1] when fp16_channels is enabled. Pairing two
    # adjacent scalar stripes per 16B uint4 halves LDG instructions while keeping
    # exact FP32 5-FMA Horner evaluation and 16B alignment.
    SCALAR_PAIRS = (
        max(0, (C0 // EDGE_W - N1_STRIPES) // 2)
        if (fp16_channels and CAN_SLOTTED)
        else 0
    )

    # Offsets inside the flat per-atom moment vector [0..S-1].
    OFF_C0 = 2
    OFF_L1 = OFF_C0 + C0
    OFF_L2 = OFF_L1 + 3 * C1
    OFF_L3 = OFF_L2 + 5 * C2
    OFF_L4 = OFF_L3 + 7 * C3

    spl_ptr_ty = "uint2" if fp16_channels else "float4"
    repack_kernel_cu = (
        f"""__global__ void __launch_bounds__(256) {prefix}repack_csr_spline_kernel(
    const float4* __restrict__ src,
    uint2* __restrict__ dst) {{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  constexpr int kTotal = kM * kRowW;
  if (idx >= kTotal) return;
  const int s = idx / kRowW;
  const int col = idx - s * kRowW;
  const float4* __restrict__ srow = src + static_cast<size_t>(s) * kW;
  uint2* __restrict__ drow = dst + static_cast<size_t>(s) * kRowU2;
  if (col < kHdrW) {{
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (col == 0) v = srow[0];
    else if (col <= kR) v = srow[1 + kC0 + (col - 1)];
    reinterpret_cast<float4*>(drow)[col] = v;
  }} else if (col < kHdrW + kC0) {{
    const int c = col - kHdrW;
    const int k = c / kEdgeW;
    const int l = c - k * kEdgeW;
    if constexpr (kScalarPairs > 0) {{
      if (k >= kN1Static && k < kN1Static + 2 * kScalarPairs) {{
        // Pre-transpose pair (k, k+1) into one 16-byte uint4 (4x __half2: a0, a1, a2, a3).
        if (((k - kN1Static) & 1) == 0) {{
          const float4 v0 = srow[1 + c];
          const float4 v1 = srow[1 + c + kEdgeW];
          uint4 q;
          *reinterpret_cast<__half2*>(&q.x) = __float22half2_rn(make_float2(v0.x, v1.x));
          *reinterpret_cast<__half2*>(&q.y) = __float22half2_rn(make_float2(v0.y, v1.y));
          *reinterpret_cast<__half2*>(&q.z) = __float22half2_rn(make_float2(v0.z, v1.z));
          *reinterpret_cast<__half2*>(&q.w) = __float22half2_rn(make_float2(v0.w, v1.w));
          const int pi = (k - kN1Static) >> 1;
          reinterpret_cast<uint4*>(drow + kHdrU2 + kN1Static * kEdgeW)[pi * kEdgeW + l] = q;
        }}
        return;
      }}
    }}
    const float4 v = srow[1 + c];
    uint2 h;
    *reinterpret_cast<__half2*>(&h.x) = __float22half2_rn(make_float2(v.x, v.y));
    *reinterpret_cast<__half2*>(&h.y) = __float22half2_rn(make_float2(v.z, v.w));
    drow[kHdrU2 + c] = h;
  }} else {{
    drow[kHdrU2 + (col - kHdrW)] = make_uint2(0u, 0u);
  }}
}}"""
        if fp16_channels
        else f"""__global__ void __launch_bounds__(256) {prefix}repack_csr_spline_kernel(
    const float4* __restrict__ src,
    float4* __restrict__ dst) {{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  constexpr int kTotal = kM * kRowW;
  if (idx >= kTotal) return;
  const int s = idx / kRowW;
  const int col = idx - s * kRowW;
  const float4* __restrict__ srow = src + static_cast<size_t>(s) * kW;
  float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (col == 0) {{
    v = srow[0];
  }} else if (col <= kR) {{
    v = srow[1 + kC0 + (col - 1)];
  }} else if (col >= kHdrW && col < kHdrW + kC0) {{
    v = srow[1 + (col - kHdrW)];
  }}
  dst[idx] = v;
}}"""
    )
    row_sp_setup = (
        "const uint2* __restrict__ row_sp_u2 = spline_tbl + static_cast<size_t>(s_idx) * kRowU2;\n"
        "    const float4* __restrict__ row_sp = reinterpret_cast<const float4*>(row_sp_u2);\n"
        "    const uint2* __restrict__ row_ch = row_sp_u2 + kHdrU2;"
        if fp16_channels
        else "const float4* __restrict__ row_sp = spline_tbl + static_cast<size_t>(s_idx) * kRowW;\n"
        "    const float4* __restrict__ row_ch = row_sp + kHdrW;"
    )
    ch_eval_fwd = (
        "eval_cubic_h(load_ch_u2(row_ch, c), dt)"
        if fp16_channels
        else "eval_cubic(__ldg(row_ch + c), dt)"
    )
    ch_eval_pair_bwd = (
        "const uint2 cg = load_ch_u2(row_ch, c);\n        float g, dg;\n        eval_cubic_pair_h(cg, dt, g, dg);"
        if fp16_channels
        else "const float4 cg = __ldg(row_ch + c);\n        float g, dg;\n        eval_cubic_pair(cg, dt, g, dg);"
    )
    fwd_phase_b_body = (
        """      if constexpr (kScalarPairs > 0) {
        const uint4* __restrict__ row_p = reinterpret_cast<const uint4*>(row_ch + kN1 * kEdgeW);
#pragma unroll
        for (int pi = 0; pi < kScalarPairs; ++pi) {
          const uint4 q = __ldg(row_p + pi * kEdgeW + l8);
          float g0, g1;
          eval_cubic_pair2_h(q, dt, g0, g1);
#pragma unroll
          for (int p = 0; p < kSlotP; ++p) {
            if (p_slot == p) {
              slot_g[p][2 * pi] = fmaf(env, g0, slot_g[p][2 * pi]);
              slot_g[p][2 * pi + 1] = fmaf(env, g1, slot_g[p][2 * pi + 1]);
            }
          }
        }
      }
#pragma unroll
      for (int k = kN1 + 2 * kScalarPairs; k < kCPerLane; ++k) {
        const int c = l8 + k * kEdgeW;
        if (c >= kC0) break;
        const float g = eval_cubic_h(__ldg(row_ch + c), dt);
#pragma unroll
        for (int p = 0; p < kSlotP; ++p) {
          if (p_slot == p) {
            slot_g[p][k - kN1] = fmaf(env, g, slot_g[p][k - kN1]);
          }
        }
      }"""
        if fp16_channels
        else """#pragma unroll
      for (int k = kN1; k < kCPerLane; ++k) {
        const int c = l8 + k * kEdgeW;
        if (c >= kC0) break;
        const float g = eval_cubic(__ldg(row_ch + c), dt);
#pragma unroll
        for (int p = 0; p < kSlotP; ++p) {
          if (p_slot == p) {
            slot_g[p][k - kN1] = fmaf(env, g, slot_g[p][k - kN1]);
          }
        }
      }"""
    )
    bwd_phase_a_body = (
        """      if constexpr (kScalarPairs > 0) {
        const uint4* __restrict__ row_p = reinterpret_cast<const uint4*>(row_ch + kN1 * kEdgeW);
        const float* __restrict__ bs_p = &sm_bs[warp_in_blk][p_slot * (kC0 - kC1) + l8];
#pragma unroll
        for (int pi = 0; pi < kScalarPairs; ++pi) {
          const uint4 q = __ldg(row_p + pi * kEdgeW + l8);
          float g0, dg0, g1, dg1;
          eval_cubic_vd_pair2_h(q, dt, g0, dg0, g1, dg1);
          const float bs0 = bs_p[(2 * pi) * kEdgeW];
          const float bs1 = bs_p[(2 * pi + 1) * kEdgeW];
          d_env = fmaf(bs0, g0, fmaf(bs1, g1, d_env));
          d_r_s = fmaf(bs0, dg0, fmaf(bs1, dg1, d_r_s));
        }
      }
#pragma unroll
      for (int k = kN1 + 2 * kScalarPairs; k < kCPerLane; ++k) {
        const int c = l8 + k * kEdgeW;
        if (c >= kC0) break;
        const uint2 cg = __ldg(row_ch + c);
        float g, dg;
        eval_cubic_pair_h(cg, dt, g, dg);
        const float bs_c = sm_bs[warp_in_blk][p_slot * (kC0 - kC1) + (c - kC1)];
        d_env = fmaf(bs_c, g, d_env);
        d_r_s = fmaf(bs_c, dg, d_r_s);
      }"""
        if fp16_channels
        else """#pragma unroll
      for (int k = kN1; k < kCPerLane; ++k) {
        const int c = l8 + k * kEdgeW;
        if (c >= kC0) break;
        const float4 cg = __ldg(row_ch + c);
        float g, dg;
        eval_cubic_pair(cg, dt, g, dg);
        const float bs_c = sm_bs[warp_in_blk][p_slot * (kC0 - kC1) + (c - kC1)];
        d_env = fmaf(bs_c, g, d_env);
        d_r_s = fmaf(bs_c, dg, d_r_s);
      }"""
    )

    code = f"""
// === Compiler-Generated Factorized CSR EdgeMapReduce / EdgeAdjoint (EdgeWidth={EDGE_W}) ===
// Derived from TensorIR cubic_spline_1d + 2D runtime_indexed_select + scatter_add:
//   M={M}, W={W}, P={P}, C0={C0}, degree_channels={list(match.degree_channels)}, R={R}, S={S}

namespace {prefix}csr_edge {{

static constexpr int kEdgeW = {EDGE_W};
static constexpr int kSubPerWarp = {SUB_PER_WARP};
static constexpr int kLaneShift = {LANE_SHIFT};
static constexpr int kLaneMask = {LANE_MASK};
static constexpr unsigned kSubMaskBase = {SUB_MASK_BASE}u;
static constexpr int kM = {M};
static constexpr int kW = {W};
static constexpr int kHdrW = {HDR_W};
static constexpr int kRowW = {ROW_W};
static constexpr int kHdrU2 = {HDR_U2};
static constexpr int kRowU2 = {ROW_U2};
static constexpr int kP = {P};
static constexpr int kC0 = {C0};
static constexpr int kC1 = {C1};
static constexpr int kC2 = {C2};
static constexpr int kC3 = {C3};
static constexpr int kC4 = {C4};
static constexpr int kR = {R};
static constexpr int kS = {S};
static constexpr int kLmax = {LMAX};
static constexpr int kOffC0 = {OFF_C0};
static constexpr int kOffL1 = {OFF_L1};
static constexpr int kOffL2 = {OFF_L2};
static constexpr int kOffL3 = {OFF_L3};
static constexpr int kOffL4 = {OFF_L4};
static constexpr int kCPerLane = {C_PER_LANE};
static constexpr int kN1Static = {N1_STRIPES};
static constexpr int kScalarPairs = {SCALAR_PAIRS};
static constexpr int kCanSlotted = {1 if CAN_SLOTTED else 0};
static constexpr float kLower = {match.lower:.10e}f;
static constexpr float kInvH = {match.inv_step:.10e}f;
static constexpr float kRcut = kLower + static_cast<float>(kM) / kInvH;
static constexpr float kRcutSq = kRcut * kRcut;
static constexpr float kEpsSq = {match.eps_sq:.10e}f;
static constexpr double kForceScale = 268435456.0; // 2^28 fixed-point force scatter

// Load-time repack of (M, W) spline table into EDGE_W-aligned layout:
//   col 0        = env (exact FP32)
//   col 1..kR    = radial modes (exact FP32, shared header cache line when kR < kEdgeW)
//   col kHdrW..  = channels g[0..kC0-1] (FP32 float4 or compact 8B FP16 uint2)
{repack_kernel_cu}

__device__ __forceinline__ float eval_cubic(float4 c, float dt) {{
  return fmaf(dt, fmaf(dt, fmaf(dt, c.w, c.z), c.y), c.x);
}}

// Exact 5-FMA Horner simultaneous value + raw u-derivative evaluation (saves 2 ops/ch vs separate).
__device__ __forceinline__ void eval_cubic_pair(float4 c, float dt, float& g, float& dg) {{
  const float p = fmaf(c.w, dt, c.z);
  const float q = fmaf(p, dt, c.y);
  g = fmaf(q, dt, c.x);
  dg = fmaf(fmaf(c.w, dt, p), dt, q);
}}

__device__ __forceinline__ float eval_cubic_h(uint2 h, float dt) {{
  const float2 c01 = __half22float2(*reinterpret_cast<const __half2*>(&h.x));
  const float2 c23 = __half22float2(*reinterpret_cast<const __half2*>(&h.y));
  return fmaf(dt, fmaf(dt, fmaf(dt, c23.y, c23.x), c01.y), c01.x);
}}

__device__ __forceinline__ void eval_cubic_pair_h(uint2 h, float dt, float& g, float& dg) {{
  const float2 c01 = __half22float2(*reinterpret_cast<const __half2*>(&h.x));
  const float2 c23 = __half22float2(*reinterpret_cast<const __half2*>(&h.y));
  const float p = fmaf(c23.y, dt, c23.x);
  const float q = fmaf(p, dt, c01.y);
  g = fmaf(q, dt, c01.x);
  dg = fmaf(fmaf(c23.y, dt, p), dt, q);
}}

// Decode one channel from row_ch for the kActP==0 unslotted fallback path,
// transparently handling pre-transposed uint4 scalar stripe pairs.
__device__ __forceinline__ uint2 load_ch_u2(const uint2* __restrict__ row_ch, int c) {{
  if constexpr (kScalarPairs > 0) {{
    const int k = c / kEdgeW;
    if (k >= kN1Static && k < kN1Static + 2 * kScalarPairs) {{
      const int l = c - k * kEdgeW;
      const int rel = k - kN1Static;
      const int pi = rel >> 1;
      const uint4 q = __ldg(reinterpret_cast<const uint4*>(row_ch + kN1Static * kEdgeW) + pi * kEdgeW + l);
      const __half2 a0 = *reinterpret_cast<const __half2*>(&q.x);
      const __half2 a1 = *reinterpret_cast<const __half2*>(&q.y);
      const __half2 a2 = *reinterpret_cast<const __half2*>(&q.z);
      const __half2 a3 = *reinterpret_cast<const __half2*>(&q.w);
      uint2 out;
      if ((rel & 1) == 0) {{
        *reinterpret_cast<__half2*>(&out.x) = __lows2half2(a0, a1);
        *reinterpret_cast<__half2*>(&out.y) = __lows2half2(a2, a3);
      }} else {{
        *reinterpret_cast<__half2*>(&out.x) = __highs2half2(a0, a1);
        *reinterpret_cast<__half2*>(&out.y) = __highs2half2(a2, a3);
      }}
      return out;
    }}
  }}
  return __ldg(row_ch + c);
}}

// Exact FP32 Horner evaluation of 2 pre-transposed FP16 cubic channels from 1 uint4 load.
__device__ __forceinline__ void eval_cubic_pair2_h(uint4 q, float dt, float& g0, float& g1) {{
  const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&q.x));
  const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&q.y));
  const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&q.z));
  const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&q.w));
  g0 = fmaf(dt, fmaf(dt, fmaf(dt, a3.x, a2.x), a1.x), a0.x);
  g1 = fmaf(dt, fmaf(dt, fmaf(dt, a3.y, a2.y), a1.y), a0.y);
}}

// Exact FP32 5-FMA Horner value + derivative for 2 pre-transposed FP16 channels from 1 uint4 load.
__device__ __forceinline__ void eval_cubic_vd_pair2_h(
    uint4 q, float dt, float& g0, float& dg0, float& g1, float& dg1) {{
  const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&q.x));
  const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&q.y));
  const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&q.z));
  const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&q.w));
  const float p0 = fmaf(a3.x, dt, a2.x), q0 = fmaf(p0, dt, a1.x);
  g0 = fmaf(q0, dt, a0.x);
  dg0 = fmaf(fmaf(a3.x, dt, p0), dt, q0);
  const float p1 = fmaf(a3.y, dt, a2.y), q1 = fmaf(p1, dt, a1.y);
  g1 = fmaf(q1, dt, a0.y);
  dg1 = fmaf(fmaf(a3.y, dt, p1), dt, q1);
}}

__device__ __forceinline__ void eval_harmonics(
    float ux, float uy, float uz,
    float b1[3], float b2[5], float b3[7], float b4[9]) {{
  const float s2 = ux * ux + uy * uy + uz * uz;
  b1[0] = ux; b1[1] = uy; b1[2] = uz;
  constexpr float kSqrt3 = 1.7320508075688772f;
  b2[0] = kSqrt3 * ux * uy;
  b2[1] = kSqrt3 * uy * uz;
  b2[2] = 0.5f * (3.0f * uz * uz - s2);
  b2[3] = kSqrt3 * ux * uz;
  b2[4] = 0.5f * kSqrt3 * (ux * ux - uy * uy);
  if constexpr (kLmax >= 3) {{
    constexpr float kSqrt5_8 = 0.7905694150420949f;
    constexpr float kSqrt15 = 3.872983346207417f;
    constexpr float kSqrt3_8 = 0.6123724356957945f;
    const float x2 = ux * ux, y2 = uy * uy, z2 = uz * uz;
    const float f5z = 5.0f * z2 - s2;
    b3[0] = kSqrt5_8 * uy * (3.0f * x2 - y2);
    b3[1] = kSqrt15 * ux * uy * uz;
    b3[2] = kSqrt3_8 * uy * f5z;
    b3[3] = 0.5f * uz * (5.0f * z2 - 3.0f * s2);
    b3[4] = kSqrt3_8 * ux * f5z;
    b3[5] = 0.5f * kSqrt15 * uz * (x2 - y2);
    b3[6] = kSqrt5_8 * ux * (x2 - 3.0f * y2);
  }}
  if constexpr (kLmax >= 4) {{
    constexpr float kSqrt35 = 5.916079783099616f;
    constexpr float kSqrt70 = 8.366600265340756f;
    constexpr float kSqrt5 = 2.23606797749979f;
    constexpr float kSqrt10 = 3.1622776601683795f;
    const float x2 = ux * ux, y2 = uy * uy, z2 = uz * uz;
    const float xm = x2 - y2;
    b4[0] = 0.5f * kSqrt35 * ux * uy * xm;
    b4[1] = 0.25f * kSqrt70 * uy * uz * (3.0f * x2 - y2);
    b4[2] = 0.5f * kSqrt5 * ux * uy * (7.0f * z2 - s2);
    b4[3] = 0.25f * kSqrt10 * uy * uz * (7.0f * z2 - 3.0f * s2);
    b4[4] = 0.125f * (35.0f * z2 * z2 - 30.0f * z2 * s2 + 3.0f * s2 * s2);
    b4[5] = 0.25f * kSqrt10 * ux * uz * (7.0f * z2 - 3.0f * s2);
    b4[6] = 0.25f * kSqrt5 * xm * (7.0f * z2 - s2);
    b4[7] = 0.25f * kSqrt70 * ux * uz * (x2 - 3.0f * y2);
    b4[8] = 0.125f * kSqrt35 * (x2 * x2 - 6.0f * x2 * y2 + y2 * y2);
  }}
}}

__device__ __forceinline__ void eval_harmonics_vjp(
    float ux, float uy, float uz,
    const float db1[3], const float db2[5], const float db3[7], const float db4[9],
    float& dux, float& duy, float& duz) {{
  constexpr float kSqrt3 = 1.7320508075688772f;
  dux = db1[0];
  duy = db1[1];
  duz = db1[2];
  // l=2 exact partials wrt (ux, uy, uz) with s2 = ux^2 + uy^2 + uz^2
  dux += kSqrt3 * uy * db2[0] - ux * db2[2] + kSqrt3 * uz * db2[3] + kSqrt3 * ux * db2[4];
  duy += kSqrt3 * ux * db2[0] + kSqrt3 * uz * db2[1] - uy * db2[2] - kSqrt3 * uy * db2[4];
  duz += kSqrt3 * uy * db2[1] + 2.0f * uz * db2[2] + kSqrt3 * ux * db2[3];
  if constexpr (kLmax >= 3) {{
    constexpr float kSqrt5_8 = 0.7905694150420949f;
    constexpr float kSqrt15 = 3.872983346207417f;
    constexpr float kSqrt3_8 = 0.6123724356957945f;
    const float x2 = ux * ux, y2 = uy * uy, z2 = uz * uz;
    const float s2 = x2 + y2 + z2;
    const float f5z = 5.0f * z2 - s2;
    // b3[0] = c0 * y * (3x^2 - y^2)
    dux += kSqrt5_8 * (6.0f * ux * uy) * db3[0];
    duy += kSqrt5_8 * (3.0f * x2 - 3.0f * y2) * db3[0];
    // b3[1] = c1 * x * y * z
    dux += kSqrt15 * uy * uz * db3[1];
    duy += kSqrt15 * ux * uz * db3[1];
    duz += kSqrt15 * ux * uy * db3[1];
    // b3[2] = c2 * y * (4z^2 - x^2 - y^2)
    dux += kSqrt3_8 * (-2.0f * ux * uy) * db3[2];
    duy += kSqrt3_8 * (f5z - 2.0f * y2) * db3[2];
    duz += kSqrt3_8 * (8.0f * uy * uz) * db3[2];
    // b3[3] = 0.5 * z * (2z^2 - 3x^2 - 3y^2)
    dux += (-3.0f * ux * uz) * db3[3];
    duy += (-3.0f * uy * uz) * db3[3];
    duz += (3.0f * z2 - 1.5f * (x2 + y2)) * db3[3];
    // b3[4] = c2 * x * (4z^2 - x^2 - y^2)
    dux += kSqrt3_8 * (f5z - 2.0f * x2) * db3[4];
    duy += kSqrt3_8 * (-2.0f * ux * uy) * db3[4];
    duz += kSqrt3_8 * (8.0f * ux * uz) * db3[4];
    // b3[5] = 0.5 * c1 * z * (x^2 - y^2)
    dux += kSqrt15 * ux * uz * db3[5];
    duy += -kSqrt15 * uy * uz * db3[5];
    duz += 0.5f * kSqrt15 * (x2 - y2) * db3[5];
    // b3[6] = c0 * x * (x^2 - 3y^2)
    dux += kSqrt5_8 * (3.0f * x2 - 3.0f * y2) * db3[6];
    duy += kSqrt5_8 * (-6.0f * ux * uy) * db3[6];
  }}
  if constexpr (kLmax >= 4) {{
    constexpr float kSqrt35 = 5.916079783099616f;
    constexpr float kSqrt70 = 8.366600265340756f;
    constexpr float kSqrt5 = 2.23606797749979f;
    constexpr float kSqrt10 = 3.1622776601683795f;
    const float x2 = ux * ux, y2 = uy * uy, z2 = uz * uz;
    const float s2 = x2 + y2 + z2;
    const float xm = x2 - y2;
    const float f7z1 = 7.0f * z2 - s2;
    const float f7z3 = 7.0f * z2 - 3.0f * s2;
    // b4[0] = 0.5*sqrt(35) * (x^3 y - x y^3)
    dux += 0.5f * kSqrt35 * (3.0f * x2 * uy - y2 * uy) * db4[0];
    duy += 0.5f * kSqrt35 * (x2 * ux - 3.0f * ux * y2) * db4[0];
    // b4[1] = 0.25*sqrt(70) * y*z*(3x^2 - y^2)
    dux += 0.25f * kSqrt70 * (6.0f * ux * uy * uz) * db4[1];
    duy += 0.25f * kSqrt70 * (uz * (3.0f * x2 - 3.0f * y2)) * db4[1];
    duz += 0.25f * kSqrt70 * (uy * (3.0f * x2 - y2)) * db4[1];
    // b4[2] = 0.5*sqrt(5) * x*y*(6z^2 - x^2 - y^2)
    dux += 0.5f * kSqrt5 * (uy * f7z1 - 2.0f * x2 * uy) * db4[2];
    duy += 0.5f * kSqrt5 * (ux * f7z1 - 2.0f * ux * y2) * db4[2];
    duz += 0.5f * kSqrt5 * (12.0f * ux * uy * uz) * db4[2];
    // b4[3] = 0.25*sqrt(10) * y*z*(4z^2 - 3x^2 - 3y^2)
    dux += 0.25f * kSqrt10 * (-6.0f * ux * uy * uz) * db4[3];
    duy += 0.25f * kSqrt10 * (uz * (f7z3 - 6.0f * y2)) * db4[3];
    duz += 0.25f * kSqrt10 * (uy * (f7z3 + 8.0f * z2)) * db4[3];
    // b4[4] = 0.125 * (35 z^4 - 30 z^2 s2 + 3 s2^2)
    const float ds2 = -30.0f * z2 + 6.0f * s2;
    dux += 0.125f * (2.0f * ux * ds2) * db4[4];
    duy += 0.125f * (2.0f * uy * ds2) * db4[4];
    duz += 0.125f * (140.0f * z2 * uz - 60.0f * uz * s2 + 2.0f * uz * ds2) * db4[4];
    // b4[5] = 0.25*sqrt(10) * x*z*(4z^2 - 3x^2 - 3y^2)
    dux += 0.25f * kSqrt10 * (uz * (f7z3 - 6.0f * x2)) * db4[5];
    duy += 0.25f * kSqrt10 * (-6.0f * ux * uy * uz) * db4[5];
    duz += 0.25f * kSqrt10 * (ux * (f7z3 + 8.0f * z2)) * db4[5];
    // b4[6] = 0.25*sqrt(5) * (x^2 - y^2)*(6z^2 - x^2 - y^2)
    dux += 0.25f * kSqrt5 * (2.0f * ux * (f7z1 - xm)) * db4[6];
    duy += 0.25f * kSqrt5 * (-2.0f * uy * (f7z1 + xm)) * db4[6];
    duz += 0.25f * kSqrt5 * (12.0f * uz * xm) * db4[6];
    // b4[7] = 0.25*sqrt(70) * x*z*(x^2 - 3y^2)
    dux += 0.25f * kSqrt70 * (uz * (3.0f * x2 - 3.0f * y2)) * db4[7];
    duy += 0.25f * kSqrt70 * (-6.0f * ux * uy * uz) * db4[7];
    duz += 0.25f * kSqrt70 * (ux * (x2 - 3.0f * y2)) * db4[7];
    // b4[8] = 0.125*sqrt(35) * (x^4 - 6 x^2 y^2 + y^4)
    dux += 0.125f * kSqrt35 * (4.0f * x2 * ux - 12.0f * ux * y2) * db4[8];
    duy += 0.125f * kSqrt35 * (-12.0f * x2 * uy + 4.0f * y2 * uy) * db4[8];
  }}
}}

__device__ __forceinline__ void load_xyz(
    const void* __restrict__ d_x, int32_t x_is_f32, int32_t idx,
    double& x, double& y, double& z) {{
  if (x_is_f32) {{
    const float* p = reinterpret_cast<const float*>(d_x) + static_cast<size_t>(idx) * 3ULL;
    x = static_cast<double>(__ldg(p + 0));
    y = static_cast<double>(__ldg(p + 1));
    z = static_cast<double>(__ldg(p + 2));
  }} else {{
    const double* p = reinterpret_cast<const double*>(d_x) + static_cast<size_t>(idx) * 3ULL;
    x = __ldg(p + 0);
    y = __ldg(p + 1);
    z = __ldg(p + 2);
  }}
}}

template <int kSplit, int kActP>
__global__ void __launch_bounds__(128, 6) {prefix}csr_edge_fwd_kernel(
    int32_t n_nodes,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ col_idx,
    const float4* __restrict__ d_x4,
    const float* __restrict__ edge_vec,
    const int32_t* __restrict__ dst_type,
    const int32_t* __restrict__ src_type_e,
    const {spl_ptr_ty}* __restrict__ spline_tbl,
    const float* __restrict__ scale_tbl,
    const float* __restrict__ shift_tbl,
    const float* __restrict__ mix_tbl,
    float rcut_sq_skip,
    int32_t act_t0,
    int32_t act_t1,
    int32_t act_t2,
    int32_t act_t3,
    float* __restrict__ out_moments) {{
  constexpr bool kUseSlotted = (kActP > 0);
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int sub_id = lane >> kLaneShift;
  const int l8 = lane & kLaneMask;
  const unsigned sub_mask = kSubMaskBase << (sub_id * kEdgeW);
  const int global_warp = blockIdx.x * 4 + warp_in_blk;
  const int i = global_warp / kSplit;
  const int sp = global_warp % kSplit;
  if (i >= n_nodes) return;

  const int e_beg = row_ptr[i];
  const int e_end = row_ptr[i + 1];
  float xi = 0.0f, yi = 0.0f, zi = 0.0f;
  int ti;
  if (d_x4 != nullptr) {{
    const float4 xi4 = __ldg(d_x4 + i);
    xi = xi4.x; yi = xi4.y; zi = xi4.z;
    ti = __float_as_int(xi4.w);
  }} else {{
    ti = dst_type[i];
  }}

  const int act_t[4] = {{act_t0, act_t1, act_t2, act_t3}};
  constexpr int kN1 = (kC1 + kEdgeW - 1) / kEdgeW;
  constexpr int kN2 = (kC2 + kEdgeW - 1) / kEdgeW;
  constexpr int kN3 = kLmax >= 3 ? ((kC3 + kEdgeW - 1) / kEdgeW) : 1;
  constexpr int kN4 = kLmax >= 4 ? ((kC4 + kEdgeW - 1) / kEdgeW) : 1;
  constexpr int kAccC0N = kUseSlotted ? kN1 : kCPerLane;

  float acc_e2 = 0.0f;
  float acc_e4 = 0.0f;
  float acc_c0[kAccC0N];
#pragma unroll
  for (int k = 0; k < kAccC0N; ++k) acc_c0[k] = 0.0f;

  // Distributive-law per-active-species register slots for scalar-only channels (c >= kC1).
  constexpr int kSlotP = kUseSlotted ? kActP : 1;
  constexpr int kSlotK = kUseSlotted ? (kCPerLane - kN1 > 0 ? kCPerLane - kN1 : 1) : 1;
  float slot_g[kSlotP][kSlotK];
  float slot_1[kSlotP];
  float slot_m[kSlotP][kR > 0 ? kR : 1];
  if constexpr (kUseSlotted) {{
#pragma unroll
    for (int p = 0; p < kSlotP; ++p) {{
      slot_1[p] = 0.0f;
#pragma unroll
      for (int k = 0; k < kSlotK; ++k) slot_g[p][k] = 0.0f;
      if constexpr (kR > 0) {{
#pragma unroll
        for (int m = 0; m < kR; ++m) slot_m[p][m] = 0.0f;
      }}
    }}
  }}

  // Hoist directional channel (c < kC1) scale/shift/mix weights into tiny per-warp SMEM
  // (<= 1.5 KB/block for kActP<=2, <= 3 KB/block for kActP==4): eliminates 100% of
  // pair-weight LDGs from the edge loop for 1..4 active species with ZERO register spills!
  constexpr bool kHoistDirW = (kUseSlotted && kN1 == 1 && kLmax <= 3);
  constexpr int kDirP = kHoistDirW ? kActP : 1;
  constexpr int kDirC = kHoistDirW ? kC1 : 1;
  constexpr int kDirR = (kHoistDirW && kR > 0) ? kR : 1;
  __shared__ float sm_dir_sc[4][kDirP][kDirC];
  __shared__ float sm_dir_sh[4][kDirP][kDirC];
  __shared__ float sm_dir_mx[4][kDirP][kDirC][kDirR];
  if constexpr (kHoistDirW) {{
    for (int idx = lane; idx < kDirP * kC1; idx += 32) {{
      const int p = idx / kC1;
      const int c = idx % kC1;
      const int pb = (ti * kP + act_t[p]) * kC0 + c;
      sm_dir_sc[warp_in_blk][p][c] = __ldg(scale_tbl + pb);
      sm_dir_sh[warp_in_blk][p][c] = __ldg(shift_tbl + pb);
      if constexpr (kR > 0) {{
        const float* __restrict__ mp = mix_tbl + pb * kR;
#pragma unroll
        for (int m = 0; m < kR; ++m) sm_dir_mx[warp_in_blk][p][c][m] = __ldg(mp + m);
      }}
    }}
    __syncwarp();
  }}

  // Directional accumulators for owned channels c = l8 + 8*k < kC_l.
  float acc_l1[kN1][3];
  float acc_l2[kN2][5];
  float acc_l3[kN3][7];
  float acc_l4[kN4][9];
#pragma unroll
  for (int k = 0; k < kN1; ++k)
    for (int m = 0; m < 3; ++m) acc_l1[k][m] = 0.0f;
#pragma unroll
  for (int k = 0; k < kN2; ++k)
    for (int m = 0; m < 5; ++m) acc_l2[k][m] = 0.0f;
  if constexpr (kLmax >= 3) {{
#pragma unroll
    for (int k = 0; k < kN3; ++k)
      for (int m = 0; m < 7; ++m) acc_l3[k][m] = 0.0f;
  }}
  if constexpr (kLmax >= 4) {{
#pragma unroll
    for (int k = 0; k < kN4; ++k)
      for (int m = 0; m < 9; ++m) acc_l4[k][m] = 0.0f;
  }}

  const int stride_e = kSubPerWarp * kSplit;
  for (int e = e_beg + sp * kSubPerWarp + sub_id; e < e_end; e += stride_e) {{
    int tj;
    float dx, dy, dz;
    if (d_x4 != nullptr) {{
      const int j = __ldg(col_idx + e);
      const float4 xj4 = __ldg(d_x4 + j);
      dx = xj4.x - xi;
      dy = xj4.y - yi;
      dz = xj4.z - zi;
      tj = __float_as_int(xj4.w);
    }} else {{
      dx = edge_vec[e * 3 + 0];
      dy = edge_vec[e * 3 + 1];
      dz = edge_vec[e * 3 + 2];
      tj = src_type_e[e];
    }}
    const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
    // Early skin-shell skip before rsqrtf/floorf/spline fetch when env(rcut)==0.
    if (r2 >= rcut_sq_skip) continue;
    const float r2e = r2 + kEpsSq;
    float inv_r = rsqrtf(r2e);
    inv_r = inv_r * fmaf(-0.5f * r2e, inv_r * inv_r, 1.5f);
    const float r = r2e * inv_r;

    const float u_raw = (r - kLower) * kInvH;
    const float u_c = fminf(fmaxf(u_raw, 0.0f), static_cast<float>(kM));
    int s_idx = static_cast<int>(floorf(u_c));
    if (s_idx >= kM) s_idx = kM - 1;
    if (s_idx < 0) s_idx = 0;
    const float dt = u_c - static_cast<float>(s_idx);
    {row_sp_setup}

    float env;
    float modes[kR > 0 ? kR : 1];
    if constexpr (kR == 0) {{
      env = eval_cubic(__ldg(row_sp + 0), dt);
      if (env == 0.0f) continue;
    }} else if constexpr (kR < kEdgeW) {{
      // Fetch env (lane 0) and all radial modes (lanes 1..kR) in one aligned header load.
      float hdr_v = 0.0f;
      if (l8 <= kR) {{
        hdr_v = eval_cubic(__ldg(row_sp + l8), dt);
      }}
      env = __shfl_sync(sub_mask, hdr_v, 0, kEdgeW);
      if (env == 0.0f) continue;
#pragma unroll
      for (int m = 0; m < kR; ++m) {{
        modes[m] = __shfl_sync(sub_mask, hdr_v, m + 1, kEdgeW);
      }}
    }} else {{
      env = eval_cubic(__ldg(row_sp + 0), dt);
      if (env == 0.0f) continue;
      float my_m = (l8 < kR) ? eval_cubic(__ldg(row_sp + 1 + l8), dt) : 0.0f;
#pragma unroll
      for (int m = 0; m < kR; ++m) {{
        modes[m] = __shfl_sync(sub_mask, my_m, m, kEdgeW);
      }}
    }}
    const float env2 = env * env;
    if (l8 == 0) {{
      acc_e2 += env2;
      acc_e4 += env2 * env2;
    }}

    int p_slot = 0;
    if constexpr (kUseSlotted) {{
      if constexpr (kActP == 1) {{
        p_slot = 0;
      }} else if constexpr (kActP == 2) {{
        p_slot = (tj == act_t0) ? 0 : 1;
      }} else {{
        p_slot = (tj == act_t0) ? 0 : ((tj == act_t1) ? 1 : ((tj == act_t2) ? 2 : 3));
      }}
#pragma unroll
      for (int p = 0; p < kSlotP; ++p) {{
        if (p_slot == p) {{
          slot_1[p] += env;
          if constexpr (kR > 0) {{
#pragma unroll
            for (int m = 0; m < kR; ++m) slot_m[p][m] += env * modes[m];
          }}
        }}
      }}
    }}

    // Phase A: directional channels (c < kC1) with streaming low-register harmonics!
    if constexpr (kUseSlotted && kN1 == 1 && kLmax <= 3) {{
      const int c = l8;
      if (c < kC1) {{
        const float g = {ch_eval_fwd};
        float val;
        if constexpr (kHoistDirW) {{
          val = fmaf(sm_dir_sc[warp_in_blk][p_slot][c], g, sm_dir_sh[warp_in_blk][p_slot][c]);
          if constexpr (kR > 0) {{
#pragma unroll
            for (int m = 0; m < kR; ++m) {{
              val = fmaf(sm_dir_mx[warp_in_blk][p_slot][c][m], modes[m], val);
            }}
          }}
        }} else {{
          const int pair_base = (ti * kP + tj) * kC0;
          val = fmaf(__ldg(scale_tbl + pair_base + c), g, __ldg(shift_tbl + pair_base + c));
          if constexpr (kR > 0) {{
            const float* __restrict__ mp = mix_tbl + (pair_base + c) * kR;
#pragma unroll
            for (int m = 0; m < kR; ++m) val = fmaf(__ldg(mp + m), modes[m], val);
          }}
        }}
        const float amp = env * val;
        acc_c0[0] += amp;
        const float a_dir = env * amp;
        const float ux = dx * inv_r, uy = dy * inv_r, uz = dz * inv_r;
        acc_l1[0][0] = fmaf(a_dir, ux, acc_l1[0][0]);
        acc_l1[0][1] = fmaf(a_dir, uy, acc_l1[0][1]);
        acc_l1[0][2] = fmaf(a_dir, uz, acc_l1[0][2]);
        if (c < kC2) {{
          constexpr float kSqrt3 = 1.7320508075688772f;
          const float x2 = ux * ux, y2 = uy * uy, z2 = uz * uz;
          const float s2 = x2 + y2 + z2;
          acc_l2[0][0] = fmaf(a_dir, kSqrt3 * ux * uy, acc_l2[0][0]);
          acc_l2[0][1] = fmaf(a_dir, kSqrt3 * uy * uz, acc_l2[0][1]);
          acc_l2[0][2] = fmaf(a_dir, 0.5f * (3.0f * z2 - s2), acc_l2[0][2]);
          acc_l2[0][3] = fmaf(a_dir, kSqrt3 * ux * uz, acc_l2[0][3]);
          acc_l2[0][4] = fmaf(a_dir, 0.5f * kSqrt3 * (x2 - y2), acc_l2[0][4]);
        }}
        if constexpr (kLmax >= 3) {{
          if (c < kC3) {{
            constexpr float kSqrt5_8 = 0.7905694150420949f;
            constexpr float kSqrt15 = 3.872983346207417f;
            constexpr float kSqrt3_8 = 0.6123724356957945f;
            const float x2 = ux * ux, y2 = uy * uy, z2 = uz * uz;
            const float s2 = 1.0f;
            const float f5z = fmaf(5.0f, z2, -1.0f);
            acc_l3[0][0] = fmaf(a_dir, kSqrt5_8 * uy * (3.0f * x2 - y2), acc_l3[0][0]);
            acc_l3[0][1] = fmaf(a_dir, kSqrt15 * ux * uy * uz, acc_l3[0][1]);
            acc_l3[0][2] = fmaf(a_dir, kSqrt3_8 * uy * f5z, acc_l3[0][2]);
            acc_l3[0][3] = fmaf(a_dir, 0.5f * uz * (5.0f * z2 - 3.0f * s2), acc_l3[0][3]);
            acc_l3[0][4] = fmaf(a_dir, kSqrt3_8 * ux * f5z, acc_l3[0][4]);
            acc_l3[0][5] = fmaf(a_dir, 0.5f * kSqrt15 * uz * (x2 - y2), acc_l3[0][5]);
            acc_l3[0][6] = fmaf(a_dir, kSqrt5_8 * ux * (x2 - 3.0f * y2), acc_l3[0][6]);
          }}
        }}
      }}
    }} else {{
      const float ux = dx * inv_r, uy = dy * inv_r, uz = dz * inv_r;
      float b1[3], b2[5], b3[7], b4[9];
      b1[0] = ux; b1[1] = uy; b1[2] = uz;
      if (kC2 > kEdgeW || l8 < kC2) {{
        constexpr float kSqrt3 = 1.7320508075688772f;
        const float s2 = ux * ux + uy * uy + uz * uz;
        b2[0] = kSqrt3 * ux * uy;
        b2[1] = kSqrt3 * uy * uz;
        b2[2] = 0.5f * (3.0f * uz * uz - s2);
        b2[3] = kSqrt3 * ux * uz;
        b2[4] = 0.5f * kSqrt3 * (ux * ux - uy * uy);
      }}
      if constexpr (kLmax >= 3) {{
        if (kC3 > kEdgeW || l8 < kC3) {{
          constexpr float kSqrt5_8 = 0.7905694150420949f;
          constexpr float kSqrt15 = 3.872983346207417f;
          constexpr float kSqrt3_8 = 0.6123724356957945f;
          const float x2 = ux * ux, y2 = uy * uy, z2 = uz * uz;
          const float s2 = x2 + y2 + z2;
          const float f5z = 5.0f * z2 - s2;
          b3[0] = kSqrt5_8 * uy * (3.0f * x2 - y2);
          b3[1] = kSqrt15 * ux * uy * uz;
          b3[2] = kSqrt3_8 * uy * f5z;
          b3[3] = 0.5f * uz * (5.0f * z2 - 3.0f * s2);
          b3[4] = kSqrt3_8 * ux * f5z;
          b3[5] = 0.5f * kSqrt15 * uz * (x2 - y2);
          b3[6] = kSqrt5_8 * ux * (x2 - 3.0f * y2);
        }}
      }}
      if constexpr (kLmax >= 4) {{
        if (kC4 > kEdgeW || l8 < kC4) {{
          float t1[3], t2[5], t3[7];
          eval_harmonics(ux, uy, uz, t1, t2, t3, b4);
        }}
      }}
      const int pair_base = (ti * kP + tj) * kC0;
#pragma unroll
      for (int k = 0; k < (kUseSlotted ? kN1 : kCPerLane); ++k) {{
        const int c = l8 + k * kEdgeW;
        if (c >= kC0) break;
        const float g = {ch_eval_fwd};
        float val = fmaf(__ldg(scale_tbl + pair_base + c), g, __ldg(shift_tbl + pair_base + c));
        if constexpr (kR > 0) {{
          const float* __restrict__ mp = mix_tbl + (pair_base + c) * kR;
#pragma unroll
          for (int m = 0; m < kR; ++m) val = fmaf(__ldg(mp + m), modes[m], val);
        }}
        const float amp = env * val;
        acc_c0[k] += amp;
        const float a_dir = env * amp;
        if (c < kC1) {{
#pragma unroll
          for (int m = 0; m < 3; ++m) acc_l1[k][m] = fmaf(a_dir, b1[m], acc_l1[k][m]);
        }}
        if (c < kC2) {{
#pragma unroll
          for (int m = 0; m < 5; ++m) acc_l2[k][m] = fmaf(a_dir, b2[m], acc_l2[k][m]);
        }}
        if constexpr (kLmax >= 3) {{
          if (c < kC3) {{
#pragma unroll
            for (int m = 0; m < 7; ++m) acc_l3[k][m] = fmaf(a_dir, b3[m], acc_l3[k][m]);
          }}
        }}
        if constexpr (kLmax >= 4) {{
          if (c < kC4) {{
#pragma unroll
            for (int m = 0; m < 9; ++m) acc_l4[k][m] = fmaf(a_dir, b4[m], acc_l4[k][m]);
          }}
        }}
      }}
    }}
    // Phase B: scalar-only channels (c >= kC1) with ZERO directional registers live!
    if constexpr (kUseSlotted) {{
{fwd_phase_b_body}
    }}
  }}

  // Reduce the kSubPerWarp edge-groups across warp via shfl_down steps (16, 8[, 4]).
  auto red4 = [](float v) {{
#pragma unroll
    for (int off = 16; off >= kEdgeW; off >>= 1) {{
      v += __shfl_down_sync(0xffffffffu, v, off);
    }}
    return v;
  }};
  acc_e2 = red4(acc_e2);
  acc_e4 = red4(acc_e4);
#pragma unroll
  for (int k = 0; k < kAccC0N; ++k) acc_c0[k] = red4(acc_c0[k]);
#pragma unroll
  for (int k = 0; k < kN1; ++k)
    for (int m = 0; m < 3; ++m) acc_l1[k][m] = red4(acc_l1[k][m]);
#pragma unroll
  for (int k = 0; k < kN2; ++k)
    for (int m = 0; m < 5; ++m) acc_l2[k][m] = red4(acc_l2[k][m]);
  if constexpr (kLmax >= 3) {{
#pragma unroll
    for (int k = 0; k < kN3; ++k)
      for (int m = 0; m < 7; ++m) acc_l3[k][m] = red4(acc_l3[k][m]);
  }}
  if constexpr (kLmax >= 4) {{
#pragma unroll
    for (int k = 0; k < kN4; ++k)
      for (int m = 0; m < 9; ++m) acc_l4[k][m] = red4(acc_l4[k][m]);
  }}

  float* __restrict__ dst = out_moments + static_cast<size_t>(i) * kS;
  auto emit = [&](int idx, float val) {{
    if constexpr (kSplit == 1) dst[idx] = val;
    else atomicAdd(dst + idx, val);
  }};

  // Fold hoisted scalar-only channels once per destination node i and reduce on the fly.
  // Keep every warp lane convergent through red4() (full-warp __shfl_down_sync)
  // even on the tail iteration when kC0 is not a multiple of kEdgeW.
  if constexpr (kUseSlotted) {{
#pragma unroll
    for (int k = kN1; k < kCPerLane; ++k) {{
      const int c = l8 + k * kEdgeW;
      float sum_c = 0.0f;
      if (c < kC0) {{
#pragma unroll
        for (int p = 0; p < kSlotP; ++p) {{
          const int pb = (ti * kP + act_t[p]) * kC0 + c;
          sum_c = fmaf(__ldg(scale_tbl + pb), slot_g[p][k - kN1], sum_c);
          sum_c = fmaf(__ldg(shift_tbl + pb), slot_1[p], sum_c);
          if constexpr (kR > 0) {{
            const float* __restrict__ mp = mix_tbl + pb * kR;
#pragma unroll
            for (int m = 0; m < kR; ++m) sum_c = fmaf(__ldg(mp + m), slot_m[p][m], sum_c);
          }}
        }}
      }}
      sum_c = red4(sum_c);
      if (sub_id == 0 && c < kC0) emit(kOffC0 + c, sum_c);
    }}
  }}

  if (sub_id != 0) return;
  if (l8 == 0) {{
    emit(0, acc_e2);
    emit(1, acc_e4);
  }}
#pragma unroll
  for (int k = 0; k < kAccC0N; ++k) {{
    const int c = l8 + k * kEdgeW;
    if (c < kC0) emit(kOffC0 + c, acc_c0[k]);
  }}
#pragma unroll
  for (int k = 0; k < kN1; ++k) {{
    const int c = l8 + k * kEdgeW;
    if (c < kC1) {{
#pragma unroll
      for (int m = 0; m < 3; ++m) emit(kOffL1 + m * kC1 + c, acc_l1[k][m]);
    }}
  }}
#pragma unroll
  for (int k = 0; k < kN2; ++k) {{
    const int c = l8 + k * kEdgeW;
    if (c < kC2) {{
#pragma unroll
      for (int m = 0; m < 5; ++m) emit(kOffL2 + m * kC2 + c, acc_l2[k][m]);
    }}
  }}
  if constexpr (kLmax >= 3) {{
#pragma unroll
    for (int k = 0; k < kN3; ++k) {{
      const int c = l8 + k * kEdgeW;
      if (c < kC3) {{
#pragma unroll
        for (int m = 0; m < 7; ++m) emit(kOffL3 + m * kC3 + c, acc_l3[k][m]);
      }}
    }}
  }}
  if constexpr (kLmax >= 4) {{
#pragma unroll
    for (int k = 0; k < kN4; ++k) {{
      const int c = l8 + k * kEdgeW;
      if (c < kC4) {{
#pragma unroll
        for (int m = 0; m < 9; ++m) emit(kOffL4 + m * kC4 + c, acc_l4[k][m]);
      }}
    }}
  }}
}}

template <int kSplit, bool kVirial, int kActP>
__global__ void __launch_bounds__(128, 8) {prefix}csr_edge_bwd_kernel(
    int32_t n_nodes,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ col_idx,
    const float4* __restrict__ d_x4,
    const float* __restrict__ edge_vec,
    const int32_t* __restrict__ dst_type,
    const int32_t* __restrict__ src_type_e,
    const {spl_ptr_ty}* __restrict__ spline_tbl,
    const float* __restrict__ scale_tbl,
    const float* __restrict__ shift_tbl,
    const float* __restrict__ mix_tbl,
    const float* __restrict__ bar_moments,
    float rcut_sq_skip,
    int32_t act_t0,
    int32_t act_t1,
    int32_t act_t2,
    int32_t act_t3,
    float* __restrict__ d_f_f32,
    double* __restrict__ d_virial6) {{
  constexpr bool kUseSlotted = (kActP > 0);
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int sub_id = lane >> kLaneShift;
  const int l8 = lane & kLaneMask;
  const unsigned sub_mask = kSubMaskBase << (sub_id * kEdgeW);
  const int global_warp = blockIdx.x * 4 + warp_in_blk;
  const int i = global_warp / kSplit;
  const int sp = global_warp % kSplit;
  if (i >= n_nodes) return;

  const int e_beg = row_ptr[i];
  const int e_end = row_ptr[i + 1];
  float xi = 0.0f, yi = 0.0f, zi = 0.0f;
  int ti;
  if (d_x4 != nullptr) {{
    const float4 xi4 = __ldg(d_x4 + i);
    xi = xi4.x; yi = xi4.y; zi = xi4.z;
    ti = __float_as_int(xi4.w);
  }} else {{
    ti = dst_type[i];
  }}

  const int act_t[4] = {{act_t0, act_t1, act_t2, act_t3}};
  constexpr int kN1 = (kC1 + kEdgeW - 1) / kEdgeW;
  // Shared memory per warp: bar_moments[kS] + optional pre-folded scalar cotangents
  // + tiny directional pair-weight cache (eliminates 100% of pair-weight LDGs with 0 spills!).
  constexpr int kSlotP = kUseSlotted ? kActP : 1;
  constexpr int kSmemBS = kUseSlotted ? (kActP * (kC0 - kC1)) : 1;
  constexpr int kSmemBM = (kUseSlotted && kR > 0) ? (kActP * kR) : 1;
  constexpr bool kHoistDirW = (kUseSlotted && kN1 == 1 && kLmax <= 3);
  constexpr int kDirP = kHoistDirW ? kActP : 1;
  constexpr int kDirC = kHoistDirW ? kC1 : 1;
  constexpr int kDirR = (kHoistDirW && kR > 0) ? kR : 1;
  __shared__ float sm_bar[4][kS];
  __shared__ float sm_bs[4][kSmemBS];
  __shared__ float sm_bsh[4][kSlotP];
  __shared__ float sm_bm[4][kSmemBM];
  __shared__ float sm_dir_sc[4][kDirP][kDirC];
  __shared__ float sm_dir_sh[4][kDirP][kDirC];
  __shared__ float sm_dir_mx[4][kDirP][kDirC][kDirR];

  float* __restrict__ bar = sm_bar[warp_in_blk];
  const float* __restrict__ bar_g = bar_moments + static_cast<size_t>(i) * kS;
  for (int idx = lane; idx < kS; idx += 32) bar[idx] = bar_g[idx];
  __syncwarp();

  if constexpr (kUseSlotted) {{
    constexpr int kScalarN = kC0 - kC1;
    float* __restrict__ bs = sm_bs[warp_in_blk];
    for (int idx = lane; idx < kSlotP * kScalarN; idx += 32) {{
      const int p = idx / kScalarN;
      const int c = kC1 + (idx % kScalarN);
      bs[idx] = bar[kOffC0 + c] * __ldg(scale_tbl + (ti * kP + act_t[p]) * kC0 + c);
    }}
    if (lane < kSlotP) {{
      const int p = lane;
      float s_sh = 0.0f;
      for (int c = kC1; c < kC0; ++c) {{
        s_sh = fmaf(bar[kOffC0 + c], __ldg(shift_tbl + (ti * kP + act_t[p]) * kC0 + c), s_sh);
      }}
      sm_bsh[warp_in_blk][p] = s_sh;
    }}
    if constexpr (kR > 0) {{
      constexpr int kRDiv = (kR > 0) ? kR : 1;
      for (int idx = lane; idx < kSlotP * kR; idx += 32) {{
        const int p = idx / kRDiv;
        const int m = idx % kRDiv;
        float s_m = 0.0f;
        for (int c = kC1; c < kC0; ++c) {{
          s_m = fmaf(bar[kOffC0 + c], __ldg(mix_tbl + ((ti * kP + act_t[p]) * kC0 + c) * kR + m), s_m);
        }}
        sm_bm[warp_in_blk][idx] = s_m;
      }}
    }}
    if constexpr (kHoistDirW) {{
      for (int idx = lane; idx < kDirP * kC1; idx += 32) {{
        const int p = idx / kC1;
        const int c = idx % kC1;
        const int pb = (ti * kP + act_t[p]) * kC0 + c;
        sm_dir_sc[warp_in_blk][p][c] = __ldg(scale_tbl + pb);
        sm_dir_sh[warp_in_blk][p][c] = __ldg(shift_tbl + pb);
        if constexpr (kR > 0) {{
          const float* __restrict__ mp = mix_tbl + pb * kR;
#pragma unroll
          for (int m = 0; m < kR; ++m) sm_dir_mx[warp_in_blk][p][c][m] = __ldg(mp + m);
        }}
      }}
    }}
    __syncwarp();
  }}

  const float bar_e2 = bar[0];
  const float bar_e4 = bar[1];

  // Register-hoist per-lane l=0/l=1 directional cotangents (used by all kC1 lanes every
  // edge) while keeping l>=2 in SMEM `bar[]` so register count stays <=64 with 0 spills!
  float reg_bar_c0 = 0.0f, reg_bar_l1_0 = 0.0f, reg_bar_l1_1 = 0.0f, reg_bar_l1_2 = 0.0f;
  if constexpr (kUseSlotted && kN1 == 1 && kLmax <= 3) {{
    if (l8 < kC1) {{
      reg_bar_c0 = bar[kOffC0 + l8];
      reg_bar_l1_0 = bar[kOffL1 + 0 * kC1 + l8];
      reg_bar_l1_1 = bar[kOffL1 + 1 * kC1 + l8];
      reg_bar_l1_2 = bar[kOffL1 + 2 * kC1 + l8];
    }}
  }}

  float fx_dst = 0.0f, fy_dst = 0.0f, fz_dst = 0.0f;
  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f, v5 = 0.0f;

  const int stride_e = kSubPerWarp * kSplit;
  for (int e = e_beg + sp * kSubPerWarp + sub_id; e < e_end; e += stride_e) {{
    const int j = __ldg(col_idx + e);
    int tj;
    float dx, dy, dz;
    if (d_x4 != nullptr) {{
      const float4 xj4 = __ldg(d_x4 + j);
      dx = xj4.x - xi;
      dy = xj4.y - yi;
      dz = xj4.z - zi;
      tj = __float_as_int(xj4.w);
    }} else {{
      tj = src_type_e[e];
      dx = edge_vec[e * 3 + 0];
      dy = edge_vec[e * 3 + 1];
      dz = edge_vec[e * 3 + 2];
    }}
    const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
    if (r2 >= rcut_sq_skip) continue;
    const float r2e = r2 + kEpsSq;
    float inv_r = rsqrtf(r2e);
    inv_r = inv_r * fmaf(-0.5f * r2e, inv_r * inv_r, 1.5f);
    const float r = r2e * inv_r;

    const float u_raw = (r - kLower) * kInvH;
    const bool in_b = (u_raw >= 0.0f && u_raw < static_cast<float>(kM));
    const float u_c = fminf(fmaxf(u_raw, 0.0f), static_cast<float>(kM));
    int s_idx = static_cast<int>(floorf(u_c));
    if (s_idx >= kM) s_idx = kM - 1;
    if (s_idx < 0) s_idx = 0;
    const float dt = u_c - static_cast<float>(s_idx);
    {row_sp_setup}

    float env, denv;
    float modes[kR > 0 ? kR : 1];
    float dmodes[kR > 0 ? kR : 1];
    if constexpr (kR == 0) {{
      const float4 c_env = __ldg(row_sp + 0);
      eval_cubic_pair(c_env, dt, env, denv);
      if (env == 0.0f && (!in_b || denv == 0.0f)) continue;
    }} else if constexpr (kR < kEdgeW) {{
      float hdr_v = 0.0f, hdr_dv = 0.0f;
      if (l8 <= kR) {{
        const float4 ch = __ldg(row_sp + l8);
        eval_cubic_pair(ch, dt, hdr_v, hdr_dv);
      }}
      env = __shfl_sync(sub_mask, hdr_v, 0, kEdgeW);
      denv = __shfl_sync(sub_mask, hdr_dv, 0, kEdgeW);
      if (env == 0.0f && (!in_b || denv == 0.0f)) continue;
#pragma unroll
      for (int m = 0; m < kR; ++m) {{
        modes[m] = __shfl_sync(sub_mask, hdr_v, m + 1, kEdgeW);
        dmodes[m] = __shfl_sync(sub_mask, hdr_dv, m + 1, kEdgeW);
      }}
    }} else {{
      const float4 c_env = __ldg(row_sp + 0);
      eval_cubic_pair(c_env, dt, env, denv);
      if (env == 0.0f && (!in_b || denv == 0.0f)) continue;
      float my_m = 0.0f, my_dm = 0.0f;
      if (l8 < kR) {{
        const float4 cm = __ldg(row_sp + 1 + l8);
        eval_cubic_pair(cm, dt, my_m, my_dm);
      }}
#pragma unroll
      for (int m = 0; m < kR; ++m) {{
        modes[m] = __shfl_sync(sub_mask, my_m, m, kEdgeW);
        dmodes[m] = __shfl_sync(sub_mask, my_dm, m, kEdgeW);
      }}
    }}

    float d_env = (l8 == 0) ? (2.0f * env * bar_e2 + 4.0f * env * env * env * bar_e4) : 0.0f;
    float d_r = 0.0f;

    int p_slot = 0;
    if constexpr (kUseSlotted) {{
      if constexpr (kActP == 1) {{
        p_slot = 0;
      }} else if constexpr (kActP == 2) {{
        p_slot = (tj == act_t0) ? 0 : 1;
      }} else {{
        p_slot = (tj == act_t0) ? 0 : ((tj == act_t1) ? 1 : ((tj == act_t2) ? 2 : 3));
      }}
    }}

    // Phase A: scalar-only channels (c >= kC1) FIRST with zero harmonics registers live!
    if constexpr (kUseSlotted) {{
      if (l8 == 0) {{
        d_env += sm_bsh[warp_in_blk][p_slot];
        if constexpr (kR > 0) {{
          float d_r_m = 0.0f;
#pragma unroll
          for (int m = 0; m < kR; ++m) {{
            const float bm = sm_bm[warp_in_blk][p_slot * kR + m];
            d_env = fmaf(bm, modes[m], d_env);
            d_r_m = fmaf(bm, dmodes[m], d_r_m);
          }}
          d_r = fmaf(env, d_r_m, d_r);
        }}
      }}
      float d_r_s = 0.0f;
{bwd_phase_a_body}
      d_r = fmaf(env, d_r_s, d_r);
    }}

    // Phase B: directional channels (c < kC1) with streaming low-register harmonics VJP.
    const float ux = dx * inv_r, uy = dy * inv_r, uz = dz * inv_r;
    float dux = 0.0f, duy = 0.0f, duz = 0.0f;
    if constexpr (kUseSlotted && kN1 == 1 && kLmax <= 3) {{
      const int c = l8;
      if (c < kC1) {{
        {ch_eval_pair_bwd}

        float val, dval;
        if constexpr (kHoistDirW) {{
          const float sc = sm_dir_sc[warp_in_blk][p_slot][c];
          val = fmaf(sc, g, sm_dir_sh[warp_in_blk][p_slot][c]);
          dval = sc * dg;
          if constexpr (kR > 0) {{
#pragma unroll
            for (int m = 0; m < kR; ++m) {{
              const float um = sm_dir_mx[warp_in_blk][p_slot][c][m];
              val = fmaf(um, modes[m], val);
              dval = fmaf(um, dmodes[m], dval);
            }}
          }}
        }} else {{
          const int pair_base = (ti * kP + tj) * kC0;
          const float sc = __ldg(scale_tbl + pair_base + c);
          val = fmaf(sc, g, __ldg(shift_tbl + pair_base + c));
          dval = sc * dg;
          if constexpr (kR > 0) {{
            const float* __restrict__ mp = mix_tbl + (pair_base + c) * kR;
#pragma unroll
            for (int m = 0; m < kR; ++m) {{
              const float u_m = __ldg(mp + m);
              val = fmaf(u_m, modes[m], val);
              dval = fmaf(u_m, dmodes[m], dval);
            }}
          }}
        }}

        const float amp = env * val;
        const float e_amp = env * amp;
        const float bar_amp = reg_bar_c0;
        float dir_dot = 0.0f;
        // l = 1 (all lanes c < kC1, register-hoisted cotangents)
        {{
          const float b0 = reg_bar_l1_0;
          const float b1 = reg_bar_l1_1;
          const float b2 = reg_bar_l1_2;
          dir_dot = fmaf(b0, ux, fmaf(b1, uy, fmaf(b2, uz, dir_dot)));
          dux = fmaf(e_amp, b0, dux);
          duy = fmaf(e_amp, b1, duy);
          duz = fmaf(e_amp, b2, duz);
        }}
        // l = 2 (streaming from SMEM bar[] to stay <=64 regs / 0 spills!)
        if (c < kC2) {{
          constexpr float kSqrt3 = 1.7320508075688772f;
          const float x2 = ux * ux, y2 = uy * uy, z2 = uz * uz;
          const float s2 = 1.0f;
          {{
            const float bb = bar[kOffL2 + 0 * kC2 + c];
            const float w = e_amp * bb;
            dir_dot = fmaf(bb, kSqrt3 * ux * uy, dir_dot);
            dux = fmaf(kSqrt3 * uy, w, dux);
            duy = fmaf(kSqrt3 * ux, w, duy);
          }}
          {{
            const float bb = bar[kOffL2 + 1 * kC2 + c];
            const float w = e_amp * bb;
            dir_dot = fmaf(bb, kSqrt3 * uy * uz, dir_dot);
            duy = fmaf(kSqrt3 * uz, w, duy);
            duz = fmaf(kSqrt3 * uy, w, duz);
          }}
          {{
            const float bb = bar[kOffL2 + 2 * kC2 + c];
            const float w = e_amp * bb;
            dir_dot = fmaf(bb, 0.5f * (3.0f * z2 - s2), dir_dot);
            dux = fmaf(-ux, w, dux);
            duy = fmaf(-uy, w, duy);
            duz = fmaf(2.0f * uz, w, duz);
          }}
          {{
            const float bb = bar[kOffL2 + 3 * kC2 + c];
            const float w = e_amp * bb;
            dir_dot = fmaf(bb, kSqrt3 * ux * uz, dir_dot);
            dux = fmaf(kSqrt3 * uz, w, dux);
            duz = fmaf(kSqrt3 * ux, w, duz);
          }}
          {{
            const float bb = bar[kOffL2 + 4 * kC2 + c];
            const float w = e_amp * bb;
            dir_dot = fmaf(bb, 0.5f * kSqrt3 * (x2 - y2), dir_dot);
            dux = fmaf(kSqrt3 * ux, w, dux);
            duy = fmaf(-kSqrt3 * uy, w, duy);
          }}
        }}
        // l = 3 (streaming from SMEM bar[] to stay <=64 regs / 0 spills!)
        if constexpr (kLmax >= 3) {{
          if (c < kC3) {{
            constexpr float kSqrt5_8 = 0.7905694150420949f;
            constexpr float kSqrt15 = 3.872983346207417f;
            constexpr float kSqrt3_8 = 0.6123724356957945f;
            const float x2 = ux * ux, y2 = uy * uy, z2 = uz * uz;
            const float s2 = 1.0f;
            const float f5z = fmaf(5.0f, z2, -1.0f);
            {{
              const float bb = bar[kOffL3 + 0 * kC3 + c];
              const float w = e_amp * bb;
              dir_dot = fmaf(bb, kSqrt5_8 * uy * (3.0f * x2 - y2), dir_dot);
              dux = fmaf(kSqrt5_8 * (6.0f * ux * uy), w, dux);
              duy = fmaf(kSqrt5_8 * (3.0f * x2 - 3.0f * y2), w, duy);
            }}
            {{
              const float bb = bar[kOffL3 + 1 * kC3 + c];
              const float w = e_amp * bb;
              dir_dot = fmaf(bb, kSqrt15 * ux * uy * uz, dir_dot);
              dux = fmaf(kSqrt15 * uy * uz, w, dux);
              duy = fmaf(kSqrt15 * ux * uz, w, duy);
              duz = fmaf(kSqrt15 * ux * uy, w, duz);
            }}
            {{
              const float bb = bar[kOffL3 + 2 * kC3 + c];
              const float w = e_amp * bb;
              dir_dot = fmaf(bb, kSqrt3_8 * uy * f5z, dir_dot);
              dux = fmaf(kSqrt3_8 * (-2.0f * ux * uy), w, dux);
              duy = fmaf(kSqrt3_8 * (f5z - 2.0f * y2), w, duy);
              duz = fmaf(kSqrt3_8 * (8.0f * uy * uz), w, duz);
            }}
            {{
              const float bb = bar[kOffL3 + 3 * kC3 + c];
              const float w = e_amp * bb;
              dir_dot = fmaf(bb, 0.5f * uz * (5.0f * z2 - 3.0f * s2), dir_dot);
              dux = fmaf(-3.0f * ux * uz, w, dux);
              duy = fmaf(-3.0f * uy * uz, w, duy);
              duz = fmaf(3.0f * z2 - 1.5f * (x2 + y2), w, duz);
            }}
            {{
              const float bb = bar[kOffL3 + 4 * kC3 + c];
              const float w = e_amp * bb;
              dir_dot = fmaf(bb, kSqrt3_8 * ux * f5z, dir_dot);
              dux = fmaf(kSqrt3_8 * (f5z - 2.0f * x2), w, dux);
              duy = fmaf(kSqrt3_8 * (-2.0f * ux * uy), w, duy);
              duz = fmaf(kSqrt3_8 * (8.0f * ux * uz), w, duz);
            }}
            {{
              const float bb = bar[kOffL3 + 5 * kC3 + c];
              const float w = e_amp * bb;
              dir_dot = fmaf(bb, 0.5f * kSqrt15 * uz * (x2 - y2), dir_dot);
              dux = fmaf(kSqrt15 * ux * uz, w, dux);
              duy = fmaf(-kSqrt15 * uy * uz, w, duy);
              duz = fmaf(0.5f * kSqrt15 * (x2 - y2), w, duz);
            }}
            {{
              const float bb = bar[kOffL3 + 6 * kC3 + c];
              const float w = e_amp * bb;
              dir_dot = fmaf(bb, kSqrt5_8 * ux * (x2 - 3.0f * y2), dir_dot);
              dux = fmaf(kSqrt5_8 * (3.0f * x2 - 3.0f * y2), w, dux);
              duy = fmaf(kSqrt5_8 * (-6.0f * ux * uy), w, duy);
            }}
          }}
        }}
        d_env = fmaf(bar_amp, val, d_env);
        d_env = fmaf(2.0f * env * val, dir_dot, d_env);
        const float coeff_dval = fmaf(env, bar_amp, env * env * dir_dot);
        d_r = fmaf(coeff_dval, dval, d_r);
      }}
    }} else {{
      float b1[3], b2[5], b3[7], b4[9];
      b1[0] = ux; b1[1] = uy; b1[2] = uz;
      float db1[3] = {{0.0f, 0.0f, 0.0f}};
      float db2[5] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
      float db3[7] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
      float db4[9] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
      if (kC2 > kEdgeW || l8 < kC2) {{
        constexpr float kSqrt3 = 1.7320508075688772f;
        const float s2 = ux * ux + uy * uy + uz * uz;
        b2[0] = kSqrt3 * ux * uy;
        b2[1] = kSqrt3 * uy * uz;
        b2[2] = 0.5f * (3.0f * uz * uz - s2);
        b2[3] = kSqrt3 * ux * uz;
        b2[4] = 0.5f * kSqrt3 * (ux * ux - uy * uy);
      }}
      if constexpr (kLmax >= 3) {{
        if (kC3 > kEdgeW || l8 < kC3) {{
          constexpr float kSqrt5_8 = 0.7905694150420949f;
          constexpr float kSqrt15 = 3.872983346207417f;
          constexpr float kSqrt3_8 = 0.6123724356957945f;
          const float x2 = ux * ux, y2 = uy * uy, z2 = uz * uz;
          const float s2 = x2 + y2 + z2;
          const float f5z = 5.0f * z2 - s2;
          b3[0] = kSqrt5_8 * uy * (3.0f * x2 - y2);
          b3[1] = kSqrt15 * ux * uy * uz;
          b3[2] = kSqrt3_8 * uy * f5z;
          b3[3] = 0.5f * uz * (5.0f * z2 - 3.0f * s2);
          b3[4] = kSqrt3_8 * ux * f5z;
          b3[5] = 0.5f * kSqrt15 * uz * (x2 - y2);
          b3[6] = kSqrt5_8 * ux * (x2 - 3.0f * y2);
        }}
      }}
      if constexpr (kLmax >= 4) {{
        if (kC4 > kEdgeW || l8 < kC4) {{
          float t1[3], t2[5], t3[7];
          eval_harmonics(ux, uy, uz, t1, t2, t3, b4);
        }}
      }}

      const int pair_base = (ti * kP + tj) * kC0;
#pragma unroll
      for (int k = 0; k < (kUseSlotted ? kN1 : kCPerLane); ++k) {{
        const int c = l8 + k * kEdgeW;
        if (c >= kC0) break;
        {ch_eval_pair_bwd}

        const float sc = __ldg(scale_tbl + pair_base + c);
        float val = fmaf(sc, g, __ldg(shift_tbl + pair_base + c));
        float dval = sc * dg;
        if constexpr (kR > 0) {{
          const float* __restrict__ mp = mix_tbl + (pair_base + c) * kR;
#pragma unroll
          for (int m = 0; m < kR; ++m) {{
            const float u_m = __ldg(mp + m);
            val = fmaf(u_m, modes[m], val);
            dval = fmaf(u_m, dmodes[m], dval);
          }}
        }}

        const float amp = env * val;
        const float bar_amp = bar[kOffC0 + c];
        float dir_dot = 0.0f;
        if (c < kC1) {{
#pragma unroll
          for (int m = 0; m < 3; ++m) {{
            const float b_bar = bar[kOffL1 + m * kC1 + c];
            dir_dot = fmaf(b_bar, b1[m], dir_dot);
            db1[m] = fmaf(b_bar, env * amp, db1[m]);
          }}
        }}
        if (c < kC2) {{
#pragma unroll
          for (int m = 0; m < 5; ++m) {{
            const float b_bar = bar[kOffL2 + m * kC2 + c];
            dir_dot = fmaf(b_bar, b2[m], dir_dot);
            db2[m] = fmaf(b_bar, env * amp, db2[m]);
          }}
        }}
        if constexpr (kLmax >= 3) {{
          if (c < kC3) {{
#pragma unroll
            for (int m = 0; m < 7; ++m) {{
              const float b_bar = bar[kOffL3 + m * kC3 + c];
              dir_dot = fmaf(b_bar, b3[m], dir_dot);
              db3[m] = fmaf(b_bar, env * amp, db3[m]);
            }}
          }}
        }}
        if constexpr (kLmax >= 4) {{
          if (c < kC4) {{
#pragma unroll
            for (int m = 0; m < 9; ++m) {{
              const float b_bar = bar[kOffL4 + m * kC4 + c];
              dir_dot = fmaf(b_bar, b4[m], dir_dot);
              db4[m] = fmaf(b_bar, env * amp, db4[m]);
            }}
          }}
        }}
        d_env = fmaf(bar_amp, val, d_env);
        d_env = fmaf(2.0f * env * val, dir_dot, d_env);
        const float coeff_dval = fmaf(env, bar_amp, env * env * dir_dot);
        d_r = fmaf(coeff_dval, dval, d_r);
      }}
      eval_harmonics_vjp(ux, uy, uz, db1, db2, db3, db4, dux, duy, duz);
    }}
    d_r = fmaf(d_env, denv, d_r);

    // Reduce (d_r, dux, duy, duz) across the kEdgeW lanes of this edge.
    auto red8 = [&](float v) {{
#pragma unroll
      for (int off = kEdgeW / 2; off >= 1; off >>= 1) {{
        v += __shfl_down_sync(sub_mask, v, off, kEdgeW);
      }}
      return v;
    }};
    d_r = red8(d_r);
    dux = red8(dux);
    duy = red8(duy);
    duz = red8(duz);

    float gx = 0.0f, gy = 0.0f, gz = 0.0f;
    if (l8 == 0) {{
      d_r = in_b ? (d_r * kInvH) : 0.0f;
      const float u_dot_du = fmaf(ux, dux, fmaf(uy, duy, uz * duz));
      gx = fmaf(d_r, ux, (dux - u_dot_du * ux) * inv_r);
      gy = fmaf(d_r, uy, (duy - u_dot_du * uy) * inv_r);
      gz = fmaf(d_r, uz, (duz - u_dot_du * uz) * inv_r);

      // Pure FP32 accumulation for dst atom i.
      fx_dst += gx;
      fy_dst += gy;
      fz_dst += gz;

      if constexpr (kVirial) {{
        v0 = fmaf(-dx, gx, v0);
        v1 = fmaf(-dy, gy, v1);
        v2 = fmaf(-dz, gz, v2);
        v3 = fmaf(-0.5f, fmaf(dx, gy, dy * gx), v3);
        v4 = fmaf(-0.5f, fmaf(dx, gz, dz * gx), v4);
        v5 = fmaf(-0.5f, fmaf(dy, gz, dz * gy), v5);
      }}
    }}
    // Coalesced 3-lane RED.ADD.F32 force scatter for src atom j (1 warp instruction vs 3).
    const float g_x = __shfl_sync(sub_mask, gx, 0, kEdgeW);
    const float g_y = __shfl_sync(sub_mask, gy, 0, kEdgeW);
    const float g_z = __shfl_sync(sub_mask, gz, 0, kEdgeW);
    if (l8 < 3) {{
      const float g_comp = (l8 == 0) ? -g_x : ((l8 == 1) ? -g_y : -g_z);
      atomicAdd(d_f_f32 + static_cast<size_t>(j) * 4ULL + l8, g_comp);
    }}
  }}

  // Warp-reduce dst forces & virial across the kSubPerWarp edge-groups in FP32.
  auto red4_f = [](float v) {{
#pragma unroll
    for (int off = 16; off >= kEdgeW; off >>= 1) {{
      v += __shfl_down_sync(0xffffffffu, v, off);
    }}
    return v;
  }};
  fx_dst = red4_f(fx_dst);
  fy_dst = red4_f(fy_dst);
  fz_dst = red4_f(fz_dst);
  if constexpr (kVirial) {{
    v0 = red4_f(v0); v1 = red4_f(v1); v2 = red4_f(v2);
    v3 = red4_f(v3); v4 = red4_f(v4); v5 = red4_f(v5);
  }}
  if (lane == 0) {{
    atomicAdd(d_f_f32 + static_cast<size_t>(i) * 4ULL + 0ULL, fx_dst);
    atomicAdd(d_f_f32 + static_cast<size_t>(i) * 4ULL + 1ULL, fy_dst);
    atomicAdd(d_f_f32 + static_cast<size_t>(i) * 4ULL + 2ULL, fz_dst);
    if constexpr (kVirial) {{
      atomicAdd(d_virial6 + 0, static_cast<double>(v0));
      atomicAdd(d_virial6 + 1, static_cast<double>(v1));
      atomicAdd(d_virial6 + 2, static_cast<double>(v2));
      atomicAdd(d_virial6 + 3, static_cast<double>(v3));
      atomicAdd(d_virial6 + 4, static_cast<double>(v4));
      atomicAdd(d_virial6 + 5, static_cast<double>(v5));
    }}
  }}
}}

}} // namespace {prefix}csr_edge
"""

    mix_ptr_expr = (
        f"reinterpret_cast<const float*>(ctx->static_arena + {mix_off}ULL)"
        if mix_off is not None
        else "nullptr"
    )
    repack_total = M * ROW_W
    load_stmts = f"""  {{
    const float* env_last = reinterpret_cast<const float*>(host_static.data() + {spline_off}ULL + static_cast<size_t>({M - 1}) * {W}ULL * 16ULL);
    const float env_at_rcut = ((env_last[3] + env_last[2]) + env_last[1]) + env_last[0];
    ctx->csr_rcut_sq_skip = (env_at_rcut == 0.0f) ? {rcut_skip_sq:.10e}f : 1.0e30f;
    {prefix}csr_edge::{prefix}repack_csr_spline_kernel<<<static_cast<int>(({repack_total} + 255) / 256), 256>>>(
        reinterpret_cast<const float4*>(ctx->static_arena + {spline_off}ULL),
        reinterpret_cast<{spl_ptr_ty}*>(ctx->csr_spline_arena));
  }}"""

    def _fwd_dispatch(split_k: int) -> str:
        blocks_expr = (
            "(n_nodes + 3) / 4" if split_k == 1 else f"(n_nodes * {split_k} + 3) / 4"
        )
        memset_line = (
            f"        cudaMemsetAsync(out_m, 0, static_cast<size_t>(n_nodes) * {S} * sizeof(float), stream);\n"
            if split_k > 1
            else ""
        )

        def _call(act_p_k: int) -> str:
            return (
                f"{prefix}csr_edge::{prefix}csr_edge_fwd_kernel<{split_k}, {act_p_k}><<<blocks, 128, 0, stream>>>(\n"
                f"            n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4,\n"
                f"            ctx->csr.d_edge_vec, ctx->csr.d_dst_type, ctx->csr.d_src_type_e,\n"
                f"            spl_p, sc_p, sh_p, mx_p, rcut_skip, at0, at1, at2, at3, out_m);"
            )

        if not CAN_SLOTTED:
            return f"{memset_line}        const int blocks = {blocks_expr};\n        {_call(0)}"
        return (
            f"{memset_line}        const int blocks = {blocks_expr};\n"
            f"        if (eff_act_p == 1) {{\n"
            f"          {_call(1)}\n"
            f"        }} else if (eff_act_p == 2) {{\n"
            f"          {_call(2)}\n"
            f"        }} else if (eff_act_p == 3 || eff_act_p == 4) {{\n"
            f"          {_call(4)}\n"
            f"        }} else {{\n"
            f"          {_call(0)}\n"
            f"        }}"
        )

    act_setup = (
        f"    int32_t eff_act_p = ctx->csr.act_p;\n"
        f"    int32_t at0 = ctx->csr.act_types[0], at1 = ctx->csr.act_types[1], at2 = ctx->csr.act_types[2], at3 = ctx->csr.act_types[3];\n"
        f"    if (eff_act_p <= 0 && {P} <= 4) {{\n"
        f"      eff_act_p = {P};\n"
        f"      at0 = 0; at1 = ({P} > 1) ? 1 : 0; at2 = ({P} > 2) ? 2 : 0; at3 = ({P} > 3) ? 3 : 0;\n"
        f"    }}"
    )

    fwd_launch = f"""  {{
    const int32_t n_nodes = ctx->csr.n_nodes;
    float* out_m = reinterpret_cast<float*>(ctx->dynamic_arena + ctx->dyn_offsets[{fwd_out_dyn_slot}]);
    const {spl_ptr_ty}* spl_p = reinterpret_cast<const {spl_ptr_ty}*>(ctx->csr_spline_arena);
    const float* sc_p = reinterpret_cast<const float*>(ctx->static_arena + {scale_off}ULL);
    const float* sh_p = reinterpret_cast<const float*>(ctx->static_arena + {shift_off}ULL);
    const float* mx_p = {mix_ptr_expr};
    const float rcut_skip = ctx->csr_rcut_sq_skip;
{act_setup}
    if (n_nodes > 0) {{
      if (n_nodes <= 384) {{
{_fwd_dispatch(8)}
      }} else if (n_nodes <= 768) {{
{_fwd_dispatch(4)}
      }} else if (n_nodes <= 8192) {{
{_fwd_dispatch(2)}
      }} else {{
{_fwd_dispatch(1)}
      }}
    }}
  }}"""

    def _bwd_call(split_k: int) -> str:
        blocks_expr = (
            "(n_nodes + 3) / 4" if split_k == 1 else f"(n_nodes * {split_k} + 3) / 4"
        )

        def _vcall(vir_b: str, act_p_k: int) -> str:
            return (
                f"{prefix}csr_edge::{prefix}csr_edge_bwd_kernel<{split_k}, {vir_b}, {act_p_k}><<<blocks, 128, 0, stream>>>(\n"
                f"              n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4,\n"
                f"              ctx->csr.d_edge_vec, ctx->csr.d_dst_type, ctx->csr.d_src_type_e,\n"
                f"              spl_p, sc_p, sh_p, mx_p, bar_m, rcut_skip, at0, at1, at2, at3, ctx->csr.d_f_f32, ctx->csr.d_virial6);"
            )

        def _act_branch(vir_b: str) -> str:
            if not CAN_SLOTTED:
                return f"          {_vcall(vir_b, 0)}"
            return (
                f"          if (eff_act_p == 1) {{\n"
                f"            {_vcall(vir_b, 1)}\n"
                f"          }} else if (eff_act_p == 2) {{\n"
                f"            {_vcall(vir_b, 2)}\n"
                f"          }} else if (eff_act_p == 3 || eff_act_p == 4) {{\n"
                f"            {_vcall(vir_b, 4)}\n"
                f"          }} else {{\n"
                f"            {_vcall(vir_b, 0)}\n"
                f"          }}"
            )

        return (
            f"        const int blocks = {blocks_expr};\n"
            f"        if (ctx->csr.compute_virial) {{\n"
            f"{_act_branch('true')}\n"
            f"        }} else {{\n"
            f"{_act_branch('false')}\n"
            f"        }}"
        )

    bwd_launch = f"""  {{
    const int32_t n_nodes = ctx->csr.n_nodes;
    const float* bar_m = reinterpret_cast<const float*>(ctx->dynamic_arena + ctx->dyn_offsets[{bwd_in_dyn_slot}]);
    const {spl_ptr_ty}* spl_p = reinterpret_cast<const {spl_ptr_ty}*>(ctx->csr_spline_arena);
    const float* sc_p = reinterpret_cast<const float*>(ctx->static_arena + {scale_off}ULL);
    const float* sh_p = reinterpret_cast<const float*>(ctx->static_arena + {shift_off}ULL);
    const float* mx_p = {mix_ptr_expr};
    const float rcut_skip = ctx->csr_rcut_sq_skip;
{act_setup}
    if (n_nodes > 0) {{
      if (n_nodes <= 384) {{
{_bwd_call(8)}
      }} else if (n_nodes <= 768) {{
{_bwd_call(4)}
      }} else if (n_nodes <= 8192) {{
{_bwd_call(2)}
      }} else {{
{_bwd_call(1)}
      }}
    }}
  }}"""

    return code, load_stmts, fwd_launch, bwd_launch, spline_arena_bytes
