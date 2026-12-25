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
        if st.virtual and st.node.op in ("reshape", "broadcast") and len(st.inputs) == 1:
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
    for ch, coeff in zip(add_step.inputs, add_step.node.attrs["coefficients"], strict=True):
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
    inputs_by_name = {
        plan.steps[idx].node.attrs["name"]: idx for idx in plan.inputs
    }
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
        consumers = [
            j
            for j in fwd_anc
            if si in plan.steps[j].inputs
        ]
        if any(plan.steps[j].node.op == "multiply" for j in consumers):
            scale_sel = si
        elif any(plan.steps[j].node.op == "add" for j in consumers):
            shift_sel = si
    if scale_sel is None or shift_sel is None or scale_sel == shift_sel:
        return None

    scale_table_step = plan.steps[scale_sel].inputs[0]
    shift_table_step = plan.steps[shift_sel].inputs[0]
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
        mx_shape = plan.steps[mix_table_step].node.spec.shape
        if (
            len(mx_shape) != 4
            or mx_shape[0] != n_types
            or mx_shape[1] != n_types
            or mx_shape[2] != channels
        ):
            return None
        radial_modes = int(mx_shape[3])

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
) -> tuple[str, str, str]:
    """Emit specialized warp-cooperative ``EdgeWidth=8`` CSR forward & backward CUDA kernels.

    Returns ``(kernel_defs_cu, fwd_launch_stmt, bwd_launch_stmt)``.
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
    USE_SLOTTED = (P <= 4) and (C0 > C1)
    # Use EdgeWidth=4 (8 edges/warp) for compact models (e.g. DPA4C-Mini: C0=32, C1=4)
    # to achieve 100% Phase-A lane utilization and 2x parallel edges per warp.
    EDGE_W = 4 if (C1 <= 4 and C0 <= 32 and R <= 4) else 8
    SUB_PER_WARP = 32 // EDGE_W
    LANE_SHIFT = 2 if EDGE_W == 4 else 3
    LANE_MASK = EDGE_W - 1
    SUB_MASK_BASE = (1 << EDGE_W) - 1

    # Number of channels owned by each of the EDGE_W lanes.
    C_PER_LANE = (C0 + EDGE_W - 1) // EDGE_W

    # Offsets inside the flat per-atom moment vector [0..S-1].
    OFF_C0 = 2
    OFF_L1 = OFF_C0 + C0
    OFF_L2 = OFF_L1 + 3 * C1
    OFF_L3 = OFF_L2 + 5 * C2
    OFF_L4 = OFF_L3 + 7 * C3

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
static constexpr int kUseSlotted = {1 if USE_SLOTTED else 0};
static constexpr float kLower = {match.lower:.10e}f;
static constexpr float kInvH = {match.inv_step:.10e}f;
static constexpr float kRcut = kLower + static_cast<float>(kM) / kInvH;
static constexpr float kRcutSq = kRcut * kRcut;
static constexpr float kEpsSq = {match.eps_sq:.10e}f;
static constexpr double kForceScale = 268435456.0; // 2^28 fixed-point force scatter

__device__ __forceinline__ float eval_cubic(float4 c, float dt) {{
  return fmaf(dt, fmaf(dt, fmaf(dt, c.w, c.z), c.y), c.x);
}}

// Raw spline derivative wrt u (caller scales d_r once by in_bounds ? kInvH : 0.0f).
__device__ __forceinline__ float eval_cubic_d1_raw(float4 c, float dt) {{
  return fmaf(dt, fmaf(3.0f * c.w, dt, 2.0f * c.z), c.y);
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

template <int kSplit>
__global__ void __launch_bounds__(128, 6) {prefix}csr_edge_fwd_kernel(
    int32_t n_nodes,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ col_idx,
    const float4* __restrict__ d_x4,
    const float* __restrict__ edge_vec,
    const int32_t* __restrict__ dst_type,
    const int32_t* __restrict__ src_type_e,
    const float4* __restrict__ spline_tbl,
    const float* __restrict__ scale_tbl,
    const float* __restrict__ shift_tbl,
    const float* __restrict__ mix_tbl,
    float* __restrict__ out_moments) {{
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

  // Distributive-law per-src_type register slots for scalar-only channels (c >= kC1).
  constexpr int kSlotP = kUseSlotted ? kP : 1;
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
    if (r2 >= kRcutSq) continue;
    const float r = sqrtf(r2 + kEpsSq);
    const float inv_r = __frcp_rn(r);

    const float u_raw = (r - kLower) * kInvH;
    const float u_c = fminf(fmaxf(u_raw, 0.0f), static_cast<float>(kM));
    int s_idx = static_cast<int>(floorf(u_c));
    if (s_idx >= kM) s_idx = kM - 1;
    if (s_idx < 0) s_idx = 0;
    const float dt = u_c - static_cast<float>(s_idx);
    const float4* __restrict__ row_sp = spline_tbl + static_cast<size_t>(s_idx) * kW;

    const float env = eval_cubic(__ldg(row_sp + 0), dt);
    const float env2 = env * env;
    if (l8 == 0) {{
      acc_e2 += env2;
      acc_e4 += env2 * env2;
    }}

    float modes[kR > 0 ? kR : 1];
    if constexpr (kR > 0) {{
      float my_m = (l8 < kR) ? eval_cubic(__ldg(row_sp + 1 + kC0 + l8), dt) : 0.0f;
#pragma unroll
      for (int m = 0; m < kR; ++m) {{
        modes[m] = __shfl_sync(sub_mask, my_m, m, kEdgeW);
      }}
    }}

    if constexpr (kUseSlotted) {{
#pragma unroll
      for (int p = 0; p < kP; ++p) {{
        if (tj == p) {{
          slot_1[p] += env;
          if constexpr (kR > 0) {{
#pragma unroll
            for (int m = 0; m < kR; ++m) slot_m[p][m] += env * modes[m];
          }}
        }}
      }}
    }}

    const int pair_base = (ti * kP + tj) * kC0;
    // Phase A: directional channels (c < kC1) with streaming low-register harmonics!
    if constexpr (kUseSlotted && kN1 == 1 && kLmax <= 3) {{
      const int c = l8;
      if (c < kC1) {{
        const float g = eval_cubic(__ldg(row_sp + 1 + c), dt);
        float val = fmaf(__ldg(scale_tbl + pair_base + c), g, __ldg(shift_tbl + pair_base + c));
        if constexpr (kR > 0) {{
          const float* __restrict__ mp = mix_tbl + (pair_base + c) * kR;
#pragma unroll
          for (int m = 0; m < kR; ++m) val = fmaf(__ldg(mp + m), modes[m], val);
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
            const float s2 = x2 + y2 + z2;
            const float f5z = 5.0f * z2 - s2;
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
#pragma unroll
      for (int k = 0; k < (kUseSlotted ? kN1 : kCPerLane); ++k) {{
        const int c = l8 + k * kEdgeW;
        if (c >= kC0) break;
        const float g = eval_cubic(__ldg(row_sp + 1 + c), dt);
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
#pragma unroll
      for (int k = kN1; k < kCPerLane; ++k) {{
        const int c = l8 + k * kEdgeW;
        if (c >= kC0) break;
        const float g = eval_cubic(__ldg(row_sp + 1 + c), dt);
#pragma unroll
        for (int p = 0; p < kP; ++p) {{
          if (tj == p) {{
            slot_g[p][k - kN1] = fmaf(env, g, slot_g[p][k - kN1]);
          }}
        }}
      }}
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
  if constexpr (kUseSlotted) {{
#pragma unroll
    for (int k = kN1; k < kCPerLane; ++k) {{
      const int c = l8 + k * kEdgeW;
      if (c >= kC0) continue;
      float sum_c = 0.0f;
#pragma unroll
      for (int p = 0; p < kP; ++p) {{
        const int pb = (ti * kP + p) * kC0 + c;
        sum_c = fmaf(__ldg(scale_tbl + pb), slot_g[p][k - kN1], sum_c);
        sum_c = fmaf(__ldg(shift_tbl + pb), slot_1[p], sum_c);
        if constexpr (kR > 0) {{
          const float* __restrict__ mp = mix_tbl + pb * kR;
#pragma unroll
          for (int m = 0; m < kR; ++m) sum_c = fmaf(__ldg(mp + m), slot_m[p][m], sum_c);
        }}
      }}
      sum_c = red4(sum_c);
      if (sub_id == 0) emit(kOffC0 + c, sum_c);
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

template <int kSplit>
__global__ void __launch_bounds__(128, 8) {prefix}csr_edge_bwd_kernel(
    int32_t n_nodes,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ col_idx,
    const float4* __restrict__ d_x4,
    const float* __restrict__ edge_vec,
    const int32_t* __restrict__ dst_type,
    const int32_t* __restrict__ src_type_e,
    const float4* __restrict__ spline_tbl,
    const float* __restrict__ scale_tbl,
    const float* __restrict__ shift_tbl,
    const float* __restrict__ mix_tbl,
    const float* __restrict__ bar_moments,
    float* __restrict__ d_f_f32,
    double* __restrict__ d_virial6,
    int32_t compute_virial) {{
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

  // Shared memory per warp: bar_moments[kS] + optional pre-folded scalar cotangents.
  constexpr int kSlotP = kUseSlotted ? kP : 1;
  constexpr int kSmemBS = kUseSlotted ? (kP * (kC0 - kC1)) : 1;
  constexpr int kSmemBM = (kUseSlotted && kR > 0) ? (kP * kR) : 1;
  __shared__ float sm_bar[4][kS];
  __shared__ float sm_bs[4][kSmemBS];
  __shared__ float sm_bsh[4][kSlotP];
  __shared__ float sm_bm[4][kSmemBM];

  float* __restrict__ bar = sm_bar[warp_in_blk];
  const float* __restrict__ bar_g = bar_moments + static_cast<size_t>(i) * kS;
  for (int idx = lane; idx < kS; idx += 32) bar[idx] = bar_g[idx];
  __syncwarp();

  if constexpr (kUseSlotted) {{
    constexpr int kScalarN = kC0 - kC1;
    float* __restrict__ bs = sm_bs[warp_in_blk];
    for (int idx = lane; idx < kP * kScalarN; idx += 32) {{
      const int p = idx / kScalarN;
      const int c = kC1 + (idx % kScalarN);
      bs[idx] = bar[kOffC0 + c] * __ldg(scale_tbl + (ti * kP + p) * kC0 + c);
    }}
    if (lane < kP) {{
      const int p = lane;
      float s_sh = 0.0f;
      for (int c = kC1; c < kC0; ++c) {{
        s_sh = fmaf(bar[kOffC0 + c], __ldg(shift_tbl + (ti * kP + p) * kC0 + c), s_sh);
      }}
      sm_bsh[warp_in_blk][p] = s_sh;
    }}
    if constexpr (kR > 0) {{
      constexpr int kRDiv = (kR > 0) ? kR : 1;
      for (int idx = lane; idx < kP * kR; idx += 32) {{
        const int p = idx / kRDiv;
        const int m = idx % kRDiv;
        float s_m = 0.0f;
        for (int c = kC1; c < kC0; ++c) {{
          s_m = fmaf(bar[kOffC0 + c], __ldg(mix_tbl + ((ti * kP + p) * kC0 + c) * kR + m), s_m);
        }}
        sm_bm[warp_in_blk][idx] = s_m;
      }}
    }}
    __syncwarp();
  }}

  const float bar_e2 = bar[0];
  const float bar_e4 = bar[1];

  float fx_dst = 0.0f, fy_dst = 0.0f, fz_dst = 0.0f;
  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f, v5 = 0.0f;

  constexpr int kN1 = (kC1 + kEdgeW - 1) / kEdgeW;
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
    if (r2 >= kRcutSq) continue;
    const float r = sqrtf(r2 + kEpsSq);
    const float inv_r = __frcp_rn(r);

    const float u_raw = (r - kLower) * kInvH;
    const bool in_b = (u_raw >= 0.0f && u_raw < static_cast<float>(kM));
    const float u_c = fminf(fmaxf(u_raw, 0.0f), static_cast<float>(kM));
    int s_idx = static_cast<int>(floorf(u_c));
    if (s_idx >= kM) s_idx = kM - 1;
    if (s_idx < 0) s_idx = 0;
    const float dt = u_c - static_cast<float>(s_idx);
    const float4* __restrict__ row_sp = spline_tbl + static_cast<size_t>(s_idx) * kW;

    const float4 c_env = __ldg(row_sp + 0);
    const float env = eval_cubic(c_env, dt);
    const float denv = eval_cubic_d1_raw(c_env, dt);

    float modes[kR > 0 ? kR : 1];
    float dmodes[kR > 0 ? kR : 1];
    if constexpr (kR > 0) {{
      float my_m = 0.0f, my_dm = 0.0f;
      if (l8 < kR) {{
        const float4 cm = __ldg(row_sp + 1 + kC0 + l8);
        my_m = eval_cubic(cm, dt);
        my_dm = eval_cubic_d1_raw(cm, dt);
      }}
#pragma unroll
      for (int m = 0; m < kR; ++m) {{
        modes[m] = __shfl_sync(sub_mask, my_m, m, kEdgeW);
        dmodes[m] = __shfl_sync(sub_mask, my_dm, m, kEdgeW);
      }}
    }}

    float d_env = (l8 == 0) ? (2.0f * env * bar_e2 + 4.0f * env * env * env * bar_e4) : 0.0f;
    float d_r = 0.0f;

    // Phase A: scalar-only channels (c >= kC1) FIRST with zero harmonics registers live!
    if constexpr (kUseSlotted) {{
      if (l8 == 0) {{
        d_env += sm_bsh[warp_in_blk][tj];
        if constexpr (kR > 0) {{
#pragma unroll
          for (int m = 0; m < kR; ++m) {{
            const float bm = sm_bm[warp_in_blk][tj * kR + m];
            d_env = fmaf(bm, modes[m], d_env);
            d_r = fmaf(bm * env, dmodes[m], d_r);
          }}
        }}
      }}
#pragma unroll
      for (int k = kN1; k < kCPerLane; ++k) {{
        const int c = l8 + k * kEdgeW;
        if (c >= kC0) break;
        const float4 cg = __ldg(row_sp + 1 + c);
        const float g = eval_cubic(cg, dt);
        const float dg = eval_cubic_d1_raw(cg, dt);
        const float bs_c = sm_bs[warp_in_blk][tj * (kC0 - kC1) + (c - kC1)];
        d_env = fmaf(bs_c, g, d_env);
        d_r = fmaf(bs_c * env, dg, d_r);
      }}
    }}

    // Phase B: directional channels (c < kC1) with streaming low-register harmonics VJP.
    const float ux = dx * inv_r, uy = dy * inv_r, uz = dz * inv_r;
    float dux = 0.0f, duy = 0.0f, duz = 0.0f;
    if constexpr (kUseSlotted && kN1 == 1 && kLmax <= 3) {{
      const int c = l8;
      if (c < kC1) {{
        const int pair_base = (ti * kP + tj) * kC0;
        const float4 cg = __ldg(row_sp + 1 + c);
        const float g = eval_cubic(cg, dt);
        const float dg = eval_cubic_d1_raw(cg, dt);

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
        const float e_amp = env * amp;
        const float bar_amp = bar[kOffC0 + c];
        float dir_dot = 0.0f;
        // l = 1 (all lanes c < kC1)
        {{
          const float b0 = bar[kOffL1 + 0 * kC1 + c];
          const float b1 = bar[kOffL1 + 1 * kC1 + c];
          const float b2 = bar[kOffL1 + 2 * kC1 + c];
          dir_dot = fmaf(b0, ux, fmaf(b1, uy, fmaf(b2, uz, dir_dot)));
          dux = fmaf(e_amp, b0, dux);
          duy = fmaf(e_amp, b1, duy);
          duz = fmaf(e_amp, b2, duz);
        }}
        // l = 2 (streaming without b2[5]/db2[5] register arrays)
        if (c < kC2) {{
          constexpr float kSqrt3 = 1.7320508075688772f;
          const float x2 = ux * ux, y2 = uy * uy, z2 = uz * uz;
          const float s2 = x2 + y2 + z2;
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
        // l = 3 (streaming without b3[7]/db3[7] register arrays)
        if constexpr (kLmax >= 3) {{
          if (c < kC3) {{
            constexpr float kSqrt5_8 = 0.7905694150420949f;
            constexpr float kSqrt15 = 3.872983346207417f;
            constexpr float kSqrt3_8 = 0.6123724356957945f;
            const float x2 = ux * ux, y2 = uy * uy, z2 = uz * uz;
            const float s2 = x2 + y2 + z2;
            const float f5z = 5.0f * z2 - s2;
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
        const float4 cg = __ldg(row_sp + 1 + c);
        const float g = eval_cubic(cg, dt);
        const float dg = eval_cubic_d1_raw(cg, dt);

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

    if (l8 == 0) {{
      d_r = in_b ? (d_r * kInvH) : 0.0f;
      const float u_dot_du = fmaf(ux, dux, fmaf(uy, duy, uz * duz));
      const float gx = fmaf(d_r, ux, (dux - u_dot_du * ux) * inv_r);
      const float gy = fmaf(d_r, uy, (duy - u_dot_du * uy) * inv_r);
      const float gz = fmaf(d_r, uz, (duz - u_dot_du * uz) * inv_r);

      // Pure FP32 accumulation + 16-byte-aligned RED.ADD.F32 scatter (stride 4).
      fx_dst += gx;
      fy_dst += gy;
      fz_dst += gz;

      atomicAdd(d_f_f32 + static_cast<size_t>(j) * 4ULL + 0ULL, -gx);
      atomicAdd(d_f_f32 + static_cast<size_t>(j) * 4ULL + 1ULL, -gy);
      atomicAdd(d_f_f32 + static_cast<size_t>(j) * 4ULL + 2ULL, -gz);

      if (compute_virial) {{
        v0 = fmaf(-dx, gx, v0);
        v1 = fmaf(-dy, gy, v1);
        v2 = fmaf(-dz, gz, v2);
        v3 = fmaf(-0.5f, fmaf(dx, gy, dy * gx), v3);
        v4 = fmaf(-0.5f, fmaf(dx, gz, dz * gx), v4);
        v5 = fmaf(-0.5f, fmaf(dy, gz, dz * gy), v5);
      }}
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
  if (compute_virial) {{
    v0 = red4_f(v0); v1 = red4_f(v1); v2 = red4_f(v2);
    v3 = red4_f(v3); v4 = red4_f(v4); v5 = red4_f(v5);
  }}
  if (lane == 0) {{
    atomicAdd(d_f_f32 + static_cast<size_t>(i) * 4ULL + 0ULL, fx_dst);
    atomicAdd(d_f_f32 + static_cast<size_t>(i) * 4ULL + 1ULL, fy_dst);
    atomicAdd(d_f_f32 + static_cast<size_t>(i) * 4ULL + 2ULL, fz_dst);
    if (compute_virial) {{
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
    fwd_launch = f"""  {{
    const int32_t n_nodes = ctx->csr.n_nodes;
    float* out_m = reinterpret_cast<float*>(ctx->dynamic_arena + ctx->dyn_offsets[{fwd_out_dyn_slot}]);
    const float4* spl_p = reinterpret_cast<const float4*>(ctx->static_arena + {spline_off}ULL);
    const float* sc_p = reinterpret_cast<const float*>(ctx->static_arena + {scale_off}ULL);
    const float* sh_p = reinterpret_cast<const float*>(ctx->static_arena + {shift_off}ULL);
    const float* mx_p = {mix_ptr_expr};
    if (n_nodes > 0) {{
      if (n_nodes <= 384) {{
        cudaMemsetAsync(out_m, 0, static_cast<size_t>(n_nodes) * {S} * sizeof(float), stream);
        const int blocks = (n_nodes * 8 + 3) / 4;
        {prefix}csr_edge::{prefix}csr_edge_fwd_kernel<8><<<blocks, 128, 0, stream>>>(
            n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4,
            ctx->csr.d_edge_vec, ctx->csr.d_dst_type, ctx->csr.d_src_type_e,
            spl_p, sc_p, sh_p, mx_p, out_m);
      }} else if (n_nodes <= 768) {{
        cudaMemsetAsync(out_m, 0, static_cast<size_t>(n_nodes) * {S} * sizeof(float), stream);
        const int blocks = (n_nodes * 4 + 3) / 4;
        {prefix}csr_edge::{prefix}csr_edge_fwd_kernel<4><<<blocks, 128, 0, stream>>>(
            n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4,
            ctx->csr.d_edge_vec, ctx->csr.d_dst_type, ctx->csr.d_src_type_e,
            spl_p, sc_p, sh_p, mx_p, out_m);
      }} else if (n_nodes <= 8192) {{
        cudaMemsetAsync(out_m, 0, static_cast<size_t>(n_nodes) * {S} * sizeof(float), stream);
        const int blocks = (n_nodes * 2 + 3) / 4;
        {prefix}csr_edge::{prefix}csr_edge_fwd_kernel<2><<<blocks, 128, 0, stream>>>(
            n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4,
            ctx->csr.d_edge_vec, ctx->csr.d_dst_type, ctx->csr.d_src_type_e,
            spl_p, sc_p, sh_p, mx_p, out_m);
      }} else {{
        const int blocks = (n_nodes + 3) / 4;
        {prefix}csr_edge::{prefix}csr_edge_fwd_kernel<1><<<blocks, 128, 0, stream>>>(
            n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4,
            ctx->csr.d_edge_vec, ctx->csr.d_dst_type, ctx->csr.d_src_type_e,
            spl_p, sc_p, sh_p, mx_p, out_m);
      }}
    }}
  }}"""

    bwd_launch = f"""  {{
    const int32_t n_nodes = ctx->csr.n_nodes;
    const float* bar_m = reinterpret_cast<const float*>(ctx->dynamic_arena + ctx->dyn_offsets[{bwd_in_dyn_slot}]);
    const float4* spl_p = reinterpret_cast<const float4*>(ctx->static_arena + {spline_off}ULL);
    const float* sc_p = reinterpret_cast<const float*>(ctx->static_arena + {scale_off}ULL);
    const float* sh_p = reinterpret_cast<const float*>(ctx->static_arena + {shift_off}ULL);
    const float* mx_p = {mix_ptr_expr};
    if (n_nodes > 0) {{
      if (n_nodes <= 384) {{
        const int blocks = (n_nodes * 8 + 3) / 4;
        {prefix}csr_edge::{prefix}csr_edge_bwd_kernel<8><<<blocks, 128, 0, stream>>>(
            n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4,
            ctx->csr.d_edge_vec, ctx->csr.d_dst_type, ctx->csr.d_src_type_e,
            spl_p, sc_p, sh_p, mx_p, bar_m, ctx->csr.d_f_f32, ctx->csr.d_virial6, ctx->csr.compute_virial);
      }} else if (n_nodes <= 768) {{
        const int blocks = (n_nodes * 4 + 3) / 4;
        {prefix}csr_edge::{prefix}csr_edge_bwd_kernel<4><<<blocks, 128, 0, stream>>>(
            n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4,
            ctx->csr.d_edge_vec, ctx->csr.d_dst_type, ctx->csr.d_src_type_e,
            spl_p, sc_p, sh_p, mx_p, bar_m, ctx->csr.d_f_f32, ctx->csr.d_virial6, ctx->csr.compute_virial);
      }} else if (n_nodes <= 8192) {{
        const int blocks = (n_nodes * 2 + 3) / 4;
        {prefix}csr_edge::{prefix}csr_edge_bwd_kernel<2><<<blocks, 128, 0, stream>>>(
            n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4,
            ctx->csr.d_edge_vec, ctx->csr.d_dst_type, ctx->csr.d_src_type_e,
            spl_p, sc_p, sh_p, mx_p, bar_m, ctx->csr.d_f_f32, ctx->csr.d_virial6, ctx->csr.compute_virial);
      }} else {{
        const int blocks = (n_nodes + 3) / 4;
        {prefix}csr_edge::{prefix}csr_edge_bwd_kernel<1><<<blocks, 128, 0, stream>>>(
            n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4,
            ctx->csr.d_edge_vec, ctx->csr.d_dst_type, ctx->csr.d_src_type_e,
            spl_p, sc_p, sh_p, mx_p, bar_m, ctx->csr.d_f_f32, ctx->csr.d_virial6, ctx->csr.compute_virial);
      }}
    }}
  }}"""

    return code, fwd_launch, bwd_launch
