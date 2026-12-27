"""Symbolic dynamic-extent native CUDA resident AOT emitter for planned TensorIR programs.

Sibling of :mod:`generativeqc_compiler.tensor.cpu_resident_dynamic_emit` and
:mod:`generativeqc_compiler.tensor.webgpu_emit`: compiles ANY dynamic-extent
:class:`TensorPlan` (such as an Array-API traced MLIP energy + reverse-mode AD
program with symbolic axes ``N`` and ``E``) into standalone zero-LibTorch CUDA
C++ source plus an external ``weights.bin`` sharing the exact byte layout of
the CPU/WASM and WebGPU emitters.

Key generic compiler passes
---------------------------
1. **Factorized CSR EdgeMapReduce / EdgeAdjoint fusion**
   (:mod:`generativeqc_compiler.tensor.cuda_dynamic_edge_fusion`): eliminates
   multi-GB ``[E, C]`` HBM materialization and emits warp-cooperative
   ``EdgeWidth=8`` coalesced ``float4`` spline kernels with distributive-law
   per-source-type affine hoisting and deterministic 64-bit fixed-point atomic
   force scatter.
2. **Per-node subgraph fusion (``NodeLocal``)**:
   - Pure elementwise chains on uniform ``(N, W)`` shapes emit 128-bit
     vectorized ``float4`` register-fused kernels (zero SMEM, zero write-back).
   - General per-node contraction/gather/scatter/concat subgraphs emit
     ``NodeWidth=8`` warp-cooperative shared-memory kernels with greedy
     first-fit intra-region SMEM lifetime packing and ``__syncwarp()``
     synchronization (zero ``__syncthreads()``, zero HBM traffic for internal
     intermediates).
3. **Direct cuBLAS GEMM lowering**: large ``(N, K) @ (K, M)`` contractions
   lower to ``cublasGemmEx`` supporting ``fp32``, ``tf32``, and ``fp16``
   (``CUDA_R_16F`` with ``CUBLAS_COMPUTE_32F`` FP32 accumulation and
   pre-converted static FP16 weight shadow buffers).
4. **General standalone dynamic CUDA fallback**: every remaining TensorIR
   primitive (including warp/block-parallel FP64 scalar reductions and
   ``cubic_spline_1d``) lowers to exact dynamic-extent CUDA kernels so 100% of
   TensorIR programs compile cleanly.
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from generativeqc_compiler.common.arena_pack import ArenaInterval, pack_arena_intervals

from .cpu_resident_dynamic_emit import (
    DynamicAxisSpec,
    SymDim,
    _gemm_sym_dims,
    _pack_static_arena,
    _sym_product,
    _sym_strides,
    _uniform_constant_value,
    pack_dynamic_weights_blob,
    propagate_symbolic_shapes,
)
from .cpu_resident_emit import (
    _PREFIX_RE,
    _accumulation_dtype,
    _ctype,
    _zero,
)
from .cuda_dag_schedule import DagOp, schedule_cuda_dag_lanes
from .cuda_dtype import scalar_type
from .cuda_dynamic_bilinear_scatter import (
    BilinearSplineScatterMatch,
    emit_bilinear_spline_scatter_bwd_call,
    emit_bilinear_spline_scatter_fwd_call,
    emit_bilinear_spline_scatter_kernels,
    match_bilinear_spline_scatter_regions,
)
from .cuda_dynamic_bss_inline_edge import (
    BssInlineEdgeMatch,
    emit_bss_inline_edge_kernels,
    match_bss_inline_edge_csr,
)
from .cuda_dynamic_edge_fusion import (
    FactorizedCsrEdgeMatch,
    emit_factorized_csr_edge_kernels,
    match_factorized_csr_edge_regions,
)
from .cuda_dynamic_mlp_fusion import (
    FusedFp32MlpMatch,
    can_emit_fused_fp16_mlp,
    emit_fused_fp16_mlp_kernels,
    emit_fused_fp32_mlp_kernels,
    match_fused_fp32_mlp_chain,
)
from .cuda_gemm import gemm_contract
from .cuda_plan import ALIGNMENT, ELEMENTWISE, _index_table_values, aligned
from .ir import BINARY_TRANSCENDENTALS, COMPARISONS, TRANSCENDENTALS
from .rational_power import emit_rational_power_statements
from .scaled_arithmetic import emit_scaled_bilinear


@dataclass(frozen=True)
class CudaResidentDynamicBundle:
    """Compiled dynamic-extent CUDA C++ source, external weight blob, and metadata."""

    cuda_source: str
    weights_blob: bytes
    manifest: dict[str, typing.Any]


@dataclass(frozen=True)
class _NodeLocalRegion:
    region_id: int
    steps: tuple[int, ...]
    external_outputs: frozenset[int]
    smem_offsets: dict[int, int]  # step_idx -> float offset inside per-row SMEM
    smem_floats: int
    is_vec_ew: bool
    vec_width: int
    sym_name: str = "N"
    remat_steps: tuple[int, ...] = ()
    smem_aliases: frozenset[int] = frozenset()
    smem_inlines: frozenset[int] = frozenset()


def _leading_sym_axis(shape: tuple[SymDim, ...], node_sym: str) -> int | None:
    """Return axis index of ``node_sym`` if all preceding axes are static size 1
    and all following axes are static, else ``None``."""
    for ax, d in enumerate(shape):
        if d.sym == node_sym:
            return ax if all(x.is_static for x in shape[ax + 1 :]) else None
        if not (d.is_static and d.factor == 1):
            return None
    return None


def _local_eff_shape(
    shape: tuple[SymDim, ...], node_sym: str | None
) -> tuple[bool, tuple[SymDim, ...]]:
    """Return ``(is_local, eff_shape)`` replacing the leading ``node_sym`` axis
    (even after leading static size-1 axes) with its static factor."""
    if node_sym is None or not shape:
        return False, shape
    ax = _leading_sym_axis(shape, node_sym)
    if ax is None:
        return False, shape
    return True, (*shape[:ax], SymDim(None, shape[ax].factor), *shape[ax + 1 :])


def _emit_cuda_rational_power(
    v_expr: str,
    exponent: tuple[int, int] | Fraction,
    *,
    dtype: str,
    ty: str,
    preamble: list[str],
    tmp_counter: list[int],
) -> str:
    """Lower positive-base rational ``power`` to CUDA sqrt/cbrt/rsqrt ops."""
    tid = tmp_counter[0]
    tmp_counter[0] += 1
    base_var = f"pwb_{tid}"
    suf = "f" if dtype == "float32" else ""
    lowered = emit_rational_power_statements(
        base_var,
        exponent,
        ctype=ty,
        one_literal="1.0f" if dtype == "float32" else "1.0",
        mul=lambda lhs, rhs: f"(({lhs}) * ({rhs}))",
        div=lambda lhs, rhs: f"(({lhs}) / ({rhs}))",
        sqrt=lambda arg: f"sqrt{suf}({arg})",
        cbrt=lambda arg: f"cbrt{suf}({arg})",
        rsqrt=lambda arg: f"rsqrt{suf}({arg})",
        prefix=f"pw_{tid}",
    )
    if lowered is not None:
        setup_lines, expr = lowered
        if expr == base_var and not setup_lines:
            return v_expr
        if setup_lines or base_var in expr:
            preamble.append(f"const {ty} {base_var} = {v_expr};")
            preamble.extend(setup_lines)
        return expr
    fn = "powf" if dtype == "float32" else "pow"
    return f"{fn}({v_expr}, {_cuda_lit(dtype, exponent)})"


def _cuda_lit(dtype: str, value: typing.Any) -> str:
    """Spell a TensorIR scalar literal using the shared DFT ``cuda_dtype`` contract."""
    if dtype == "bool":
        return "true" if bool(value) else "false"
    if dtype == "int64":
        return f"{int(value)}LL"
    sc = scalar_type(dtype)
    if isinstance(value, tuple):
        return sc.literal(value)
    fval = float(value)
    if dtype == "float32":
        return f"{fval:.9e}{sc.suffix}"
    return f"{fval:.17e}{sc.suffix}"


def _cuda_cast(expr: str, src_dtype: str, dst_dtype: str) -> str:
    if src_dtype == dst_dtype:
        return expr
    return f"static_cast<{_ctype(dst_dtype)}>({expr})"


def _cuda_sym_expr(
    dim: SymDim, sym_ids: typing.Mapping[str, int], *, use_i32: bool = False
) -> str:
    if dim.sym is None:
        return f"{dim.factor}" if use_i32 else f"{dim.factor}LL"
    sid = sym_ids[dim.sym]
    if dim.factor == 1:
        return f"sym{sid}"
    return f"({dim.factor}LL * sym{sid})"


def _cuda_sym_coord(
    linear: str,
    shape: typing.Sequence[SymDim],
    axis: int,
    sym_ids: typing.Mapping[str, int],
    *,
    use_i32: bool = False,
) -> str:
    stride = _sym_product(shape[axis + 1 :])
    extent = shape[axis]
    if extent.is_static and extent.factor == 1:
        return "0" if use_i32 else "0LL"
    lead_unit = all(s.is_static and s.factor == 1 for s in shape[:axis])
    if axis == 0 or lead_unit:
        if stride.is_static and stride.factor == 1:
            return f"({linear})"
        return f"(({linear}) / ({_cuda_sym_expr(stride, sym_ids, use_i32=use_i32)}))"
    ext_expr = _cuda_sym_expr(extent, sym_ids, use_i32=use_i32)
    if stride.is_static and stride.factor == 1:
        return f"(({linear}) % ({ext_expr}))"
    return f"((({linear}) / ({_cuda_sym_expr(stride, sym_ids, use_i32=use_i32)})) % ({ext_expr}))"


def _cuda_sym_flat(
    coordinates: typing.Sequence[str],
    shape: typing.Sequence[SymDim],
    sym_ids: typing.Mapping[str, int],
    *,
    use_i32: bool = False,
) -> str:
    terms: list[str] = []
    for coord, stride in zip(coordinates, _sym_strides(shape), strict=True):
        if coord in ("0", "0LL", "(0)", "(0LL)"):
            continue
        if stride.is_static and stride.factor == 1:
            terms.append(f"({coord})")
        else:
            terms.append(
                f"(({coord}) * ({_cuda_sym_expr(stride, sym_ids, use_i32=use_i32)}))"
            )
    return " + ".join(terms) or ("0" if use_i32 else "0LL")


def _is_cublas_gemm_step(
    plan: typing.Any,
    i: int,
    sym_shapes: list[tuple[SymDim, ...]],
    absorbed: frozenset[int],
    *,
    uniform_constants: typing.Mapping[int, typing.Any]
    | typing.AbstractSet[int] = frozenset(),
    node_invariant_widths: typing.Mapping[int, int] | None = None,
) -> bool:
    step = plan.steps[i]
    if step.virtual or i in absorbed or step.node.op != "einsum":
        return False
    if step.node.spec.dtype != "float32":
        return False
    for ch in step.inputs:
        if plan.steps[ch].virtual or ch in uniform_constants:
            return False
        if node_invariant_widths is not None and ch in node_invariant_widths:
            return False
    kind = str(getattr(step, "gemm", ""))
    if not kind.startswith("direct-"):
        return False
    g = gemm_contract(step.node)
    if g is None:
        return False
    b_dim, m_dim, n_dim, k_dim = _gemm_sym_dims(plan, i, sym_shapes)
    swapped = kind.startswith("direct-swap-")
    a_step, b_step = (
        (step.inputs[1], step.inputs[0])
        if swapped
        else (step.inputs[0], step.inputs[1])
    )
    if swapped:
        m_dim, n_dim = n_dim, m_dim
    # Case 1: unbatched (B=1), dynamic M, static N & K -> cublasGemmEx.
    # Edge-axis ("E") contractions routinely have 10^4-10^6 rows (~100x more than
    # atom-axis "N"), and multi-row contractions (m_dim.factor > 1, e.g. (7*E, 32)
    # x (32, 48)) carry GFLOPs of dense work that run 15-35x faster on cuBLAS
    # Tensor Cores than in scalar per-row node_local loops.
    if b_dim.is_static and b_dim.factor == 1:
        if m_dim.is_static or not n_dim.is_static or not k_dim.is_static:
            return False
        if _sym_product(sym_shapes[a_step]) != SymDim(
            m_dim.sym, m_dim.factor * k_dim.factor
        ) or _sym_product(sym_shapes[b_step]) != SymDim(
            None, k_dim.factor * n_dim.factor
        ):
            return False
        if m_dim.sym == "E":
            return (
                min(n_dim.factor, k_dim.factor) >= 4
                and (m_dim.factor * n_dim.factor * k_dim.factor) >= 256
            )
        return (
            min(n_dim.factor, k_dim.factor) >= 4
            and (m_dim.factor * n_dim.factor * k_dim.factor) >= 2048
        )
    # Case 2: static batch B > 1, dynamic M, static N & K -> cublasGemmStridedBatchedEx.
    if b_dim.is_static and b_dim.factor > 1:
        if m_dim.is_static or not n_dim.is_static or not k_dim.is_static:
            return False
        if _sym_product(sym_shapes[a_step]) != SymDim(
            m_dim.sym, b_dim.factor * m_dim.factor * k_dim.factor
        ) or _sym_product(sym_shapes[b_step]) != SymDim(
            None, b_dim.factor * k_dim.factor * n_dim.factor
        ):
            return False
        if m_dim.sym == "E":
            return (
                min(n_dim.factor, k_dim.factor) >= 4
                and (b_dim.factor * m_dim.factor * n_dim.factor * k_dim.factor) >= 512
            )
        return (b_dim.factor * n_dim.factor * k_dim.factor) >= 4096
    # Case 3: dynamic batch B, static M, N, K (e.g. Lebedev / multi-head contractions)
    # -> cublasGemmStridedBatchedEx (supports dynamic x dynamic operands on Tensor Cores!).
    # Require min(M, N, K) >= 16 and M*N*K >= 4096 so tiny/unaligned batched contractions
    # (e.g. 4x4 or 7x9 equivariant SO(2)/Wigner-D rotations with B=E) stay fused inside
    # warp-per-row NodeLocal kernels instead of falling back to low-occupancy align1 WMMA
    # + 2x FP32->FP16 cast launches.
    if not b_dim.is_static and m_dim.is_static and n_dim.is_static and k_dim.is_static:
        if _sym_product(sym_shapes[a_step]) != SymDim(
            b_dim.sym, b_dim.factor * m_dim.factor * k_dim.factor
        ) or _sym_product(sym_shapes[b_step]) != SymDim(
            b_dim.sym, b_dim.factor * k_dim.factor * n_dim.factor
        ):
            return False
        return (
            min(m_dim.factor, n_dim.factor, k_dim.factor) >= 16
            and (m_dim.factor * n_dim.factor * k_dim.factor) >= 4096
        )
    return False


def _collect_virtual_deps(plan: typing.Any, root: int) -> list[int]:
    """Return all virtual steps transitively referenced by ``root`` (excluding root)."""
    out: list[int] = []
    seen: set[int] = set()

    def _visit(idx: int) -> None:
        for ch in plan.steps[idx].inputs:
            if ch in seen:
                continue
            seen.add(ch)
            if plan.steps[ch].virtual:
                _visit(ch)
                out.append(ch)

    _visit(root)
    return out


def _is_node_local_step(
    plan: typing.Any,
    i: int,
    sym_shapes: list[tuple[SymDim, ...]],
    uniform_constants: typing.Mapping[int, typing.Any],
    absorbed: frozenset[int],
    gemm_steps: frozenset[int],
    node_sym: str,
) -> bool:
    """Return True if materialized step ``i`` executes purely per node on ``node_sym``."""
    step = plan.steps[i]
    if step.virtual or i in absorbed or i in gemm_steps or i in uniform_constants:
        return False
    node = step.node
    if node.op in (
        "input",
        "constant",
        "runtime_indexed_scatter_add",
        "runtime_indexed_max",
        "runtime_cartesian_scatter_add",
        "runtime_segment_sum",
        "runtime_segment_broadcast",
        "grouped_einsum",
    ):
        return False
    if node.spec.dtype != "float32":
        return False
    ss = sym_shapes[i]
    out_sym_ax = _leading_sym_axis(ss, node_sym)
    if out_sym_ax is None:
        return False
    # Check transitive virtual inputs & materialized operands.
    all_to_check = [i, *_collect_virtual_deps(plan, i)]
    for idx in all_to_check:
        nd = plan.steps[idx].node
        if nd.op in (
            "runtime_indexed_scatter_add",
            "runtime_indexed_max",
            "runtime_cartesian_scatter_add",
            "runtime_cartesian_select",
            "runtime_segment_sum",
            "runtime_segment_broadcast",
            "grouped_einsum",
        ):
            return False
        if nd.op == "runtime_indexed_select":
            # Allowed when gathering from a static table OR a materialized dynamic
            # table on another symbol (e.g. (N, W) indexed by (E,) dst_idx/src_idx),
            # provided every dynamic axis of the table is covered by 1D node_sym maps.
            src_step_sel = plan.steps[idx].inputs[0]
            src_s = sym_shapes[src_step_sel]
            sel_axes = set(nd.attrs["axes"])
            if not all(d.is_static for d in src_s):
                if plan.steps[src_step_sel].virtual:
                    return False
                if any(
                    not d.is_static and ax not in sel_axes for ax, d in enumerate(src_s)
                ):
                    return False
                if any(d.sym == node_sym for d in src_s):
                    return False
            if any(
                sym_shapes[m] != (SymDim(node_sym, 1),)
                for m in plan.steps[idx].inputs[1:]
            ):
                return False
        if nd.op == "reduce":
            # Dynamic symbol axis must NOT be reduced.
            src_s = sym_shapes[plan.steps[idx].inputs[0]]
            if any(not src_s[ax].is_static for ax in nd.attrs["axes"]):
                return False
        if nd.op == "einsum":
            # Avoid trapping wide contractions (>2560 outputs/row) inside 1-warp/row kernels.
            if int(_sym_product(sym_shapes[idx]).factor) > 2560:
                return False
            # Ensure node_sym appears at a leading axis of output and is NEVER contracted.
            out_lbls = nd.attrs["output"]
            in_lbls_list = nd.attrs["labels"]
            idx_ax = _leading_sym_axis(sym_shapes[idx], node_sym)
            if not out_lbls or idx_ax is None:
                return False
            out_lbl_set = set(out_lbls)
            out_ax_lbl = out_lbls[idx_ax]
            saw_out_ax_node = False
            for ch, lbls in zip(plan.steps[idx].inputs, in_lbls_list, strict=True):
                cs = sym_shapes[ch]
                if not all(d.is_static for d in cs) and (
                    _leading_sym_axis(cs, node_sym) is None
                ):
                    return False
                for lbl, dim in zip(lbls, cs, strict=True):
                    if lbl == out_ax_lbl and dim.sym == node_sym:
                        saw_out_ax_node = True
                    if lbl not in out_lbl_set and not dim.is_static:
                        return False
            if not saw_out_ax_node:
                return False
        # Verify every non-virtual input is either static or leading node_sym
        # (except the indexed source table of runtime_indexed_select, validated above).
        for inp_pos, ch in enumerate(plan.steps[idx].inputs):
            if inp_pos == 0 and nd.op == "runtime_indexed_select":
                continue
            if plan.steps[ch].virtual:
                continue
            cs = sym_shapes[ch]
            if not all(d.is_static for d in cs) and (
                _leading_sym_axis(cs, node_sym) is None
            ):
                return False
    return True


def _is_pure_vec_ew_step(
    plan: typing.Any,
    i: int,
    sym_shapes: list[tuple[SymDim, ...]],
    width: int,
    node_sym: str,
) -> bool:
    """Return True if step ``i`` (and its virtual tree) is pure elementwise on ``(node_sym, width)``."""
    allowed_ops = (
        "add",
        "multiply",
        "divide",
        "scaled_bilinear",
        "exp",
        "sqrt",
        "tanh",
        "sin",
        "cos",
        "log",
        "power",
        "stop_gradient",
        "where",
        "broadcast",
        "reshape",
        "cast",
    )
    if _sym_product(sym_shapes[i]) != SymDim(node_sym, width):
        return False
    for idx in (i, *_collect_virtual_deps(plan, i)):
        st = plan.steps[idx]
        nd = st.node
        if nd.op not in allowed_ops:
            return False
        if nd.spec.dtype != "float32":
            return False
        for ch in st.inputs:
            if plan.steps[ch].virtual:
                continue
            cs = sym_shapes[ch]
            p = _sym_product(cs)
            if p.is_static:
                continue
            if p not in (SymDim(node_sym, width), SymDim(node_sym, 1)):
                return False
    return True


def _pack_smem_intervals(
    steps: typing.Sequence[int],
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    external_outputs: frozenset[int],
    *,
    align: int = 4,
) -> tuple[dict[int, int], int, frozenset[int], frozenset[int]]:
    """Greedy first-fit interval packer for per-node SMEM float slots.

    Supports zero-copy ``reshape``/``stop_gradient`` aliasing and zero-SMEM
    inlining of pure ``transpose`` and single-use contiguous-slice ``scatter_add``
    steps directly into their consumers' SMEM read expressions.
    """
    last_pos = {s: idx for idx, s in enumerate(steps)}
    # Count direct/virtual-mediated uses of every step inside `steps`.
    use_count: dict[int, int] = {s: 0 for s in steps}
    for s in steps:
        deps = [s, *_collect_virtual_deps(plan, s)]
        seen_in_s: set[int] = set()
        for d in deps:
            for ch in plan.steps[d].inputs:
                if (
                    not plan.steps[ch].virtual
                    and ch in last_pos
                    and ch not in seen_in_s
                ):
                    seen_in_s.add(ch)
                    use_count[ch] += 1

    # Identify zero-copy reshape/stop_gradient aliases and inlineable pure index-view
    # (transpose/reshape/slice/broadcast/stop_gradient), single-use contiguous-slice
    # scatter_add, or tiny cheap elementwise steps within SMEM.
    # (Note: intentionally exclude `concat` because inlining concat into contraction loops
    # extends both inputs' SMEM lifetimes and duplicates branches inside inner loops.)
    pure_view_ops = frozenset(
        ("reshape", "transpose", "slice", "broadcast", "stop_gradient")
    )
    cheap_ew_ops = frozenset(("add", "subtract", "multiply", "neg", "scale"))

    def _is_pure_smem_view(step_i: int, depth: int = 0) -> bool:
        """Return True if step_i is a pure single-input index-view chain rooted inside `last_pos`."""
        if depth > 6:
            return False
        st_c = plan.steps[step_i]
        op_c = st_c.node.op
        if op_c not in pure_view_ops or len(st_c.inputs) != 1:
            return False
        src_c = st_c.inputs[0]
        if not plan.steps[src_c].virtual:
            return src_c in last_pos
        return _is_pure_smem_view(src_c, depth + 1)

    def _is_tiny_inline_ew(step_i: int) -> bool:
        """Return True for tiny (<=4 floats, <=2 uses) cheap EW ops on SMEM/const inputs."""
        st_c = plan.steps[step_i]
        if st_c.node.op not in cheap_ew_ops or use_count.get(step_i, 0) > 2:
            return False
        sz_c = int(_sym_product(sym_shapes[step_i]).factor)
        if sz_c > 4:
            return False
        for ch_c in st_c.inputs:
            if plan.steps[ch_c].node.op == "constant":
                continue
            if plan.steps[ch_c].virtual:
                if not _is_pure_smem_view(ch_c):
                    return False
            elif ch_c not in last_pos or ch_c in inline_steps:
                return False
        return True

    alias_root: dict[int, int] = {}
    inline_steps: set[int] = set()
    for s in steps:
        if s in external_outputs:
            continue
        st = plan.steps[s]
        op = st.node.op
        if op in ("reshape", "stop_gradient") and len(st.inputs) == 1:
            src = st.inputs[0]
            if (
                not plan.steps[src].virtual
                and src in last_pos
                and src not in inline_steps
            ):
                alias_root[s] = alias_root.get(src, src)
            elif _is_pure_smem_view(s):
                inline_steps.add(s)
        elif op in pure_view_ops:
            if _is_pure_smem_view(s):
                inline_steps.add(s)
        elif op == "scatter_add" and use_count.get(s, 0) == 1:
            positions = st.node.attrs.get("positions")
            if positions and positions == tuple(
                range(positions[0], positions[0] + len(positions))
            ):
                inline_steps.add(s)
        elif _is_tiny_inline_ew(s):
            inline_steps.add(s)

    # Compute internal last use index within `steps`, transitively propagating
    # consumer positions back through virtuals, alias_root, and inline_steps so
    # backing SMEM slots are never freed while an alias or inline view is live!
    internal_last: dict[int, int] = {}

    def _mark_deps(step_i: int, pos: int) -> None:
        stack = [step_i]
        visited: set[int] = set()
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            for d in (cur, *_collect_virtual_deps(plan, cur)):
                for ch in plan.steps[d].inputs:
                    if plan.steps[ch].virtual or ch not in last_pos:
                        continue
                    if ch in inline_steps:
                        stack.append(ch)
                    else:
                        r = alias_root.get(ch, ch)
                        internal_last[r] = max(internal_last.get(r, 0), pos)

    for pos, s in enumerate(steps):
        if s in alias_root or s in inline_steps:
            continue
        _mark_deps(s, pos)

    intervals: list[ArenaInterval[int]] = []
    for pos, s in enumerate(steps):
        if s in inline_steps or s in alias_root:
            continue
        # If `s` is ONLY an external output and never read by a later step inside
        # this region, it writes directly to HBM and needs zero SMEM!
        if s in external_outputs and s not in internal_last:
            continue
        sz = int(_sym_product(sym_shapes[s]).factor)
        # Align to `align` floats (4 for warp-cooperative SMEM, 1 for register-local scalar rows).
        aligned_sz = (sz + align - 1) & ~(align - 1) if align > 1 else sz
        intervals.append(
            ArenaInterval(
                key=s,
                aligned_bytes=aligned_sz,
                first_phase=pos,
                last_phase=max(pos, internal_last.get(s, pos)),
            )
        )

    packed = pack_arena_intervals(intervals, alignment=max(1, align))
    offsets: dict[int, int] = dict(packed.offsets)
    for s in steps:
        if s in alias_root:
            root = alias_root[s]
            if root in offsets:
                offsets[s] = offsets[root]

    return (
        offsets,
        packed.total_bytes,
        frozenset(s for s in alias_root if s in offsets),
        frozenset(inline_steps),
    )


def _plan_node_local_regions(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    uniform_constants: typing.Mapping[int, typing.Any],
    absorbed: frozenset[int],
    gemm_steps: frozenset[int],
    node_sym: str,
    *,
    barriers: frozenset[int] = frozenset(),
    force_materialize: frozenset[int] = frozenset(),
    absorbed_boundary_inputs: frozenset[int] | None = None,
    max_smem_floats: int = 2560,
) -> list[_NodeLocalRegion]:
    """Partition maximal contiguous node-local step chains into fused GPU regions."""
    eligible = [
        _is_node_local_step(
            plan, i, sym_shapes, uniform_constants, absorbed, gemm_steps, node_sym
        )
        for i in range(len(plan.steps))
    ]
    output_steps = {idx for _, idx in plan.outputs}

    # Precompute consumers of every materialized step (through virtual wrappers),
    # including virtual steps forced to materialize for BSS / external bindings.
    consumers: dict[int, set[int]] = {i: set() for i in range(len(plan.steps))}
    for i, st in enumerate(plan.steps):
        if (
            (st.virtual and i not in force_materialize)
            or i in absorbed
            or i in uniform_constants
        ):
            continue
        for d in (i, *_collect_virtual_deps(plan, i)):
            for ch in plan.steps[d].inputs:
                if not plan.steps[ch].virtual:
                    consumers[ch].add(i)

    # Mark externally-consumed steps (model outputs, forced-materialized boundary
    # tensors, and live inputs of absorbed subgraphs). When the caller provides
    # exact `absorbed_boundary_inputs` for fused kernels (CSR edge / fused MLP / BSS),
    # avoid forcing dead internal intermediates of absorbed subgraphs to HBM.
    external_forced: set[int] = set(output_steps) | set(force_materialize)
    if absorbed_boundary_inputs is not None:
        external_forced.update(absorbed_boundary_inputs)
        for i in force_materialize:
            for d in (i, *_collect_virtual_deps(plan, i)):
                for ch in plan.steps[d].inputs:
                    if not plan.steps[ch].virtual and ch not in absorbed:
                        external_forced.add(ch)
    else:
        for i in absorbed | force_materialize:
            for d in (i, *_collect_virtual_deps(plan, i)):
                for ch in plan.steps[d].inputs:
                    if not plan.steps[ch].virtual and ch not in absorbed:
                        external_forced.add(ch)

    regions: list[_NodeLocalRegion] = []
    cur_chain: list[int] = []

    def _finalize(chain: list[int]) -> None:
        if not chain:
            return
        # Split into sub-regions if SMEM exceeds max_smem_floats or to separate
        # pure vectorized elementwise chains from contraction chains.
        sub_chains: list[list[int]] = []
        idx = 0
        while idx < len(chain):
            # Try growing a pure vectorized elementwise chain first when width%4==0
            # (only split single-step EW off SMEM when width >= 192 or chain length >= 2,
            # keeping 1-step descriptor normalization/de-normalization fused into SMEM!).
            s0 = chain[idx]
            w0 = int(_sym_product(sym_shapes[s0]).factor)
            if (
                w0 >= 16
                and (w0 % 4 == 0)
                and _is_pure_vec_ew_step(plan, s0, sym_shapes, w0, node_sym)
            ):
                ew_group = [s0]
                j = idx + 1
                while j < len(chain) and _is_pure_vec_ew_step(
                    plan, chain[j], sym_shapes, w0, node_sym
                ):
                    ew_group.append(chain[j])
                    j += 1
                if len(ew_group) >= 2 or j == len(chain) or w0 >= 192:
                    sub_chains.append(ew_group)
                    idx = j
                    continue
            # Otherwise grow a general SMEM region up to max_smem_floats.
            grp = [s0]
            j = idx + 1
            while j < len(chain):
                sj = chain[j]
                wj = int(_sym_product(sym_shapes[sj]).factor)
                # Break before a multi-step wide pure-elementwise chain (e.g. fitting MLP silu)
                # so it gets the 128-bit float4 kernel, while keeping 1-step normalizations
                # (e.g. width 144) fused inside the SMEM subgraph to avoid HBM round-trips.
                if (
                    wj >= 128
                    and (wj % 4 == 0)
                    and _is_pure_vec_ew_step(plan, sj, sym_shapes, wj, node_sym)
                    and (
                        j + 1 < len(chain)
                        and _is_pure_vec_ew_step(
                            plan, chain[j + 1], sym_shapes, wj, node_sym
                        )
                    )
                ):
                    break
                cand = grp + [sj]
                cand_set = set(cand)
                cand_ext = frozenset(
                    s
                    for s in cand
                    if s in external_forced
                    or any(u not in cand_set for u in consumers[s])
                )
                _, smem_sz, _, _ = _pack_smem_intervals(
                    cand, plan, sym_shapes, cand_ext
                )
                if smem_sz > max_smem_floats:
                    break
                grp = cand
                j += 1
            sub_chains.append(grp)
            idx = j

        for grp in sub_chains:
            # Keep single-step regions only if they are pure vec_ew (for float4!)
            # or length >= 2 (for SMEM fusion).
            w0 = int(_sym_product(sym_shapes[grp[0]]).factor)
            is_ew = (
                w0 >= 16
                and (w0 % 4 == 0)
                and all(
                    _is_pure_vec_ew_step(plan, s, sym_shapes, w0, node_sym) for s in grp
                )
            )
            if len(grp) == 1 and not is_ew:
                continue
            grp_set = set(grp)
            ext_out = frozenset(
                s
                for s in grp
                if s in external_forced or any(u not in grp_set for u in consumers[s])
            )
            if is_ew:
                # For pure vec_ew, every element is independent across channels -> 0 SMEM!
                regions.append(
                    _NodeLocalRegion(
                        region_id=len(regions),
                        steps=tuple(grp),
                        external_outputs=ext_out,
                        smem_offsets={},
                        smem_floats=0,
                        is_vec_ew=True,
                        vec_width=w0,
                        sym_name=node_sym,
                    )
                )
            else:
                smem_offs, smem_floats, smem_aliases, smem_inlines = (
                    _pack_smem_intervals(grp, plan, sym_shapes, ext_out)
                )
                regions.append(
                    _NodeLocalRegion(
                        region_id=len(regions),
                        steps=tuple(grp),
                        external_outputs=ext_out,
                        smem_offsets=smem_offs,
                        smem_floats=smem_floats,
                        is_vec_ew=False,
                        vec_width=0,
                        sym_name=node_sym,
                        smem_aliases=smem_aliases,
                        smem_inlines=smem_inlines,
                    )
                )

    for i, st in enumerate(plan.steps):
        if i in barriers:
            _finalize(cur_chain)
            cur_chain = []
            continue
        if st.virtual or i in absorbed or i in uniform_constants:
            continue
        if st.node.op in ("input", "constant"):
            continue
        if eligible[i]:
            cur_chain.append(i)
        else:
            _finalize(cur_chain)
            cur_chain = []
    _finalize(cur_chain)
    return regions


def _emit_device_read_expr(
    step_idx: int,
    flat_expr: str,
    *,
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_ids: typing.Mapping[str, int],
    uniform_constants: typing.Mapping[int, typing.Any],
    static_offsets: typing.Mapping[int, int],
    table_offsets: typing.Mapping[int, int],
    dyn_slot_id: typing.Mapping[int, int],
    smem_offsets: typing.Mapping[int, int] | None,
    node_var: str | None,
    node_sym: str | None,
    local_vars: typing.Mapping[int, str] | None = None,
    node_invariant_widths: typing.Mapping[int, int] | None = None,
    use_dyn_offs_ptr: bool = False,
    smem_inlines: frozenset[int] = frozenset(),
    fp16_dyn_steps: frozenset[int] = frozenset(),
    mutable_static_steps: frozenset[int] = frozenset(),
    tmp_counter: list[int],
    preamble: list[str],
) -> str:
    """Recursively emit a CUDA expression reading element ``flat_expr`` of ``step_idx``."""
    step = plan.steps[step_idx]
    node = step.node
    dtype = node.spec.dtype
    ty = _ctype(dtype)

    if local_vars is not None and step_idx in local_vars:
        return local_vars[step_idx]

    if step_idx in uniform_constants:
        return _cuda_lit(dtype, uniform_constants[step_idx])

    if not step.virtual and step_idx not in smem_inlines:
        if smem_offsets is not None and step_idx in smem_offsets:
            # In NodeLocal SMEM mode, flat_expr is local index inside node `node_var`.
            return f"sm_node[{smem_offsets[step_idx]} + ({flat_expr})]"
        if step_idx in dyn_slot_id:
            slot = dyn_slot_id[step_idx]
            off_e = (
                f"__ldg(dyn_offs + {slot})" if use_dyn_offs_ptr else f"dyn_off_{slot}"
            )
            if (
                node_var is not None
                and node_sym is not None
                and _sym_product(sym_shapes[step_idx]).sym == node_sym
            ):
                inner = int(_sym_product(sym_shapes[step_idx]).factor)
                if step_idx in fp16_dyn_steps and dtype == "float32":
                    return f"__half2float(__ldg(reinterpret_cast<const __half*>(dyn_arena + {off_e}) + static_cast<size_t>({node_var}) * {inner}ULL + ({flat_expr})))"
                if dtype in ("float32", "float64", "int64"):
                    return f"__ldg(reinterpret_cast<const {ty}*>(dyn_arena + {off_e}) + static_cast<size_t>({node_var}) * {inner}ULL + ({flat_expr}))"
                return f"reinterpret_cast<const {ty}*>(dyn_arena + {off_e})[static_cast<size_t>({node_var}) * {inner}ULL + ({flat_expr})]"
            if step_idx in fp16_dyn_steps and dtype == "float32":
                return f"__half2float(__ldg(reinterpret_cast<const __half*>(dyn_arena + {off_e}) + ({flat_expr})))"
            return f"reinterpret_cast<const {ty}*>(dyn_arena + {off_e})[{flat_expr}]"
        off = static_offsets[step_idx]
        idx_e = flat_expr
        if (
            node_invariant_widths is not None
            and step_idx in node_invariant_widths
            and node_var is None
        ):
            idx_e = f"(({flat_expr}) % {node_invariant_widths[step_idx]}LL)"
        if dtype in ("float32", "float64", "int64") and (
            step_idx not in mutable_static_steps
        ):
            return f"__ldg(reinterpret_cast<const {ty}*>(static_arena + {off}ULL) + ({idx_e}))"
        return f"reinterpret_cast<const {ty}*>(static_arena + {off}ULL)[{idx_e}]"

    # Virtual or SMEM-inlined step: inline evaluation by reconstructing coordinates from flat_expr.
    args = step.inputs
    a = node.attrs
    if node.op in ("reshape", "stop_gradient"):
        return _emit_device_read_expr(
            args[0],
            flat_expr,
            plan=plan,
            sym_shapes=sym_shapes,
            sym_ids=sym_ids,
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            table_offsets=table_offsets,
            mutable_static_steps=mutable_static_steps,
            dyn_slot_id=dyn_slot_id,
            smem_offsets=smem_offsets,
            node_var=node_var,
            node_sym=node_sym,
            local_vars=local_vars,
            node_invariant_widths=node_invariant_widths,
            use_dyn_offs_ptr=use_dyn_offs_ptr,
            smem_inlines=smem_inlines,
            fp16_dyn_steps=fp16_dyn_steps,
            tmp_counter=tmp_counter,
            preamble=preamble,
        )
    shape = sym_shapes[step_idx]
    local_mode, eff_shape = _local_eff_shape(
        shape, node_sym if node_var is not None else None
    )
    use_i32 = local_mode and all(d.is_static for d in eff_shape)
    idx_ty = "unsigned int" if use_i32 else "int64_t"

    def _coord(ax: int, lin_var: str) -> str:
        return _cuda_sym_coord(lin_var, eff_shape, ax, sym_ids, use_i32=use_i32)

    def _child_flat(coords: list[str], ch_idx: int) -> str:
        _, eff_ch = _local_eff_shape(
            sym_shapes[ch_idx], node_sym if node_var is not None else None
        )
        ch_i32 = use_i32 and all(d.is_static for d in eff_ch)
        return _cuda_sym_flat(coords, eff_ch, sym_ids, use_i32=ch_i32)

    # Pure elementwise virtual ops pass `flat_expr` straight through without creating dead temporaries!
    if node.op in (
        "cast",
        "add",
        "multiply",
        "divide",
        "scaled_bilinear",
        "where",
        "logical_and",
        "logical_or",
        "logical_not",
        *TRANSCENDENTALS,
        *BINARY_TRANSCENDENTALS,
        *COMPARISONS,
    ):
        z_var = flat_expr
    else:
        tid = tmp_counter[0]
        tmp_counter[0] += 1
        z_var = f"z_{tid}"
        preamble.append(f"const {idx_ty} {z_var} = static_cast<{idx_ty}>({flat_expr});")

    def _rd(ch: int, f_expr: str) -> str:
        return _emit_device_read_expr(
            ch,
            f_expr,
            plan=plan,
            sym_shapes=sym_shapes,
            sym_ids=sym_ids,
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            table_offsets=table_offsets,
            mutable_static_steps=mutable_static_steps,
            dyn_slot_id=dyn_slot_id,
            smem_offsets=smem_offsets,
            node_var=node_var,
            node_sym=node_sym,
            local_vars=local_vars,
            node_invariant_widths=node_invariant_widths,
            use_dyn_offs_ptr=use_dyn_offs_ptr,
            smem_inlines=smem_inlines,
            fp16_dyn_steps=fp16_dyn_steps,
            tmp_counter=tmp_counter,
            preamble=preamble,
        )

    if node.op in ("reshape", "stop_gradient"):
        return _rd(args[0], z_var)
    if node.op == "cast":
        return _cuda_cast(
            _rd(args[0], z_var), plan.steps[args[0]].node.spec.dtype, dtype
        )
    if node.op == "transpose":
        c = [_coord(ax, z_var) for ax in range(len(eff_shape))]
        inv = [0] * len(a["axes"])
        for out_ax, in_ax in enumerate(a["axes"]):
            inv[in_ax] = out_ax
        return _rd(args[0], _child_flat([c[pos] for pos in inv], args[0]))
    if node.op == "slice":
        c = [_coord(ax, z_var) for ax in range(len(eff_shape))]
        suf = "" if use_i32 else "LL"
        src_c = [
            (
                f"{int(start)}{suf}"
                if c[ax] in ("0", "0LL")
                else f"(({c[ax]}) + {int(start)}{suf})"
            )
            for ax, (start, _) in enumerate(a["ranges"])
        ]
        return _rd(args[0], _child_flat(src_c, args[0]))
    if node.op == "broadcast":
        c = [_coord(ax, z_var) for ax in range(len(eff_shape))]
        src_c = [c[ax] for ax in a["axes"]]
        return _rd(args[0], _child_flat(src_c, args[0]))
    if node.op in ("gather", "indexed_gather"):
        c = [_coord(ax, z_var) for ax in range(len(eff_shape))]
        ax_g = a["axis"]
        positions = a.get("positions", ())
        src_c = list(c)
        if not positions:
            src_c[ax_g] = "0" if use_i32 else "0LL"
        elif all(p == positions[0] for p in positions):
            src_c[ax_g] = f"{positions[0]}" if use_i32 else f"{positions[0]}LL"
        else:
            t_off = table_offsets[step_idx]
            pos_v = f"gp_{tid}"
            preamble.append(
                f"const {idx_ty} {pos_v} = static_cast<{idx_ty}>(__ldg(reinterpret_cast<const int64_t*>(static_arena + {t_off}ULL) + ({c[ax_g]})));"
            )
            src_c[ax_g] = pos_v
        return _rd(args[0], _child_flat(src_c, args[0]))
    if node.op == "concat":
        c = [_coord(ax, z_var) for ax in range(len(eff_shape))]
        ax_c = a["axis"]
        out_v = f"cc_{tid}"
        preamble.append(f"{ty} {out_v} = {_zero(dtype)};")
        suf = "" if use_i32 else "LL"
        if all(sym_shapes[ch][ax_c].is_static for ch in args):
            cursor_c = 0
            emitted_ch = 0
            for ch in args:
                ext = int(sym_shapes[ch][ax_c].factor)
                if ext == 0 and sym_shapes[ch][ax_c].sym is None:
                    continue
                kw = "if" if emitted_ch == 0 else "else if"
                emitted_ch += 1
                sub_pre: list[str] = []
                src_c = list(c)
                src_c[ax_c] = (
                    f"(({c[ax_c]}) - {cursor_c}{suf})" if cursor_c else c[ax_c]
                )
                val_e = _emit_device_read_expr(
                    ch,
                    _child_flat(src_c, ch),
                    plan=plan,
                    sym_shapes=sym_shapes,
                    sym_ids=sym_ids,
                    uniform_constants=uniform_constants,
                    static_offsets=static_offsets,
                    table_offsets=table_offsets,
                    mutable_static_steps=mutable_static_steps,
                    dyn_slot_id=dyn_slot_id,
                    smem_offsets=smem_offsets,
                    node_var=node_var,
                    node_sym=node_sym,
                    local_vars=local_vars,
                    node_invariant_widths=node_invariant_widths,
                    use_dyn_offs_ptr=use_dyn_offs_ptr,
                    smem_inlines=smem_inlines,
                    fp16_dyn_steps=fp16_dyn_steps,
                    tmp_counter=tmp_counter,
                    preamble=sub_pre,
                )
                body = "\n  ".join([*sub_pre, f"{out_v} = {val_e};"])
                preamble.append(
                    f"{kw} (({c[ax_c]}) < {cursor_c + ext}{suf}) {{\n  {body}\n}}"
                )
                cursor_c += ext
        else:
            # Symbolic concat axis: accumulate runtime extents rather than static factors.
            cur_v = f"cc_cur_{tid}"
            done_v = f"cc_done_{tid}"
            preamble.append(f"{idx_ty} {cur_v} = 0{suf};")
            preamble.append(f"bool {done_v} = false;")
            for idx_ch, ch in enumerate(args):
                ext_v = f"cc_ext_{tid}_{idx_ch}"
                ext_e = _cuda_sym_expr(sym_shapes[ch][ax_c], sym_ids, use_i32=use_i32)
                preamble.append(f"const {idx_ty} {ext_v} = ({ext_e});")
                sub_pre = []
                src_c = list(c)
                src_c[ax_c] = f"(({c[ax_c]}) - {cur_v})"
                val_e = _emit_device_read_expr(
                    ch,
                    _child_flat(src_c, ch),
                    plan=plan,
                    sym_shapes=sym_shapes,
                    sym_ids=sym_ids,
                    uniform_constants=uniform_constants,
                    static_offsets=static_offsets,
                    table_offsets=table_offsets,
                    mutable_static_steps=mutable_static_steps,
                    dyn_slot_id=dyn_slot_id,
                    smem_offsets=smem_offsets,
                    node_var=node_var,
                    node_sym=node_sym,
                    local_vars=local_vars,
                    node_invariant_widths=node_invariant_widths,
                    use_dyn_offs_ptr=use_dyn_offs_ptr,
                    smem_inlines=smem_inlines,
                    fp16_dyn_steps=fp16_dyn_steps,
                    tmp_counter=tmp_counter,
                    preamble=sub_pre,
                )
                body = "\n  ".join(
                    [*sub_pre, f"{out_v} = {val_e};", f"{done_v} = true;"]
                )
                preamble.append(
                    f"if (!{done_v} && ({c[ax_c]}) < ({cur_v} + {ext_v})) {{\n  {body}\n}}"
                )
                preamble.append(f"{cur_v} += {ext_v};")
        return out_v
    if node.op == "scatter_add":
        ax_s = a["axis"]
        positions = a["positions"]
        if not positions:
            return _zero(dtype)
        start, stop = int(positions[0]), int(positions[0] + len(positions))
        c = [_coord(ax, z_var) for ax in range(len(eff_shape))]
        suf = "" if use_i32 else "LL"
        sc_t_v = f"sct_{tid}"
        sc_v = f"scv_{tid}"
        src_c = list(c)
        src_c[ax_s] = f"({sc_t_v} - {start}{suf})" if start else sc_t_v
        sub_pre = []
        val_e = _emit_device_read_expr(
            args[0],
            _child_flat(src_c, args[0]),
            plan=plan,
            sym_shapes=sym_shapes,
            sym_ids=sym_ids,
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            table_offsets=table_offsets,
            mutable_static_steps=mutable_static_steps,
            dyn_slot_id=dyn_slot_id,
            smem_offsets=smem_offsets,
            node_var=node_var,
            node_sym=node_sym,
            local_vars=local_vars,
            node_invariant_widths=node_invariant_widths,
            use_dyn_offs_ptr=use_dyn_offs_ptr,
            smem_inlines=smem_inlines,
            fp16_dyn_steps=fp16_dyn_steps,
            tmp_counter=tmp_counter,
            preamble=sub_pre,
        )
        preamble.append(f"const {idx_ty} {sc_t_v} = {c[ax_s]};")
        preamble.append(f"{ty} {sc_v} = {_zero(dtype)};")
        body = "\n  ".join([*sub_pre, f"{sc_v} = {val_e};"])
        preamble.append(
            f"if ({sc_t_v} >= {start}{suf} && {sc_t_v} < {stop}{suf}) {{\n  {body}\n}}"
        )
        return sc_v
    if node.op == "add":
        terms = []
        for ch, cf in zip(args, a["coefficients"], strict=True):
            if cf == (0, 1):
                continue
            v = _rd(ch, z_var)
            if cf == (1, 1):
                terms.append(f"({v})")
            elif cf == (-1, 1):
                terms.append(f"(-({v}))")
            else:
                terms.append(f"({_cuda_lit(dtype, cf)} * ({v}))")
        return "(" + " + ".join(terms) + ")" if terms else _zero(dtype)
    if node.op == "multiply":
        return f"(({_rd(args[0], z_var)}) * ({_rd(args[1], z_var)}))"
    if node.op == "divide":
        return f"gqc_safe_div({_rd(args[0], z_var)}, {_rd(args[1], z_var)})"
    if node.op == "scaled_bilinear":

        def _is_zero_sb(ch: int) -> bool:
            uv = uniform_constants.get(ch)
            return uv == (0, 1) or uv == 0 or uv == 0.0

        # When either product in (a*b - c*d)/(e*f) is identically zero, there is
        # zero cancellation; use overflow-guarded single-product helper.
        z01 = _is_zero_sb(args[0]) or _is_zero_sb(args[1])
        z23 = _is_zero_sb(args[2]) or _is_zero_sb(args[3])
        if z01 and z23:
            return _zero(dtype)
        if z01:
            return f"(-gqc_sb_half({_rd(args[2], z_var)}, {_rd(args[3], z_var)}, {_rd(args[4], z_var)}, {_rd(args[5], z_var)}))"
        if z23:
            return f"gqc_sb_half({_rd(args[0], z_var)}, {_rd(args[1], z_var)}, {_rd(args[4], z_var)}, {_rd(args[5], z_var)})"
        ops = ", ".join(_rd(ch, z_var) for ch in args)
        return f"gqc_scaled_bilinear({ops})"
    if node.op in TRANSCENDENTALS:
        v = _rd(args[0], z_var)
        if node.op == "power":
            return _emit_cuda_rational_power(
                v,
                a["exponent"],
                dtype=dtype,
                ty=ty,
                preamble=preamble,
                tmp_counter=tmp_counter,
            )
        fn = {
            "exp": "__expf" if dtype == "float32" else "exp",
            "log": "logf" if dtype == "float32" else "log",
            "sqrt": "sqrtf" if dtype == "float32" else "sqrt",
            "sin": "sinf" if dtype == "float32" else "sin",
            "cos": "cosf" if dtype == "float32" else "cos",
            "tanh": "tanhf" if dtype == "float32" else "tanh",
        }[node.op]
        return f"{fn}({v})"
    if node.op in BINARY_TRANSCENDENTALS:
        fn = "atan2f" if dtype == "float32" else "atan2"
        return f"{fn}({_rd(args[0], z_var)}, {_rd(args[1], z_var)})"
    if node.op in COMPARISONS:
        op_sym = {
            "equal": "==",
            "not_equal": "!=",
            "less": "<",
            "less_equal": "<=",
            "greater": ">",
            "greater_equal": ">=",
        }[node.op]
        return f"(({_rd(args[0], z_var)}) {op_sym} ({_rd(args[1], z_var)}))"
    if node.op == "logical_and":
        return f"(({_rd(args[0], z_var)}) && ({_rd(args[1], z_var)}))"
    if node.op == "logical_or":
        return f"(({_rd(args[0], z_var)}) || ({_rd(args[1], z_var)}))"
    if node.op == "logical_not":
        return f"(!({_rd(args[0], z_var)}))"
    if node.op == "where":
        return f"(({_rd(args[0], z_var)}) ? ({_rd(args[1], z_var)}) : ({_rd(args[2], z_var)}))"
    if node.op == "runtime_indexed_select":
        c = [_coord(ax, z_var) for ax in range(len(eff_shape))]
        child, maps = args[0], args[1:]
        src_s = sym_shapes[child]
        selected: dict[int, str] = {}
        for ord_i, (ax_s, m_step) in enumerate(zip(a["axes"], maps, strict=True)):
            mv = f"rm_{tid}_{ord_i}"
            # In NodeLocal mode, map index is 1D (N,) -> local index is 0.
            m_flat = "0LL" if local_mode else c[0]
            preamble.append(f"const int64_t {mv} = {_rd(m_step, m_flat)};")
            selected[ax_s] = mv
        src_c: list[str] = []
        # In local_mode, eff_shape retains the leading unit domain axis at c[0],
        # so non-selected output coordinates always start at c[1].
        out_ax = 1
        for ax_s in range(len(src_s)):
            if ax_s in selected:
                src_c.append(selected[ax_s])
            else:
                src_c.append(c[out_ax] if out_ax < len(c) else "0LL")
                out_ax += 1
        return _rd(child, _child_flat(src_c, child))
    raise ValueError(f"unsupported virtual CUDA expression op: {node.op}")


def _emit_step_compute_stmt(
    step_idx: int,
    local_idx_var: str,
    *,
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_ids: typing.Mapping[str, int],
    uniform_constants: typing.Mapping[int, typing.Any],
    static_offsets: typing.Mapping[int, int],
    table_offsets: typing.Mapping[int, int],
    dyn_slot_id: typing.Mapping[int, int],
    smem_offsets: typing.Mapping[int, int] | None,
    node_var: str | None,
    node_sym: str | None,
    local_vars: typing.Mapping[int, str] | None = None,
    node_invariant_widths: typing.Mapping[int, int] | None = None,
    use_dyn_offs_ptr: bool = False,
    smem_inlines: frozenset[int] = frozenset(),
    fp16_dyn_steps: frozenset[int] = frozenset(),
    mutable_static_steps: frozenset[int] = frozenset(),
    tmp_counter: list[int] | None = None,
) -> tuple[list[str], str]:
    """Emit statements + value expression for a single materialized step at ``local_idx_var``."""
    step = plan.steps[step_idx]
    node = step.node
    dtype = node.spec.dtype
    ty = _ctype(dtype)
    shape = sym_shapes[step_idx]
    local_mode, eff_shape = _local_eff_shape(
        shape, node_sym if node_var is not None else None
    )
    use_i32 = local_mode and all(d.is_static for d in eff_shape)
    idx_ty = "unsigned int" if use_i32 else "int64_t"
    suf = "" if use_i32 else "LL"
    a = node.attrs
    args = step.inputs
    preamble: list[str] = []
    if tmp_counter is None:
        tmp_counter = [0]

    def _rd(ch: int, f_expr: str) -> str:
        return _emit_device_read_expr(
            ch,
            f_expr,
            plan=plan,
            sym_shapes=sym_shapes,
            sym_ids=sym_ids,
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            table_offsets=table_offsets,
            mutable_static_steps=mutable_static_steps,
            dyn_slot_id=dyn_slot_id,
            smem_offsets=smem_offsets,
            node_var=node_var,
            node_sym=node_sym,
            local_vars=local_vars,
            node_invariant_widths=node_invariant_widths,
            use_dyn_offs_ptr=use_dyn_offs_ptr,
            smem_inlines=smem_inlines,
            fp16_dyn_steps=fp16_dyn_steps,
            tmp_counter=tmp_counter,
            preamble=preamble,
        )

    def _child_flat(coords: list[str], ch_idx: int) -> str:
        _, eff_ch = _local_eff_shape(
            sym_shapes[ch_idx], node_sym if node_var is not None else None
        )
        ch_i32 = use_i32 and all(d.is_static for d in eff_ch)
        return _cuda_sym_flat(coords, eff_ch, sym_ids, use_i32=ch_i32)

    if node.op in (
        "reshape",
        "stop_gradient",
        "cast",
        "transpose",
        "slice",
        "broadcast",
        "gather",
        "indexed_gather",
        "concat",
        "add",
        "multiply",
        "divide",
        "scaled_bilinear",
        "where",
        "logical_and",
        "logical_or",
        "logical_not",
        "runtime_indexed_select",
        *TRANSCENDENTALS,
        *BINARY_TRANSCENDENTALS,
        *COMPARISONS,
    ):
        # Reuse the exact expression emitter by temporarily treating this step as inline.
        # Build expression directly for non-virtual root:
        c = [
            _cuda_sym_coord(local_idx_var, eff_shape, ax, sym_ids, use_i32=use_i32)
            for ax in range(len(eff_shape))
        ]
        if node.op in ("reshape", "stop_gradient"):
            val = _rd(args[0], local_idx_var)
        elif node.op == "cast":
            val = _cuda_cast(
                _rd(args[0], local_idx_var), plan.steps[args[0]].node.spec.dtype, dtype
            )
        elif node.op == "transpose":
            inv = [0] * len(a["axes"])
            for out_ax, in_ax in enumerate(a["axes"]):
                inv[in_ax] = out_ax
            val = _rd(args[0], _child_flat([c[pos] for pos in inv], args[0]))
        elif node.op == "slice":
            src_c = [
                (
                    f"{int(start)}{suf}"
                    if c[ax] in ("0", "0LL")
                    else f"(({c[ax]}) + {int(start)}{suf})"
                )
                for ax, (start, _) in enumerate(a["ranges"])
            ]
            val = _rd(args[0], _child_flat(src_c, args[0]))
        elif node.op == "broadcast":
            val = _rd(args[0], _child_flat([c[ax] for ax in a["axes"]], args[0]))
        elif node.op in ("gather", "indexed_gather"):
            ax_g = a["axis"]
            positions = a.get("positions", ())
            src_c = list(c)
            if not positions:
                src_c[ax_g] = "0" if use_i32 else "0LL"
            elif all(p == positions[0] for p in positions):
                src_c[ax_g] = f"{positions[0]}" if use_i32 else f"{positions[0]}LL"
            else:
                t_off = table_offsets[step_idx]
                preamble.append(
                    f"const {idx_ty} gp_root = static_cast<{idx_ty}>(__ldg(reinterpret_cast<const int64_t*>(static_arena + {t_off}ULL) + ({c[ax_g]})));"
                )
                src_c[ax_g] = "gp_root"
            val = _rd(args[0], _child_flat(src_c, args[0]))
        elif node.op == "concat":
            ax_c = a["axis"]
            preamble.append(f"{ty} cc_root = {_zero(dtype)};")
            if all(sym_shapes[ch][ax_c].is_static for ch in args):
                cursor_c = 0
                emitted_ch = 0
                for ch in args:
                    ext = int(sym_shapes[ch][ax_c].factor)
                    if ext == 0 and sym_shapes[ch][ax_c].sym is None:
                        continue
                    kw = "if" if emitted_ch == 0 else "else if"
                    emitted_ch += 1
                    sub_pre: list[str] = []
                    src_c = list(c)
                    src_c[ax_c] = (
                        f"(({c[ax_c]}) - {cursor_c}{suf})" if cursor_c else c[ax_c]
                    )
                    ve = _emit_device_read_expr(
                        ch,
                        _child_flat(src_c, ch),
                        plan=plan,
                        sym_shapes=sym_shapes,
                        sym_ids=sym_ids,
                        uniform_constants=uniform_constants,
                        static_offsets=static_offsets,
                        table_offsets=table_offsets,
                        mutable_static_steps=mutable_static_steps,
                        dyn_slot_id=dyn_slot_id,
                        smem_offsets=smem_offsets,
                        node_var=node_var,
                        node_sym=node_sym,
                        local_vars=local_vars,
                        node_invariant_widths=node_invariant_widths,
                        use_dyn_offs_ptr=use_dyn_offs_ptr,
                        smem_inlines=smem_inlines,
                        fp16_dyn_steps=fp16_dyn_steps,
                        tmp_counter=tmp_counter,
                        preamble=sub_pre,
                    )
                    body = "\n  ".join([*sub_pre, f"cc_root = {ve};"])
                    preamble.append(
                        f"{kw} (({c[ax_c]}) < {cursor_c + ext}{suf}) {{\n  {body}\n}}"
                    )
                    cursor_c += ext
            else:
                preamble.append(f"{idx_ty} cc_root_cur = 0{suf};")
                preamble.append("bool cc_root_done = false;")
                for idx_ch, ch in enumerate(args):
                    ext_v = f"cc_root_ext_{idx_ch}"
                    ext_e = _cuda_sym_expr(
                        sym_shapes[ch][ax_c], sym_ids, use_i32=use_i32
                    )
                    preamble.append(f"const {idx_ty} {ext_v} = ({ext_e});")
                    sub_pre = []
                    src_c = list(c)
                    src_c[ax_c] = f"(({c[ax_c]}) - cc_root_cur)"
                    ve = _emit_device_read_expr(
                        ch,
                        _child_flat(src_c, ch),
                        plan=plan,
                        sym_shapes=sym_shapes,
                        sym_ids=sym_ids,
                        uniform_constants=uniform_constants,
                        static_offsets=static_offsets,
                        table_offsets=table_offsets,
                        mutable_static_steps=mutable_static_steps,
                        dyn_slot_id=dyn_slot_id,
                        smem_offsets=smem_offsets,
                        node_var=node_var,
                        node_sym=node_sym,
                        local_vars=local_vars,
                        node_invariant_widths=node_invariant_widths,
                        use_dyn_offs_ptr=use_dyn_offs_ptr,
                        smem_inlines=smem_inlines,
                        fp16_dyn_steps=fp16_dyn_steps,
                        tmp_counter=tmp_counter,
                        preamble=sub_pre,
                    )
                    body = "\n  ".join(
                        [*sub_pre, f"cc_root = {ve};", "cc_root_done = true;"]
                    )
                    preamble.append(
                        f"if (!cc_root_done && ({c[ax_c]}) < (cc_root_cur + {ext_v})) {{\n  {body}\n}}"
                    )
                    preamble.append(f"cc_root_cur += {ext_v};")
            val = "cc_root"
        elif node.op == "add":
            terms = []
            for ch, cf in zip(args, a["coefficients"], strict=True):
                if cf == (0, 1):
                    continue
                v = _rd(ch, local_idx_var)
                if cf == (1, 1):
                    terms.append(f"({v})")
                elif cf == (-1, 1):
                    terms.append(f"(-({v}))")
                else:
                    terms.append(f"({_cuda_lit(dtype, cf)} * ({v}))")
            val = "(" + " + ".join(terms) + ")" if terms else _zero(dtype)
        elif node.op == "multiply":
            val = f"(({_rd(args[0], local_idx_var)}) * ({_rd(args[1], local_idx_var)}))"
        elif node.op == "divide":
            val = f"gqc_safe_div({_rd(args[0], local_idx_var)}, {_rd(args[1], local_idx_var)})"
        elif node.op == "scaled_bilinear":

            def _is_zero_sb_c(ch: int) -> bool:
                uv = uniform_constants.get(ch)
                return uv == (0, 1) or uv == 0 or uv == 0.0

            z01 = _is_zero_sb_c(args[0]) or _is_zero_sb_c(args[1])
            z23 = _is_zero_sb_c(args[2]) or _is_zero_sb_c(args[3])
            if z01 and z23:
                val = _zero(dtype)
            elif z01:
                val = f"(-gqc_sb_half({_rd(args[2], local_idx_var)}, {_rd(args[3], local_idx_var)}, {_rd(args[4], local_idx_var)}, {_rd(args[5], local_idx_var)}))"
            elif z23:
                val = f"gqc_sb_half({_rd(args[0], local_idx_var)}, {_rd(args[1], local_idx_var)}, {_rd(args[4], local_idx_var)}, {_rd(args[5], local_idx_var)})"
            else:
                ops = ", ".join(_rd(ch, local_idx_var) for ch in args)
                val = f"gqc_scaled_bilinear({ops})"
        elif node.op in TRANSCENDENTALS:
            v = _rd(args[0], local_idx_var)
            if node.op == "power":
                val = _emit_cuda_rational_power(
                    v,
                    a["exponent"],
                    dtype=dtype,
                    ty=ty,
                    preamble=preamble,
                    tmp_counter=tmp_counter,
                )
            else:
                fn = {
                    "exp": "__expf" if dtype == "float32" else "exp",
                    "log": "logf" if dtype == "float32" else "log",
                    "sqrt": "sqrtf" if dtype == "float32" else "sqrt",
                    "sin": "sinf" if dtype == "float32" else "sin",
                    "cos": "cosf" if dtype == "float32" else "cos",
                    "tanh": "tanhf" if dtype == "float32" else "tanh",
                }[node.op]
                val = f"{fn}({v})"
        elif node.op in BINARY_TRANSCENDENTALS:
            fn = "atan2f" if dtype == "float32" else "atan2"
            val = f"{fn}({_rd(args[0], local_idx_var)}, {_rd(args[1], local_idx_var)})"
        elif node.op in COMPARISONS:
            op_sym = {
                "equal": "==",
                "not_equal": "!=",
                "less": "<",
                "less_equal": "<=",
                "greater": ">",
                "greater_equal": ">=",
            }[node.op]
            val = f"(({_rd(args[0], local_idx_var)}) {op_sym} ({_rd(args[1], local_idx_var)}))"
        elif node.op == "logical_and":
            val = (
                f"(({_rd(args[0], local_idx_var)}) && ({_rd(args[1], local_idx_var)}))"
            )
        elif node.op == "logical_or":
            val = (
                f"(({_rd(args[0], local_idx_var)}) || ({_rd(args[1], local_idx_var)}))"
            )
        elif node.op == "logical_not":
            val = f"(!({_rd(args[0], local_idx_var)}))"
        elif node.op == "where":
            val = f"(({_rd(args[0], local_idx_var)}) ? ({_rd(args[1], local_idx_var)}) : ({_rd(args[2], local_idx_var)}))"
        else:  # runtime_indexed_select
            child, maps = args[0], args[1:]
            src_s = sym_shapes[child]
            selected: dict[int, str] = {}
            for ord_i, (ax_s, m_step) in enumerate(zip(a["axes"], maps, strict=True)):
                mv = f"rm_r_{ord_i}"
                m_flat = "0LL" if local_mode else c[0]
                preamble.append(f"const int64_t {mv} = {_rd(m_step, m_flat)};")
                selected[ax_s] = mv
            src_c = []
            # In local_mode, eff_shape retains the leading unit domain axis at c[0],
            # so non-selected output coordinates always start at c[1].
            out_ax = 1
            for ax_s in range(len(src_s)):
                if ax_s in selected:
                    src_c.append(selected[ax_s])
                else:
                    src_c.append(c[out_ax] if out_ax < len(c) else "0LL")
                    out_ax += 1
            val = _rd(child, _child_flat(src_c, child))
        return preamble, val

    c = [
        _cuda_sym_coord(local_idx_var, eff_shape, ax, sym_ids, use_i32=use_i32)
        for ax in range(len(eff_shape))
    ]

    if node.op == "cubic_spline_1d":
        x_step, c_step = args[0], args[1]
        m_int = int(sym_shapes[c_step][0].factor)
        width = int(sym_shapes[c_step][1].factor)
        deriv = int(a["deriv"])
        x_flat = _child_flat(c[:-1], x_step)
        x_val = _rd(x_step, x_flat)
        # Compute normalized spline coordinate in the spline's own precision:
        # float32 splines avoid 1/64-rate FP64 floor/fmin/fmax stalls on consumer GPUs
        # (RTX 3090/4090/5090), while float64 splines preserve bit-exact double math.
        preamble.append(f"const {ty} sp_x = {x_val};")
        if dtype == "float32":
            lower_f = _cuda_lit("float32", a["lower"])
            inv_h_f = _cuda_lit("float32", a["inv_step"])
            m_int_f = f"{float(m_int):.1f}f"
            preamble.append(f"const float sp_u = (sp_x - {lower_f}) * {inv_h_f};")
            preamble.append(f"const float sp_uc = fminf(fmaxf(sp_u, 0.0f), {m_int_f});")
            preamble.append(
                f"int sp_i = static_cast<int>(floorf(sp_uc)); if (sp_i >= {m_int}) sp_i = {m_int - 1}; if (sp_i < 0) sp_i = 0;"
            )
            preamble.append("const float sp_dt = sp_uc - static_cast<float>(sp_i);")
        else:
            lower_d = _cuda_lit("float64", a["lower"])
            inv_h_d = _cuda_lit("float64", a["inv_step"])
            preamble.append(
                f"const double sp_u = (static_cast<double>(sp_x) - {lower_d}) * {inv_h_d};"
            )
            preamble.append(
                f"const double sp_uc = fmin(fmax(sp_u, 0.0), {float(m_int):.1f});"
            )
            preamble.append(
                f"int64_t sp_i = static_cast<int64_t>(floor(sp_uc)); if (sp_i >= {m_int}LL) sp_i = {m_int - 1}LL; if (sp_i < 0LL) sp_i = 0LL;"
            )
            preamble.append(
                f"const {ty} sp_dt = static_cast<{ty}>(sp_uc - static_cast<double>(sp_i));"
            )
        inv_h_l = _cuda_lit(dtype, a["inv_step"])
        if c_step in uniform_constants:
            u_lit = _cuda_lit(dtype, uniform_constants[c_step])
            if dtype == "float32":
                preamble.append(
                    f"const float4 sp_c = make_float4({u_lit}, {u_lit}, {u_lit}, {u_lit});"
                )
            else:
                preamble.append(
                    f"const double sp_p[4] = {{{u_lit}, {u_lit}, {u_lit}, {u_lit}}};"
                )
        elif c_step in static_offsets:
            c_off = static_offsets[c_step]
            if dtype == "float32":
                preamble.append(
                    f"const float4 sp_c = __ldg(reinterpret_cast<const float4*>(static_arena + {c_off}ULL) + (sp_i * {width}LL + ({c[-1]})));"
                )
            else:
                preamble.append(
                    f"const double* sp_p = reinterpret_cast<const double*>(static_arena + {c_off}ULL) + ((sp_i * {width}LL + ({c[-1]})) * 4LL);"
                )
        else:
            # Virtual (e.g. slice_tensor view) or dynamic coeffs table:
            # read the four cubic coefficients via the general device reader.
            c_vals = [
                _rd(c_step, _child_flat(["sp_i", c[-1], f"{k}LL"], c_step))
                for k in range(4)
            ]
            if dtype == "float32":
                preamble.append(
                    f"const float4 sp_c = make_float4({c_vals[0]}, {c_vals[1]}, {c_vals[2]}, {c_vals[3]});"
                )
            else:
                preamble.append(
                    f"const double sp_p[4] = {{{c_vals[0]}, {c_vals[1]}, {c_vals[2]}, {c_vals[3]}}};"
                )
        if dtype == "float32":
            m_int_f = f"{float(m_int):.1f}f"
            if deriv == 0:
                val = "fmaf(sp_dt, fmaf(sp_dt, fmaf(sp_dt, sp_c.w, sp_c.z), sp_c.y), sp_c.x)"
            elif deriv == 1:
                val = f"((sp_u >= 0.0f && sp_u < {m_int_f}) ? fmaf(sp_dt, fmaf(3.0f * sp_c.w, sp_dt, 2.0f * sp_c.z), sp_c.y) * {inv_h_l} : 0.0f)"
            elif deriv == 2:
                val = f"((sp_u >= 0.0f && sp_u < {m_int_f}) ? fmaf(6.0f * sp_c.w, sp_dt, 2.0f * sp_c.z) * ({inv_h_l} * {inv_h_l}) : 0.0f)"
            else:
                val = f"((sp_u >= 0.0f && sp_u < {m_int_f}) ? (6.0f * sp_c.w) * ({inv_h_l} * {inv_h_l} * {inv_h_l}) : 0.0f)"
        else:
            if deriv == 0:
                val = "(sp_p[0] + sp_dt * (sp_p[1] + sp_dt * (sp_p[2] + sp_dt * sp_p[3])))"
            elif deriv == 1:
                val = f"((sp_u >= 0.0 && sp_u < {float(m_int):.1f}) ? (sp_p[1] + sp_dt * (2.0 * sp_p[2] + 3.0 * sp_p[3] * sp_dt)) * {inv_h_l} : 0.0)"
            elif deriv == 2:
                val = f"((sp_u >= 0.0 && sp_u < {float(m_int):.1f}) ? (2.0 * sp_p[2] + 6.0 * sp_p[3] * sp_dt) * ({inv_h_l} * {inv_h_l}) : 0.0)"
            else:
                val = f"((sp_u >= 0.0 && sp_u < {float(m_int):.1f}) ? (6.0 * sp_p[3]) * ({inv_h_l} * {inv_h_l} * {inv_h_l}) : 0.0)"
        return preamble, val

    if node.op == "scatter_add":
        child = args[0]
        ax_s = a["axis"]
        positions = a["positions"]
        if not positions:
            return preamble, _zero(dtype)
        if positions == tuple(range(positions[0], positions[0] + len(positions))):
            start, stop = int(positions[0]), int(positions[0] + len(positions))
            src_c = list(c)
            src_c[ax_s] = f"(sc_t - {start}{suf})" if start else "sc_t"
            sub_pre: list[str] = []
            contrib = _emit_device_read_expr(
                child,
                _child_flat(src_c, child),
                plan=plan,
                sym_shapes=sym_shapes,
                sym_ids=sym_ids,
                uniform_constants=uniform_constants,
                static_offsets=static_offsets,
                table_offsets=table_offsets,
                mutable_static_steps=mutable_static_steps,
                dyn_slot_id=dyn_slot_id,
                smem_offsets=smem_offsets,
                node_var=node_var,
                node_sym=node_sym,
                local_vars=local_vars,
                node_invariant_widths=node_invariant_widths,
                use_dyn_offs_ptr=use_dyn_offs_ptr,
                smem_inlines=smem_inlines,
                fp16_dyn_steps=fp16_dyn_steps,
                tmp_counter=tmp_counter,
                preamble=sub_pre,
            )
            preamble.append(f"{ty} sc_acc = {_zero(dtype)};")
            preamble.append(f"const {idx_ty} sc_t = {c[ax_s]};")
            body = "\n  ".join([*sub_pre, f"sc_acc = {contrib};"])
            preamble.append(
                f"if (sc_t >= {start}{suf} && sc_t < {stop}{suf}) {{\n  {body}\n}}"
            )
            return preamble, "sc_acc"
        target_ext = int(node.spec.shape[ax_s])
        if (
            target_ext <= 512
            and len(positions) <= 512
            and len(set(positions)) == len(positions)
        ):
            # Injective static scatter_add (at most 1 source per target index):
            # emit a compact constant-memory int16 direct lookup with zero CSR loop.
            inv_map = [-1] * target_ext
            for src_pos, tgt_pos in enumerate(positions):
                t_i = int(tgt_pos)
                if 0 <= t_i < target_ext:
                    inv_map[t_i] = src_pos
            src_c = list(c)
            src_c[ax_s] = "sc_r"
            sub_pre: list[str] = []
            contrib = _emit_device_read_expr(
                child,
                _child_flat(src_c, child),
                plan=plan,
                sym_shapes=sym_shapes,
                sym_ids=sym_ids,
                uniform_constants=uniform_constants,
                static_offsets=static_offsets,
                table_offsets=table_offsets,
                mutable_static_steps=mutable_static_steps,
                dyn_slot_id=dyn_slot_id,
                smem_offsets=smem_offsets,
                node_var=node_var,
                node_sym=node_sym,
                local_vars=local_vars,
                node_invariant_widths=node_invariant_widths,
                use_dyn_offs_ptr=use_dyn_offs_ptr,
                smem_inlines=smem_inlines,
                fp16_dyn_steps=fp16_dyn_steps,
                tmp_counter=tmp_counter,
                preamble=sub_pre,
            )
            map_init = ", ".join(str(v) for v in inv_map)
            preamble.append(f"{ty} sc_acc = {_zero(dtype)};")
            preamble.append(f"const {idx_ty} sc_t = {c[ax_s]};")
            preamble.append(
                f"static constexpr int16_t sc_map[{target_ext}] = {{{map_init}}};"
            )
            preamble.append("const int sc_r_i = static_cast<int>(sc_map[sc_t]);")
            body = "\n  ".join([*sub_pre, f"sc_acc = {contrib};"])
            preamble.append(
                f"if (sc_r_i >= 0) {{\n  const {idx_ty} sc_r = static_cast<{idx_ty}>(sc_r_i);\n  {body}\n}}"
            )
            return preamble, "sc_acc"
        t_off = table_offsets[step_idx]
        src_c = list(c)
        src_c[ax_s] = "sc_r"
        sub_pre: list[str] = []
        contrib = _emit_device_read_expr(
            child,
            _child_flat(src_c, child),
            plan=plan,
            sym_shapes=sym_shapes,
            sym_ids=sym_ids,
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            table_offsets=table_offsets,
            mutable_static_steps=mutable_static_steps,
            dyn_slot_id=dyn_slot_id,
            smem_offsets=smem_offsets,
            node_var=node_var,
            node_sym=node_sym,
            local_vars=local_vars,
            node_invariant_widths=node_invariant_widths,
            use_dyn_offs_ptr=use_dyn_offs_ptr,
            smem_inlines=smem_inlines,
            fp16_dyn_steps=fp16_dyn_steps,
            tmp_counter=tmp_counter,
            preamble=sub_pre,
        )
        preamble.append(f"{ty} sc_acc = {_zero(dtype)};")
        preamble.append(f"const {idx_ty} sc_t = {c[ax_s]};")
        preamble.append(
            f"const int64_t* sc_tbl = reinterpret_cast<const int64_t*>(static_arena + {t_off}ULL);"
        )
        preamble.append(
            f"const {idx_ty} sc_beg = static_cast<{idx_ty}>(__ldg(sc_tbl + sc_t));"
        )
        preamble.append(
            f"const {idx_ty} sc_end = static_cast<{idx_ty}>(__ldg(sc_tbl + sc_t + 1));"
        )
        body = "\n  ".join([*sub_pre, f"sc_acc += {contrib};"])
        preamble.append(
            f"for ({idx_ty} sc_q = sc_beg; sc_q < sc_end; ++sc_q) {{\n"
            f"  const {idx_ty} sc_r = static_cast<{idx_ty}>(__ldg(sc_tbl + {target_ext + 1} + sc_q));\n"
            f"  {body}\n"
            "}"
        )
        return preamble, "sc_acc"

    if node.op == "reduce":
        child = args[0]
        src_s = sym_shapes[child]
        _, eff_src = _local_eff_shape(src_s, node_sym if node_var is not None else None)
        red_axes = tuple(a["axes"])
        red_set = set(red_axes)
        red_shape = tuple(eff_src[ax] for ax in red_axes)
        red_dim = _sym_product(red_shape)
        red_coords = [
            _cuda_sym_coord("red_r", red_shape, ax, sym_ids, use_i32=use_i32)
            for ax in range(len(red_shape))
        ]
        src_c = []
        d_pos = r_pos = 0
        for ax in range(len(eff_src)):
            if ax in red_set:
                src_c.append(red_coords[r_pos])
                r_pos += 1
            else:
                src_c.append(c[d_pos])
                d_pos += 1
        sub_pre = []
        contrib = _emit_device_read_expr(
            child,
            _child_flat(src_c, child),
            plan=plan,
            sym_shapes=sym_shapes,
            sym_ids=sym_ids,
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            table_offsets=table_offsets,
            mutable_static_steps=mutable_static_steps,
            dyn_slot_id=dyn_slot_id,
            smem_offsets=smem_offsets,
            node_var=node_var,
            node_sym=node_sym,
            local_vars=local_vars,
            node_invariant_widths=node_invariant_widths,
            use_dyn_offs_ptr=use_dyn_offs_ptr,
            smem_inlines=smem_inlines,
            fp16_dyn_steps=fp16_dyn_steps,
            tmp_counter=tmp_counter,
            preamble=sub_pre,
        )
        acc_dt = _accumulation_dtype(plan, step_idx)
        acc_ty = _ctype(acc_dt)
        preamble.append(f"{acc_ty} red_acc = {_zero(acc_dt)};")
        preamble.append(
            f"const {idx_ty} red_end = {_cuda_sym_expr(red_dim, sym_ids, use_i32=use_i32)};"
        )
        body = "\n  ".join(
            [*sub_pre, f"red_acc += {_cuda_cast(contrib, dtype, acc_dt)};"]
        )
        unroll = (
            "#pragma unroll\n" if (red_dim.is_static and red_dim.factor <= 16) else ""
        )
        preamble.append(
            f"{unroll}for ({idx_ty} red_r = 0; red_r < red_end; ++red_r) {{\n  {body}\n}}"
        )
        return preamble, _cuda_cast("red_acc", acc_dt, dtype)

    if node.op == "einsum":
        # Map every label to its domain SymDim (using local factor on leading node_sym in local_mode).
        domains: dict[int, SymDim] = {}
        for ch, lbls in zip(args, a["labels"], strict=True):
            cs = sym_shapes[ch]
            _, eff_c = _local_eff_shape(cs, node_sym if node_var is not None else None)
            for lbl, dim in zip(lbls, eff_c, strict=True):
                domains[lbl] = dim
        out_lbls = tuple(a["output"])
        # Hoist output coordinate expressions out of the inner contraction loop so
        # non-power-of-2 integer divisions/modulos are evaluated once per output element!
        out_map: dict[int, str] = {}
        for ax, lbl in enumerate(out_lbls):
            ce = c[ax]
            if "/" in ce or "%" in ce:
                oc_var = f"oc_{ax}"
                preamble.append(
                    f"const {idx_ty} {oc_var} = static_cast<{idx_ty}>({ce});"
                )
                out_map[lbl] = oc_var
            else:
                out_map[lbl] = ce
        red_lbls = sorted(lbl for lbl in domains if lbl not in out_map)
        red_shape = tuple(domains[lbl] for lbl in red_lbls)
        red_dim = _sym_product(red_shape)
        red_map = {
            lbl: _cuda_sym_coord("ein_r", red_shape, ax, sym_ids, use_i32=use_i32)
            for ax, lbl in enumerate(red_lbls)
        }
        all_map = {**out_map, **red_map}
        sub_pre = []
        factors: list[str] = []
        for ch, lbls in zip(args, a["labels"], strict=True):
            coords_ch = [all_map[lbl] for lbl in lbls]
            factors.append(
                _emit_device_read_expr(
                    ch,
                    _child_flat(coords_ch, ch),
                    plan=plan,
                    sym_shapes=sym_shapes,
                    sym_ids=sym_ids,
                    uniform_constants=uniform_constants,
                    static_offsets=static_offsets,
                    table_offsets=table_offsets,
                    mutable_static_steps=mutable_static_steps,
                    dyn_slot_id=dyn_slot_id,
                    smem_offsets=smem_offsets,
                    node_var=node_var,
                    node_sym=node_sym,
                    local_vars=local_vars,
                    node_invariant_widths=node_invariant_widths,
                    use_dyn_offs_ptr=use_dyn_offs_ptr,
                    smem_inlines=smem_inlines,
                    fp16_dyn_steps=fp16_dyn_steps,
                    tmp_counter=tmp_counter,
                    preamble=sub_pre,
                )
            )
        prod_expr = " * ".join(f"({f})" for f in factors) or _cuda_lit(dtype, (1, 1))
        acc_dt = _accumulation_dtype(plan, step_idx)
        acc_ty = _ctype(acc_dt)
        coeff = a["coefficient"]
        if red_dim.is_static and red_dim.factor == 1:
            preamble.append(f"const {idx_ty} ein_r = 0;")
            preamble.extend(sub_pre)
            preamble.append(
                f"const {acc_ty} ein_acc = {_cuda_cast(prod_expr, dtype, acc_dt)};"
            )
        else:
            preamble.append(f"{acc_ty} ein_acc = {_zero(acc_dt)};")
            preamble.append(
                f"const {idx_ty} ein_end = {_cuda_sym_expr(red_dim, sym_ids, use_i32=use_i32)};"
            )
            body = "\n  ".join(
                [*sub_pre, f"ein_acc += {_cuda_cast(prod_expr, dtype, acc_dt)};"]
            )
            unroll = (
                "#pragma unroll\n"
                if (red_dim.is_static and red_dim.factor <= 16)
                else ""
            )
            preamble.append(
                f"{unroll}for ({idx_ty} ein_r = 0; ein_r < ein_end; ++ein_r) {{\n  {body}\n}}"
            )
        narrowed = _cuda_cast("ein_acc", acc_dt, dtype)
        if coeff == (1, 1):
            return preamble, narrowed
        return preamble, f"({narrowed} * {_cuda_lit(dtype, coeff)})"

    raise ValueError(f"unsupported dynamic CUDA primitive: {node.op}")


def emit_cuda_resident_dynamic_source(
    plan: typing.Any,
    *,
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]],
    symbol_order: typing.Sequence[str],
    static_input_names: typing.Iterable[str] = (),
    weight_feeds: typing.Mapping[str, typing.Any] | None = None,
    index_target_symbols: typing.Mapping[str, str] | None = None,
    gemm_precision: str = "fp32",
    weight_storage_dtype: str = "float32",
    prefix: str = "gqc_",
    extra_cuda: str = "",
    enable_csr_edge_fusion: bool = True,
    enable_node_local_fusion: bool = True,
) -> tuple[str, dict[str, typing.Any]]:
    """Emit standalone zero-LibTorch dynamic-extent CUDA C++ source and layout manifest."""
    if not _PREFIX_RE.match(prefix):
        raise ValueError("CUDA resident symbol prefix must be empty or a C identifier")
    if gemm_precision not in ("fp32", "tf32", "fp16", "fp16_fast"):
        raise ValueError(
            "gemm_precision must be 'fp32', 'tf32', 'fp16', or 'fp16_fast'"
        )
    use_fp16_gemm = gemm_precision in ("fp16", "fp16_fast")
    if weight_storage_dtype not in ("float32", "float16"):
        raise ValueError("weight_storage_dtype must be 'float32' or 'float16'")
    for step in plan.steps:
        if (
            not step.virtual
            and step.layout is not None
            and not step.layout.is_c_contiguous
        ):
            raise ValueError(
                "dynamic CUDA resident emitter requires C-contiguous layouts"
            )

    static_names = frozenset(static_input_names)
    sym_order = tuple(symbol_order)
    sym_ids = {s: idx for idx, s in enumerate(sym_order)}
    sym_shapes, trace_extents = propagate_symbolic_shapes(
        plan,
        dynamic_axes,
        sym_order,
        index_target_symbols=index_target_symbols,
    )

    output_step_set = {idx for _, idx in plan.outputs}
    # Keep public output steps materialized in static/dynamic arenas rather than
    # folding them into scalar literals, so callers always read valid storage.
    uniform_constants: dict[int, typing.Any] = {}

    def _is_unif_zero(ch: int) -> bool:
        if ch not in uniform_constants:
            return False
        uv = uniform_constants[ch]
        return uv == (0, 1) or uv == 0 or uv == 0.0

    for i, step in enumerate(plan.steps):
        if i in output_step_set:
            continue
        op_i = step.node.op
        if op_i == "constant":
            is_unif, val = _uniform_constant_value(step.node)
            if is_unif:
                uniform_constants[i] = val
        elif op_i in (
            "reshape",
            "broadcast",
            "transpose",
            "slice",
            "stop_gradient",
            "gather",
            "indexed_gather",
        ):
            if step.inputs and step.inputs[0] in uniform_constants:
                uniform_constants[i] = uniform_constants[step.inputs[0]]
        elif op_i == "add":
            # Fold dead all-zero linear combinations (e.g. 0*x + 0*y emitted by AD) into scalar 0!
            coeffs = step.node.attrs["coefficients"]
            if all(
                cf == (0, 1) or _is_unif_zero(ch)
                for ch, cf in zip(step.inputs, coeffs, strict=True)
            ):
                uniform_constants[i] = (0, 1)
        elif op_i == "multiply":
            if any(_is_unif_zero(ch) for ch in step.inputs):
                uniform_constants[i] = (0, 1)
        elif op_i == "einsum":
            if step.node.attrs.get("coefficient") == (0, 1) or any(
                _is_unif_zero(ch) for ch in step.inputs
            ):
                uniform_constants[i] = (0, 1)
        elif (
            op_i in ("reduce", "runtime_indexed_scatter_add")
            and step.inputs
            and _is_unif_zero(step.inputs[0])
        ):
            uniform_constants[i] = (0, 1)

    # Identify dynamic N-axis steps that do NOT depend on any dynamic input
    # (e.g. broadcast(1.0) @ W_out = identical [W] vector for every atom) and hoist
    # them into static_arena (1 KB L1-cached instead of 67 MB HBM!).
    # Identify steps whose values depend on dynamic runtime inputs or runtime
    # symbolic extents (e.g. reducing/contracting over a symbolic axis of a
    # broadcast weight) so they are never evaluated at load time with sym=0 or
    # hoisted into load-time static_arena slots.
    def _depends_on_sym_extent(step_idx: int) -> bool:
        st = plan.steps[step_idx]
        op = st.node.op
        out_sym = sym_shapes[step_idx]
        if op == "reduce":
            src_sym = sym_shapes[st.inputs[0]]
            return any(not src_sym[ax].is_static for ax in st.node.attrs["axes"])
        if op in ("einsum", "grouped_einsum"):
            out_labels = set(st.node.attrs["output"])
            for ch, lbls in zip(st.inputs, st.node.attrs["labels"], strict=True):
                ch_sym = sym_shapes[ch]
                for ax, lbl in enumerate(lbls):
                    if lbl not in out_labels and not ch_sym[ax].is_static:
                        return True
            return False
        if op in (
            "segment_sum",
            "runtime_segment_sum",
            "runtime_indexed_scatter_add",
            "runtime_indexed_max",
            "runtime_cartesian_scatter_add",
        ):
            return any(not _sym_product(sym_shapes[ch]).is_static for ch in st.inputs)
        if op == "concat":
            ax_c = st.node.attrs["axis"]
            return any(not sym_shapes[ch][ax_c].is_static for ch in st.inputs)
        if op == "reshape":
            in_sym = sym_shapes[st.inputs[0]]
            # A trailing reshape (sym, *static_in) -> (sym, *static_out) is per-row invariant.
            if (
                in_sym
                and out_sym
                and in_sym[0] == out_sym[0]
                and all(d.is_static for d in in_sym[1:])
                and all(d.is_static for d in out_sym[1:])
            ):
                return False
            return any(not _sym_product(sym_shapes[ch]).is_static for ch in st.inputs)
        if op == "slice":
            in_sym = sym_shapes[st.inputs[0]]
            return any(
                not in_sym[ax].is_static and out_sym[ax] != in_sym[ax]
                for ax in range(len(in_sym))
            )
        if op in ("gather", "scatter_add", "indexed_gather"):
            ax_op = st.node.attrs["axis"]
            return not sym_shapes[st.inputs[0]][ax_op].is_static
        return False

    depends_on_dyn_input: list[bool] = [False] * len(plan.steps)
    for i, step in enumerate(plan.steps):
        if step.node.op == "input":
            depends_on_dyn_input[i] = step.node.attrs["name"] not in static_names
        else:
            depends_on_dyn_input[i] = any(
                depends_on_dyn_input[ch] for ch in step.inputs
            ) or _depends_on_sym_extent(i)

    # Never compact a step (or its downstream consumers) into a 1-node static_arena
    # slot or hoist it to load-time if any consumer gathers from it via
    # runtime_indexed_select (whose generated code indexes axis 0 by [0, N)).
    indexed_select_tables: set[int] = set()
    for st in plan.steps:
        if st.node.op == "runtime_indexed_select" and st.inputs:
            tbl = st.inputs[0]
            indexed_select_tables.add(tbl)
            for v_dep in _collect_virtual_deps(plan, tbl):
                indexed_select_tables.add(v_dep)
    if indexed_select_tables:
        for i, step in enumerate(plan.steps):
            if i in indexed_select_tables or any(
                depends_on_dyn_input[ch] for ch in step.inputs
            ):
                depends_on_dyn_input[i] = True

    node_invariant_widths: dict[int, int] = {}
    for i, step in enumerate(plan.steps):
        if (
            not step.virtual
            and i not in uniform_constants
            and i not in output_step_set
            and step.node.op not in ("input", "constant")
            and not depends_on_dyn_input[i]
            and sym_shapes[i]
            and sym_shapes[i][0].sym == "N"
            and sym_shapes[i][0].factor == 1
            and all(d.is_static for d in sym_shapes[i][1:])
        ):
            w_inv = int(_sym_product(sym_shapes[i][1:]).factor)
            if w_inv <= 4096:
                node_invariant_widths[i] = w_inv

    is_dynamic_step: list[bool] = [
        (not _sym_product(s).is_static)
        and (i not in uniform_constants)
        and (i not in node_invariant_widths)
        for i, s in enumerate(sym_shapes)
    ]

    # Compile-time evaluate small static-only float32 tensors (<= 4096 elems, e.g.
    # sparse Clebsch-Gordan / spherical-coupling matrices) so NodeLocal contractions
    # can skip exact-zero entries and eliminate wasted dense FMA loops & __ldg traffic.
    static_const_values: dict[int, np.ndarray] = {}
    if weight_feeds:
        for i, st in enumerate(plan.steps):
            if is_dynamic_step[i] or depends_on_dyn_input[i]:
                continue
            if not _sym_product(sym_shapes[i]).is_static:
                continue
            sz_i = int(_sym_product(sym_shapes[i]).factor)
            if sz_i <= 0 or sz_i > 4096:
                continue
            nd = st.node
            op_i = nd.op
            try:
                if op_i == "input":
                    nm = nd.attrs.get("name", "")
                    if nm in weight_feeds:
                        arr = np.asarray(weight_feeds[nm], dtype=np.float32)
                        if arr.size == sz_i:
                            static_const_values[i] = arr.reshape(
                                tuple(int(d.factor) for d in sym_shapes[i])
                            )
                elif op_i == "constant":
                    v = nd.attrs.get("value")
                    if v is not None:
                        arr = np.asarray(v, dtype=np.float32)
                        if arr.size == sz_i:
                            static_const_values[i] = arr.reshape(
                                tuple(int(d.factor) for d in sym_shapes[i])
                            )
                elif all(ch in static_const_values for ch in st.inputs):
                    in_arrs = [static_const_values[ch] for ch in st.inputs]
                    out_sh = tuple(int(d.factor) for d in sym_shapes[i])
                    if op_i in ("reshape", "stop_gradient"):
                        static_const_values[i] = in_arrs[0].reshape(out_sh)
                    elif op_i == "transpose":
                        static_const_values[i] = np.transpose(
                            in_arrs[0], nd.attrs["axes"]
                        ).copy()
                    elif op_i == "slice":
                        sl = tuple(
                            slice(int(st_a), int(en_a))
                            for st_a, en_a in nd.attrs["ranges"]
                        )
                        static_const_values[i] = in_arrs[0][sl].copy()
                    elif op_i == "broadcast":
                        static_const_values[i] = np.broadcast_to(
                            in_arrs[0], out_sh
                        ).copy()
                    elif op_i == "concat":
                        static_const_values[i] = np.concatenate(
                            in_arrs, axis=int(nd.attrs["axis"])
                        )
                    elif op_i == "neg":
                        static_const_values[i] = -in_arrs[0]
                    elif op_i == "scale":
                        num, den = nd.attrs["factor"]
                        static_const_values[i] = in_arrs[0] * np.float32(num / den)
                    elif op_i == "multiply":
                        static_const_values[i] = in_arrs[0] * in_arrs[1]
                    elif op_i == "add":
                        acc = np.zeros(out_sh, dtype=np.float32)
                        for a_in, (num, den) in zip(
                            in_arrs, nd.attrs["coefficients"], strict=True
                        ):
                            acc = acc + a_in * np.float32(num / den)
                        static_const_values[i] = acc
                    elif op_i == "gather":
                        pos = [int(p) for p in nd.attrs["positions"]]
                        static_const_values[i] = np.take(
                            in_arrs[0], pos, axis=int(nd.attrs["axis"])
                        )
            except (ValueError, KeyError, IndexError, TypeError):
                # Best-effort compile-time constant folding for static sparsity detection.
                continue

    pinned_load_time_static = frozenset(
        i
        for i, st in enumerate(plan.steps)
        if not st.virtual
        and not is_dynamic_step[i]
        and i not in uniform_constants
        and not depends_on_dyn_input[i]
    )
    static_offsets, table_offsets, static_arena_bytes = _pack_static_arena(
        plan,
        is_dynamic_step,
        uniform_constants,
        pinned_static_steps=pinned_load_time_static,
    )
    # Allocate compact 1-node slots at the tail of static_arena for node-invariant tensors
    # without altering any constant/weight offsets or weights.bin bytes.
    for i, w_inv in sorted(node_invariant_widths.items()):
        if i not in static_offsets:
            static_arena_bytes = (static_arena_bytes + 15) & ~15
            static_offsets[i] = static_arena_bytes
            static_arena_bytes += w_inv * int(plan.steps[i].node.spec.itemsize)
    static_arena_bytes = (static_arena_bytes + 15) & ~15
    # Static-shape buffers written at runtime during cuda_eval (e.g. global
    # pooled graph heads, scalar reductions, and their reverse-AD gradients).
    # They must never use non-coherent __ldg() reads and must participate in
    # 4-stream CUDA DAG RAW/WAR/WAW hazard tracking.
    mutable_static_steps: frozenset[int] = frozenset(
        i
        for i in static_offsets
        if i not in pinned_load_time_static and depends_on_dyn_input[i]
    )

    # 1. Detect factorized CSR edge fusion (E->N forward + N->E backward).
    csr_match: FactorizedCsrEdgeMatch | None = None
    if enable_csr_edge_fusion and "N" in sym_ids and "E" in sym_ids:
        csr_match = match_factorized_csr_edge_regions(plan, sym_shapes)
    csr_absorbed = csr_match.absorbed_steps if csr_match is not None else frozenset()

    # 1b. Detect generic bilinear-spline edge scatter/gather regions (MACE, SeA,
    #     NequIP, SevenNet, etc.) whenever full DPA4-style CSR fusion did not absorb them.
    bss_matches: list[BilinearSplineScatterMatch] = []
    if enable_csr_edge_fusion and "N" in sym_ids and "E" in sym_ids:
        bss_matches = match_bilinear_spline_scatter_regions(
            plan,
            sym_shapes,
            excluded_steps=csr_absorbed,
            uniform_constants=uniform_constants,
        )
    bss_inline_match: BssInlineEdgeMatch | None = None
    if csr_match is None and len(bss_matches) == 1:
        bss_inline_match = match_bss_inline_edge_csr(
            plan,
            sym_shapes,
            bss_matches[0],
            weight_feeds=weight_feeds or {},
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
        )

    bss_absorbed: frozenset[int] = (
        bss_inline_match.all_absorbed_e_steps
        if bss_inline_match is not None
        else frozenset().union(*(m.absorbed_steps for m in bss_matches))
    )
    bss_bwd_skip_steps: set[int] = set()
    bss_hbm_keep: set[int] = set()
    force_materialize_steps: set[int] = set()
    if bss_inline_match is not None:
        bm0 = bss_inline_match.bss
        bss_hbm_keep.update((bm0.fwd_scatter_step, bm0.dacc_step))
        if plan.steps[bm0.dacc_step].virtual:
            force_materialize_steps.add(bm0.dacc_step)
    else:
        for bm in bss_matches:
            bss_hbm_keep.update(
                s
                for s in (
                    bm.fwd_scatter_step,
                    bm.dacc_step,
                    bm.x_step,
                    bm.b_step,
                    bm.dst_idx_step,
                    bm.h_table_step,
                    bm.h_idx_step,
                    bm.dx_step,
                    bm.db_step,
                    bm.dh_table_step,
                )
                if s is not None
            )
            for s_req in (bm.x_step, bm.b_step, bm.dacc_step, bm.h_table_step):
                if s_req is not None and plan.steps[s_req].virtual:
                    force_materialize_steps.add(s_req)
            for s_out in (bm.dx_step, bm.db_step, bm.dh_table_step):
                if s_out is not None and s_out != bm.bwd_trigger_step:
                    bss_bwd_skip_steps.add(s_out)
    csr_absorbed = csr_absorbed | bss_absorbed | frozenset(bss_bwd_skip_steps)

    # 2. Identify large cuBLAS GEMMs and row-wise (N, W) @ (W,) -> (N,) dot-product
    #    einsums BEFORE node-local region planning so forward/backward vec_ew steps
    #    spanning a row_dot can fuse into ONE single warp-coalesced float4 kernel!
    gemm_steps = frozenset(
        i
        for i in range(len(plan.steps))
        if _is_cublas_gemm_step(
            plan,
            i,
            sym_shapes,
            csr_absorbed,
            uniform_constants=uniform_constants,
            node_invariant_widths=node_invariant_widths,
        )
    )

    row_dot_info: dict[int, tuple[int, int, int, float]] = {}
    for i, st in enumerate(plan.steps):
        if (
            st.virtual
            or i in csr_absorbed
            or i in gemm_steps
            or i in uniform_constants
            or st.node.op != "einsum"
            or st.node.spec.dtype != "float32"
            or len(st.inputs) != 2
        ):
            continue
        if _sym_product(sym_shapes[i]) != SymDim("N", 1):
            continue
        in0, in1 = st.inputs
        if plan.steps[in0].virtual or plan.steps[in1].virtual:
            continue
        if (
            plan.steps[in0].node.spec.dtype != "float32"
            or plan.steps[in1].node.spec.dtype != "float32"
        ):
            continue
        p0, p1 = _sym_product(sym_shapes[in0]), _sym_product(sym_shapes[in1])
        if (
            p0.sym == "N"
            and p1.is_static
            and p0.factor == p1.factor
            and p0.factor >= 32
            and (p0.factor % 4 == 0)
        ):
            x_s, w_s, w_len = in0, in1, int(p0.factor)
            x_pos, w_pos = 0, 1
        elif (
            p1.sym == "N"
            and p0.is_static
            and p1.factor == p0.factor
            and p1.factor >= 32
            and (p1.factor % 4 == 0)
        ):
            x_s, w_s, w_len = in1, in0, int(p1.factor)
            x_pos, w_pos = 1, 0
        else:
            continue
        in_lbls = st.node.attrs["labels"]
        out_lbls = set(st.node.attrs["output"])
        x_sh = sym_shapes[x_s]
        w_sh = sym_shapes[w_s]
        n_lbls = [l for l, d in zip(in_lbls[x_pos], x_sh, strict=True) if d.sym == "N"]
        k_lbls_x = [
            l
            for l, d in zip(in_lbls[x_pos], x_sh, strict=True)
            if d.is_static and d.factor == w_len
        ]
        k_lbls_w = [
            l
            for l, d in zip(in_lbls[w_pos], w_sh, strict=True)
            if d.is_static and d.factor == w_len
        ]
        if w_s not in static_offsets:
            continue
        if (
            len(n_lbls) == 1
            and len(k_lbls_x) == 1
            and k_lbls_x == k_lbls_w
            and n_lbls[0] in out_lbls
            and k_lbls_x[0] not in out_lbls
        ):
            alpha_f = float(Fraction(*st.node.attrs["coefficient"]))
            row_dot_info[i] = (x_s, w_s, w_len, alpha_f)

    # Separate unbatched (B=1) GEMMs for fused MLP / FP16-dyn / beta=1 passes.
    unbatched_gemm_steps = frozenset(
        g_s
        for g_s in gemm_steps
        if (
            (bd := _gemm_sym_dims(plan, g_s, sym_shapes)[0]).is_static
            and bd.factor == 1
        )
    )

    # 2b. Fully-fused residual-MLP forward+head+backward pass (strict FP32 and sm_80+ FP16 TC):
    #     Collapses 2L cuBLAS GEMMs + 2L-1 elementwise/head/reduction steps into
    #     ONE tiled kernel with zero intermediate HBM allocation/traffic!
    mlp_match: FusedFp32MlpMatch | None = None
    target_sm_major = int(getattr(plan.target, "compute_capability_major", 8))
    max_smem_optin = int(getattr(plan.target, "shared_memory_per_block_optin", 101376))
    if (
        gemm_precision in ("fp32", "fp16", "fp16_fast")
        and enable_node_local_fusion
        and "N" in sym_ids
    ):
        cand_mlp = match_fused_fp32_mlp_chain(
            plan,
            sym_shapes,
            unbatched_gemm_steps,
            row_dot_info,
            static_offsets,
            uniform_constants,
            output_step_set,
            csr_absorbed,
        )
        if cand_mlp is not None and (
            gemm_precision == "fp32"
            or (
                target_sm_major >= 8
                and can_emit_fused_fp16_mlp(cand_mlp, max_smem_per_block=max_smem_optin)
            )
        ):
            mlp_match = cand_mlp
    mlp_absorbed = mlp_match.absorbed_steps if mlp_match is not None else frozenset()
    mlp_hbm_keep = mlp_match.hbm_keep_steps if mlp_match is not None else frozenset()
    if mlp_match is not None:
        gemm_steps = gemm_steps - mlp_absorbed
        unbatched_gemm_steps = unbatched_gemm_steps - mlp_absorbed
        for k_rd in list(row_dot_info):
            if k_rd in mlp_absorbed:
                row_dot_info.pop(k_rd, None)

    # 3. Partition per-row fused SymAxisLocal regions (both N-axis NodeLocal and
    #    E-axis EdgeLocal, or any dynamic symbol in sym_order: float4 EW + SMEM!).
    #    Break chains at CSR kernel launch barriers so no fused region ever spans
    #    across csr_edge_fwd or csr_edge_bwd.
    csr_barriers = (
        frozenset((csr_match.fwd_scatter_step, csr_match.bwd_grad_output_step))
        if csr_match is not None
        else frozenset()
    )
    if mlp_match is not None:
        csr_barriers = csr_barriers | frozenset((mlp_match.anchor_step,))
    csr_hbm_keep: set[int] = set()
    if csr_match is not None:
        csr_hbm_keep.add(csr_match.fwd_scatter_step)
        csr_hbm_keep.add(plan.steps[csr_match.bwd_select_step].inputs[0])
    csr_hbm_keep |= bss_hbm_keep
    if bss_matches:
        bss_barriers = {bm.fwd_scatter_step for bm in bss_matches} | {
            bm.bwd_trigger_step for bm in bss_matches
        }
        csr_barriers = csr_barriers | frozenset(bss_barriers)

    node_regions: list[_NodeLocalRegion] = []
    step_to_region: dict[int, _NodeLocalRegion] = {}
    internal_smem_only: set[int] = set()
    if enable_node_local_fusion:
        raw_regions: list[_NodeLocalRegion] = []
        region_absorbed = (
            csr_absorbed
            | mlp_absorbed
            | frozenset(node_invariant_widths)
            | frozenset(row_dot_info)
        )
        # Collect ONLY true live boundary inputs consumed by absorbed fused kernels
        # (avoiding dead internal intermediates inside csr_absorbed / mlp_absorbed).
        absorbed_boundary_ins: set[int] = set()
        if mlp_match is not None:
            absorbed_boundary_ins.add(mlp_match.x_step)
            if mlp_match.e_bias_step is not None:
                absorbed_boundary_ins.add(mlp_match.e_bias_step)
        for i_niw in frozenset(node_invariant_widths) | frozenset(row_dot_info):
            if i_niw in csr_absorbed or i_niw in mlp_absorbed:
                continue
            for d in (i_niw, *_collect_virtual_deps(plan, i_niw)):
                for ch in plan.steps[d].inputs:
                    if not plan.steps[ch].virtual and ch not in region_absorbed:
                        absorbed_boundary_ins.add(ch)
        for axis_sym in sym_order:
            raw_regions.extend(
                _plan_node_local_regions(
                    plan,
                    sym_shapes,
                    uniform_constants,
                    region_absorbed,
                    gemm_steps,
                    axis_sym,
                    barriers=csr_barriers,
                    force_materialize=frozenset(csr_hbm_keep),
                    absorbed_boundary_inputs=frozenset(absorbed_boundary_ins),
                )
            )
        # Sort by first step and assign contiguous region_ids across all symbols.
        raw_regions.sort(key=lambda r: r.steps[0])
        node_regions = [
            _NodeLocalRegion(
                region_id=idx_r,
                steps=r.steps,
                external_outputs=r.external_outputs,
                smem_offsets=r.smem_offsets,
                smem_floats=r.smem_floats,
                is_vec_ew=r.is_vec_ew,
                vec_width=r.vec_width,
                sym_name=r.sym_name,
                remat_steps=r.remat_steps,
                smem_aliases=r.smem_aliases,
                smem_inlines=r.smem_inlines,
            )
            for idx_r, r in enumerate(raw_regions)
        ]

    # 3b. Generic cheap-elementwise rematerialization across vec_ew regions:
    #     If a vec_ew region writes an activation intermediate (e.g. exp(-z), sigmoid(z))
    #     solely consumed by later vec_ew region(s) of the same width that ALREADY read
    #     all of its external dynamic inputs, recompute it in registers inside the
    #     consumer and eliminate the intermediate's HBM write/read/slot entirely!
    all_consumers: dict[int, set[int]] = {i: set() for i in range(len(plan.steps))}
    for i, st in enumerate(plan.steps):
        if (
            (st.virtual and i not in csr_hbm_keep)
            or i in csr_absorbed
            or i in mlp_absorbed
            or i in uniform_constants
        ):
            continue
        for d in (i, *_collect_virtual_deps(plan, i)):
            for ch in plan.steps[d].inputs:
                if not plan.steps[ch].virtual:
                    all_consumers[ch].add(i)
    if mlp_match is not None:
        all_consumers[mlp_match.x_step].add(mlp_match.anchor_step)
        if mlp_match.e_bias_step is not None:
            all_consumers[mlp_match.e_bias_step].add(mlp_match.anchor_step)
    for out_s in output_step_set:
        all_consumers[out_s].add(-1)
    for k_s in csr_hbm_keep:
        all_consumers[k_s].add(-2)

    # 3a-merge. Dependency-safe hoist-merge of pure vec_ew regions on the same
    #           (sym_name, vec_width) separated by unrelated steps on other branches
    #           (e.g. z = X@W + b and SiLU(z) split by an interleaved reduction/gather).
    #           Hoisting reg_c into reg_p is sound whenever every non-virtual input of
    #           reg_c outside (reg_p | reg_c) is already produced before reg_p.steps[0].
    if node_regions:
        merged_regs: list[_NodeLocalRegion] = list(node_regions)
        changed = True
        while changed:
            changed = False
            s2idx = {s: idx for idx, r in enumerate(merged_regs) for s in r.steps}
            for p_idx in range(len(merged_regs)):
                reg_p = merged_regs[p_idx]
                if not reg_p.is_vec_ew:
                    continue
                p_set = set(reg_p.steps)
                p_first = reg_p.steps[0]
                cand_c_indices: set[int] = set()
                for s_out in reg_p.external_outputs:
                    for c_step in all_consumers[s_out]:
                        c_idx = s2idx.get(c_step)
                        if c_idx is not None and c_idx > p_idx:
                            cand_c_indices.add(c_idx)
                for c_idx in sorted(cand_c_indices):
                    reg_c = merged_regs[c_idx]
                    if (
                        not reg_c.is_vec_ew
                        or reg_c.sym_name != reg_p.sym_name
                        or reg_c.vec_width != reg_p.vec_width
                    ):
                        continue
                    c_first = reg_c.steps[0]
                    if any(g_s > p_first and g_s < c_first for g_s in gemm_steps):
                        continue
                    c_set = set(reg_c.steps)
                    union_set = p_set | c_set
                    hoist_ok = True
                    for sc in reg_c.steps:
                        for d in (sc, *_collect_virtual_deps(plan, sc)):
                            for ch in plan.steps[d].inputs:
                                if plan.steps[ch].virtual or ch in union_set:
                                    continue
                                if (
                                    is_dynamic_step[ch] or ch in mutable_static_steps
                                ) and ch >= p_first:
                                    hoist_ok = False
                                    break
                            if not hoist_ok:
                                break
                        if not hoist_ok:
                            break
                    if not hoist_ok:
                        continue
                    new_steps = tuple(sorted(union_set))
                    new_ext = frozenset(
                        s
                        for s in new_steps
                        if s in output_step_set
                        or s in csr_hbm_keep
                        or s in force_materialize_steps
                        or any(u not in union_set for u in all_consumers[s])
                    )
                    merged_regs[p_idx] = _NodeLocalRegion(
                        region_id=reg_p.region_id,
                        steps=new_steps,
                        external_outputs=new_ext,
                        smem_offsets={},
                        smem_floats=0,
                        is_vec_ew=True,
                        vec_width=reg_p.vec_width,
                        sym_name=reg_p.sym_name,
                    )
                    merged_regs.pop(c_idx)
                    changed = True
                    break
                if changed:
                    break
        node_regions = [
            _NodeLocalRegion(
                region_id=new_id,
                steps=r.steps,
                external_outputs=r.external_outputs,
                smem_offsets=r.smem_offsets,
                smem_floats=r.smem_floats,
                is_vec_ew=r.is_vec_ew,
                vec_width=r.vec_width,
                sym_name=r.sym_name,
                remat_steps=r.remat_steps,
                smem_aliases=r.smem_aliases,
                smem_inlines=r.smem_inlines,
            )
            for new_id, r in enumerate(merged_regs)
        ]
        step_to_region = {s: r for r in node_regions for s in r.steps}

    if node_regions:
        tmp_s2r = {s: reg for reg in node_regions for s in reg.steps}
        reg_ext_dyn_in: dict[int, set[int]] = {}
        for reg in node_regions:
            rset = set(reg.steps)
            ins: set[int] = set()
            for s in reg.steps:
                for d in (s, *_collect_virtual_deps(plan, s)):
                    for ch in plan.steps[d].inputs:
                        if (
                            not plan.steps[ch].virtual
                            and is_dynamic_step[ch]
                            and ch not in rset
                        ):
                            ins.add(ch)
            reg_ext_dyn_in[reg.region_id] = ins

        remat_ops = frozenset(
            (
                "add",
                "multiply",
                "divide",
                "exp",
                "tanh",
                "sqrt",
                "sin",
                "cos",
                "where",
                "broadcast",
                "reshape",
                "cast",
                "scaled_bilinear",
                "stop_gradient",
            )
        )
        remat_drop_by_prod: dict[int, set[int]] = {}
        remat_pinned_by_prod: dict[int, set[int]] = {}
        remat_add_by_cons: dict[int, set[int]] = {}
        for reg_p in node_regions:
            if not reg_p.is_vec_ew:
                continue
            p_set = set(reg_p.steps)
            for s in sorted(reg_p.external_outputs):
                if (
                    s in output_step_set
                    or s in csr_hbm_keep
                    or s in csr_absorbed
                    or s in remat_pinned_by_prod.get(reg_p.region_id, set())
                ):
                    continue
                cons = all_consumers[s] - p_set
                if not cons:
                    continue
                cons_regs: set[int] = set()
                ok = True
                for c in cons:
                    rc = tmp_s2r.get(c)
                    if (
                        rc is None
                        or not rc.is_vec_ew
                        or rc.region_id == reg_p.region_id
                        or rc.vec_width != reg_p.vec_width
                        or rc.sym_name != reg_p.sym_name
                    ):
                        ok = False
                        break
                    cons_regs.add(rc.region_id)
                if not ok:
                    continue
                # Collect intra-region closure of `s` and verify every op is cheap and
                # all external dynamic inputs are already read by every consuming region.
                # Stop recursing at any intra-region external output `ch` that is NOT
                # dropped and is already read by every consuming region (e.g. remat
                # `tanh(0.5*z)` from already-shared `z` without recursing past `z`!).
                closure: set[int] = set()
                ext_dyn: set[int] = set()
                pinned_here: set[int] = set()
                dropped_here = remat_drop_by_prod.get(reg_p.region_id, set())
                stack = [s]
                while stack:
                    cur = stack.pop()
                    if cur in closure:
                        continue
                    closure.add(cur)
                    for d in (cur, *_collect_virtual_deps(plan, cur)):
                        if plan.steps[d].node.op not in remat_ops:
                            ok = False
                            break
                        for ch in plan.steps[d].inputs:
                            if plan.steps[ch].virtual:
                                continue
                            if ch in p_set:
                                if (
                                    ch in reg_p.external_outputs
                                    and ch not in dropped_here
                                    and all(
                                        ch in reg_ext_dyn_in[rc_id]
                                        for rc_id in cons_regs
                                    )
                                ):
                                    ext_dyn.add(ch)
                                    pinned_here.add(ch)
                                else:
                                    stack.append(ch)
                            elif is_dynamic_step[ch]:
                                ext_dyn.add(ch)
                    if not ok:
                        break
                if not ok or not closure:
                    continue
                if all(ext_dyn.issubset(reg_ext_dyn_in[rc_id]) for rc_id in cons_regs):
                    remat_drop_by_prod.setdefault(reg_p.region_id, set()).add(s)
                    if pinned_here:
                        remat_pinned_by_prod.setdefault(reg_p.region_id, set()).update(
                            pinned_here
                        )
                    for rc_id in cons_regs:
                        remat_add_by_cons.setdefault(rc_id, set()).update(closure)

        if remat_drop_by_prod:
            new_regions: list[_NodeLocalRegion] = []
            for reg in node_regions:
                dropped = remat_drop_by_prod.get(reg.region_id, set())
                added = tuple(sorted(remat_add_by_cons.get(reg.region_id, set())))
                if dropped or added:
                    new_regions.append(
                        _NodeLocalRegion(
                            region_id=reg.region_id,
                            steps=reg.steps,
                            external_outputs=reg.external_outputs - dropped,
                            smem_offsets=reg.smem_offsets,
                            smem_floats=reg.smem_floats,
                            is_vec_ew=reg.is_vec_ew,
                            vec_width=reg.vec_width,
                            sym_name=reg.sym_name,
                            remat_steps=added,
                            smem_aliases=reg.smem_aliases,
                            smem_inlines=reg.smem_inlines,
                        )
                    )
                else:
                    new_regions.append(reg)
            node_regions = new_regions

        # 3b-ii. Generic Cross-Region SMEM NodeLocal Rematerialization:
        #        When an earlier SMEM NodeLocal region `reg_p` (e.g. descriptor/moment
        #        forward) writes intermediates solely consumed by a later SMEM
        #        NodeLocal region `reg_c` (e.g. node-local reverse-AD), and recomputing
        #        their intra-`reg_p` closure at the start of `reg_c` both reduces HBM
        #        traffic and fits within per-node static SMEM budget, drop those
        #        intermediates from `reg_p.external_outputs` (zero HBM write/read/slot)
        #        and rematerialize them directly in `reg_c`'s SMEM workspace.
        smem_s2r = {
            s: reg for reg in node_regions if not reg.is_vec_ew for s in reg.steps
        }
        reg_by_id = {reg.region_id: reg for reg in node_regions}
        droppable_by_pair: dict[tuple[int, int], set[int]] = {}
        for reg_p in node_regions:
            if reg_p.is_vec_ew:
                continue
            p_set = set(reg_p.steps)
            for s in sorted(reg_p.external_outputs):
                if s in output_step_set or s in csr_hbm_keep or s in csr_absorbed:
                    continue
                cons = all_consumers[s] - p_set
                if not cons:
                    continue
                target_c_ids: set[int] = set()
                ok = True
                for c in cons:
                    rc = smem_s2r.get(c)
                    if (
                        rc is None
                        or rc.region_id <= reg_p.region_id
                        or rc.sym_name != reg_p.sym_name
                    ):
                        ok = False
                        break
                    target_c_ids.add(rc.region_id)
                if ok and len(target_c_ids) == 1:
                    c_id = next(iter(target_c_ids))
                    droppable_by_pair.setdefault((reg_p.region_id, c_id), set()).add(s)

        if droppable_by_pair:
            max_static_smem = min(
                48128, int(getattr(plan.target, "shared_memory_per_block", 49152))
            )
            # Keep <32, 4> (4 nodes/block * 4 bytes/float = 16 bytes per smem float) within static SMEM.
            max_remat_smem_floats = max_static_smem // 16
            for (p_id, c_id), drop_set in sorted(droppable_by_pair.items()):
                reg_p = reg_by_id[p_id]
                reg_c = reg_by_id[c_id]
                p_all_steps = (*reg_p.remat_steps, *reg_p.steps)
                p_set = set(p_all_steps)
                c_existing = set(reg_c.steps) | set(reg_c.remat_steps)
                # Collect intra-reg_p transitive closure needed to recompute drop_set
                # (including any previously rematerialized steps in reg_p.remat_steps).
                closure: set[int] = set()
                ext_dyn_in: set[int] = set()
                stack = list(drop_set)
                while stack:
                    cur = stack.pop()
                    if cur in closure:
                        continue
                    closure.add(cur)
                    for d in (cur, *_collect_virtual_deps(plan, cur)):
                        for ch in plan.steps[d].inputs:
                            if plan.steps[ch].virtual:
                                continue
                            if ch in p_set:
                                stack.append(ch)
                            elif is_dynamic_step[ch]:
                                ext_dyn_in.add(ch)
                if not closure or (closure & c_existing):
                    continue
                remat_from_p = tuple(s for s in p_all_steps if s in closure)
                # Compute-vs-bandwidth guard: skip cross-region rematerialization of
                # heavy contraction closures (e.g. multi-CG tensor products) where
                # recomputing costs more than reading producer intermediates from L2.
                remat_einsum_work = sum(
                    int(_sym_product(sym_shapes[rs]).factor)
                    for rs in remat_from_p
                    if plan.steps[rs].node.op == "einsum"
                )
                if remat_einsum_work > 64:
                    continue
                # Verify net HBM reduction: saved write+read (2 * dropped_floats) vs extra reads in reg_c.
                dropped_floats = sum(
                    int(_sym_product(sym_shapes[s]).factor) for s in drop_set
                )
                c_ext_in = reg_ext_dyn_in.get(c_id, set())
                extra_in_floats = sum(
                    int(_sym_product(sym_shapes[ch]).factor)
                    for ch in ext_dyn_in
                    if ch not in c_ext_in
                )
                if 2 * dropped_floats <= extra_in_floats:
                    continue
                comb_steps = (*reg_c.remat_steps, *remat_from_p, *reg_c.steps)
                c_offs, c_smem_f, c_aliases, c_inlines = _pack_smem_intervals(
                    comb_steps, plan, sym_shapes, reg_c.external_outputs
                )
                if c_smem_f > max_remat_smem_floats:
                    continue
                new_ext_p = reg_p.external_outputs - drop_set
                p_offs, p_smem_f, p_aliases, p_inlines = _pack_smem_intervals(
                    (*reg_p.remat_steps, *reg_p.steps), plan, sym_shapes, new_ext_p
                )
                reg_by_id[p_id] = _NodeLocalRegion(
                    region_id=reg_p.region_id,
                    steps=reg_p.steps,
                    external_outputs=new_ext_p,
                    smem_offsets=p_offs,
                    smem_floats=p_smem_f,
                    is_vec_ew=False,
                    vec_width=0,
                    sym_name=reg_p.sym_name,
                    remat_steps=reg_p.remat_steps,
                    smem_aliases=p_aliases,
                    smem_inlines=p_inlines,
                )
                reg_by_id[c_id] = _NodeLocalRegion(
                    region_id=reg_c.region_id,
                    steps=reg_c.steps,
                    external_outputs=reg_c.external_outputs,
                    smem_offsets=c_offs,
                    smem_floats=c_smem_f,
                    is_vec_ew=False,
                    vec_width=0,
                    sym_name=reg_c.sym_name,
                    remat_steps=(*reg_c.remat_steps, *remat_from_p),
                    smem_aliases=c_aliases,
                    smem_inlines=c_inlines,
                )
                reg_ext_dyn_in[c_id] = c_ext_in | ext_dyn_in
                # Record newly introduced rematerialized reads in all_consumers
                # so later liveness/in-place passes (e.g. gemm_beta1_alias) do
                # not overwrite a still-live dynamic tensor before reg_c runs.
                for ch in ext_dyn_in:
                    all_consumers[ch].add(reg_c.steps[0])
            node_regions = [reg_by_id[reg.region_id] for reg in node_regions]

        for reg in node_regions:
            for s in reg.steps:
                step_to_region[s] = reg
                if s not in reg.external_outputs:
                    internal_smem_only.add(s)

    # 3c. Fuse pre-detected row_dot (N, W) @ (W,) -> (N,) steps directly into the
    #     vec_ew region producing x_s when x_s is only consumed by dot_step and no
    #     step inside the region depends on dot_step! This fuses forward + dot +
    #     backward into ONE warp-coalesced float4 kernel and eliminates x_s from HBM.
    fused_dot_by_reg: dict[
        int, tuple[int, int, int, float]
    ] = {}  # reg_id -> (dot_step, x_step, w_step, alpha)
    fused_dot_absorbed: set[int] = set()
    dot_drop_by_reg: dict[int, set[int]] = {}
    for d_step, (x_s, w_s, w_len, alpha_f) in sorted(row_dot_info.items()):
        reg = step_to_region.get(x_s)
        if (
            reg is not None
            and reg.is_vec_ew
            and reg.vec_width == w_len
            and reg.region_id not in fused_dot_by_reg
            and x_s not in output_step_set
            and all_consumers[x_s] == {d_step}
            and d_step > x_s
            and d_step not in reg_ext_dyn_in.get(reg.region_id, set())
        ):
            fused_dot_by_reg[reg.region_id] = (d_step, x_s, w_s, alpha_f)
            fused_dot_absorbed.add(d_step)
            internal_smem_only.add(x_s)
            dot_drop_by_reg.setdefault(reg.region_id, set()).add(x_s)

    if dot_drop_by_reg:
        updated_regions: list[_NodeLocalRegion] = []
        for reg in node_regions:
            dropped = dot_drop_by_reg.get(reg.region_id)
            cur_reg = (
                _NodeLocalRegion(
                    region_id=reg.region_id,
                    steps=reg.steps,
                    external_outputs=reg.external_outputs - dropped,
                    smem_offsets=reg.smem_offsets,
                    smem_floats=reg.smem_floats,
                    is_vec_ew=reg.is_vec_ew,
                    vec_width=reg.vec_width,
                    sym_name=reg.sym_name,
                    remat_steps=reg.remat_steps,
                    smem_aliases=reg.smem_aliases,
                    smem_inlines=reg.smem_inlines,
                )
                if dropped
                else reg
            )
            updated_regions.append(cur_reg)
        node_regions = updated_regions
        step_to_region = {s: reg for reg in node_regions for s in reg.steps}

    # 3c-ii. Fuse per-node scalar epilogue (e.g. e_atom = double(e_raw + b) + e_bias)
    #        and trailing scalar reduction (E_total = sum(e_atom)) directly into the
    #        fused_dot warp kernel! Eliminates 2 kernel launches + 1 dynamic slot.
    #        Maps reg_id -> (ea_step, tot_step_or_None)
    fused_dot_epilogue: dict[int, tuple[int, int | None]] = {}
    for reg_id, (d_step, _x_s, _w_s, _alpha_f) in sorted(fused_dot_by_reg.items()):
        if d_step in output_step_set or d_step in csr_hbm_keep:
            continue
        cons_d = all_consumers[d_step]
        if len(cons_d) != 1:
            continue
        ea_step = next(iter(cons_d))
        if (
            ea_step < 0
            or ea_step in step_to_region
            or ea_step in csr_absorbed
            or ea_step in gemm_steps
            or ea_step in row_dot_info
            or ea_step in fused_dot_absorbed
        ):
            continue
        st_ea = plan.steps[ea_step]
        if (
            st_ea.virtual
            or st_ea.node.op not in ELEMENTWISE
            or _sym_product(sym_shapes[ea_step]) != SymDim("N", 1)
        ):
            continue
        reg_d = node_regions[reg_id]
        # Every external dynamic input of ea_step besides d_step must already be ready before reg_d.
        ea_ext_dyn = set()
        for dd in (ea_step, *_collect_virtual_deps(plan, ea_step)):
            for ch in plan.steps[dd].inputs:
                if not plan.steps[ch].virtual and is_dynamic_step[ch] and ch != d_step:
                    ea_ext_dyn.add(ch)
        if any(ch >= reg_d.steps[0] for ch in ea_ext_dyn):
            continue
        # Optionally absorb a trailing scalar reduce `tot_step = sum(ea_step)`.
        tot_step: int | None = None
        cons_ea = [c for c in all_consumers[ea_step] if c >= 0]
        if len(cons_ea) == 1:
            cand_tot = cons_ea[0]
            st_tot = plan.steps[cand_tot]
            if (
                not st_tot.virtual
                and st_tot.node.op == "reduce"
                and not sym_shapes[cand_tot]
                and st_tot.inputs == (ea_step,)
                and cand_tot not in fused_dot_absorbed
                and st_tot.node.spec.dtype in ("float32", "float64")
            ):
                tot_step = cand_tot
        fused_dot_epilogue[reg_id] = (ea_step, tot_step)
        fused_dot_absorbed.add(ea_step)
        if tot_step is not None:
            fused_dot_absorbed.add(tot_step)
        internal_smem_only.add(d_step)

    # 3d. Generic FP16 dynamic storage (fp16 mode only):
    #     When a vec_ew float32 output feeds one or more FP16 cuBLAS GEMMs (unbatched
    #     OR batched Case 2/3!) and all of its remaining consumers are same-width/symbol
    #     vec_ew regions (or other FP16 GEMMs), store it ONCE as __half2 in its own
    #     compact 2-byte/elem dynamic slot (halving HBM traffic and eliminating
    #     standalone cast_f32_to_f16_vec launches!).
    fp16_dyn_steps: set[int] = set()
    fp16_dyn_gemms: set[int] = set()
    if use_fp16_gemm:
        # Map every dynamic float32 candidate step to the set of GEMM steps that can
        # consume it directly as __half without an extra cast.
        fp16_gemm_eligible_uses: dict[int, set[int]] = {}
        for g_step in sorted(gemm_steps):
            st = plan.steps[g_step]
            kind = str(st.gemm)
            swapped = kind.startswith("direct-swap-")
            flags = kind.removeprefix("direct-swap-").removeprefix("direct-")
            trans_a = flags[0] == "T"
            a_step, b_step = (
                (st.inputs[1], st.inputs[0])
                if swapped
                else (st.inputs[0], st.inputs[1])
            )
            b_dim_g, _, _, _ = _gemm_sym_dims(plan, g_step, sym_shapes)
            if b_dim_g.is_static and b_dim_g.factor == 1:
                if (
                    not trans_a
                    and not is_dynamic_step[b_step]
                    and b_step in static_offsets
                    and is_dynamic_step[a_step]
                ):
                    fp16_gemm_eligible_uses.setdefault(a_step, set()).add(g_step)
            elif b_dim_g.is_static and b_dim_g.factor > 1:
                if (
                    not is_dynamic_step[b_step]
                    and b_step in static_offsets
                    and is_dynamic_step[a_step]
                ):
                    fp16_gemm_eligible_uses.setdefault(a_step, set()).add(g_step)
            else:
                if is_dynamic_step[a_step] and is_dynamic_step[b_step]:
                    fp16_gemm_eligible_uses.setdefault(a_step, set()).add(g_step)
                    fp16_gemm_eligible_uses.setdefault(b_step, set()).add(g_step)

        for cand_step, g_uses in sorted(fp16_gemm_eligible_uses.items()):
            if (
                cand_step in output_step_set
                or cand_step in csr_hbm_keep
                or cand_step in internal_smem_only
                or cand_step in fp16_dyn_steps
                or plan.steps[cand_step].node.spec.dtype != "float32"
            ):
                continue
            reg_p = step_to_region.get(cand_step)
            is_vec_prod = reg_p is not None and reg_p.is_vec_ew
            # Also allow FP16-mode cuBLAS GEMM outputs to write CUDA_R_16F directly
            # (with CUBLAS_COMPUTE_32F accumulation!) when all consumers are FP16 GEMMs
            # and/or same-width vec_ew regions.
            is_gemm_prod = cand_step in gemm_steps
            if not is_vec_prod and not is_gemm_prod:
                continue
            ext_cons = all_consumers[cand_step] - (
                set(reg_p.steps) if reg_p is not None else set()
            )
            if not ext_cons:
                continue
            other_cons = ext_cons - g_uses
            # Keep single-consumer unbatched GEMM on fused_fp16_reg_step (zero HBM slot!)
            # when no other consumer exists and it's eligible for fp16_scratch fusion.
            if is_vec_prod and not other_cons and len(g_uses) == 1:
                only_g = next(iter(g_uses))
                if only_g in unbatched_gemm_steps:
                    continue
            if is_vec_prod:
                assert reg_p is not None
                prod_sym = reg_p.sym_name
                prod_w = reg_p.vec_width
            else:
                sp_cand = _sym_product(sym_shapes[cand_step])
                if sp_cand.sym is None:
                    continue
                prod_sym = sp_cand.sym
                prod_w = int(sp_cand.factor)
                # Ensure GEMM producer actually runs in FP16 Tensor Core mode.
                st_p = plan.steps[cand_step]
                kind_p = str(st_p.gemm)
                sw_p = kind_p.startswith("direct-swap-")
                fl_p = kind_p.removeprefix("direct-swap-").removeprefix("direct-")
                ta_p = fl_p[0] == "T"
                a_p, b_p = (
                    (st_p.inputs[1], st_p.inputs[0])
                    if sw_p
                    else (st_p.inputs[0], st_p.inputs[1])
                )
                bd_p, _, _, _ = _gemm_sym_dims(plan, cand_step, sym_shapes)
                if bd_p.is_static and bd_p.factor == 1:
                    if (
                        ta_p
                        or is_dynamic_step[b_p]
                        or b_p not in static_offsets
                        or not is_dynamic_step[a_p]
                    ):
                        continue
                elif bd_p.is_static and bd_p.factor > 1:
                    if (
                        is_dynamic_step[b_p]
                        or b_p not in static_offsets
                        or not is_dynamic_step[a_p]
                    ):
                        continue
                else:
                    if not (is_dynamic_step[a_p] and is_dynamic_step[b_p]):
                        continue
            if all(
                (rc := step_to_region.get(c)) is not None
                and rc.is_vec_ew
                and rc.sym_name == prod_sym
                and rc.vec_width == prod_w
                for c in other_cons
            ):
                fp16_dyn_steps.add(cand_step)
                fp16_dyn_gemms.update(g_uses)

    # 3e. Generic cuBLAS beta=1.0 in-place residual gradient accumulation:
    #     When a GEMM output `g_step` is solely consumed by one vec_ew region `reg_c`
    #     in a paired `+1` additive chain with a dying (N, W) float32 tensor `res_step`,
    #     accumulate `g_step` directly into `res_step` via `beta=1.0f` and drop `res_step`'s
    #     HBM read inside `reg_c` (saving 1 dynamic slot + 1 full-tensor HBM read!).
    def _flatten_unit_add(idx_s: int, out_terms: list[int]) -> None:
        st_s = plan.steps[idx_s]
        if (
            st_s.virtual
            and st_s.node.op == "add"
            and all(cf == (1, 1) for cf in st_s.node.attrs["coefficients"])
        ):
            for ch_s in st_s.inputs:
                _flatten_unit_add(ch_s, out_terms)
        else:
            out_terms.append(idx_s)

    def _subtree_uses(idx_s: int, target_set: set[int], reg_set: set[int]) -> bool:
        if idx_s in target_set:
            return True
        st_s = plan.steps[idx_s]
        if not st_s.virtual:
            return False
        return any(_subtree_uses(ch_s, target_set, reg_set) for ch_s in st_s.inputs)

    def _is_paired_add_only(
        idx_s: int, res_s: int, g_s: int, reg_set: set[int]
    ) -> bool:
        if idx_s == res_s or idx_s == g_s:
            return False
        st_s = plan.steps[idx_s]
        if (
            st_s.virtual
            and st_s.node.op == "add"
            and all(cf == (1, 1) for cf in st_s.node.attrs["coefficients"])
        ):
            terms: list[int] = []
            _flatten_unit_add(idx_s, terms)
            if terms.count(res_s) == 1 and terms.count(g_s) == 1:
                return all(
                    t in (res_s, g_s) or not _subtree_uses(t, {res_s, g_s}, reg_set)
                    for t in terms
                )
        for ch_s in st_s.inputs:
            if ch_s == res_s or ch_s == g_s:
                return False
            if plan.steps[ch_s].virtual and not _is_paired_add_only(
                ch_s, res_s, g_s, reg_set
            ):
                return False
        return True

    gemm_beta1_alias: dict[int, int] = {}  # g_step -> res_step
    reg_zero_inputs: dict[int, set[int]] = {}  # reg_id -> {res_step, ...}
    used_beta1_res: set[int] = set()
    for g_step in sorted(unbatched_gemm_steps):
        if (
            g_step in output_step_set
            or g_step in csr_hbm_keep
            or g_step in fp16_dyn_steps
        ):
            continue
        cons_g = all_consumers[g_step]
        if not cons_g:
            continue
        reg_ids_g = {
            step_to_region[c].region_id if c in step_to_region else -1 for c in cons_g
        }
        if len(reg_ids_g) != 1 or -1 in reg_ids_g:
            continue
        reg_c = node_regions[next(iter(reg_ids_g))]
        if reg_c is None or not reg_c.is_vec_ew:
            continue
        w_g = int(_sym_product(sym_shapes[g_step]).factor)
        if w_g != reg_c.vec_width:
            continue
        reg_c_set = set(reg_c.steps)
        # Candidate dying residual inputs to reg_c of the exact same (N, W) float32 shape.
        cand_res: set[int] = set()
        for s_c in reg_c.steps:
            for d_c in (s_c, *_collect_virtual_deps(plan, s_c)):
                for ch_c in plan.steps[d_c].inputs:
                    if (
                        not plan.steps[ch_c].virtual
                        and ch_c < g_step
                        and ch_c not in gemm_beta1_alias
                        and is_dynamic_step[ch_c]
                        and plan.steps[ch_c].node.op != "input"
                        and plan.steps[ch_c].node.spec.dtype == "float32"
                        and _sym_product(sym_shapes[ch_c])
                        == SymDim(reg_c.sym_name, w_g)
                        and ch_c not in output_step_set
                        and ch_c not in csr_hbm_keep
                        and ch_c not in fp16_dyn_steps
                        and ch_c not in used_beta1_res
                        and ch_c not in reg_c_set
                    ):
                        cand_res.add(ch_c)
        for res_s in sorted(cand_res):
            # Ensure res_s is dead after reg_c and never used between g_step and reg_c.
            if any(u >= g_step and u not in reg_c_set for u in all_consumers[res_s]):
                continue
            if all(
                _is_paired_add_only(s_c, res_s, g_step, reg_c_set)
                for s_c in (*reg_c.remat_steps, *reg_c.steps)
            ):
                gemm_beta1_alias[g_step] = res_s
                used_beta1_res.add(res_s)
                reg_zero_inputs.setdefault(reg_c.region_id, set()).add(res_s)
                break

    # 3e-ii. Generic FP16 Tensor Core GEMM-output storage for pure vec_ew consumers
    #        (e.g. MLP pre-activations z = X @ W saved across fwd SiLU -> bwd d_SiLU,
    #        and backward d_h gradients feeding vec_ew regions). Runs after 3e so
    #        beta=1.0 residual aliasing still eliminates buffers whenever possible,
    #        while all remaining FP16 GEMM outputs write CUDA_R_16F directly (halving
    #        HBM traffic and dynamic arena VRAM for wide MLPs across all architectures).
    # 3e-0. Trivial zero-add identity HBM aliasing across NodeLocal regions (lossless):
    #       When a NodeLocal external output is `add(0.0, x)` (or `add(x, 0.0)`) with
    #       unit coefficients and `x` is already an unmutated dynamic HBM tensor of the
    #       same shape/dtype, drop the redundant HBM write and alias `s` to `x`'s slot!
    #       Runs BEFORE FP16 saved-intermediate tagging so identity copies are aliased
    #       directly instead of written out in FP16.
    zero_add_alias: dict[int, int] = {}
    if enable_node_local_fusion:
        for r_idx_z, reg_z in enumerate(node_regions):
            if reg_z.is_vec_ew:
                continue
            z_set = set(reg_z.steps)
            drop_z: set[int] = set()
            for s in sorted(reg_z.external_outputs):
                if (
                    s in output_step_set
                    or s in csr_hbm_keep
                    or s in gemm_beta1_alias
                    or s in used_beta1_res
                    or s in fp16_dyn_steps
                ):
                    continue
                st_s = plan.steps[s]
                if st_s.node.op != "add":
                    continue
                coeffs_z = tuple(st_s.node.attrs["coefficients"])
                x_cand: int | None = None
                if len(st_s.inputs) == 1 and coeffs_z == ((1, 1),):
                    x_cand = st_s.inputs[0]
                elif len(st_s.inputs) == 2 and coeffs_z == ((1, 1), (1, 1)):
                    i0, i1 = st_s.inputs
                    if i0 in uniform_constants and uniform_constants[i0] == (0, 1):
                        x_cand = i1
                    elif i1 in uniform_constants and uniform_constants[i1] == (0, 1):
                        x_cand = i0
                if (
                    x_cand is not None
                    and not plan.steps[x_cand].virtual
                    and x_cand not in z_set
                    and x_cand not in internal_smem_only
                    and x_cand not in gemm_beta1_alias
                    and x_cand not in used_beta1_res
                    and x_cand not in fp16_dyn_steps
                    and is_dynamic_step[x_cand]
                    and sym_shapes[x_cand] == sym_shapes[s]
                    and plan.steps[x_cand].node.spec.dtype == st_s.node.spec.dtype
                ):
                    zero_add_alias[s] = x_cand
                    drop_z.add(s)
            if drop_z:
                new_reg_z = _NodeLocalRegion(
                    region_id=reg_z.region_id,
                    steps=reg_z.steps,
                    external_outputs=reg_z.external_outputs - drop_z,
                    smem_offsets=reg_z.smem_offsets,
                    smem_floats=reg_z.smem_floats,
                    is_vec_ew=reg_z.is_vec_ew,
                    vec_width=reg_z.vec_width,
                    sym_name=reg_z.sym_name,
                    remat_steps=reg_z.remat_steps,
                    smem_aliases=reg_z.smem_aliases,
                    smem_inlines=reg_z.smem_inlines,
                )
                node_regions[r_idx_z] = new_reg_z
                for s_m in reg_z.steps:
                    step_to_region[s_m] = new_reg_z
                internal_smem_only.update(drop_z)

    if use_fp16_gemm:
        for g_step in sorted(gemm_steps):
            if (
                g_step in output_step_set
                or g_step in csr_hbm_keep
                or g_step in internal_smem_only
                or g_step in fp16_dyn_steps
                or g_step in gemm_beta1_alias
                or g_step in used_beta1_res
                or plan.steps[g_step].node.spec.dtype != "float32"
            ):
                continue
            ext_cons = all_consumers[g_step]
            if not ext_cons:
                continue
            sp_g = _sym_product(sym_shapes[g_step])
            if sp_g.sym is None:
                continue
            g_sym, g_w = sp_g.sym, int(sp_g.factor)
            if g_w < 32 or (g_w % 4) != 0:
                continue
            st_p = plan.steps[g_step]
            kind_p = str(st_p.gemm)
            sw_p = kind_p.startswith("direct-swap-")
            fl_p = kind_p.removeprefix("direct-swap-").removeprefix("direct-")
            ta_p = fl_p[0] == "T"
            a_p, b_p = (
                (st_p.inputs[1], st_p.inputs[0])
                if sw_p
                else (st_p.inputs[0], st_p.inputs[1])
            )
            bd_p, _, _, _ = _gemm_sym_dims(plan, g_step, sym_shapes)
            if bd_p.is_static and bd_p.factor == 1:
                if (
                    ta_p
                    or is_dynamic_step[b_p]
                    or b_p not in static_offsets
                    or not is_dynamic_step[a_p]
                ):
                    continue
            elif bd_p.is_static and bd_p.factor > 1:
                if (
                    is_dynamic_step[b_p]
                    or b_p not in static_offsets
                    or not is_dynamic_step[a_p]
                ):
                    continue
            else:
                if not (is_dynamic_step[a_p] and is_dynamic_step[b_p]):
                    continue
            if all(
                (rc := step_to_region.get(c)) is not None
                and rc.is_vec_ew
                and rc.sym_name == g_sym
                and rc.vec_width == g_w
                for c in ext_cons
            ):
                fp16_dyn_steps.add(g_step)

        # Also store wide pure vec_ew outputs (e.g. z = X@W + b saved for backward
        # d_SiLU/d_GELU) in compact FP16 when all consumers are same-symbol/width
        # vec_ew regions, halving saved-activation VRAM and HBM traffic.
        for reg_p in node_regions:
            if (
                not reg_p.is_vec_ew
                or reg_p.vec_width < 64
                or (reg_p.vec_width % 4) != 0
            ):
                continue
            p_set = set(reg_p.steps)
            for s in sorted(reg_p.external_outputs):
                if (
                    s in output_step_set
                    or s in csr_hbm_keep
                    or s in internal_smem_only
                    or s in fp16_dyn_steps
                    or s in gemm_beta1_alias
                    or s in used_beta1_res
                    or plan.steps[s].node.spec.dtype != "float32"
                ):
                    continue
                ext_cons = all_consumers[s] - p_set
                if not ext_cons:
                    continue
                if all(
                    (rc := step_to_region.get(c)) is not None
                    and rc.is_vec_ew
                    and rc.sym_name == reg_p.sym_name
                    and rc.vec_width == reg_p.vec_width
                    for c in ext_cons
                ):
                    fp16_dyn_steps.add(s)

        # Extend compact FP16 saved-intermediate storage to cross-region SMEM
        # NodeLocal outputs (width >= 8) whose external consumers are all SMEM
        # NodeLocal regions (plus the fused FP16 MLP input X), halving cross-region
        # HBM bandwidth and keeping saved activations L2-resident on modern GPUs.
        for reg_p in node_regions:
            if reg_p.is_vec_ew:
                continue
            p_set = set(reg_p.steps)
            for s in sorted(reg_p.external_outputs):
                if (
                    s in output_step_set
                    or s in csr_hbm_keep
                    or s in internal_smem_only
                    or s in fp16_dyn_steps
                    or s in gemm_beta1_alias
                    or s in used_beta1_res
                    or plan.steps[s].node.spec.dtype != "float32"
                ):
                    continue
                s_prod = _sym_product(sym_shapes[s])
                if s_prod.sym != reg_p.sym_name or int(s_prod.factor) < 8:
                    continue
                ext_cons = all_consumers[s] - p_set
                if not ext_cons:
                    continue
                if mlp_match is not None and s == mlp_match.x_step:
                    if all(
                        c == mlp_match.anchor_step
                        or (
                            (rc := step_to_region.get(c)) is not None
                            and not rc.is_vec_ew
                            and rc.sym_name == reg_p.sym_name
                        )
                        for c in ext_cons
                    ):
                        fp16_dyn_steps.add(s)
                    continue
                if all(
                    (rc := step_to_region.get(c)) is not None
                    and not rc.is_vec_ew
                    and rc.sym_name == reg_p.sym_name
                    for c in ext_cons
                ):
                    fp16_dyn_steps.add(s)

        # 3e-iii. Universal FP16 dynamic storage across ALL non-scatter TensorIR
        #         producers/consumers (SMEM NodeLocal, vec_ew, step_gen, coop_red,
        #         rscatter, and FP16 cuBLAS GEMMs). Because every device reader
        #         decodes `fp16_dyn_steps` via `__half2float(__ldg(...))`, any
        #         dynamic float32 buffer fed into >=1 FP16 GEMM (or emitted by an
        #         FP16 GEMM, or wide E-axis intermediate >= 64) can be stored ONCE
        #         as compact 2-byte __half, eliminating standalone cast_f32_to_f16
        #         launches and halving HBM bandwidth on deep multi-block graphs.
        raw_f32_required: set[int] = (
            set(output_step_set)
            | set(csr_hbm_keep)
            | set(internal_smem_only)
            | set(gemm_beta1_alias)
            | set(used_beta1_res)
            | set(zero_add_alias)
            | set(zero_add_alias.values())
        )
        for rd_i, (rd_x, _, _, _) in row_dot_info.items():
            raw_f32_required.add(rd_i)
            raw_f32_required.add(rd_x)
        if mlp_match is not None:
            for ms in mlp_hbm_keep:
                if ms != mlp_match.x_step:
                    raw_f32_required.add(ms)
            if mlp_match.e_bias_step is not None:
                raw_f32_required.add(mlp_match.e_bias_step)
        fp16_gemm_outputs_elig: set[int] = set()
        fp16_gemm_inputs_elig: dict[int, set[int]] = {}
        for g_step in sorted(gemm_steps):
            st_g = plan.steps[g_step]
            kind_g = str(st_g.gemm)
            sw_g = kind_g.startswith("direct-swap-")
            fl_g = kind_g.removeprefix("direct-swap-").removeprefix("direct-")
            ta_g = fl_g[0] == "T"
            a_g, b_g = (
                (st_g.inputs[1], st_g.inputs[0])
                if sw_g
                else (st_g.inputs[0], st_g.inputs[1])
            )
            bd_g, _, _, _ = _gemm_sym_dims(plan, g_step, sym_shapes)
            if bd_g.is_static and bd_g.factor == 1:
                is_f16_g = (
                    not ta_g
                    and not is_dynamic_step[b_g]
                    and b_g in static_offsets
                    and is_dynamic_step[a_g]
                )
                if is_f16_g:
                    fp16_gemm_inputs_elig.setdefault(a_g, set()).add(g_step)
                    fp16_gemm_outputs_elig.add(g_step)
                else:
                    raw_f32_required.update((a_g, b_g, g_step))
            elif bd_g.is_static and bd_g.factor > 1:
                is_f16_g = (
                    not is_dynamic_step[b_g]
                    and b_g in static_offsets
                    and is_dynamic_step[a_g]
                )
                if is_f16_g:
                    fp16_gemm_inputs_elig.setdefault(a_g, set()).add(g_step)
                    fp16_gemm_outputs_elig.add(g_step)
                else:
                    raw_f32_required.update((a_g, b_g, g_step))
            else:
                is_f16_g = is_dynamic_step[a_g] and is_dynamic_step[b_g]
                if is_f16_g:
                    fp16_gemm_inputs_elig.setdefault(a_g, set()).add(g_step)
                    fp16_gemm_inputs_elig.setdefault(b_g, set()).add(g_step)
                    fp16_gemm_outputs_elig.add(g_step)
                else:
                    raw_f32_required.update((a_g, b_g, g_step))

        non_f16_producer_ops = frozenset(
            (
                "input",
                "constant",
                "runtime_indexed_scatter_add",
                "runtime_indexed_max",
                "runtime_cartesian_scatter_add",
                "runtime_segment_sum",
                "runtime_segment_broadcast",
                "cubic_spline_1d",
            )
        )
        sorted_gemms_3e = sorted(gemm_steps)
        prev_gemm_of_3e: dict[int, int] = {
            g_s: (sorted_gemms_3e[pos - 1] if pos > 0 else -1)
            for pos, g_s in enumerate(sorted_gemms_3e)
        }
        claimed_fused_regs_3e: set[int] = set()
        for s_cand in range(len(plan.steps)):
            st_c = plan.steps[s_cand]
            if (
                st_c.virtual
                or not is_dynamic_step[s_cand]
                or s_cand in raw_f32_required
                or s_cand in fp16_dyn_steps
                or s_cand in uniform_constants
                or s_cand in csr_absorbed
                or s_cand in mlp_absorbed
                or st_c.node.spec.dtype != "float32"
                or st_c.node.op in non_f16_producer_ops
            ):
                continue
            sp_c = _sym_product(sym_shapes[s_cand])
            if sp_c.sym is None:
                continue
            w_c = int(sp_c.factor)
            if w_c < 8:
                continue
            # Also exclude steps whose virtual inputs include a spline or scatter
            # (keep spline evaluations FP32 for exact smooth force derivatives).
            if any(
                plan.steps[d].node.op == "cubic_spline_1d"
                for d in _collect_virtual_deps(plan, s_cand)
            ):
                continue
            reg_c = step_to_region.get(s_cand)
            ext_cons_c = all_consumers[s_cand] - (
                set(reg_c.steps) if reg_c is not None else set()
            )
            if not ext_cons_c:
                continue
            # Never truncate scalar reductions or external outputs.
            if any(u < 0 for u in ext_cons_c):
                continue
            g_uses_c = fp16_gemm_inputs_elig.get(s_cand, set())
            # Keep single-consumer unbatched GEMM on zero-slot fused_fp16_reg_step
            # ONLY when Pass 6b will actually accept it (no intervening GEMM and
            # region not already claimed by another GEMM output); otherwise store
            # directly in fp16_dyn_steps to eliminate standalone cast_f32_to_f16_vec.
            if (
                reg_c is not None
                and len(g_uses_c) == 1
                and ext_cons_c == g_uses_c
                and next(iter(g_uses_c)) in unbatched_gemm_steps
                and prev_gemm_of_3e[next(iter(g_uses_c))] <= reg_c.steps[0]
                and reg_c.region_id not in claimed_fused_regs_3e
            ):
                claimed_fused_regs_3e.add(reg_c.region_id)
                continue
            is_gemm_in = bool(g_uses_c)
            is_gemm_out = (
                s_cand in fp16_gemm_outputs_elig and w_c >= 16 and (w_c % 4 == 0)
            )
            is_wide_edge_act = sp_c.sym == "E" and w_c >= 64
            if is_gemm_in or is_gemm_out or is_wide_edge_act:
                fp16_dyn_steps.add(s_cand)
                if g_uses_c:
                    fp16_dyn_gemms.update(g_uses_c)

    # 3f. Identify topology-invariant steps depending ONLY on `dst_type` (+ static weights),
    #     so they execute ONCE per neighbor rebuild (gqc_cuda_topo_eval) instead of every step!
    dst_type_step: int | None = None
    for inp_i in plan.inputs:
        if plan.steps[inp_i].node.attrs.get("name") == "dst_type":
            dst_type_step = inp_i
            break
    topo_invariant_steps: set[int] = set()
    if dst_type_step is not None:
        for i, st in enumerate(plan.steps):
            if (
                st.virtual
                or not is_dynamic_step[i]
                or st.node.op in ("input", "constant")
                or i in uniform_constants
                or i in csr_absorbed
                or i in gemm_steps
                or i in row_dot_info
                or i in step_to_region
                or i in output_step_set
            ):
                continue
            if st.node.op == "reduce" and not sym_shapes[i]:
                continue
            dyn_deps: set[int] = set()
            for d in (i, *_collect_virtual_deps(plan, i)):
                for ch in plan.steps[d].inputs:
                    if not plan.steps[ch].virtual and is_dynamic_step[ch]:
                        dyn_deps.add(ch)
            if dyn_deps and dyn_deps.issubset({dst_type_step, *topo_invariant_steps}):
                topo_invariant_steps.add(i)

    # 4. Assign dynamic_arena slots ONLY for materialized dynamic tensors that live in HBM.
    #    Extend lifetimes across fused NodeLocalRegions and CSR kernels and sort by
    #    first_step so first-fit lifetime packing never aliases a kernel's input/output.
    dyn_slot_id: dict[int, int] = {}
    dyn_slot_specs: list[tuple[int, int, int, int]] = []
    full_life = len(plan.steps)

    slot_first: dict[int, int] = {}
    slot_last: dict[int, int] = {}
    for i, step in enumerate(plan.steps):
        if (
            (step.virtual and i not in force_materialize_steps)
            or not is_dynamic_step[i]
            or i in uniform_constants
        ):
            continue
        if i in internal_smem_only or i in gemm_beta1_alias:
            continue
        if i in csr_absorbed and i not in csr_hbm_keep:
            continue
        if i in mlp_absorbed and i not in mlp_hbm_keep:
            continue
        if step.node.op == "input" or i in topo_invariant_steps:
            slot_first[i] = 0
            slot_last[i] = full_life
        else:
            slot_first[i] = i
            slot_last[i] = int(step.last_use)

    for reg in node_regions:
        r_first = reg.steps[0]
        r_last = reg.steps[-1]
        if reg.region_id in fused_dot_by_reg:
            d_step = fused_dot_by_reg[reg.region_id][0]
            if d_step in slot_first:
                slot_first[d_step] = min(slot_first[d_step], r_first)
        if reg.region_id in fused_dot_epilogue:
            ea_step, tot_step = fused_dot_epilogue[reg.region_id]
            if ea_step in slot_first:
                slot_first[ea_step] = min(slot_first[ea_step], r_first)
            if tot_step is not None and tot_step in slot_first:
                slot_first[tot_step] = min(slot_first[tot_step], r_first)
            for dd in (ea_step, *_collect_virtual_deps(plan, ea_step)):
                for ch in plan.steps[dd].inputs:
                    ch_eff = gemm_beta1_alias.get(ch, ch)
                    if ch_eff in slot_last:
                        slot_last[ch_eff] = max(slot_last[ch_eff], r_last)
        remat_set = set(reg.remat_steps)
        for s in (*reg.remat_steps, *reg.steps):
            if s not in remat_set and s in slot_first:
                slot_first[s] = min(slot_first[s], r_first)
            for d in (s, *_collect_virtual_deps(plan, s)):
                for ch in plan.steps[d].inputs:
                    ch_eff = zero_add_alias.get(ch, gemm_beta1_alias.get(ch, ch))
                    if ch_eff in slot_last:
                        slot_last[ch_eff] = max(slot_last[ch_eff], r_last)
    if csr_match is not None:
        bwd_in = plan.steps[csr_match.bwd_select_step].inputs[0]
        if bwd_in in slot_last:
            slot_last[bwd_in] = max(slot_last[bwd_in], csr_match.bwd_grad_output_step)
    if bss_inline_match is not None:
        bm0 = bss_inline_match.bss
        if bm0.dacc_step in slot_last:
            slot_last[bm0.dacc_step] = max(
                slot_last[bm0.dacc_step], bss_inline_match.edge_grad_step
            )
    else:
        for bm in bss_matches:
            for s_in in (
                bm.x_step,
                bm.b_step,
                bm.dst_idx_step,
                bm.dacc_step,
                bm.h_table_step,
                bm.h_idx_step,
            ):
                if s_in is not None and s_in in slot_last:
                    slot_last[s_in] = max(
                        slot_last[s_in], bm.fwd_scatter_step, bm.bwd_trigger_step
                    )
            for s_out in (bm.dx_step, bm.db_step, bm.dh_table_step):
                if s_out is not None and s_out in slot_first:
                    slot_first[s_out] = min(slot_first[s_out], bm.bwd_trigger_step)
    if mlp_match is not None:
        if mlp_match.x_step in slot_last:
            slot_last[mlp_match.x_step] = max(
                slot_last[mlp_match.x_step], mlp_match.anchor_step
            )
        if mlp_match.e_bias_step is not None and mlp_match.e_bias_step in slot_last:
            slot_last[mlp_match.e_bias_step] = max(
                slot_last[mlp_match.e_bias_step], mlp_match.anchor_step
            )
        if mlp_match.dx_step in slot_first:
            slot_first[mlp_match.dx_step] = min(
                slot_first[mlp_match.dx_step], mlp_match.first_step
            )
        if (
            mlp_match.atom_energy_step is not None
            and mlp_match.atom_energy_step in slot_first
        ):
            slot_first[mlp_match.atom_energy_step] = min(
                slot_first[mlp_match.atom_energy_step], mlp_match.first_step
            )

    for i in sorted(slot_first, key=lambda idx: (slot_first[idx], idx)):
        step = plan.steps[i]
        total = _sym_product(sym_shapes[i])
        assert total.sym is not None
        sid = sym_ids[total.sym]
        item_sz = 2 if i in fp16_dyn_steps else int(step.node.spec.itemsize)
        bytes_per_unit = int(total.factor * item_sz)
        dyn_slot_id[i] = len(dyn_slot_specs)
        dyn_slot_specs.append((sid, bytes_per_unit, slot_first[i], slot_last[i]))
    for g_step, res_s in gemm_beta1_alias.items():
        dyn_slot_id[g_step] = dyn_slot_id[res_s]
    for z_step, x_src in zero_add_alias.items():
        dyn_slot_id[z_step] = dyn_slot_id[x_src]

    # 5. Build static blob layout (matching cpu_resident_dynamic_emit.py byte-for-byte!).
    static_entries: list[dict[str, int]] = []
    weight_entries: list[dict[str, typing.Any]] = []
    blob_cursor = 0
    for step_idx, step in enumerate(plan.steps):
        node = step.node
        if (
            node.op == "constant"
            and node.spec.size
            and step_idx not in uniform_constants
        ):
            nbytes = int(node.spec.size * node.spec.itemsize)
            static_entries.append(
                {
                    "arena_offset": static_offsets[step_idx],
                    "blob_offset": blob_cursor,
                    "nbytes": nbytes,
                }
            )
            blob_cursor += nbytes
        table_vals = _index_table_values(node)
        if table_vals:
            nbytes = len(table_vals) * 8
            static_entries.append(
                {
                    "arena_offset": table_offsets[step_idx],
                    "blob_offset": blob_cursor,
                    "nbytes": nbytes,
                }
            )
            blob_cursor += nbytes

    public_slots: list[tuple[bool, int, int]] = []
    dynamic_inputs: dict[str, dict[str, typing.Any]] = {}
    outputs_meta: dict[str, dict[str, typing.Any]] = {}
    n_parameters = 0

    for step_idx in plan.inputs:
        node = plan.steps[step_idx].node
        name = node.attrs["name"]
        dtype = node.spec.dtype
        if name in static_names:
            count = int(node.spec.size)
            nbytes = int(count * node.spec.itemsize)
            use_fp16 = weight_storage_dtype == "float16" and dtype == "float32"
            blob_nbytes = count * 2 if use_fp16 else nbytes
            weight_entries.append(
                {
                    "name": name,
                    "shape": list(node.spec.shape),
                    "dtype": dtype,
                    "storage_dtype": "float16" if use_fp16 else dtype,
                    "arena_offset": static_offsets[step_idx],
                    "blob_offset": blob_cursor,
                    "blob_nbytes": blob_nbytes,
                    "nbytes": nbytes,
                    "elements": count,
                }
            )
            blob_cursor += blob_nbytes
            if dtype in ("float32", "float64"):
                n_parameters += count
        else:
            is_dyn = step_idx in dyn_slot_id
            slot_id = len(public_slots)
            if is_dyn:
                public_slots.append((True, dyn_slot_id[step_idx], 0))
            else:
                public_slots.append(
                    (
                        False,
                        static_offsets[step_idx],
                        int(node.spec.size * node.spec.itemsize),
                    )
                )
            dynamic_inputs[name] = {
                "slot": slot_id,
                "dtype": dtype,
                "is_dynamic": is_dyn,
                "step": step_idx,
            }

    for out_name, step_idx in plan.outputs:
        node = plan.steps[step_idx].node
        is_dyn = step_idx in dyn_slot_id
        slot_id = len(public_slots)
        if is_dyn:
            public_slots.append((True, dyn_slot_id[step_idx], 0))
        elif step_idx in static_offsets:
            public_slots.append(
                (
                    False,
                    static_offsets[step_idx],
                    int(node.spec.size * node.spec.itemsize),
                )
            )
        else:
            # Absorbed output (e.g. edge_grad written directly to forces/virial in csr_edge_bwd)
            public_slots.append((False, 0, 0))
        outputs_meta[out_name] = {
            "slot": slot_id,
            "dtype": node.spec.dtype,
            "is_dynamic": is_dyn,
            "step": step_idx,
        }

    # 6. Pre-plan FP16 static weight shadow buffers & per-symbol FP16 activation scratch.
    fp16_weight_map: dict[
        int, tuple[int, int]
    ] = {}  # static step_idx -> (fp16_byte_off, n_elems)
    fp16_weights_bytes = 0
    fp16_scratch_by_sym: dict[int, int] = {}  # sym_id -> max elems per sym unit
    fp16_scratch_static = 0
    fp16_scratch_pad = 0
    if use_fp16_gemm:
        for i in sorted(gemm_steps):
            st = plan.steps[i]
            kind = str(st.gemm)
            swapped = kind.startswith("direct-swap-")
            a_step, b_step = (
                (st.inputs[1], st.inputs[0])
                if swapped
                else (st.inputs[0], st.inputs[1])
            )
            b_dim, m_dim, n_dim, k_dim = _gemm_sym_dims(plan, i, sym_shapes)
            if swapped:
                # direct-swap-* swaps operands at launch so the dynamic axis is
                # M_g (cast into fp16_scratch) and the static weight is N_out.
                m_dim, n_dim = n_dim, m_dim
            if b_dim.is_static:
                elems_factor = int(b_dim.factor) * int(m_dim.factor) * int(k_dim.factor)
                if m_dim.sym is not None:
                    m_sid = sym_ids[m_dim.sym]
                    fp16_scratch_by_sym[m_sid] = max(
                        fp16_scratch_by_sym.get(m_sid, 0), elems_factor
                    )
                else:
                    fp16_scratch_static = max(fp16_scratch_static, elems_factor)
            else:
                assert b_dim.sym is not None
                b_sid = sym_ids[b_dim.sym]
                a_fac = int(b_dim.factor) * int(m_dim.factor) * int(k_dim.factor)
                b_fac = (
                    int(b_dim.factor) * int(k_dim.factor) * int(n_dim.factor)
                    if b_step in dyn_slot_id
                    else 0
                )
                fp16_scratch_by_sym[b_sid] = max(
                    fp16_scratch_by_sym.get(b_sid, 0), a_fac + b_fac
                )
                if b_fac > 0:
                    fp16_scratch_pad = max(fp16_scratch_pad, 128)
            for ch in st.inputs:
                if (
                    ch not in dyn_slot_id
                    and ch in static_offsets
                    and ch not in fp16_weight_map
                ):
                    elems = int(plan.steps[ch].node.spec.size)
                    off16 = aligned(fp16_weights_bytes)
                    fp16_weight_map[ch] = (off16, elems)
                    fp16_weights_bytes = off16 + elems * 2

    # 6b. Detect SymAxisLocal -> FP16 cuBLAS GEMM pairs (both vec_ew and SMEM regions!)
    #     where we can fuse FP16 conversion directly into the producer kernel and skip
    #     the separate cast_f32_to_f16_vec launch! When the GEMM is the ONLY consumer
    #     of `a_step`, skip the FP32 HBM write too.
    fused_fp16_reg_step: dict[
        int, tuple[int, bool]
    ] = {}  # reg_id -> (a_step, skip_fp32_store)
    fused_fp16_gemms: set[int] = set()
    if use_fp16_gemm:
        sorted_gemms = sorted(gemm_steps)
        for g_idx_pos, g_step in enumerate(sorted_gemms):
            st = plan.steps[g_step]
            kind = str(st.gemm)
            swapped = kind.startswith("direct-swap-")
            flags = kind.removeprefix("direct-swap-").removeprefix("direct-")
            trans_a = flags[0] == "T"
            a_step, b_step = (
                (st.inputs[1], st.inputs[0])
                if swapped
                else (st.inputs[0], st.inputs[1])
            )
            b_dim_f, _, _, _ = _gemm_sym_dims(plan, g_step, sym_shapes)
            if b_dim_f.is_static and b_dim_f.factor == 1:
                if trans_a or b_step not in fp16_weight_map:
                    continue
            elif b_dim_f.is_static and b_dim_f.factor > 1:
                if b_step not in fp16_weight_map:
                    continue
            else:
                if b_step not in dyn_slot_id:
                    continue
            if a_step not in dyn_slot_id or a_step in fp16_dyn_steps:
                continue
            reg = step_to_region.get(a_step)
            if reg is None or reg.region_id in fused_fp16_reg_step:
                continue
            prev_gemm = sorted_gemms[g_idx_pos - 1] if g_idx_pos > 0 else -1
            if prev_gemm > reg.steps[0]:
                continue
            skip_fp32 = all_consumers[a_step] == {g_step}
            fused_fp16_reg_step[reg.region_id] = (a_step, skip_fp32)
            fused_fp16_gemms.add(g_step)

    # 7. Emit kernels & dispatch sequence!
    kernel_defs: list[str] = []
    load_time_stmts: list[str] = []
    topo_eval_stmts: list[str] = []
    eval_stmts: list[str] = []
    eval_dag_ops: list[DagOp] = []
    eval_step_ranges: list[tuple[int, int]] = []

    def _add_eval(
        stmt: str,
        step_start: int,
        step_end: int,
        writes: typing.Iterable[typing.Any],
        reads: typing.Iterable[typing.Any],
        *,
        uses_cublas: bool = False,
        force_lane0: bool = False,
        cost: int = 1,
    ) -> None:
        op_id = len(eval_stmts)
        eval_stmts.append(stmt)
        eval_dag_ops.append(
            DagOp(
                op_id=op_id,
                writes=tuple(writes),
                reads=tuple(reads),
                uses_cublas=uses_cublas,
                cost=cost,
                force_lane0=force_lane0,
            )
        )
        eval_step_ranges.append((step_start, step_end))

    def _static_read_keys(roots: typing.Iterable[int]) -> set[typing.Any]:
        """Collect DAG resource keys for runtime-mutable static_arena reads."""
        out: set[typing.Any] = set()
        for r in roots:
            if not plan.steps[r].virtual and r in mutable_static_steps:
                out.add(("static", static_offsets[r]))
            for d in (r, *_collect_virtual_deps(plan, r)):
                for ch in plan.steps[d].inputs:
                    if not plan.steps[ch].virtual and ch in mutable_static_steps:
                        out.add(("static", static_offsets[ch]))
        return out

    def _region_rw_slots(
        reg: _NodeLocalRegion,
    ) -> tuple[tuple[typing.Any, ...], tuple[typing.Any, ...]]:
        w_slots: set[typing.Any] = set()
        r_slots: set[typing.Any] = set()
        all_s = (*reg.remat_steps, *reg.steps)
        all_set = set(all_s)
        zero_ins_r = reg_zero_inputs.get(reg.region_id, set())
        fused_fp16_r = fused_fp16_reg_step.get(reg.region_id)
        fp16_s_r = fused_fp16_r[0] if fused_fp16_r is not None else -1
        fp16_skip_r = fused_fp16_r[1] if fused_fp16_r is not None else False
        for s in reg.steps:
            if (
                s in reg.external_outputs
                and s in dyn_slot_id
                and not (s == fp16_s_r and fp16_skip_r)
            ):
                w_slots.add(dyn_slot_id[s])
        fd_r = fused_dot_by_reg.get(reg.region_id)
        fe_r = fused_dot_epilogue.get(reg.region_id)
        if fd_r is not None and fe_r is None and fd_r[0] in dyn_slot_id:
            w_slots.add(dyn_slot_id[fd_r[0]])
        if fe_r is not None:
            ea_s, tot_s = fe_r
            if ea_s in dyn_slot_id:
                w_slots.add(dyn_slot_id[ea_s])
            if tot_s is not None:
                w_slots.add(
                    dyn_slot_id[tot_s]
                    if tot_s in dyn_slot_id
                    else ("static", static_offsets[tot_s])
                )
            for dd in (ea_s, *_collect_virtual_deps(plan, ea_s)):
                for ch in plan.steps[dd].inputs:
                    if not plan.steps[ch].virtual and ch in dyn_slot_id:
                        r_slots.add(dyn_slot_id[ch])
                    elif not plan.steps[ch].virtual and ch in mutable_static_steps:
                        r_slots.add(("static", static_offsets[ch]))
        for s in all_s:
            for d in (s, *_collect_virtual_deps(plan, s)):
                for ch in plan.steps[d].inputs:
                    if ch in zero_ins_r:
                        continue
                    if (
                        not plan.steps[ch].virtual
                        and ch in dyn_slot_id
                        and ch not in reg.smem_offsets
                        and ch not in reg.smem_inlines
                        and (ch not in all_set or ch in reg.external_outputs)
                    ):
                        r_slots.add(dyn_slot_id[ch])
                    elif not plan.steps[ch].virtual and ch in mutable_static_steps:
                        r_slots.add(("static", static_offsets[ch]))
        return tuple(w_slots), tuple(r_slots)

    csr_fwd_launch = ""
    csr_bwd_launch = ""
    csr_spline_bytes = 0
    if csr_match is not None:
        (
            csr_code,
            csr_load_stmts,
            csr_fwd_launch,
            csr_bwd_launch,
            csr_spline_bytes,
        ) = emit_factorized_csr_edge_kernels(
            csr_match,
            prefix=prefix,
            spline_off=static_offsets[csr_match.spline_coeffs_step],
            scale_off=static_offsets[csr_match.scale_table_step],
            shift_off=static_offsets[csr_match.shift_table_step],
            mix_off=(
                static_offsets[csr_match.mix_table_step]
                if csr_match.mix_table_step is not None
                else None
            ),
            fwd_out_dyn_slot=dyn_slot_id[csr_match.fwd_scatter_step],
            bwd_in_dyn_slot=dyn_slot_id[
                plan.steps[csr_match.bwd_select_step].inputs[0]
            ],
            fp16_channels=use_fp16_gemm,
        )
        kernel_defs.append(csr_code)
        if csr_load_stmts:
            load_time_stmts.append(csr_load_stmts)

    bss_fwd_launch_by_step: dict[int, str] = {}
    bss_bwd_launch_by_step: dict[int, str] = {}
    if bss_inline_match is not None:
        bm0 = bss_inline_match.bss
        in_code, in_fwd, in_bwd = emit_bss_inline_edge_kernels(
            bss_inline_match,
            plan=plan,
            sym_shapes=sym_shapes,
            prefix=prefix,
            coeffs_static_off=static_offsets[bm0.coeffs_step],
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            fwd_out_dyn_slot=dyn_slot_id[bm0.fwd_scatter_step],
            bwd_in_dyn_slot=dyn_slot_id[bm0.dacc_step],
        )
        kernel_defs.append(in_code)
        bss_fwd_launch_by_step[bm0.fwd_scatter_step] = in_fwd
        bss_bwd_launch_by_step[bss_inline_match.edge_grad_step] = in_bwd
    else:
        for bm in bss_matches:
            h_tab_dyn = (
                dyn_slot_id[bm.h_table_step]
                if bm.h_table_step is not None and bm.h_table_step in dyn_slot_id
                else None
            )
            h_tab_stat = (
                static_offsets[bm.h_table_step]
                if bm.h_table_step is not None and bm.h_table_step not in dyn_slot_id
                else None
            )
            h_idx_dyn = (
                dyn_slot_id[bm.h_idx_step] if bm.h_idx_step is not None else None
            )
            kernel_defs.append(
                emit_bilinear_spline_scatter_kernels(
                    bm,
                    prefix=prefix,
                    coeffs_static_off=static_offsets[bm.coeffs_step],
                    h_table_static_off=h_tab_stat,
                )
            )
            bss_fwd_launch_by_step[bm.fwd_scatter_step] = (
                emit_bilinear_spline_scatter_fwd_call(
                    bm,
                    prefix=prefix,
                    sym_n_id=sym_ids["N"],
                    sym_e_id=sym_ids["E"],
                    x_dyn_slot=dyn_slot_id[bm.x_step],
                    b_dyn_slot=dyn_slot_id[bm.b_step],
                    dst_idx_dyn_slot=dyn_slot_id[bm.dst_idx_step],
                    acc_dyn_slot=dyn_slot_id[bm.fwd_scatter_step],
                    h_table_dyn_slot=h_tab_dyn,
                    h_table_static_off=h_tab_stat,
                    h_idx_dyn_slot=h_idx_dyn,
                )
            )
            bss_bwd_launch_by_step[bm.bwd_trigger_step] = (
                emit_bilinear_spline_scatter_bwd_call(
                    bm,
                    prefix=prefix,
                    sym_n_id=sym_ids["N"],
                    sym_e_id=sym_ids["E"],
                    dacc_dyn_slot=dyn_slot_id[bm.dacc_step],
                    x_dyn_slot=dyn_slot_id[bm.x_step],
                    b_dyn_slot=dyn_slot_id[bm.b_step],
                    dst_idx_dyn_slot=dyn_slot_id[bm.dst_idx_step],
                    h_table_dyn_slot=h_tab_dyn,
                    h_table_static_off=h_tab_stat,
                    h_idx_dyn_slot=h_idx_dyn,
                    dx_dyn_slot=(
                        dyn_slot_id[bm.dx_step] if bm.dx_step is not None else None
                    ),
                    db_dyn_slot=(
                        dyn_slot_id[bm.db_step] if bm.db_step is not None else None
                    ),
                    dh_table_dyn_slot=(
                        dyn_slot_id[bm.dh_table_step]
                        if bm.dh_table_step is not None
                        else None
                    ),
                )
            )

    mlp_create_setup = ""
    mlp_eval_launch = ""
    mlp_wt_bytes = 0
    mlp_scratch_bufs = 0
    mlp_scratch_width = 0
    if mlp_match is not None:
        if use_fp16_gemm:
            (
                mlp_code,
                mlp_create_setup,
                mlp_load_stmts,
                mlp_eval_launch,
                mlp_wt_bytes,
                mlp_scratch_bufs,
                mlp_scratch_width,
            ) = emit_fused_fp16_mlp_kernels(
                mlp_match,
                prefix=prefix,
                static_offsets=static_offsets,
                dyn_slot_id=dyn_slot_id,
                n_sym_id=sym_ids["N"],
                max_smem_per_block=max_smem_optin,
                x_is_fp16=(mlp_match.x_step in fp16_dyn_steps),
                fp16_acc=(gemm_precision == "fp16_fast"),
            )
        else:
            (
                mlp_code,
                mlp_create_setup,
                mlp_load_stmts,
                mlp_eval_launch,
                mlp_wt_bytes,
                mlp_scratch_bufs,
                mlp_scratch_width,
            ) = emit_fused_fp32_mlp_kernels(
                mlp_match,
                prefix=prefix,
                static_offsets=static_offsets,
                dyn_slot_id=dyn_slot_id,
                n_sym_id=sym_ids["N"],
                max_smem_per_block=max_smem_optin,
            )
        kernel_defs.append(mlp_code)
        if mlp_load_stmts:
            load_time_stmts.append(mlp_load_stmts)

    # Emit kernels for each NodeLocalRegion.
    region_emitted: set[int] = set()

    def _emit_region_kernel(reg: _NodeLocalRegion) -> tuple[str, str]:
        reg_sym = reg.sym_name
        reg_sid = sym_ids[reg_sym]
        fused_fp16_info = fused_fp16_reg_step.get(reg.region_id)
        fp16_step = fused_fp16_info[0] if fused_fp16_info is not None else -1
        fp16_skip_f32 = fused_fp16_info[1] if fused_fp16_info is not None else False
        fused_dot_info = fused_dot_by_reg.get(reg.region_id)
        fused_epi_info = fused_dot_epilogue.get(reg.region_id)
        zero_ins = reg_zero_inputs.get(reg.region_id, set())
        all_eval_steps = (*reg.remat_steps, *reg.steps)
        all_eval_set = set(all_eval_steps)

        # Collect external dynamic slots referenced by this region.
        ext_slots: set[int] = set()
        ext_in_steps: set[int] = set()
        for s in reg.steps:
            if (
                s in reg.external_outputs
                and s in dyn_slot_id
                and not (s == fp16_step and fp16_skip_f32)
            ):
                ext_slots.add(dyn_slot_id[s])
        if fused_dot_info is not None and fused_epi_info is None:
            ext_slots.add(dyn_slot_id[fused_dot_info[0]])
        if fused_epi_info is not None:
            ea_step_e, _ = fused_epi_info
            if ea_step_e in dyn_slot_id:
                ext_slots.add(dyn_slot_id[ea_step_e])
            for dd in (ea_step_e, *_collect_virtual_deps(plan, ea_step_e)):
                for ch in plan.steps[dd].inputs:
                    if not plan.steps[ch].virtual and ch in dyn_slot_id:
                        ext_slots.add(dyn_slot_id[ch])
        for s in all_eval_steps:
            for d in (s, *_collect_virtual_deps(plan, s)):
                for ch in plan.steps[d].inputs:
                    if ch in zero_ins:
                        continue
                    if (
                        not plan.steps[ch].virtual
                        and ch in dyn_slot_id
                        and ch not in reg.smem_offsets
                        and ch not in reg.smem_inlines
                        and (ch not in all_eval_set or ch in reg.external_outputs)
                    ):
                        ext_slots.add(dyn_slot_id[ch])
                        if ch not in all_eval_set:
                            ext_in_steps.add(ch)
        sorted_slots = sorted(ext_slots)
        slot_params = "".join(f", size_t dyn_off_{sl}" for sl in sorted_slots)
        slot_args = "".join(f", ctx->dyn_offsets[{sl}]" for sl in sorted_slots)
        if fused_fp16_info is not None:
            slot_params += ", __half* __restrict__ fp16_out"
            slot_args += ", reinterpret_cast<__half*>(ctx->dynamic_arena + ctx->fp16_scratch_offset)"
        if fused_epi_info is not None and fused_epi_info[1] is not None:
            tot_step_e = fused_epi_info[1]
            tot_ty = _ctype(plan.steps[tot_step_e].node.spec.dtype)
            slot_params += f", {tot_ty}* __restrict__ out_scalar"
            tot_ptr_expr = (
                f"reinterpret_cast<{tot_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[tot_step_e]}])"
                if tot_step_e in dyn_slot_id
                else f"reinterpret_cast<{tot_ty}*>(ctx->static_arena + {static_offsets[tot_step_e]}ULL)"
            )
            slot_args += ", out_s"
        else:
            tot_ty = ""
            tot_ptr_expr = ""
        sym_params = "".join(f", int64_t sym{k}" for k in range(len(sym_order)))
        sym_args = "".join(f", ctx->sym_extents[{k}]" for k in range(len(sym_order)))
        kname = f"{prefix}nodelocal_r{reg.region_id}"

        def _vec_in4_load(ch: int, indent: str) -> str:
            sl = dyn_slot_id[ch]
            if ch in fp16_dyn_steps:
                return (
                    f"{indent}const uint2 raw16_s{ch} = reinterpret_cast<const uint2*>(dyn_arena + dyn_off_{sl})[idx4]; "
                    f"const float2 f16lo_s{ch} = __half22float2(*reinterpret_cast<const __half2*>(&raw16_s{ch}.x)); "
                    f"const float2 f16hi_s{ch} = __half22float2(*reinterpret_cast<const __half2*>(&raw16_s{ch}.y)); "
                    f"const float4 in4_s{ch} = make_float4(f16lo_s{ch}.x, f16lo_s{ch}.y, f16hi_s{ch}.x, f16hi_s{ch}.y);"
                )
            return f"{indent}const float4 in4_s{ch} = reinterpret_cast<const float4*>(dyn_arena + dyn_off_{sl})[idx4];"

        def _vec_out_stores(indent: str) -> tuple[list[str], list[str]]:
            decls: list[str] = []
            stores: list[str] = []
            for s in reg.steps:
                if s in reg.external_outputs and s in dyn_slot_id:
                    sl = dyn_slot_id[s]
                    decls.append(
                        f"{indent}float out_f4_{sl}_0, out_f4_{sl}_1, out_f4_{sl}_2, out_f4_{sl}_3;"
                    )
                    if s in fp16_dyn_steps:
                        stores.append(
                            f"{indent}{{ __half2 h0 = __float22half2_rn(make_float2(out_f4_{sl}_0, out_f4_{sl}_1)); "
                            f"__half2 h1 = __float22half2_rn(make_float2(out_f4_{sl}_2, out_f4_{sl}_3)); "
                            f"uint2 u; u.x = *reinterpret_cast<const uint32_t*>(&h0); u.y = *reinterpret_cast<const uint32_t*>(&h1); "
                            f"reinterpret_cast<uint2*>(dyn_arena + dyn_off_{sl})[idx4] = u; }}"
                        )
                    else:
                        if not (s == fp16_step and fp16_skip_f32):
                            stores.append(
                                f"{indent}reinterpret_cast<float4*>(dyn_arena + dyn_off_{sl})[idx4] = make_float4(out_f4_{sl}_0, out_f4_{sl}_1, out_f4_{sl}_2, out_f4_{sl}_3);"
                            )
                        if s == fp16_step:
                            stores.append(
                                f"{indent}{{ __half2 h0 = __float22half2_rn(make_float2(out_f4_{sl}_0, out_f4_{sl}_1)); "
                                f"__half2 h1 = __float22half2_rn(make_float2(out_f4_{sl}_2, out_f4_{sl}_3)); "
                                f"uint2 u; u.x = *reinterpret_cast<const uint32_t*>(&h0); u.y = *reinterpret_cast<const uint32_t*>(&h1); "
                                f"reinterpret_cast<uint2*>(fp16_out)[idx4] = u; }}"
                            )
            return decls, stores

        if reg.is_vec_ew and fused_dot_info is not None:
            # 1-warp-per-atom (32 threads/atom, 8 atoms/blk = 256 threads) coalesced float4
            # vec_ew + trailing row dot-product + fused backward + optional scalar epilogue/reduce!
            d_step, x_step, w_step, alpha_f = fused_dot_info
            w = reg.vec_width
            w_off = static_offsets[w_step]
            in4_steps = sorted(
                ch
                for ch in ext_in_steps
                if plan.steps[ch].node.spec.dtype == "float32"
                and _sym_product(sym_shapes[ch]) == SymDim(reg_sym, w)
            )
            in4_loads = [_vec_in4_load(ch, "      ") for ch in in4_steps]
            comps = ("x", "y", "z", "w")
            lanes_body: list[str] = []
            for lane_k in range(4):
                lvars: dict[int, str] = {
                    ch: f"in4_s{ch}.{comps[lane_k]}" for ch in in4_steps
                }
                for zs in zero_ins:
                    lvars[zs] = "0.0f"
                lane_tmp = [0]
                lanes_body.append(f"      {{ // float4 lane {lane_k}")
                lanes_body.append(f"        const int loc = base_c + {lane_k};")
                for s in all_eval_steps:
                    pre, val = _emit_step_compute_stmt(
                        s,
                        "loc",
                        plan=plan,
                        sym_shapes=sym_shapes,
                        sym_ids=sym_ids,
                        uniform_constants=uniform_constants,
                        static_offsets=static_offsets,
                        table_offsets=table_offsets,
                        mutable_static_steps=mutable_static_steps,
                        dyn_slot_id=dyn_slot_id,
                        smem_offsets=None,
                        node_var="node_i",
                        node_sym=reg_sym,
                        local_vars=lvars,
                        node_invariant_widths=node_invariant_widths,
                        fp16_dyn_steps=frozenset(fp16_dyn_steps),
                        tmp_counter=lane_tmp,
                    )
                    for pl in pre:
                        lanes_body.append(f"        {pl}")
                    vname = f"reg_s{s}_{lane_k}"
                    lanes_body.append(f"        const float {vname} = {val};")
                    lvars[s] = vname
                    if s == x_step:
                        lanes_body.append(
                            f"        dot_acc = fmaf({vname}, w4.{comps[lane_k]}, dot_acc);"
                        )
                    if s in reg.external_outputs and s in dyn_slot_id:
                        sl = dyn_slot_id[s]
                        lanes_body.append(f"        out_f4_{sl}_{lane_k} = {vname};")
                lanes_body.append("      }")
            out_decls, out_stores = _vec_out_stores("      ")
            scale_expr = "dot_acc" if alpha_f == 1.0 else f"(dot_acc * {alpha_f:.9e}f)"
            if fused_epi_info is not None:
                ea_step_e, tot_step_e = fused_epi_info
                ea_ty = _ctype(plan.steps[ea_step_e].node.spec.dtype)
                pre_ea, val_ea = _emit_step_compute_stmt(
                    ea_step_e,
                    "node_i",
                    plan=plan,
                    sym_shapes=sym_shapes,
                    sym_ids=sym_ids,
                    uniform_constants=uniform_constants,
                    static_offsets=static_offsets,
                    table_offsets=table_offsets,
                    mutable_static_steps=mutable_static_steps,
                    dyn_slot_id=dyn_slot_id,
                    smem_offsets=None,
                    node_var=None,
                    node_sym=None,
                    local_vars={d_step: "dot_val"},
                    node_invariant_widths=node_invariant_widths,
                    fp16_dyn_steps=frozenset(fp16_dyn_steps),
                    tmp_counter=[0],
                )
                ea_pre_str = "\n      ".join(pre_ea)
                ea_store_str = (
                    f"reinterpret_cast<{ea_ty}*>(dyn_arena + dyn_off_{dyn_slot_id[ea_step_e]})[node_i] = ea_val;"
                    if ea_step_e in dyn_slot_id
                    else ""
                )
                if tot_step_e is not None:
                    sm_decl = "  __shared__ double sm_e[8];\n"
                    lane0_body = f"""    if (lane == 0) {{
      const float dot_val = {scale_expr};
      {ea_pre_str}
      const {ea_ty} ea_val = {val_ea};
      {ea_store_str}
      sm_e[warp_in_blk] = static_cast<double>(ea_val);
    }}"""
                    else_inactive = (
                        "  } else if (lane == 0) {\n    sm_e[warp_in_blk] = 0.0;\n  }"
                    )
                    block_reduce_tail = f"""  __syncthreads();
  if (threadIdx.x < 8) {{
    double v = sm_e[threadIdx.x];
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffu, v, off);
    if (threadIdx.x == 0) atomicAdd(out_scalar, static_cast<{tot_ty}>(v));
  }}"""
                    pre_launch = f"    {tot_ty}* out_s = {tot_ptr_expr};\n    cudaMemsetAsync(out_s, 0, sizeof({tot_ty}), stream);\n"
                else:
                    sm_decl = ""
                    lane0_body = f"""    if (lane == 0) {{
      const float dot_val = {scale_expr};
      {ea_pre_str}
      const {ea_ty} ea_val = {val_ea};
      {ea_store_str}
    }}"""
                    else_inactive = "  }"
                    block_reduce_tail = ""
                    pre_launch = ""
            else:
                d_sl = dyn_slot_id[d_step]
                sm_decl = ""
                lane0_body = f"    if (lane == 0) {{\n      reinterpret_cast<float*>(dyn_arena + dyn_off_{d_sl})[node_i] = {scale_expr};\n    }}"
                else_inactive = "  }"
                block_reduce_tail = ""
                pre_launch = ""

            ksrc = f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{slot_params}{sym_params}) {{
{sm_decl}  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t node_i = static_cast<int64_t>(blockIdx.x) * 8LL + warp_in_blk;
  if (node_i < n_nodes) {{
    const float4* __restrict__ w4_ptr = reinterpret_cast<const float4*>(static_arena + {w_off}ULL);
    float dot_acc = 0.0f;
    for (int c4 = lane; c4 < {w // 4}; c4 += 32) {{
      const int64_t idx4 = node_i * ({w // 4}LL) + c4;
      const int base_c = c4 * 4;
      const float4 w4 = __ldg(w4_ptr + c4);
{chr(10).join(in4_loads)}
{chr(10).join(out_decls)}
{chr(10).join(lanes_body)}
{chr(10).join(out_stores)}
    }}
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot_acc += __shfl_down_sync(0xffffffffu, dot_acc, off);
{lane0_body}
{else_inactive}
{block_reduce_tail}
}}
"""
            launch = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
{pre_launch}    if (n_nodes > 0) {{
      const int blocks = static_cast<int>((n_nodes + 7LL) / 8LL);
      {kname}<<<blocks, 256, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena{slot_args}{sym_args});
    }}
  }}"""
            return ksrc, launch

        if reg.is_vec_ew:
            # 128-bit float4 register-fused elementwise kernel with vectorized float4/half2
            # loads, optional register rematerialization, and optional fused FP16 output!
            w = reg.vec_width
            in4_steps = sorted(
                ch
                for ch in ext_in_steps
                if plan.steps[ch].node.spec.dtype == "float32"
                and _sym_product(sym_shapes[ch]) == SymDim(reg_sym, w)
            )
            in4_loads = [_vec_in4_load(ch, "  ") for ch in in4_steps]
            comps = ("x", "y", "z", "w")
            lanes_body = []
            for lane_k in range(4):
                lvars = {ch: f"in4_s{ch}.{comps[lane_k]}" for ch in in4_steps}
                for zs in zero_ins:
                    lvars[zs] = "0.0f"
                lane_tmp = [0]
                lanes_body.append(f"  {{ // float4 lane {lane_k}")
                lanes_body.append(f"    const int loc = base_c + {lane_k};")
                for s in all_eval_steps:
                    pre, val = _emit_step_compute_stmt(
                        s,
                        "loc",
                        plan=plan,
                        sym_shapes=sym_shapes,
                        sym_ids=sym_ids,
                        uniform_constants=uniform_constants,
                        static_offsets=static_offsets,
                        table_offsets=table_offsets,
                        mutable_static_steps=mutable_static_steps,
                        dyn_slot_id=dyn_slot_id,
                        smem_offsets=None,
                        node_var="node_i",
                        node_sym=reg_sym,
                        local_vars=lvars,
                        node_invariant_widths=node_invariant_widths,
                        fp16_dyn_steps=frozenset(fp16_dyn_steps),
                        tmp_counter=lane_tmp,
                    )
                    for pl in pre:
                        lanes_body.append(f"    {pl}")
                    vname = f"reg_s{s}_{lane_k}"
                    lanes_body.append(f"    const float {vname} = {val};")
                    lvars[s] = vname
                    if s in reg.external_outputs and s in dyn_slot_id:
                        sl = dyn_slot_id[s]
                        lanes_body.append(f"    out_f4_{sl}_{lane_k} = {vname};")
                lanes_body.append("  }")
            out_decls, out_stores = _vec_out_stores("  ")
            ksrc = f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{slot_params}{sym_params}) {{
  const int64_t idx4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total4 = n_nodes * ({w // 4}LL);
  if (idx4 >= total4) return;
  const int64_t node_i = idx4 / ({w // 4}LL);
  const int base_c = static_cast<int>(idx4 % ({w // 4}LL)) * 4;
{chr(10).join(in4_loads)}
{chr(10).join(out_decls)}
{chr(10).join(lanes_body)}
{chr(10).join(out_stores)}
}}
"""
            launch = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
    if (n_nodes > 0) {{
      const int64_t total4 = n_nodes * {w // 4}LL;
      const int blocks = static_cast<int>((total4 + 255LL) / 256LL);
      {kname}<<<blocks, 256, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena{slot_args}{sym_args});
    }}
  }}"""
            return ksrc, launch

        # Warp-cooperative SMEM kernel with single-pointer dyn_offs table, zero-SMEM
        # transpose/scatter_add inlining, warp-parallel scalar reduce, and NodeWidth=8/16/32.
        use_offs_ptr = len(sorted_slots) >= 6
        smem_slot_params = (
            ", const size_t* __restrict__ dyn_offs" if use_offs_ptr else slot_params
        )
        smem_slot_args = ", ctx->d_dyn_offsets" if use_offs_ptr else slot_args
        if use_offs_ptr and fused_fp16_info is not None:
            smem_slot_params += ", __half* __restrict__ fp16_out"
            smem_slot_args += ", reinterpret_cast<__half*>(ctx->dynamic_arena + ctx->fp16_scratch_offset)"

        # Hoist dyn_offs[] into uniform registers ONCE at kernel entry instead of
        # re-reading __ldg(dyn_offs + sl) inside every inner loop!
        hoisted_offs = (
            "".join(
                f"  const size_t dyn_off_{sl} = __ldg(dyn_offs + {sl});\n"
                for sl in sorted_slots
            )
            if use_offs_ptr
            else ""
        )
        eff_use_offs_ptr = False
        active_eval_steps = [
            s
            for s in all_eval_steps
            if s not in reg.smem_aliases and s not in reg.smem_inlines
        ]

        # 1-thread-per-row (kNodeW=1) register-resident fast path for scalar-dominated
        # regions (e.g., E-axis radial/bond-order/spherical-harmonic chains where
        # kNodeW=8/32 leaves 87%-97% of lanes idle on width-1 steps and pays __syncwarp).
        # Pack live intermediates with 1-float alignment (zero 4-float padding) and require
        # every sm_node-resident tensor to have inner<=16 so NVCC unrolls and promotes
        # sm_node[] completely into scalar registers with 0 shared memory and 0 barriers!
        if (
            active_eval_steps
            and not reg.remat_steps
            and reg.region_id not in fused_dot_epilogue
        ):
            s_offs, s_floats, s_aliases, s_inlines = _pack_smem_intervals(
                list(reg.steps), plan, sym_shapes, reg.external_outputs, align=1
            )
            s_active = [
                s for s in reg.steps if s not in s_aliases and s not in s_inlines
            ]
            s_widths = [int(_sym_product(sym_shapes[s]).factor) for s in s_active]
            s_max_w = max(s_widths, default=0)
            s_narrow_cnt = sum(1 for w in s_widths if w <= 4)
            s_stored_max_w = max(
                (
                    int(_sym_product(sym_shapes[s]).factor)
                    for s in s_active
                    if s in s_offs
                ),
                default=0,
            )
            use_scalar_row = s_stored_max_w <= 16 and (
                (s_max_w <= 8 and s_floats <= 48)
                or (
                    reg_sym == "E"
                    and s_floats <= 200
                    and s_narrow_cnt * 2 >= len(s_active)
                    and s_max_w <= 200
                )
            )
            if use_scalar_row:
                blk_thr = 256 if s_floats <= 32 else 128
                s_body: list[str] = []
                for s in s_active:
                    inner = int(_sym_product(sym_shapes[s]).factor)
                    pre, val = _emit_step_compute_stmt(
                        s,
                        "j",
                        plan=plan,
                        sym_shapes=sym_shapes,
                        sym_ids=sym_ids,
                        uniform_constants=uniform_constants,
                        static_offsets=static_offsets,
                        table_offsets=table_offsets,
                        mutable_static_steps=mutable_static_steps,
                        dyn_slot_id=dyn_slot_id,
                        smem_offsets=s_offs,
                        node_var="node_i",
                        node_sym=reg_sym,
                        node_invariant_widths=node_invariant_widths,
                        use_dyn_offs_ptr=eff_use_offs_ptr,
                        smem_inlines=s_inlines,
                        fp16_dyn_steps=frozenset(fp16_dyn_steps),
                    )
                    stores: list[str] = []
                    if s in s_offs:
                        stores.append(f"sm_node[{s_offs[s]} + j] = val_s;")
                    if s in reg.external_outputs and s in dyn_slot_id:
                        sl = dyn_slot_id[s]
                        off_e = f"dyn_off_{sl}"
                        if not (s == fp16_step and fp16_skip_f32):
                            if s in fp16_dyn_steps:
                                stores.append(
                                    f"reinterpret_cast<__half*>(dyn_arena + {off_e})[static_cast<size_t>(node_i) * {inner}ULL + j] = __float2half_rn(val_s);"
                                )
                            else:
                                stores.append(
                                    f"reinterpret_cast<float*>(dyn_arena + {off_e})[static_cast<size_t>(node_i) * {inner}ULL + j] = val_s;"
                                )
                        if s == fp16_step:
                            stores.append(
                                f"fp16_out[static_cast<size_t>(node_i) * {inner}ULL + j] = __float2half_rn(val_s);"
                            )
                    inner_block = "\n    ".join(
                        [*pre, f"const float val_s = {val};", *stores]
                    )
                    if inner == 1:
                        s_body.append(
                            f"  {{\n"
                            f"    const unsigned int j = 0u;\n"
                            f"    {inner_block}\n"
                            f"  }}"
                        )
                    elif inner <= 16:
                        s_body.append(
                            f"#pragma unroll\n"
                            f"  for (unsigned int j = 0u; j < {inner}u; ++j) {{\n"
                            f"    {inner_block}\n"
                            f"  }}"
                        )
                    else:
                        s_body.append(
                            f"  for (unsigned int j = 0u; j < {inner}u; ++j) {{\n"
                            f"    {inner_block}\n"
                            f"  }}"
                        )
                local_sm_decl = (
                    f"  float sm_node[{s_floats}];\n" if s_floats > 0 else ""
                )
                ksrc = f"""
__global__ void __launch_bounds__({blk_thr}) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{smem_slot_params}{sym_params}) {{
  const int64_t node_i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (node_i >= n_nodes) return;
{hoisted_offs}{local_sm_decl}{chr(10).join(s_body)}
}}
"""
                launch = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
    if (n_nodes > 0) {{
      const int blocks = static_cast<int>((n_nodes + {blk_thr - 1}LL) / {blk_thr}LL);
      {kname}<<<blocks, {blk_thr}, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena{smem_slot_args}{sym_args});
    }}
  }}"""
                return ksrc, launch

        # Derive per-block SMEM occupancy thresholds from the shared DFT CudaTargetInfo.
        # Prefer full 32-thread warp-per-atom (kNodeW=32) when wide steps (>=16) dominate
        # the region's work, otherwise fall back to kNodeW=8 (16 rows/block) so narrow
        # steps do not waste 75%+ of warp lanes.
        max_static_smem = min(
            48128, int(getattr(plan.target, "shared_memory_per_block", 49152))
        )
        target_smem_blk = min(40960, max_static_smem)
        smem_f = max(4, reg.smem_floats)
        step_ws = [int(_sym_product(sym_shapes[s]).factor) for s in active_eval_steps]
        max_inner = max(step_ws, default=0)
        wide_work = sum(w for w in step_ws if w >= 16)
        narrow_work = sum(w for w in step_ws if w < 16)
        prefer_w32 = max_inner >= 32 and (max_inner >= 64 or wide_work >= narrow_work)
        if prefer_w32:
            node_w = 32
            if smem_f * 8 * 4 <= target_smem_blk:
                nodes_per_blk = 8
            elif smem_f * 4 * 4 <= max_static_smem:
                nodes_per_blk = 4
            else:
                nodes_per_blk = 2
        elif smem_f * 16 * 4 <= min(32768, max_static_smem):
            node_w = 8
            nodes_per_blk = 16
        elif smem_f * 8 * 4 <= min(32768, max_static_smem):
            node_w = 16
            nodes_per_blk = 8
        else:
            node_w = 32
            nodes_per_blk = 4
        threads_per_blk = nodes_per_blk * node_w
        body_lines: list[str] = []

        # Exact SMEM-interval data-hazard analysis (RAW / WAR / WAW): emit
        # __syncwarp(node_mask) ONLY before a step that actually depends on or
        # aliases an SMEM slot touched since the last barrier, slashing redundant
        # intra-warp barriers across independent steps by ~50%.
        def _smem_interval_of(step_i: int) -> tuple[int, int]:
            off_i = reg.smem_offsets[step_i]
            sz_i = (int(_sym_product(sym_shapes[step_i]).factor) + 3) & ~3
            return (off_i, off_i + sz_i)

        def _collect_smem_reads(step_i: int) -> list[tuple[int, int]]:
            out_iv: list[tuple[int, int]] = []
            seen_r: set[int] = set()
            stack_r: list[int] = [step_i]
            while stack_r:
                cur_r = stack_r.pop()
                if cur_r in seen_r:
                    continue
                seen_r.add(cur_r)
                for ch_r in plan.steps[cur_r].inputs:
                    if (
                        plan.steps[ch_r].virtual
                        or ch_r in reg.smem_inlines
                        or ch_r in reg.smem_aliases
                    ):
                        stack_r.append(ch_r)
                    elif ch_r in reg.smem_offsets:
                        out_iv.append(_smem_interval_of(ch_r))
            return out_iv

        def _intervals_overlap(
            a_list: list[tuple[int, int]], b_list: list[tuple[int, int]]
        ) -> bool:
            for a0, a1 in a_list:
                for b0, b1 in b_list:
                    if a0 < b1 and b0 < a1:
                        return True
            return False

        dirty_writes: list[tuple[int, int]] = []
        dirty_reads: list[tuple[int, int]] = []
        for s_idx, s in enumerate(active_eval_steps):
            inner = int(_sym_product(sym_shapes[s]).factor)
            st_s = plan.steps[s]
            step_reads = _collect_smem_reads(s)
            step_writes = [_smem_interval_of(s)] if s in reg.smem_offsets else []
            need_pre_sync = (
                _intervals_overlap(step_reads, dirty_writes)
                or _intervals_overlap(step_writes, dirty_reads)
                or _intervals_overlap(step_writes, dirty_writes)
            )
            if need_pre_sync:
                body_lines.append("  __syncwarp(node_mask);")
                dirty_writes.clear()
                dirty_reads.clear()
            dirty_reads.extend(step_reads)
            dirty_writes.extend(step_writes)
            # Trailing __syncwarp is replaced by exact pre-step hazard barriers above.
            need_sync = False
            # Warp-parallel reduction for inner == 1 reductions (avoids serial lane-0 loop!).
            if inner == 1 and st_s.node.op == "reduce":
                child = st_s.inputs[0]
                src_s = sym_shapes[child]
                _, eff_src = _local_eff_shape(src_s, reg_sym)
                red_axes = tuple(st_s.node.attrs["axes"])
                red_shape = tuple(eff_src[ax] for ax in red_axes)
                red_dim = _sym_product(red_shape)
                if red_dim.is_static and red_dim.factor >= 8:
                    red_end = int(red_dim.factor)
                    red_coords = [
                        _cuda_sym_coord("red_r", red_shape, ax, sym_ids, use_i32=True)
                        for ax in range(len(red_shape))
                    ]
                    src_c: list[str] = []
                    r_pos = 0
                    red_set = set(red_axes)
                    for ax in range(len(eff_src)):
                        if ax in red_set:
                            src_c.append(red_coords[r_pos])
                            r_pos += 1
                        else:
                            src_c.append("0")
                    sub_pre: list[str] = []
                    contrib = _emit_device_read_expr(
                        child,
                        _cuda_sym_flat(src_c, eff_src, sym_ids, use_i32=True),
                        plan=plan,
                        sym_shapes=sym_shapes,
                        sym_ids=sym_ids,
                        uniform_constants=uniform_constants,
                        static_offsets=static_offsets,
                        table_offsets=table_offsets,
                        mutable_static_steps=mutable_static_steps,
                        dyn_slot_id=dyn_slot_id,
                        smem_offsets=reg.smem_offsets,
                        node_var="node_i",
                        node_sym=reg_sym,
                        node_invariant_widths=node_invariant_widths,
                        use_dyn_offs_ptr=eff_use_offs_ptr,
                        smem_inlines=reg.smem_inlines,
                        fp16_dyn_steps=frozenset(fp16_dyn_steps),
                        tmp_counter=[0],
                        preamble=sub_pre,
                    )
                    stores_r: list[str] = []
                    if s in reg.smem_offsets:
                        stores_r.append(f"sm_node[{reg.smem_offsets[s]}] = val_s;")
                    if s in reg.external_outputs and s in dyn_slot_id:
                        sl = dyn_slot_id[s]
                        off_e = f"dyn_off_{sl}"
                        if s in fp16_dyn_steps:
                            stores_r.append(
                                f"reinterpret_cast<__half*>(dyn_arena + {off_e})[static_cast<size_t>(node_i)] = __float2half_rn(val_s);"
                            )
                        else:
                            stores_r.append(
                                f"reinterpret_cast<float*>(dyn_arena + {off_e})[static_cast<size_t>(node_i)] = val_s;"
                            )
                    loop_body = "\n      ".join([*sub_pre, f"red_acc += {contrib};"])
                    body_lines.append(
                        f"  {{\n"
                        f"    float red_acc = 0.0f;\n"
                        f"    for (int red_r = l_lane; red_r < {red_end}; red_r += kNodeW) {{\n"
                        f"      {loop_body}\n"
                        f"    }}\n"
                        f"#pragma unroll\n"
                        f"    for (int off = kNodeW / 2; off >= 1; off >>= 1) red_acc += __shfl_down_sync(node_mask, red_acc, off, kNodeW);\n"
                        f"    if (l_lane == 0) {{\n"
                        f"      const float val_s = red_acc;\n"
                        f"      {' '.join(stores_r)}\n"
                        f"    }}\n"
                        f"  }}"
                    )
                    continue

            # Compile-time sparse static matrix contraction: when a 2-operand float32
            # NodeLocal einsum contracts against a known static constant tensor with
            # >= 55% exact zeros (e.g. Clebsch-Gordan / Wigner-3j coupling matrices in
            # equivariant MLIPs), emit a compact constexpr CSR loop over non-zero entries
            # only (zero HBM __ldg weight reads, zero wasted zero-multiplies, bit-exact).
            if (
                st_s.node.op == "einsum"
                and st_s.node.spec.dtype == "float32"
                and _accumulation_dtype(plan, s) == "float32"
                and len(st_s.inputs) == 2
                and static_const_values
            ):
                a_sp = st_s.node.attrs
                sh_sp = sym_shapes[s]
                _, eff_sp = _local_eff_shape(sh_sp, reg_sym)
                dom_sp: dict[int, SymDim] = {}
                for ch_sp, lbls_sp in zip(st_s.inputs, a_sp["labels"], strict=True):
                    _, eff_c_sp = _local_eff_shape(sym_shapes[ch_sp], reg_sym)
                    for lbl_sp, dim_sp in zip(lbls_sp, eff_c_sp, strict=True):
                        dom_sp[lbl_sp] = dim_sp
                out_lbls_sp = tuple(a_sp["output"])
                red_lbls_sp = sorted(lbl for lbl in dom_sp if lbl not in out_lbls_sp)
                red_shape_sp = tuple(dom_sp[lbl] for lbl in red_lbls_sp)
                red_dim_sp = _sym_product(red_shape_sp)
                if (
                    red_dim_sp.is_static
                    and red_dim_sp.factor >= 3
                    and all(d.is_static for d in eff_sp)
                ):
                    red_end_sp = int(red_dim_sp.factor)
                    sparse_emitted = False
                    for w_pos in (0, 1):
                        ch_w = st_s.inputs[w_pos]
                        ch_x = st_s.inputs[1 - w_pos]
                        if (
                            ch_w not in static_const_values
                            or ch_w in dyn_slot_id
                            or ch_x in static_const_values
                        ):
                            continue
                        w_arr = static_const_values[ch_w]
                        w_lbls = tuple(a_sp["labels"][w_pos])
                        x_lbls = tuple(a_sp["labels"][1 - w_pos])
                        if len(w_lbls) != w_arr.ndim:
                            continue
                        if not set(red_lbls_sp).issubset(set(w_lbls)):
                            continue
                        nnz_w = int(np.count_nonzero(w_arr != 0.0))
                        if nnz_w > int(0.45 * w_arr.size):
                            continue
                        w_out_lbls = tuple(
                            lbl for lbl in out_lbls_sp if lbl in set(w_lbls)
                        )
                        w_out_shape = tuple(
                            int(dom_sp[lbl].factor) for lbl in w_out_lbls
                        )
                        n_w_out = math.prod(w_out_shape) if w_out_shape else 1
                        if n_w_out > 256 or nnz_w > 1024:
                            continue
                        # Build exact compact CSR: for each w_out_flat -> [(ein_r, coeff*w_val), ...]
                        c_num, c_den = a_sp["coefficient"]
                        c_scale = float(c_num) / float(c_den)
                        red_dims_int = tuple(int(d.factor) for d in red_shape_sp)
                        sp_ptr = [0]
                        sp_r: list[int] = []
                        sp_v: list[float] = []
                        for wf in range(n_w_out):
                            rem = wf
                            w_out_c: dict[int, int] = {}
                            for lbl, ext in zip(
                                reversed(w_out_lbls),
                                reversed(w_out_shape),
                                strict=True,
                            ):
                                w_out_c[lbl] = rem % ext
                                rem //= ext
                            for rf in range(red_end_sp):
                                r_rem = rf
                                r_c: dict[int, int] = {}
                                for lbl, ext in zip(
                                    reversed(red_lbls_sp),
                                    reversed(red_dims_int),
                                    strict=True,
                                ):
                                    r_c[lbl] = r_rem % ext
                                    r_rem //= ext
                                idx_t = tuple(
                                    w_out_c[lbl] if lbl in w_out_c else r_c[lbl]
                                    for lbl in w_lbls
                                )
                                val_f = float(w_arr[idx_t]) * c_scale
                                if val_f != 0.0:
                                    sp_r.append(rf)
                                    sp_v.append(val_f)
                            sp_ptr.append(len(sp_r))
                        # Emit sparse kernel block using constexpr CSR tables.
                        c_sp = [
                            _cuda_sym_coord("j", eff_sp, ax, sym_ids, use_i32=True)
                            for ax in range(len(eff_sp))
                        ]
                        hoist_oc_sp: list[str] = []
                        out_map_sp: dict[int, str] = {}
                        for ax, lbl in enumerate(out_lbls_sp):
                            ce_i = c_sp[ax]
                            if "/" in ce_i or "%" in ce_i:
                                oc_v = f"oc_{ax}"
                                hoist_oc_sp.append(
                                    f"    const unsigned int {oc_v} = {ce_i};"
                                )
                                out_map_sp[lbl] = oc_v
                            else:
                                out_map_sp[lbl] = ce_i
                        if w_out_lbls:
                            w_out_flat_e = _cuda_sym_flat(
                                [out_map_sp[lbl] for lbl in w_out_lbls],
                                tuple(dom_sp[lbl] for lbl in w_out_lbls),
                                sym_ids,
                                use_i32=True,
                            )
                        else:
                            w_out_flat_e = "0u"
                        red_map_sp = {
                            lbl: _cuda_sym_coord(
                                "ein_r", red_shape_sp, ax, sym_ids, use_i32=True
                            )
                            for ax, lbl in enumerate(red_lbls_sp)
                        }
                        all_map_sp = {**out_map_sp, **red_map_sp}
                        _, eff_x_sp = _local_eff_shape(sym_shapes[ch_x], reg_sym)
                        flat_x_sp = _cuda_sym_flat(
                            [all_map_sp[lbl] for lbl in x_lbls],
                            eff_x_sp,
                            sym_ids,
                            use_i32=True,
                        )
                        sub_pre_sp: list[str] = []
                        x_rd_sp = _emit_device_read_expr(
                            ch_x,
                            flat_x_sp,
                            plan=plan,
                            sym_shapes=sym_shapes,
                            sym_ids=sym_ids,
                            uniform_constants=uniform_constants,
                            static_offsets=static_offsets,
                            table_offsets=table_offsets,
                            mutable_static_steps=mutable_static_steps,
                            dyn_slot_id=dyn_slot_id,
                            smem_offsets=reg.smem_offsets,
                            node_var="node_i",
                            node_sym=reg_sym,
                            node_invariant_widths=node_invariant_widths,
                            use_dyn_offs_ptr=eff_use_offs_ptr,
                            smem_inlines=reg.smem_inlines,
                            fp16_dyn_steps=frozenset(fp16_dyn_steps),
                            tmp_counter=[0],
                            preamble=sub_pre_sp,
                        )
                        stores_sp: list[str] = []
                        if s in reg.smem_offsets:
                            stores_sp.append(
                                f"sm_node[{reg.smem_offsets[s]} + j] = val_s;"
                            )
                        if s in reg.external_outputs and s in dyn_slot_id:
                            sl_sp = dyn_slot_id[s]
                            if not (s == fp16_step and fp16_skip_f32):
                                if s in fp16_dyn_steps:
                                    stores_sp.append(
                                        f"reinterpret_cast<__half*>(dyn_arena + dyn_off_{sl_sp})[static_cast<size_t>(node_i) * {inner}ULL + j] = __float2half_rn(val_s);"
                                    )
                                else:
                                    stores_sp.append(
                                        f"reinterpret_cast<float*>(dyn_arena + dyn_off_{sl_sp})[static_cast<size_t>(node_i) * {inner}ULL + j] = val_s;"
                                    )
                            if s == fp16_step:
                                stores_sp.append(
                                    f"fp16_out[static_cast<size_t>(node_i) * {inner}ULL + j] = __float2half_rn(val_s);"
                                )
                        sync_tail_sp = "\n  __syncwarp(node_mask);" if need_sync else ""
                        if not sp_r:
                            body_in = (
                                f"const float val_s = 0.0f;\n    {' '.join(stores_sp)}"
                            )
                        else:
                            ptr_init = ", ".join(str(x) for x in sp_ptr)
                            r_init = ", ".join(str(x) for x in sp_r)
                            v_init = ", ".join(f"{float(x).hex()}f" for x in sp_v)
                            inner_sp = "\n      ".join(
                                [
                                    *sub_pre_sp,
                                    f"ein_acc = fmaf(({x_rd_sp}), sp_v[sq], ein_acc);",
                                ]
                            )
                            body_in = (
                                f"static constexpr uint16_t sp_ptr[{len(sp_ptr)}] = {{{ptr_init}}};\n"
                                f"    static constexpr uint16_t sp_r[{len(sp_r)}] = {{{r_init}}};\n"
                                f"    static constexpr float sp_v[{len(sp_v)}] = {{{v_init}}};\n"
                                + (
                                    ("\n".join(hoist_oc_sp) + "\n    ")
                                    if hoist_oc_sp
                                    else ""
                                )
                                + f"const unsigned int wf = static_cast<unsigned int>({w_out_flat_e});\n"
                                f"    const unsigned int sb = static_cast<unsigned int>(sp_ptr[wf]);\n"
                                f"    const unsigned int se = static_cast<unsigned int>(sp_ptr[wf + 1u]);\n"
                                f"    float ein_acc = 0.0f;\n"
                                f"    for (unsigned int sq = sb; sq < se; ++sq) {{\n"
                                f"      const unsigned int ein_r = static_cast<unsigned int>(sp_r[sq]);\n"
                                f"      {inner_sp}\n"
                                f"    }}\n"
                                f"    const float val_s = ein_acc;\n"
                                f"    {' '.join(stores_sp)}"
                            )
                        if inner <= node_w:
                            body_lines.append(
                                f"  if (l_lane < {inner}) {{\n"
                                f"    const unsigned int j = static_cast<unsigned int>(l_lane);\n"
                                f"    {body_in}\n"
                                f"  }}{sync_tail_sp}"
                            )
                        else:
                            body_lines.append(
                                f"  for (unsigned int j = static_cast<unsigned int>(l_lane); j < {inner}u; j += kNodeW) {{\n"
                                f"    {body_in}\n"
                                f"  }}{sync_tail_sp}"
                            )
                        sparse_emitted = True
                        break
                    if sparse_emitted:
                        continue

            # 2D Warp-parallel einsum: split the contraction axis `ein_r` across
            # kSplitR lanes per output element `j` whenever inner <= min(node_w, 32) // 2
            # and red_end >= 8, turning 10-lane x 49-iter serial loops into 30-lane parallel reductions!
            if (
                st_s.node.op == "einsum"
                and st_s.node.spec.dtype == "float32"
                and _accumulation_dtype(plan, s) == "float32"
                and 1 <= inner <= min(node_w, 32) // 2
            ):
                a_e = st_s.node.attrs
                sh_e = sym_shapes[s]
                _, eff_e = _local_eff_shape(sh_e, reg_sym)
                domains_e: dict[int, SymDim] = {}
                for ch_e, lbls_e in zip(st_s.inputs, a_e["labels"], strict=True):
                    cs_e = sym_shapes[ch_e]
                    _, eff_ce = _local_eff_shape(cs_e, reg_sym)
                    for lbl_e, dim_e in zip(lbls_e, eff_ce, strict=True):
                        domains_e[lbl_e] = dim_e
                out_lbls_e = tuple(a_e["output"])
                red_lbls_e = sorted(lbl for lbl in domains_e if lbl not in out_lbls_e)
                red_shape_e = tuple(domains_e[lbl] for lbl in red_lbls_e)
                red_dim_e = _sym_product(red_shape_e)
                if (
                    red_dim_e.is_static
                    and red_dim_e.factor >= 8
                    and all(d.is_static for d in eff_e)
                ):
                    red_end = int(red_dim_e.factor)
                    max_split = min(min(node_w, 32) // inner, red_end)
                    # Choose kSplitR in {32, 16, 8, 4, 3, 2} for exact warp-shuffle reduction.
                    if max_split >= 4:
                        k_split_r = 1 << (max_split.bit_length() - 1)
                    else:
                        k_split_r = max_split  # 2 or 3
                    c_e = [
                        _cuda_sym_coord("ein_j", eff_e, ax, sym_ids, use_i32=True)
                        for ax in range(len(eff_e))
                    ]
                    hoist_oc_e: list[str] = []
                    out_map_e: dict[int, str] = {}
                    for ax, lbl in enumerate(out_lbls_e):
                        ce_i = c_e[ax]
                        if "/" in ce_i or "%" in ce_i:
                            oc_v = f"oc_{ax}"
                            hoist_oc_e.append(
                                f"      const unsigned int {oc_v} = {ce_i};"
                            )
                            out_map_e[lbl] = oc_v
                        else:
                            out_map_e[lbl] = ce_i
                    red_map_e = {
                        lbl: _cuda_sym_coord(
                            "ein_r", red_shape_e, ax, sym_ids, use_i32=True
                        )
                        for ax, lbl in enumerate(red_lbls_e)
                    }
                    all_map_e = {**out_map_e, **red_map_e}
                    sub_pre_e: list[str] = []
                    factors_e: list[str] = []
                    tmp_e = [0]
                    for ch_e, lbls_e in zip(st_s.inputs, a_e["labels"], strict=True):
                        cs_e = sym_shapes[ch_e]
                        _, eff_ce = _local_eff_shape(cs_e, reg_sym)
                        flat_ce = _cuda_sym_flat(
                            [all_map_e[lbl] for lbl in lbls_e],
                            eff_ce,
                            sym_ids,
                            use_i32=True,
                        )
                        factors_e.append(
                            _emit_device_read_expr(
                                ch_e,
                                flat_ce,
                                plan=plan,
                                sym_shapes=sym_shapes,
                                sym_ids=sym_ids,
                                uniform_constants=uniform_constants,
                                static_offsets=static_offsets,
                                table_offsets=table_offsets,
                                mutable_static_steps=mutable_static_steps,
                                dyn_slot_id=dyn_slot_id,
                                smem_offsets=reg.smem_offsets,
                                node_var="node_i",
                                node_sym=reg_sym,
                                node_invariant_widths=node_invariant_widths,
                                use_dyn_offs_ptr=eff_use_offs_ptr,
                                smem_inlines=reg.smem_inlines,
                                fp16_dyn_steps=frozenset(fp16_dyn_steps),
                                tmp_counter=tmp_e,
                                preamble=sub_pre_e,
                            )
                        )
                    prod_e = " * ".join(f"({f})" for f in factors_e) or "1.0f"
                    coeff_e = a_e["coefficient"]
                    scaled_e = (
                        "ein_acc"
                        if coeff_e == (1, 1)
                        else f"({_cuda_lit('float32', coeff_e)} * ein_acc)"
                    )
                    stores_e: list[str] = []
                    if s in reg.smem_offsets:
                        stores_e.append(
                            f"sm_node[{reg.smem_offsets[s]} + l_lane] = val_s;"
                        )
                    if s in reg.external_outputs and s in dyn_slot_id:
                        sl_e = dyn_slot_id[s]
                        if not (s == fp16_step and fp16_skip_f32):
                            if s in fp16_dyn_steps:
                                stores_e.append(
                                    f"reinterpret_cast<__half*>(dyn_arena + dyn_off_{sl_e})[static_cast<size_t>(node_i) * {inner}ULL + l_lane] = __float2half_rn(val_s);"
                                )
                            else:
                                stores_e.append(
                                    f"reinterpret_cast<float*>(dyn_arena + dyn_off_{sl_e})[static_cast<size_t>(node_i) * {inner}ULL + l_lane] = val_s;"
                                )
                        if s == fp16_step:
                            stores_e.append(
                                f"fp16_out[static_cast<size_t>(node_i) * {inner}ULL + l_lane] = __float2half_rn(val_s);"
                            )
                    if k_split_r == 3:
                        shfl_code = (
                            f"    const float ein_p1 = __shfl_down_sync(node_mask, ein_acc, {inner}, kNodeW);\n"
                            f"    const float ein_p2 = __shfl_down_sync(node_mask, ein_acc, {2 * inner}, kNodeW);\n"
                            f"    ein_acc += ein_p1 + ein_p2;"
                        )
                    else:
                        shfl_code = (
                            f"#pragma unroll\n"
                            f"    for (int off = {k_split_r // 2}; off >= 1; off >>= 1) "
                            f"ein_acc += __shfl_down_sync(node_mask, ein_acc, off * {inner}, kNodeW);"
                        )
                    unroll_e = (
                        "#pragma unroll\n      "
                        if ((red_end + k_split_r - 1) // k_split_r <= 20)
                        else ""
                    )
                    loop_inner_e = "\n        ".join(
                        [*sub_pre_e, f"ein_acc += {prod_e};"]
                    )
                    sync_tail_e = "\n  __syncwarp(node_mask);" if need_sync else ""
                    hoist_block_e = ("\n".join(hoist_oc_e) + "\n") if hoist_oc_e else ""
                    body_lines.append(
                        f"  {{\n"
                        f"    float ein_acc = 0.0f;\n"
                        f"    if (l_lane < {inner * k_split_r}) {{\n"
                        f"      const unsigned int ein_part = static_cast<unsigned int>(l_lane) / {inner}u;\n"
                        f"      const unsigned int ein_j = static_cast<unsigned int>(l_lane) - ein_part * {inner}u;\n"
                        f"{hoist_block_e}"
                        f"      {unroll_e}for (unsigned int ein_r = ein_part; ein_r < {red_end}u; ein_r += {k_split_r}u) {{\n"
                        f"        {loop_inner_e}\n"
                        f"      }}\n"
                        f"    }}\n"
                        f"{shfl_code}\n"
                        f"    if (l_lane < {inner}) {{\n"
                        f"      const float val_s = {scaled_e};\n"
                        f"      {' '.join(stores_e)}\n"
                        f"    }}\n"
                        f"  }}{sync_tail_e}"
                    )
                    continue

            # 2D Warp-parallel einsum: split the contraction axis `ein_r` across
            # kSplitR lanes per output element `j` whenever inner <= min(node_w, 32) // 2
            # and red_end >= 8, turning 10-lane x 49-iter serial loops into 30-lane parallel reductions!
            if (
                st_s.node.op == "einsum"
                and st_s.node.spec.dtype == "float32"
                and _accumulation_dtype(plan, s) == "float32"
                and 1 <= inner <= min(node_w, 32) // 2
            ):
                a_e = st_s.node.attrs
                sh_e = sym_shapes[s]
                eff_e = (
                    (SymDim(None, sh_e[0].factor), *sh_e[1:])
                    if (sh_e and sh_e[0].sym == "N")
                    else sh_e
                )
                domains_e: dict[int, SymDim] = {}
                for ch_e, lbls_e in zip(st_s.inputs, a_e["labels"], strict=True):
                    cs_e = sym_shapes[ch_e]
                    eff_ce = (
                        (SymDim(None, cs_e[0].factor), *cs_e[1:])
                        if (cs_e and cs_e[0].sym == "N")
                        else cs_e
                    )
                    for lbl_e, dim_e in zip(lbls_e, eff_ce, strict=True):
                        domains_e[lbl_e] = dim_e
                out_lbls_e = tuple(a_e["output"])
                red_lbls_e = sorted(lbl for lbl in domains_e if lbl not in out_lbls_e)
                red_shape_e = tuple(domains_e[lbl] for lbl in red_lbls_e)
                red_dim_e = _sym_product(red_shape_e)
                if (
                    red_dim_e.is_static
                    and red_dim_e.factor >= 8
                    and all(d.is_static for d in eff_e)
                ):
                    red_end = int(red_dim_e.factor)
                    max_split = min(min(node_w, 32) // inner, red_end)
                    # Choose kSplitR in {32, 16, 8, 4, 3, 2} for exact warp-shuffle reduction.
                    if max_split >= 4:
                        k_split_r = 1 << (max_split.bit_length() - 1)
                    else:
                        k_split_r = max_split  # 2 or 3
                    c_e = [
                        _cuda_sym_coord("ein_j", eff_e, ax, sym_ids, use_i32=True)
                        for ax in range(len(eff_e))
                    ]
                    out_map_e = {lbl: c_e[ax] for ax, lbl in enumerate(out_lbls_e)}
                    red_map_e = {
                        lbl: _cuda_sym_coord(
                            "ein_r", red_shape_e, ax, sym_ids, use_i32=True
                        )
                        for ax, lbl in enumerate(red_lbls_e)
                    }
                    all_map_e = {**out_map_e, **red_map_e}
                    sub_pre_e: list[str] = []
                    factors_e: list[str] = []
                    tmp_e = [0]
                    for ch_e, lbls_e in zip(st_s.inputs, a_e["labels"], strict=True):
                        cs_e = sym_shapes[ch_e]
                        eff_ce = (
                            (SymDim(None, cs_e[0].factor), *cs_e[1:])
                            if (cs_e and cs_e[0].sym == "N")
                            else cs_e
                        )
                        flat_ce = _cuda_sym_flat(
                            [all_map_e[lbl] for lbl in lbls_e],
                            eff_ce,
                            sym_ids,
                            use_i32=True,
                        )
                        factors_e.append(
                            _emit_device_read_expr(
                                ch_e,
                                flat_ce,
                                plan=plan,
                                sym_shapes=sym_shapes,
                                sym_ids=sym_ids,
                                uniform_constants=uniform_constants,
                                static_offsets=static_offsets,
                                table_offsets=table_offsets,
                                dyn_slot_id=dyn_slot_id,
                                smem_offsets=reg.smem_offsets,
                                node_var="node_i",
                                node_sym="N",
                                node_invariant_widths=node_invariant_widths,
                                use_dyn_offs_ptr=eff_use_offs_ptr,
                                smem_inlines=reg.smem_inlines,
                                tmp_counter=tmp_e,
                                preamble=sub_pre_e,
                            )
                        )
                    prod_e = " * ".join(f"({f})" for f in factors_e) or "1.0f"
                    coeff_e = a_e["coefficient"]
                    scaled_e = (
                        "ein_acc"
                        if coeff_e == (1, 1)
                        else f"({_cuda_lit('float32', coeff_e)} * ein_acc)"
                    )
                    stores_e: list[str] = []
                    if s in reg.smem_offsets:
                        stores_e.append(
                            f"sm_node[{reg.smem_offsets[s]} + l_lane] = val_s;"
                        )
                    if s in reg.external_outputs and s in dyn_slot_id:
                        sl_e = dyn_slot_id[s]
                        if not (s == fp16_step and fp16_skip_f32):
                            stores_e.append(
                                f"reinterpret_cast<float*>(dyn_arena + dyn_off_{sl_e})[static_cast<size_t>(node_i) * {inner}ULL + l_lane] = val_s;"
                            )
                        if s == fp16_step:
                            stores_e.append(
                                f"fp16_out[static_cast<size_t>(node_i) * {inner}ULL + l_lane] = __float2half_rn(val_s);"
                            )
                    if k_split_r == 3:
                        shfl_code = (
                            f"    const float ein_p1 = __shfl_down_sync(node_mask, ein_acc, {inner}, kNodeW);\n"
                            f"    const float ein_p2 = __shfl_down_sync(node_mask, ein_acc, {2 * inner}, kNodeW);\n"
                            f"    ein_acc += ein_p1 + ein_p2;"
                        )
                    else:
                        shfl_code = (
                            f"#pragma unroll\n"
                            f"    for (int off = {k_split_r // 2}; off >= 1; off >>= 1) "
                            f"ein_acc += __shfl_down_sync(node_mask, ein_acc, off * {inner}, kNodeW);"
                        )
                    unroll_e = (
                        "#pragma unroll\n      "
                        if ((red_end + k_split_r - 1) // k_split_r <= 20)
                        else ""
                    )
                    loop_inner_e = "\n        ".join(
                        [*sub_pre_e, f"ein_acc += {prod_e};"]
                    )
                    sync_tail_e = "\n  __syncwarp(node_mask);" if need_sync else ""
                    body_lines.append(
                        f"  {{\n"
                        f"    float ein_acc = 0.0f;\n"
                        f"    if (l_lane < {inner * k_split_r}) {{\n"
                        f"      const int ein_part = l_lane / {inner};\n"
                        f"      const int ein_j = l_lane - ein_part * {inner};\n"
                        f"      {unroll_e}for (int ein_r = ein_part; ein_r < {red_end}; ein_r += {k_split_r}) {{\n"
                        f"        {loop_inner_e}\n"
                        f"      }}\n"
                        f"    }}\n"
                        f"{shfl_code}\n"
                        f"    if (l_lane < {inner}) {{\n"
                        f"      const float val_s = {scaled_e};\n"
                        f"      {' '.join(stores_e)}\n"
                        f"    }}\n"
                        f"  }}{sync_tail_e}"
                    )
                    continue

            pre, val = _emit_step_compute_stmt(
                s,
                "j",
                plan=plan,
                sym_shapes=sym_shapes,
                sym_ids=sym_ids,
                uniform_constants=uniform_constants,
                static_offsets=static_offsets,
                table_offsets=table_offsets,
                mutable_static_steps=mutable_static_steps,
                dyn_slot_id=dyn_slot_id,
                smem_offsets=reg.smem_offsets,
                node_var="node_i",
                node_sym=reg_sym,
                node_invariant_widths=node_invariant_widths,
                use_dyn_offs_ptr=eff_use_offs_ptr,
                smem_inlines=reg.smem_inlines,
                fp16_dyn_steps=frozenset(fp16_dyn_steps),
            )
            stores: list[str] = []
            if s in reg.smem_offsets:
                stores.append(f"sm_node[{reg.smem_offsets[s]} + j] = val_s;")
            if s in reg.external_outputs and s in dyn_slot_id:
                sl = dyn_slot_id[s]
                off_e = f"dyn_off_{sl}"
                if not (s == fp16_step and fp16_skip_f32):
                    if s in fp16_dyn_steps:
                        stores.append(
                            f"reinterpret_cast<__half*>(dyn_arena + {off_e})[static_cast<size_t>(node_i) * {inner}ULL + j] = __float2half_rn(val_s);"
                        )
                    else:
                        stores.append(
                            f"reinterpret_cast<float*>(dyn_arena + {off_e})[static_cast<size_t>(node_i) * {inner}ULL + j] = val_s;"
                        )
                if s == fp16_step:
                    stores.append(
                        f"fp16_out[static_cast<size_t>(node_i) * {inner}ULL + j] = __float2half_rn(val_s);"
                    )
            inner_block = "\n    ".join([*pre, f"const float val_s = {val};", *stores])
            sync_tail = "\n  __syncwarp(node_mask);" if need_sync else ""
            if inner <= node_w:
                body_lines.append(
                    f"  if (l_lane < {inner}) {{\n"
                    f"    const unsigned int j = static_cast<unsigned int>(l_lane);\n"
                    f"    {inner_block}\n"
                    f"  }}{sync_tail}"
                )
            else:
                body_lines.append(
                    f"  for (unsigned int j = static_cast<unsigned int>(l_lane); j < {inner}u; j += kNodeW) {{\n"
                    f"    {inner_block}\n"
                    f"  }}{sync_tail}"
                )
        ksrc = f"""
template <int kNodeW, int kNodesPerBlk>
__global__ void __launch_bounds__(kNodeW * kNodesPerBlk) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{smem_slot_params}{sym_params}) {{
  __shared__ float sm_all[kNodesPerBlk][{smem_f}];
  constexpr int kNodeShift = (kNodeW == 8) ? 3 : ((kNodeW == 16) ? 4 : 5);
  const int node_in_blk = (kNodesPerBlk == 1) ? 0 : (threadIdx.x >> kNodeShift);
  const int l_lane = threadIdx.x & (kNodeW - 1);
  const unsigned node_mask = (kNodeW == 8)
      ? (0xffu << ((node_in_blk & 3) * 8))
      : ((kNodeW == 16) ? ((node_in_blk & 1) ? 0xffff0000u : 0x0000ffffu) : 0xffffffffu);
  const int64_t node_i = static_cast<int64_t>(blockIdx.x) * kNodesPerBlk + node_in_blk;
  if (node_i >= n_nodes) return;
{hoisted_offs}  float* __restrict__ sm_node = sm_all[node_in_blk];
{chr(10).join(body_lines)}
}}
"""
        launch = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
    if (n_nodes > 0) {{
      if (n_nodes <= 1536) {{
        {kname}<32, 1><<<static_cast<int>(n_nodes), 32, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena{smem_slot_args}{sym_args});
      }} else {{
        const int blocks = static_cast<int>((n_nodes + {nodes_per_blk - 1}LL) / {nodes_per_blk}LL);
        {kname}<{node_w}, {nodes_per_blk}><<<blocks, {threads_per_blk}, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena{smem_slot_args}{sym_args});
      }}
    }}
  }}"""
        return ksrc, launch

    # Emit standalone general kernels & dispatch statements in exact topological plan order.
    # Track the step currently cached in ctx->fp16_scratch_offset so consecutive GEMMs
    # consuming the same activation skip redundant cast_f32_to_f16_vec launches.
    last_fp16_scratch_step: int | None = None

    for i, step in enumerate(plan.steps):
        if (
            (step.virtual and i not in force_materialize_steps)
            or i in uniform_constants
            or i in fused_dot_absorbed
        ):
            continue
        if step.node.op in ("input", "constant"):
            continue
        if i in bss_fwd_launch_by_step:
            bm_f = next(
                (bm for bm in bss_matches if bm.fwd_scatter_step == i),
                bss_inline_match.bss if bss_inline_match is not None else None,
            )
            r_bm = (
                [
                    dyn_slot_id[s]
                    for s in (
                        bm_f.x_step,
                        bm_f.b_step,
                        bm_f.dst_idx_step,
                        bm_f.h_table_step,
                        bm_f.h_idx_step,
                    )
                    if s is not None and s in dyn_slot_id
                ]
                if bm_f is not None
                else []
            )
            w_bm = [dyn_slot_id[i]] if i in dyn_slot_id else []
            _add_eval(
                bss_fwd_launch_by_step[i], i, i, w_bm, r_bm, force_lane0=True, cost=3
            )
            continue
        if i in bss_bwd_launch_by_step:
            bm_b = next(
                (bm for bm in bss_matches if bm.bwd_trigger_step == i),
                bss_inline_match.bss if bss_inline_match is not None else None,
            )
            r_bm = (
                [
                    dyn_slot_id[s]
                    for s in (
                        bm_b.dacc_step,
                        bm_b.x_step,
                        bm_b.b_step,
                        bm_b.dst_idx_step,
                        bm_b.h_table_step,
                        bm_b.h_idx_step,
                    )
                    if s is not None and s in dyn_slot_id
                ]
                if bm_b is not None
                else []
            )
            w_bm = (
                [
                    dyn_slot_id[s]
                    for s in (bm_b.dx_step, bm_b.db_step, bm_b.dh_table_step)
                    if s is not None and s in dyn_slot_id
                ]
                if bm_b is not None
                else []
            )
            _add_eval(
                bss_bwd_launch_by_step[i], i, i, w_bm, r_bm, force_lane0=True, cost=3
            )
            continue
        if i in bss_bwd_skip_steps or i in bss_absorbed:
            continue
        if csr_match is not None:
            if i == csr_match.fwd_scatter_step:
                _add_eval(
                    csr_fwd_launch,
                    i,
                    i,
                    (dyn_slot_id[i],),
                    (),
                    force_lane0=True,
                    cost=3,
                )
                continue
            if i == csr_match.bwd_grad_output_step:
                bwd_in_s = plan.steps[csr_match.bwd_select_step].inputs[0]
                _add_eval(
                    csr_bwd_launch,
                    i,
                    i,
                    (),
                    (dyn_slot_id[bwd_in_s],) if bwd_in_s in dyn_slot_id else (),
                    force_lane0=True,
                    cost=3,
                )
                continue
            if i in csr_absorbed:
                continue
        if mlp_match is not None:
            if i == mlp_match.anchor_step:
                r_mlp = [
                    dyn_slot_id[s]
                    for s in (mlp_match.x_step, mlp_match.e_bias_step)
                    if s is not None and s in dyn_slot_id
                ]
                w_mlp = [
                    dyn_slot_id[s]
                    if s in dyn_slot_id
                    else ("static", static_offsets[s])
                    for s in (
                        mlp_match.dx_step,
                        mlp_match.atom_energy_step,
                        mlp_match.total_energy_step,
                    )
                    if s is not None and (s in dyn_slot_id or s in mutable_static_steps)
                ]
                _add_eval(
                    mlp_eval_launch,
                    mlp_match.first_step,
                    i,
                    w_mlp,
                    r_mlp,
                    uses_cublas=True,
                    force_lane0=True,
                    cost=4,
                )
                continue
            if i in mlp_absorbed:
                continue

        if i in step_to_region:
            reg = step_to_region[i]
            if reg.region_id not in region_emitted:
                region_emitted.add(reg.region_id)
                ksrc, launch = _emit_region_kernel(reg)
                kernel_defs.append(ksrc)
                w_r, r_r = _region_rw_slots(reg)
                uses_fp16_scr = reg.region_id in fused_fp16_reg_step
                fe_r = fused_dot_epilogue.get(reg.region_id)
                writes_static = bool(
                    fe_r is not None
                    and fe_r[1] is not None
                    and fe_r[1] not in dyn_slot_id
                )
                _add_eval(
                    launch,
                    reg.steps[0],
                    reg.steps[-1],
                    w_r,
                    r_r,
                    uses_cublas=uses_fp16_scr,
                    force_lane0=uses_fp16_scr or writes_static,
                )
                if uses_fp16_scr:
                    last_fp16_scratch_step = fused_fp16_reg_step[reg.region_id][0]
            continue

        if i in row_dot_info:
            # Coalesced 1-warp-per-atom float4 row dot-product kernel (replaces
            # 32x-uncoalesced 1-thread-per-atom einsum loop).
            x_s, w_s, w_len, alpha_f = row_dot_info[i]
            x_sl = dyn_slot_id[x_s]
            d_sl = dyn_slot_id[i]
            w_off = static_offsets[w_s]
            kname = f"{prefix}step_{i}_rowdot"
            scale_expr = "acc" if alpha_f == 1.0 else f"(acc * {alpha_f:.9e}f)"
            kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena, size_t dyn_off_x, size_t dyn_off_out) {{
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t node_i = static_cast<int64_t>(blockIdx.x) * 8LL + warp_in_blk;
  if (node_i >= n_nodes) return;
  const float4* __restrict__ x4 = reinterpret_cast<const float4*>(dyn_arena + dyn_off_x) + node_i * ({w_len // 4}LL);
  const float4* __restrict__ w4 = reinterpret_cast<const float4*>(static_arena + {w_off}ULL);
  float acc = 0.0f;
  for (int c4 = lane; c4 < {w_len // 4}; c4 += 32) {{
    const float4 xv = x4[c4];
    const float4 wv = __ldg(w4 + c4);
    acc = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, fmaf(xv.w, wv.w, acc))));
  }}
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (lane == 0) reinterpret_cast<float*>(dyn_arena + dyn_off_out)[node_i] = {scale_expr};
}}
""")
            n_sid = sym_ids["N"]
            _add_eval(
                f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{n_sid}];
    if (n_nodes > 0) {{
      const int blocks = static_cast<int>((n_nodes + 7LL) / 8LL);
      {kname}<<<blocks, 256, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena, ctx->dyn_offsets[{x_sl}], ctx->dyn_offsets[{d_sl}]);
    }}
  }}""",
                i,
                i,
                (d_sl,),
                (x_sl,),
            )
            continue

        if i in gemm_steps:
            # Direct cuBLAS GEMM (unbatched cublasGemmEx and static/dynamic batched
            # cublasGemmStridedBatchedEx; row-major C[B,M,N] = alpha*op(A)@op(B) + beta*C
            #  <=> col-major C^T[N,M] = alpha*op(B)^T @ op(A)^T + beta*C^T).
            g = gemm_contract(step.node)
            assert g is not None
            b_dim, m_dim, n_dim, k_dim = _gemm_sym_dims(plan, i, sym_shapes)
            kind = str(step.gemm)
            swapped = kind.startswith("direct-swap-")
            flags = kind.removeprefix("direct-swap-").removeprefix("direct-")
            trans_a = flags[0] == "T"
            trans_b = flags[1] == "T"
            a_step, b_step = (
                (step.inputs[1], step.inputs[0])
                if swapped
                else (step.inputs[0], step.inputs[1])
            )
            if swapped:
                m_dim, n_dim = n_dim, m_dim
            op_a_cm = "CUBLAS_OP_T" if trans_a else "CUBLAS_OP_N"
            op_b_cm = "CUBLAS_OP_T" if trans_b else "CUBLAS_OP_N"
            n_g_val = int(n_dim.factor)
            k_g_val = int(k_dim.factor)
            ldb_cm = k_g_val if trans_b else n_g_val
            ldc_cm = n_g_val
            alpha_val = float(Fraction(*step.node.attrs["coefficient"]))
            a_ptr = (
                f"reinterpret_cast<const float*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[a_step]}])"
                if a_step in dyn_slot_id
                else f"reinterpret_cast<const float*>(ctx->static_arena + {static_offsets[a_step]}ULL)"
            )
            b_ptr = (
                f"reinterpret_cast<const float*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[b_step]}])"
                if b_step in dyn_slot_id
                else f"reinterpret_cast<const float*>(ctx->static_arena + {static_offsets[b_step]}ULL)"
            )
            c_is_f16 = i in fp16_dyn_steps
            c_ptr = (
                f"reinterpret_cast<__half*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
                if c_is_f16
                else f"reinterpret_cast<float*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
            )
            c_cuda_ty = "CUDA_R_16F" if c_is_f16 else "CUDA_R_32F"
            beta_val = "1.0f" if i in gemm_beta1_alias else "0.0f"
            compute_t = (
                "CUBLAS_COMPUTE_32F_FAST_TF32"
                if gemm_precision == "tf32"
                else "CUBLAS_COMPUTE_32F"
            )
            gemm_w_sl = (dyn_slot_id[i],)
            gemm_r_sl = tuple(
                {
                    *(dyn_slot_id[ch] for ch in step.inputs if ch in dyn_slot_id),
                    *_static_read_keys(step.inputs),
                    *([dyn_slot_id[i]] if i in gemm_beta1_alias else []),
                }
            )
            if b_dim.is_static and b_dim.factor == 1:
                assert m_dim.sym is not None
                m_host_expr = (
                    f"ctx->sym_extents[{sym_ids[m_dim.sym]}]"
                    if m_dim.factor == 1
                    else f"({m_dim.factor}LL * ctx->sym_extents[{sym_ids[m_dim.sym]}])"
                )
                lda_expr = (
                    f"static_cast<int>({m_host_expr})" if trans_a else f"{k_g_val}"
                )
                if (
                    use_fp16_gemm
                    and b_step in fp16_weight_map
                    and a_step in dyn_slot_id
                    and not trans_a
                ):
                    b16_off, _ = fp16_weight_map[b_step]
                    if a_step in fp16_dyn_steps:
                        a16_setup = f"      const __half* a16 = reinterpret_cast<const __half*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[a_step]}]);\n"
                    elif i in fused_fp16_gemms or last_fp16_scratch_step == a_step:
                        a16_setup = "      const __half* a16 = reinterpret_cast<const __half*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);\n"
                        last_fp16_scratch_step = a_step
                    else:
                        a16_setup = (
                            "      __half* a16 = reinterpret_cast<__half*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);\n"
                            f"      const int64_t total_a = static_cast<int64_t>(M_g) * {k_g_val}LL;\n"
                            f"      {prefix}cast_f32_to_f16_vec<<<static_cast<int>((total_a + 1023LL) / 1024LL), 256, 0, stream>>>({a_ptr}, a16, total_a);\n"
                        )
                        last_fp16_scratch_step = a_step
                    gemm_stmt = f"""  {{
    const int M_g = static_cast<int>({m_host_expr});
    if (M_g > 0) {{
      const float alpha = {alpha_val:.9e}f, beta = {beta_val};
{a16_setup}      const __half* b16 = reinterpret_cast<const __half*>(ctx->fp16_weights_arena + {b16_off}ULL);
      cublasGemmEx(ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, M_g, {k_g_val},
                   &alpha, b16, CUDA_R_16F, {ldb_cm}, a16, CUDA_R_16F, {lda_expr},
                   &beta, {c_ptr}, {c_cuda_ty}, {ldc_cm},
                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }}
  }}"""
                else:
                    gemm_stmt = f"""  {{
    const int M_g = static_cast<int>({m_host_expr});
    if (M_g > 0) {{
      const float alpha = {alpha_val:.9e}f, beta = {beta_val};
      cublasGemmEx(ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, M_g, {k_g_val},
                   &alpha, {b_ptr}, CUDA_R_32F, {ldb_cm}, {a_ptr}, CUDA_R_32F, {lda_expr},
                   &beta, {c_ptr}, CUDA_R_32F, {ldc_cm},
                   {compute_t}, CUBLAS_GEMM_DEFAULT);
    }}
  }}"""
            elif b_dim.is_static and b_dim.factor > 1:
                # Case 2: Static batch B > 1, dynamic M, static N & K.
                assert m_dim.sym is not None
                b_cnt = int(b_dim.factor)
                m_host_expr = (
                    f"ctx->sym_extents[{sym_ids[m_dim.sym]}]"
                    if m_dim.factor == 1
                    else f"({m_dim.factor}LL * ctx->sym_extents[{sym_ids[m_dim.sym]}])"
                )
                lda_expr = (
                    f"static_cast<int>({m_host_expr})" if trans_a else f"{k_g_val}"
                )
                if (
                    use_fp16_gemm
                    and b_step in fp16_weight_map
                    and a_step in dyn_slot_id
                ):
                    b16_off, _ = fp16_weight_map[b_step]
                    if a_step in fp16_dyn_steps:
                        a16_setup_b2 = f"      const __half* a16 = reinterpret_cast<const __half*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[a_step]}]);\n"
                    elif i in fused_fp16_gemms or last_fp16_scratch_step == a_step:
                        a16_setup_b2 = "      const __half* a16 = reinterpret_cast<const __half*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);\n"
                        last_fp16_scratch_step = a_step
                    else:
                        a16_setup_b2 = (
                            f"      const int64_t total_a = {b_cnt}LL * static_cast<int64_t>(M_g) * {k_g_val}LL;\n"
                            "      __half* a16 = reinterpret_cast<__half*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);\n"
                            f"      {prefix}cast_f32_to_f16_vec<<<static_cast<int>((total_a + 1023LL) / 1024LL), 256, 0, stream>>>({a_ptr}, a16, total_a);\n"
                        )
                        last_fp16_scratch_step = a_step
                    gemm_stmt = f"""  {{
    const int M_g = static_cast<int>({m_host_expr});
    if (M_g > 0) {{
      const float alpha = {alpha_val:.9e}f, beta = {beta_val};
{a16_setup_b2}      const __half* b16 = reinterpret_cast<const __half*>(ctx->fp16_weights_arena + {b16_off}ULL);
      cublasGemmStridedBatchedEx(
          ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, M_g, {k_g_val},
          &alpha,
          b16, CUDA_R_16F, {ldb_cm}, {k_g_val * n_g_val}LL,
          a16, CUDA_R_16F, {lda_expr}, static_cast<long long>(M_g) * {k_g_val}LL,
          &beta,
          {c_ptr}, {c_cuda_ty}, {ldc_cm}, static_cast<long long>(M_g) * {n_g_val}LL,
          {b_cnt}, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }}
  }}"""
                else:
                    gemm_stmt = f"""  {{
    const int M_g = static_cast<int>({m_host_expr});
    if (M_g > 0) {{
      const float alpha = {alpha_val:.9e}f, beta = {beta_val};
      cublasGemmStridedBatchedEx(
          ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, M_g, {k_g_val},
          &alpha,
          {b_ptr}, CUDA_R_32F, {ldb_cm}, {k_g_val * n_g_val}LL,
          {a_ptr}, CUDA_R_32F, {lda_expr}, static_cast<long long>(M_g) * {k_g_val}LL,
          &beta,
          {c_ptr}, CUDA_R_32F, {ldc_cm}, static_cast<long long>(M_g) * {n_g_val}LL,
          {b_cnt}, {compute_t}, CUBLAS_GEMM_DEFAULT);
    }}
  }}"""
            else:
                # Case 3: Dynamic batch B, static M, N, K (dynamic x dynamic on Tensor Cores!).
                assert b_dim.sym is not None
                m_g_val = int(m_dim.factor)
                lda_val = m_g_val if trans_a else k_g_val
                b_host_expr = (
                    f"ctx->sym_extents[{sym_ids[b_dim.sym]}]"
                    if b_dim.factor == 1
                    else f"({b_dim.factor}LL * ctx->sym_extents[{sym_ids[b_dim.sym]}])"
                )
                if use_fp16_gemm and a_step in dyn_slot_id and b_step in dyn_slot_id:
                    a_is_f16 = a_step in fp16_dyn_steps
                    b_is_f16 = b_step in fp16_dyn_steps
                    a_in_scratch = not a_is_f16 and (
                        i in fused_fp16_gemms or last_fp16_scratch_step == a_step
                    )
                    ab_setup_lines: list[str] = []
                    if a_is_f16:
                        ab_setup_lines.append(
                            f"      const __half* a16 = reinterpret_cast<const __half*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[a_step]}]);"
                        )
                    elif a_in_scratch:
                        ab_setup_lines.append(
                            f"      const int64_t total_a = static_cast<int64_t>(B_g) * {m_g_val * k_g_val}LL;"
                        )
                        ab_setup_lines.append(
                            "      __half* a16 = reinterpret_cast<__half*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                        )
                    else:
                        ab_setup_lines.append(
                            f"      const int64_t total_a = static_cast<int64_t>(B_g) * {m_g_val * k_g_val}LL;"
                        )
                        ab_setup_lines.append(
                            "      __half* a16 = reinterpret_cast<__half*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                        )
                        ab_setup_lines.append(
                            f"      {prefix}cast_f32_to_f16_vec<<<static_cast<int>((total_a + 1023LL) / 1024LL), 256, 0, stream>>>({a_ptr}, a16, total_a);"
                        )
                    if b_is_f16:
                        ab_setup_lines.append(
                            f"      const __half* b16 = reinterpret_cast<const __half*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[b_step]}]);"
                        )
                        if not a_is_f16:
                            last_fp16_scratch_step = a_step
                    else:
                        ab_setup_lines.append(
                            f"      const int64_t total_b = static_cast<int64_t>(B_g) * {k_g_val * n_g_val}LL;"
                        )
                        if a_is_f16:
                            if last_fp16_scratch_step == b_step:
                                ab_setup_lines.append(
                                    "      const __half* b16 = reinterpret_cast<const __half*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                                )
                            else:
                                ab_setup_lines.append(
                                    "      __half* b16 = reinterpret_cast<__half*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                                )
                                ab_setup_lines.append(
                                    f"      {prefix}cast_f32_to_f16_vec<<<static_cast<int>((total_b + 1023LL) / 1024LL), 256, 0, stream>>>({b_ptr}, b16, total_b);"
                                )
                            last_fp16_scratch_step = b_step
                        else:
                            ab_setup_lines.append(
                                "      const int64_t a16_aligned = (total_a + 127LL) & ~127LL;"
                            )
                            ab_setup_lines.append(
                                "      __half* b16 = a16 + a16_aligned;"
                            )
                            ab_setup_lines.append(
                                f"      {prefix}cast_f32_to_f16_vec<<<static_cast<int>((total_b + 1023LL) / 1024LL), 256, 0, stream>>>({b_ptr}, b16, total_b);"
                            )
                            last_fp16_scratch_step = a_step
                    ab_setup_str = "\n".join(ab_setup_lines) + "\n"
                    gemm_stmt = f"""  {{
    const int B_g = static_cast<int>({b_host_expr});
    if (B_g > 0) {{
      const float alpha = {alpha_val:.9e}f, beta = {beta_val};
{ab_setup_str}      cublasGemmStridedBatchedEx(
          ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, {m_g_val}, {k_g_val},
          &alpha,
          b16, CUDA_R_16F, {ldb_cm}, {k_g_val * n_g_val}LL,
          a16, CUDA_R_16F, {lda_val}, {m_g_val * k_g_val}LL,
          &beta,
          {c_ptr}, {c_cuda_ty}, {ldc_cm}, {m_g_val * n_g_val}LL,
          B_g, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }}
  }}"""
                else:
                    gemm_stmt = f"""  {{
    const int B_g = static_cast<int>({b_host_expr});
    if (B_g > 0) {{
      const float alpha = {alpha_val:.9e}f, beta = {beta_val};
      cublasGemmStridedBatchedEx(
          ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, {m_g_val}, {k_g_val},
          &alpha,
          {b_ptr}, CUDA_R_32F, {ldb_cm}, {k_g_val * n_g_val}LL,
          {a_ptr}, CUDA_R_32F, {lda_val}, {m_g_val * k_g_val}LL,
          &beta,
          {c_ptr}, CUDA_R_32F, {ldc_cm}, {m_g_val * n_g_val}LL,
          B_g, {compute_t}, CUBLAS_GEMM_DEFAULT);
    }}
  }}"""
            _add_eval(gemm_stmt, i, i, gemm_w_sl, gemm_r_sl, uses_cublas=True, cost=3)
            continue

        # Standalone step (including fast warp/block-parallel scalar FP64 reduce!).
        node = step.node
        dtype = node.spec.dtype
        ty = _ctype(dtype)
        total_sym = _sym_product(sym_shapes[i])

        # Fast block-parallel scalar reduction (e.g., total_energy = sum_i atom_energy[i]).
        if (
            node.op == "reduce"
            and not sym_shapes[i]
            and len(sym_shapes[step.inputs[0]]) == 1
            and not sym_shapes[step.inputs[0]][0].is_static
        ):
            src_idx = step.inputs[0]
            src_total = _sym_product(sym_shapes[src_idx])
            assert src_total.sym is not None
            sid = sym_ids[src_total.sym]
            ext_slots_s = {dyn_slot_id[src_idx]} if src_idx in dyn_slot_id else set()
            if plan.steps[src_idx].virtual:
                for d in (src_idx, *_collect_virtual_deps(plan, src_idx)):
                    for ch in plan.steps[d].inputs:
                        if not plan.steps[ch].virtual and ch in dyn_slot_id:
                            ext_slots_s.add(dyn_slot_id[ch])
            sorted_sl = sorted(ext_slots_s)
            sl_params = "".join(f", size_t dyn_off_{sl}" for sl in sorted_sl)
            sl_args = "".join(f", ctx->dyn_offsets[{sl}]" for sl in sorted_sl)
            sym_params = "".join(f", int64_t sym{k}" for k in range(len(sym_order)))
            sym_args = "".join(
                f", ctx->sym_extents[{k}]" for k in range(len(sym_order))
            )
            pre_r: list[str] = []
            rd_val = _emit_device_read_expr(
                src_idx,
                "idx",
                plan=plan,
                sym_shapes=sym_shapes,
                sym_ids=sym_ids,
                uniform_constants=uniform_constants,
                static_offsets=static_offsets,
                table_offsets=table_offsets,
                mutable_static_steps=mutable_static_steps,
                dyn_slot_id=dyn_slot_id,
                smem_offsets=None,
                node_var=None,
                node_sym=None,
                node_invariant_widths=node_invariant_widths,
                fp16_dyn_steps=frozenset(fp16_dyn_steps),
                tmp_counter=[0],
                preamble=pre_r,
            )
            kname = f"{prefix}step_{i}_sreduce"
            out_ptr = (
                f"reinterpret_cast<{ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
                if i in dyn_slot_id
                else f"reinterpret_cast<{ty}*>(ctx->static_arena + {static_offsets[i]}ULL)"
            )
            kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t count,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena,
    {ty}* __restrict__ out_scalar{sl_params}{sym_params}) {{
  __shared__ double sm[8];
  double acc = 0.0;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < count; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {{
    {" ".join(pre_r)}
    acc += static_cast<double>({rd_val});
  }}
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x < 8) {{
    double v = sm[threadIdx.x];
    for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffu, v, off);
    if (threadIdx.x == 0) atomicAdd(out_scalar, static_cast<{ty}>(v));
  }}
}}
""")
            cnt_expr = f"({src_total.factor}LL * ctx->sym_extents[{sid}])"
            sr_w = (
                (dyn_slot_id[i],)
                if i in dyn_slot_id
                else (("static", static_offsets[i]),)
            )
            sr_r = tuple(
                {
                    *(sl for sl in sorted_sl if sl != dyn_slot_id.get(i)),
                    *_static_read_keys((src_idx,)),
                }
            )
            _add_eval(
                f"""  {{
    const int64_t cnt = {cnt_expr};
    {ty}* out_s = {out_ptr};
    cudaMemsetAsync(out_s, 0, sizeof({ty}), stream);
    if (cnt > 0) {{
      int blks = static_cast<int>((cnt + 255LL) / 256LL);
      if (blks > 256) blks = 256;
      {kname}<<<blks, 256, 0, stream>>>(cnt, ctx->static_arena, ctx->dynamic_arena, out_s{sl_args}{sym_args});
    }}
  }}""",
                i,
                i,
                sr_w,
                sr_r,
                force_lane0=(i not in dyn_slot_id),
            )
            continue

        # General standalone CUDA kernel for runtime_indexed_scatter_add and
        # runtime_indexed_max (supports any non-CSR-fused edge graph, softmax
        # max-reduction over runtime neighborhoods, or reverse-mode AD of
        # runtime_indexed_select). When scattering E->N along the CSR-sorted
        # `dst_idx` input, also emit a zero-atomic coalesced CSR segmented
        # reduction kernel (used automatically whenever ctx->csr.d_row_ptr != nullptr).
        if node.op in ("runtime_indexed_scatter_add", "runtime_indexed_max"):
            is_max = node.op == "runtime_indexed_max"
            init_step = step.inputs[0] if is_max else None
            src_step = step.inputs[1] if is_max else step.inputs[0]
            maps = step.inputs[2:] if is_max else step.inputs[1:]
            src_sym = sym_shapes[src_step]
            dst_sym = sym_shapes[i]
            src_total = _sym_product(src_sym)
            dst_total = _sym_product(dst_sym)
            dst_idx_in_step = next(
                (
                    inp_i
                    for inp_i in plan.inputs
                    if plan.steps[inp_i].node.attrs.get("name") == "dst_idx"
                ),
                None,
            )
            can_csr_seg = False
            if (
                dst_idx_in_step is not None
                and "N" in sym_ids
                and "E" in sym_ids
                and len(maps) == 1
                and tuple(node.attrs["axes"]) == (0,)
                and dtype in ("float32", "float64")
                and src_sym
                and src_sym[0] == SymDim("E", 1)
                and all(d.is_static for d in src_sym[1:])
                and dst_sym
                and dst_sym[0] == SymDim("N", 1)
                and all(d.is_static for d in dst_sym[1:])
                and int(src_total.factor) == int(dst_total.factor)
                and int(src_total.factor) >= 1
            ):
                m0_root = maps[0]
                while (
                    plan.steps[m0_root].node.op in ("reshape", "stop_gradient")
                    and len(plan.steps[m0_root].inputs) == 1
                ):
                    m0_root = plan.steps[m0_root].inputs[0]
                can_csr_seg = m0_root == dst_idx_in_step
            ext_slots_sc: set[int] = set()
            if i in dyn_slot_id:
                ext_slots_sc.add(dyn_slot_id[i])
            dep_roots = (
                (init_step, src_step, *maps)
                if init_step is not None
                else (src_step, *maps)
            )
            for dep_root in dep_roots:
                if not plan.steps[dep_root].virtual and dep_root in dyn_slot_id:
                    ext_slots_sc.add(dyn_slot_id[dep_root])
                for d in (dep_root, *_collect_virtual_deps(plan, dep_root)):
                    for ch in plan.steps[d].inputs:
                        if not plan.steps[ch].virtual and ch in dyn_slot_id:
                            ext_slots_sc.add(dyn_slot_id[ch])
            sorted_sl = sorted(ext_slots_sc)
            sl_params = "".join(f", size_t dyn_off_{sl}" for sl in sorted_sl)
            sl_args = "".join(f", ctx->dyn_offsets[{sl}]" for sl in sorted_sl)
            sym_params = "".join(f", int64_t sym{k}" for k in range(len(sym_order)))
            sym_args = "".join(
                f", ctx->sym_extents[{k}]" for k in range(len(sym_order))
            )
            pre_sc: list[str] = []
            tmp_sc = [0]
            c_src = [
                _cuda_sym_coord("idx", src_sym, ax, sym_ids)
                for ax in range(len(src_sym))
            ]
            dom_c = c_src[0] if c_src else "0LL"
            selected_sc: dict[int, str] = {}
            bounds_checks: list[str] = []
            for ord_i, (ax_d, m_step) in enumerate(
                zip(node.attrs["axes"], maps, strict=True)
            ):
                mv = f"sc_m_{ord_i}"
                m_rd = _emit_device_read_expr(
                    m_step,
                    dom_c,
                    plan=plan,
                    sym_shapes=sym_shapes,
                    sym_ids=sym_ids,
                    uniform_constants=uniform_constants,
                    static_offsets=static_offsets,
                    table_offsets=table_offsets,
                    mutable_static_steps=mutable_static_steps,
                    dyn_slot_id=dyn_slot_id,
                    smem_offsets=None,
                    node_var=None,
                    node_sym=None,
                    node_invariant_widths=node_invariant_widths,
                    fp16_dyn_steps=frozenset(fp16_dyn_steps),
                    tmp_counter=tmp_sc,
                    preamble=pre_sc,
                )
                ext_e = _cuda_sym_expr(dst_sym[ax_d], sym_ids)
                pre_sc.append(f"const int64_t {mv} = {m_rd};")
                bounds_checks.append(f"if ({mv} < 0LL || {mv} >= ({ext_e})) return;")
                selected_sc[ax_d] = mv
            dst_coords: list[str] = []
            src_ax = 1
            for ax_d in range(len(dst_sym)):
                if ax_d in selected_sc:
                    dst_coords.append(selected_sc[ax_d])
                else:
                    dst_coords.append(c_src[src_ax] if src_ax < len(c_src) else "0LL")
                    src_ax += 1
            dst_flat = _cuda_sym_flat(dst_coords, dst_sym, sym_ids)
            val_sc = _emit_device_read_expr(
                src_step,
                "idx",
                plan=plan,
                sym_shapes=sym_shapes,
                sym_ids=sym_ids,
                uniform_constants=uniform_constants,
                static_offsets=static_offsets,
                table_offsets=table_offsets,
                mutable_static_steps=mutable_static_steps,
                dyn_slot_id=dyn_slot_id,
                smem_offsets=None,
                node_var=None,
                node_sym=None,
                node_invariant_widths=node_invariant_widths,
                fp16_dyn_steps=frozenset(fp16_dyn_steps),
                tmp_counter=tmp_sc,
                preamble=pre_sc,
            )
            kname = f"{prefix}step_{i}_{'rmax' if is_max else 'rscatter'}"
            dst_ptr_host = (
                f"reinterpret_cast<{ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
                if i in dyn_slot_id
                else f"reinterpret_cast<{ty}*>(ctx->static_arena + {static_offsets[i]}ULL)"
            )
            dst_ptr_dev = (
                f"reinterpret_cast<{ty}*>(dyn_arena + dyn_off_{dyn_slot_id[i]})"
                if i in dyn_slot_id
                else f"reinterpret_cast<{ty}*>(static_arena_mut + {static_offsets[i]}ULL)"
            )
            atomic_stmt = (
                f"gqc_atomic_max({dst_ptr_dev} + dst_flat, {val_sc});"
                if is_max
                else f"atomicAdd({dst_ptr_dev} + dst_flat, {val_sc});"
            )
            kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t src_count,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= src_count) return;
  {chr(10).join("  " + p for p in pre_sc)}
  {chr(10).join("  " + b for b in bounds_checks)}
  const int64_t dst_flat = {dst_flat};
  {atomic_stmt}
}}
""")
            if is_max and init_step is not None:
                pre_init: list[str] = []
                tmp_init = [0]
                init_val = _emit_device_read_expr(
                    init_step,
                    "idx",
                    plan=plan,
                    sym_shapes=sym_shapes,
                    sym_ids=sym_ids,
                    uniform_constants=uniform_constants,
                    static_offsets=static_offsets,
                    table_offsets=table_offsets,
                    mutable_static_steps=mutable_static_steps,
                    dyn_slot_id=dyn_slot_id,
                    smem_offsets=None,
                    node_var=None,
                    node_sym=None,
                    node_invariant_widths=node_invariant_widths,
                    fp16_dyn_steps=frozenset(fp16_dyn_steps),
                    tmp_counter=tmp_init,
                    preamble=pre_init,
                )
                init_kname = f"{prefix}step_{i}_rmax_init"
                kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {init_kname}(
    int64_t dst_count,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= dst_count) return;
  {chr(10).join("  " + p for p in pre_init)}
  ({dst_ptr_dev})[idx] = {init_val};
}}
""")
                init_launch = f"""const int init_blks = static_cast<int>((dst_cnt + 255LL) / 256LL);
      {init_kname}<<<init_blks, 256, 0, stream>>>(dst_cnt, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""
            else:
                init_launch = f"cudaMemsetAsync({dst_ptr_host}, 0, static_cast<size_t>(dst_cnt) * sizeof({ty}), stream);"
            src_cnt_expr = (
                f"{src_total.factor}LL"
                if src_total.sym is None
                else f"({src_total.factor}LL * ctx->sym_extents[{sym_ids[src_total.sym]}])"
            )
            dst_cnt_expr = (
                f"{dst_total.factor}LL"
                if dst_total.sym is None
                else f"({dst_total.factor}LL * ctx->sym_extents[{sym_ids[dst_total.sym]}])"
            )
            if can_csr_seg:
                w_sc = int(src_total.factor)
                pre_csr_val: list[str] = []
                tmp_csr = [0]
                val_csr = _emit_device_read_expr(
                    src_step,
                    "idx",
                    plan=plan,
                    sym_shapes=sym_shapes,
                    sym_ids=sym_ids,
                    uniform_constants=uniform_constants,
                    static_offsets=static_offsets,
                    table_offsets=table_offsets,
                    mutable_static_steps=mutable_static_steps,
                    dyn_slot_id=dyn_slot_id,
                    smem_offsets=None,
                    node_var=None,
                    node_sym=None,
                    node_invariant_widths=node_invariant_widths,
                    fp16_dyn_steps=frozenset(fp16_dyn_steps),
                    tmp_counter=tmp_csr,
                    preamble=pre_csr_val,
                )
                if is_max and init_step is not None:
                    pre_csr_init: list[str] = []
                    tmp_ci = [0]
                    csr_init_val = _emit_device_read_expr(
                        init_step,
                        "tid",
                        plan=plan,
                        sym_shapes=sym_shapes,
                        sym_ids=sym_ids,
                        uniform_constants=uniform_constants,
                        static_offsets=static_offsets,
                        table_offsets=table_offsets,
                        mutable_static_steps=mutable_static_steps,
                        dyn_slot_id=dyn_slot_id,
                        smem_offsets=None,
                        node_var=None,
                        node_sym=None,
                        node_invariant_widths=node_invariant_widths,
                        fp16_dyn_steps=frozenset(fp16_dyn_steps),
                        tmp_counter=tmp_ci,
                        preamble=pre_csr_init,
                    )
                    csr_init_block = "\n  ".join(
                        [*pre_csr_init, f"{ty} acc = {csr_init_val};"]
                    )
                    csr_upd = (
                        f"const {ty} v_csr = {val_csr}; if (v_csr > acc) acc = v_csr;"
                    )
                else:
                    csr_init_block = f"{ty} acc = {_zero(dtype)};"
                    csr_upd = f"acc += ({val_csr});"
                csr_kname = f"{kname}_csr"
                use_warp_csr_sc = (not is_max) and (1 <= w_sc <= 8)
                if use_warp_csr_sc:
                    k_sub_w = 32 // w_sc
                    k_active = k_sub_w * w_sc
                    # Exact O(ceil(log2(kSubW))) warp-shuffle tree across edge groups 0..kSubW-1
                    shfl_lines: list[str] = []
                    rem_g = k_sub_w
                    while rem_g > 1:
                        stride_g = (rem_g + 1) // 2
                        active_recv = rem_g - stride_g
                        shfl_lines.append(
                            f"  {{ const {ty} v_sh = __shfl_down_sync(0xffffffffu, acc, {stride_g * w_sc});"
                            f" if (eg < {active_recv}) acc += v_sh; }}"
                        )
                        rem_g = stride_g
                    col_expr = "0" if w_sc == 1 else f"(lane % {w_sc})"
                    eg_expr = "lane" if w_sc == 1 else f"(lane / {w_sc})"
                    lane_guard = "" if k_active == 32 else f"if (lane < {k_active}) "
                    kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {csr_kname}(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  constexpr int64_t kW = {w_sc}LL;
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 8 + warp_in_blk;
  if (row >= n_nodes) return;
  const int col = {col_expr};
  const int eg = {eg_expr};
  const int32_t beg = __ldg(d_row_ptr + row);
  const int32_t end = __ldg(d_row_ptr + row + 1);
  {ty} acc = {_zero(dtype)};
  {lane_guard}for (int32_t e = beg + eg; e < end; e += {k_sub_w}) {{
    const int64_t idx = static_cast<int64_t>(e) * kW + col;
    {chr(10).join("    " + p for p in pre_csr_val)}
    {csr_upd}
  }}
{chr(10).join(shfl_lines)}
  if (lane < {w_sc}) ({dst_ptr_dev})[static_cast<int64_t>(row) * kW + lane] = acc;
}}
""")
                    csr_blks_stmt = "const int blks_csr = static_cast<int>((static_cast<int64_t>(ctx->csr.n_nodes) + 7LL) / 8LL);"
                else:
                    kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {csr_kname}(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  constexpr int64_t kW = {w_sc}LL;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(n_nodes) * kW;
  if (tid >= total) return;
  const int32_t row = static_cast<int32_t>(tid / kW);
  const int64_t col = tid - static_cast<int64_t>(row) * kW;
  const int32_t beg = __ldg(d_row_ptr + row);
  const int32_t end = __ldg(d_row_ptr + row + 1);
  {csr_init_block}
  for (int32_t e = beg; e < end; ++e) {{
    const int64_t idx = static_cast<int64_t>(e) * kW + col;
    {chr(10).join("    " + p for p in pre_csr_val)}
    {csr_upd}
  }}
  ({dst_ptr_dev})[tid] = acc;
}}
""")
                    csr_blks_stmt = "const int blks_csr = static_cast<int>((dst_cnt + 255LL) / 256LL);"
                n_sid_csr = sym_ids["N"]
                sc_w = (
                    (dyn_slot_id[i],)
                    if i in dyn_slot_id
                    else (("static", static_offsets[i]),)
                )
                sc_r = tuple(
                    {
                        *(sl for sl in sorted_sl if sl != dyn_slot_id.get(i)),
                        *_static_read_keys(dep_roots),
                    }
                )
                _add_eval(
                    f"""  {{
    const int64_t dst_cnt = {dst_cnt_expr};
    if (ctx->csr.d_row_ptr != nullptr && ctx->csr.n_nodes == ctx->sym_extents[{n_sid_csr}]) {{
      if (dst_cnt > 0) {{
        {csr_blks_stmt}
        {csr_kname}<<<blks_csr, 256, 0, stream>>>(ctx->csr.n_nodes, ctx->csr.d_row_ptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
      }}
    }} else {{
      if (dst_cnt > 0) {{
        {init_launch}
      }}
      const int64_t src_cnt = {src_cnt_expr};
      if (src_cnt > 0 && dst_cnt > 0) {{
        const int blks = static_cast<int>((src_cnt + 255LL) / 256LL);
        {kname}<<<blks, 256, 0, stream>>>(src_cnt, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
      }}
    }}
  }}""",
                    i,
                    i,
                    sc_w,
                    sc_r,
                    force_lane0=(i not in dyn_slot_id),
                )
            else:
                sc_w = (
                    (dyn_slot_id[i],)
                    if i in dyn_slot_id
                    else (("static", static_offsets[i]),)
                )
                sc_r = tuple(
                    {
                        *(sl for sl in sorted_sl if sl != dyn_slot_id.get(i)),
                        *_static_read_keys(dep_roots),
                    }
                )
                _add_eval(
                    f"""  {{
    const int64_t dst_cnt = {dst_cnt_expr};
    if (dst_cnt > 0) {{
      {init_launch}
    }}
    const int64_t src_cnt = {src_cnt_expr};
    if (src_cnt > 0 && dst_cnt > 0) {{
      const int blks = static_cast<int>((src_cnt + 255LL) / 256LL);
      {kname}<<<blks, 256, 0, stream>>>(src_cnt, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
    }}
  }}""",
                    i,
                    i,
                    sc_w,
                    sc_r,
                    force_lane0=(i not in dyn_slot_id),
                )
            continue

        # DFT-style warp/block-cooperative reduction for standalone reduce steps with
        # large static reduction extents (red_end >= 32), avoiding 1-thread serial loops
        # that starve GPU SMs when output count is small (e.g. N=384, red_end=1024).
        is_node_inv = i in node_invariant_widths
        is_load_time = (not is_dynamic_step[i]) and (not depends_on_dyn_input[i])
        if (
            node.op == "reduce"
            and dtype in ("float32", "float64")
            and not is_node_inv
            and not is_load_time
        ):
            child_r = step.inputs[0]
            src_s_r = sym_shapes[child_r]
            red_axes_r = tuple(node.attrs["axes"])
            red_shape_r = tuple(src_s_r[ax] for ax in red_axes_r)
            red_dim_r = _sym_product(red_shape_r)
            if red_dim_r.is_static and int(red_dim_r.factor) >= 32:
                ext_slots_r: set[int] = set()
                if i in dyn_slot_id:
                    ext_slots_r.add(dyn_slot_id[i])
                for d in (i, *_collect_virtual_deps(plan, i)):
                    for ch in plan.steps[d].inputs:
                        if ch in dyn_slot_id:
                            ext_slots_r.add(dyn_slot_id[ch])
                sorted_sl = sorted(ext_slots_r)
                sl_params = "".join(f", size_t dyn_off_{sl}" for sl in sorted_sl)
                sl_args = "".join(f", ctx->dyn_offsets[{sl}]" for sl in sorted_sl)
                sym_params = "".join(f", int64_t sym{k}" for k in range(len(sym_order)))
                sym_args = "".join(
                    f", ctx->sym_extents[{k}]" for k in range(len(sym_order))
                )
                out_c_r = [
                    _cuda_sym_coord("idx", sym_shapes[i], ax, sym_ids)
                    for ax in range(len(sym_shapes[i]))
                ]
                red_c_r = [
                    _cuda_sym_coord("red_r", red_shape_r, ax, sym_ids)
                    for ax in range(len(red_shape_r))
                ]
                red_set_r = set(red_axes_r)
                src_c_r: list[str] = []
                d_pos = r_pos = 0
                for ax in range(len(src_s_r)):
                    if ax in red_set_r:
                        src_c_r.append(red_c_r[r_pos])
                        r_pos += 1
                    else:
                        src_c_r.append(out_c_r[d_pos])
                        d_pos += 1
                sub_pre_r: list[str] = []
                contrib_r = _emit_device_read_expr(
                    child_r,
                    _cuda_sym_flat(src_c_r, src_s_r, sym_ids),
                    plan=plan,
                    sym_shapes=sym_shapes,
                    sym_ids=sym_ids,
                    uniform_constants=uniform_constants,
                    static_offsets=static_offsets,
                    table_offsets=table_offsets,
                    mutable_static_steps=mutable_static_steps,
                    dyn_slot_id=dyn_slot_id,
                    smem_offsets=None,
                    node_var=None,
                    node_sym=None,
                    node_invariant_widths=node_invariant_widths,
                    fp16_dyn_steps=frozenset(fp16_dyn_steps),
                    tmp_counter=[0],
                    preamble=sub_pre_r,
                )
                acc_dt_r = _accumulation_dtype(plan, i)
                acc_ty_r = _ctype(acc_dt_r)
                red_end_val = int(red_dim_r.factor)
                kname_r = f"{prefix}step_{i}_coop_red"
                if i in dyn_slot_id and i in fp16_dyn_steps and dtype == "float32":
                    out_store_r = f"reinterpret_cast<__half*>(dyn_arena + dyn_off_{dyn_slot_id[i]})[idx] = __float2half_rn({_cuda_cast('acc', acc_dt_r, dtype)});"
                elif i in dyn_slot_id:
                    out_store_r = f"reinterpret_cast<{ty}*>(dyn_arena + dyn_off_{dyn_slot_id[i]})[idx] = {_cuda_cast('acc', acc_dt_r, dtype)};"
                else:
                    out_store_r = f"reinterpret_cast<{ty}*>(static_arena_mut + {static_offsets[i]}ULL)[idx] = {_cuda_cast('acc', acc_dt_r, dtype)};"
                cnt_expr = (
                    f"{total_sym.factor}LL"
                    if total_sym.sym is None
                    else f"({total_sym.factor}LL * ctx->sym_extents[{sym_ids[total_sym.sym]}])"
                )
                if red_end_val >= 512:
                    # 1 block (128 threads = 4 warps) per output element.
                    kernel_defs.append(f"""
__global__ void __launch_bounds__(128) {kname_r}(
    int64_t count,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  const int64_t idx = static_cast<int64_t>(blockIdx.x);
  if (idx >= count) return;
  {acc_ty_r} acc = {_zero(acc_dt_r)};
  for (int64_t red_r = threadIdx.x; red_r < {red_end_val}LL; red_r += 128LL) {{
    {chr(10).join("    " + p for p in sub_pre_r)}
    acc += {_cuda_cast(contrib_r, dtype, acc_dt_r)};
  }}
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  __shared__ {acc_ty_r} sm_w[4];
  if ((threadIdx.x & 31) == 0) sm_w[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x < 4) {{
    acc = sm_w[threadIdx.x];
#pragma unroll
    for (int off = 2; off > 0; off >>= 1) acc += __shfl_down_sync(0xfu, acc, off);
    if (threadIdx.x == 0) {{
      {out_store_r}
    }}
  }}
}}
""")
                    cr_stmt = f"""  {{
    const int64_t cnt = {cnt_expr};
    if (cnt > 0) {{
      {kname_r}<<<static_cast<int>(cnt), 128, 0, stream>>>(cnt, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
    }}
  }}"""
                else:
                    # 1 warp (32 threads) per output element, 8 outputs per 256-thread block.
                    kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname_r}(
    int64_t count,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  const int64_t idx = (static_cast<int64_t>(blockIdx.x) << 3) + (threadIdx.x >> 5);
  if (idx >= count) return;
  const int lane = threadIdx.x & 31;
  {acc_ty_r} acc = {_zero(acc_dt_r)};
  for (int64_t red_r = lane; red_r < {red_end_val}LL; red_r += 32LL) {{
    {chr(10).join("    " + p for p in sub_pre_r)}
    acc += {_cuda_cast(contrib_r, dtype, acc_dt_r)};
  }}
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (lane == 0) {{
    {out_store_r}
  }}
}}
""")
                    cr_stmt = f"""  {{
    const int64_t cnt = {cnt_expr};
    if (cnt > 0) {{
      const int blks = static_cast<int>((cnt + 7LL) / 8LL);
      {kname_r}<<<blks, 256, 0, stream>>>(cnt, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
    }}
  }}"""
                if i in topo_invariant_steps:
                    topo_eval_stmts.append(cr_stmt)
                else:
                    cr_w = (
                        (dyn_slot_id[i],)
                        if i in dyn_slot_id
                        else (("static", static_offsets[i]),)
                    )
                    cr_r = tuple(
                        {
                            *(sl for sl in sorted_sl if sl != dyn_slot_id.get(i)),
                            *_static_read_keys((i,)),
                        }
                    )
                    _add_eval(
                        cr_stmt, i, i, cr_w, cr_r, force_lane0=(i not in dyn_slot_id)
                    )
                continue

        # General standalone 1D kernel for any remaining TensorIR primitive.
        ext_slots_g: set[int] = set()
        if i in dyn_slot_id:
            ext_slots_g.add(dyn_slot_id[i])
        for d in (i, *_collect_virtual_deps(plan, i)):
            for ch in plan.steps[d].inputs:
                if ch in dyn_slot_id:
                    ext_slots_g.add(dyn_slot_id[ch])
        sorted_sl = sorted(ext_slots_g)
        sl_params = "".join(f", size_t dyn_off_{sl}" for sl in sorted_sl)
        sl_args = "".join(f", ctx->dyn_offsets[{sl}]" for sl in sorted_sl)
        sym_params = "".join(f", int64_t sym{k}" for k in range(len(sym_order)))
        sym_args = "".join(f", ctx->sym_extents[{k}]" for k in range(len(sym_order)))
        is_node_inv = i in node_invariant_widths
        pre_g, val_g = _emit_step_compute_stmt(
            i,
            "idx",
            plan=plan,
            sym_shapes=sym_shapes,
            sym_ids=sym_ids,
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            table_offsets=table_offsets,
            mutable_static_steps=mutable_static_steps,
            dyn_slot_id=dyn_slot_id,
            smem_offsets=None,
            node_var="0LL" if is_node_inv else None,
            node_sym="N" if is_node_inv else None,
            node_invariant_widths=node_invariant_widths,
            fp16_dyn_steps=frozenset(fp16_dyn_steps),
        )
        kname = f"{prefix}step_{i}_gen"
        if i in dyn_slot_id and i in fp16_dyn_steps and dtype == "float32":
            out_store = f"reinterpret_cast<__half*>(dyn_arena + dyn_off_{dyn_slot_id[i]})[idx] = __float2half_rn({val_g});"
        elif i in dyn_slot_id:
            out_store = f"reinterpret_cast<{ty}*>(dyn_arena + dyn_off_{dyn_slot_id[i]})[idx] = {val_g};"
        else:
            out_store = f"reinterpret_cast<{ty}*>(static_arena_mut + {static_offsets[i]}ULL)[idx] = {val_g};"
        kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t count,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  {chr(10).join("  " + p for p in pre_g)}
  {out_store}
}}
""")
        cnt_expr = (
            f"{node_invariant_widths[i]}LL"
            if is_node_inv
            else (
                f"{total_sym.factor}LL"
                if total_sym.sym is None
                else f"({total_sym.factor}LL * ctx->sym_extents[{sym_ids[total_sym.sym]}])"
            )
        )
        is_load_time = (not is_dynamic_step[i]) and (not depends_on_dyn_input[i])
        if is_load_time:
            zero_syms = "".join(", 0LL" for _ in range(len(sym_order)))
            load_time_stmts.append(f"""  {{
    const int64_t cnt = {cnt_expr};
    if (cnt > 0) {{
      const int blks = static_cast<int>((cnt + 255LL) / 256LL);
      {kname}<<<blks, 256>>>(cnt, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{zero_syms});
    }}
  }}""")
        else:
            gen_stmt = f"""  {{
    const int64_t cnt = {cnt_expr};
    if (cnt > 0) {{
      const int blks = static_cast<int>((cnt + 255LL) / 256LL);
      {kname}<<<blks, 256, 0, stream>>>(cnt, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
    }}
  }}"""
            if i in topo_invariant_steps:
                topo_eval_stmts.append(gen_stmt)
            else:
                g_w = (
                    (dyn_slot_id[i],)
                    if i in dyn_slot_id
                    else (("static", static_offsets[i]),)
                )
                g_r = tuple(
                    {
                        *(sl for sl in sorted_sl if sl != dyn_slot_id.get(i)),
                        *_static_read_keys((i,)),
                    }
                )
                _add_eval(gen_stmt, i, i, g_w, g_r, force_lane0=(i not in dyn_slot_id))

    # 7b. Shared DFT+MLIP 4-Stream Parallel CUDA DAG scheduling (cuda_dag_schedule.py):
    #     Fans out hazard-free dynamic ops onto 4 CUDA streams with exact RAW/WAR/WAW
    #     event synchronization so both direct execution and CUDA Graph capture run as
    #     a hardware-parallel DAG. Extends dynamic_arena lifetimes across concurrent
    #     cross-lane ops so first-fit lifetime packing is 100% alias-free.
    dag_sched = schedule_cuda_dag_lanes(
        eval_dag_ops, n_lanes=4, n_events=256, min_ops=128
    )
    has_dag_lanes = dag_sched.has_parallel_lanes
    if has_dag_lanes:
        lane_ops_hist: list[list[int]] = [[] for _ in range(4)]
        for op_item in eval_dag_ops:
            op_id = op_item.op_id
            lb = dag_sched.lane_of[op_id]
            clk = dag_sched.step_clock[op_id]
            b_end = eval_step_ranges[op_id][1]
            for la in range(4):
                if la == lb:
                    continue
                sync_ord = clk[la]
                for prev_id in reversed(lane_ops_hist[la]):
                    if dag_sched.ord_of[prev_id] <= sync_ord:
                        break
                    prev_op = eval_dag_ops[prev_id]
                    for sl in (*prev_op.reads, *prev_op.writes):
                        if isinstance(sl, int):
                            sid_s, bpu_s, f_s, l_s = dyn_slot_specs[sl]
                            if b_end > l_s:
                                dyn_slot_specs[sl] = (sid_s, bpu_s, f_s, b_end)
            lane_ops_hist[lb].append(op_id)

        dag_eval_stmts: list[str] = [
            "  cudaStream_t lanes[4] = {stream, ctx->dag_streams[0], ctx->dag_streams[1], ctx->dag_streams[2]};",
            "  cudaEventRecord(ctx->dag_events[0], lanes[0]);",
            "  for (int _s = 1; _s < 4; ++_s) cudaStreamWaitEvent(lanes[_s], ctx->dag_events[0], 0);",
        ]
        for op_id, stmt in enumerate(eval_stmts):
            lane = dag_sched.lane_of[op_id]
            for pred_id in dag_sched.waits_before[op_id]:
                ev_idx = dag_sched.event_slot[pred_id]
                dag_eval_stmts.append(
                    f"  cudaStreamWaitEvent(lanes[{lane}], ctx->dag_events[{ev_idx}], 0);"
                )
            if lane > 0:
                stmt_emit = stmt.replace(", stream>>>", f", lanes[{lane}]>>>").replace(
                    ", stream);", f", lanes[{lane}]);"
                )
            else:
                stmt_emit = stmt
            dag_eval_stmts.append(stmt_emit)
            if op_id in dag_sched.event_slot:
                ev_idx = dag_sched.event_slot[op_id]
                dag_eval_stmts.append(
                    f"  cudaEventRecord(ctx->dag_events[{ev_idx}], lanes[{lane}]);"
                )
        dag_eval_stmts.append(
            "  for (int _s = 1; _s < 4; ++_s) {\n"
            "    cudaEventRecord(ctx->dag_events[_s], lanes[_s]);\n"
            "    cudaStreamWaitEvent(lanes[0], ctx->dag_events[_s], 0);\n"
            "  }"
        )
        final_eval_stmts = dag_eval_stmts
    else:
        final_eval_stmts = eval_stmts

    dag_ctx_fields = (
        "  cudaStream_t dag_streams[3] = {nullptr, nullptr, nullptr};\n"
        "  cudaEvent_t dag_events[256] = {};\n"
        if has_dag_lanes
        else ""
    )
    dag_create_code = (
        "  for (int _s = 0; _s < 3; ++_s) {\n"
        "    if (cudaStreamCreateWithFlags(&ctx->dag_streams[_s], cudaStreamNonBlocking) != cudaSuccess) {\n"
        f"      {prefix}cuda_destroy(ctx);\n"
        "      return nullptr;\n"
        "    }\n"
        "  }\n"
        "  for (int _e = 0; _e < 256; ++_e) {\n"
        "    if (cudaEventCreateWithFlags(&ctx->dag_events[_e], cudaEventDisableTiming) != cudaSuccess) {\n"
        f"      {prefix}cuda_destroy(ctx);\n"
        "      return nullptr;\n"
        "    }\n"
        "  }\n"
        if has_dag_lanes
        else ""
    )
    dag_destroy_code = (
        "  for (int _e = 0; _e < 256; ++_e) {\n"
        "    if (ctx->dag_events[_e]) cudaEventDestroy(ctx->dag_events[_e]);\n"
        "  }\n"
        "  for (int _s = 0; _s < 3; ++_s) {\n"
        "    if (ctx->dag_streams[_s]) cudaStreamDestroy(ctx->dag_streams[_s]);\n"
        "  }\n"
        if has_dag_lanes
        else ""
    )

    # 8. Assemble static/weight upload & FP16 conversion tables.
    static_copy_init = ",\n  ".join(
        f"{{{e['arena_offset']}ULL, {e['blob_offset']}ULL, {e['nbytes']}ULL, 0}}"
        for e in static_entries
    )
    weight_copy_init = ",\n  ".join(
        f"{{{e['arena_offset']}ULL, {e['blob_offset']}ULL, {e['blob_nbytes']}ULL, {1 if e['storage_dtype'] == 'float16' else 0}}}"
        for e in weight_entries
    )
    all_copy_inits = ",\n  ".join(x for x in (static_copy_init, weight_copy_init) if x)
    n_copy_entries = len(static_entries) + len(weight_entries)

    fp16_conv_stmts = []
    for ch, (off16, elems) in sorted(fp16_weight_map.items()):
        fp16_conv_stmts.append(
            f"  {prefix}cast_f32_to_f16_vec<<<static_cast<int>(({elems}LL + 1023LL) / 1024LL), 256>>>("
            f"reinterpret_cast<const float*>(ctx->static_arena + {static_offsets[ch]}ULL), "
            f"reinterpret_cast<__half*>(ctx->fp16_weights_arena + {off16}ULL), {elems}LL);"
        )

    dyn_spec_init = ",\n  ".join(
        f"{{{sid}, {bpu}ULL, {first}, {last}}}"
        for sid, bpu, first, last in dyn_slot_specs
    )
    pub_slot_init = ",\n  ".join(
        f"{{{1 if is_d else 0}, {val}ULL, {nb}ULL}}" for is_d, val, nb in public_slots
    )

    n_sym_id = sym_ids.get("N", -1)
    if use_fp16_gemm and (fp16_scratch_by_sym or fp16_scratch_static > 0):
        need_lines = [
            f"  size_t fp16_need = {fp16_scratch_static}ULL * sizeof(__half);"
        ]
        for m_sid, factor in sorted(fp16_scratch_by_sym.items()):
            need_lines.append(
                f"  fp16_need = std::max<size_t>(fp16_need, (static_cast<size_t>(ctx->sym_extents[{m_sid}]) * static_cast<size_t>({factor}ULL) + {fp16_scratch_pad}ULL) * sizeof(__half));"
            )
        need_lines.extend(
            [
                f"  peak = (peak + {ALIGNMENT - 1}ULL) & ~{ALIGNMENT - 1}ULL;",
                "  ctx->fp16_scratch_offset = peak;",
                "  peak += fp16_need;",
            ]
        )
        fp16_scratch_code = "\n".join(need_lines)
    else:
        fp16_scratch_code = "  ctx->fp16_scratch_offset = 0ULL;"

    mlp_scratch_code = (
        f"  if (ctx->sym_extents[{n_sym_id}] > 1536) {{\n"
        f"    const size_t bstr = ((static_cast<size_t>(ctx->sym_extents[{n_sym_id}]) * {mlp_scratch_width}ULL * sizeof(float)) + 255ULL) & ~255ULL;\n"
        f"    peak = (peak + {ALIGNMENT - 1}ULL) & ~{ALIGNMENT - 1}ULL;\n"
        f"    ctx->mlp_scratch_offset = peak;\n"
        f"    peak += {mlp_scratch_bufs}ULL * bstr;\n"
        f"  }} else {{\n"
        f"    ctx->mlp_scratch_offset = 0ULL;\n"
        f"  }}"
        if (mlp_match is not None and mlp_scratch_bufs > 0 and n_sym_id >= 0)
        else "  ctx->mlp_scratch_offset = 0ULL;"
    )

    scaled_bilinear_defs = emit_scaled_bilinear(
        "gqc_sb_f32_", dtype="float32", atomic_error=False
    ) + emit_scaled_bilinear("gqc_sb_f64_", dtype="float64", atomic_error=False)

    cuda_source = f"""// Auto-generated by GenerativeQC TensorIR Dynamic CUDA AOT Emitter.
// Zero LibTorch dependencies; compiles with nvcc -lcublas.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>

namespace {{

__device__ __forceinline__ float finite(float value, int* error, int node) {{
  if (!isfinite(value)) {{
    if (*error == 0) *error = -(node + 1);
    return 0.0f;
  }}
  return value;
}}
__device__ __forceinline__ double finite(double value, int* error, int node) {{
  if (!isfinite(value)) {{
    if (*error == 0) *error = -(node + 1);
    return 0.0;
  }}
  return value;
}}
{scaled_bilinear_defs}
__device__ __forceinline__ float gqc_safe_div(float a, float b) {{
  return (b == 0.0f) ? 0.0f : __fdividef(a, b);
}}
__device__ __forceinline__ double gqc_safe_div(double a, double b) {{
  return (b == 0.0) ? 0.0 : (a / b);
}}
__device__ __forceinline__ float gqc_scaled_bilinear(
    float a, float b, float c, float d, float e, float f) {{
  int err = 0;
  return gqc_sb_f32_scaled_bilinear(a, b, c, d, e, f, &err, 0);
}}
__device__ __forceinline__ double gqc_scaled_bilinear(
    double a, double b, double c, double d, double e, double f) {{
  int err = 0;
  return gqc_sb_f64_scaled_bilinear(a, b, c, d, e, f, &err, 0);
}}
__device__ __forceinline__ float gqc_sb_half(float a, float b, float e, float f) {{
  if (a == 0.0f || b == 0.0f || e == 0.0f || f == 0.0f) return 0.0f;
  const float q = gqc_safe_div(a, e) * gqc_safe_div(b, f);
  return isfinite(q) ? q : gqc_scaled_bilinear(a, b, 0.0f, 0.0f, e, f);
}}
__device__ __forceinline__ double gqc_sb_half(double a, double b, double e, double f) {{
  if (a == 0.0 || b == 0.0 || e == 0.0 || f == 0.0) return 0.0;
  const double q = gqc_safe_div(a, e) * gqc_safe_div(b, f);
  return isfinite(q) ? q : gqc_scaled_bilinear(a, b, 0.0, 0.0, e, f);
}}
__device__ __forceinline__ float gqc_atomic_max(float* addr, float val) {{
  int* addr_i = reinterpret_cast<int*>(addr);
  int old_i = *addr_i;
  int assumed_i;
  do {{
    assumed_i = old_i;
    const float old_f = __int_as_float(assumed_i);
    if (!(val > old_f)) break;
    old_i = atomicCAS(addr_i, assumed_i, __float_as_int(val));
  }} while (assumed_i != old_i);
  return __int_as_float(old_i);
}}
__device__ __forceinline__ double gqc_atomic_max(double* addr, double val) {{
  unsigned long long* addr_ull = reinterpret_cast<unsigned long long*>(addr);
  unsigned long long old_ull = *addr_ull;
  unsigned long long assumed_ull;
  do {{
    assumed_ull = old_ull;
    const double old_d = __longlong_as_double(static_cast<long long>(assumed_ull));
    if (!(val > old_d)) break;
    old_ull = atomicCAS(
        addr_ull,
        assumed_ull,
        static_cast<unsigned long long>(__double_as_longlong(val)));
  }} while (assumed_ull != old_ull);
  return __longlong_as_double(static_cast<long long>(old_ull));
}}
__device__ __forceinline__ int64_t gqc_atomic_max(int64_t* addr, int64_t val) {{
  unsigned long long* addr_ull = reinterpret_cast<unsigned long long*>(addr);
  unsigned long long old_ull = *addr_ull;
  unsigned long long assumed_ull;
  do {{
    assumed_ull = old_ull;
    const int64_t old_v = static_cast<int64_t>(assumed_ull);
    if (!(val > old_v)) break;
    old_ull = atomicCAS(addr_ull, assumed_ull, static_cast<unsigned long long>(val));
  }} while (assumed_ull != old_ull);
  return static_cast<int64_t>(old_ull);
}}

__global__ void __launch_bounds__(256) {prefix}cast_f32_to_f16_vec(
    const float* __restrict__ src, __half* __restrict__ dst, int64_t n) {{
  const int64_t i4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t base = i4 * 4LL;
  if (base + 3LL < n) {{
    const float4 v = *reinterpret_cast<const float4*>(src + base);
    __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
    __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&h0);
    u.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(dst + base) = u;
  }} else {{
    for (int64_t j = base; j < n && j < base + 4LL; ++j) {{
      dst[j] = __float2half_rn(src[j]);
    }}
  }}
}}

inline float gqc_f16_to_f32_host(uint16_t h) {{
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0;
  if (exp == 0) {{
    if (mant != 0) {{
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x0400u) == 0) {{ m <<= 1; --e; }}
      m &= 0x03FFu;
      bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }} else {{
      bits = sign;
    }}
  }} else if (exp == 31) {{
    bits = sign | 0x7F800000u | (mant << 13);
  }} else {{
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }}
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}}

struct {prefix}CopySpec {{
  size_t arena_off;
  size_t blob_off;
  size_t blob_nbytes;
  int is_fp16_src;
}};

struct {prefix}DynSpec {{
  int sym_id;
  size_t bytes_per_unit;
  int first_step;
  int last_step;
}};

struct {prefix}PubSlot {{
  int is_dyn;
  size_t off_or_id;
  size_t static_nbytes;
}};

static constexpr size_t {prefix}kStaticArenaBytes = {static_arena_bytes}ULL;
static constexpr size_t {prefix}kWeightsBlobBytes = {blob_cursor}ULL;
static constexpr size_t {prefix}kFp16WeightsBytes = {fp16_weights_bytes}ULL;
static constexpr size_t {prefix}kMlpWtArenaBytes = {mlp_wt_bytes}ULL;
static constexpr size_t {prefix}kCsrSplineArenaBytes = {csr_spline_bytes}ULL;
static constexpr int {prefix}kNumSyms = {len(sym_order)};
static constexpr int {prefix}kNumDynSlots = {len(dyn_slot_specs)};
static constexpr int {prefix}kNumPubSlots = {len(public_slots)};
static constexpr int {prefix}kNumCopyEntries = {n_copy_entries};

static const {prefix}CopySpec {prefix}kCopySpecs[{max(1, n_copy_entries)}] = {{
  {all_copy_inits or "{0ULL, 0ULL, 0ULL, 0}"}
}};

static const {prefix}DynSpec {prefix}kDynSpecs[{max(1, len(dyn_slot_specs))}] = {{
  {dyn_spec_init or "{0, 0ULL, 0, 0}"}
}};

static const {prefix}PubSlot {prefix}kPubSlots[{max(1, len(public_slots))}] = {{
  {pub_slot_init or "{0, 0ULL, 0ULL}"}
}};

}} // namespace

{chr(10).join(kernel_defs)}

struct {prefix}CsrBinding {{
  const int32_t* d_row_ptr = nullptr;
  const int32_t* d_col_idx = nullptr;
  const float4* d_x4 = nullptr;
  const float* d_edge_vec = nullptr;
  const int32_t* d_dst_type = nullptr;
  const int32_t* d_src_type_e = nullptr;
  int32_t n_nodes = 0;
  int32_t n_edges = 0;
  float* d_f_f32 = nullptr;
  double* d_virial6 = nullptr;
  int32_t compute_virial = 0;
  int32_t act_p = 0;
  int32_t act_types[4] = {{0, 0, 0, 0}};
}};

struct {prefix}CudaContext {{
  cublasHandle_t cublas = nullptr;
  uint8_t* static_arena = nullptr;
  uint8_t* fp16_weights_arena = nullptr;
  uint8_t* mlp_wt_arena = nullptr;
  uint8_t* csr_spline_arena = nullptr;
  uint8_t* dynamic_arena = nullptr;
  size_t dynamic_capacity = 0;
  int64_t sym_extents[{max(1, len(sym_order))}] = {{}};
  size_t dyn_offsets[{max(1, len(dyn_slot_specs))}] = {{}};
  size_t* d_dyn_offsets = nullptr;
  bool dyn_offsets_synced = false;
  uint64_t dyn_offsets_ver = 0;
  size_t fp16_scratch_offset = 0;
  size_t mlp_scratch_offset = 0;
  float mlp_b_out_host = 0.0f;
  float csr_rcut_sq_skip = 1.0e30f;
  {prefix}CsrBinding csr = {{}};
{dag_ctx_fields}  bool weights_loaded = false;
}};

static void {prefix}cuda_destroy({prefix}CudaContext* ctx);

static {prefix}CudaContext* {prefix}cuda_create() {{
  auto* ctx = new {prefix}CudaContext();
  if (cublasCreate(&ctx->cublas) != CUBLAS_STATUS_SUCCESS) {{
    delete ctx;
    return nullptr;
  }}
  if ({prefix}kStaticArenaBytes > 0) {{
    if (cudaMalloc(&ctx->static_arena, {prefix}kStaticArenaBytes) != cudaSuccess) {{
      cublasDestroy(ctx->cublas);
      delete ctx;
      return nullptr;
    }}
  }}
  if ({prefix}kFp16WeightsBytes > 0) {{
    if (cudaMalloc(&ctx->fp16_weights_arena, {prefix}kFp16WeightsBytes) != cudaSuccess) {{
      if (ctx->static_arena) cudaFree(ctx->static_arena);
      cublasDestroy(ctx->cublas);
      delete ctx;
      return nullptr;
    }}
  }}
  if ({prefix}kMlpWtArenaBytes > 0) {{
    if (cudaMalloc(&ctx->mlp_wt_arena, {prefix}kMlpWtArenaBytes) != cudaSuccess) {{
      if (ctx->fp16_weights_arena) cudaFree(ctx->fp16_weights_arena);
      if (ctx->static_arena) cudaFree(ctx->static_arena);
      cublasDestroy(ctx->cublas);
      delete ctx;
      return nullptr;
    }}
  }}
  if ({prefix}kCsrSplineArenaBytes > 0) {{
    if (cudaMalloc(&ctx->csr_spline_arena, {prefix}kCsrSplineArenaBytes) != cudaSuccess) {{
      if (ctx->mlp_wt_arena) cudaFree(ctx->mlp_wt_arena);
      if (ctx->fp16_weights_arena) cudaFree(ctx->fp16_weights_arena);
      if (ctx->static_arena) cudaFree(ctx->static_arena);
      cublasDestroy(ctx->cublas);
      delete ctx;
      return nullptr;
    }}
  }}
{mlp_create_setup}
  if (cudaMalloc(&ctx->d_dyn_offsets, static_cast<size_t>({max(1, len(dyn_slot_specs))}) * sizeof(size_t)) != cudaSuccess) {{
    {prefix}cuda_destroy(ctx);
    return nullptr;
  }}
{dag_create_code}  return ctx;
}}

static void {prefix}cuda_destroy({prefix}CudaContext* ctx) {{
  if (!ctx) return;
{dag_destroy_code}  if (ctx->d_dyn_offsets) cudaFree(ctx->d_dyn_offsets);
  if (ctx->dynamic_arena) cudaFree(ctx->dynamic_arena);
  if (ctx->csr_spline_arena) cudaFree(ctx->csr_spline_arena);
  if (ctx->mlp_wt_arena) cudaFree(ctx->mlp_wt_arena);
  if (ctx->fp16_weights_arena) cudaFree(ctx->fp16_weights_arena);
  if (ctx->static_arena) cudaFree(ctx->static_arena);
  if (ctx->cublas) cublasDestroy(ctx->cublas);
  delete ctx;
}}

static size_t {prefix}cuda_weights_bytes() {{
  return {prefix}kWeightsBlobBytes;
}}

static int {prefix}cuda_load_weights({prefix}CudaContext* ctx, const void* blob, size_t nbytes) {{
  if (!ctx || (nbytes > 0 && !blob) || nbytes != {prefix}kWeightsBlobBytes) return -1;
  std::vector<uint8_t> host_static({prefix}kStaticArenaBytes, 0);
  const uint8_t* src = reinterpret_cast<const uint8_t*>(blob);
  for (int i = 0; i < {prefix}kNumCopyEntries; ++i) {{
    const auto& c = {prefix}kCopySpecs[i];
    if (!c.is_fp16_src) {{
      std::memcpy(host_static.data() + c.arena_off, src + c.blob_off, c.blob_nbytes);
    }} else {{
      const size_t n = c.blob_nbytes / 2ULL;
      const uint16_t* hptr = reinterpret_cast<const uint16_t*>(src + c.blob_off);
      float* fptr = reinterpret_cast<float*>(host_static.data() + c.arena_off);
      for (size_t k = 0; k < n; ++k) fptr[k] = gqc_f16_to_f32_host(hptr[k]);
    }}
  }}
  if ({prefix}kStaticArenaBytes > 0) {{
    if (cudaMemcpy(ctx->static_arena, host_static.data(), {prefix}kStaticArenaBytes, cudaMemcpyHostToDevice) != cudaSuccess) {{
      return -2;
    }}
  }}
{chr(10).join(load_time_stmts)}
{chr(10).join(fp16_conv_stmts)}
  if (cudaDeviceSynchronize() != cudaSuccess) return -3;
  ctx->weights_loaded = true;
  return 0;
}}

static int {prefix}cuda_prepare({prefix}CudaContext* ctx, const int64_t* sym_extents, int n_syms) {{
  if (!ctx || !sym_extents || n_syms != {prefix}kNumSyms) return -1;
  for (int k = 0; k < {prefix}kNumSyms; ++k) {{
    if (sym_extents[k] < 0) return -2;
    ctx->sym_extents[k] = sym_extents[k];
  }}
  // Deterministic 256-byte aligned first-fit lifetime packing.
  struct Interval {{ int last; size_t off; size_t sz; }};
  struct Block {{ size_t off; size_t sz; }};
  std::vector<Interval> live;
  std::vector<Block> free_b;
  size_t peak = 0;
  size_t prev_offs[{max(1, len(dyn_slot_specs))}];
  std::memcpy(prev_offs, ctx->dyn_offsets, sizeof(prev_offs));
  for (int i = 0; i < {prefix}kNumDynSlots; ++i) {{
    const auto& sp = {prefix}kDynSpecs[i];
    const int cur_step = sp.first_step;
    size_t write_idx = 0;
    for (size_t k = 0; k < live.size(); ++k) {{
      if (live[k].last < cur_step) {{
        free_b.push_back({{live[k].off, live[k].sz}});
      }} else {{
        live[write_idx++] = live[k];
      }}
    }}
    live.resize(write_idx);
    if (free_b.size() > 1) {{
      std::sort(free_b.begin(), free_b.end(), [](const Block& a, const Block& b) {{ return a.off < b.off; }});
      size_t m = 0;
      for (size_t k = 1; k < free_b.size(); ++k) {{
        if (free_b[m].off + free_b[m].sz == free_b[k].off) free_b[m].sz += free_b[k].sz;
        else free_b[++m] = free_b[k];
      }}
      free_b.resize(m + 1);
    }}
    const size_t raw_sz = static_cast<size_t>(ctx->sym_extents[sp.sym_id]) * sp.bytes_per_unit;
    const size_t aligned = (raw_sz + 255ULL) & ~255ULL;
    size_t chosen = 0;
    bool found = false;
    for (size_t k = 0; k < free_b.size(); ++k) {{
      if (free_b[k].sz >= aligned) {{
        chosen = free_b[k].off;
        if (free_b[k].sz == aligned) free_b.erase(free_b.begin() + k);
        else {{ free_b[k].off += aligned; free_b[k].sz -= aligned; }}
        found = true;
        break;
      }}
    }}
    if (!found) {{
      chosen = peak;
      peak += aligned;
    }}
    ctx->dyn_offsets[i] = chosen;
    live.push_back({{sp.last_step, chosen, aligned}});
  }}
{fp16_scratch_code}
{mlp_scratch_code}
  if (peak > ctx->dynamic_capacity) {{
    if (ctx->dynamic_arena) cudaFree(ctx->dynamic_arena);
    ctx->dynamic_arena = nullptr;
    ctx->dynamic_capacity = 0;
    const size_t alloc_bytes = peak + (peak >> 3) + 4096ULL;
    if (cudaMalloc(&ctx->dynamic_arena, alloc_bytes) != cudaSuccess) return -3;
    ctx->dynamic_capacity = alloc_bytes;
  }}
  if (!ctx->dyn_offsets_synced || std::memcmp(prev_offs, ctx->dyn_offsets, sizeof(prev_offs)) != 0) {{
    if (cudaMemcpy(ctx->d_dyn_offsets, ctx->dyn_offsets, sizeof(prev_offs), cudaMemcpyHostToDevice) != cudaSuccess) return -4;
    ctx->dyn_offsets_synced = true;
    ctx->dyn_offsets_ver++;
  }}
  return 0;
}}

static void* {prefix}cuda_slot_ptr({prefix}CudaContext* ctx, int slot_id) {{
  if (!ctx || slot_id < 0 || slot_id >= {prefix}kNumPubSlots) return nullptr;
  const auto& ps = {prefix}kPubSlots[slot_id];
  if (ps.is_dyn) return ctx->dynamic_arena + ctx->dyn_offsets[ps.off_or_id];
  return ctx->static_arena + ps.off_or_id;
}}

static void {prefix}cuda_set_csr_binding({prefix}CudaContext* ctx, const {prefix}CsrBinding& binding) {{
  if (ctx) ctx->csr = binding;
}}

static int {prefix}cuda_topo_eval({prefix}CudaContext* ctx, cudaStream_t stream) {{
  if (!ctx || !ctx->weights_loaded) return -1;
{chr(10).join(topo_eval_stmts)}
  return 0;
}}

static void {prefix}cuda_pin_l2_cache({prefix}CudaContext* ctx, cudaStream_t stream) {{
#if CUDART_VERSION >= 11000
  if constexpr ({prefix}kCsrSplineArenaBytes > 0ULL) {{
    if (!ctx || !ctx->csr_spline_arena) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    int max_win = 0;
    if (cudaDeviceGetAttribute(&max_win, cudaDevAttrMaxAccessPolicyWindowSize, dev) != cudaSuccess) return;
    const size_t win_bytes = {prefix}kCsrSplineArenaBytes;
    if (max_win <= 0 || win_bytes > static_cast<size_t>(max_win)) return;
    cudaStreamAttrValue attr = {{}};
    attr.accessPolicyWindow.base_ptr = ctx->csr_spline_arena;
    attr.accessPolicyWindow.num_bytes = win_bytes;
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
  }} else {{
    (void)ctx;
    (void)stream;
  }}
#else
  (void)ctx;
  (void)stream;
#endif
}}

static int {prefix}cuda_eval({prefix}CudaContext* ctx, cudaStream_t stream, bool run_topo = true) {{
  if (!ctx || !ctx->weights_loaded) return -1;
  if (run_topo) {{
    {prefix}cuda_topo_eval(ctx, stream);
  }}
  cublasSetStream(ctx->cublas, stream);
{chr(10).join(final_eval_stmts)}
  return 0;
}}

{extra_cuda}
"""

    manifest = {
        "format": "gqc-tensor-cuda-dynamic-v1",
        "prefix": prefix,
        "gemm_precision": gemm_precision,
        "symbol_order": list(sym_order),
        "trace_extents": dict(trace_extents),
        "static_arena_bytes": int(static_arena_bytes),
        "fp16_weights_bytes": int(fp16_weights_bytes),
        "dyn_slot_count": len(dyn_slot_specs),
        "cublas_gemm_count": len(gemm_steps),
        "node_local_region_count": len(node_regions),
        "dag_parallel_lanes": int(
            len(set(dag_sched.lane_of.values())) if has_dag_lanes else 1
        ),
        "csr_edge_fused": (csr_match is not None) or (bss_inline_match is not None),
        "bilinear_spline_scatter_count": len(bss_matches),
        "bss_inline_edge_fused": bss_inline_match is not None,
        "fused_fp32_mlp": mlp_match is not None,
        "dynamic_inputs": dynamic_inputs,
        "outputs": outputs_meta,
        "weights_bin": {
            "nbytes": int(blob_cursor),
            "n_parameters": int(n_parameters),
            "weight_storage_dtype": weight_storage_dtype,
            "static_entries": static_entries,
            "weights": weight_entries,
        },
    }
    return cuda_source, manifest


def pack_cuda_resident_dynamic_bundle(
    plan: typing.Any,
    *,
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]],
    symbol_order: typing.Sequence[str],
    weight_feeds: typing.Mapping[str, typing.Any],
    index_target_symbols: typing.Mapping[str, str] | None = None,
    gemm_precision: str = "fp32",
    weight_storage_dtype: str = "float32",
    prefix: str = "gqc_",
    extra_cuda: str = "",
    enable_csr_edge_fusion: bool = True,
    enable_node_local_fusion: bool = True,
) -> CudaResidentDynamicBundle:
    """Emit dynamic CUDA C++ source and pack the matching external ``weights.bin`` blob."""
    cuda_source, manifest = emit_cuda_resident_dynamic_source(
        plan,
        dynamic_axes=dynamic_axes,
        symbol_order=symbol_order,
        static_input_names=weight_feeds.keys(),
        weight_feeds=weight_feeds,
        index_target_symbols=index_target_symbols,
        gemm_precision=gemm_precision,
        weight_storage_dtype=weight_storage_dtype,
        prefix=prefix,
        extra_cuda=extra_cuda,
        enable_csr_edge_fusion=enable_csr_edge_fusion,
        enable_node_local_fusion=enable_node_local_fusion,
    )
    # Share the exact dynamic weights.bin binary serializer with CPU/WASM & WebGPU emitters.
    weights_blob = pack_dynamic_weights_blob(plan, manifest, weight_feeds)
    return CudaResidentDynamicBundle(
        cuda_source=cuda_source,
        weights_blob=weights_blob,
        manifest=manifest,
    )
