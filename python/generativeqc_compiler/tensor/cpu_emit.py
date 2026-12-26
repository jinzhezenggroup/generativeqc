"""Small native CPU lowering of elementwise/full-reduction TensorIR programs.

This is a deterministic correctness backend for bounded native consumers
(including generated MP2 CPU tile kernels and real-split complex TensorIR
programs). Unsupported primitives fail during generation; the NumPy
interpreter remains an independent implementation.

Universal compiler optimizations applied across all supported programs:
- Same-domain multi-consumer/multi-output loop fusion computes shared
  elementwise intermediates, broadcasts, and full scalar reductions in
  registers in a single pass instead of materializing per-node heap vectors.
- Division-free nested coordinate loops squeeze unit extents and hoist
  scalar and outer-axis broadcast loads to the shallowest invariant loop level.
- Zero-heap liveness-packed stack workspace (with automatic bounded
  ``std::vector<double>`` fallback above 4096 doubles) eliminates per-call
  ``malloc``/``free`` overhead while preserving strict transactional outputs.
- Uniform constants inline directly as exact FP64 hex literals; non-uniform
  constants read directly from ``static constexpr`` tables without copying.
- Hoisted branchless non-finite bitmasks enable SIMD auto-vectorization
  while preserving exact per-operation exception semantics.
"""

from __future__ import annotations

import re
import typing
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, prod

from .optimize import prepare_for_backend

if typing.TYPE_CHECKING:
    from collections.abc import Sequence

_STACK_WORKSPACE_DOUBLES = 4096

_ELEMENTWISE_OPS = frozenset(
    {"add", "multiply", "divide", "cos", "sin", "exp", "sqrt", "atan2"}
)
_SUPPORTED_OPS = (
    frozenset({"input", "constant", "broadcast", "reduce"}) | _ELEMENTWISE_OPS
)


def _literal(pair: typing.Any) -> str:
    value = float(Fraction(*pair))
    if not isfinite(value):
        raise ValueError("native CPU coefficient is not finite FP64")
    return value.hex()


def _is_uniform_constant(node: typing.Any) -> bool:
    if node.op != "constant":
        return False
    values = node.attrs.get("values", ())
    if not values:
        return False
    first = values[0]
    return all(item == first for item in values)


def _shape_strides(shape: Sequence[int]) -> tuple[int, ...]:
    strides = [1] * len(shape)
    running = 1
    for axis in range(len(shape) - 1, -1, -1):
        strides[axis] = running
        running *= shape[axis]
    return tuple(strides)


@dataclass
class _DomainGroup:
    """Maximal contiguous group of compute nodes sharing one iteration domain."""

    shape: tuple[int, ...]
    members: list[typing.Any]


def _partition_domain_groups(nodes: Sequence[typing.Any]) -> list[_DomainGroup]:
    """Partition compute nodes into maximal same-domain fused loop groups.

    Preserves exact topological dependencies:
    - A ``reduce`` node (full scalar reduction) attaches to the open group
      when its operand's shape matches the group's domain.
    - A domain op attaches to the open group when its shape matches, none of
      its inputs is a ``reduce`` still accumulating in the open group, and (for
      ``broadcast``) its source is not produced inside the same open group.
    """
    groups: list[_DomainGroup] = []
    cur: _DomainGroup | None = None
    cur_set: set[typing.Any] = set()
    cur_reduces: set[typing.Any] = set()

    for node in nodes:
        if node.op in ("input", "constant"):
            continue
        if node.op == "reduce":
            dom_shape = tuple(node.inputs[0].spec.shape)
            if cur is not None and cur.shape == dom_shape:
                cur.members.append(node)
                cur_set.add(node)
                cur_reduces.add(node)
            else:
                cur = _DomainGroup(dom_shape, [node])
                groups.append(cur)
                cur_set = {node}
                cur_reduces = {node}
            continue
        node_shape = tuple(node.spec.shape)
        can_join = (
            cur is not None
            and cur.shape == node_shape
            and not any(inp in cur_reduces for inp in node.inputs)
            and (node.op != "broadcast" or node.inputs[0] not in cur_set)
        )
        if can_join and cur is not None:
            cur.members.append(node)
            cur_set.add(node)
        else:
            cur = _DomainGroup(node_shape, [node])
            groups.append(cur)
            cur_set = {node}
            cur_reduces = set()
    return groups


def _plan_workspace_slots(
    groups: Sequence[_DomainGroup],
    materialized_buf: set[typing.Any],
    output_set: set[typing.Any],
) -> tuple[dict[typing.Any, int], int]:
    """First-fit liveness interval packer for materialized multi-element buffers."""
    last_use: dict[typing.Any, int] = {}
    sentinel = len(groups)
    for g_idx, group in enumerate(groups):
        for m in group.members:
            for inp in m.inputs:
                if inp in materialized_buf:
                    last_use[inp] = max(last_use.get(inp, -1), g_idx)
    for out_node in output_set:
        if out_node in materialized_buf:
            last_use[out_node] = sentinel

    deaths: dict[int, list[typing.Any]] = {}
    for node, death in last_use.items():
        if death < sentinel:
            deaths.setdefault(death, []).append(node)

    free_list: list[tuple[int, int]] = []
    slots: dict[typing.Any, tuple[int, int]] = {}
    offsets: dict[typing.Any, int] = {}
    peak = 0

    def _release(interval: tuple[int, int]) -> None:
        start, end = interval
        inserted = False
        new_free: list[tuple[int, int]] = []
        for fs, fe in free_list:
            if not inserted and end <= fs:
                new_free.append((start, end))
                inserted = True
            new_free.append((fs, fe))
        if not inserted:
            new_free.append((start, end))
        merged: list[tuple[int, int]] = []
        for fs, fe in new_free:
            if merged and merged[-1][1] == fs:
                merged[-1] = (merged[-1][0], fe)
            else:
                merged.append((fs, fe))
        free_list[:] = merged

    for g_idx, group in enumerate(groups):
        for m in group.members:
            if m in materialized_buf:
                alloc = int(m.spec.size)
                chosen: int | None = None
                for fi, (fs, fe) in enumerate(free_list):
                    if fe - fs >= alloc:
                        chosen = fs
                        if fe - fs == alloc:
                            free_list.pop(fi)
                        else:
                            free_list[fi] = (fs + alloc, fe)
                        break
                if chosen is None:
                    chosen = peak
                    peak += alloc
                offsets[m] = chosen
                slots[m] = (chosen, chosen + alloc)
                if m not in last_use:
                    _release((chosen, chosen + alloc))
        for dead in deaths.get(g_idx, ()):
            interval = slots.get(dead)
            if interval is not None:
                _release(interval)

    return offsets, peak


def _offset_add_expr(base: str, var: str, stride: int) -> str:
    term = var if stride == 1 else f"{var} * {stride}ULL"
    return term if base == "0" else f"{base} + {term}"


def _add_terms_expr(node: typing.Any, operand_exprs: Sequence[str]) -> list[str]:
    terms: list[str] = []
    for op_expr, factor in zip(operand_exprs, node.attrs["coefficients"], strict=True):
        num, den = factor
        if num == den:
            terms.append(op_expr)
        elif num == -den:
            terms.append(f"(-({op_expr}))")
        else:
            terms.append(f"({_literal(factor)} * ({op_expr}))")
    return terms


def emit_cpu(program: typing.Any, *, function_name: typing.Any) -> typing.Any:
    """Emit a self-contained inline C++17 FP64 CPU function for a TensorIR program."""
    program = prepare_for_backend(program, "cpu")
    if not re.fullmatch(r"[A-Za-z_]\w*", function_name, flags=re.ASCII):
        raise ValueError("invalid native CPU function name")
    nodes = program.live_nodes
    if any(n.spec.dtype != "float64" for n in nodes):
        raise ValueError("native CPU lowering supports FP64 only")
    if any(n.spec.symmetries for n in nodes):
        raise ValueError("native CPU symmetry validation is not implemented")
    if any(n.spec.size == 0 for n in nodes):
        raise ValueError("native CPU lowering requires nonempty tensors")
    for node in nodes:
        if node.op not in _SUPPORTED_OPS:
            raise ValueError(f"native CPU lowering does not support {node.op}")
        if node.op == "reduce" and node.spec.shape != ():
            raise ValueError(f"native CPU lowering does not support {node.op}")
        if node.op == "constant":
            for pair in node.attrs["values"]:
                _literal(pair)

    ids = {n: k for k, n in enumerate(nodes)}
    inputs = [n for n in nodes if n.op == "input"]
    output_list = list(program.outputs.values())
    output_set = set(output_list)

    # Identify inline uniform constants vs static constexpr constant tables.
    inline_const: dict[typing.Any, str] = {}
    table_const: set[typing.Any] = set()
    for node in nodes:
        if node.op == "constant":
            if _is_uniform_constant(node):
                inline_const[node] = _literal(node.attrs["values"][0])
            else:
                table_const.add(node)

    # Partition compute nodes into maximal same-domain fused groups.
    groups = _partition_domain_groups(nodes)
    group_of: dict[typing.Any, int] = {}
    for g_idx, group in enumerate(groups):
        for m in group.members:
            group_of[m] = g_idx

    # Determine which compute nodes escape their defining group (either as
    # program outputs or as inputs to another group).
    escaping: set[typing.Any] = set()
    for out_node in output_set:
        if out_node in group_of:
            escaping.add(out_node)
    for g_idx, group in enumerate(groups):
        for m in group.members:
            for inp in m.inputs:
                if inp in group_of and group_of[inp] != g_idx:
                    escaping.add(inp)

    # Scalar escaping nodes (including all full reductions and size-1 nodes)
    # live in local scalar doubles; multi-element escaping nodes share the
    # liveness-packed workspace.
    scalar_vars: set[typing.Any] = {
        m
        for g in groups
        for m in g.members
        if m.op == "reduce" or (m in escaping and m.spec.size == 1)
    }
    materialized_buf: set[typing.Any] = {m for m in escaping if m not in scalar_vars}
    buf_offsets, peak_doubles = _plan_workspace_slots(
        groups, materialized_buf, output_set
    )

    lines: list[str] = [
        f"// TensorIR equation {program.logical_hash}",
        f"inline void {function_name}(const double* const* inputs, double* const* outputs) {{",
        "  (void)inputs;",
        "  (void)outputs;",
    ]

    # Validate inputs upfront with vectorizable hoisted non-finite checks.
    for slot, node in enumerate(inputs):
        k = ids[node]
        size = node.spec.size
        lines.append(f"  const double* const v{k} = inputs[{slot}];")
        lines.append(f'  if (!v{k}) throw std::invalid_argument("null tensor input");')
        if size == 1:
            lines.append(
                f'  if (!std::isfinite(v{k}[0])) throw std::runtime_error("nonfinite TensorIR input");'
            )
        else:
            lines += [
                "  {",
                "    int bad_in = 0;",
                f"    for (size_t z = 0; z < {size}ULL; ++z) bad_in |= !std::isfinite(v{k}[z]);",
                '    if (bad_in) throw std::runtime_error("nonfinite TensorIR input");',
                "  }",
            ]

    # Emit static constexpr arrays for non-uniform constants (zero heap copy).
    for node in nodes:
        if node in table_const:
            k = ids[node]
            vals = ", ".join(_literal(pair) for pair in node.attrs["values"])
            lines.append(
                f"  static constexpr double kconst_{k}[{node.spec.size}] = {{{vals}}};"
            )

    # Emit single zero-heap stack workspace (or bounded heap fallback for huge graphs).
    if peak_doubles > 0:
        if peak_doubles <= _STACK_WORKSPACE_DOUBLES:
            lines.append(f"  double ws[{peak_doubles}];")
        else:
            lines.append(f"  std::vector<double> ws_vec({peak_doubles}ULL);")
            lines.append("  double* const ws = ws_vec.data();")

    # Declare escaping scalar variables up front so later groups and output copies can read them.
    for node in nodes:
        if node in scalar_vars:
            lines.append(f"  double s{ids[node]} = 0.0;")

    def _read_external(node: typing.Any, index_expr: str) -> str:
        if node in inline_const:
            return inline_const[node]
        if node in table_const:
            return f"kconst_{ids[node]}[{index_expr}]"
        if node.op == "input":
            return f"v{ids[node]}[{index_expr}]"
        if node in scalar_vars:
            return f"s{ids[node]}"
        off = buf_offsets[node]
        if index_expr == "0":
            return f"ws[{off}ULL]"
        if off == 0:
            return f"ws[{index_expr}]"
        return f"ws[{off}ULL + ({index_expr})]"

    def _write_buf(node: typing.Any, val_expr: str, index_expr: str) -> str:
        off = buf_offsets[node]
        if index_expr == "0":
            return f"ws[{off}ULL] = {val_expr};"
        if off == 0:
            return f"ws[{index_expr}] = {val_expr};"
        return f"ws[{off}ULL + ({index_expr})] = {val_expr};"

    # Emit each fused same-domain group.
    def _emit_group(group: _DomainGroup) -> None:
        shape = group.shape
        members = group.members
        member_set = set(members)
        dom_size = prod(shape) if shape else 1

        # Squeeze unit dimensions so size-1 axes never emit trivial loops.
        active_axes = [(ax, dim) for ax, dim in enumerate(shape) if dim > 1]
        active_dims = [dim for _, dim in active_axes]
        orig_to_active = {orig_ax: lvl for lvl, (orig_ax, _) in enumerate(active_axes)}
        active_strides = _shape_strides(active_dims)

        # Assign one topological bit per error check across chunked 64-bit
        # words so repeated op kinds and divide-by-zero checks preserve exact
        # unfused sequential exception priority without in-loop throws.
        checks: list[str] = []
        check_pos: dict[tuple[typing.Any, str], tuple[int, int]] = {}

        def _reg_check(node_obj: typing.Any, kind: str, msg: str) -> None:
            pos = len(checks)
            checks.append(msg)
            check_pos[(node_obj, kind)] = (pos // 64, pos % 64)

        # Classify broadcasts in this group: hoist scalar and outer-axis loads
        # to the shallowest loop level where all referenced axes are invariant.
        bcast_hoist_level: dict[typing.Any, int] = {}
        bcast_lvl_strides: dict[typing.Any, list[int]] = {}
        bcast_scalar_val: dict[typing.Any, str] = {}
        for m in members:
            if m.op != "broadcast":
                continue
            b_src = m.inputs[0]
            if b_src in inline_const or b_src in scalar_vars:
                bcast_scalar_val[m] = _read_external(b_src, "0")
                continue
            src_st = _shape_strides(b_src.spec.shape)
            lvl_st = [0] * len(active_dims)
            for s_ax, o_ax in enumerate(m.attrs["axes"]):
                if o_ax in orig_to_active:
                    lvl_st[orig_to_active[o_ax]] += src_st[s_ax]
            max_lvl = max((lvl for lvl, st in enumerate(lvl_st) if st != 0), default=-1)
            if max_lvl < 0:
                bcast_scalar_val[m] = _read_external(b_src, "0")
            else:
                bcast_hoist_level[m] = max_lvl
                bcast_lvl_strides[m] = lvl_st

        # Check whether the group needs flat index `z` (for external non-scalar
        # reads at z or materialized multi-element writes at z).
        need_z = any(m in materialized_buf for m in members) or any(
            m.op != "broadcast"
            and any(
                inp not in member_set
                and inp not in inline_const
                and inp not in scalar_vars
                for inp in m.inputs
            )
            for m in members
        )

        # Register every check in exact topological order.
        for m in members:
            if m.op == "reduce":
                _reg_check(m, "nf", "nonfinite tensor reduction")
            elif m.op == "divide":
                _reg_check(m, "zero", "zero tensor denominator")
                _reg_check(m, "nf", "nonfinite TensorIR divide")
            elif m.op in _ELEMENTWISE_OPS:
                _reg_check(m, "nf", f"nonfinite TensorIR {m.op}")

        num_bad_words = (len(checks) + 63) // 64
        lines.append("  {")
        for w_idx in range(num_bad_words):
            lines.append(f"    unsigned long long bad_{w_idx} = 0ULL;")

        # Emit loop-invariant scalar broadcasts (hoisted above all loops).
        hoisted_bcast_names: dict[typing.Any, str] = {}
        for m, expr in bcast_scalar_val.items():
            bname = f"b{ids[m]}"
            if m.inputs[0] in inline_const:
                hoisted_bcast_names[m] = expr
            else:
                lines.append(f"    const double {bname} = {expr};")
                hoisted_bcast_names[m] = bname

        def _emit_inner_body(
            offsets: dict[str, str],
            pre_bcasts: dict[typing.Any, str],
            indent: str,
        ) -> list[str]:
            body: list[str] = []
            local_val: dict[typing.Any, str] = dict(hoisted_bcast_names)
            local_val.update(pre_bcasts)

            def _val(child: typing.Any) -> str:
                if child in local_val:
                    return local_val[child]
                if child in inline_const or child in scalar_vars:
                    return _read_external(child, "0")
                return _read_external(child, offsets["z"])

            for m in members:
                k = ids[m]
                if m.op == "broadcast":
                    if m not in local_val:
                        local_val[m] = _read_external(m.inputs[0], offsets[f"b{k}"])
                    if m in materialized_buf:
                        body.append(
                            f"{indent}{_write_buf(m, local_val[m], offsets['z'])}"
                        )
                    elif m in scalar_vars:
                        body.append(f"{indent}s{k} = {local_val[m]};")
                    continue
                if m.op == "reduce":
                    rw, rb = check_pos[(m, "nf")]
                    body.append(f"{indent}s{k} += {_val(m.inputs[0])};")
                    body.append(
                        f"{indent}bad_{rw} |= static_cast<unsigned long long>(!std::isfinite(s{k})) << {rb}u;"
                    )
                    continue
                vname = f"fv{k}"
                if m.op == "add":
                    terms = _add_terms_expr(m, [_val(c) for c in m.inputs])
                    # Accumulate from +0.0 to match TensorIR signed-zero semantics.
                    body.append(f"{indent}double {vname} = 0.0;")
                    for t in terms:
                        body.append(f"{indent}{vname} += {t};")
                elif m.op == "multiply":
                    body.append(
                        f"{indent}const double {vname} = {_val(m.inputs[0])} * {_val(m.inputs[1])};"
                    )
                elif m.op == "divide":
                    den = f"den{k}"
                    zw, zb = check_pos[(m, "zero")]
                    body.append(f"{indent}const double {den} = {_val(m.inputs[1])};")
                    body.append(f"{indent}const int zden{k} = ({den} == 0.0);")
                    body.append(
                        f"{indent}bad_{zw} |= static_cast<unsigned long long>(zden{k}) << {zb}u;"
                    )
                    body.append(
                        f"{indent}const double {vname} = {_val(m.inputs[0])} / (zden{k} ? 1.0 : {den});"
                    )
                elif m.op in ("cos", "sin", "exp", "sqrt"):
                    body.append(
                        f"{indent}const double {vname} = std::{m.op}({_val(m.inputs[0])});"
                    )
                elif m.op == "atan2":
                    body.append(
                        f"{indent}const double {vname} = std::atan2({_val(m.inputs[0])}, {_val(m.inputs[1])});"
                    )
                else:
                    raise ValueError(f"native CPU lowering does not support {m.op}")
                nw, nb = check_pos[(m, "nf")]
                body.append(
                    f"{indent}bad_{nw} |= static_cast<unsigned long long>(!std::isfinite({vname})) << {nb}u;"
                )
                local_val[m] = vname
                if m in materialized_buf:
                    body.append(f"{indent}{_write_buf(m, vname, offsets['z'])}")
                elif m in scalar_vars:
                    body.append(f"{indent}s{k} = {vname};")
            return body

        if dom_size == 1 or not active_dims:
            lines.extend(_emit_inner_body({"z": "0"}, {}, "    "))
        else:
            # Build nested loops with hoisted offset accumulation and outer-level
            # broadcast caching.
            tracked: list[tuple[str, Sequence[int]]] = []
            if need_z:
                tracked.append(("z", active_strides))
            for m, lvl_st in bcast_lvl_strides.items():
                tracked.append((f"b{ids[m]}", lvl_st))
            cur_offs = {name: "0" for name, _ in tracked}
            depth = len(active_dims)
            bcasts_at_level: dict[int, list[typing.Any]] = {}
            for m, lvl in bcast_hoist_level.items():
                if lvl < depth - 1:
                    bcasts_at_level.setdefault(lvl, []).append(m)

            def _emit_loops(
                level: int, cur_indent: str, pre_bcasts: dict[typing.Any, str]
            ) -> list[str]:
                if level == depth:
                    return _emit_inner_body(cur_offs, pre_bcasts, cur_indent)
                cvar = f"c{level}"
                out: list[str] = [
                    f"{cur_indent}for (size_t {cvar} = 0; {cvar} < {active_dims[level]}ULL; ++{cvar}) {{"
                ]
                inner_ind = cur_indent + "  "
                saved: dict[str, str] = {}
                for name, st_seq in tracked:
                    st = st_seq[level]
                    if st != 0:
                        saved[name] = cur_offs[name]
                        expr = _offset_add_expr(cur_offs[name], cvar, st)
                        # Materialize offset variable if a deeper loop level exists
                        # AND either this offset is used at a deeper level or hoisted here.
                        if level + 1 < depth:
                            if name == "z" or any(
                                st_seq[d] != 0 for d in range(level + 1, depth)
                            ):
                                ovar = f"{name}_l{level}"
                                out.append(f"{inner_ind}const size_t {ovar} = {expr};")
                                cur_offs[name] = ovar
                            else:
                                cur_offs[name] = expr
                        else:
                            cur_offs[name] = expr
                next_pre = dict(pre_bcasts)
                for bm in bcasts_at_level.get(level, ()):
                    bk = ids[bm]
                    bvar = f"b{bk}"
                    out.append(
                        f"{inner_ind}const double {bvar} = {_read_external(bm.inputs[0], cur_offs[f'b{bk}'])};"
                    )
                    next_pre[bm] = bvar
                out.extend(_emit_loops(level + 1, inner_ind, next_pre))
                cur_offs.update(saved)
                out.append(f"{cur_indent}}}")
                return out

            lines.extend(_emit_loops(0, "    ", {}))

        if checks:
            any_bad = " | ".join(f"bad_{w_idx}" for w_idx in range(num_bad_words))
            lines.append(f"    if ({any_bad}) {{")
            for pos, msg in enumerate(checks):
                w_idx, b_idx = pos // 64, pos % 64
                lines.append(
                    f'      if (bad_{w_idx} & (1ULL << {b_idx}u)) throw std::runtime_error("{msg}");'
                )
            lines.append("    }")
        lines.append("  }")

    for group in groups:
        _emit_group(group)

    # Publish outputs transactionally only after every computation and check passes.
    for slot, out_node in enumerate(output_list):
        size = out_node.spec.size
        if out_node in inline_const:
            lines.append(
                f"  std::fill_n(outputs[{slot}], {size}ULL, {inline_const[out_node]});"
            )
        elif out_node in table_const:
            lines.append(
                f"  std::copy_n(kconst_{ids[out_node]}, {size}ULL, outputs[{slot}]);"
            )
        elif out_node.op == "input":
            lines.append(
                f"  std::copy_n(v{ids[out_node]}, {size}ULL, outputs[{slot}]);"
            )
        elif out_node in scalar_vars:
            lines.append(f"  outputs[{slot}][0] = s{ids[out_node]};")
        else:
            off = buf_offsets[out_node]
            src_ptr = "ws" if off == 0 else f"ws + {off}ULL"
            lines.append(f"  std::copy_n({src_ptr}, {size}ULL, outputs[{slot}]);")

    lines.append("}")
    return "\n".join(lines) + "\n"
