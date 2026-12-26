"""Symbolic dynamic-extent CPU/WASM resident AOT emitter for planned TensorIR programs.

Extends :mod:`generativeqc_compiler.tensor.cpu_resident_emit` so a single compiled
C++17 / WebAssembly module evaluates arbitrary runtime outer dimensions (for
example, variable atom counts ``N`` and directed edge counts ``E`` in graph
potentials) without padding waste or per-size recompilation.

Architecture
------------
- Static tensors (weights, constants, index tables, and static intermediates)
  live in ``static_arena`` at compile-time offsets and are populated once via
  ``<prefix>model_load_weights``.
- Dynamically sized tensors whose total element count is linear in one declared
  symbol ``S`` (``k * S``) live in ``dynamic_arena``. Calling
  ``<prefix>model_prepare(ctx, sym_extents, n_syms)`` runs a fast deterministic
  first-fit lifetime pack (16-byte aligned) and grows ``dynamic_arena`` only
  when peak capacity increases, keeping steady-state evaluations allocation-free.
"""

from __future__ import annotations

import hashlib
import json
import typing
from dataclasses import dataclass
from math import prod
from pathlib import Path

from .cpu_resident_emit import (
    _PREFIX_RE,
    CpuResidentBundle,
    _accumulation_dtype,
    _cast_expr,
    _collect_static_records,
    _ctype,
    _literal,
    _zero,
)
from .cuda_gemm import gemm_contract
from .cuda_plan import _index_table_values
from .ir import BINARY_TRANSCENDENTALS, COMPARISONS, TRANSCENDENTALS
from .rational_power import emit_rational_power_statements


@dataclass(frozen=True)
class SymDim:
    """Linear symbolic extent: ``factor`` when ``sym is None``, else ``factor * sym``."""

    sym: str | None
    factor: int

    def __post_init__(self) -> None:
        if self.factor < 0:
            raise ValueError(f"SymDim factor must be non-negative, got {self.factor}")
        if self.sym is not None and self.factor == 0:
            raise ValueError("symbolic SymDim must have positive factor")

    @property
    def is_static(self) -> bool:
        return self.sym is None

    def concrete(self, trace_extents: typing.Mapping[str, int]) -> int:
        if self.sym is None:
            return self.factor
        return self.factor * trace_extents[self.sym]

    def cpp_expr(self, sym_ids: typing.Mapping[str, int]) -> str:
        if self.sym is None:
            return f"{self.factor}LL"
        sid = sym_ids[self.sym]
        if self.factor == 1:
            return f"static_cast<std::int64_t>(ctx->sym_extents[{sid}])"
        return f"({self.factor}LL * static_cast<std::int64_t>(ctx->sym_extents[{sid}]))"


def _sym_product(dims: typing.Sequence[SymDim]) -> SymDim:
    """Multiply a sequence of SymDims, rejecting non-linear symbol products."""
    sym: str | None = None
    factor = 1
    for d in dims:
        if d.sym is not None:
            if sym is not None:
                raise ValueError(
                    f"non-linear symbolic product {sym} * {d.sym} is not supported "
                    "by dynamic resident lowering"
                )
            sym = d.sym
        factor *= d.factor
    if factor == 0:
        return SymDim(None, 0)
    return SymDim(sym, factor)


def _sym_strides(shape: typing.Sequence[SymDim]) -> tuple[SymDim, ...]:
    out: list[SymDim] = []
    for axis in range(len(shape)):
        out.append(_sym_product(shape[axis + 1 :]))
    return tuple(out)


def _sym_coordinate(
    linear: str,
    shape: typing.Sequence[SymDim],
    axis: int,
    sym_ids: typing.Mapping[str, int],
) -> str:
    stride = _sym_product(shape[axis + 1 :])
    extent = shape[axis]
    if axis == 0:
        if stride.is_static and stride.factor == 1:
            return f"({linear})"
        return f"(({linear}) / ({stride.cpp_expr(sym_ids)}))"
    ext_expr = extent.cpp_expr(sym_ids)
    if stride.is_static and stride.factor == 1:
        return f"(({linear}) % ({ext_expr}))"
    return f"((({linear}) / ({stride.cpp_expr(sym_ids)})) % ({ext_expr}))"


def _sym_flat(
    coordinates: typing.Sequence[str],
    shape: typing.Sequence[SymDim],
    sym_ids: typing.Mapping[str, int],
) -> str:
    terms: list[str] = []
    for coord, stride in zip(coordinates, _sym_strides(shape), strict=True):
        if stride.is_static and stride.factor == 1:
            terms.append(f"({coord})")
        else:
            terms.append(f"(({coord}) * ({stride.cpp_expr(sym_ids)}))")
    return " + ".join(terms) or "0LL"


def _propagate_reshape(
    in_sym: tuple[SymDim, ...],
    out_trace_shape: tuple[int, ...],
    trace_extents: typing.Mapping[str, int],
) -> tuple[SymDim, ...]:
    """Propagate a single linear symbolic dimension across a reshape."""
    in_trace_shape = tuple(d.concrete(trace_extents) for d in in_sym)
    if out_trace_shape == in_trace_shape:
        return in_sym
    in_total = _sym_product(in_sym)
    if in_total.is_static:
        if 0 in out_trace_shape:
            # Preserve any symbolic axis on a zero-sized tensor across reshape.
            sym_dims = [d for d in in_sym if not d.is_static]
            if len(sym_dims) == 1:
                sd = sym_dims[0]
                t_ext = trace_extents[typing.cast("str", sd.sym)]
                cands = [
                    i for i, d in enumerate(out_trace_shape) if d == sd.factor * t_ext
                ]
                if len(cands) == 1:
                    return tuple(
                        sd if i == cands[0] else SymDim(None, d)
                        for i, d in enumerate(out_trace_shape)
                    )
        return tuple(SymDim(None, d) for d in out_trace_shape)

    sym = in_total.sym
    assert sym is not None
    t_ext = trace_extents[sym]
    if t_ext <= 0:
        raise ValueError(f"trace extent for symbol {sym!r} must be positive")

    # Greedily match static trailing axes and static leading axes from in_sym
    # against out_trace_shape, then resolve the single symbolic axis.
    sym_axes = [i for i, d in enumerate(in_sym) if d.sym is not None]
    assert len(sym_axes) == 1
    in_sym_ax = sym_axes[0]

    # Try exact leading/trailing static prefix/suffix alignment first.
    out_dims: list[SymDim | None] = [None] * len(out_trace_shape)
    lead_static = [d.factor for d in in_sym[:in_sym_ax]]
    trail_static = [d.factor for d in in_sym[in_sym_ax + 1 :]]

    lead_matched = 0
    for a, b in zip(lead_static, out_trace_shape, strict=False):
        if a == b:
            out_dims[lead_matched] = SymDim(None, a)
            lead_matched += 1
        else:
            break

    trail_matched = 0
    max_trail = len(out_trace_shape) - lead_matched
    for a, b in zip(
        reversed(trail_static), reversed(out_trace_shape[lead_matched:]), strict=False
    ):
        if trail_matched >= max_trail:
            break
        if a == b:
            out_dims[len(out_trace_shape) - 1 - trail_matched] = SymDim(None, a)
            trail_matched += 1
        else:
            break

    remaining = [i for i, v in enumerate(out_dims) if v is None]
    divisible = [i for i in remaining if out_trace_shape[i] % t_ext == 0]
    if len(divisible) == 1:
        chosen = divisible[0]
        for i in remaining:
            if i == chosen:
                out_dims[i] = SymDim(sym, out_trace_shape[i] // t_ext)
            else:
                out_dims[i] = SymDim(None, out_trace_shape[i])
        result = tuple(typing.cast("SymDim", d) for d in out_dims)
        if _sym_product(result) == in_total:
            return result

    # Fallback: match the unique axis in out_trace_shape whose extent is a
    # multiple of t_ext and leaves total product identical.
    candidates = [i for i, d in enumerate(out_trace_shape) if d > 0 and d % t_ext == 0]
    if len(candidates) == 1:
        chosen = candidates[0]
        result = tuple(
            SymDim(sym, d // t_ext) if i == chosen else SymDim(None, d)
            for i, d in enumerate(out_trace_shape)
        )
        if _sym_product(result) == in_total:
            return result

    # Last fallback when multiple axes are divisible by t_ext (e.g. if t_ext==1):
    # prefer axis 0 if divisible and preserving product.
    if out_trace_shape and out_trace_shape[0] % t_ext == 0:
        result = tuple(
            SymDim(sym, d // t_ext) if i == 0 else SymDim(None, d)
            for i, d in enumerate(out_trace_shape)
        )
        if _sym_product(result) == in_total:
            return result

    raise ValueError(
        f"cannot unambiguously propagate symbolic reshape {in_sym} -> {out_trace_shape} "
        f"(trace extent {sym}={t_ext}; trace with a distinct prime extent for {sym})"
    )


DynamicAxisSpec = str | tuple[str, int]


def _parse_dynamic_axis_spec(spec: DynamicAxisSpec) -> tuple[str, int]:
    """Normalize a dynamic axis declaration into ``(symbol_name, factor)``."""
    if isinstance(spec, str):
        return spec, 1
    if (
        isinstance(spec, tuple)
        and len(spec) == 2
        and isinstance(spec[0], str)
        and isinstance(spec[1], int)
        and not isinstance(spec[1], bool)
        and spec[1] > 0
    ):
        return spec[0], spec[1]
    raise ValueError(
        f"dynamic axis spec must be a symbol name or (symbol, positive_int), got {spec!r}"
    )


def propagate_symbolic_shapes(
    plan: typing.Any,
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]],
    symbol_order: typing.Sequence[str],
    *,
    index_target_symbols: typing.Mapping[str, str] | None = None,
) -> tuple[list[tuple[SymDim, ...]], dict[str, int]]:
    """Infer exact linear symbolic shapes for every step in a TensorPlan."""
    symbol_set = set(symbol_order)
    if len(symbol_set) != len(symbol_order):
        raise ValueError("symbol_order must contain unique symbol names")

    trace_extents: dict[str, int] = {}
    space_to_sym: dict[str, str] = {}

    # Pass 1: validate declared dynamic input axes and collect trace extents.
    input_names = {plan.steps[idx].node.attrs["name"] for idx in plan.inputs}
    unknown_dyn = set(dynamic_axes) - input_names
    if unknown_dyn:
        raise ValueError(
            f"dynamic_axes references unknown inputs: {sorted(unknown_dyn)}"
        )

    for idx in plan.inputs:
        node = plan.steps[idx].node
        name = node.attrs["name"]
        axis_map = dynamic_axes.get(name, {})
        for ax, raw_spec in axis_map.items():
            sym, factor = _parse_dynamic_axis_spec(raw_spec)
            if sym not in symbol_set:
                raise ValueError(f"dynamic axis symbol {sym!r} not in symbol_order")
            if not (0 <= ax < len(node.spec.shape)):
                raise ValueError(f"dynamic axis {ax} out of range for input {name!r}")
            ext = int(node.spec.shape[ax])
            if ext <= 0:
                raise ValueError(
                    f"trace extent for dynamic input {name!r} axis {ax} must be positive"
                )
            if ext % factor != 0:
                raise ValueError(
                    f"trace extent {ext} for dynamic input {name!r} axis {ax} is not "
                    f"divisible by declared factor {factor}"
                )
            base_ext = ext // factor
            if sym in trace_extents and trace_extents[sym] != base_ext:
                raise ValueError(
                    f"inconsistent trace extent for symbol {sym!r}: "
                    f"{trace_extents[sym]} vs {base_ext} on input {name!r}"
                )
            trace_extents[sym] = base_ext
            space_name = node.spec.indices[ax].space.name
            if factor == 1 and not space_name.startswith("_array_extent_"):
                space_to_sym[space_name] = sym

    # Track proven index-map target dimensions (from runtime_*_select and
    # explicitly/proven-bound scatters) rather than inferring axis identity
    # from trace extents alone.
    map_target_sym: dict[int, set[SymDim]] = {}
    if index_target_symbols:
        for idx in plan.inputs:
            name = plan.steps[idx].node.attrs["name"]
            if name in index_target_symbols:
                target_sym = index_target_symbols[name]
                if target_sym not in symbol_set:
                    raise ValueError(
                        f"index_target_symbols[{name!r}]={target_sym!r} not in symbol_order"
                    )
                map_target_sym.setdefault(idx, set()).add(SymDim(target_sym, 1))

    # Track which axes of each step carry no static per-index literal table
    # (broadcast-created axes, zero/uniform constants, and unbound scatter
    # target axes) and may therefore be unified with a proven symbolic peer
    # axis in downstream consumers (e.g. ``1 - tanh(x)^2`` or ``concat(h, agg)``).
    broadcast_created: list[set[int]] = [set() for _ in plan.steps]
    bc_reshape_map: dict[tuple[int, int], int] = {}

    def _resolve_scatter_target_axis(
        step_idx: int,
        op_name: str,
        ax: int,
        extent: int,
        space_name: str,
        mapping: int,
    ) -> tuple[SymDim, bool]:
        """Resolve a scatter target axis via explicit binding or proven map target.

        Returns ``(dim, upgradeable)``. When neither an explicit ``space_to_sym``
        binding nor a proven ``map_target_sym`` relationship exists, keeps the
        axis fixed (``SymDim(None, extent)``) and marks it upgradeable if a
        downstream consumer later proves a symbolic peer.
        """
        if space_name in space_to_sym:
            return SymDim(space_to_sym[space_name], 1), False
        targets = map_target_sym.get(mapping, set())
        # Allow a symbol declared via index_target_symbols (whose direct node input
        # was dead-code eliminated, e.g. a species-independent edge MLIP) to bind its
        # trace extent directly from the first scatter target axis.
        unresolved_declared = [
            t
            for t in targets
            if t.sym is not None and t.sym not in trace_extents and t.factor == 1
        ]
        if len(unresolved_declared) == 1 and len(targets) == 1:
            t_new = unresolved_declared[0]
            assert t_new.sym is not None
            trace_extents[t_new.sym] = int(extent)
            return t_new, False
        matching = {
            t
            for t in targets
            if (t.sym is None or t.sym in trace_extents)
            and t.concrete(trace_extents) == extent
        }
        if len(matching) > 1:
            raise ValueError(
                f"step {step_idx} ({op_name}) axis {ax} has ambiguous target bindings "
                f"{matching} from index map step {mapping}"
            )
        if len(matching) == 1:
            return next(iter(matching)), False
        return SymDim(None, extent), True

    def _upgrade_broadcast_axis(step_idx: int, ax: int, target: SymDim) -> bool:
        """Promote a broadcast-created or zero-sized static axis to a matching SymDim."""
        step_obj = plan.steps[step_idx]
        if step_obj.node.spec.size != 0 and ax not in broadcast_created[step_idx]:
            return False
        cur = sym_shapes[step_idx][ax]
        if cur == target:
            return True
        if not cur.is_static or target.concrete(trace_extents) != cur.factor:
            return False
        updated = list(sym_shapes[step_idx])
        updated[ax] = target
        try:
            _sym_product(updated)
        except ValueError:
            return False
        if step_obj.node.spec.size == 0:
            sym_shapes[step_idx] = tuple(updated)
            return True
        # Recursively propagate to any child that also has this broadcast-created axis.
        if step_obj.node.op in (
            "add",
            "multiply",
            "divide",
            "scaled_bilinear",
            "cast",
            "stop_gradient",
            "logical_not",
            "logical_and",
            "logical_or",
            "where",
            *COMPARISONS,
            *TRANSCENDENTALS,
            *BINARY_TRANSCENDENTALS,
        ):
            for ch in step_obj.inputs:
                if sym_shapes[ch][ax] != target and not _upgrade_broadcast_axis(
                    ch, ax, target
                ):
                    return False
        elif step_obj.node.op == "transpose":
            src_ax = step_obj.node.attrs["axes"][ax]
            if not _upgrade_broadcast_axis(step_obj.inputs[0], src_ax, target):
                return False
        elif step_obj.node.op == "slice":
            if not _upgrade_broadcast_axis(step_obj.inputs[0], ax, target):
                return False
        elif step_obj.node.op == "reshape":
            src_ax = bc_reshape_map.get((step_idx, ax))
            if src_ax is None or not _upgrade_broadcast_axis(
                step_obj.inputs[0], src_ax, target
            ):
                return False
        elif step_obj.node.op == "broadcast":
            if ax in step_obj.node.attrs["axes"]:
                src_ax = list(step_obj.node.attrs["axes"]).index(ax)
                if not _upgrade_broadcast_axis(step_obj.inputs[0], src_ax, target):
                    return False
        elif step_obj.node.op == "concat":
            if ax == step_obj.node.attrs["axis"]:
                return False
            for ch in step_obj.inputs:
                if sym_shapes[ch][ax] != target and not _upgrade_broadcast_axis(
                    ch, ax, target
                ):
                    return False
        elif step_obj.node.op == "cubic_spline_1d":
            # Last axis is the static spline channel width; all leading axes come from query.
            if ax == len(sym_shapes[step_idx]) - 1:
                return False
            if not _upgrade_broadcast_axis(step_obj.inputs[0], ax, target):
                return False
        elif step_obj.node.op in (
            "gather",
            "indexed_gather",
            "scatter_add",
            "segment_sum",
        ):
            if ax == step_obj.node.attrs["axis"]:
                positions = step_obj.node.attrs.get("positions", ())
                if not (
                    step_obj.node.op in ("gather", "indexed_gather")
                    and positions
                    and all(p == positions[0] for p in positions)
                ):
                    return False
            elif not _upgrade_broadcast_axis(step_obj.inputs[0], ax, target):
                return False
        elif step_obj.node.op == "reduce":
            kept_axes = [
                k
                for k in range(len(sym_shapes[step_obj.inputs[0]]))
                if k not in set(step_obj.node.attrs["axes"])
            ]
            if not _upgrade_broadcast_axis(step_obj.inputs[0], kept_axes[ax], target):
                return False
        elif step_obj.node.op in (
            "runtime_indexed_scatter_add",
            "runtime_cartesian_scatter_add",
        ):
            selected_axes = tuple(step_obj.node.attrs["axes"])
            selected_set = set(selected_axes)
            if ax in selected_set:
                maps_s = step_obj.inputs[1:]
                mapping = maps_s[selected_axes.index(ax)]
                map_target_sym.setdefault(mapping, set()).add(target)
            elif step_obj.node.op == "runtime_cartesian_scatter_add":
                if not _upgrade_broadcast_axis(step_obj.inputs[0], ax, target):
                    return False
            else:
                src_ax = 1 + sum(1 for k in range(ax) if k not in selected_set)
                if not _upgrade_broadcast_axis(step_obj.inputs[0], src_ax, target):
                    return False
        elif step_obj.node.op == "runtime_indexed_max":
            selected_axes = tuple(step_obj.node.attrs["axes"])
            selected_set = set(selected_axes)
            if not _upgrade_broadcast_axis(step_obj.inputs[0], ax, target):
                return False
            if ax in selected_set:
                maps_s = step_obj.inputs[2:]
                mapping = maps_s[selected_axes.index(ax)]
                map_target_sym.setdefault(mapping, set()).add(target)
            else:
                src_ax = 1 + sum(1 for k in range(ax) if k not in selected_set)
                if not _upgrade_broadcast_axis(step_obj.inputs[1], src_ax, target):
                    return False
        elif step_obj.node.op == "einsum":
            out_lbl = step_obj.node.attrs["output"][ax]
            for ch, labels in zip(
                step_obj.inputs, step_obj.node.attrs["labels"], strict=True
            ):
                for ch_ax, lbl in enumerate(labels):
                    if (
                        lbl == out_lbl
                        and sym_shapes[ch][ch_ax] != target
                        and not _upgrade_broadcast_axis(ch, ch_ax, target)
                    ):
                        return False
        sym_shapes[step_idx] = tuple(updated)
        return True

    sym_shapes: list[tuple[SymDim, ...]] = []
    for i, step in enumerate(plan.steps):
        node, a, args = step.node, step.node.attrs, step.inputs
        shape = node.spec.shape

        if node.op == "input":
            axis_map = dynamic_axes.get(a["name"], {})
            s = tuple(
                SymDim(*_parse_dynamic_axis_spec(axis_map[ax]))
                if ax in axis_map
                else SymDim(None, d)
                for ax, d in enumerate(shape)
            )
        elif node.op == "constant":
            s = tuple(SymDim(None, d) for d in shape)
            is_unif, _ = _uniform_constant_value(node)
            if node.spec.size == 0 or is_unif:
                # Zero-element and uniform-scalar constants carry no per-index payload
                # and may take any matching symbolic shape without resizing a table.
                broadcast_created[i].update(range(len(shape)))
        elif node.op in (
            "add",
            "multiply",
            "divide",
            "scaled_bilinear",
            "cast",
            "stop_gradient",
            "logical_not",
            "logical_and",
            "logical_or",
            "where",
            *COMPARISONS,
            *TRANSCENDENTALS,
            *BINARY_TRANSCENDENTALS,
        ):
            # Unify any broadcast-created static axes with symbolic peers.
            merged: list[SymDim] = list(sym_shapes[args[0]])
            for ax in range(len(merged)):
                # Find any symbolic dim on this axis across operands.
                sym_candidates = {
                    sym_shapes[ch][ax]
                    for ch in args
                    if not sym_shapes[ch][ax].is_static
                }
                if len(sym_candidates) > 1:
                    raise ValueError(
                        f"step {i} ({node.op}) conflicting symbolic dims on axis {ax}: {sym_candidates}"
                    )
                if len(sym_candidates) == 1:
                    target = next(iter(sym_candidates))
                    for ch in args:
                        if sym_shapes[ch][ax] != target and not _upgrade_broadcast_axis(
                            ch, ax, target
                        ):
                            raise ValueError(
                                f"step {i} ({node.op}) mismatched symbolic operand shapes: "
                                f"{sym_shapes[ch]} vs {target} on axis {ax}"
                            )
                    merged[ax] = target
            s = tuple(merged)
            # An axis remains broadcast-created only if ALL operands had it broadcast-created.
            broadcast_created[i] = set.intersection(
                *(broadcast_created[ch] for ch in args)
            )
        elif node.op == "transpose":
            src_s = sym_shapes[args[0]]
            s = tuple(src_s[ax] for ax in a["axes"])
            broadcast_created[i] = {
                out_ax
                for out_ax, src_ax in enumerate(a["axes"])
                if src_ax in broadcast_created[args[0]]
            }
        elif node.op == "broadcast":
            src_s = sym_shapes[args[0]]
            kept = dict(zip(a["axes"], src_s, strict=True))
            kept_bc = {
                out_ax
                for src_ax, out_ax in enumerate(a["axes"])
                if src_ax in broadcast_created[args[0]]
            }
            dims_b: list[SymDim] = []
            for ax, d in enumerate(shape):
                if ax in kept:
                    dims_b.append(kept[ax])
                else:
                    space_name = node.spec.indices[ax].space.name
                    if space_name in space_to_sym:
                        dims_b.append(SymDim(space_to_sym[space_name], 1))
                    else:
                        # Keep broadcast-created axes fixed unless an explicit
                        # IndexSpace binding or a downstream symbolic peer proves
                        # otherwise; never infer axis identity from extent alone.
                        dims_b.append(SymDim(None, d))
                    broadcast_created[i].add(ax)
            broadcast_created[i].update(kept_bc)
            s = tuple(dims_b)
        elif node.op == "slice":
            src_s = sym_shapes[args[0]]
            src_trace = plan.steps[args[0]].node.spec.shape
            dims: list[SymDim] = []
            for ax, (start, stop) in enumerate(a["ranges"]):
                if start == 0 and stop == src_trace[ax]:
                    dims.append(src_s[ax])
                    if ax in broadcast_created[args[0]]:
                        broadcast_created[i].add(ax)
                else:
                    if not src_s[ax].is_static:
                        raise ValueError(
                            f"step {i} (slice) slices a symbolic axis {ax} ({src_s[ax]})"
                        )
                    dims.append(SymDim(None, stop - start))
            s = tuple(dims)
        elif node.op == "reshape":
            src_s = sym_shapes[args[0]]
            src_trace = plan.steps[args[0]].node.spec.shape
            s = _propagate_reshape(src_s, shape, trace_extents)
            # Preserve broadcast-created metadata for any axis whose extent and
            # leading/trailing element products match identically across reshape.
            if broadcast_created[args[0]]:
                for sax in broadcast_created[args[0]]:
                    if not src_s[sax].is_static:
                        continue
                    ext = src_trace[sax]
                    lead_p = prod(src_trace[:sax])
                    trail_p = prod(src_trace[sax + 1 :])
                    for dax, d in enumerate(shape):
                        if (
                            d == ext
                            and prod(shape[:dax]) == lead_p
                            and prod(shape[dax + 1 :]) == trail_p
                        ):
                            broadcast_created[i].add(dax)
                            bc_reshape_map[(i, dax)] = sax
                            break
        elif node.op == "concat":
            axis = a["axis"]
            # Unify non-concat axes when one operand has a broadcast-created static axis
            # (e.g. concat([x_dyn (N, 1, C), zeros (N, 3, C)], axis=1)).
            merged_nc: list[SymDim] = list(sym_shapes[args[0]])
            for ax in range(len(shape)):
                if ax == axis:
                    continue
                sym_cands = {
                    sym_shapes[ch][ax]
                    for ch in args
                    if not sym_shapes[ch][ax].is_static
                }
                if len(sym_cands) > 1:
                    raise ValueError(
                        f"step {i} (concat) non-concat axis {ax} conflicting symbols: {sym_cands}"
                    )
                if len(sym_cands) == 1:
                    target = next(iter(sym_cands))
                    for ch in args:
                        if sym_shapes[ch][ax] != target and not _upgrade_broadcast_axis(
                            ch, ax, target
                        ):
                            raise ValueError(
                                f"step {i} (concat) non-concat axis {ax} mismatch: "
                                f"{sym_shapes[ch]} vs {target}"
                            )
                    merged_nc[ax] = target
                if all(
                    plan.steps[ch].node.spec.size == 0 or ax in broadcast_created[ch]
                    for ch in args
                ):
                    broadcast_created[i].add(ax)
            concat_syms = {sym_shapes[ch][axis].sym for ch in args}
            if len(concat_syms) != 1:
                raise ValueError(
                    f"step {i} (concat) mixes incompatible symbolic dimensions on concat axis {axis}"
                )
            only_sym = next(iter(concat_syms))
            total_factor = sum(sym_shapes[ch][axis].factor for ch in args)
            s = tuple(
                SymDim(only_sym, total_factor) if ax == axis else merged_nc[ax]
                for ax in range(len(shape))
            )
        elif node.op in ("gather", "indexed_gather"):
            src_s = sym_shapes[args[0]]
            axis = a["axis"]
            if not src_s[axis].is_static:
                raise ValueError(
                    f"step {i} ({node.op}) cannot statically gather symbolic axis {axis}"
                )
            s = tuple(
                SymDim(None, shape[ax]) if ax == axis else src_s[ax]
                for ax in range(len(shape))
            )
            broadcast_created[i] = {
                ax for ax in broadcast_created[args[0]] if ax != axis
            }
            positions = a.get("positions", ())
            if positions and all(p == positions[0] for p in positions):
                broadcast_created[i].add(axis)
        elif node.op in ("scatter_add", "segment_sum"):
            src_s = sym_shapes[args[0]]
            axis = a["axis"]
            if not src_s[axis].is_static:
                raise ValueError(
                    f"step {i} ({node.op}) cannot statically scatter symbolic axis {axis}"
                )
            s = tuple(
                SymDim(None, shape[ax]) if ax == axis else src_s[ax]
                for ax in range(len(shape))
            )
            broadcast_created[i] = {
                ax for ax in broadcast_created[args[0]] if ax != axis
            }
        elif node.op == "reduce":
            src_s = sym_shapes[args[0]]
            red_axes = set(a["axes"])
            s = tuple(d for ax, d in enumerate(src_s) if ax not in red_axes)
            out_ax = 0
            for ax in range(len(src_s)):
                if ax not in red_axes:
                    if ax in broadcast_created[args[0]]:
                        broadcast_created[i].add(out_ax)
                    out_ax += 1
        elif node.op == "einsum":
            # First unify any broadcast-created static axes on shared labels.
            label_sym: dict[str, SymDim] = {}
            for ch, labels in zip(args, a["labels"], strict=True):
                for ax, (lbl, d) in enumerate(zip(labels, sym_shapes[ch], strict=True)):
                    if not d.is_static:
                        if lbl in label_sym and label_sym[lbl] != d:
                            raise ValueError(
                                f"step {i} (einsum) label {lbl!r} conflicting symbols: {label_sym[lbl]} vs {d}"
                            )
                        label_sym[lbl] = d
            for ch, labels in zip(args, a["labels"], strict=True):
                for ax, lbl in enumerate(labels):
                    if (
                        lbl in label_sym
                        and sym_shapes[ch][ax] != label_sym[lbl]
                        and not _upgrade_broadcast_axis(ch, ax, label_sym[lbl])
                    ):
                        raise ValueError(
                            f"step {i} (einsum) label {lbl!r} mismatch: {sym_shapes[ch][ax]} vs {label_sym[lbl]}"
                        )
            label_dims: dict[str, SymDim] = {}
            for ch, labels in zip(args, a["labels"], strict=True):
                for lbl, d in zip(labels, sym_shapes[ch], strict=True):
                    if lbl in label_dims and label_dims[lbl] != d:
                        raise ValueError(
                            f"step {i} (einsum) label {lbl!r} mismatch: {label_dims[lbl]} vs {d}"
                        )
                    label_dims[lbl] = d
            s = tuple(label_dims[lbl] for lbl in a["output"])
            for out_ax, out_lbl in enumerate(a["output"]):
                if not s[out_ax].is_static:
                    continue
                carriers = [
                    (ch, ch_ax)
                    for ch, labels in zip(args, a["labels"], strict=True)
                    for ch_ax, lbl in enumerate(labels)
                    if lbl == out_lbl
                ]
                if carriers and all(
                    plan.steps[ch].node.spec.size == 0 or ch_ax in broadcast_created[ch]
                    for ch, ch_ax in carriers
                ):
                    broadcast_created[i].add(out_ax)
        elif node.op == "cubic_spline_1d":
            x_s = sym_shapes[args[0]]
            c_s = sym_shapes[args[1]]
            if not all(d.is_static for d in c_s):
                raise ValueError(
                    f"step {i} (cubic_spline_1d) requires a static (M, W, 4) coeffs table"
                )
            s = (*x_s, c_s[1])
            for ax in broadcast_created[args[0]]:
                broadcast_created[i].add(ax)
        elif node.op == "runtime_indexed_select":
            src_step = args[0]
            maps_sel = args[1:]
            map_s = sym_shapes[maps_sel[0]]
            for extra_map in maps_sel[1:]:
                if sym_shapes[extra_map] != map_s:
                    raise ValueError(
                        f"step {i} (runtime_indexed_select) maps have mismatched shapes"
                    )
            for ax, mapping in zip(a["axes"], maps_sel, strict=True):
                src_dim = sym_shapes[src_step][ax]
                if src_dim.is_static and ax in broadcast_created[src_step]:
                    targets = map_target_sym.get(mapping, set())
                    unresolved = [
                        t
                        for t in targets
                        if t.sym is not None
                        and t.sym not in trace_extents
                        and t.factor == 1
                    ]
                    if len(unresolved) == 1 and len(targets) == 1:
                        t_new = unresolved[0]
                        assert t_new.sym is not None
                        trace_extents[t_new.sym] = src_dim.factor
                        _upgrade_broadcast_axis(src_step, ax, t_new)
                    else:
                        matching_sym = {
                            t
                            for t in targets
                            if not t.is_static
                            and t.sym in trace_extents
                            and t.concrete(trace_extents) == src_dim.factor
                        }
                        if len(matching_sym) == 1 and len(targets) == 1:
                            _upgrade_broadcast_axis(
                                src_step, ax, next(iter(matching_sym))
                            )
                map_target_sym.setdefault(mapping, set()).add(sym_shapes[src_step][ax])
            src_s = sym_shapes[src_step]
            selected = set(a["axes"])
            s = (map_s[0],) + tuple(
                d for ax, d in enumerate(src_s) if ax not in selected
            )
        elif node.op == "runtime_indexed_max":
            init_step, src_step = args[0], args[1]
            maps_max = args[2:]
            init_s = list(sym_shapes[init_step])
            src_s = sym_shapes[src_step]
            selected_axes = tuple(a["axes"])
            selected_set = set(selected_axes)
            # Validate every index map matches the source domain symbolically so
            # the scatter loop cannot read past a differently-sized map.
            for mapping in maps_max:
                if sym_shapes[mapping][0] != src_s[0]:
                    raise ValueError(
                        f"step {i} (runtime_indexed_max) map step {mapping} domain "
                        f"{sym_shapes[mapping][0]} does not match source domain {src_s[0]}"
                    )
            # Validate unselected source axes match initializer destination axes.
            src_ax = 1
            for ax in range(len(init_s)):
                if ax in selected_set:
                    continue
                if init_s[ax] != src_s[src_ax]:
                    if (
                        init_s[ax].is_static
                        and not src_s[src_ax].is_static
                        and _upgrade_broadcast_axis(init_step, ax, src_s[src_ax])
                    ):
                        init_s[ax] = src_s[src_ax]
                    elif (
                        src_s[src_ax].is_static
                        and not init_s[ax].is_static
                        and _upgrade_broadcast_axis(src_step, src_ax, init_s[ax])
                    ):
                        src_s = sym_shapes[src_step]
                    else:
                        raise ValueError(
                            f"step {i} (runtime_indexed_max) unselected axis {ax} "
                            f"initializer dim {init_s[ax]} does not match source dim "
                            f"{src_s[src_ax]}"
                        )
                src_ax += 1
            for ax, mapping in zip(selected_axes, maps_max, strict=True):
                if init_s[ax].is_static:
                    resolved, upgradeable = _resolve_scatter_target_axis(
                        i,
                        "runtime_indexed_max",
                        ax,
                        shape[ax],
                        node.spec.indices[ax].space.name,
                        mapping,
                    )
                    if not resolved.is_static:
                        if _upgrade_broadcast_axis(init_step, ax, resolved):
                            init_s[ax] = resolved
                        else:
                            raise ValueError(
                                f"step {i} (runtime_indexed_max) axis {ax} cannot bind "
                                f"static initializer dim {init_s[ax]} to {resolved}"
                            )
                    elif upgradeable and ax in broadcast_created[init_step]:
                        broadcast_created[i].add(ax)
                if ax not in broadcast_created[i]:
                    map_target_sym.setdefault(mapping, set()).add(init_s[ax])
            s = tuple(init_s)
        elif node.op == "runtime_indexed_scatter_add":
            src_s = sym_shapes[args[0]]
            maps_sc = args[1:]
            selected_axes = tuple(a["axes"])
            selected_set = set(selected_axes)
            axis_to_map = dict(zip(selected_axes, maps_sc, strict=True))
            # Validate every index map matches the source domain symbolically.
            for mapping in maps_sc:
                if sym_shapes[mapping][0] != src_s[0]:
                    raise ValueError(
                        f"step {i} (runtime_indexed_scatter_add) map step {mapping} domain "
                        f"{sym_shapes[mapping][0]} does not match source domain {src_s[0]}"
                    )
            dims_out: list[SymDim] = []
            src_ax = 1
            for ax, d in enumerate(shape):
                if ax in selected_set:
                    mapping = axis_to_map[ax]
                    resolved, upgradeable = _resolve_scatter_target_axis(
                        i,
                        "runtime_indexed_scatter_add",
                        ax,
                        d,
                        node.spec.indices[ax].space.name,
                        mapping,
                    )
                    dims_out.append(resolved)
                    if upgradeable:
                        broadcast_created[i].add(ax)
                    else:
                        map_target_sym.setdefault(mapping, set()).add(resolved)
                else:
                    dims_out.append(src_s[src_ax])
                    if src_ax in broadcast_created[args[0]]:
                        broadcast_created[i].add(ax)
                    src_ax += 1
            s = tuple(dims_out)
        elif node.op == "runtime_cartesian_select":
            src_step = args[0]
            axis_to_map = dict(zip(a["axes"], args[1:], strict=True))
            for ax, mapping in axis_to_map.items():
                src_dim = sym_shapes[src_step][ax]
                if src_dim.is_static and ax in broadcast_created[src_step]:
                    targets = map_target_sym.get(mapping, set())
                    unresolved = [
                        t
                        for t in targets
                        if t.sym is not None
                        and t.sym not in trace_extents
                        and t.factor == 1
                    ]
                    if len(unresolved) == 1 and len(targets) == 1:
                        t_new = unresolved[0]
                        assert t_new.sym is not None
                        trace_extents[t_new.sym] = src_dim.factor
                        _upgrade_broadcast_axis(src_step, ax, t_new)
                    else:
                        matching_sym = {
                            t
                            for t in targets
                            if not t.is_static
                            and t.sym in trace_extents
                            and t.concrete(trace_extents) == src_dim.factor
                        }
                        if len(matching_sym) == 1 and len(targets) == 1:
                            _upgrade_broadcast_axis(
                                src_step, ax, next(iter(matching_sym))
                            )
                map_target_sym.setdefault(mapping, set()).add(sym_shapes[src_step][ax])
            src_s = sym_shapes[src_step]
            s = tuple(
                sym_shapes[axis_to_map[ax]][0] if ax in axis_to_map else src_s[ax]
                for ax in range(len(shape))
            )
        elif node.op == "runtime_cartesian_scatter_add":
            src_s = sym_shapes[args[0]]
            selected_axes = tuple(a["axes"])
            selected_set = set(selected_axes)
            axis_to_map = dict(zip(selected_axes, args[1:], strict=True))
            # Validate each Cartesian map matches its corresponding source axis domain.
            for ax, mapping in axis_to_map.items():
                if sym_shapes[mapping][0] != src_s[ax]:
                    raise ValueError(
                        f"step {i} (runtime_cartesian_scatter_add) map step {mapping} domain "
                        f"{sym_shapes[mapping][0]} does not match source axis {ax} dim {src_s[ax]}"
                    )
            dims_out = []
            for ax, d in enumerate(shape):
                if ax in selected_set:
                    mapping = axis_to_map[ax]
                    resolved, upgradeable = _resolve_scatter_target_axis(
                        i,
                        "runtime_cartesian_scatter_add",
                        ax,
                        d,
                        node.spec.indices[ax].space.name,
                        mapping,
                    )
                    dims_out.append(resolved)
                    if upgradeable:
                        broadcast_created[i].add(ax)
                    else:
                        map_target_sym.setdefault(mapping, set()).add(resolved)
                else:
                    dims_out.append(src_s[ax])
                    if ax in broadcast_created[args[0]]:
                        broadcast_created[i].add(ax)
            s = tuple(dims_out)
        else:
            raise ValueError(
                f"unsupported primitive in symbolic shape propagation: {node.op}"
            )

        # Validate linearity and exact trace-shape agreement.
        _sym_product(s)
        concrete = tuple(d.concrete(trace_extents) for d in s)
        if concrete != shape:
            raise ValueError(
                f"step {i} ({node.op}) symbolic shape {s} evaluates to {concrete}, "
                f"expected trace shape {shape}"
            )
        sym_shapes.append(s)

    missing_syms = [s for s in symbol_order if s not in trace_extents]
    if missing_syms:
        raise ValueError(f"unused symbols in symbol_order: {missing_syms}")

    return sym_shapes, trace_extents


def _uniform_constant_value(node: typing.Any) -> tuple[bool, typing.Any]:
    """Return ``(True, scalar_val)`` when a constant node has all identical entries."""
    if node.op != "constant":
        return False, None
    vals = node.attrs["values"]
    if not vals:
        return False, None
    first = vals[0]
    if all(v == first for v in vals):
        return True, first
    return False, None


def _constant_scalar_literal(dtype: str, raw_val: typing.Any) -> str:
    if dtype == "bool":
        return (
            "static_cast<unsigned char>(1)"
            if raw_val
            else "static_cast<unsigned char>(0)"
        )
    if dtype == "int64":
        return f"{int(raw_val)}LL"
    return _literal(dtype, raw_val)


def _pack_static_arena(
    plan: typing.Any,
    is_dynamic_step: list[bool],
    uniform_constants: typing.Mapping[int, typing.Any],
    *,
    pinned_static_steps: typing.AbstractSet[int] = frozenset(),
) -> tuple[dict[int, int], dict[int, int], int]:
    """Assign 16-byte-aligned static-arena offsets for all static steps and index tables."""
    # Static steps (inputs, constants, and static-shape intermediates) + index tables.
    # Static inputs/constants/outputs stay live for the full plan; static intermediates
    # reuse free intervals cleanly.
    live: list[tuple[int, int, int]] = []  # (begin, end, last_use)
    step_offsets: dict[int, int] = {}
    table_offsets: dict[int, int] = {}
    peak = 0

    def alloc(nbytes: int, first_step: int, last_step: int) -> int:
        nonlocal peak, live
        if nbytes == 0:
            return 0
        aligned = (nbytes + 15) & ~15
        live = [iv for iv in live if iv[2] >= first_step]
        live.sort(key=lambda iv: iv[0])
        cursor = 0
        for b, e, _ in live:
            if b >= cursor and (b - cursor) >= aligned:
                break
            cursor = max(cursor, e)
        end = cursor + aligned
        peak = max(peak, end)
        live.append((cursor, end, last_step))
        return cursor

    # Pin index tables for the entire plan lifetime.
    full_life = len(plan.steps)
    for i, step in enumerate(plan.steps):
        table_vals = _index_table_values(step.node)
        if table_vals:
            table_offsets[i] = alloc(len(table_vals) * 8, 0, full_life)

    # Allocate all full-lifetime pinned tensors (inputs, constants, and
    # load-time static steps) BEFORE reusable intermediates so earlier expired
    # runtime tensors can never be evicted from `live` and overlapped by a
    # later-numbered pinned tensor.
    static_steps: list[tuple[int, int, bool]] = []
    for i, step in enumerate(plan.steps):
        if step.virtual or is_dynamic_step[i] or i in uniform_constants:
            continue
        node = step.node
        nbytes = int(node.spec.size * node.spec.itemsize)
        is_pinned = node.op in ("input", "constant") or i in pinned_static_steps
        static_steps.append((i, nbytes, is_pinned))

    for i, nbytes, is_pinned in static_steps:
        if is_pinned:
            step_offsets[i] = alloc(nbytes, 0, full_life)

    for i, nbytes, is_pinned in static_steps:
        if not is_pinned:
            step_offsets[i] = alloc(nbytes, i, int(plan.steps[i].last_use))

    return step_offsets, table_offsets, peak


def _sym_reduce_source_index(
    node: typing.Any,
    src_sym: tuple[SymDim, ...],
    dst_sym: tuple[SymDim, ...],
    sym_ids: typing.Mapping[str, int],
) -> tuple[str, SymDim]:
    """Emit dynamic source linear index expression and reduction SymDim for reduce."""
    reduced_axes = tuple(node.attrs["axes"])
    reduced_set = set(reduced_axes)
    red_shape = tuple(src_sym[ax] for ax in reduced_axes)
    red_size = _sym_product(red_shape)

    dst_coords = [
        _sym_coordinate("z", dst_sym, ax, sym_ids) for ax in range(len(dst_sym))
    ]
    red_coords = [
        _sym_coordinate("r", red_shape, ax, sym_ids) for ax in range(len(red_shape))
    ]
    src_coords: list[str] = []
    d_pos = 0
    r_pos = 0
    for ax in range(len(src_sym)):
        if ax in reduced_set:
            src_coords.append(red_coords[r_pos])
            r_pos += 1
        else:
            src_coords.append(dst_coords[d_pos])
            d_pos += 1
    return _sym_flat(src_coords, src_sym, sym_ids), red_size


def _sym_einsum_reduction_term(
    plan: typing.Any,
    i: int,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_ids: typing.Mapping[str, int],
) -> tuple[str, SymDim]:
    """Emit dynamic host-C++17 einsum reduction product and symbolic reduction extent."""
    step = plan.steps[i]
    node = step.node
    domains: dict[str, SymDim] = {}
    for ch, labels in zip(step.inputs, node.attrs["labels"], strict=True):
        domains.update(zip(labels, sym_shapes[ch], strict=True))
    reduced = tuple(lbl for lbl in sorted(domains) if lbl not in node.attrs["output"])
    red_shape = tuple(domains[lbl] for lbl in reduced)
    out_sym = sym_shapes[i]
    out_coords = [
        _sym_coordinate("z", out_sym, ax, sym_ids) for ax in range(len(out_sym))
    ]
    mapping = dict(zip(node.attrs["output"], out_coords, strict=True))
    mapping.update(
        (lbl, _sym_coordinate("r", red_shape, ax, sym_ids))
        for ax, lbl in enumerate(reduced)
    )
    values = [
        f"read_{ch}(ctx, {_sym_flat([mapping[lbl] for lbl in labels], sym_shapes[ch], sym_ids)}, error)"
        for ch, labels in zip(step.inputs, node.attrs["labels"], strict=True)
    ]
    term = values[0]
    for val in values[1:]:
        term = f"({term} * {val})"
    return term, _sym_product(red_shape)


def _sym_eq(a: SymDim, b: SymDim) -> bool:
    return a.sym == b.sym and a.factor == b.factor


def _sym_is_zero(d: SymDim) -> bool:
    return d.is_static and d.factor == 0


def _sym_is_one(d: SymDim) -> bool:
    return d.is_static and d.factor == 1


def _sym_mul_pair(a: SymDim, b: SymDim) -> SymDim | None:
    """Return ``a * b`` as a linear SymDim, or ``None`` if non-linear."""
    if _sym_is_zero(a) or _sym_is_zero(b):
        return SymDim(None, 0)
    if a.sym is not None and b.sym is not None:
        return None
    return SymDim(a.sym or b.sym, a.factor * b.factor)


def _sym_add_same_kind(a: SymDim, b: SymDim) -> SymDim | None:
    """Add two SymDims when they share the same symbol (or either is zero)."""
    if _sym_is_zero(a):
        return b
    if _sym_is_zero(b):
        return a
    if a.sym == b.sym:
        return SymDim(a.sym, a.factor + b.factor)
    return None


def _sym_term_expr(var: str, stride: SymDim, sym_ids: typing.Mapping[str, int]) -> str:
    if _sym_is_one(stride):
        return var
    return f"({var} * ({stride.cpp_expr(sym_ids)}))"


def _coalesce_sym_transpose(
    out_sym: tuple[SymDim, ...], axes: tuple[int, ...]
) -> tuple[tuple[SymDim, ...], tuple[int, ...]]:
    """Coalesce adjacent output axes whose source axes are contiguous and linear."""
    if not out_sym:
        return (), ()
    groups: list[list[int]] = [[axes[0]]]
    group_dims: list[SymDim] = [out_sym[0]]
    for pos in range(1, len(axes)):
        axis = axes[pos]
        merged = (
            _sym_mul_pair(group_dims[-1], out_sym[pos])
            if axis == groups[-1][-1] + 1
            else None
        )
        if merged is not None:
            groups[-1].append(axis)
            group_dims[-1] = merged
        else:
            groups.append([axis])
            group_dims.append(out_sym[pos])
    src_order = sorted(range(len(groups)), key=lambda idx: groups[idx][0])
    rank_of = {g_idx: src_pos for src_pos, g_idx in enumerate(src_order)}
    return tuple(group_dims), tuple(rank_of[g_idx] for g_idx in range(len(groups)))


def _hoisted_sym_einsum_body(
    plan: typing.Any,
    i: int,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_ids: typing.Mapping[str, int],
) -> str:
    """Emit dynamic host-C++17 einsum with hoisted output strides and coalesced reduction loops."""
    step = plan.steps[i]
    node = step.node
    dtype = node.spec.dtype
    if node.spec.size == 0:
        return f"return {_zero(dtype)};"
    acc_dtype = _accumulation_dtype(plan, i)
    acc_ty = _ctype(acc_dtype)
    domains: dict[typing.Any, SymDim] = {}
    for ch, labels in zip(step.inputs, node.attrs["labels"], strict=True):
        domains.update(zip(labels, sym_shapes[ch], strict=True))
    out_lbls = tuple(node.attrs["output"])
    reduced = tuple(lbl for lbl in sorted(domains) if lbl not in out_lbls)
    red_dims = [domains[lbl] for lbl in reduced]
    coeff = _literal(dtype, node.attrs["coefficient"])
    num_c, den_c = node.attrs["coefficient"]

    def _scale(expr: str) -> str:
        if num_c == den_c:
            return expr
        if num_c == -den_c:
            return f"(-({expr}))"
        return f"({expr} * {coeff})"

    if any(_sym_is_zero(d) for d in red_dims):
        narrowed0 = _cast_expr(_zero(acc_dtype), acc_dtype, dtype)
        return f"return check_finite({_scale(narrowed0)}, error, {i});"

    out_sym = sym_shapes[i]
    lines: list[str] = []
    coord_vars: dict[typing.Any, str] = {}
    if len(out_lbls) == 1:
        coord_vars[out_lbls[0]] = "z"
    elif out_lbls:
        lines.append("std::int64_t rem_z = z;")
        for ax in range(len(out_lbls) - 1, 0, -1):
            d_expr = out_sym[ax].cpp_expr(sym_ids)
            lines.append(f"const std::int64_t dz_{ax} = {d_expr};")
            lines.append(f"const std::int64_t qz_{ax} = rem_z / dz_{ax};")
            lines.append(f"const std::int64_t oz_{ax} = rem_z - qz_{ax} * dz_{ax};")
            lines.append(f"rem_z = qz_{ax};")
            coord_vars[out_lbls[ax]] = f"oz_{ax}"
        lines.append("const std::int64_t oz_0 = rem_z;")
        coord_vars[out_lbls[0]] = "oz_0"

    # Per-operand label -> stride (list of SymDims summed if a label repeats).
    op_lstrides: list[dict[typing.Any, list[SymDim]]] = []
    op_bases: list[str] = []
    for op_idx, (ch, labels) in enumerate(
        zip(step.inputs, node.attrs["labels"], strict=True)
    ):
        st = _sym_strides(sym_shapes[ch])
        lmap: dict[typing.Any, list[SymDim]] = {}
        for ax, lbl in enumerate(labels):
            lmap.setdefault(lbl, []).append(st[ax])
        op_lstrides.append(lmap)
        base_terms: list[str] = []
        for lbl in out_lbls:
            for sd in lmap.get(lbl, ()):
                if not _sym_is_zero(sd):
                    base_terms.append(_sym_term_expr(coord_vars[lbl], sd, sym_ids))
        if base_terms:
            lines.append(f"const std::int64_t ob_{op_idx} = {' + '.join(base_terms)};")
            op_bases.append(f"ob_{op_idx}")
        else:
            op_bases.append("0LL")

    # Reduce per-label stride lists to single SymDim when possible so adjacent
    # contiguous reduced axes can coalesce into one flat loop.
    def _single_stride(
        lmap: dict[typing.Any, list[SymDim]], lbl: typing.Any
    ) -> SymDim | None:
        items = lmap.get(lbl, ())
        if not items:
            return SymDim(None, 0)
        acc_s: SymDim | None = items[0]
        for nxt in items[1:]:
            if acc_s is None:
                return None
            acc_s = _sym_add_same_kind(acc_s, nxt)
        return acc_s

    # Coalesce adjacent reduced labels when every operand's strides match s_cur == s_nxt * d_nxt.
    red_groups: list[tuple[SymDim, list[list[SymDim]]]] = []
    r_idx = 0
    while r_idx < len(reduced):
        end = r_idx
        cur_ext = domains[reduced[r_idx]]
        while end + 1 < len(reduced):
            l_cur, l_nxt = reduced[end], reduced[end + 1]
            d_nxt = domains[l_nxt]
            merged_ext = _sym_mul_pair(cur_ext, d_nxt)
            if merged_ext is None:
                break
            can_merge = True
            for op_i in range(len(step.inputs)):
                sc = _single_stride(op_lstrides[op_i], l_cur)
                sn = _single_stride(op_lstrides[op_i], l_nxt)
                if sc is None or sn is None:
                    can_merge = False
                    break
                prod_sn = _sym_mul_pair(sn, d_nxt)
                if prod_sn is None or not _sym_eq(sc, prod_sn):
                    can_merge = False
                    break
            if can_merge:
                cur_ext = merged_ext
                end += 1
            else:
                break
        if end == r_idx:
            g_strides = [
                list(op_lstrides[op_i].get(reduced[end], ()))
                for op_i in range(len(step.inputs))
            ]
        else:
            g_strides = []
            for op_i in range(len(step.inputs)):
                sn = _single_stride(op_lstrides[op_i], reduced[end])
                assert sn is not None
                g_strides.append([] if _sym_is_zero(sn) else [sn])
        red_groups.append((cur_ext, g_strides))
        r_idx = end + 1

    lines.append(f"{acc_ty} value = {_zero(acc_dtype)};")
    cur_offs = list(op_bases)

    def _emit_red(level: int, ind: str) -> None:
        if level == len(red_groups):
            vals = [
                _dyn_read(ch, cur_offs[op_idx]) for op_idx, ch in enumerate(step.inputs)
            ]
            term = vals[0]
            for val in vals[1:]:
                term = f"({term} * {val})"
            lines.append(
                f"{ind}value = value + ({_cast_expr(term, dtype, acc_dtype)});"
            )
            return
        g_ext, g_strides = red_groups[level]
        rvar = f"r_{level}"
        lines.append(f"{ind}const std::int64_t re_{level} = {g_ext.cpp_expr(sym_ids)};")
        lines.append(
            f"{ind}for (std::int64_t {rvar} = 0; {rvar} < re_{level}; ++{rvar}) {{"
        )
        saved = list(cur_offs)
        inner = ind + "    "
        for op_idx in range(len(step.inputs)):
            s_list = [sd for sd in g_strides[op_idx] if not _sym_is_zero(sd)]
            if s_list:
                t_expr = " + ".join(_sym_term_expr(rvar, sd, sym_ids) for sd in s_list)
                expr = (
                    t_expr
                    if cur_offs[op_idx] == "0LL"
                    else f"{cur_offs[op_idx]} + {t_expr}"
                )
                if level + 1 < len(red_groups):
                    v = f"ro_{op_idx}_{level}"
                    lines.append(f"{inner}const std::int64_t {v} = {expr};")
                    cur_offs[op_idx] = v
                else:
                    cur_offs[op_idx] = expr
        _emit_red(level + 1, inner)
        cur_offs[:] = saved
        lines.append(f"{ind}}}")

    _emit_red(0, "")
    narrowed = _cast_expr(f"check_finite(value, error, {i})", acc_dtype, dtype)
    lines.append(f"return check_finite({_scale(narrowed)}, error, {i});")
    return "\n".join(lines)


def _hoisted_sym_reduce_body(
    plan: typing.Any,
    i: int,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_ids: typing.Mapping[str, int],
) -> str:
    """Emit dynamic host-C++17 reduce with hoisted kept offsets and coalesced reduction loops."""
    step = plan.steps[i]
    node = step.node
    child = step.inputs[0]
    dtype = node.spec.dtype
    if node.spec.size == 0:
        return f"return {_zero(dtype)};"
    acc_dtype = _accumulation_dtype(plan, i)
    acc_ty = _ctype(acc_dtype)
    src_sym = sym_shapes[child]
    src_strides = _sym_strides(src_sym)
    red_axes = tuple(node.attrs["axes"])
    if any(_sym_is_zero(src_sym[ax]) for ax in red_axes):
        return f"return {_zero(dtype)};"
    red_set = set(red_axes)
    kept_axes = tuple(ax for ax in range(len(src_sym)) if ax not in red_set)
    out_sym = sym_shapes[i]
    lines: list[str] = []
    base_terms: list[str] = []
    if len(kept_axes) == 1:
        sd = src_strides[kept_axes[0]]
        if not _sym_is_zero(sd):
            base_terms.append(_sym_term_expr("z", sd, sym_ids))
    elif kept_axes:
        lines.append("std::int64_t rem_z = z;")
        coords = [""] * len(kept_axes)
        for k_idx in range(len(kept_axes) - 1, 0, -1):
            d_expr = out_sym[k_idx].cpp_expr(sym_ids)
            lines.append(f"const std::int64_t dz_{k_idx} = {d_expr};")
            lines.append(f"const std::int64_t qz_{k_idx} = rem_z / dz_{k_idx};")
            lines.append(
                f"const std::int64_t oz_{k_idx} = rem_z - qz_{k_idx} * dz_{k_idx};"
            )
            lines.append(f"rem_z = qz_{k_idx};")
            coords[k_idx] = f"oz_{k_idx}"
        lines.append("const std::int64_t oz_0 = rem_z;")
        coords[0] = "oz_0"
        for k_idx, src_ax in enumerate(kept_axes):
            sd = src_strides[src_ax]
            if not _sym_is_zero(sd):
                base_terms.append(_sym_term_expr(coords[k_idx], sd, sym_ids))
    if base_terms:
        lines.append(f"const std::int64_t src_base = {' + '.join(base_terms)};")
        cur_off = "src_base"
    else:
        cur_off = "0LL"

    # Coalesce adjacent contiguous reduced axes into flat spans.
    red_spans: list[tuple[SymDim, SymDim]] = []
    r_idx = 0
    while r_idx < len(red_axes):
        end = r_idx
        cur_ext = src_sym[red_axes[r_idx]]
        while end + 1 < len(red_axes):
            ax_cur, ax_nxt = red_axes[end], red_axes[end + 1]
            merged_ext = _sym_mul_pair(cur_ext, src_sym[ax_nxt])
            prod_st = _sym_mul_pair(src_strides[ax_nxt], src_sym[ax_nxt])
            if (
                merged_ext is not None
                and prod_st is not None
                and _sym_eq(src_strides[ax_cur], prod_st)
            ):
                cur_ext = merged_ext
                end += 1
            else:
                break
        red_spans.append((cur_ext, src_strides[red_axes[end]]))
        r_idx = end + 1

    lines.append(f"{acc_ty} value = {_zero(acc_dtype)};")

    def _emit_loop(level: int, off_expr: str, ind: str) -> None:
        if level == len(red_spans):
            contrib = _cast_expr(_dyn_read(child, off_expr), dtype, acc_dtype)
            lines.append(f"{ind}value = value + ({contrib});")
            return
        span_ext, span_st = red_spans[level]
        rvar = f"r_{level}"
        lines.append(
            f"{ind}const std::int64_t re_{level} = {span_ext.cpp_expr(sym_ids)};"
        )
        lines.append(
            f"{ind}for (std::int64_t {rvar} = 0; {rvar} < re_{level}; ++{rvar}) {{"
        )
        t_expr = _sym_term_expr(rvar, span_st, sym_ids)
        next_expr = t_expr if off_expr == "0LL" else f"{off_expr} + {t_expr}"
        inner = ind + "    "
        if level + 1 < len(red_spans):
            v = f"ro_{level}"
            lines.append(f"{inner}const std::int64_t {v} = {next_expr};")
            _emit_loop(level + 1, v, inner)
        else:
            _emit_loop(level + 1, next_expr, inner)
        lines.append(f"{ind}}}")

    _emit_loop(0, cur_off, "")
    result_expr = _cast_expr("value", acc_dtype, dtype)
    lines.append(f"return check_finite({result_expr}, error, {i});")
    return "\n".join(lines)


def _dyn_read(i: int, index: str) -> str:
    return f"read_{i}(ctx, {index}, error)"


def _dyn_eval_body(
    plan: typing.Any,
    i: int,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_ids: typing.Mapping[str, int],
    table_offsets: typing.Mapping[int, int],
) -> str:
    step = plan.steps[i]
    node, a, args = step.node, step.node.attrs, step.inputs
    dtype = node.spec.dtype
    ty = _ctype(dtype)
    if node.spec.size == 0:
        return f"return {_zero(dtype)};"
    shape = sym_shapes[i]
    c = [_sym_coordinate("z", shape, ax, sym_ids) for ax in range(len(shape))]

    if node.op == "concat":
        axis = a["axis"]
        inner = _sym_product(shape[axis + 1 :])
        if not all(sym_shapes[ch][axis].is_static for ch in args):
            # Dynamic concat along symbolic axis: branch via runtime prefix sums.
            inner_expr = inner.cpp_expr(sym_ids)
            row_width = _sym_product(shape[axis:]).cpp_expr(sym_ids)
            lines = [
                f"const std::int64_t row = z / ({row_width});",
                f"const std::int64_t col = z % ({row_width});",
                "std::int64_t off = 0LL;",
            ]
            for ch in args:
                w_expr = _sym_product((sym_shapes[ch][axis], inner)).cpp_expr(sym_ids)
                lines.append(
                    f"{{ const std::int64_t w = {w_expr}; "
                    f"if (col < off + w) return {_dyn_read(ch, 'row * w + (col - off)')}; "
                    f"off += w; }}"
                )
            lines.append(f"return {_zero(dtype)};")
            return "\n".join(lines)

        # Static concat axis (even when outer/inner axes are symbolic).
        inner_expr = inner.cpp_expr(sym_ids)
        row_width = _sym_product(shape[axis:]).cpp_expr(sym_ids)
        spans: list[tuple[int, int, int]] = []
        offset = 0
        for ch in args:
            w_ax = sym_shapes[ch][axis].factor
            if w_ax:
                spans.append((offset, w_ax, ch))
            offset += w_ax
        if not spans:
            return f"return {_zero(dtype)};"

        def emit_tree(begin: int, end: int) -> str:
            if end - begin == 1:
                start, w_ax, ch = spans[begin]
                idx = (
                    f"(row * ({w_ax}LL * ({inner_expr})) "
                    f"+ (ax_coord - {start}LL) * ({inner_expr}) + inner_coord)"
                )
                return f"return {_dyn_read(ch, idx)};"
            mid = (begin + end) // 2
            return (
                f"if (ax_coord < {spans[mid][0]}LL) {{\n"
                f"{emit_tree(begin, mid)}\n}}"
                f" else {{\n{emit_tree(mid, end)}\n}}"
            )

        return (
            f"const std::int64_t row = z / ({row_width});\n"
            f"const std::int64_t rem = z % ({row_width});\n"
            f"const std::int64_t ax_coord = rem / ({inner_expr});\n"
            f"const std::int64_t inner_coord = rem % ({inner_expr});\n"
            f"{emit_tree(0, len(spans))}"
        )

    if node.op in COMPARISONS:
        op_ty = _ctype(plan.steps[args[0]].node.spec.dtype)
        op_sym = {
            "equal": "==",
            "not_equal": "!=",
            "greater": ">",
            "greater_equal": ">=",
            "less": "<",
            "less_equal": "<=",
        }[node.op]
        return (
            f"const {op_ty} lhs = {_dyn_read(args[0], 'z')};\n"
            f"const {op_ty} rhs = {_dyn_read(args[1], 'z')};\n"
            f"return static_cast<unsigned char>(lhs {op_sym} rhs);"
        )
    if node.op == "logical_not":
        return f"return static_cast<unsigned char>(!({_dyn_read(args[0], 'z')} != 0));"
    if node.op in ("logical_and", "logical_or"):
        op_sym = "&&" if node.op == "logical_and" else "||"
        return (
            f"const unsigned char lhs = {_dyn_read(args[0], 'z')};\n"
            f"const unsigned char rhs = {_dyn_read(args[1], 'z')};\n"
            f"return static_cast<unsigned char>((lhs != 0) {op_sym} (rhs != 0));"
        )
    if node.op == "where":
        return (
            f"const unsigned char cond = {_dyn_read(args[0], 'z')};\n"
            f"const {ty} left = {_dyn_read(args[1], 'z')};\n"
            f"const {ty} right = {_dyn_read(args[2], 'z')};\n"
            "return cond ? left : right;"
        )
    if node.op == "stop_gradient":
        return f"return {_dyn_read(args[0], 'z')};"
    if node.op in (
        "reshape",
        "transpose",
        "slice",
        "broadcast",
        "gather",
        "indexed_gather",
    ):
        child = args[0]
        src_sym = sym_shapes[child]
        if node.op == "reshape":
            index = "z"
        elif node.op == "transpose":
            src = [c[a["axes"].index(ax)] for ax in range(len(src_sym))]
            index = _sym_flat(src, src_sym, sym_ids)
        elif node.op == "slice":
            index = _sym_flat(
                [
                    f"(({coord}) + {int(start)}LL)"
                    for coord, (start, _) in zip(c, a["ranges"], strict=True)
                ],
                src_sym,
                sym_ids,
            )
        elif node.op == "broadcast":
            index = _sym_flat([c[ax] for ax in a["axes"]], src_sym, sym_ids)
        else:
            positions = a.get("positions", ())
            if not positions:
                c[a["axis"]] = "0LL"
            elif all(p == positions[0] for p in positions):
                # Uniform-position gather can be promoted to a symbolic extent
                # along its gather axis; fold directly to the constant index so
                # we never index past the static trace-time positions table.
                c[a["axis"]] = f"{int(positions[0])}LL"
            else:
                table = table_offsets[i]
                c[a["axis"]] = (
                    f"load_elem<std::int64_t>(ctx->static_arena, {table}ULL, static_cast<std::size_t>({c[a['axis']]}))"
                )
            index = _sym_flat(c, src_sym, sym_ids)
        return f"return {_dyn_read(child, index)};"
    if node.op == "cast":
        return f"return check_finite(static_cast<{ty}>({_dyn_read(args[0], 'z')}), error, {i});"
    if node.op == "add":
        # Accumulate from +0.0 to preserve IEEE-754 signed-zero parity while
        # eliding unit (1) and neg-unit (-1) FP multiplies.
        lines = [f"{ty} value = {_zero(dtype)};"]
        for ch, factor in zip(args, a["coefficients"], strict=True):
            num, den = factor
            val_expr = _dyn_read(ch, "z")
            if num == den:
                term_expr = val_expr
            elif num == -den:
                term_expr = f"(-({val_expr}))"
            else:
                term_expr = f"({_literal(dtype, factor)} * {val_expr})"
            lines.append(f"value = value + {term_expr};")
        lines.append(f"return check_finite(value, error, {i});")
        return "\n".join(lines)
    if node.op == "multiply":
        return f"return check_finite({_dyn_read(args[0], 'z')} * {_dyn_read(args[1], 'z')}, error, {i});"
    if node.op == "divide":
        return f"return safe_quotient({_dyn_read(args[0], 'z')}, {_dyn_read(args[1], 'z')}, error, {i});"
    if node.op == "scaled_bilinear":
        ops = ", ".join(_dyn_read(ch, "z") for ch in args)
        return f"return scaled_bilinear({ops}, error, {i});"
    if node.op in TRANSCENDENTALS:
        lines = [f"const {ty} x = {_dyn_read(args[0], 'z')};"]
        if node.op in ("log", "power", "sqrt"):
            pred = (
                f"x >= static_cast<{ty}>(0)"
                if node.op == "sqrt"
                else f"x > static_cast<{ty}>(0)"
            )
            lines.append(
                f"if (!({pred})) {{ if (*error == 0) *error = -{len(plan.steps) + i + 1}; return {_zero(dtype)}; }}"
            )
        if node.op == "power":
            lowered = emit_rational_power_statements(
                "x",
                a["exponent"],
                ctype=ty,
                one_literal=_literal(dtype, (1, 1)),
                mul=lambda lhs, rhs: f"({lhs} * {rhs})",
                div=lambda lhs, rhs: f"({lhs} / {rhs})",
                sqrt=lambda arg: f"std::sqrt({arg})",
                cbrt=lambda arg: f"std::cbrt({arg})",
                prefix=f"pw_{i}",
            )
            if lowered is not None:
                setup_lines, expr = lowered
                lines.extend(setup_lines)
                lines.append(
                    f"return check_finite(static_cast<{ty}>({expr}), error, {i});"
                )
                return "\n".join(lines)
        fn = "std::pow" if node.op == "power" else f"std::{node.op}"
        call_args = (
            f"x, {_literal(dtype, a['exponent'])}" if node.op == "power" else "x"
        )
        lines.append(
            f"return check_finite(static_cast<{ty}>({fn}({call_args})), error, {i});"
        )
        return "\n".join(lines)
    if node.op in BINARY_TRANSCENDENTALS:
        return (
            f"const {ty} y = {_dyn_read(args[0], 'z')};\n"
            f"const {ty} x = {_dyn_read(args[1], 'z')};\n"
            f"return check_finite(static_cast<{ty}>(std::{node.op}(y, x)), error, {i});"
        )
    if node.op == "einsum":
        return _hoisted_sym_einsum_body(plan, i, sym_shapes, sym_ids)
    if node.op == "cubic_spline_1d":
        x_step, c_step = args[0], args[1]
        x_sym = sym_shapes[x_step]
        c_sym = sym_shapes[c_step]
        m_intervals = c_sym[0].factor
        width = c_sym[1].factor
        deriv = int(a["deriv"])
        lower_d = _literal("float64", a["lower"])
        inv_step_d = _literal("float64", a["inv_step"])
        x_flat = _sym_flat(c[:-1], x_sym, sym_ids)
        w_coord = c[-1]
        lines = [
            f"const {ty} x_val = {_dyn_read(x_step, x_flat)};",
            f"const double u_raw = (static_cast<double>(x_val) - {lower_d}) * {inv_step_d};",
        ]
        if deriv >= 1:
            lines.append(
                f"if (u_raw < 0.0 || u_raw >= {float(m_intervals):.1f}) return {_zero(dtype)};"
            )
        lines.extend(
            [
                f"const double u_clamped = u_raw < 0.0 ? 0.0 : (u_raw > {float(m_intervals):.1f} ? {float(m_intervals):.1f} : u_raw);",
                "std::int64_t s_idx = static_cast<std::int64_t>(std::floor(u_clamped));",
                f"if (s_idx >= {m_intervals}LL) s_idx = {m_intervals - 1}LL;",
                "if (s_idx < 0LL) s_idx = 0LL;",
                f"const {ty} inv_h = {_literal(dtype, a['inv_step'])};",
                f"const {ty} dt = static_cast<{ty}>(u_clamped - static_cast<double>(s_idx));",
                f"const std::int64_t base = ((s_idx * {width}LL) + ({w_coord})) * 4LL;",
            ]
        )
        if deriv == 0:
            lines.extend(
                [
                    f"const {ty} a0 = {_dyn_read(c_step, 'base')};",
                    f"const {ty} a1 = {_dyn_read(c_step, 'base + 1LL')};",
                    f"const {ty} a2 = {_dyn_read(c_step, 'base + 2LL')};",
                    f"const {ty} a3 = {_dyn_read(c_step, 'base + 3LL')};",
                    f"return check_finite(a0 + dt * (a1 + dt * (a2 + dt * a3)), error, {i});",
                ]
            )
        elif deriv == 1:
            lines.extend(
                [
                    f"const {ty} a1 = {_dyn_read(c_step, 'base + 1LL')};",
                    f"const {ty} a2 = {_dyn_read(c_step, 'base + 2LL')};",
                    f"const {ty} a3 = {_dyn_read(c_step, 'base + 3LL')};",
                    f"return check_finite((a1 + dt * (static_cast<{ty}>(2) * a2 + static_cast<{ty}>(3) * a3 * dt)) * inv_h, error, {i});",
                ]
            )
        elif deriv == 2:
            lines.extend(
                [
                    f"const {ty} a2 = {_dyn_read(c_step, 'base + 2LL')};",
                    f"const {ty} a3 = {_dyn_read(c_step, 'base + 3LL')};",
                    f"return check_finite((static_cast<{ty}>(2) * a2 + static_cast<{ty}>(6) * a3 * dt) * (inv_h * inv_h), error, {i});",
                ]
            )
        else:
            lines.extend(
                [
                    f"const {ty} a3 = {_dyn_read(c_step, 'base + 3LL')};",
                    f"return check_finite((static_cast<{ty}>(6) * a3) * (inv_h * inv_h * inv_h), error, {i});",
                ]
            )
        return "\n".join(lines)
    if node.op == "runtime_indexed_select":
        child, maps = args[0], args[1:]
        src_sym = sym_shapes[child]
        domain = c[0]
        selected: dict[int, str] = {}
        lines = []
        err_code = -(2 * len(plan.steps) + i + 1)
        for ordinal, (ax, mapping) in enumerate(zip(a["axes"], maps, strict=True)):
            raw_var = f"raw_{ordinal}"
            ext_expr = src_sym[ax].cpp_expr(sym_ids)
            lines.append(
                f"const std::int64_t {raw_var} = {_dyn_read(mapping, domain)};"
            )
            lines.append(
                f"if ({raw_var} < 0LL || {raw_var} >= ({ext_expr})) "
                f"{{ if (*error == 0) *error = {err_code}; return {_zero(dtype)}; }}"
            )
            selected[ax] = raw_var
        coords: list[str] = []
        out_ax = 1
        for ax in range(len(src_sym)):
            if ax in selected:
                coords.append(selected[ax])
            else:
                coords.append(c[out_ax])
                out_ax += 1
        lines.append(f"return {_dyn_read(child, _sym_flat(coords, src_sym, sym_ids))};")
        return "\n".join(lines)
    if node.op in ("runtime_cartesian_select", "runtime_cartesian_scatter_add"):
        child, maps = args[0], args[1:]
        src_sym = sym_shapes[child]
        select = node.op == "runtime_cartesian_select"
        coords = list(c)
        lines = [] if select else [f"{ty} value = {_zero(dtype)};"]
        err_code = -(2 * len(plan.steps) + i + 1)
        for ordinal, (ax, mapping) in enumerate(zip(a["axes"], maps, strict=True)):
            pos = c[ax] if select else f"rl_{ordinal}"
            if not select:
                lines.append(
                    f"for (std::int64_t {pos} = 0; {pos} < ({src_sym[ax].cpp_expr(sym_ids)}); ++{pos}) {{"
                )
            raw_var = f"raw_{ordinal}"
            ext_expr = (src_sym[ax] if select else shape[ax]).cpp_expr(sym_ids)
            lines.append(f"const std::int64_t {raw_var} = {_dyn_read(mapping, pos)};")
            lines.append(
                f"if ({raw_var} < 0LL || {raw_var} >= ({ext_expr})) "
                f"{{ if (*error == 0) *error = {err_code}; return {_zero(dtype)}; }}"
            )
            coords[ax] = raw_var if select else pos
            if not select:
                lines.append(f"if ({raw_var} == ({c[ax]})) {{")
        contrib = _dyn_read(child, _sym_flat(coords, src_sym, sym_ids))
        if select:
            lines.append(f"return {contrib};")
        else:
            lines.append(f"value = value + {contrib};")
            lines.extend("}}" for _ in maps)
            lines.append(f"return check_finite(value, error, {i});")
        return "\n".join(lines)
    if node.op == "scatter_add":
        child = args[0]
        src_sym = sym_shapes[child]
        axis = a["axis"]
        if src_sym[axis].is_static and src_sym[axis].factor == 0:
            return f"return {_zero(dtype)};"
        positions = a["positions"]
        target = c[axis]
        if not positions:
            return f"return {_zero(dtype)};"
        if positions == tuple(range(positions[0], positions[0] + len(positions))):
            start, stop = positions[0], positions[0] + len(positions)
            src = list(c)
            src[axis] = f"(t - {start}LL)"
            return (
                f"const std::int64_t t = {target};\n"
                f"if (t >= {start}LL && t < {stop}LL) {{\n"
                f"    return check_finite({_dyn_read(child, _sym_flat(src, src_sym, sym_ids))}, error, {i});\n"
                "}\n"
                f"return {_zero(dtype)};"
            )
        table = table_offsets[i]
        target_extent = node.spec.shape[axis]
        src = list(c)
        src[axis] = "r"
        return (
            f"{ty} value = {_zero(dtype)};\n"
            f"const std::int64_t t64 = {target};\n"
            f"const std::int64_t begin = load_elem<std::int64_t>(ctx->static_arena, {table}ULL, static_cast<std::size_t>(t64));\n"
            f"const std::int64_t end = load_elem<std::int64_t>(ctx->static_arena, {table}ULL, static_cast<std::size_t>(t64 + 1LL));\n"
            "for (std::int64_t q = begin; q < end; ++q) {\n"
            f"    const std::int64_t r = load_elem<std::int64_t>(ctx->static_arena, {table}ULL, static_cast<std::size_t>({int(target_extent) + 1}LL + q));\n"
            f"    value = value + {_dyn_read(child, _sym_flat(src, src_sym, sym_ids))};\n"
            "}\n"
            f"return check_finite(value, error, {i});"
        )
    if node.op == "segment_sum":
        child = args[0]
        src_sym = sym_shapes[child]
        table = table_offsets[i]
        axis = a["axis"]
        seg = c[axis]
        src = list(c)
        src[axis] = "r"
        return (
            f"{ty} value = {_zero(dtype)};\n"
            f"const std::int64_t s64 = {seg};\n"
            f"const std::int64_t begin = load_elem<std::int64_t>(ctx->static_arena, {table}ULL, static_cast<std::size_t>(s64));\n"
            f"const std::int64_t end = load_elem<std::int64_t>(ctx->static_arena, {table}ULL, static_cast<std::size_t>(s64 + 1LL));\n"
            "for (std::int64_t r = begin; r < end; ++r)\n"
            f"    value = value + {_dyn_read(child, _sym_flat(src, src_sym, sym_ids))};\n"
            f"return check_finite(value, error, {i});"
        )
    if node.op == "reduce":
        return _hoisted_sym_reduce_body(plan, i, sym_shapes, sym_ids)
    raise ValueError(f"unsupported dynamic CPU/WASM resident primitive: {node.op}")


def _gemm_sym_dims(
    plan: typing.Any,
    i: int,
    sym_shapes: list[tuple[SymDim, ...]],
) -> tuple[SymDim, SymDim, SymDim, SymDim]:
    """Compute symbolic (batch, m, n, k) for a direct GEMM einsum step."""
    step = plan.steps[i]
    node = step.node
    g = gemm_contract(node)
    if g is None:
        raise ValueError("direct GEMM step missing GemmContract")
    domains: dict[str, SymDim] = {}
    for ch, labels in zip(step.inputs, node.attrs["labels"], strict=True):
        domains.update(zip(labels, sym_shapes[ch], strict=True))
    left_labels, right_labels = node.attrs["labels"]
    out_labels = node.attrs["output"]
    left_set = set(left_labels)
    right_set = set(right_labels)
    out_set = set(out_labels)
    batch_lbls = [lbl for lbl in out_labels if lbl in left_set and lbl in right_set]
    m_lbls = [lbl for lbl in out_labels if lbl in left_set and lbl not in right_set]
    n_lbls = [lbl for lbl in out_labels if lbl in right_set and lbl not in left_set]
    k_lbls = [lbl for lbl in left_labels if lbl in right_set and lbl not in out_set]
    b_dim = _sym_product([domains[lbl] for lbl in batch_lbls])
    m_dim = _sym_product([domains[lbl] for lbl in m_lbls])
    n_dim = _sym_product([domains[lbl] for lbl in n_lbls])
    k_dim = _sym_product([domains[lbl] for lbl in k_lbls])
    return b_dim, m_dim, n_dim, k_dim


def emit_cpu_resident_dynamic_source(
    plan: typing.Any,
    *,
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]],
    symbol_order: typing.Sequence[str],
    static_input_names: typing.Iterable[str] = (),
    index_target_symbols: typing.Mapping[str, str] | None = None,
    weight_storage_dtype: str = "float32",
    prefix: str = "gqc_",
    extra_cpp: str = "",
    shared_weights_layout: typing.Mapping[str, typing.Any] | None = None,
) -> tuple[str, dict[str, typing.Any]]:
    """Emit portable C++17 / WASM dynamic-extent resident source and layout metadata.

    When ``shared_weights_layout`` (e.g. the ``weights_bin`` section from an E/F
    manifest) is provided, static weight inputs reuse the exact byte offsets of
    that primary ``weights.bin`` blob and any non-uniform constants or index
    tables in this plan are embedded inline in the generated C++ source so a
    companion program (such as analytic HVP) loads the exact same weight file
    with zero duplicate weight storage.
    """
    if not _PREFIX_RE.match(prefix):
        raise ValueError("CPU resident symbol prefix must be empty or a C identifier")
    if weight_storage_dtype not in ("float32", "float16"):
        raise ValueError("weight_storage_dtype must be 'float32' or 'float16'")
    for step in plan.steps:
        if (
            not step.virtual
            and step.layout is not None
            and not step.layout.is_c_contiguous
        ):
            raise ValueError(
                "dynamic CPU resident emitter requires C-contiguous layouts; plan with layouts=False"
            )
    for _, idx in plan.outputs:
        step = plan.steps[idx]
        if step.virtual or step.last_use != len(plan.steps):
            raise ValueError(
                "resident outputs must be materialized and pinned for the full plan lifetime"
            )
    for idx in plan.inputs:
        step = plan.steps[idx]
        if step.virtual or step.last_use != len(plan.steps):
            raise ValueError(
                "resident inputs must be pinned for the full plan lifetime"
            )

    static_names = frozenset(static_input_names)
    known_inputs = {plan.steps[idx].node.attrs["name"] for idx in plan.inputs}
    unknown = static_names - known_inputs
    if unknown:
        raise ValueError(f"unknown static input names: {sorted(unknown)}")

    sym_order = tuple(symbol_order)
    sym_ids = {s: idx for idx, s in enumerate(sym_order)}
    sym_shapes, trace_extents = propagate_symbolic_shapes(
        plan,
        dynamic_axes,
        sym_order,
        index_target_symbols=index_target_symbols,
    )

    # Detect uniform constants (all elements identical) so they emit as inline
    # scalar literals instead of occupying arena/blob bytes or blocking dynamic shapes.
    # Exclude public outputs so constant outputs stay materialized in static_arena.
    output_step_set = {idx for _, idx in plan.outputs}
    uniform_constants: dict[int, typing.Any] = {}
    for i, step in enumerate(plan.steps):
        if i in output_step_set:
            continue
        if step.node.op == "constant":
            is_unif, val = _uniform_constant_value(step.node)
            if is_unif:
                uniform_constants[i] = val

    # Classify each step as static vs dynamic (depends on a runtime symbol).
    is_dynamic_step: list[bool] = [
        (not _sym_product(s).is_static) and (i not in uniform_constants)
        for i, s in enumerate(sym_shapes)
    ]
    for idx in plan.inputs:
        name = plan.steps[idx].node.attrs["name"]
        if name in static_names and is_dynamic_step[idx]:
            raise ValueError(f"static weight input {name!r} cannot have dynamic axes")

    static_offsets, table_offsets, static_arena_bytes = _pack_static_arena(
        plan, is_dynamic_step, uniform_constants
    )

    # Assign dynamic slot IDs and compile-time DynSlotSpec descriptors.
    dyn_slot_id: dict[int, int] = {}
    dyn_slot_specs: list[tuple[int, int, int, int]] = []
    full_life = len(plan.steps)
    for i, step in enumerate(plan.steps):
        if step.virtual or not is_dynamic_step[i] or i in uniform_constants:
            continue
        total = _sym_product(sym_shapes[i])
        assert total.sym is not None
        sid = sym_ids[total.sym]
        bytes_per_unit = int(total.factor * step.node.spec.itemsize)
        first = 0 if step.node.op == "input" else i
        last = full_life if step.node.op == "input" else int(step.last_use)
        dyn_slot_id[i] = len(dyn_slot_specs)
        dyn_slot_specs.append((sid, bytes_per_unit, first, last))

    def step_arena_and_offset(idx: int) -> tuple[str, str]:
        if idx in dyn_slot_id:
            return "ctx->dynamic_arena", f"ctx->dyn_offsets[{dyn_slot_id[idx]}]"
        return "ctx->static_arena", f"{static_offsets[idx]}ULL"

    # Collect static records (constants + index tables) using static_arena offsets.
    static_records: list[tuple[int, bytes]] = []
    # Reuse _collect_static_records logic mapped onto static_offsets / table_offsets.
    orig_records = _collect_static_records(plan)
    # Build lookup from step -> static record raw bytes directly so offsets match static_offsets.
    import struct
    from fractions import Fraction

    static_entries: list[dict[str, int]] = []
    inline_static_entries: list[dict[str, int]] = []
    inline_static_chunks: list[bytes] = []
    inline_cursor = 0
    blob_cursor = 0
    use_shared_weights = shared_weights_layout is not None
    shared_by_name: dict[str, typing.Mapping[str, typing.Any]] = {}
    if use_shared_weights:
        assert shared_weights_layout is not None
        shared_by_name = {
            str(entry["name"]): entry for entry in shared_weights_layout["weights"]
        }

    def _record_static_bytes(arena_off: int, raw: bytes) -> None:
        nonlocal blob_cursor, inline_cursor
        static_records.append((arena_off, raw))
        if use_shared_weights:
            inline_static_entries.append(
                {
                    "arena_offset": arena_off,
                    "blob_offset": inline_cursor,
                    "nbytes": len(raw),
                }
            )
            inline_static_chunks.append(raw)
            inline_cursor += len(raw)
        else:
            static_entries.append(
                {
                    "arena_offset": arena_off,
                    "blob_offset": blob_cursor,
                    "nbytes": len(raw),
                }
            )
            blob_cursor += len(raw)

    for step_idx, step in enumerate(plan.steps):
        node = step.node
        if (
            node.op == "constant"
            and node.spec.size
            and step_idx not in uniform_constants
        ):
            dt = node.spec.dtype
            vals = node.attrs["values"]
            if dt == "bool":
                raw = bytes(1 if v else 0 for v in vals)
            elif dt == "int64":
                raw = struct.pack(f"<{len(vals)}q", *(int(v) for v in vals))
            elif dt == "float32":
                raw = struct.pack(
                    f"<{len(vals)}f", *(float(Fraction(*pair)) for pair in vals)
                )
            else:
                raw = struct.pack(
                    f"<{len(vals)}d", *(float(Fraction(*pair)) for pair in vals)
                )
            _record_static_bytes(static_offsets[step_idx], raw)
        table_vals = _index_table_values(node)
        if table_vals:
            raw = struct.pack(f"<{len(table_vals)}q", *(int(v) for v in table_vals))
            _record_static_bytes(table_offsets[step_idx], raw)
    del orig_records

    # Build weight entries, public slot table (dynamic inputs + outputs), and validation calls.
    weight_entries: list[dict[str, typing.Any]] = []
    dynamic_inputs: dict[str, dict[str, typing.Any]] = {}
    outputs_meta: dict[str, dict[str, typing.Any]] = {}
    # Slot table exposed via <prefix>model_slot_ptr(ctx, slot_id) / model_slot_bytes(ctx, slot_id)
    # Each entry: (is_dyn, offset_or_dyn_id, static_nbytes)
    public_slots: list[tuple[bool, int, int]] = []
    validation_calls: list[str] = []

    def _sym_shape_json(s: tuple[SymDim, ...]) -> list[typing.Any]:
        return [
            d.factor
            if d.sym is None
            else (d.sym if d.factor == 1 else f"{d.factor}*{d.sym}")
            for d in s
        ]

    for step_idx in plan.inputs:
        step = plan.steps[step_idx]
        node = step.node
        name = node.attrs["name"]
        dtype = node.spec.dtype
        if name in static_names:
            nbytes = int(node.spec.size * node.spec.itemsize)
            use_fp16 = weight_storage_dtype == "float16" and dtype == "float32"
            storage_dtype = "float16" if use_fp16 else dtype
            blob_nbytes = int(node.spec.size * 2) if use_fp16 else nbytes
            if use_shared_weights:
                ref = shared_by_name.get(name)
                if ref is None:
                    raise ValueError(
                        f"weight {name!r} is missing from shared_weights_layout"
                    )
                if (
                    list(ref["shape"]) != list(node.spec.shape)
                    or ref["dtype"] != dtype
                    or ref["storage_dtype"] != storage_dtype
                    or int(ref["blob_nbytes"]) != blob_nbytes
                ):
                    raise ValueError(
                        f"weight {name!r} metadata mismatches shared_weights_layout"
                    )
                entry_blob_offset = int(ref["blob_offset"])
            else:
                entry_blob_offset = blob_cursor
                blob_cursor += blob_nbytes
            weight_entries.append(
                {
                    "name": name,
                    "arena_offset": static_offsets[step_idx],
                    "blob_offset": entry_blob_offset,
                    "nbytes": nbytes,
                    "blob_nbytes": blob_nbytes,
                    "dtype": dtype,
                    "storage_dtype": storage_dtype,
                    "shape": list(node.spec.shape),
                }
            )
        else:
            pub_id = len(public_slots)
            is_dyn = step_idx in dyn_slot_id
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
            total_dim = _sym_product(sym_shapes[step_idx])
            dynamic_inputs[name] = {
                "slot": pub_id,
                "dynamic": is_dyn,
                "dtype": dtype,
                "sym_shape": _sym_shape_json(sym_shapes[step_idx]),
                "bytes_per_unit": int(total_dim.factor * node.spec.itemsize),
                "symbol": total_dim.sym,
            }
            arena_expr, off_expr = step_arena_and_offset(step_idx)
            count_expr = f"static_cast<std::size_t>({total_dim.cpp_expr(sym_ids)})"
            if dtype in ("float32", "float64"):
                validation_calls.append(
                    f"validate_real_span<{_ctype(dtype)}>({arena_expr}, {off_expr}, {count_expr}, &err, {step_idx});"
                )
            elif dtype == "bool":
                validation_calls.append(
                    f"validate_bool_span({arena_expr}, {off_expr}, {count_expr}, &err, {step_idx});"
                )

    for name, step_idx in plan.outputs:
        step = plan.steps[step_idx]
        node = step.node
        pub_id = len(public_slots)
        is_dyn = step_idx in dyn_slot_id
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
        total_dim = _sym_product(sym_shapes[step_idx])
        outputs_meta[name] = {
            "slot": pub_id,
            "dynamic": is_dyn,
            "dtype": node.spec.dtype,
            "sym_shape": _sym_shape_json(sym_shapes[step_idx]),
            "bytes_per_unit": int(total_dim.factor * node.spec.itemsize),
            "symbol": total_dim.sym,
        }

    ns = f"generativeqc_cpu_resident_dyn_{prefix or 'default'}"
    parts: list[str] = [
        f"""// Generated by GenerativeQC TensorIR Dynamic-Extent CPU/WASM Resident AOT Emitter
#include "cpu_resident_runtime.hpp"

namespace {ns} {{
using namespace generativeqc_tensor_cpu_resident;
"""
    ]
    need_tiled_transpose = False
    tiled_transpose_insert_idx = len(parts)

    emitted_steps: list[int] = []
    emitted_calls: list[str] = []
    gemm_steps = 0

    for i, step in enumerate(plan.steps):
        node = step.node
        ty = _ctype(node.spec.dtype)
        if i in uniform_constants:
            lit = _constant_scalar_literal(node.spec.dtype, uniform_constants[i])
            parts.append(
                f"static inline {ty} read_{i}(const DynamicResidentContext*, std::int64_t, int*) noexcept "
                f"{{ return {lit}; }}\n"
            )
            continue
        if step.virtual:
            body = _dyn_eval_body(plan, i, sym_shapes, sym_ids, table_offsets)
            parts.append(
                f"static inline {ty} read_{i}(const DynamicResidentContext* ctx, std::int64_t z, int* error) noexcept {{\n"
                "(void)ctx; (void)z; (void)error;\n"
                f"{body}\n"
                "}\n"
            )
            continue

        arena_expr, off_expr = step_arena_and_offset(i)
        parts.append(
            f"static inline {ty} read_{i}(const DynamicResidentContext* ctx, std::int64_t z, int*) noexcept "
            f"{{ return load_elem<{ty}>({arena_expr}, {off_expr}, static_cast<std::size_t>(z)); }}\n"
        )
        if node.op in ("input", "constant"):
            continue

        total_dim = _sym_product(sym_shapes[i])
        if total_dim.is_static and total_dim.factor == 0:
            continue

        # 1. Direct GEMM -> Eigen SIMD / portable fallback
        # Exclude uniform-constant operands since they emit inline scalar reads
        # and have no static arena offset; they fall through to the general
        # materialized einsum loop below.
        if (
            step.gemm.startswith("direct-")
            and _accumulation_dtype(plan, i) == node.spec.dtype
            and step.inputs[0] not in uniform_constants
            and step.inputs[1] not in uniform_constants
        ):
            b_dim, m_dim, n_dim, k_dim = _gemm_sym_dims(plan, i, sym_shapes)
            alpha = _literal(node.spec.dtype, node.attrs["coefficient"])
            if step.gemm.startswith("direct-swap-"):
                left_step, right_step = step.inputs[1], step.inputs[0]
                flags = step.gemm.removeprefix("direct-swap-")
                m_eff, n_eff = n_dim, m_dim
            else:
                left_step, right_step = step.inputs[0], step.inputs[1]
                flags = step.gemm.removeprefix("direct-")
                m_eff, n_eff = m_dim, n_dim
            ta = "true" if flags[0] == "T" else "false"
            tb = "true" if flags[1] == "T" else "false"
            a_arena, a_off = step_arena_and_offset(left_step)
            b_arena, b_off = step_arena_and_offset(right_step)
            c_arena, c_off = step_arena_and_offset(i)
            parts.append(
                f"static void step_{i}(DynamicResidentContext* ctx, int* error) noexcept {{\n"
                f"    gemm_rowmajor_ptrs<{ty}, {ta}, {tb}>(\n"
                f"        {a_arena}, {a_off}, {b_arena}, {b_off}, {c_arena}, {c_off},\n"
                f"        {b_dim.cpp_expr(sym_ids)}, {m_eff.cpp_expr(sym_ids)}, "
                f"{n_eff.cpp_expr(sym_ids)}, {k_dim.cpp_expr(sym_ids)}, {alpha}, error, {i});\n"
                "}\n"
            )
            emitted_steps.append(i)
            emitted_calls.append(f"step_{i}(ctx, &err); if (err) return err;")
            gemm_steps += 1
            continue

        # 2. Vectorized outer-domain runtime_indexed_scatter_add / runtime_indexed_max
        if node.op in ("runtime_indexed_scatter_add", "runtime_indexed_max"):
            is_max = node.op == "runtime_indexed_max"
            src_step = step.inputs[1] if is_max else step.inputs[0]
            maps = step.inputs[2:] if is_max else step.inputs[1:]
            src_sym = sym_shapes[src_step]
            dst_sym = sym_shapes[i]
            dst_total = _sym_product(dst_sym).cpp_expr(sym_ids)
            domain_len_expr = src_sym[0].cpp_expr(sym_ids)
            inner_sym = src_sym[1:]
            inner_len_expr = _sym_product(inner_sym).cpp_expr(sym_ids)
            err_code = -(2 * len(plan.steps) + i + 1)
            axes_t = tuple(node.attrs["axes"])

            if is_max:
                init_step = step.inputs[0]
                if (
                    not plan.steps[init_step].virtual
                    and init_step not in uniform_constants
                ):
                    init_arena, init_off = step_arena_and_offset(init_step)
                    init_code = (
                        f"    if (dst_total > 0) std::memmove(dst_arena + dst_off, {init_arena} + {init_off}, "
                        f"static_cast<std::size_t>(dst_total) * sizeof({ty}));"
                    )
                else:
                    init_code = (
                        f"    for (std::int64_t z = 0; z < dst_total; ++z)\n"
                        f"        store_elem<{ty}>(dst_arena, dst_off, static_cast<std::size_t>(z), {_dyn_read(init_step, 'z')});"
                    )
            else:
                init_code = (
                    f"    if (dst_total > 0) std::memset(dst_arena + dst_off, 0, "
                    f"static_cast<std::size_t>(dst_total) * sizeof({ty}));"
                )

            # Fast path: single axis-0 scatter with materialized source ->
            # hoist index load + bounds check once per domain entry and run
            # unit-stride SIMD feature accumulation over inner_len.
            if (
                axes_t == (0,)
                and not plan.steps[src_step].virtual
                and src_step not in uniform_constants
            ):
                src_arena, src_off = step_arena_and_offset(src_step)
                dst_ax0_expr = dst_sym[0].cpp_expr(sym_ids)
                inner_update = (
                    "            if (sp[f] > dp[f]) dp[f] = sp[f];"
                    if is_max
                    else "            dp[f] += sp[f];"
                )
                parts.append(
                    f"static void step_{i}(DynamicResidentContext* ctx, int* error) noexcept {{\n"
                    f"    unsigned char* dst_arena = {arena_expr};\n"
                    f"    const std::size_t dst_off = {off_expr};\n"
                    f"    const std::int64_t dst_total = {dst_total};\n"
                    f"    const std::int64_t domain_len = {domain_len_expr};\n"
                    f"    const std::int64_t inner_len = {inner_len_expr};\n"
                    f"    const std::int64_t dst_ax0 = {dst_ax0_expr};\n"
                    f"{init_code}\n"
                    f"    {ty}* dst_ptr = (dst_total > 0) ? reinterpret_cast<{ty}*>(dst_arena + dst_off) : nullptr;\n"
                    f"    const {ty}* src_ptr = (domain_len > 0 && inner_len > 0) ? reinterpret_cast<const {ty}*>({src_arena} + {src_off}) : nullptr;\n"
                    "    for (std::int64_t e = 0; e < domain_len; ++e) {\n"
                    f"        const std::int64_t raw_0 = {_dyn_read(maps[0], 'e')};\n"
                    f"        if (raw_0 < 0LL || raw_0 >= dst_ax0) {{ if (*error == 0) *error = {err_code}; return; }}\n"
                    "        if (inner_len > 0) {\n"
                    f"            {ty}* dp = dst_ptr + raw_0 * inner_len;\n"
                    f"            const {ty}* sp = src_ptr + e * inner_len;\n"
                    "            for (std::int64_t f = 0; f < inner_len; ++f) {\n"
                    f"    {inner_update}\n"
                    "            }\n"
                    "        }\n"
                    "    }\n"
                    f"    if (dst_total > 0) validate_real_span<{ty}>(dst_arena, dst_off, static_cast<std::size_t>(dst_total), error, {i});\n"
                    "}\n"
                )
            else:
                # General outer-domain hoisted scatter (still loads & validates
                # every map[e] once per domain entry instead of per inner element).
                selected: dict[int, str] = {}
                check_lines: list[str] = []
                for ordinal, (ax, mapping) in enumerate(zip(axes_t, maps, strict=True)):
                    raw_var = f"raw_{ordinal}"
                    ext_expr = dst_sym[ax].cpp_expr(sym_ids)
                    check_lines.append(
                        f"        const std::int64_t {raw_var} = {_dyn_read(mapping, 'e')};"
                    )
                    check_lines.append(
                        f"        if ({raw_var} < 0LL || {raw_var} >= ({ext_expr})) "
                        f"{{ if (*error == 0) *error = {err_code}; return; }}"
                    )
                    selected[ax] = raw_var
                c_inner = [
                    _sym_coordinate("f", inner_sym, ax, sym_ids)
                    for ax in range(len(inner_sym))
                ]
                dst_coords: list[str] = []
                in_ax = 0
                for ax in range(len(dst_sym)):
                    if ax in selected:
                        dst_coords.append(selected[ax])
                    else:
                        dst_coords.append(c_inner[in_ax])
                        in_ax += 1
                dst_flat = _sym_flat(dst_coords, dst_sym, sym_ids)
                if is_max:
                    update_code = (
                        f"            const {ty} cur = load_elem<{ty}>(dst_arena, dst_off, static_cast<std::size_t>(dst));\n"
                        f"            if (val > cur) store_elem<{ty}>(dst_arena, dst_off, static_cast<std::size_t>(dst), val);"
                    )
                else:
                    update_code = (
                        f"            const {ty} cur = load_elem<{ty}>(dst_arena, dst_off, static_cast<std::size_t>(dst));\n"
                        f"            store_elem<{ty}>(dst_arena, dst_off, static_cast<std::size_t>(dst), cur + val);"
                    )
                parts.append(
                    f"static void step_{i}(DynamicResidentContext* ctx, int* error) noexcept {{\n"
                    f"    unsigned char* dst_arena = {arena_expr};\n"
                    f"    const std::size_t dst_off = {off_expr};\n"
                    f"    const std::int64_t dst_total = {dst_total};\n"
                    f"    const std::int64_t domain_len = {domain_len_expr};\n"
                    f"    const std::int64_t inner_len = {inner_len_expr};\n"
                    f"{init_code}\n"
                    "    for (std::int64_t e = 0; e < domain_len; ++e) {\n"
                    f"{chr(10).join(check_lines)}\n"
                    "        const std::int64_t src_base = e * inner_len;\n"
                    "        for (std::int64_t f = 0; f < inner_len; ++f) {\n"
                    f"            const std::int64_t dst = {dst_flat};\n"
                    f"            const {ty} val = {_dyn_read(src_step, 'src_base + f')};\n"
                    f"{update_code}\n"
                    "        }\n"
                    "    }\n"
                    f"    if (dst_total > 0) validate_real_span<{ty}>(dst_arena, dst_off, static_cast<std::size_t>(dst_total), error, {i});\n"
                    "}\n"
                )
            emitted_steps.append(i)
            emitted_calls.append(f"step_{i}(ctx, &err); if (err) return err;")
            continue

        # 3. Materialized axis-0 runtime_indexed_select -> row memcpy per edge
        if (
            node.op == "runtime_indexed_select"
            and tuple(node.attrs["axes"]) == (0,)
            and not plan.steps[step.inputs[0]].virtual
            and step.inputs[0] not in uniform_constants
        ):
            src_step, map_step = step.inputs[0], step.inputs[1]
            src_sym = sym_shapes[src_step]
            dst_sym = sym_shapes[i]
            domain_len_expr = dst_sym[0].cpp_expr(sym_ids)
            inner_len_expr = _sym_product(dst_sym[1:]).cpp_expr(sym_ids)
            src_ax0_expr = src_sym[0].cpp_expr(sym_ids)
            src_arena, src_off = step_arena_and_offset(src_step)
            err_code = -(2 * len(plan.steps) + i + 1)
            parts.append(
                f"static void step_{i}(DynamicResidentContext* ctx, int* error) noexcept {{\n"
                f"    unsigned char* dst_arena = {arena_expr};\n"
                f"    const std::size_t dst_off = {off_expr};\n"
                f"    const unsigned char* src_arena = {src_arena};\n"
                f"    const std::size_t src_off = {src_off};\n"
                f"    const std::int64_t domain_len = {domain_len_expr};\n"
                f"    const std::int64_t inner_len = {inner_len_expr};\n"
                f"    const std::int64_t src_ax0 = {src_ax0_expr};\n"
                f"    const std::size_t row_bytes = static_cast<std::size_t>(inner_len) * sizeof({ty});\n"
                "    run_indexed_loop(domain_len, error, [&](std::int64_t e, int* local_err) {\n"
                f"        const std::int64_t raw_0 = read_{map_step}(ctx, e, local_err);\n"
                f"        if (raw_0 < 0LL || raw_0 >= src_ax0) {{ if (*local_err == 0) *local_err = {err_code}; return; }}\n"
                "        if (row_bytes > 0) {\n"
                "            std::memcpy(dst_arena + dst_off + static_cast<std::size_t>(e) * row_bytes,\n"
                "                        src_arena + src_off + static_cast<std::size_t>(raw_0) * row_bytes,\n"
                "                        row_bytes);\n"
                "        }\n"
                "    });\n"
                "}\n"
            )
            emitted_steps.append(i)
            emitted_calls.append(f"step_{i}(ctx, &err); if (err) return err;")
            continue

        # 4. Materialized concat -> contiguous row-block memcpy
        if node.op == "concat" and all(
            not plan.steps[ch].virtual and ch not in uniform_constants
            for ch in step.inputs
        ):
            axis = int(node.attrs["axis"])
            dst_sym = sym_shapes[i]
            outer_expr = _sym_product(dst_sym[:axis]).cpp_expr(sym_ids)
            inner_dim = _sym_product(dst_sym[axis + 1 :])
            dst_row_expr = _sym_product(dst_sym[axis:]).cpp_expr(sym_ids)
            child_decls: list[str] = []
            copy_stmts: list[str] = []
            for idx_c, ch in enumerate(step.inputs):
                ch_arena, ch_off = step_arena_and_offset(ch)
                w_expr = _sym_product((sym_shapes[ch][axis], inner_dim)).cpp_expr(
                    sym_ids
                )
                child_decls.append(
                    f"    const unsigned char* c_arena_{idx_c} = {ch_arena};\n"
                    f"    const std::size_t c_off_{idx_c} = {ch_off};\n"
                    f"    const std::size_t c_bytes_{idx_c} = static_cast<std::size_t>({w_expr}) * sizeof({ty});"
                )
                copy_stmts.append(
                    f"        if (c_bytes_{idx_c} > 0) {{\n"
                    f"            std::memmove(row_dst + cur_col, c_arena_{idx_c} + c_off_{idx_c} + static_cast<std::size_t>(o) * c_bytes_{idx_c}, c_bytes_{idx_c});\n"
                    f"            cur_col += c_bytes_{idx_c};\n"
                    "        }"
                )
            parts.append(
                f"static void step_{i}(DynamicResidentContext* ctx, int* error) noexcept {{\n"
                f"    unsigned char* dst_arena = {arena_expr};\n"
                f"    const std::size_t dst_off = {off_expr};\n"
                f"    const std::int64_t outer_len = {outer_expr};\n"
                f"    const std::size_t dst_row_bytes = static_cast<std::size_t>({dst_row_expr}) * sizeof({ty});\n"
                "    if (outer_len <= 0 || dst_row_bytes == 0) return;\n"
                f"{chr(10).join(child_decls)}\n"
                "    run_indexed_loop(outer_len, error, [&](std::int64_t o, int*) {\n"
                "        unsigned char* row_dst = dst_arena + dst_off + static_cast<std::size_t>(o) * dst_row_bytes;\n"
                "        std::size_t cur_col = 0;\n"
                f"{chr(10).join(copy_stmts)}\n"
                "    });\n"
                "}\n"
            )
            emitted_steps.append(i)
            emitted_calls.append(f"step_{i}(ctx, &err); if (err) return err;")
            continue

        # 5. Materialized transpose -> identity memcpy / 32x32 tiled 2D/3D transpose
        if (
            node.op == "transpose"
            and not plan.steps[step.inputs[0]].virtual
            and step.inputs[0] not in uniform_constants
        ):
            src_step = step.inputs[0]
            src_arena, src_off = step_arena_and_offset(src_step)
            c_sym, c_axes = _coalesce_sym_transpose(
                sym_shapes[i], tuple(node.attrs["axes"])
            )
            if len(c_sym) <= 1 or c_axes == tuple(range(len(c_sym))):
                size_expr = total_dim.cpp_expr(sym_ids)
                parts.append(
                    f"static void step_{i}(DynamicResidentContext* ctx, int*) noexcept {{\n"
                    f"    const std::int64_t total = {size_expr};\n"
                    f"    if (total > 0) std::memmove({arena_expr} + {off_expr}, {src_arena} + {src_off}, static_cast<std::size_t>(total) * sizeof({ty}));\n"
                    "}\n"
                )
                emitted_steps.append(i)
                emitted_calls.append(f"step_{i}(ctx, &err); if (err) return err;")
                continue
            if (len(c_sym) == 2 and c_axes == (1, 0)) or (
                len(c_sym) == 3 and c_axes == (0, 2, 1)
            ):
                need_tiled_transpose = True
                b_expr = "1LL" if len(c_sym) == 2 else c_sym[0].cpp_expr(sym_ids)
                m_expr = c_sym[-2].cpp_expr(sym_ids)
                n_expr = c_sym[-1].cpp_expr(sym_ids)
                parts.append(
                    f"static void step_{i}(DynamicResidentContext* ctx, int* error) noexcept {{\n"
                    f"    dyn_tiled_transpose_2d<{ty}>({src_arena}, {src_off}, {arena_expr}, {off_expr}, "
                    f"{b_expr}, {m_expr}, {n_expr}, error);\n"
                    "}\n"
                )
                emitted_steps.append(i)
                emitted_calls.append(f"step_{i}(ctx, &err); if (err) return err;")
                continue

        # 6. General materialized loop
        body = _dyn_eval_body(plan, i, sym_shapes, sym_ids, table_offsets)
        size_expr = total_dim.cpp_expr(sym_ids)
        parts.append(
            f"static inline {ty} eval_{i}(const DynamicResidentContext* ctx, std::int64_t z, int* error) noexcept {{\n"
            "(void)ctx; (void)z; (void)error;\n"
            f"{body}\n"
            "}\n"
            f"static void step_{i}(DynamicResidentContext* ctx, int* error) noexcept {{\n"
            f"    unsigned char* dst_arena = {arena_expr};\n"
            f"    const std::size_t dst_off = {off_expr};\n"
            f"    const std::int64_t total = {size_expr};\n"
            "    run_indexed_loop(total, error, [&](std::int64_t z, int* local_err) {\n"
            f"        store_elem<{ty}>(dst_arena, dst_off, static_cast<std::size_t>(z), eval_{i}(ctx, z, local_err));\n"
            "    });\n"
            "}\n"
        )
        emitted_steps.append(i)
        emitted_calls.append(f"step_{i}(ctx, &err); if (err) return err;")

    if need_tiled_transpose:
        parts.insert(
            tiled_transpose_insert_idx,
            """template <typename T>
static inline void dyn_tiled_transpose_2d(
    const unsigned char* src_arena, std::size_t src_off,
    unsigned char* dst_arena, std::size_t dst_off,
    std::int64_t batch, std::int64_t M, std::int64_t N, int* error) noexcept {
    if (batch <= 0 || M <= 0 || N <= 0) return;
    const T* src = reinterpret_cast<const T*>(src_arena + src_off);
    T* dst = reinterpret_cast<T*>(dst_arena + dst_off);
    const std::int64_t mat = M * N;
    const std::int64_t m_tiles = (M + 31LL) / 32LL;
    const std::int64_t total_tasks = batch * m_tiles;
    run_indexed_loop(total_tasks, error, [&](std::int64_t task, int*) {
        const std::int64_t bi = task / m_tiles;
        const std::int64_t i0 = (task - bi * m_tiles) * 32LL;
        const std::int64_t i1 = (i0 + 32LL < M) ? (i0 + 32LL) : M;
        const T* sb = src + bi * mat;
        T* db = dst + bi * mat;
        for (std::int64_t j0 = 0; j0 < N; j0 += 32LL) {
            const std::int64_t j1 = (j0 + 32LL < N) ? (j0 + 32LL) : N;
            for (std::int64_t i = i0; i < i1; ++i) {
                T* di = db + i * N;
                for (std::int64_t j = j0; j < j1; ++j) {
                    di[j] = sb[j * M + i];
                }
            }
        }
    });
}
""",
        )

    all_copies = [
        {
            "arena_offset": e["arena_offset"],
            "blob_offset": e["blob_offset"],
            "blob_nbytes": e["nbytes"],
            "fp16_to_fp32": False,
        }
        for e in static_entries
    ] + [
        {
            "arena_offset": e["arena_offset"],
            "blob_offset": e["blob_offset"],
            "blob_nbytes": e["blob_nbytes"],
            "fp16_to_fp32": e["storage_dtype"] == "float16",
        }
        for e in weight_entries
    ]
    if use_shared_weights:
        assert shared_weights_layout is not None
        blob_cursor = int(shared_weights_layout["nbytes"])

    inline_static_blob = b"".join(inline_static_chunks)
    inline_copy_rows = ",\n    ".join(
        f"{{{e['arena_offset']}ULL, {e['blob_offset']}ULL, {e['nbytes']}ULL, false}}"
        for e in inline_static_entries
    )
    if inline_static_blob:
        byte_lines: list[str] = []
        for off in range(0, len(inline_static_blob), 24):
            chunk = inline_static_blob[off : off + 24]
            byte_lines.append(", ".join(str(b) for b in chunk))
        inline_blob_decl = (
            f"static const unsigned char kInlineStaticBlob[{len(inline_static_blob)}] = {{\n    "
            + ",\n    ".join(byte_lines)
            + "\n};"
        )
    else:
        inline_blob_decl = "static const unsigned char kInlineStaticBlob[1] = {0};"

    copy_rows = ",\n    ".join(
        f"{{{e['arena_offset']}ULL, {e['blob_offset']}ULL, {e['blob_nbytes']}ULL, {'true' if e['fp16_to_fp32'] else 'false'}}}"
        for e in all_copies
    )
    dyn_spec_rows = ",\n    ".join(
        f"{{{sid}, {bpu}ULL, {first}, {last}}}"
        for sid, bpu, first, last in dyn_slot_specs
    )
    pub_slot_rows = ",\n    ".join(
        f"{{{'true' if is_d else 'false'}, {idx_or_off}ULL, {st_bytes}ULL}}"
        for is_d, idx_or_off, st_bytes in public_slots
    )
    validate_block = "\n    ".join(
        f"{call} if (err) return err;" for call in validation_calls
    )
    step_calls = "\n    ".join(emitted_calls)
    needs_blob = bool(all_copies) or (use_shared_weights and blob_cursor > 0)

    parts.append(
        f"""
struct PublicSlotDesc {{
    bool is_dynamic;
    std::size_t index_or_offset;
    std::size_t static_nbytes;
}};

static constexpr std::size_t kStaticArenaBytes = static_cast<std::size_t>({static_arena_bytes}ULL);
static constexpr std::size_t kWeightsBlobBytes = static_cast<std::size_t>({blob_cursor}ULL);
static constexpr std::size_t kBlobCopyCount = {len(all_copies)}ULL;
static constexpr std::size_t kInlineStaticCopyCount = {len(inline_static_entries)}ULL;
static constexpr std::size_t kNumSyms = {len(sym_order)}ULL;
static constexpr std::size_t kNumDynSlots = {len(dyn_slot_specs)}ULL;
static constexpr std::size_t kNumPublicSlots = {len(public_slots)}ULL;

{inline_blob_decl}
static const BlobCopyEx kInlineStaticCopies[{max(1, len(inline_static_entries))}] = {{
    {inline_copy_rows if inline_copy_rows else "{0ULL, 0ULL, 0ULL, false}"}
}};
static const BlobCopyEx kBlobCopies[{max(1, len(all_copies))}] = {{
    {copy_rows if copy_rows else "{0ULL, 0ULL, 0ULL, false}"}
}};
static const DynSlotSpec kDynSlotSpecs[{max(1, len(dyn_slot_specs))}] = {{
    {dyn_spec_rows if dyn_spec_rows else "{0, 0ULL, 0, 0}"}
}};
static const PublicSlotDesc kPublicSlots[{max(1, len(public_slots))}] = {{
    {pub_slot_rows if pub_slot_rows else "{false, 0ULL, 0ULL}"}
}};

static int run_plan(DynamicResidentContext* ctx) noexcept {{
    int err = 0;
    {validate_block}
    {step_calls}
    (void)ctx;
    return err;
}}

}}  // namespace {ns}

extern "C" {{

void* {prefix}model_create() {{
    auto* ctx = new generativeqc_tensor_cpu_resident::DynamicResidentContext(
        {ns}::kStaticArenaBytes, {ns}::kNumDynSlots, {ns}::kNumSyms);
    if (ctx->static_arena && {ns}::kInlineStaticCopyCount > 0ULL) {{
        for (std::size_t i = 0; i < {ns}::kInlineStaticCopyCount; ++i) {{
            const auto& c = {ns}::kInlineStaticCopies[i];
            if (c.blob_nbytes > 0ULL) {{
                std::memcpy(ctx->static_arena + c.arena_offset,
                            {ns}::kInlineStaticBlob + c.blob_offset, c.blob_nbytes);
            }}
        }}
    }}
    {"ctx->weights_loaded = true;" if not needs_blob else ""}
    return ctx;
}}

void {prefix}model_destroy(void* ptr) {{
    delete static_cast<generativeqc_tensor_cpu_resident::DynamicResidentContext*>(ptr);
}}

std::size_t {prefix}model_static_arena_bytes() {{
    return {ns}::kStaticArenaBytes;
}}

std::size_t {prefix}model_weights_bytes() {{
    return {ns}::kWeightsBlobBytes;
}}

int {prefix}model_load_weights(void* ptr, const unsigned char* blob, std::size_t nbytes) {{
    return generativeqc_tensor_cpu_resident::load_dynamic_blob_ex(
        static_cast<generativeqc_tensor_cpu_resident::DynamicResidentContext*>(ptr),
        blob, nbytes, {ns}::kWeightsBlobBytes, {ns}::kBlobCopies, {ns}::kBlobCopyCount);
}}

int {prefix}model_prepare(void* ptr, const std::int32_t* sym_extents, std::size_t n_syms) {{
    return generativeqc_tensor_cpu_resident::prepare_dynamic_arena(
        static_cast<generativeqc_tensor_cpu_resident::DynamicResidentContext*>(ptr),
        sym_extents, n_syms, {ns}::kDynSlotSpecs, {ns}::kNumDynSlots);
}}

std::size_t {prefix}model_dynamic_arena_bytes(void* ptr) {{
    if (!ptr) return 0;
    return static_cast<generativeqc_tensor_cpu_resident::DynamicResidentContext*>(ptr)->dynamic_used_bytes;
}}

unsigned char* {prefix}model_slot_ptr(void* ptr, std::size_t slot_id) {{
    if (!ptr || slot_id >= {ns}::kNumPublicSlots) return nullptr;
    auto* ctx = static_cast<generativeqc_tensor_cpu_resident::DynamicResidentContext*>(ptr);
    const auto& desc = {ns}::kPublicSlots[slot_id];
    if (desc.is_dynamic) {{
        if (!ctx->prepared) return nullptr;
        if (ctx->dyn_nbytes[desc.index_or_offset] == 0) return nullptr;
        return ctx->dynamic_arena + ctx->dyn_offsets[desc.index_or_offset];
    }}
    return ctx->static_arena + desc.index_or_offset;
}}

std::size_t {prefix}model_slot_bytes(void* ptr, std::size_t slot_id) {{
    if (!ptr || slot_id >= {ns}::kNumPublicSlots) return 0;
    auto* ctx = static_cast<generativeqc_tensor_cpu_resident::DynamicResidentContext*>(ptr);
    const auto& desc = {ns}::kPublicSlots[slot_id];
    if (desc.is_dynamic) {{
        return ctx->prepared ? ctx->dyn_nbytes[desc.index_or_offset] : 0;
    }}
    return desc.static_nbytes;
}}

int {prefix}model_run(void* ptr) {{
    if (!ptr) return -1;
    auto* ctx = static_cast<generativeqc_tensor_cpu_resident::DynamicResidentContext*>(ptr);
    if (!ctx->weights_loaded) return -2;
    if (!ctx->prepared) return -3;
    ctx->last_error = {ns}::run_plan(ctx);
    return ctx->last_error;
}}

}}  // extern "C"
{extra_cpp}
"""
    )

    manifest = {
        "format": "gqc-cpu-resident-v2-dynamic",
        "prefix": prefix,
        "symbols": list(sym_order),
        "trace_extents": dict(trace_extents),
        "static_arena_bytes": static_arena_bytes,
        "num_dynamic_slots": len(dyn_slot_specs),
        "emitted_steps": len(emitted_steps),
        "gemm_steps": gemm_steps,
        "weights_bin": {
            "nbytes": blob_cursor,
            "weight_storage_dtype": weight_storage_dtype,
            "n_static_records": len(static_entries),
            "n_weight_tensors": len(weight_entries),
            "n_parameters": int(sum(prod(e["shape"]) for e in weight_entries)),
            "weights": weight_entries,
        },
        "dynamic_inputs": dynamic_inputs,
        "outputs": outputs_meta,
    }
    return "".join(parts), manifest


def pack_dynamic_weights_blob(
    plan: typing.Any,
    manifest: dict[str, typing.Any],
    weight_feeds: typing.Mapping[str, typing.Any] | None = None,
) -> bytes:
    """Serialize non-uniform constants, index tables, and external weights into a single blob.

    Shared by the CPU/WASM, WebGPU, and CUDA dynamic-extent emitters so all backends
    consume byte-identical ``weights.bin`` artifacts and SHA-256 digests.
    """
    import struct
    from fractions import Fraction

    import numpy as np

    weights = dict(weight_feeds or {})
    output_step_set = {idx for _, idx in plan.outputs}
    blob_parts: list[bytes] = []
    for step_idx, step in enumerate(plan.steps):
        node = step.node
        is_unif, _ = _uniform_constant_value(node)
        if (
            node.op == "constant"
            and node.spec.size
            and (not is_unif or step_idx in output_step_set)
        ):
            dt = node.spec.dtype
            vals = node.attrs["values"]
            if dt == "bool":
                blob_parts.append(bytes(1 if v else 0 for v in vals))
            elif dt == "int64":
                blob_parts.append(
                    struct.pack(f"<{len(vals)}q", *(int(v) for v in vals))
                )
            elif dt == "float32":
                blob_parts.append(
                    struct.pack(
                        f"<{len(vals)}f", *(float(Fraction(*pair)) for pair in vals)
                    )
                )
            else:
                blob_parts.append(
                    struct.pack(
                        f"<{len(vals)}d", *(float(Fraction(*pair)) for pair in vals)
                    )
                )
        table_vals = _index_table_values(node)
        if table_vals:
            blob_parts.append(
                struct.pack(f"<{len(table_vals)}q", *(int(v) for v in table_vals))
            )

    for entry in manifest["weights_bin"]["weights"]:
        name = entry["name"]
        raw_input = weights[name]
        dtype = entry["dtype"]
        storage_dtype = entry["storage_dtype"]
        raw_arr = np.asarray(raw_input)
        if dtype == "int64" and raw_arr.dtype != np.dtype("int64"):
            raise ValueError(f"weight {name!r} must be an int64 array")
        arr = np.asarray(raw_arr, dtype=np.dtype(dtype))
        if list(arr.shape) != entry["shape"]:
            raise ValueError(
                f"weight {name!r} shape mismatch: expected {entry['shape']}, got {list(arr.shape)}"
            )
        if dtype in ("float32", "float64") and not np.all(np.isfinite(arr)):
            raise ValueError(f"weight {name!r} contains non-finite values")
        if storage_dtype == "float16":
            packed = np.asarray(arr, dtype=np.float16)
            if not np.all(np.isfinite(packed)):
                raise ValueError(
                    f"weight {name!r} overflows float16 representation; use weight_storage_dtype='float32'"
                )
            raw = packed.tobytes()
        else:
            raw = arr.tobytes()
        if len(raw) != entry["blob_nbytes"]:
            raise ValueError(
                f"weight {name!r} byte length mismatch: expected {entry['blob_nbytes']}, got {len(raw)}"
            )
        blob_parts.append(raw)

    weights_blob = b"".join(blob_parts)
    if len(weights_blob) != manifest["weights_bin"]["nbytes"]:
        raise AssertionError("packed dynamic weights blob byte count mismatch")
    manifest["weights_bin"]["sha256"] = hashlib.sha256(weights_blob).hexdigest()
    return weights_blob


def pack_cpu_resident_dynamic_bundle(
    plan: typing.Any,
    *,
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]],
    symbol_order: typing.Sequence[str],
    weight_feeds: typing.Mapping[str, typing.Any] | None = None,
    index_target_symbols: typing.Mapping[str, str] | None = None,
    weight_storage_dtype: str = "float32",
    prefix: str = "gqc_",
    extra_cpp: str = "",
    out_dir: str | Path | None = None,
) -> CpuResidentBundle:
    """Emit dynamic-extent C++17 source and pack static data + weights into blob + manifest."""
    weights = dict(weight_feeds or {})
    cpp_source, manifest = emit_cpu_resident_dynamic_source(
        plan,
        dynamic_axes=dynamic_axes,
        symbol_order=symbol_order,
        static_input_names=weights.keys(),
        index_target_symbols=index_target_symbols,
        weight_storage_dtype=weight_storage_dtype,
        prefix=prefix,
        extra_cpp=extra_cpp,
    )
    weights_blob = pack_dynamic_weights_blob(plan, manifest, weights)

    if out_dir is not None:
        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "model.cpp").write_text(cpp_source, encoding="utf-8")
        (target_dir / "weights.bin").write_bytes(weights_blob)
        (target_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )

    return CpuResidentBundle(
        cpp_source=cpp_source,
        weights_blob=weights_blob,
        manifest=manifest,
    )
