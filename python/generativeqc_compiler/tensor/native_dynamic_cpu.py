"""Dynamic-shape native CPU code emission for TensorIR programs.

Lowers symbolic-extent TensorIR DAGs into checked C++ functions backed by a
compiler-planned symbolic arena without specializing concrete orbital extents.
"""

from __future__ import annotations

import typing

from .native_dynamic_common import (
    arena_plan,
    canonical_d2_consumer,
    default_input_access,
    dim_expr,
    execution_nodes,
    flat_coords,
    flat_index,
    fraction_literal,
    label_dims,
    occupied_pair_declaration,
    prepare_program_indices,
    resolve_output_fields,
    runtime_bound,
    runtime_constant,
    size_expr,
    uses_occupied_pairs,
)

if typing.TYPE_CHECKING:
    from .iteration_reuse import IterationReusePlan
    from .program import Program


def emit_cpu_node(
    node: typing.Any, number: int, names: dict[int, str], *, storage: str
) -> list[str]:
    """Emit checked C++ loop code for one dynamic-shape TensorIR node."""
    out = names[number]
    size = size_expr(node.spec)
    lines = [f"  double* {out}={storage};"]
    if node.op == "constant":
        lines.append(
            f"for(std::size_t flat=0;flat<{size};++flat){out}[flat]={runtime_constant(node)};"
        )
    elif node.op == "add":
        terms = []
        for source, coefficient in zip(
            node.inputs, node.attrs["coefficients"], strict=True
        ):
            terms.append(
                f"{fraction_literal(coefficient)}*{names[source._emit_index]}[i]"
            )
        lines += [
            f"  for(std::size_t i=0;i<{size};++i){{",
            f"    const double value={' + '.join(terms)};",
            '    if(!std::isfinite(value)) throw std::runtime_error("nonfinite RCCSD add");',
            f"    {out}[i]=value;",
            "  }",
        ]
    elif node.op == "reshape":
        source = node.inputs[0]
        lines += [
            f'if({size_expr(source.spec)}!={size}) throw std::invalid_argument("runtime reshape size mismatch");',
            f"if({size})std::copy_n({names[source._emit_index]},{size},{out});",
        ]
    elif node.op == "multiply":
        a, b = (names[x._emit_index] for x in node.inputs)
        lines += [
            f"  for(std::size_t i=0;i<{size};++i){{",
            f"    const double value={a}[i]*{b}[i];",
            '    if(!std::isfinite(value)) throw std::runtime_error("nonfinite RCCSD multiply");',
            f"    {out}[i]=value;",
            "  }",
        ]
    elif node.op == "divide":
        a, b = (names[x._emit_index] for x in node.inputs)
        denominator = f"{b}[i]"
        if canonical_d2_consumer(node):
            denominator = (
                "(inputs.canonical_eps ? ::generativeqc::cc::generated::canonical_d2_at("
                f"i,o,v,inputs.canonical_eps,inputs.canonical_level_shift) : {denominator})"
            )
        lines += [
            f"  for(std::size_t i=0;i<{size};++i){{",
            f"    const double denominator={denominator};",
            '    if(denominator==0.0) throw std::runtime_error("zero RCCSD denominator");',
            f"    const double value={a}[i]/denominator;",
            '    if(!std::isfinite(value)) throw std::runtime_error("nonfinite RCCSD divide");',
            f"    {out}[i]=value;",
            "  }",
        ]
    elif node.op == "scaled_bilinear":
        args = [names[x._emit_index] for x in node.inputs]
        lines += [
            f"  for(std::size_t i=0;i<{size};++i){{",
            "    double value=0.0;",
            (
                f"    if(!generated_scaled_bilinear({','.join(f'{arg}[i]' for arg in args)},value)) "
                'throw std::runtime_error("nonfinite RCCSD scaled_bilinear");'
            ),
            f"    {out}[i]=value;",
            "  }",
        ]
    elif node.op == "einsum":
        labels = node.attrs["labels"]
        output = tuple(node.attrs["output"])
        dims = label_dims(node)
        all_labels = sorted(dims)
        reduced = [label for label in all_labels if label not in output]
        lines.append(f"  for(std::size_t flat=0;flat<{size};++flat){{")
        if output:
            lines.append("    std::size_t rem=flat;")
        for label in reversed(output):
            dim = dims[label]
            lines += [f"    const std::size_t l{label}=rem%{dim};", f"    rem/={dim};"]
        lines += ["    double sum=0.0;"]
        indent = "    "
        for label in reduced:
            dim = dims[label]
            lines.append(
                f"{indent}for(std::size_t l{label}=0;l{label}<{dim};++l{label}){{"
            )
            indent += "  "
        factors = []
        for source, source_labels in zip(node.inputs, labels, strict=True):
            factors.append(
                f"{names[source._emit_index]}[{flat_index(tuple(source_labels), source.spec)}]"
            )
        lines.append(f"{indent}sum += {' * '.join(factors)};")
        for _ in reduced:
            indent = indent[:-2]
            lines.append(f"{indent}}}")
        lines += [
            f"    const double value={fraction_literal(node.attrs['coefficient'])}*sum;",
            '    if(!std::isfinite(value)) throw std::runtime_error("nonfinite RCCSD einsum");',
            f"    {out}[flat]=value;",
            "  }",
        ]
    elif node.op == "broadcast":
        source = node.inputs[0]
        axes = tuple(node.attrs["axes"])
        used_axes = set(axes)
        lines += [
            f"  for(std::size_t flat=0;flat<{size};++flat){{",
            "    std::size_t rem=flat;",
        ]
        coords = [""] * len(node.spec.indices)
        for axis in reversed(range(len(node.spec.indices))):
            dim = dim_expr(node.spec.indices[axis])
            if axis in used_axes:
                lines.append(f"    const std::size_t c{axis}=rem%{dim};")
                coords[axis] = f"c{axis}"
            lines.append(f"    rem/={dim};")
        source_index = flat_coords([coords[axis] for axis in axes], source.spec)
        lines += [
            f"    const double value={names[source._emit_index]}[{source_index}];",
            f"    {out}[flat]=value;",
            "  }",
        ]
    elif node.op == "reduce":
        source = node.inputs[0]
        reduced = set(node.attrs["axes"])
        source_size = size_expr(source.spec)
        lines.append(f"  std::fill_n({out},{size},0.0);")
        lines += [
            f"  for(std::size_t flat=0;flat<{source_size};++flat){{",
            "    std::size_t rem=flat;",
        ]
        source_coords = [""] * len(source.spec.indices)
        for axis in reversed(range(len(source.spec.indices))):
            dim = dim_expr(source.spec.indices[axis])
            if axis not in reduced:
                lines.append(f"    const std::size_t c{axis}=rem%{dim};")
                source_coords[axis] = f"c{axis}"
            lines.append(f"    rem/={dim};")
        kept = [
            coord for axis, coord in enumerate(source_coords) if axis not in reduced
        ]
        target_index = flat_coords(kept, node.spec)
        lines += [
            f"    {out}[{target_index}]+={names[source._emit_index]}[flat];",
            "  }",
        ]
    elif node.op == "runtime_indexed_select":
        source = node.inputs[0]
        maps = node.inputs[1:]
        axes = tuple(node.attrs["axes"])
        selected = dict(zip(axes, maps, strict=True))
        lines += [
            f"  for(std::size_t flat=0;flat<{size};++flat){{",
            "    std::size_t rem=flat;",
        ]
        out_coords = [""] * len(node.spec.indices)
        for axis in reversed(range(len(node.spec.indices))):
            dim = dim_expr(node.spec.indices[axis])
            lines += [f"    const std::size_t c{axis}=rem%{dim};", f"    rem/={dim};"]
            out_coords[axis] = f"c{axis}"
        source_coords = []
        remaining = iter(out_coords[1:])
        for axis, index in enumerate(source.spec.indices):
            if axis in selected:
                map_name = names[selected[axis]._emit_index]
                dim = dim_expr(index)
                lines.append(f"    const auto m{axis}={map_name}[c0];")
                lines.append(
                    f'    if(m{axis}<0||static_cast<std::size_t>(m{axis})>={dim}) throw std::runtime_error("runtime triples index out of bounds");'
                )
                source_coords.append(f"static_cast<std::size_t>(m{axis})")
            else:
                source_coords.append(next(remaining))
        source_index = flat_coords(source_coords, source.spec)
        lines += [
            f"    {out}[flat]={names[source._emit_index]}[{source_index}];",
            "  }",
        ]
    elif node.op == "runtime_indexed_scatter_add":
        source = node.inputs[0]
        maps = node.inputs[1:]
        axes = tuple(node.attrs["axes"])
        selected = dict(zip(axes, maps, strict=True))
        source_size = size_expr(source.spec)
        lines.append(f"  std::fill_n({out},{size},0.0);")
        lines += [
            f"  for(std::size_t flat=0;flat<{source_size};++flat){{",
            "    std::size_t rem=flat;",
        ]
        source_coords = [""] * len(source.spec.indices)
        for axis in reversed(range(len(source.spec.indices))):
            dim = dim_expr(source.spec.indices[axis])
            lines += [f"    const std::size_t c{axis}=rem%{dim};", f"    rem/={dim};"]
            source_coords[axis] = f"c{axis}"
        target_coords = []
        remaining = iter(source_coords[1:])
        for axis, index in enumerate(node.spec.indices):
            if axis in selected:
                map_name = names[selected[axis]._emit_index]
                dim = dim_expr(index)
                lines.append(f"    const auto m{axis}={map_name}[c0];")
                lines.append(
                    f'    if(m{axis}<0||static_cast<std::size_t>(m{axis})>={dim}) throw std::runtime_error("runtime triples scatter index out of bounds");'
                )
                target_coords.append(f"static_cast<std::size_t>(m{axis})")
            else:
                target_coords.append(next(remaining))
        target_index = flat_coords(target_coords, node.spec)
        lines += [
            f"    {out}[{target_index}]+={names[source._emit_index]}[flat];",
            "  }",
        ]
    elif node.op == "slice":
        source = node.inputs[0]
        ranges = tuple(node.attrs["ranges"])
        rank = len(node.spec.indices)
        lines += [
            f"  for(std::size_t flat=0;flat<{size};++flat){{",
            "    std::size_t rem=flat;",
        ]
        coords = [""] * rank
        for axis in reversed(range(rank)):
            dim = dim_expr(node.spec.indices[axis])
            lines += [f"    const std::size_t c{axis}=rem%{dim};", f"    rem/={dim};"]
            coords[axis] = (
                f"(c{axis}+{runtime_bound(ranges[axis][0], source.spec.indices[axis])})"
            )
        source_index = flat_coords(coords, source.spec)
        lines += [
            f"    const double value={names[source._emit_index]}[{source_index}];",
            '    if(!std::isfinite(value)) throw std::runtime_error("nonfinite RCCSD slice");',
            f"    {out}[flat]=value;",
            "  }",
        ]
    elif node.op == "scatter_add":
        source = node.inputs[0]
        axis = node.attrs["axis"]
        positions = tuple(node.attrs["positions"])
        if not positions or positions != tuple(range(positions[0], positions[-1] + 1)):
            raise ValueError("runtime RCCSD scatter requires contiguous positions")
        offset = runtime_bound(positions[0], node.spec.indices[axis])
        source_size = size_expr(source.spec)
        lines.append(f"  std::fill_n({out},{size},0.0);")
        lines += [
            f"  for(std::size_t flat=0;flat<{source_size};++flat){{",
            "    std::size_t rem=flat;",
        ]
        coords = [""] * len(source.spec.indices)
        for source_axis in reversed(range(len(source.spec.indices))):
            dim = dim_expr(source.spec.indices[source_axis])
            lines += [
                f"    const std::size_t c{source_axis}=rem%{dim};",
                f"    rem/={dim};",
            ]
            coords[source_axis] = (
                f"(c{source_axis}+{offset})"
                if source_axis == axis
                else f"c{source_axis}"
            )
        target_index = flat_coords(coords, node.spec)
        lines += [
            f"    {out}[{target_index}]+={names[source._emit_index]}[flat];",
            "  }",
        ]
    elif node.op == "transpose":
        source = node.inputs[0]
        rank = len(node.spec.indices)
        axes = tuple(node.attrs["axes"])
        if len(axes) != rank or sorted(axes) != list(range(rank)):
            raise ValueError("invalid native RCCSD transpose permutation")
        source_coords: list[str | None] = [None] * rank
        lines += [
            f"  for(std::size_t flat=0;flat<{size};++flat){{",
            "    std::size_t rem=flat;",
        ]
        for axis in reversed(range(rank)):
            dim = dim_expr(node.spec.indices[axis])
            lines += [
                f"    const std::size_t c{axis}=rem%{dim};",
                f"    rem/={dim};",
            ]
        for out_axis, source_axis in enumerate(axes):
            source_coords[source_axis] = f"c{out_axis}"
        if any(coord is None for coord in source_coords):
            raise ValueError("invalid native RCCSD transpose coordinate map")
        index = typing.cast("list[str]", source_coords)[0] if source_coords else "0"
        for coord, spec_index in zip(
            source_coords[1:], source.spec.indices[1:], strict=True
        ):
            index = f"({index}*{dim_expr(spec_index)}+{coord})"
        lines += [
            f"    const double value={names[source._emit_index]}[{index}];",
            '    if(!std::isfinite(value)) throw std::runtime_error("nonfinite RCCSD transpose");',
            f"    {out}[flat]=value;",
            "  }",
        ]
    else:
        raise ValueError(f"unsupported native RCCSD CPU op {node.op}")
    return lines


def emit_cpu_function(
    program: Program,
    function_name: str,
    output_type: str,
    *,
    signature: str = "const Inputs& inputs",
    input_overrides: dict[str, str] | None = None,
    batch_dim: bool = False,
    output_fields: tuple[str, ...] | None = None,
    reuse_plan: IterationReusePlan | None = None,
    reuse_phase: typing.Literal["prepare", "dynamic"] | None = None,
    dimension_names: tuple[str, ...] = ("o", "v"),
) -> str:
    """Emit a complete runtime-shaped native CPU evaluator function."""
    dtypes = {node.spec.dtype for node in program.live_nodes} - {"int64"}
    if not dtypes <= {"float64"}:
        raise ValueError("native CPU schedules require uniform float64 storage")
    names = prepare_program_indices(program)
    if (reuse_plan is None) != (reuse_phase is None):
        raise ValueError("reuse emission requires both a plan and phase")
    retained = () if reuse_plan is None else reuse_plan.invariant_nodes
    retained_ids = {id(node) for node in retained}
    plan = arena_plan(program, retained_nodes=retained)
    input_overrides = {} if input_overrides is None else dict(input_overrides)
    dimensions = ",".join(f"std::size_t {name}" for name in dimension_names)
    if batch_dim:
        dimensions += ",std::size_t q"
    signature_names = [
        part.strip().split()[-1].lstrip("*&")
        for part in signature.split(",")
        if part.strip()
    ]
    lines = [
        f"inline {output_type} {function_name}({dimensions},{signature},double* arena,std::size_t arena_elements){{",
        *(f"  (void){name};" for name in dimension_names),
        *(["  (void)q;"] if batch_dim else []),
        *(f"  (void){name};" for name in signature_names),
        *(
            ["  [[maybe_unused]] const std::size_t n=checked_add(o,v);"]
            if dimension_names == ("o", "v")
            else []
        ),
        *(
            [occupied_pair_declaration(checked=True)]
            if uses_occupied_pairs(program)
            else []
        ),
        "  std::size_t cursor=0;",
        "  auto allocate=[&](std::size_t count)->double*{",
        "    const auto next=checked_add(cursor,count);",
        '    if(next>arena_elements) throw std::length_error("RCCSD generated CPU arena is too small");',
        "    double* result=arena+cursor; cursor=next; return result;",
        "  };",
        *[
            f"  double* slot{slot}=allocate({size});"
            for slot, size in enumerate(plan.sizes)
        ],
    ]
    for number, node in enumerate(execution_nodes(program)):
        if node.op == "input":
            input_name = node.attrs["name"]
            access = input_overrides.get(input_name)
            if access is None:
                access = default_input_access(input_name)
            ctype = "std::int64_t" if node.spec.dtype == "int64" else "double"
            lines.append(f"  const {ctype}* {names[number]}={access};")
        else:
            selected = reuse_phase is None or (
                (id(node) in retained_ids) == (reuse_phase == "prepare")
            )
            if selected:
                lines += emit_cpu_node(
                    node, number, names, storage=f"slot{plan.node_slots[number]}"
                )
            elif reuse_phase == "dynamic":
                lines.append(
                    f"  const double* {names[number]}=slot{plan.node_slots[number]};"
                )
    if output_type == "void":
        lines.append("}")
        return "\n".join(lines)
    outputs = {
        key: names[typing.cast("typing.Any", value)._emit_index]
        for key, value in program.outputs.items()
    }
    returned = resolve_output_fields(
        output_type, outputs, output_fields=output_fields, cuda=False
    )
    lines.append("  return {" + ",".join(returned) + "};")
    lines.append("}")
    return "\n".join(lines)


def emit_independent_cpu(
    strict: Program,
    fast: Program,
    name: str,
    output_type: str,
    *,
    seeds: tuple[str, ...] = (),
) -> str:
    """Emit paired strict/reassociated CPU functions gated by arena admission."""
    signature = "const Inputs& inputs" + "".join(
        f",const double* {seed}" for seed in seeds
    )
    arguments = (
        "o,v,inputs," + "".join(f"{seed}," for seed in seeds) + "arena,arena_elements"
    )
    return "\n".join(
        [
            *[
                emit_cpu_function(
                    program,
                    f"run_{name}_{variant}_cpu",
                    output_type,
                    signature=signature,
                    input_overrides={seed: seed for seed in seeds},
                )
                for variant, program in (("strict", strict), ("reassociated", fast))
            ],
            (
                f"inline {output_type} run_{name}_cpu(std::size_t o,std::size_t v,{signature},"
                "double* arena,std::size_t arena_elements){"
                f"return {name}_uses_reassociation(o,v)?run_{name}_reassociated_cpu({arguments}):"
                f"run_{name}_strict_cpu({arguments});}}"
            ),
        ]
    )
