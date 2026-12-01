"""Lower stationary component sums to bounded FP64 CPU tiles at build time."""

from generativeqc_compiler.tensor.cpu import describe_cpu_compilation

from .stationary_gradient import (
    _ECP_SOURCES,
    _NONLOCAL_SOURCES,
    _RANGE_EXCHANGE_SOURCE,
    _SOURCES,
    ordered_component_sum,
)

CPU_FORCE_SOURCE_MIN = len(_SOURCES)
CPU_FORCE_SOURCE_MAX = (
    CPU_FORCE_SOURCE_MIN
    + 1
    + len(_RANGE_EXCHANGE_SOURCE)
    + len(_ECP_SOURCES)
    + len(_NONLOCAL_SOURCES)
)
_TILE_ATOMS = 8


def emit_cpu_force_reduction() -> str:
    """Package constant-width helpers; the runtime tiles any admitted molecule."""
    width = 3 * _TILE_ATOMS
    lines = [
        '#include "generativeqc/generativeqc.h"',
        "#include <algorithm>",
        "#include <array>",
        "#include <cstddef>",
        "#include <limits>",
        "#include <memory>",
        "",
    ]
    inventory = []
    cases = []
    for arity in range(CPU_FORCE_SOURCE_MIN, CPU_FORCE_SOURCE_MAX + 1):
        names = tuple(f"source_{index:02d}" for index in range(arity))
        program = ordered_component_sum(
            _TILE_ATOMS, names, {"role": "component-reduction"}
        )
        symbol = f"gqc_force_sum_{arity}"
        prepared, source, resources, _identity = describe_cpu_compilation(
            program, symbol=symbol
        )
        inputs = tuple(
            node.attrs["name"] for node in prepared.live_nodes if node.op == "input"
        )
        total = prepared.outputs["gradient"]
        elements = width * arity
        if (
            tuple(sorted(inputs)) != names
            or total.op != "add"
            or tuple(node.attrs.get("name") for node in total.inputs) != names
            or tuple(total.attrs["coefficients"]) != ((1, 1),) * arity
            or resources["input_count"] != elements
            or resources["output_count"] != width
        ):
            raise RuntimeError("CPU force lowering changed its ordered ABI")
        public = f'extern "C" int {symbol}('
        if source.count(public) != 1:
            raise RuntimeError("CPU force tile entry point is not unique")
        lines.append(source.replace(public, f"static int {symbol}(", 1))
        workspace = resources["required_bytes"]
        order = ", ".join(str(names.index(name)) for name in inputs)
        inventory.append(
            f"    case {arity}: return {workspace} + {elements + width} * sizeof(double);"
        )
        cases.extend(
            [
                f"      case {arity}: {{",
                f"        constexpr std::array<size_t, {arity}> order{{{order}}};",
                f"        std::array<double, {elements}> packed{{}};",
                f"        std::array<double, {width}> tile{{}};",
                "        for (size_t slot = 0; slot < order.size(); ++slot)",
                f"          std::copy_n(input[order[slot]] + offset, count, packed.data() + slot * {width});",
                f"        if ({symbol}(packed.data(), packed.size(), tile.data(), tile.size(), {workspace}))",
                "          return -2;",
                "        std::copy_n(tile.data(), count, candidate.get() + offset);",
                "        break;",
                "      }",
            ]
        )

    lines.extend(
        [
            "static size_t gqc_force_tile_capacity(size_t arity) noexcept {",
            "  switch (arity) {",
            *inventory,
            "    default: return 0;",
            "  }",
            "}",
            'extern "C" GENERATIVEQC_API int generativeqc_cpu_force_reduction_capacity_v1(',
            "    size_t atoms, size_t arity, size_t* bytes) noexcept {",
            "  const auto tile = gqc_force_tile_capacity(arity);",
            "  constexpr size_t per_atom = 3 * sizeof(double);",
            "  if (!bytes || !tile || !atoms || atoms > (std::numeric_limits<size_t>::max() - tile) / per_atom)",
            "    return -1;",
            "  *bytes = atoms * per_atom + tile;",
            "  return 0;",
            "}",
            'extern "C" GENERATIVEQC_API int generativeqc_cpu_force_reduce_v1(',
            "    size_t atoms, size_t arity, const double* const* input, double* output,",
            "    size_t coordinates, size_t budget) noexcept {",
            "  size_t needed = 0;",
            "  if (generativeqc_cpu_force_reduction_capacity_v1(atoms, arity, &needed) ||",
            "      coordinates != atoms * 3 || budget < needed || !input || !output)",
            "    return -1;",
            "  if (std::any_of(input, input + arity, [](auto* source) { return source == nullptr; }))",
            "    return -1;",
            "  // Retain the whole candidate until every tile passes finite-output checks.",
            "  try {",
            "    auto candidate = std::make_unique_for_overwrite<double[]>(coordinates);",
            "    for (size_t offset = 0; offset < coordinates;) {",
            f"      const auto count = std::min(coordinates - offset, size_t{{{width}}});",
            "      switch (arity) {",
            *cases,
            "      default: return -1;",
            "      }",
            "      offset += count;",
            "    }",
            "    std::copy_n(candidate.get(), coordinates, output);",
            "    return 0;",
            "  } catch (...) {",
            "    return -3;",
            "  }",
            "}",
        ]
    )
    return "\n".join(lines) + "\n"
