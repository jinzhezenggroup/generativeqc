"""Target-parameterized shared-memory schedule for affine point/AO adjoints."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .affine_passes import AffineTargetConfig

if TYPE_CHECKING:
    from .ir import Node


_DEFAULT_TARGET = AffineTargetConfig()


def emit_ao_tile_support(target: AffineTargetConfig = _DEFAULT_TARGET) -> str:
    """Emit shared-memory AO adjoint tile helpers sized from ``target``."""
    return f"""
// One warp per (point, right direction), with one output AO per lane.
inline constexpr unsigned ao_tile_rows = {target.ao_tile_rows}, ao_tile_inner = {target.ao_tile_inner};
inline constexpr unsigned ao_tile_points = {target.ao_tile_points}, ao_tile_rights = {target.ao_tile_rights};
inline constexpr unsigned ao_tile_threads = ao_tile_rows * ao_tile_points * ao_tile_rights;
inline constexpr unsigned ao_tile_matrix = ao_tile_inner * (ao_tile_rows + 1);
inline constexpr unsigned ao_tile_panel = ao_tile_inner * ao_tile_points;

__host__ __device__ constexpr unsigned ao_tile_storage(unsigned matrices, unsigned panels) {{
  return matrices * ao_tile_matrix + panels * ao_tile_panel;
}}

inline bool use_ao_adjoint_tiles(Extents shape) {{
  return shape.nao >= ao_tile_rows && shape.nao % ao_tile_rows == 0;
}}

template <unsigned Inputs> struct AoTileTask {{
  const double* inputs[Inputs];
  LaneStrides<Inputs> strides;
  double* output;
  std::size_t output_stride;
}};

template <bool Varying, bool ContractColumn>
__device__ __forceinline__ void load_ao_tile_matrix(
    const double* input, std::size_t stride, std::size_t nao, std::size_t orbital,
    std::size_t begin, unsigned right, unsigned rights, double* tile) {{
  for (unsigned i = threadIdx.x; i < (Varying ? ao_tile_rights : 1) *
                                           ao_tile_inner * ao_tile_rows; i += ao_tile_threads) {{
    const unsigned lane = i / (ao_tile_inner * ao_tile_rows);
    const unsigned k = ContractColumn ? i % ao_tile_inner : i / ao_tile_rows % ao_tile_inner;
    const unsigned j = ContractColumn ? i / ao_tile_inner % ao_tile_rows : i % ao_tile_rows;
    if ((!Varying || right + lane < rights) && begin + k < nao) {{
      const auto offset = ContractColumn ? (orbital + j) * nao + begin + k
                                         : (begin + k) * nao + orbital + j;
      tile[lane * ao_tile_matrix + k * (ao_tile_rows + 1) + j] =
          input[(Varying ? (right + lane) * stride : 0) + offset];
    }}
  }}
}}

template <bool Varying, bool Weighted>
__device__ __forceinline__ void load_ao_tile_panel(
    Extents shape, const double* input, std::size_t stride,
    const double* weight, std::size_t weight_stride, double coefficient,
    std::size_t point, std::size_t begin, unsigned right, unsigned rights, double* tile) {{
  constexpr unsigned count = (Varying ? ao_tile_rights : 1) * ao_tile_panel;
  if (threadIdx.x >= count) return;
  const unsigned lane = threadIdx.x / ao_tile_panel;
  const auto p = point + threadIdx.x / ao_tile_inner % ao_tile_points;
  const auto k = begin + threadIdx.x % ao_tile_inner;
  if ((Varying && right + lane >= rights) || p >= shape.points || k >= shape.nao) return;
  const double ao = input[(right + lane) * stride + p * shape.nao + k];
  if constexpr (Weighted)
    tile[threadIdx.x] = (coefficient * weight[(right + lane) * weight_stride + p]) * ao;
  else
    tile[threadIdx.x] = ao;
}}
"""


TILE_SUPPORT = emit_ao_tile_support()


class AoAdjointTile:
    """Tile the operands of an existing ordered epilogue, without rewriting its sums."""

    def __init__(
        self,
        name: str,
        operands: tuple[Node, ...],
        varying: frozenset[Node] | set[Node],
        *,
        target: AffineTargetConfig = _DEFAULT_TARGET,
    ) -> None:
        self.name = name
        self.operands = operands
        self.varying = varying
        self.target = target
        self.panels: dict[tuple[Node, Node | None, str], str] = {}
        self.matrices: dict[tuple[Node, bool], str] = {}
        self.weights: dict[tuple[Node, str], str] = {}
        self.sums: list[tuple[str, str]] = []

    def add(self, node: Node, name: str, coefficient: str) -> None:
        """Prove a weight and a dot of one density orientation with one AO jet."""
        if (
            node.op != "einsum"
            or len(node.inputs) != 3
            or node.attrs["output"] not in ((0, 1), (0, 2))
        ):
            raise ValueError("AO adjoint tile requires a weighted point/AO contraction")
        weight_indices, first_indices, second_indices = node.attrs["labels"]
        weight, first, second = node.inputs
        output_ao = node.attrs["output"][1]
        contraction_ao = 3 - output_ao
        ao_first = first_indices == (0, contraction_ao)
        ao, matrix = (first, second) if ao_first else (second, first)
        ao_indices, matrix_indices = (
            (first_indices, second_indices)
            if ao_first
            else (second_indices, first_indices)
        )
        if (
            weight_indices != (0,)
            or ao_indices != (0, contraction_ao)
            or matrix_indices
            not in ((output_ao, contraction_ao), (contraction_ao, output_ao))
            or any(
                tuple(axis.space.name for axis in operand.spec.indices) != axes
                for operand, axes in (
                    (weight, ("point",)),
                    (ao, ("point", "ao")),
                    (matrix, ("ao", "ao")),
                )
            )
        ):
            raise ValueError("unsupported AO adjoint tile operand layout")
        column = matrix_indices[1] == contraction_ao
        density = self.matrices.setdefault(
            (matrix, column), f"matrix_{len(self.matrices)}"
        )
        panel_key = (ao, weight, coefficient) if ao_first else (ao, None, "1.0")
        panel = self.panels.setdefault(panel_key, f"panel_{len(self.panels)}")
        panel_offset = (
            "right_lane * ao_tile_panel + "
            if (ao in self.varying or (ao_first and weight in self.varying))
            else ""
        )
        matrix_offset = (
            "right_lane * ao_tile_matrix + " if matrix in self.varying else ""
        )
        matrix_value = f"{density}[{matrix_offset}k * (ao_tile_rows + 1) + output_lane]"
        ao_value = f"{panel}[{panel_offset}point_lane * ao_tile_inner + k]"
        if ao_first:
            term = f"{ao_value} * {matrix_value}"
        else:
            scale = self.weights.setdefault(
                (weight, coefficient), f"weight_{len(self.weights)}"
            )
            term = f"{scale} * {matrix_value} * {ao_value}"
        self.sums.append((name, term))

    def emit(self, epilogue: list[str]) -> tuple[str, tuple[int, int]]:
        """Emit one device tile helper and return its (matrix_tiles, panel_tiles) counts."""

        def binding(node: Node) -> tuple[str, str]:
            index = self.operands.index(node)
            return f"task.inputs[{index}]", f"task.strides.offsets[{index}]"

        def varying(node: Node | None) -> str:
            return "true" if node in self.varying else "false"

        rights_factor = self.target.ao_tile_rights
        allocation, loads = [], []
        matrices = panels = 0
        for (matrix, column), name in self.matrices.items():
            input_, stride = binding(matrix)
            allocation.append(f"  auto* {name} = scratch;")
            count = rights_factor if matrix in self.varying else 1
            matrices += count
            allocation.append(f"  scratch += {count} * ao_tile_matrix;")
            loads.append(
                f"    load_ao_tile_matrix<{varying(matrix)}, {'true' if column else 'false'}>"
                f"({input_}, {stride}, shape.nao, orbital, begin, right, rights, {name});"
            )
        for (ao, weight, scale), name in self.panels.items():
            input_, stride = binding(ao)
            weight_pointer, weight_stride = (
                binding(weight) if weight else ("nullptr", "0")
            )
            per_right = ao in self.varying or weight in self.varying
            allocation.append(f"  auto* {name} = scratch;")
            count = rights_factor if per_right else 1
            panels += count
            allocation.append(f"  scratch += {count} * ao_tile_panel;")
            loads.append(
                f"    load_ao_tile_panel<{'true' if per_right else 'false'}, {str(weight is not None).lower()}>"
                f"(shape, {input_}, {stride}, {weight_pointer}, {weight_stride}, {scale}, "
                f"point, begin, right, rights, {name});"
            )
        weights = []
        for (weight, scale), name in self.weights.items():
            input_, stride = binding(weight)
            weights.append(
                f"  const double {name} = active ? {scale} * "
                f"{input_}[(right + right_lane) * {stride} + p] : 0.0;"
            )
        return "\n".join(
            [
                "template <unsigned Inputs>",
                f"__device__ __forceinline__ void {self.name}(Extents shape, unsigned rights,",
                "    const AoTileTask<Inputs>& task, double* scratch, int* status) {",
                "  const auto orbital_tiles = shape.nao / ao_tile_rows;",
                "  const auto orbital = (blockIdx.x % orbital_tiles) * ao_tile_rows;",
                "  const auto point = (blockIdx.x / orbital_tiles) * ao_tile_points;",
                "  const unsigned right = blockIdx.y * ao_tile_rights;",
                "  const unsigned output_lane = threadIdx.x % ao_tile_rows;",
                "  const unsigned point_lane = threadIdx.x / ao_tile_rows % ao_tile_points;",
                "  const unsigned right_lane = threadIdx.x / (ao_tile_rows * ao_tile_points);",
                "  const auto p = point + point_lane;",
                "  const bool active = p < shape.points && right + right_lane < rights;",
                *allocation[:-1],
                *weights,
                *(f"  double {name} = 0.0;" for name, _ in self.sums),
                "  for (std::size_t begin = 0; begin < shape.nao; begin += ao_tile_inner) {",
                *loads,
                "    __syncthreads();",
                "    if (active) {",
                "      #pragma unroll 4",
                "      for (unsigned k = 0; k < ao_tile_inner; ++k) {",
                *(f"        {name} += {term};" for name, term in self.sums),
                "      }",
                "    }",
                "    __syncthreads();",
                "  }",
                "  if (!active) return;",
                *epilogue,
                "}",
            ]
        ), (matrices, panels)
