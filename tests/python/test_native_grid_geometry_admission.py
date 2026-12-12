"""Execute combined topology/work admission without CUDA initialization."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from conftest import NativeCxx

ROOT = Path(__file__).resolve().parents[2]


def _translation_unit(source: str) -> str:
    host = source[: source.index("unsigned blocks(")]
    # The extracted helper is compiled with a host-only C++ compiler.
    host = host.replace("__host__ __device__ ", "")
    # The layout/admission logic does not use these device contraction headers.
    for header in ("cuda_contraction.cuh", "cuda_square_linalg.hpp"):
        host = host.replace(f'#include "tensor/{header}"\n', "")
    # Only the generated jet's storage contributes to host layout. Keep the
    # production pair records and their size assertions, without CUDA codegen.
    host = host.replace(
        '#include "response/grid_geometry_response.cuh"',
        "namespace generativeqc_grid_geometry_ad { "
        "struct Jet { double value, left, right, mixed; }; }",
    )
    # Keep the production extent query alongside the workspace it guards.
    start = source.index("bool cuda_grid_tiled_cartesian_atom_extent(")
    workspace = source[
        start : source.index(
            "cudaError_t CudaGridGeometryResponse::authenticate(", start
        )
    ]
    return (
        "#include <cassert>\n"
        + host
        + "}\n"
        + workspace
        + "}\n"
        + r"""
#include "dft/cuda_ks_wb97mv_hessian.hpp"

void check_dense_hessian_geometry() {
  using namespace generativeqc::dft;
  // Spherical 6-31G* on five heavy atoms and three hydrogen atoms.
  const CudaGridGeometryShape shape{8, 87, 76, 99'366, 0, 197};
  CudaKsWb97mvHessianOptions ordinary;
  ordinary.grid.max_workspace_bytes = ordinary.geometry.max_workspace_bytes = 32ULL << 30;
  ordinary.exact.max_workspace_bytes = 16ULL << 30;
  configure_wide_dense_cuda_hessian(ordinary);  // The aggregate lease is still too small.
  configure_factored_dense_cuda_hessian(ordinary);
  std::size_t bytes{};
  assert(cuda_grid_geometry_workspace(shape, ordinary.geometry, bytes) == cudaErrorInvalidValue);
  assert(bytes == 0);

  auto leased = ordinary;
  leased.max_device_bytes = 20ULL << 30;
  configure_wide_dense_cuda_hessian(leased);
  configure_factored_dense_cuda_hessian(leased);
  std::size_t minimum{};
  assert(cuda_grid_geometry_workspace(shape, leased.geometry, bytes, &minimum) == cudaSuccess);
  assert(minimum && minimum <= bytes && bytes <= leased.geometry.max_workspace_bytes);

  auto short_arena = leased.geometry;
  short_arena.max_workspace_bytes = minimum - 1;
  assert(cuda_grid_geometry_workspace(shape, short_arena, bytes) == cudaErrorInvalidValue);
  assert(bytes == 0);

  // Wide >96 AO HORM-like 6-31G* spherical topology (10 heavy + 10 H = 160 AOs,
  // 260k points, 410 AO primitive incidences) must fit the widened wide-grid geometry bounds.
  const CudaGridGeometryShape wide_horm{20, 210, 160, 260'000, 0, 410};
  auto wide_geometry = leased.geometry;
  wide_geometry.max_ao_jet_values = 1ULL << 31;
  wide_geometry.max_ao_primitive_terms = 1ULL << 33;
  assert(cuda_grid_geometry_workspace(wide_horm, wide_geometry, bytes, &minimum) == cudaSuccess);
  assert(minimum && minimum <= bytes && bytes <= wide_geometry.max_workspace_bytes);
  auto old_jet_cap = wide_geometry;
  old_jet_cap.max_ao_jet_values = 1ULL << 29;
  assert(cuda_grid_geometry_workspace(wide_horm, old_jet_cap, bytes) == cudaErrorInvalidValue);
  assert(bytes == 0);
}

int main() {
  check_dense_hessian_geometry();
  using namespace generativeqc::dft;
  assert(!cuda_grid_tiled_cartesian_atom_extent(0));
  assert(cuda_grid_tiled_cartesian_atom_extent(97));
  assert(!cuda_grid_tiled_cartesian_atom_extent(SIZE_MAX));
  CudaGridGeometryOptions options;
  CudaGridGeometryShape shape{2, 4, 2, 8, 0, 4};
  options.max_ao_primitive_terms = 20 * shape.points * shape.ao_primitive_terms;
  std::size_t nonuniform{}, uniform{};
  assert(cuda_grid_geometry_workspace(shape, options, nonuniform) == cudaSuccess);
  shape.points_per_atom = 4;
  assert(cuda_grid_geometry_workspace(shape, options, uniform) == cudaSuccess);
  assert(uniform == nonuniform);
  shape.points_per_atom = 3;
  assert(cuda_grid_geometry_workspace(shape, options, uniform) == cudaErrorInvalidValue);
  assert(uniform == 0);
  shape.points_per_atom = 0;
  --options.max_ao_primitive_terms;
  assert(cuda_grid_geometry_workspace(shape, options, uniform) == cudaErrorInvalidValue);
  ++options.max_ao_primitive_terms;
  options.max_workspace_bytes = nonuniform - 1;
  assert(cuda_grid_geometry_workspace(shape, options, uniform) == cudaErrorInvalidValue);
  options.max_workspace_bytes = nonuniform;
  assert(cuda_grid_geometry_workspace(shape, options, uniform) == cudaSuccess);
  shape.ao_primitive_terms = 0;
  assert(cuda_grid_geometry_workspace(shape, options, uniform) == cudaErrorInvalidValue);
  options.max_ao_primitive_terms = 20 * shape.points * shape.nao * shape.primitives * 3;
  assert(cuda_grid_geometry_workspace(shape, options, uniform) == cudaSuccess);
  assert(uniform == nonuniform);

  const CudaGridGeometryOptions defaults;
  CudaGridGeometryShape large_grid{8, 16, 8, 65'535, 0, 16};
  Layout batched;
  assert(layout(large_grid, defaults, batched));
  assert(batched_cartesian(large_grid, defaults) && !batched.wide_tile);
  ++large_grid.points;
  Layout tiled;
  assert(layout(large_grid, defaults, tiled));
  assert(tiled.wide_shared && tiled.wide_tile > 0 && tiled.wide_tile < large_grid.points);
  assert(tiled.resident_points == large_grid.points);
  std::size_t bytes{};
  assert(cuda_grid_geometry_workspace(large_grid, defaults, bytes) == cudaSuccess);
  assert(bytes == tiled.bytes && bytes <= defaults.max_workspace_bytes);

  auto constrained = defaults;
  constrained.max_workspace_bytes = bytes - 1;
  Layout fallback;
  assert(layout(large_grid, constrained, fallback));
  assert(!fallback.wide_tile && batched_cartesian(large_grid, constrained));
  assert(fallback.bytes <= constrained.max_workspace_bytes);
}
"""
    )


def test_ao_incidence_bound_and_nonuniform_grid_compose(
    tmp_path: Path, native_cxx: NativeCxx
) -> None:
    source = ROOT / "src/dft/cuda_grid_geometry.cu"
    fixture = tmp_path / "geometry_admission.cpp"
    fixture.write_text(_translation_unit(source.read_text()))
    executable = native_cxx.build_executable(
        [fixture],
        tmp_path / "probe",
        compile_args=(
            "-std=c++20",
            "-O0",
            f"-I{ROOT / 'tests/native/fixtures/hessian_budget'}",
            f"-I{ROOT / 'src'}",
            f"-I{ROOT / 'include'}",
        ),
    )
    result = subprocess.run(
        [str(executable)], capture_output=True, text=True, timeout=30, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
