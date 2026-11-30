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
int main() {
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
        ),
    )
    result = subprocess.run(
        [str(executable)], capture_output=True, text=True, timeout=30, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
