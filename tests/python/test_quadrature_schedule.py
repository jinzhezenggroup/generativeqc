"""Pure-host shape overflow/charging gates for generated molecular quadrature."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from generativeqc_compiler.xc.quadrature_cuda import emit_quadrature_cuda

if TYPE_CHECKING:
    from conftest import NativeCxx


def test_codegen_has_no_runtime_or_numpy_dependency(tmp_path: Path) -> None:
    """Match CMake's bare Python environment and preserve exact scalar bytes."""
    root = Path(__file__).resolve().parents[2]
    output = tmp_path / "quadrature.cuh"
    subprocess.run(
        [
            sys.executable,
            "-S",
            str(root / "tools/generate_quadrature_cuda.py"),
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
    )
    assert output.read_text() == emit_quadrature_cuda()
    from generativeqc_compiler.xc import grid_response, grid_response_ir

    assert grid_response.grid_response_program is grid_response_ir.grid_response_program
    assert (
        grid_response.grid_mixed_response_program
        is grid_response_ir.grid_mixed_response_program
    )


def test_atom_major_launch_covers_each_axis_with_bounded_blocks(
    tmp_path: Path, native_cxx: object
) -> None:
    """Adding another point kernel must not invalidate a global source count."""
    (tmp_path / "quadrature.cuh").write_text(emit_quadrature_cuda())
    source = tmp_path / "launch.cpp"
    source.write_text(r"""
#include "quadrature.cuh"
#include <vector>
int main() {
  using namespace generativeqc::generated::quadrature;
  for (size_t points : {1U, 127U, 4096U, 8193U}) {
    for (size_t atoms : {1U, 48U, 96U, 70001U}) {
      const auto [x, y] = atom_point_blocks(points, atoms);
      if (!x || !y || size_t(x) * y > 65535) return 1;
      std::vector<unsigned> point_visits(points), atom_visits(atoms);
      for (size_t block = 0; block < x; ++block)
        for (size_t lane = 0; lane < 128; ++lane)
          for (size_t point = 128 * block + lane; point < points; point += 128 * x)
            ++point_visits[point];
      for (size_t block = 0; block < y; ++block)
        for (size_t atom = block; atom < atoms; atom += y) ++atom_visits[atom];
      for (unsigned visits : point_visits) if (visits != 1) return 2;
      for (unsigned visits : atom_visits) if (visits != 1) return 3;
    }
  }
  for (const auto shape : {std::pair<size_t, size_t>{0, 1}, {1, 0}}) {
    try { (void)atom_point_blocks(shape.first, shape.second); return 4; }
    catch (const std::invalid_argument&) {}
  }
}
""")
    output = tmp_path / "launch"
    native_cxx.build_executable(
        (source,), output, compile_args=("-std=c++20", "-I", str(tmp_path))
    )
    subprocess.run([str(output)], check=True, timeout=30)


def test_emitted_layout_counts_actual_buffer_shapes_without_cuda(
    tmp_path: Path,
    native_cxx: NativeCxx,
) -> None:
    """No device/runtime import is needed to reject impossible resource shapes."""
    header = tmp_path / "quadrature.cuh"
    source = emit_quadrature_cuda()
    assert source == emit_quadrature_cuda()
    header.write_text(source)
    main = tmp_path / "main.cpp"
    main.write_text(
        r"""
#include "quadrature.cuh"
#include <array>
#include <iostream>
int main() {
  using namespace generativeqc::generated::quadrature;
  constexpr std::array<std::array<size_t, 3>, 4> rules{{
      {0, 0, 0}, {54, 16, 32}, {54, 7 + 13 + 25, 13 + 25 + 50}, {512, 512, 3072},
  }};
  for (size_t atoms : {1, 3, 24, 48, 96})
    for (size_t points : {1, 4095, 4096, 4097, 2654208})
      for (const auto [radial, polar, azimuth] : rules) {
        const auto l = layout(atoms, points, radial, polar, azimuth);
        const size_t tile = std::min(points, size_t{4096});
        // Enumerate owned arrays independently of generated offsets.
        const size_t doubles = 4*atoms + 2*radial + 2*polar + 2*radial*atoms
                             + 3*polar + 3*azimuth + atoms*atoms + 2*tile*atoms + 4*tile;
        if (l.device_bytes != doubles*sizeof(double) + sizeof(int)) return 1;
        if (l.weights + tile != l.doubles) return 2;
        if (l.polar != l.radial + 2*radial*atoms) return 3;
        if (l.azimuth != l.polar + 3*polar) return 4;
        if (l.geometry != l.azimuth + 3*azimuth) return 5;
        if (l.points != points) return 7;
      }
  unsigned rejected = 0;
  try { (void)layout(0, 1, 1, 1, 3); } catch (const std::invalid_argument&) { ++rejected; }
  try { (void)layout(1, 0, 1, 1, 3); } catch (const std::invalid_argument&) { ++rejected; }
  try { (void)layout(1, SIZE_MAX, 1, 1, 3); } catch (const std::overflow_error&) { ++rejected; }
  try { (void)layout(UINT32_MAX, 1, 1, 1, 3); } catch (const std::overflow_error&) { ++rejected; }
  try { (void)layout(size_t{UINT32_MAX}+1, 1, 1, 1, 3); }
      catch (const std::invalid_argument&) { ++rejected; }
  for (const auto [radial, polar, azimuth] : std::array<std::array<size_t, 3>, 3>{{
      {SIZE_MAX, 1, 3}, {1, SIZE_MAX, 3}, {1, 1, SIZE_MAX},
  }})
    try { (void)layout(1, 1, radial, polar, azimuth); }
      catch (const std::overflow_error&) { ++rejected; }
  return rejected == 8 ? 0 : 6;
}
"""
    )
    binary = native_cxx.build_executable(
        [main], tmp_path / "layout", compile_args=["-std=c++20"]
    )
    subprocess.run([str(binary)], check=True, capture_output=True)
