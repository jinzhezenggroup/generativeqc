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


def test_points_reuse_radial_factors() -> None:
    """Evaluate exact radial transforms once per atom/radial pair."""
    source = emit_quadrature_cuda()
    assert "__global__ void radial_kernel" in source
    radial = source.split("__global__ void radial_kernel", 1)[1].split(
        "// Angular factors", 1
    )[0]
    # Audit the intentional raw-rule ownership boundary, not generated scalar
    # spelling. Independent native/NumPy/high-precision arithmetic gates live
    # in test_quadrature_ad; the point phase may only load retained transforms.
    assert "rn[" in radial and "rw[" in radial and "radii[" in radial

    points = source.split("__global__ void points_kernel", 1)[1].split(
        "// Atom-major 2-D launch", 1
    )[0]
    assert "rn[" not in points
    assert "rw[" not in points
    assert "radii[" not in points
    assert "const double* pr = radial + 2 * (owner * nr + radial_index);" in points
    assert "const double r = pr[0], wr = pr[1];" in points

    root = Path(__file__).resolve().parents[2]
    native = (root / "src/dft/cuda_quadrature.cu").read_text()
    radial_launch = native.index("q::radial_kernel<<<")
    point_loop = native.index("for (std::size_t begin = 0; begin < l.points")
    assert radial_launch < point_loop
    assert "std::vector<double> input(l.radial, 0.0);" in native
    assert "data + l.radial, data + l.polar, data + l.azimuth" in native

    # Standard PBE uses 54 radial nodes and 16*32 angular replicas. The old
    # point kernel performs two FP64 divisions per molecular point; setup now
    # performs the exact same two divisions once per atom/radial pair.
    for atoms, point_count, setup_divisions in (
        (48, 1_327_104, 5_184),
        (96, 2_654_208, 10_368),
    ):
        assert atoms * 54 * 16 * 32 == point_count
        assert 2 * atoms * 54 == setup_divisions
        assert 2 * point_count == setup_divisions * 16 * 32

    # Fixed maximum cache: two doubles per atom for each of 512 radial entries.
    assert 48 * 2 * 512 * 8 == 393_216
    assert 96 * 2 * 512 * 8 == 786_432


def test_points_reuse_angular_factors() -> None:
    """Move angular special functions out of every molecular-point worker."""
    source = emit_quadrature_cuda()
    assert "__global__ void polar_kernel" in source
    assert "__global__ void azimuth_kernel" in source
    points = source.split("__global__ void points_kernel", 1)[1].split(
        "// Atom-major 2-D launch", 1
    )[0]
    assert "sqrt(" not in points
    assert "cos(" not in points
    assert "sin(" not in points
    assert "r * pz[0] * pp[0]" in points
    assert "wr * pz[2] * pp[2]" in points

    root = Path(__file__).resolve().parents[2]
    native = (root / "src/dft/cuda_quadrature.cu").read_text()
    polar_launch = native.index("q::polar_kernel<<<")
    azimuth_launch = native.index("q::azimuth_kernel<<<")
    point_loop = native.index("for (std::size_t begin = 0; begin < l.points")
    assert polar_launch < point_loop
    assert azimuth_launch < point_loop
    assert "std::vector<double> input(l.radial, 0.0);" in native

    # The production standard PBE grid is 54 radial x 16 polar x 32 azimuth.
    # Before this change every point evaluates sqrt + cos + sin; after it, the
    # whole grid evaluates 16 sqrt and 32 each of cos/sin exactly once.
    setup_special_functions = 16 + 2 * 32
    assert setup_special_functions == 80
    for atoms, point_count in ((48, 1_327_104), (96, 2_654_208)):
        assert atoms * 54 * 16 * 32 == point_count
        assert 3 * point_count > setup_special_functions

    # Fixed maximum cache: 3 doubles per polar/azimuth entry.
    assert 8 * (3 * 256 + 3 * 1024) == 30_720


def test_partition_reuses_inverse_center_separations() -> None:
    """Pay ordinary center-pair divisions once; retain overflow fallback."""
    source = emit_quadrature_cuda()
    geometry = source.split("__global__ void geometry_kernel", 1)[1].split(
        "// The radial transform", 1
    )[0]
    assert "separation > tolerance ? 1.0 / separation : 0.0" in geometry
    assert "isfinite(inverse) ? inverse : -separation" in geometry
    assert "inverse_separation[a * na + b]" in geometry

    partition = source.split("__global__ void partition_kernel", 1)[1].split(
        "__global__ void normalize_kernel", 1
    )[0]
    assert "inverse_separation + a * na" in partition
    assert "const double inverse = inv_row[b];" in partition
    assert "if (inverse > 0.0)" in partition
    assert ") * inverse;" in partition
    assert "else if (inverse < 0.0)" in partition
    assert ") / (-inverse);" in partition
    assert " / sep" not in partition

    root = Path(__file__).resolve().parents[2]
    native = (root / "src/dft/cuda_quadrature.cu").read_text()
    assert "data, l.atoms, spec.coincident_tolerance, data + l.geometry" in native
    assert "count, l.atoms, data + l.distances," in native

    # Production shapes have representable reciprocals. The old partition did
    # one division per ordered point/pair visit; setup now divides per center pair.
    for atoms, points, old_divisions, new_divisions in (
        (48, 1_327_104, 2_993_946_624, 1_128),
        (96, 2_654_208, 24_206_376_960, 4_560),
    ):
        assert points * atoms * (atoms - 1) == old_divisions
        assert atoms * (atoms - 1) // 2 == new_divisions
        assert new_divisions < old_divisions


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
