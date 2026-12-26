"""Executable parity and edge-case tests for XC/grid/envelope compiler optimizations."""

from __future__ import annotations

import subprocess
import typing

from generativeqc_compiler.dft.envelope_cuda import emit_ao_region_screen_cuda
from generativeqc_compiler.xc import functional
from generativeqc_compiler.xc.grid_native import emit_grid_adjoint
from generativeqc_compiler.xc.quadrature_cuda import emit_quadrature_cuda
from generativeqc_compiler.xc.spatial_cuda import emit_spatial_xc

if typing.TYPE_CHECKING:
    from pathlib import Path


def test_xc_grid_envelope_emission_contracts() -> None:
    """Check host-safe CUDA guards and elimination of runtime pow() in spatial XC."""
    quad = emit_quadrature_cuda()
    assert "#if defined(__CUDACC__) && defined(__CUDA_ARCH__)" in quad
    assert "norm3d(" in quad
    assert "sincos(" in quad

    spatial = emit_spatial_xc(functional("R2SCAN")).source
    assert "pow(rho[spin], 4.0 / 3.0)" not in spatial
    assert "cbrt(rho[spin])" in spatial

    env = emit_ao_region_screen_cuda()
    assert "__activemask()" not in env
    assert "__syncwarp(" in env


def test_compiled_quadrature_deferred_log_and_distance_parity(
    tmp_path: Path, native_cxx: typing.Any
) -> None:
    """Verify deferred-log Becke partition and safe-band distance on host C++."""
    (tmp_path / "cuda_runtime.h").write_text(
        """#pragma once
#include <cmath>
#define __device__
#define __global__
using std::isfinite;
struct dim3 { unsigned x,y,z; constexpr dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };
inline dim3 blockIdx{0,0,0},threadIdx{0,0,0},blockDim{1,1,1},gridDim{1,1,1};
"""
    )
    source = emit_quadrature_cuda().split("__global__ void normalize_kernel", 1)[0]
    source += "\n} // namespace\n#endif\n"
    source += r"""
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

using namespace generativeqc::generated::quadrature;

int main() {
  // 1. Safe-band + fallback distance checks (normal, tiny, huge, zero, NaN)
  const double o[3]{0.0, 0.0, 0.0};
  const double normal_p[3]{3.0, 4.0, 12.0};
  if (std::abs(distance(o, normal_p) - 13.0) > 1e-14) return 1;
  const double tiny_p[3]{1e-310, 0.0, 0.0};
  if (std::abs(distance(o, tiny_p) - 1e-310) > 1e-322) return 2;
  const double huge_p[3]{3e200, 4e200, 0.0};
  if (std::abs(distance(o, huge_p) - 5e200) > 1e186) return 3;
  if (distance(o, o) != 0.0) return 4;
  const double nan_p[3]{std::numeric_limits<double>::quiet_NaN(), 1.0, 2.0};
  if (!std::isnan(distance(o, nan_p))) return 5;

  // 2. Multi-atom deferred-log partition parity against reference log/log1p sum
  constexpr size_t na = 16;
  constexpr size_t npts = 32;
  std::vector<double> centers(3 * na), xyz(3 * npts);
  for (size_t a = 0; a < na; ++a) {
    centers[3 * a] = 1.9 * (a % 4);
    centers[3 * a + 1] = 2.1 * ((a / 4) % 4);
    centers[3 * a + 2] = 0.7 * a;
  }
  for (size_t p = 0; p < npts; ++p) {
    const size_t a = p % na;
    xyz[3 * p] = centers[3 * a] + 0.3 * std::sin(0.5 * p);
    xyz[3 * p + 1] = centers[3 * a + 1] + 0.4 * std::cos(0.3 * p);
    xyz[3 * p + 2] = centers[3 * a + 2] + 0.25 * std::sin(0.7 * p + 0.2);
  }
  std::vector<double> inv(na * na, 0.0), dist(na * npts, 0.0), logs(na * npts, 0.0);
  std::vector<double> adj(na * na, 0.0);
  for (size_t a = 0; a < na; ++a) {
    for (size_t b = 0; b < a; ++b) {
      const double v = 0.1 * ((int(a - b) % 5) - 2);
      adj[a * na + b] = v;
      adj[b * na + a] = -v;
    }
  }
  geometry_kernel(centers.data(), na, 1e-12, inv.data());
  distances_kernel(npts, na, xyz.data(), centers.data(), dist.data());
  partition_kernel<3>(npts, na, dist.data(), inv.data(), logs.data(), adj.data());

  for (size_t a = 0; a < na; ++a) {
    for (size_t p = 0; p < npts; ++p) {
      double ref = 0.0;
      for (size_t b = 0; b < na; ++b) {
        if (a == b) continue;
        const size_t hi = a > b ? a : b, lo = a > b ? b : a;
        const double inv_ab = inv[hi * na + lo];
        double coord = (dist[hi * npts + p] - dist[lo * npts + p]) * inv_ab;
        double mu = std::fmin(1.0, std::fmax(-1.0, coord));
        if (inv_ab != 0.0) mu += adj[hi * na + lo] * (1.0 - mu * mu);
        const double pair = std::fmin(1.0, std::fmax(0.0, becke<3>(mu)));
        ref += a > b ? std::log(pair) : std::log1p(-pair);
      }
      const double got = logs[a * npts + p];
      if (std::isinf(ref)) {
        if (!std::isinf(got) || got > 0.0) return 6;
      } else {
        const double err = std::abs(got - ref) / (1.0 + std::abs(ref));
        if (!(err < 1e-13)) {
          std::fprintf(stderr, "partition mismatch a=%zu p=%zu got=%.16e ref=%.16e\n", a, p, got, ref);
          return 7;
        }
      }
    }
  }
  std::puts("QUADRATURE_DEFERRED_LOG_PASS");
  return 0;
}
"""
    cpp = tmp_path / "quad_probe.cpp"
    cpp.write_text(source)
    exe = tmp_path / "quad_probe"
    native_cxx.build_executable(
        (cpp,),
        exe,
        compile_args=(
            "-std=c++20",
            "-O2",
            "-D__CUDACC__",
            "-D__host__=",
            "-D__device__=",
            f"-I{tmp_path}",
        ),
    )
    run = subprocess.run([str(exe)], check=False, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "QUADRATURE_DEFERRED_LOG_PASS" in run.stdout


def test_compiled_triangular_row_and_extreme_distance_parity(
    tmp_path: Path, native_cxx: typing.Any
) -> None:
    """Verify O(1) triangular_row() and extreme-magnitude distance() parity (double & float)."""
    (tmp_path / "grid_adjoint.hpp").write_text(emit_grid_adjoint())
    cpp = tmp_path / "tri_probe.cpp"
    cpp.write_text(
        r"""
#include "grid_adjoint.hpp"
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <limits>

int main() {
  using namespace generativeqc_grid_adjoint;
  for (size_t a = 1; a <= 200; ++a) {
    for (size_t b = 0; b < a; ++b) {
      const size_t idx = center_pair_index(a, b);
      const size_t got_a = triangular_row(idx);
      const size_t got_b = idx - center_pair_index(got_a, 0);
      if (got_a != a || got_b != b) {
        std::fprintf(stderr, "mismatch idx=%zu got=(%zu,%zu) expected=(%zu,%zu)\n",
                     idx, got_a, got_b, a, b);
        return 1;
      }
    }
  }

  auto norm_d = [](double x, double y, double z) -> std::array<double, 4> {
    const double r = std::sqrt(x * x + y * y + z * z);
    return {r, x / r, y / r, z / r};
  };
  auto norm_f = [](float x, float y, float z) -> std::array<float, 4> {
    const float r = std::sqrt(x * x + y * y + z * z);
    return {r, x / r, y / r, z / r};
  };

  // Extreme near-DBL_MAX axis-aligned displacement must stay finite and exact.
  {
    const double zero[3]{0.0, 0.0, 0.0};
    const double s = std::nextafter(std::numeric_limits<double>::max(), 0.0);
    const double p[3]{s, 0.0, 0.0};
    bool valid = true;
    const auto out = distance<double>(p, zero, norm_d, valid);
    if (!valid || !std::isfinite(out[0]) || out[0] != s || out[1] != 1.0) {
      std::fprintf(stderr, "DBL_MAX distance failed valid=%d r=%.17e u=%.17e\n",
                   int(valid), out[0], out[1]);
      return 2;
    }
  }

  // Extreme near-FLT_MAX axis-aligned displacement in float must not overflow.
  {
    const double zero[3]{0.0, 0.0, 0.0};
    const float sf = std::nextafter(std::numeric_limits<float>::max(), 0.0f);
    const double p[3]{static_cast<double>(sf), 0.0, 0.0};
    bool valid = true;
    const auto out = distance<float>(p, zero, norm_f, valid);
    if (!valid || !std::isfinite(out[0]) || out[0] != sf || out[1] != 1.0f) {
      std::fprintf(stderr, "FLT_MAX distance failed valid=%d r=%.9e u=%.9e\n",
                   int(valid), double(out[0]), double(out[1]));
      return 3;
    }
  }

  // Subnormal displacement must remain valid and accurate.
  {
    const double zero[3]{0.0, 0.0, 0.0};
    const double p[3]{1e-310, 0.0, 0.0};
    bool valid = true;
    const auto out = distance<double>(p, zero, norm_d, valid);
    if (!valid || std::abs(out[0] - 1e-310) > 1e-322 || out[1] != 1.0) {
      std::fprintf(stderr, "subnormal distance failed valid=%d r=%.17e\n", int(valid), out[0]);
      return 4;
    }
  }

  std::puts("TRIANGULAR_ROW_AND_DISTANCE_PASS");
  return 0;
}
"""
    )
    exe = tmp_path / "tri_probe"
    native_cxx.build_executable(
        (cpp,), exe, compile_args=("-std=c++20", "-O2", f"-I{tmp_path}")
    )
    run = subprocess.run([str(exe)], check=False, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "TRIANGULAR_ROW_AND_DISTANCE_PASS" in run.stdout
