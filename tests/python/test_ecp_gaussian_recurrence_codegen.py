"""Recurrence IR codegen, determinism, and compiled execution tests for Gaussian ECP."""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

from generativeqc_compiler.integral.ecp_gaussian import (
    emit_gaussian_ecp_sources,
    gaussian_ecp_name,
    gaussian_ecp_specs,
)
from generativeqc_compiler.integral.ecp_gaussian_recurrence import (
    build_ecp_gaussian_recurrence_module,
    ecp_gaussian_scratch_layout,
)
from generativeqc_compiler.integral.ecp_policy import GAUSSIAN_MAX_SCRATCH_DOUBLES

if TYPE_CHECKING:
    from pathlib import Path

    from conftest import NativeCxx


def test_ecp_gaussian_recurrence_module_layout_and_determinism() -> None:
    """Scratch layout is derived symbolically and module identity is deterministic."""
    specs = gaussian_ecp_specs()
    layout = ecp_gaussian_scratch_layout(5)
    assert layout["total"] <= GAUSSIAN_MAX_SCRATCH_DOUBLES
    assert layout["poly_size"] == 56
    assert layout["max_comp"] == 21

    m1 = build_ecp_gaussian_recurrence_module(specs, gaussian_ecp_name, max_degree=5)
    m2 = build_ecp_gaussian_recurrence_module(specs, gaussian_ecp_name, max_degree=5)
    assert m1.identity == m2.identity
    assert m1.pass_diagnostics["scratch_doubles"] == layout["total"]
    assert m1.pass_diagnostics["kernel_count"] == len(specs)
    assert m1.pass_diagnostics["specialized_coord1_helpers"] == 3
    assert m1.pass_diagnostics["specialized_coord2_helpers"] == 6


def test_ecp_gaussian_ir_kernels_compile_strictly_and_match_analytic_identities(
    tmp_path: Path, native_cxx: NativeCxx
) -> None:
    """Emitted Gaussian ECP C++ compiles with -Wall -Wextra -Werror and passes physics checks."""
    out_dir = tmp_path / "ecp_gaussian"
    emit_gaussian_ecp_sources(out_dir)

    driver = tmp_path / "check_ecp_gaussian.cpp"
    driver.write_text(
        r"""
#include "generated_ecp_gaussian.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>

int main() {
  constexpr double kPi = 3.141592653589793238462643383279502884;
  double scratch[generativeqc::generated::ecp_gaussian_scratch_doubles]{};
  double out[21 * 21]{};
  double radial[11]{};

  // 1. Exact closed-form (s|s) local integral:
  //    (pi / (a+b+z))^(3/2) * exp(-(ab|A-B|^2 + az|A|^2 + bz|B|^2)/(a+b+z)).
  {
    const double alpha = 1.3, beta = 0.9, zeta = 0.7;
    const double c[6] = {0.4, -0.7, 0.3, -0.5, 0.2, 0.8};
    const double a2 = c[0]*c[0] + c[1]*c[1] + c[2]*c[2];
    const double b2 = c[3]*c[3] + c[4]*c[4] + c[5]*c[5];
    const double dx = c[0]-c[3], dy = c[1]-c[4], dz = c[2]-c[5];
    const double d2 = dx*dx + dy*dy + dz*dz;
    const double t = alpha + beta + zeta;
    const double expected = std::pow(kPi / t, 1.5) *
        std::exp(-(alpha*beta*d2 + alpha*zeta*a2 + beta*zeta*b2) / t);
    auto fn = generativeqc::generated::ecp_gaussian_kernel(0, 0, -1, false);
    assert(fn != nullptr);
    fn(alpha, beta, zeta, c, radial, scratch, out);
    assert(std::abs(out[0] - expected) <= 1e-14 * std::abs(expected));
  }

  // 2. Unscaled vs scaled projector equivalence across channels 0, 1, 2
  //    for moderate argument (arg < 50) where both branches are finite.
  {
    const double alpha = 1.2, beta = 0.85, zeta = 0.6;
    const double c[6] = {0.4, -0.7, 0.3, -0.5, 0.2, 0.8};
    const double rA = std::hypot(c[0], c[1], c[2]);
    const double rB = std::hypot(c[3], c[4], c[5]);
    const double u_arg = (2.0 * alpha * beta / (alpha + beta + zeta)) * rA * rB;
    for (int ch = 0; ch <= 2; ++ch) {
      for (unsigned first = 0; first <= 3; ++first) {
        for (unsigned second = 0; second <= first; ++second) {
          const unsigned order = static_cast<unsigned>(ch) + first + second;
          const bool scaled_frontier = generativeqc::generated::ecp_gaussian_frontier(
              alpha, beta, zeta, c, order, radial);
          assert(!scaled_frontier);
          double radial_scaled[11]{};
          for (unsigned k = 0; k <= order; ++k) {
            radial_scaled[k] = radial[k] * std::exp(-u_arg);
          }
          double out_u[21 * 21]{}, out_s[21 * 21]{};
          auto fn_u = generativeqc::generated::ecp_gaussian_kernel(first, second, ch, false);
          auto fn_s = generativeqc::generated::ecp_gaussian_kernel(first, second, ch, true);
          assert(fn_u != nullptr && fn_s != nullptr);
          fn_u(alpha, beta, zeta, c, radial, scratch, out_u);
          fn_s(alpha, beta, zeta, c, radial_scaled, scratch, out_s);
          const unsigned n = ((first + 1) * (first + 2) / 2) *
                             ((second + 1) * (second + 2) / 2);
          for (unsigned i = 0; i < n; ++i) {
            const double scale = std::max(1.0, std::abs(out_u[i]));
            assert(std::abs(out_u[i] - out_s[i]) <= 1e-12 * scale);
          }
        }
      }
    }
  }

  // 3. All 133 specs return finite outputs for large-argument (>50) regime.
  {
    const double alpha = 4.5, beta = 3.8, zeta = 0.7;
    const double c[6] = {3.5, -2.8, 4.1, -3.2, 2.9, 3.7};
    for (unsigned first = 0; first < 6; ++first) {
      unsigned max_s = first < (8 - first) ? first : (8 - first);
      for (unsigned second = 0; second <= max_s; ++second) {
        for (int ch = -1; ch <= 2; ++ch) {
          for (int sc = 0; sc <= (ch == -1 ? 0 : 1); ++sc) {
            auto fn = generativeqc::generated::ecp_gaussian_kernel(first, second, ch, sc != 0);
            assert(fn != nullptr);
            if (ch >= 0) {
              generativeqc::generated::ecp_gaussian_frontier(
                  alpha, beta, zeta, c, static_cast<unsigned>(ch) + first + second, radial);
            }
            fn(alpha, beta, zeta, c, radial, scratch, out);
            const unsigned n = ((first + 1) * (first + 2) / 2) *
                               ((second + 1) * (second + 2) / 2);
            for (unsigned i = 0; i < n; ++i) {
              assert(std::isfinite(out[i]));
            }
          }
        }
      }
    }
  }
  return 0;
}
""",
        encoding="utf-8",
    )
    exe = native_cxx.build_executable(
        [out_dir / "ecp_gaussian_kernels.cpp", driver],
        tmp_path / "check_ecp_gaussian",
        compile_args=(
            "-std=c++20",
            "-O3",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{out_dir}",
        ),
    )
    subprocess.run([str(exe)], check=True, timeout=30)
