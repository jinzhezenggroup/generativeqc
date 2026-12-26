"""Executable parity and edge-case tests for integral compiler hoisting passes."""

from __future__ import annotations

import subprocess
import typing
from pathlib import Path

from generativeqc_compiler.integral.df_compensated import emit_df_compensated
from generativeqc_compiler.integral.df_derivatives_cuda import (
    emit_df_boys_cuda,
    emit_df_derivatives_cpu,
    emit_df_derivatives_cuda,
    emit_df_geometry_cuda,
    emit_df_polynomial_dot_cuda,
)
from generativeqc_compiler.integral.df_md_j_cuda import emit_df_md_j_header
from generativeqc_compiler.integral.direct_cartesian_contraction_cuda import (
    emit_direct_cartesian_contraction_headers,
    emit_direct_cartesian_cpu_header,
)
from generativeqc_compiler.integral.direct_cooperative_gradient_cuda import (
    emit_cooperative_direct_force_support,
    emit_cooperative_force_scatter,
    emit_cooperative_primitive_traversal,
)
from generativeqc_compiler.integral.direct_density_gradient_cuda import (
    emit_density_direct_force_support,
)
from generativeqc_compiler.integral.direct_pair_materialized_gradient_cuda import (
    emit_direct_pair_materialized_gradient_support,
)
from generativeqc_compiler.integral.direct_pair_support_cuda import (
    emit_direct_pair_support_headers,
)
from generativeqc_compiler.integral.direct_recurrence_cuda import (
    emit_direct_recurrence_headers,
)
from generativeqc_compiler.integral.direct_relative_response_cuda import (
    emit_direct_relative_response_support,
)
from generativeqc_compiler.integral.md_j_engine_cuda import emit_md_j_engine_header
from generativeqc_compiler.integral.md_j_reciprocal_cuda import (
    emit_md_j_reciprocal_header,
)

ROOT = Path(__file__).resolve().parents[2]


def test_emitted_integral_headers_avoid_runtime_pi_pow_and_guard_rsqrt() -> None:
    """Generated integral headers must use exact constants and host-safe rsqrt guards."""
    sources = {
        "direct_cooperative_gradient": emit_cooperative_direct_force_support(),
        "direct_density_gradient": emit_density_direct_force_support(
            emit_cooperative_primitive_traversal, emit_cooperative_force_scatter()
        ),
        "direct_pair_materialized_gradient": emit_direct_pair_materialized_gradient_support(),
        "direct_relative_response": emit_direct_relative_response_support(),
        "md_j_engine": emit_md_j_engine_header(),
        "md_j_reciprocal": emit_md_j_reciprocal_header(),
        "df_md_j": emit_df_md_j_header(),
        "df_derivatives_cuda": emit_df_derivatives_cuda(),
        "df_derivatives_cpu": emit_df_derivatives_cpu(),
        "df_derivatives_fp32": emit_df_derivatives_cuda(scalar_type="float"),
        "df_compensated": emit_df_compensated(),
        **emit_direct_cartesian_contraction_headers(),
    }
    for name, src in sources.items():
        assert "pow(kPi, 2.5)" not in src, f"runtime pow(kPi, 2.5) found in {name}"
        if "rsqrt(" in src:
            assert "#if defined(__CUDACC__) && defined(__CUDA_ARCH__)" in src, (
                f"unguarded rsqrt() in {name}"
            )
    # Compensated double-double DF path retains exact Wide arithmetic.
    assert "rsqrt(" not in emit_df_boys_cuda(compensated=True)
    assert "rsqrt(" not in emit_df_geometry_cuda(compensated=True)
    assert "double inner=0.0;" in emit_df_polynomial_dot_cuda(scalar_type="double")
    assert "float inner=0.0f;" in emit_df_polynomial_dot_cuda(scalar_type="float")


def test_compiled_df_boys_and_geometry_edge_cases(
    tmp_path: Path, native_cxx: typing.Any
) -> None:
    """Verify DF Boys, geometry, and factored dot across small/large/infinite/NaN inputs."""
    (tmp_path / "df_deriv_cpu.hpp").write_text(emit_df_derivatives_cpu())
    probe = tmp_path / "probe_df.cpp"
    probe.write_text(
        r"""
#include "df_deriv_cpu.hpp"
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>

using namespace generativeqc::scf::generated_df_derivatives;

int main() {
  double f[12]{};

  // Smooth continuity across T = 30.0 boundary
  double f_lo[12]{}, f_hi[12]{};
  boys_values(10, 29.999999999, f_lo);
  boys_values(10, 30.000000001, f_hi);
  for (unsigned n = 0; n <= 10; ++n) {
    const double rel = std::abs(f_lo[n] - f_hi[n]) / (1e-30 + std::abs(f_hi[n]));
    if (!(rel < 1e-8)) {
      std::fprintf(stderr, "continuity failed n=%u rel=%e\n", n, rel);
      return 1;
    }
  }

  // Large finite argument and DBL_MAX
  boys_values(8, 1e12, f);
  const double expected_f0 = 0.88622692545275801365 / std::sqrt(1e12);
  if (std::abs(f[0] - expected_f0) > 1e-14 * expected_f0) return 2;
  for (unsigned n = 1; n <= 8; ++n) {
    if (!std::isfinite(f[n]) || !(f[n] > 0.0)) return 3;
  }

  boys_values(6, DBL_MAX, f);
  for (unsigned n = 0; n <= 6; ++n) {
    if (!std::isfinite(f[n]) || f[n] < 0.0) return 4;
  }

  // +inf must yield exact 0.0 (no NaN from inf * 0)
  boys_values(6, std::numeric_limits<double>::infinity(), f);
  for (unsigned n = 0; n <= 6; ++n) {
    if (f[n] != 0.0) {
      std::fprintf(stderr, "+inf failed n=%u val=%e\n", n, f[n]);
      return 5;
    }
  }

  // NaN must propagate
  boys_values(4, std::numeric_limits<double>::quiet_NaN(), f);
  if (!std::isnan(f[0])) return 6;

  // Factored dot() parity against direct triple sum
  double a[5]{0.3, -1.2, 0.7, -0.4, 0.9};
  double b[4]{-0.5, 0.8, -0.2, 1.1};
  double c[4]{0.6, -0.3, 0.4, -0.7};
  double moments[12];
  boys_values(11, 4.25, moments);
  double ref = 0.0;
  for (unsigned i = 0; i <= 4; ++i)
    for (unsigned j = 0; j <= 3; ++j)
      for (unsigned k = 0; k <= 3; ++k)
        ref += a[i] * b[j] * c[k] * moments[i + j + k];
  const double got = dot(4, a, 3, b, 3, c, moments);
  if (std::abs(got - ref) > 1e-14 * (1.0 + std::abs(ref))) {
    std::fprintf(stderr, "dot mismatch got=%.16e ref=%.16e\n", got, ref);
    return 7;
  }

  // Translational invariance for both Coulomb and range-separated three_center
  const Vec3 A{0.1, -0.3, 0.5}, B{-0.4, 0.2, -0.7}, C{0.8, 0.6, -0.2};
  const Angular aa{1, 1, 1}, ab{2, 0, 1}, ac{0, 2, 1};
  for (double omega : {0.0, 0.35}) {
    const auto r = three_center(0.65, A, aa, 0.42, B, ab, 0.88, C, ac, omega);
    const double sx = r.first.x + r.second.x + r.third.x;
    const double sy = r.first.y + r.second.y + r.third.y;
    const double sz = r.first.z + r.second.z + r.third.z;
    if (std::abs(sx) > 1e-14 || std::abs(sy) > 1e-14 || std::abs(sz) > 1e-14) {
      return 8;
    }
  }
  std::puts("DF_BOYS_GEOM_DOT_PASS");
  return 0;
}
"""
    )
    exe = tmp_path / "probe_df"
    native_cxx.build_executable(
        [probe],
        exe,
        compile_args=["-std=c++20", "-O2", f"-I{tmp_path}"],
        compile_timeout=120,
        link_timeout=60,
    )
    run = subprocess.run([str(exe)], check=False, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "DF_BOYS_GEOM_DOT_PASS" in run.stdout


def test_compiled_cartesian_contraction_matches_reference_sum(
    tmp_path: Path, native_cxx: typing.Any
) -> None:
    """Verify factored consume_cartesian_coulomb_states and primitive_eri_psss parity."""
    for name, text in {
        **emit_direct_pair_support_headers(),
        **emit_direct_recurrence_headers(),
        "generated_direct_cartesian.hpp": emit_direct_cartesian_cpu_header(),
    }.items():
        (tmp_path / name).write_text(text)
    (tmp_path / "cuda_runtime.h").write_text(
        "#pragma once\n#include <cmath>\n#include <algorithm>\n"
        "#define __device__\n#define __host__\n#define __forceinline__ inline\n"
        "#define __noinline__\nusing std::min; using std::max;\n"
        "inline unsigned __popc(unsigned v) { return __builtin_popcount(v); }\n"
    )
    probe = tmp_path / "probe_cart.cpp"
    probe.write_text(
        r"""
#include "generated_direct_cartesian.hpp"
#include <cmath>
#include <cstdio>

using namespace generativeqc::scf::cuda_execution;

int main() {
  const double a = 0.55, b = 0.65, c = 0.48, d = 0.73;
  const Vec3<Dual3> pA{{0.1, 1.0, 0.0, 0.0}, {-0.2, 0.0, 1.0, 0.0}, {0.3, 0.0, 0.0, 1.0}};
  const Vec3<Dual3> pB{{-0.4, 0.0, 0.0, 0.0}, {0.5, 0.0, 0.0, 0.0}, {-0.2, 0.0, 0.0, 0.0}};
  const Vec3<Dual3> pC{{0.9, 0.0, 0.0, 0.0}, {-0.7, 0.0, 0.0, 0.0}, {0.6, 0.0, 0.0, 0.0}};
  const Vec3<Dual3> pD{{1.1, 0.0, 0.0, 0.0}, {0.2, 0.0, 0.0, 0.0}, {-0.5, 0.0, 0.0, 0.0}};
  const Angular a1{1, 1, 0}, a2{0, 1, 1}, a3{1, 0, 1}, a4{2, 0, 0};
  const Vec3<Dual3> prod_p = product_center(a, pA, b, pB);
  const Vec3<Dual3> prod_q = product_center(c, pC, d, pD);
  HermiteCoefficients<Dual3> fc[3], sc[3];
  for (int axis = 0; axis < 3; ++axis) {
    fill_hermite(angular_axis(a1, axis), angular_axis(a2, axis),
                 vec_axis(prod_p, axis), vec_axis(pA, axis), vec_axis(pB, axis), a, b, fc[axis]);
    fill_hermite(angular_axis(a3, axis), angular_axis(a4, axis),
                 vec_axis(prod_q, axis), vec_axis(pC, axis), vec_axis(pD, axis), c, d, sc[axis]);
  }
  const double p = a + b, q = c + d, rho = p * q / (p + q);
  CoulombAuxiliary<Dual3, 8> aux;
  fill_coulomb<8>(rho, prod_p, prod_q, aux);
  const Dual3 got = consume_cartesian_coulomb_states<8, Dual3>(
      p, q, a1, a2, a3, a4, fc, sc, aux);

  // Independent unfactored six-deep reference sum
  Dual3 ref = scalar<Dual3>(0.0);
  for (unsigned t = 0; t <= a1.x + a2.x; ++t)
    for (unsigned u = 0; u <= a1.y + a2.y; ++u)
      for (unsigned v = 0; v <= a1.z + a2.z; ++v) {
        const Dual3 fv = fc[0].at(a1.x, a2.x, t) * fc[1].at(a1.y, a2.y, u) * fc[2].at(a1.z, a2.z, v);
        for (unsigned tau = 0; tau <= a3.x + a4.x; ++tau)
          for (unsigned nu = 0; nu <= a3.y + a4.y; ++nu)
            for (unsigned phi = 0; phi <= a3.z + a4.z; ++phi) {
              const double sign = ((tau + nu + phi) & 1U) == 0 ? 1.0 : -1.0;
              ref = ref + sign * fv * sc[0].at(a3.x, a4.x, tau) * sc[1].at(a3.y, a4.y, nu) *
                              sc[2].at(a3.z, a4.z, phi) * aux.at(0, t + tau, u + nu, v + phi);
            }
      }
  ref = (2.0 * std::pow(kPi, 2.5) / (p * q * std::sqrt(p + q))) * ref;
  auto check = [](double x, double y) {
    return std::abs(x - y) <= 1e-13 * (1.0 + std::abs(y));
  };
  if (!check(got.value, ref.value) || !check(got.derivative_x, ref.derivative_x) ||
      !check(got.derivative_y, ref.derivative_y) || !check(got.derivative_z, ref.derivative_z)) {
    std::fprintf(stderr, "Dual3 mismatch\n");
    return 1;
  }

  // primitive_eri_psss parity against generic primitive_eri_cartesian<1>
  const Vec3<double> sA{0.1, -0.2, 0.3}, sB{-0.4, 0.5, -0.2}, sC{0.9, -0.7, 0.6}, sD{1.1, 0.2, -0.5};
  for (int axis = 0; axis < 3; ++axis) {
    Angular p_ang{axis == 0 ? 1U : 0U, axis == 1 ? 1U : 0U, axis == 2 ? 1U : 0U};
    Angular s_ang{0, 0, 0};
    const double fast = primitive_eri_psss<double>(axis, a, sA, b, sB, c, sC, d, sD);
    const double gen = primitive_eri_cartesian<1, double>(a, sA, p_ang, b, sB, s_ang, c, sC, s_ang, d, sD, s_ang);
    if (!check(fast, gen)) {
      std::fprintf(stderr, "psss mismatch axis=%d\n", axis);
      return 2;
    }
  }
  std::puts("CARTESIAN_CONTRACTION_PASS");
  return 0;
}
"""
    )
    exe = tmp_path / "probe_cart"
    native_cxx.build_executable(
        [probe],
        exe,
        compile_args=[
            "-std=c++20",
            "-O2",
            "-ffp-contract=off",
            f"-I{tmp_path}",
            f"-I{ROOT / 'src'}",
            f"-I{ROOT / 'include'}",
        ],
        compile_timeout=120,
        link_timeout=60,
    )
    run = subprocess.run([str(exe)], check=False, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "CARTESIAN_CONTRACTION_PASS" in run.stdout
