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


def test_recurrence_ir_hardening_edge_cases() -> None:
    """Verify AST identity sensitivity, bounds validation, and C++ emitter corner cases."""
    import pytest
    from generativeqc_compiler.integral.recurrence_cpp import emit_recurrence_module_cpp
    from generativeqc_compiler.integral.recurrence_ir import (
        Contraction3DSpec,
        CoulombRecurrence3D,
        ForLoop,
        IdxConst,
        IdxVar,
        IfStmt,
        ParamSpec,
        RecurrenceFunc,
        RecurrenceModule,
        ReturnScalar,
        ValConst,
        ValUnary,
        factor_shared_axis_contractions,
        prove_inplace_reverse_schedule,
    )

    # 1. ECP builder rejects specs exceeding max_degree.
    with pytest.raises(ValueError, match="max_degree"):
        build_ecp_gaussian_recurrence_module(
            ((5, 0, -1, False),), gaussian_ecp_name, max_degree=4
        )

    # 2. Empty or non-standard Coulomb dependency stencils are rejected.
    with pytest.raises(ValueError, match="non-empty"):
        prove_inplace_reverse_schedule(
            CoulombRecurrence3D(max_boys_order=7, table_size=8, dependency_offsets=())
        )

    # 3. Module identity reflects statement operand changes.
    f1 = RecurrenceFunc("f", "double", (), (ReturnScalar(ValConst(1.0)),), detail=False)
    f2 = RecurrenceFunc("f", "double", (), (ReturnScalar(ValConst(2.0)),), detail=False)
    m_a = RecurrenceModule("m", 1, (), (), (f1,))
    m_b = RecurrenceModule("m", 1, (), (), (f2,))
    assert m_a.identity != m_b.identity

    # 4. Shared-Z pass separates distinct r_tables and names multiple gz buffers uniquely.
    c1 = Contraction3DSpec(
        "o1",
        "x",
        (),
        IdxConst(1),
        "y",
        (),
        IdxConst(1),
        "z",
        (),
        IdxConst(1),
        r_table="r1",
    )
    c2 = Contraction3DSpec(
        "o2",
        "x2",
        (),
        IdxConst(1),
        "y2",
        (),
        IdxConst(1),
        "z",
        (),
        IdxConst(1),
        r_table="r1",
    )
    c3 = Contraction3DSpec(
        "o3",
        "x",
        (),
        IdxConst(1),
        "y",
        (),
        IdxConst(1),
        "z",
        (),
        IdxConst(1),
        r_table="r2",
    )
    c4 = Contraction3DSpec(
        "o4",
        "x2",
        (),
        IdxConst(1),
        "y2",
        (),
        IdxConst(1),
        "z",
        (),
        IdxConst(1),
        r_table="r2",
    )
    stmts, diag = factor_shared_axis_contractions((c1, c2, c3, c4), table_size=4)
    assert diag["factored_shared_z_groups"] == 2
    declared = [s.name for s in stmts if hasattr(s, "shape")]
    assert len(declared) == len(set(declared)) == 2

    # 5. Emitter handles -(-2.0), +/-inf, signed loop comparisons, and unsigned descent to 0.
    i = IdxVar("i")
    edge_fn = RecurrenceFunc(
        "edge",
        "double",
        (ParamSpec("n", "unsigned"),),
        (
            ForLoop(
                "i",
                IdxVar("n"),
                IdxConst(0),
                (IfStmt(i.lt(0), (ReturnScalar(ValConst(float("inf"))),)),),
                descending=True,
                inclusive=True,
                signed=True,
            ),
            ForLoop(
                "u",
                IdxVar("n"),
                IdxConst(0),
                (),
                descending=True,
                inclusive=True,
                signed=False,
            ),
            ReturnScalar(ValUnary("-", ValConst(-2.0))),
        ),
        detail=False,
    )
    cpp = emit_recurrence_module_cpp(RecurrenceModule("edge", 1, (), (), (edge_fn,)))
    assert "(-(-2.0))" in cpp
    assert "INFINITY" in cpp
    assert "(i < 0)" in cpp
    assert "if (u == _u_stop) break;" in cpp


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
#include <limits>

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
            assert(std::isfinite(out_u[i]) && std::isfinite(out_s[i]));
            const double scale = std::max(1.0, std::abs(out_u[i]));
            assert(std::abs(out_u[i] - out_s[i]) <= 1e-12 * scale);
          }
        }
      }
    }
  }

  // 3. All 133 specs overwrite NaN-initialized output with finite values for
  //    large-argument (>50) regime using representation-matched radial leaves.
  {
    const double alpha = 4.0, beta = 3.5, zeta = 0.7;
    const double c[6] = {2.4, -1.9, 2.7, -2.1, 1.8, 2.5};
    const double rA = std::hypot(c[0], c[1], c[2]);
    const double rB = std::hypot(c[3], c[4], c[5]);
    const double u_arg = (2.0 * alpha * beta / (alpha + beta + zeta)) * rA * rB;
    assert(u_arg > 50.0 && u_arg < 120.0);
    const double unscale = std::exp(u_arg);
    for (unsigned first = 0; first < 6; ++first) {
      unsigned max_s = first < (8 - first) ? first : (8 - first);
      for (unsigned second = 0; second <= max_s; ++second) {
        const unsigned n = ((first + 1) * (first + 2) / 2) *
                           ((second + 1) * (second + 2) / 2);
        for (int ch = -1; ch <= 2; ++ch) {
          for (int sc = 0; sc <= (ch == -1 ? 0 : 1); ++sc) {
            auto fn = generativeqc::generated::ecp_gaussian_kernel(first, second, ch, sc != 0);
            assert(fn != nullptr);
            double radial_input[11]{};
            if (ch >= 0) {
              const unsigned order = static_cast<unsigned>(ch) + first + second;
              const bool is_scaled = generativeqc::generated::ecp_gaussian_frontier(
                  alpha, beta, zeta, c, order, radial);
              assert(is_scaled);
              for (unsigned k = 0; k <= order; ++k) {
                radial_input[k] = (sc != 0) ? radial[k] : (radial[k] * unscale);
              }
            }
            std::fill_n(out, n, std::numeric_limits<double>::quiet_NaN());
            fn(alpha, beta, zeta, c, radial_input, scratch, out);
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
