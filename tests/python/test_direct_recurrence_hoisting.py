"""Executable parity and lowering checks for Direct order2/recurrence/pair-gradient hoisting."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generativeqc_compiler.integral.direct_order2_shell_cuda import (
    emit_direct_order2_shell_header,
)
from generativeqc_compiler.integral.direct_pair_gradient_cuda import (
    emit_direct_high_order_pair_gradient_header,
)
from generativeqc_compiler.integral.direct_pair_support_cuda import (
    emit_direct_pair_support_headers,
)
from generativeqc_compiler.integral.direct_recurrence_cuda import (
    emit_direct_recurrence_headers,
)

if TYPE_CHECKING:
    from pathlib import Path

REPO_ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]


def test_direct_emitters_hoist_reciprocals_rsqrt_and_constants() -> None:
    """Direct emitters avoid runtime pow(kPi, 2.5) and guard CUDA rsqrt cleanly."""
    order2_shell = emit_direct_order2_shell_header()
    assert "pow(kPi, 2.5)" not in order2_shell
    assert "34.986836655249725694" in order2_shell
    assert "#if defined(__CUDACC__) && defined(__CUDA_ARCH__)" in order2_shell
    assert "boys_values<2, double, true>(" in order2_shell

    recurrence = emit_direct_recurrence_headers()
    for name, order in (
        ("generated_direct_eri_order2.cuh", 2),
        ("generated_direct_eri_order3.cuh", 3),
        ("generated_direct_eri_order4.cuh", 4),
    ):
        src = recurrence[name]
        assert "pow(kPi, 2.5)" not in src
        assert "34.986836655249725694" in src
        assert "#if defined(__CUDACC__) && defined(__CUDA_ARCH__)" in src
        assert f"boys_values<{order}, double, true>(" in src
        assert "if constexpr (std::is_same_v<Scalar, double>)" in src

    pair_grad = emit_direct_high_order_pair_gradient_header()
    assert "pow(kPi, 2.5)" not in pair_grad
    assert "34.986836655249725694" in pair_grad
    assert "#if defined(__CUDACC__) && defined(__CUDA_ARCH__)" in pair_grad
    assert "boys_values<AngularOrder + 1, double, true>(" in pair_grad

    pair_support = emit_direct_pair_support_headers()
    for name in (
        "generated_direct_pair_order2.cuh",
        "generated_direct_pair_order3.cuh",
    ):
        src = pair_support[name]
        # inverse_two_exponent must live inside the PairOrder != 0 branch.
        assert src.index("if constexpr (PairOrder == 0)") < src.index(
            "const double inverse_two_exponent = 0.5 / exponent;"
        )
    hermite = pair_support["generated_direct_shell_pair_hermite.cuh"]
    assert "if constexpr (FirstAngular == 0 && SecondAngular == 0)" in hermite


def test_direct_order2_shell_and_pair_gradient_compiled_host_parity(
    tmp_path: Path,
) -> None:
    """Compile emitted Direct headers with host C++ and verify numerical parity & gradients."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")

    # Write emitted headers plus a minimal host stub for <cuda_runtime.h>.
    (tmp_path / "cuda_runtime.h").write_text(
        "#pragma once\n"
        "#include <algorithm>\n"
        "#define __device__\n"
        "#define __host__\n"
        "#define __forceinline__ inline\n"
        "#define __noinline__\n"
        "using std::max;\n"
        "using std::min;\n"
        "static inline int __popc(unsigned int x) { return __builtin_popcount(x); }\n",
        encoding="utf-8",
    )
    (tmp_path / "generated_direct_order2_shell.cuh").write_text(
        emit_direct_order2_shell_header(), encoding="utf-8"
    )
    (tmp_path / "generated_direct_high_order_pair_gradient.cuh").write_text(
        emit_direct_high_order_pair_gradient_header(), encoding="utf-8"
    )
    for name, src in emit_direct_pair_support_headers().items():
        (tmp_path / name).write_text(src, encoding="utf-8")
    for name, src in emit_direct_recurrence_headers().items():
        (tmp_path / name).write_text(src, encoding="utf-8")

    harness = r"""
#include <cmath>
#include <cstdint>
#include "generated_direct_order2_shell.cuh"
#include "generated_direct_eri_order3.cuh"
#include "generated_direct_eri_order4.cuh"
#include "generated_direct_high_order_pair_gradient.cuh"

using namespace generativeqc::scf::cuda_execution;

extern "C" double eval_order2_psps_diff(double alpha, double beta, double gamma, double delta,
                                        const double* coords) {
  Vec3<double> p0{coords[0], coords[1], coords[2]};
  Vec3<double> p1{coords[3], coords[4], coords[5]};
  Vec3<double> p2{coords[6], coords[7], coords[8]};
  Vec3<double> p3{coords[9], coords[10], coords[11]};
  double prim_exp[4] = {alpha, beta, gamma, delta};
  double prim_coef[4] = {0.7, 0.5, 0.8, 0.6};
  std::int64_t prim_off[5] = {0, 1, 2, 3, 4};
  std::int32_t atoms[4] = {0, 1, 2, 3};
  std::int64_t ao_off[4] = {0, 3, 4, 7};
  double ao_coef[8] = {1, 1, 1, 1, 1, 1, 1, 1};
  DeviceBatch batch{};
  batch.positions = coords;
  batch.shell_atoms = atoms;
  batch.shell_primitive_offsets = prim_off;
  batch.shell_direct_ao_offsets = ao_off;
  batch.primitive_exponents = prim_exp;
  batch.primitive_coefficients = prim_coef;
  batch.direct_ao_coefficients = ao_coef;
  auto shell_vec = contracted_eri_cartesian_source_order2_shell<1, 0, 1, 0>(batch, 0, 1, 2, 3, 0x1ffU);
  double w = prim_coef[0] * prim_coef[1] * prim_coef[2] * prim_coef[3];
  double max_err = 0.0;
  Angular p_ang[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  Angular s_ang{0, 0, 0};
  for (int i = 0; i < 3; ++i) {
    for (int k = 0; k < 3; ++k) {
      double ref = w * primitive_eri_order2<1, 0, 1, 0, double>(
          alpha, p0, p_ang[i], beta, p1, s_ang, gamma, p2, p_ang[k], delta, p3, s_ang);
      double err = std::fabs(shell_vec.component[3 * i + k] - ref);
      if (err > max_err) max_err = err;
    }
  }
  return max_err;
}

extern "C" double eval_order4_val(double alpha, double beta, double gamma, double delta,
                                  const double* coords) {
  Vec3<double> p0{coords[0], coords[1], coords[2]};
  Vec3<double> p1{coords[3], coords[4], coords[5]};
  Vec3<double> p2{coords[6], coords[7], coords[8]};
  Vec3<double> p3{coords[9], coords[10], coords[11]};
  Angular a0{1, 1, 0}, a1{0, 0, 0}, a2{0, 1, 1}, a3{0, 0, 0};
  return primitive_eri_order4<2, 0, 2, 0, double>(
      alpha, p0, a0, beta, p1, a1, gamma, p2, a2, delta, p3, a3);
}

extern "C" void eval_order4_grad(double alpha, double beta, double gamma, double delta,
                                 const double* coords, double* out) {
  Vec3<double> p0{coords[0], coords[1], coords[2]};
  Vec3<double> p1{coords[3], coords[4], coords[5]};
  Vec3<double> p2{coords[6], coords[7], coords[8]};
  Vec3<double> p3{coords[9], coords[10], coords[11]};
  Angular a0{1, 1, 0}, a1{0, 0, 0}, a2{0, 1, 1}, a3{0, 0, 0};
  double g[4][3];
  primitive_eri_order456_gradient<2, 2, false, false>(
      alpha, p0, a0, beta, p1, a1, gamma, p2, a2, delta, p3, a3, g);
  for (int c = 0; c < 4; ++c)
    for (int ax = 0; ax < 3; ++ax) out[3 * c + ax] = g[c][ax];
}
"""
    cpp = tmp_path / "harness.cpp"
    so = tmp_path / "harness.so"
    cpp.write_text(harness, encoding="utf-8")
    subprocess.check_call(
        [
            compiler,
            "-std=c++20",
            "-O2",
            "-shared",
            "-fPIC",
            f"-I{tmp_path}",
            f"-I{REPO_ROOT / 'src'}",
            f"-I{REPO_ROOT / 'include'}",
            str(cpp),
            "-o",
            str(so),
        ]
    )
    lib = ctypes.CDLL(str(so))
    lib.eval_order2_psps_diff.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.eval_order2_psps_diff.restype = ctypes.c_double
    lib.eval_order4_val.argtypes = lib.eval_order2_psps_diff.argtypes
    lib.eval_order4_val.restype = ctypes.c_double
    lib.eval_order4_grad.argtypes = [
        *lib.eval_order2_psps_diff.argtypes,
        ctypes.POINTER(ctypes.c_double),
    ]

    for coords_raw in (
        # small-t and large-t geometries
        [0.0, 0.1, -0.2, 0.3, -0.1, 0.2, 0.8, 0.6, 0.4, 0.9, 0.7, 0.2],
        [0.0, 0.1, -0.2, 0.3, -0.1, 0.2, 3.5, 2.5, 1.8, 3.7, 2.7, 1.6],
    ):
        coords = np.asarray(coords_raw, dtype=np.float64)
        ptr = coords.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        err = lib.eval_order2_psps_diff(0.9, 0.7, 1.1, 0.8, ptr)
        assert err < 1e-14

        grad = np.zeros(12, dtype=np.float64)
        lib.eval_order4_grad(
            0.9,
            0.7,
            1.1,
            0.8,
            ptr,
            grad.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        assert np.all(np.isfinite(grad))
        # Translational invariance
        np.testing.assert_allclose(grad.reshape(4, 3).sum(axis=0), 0.0, atol=1e-12)
        # Finite-difference check against primitive_eri_order4
        step = 1e-6
        num = np.zeros(12, dtype=np.float64)
        for idx in range(12):
            plus = coords.copy()
            minus = coords.copy()
            plus[idx] += step
            minus[idx] -= step
            vp = lib.eval_order4_val(
                0.9,
                0.7,
                1.1,
                0.8,
                plus.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            vm = lib.eval_order4_val(
                0.9,
                0.7,
                1.1,
                0.8,
                minus.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            num[idx] = (vp - vm) / (2.0 * step)
        np.testing.assert_allclose(grad, num, rtol=2e-7, atol=1e-11)
