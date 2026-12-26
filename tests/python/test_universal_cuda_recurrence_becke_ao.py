"""Tests for universal CUDA recurrence, order-2 ERI, Becke, and jet-fused AO lowering."""

from __future__ import annotations

import ctypes
import math
import subprocess
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generativeqc_compiler.dft.ao import jet_indices
from generativeqc_compiler.dft.ao_resident_cuda import emit_resident_ao
from generativeqc_compiler.integral.coulomb_recurrence_cuda import (
    emit_high_order_coulomb_support,
)
from generativeqc_compiler.integral.direct_order2_shell_cuda import (
    emit_direct_order2_shell_header,
)
from generativeqc_compiler.integral.direct_recurrence_cuda import (
    emit_direct_recurrence_headers,
)
from generativeqc_compiler.integral.gfn2_sdq_cpu import emit_gfn2_sdq_cpu
from generativeqc_compiler.integral.one_electron_cpu import emit_one_electron_cpu
from generativeqc_compiler.integral.one_electron_derivatives_cuda import (
    emit_one_electron_derivatives_cuda,
)
from generativeqc_compiler.method.stationary_becke_phased import (
    emit_stationary_phased_becke_cuda,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_resident_ao_fused_jet_table_and_dispatch() -> None:
    """Verify resident_ao fuses jets 1/4/10/20 with compile-time jet orders."""
    src = emit_resident_ao()
    expected_table = ",".join("{" + ",".join(map(str, d)) + "}" for d in jet_indices(3))
    assert expected_table in src
    for spec in (
        "resident_ao_fused<1, 0>",
        "resident_ao_fused<4, 1>",
        "resident_ao_fused<10, 2>",
        "resident_ao_fused<20, 3>",
    ):
        assert spec in src
    # General fallback must remain present for non-standard jet counts.
    assert "resident_ao<<<" in src


def test_order2_coulomb_values_host_parity(tmp_path: Path) -> None:
    """Execute emitted order2_coulomb_values against closed-form reference."""
    header = emit_direct_recurrence_headers()["generated_direct_eri_order2.cuh"]
    start = header.index("struct Order2CoulombValues {")
    end = header.index("template <unsigned FirstShellAngular", start)
    snippet = header[start:end]

    cpp = tmp_path / "order2_coulomb.cpp"
    cpp.write_text(
        "#include <cmath>\n#define __device__\n#define __forceinline__ inline\n"
        + snippet
        + r"""
extern "C" void eval_order2(double rho, double x, double y, double z,
                            const double* boys_in, double* out) {
  const double boys[3] = {boys_in[0], boys_in[1], boys_in[2]};
  const auto v = order2_coulomb_values(rho, x, y, z, boys);
  out[0] = v.c0;
  out[1] = v.cx;  out[2] = v.cy;  out[3] = v.cz;
  out[4] = v.cxx; out[5] = v.cxy; out[6] = v.cxz;
  out[7] = v.cyy; out[8] = v.cyz; out[9] = v.czz;
}
""",
        encoding="utf-8",
    )
    so = tmp_path / "order2_coulomb.so"
    subprocess.run(
        ["c++", "-std=c++17", "-O2", "-shared", "-fPIC", str(cpp), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    lib.eval_order2.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]

    rng = np.random.default_rng(42)
    for _ in range(32):
        rho = float(rng.uniform(0.05, 10.0))
        x, y, z = (float(v) for v in rng.uniform(-3.0, 3.0, size=3))
        boys = rng.uniform(0.01, 2.0, size=3).astype(np.float64)
        out = np.zeros(10, dtype=np.float64)
        lib.eval_order2(
            rho,
            x,
            y,
            z,
            boys.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        tr = 2.0 * rho
        tr2 = tr * tr
        ref = np.array(
            [
                boys[0],
                -tr * x * boys[1],
                -tr * y * boys[1],
                -tr * z * boys[1],
                tr2 * x * x * boys[2] - tr * boys[1],
                tr2 * x * y * boys[2],
                tr2 * x * z * boys[2],
                tr2 * y * y * boys[2] - tr * boys[1],
                tr2 * y * z * boys[2],
                tr2 * z * z * boys[2] - tr * boys[1],
            ],
            dtype=np.float64,
        )
        np.testing.assert_allclose(out, ref, rtol=1e-14, atol=1e-14)


def test_high_order_coulomb_wick_pairs3_and_unpreweighted(tmp_path: Path) -> None:
    """Verify high_order_coulomb<7, false> and pairs==3 Wick multiplicities."""
    src = emit_high_order_coulomb_support()
    cpp = tmp_path / "wick7.cpp"
    cpp.write_text(
        "#include <cmath>\n#include <cstdlib>\n#define __device__\n#define __restrict__\n"
        "template <typename T> struct Vec3 { T x, y, z; };\n"
        "template <typename T> T vec_axis(const Vec3<T>& v, int a) {\n"
        "  return a == 0 ? v.x : (a == 1 ? v.y : v.z);\n}\n"
        "double fourth_order_coulomb(unsigned, double, const Vec3<double>&, const double*) {\n"
        "  return 0.0;\n}\n"
        + src
        + r"""
extern "C" void eval_both(unsigned state, double rho, double dx, double dy, double dz,
                          const double* boys, double* out_pre, double* out_raw) {
  const auto ws = make_high_order_coulomb_workspace<7>(rho, Vec3<double>{dx, dy, dz});
  double pb[8];
  for (unsigned k = 0; k < 8; ++k) pb[k] = ws.negative_two_rho_powers[k] * boys[k];
  *out_pre = high_order_coulomb<7, true>(state, rho, ws, pb);
  *out_raw = high_order_coulomb<7, false>(state, rho, ws, boys);
}
extern "C" unsigned wick_mult(unsigned order, unsigned pairs) {
  return axis_wick_multiplicity(order, pairs);
}
""",
        encoding="utf-8",
    )
    so = tmp_path / "wick7.so"
    subprocess.run(
        ["c++", "-std=c++17", "-O2", "-shared", "-fPIC", str(cpp), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    lib.wick_mult.argtypes = [ctypes.c_uint, ctypes.c_uint]
    lib.wick_mult.restype = ctypes.c_uint
    for order in range(8):
        for pairs in range(order // 2 + 1):
            expected = math.factorial(order) // (
                (2**pairs) * math.factorial(pairs) * math.factorial(order - 2 * pairs)
            )
            assert lib.wick_mult(order, pairs) == expected

    lib.eval_both.argtypes = [
        ctypes.c_uint,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    boys = np.array([0.31 / (k + 1) + (-0.05) ** k for k in range(8)], dtype=np.float64)
    for ix, iy, iz in ((7, 0, 0), (6, 1, 0), (0, 6, 0), (3, 2, 2), (2, 2, 1)):
        state = ix + (iy << 3) + (iz << 6)
        pre = ctypes.c_double()
        raw = ctypes.c_double()
        lib.eval_both(
            state,
            1.35,
            0.4,
            -0.7,
            0.9,
            boys.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(pre),
            ctypes.byref(raw),
        )
        assert pre.value == pytest.approx(raw.value, rel=1e-14, abs=1e-14)


def test_direct_order2_shell_and_becke_emit_contracts() -> None:
    """Verify emitted order-2 shell and Becke kernels retain expected contracts."""
    order2 = emit_direct_order2_shell_header()
    assert "product_center(" not in order2

    becke = emit_stationary_phased_becke_cuda()
    assert "analytic_becke_owner" in becke
    assert "analytic_becke_normalize" in becke
    assert "normalize_cooperative" in becke


def test_one_electron_and_gfn2_sdq_eliminate_transcendental_pow() -> None:
    """Verify 1-electron CPU/CUDA and GFN2-xTB S/D/Q lower (pi/p)^(3/2) via sqrt."""
    for src in (
        emit_one_electron_cpu(),
        emit_one_electron_derivatives_cuda(),
        emit_gfn2_sdq_cpu(),
    ):
        assert "pow(" not in src
        assert "sqrt(" in src
