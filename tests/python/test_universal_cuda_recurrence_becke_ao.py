"""Executable parity tests for universal CUDA recurrence, order-2 ERI, Becke, and fused AO lowering."""

from __future__ import annotations

import ctypes
import math
import re
from typing import TYPE_CHECKING

import numpy as np
import pytest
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
from generativeqc_compiler.integral.one_electron_cpu import emit_one_electron_cpu
from generativeqc_compiler.method.stationary_becke_phased import (
    emit_stationary_phased_becke_cuda,
)

if TYPE_CHECKING:
    from pathlib import Path

    from conftest import NativeCxx


def _independent_wick_coulomb(
    ix: int,
    iy: int,
    iz: int,
    rho: float,
    dx: float,
    dy: float,
    dz: float,
    boys: np.ndarray,
) -> float:
    """Independent closed-form Wick-contraction oracle for R_{0, ix, iy, iz}."""

    def mult(order: int, pairs: int) -> int:
        return math.factorial(order) // (
            (2**pairs) * math.factorial(pairs) * math.factorial(order - 2 * pairs)
        )

    total_order = ix + iy + iz
    acc = 0.0
    for xp in range(ix // 2 + 1):
        mx = mult(ix, xp) * (dx ** (ix - 2 * xp))
        for yp in range(iy // 2 + 1):
            my = mult(iy, yp) * (dy ** (iy - 2 * yp))
            for zp in range(iz // 2 + 1):
                mz = mult(iz, zp) * (dz ** (iz - 2 * zp))
                n = total_order - xp - yp - zp
                acc += mx * my * mz * ((-2.0 * rho) ** n) * float(boys[n])
    return acc


def _independent_boys(max_order: int, t: float) -> np.ndarray:
    """Independent Boys function F_n(t) via 32-point Gauss-Legendre quadrature."""
    nodes, weights = np.polynomial.legendre.leggauss(32)
    u = 0.5 * (nodes + 1.0)
    w = 0.5 * weights
    exp_part = np.exp(-t * u * u)
    return np.array(
        [float(np.sum(w * (u ** (2 * n)) * exp_part)) for n in range(max_order + 1)],
        dtype=np.float64,
    )


def _independent_order2_shell(
    la: int,
    lb: int,
    lc: int,
    ld: int,
    positions: np.ndarray,
    exps: tuple[float, float, float, float],
    coeffs: tuple[float, float, float, float],
) -> np.ndarray:
    """Independent McMurchie-Davidson oracle for single-primitive (ps|ps), (pp|ss), (ds|ss)."""
    a, b, c, d = exps
    ca, cb, cc, cd = coeffs
    ra, rb, rc, rd = positions
    p, q = a + b, c + d
    mu, nu = a * b / p, c * d / q
    rp = (a * ra + b * rb) / p
    rq = (c * rc + d * rd) / q
    pa, pb, qc = rp - ra, rp - rb, rq - rc
    diff = rp - rq
    rho = p * q / (p + q)
    boys = _independent_boys(2, rho * float(np.dot(diff, diff)))
    pref = (
        ca
        * cb
        * cc
        * cd
        * (2.0 * (math.pi**2.5) / (p * q * math.sqrt(p + q)))
        * math.exp(-mu * float(np.dot(ra - rb, ra - rb)))
        * math.exp(-nu * float(np.dot(rc - rd, rc - rd)))
    )

    # Hermite expansion E_t^{i,j} for i+j <= 2.
    def hermite_1d(i: int, j: int, d1: float, d2: float, inv_2e: float) -> list[float]:
        if (i, j) == (0, 0):
            return [1.0]
        if (i, j) == (1, 0):
            return [d1, inv_2e]
        if (i, j) == (0, 1):
            return [d2, inv_2e]
        if (i, j) == (1, 1):
            return [d1 * d2 + inv_2e, (d1 + d2) * inv_2e, inv_2e * inv_2e]
        if (i, j) == (2, 0):
            return [d1 * d1 + inv_2e, 2.0 * d1 * inv_2e, inv_2e * inv_2e]
        raise ValueError((i, j))

    def cart_tuples(ang: int) -> list[tuple[int, int, int]]:
        if ang == 0:
            return [(0, 0, 0)]
        if ang == 1:
            return [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
        if ang == 2:
            return [
                (2, 0, 0),
                (1, 1, 0),
                (1, 0, 1),
                (0, 2, 0),
                (0, 1, 1),
                (0, 0, 2),
            ]
        raise ValueError(ang)

    out = []
    for aa in cart_tuples(la):
        for bb in cart_tuples(lb):
            eb = [
                hermite_1d(aa[ax], bb[ax], float(pa[ax]), float(pb[ax]), 0.5 / p)
                for ax in range(3)
            ]
            for cc_t in cart_tuples(lc):
                for dd_t in cart_tuples(ld):
                    ek = [
                        hermite_1d(cc_t[ax], dd_t[ax], float(qc[ax]), 0.0, 0.5 / q)
                        for ax in range(3)
                    ]
                    val = 0.0
                    for tx, ex in enumerate(eb[0]):
                        for ty, ey in enumerate(eb[1]):
                            for tz, ez in enumerate(eb[2]):
                                for ux, fx in enumerate(ek[0]):
                                    for uy, fy in enumerate(ek[1]):
                                        for uz, fz in enumerate(ek[2]):
                                            sign = -1.0 if ((ux + uy + uz) & 1) else 1.0
                                            r_val = _independent_wick_coulomb(
                                                tx + ux,
                                                ty + uy,
                                                tz + uz,
                                                rho,
                                                float(diff[0]),
                                                float(diff[1]),
                                                float(diff[2]),
                                                boys,
                                            )
                                            val += (
                                                sign
                                                * ex
                                                * ey
                                                * ez
                                                * fx
                                                * fy
                                                * fz
                                                * r_val
                                            )
                    out.append(pref * val)
    return np.array(out, dtype=np.float64)


def test_order2_coulomb_values_host_parity(
    tmp_path: Path, native_cxx: NativeCxx
) -> None:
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
    so = native_cxx.build_shared([cpp], tmp_path / "order2_coulomb.so")
    lib = ctypes.CDLL(str(so))
    dp = ctypes.POINTER(ctypes.c_double)
    lib.eval_order2.argtypes = [ctypes.c_double] * 4 + [dp, dp]

    rng = np.random.default_rng(42)
    for _ in range(32):
        rho = float(rng.uniform(0.05, 10.0))
        x, y, z = (float(v) for v in rng.uniform(-3.0, 3.0, size=3))
        boys = rng.uniform(0.01, 2.0, size=3).astype(np.float64)
        out = np.zeros(10, dtype=np.float64)
        lib.eval_order2(rho, x, y, z, boys.ctypes.data_as(dp), out.ctypes.data_as(dp))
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


def test_direct_order2_shell_classes_host_parity(
    tmp_path: Path, native_cxx: NativeCxx
) -> None:
    """Execute (ps|ps), (pp|ss), (ds|ss), and zero-bra early skip against independent MD oracle."""
    rec = emit_direct_recurrence_headers()["generated_direct_eri_order2.cuh"]
    rec_start = rec.index("struct Order2CoulombValues {")
    rec_end = rec.index("template <unsigned FirstShellAngular", rec_start)
    shell_hdr = emit_direct_order2_shell_header()
    shell_start = shell_hdr.index("struct Order2IntegralVector {")
    shell_end = shell_hdr.rindex("}  // namespace generativeqc::scf::cuda_execution")

    cpp = tmp_path / "order2_shell_host.cpp"
    cpp.write_text(
        r"""
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#define __device__
#define __forceinline__ inline
#define __noinline__

namespace generativeqc::scf::cuda_execution {
template <typename T> struct Vec3 { T x, y, z; };
inline double distance_squared(const Vec3<double>& a, const Vec3<double>& b) {
  const double dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
  return dx * dx + dy * dy + dz * dz;
}
struct DeviceBatch {
  const double* atom_coords;
  const std::int32_t* shell_atoms;
  const std::int64_t* shell_direct_ao_offsets;
  const std::int64_t* shell_primitive_offsets;
  const double* primitive_exponents;
  const double* primitive_coefficients;
  const double* direct_ao_coefficients;
};
template <typename T>
inline Vec3<T> atom_position(const DeviceBatch& b, std::int32_t atom, std::int64_t) {
  return {b.atom_coords[3 * atom], b.atom_coords[3 * atom + 1], b.atom_coords[3 * atom + 2]};
}
template <unsigned L> constexpr unsigned order2_shell_component_count() {
  return (L + 1U) * (L + 2U) / 2U;
}
template <unsigned MaxOrder, typename Scalar, bool>
inline void boys_values(double t, Scalar* out) {
  // Exact 16-term Taylor for small t, analytical F_0 + upward recurrence otherwise.
  if (t < 1e-6) {
    for (unsigned n = 0; n <= MaxOrder; ++n) {
      double s = 0.0, term = 1.0;
      for (unsigned k = 0; k < 12; ++k) {
        s += term / static_cast<double>(2 * n + 2 * k + 1);
        term *= -t / static_cast<double>(k + 1);
      }
      out[n] = s;
    }
    return;
  }
  const double rt = std::sqrt(t);
  const double e = std::exp(-t);
  out[0] = 0.88622692545275801365 * std::erf(rt) / rt;
  for (unsigned n = 0; n < MaxOrder; ++n) {
    out[n + 1] = ((2.0 * n + 1.0) * out[n] - e) / (2.0 * t);
  }
}
"""
        + rec[rec_start:rec_end]
        + "\n"
        + shell_hdr[shell_start:shell_end]
        + r"""
}  // namespace generativeqc::scf::cuda_execution

extern "C" void eval_order2_class(
    int cls, const double* coords, const double* exps, const double* coeffs,
    unsigned mask, double* out) {
  using namespace generativeqc::scf::cuda_execution;
  const std::int32_t atoms[4] = {0, 1, 2, 3};
  const std::int64_t ao_off[4] = {0, 6, 9, 12};
  const std::int64_t prim_off[5] = {0, 1, 2, 3, 4};
  double scales[15];
  for (int i = 0; i < 15; ++i) scales[i] = 1.0;
  DeviceBatch batch{coords, atoms, ao_off, prim_off, exps, coeffs, scales};
  Order2IntegralVector v{};
  if (cls == 0) {
    v = contracted_eri_cartesian_source_order2_shell<1, 0, 1, 0>(batch, 0, 1, 2, 3, mask);
  } else if (cls == 1) {
    v = contracted_eri_cartesian_source_order2_shell<1, 1, 0, 0>(batch, 0, 1, 2, 3, mask);
  } else {
    v = contracted_eri_cartesian_source_order2_shell<2, 0, 0, 0>(batch, 0, 1, 2, 3, mask);
  }
  for (int i = 0; i < 9; ++i) out[i] = v.component[i];
}
""",
        encoding="utf-8",
    )
    so = native_cxx.build_shared(
        [cpp], tmp_path / "order2_shell_host.so", compile_args=["-std=c++17", "-O2"]
    )
    lib = ctypes.CDLL(str(so))
    dp = ctypes.POINTER(ctypes.c_double)
    lib.eval_order2_class.argtypes = [
        ctypes.c_int,
        dp,
        dp,
        dp,
        ctypes.c_uint,
        dp,
    ]

    coords = np.array(
        [[0.1, -0.2, 0.3], [0.6, 0.4, -0.5], [-0.4, 0.7, 0.2], [0.3, -0.6, 0.8]],
        dtype=np.float64,
    )
    exps = np.array([1.2, 0.85, 1.45, 0.7], dtype=np.float64)
    coeffs = np.array([0.75, -0.55, 1.15, 0.65], dtype=np.float64)

    for cls, (la, lb, lc, ld, count) in enumerate(
        ((1, 0, 1, 0, 9), (1, 1, 0, 0, 9), (2, 0, 0, 0, 6))
    ):
        out = np.zeros(9, dtype=np.float64)
        lib.eval_order2_class(
            cls,
            coords.ctypes.data_as(dp),
            exps.ctypes.data_as(dp),
            coeffs.ctypes.data_as(dp),
            (1 << count) - 1,
            out.ctypes.data_as(dp),
        )
        ref = _independent_order2_shell(
            la,
            lb,
            lc,
            ld,
            coords,
            (float(exps[0]), float(exps[1]), float(exps[2]), float(exps[3])),
            (
                float(coeffs[0]),
                float(coeffs[1]),
                float(coeffs[2]),
                float(coeffs[3]),
            ),
        )
        np.testing.assert_allclose(out[:count], ref, rtol=1e-13, atol=1e-13)

        # Verify zero-bra prefactor early skip (coefficient_a == 0.0).
        zero_coeffs = coeffs.copy()
        zero_coeffs[0] = 0.0
        out_zero = np.ones(9, dtype=np.float64)
        lib.eval_order2_class(
            cls,
            coords.ctypes.data_as(dp),
            exps.ctypes.data_as(dp),
            zero_coeffs.ctypes.data_as(dp),
            (1 << count) - 1,
            out_zero.ctypes.data_as(dp),
        )
        np.testing.assert_array_equal(out_zero[:count], np.zeros(count))


def test_high_order_coulomb_wick_pairs3_and_unpreweighted(
    tmp_path: Path, native_cxx: NativeCxx
) -> None:
    """Verify high_order_coulomb<7, true/false> against independent Wick oracle and <5 dispatch."""
    src = emit_high_order_coulomb_support()
    cpp = tmp_path / "wick7.cpp"
    cpp.write_text(
        "#include <cmath>\n#include <cstdlib>\n#define __device__\n#define __restrict__\n"
        "template <typename T> struct Vec3 { T x, y, z; };\n"
        "static int g_fourth_order_calls = 0;\n"
        "double fourth_order_coulomb(unsigned, double, const Vec3<double>&, const double*) {\n"
        "  ++g_fourth_order_calls;\n"
        "  return 1234.5;\n"
        "}\n"
        + src
        + r"""
extern "C" void eval_both(unsigned state, double rho, double dx, double dy, double dz,
                          const double* boys, double* out_pre, double* out_raw,
                          int* fourth_calls) {
  g_fourth_order_calls = 0;
  const auto ws = make_high_order_coulomb_workspace<7>(rho, Vec3<double>{dx, dy, dz});
  double pb[8];
  for (unsigned k = 0; k < 8; ++k) pb[k] = ws.negative_two_rho_powers[k] * boys[k];
  *out_pre = high_order_coulomb<7, true>(state, rho, ws, pb);
  *out_raw = high_order_coulomb<7, false>(state, rho, ws, boys);
  *fourth_calls = g_fourth_order_calls;
}
extern "C" unsigned wick_mult(unsigned order, unsigned pairs) {
  return axis_wick_multiplicity(order, pairs);
}
""",
        encoding="utf-8",
    )
    so = native_cxx.build_shared([cpp], tmp_path / "wick7.so")
    lib = ctypes.CDLL(str(so))
    lib.wick_mult.argtypes = [ctypes.c_uint, ctypes.c_uint]
    lib.wick_mult.restype = ctypes.c_uint
    for order in range(8):
        for pairs in range(order // 2 + 1):
            expected = math.factorial(order) // (
                (2**pairs) * math.factorial(pairs) * math.factorial(order - 2 * pairs)
            )
            assert lib.wick_mult(order, pairs) == expected

    dp = ctypes.POINTER(ctypes.c_double)
    lib.eval_both.argtypes = [
        ctypes.c_uint,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        dp,
        dp,
        dp,
        ctypes.POINTER(ctypes.c_int),
    ]
    boys = np.array([0.31 / (k + 1) + (-0.05) ** k for k in range(8)], dtype=np.float64)
    rho, dx, dy, dz = 1.35, 0.4, -0.7, 0.9
    for ix, iy, iz in ((7, 0, 0), (6, 1, 0), (0, 6, 0), (3, 2, 2), (2, 2, 1)):
        state = ix + (iy << 3) + (iz << 6)
        pre = ctypes.c_double()
        raw = ctypes.c_double()
        fourth_calls = ctypes.c_int()
        lib.eval_both(
            state,
            rho,
            dx,
            dy,
            dz,
            boys.ctypes.data_as(dp),
            ctypes.byref(pre),
            ctypes.byref(raw),
            ctypes.byref(fourth_calls),
        )
        oracle = _independent_wick_coulomb(ix, iy, iz, rho, dx, dy, dz, boys)
        assert pre.value == pytest.approx(oracle, rel=1e-13, abs=1e-13)
        assert raw.value == pytest.approx(oracle, rel=1e-13, abs=1e-13)
        assert fourth_calls.value == 0

    # Verify total_order < 5 dispatches !PreweightedBoys to fourth_order_coulomb
    # while PreweightedBoys=true still matches the Wick oracle.
    state_low = 2 + (1 << 3) + (1 << 6)  # total_order = 4
    pre_low = ctypes.c_double()
    raw_low = ctypes.c_double()
    fourth_calls = ctypes.c_int()
    lib.eval_both(
        state_low,
        rho,
        dx,
        dy,
        dz,
        boys.ctypes.data_as(dp),
        ctypes.byref(pre_low),
        ctypes.byref(raw_low),
        ctypes.byref(fourth_calls),
    )
    oracle_low = _independent_wick_coulomb(2, 1, 1, rho, dx, dy, dz, boys)
    assert pre_low.value == pytest.approx(oracle_low, rel=1e-13, abs=1e-13)
    assert raw_low.value == 1234.5
    assert fourth_calls.value == 1


def test_resident_ao_fused_host_parity_and_tu_local_linkage(
    tmp_path: Path, native_cxx: NativeCxx
) -> None:
    """Execute resident_ao_fused<1/4/10/20> against general resident_ao and verify TU-local linkage."""
    src = emit_resident_ao()
    # Strip cuda_runtime.h and convert <<<grid, block, 0, stream>>> launches for host simulation.
    host_src = src.replace("#include <cuda_runtime.h>", "")
    host_src = re.sub(
        r"(\w+(?:<[^<>]+>)?)\s*<<<([^>]+)>>>\s*\(([\s\S]*?)\);",
        r"simulate_launch(\2, [&] { \1(\3); });",
        host_src,
    )

    shim = r"""
#include <cmath>
#include <cstddef>
#include <functional>
#define __global__
#define __device__
#define __host__
#define __noinline__
#define __constant__ static const
using std::exp;
using std::isfinite;
using cudaStream_t = int;
constexpr int cudaSuccess = 0;
static inline int cudaGetLastError() { return cudaSuccess; }
struct Dim3 { unsigned x; };
static Dim3 blockIdx{0}, blockDim{1}, gridDim{1}, threadIdx{0};
static inline int atomicExch(int* addr, int val) {
  int old = *addr; *addr = val; return old;
}
template <class F>
static void simulate_launch(std::size_t blocks, unsigned threads, std::size_t, cudaStream_t, F fn) {
  gridDim = {static_cast<unsigned>(blocks)};
  blockDim = {threads};
  for (unsigned b = 0; b < gridDim.x; ++b) {
    blockIdx = {b};
    for (unsigned t = 0; t < blockDim.x; ++t) {
      threadIdx = {t};
      fn();
    }
  }
}
"""
    # Compile TWO translation units both including emit_resident_ao() — the second
    # macro-aliasing generativeqc_grid_policy, resident_ao, and generativeqc_resident_ao
    # just like tools/generate_hessian_aot.py — and link them into one shared library.
    # If resident_ao_fused had external/weak linkage, this would cause an ODR collision.
    tu1 = tmp_path / "ao_tu1.cpp"
    tu1.write_text(
        shim
        + host_src
        + r"""
extern "C" void run_resident_ao_ref(
    const double* basis, std::size_t natom, std::size_t nprimitive, std::size_t nao,
    const double* points, std::size_t npoint, std::size_t jets,
    double* out_fused, double* out_ref, int* status_fused, int* status_ref) {
  *status_fused = 0;
  *status_ref = 0;
  generativeqc_resident_ao(basis, natom, nprimitive, nao, points, npoint, jets,
                           out_fused, status_fused, 0);
  const std::size_t total = jets * npoint * nao;
  const std::size_t blocks = (total + 127) / 128;
  simulate_launch(blocks, 128, 0, 0, [&] {
    resident_ao(basis, natom, nprimitive, nao, points, npoint, jets, out_ref, status_ref);
  });
}
""",
        encoding="utf-8",
    )
    tu2 = tmp_path / "ao_tu2.cpp"
    tu2.write_text(
        shim
        + "#define generativeqc_grid_policy gqc_alias_ao_policy\n"
        + "#define resident_ao gqc_alias_resident_ao_kernel\n"
        + "#define generativeqc_resident_ao gqc_alias_resident_ao\n"
        + host_src
        + '\nextern "C" int run_aliased_probe() { return gqc_alias_resident_ao(nullptr, 0, 0, 0, nullptr, 0, 4, nullptr, nullptr, 0); }\n',
        encoding="utf-8",
    )
    so = native_cxx.build_shared(
        [tu1, tu2],
        tmp_path / "resident_ao_host.so",
        compile_args=["-std=c++17", "-O2"],
    )
    lib = ctypes.CDLL(str(so))
    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int)
    lib.run_resident_ao_ref.argtypes = [
        dp,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        dp,
        ctypes.c_size_t,
        ctypes.c_size_t,
        dp,
        dp,
        ip,
        ip,
    ]
    lib.run_aliased_probe.restype = ctypes.c_int
    assert lib.run_aliased_probe() == 0

    # Build a synthetic basis with 2 atoms, 3 primitives, 3 orbitals (s, p, d).
    atom_coords = np.array([0.0, 0.0, 0.0, 1.1, -0.5, 0.4], dtype=np.float64)
    primitives = np.array([0.8, 0.6, 2.3, 0.4, 0.5, 1.2], dtype=np.float64)
    records = np.zeros((3, 16), dtype=np.float64)
    # Orbital 0: atom 0, prims [0, 2), 1 s-term
    records[0, 0:8] = [0, 0, 2, 1, 0, 0, 0, 1.0]
    # Orbital 1: atom 1, prims [1, 3), 2 terms (px + py)
    records[1, 0:12] = [1, 1, 2, 2, 1, 0, 0, 0.7, 0, 1, 0, -0.3]
    # Orbital 2: atom 0, prims [0, 3), 2 d-terms (dxx + dxy)
    records[2, 0:12] = [0, 0, 3, 2, 2, 0, 0, 0.5, 1, 1, 0, 0.8]
    basis = np.concatenate([atom_coords, primitives, records.reshape(-1)])
    rng = np.random.default_rng(7)
    points = np.ascontiguousarray(rng.uniform(-1.5, 1.5, size=(5, 3)))

    for jets in (1, 4, 10, 20):
        out_fused = np.zeros((jets, 5, 3), dtype=np.float64)
        out_ref = np.zeros((jets, 5, 3), dtype=np.float64)
        st_fused = ctypes.c_int(-1)
        st_ref = ctypes.c_int(-1)
        lib.run_resident_ao_ref(
            basis.ctypes.data_as(dp),
            2,
            3,
            3,
            points.ctypes.data_as(dp),
            5,
            jets,
            out_fused.ctypes.data_as(dp),
            out_ref.ctypes.data_as(dp),
            ctypes.byref(st_fused),
            ctypes.byref(st_ref),
        )
        assert st_fused.value == 0 and st_ref.value == 0
        np.testing.assert_array_equal(out_fused, out_ref)

    # Verify non-finite input propagates status=1 identically.
    bad_points = points.copy()
    bad_points[2, 1] = float("nan")
    out_fused = np.zeros((4, 5, 3), dtype=np.float64)
    out_ref = np.zeros((4, 5, 3), dtype=np.float64)
    st_fused = ctypes.c_int(0)
    st_ref = ctypes.c_int(0)
    lib.run_resident_ao_ref(
        basis.ctypes.data_as(dp),
        2,
        3,
        3,
        bad_points.ctypes.data_as(dp),
        5,
        4,
        out_fused.ctypes.data_as(dp),
        out_ref.ctypes.data_as(dp),
        ctypes.byref(st_fused),
        ctypes.byref(st_ref),
    )
    assert st_fused.value == 1 and st_ref.value == 1


def test_analytic_becke_owner_fused_3axis_host_parity(
    tmp_path: Path, native_cxx: NativeCxx
) -> None:
    """Execute the exact emitted fused 3-axis analytic_becke_owner across 32 host lanes."""
    becke = emit_stationary_phased_becke_cuda()
    start = becke.index(
        "__global__ void analytic_becke_owner(PhasedBeckeInput input) {"
    )
    end = becke.index("template <bool BinaryScaled = false>", start)
    kernel_src = becke[start:end]

    cpp = tmp_path / "becke_owner_host.cpp"
    cpp.write_text(
        r"""
#include <array>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>
#define __global__
struct Dim3 { unsigned x; };
static thread_local Dim3 blockIdx{0}, blockDim{32}, threadIdx{0};
struct Work { std::size_t points; std::size_t atoms; };
struct PhasedBeckeInput {
  Work work;
  const std::size_t* owners;
  double* partial;
  int* error;
  bool failed() const { return *error != 0; }
  std::size_t owner(std::size_t p) const { return owners[p]; }
};
static std::barrier<>* g_warp_barrier = nullptr;
static bool g_stopped_lane0 = false;
static std::array<double, 32> g_shfl_buf{};

static bool __shfl_sync(unsigned, bool val, int) {
  if (threadIdx.x % 32 == 0) g_stopped_lane0 = val;
  g_warp_barrier->arrive_and_wait();
  const bool result = g_stopped_lane0;
  g_warp_barrier->arrive_and_wait();
  return result;
}
static double __shfl_xor_sync(unsigned, double val, unsigned offset) {
  const unsigned lane = threadIdx.x % 32;
  g_shfl_buf[lane] = val;
  g_warp_barrier->arrive_and_wait();
  const double result = g_shfl_buf[lane ^ offset];
  g_warp_barrier->arrive_and_wait();
  return result;
}
"""
        + kernel_src
        + r"""
extern "C" void run_becke_owner(
    std::size_t points, std::size_t atoms, const std::size_t* owners,
    double* partial, int* error) {
  PhasedBeckeInput input{{points, atoms}, owners, partial, error};
  std::barrier<> bar(32);
  g_warp_barrier = &bar;
  for (std::size_t p = 0; p < points; ++p) {
    std::vector<std::thread> lanes;
    lanes.reserve(32);
    for (unsigned lane = 0; lane < 32; ++lane) {
      lanes.emplace_back([&, p, lane]() {
        blockIdx = {static_cast<unsigned>(p)};
        blockDim = {32};
        threadIdx = {lane};
        analytic_becke_owner(input);
      });
    }
    for (auto& t : lanes) t.join();
  }
  g_warp_barrier = nullptr;
}
""",
        encoding="utf-8",
    )
    so = native_cxx.build_shared(
        [cpp],
        tmp_path / "becke_owner_host.so",
        compile_args=["-std=c++20", "-O2", "-pthread"],
        link_args=["-pthread"],
    )
    lib = ctypes.CDLL(str(so))
    dp = ctypes.POINTER(ctypes.c_double)
    sp = ctypes.POINTER(ctypes.c_size_t)
    ip = ctypes.POINTER(ctypes.c_int)
    lib.run_becke_owner.argtypes = [ctypes.c_size_t, ctypes.c_size_t, sp, dp, ip]

    rng = np.random.default_rng(123)
    points, atoms = 7, 45
    owners = np.array([0, 17, 44, 5, 31, 32, 12], dtype=np.uintp)
    partial = np.ascontiguousarray(rng.standard_normal((points, 9 * atoms)))
    expected = partial.copy()
    for p in range(points):
        row = expected[p, 6 * atoms : 9 * atoms].reshape(atoms, 3)
        mask = np.ones(atoms, dtype=bool)
        mask[owners[p]] = False
        row[owners[p]] = -np.sum(row[mask], axis=0)

    err = ctypes.c_int(0)
    lib.run_becke_owner(
        points,
        atoms,
        owners.ctypes.data_as(sp),
        partial.ctypes.data_as(dp),
        ctypes.byref(err),
    )
    np.testing.assert_allclose(partial, expected, rtol=1e-13, atol=1e-13)


def test_one_electron_prefactor_sqrt_host_parity(
    tmp_path: Path, native_cxx: NativeCxx
) -> None:
    """Execute emitted 1-electron CPU overlap/kinetic kernel verifying (pi/p)*sqrt(pi/p) prefactor."""
    src = emit_one_electron_cpu()
    # Verify emitted C++ compiles and produces exact (pi/p)^(3/2) overlap values.
    header_path = tmp_path / "generated_one_electron_cpu.hpp"
    header_path.write_text(src, encoding="utf-8")
    driver = tmp_path / "one_e_driver.cpp"
    driver.write_text(
        r"""
#include <cmath>
#include "generated_one_electron_cpu.hpp"
extern "C" double eval_ss_overlap(double alpha, double beta, double r2) {
  const auto pair = generativeqc::integrals::generated_one_electron_cpu::make_pair(
      alpha, beta, 0.0, 0.0, 0.0, std::sqrt(r2), 0.0, 0.0);
  return pair.overlap_scale;
}
""",
        encoding="utf-8",
    )
    so = native_cxx.build_shared(
        [driver],
        tmp_path / "one_e_driver.so",
        compile_args=["-std=c++17", "-O2", f"-I{tmp_path}"],
    )
    lib = ctypes.CDLL(str(so))
    lib.eval_ss_overlap.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
    lib.eval_ss_overlap.restype = ctypes.c_double
    for alpha, beta, r2 in ((0.25, 0.75, 0.0), (1.3, 2.7, 1.44), (1e-4, 3.2, 2.5)):
        p = alpha + beta
        mu = alpha * beta / p
        expected = ((math.pi / p) ** 1.5) * math.exp(-mu * r2)
        actual = lib.eval_ss_overlap(alpha, beta, r2)
        assert actual == pytest.approx(expected, rel=1e-15, abs=1e-15)
