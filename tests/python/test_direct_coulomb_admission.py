"""Qualify exact-zero Coulomb admission independently of the GPU schedule."""

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from _cpp_source_support import cpp_function_definition
from generativeqc_compiler.integral.direct_pair_materialized_cuda import (
    emit_direct_pair_materialized_support,
)
from generativeqc_compiler.integral.lowering.fock_accumulation import (
    emit_direct_fock_accumulation_header,
)

if TYPE_CHECKING:
    from conftest import NativeCxx

ROOT = Path(__file__).resolve().parents[2]


def test_coulomb_admission_matches_complete_orbit(
    tmp_path: Path, native_cxx: "NativeCxx"
) -> None:
    """Enumerate signed, nonsymmetric, offset and spin-cancelling densities.

    A dense eightfold orbit, not the admission helper, decides whether any
    Coulomb contribution exists. Repeated indices exercise orbit degeneracy.
    """
    (tmp_path / "cuda_runtime.h").write_text(
        "#pragma once\n#include <cmath>\nusing std::isfinite;\n"
        "#define __device__\n#define __host__\n"
        "#define __forceinline__ inline\n"
        "template<class T> T atomicAdd(T* output,T value) { "
        "T previous=*output; *output+=value; return previous; }\n"
    )
    (tmp_path / "scatter.hpp").write_text(emit_direct_fock_accumulation_header())
    source, binary = tmp_path / "admission.cpp", tmp_path / "admission"
    source.write_text(
        r"""
#include <array>
#include "scatter.hpp"
using namespace generativeqc::scf::cuda_execution;
template<bool Unrestricted> int check_admission() {
  constexpr std::size_t dimension = 3, matrix = dimension * dimension;
  constexpr std::size_t physical_offset = matrix, spin_offset = 2 * matrix;
  for (unsigned mode = 0; mode < 4; ++mode)
    for (std::size_t active = 0; active < matrix; ++active) {
      std::array<double, 4 * matrix> density{};
      if constexpr (Unrestricted) {
        density[spin_offset + active] = mode == 0 ? 0.0 : -0.7;
        density[spin_offset + matrix + active] = mode == 2 ? 0.7 : (mode == 3 ? 0.2 : 0.0);
      } else {
        density[physical_offset + active] = mode == 0 ? 0.0 : -0.7;
      }
      for (std::size_t first = 0; first < dimension; ++first)
        for (std::size_t second = 0; second < dimension; ++second)
          for (std::size_t third = 0; third < dimension; ++third)
            for (std::size_t fourth = 0; fourth < dimension; ++fourth) {
              bool expected = false;
              const std::array<std::array<std::size_t, 4>, 8> orbit{{
                  {first, second, third, fourth}, {second, first, third, fourth},
                  {first, second, fourth, third}, {second, first, fourth, third},
                  {third, fourth, first, second}, {fourth, third, first, second},
                  {third, fourth, second, first}, {fourth, third, second, first}}};
              for (const auto& indices : orbit) {
                const auto entry = indices[2] * dimension + indices[3];
                const double total = Unrestricted
                    ? density[spin_offset + entry] + density[spin_offset + matrix + entry]
                    : density[physical_offset + entry];
                expected = expected || total != 0.0;
              }
              if (expected != direct_coulomb_density_active<Unrestricted>(
                      dimension, physical_offset, spin_offset, density.data(),
                      first, second, third, fourth)) return 1;
            }
    }
  return 0;
}
int main() { return check_admission<false>() || check_admission<true>(); }
"""
    )
    native_cxx.build_executable(
        [source],
        binary,
        compile_args=["-std=c++20", f"-I{tmp_path}", f"-I{ROOT / 'src'}"],
    )
    subprocess.run([binary], check=True, timeout=15)


def test_materialized_slots_cover_all_mixed_shell_classes(
    tmp_path: Path, native_cxx: "NativeCxx"
) -> None:
    """Independently enumerate component maxima for every s/p/d/f quartet."""
    emitted = emit_direct_pair_materialized_support()
    helpers = "\n".join(
        cpp_function_definition(emitted, name)
        for name in (
            "canonical_materialized_component_lanes",
            "canonical_materialized_component_slots",
        )
    )
    source, binary = tmp_path / "slots.cpp", tmp_path / "slots"
    source.write_text(
        "#include <algorithm>\n#include <array>\n"
        "#define __host__\n#define __device__\n"
        + helpers
        + r"""
int main() {
  std::array<unsigned, 13> maxima{};
  for (unsigned first = 0; first <= 3; ++first)
    for (unsigned second = 0; second <= 3; ++second)
      for (unsigned third = 0; third <= 3; ++third)
        for (unsigned fourth = 0; fourth <= 3; ++fourth) {
          unsigned components = 1;
          for (unsigned angular : {first, second, third, fourth})
            components *= (angular + 1) * (angular + 2) / 2;
          auto& maximum = maxima[first + second + third + fourth];
          maximum = std::max(maximum, components);
        }
  for (unsigned order = 0; order <= 12; ++order) {
    const auto lanes = canonical_materialized_component_lanes(order);
    const auto capacity = lanes * canonical_materialized_component_slots(order);
    if (capacity < maxima[order] || capacity - maxima[order] >= lanes) return 1;
  }
  return 0;
}
"""
    )
    native_cxx.build_executable([source], binary, compile_args=["-std=c++20"])
    subprocess.run([binary], check=True, timeout=15)


def test_materialized_1d_shift_poly_matches_3d_coulomb_reference(
    tmp_path: Path, native_cxx: "NativeCxx"
) -> None:
    """Verify O(L^2) 1D shift-polynomial + Hankel contraction matches 3D MD across orders 3..12."""
    emitted = emit_direct_pair_materialized_support()
    helpers = "\n".join(
        cpp_function_definition(emitted, name, include_template=True)
        for name in (
            "materialized_raw",
            "prepare_materialized_shift_poly",
            "build_materialized_axis_shift_poly",
            "contract_materialized_1d_coulomb",
        )
    )
    source, binary = tmp_path / "shift_poly.cpp", tmp_path / "shift_poly"
    source.write_text(
        r"""
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <type_traits>
#define __host__
#define __device__
#define __forceinline__ inline

struct MixedPrecisionFloat { float value; };
template <typename Scalar>
using MaterializedReal =
    std::conditional_t<std::is_same_v<Scalar, MixedPrecisionFloat>, float, double>;

struct MockPair {
  double vals[4][4][7]{};
  double at(unsigned a, unsigned b, unsigned t) const { return vals[a][b][t]; }
};

template <unsigned AngularOrder, typename Scalar = double>
struct MaterializedDirectPairRecurrence {
  MockPair bra[3], ket[3];
  MaterializedReal<Scalar> radial_moments[AngularOrder + 1]{};
  MaterializedReal<Scalar> shift_poly[3][AngularOrder + 1][AngularOrder + 1]{};
};
"""
        + helpers
        + r"""
template <unsigned Order>
int check_order(double dx, double dy, double dz) {
  MaterializedDirectPairRecurrence<Order, double> shared{};
  // Synthetic smooth radial moments B_n = (-2*rho)^n * F_n(T) with rho=0.73.
  const double rho = 0.73;
  const double tval = rho * (dx * dx + dy * dy + dz * dz);
  double f = 1.0;
  for (unsigned n = 0; n <= Order; ++n) {
    shared.radial_moments[n] = f / (2.0 * n + 1.0) * std::exp(-0.25 * tval);
    f *= -2.0 * rho;
  }
  prepare_materialized_shift_poly<Order>(dx, shared.shift_poly[0]);
  prepare_materialized_shift_poly<Order>(dy, shared.shift_poly[1]);
  prepare_materialized_shift_poly<Order>(dz, shared.shift_poly[2]);
  for (unsigned ax = 0; ax < 3; ++ax)
    for (unsigned i = 0; i <= 3; ++i)
      for (unsigned j = 0; j <= 3; ++j)
        for (unsigned t = 0; t <= i + j; ++t) {
          shared.bra[ax].vals[i][j][t] = std::sin(0.31 * (ax + 1) + 0.7 * i - 0.5 * j + 0.23 * t);
          shared.ket[ax].vals[i][j][t] = std::cos(0.41 * (ax + 1) - 0.3 * i + 0.6 * j - 0.19 * t);
        }
  // Exact 3D McMurchie-Davidson table R(n, t, u, v) for reference.
  static double R[13][13][13][13];
  for (unsigned n = 0; n <= Order; ++n)
    for (unsigned t = 0; t <= Order; ++t)
      for (unsigned u = 0; u <= Order; ++u)
        for (unsigned v = 0; v <= Order; ++v) R[n][t][u][v] = 0.0;
  for (unsigned n = 0; n <= Order; ++n) R[n][0][0][0] = shared.radial_moments[n];
  for (int n = int(Order) - 1; n >= 0; --n) {
    const unsigned max_s = Order - unsigned(n);
    for (unsigned s = 1; s <= max_s; ++s)
      for (unsigned t = 0; t <= s; ++t)
        for (unsigned u = 0; u <= s - t; ++u) {
          const unsigned v = s - t - u;
          if (t >= 1)
            R[n][t][u][v] = dx * R[n + 1][t - 1][u][v] +
                            (t > 1 ? double(t - 1) * R[n + 1][t - 2][u][v] : 0.0);
          else if (u >= 1)
            R[n][t][u][v] = dy * R[n + 1][0][u - 1][v] +
                            (u > 1 ? double(u - 1) * R[n + 1][0][u - 2][v] : 0.0);
          else
            R[n][t][u][v] = dz * R[n + 1][0][0][v - 1] +
                            (v > 1 ? double(v - 1) * R[n + 1][0][0][v - 2] : 0.0);
        }
  }
  // Test balanced and extreme-axis (including 0-order axis) angular tuples.
  const unsigned cases[][12] = {
      {Order >= 3 ? 3U : Order, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
      {0, 0, 0, 0, Order >= 3 ? 3U : Order, 0, 0, 0, 0, 0, 0, 0},
      {Order / 4, 0, 0, Order / 4, 0, 0, Order / 4, 0, 0, Order / 4, 0, 0},
      {1, Order >= 4 ? 1U : 0U, 0, 0, 1, Order >= 6 ? 1U : 0U,
       Order >= 7 ? 2U : 1U, 0, Order >= 8 ? 1U : 0U,
       Order >= 10 ? 1U : 0U, Order >= 11 ? 1U : 0U, Order >= 12 ? 2U : 0U},
  };
  for (const auto& c : cases) {
    const unsigned ax = c[0], ay = c[1], az = c[2];
    const unsigned bx = c[3], by = c[4], bz = c[5];
    const unsigned cx = c[6], cy = c[7], cz = c[8];
    const unsigned dx_a = c[9], dy_a = c[10], dz_a = c[11];
    if (ax + ay + az + bx + by + bz + cx + cy + cz + dx_a + dy_a + dz_a > Order) continue;
    const std::uint32_t packed =
        ax | (ay << 2U) | (az << 4U) | (bx << 6U) | (by << 8U) | (bz << 10U) |
        (cx << 12U) | (cy << 14U) | (cz << 16U) | (dx_a << 18U) | (dy_a << 20U) | (dz_a << 22U);
    const double got = contract_materialized_1d_coulomb<Order, double>(packed, shared);
    double ref = 0.0;
    for (unsigned t = 0; t <= ax + bx; ++t)
      for (unsigned u = 0; u <= ay + by; ++u)
        for (unsigned v = 0; v <= az + bz; ++v) {
          const double eb = shared.bra[0].at(ax, bx, t) * shared.bra[1].at(ay, by, u) *
                            shared.bra[2].at(az, bz, v);
          for (unsigned tau = 0; tau <= cx + dx_a; ++tau)
            for (unsigned nu = 0; nu <= cy + dy_a; ++nu)
              for (unsigned phi = 0; phi <= cz + dz_a; ++phi) {
                const double sgn = ((tau + nu + phi) & 1U) ? -1.0 : 1.0;
                const double ek = shared.ket[0].at(cx, dx_a, tau) *
                                  shared.ket[1].at(cy, dy_a, nu) *
                                  shared.ket[2].at(cz, dz_a, phi);
                ref += sgn * eb * ek * R[0][t + tau][u + nu][v + phi];
              }
        }
    const double err = std::abs(got - ref);
    const double tol = 1e-12 * std::max(1.0, std::abs(ref));
    if (!(err <= tol)) {
      std::cerr << "Order " << Order << " mismatch: got=" << got << " ref=" << ref << "\n";
      return 1;
    }
  }
  return 0;
}

int main() {
  for (const auto& d : std::array<std::array<double, 3>, 3>{{
           {0.0, 0.0, 0.0},
           {0.63, -0.47, 0.81},
           {-1.35, 0.92, -0.28},
       }}) {
    if (check_order<3>(d[0], d[1], d[2]) || check_order<5>(d[0], d[1], d[2]) ||
        check_order<8>(d[0], d[1], d[2]) || check_order<9>(d[0], d[1], d[2]) ||
        check_order<12>(d[0], d[1], d[2]))
      return 1;
  }
  return 0;
}
"""
    )
    native_cxx.build_executable(
        [source],
        binary,
        compile_args=["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror"],
    )
    subprocess.run([binary], check=True, timeout=15)
