"""Host lowering for the promoted S/T/V production profile.

The scientific inventory (`one_electron_cpu_inventory`) remains shared with the
CUDA symbolic IR.  For host C++ execution, `emit_one_electron_cpu()` emits an
exact, L1i-cache-resident Obara--Saika / McMurchie--Davidson recurrence for all
s/p/d/f Cartesian component pairs rather than unrolling 291k lines of flat scalar
assignments into a single header.  The dynamic-Jet path in `s_integrals.cpp`
remains an independent oracle and the explicit g-shell fallback.
"""

from itertools import product

from .ir_serialization import integral_to_payload
from .one_electron_cuda import _emit_boys_support, _emit_component_index
from .one_electron_derivatives import build_one_electron_derivative_ir
from .one_electron_values import build_one_electron_value_ir


def _hostify(source: str) -> str:
    source = (
        source.replace("__device__ __forceinline__", "inline")
        .replace("__device__ __noinline__", "inline")
        .replace("__device__", "inline")
    )
    if (
        "__device__" in source
        or "__forceinline__" in source
        or "__noinline__" in source
    ):
        raise ValueError("CUDA qualifier escaped host one-electron lowering")
    return source


def one_electron_cpu_inventory() -> dict[str, object]:
    """Describe the exact shared scientific surface promoted on CPU."""
    families = ("overlap", "kinetic", "nuclear_attraction")
    return {
        "schema": "generativeqc.one_electron_cpu",
        "version": 2,
        "precision": "fp64",
        "maximum_angular": 3,
        "families": list(families),
        "values": [
            integral_to_payload(build_one_electron_value_ir(family, angular))
            for family in families
            for angular in product(range(4), repeat=2)
        ],
        "derivatives": [
            integral_to_payload(build_one_electron_derivative_ir(family, angular))
            for family in families
            for angular in product(range(4), repeat=2)
        ],
    }


_HOST_STV_RECURRENCE = r"""
struct PairGeometry {
  double alpha, beta, a_x, a_y, a_z, b_x, b_y, b_z, p, inverse_p, decay, overlap_scale, pa_x, pa_y, pa_z, pb_x, pb_y, pb_z;
};

inline PairGeometry make_pair(
    double alpha, double beta, double a_x, double a_y, double a_z,
    double b_x, double b_y, double b_z) {
  PairGeometry pair{};
  pair.alpha = alpha;
  pair.beta = beta;
  pair.a_x = a_x;
  pair.a_y = a_y;
  pair.a_z = a_z;
  pair.b_x = b_x;
  pair.b_y = b_y;
  pair.b_z = b_z;
  pair.p = alpha + beta;
  pair.inverse_p = 1.0 / pair.p;
  const double dx = a_x - b_x;
  const double dy = a_y - b_y;
  const double dz = a_z - b_z;
  const double r2 = dx * dx + dy * dy + dz * dz;
  pair.decay = std::exp((-alpha * beta * pair.inverse_p) * r2);
  const double pi_over_p = 3.141592653589793238462643383279502884 * pair.inverse_p;
  pair.overlap_scale = pair.decay * pi_over_p * std::sqrt(pi_over_p);
  const double pa_scale = -beta * pair.inverse_p;
  pair.pa_x = dx * pa_scale;
  pair.pa_y = dy * pa_scale;
  pair.pa_z = dz * pa_scale;
  const double pb_scale = alpha * pair.inverse_p;
  pair.pb_x = dx * pb_scale;
  pair.pb_y = dy * pb_scale;
  pair.pb_z = dz * pb_scale;
  return pair;
}

namespace detail {

inline constexpr double kTwoPi = 6.283185307179586476925286766559005768;

// Inverse table for component_index(x, y, z) on s/p/d/f (indices 0..19).
inline constexpr unsigned kComponentPowers[20][3] = {
    {0U, 0U, 0U},
    {1U, 0U, 0U}, {0U, 1U, 0U}, {0U, 0U, 1U},
    {2U, 0U, 0U}, {1U, 1U, 0U}, {1U, 0U, 1U}, {0U, 2U, 0U}, {0U, 1U, 1U}, {0U, 0U, 2U},
    {3U, 0U, 0U}, {2U, 1U, 0U}, {2U, 0U, 1U}, {1U, 2U, 0U}, {1U, 1U, 1U}, {1U, 0U, 2U},
    {0U, 3U, 0U}, {0U, 2U, 1U}, {0U, 1U, 2U}, {0U, 0U, 3U},
};

inline void fill_overlap_1d(unsigned max_a, unsigned max_b, double pa, double pb,
                            double inv_2p, double s[5][6]) {
  s[0][0] = 1.0;
  for (unsigned a = 0U; a < max_a; ++a) {
    double val = pa * s[a][0];
    if (a > 0U) val += static_cast<double>(a) * inv_2p * s[a - 1U][0];
    s[a + 1U][0] = val;
  }
  for (unsigned b = 0U; b < max_b; ++b) {
    for (unsigned a = 0U; a <= max_a; ++a) {
      double val = pb * s[a][b];
      if (a > 0U) val += static_cast<double>(a) * inv_2p * s[a - 1U][b];
      if (b > 0U) val += static_cast<double>(b) * inv_2p * s[a][b - 1U];
      s[a][b + 1U] = val;
    }
  }
}

inline double kinetic_1d(const double s[5][6], unsigned a, unsigned b, double beta) {
  double val = beta * static_cast<double>(2U * b + 1U) * s[a][b] -
               2.0 * beta * beta * s[a][b + 2U];
  if (b >= 2U) {
    val -= 0.5 * static_cast<double>(b * (b - 1U)) * s[a][b - 2U];
  }
  return val;
}

// 1D McMurchie--Davidson Hermite expansion coefficients E[a][b][t].
inline void fill_hermite_1d(unsigned max_a, unsigned max_b, double pa, double pb,
                            double inv_2p, double e[5][5][8]) {
  e[0][0][0] = 1.0;
  for (unsigned a = 0U; a < max_a; ++a) {
    for (unsigned t = 0U; t <= a + 1U; ++t) {
      double val = 0.0;
      if (t > 0U) val += inv_2p * e[a][0][t - 1U];
      if (t <= a) val += pa * e[a][0][t];
      if (t + 1U <= a) val += static_cast<double>(t + 1U) * e[a][0][t + 1U];
      e[a + 1U][0][t] = val;
    }
  }
  for (unsigned b = 0U; b < max_b; ++b) {
    for (unsigned a = 0U; a <= max_a; ++a) {
      const unsigned ab = a + b;
      for (unsigned t = 0U; t <= ab + 1U; ++t) {
        double val = 0.0;
        if (t > 0U) val += inv_2p * e[a][b][t - 1U];
        if (t <= ab) val += pb * e[a][b][t];
        if (t + 1U <= ab) val += static_cast<double>(t + 1U) * e[a][b][t + 1U];
        e[a][b + 1U][t] = val;
      }
    }
  }
}

// Compute Hermite Coulomb integrals R[0][t][u][v] for t <= max_t, u <= max_u,
// v <= max_v with t + u + v <= max_order (<= 7).
inline void boys_values_order(unsigned order, double argument, double* values) {
  switch (order) {
    case 0U: boys_values<0>(argument, values); return;
    case 1U: boys_values<1>(argument, values); return;
    case 2U: boys_values<2>(argument, values); return;
    case 3U: boys_values<3>(argument, values); return;
    case 4U: boys_values<4>(argument, values); return;
    case 5U: boys_values<5>(argument, values); return;
    case 6U: boys_values<6>(argument, values); return;
    default: boys_values<7>(argument, values); return;
  }
}

// In-place Hermite Coulomb recurrence R[0][t][u][v] for t <= max_t, u <= max_u,
// v <= max_v with t + u + v <= max_order (<= 7).  Descending index order
// (t -> u -> v) overwrites R[n+1] -> R[n] without a second 4 KiB buffer.
inline void fill_coulomb_r0(unsigned max_t, unsigned max_u, unsigned max_v,
                            unsigned max_order, double p, double pc_x, double pc_y,
                            double pc_z, double r0[8][8][8]) {
  double boys[8];
  const double arg = p * (pc_x * pc_x + pc_y * pc_y + pc_z * pc_z);
  boys_values_order(max_order, arg, boys);
  if (max_order == 0U) {
    r0[0][0][0] = boys[0];
    return;
  }

  const double neg_2p = -2.0 * p;
  double scales[8];
  scales[0] = 1.0;
  for (unsigned k = 1U; k <= max_order; ++k) scales[k] = scales[k - 1U] * neg_2p;

  r0[0][0][0] = scales[max_order] * boys[max_order];

  for (int n = static_cast<int>(max_order) - 1; n >= 0; --n) {
    const unsigned max_d = max_order - static_cast<unsigned>(n);
    const unsigned t_lim = max_t < max_d ? max_t : max_d;
    for (unsigned t = t_lim; t >= 2U; --t) {
      const double tm1 = static_cast<double>(t - 1U);
      const unsigned rem_u = (max_d - t) < max_u ? (max_d - t) : max_u;
      for (unsigned u = 0U; u <= rem_u; ++u) {
        const unsigned rem_v = (max_d - t - u) < max_v ? (max_d - t - u) : max_v;
        double* dst = r0[t][u];
        const double* src1 = r0[t - 1U][u];
        const double* src2 = r0[t - 2U][u];
        for (unsigned v = 0U; v <= rem_v; ++v) {
          dst[v] = pc_x * src1[v] + tm1 * src2[v];
        }
      }
    }
    if (t_lim >= 1U) {
      const unsigned rem_u = (max_d - 1U) < max_u ? (max_d - 1U) : max_u;
      for (unsigned u = 0U; u <= rem_u; ++u) {
        const unsigned rem_v = (max_d - 1U - u) < max_v ? (max_d - 1U - u) : max_v;
        double* dst = r0[1][u];
        const double* src1 = r0[0][u];
        for (unsigned v = 0U; v <= rem_v; ++v) dst[v] = pc_x * src1[v];
      }
    }
    const unsigned u_lim = max_u < max_d ? max_u : max_d;
    for (unsigned u = u_lim; u >= 2U; --u) {
      const double um1 = static_cast<double>(u - 1U);
      const unsigned rem_v = (max_d - u) < max_v ? (max_d - u) : max_v;
      double* dst = r0[0][u];
      const double* src1 = r0[0][u - 1U];
      const double* src2 = r0[0][u - 2U];
      for (unsigned v = 0U; v <= rem_v; ++v) {
        dst[v] = pc_y * src1[v] + um1 * src2[v];
      }
    }
    if (u_lim >= 1U) {
      const unsigned rem_v = (max_d - 1U) < max_v ? (max_d - 1U) : max_v;
      double* dst = r0[0][1];
      const double* src1 = r0[0][0];
      for (unsigned v = 0U; v <= rem_v; ++v) dst[v] = pc_y * src1[v];
    }
    const unsigned v_lim = max_v < max_d ? max_v : max_d;
    double* r00 = r0[0][0];
    for (unsigned v = v_lim; v >= 2U; --v) {
      r00[v] = pc_z * r00[v - 1U] + static_cast<double>(v - 1U) * r00[v - 2U];
    }
    if (v_lim >= 1U) r00[1] = pc_z * r00[0];
    r00[0] = scales[n] * boys[n];
  }
}

inline double contract_hermite(const double* ex, unsigned max_t, const double* ey,
                               unsigned max_u, const double* ez, unsigned max_v,
                               const double r0[8][8][8]) {
  double sum = 0.0;
  for (unsigned t = 0U; t <= max_t; ++t) {
    double sum_u = 0.0;
    for (unsigned u = 0U; u <= max_u; ++u) {
      double sum_v = 0.0;
      const double* rtu = r0[t][u];
      for (unsigned v = 0U; v <= max_v; ++v) sum_v += ez[v] * rtu[v];
      sum_u += ey[u] * sum_v;
    }
    sum += ex[t] * sum_u;
  }
  return sum;
}

inline void contract_hermite_pair_z(const double* ex, unsigned max_t, const double* ey,
                                    unsigned max_u, const double* ea, const double* eb,
                                    unsigned max_v, const double r0[8][8][8],
                                    double& out_a, double& out_b) {
  double sa = 0.0, sb = 0.0;
  for (unsigned t = 0U; t <= max_t; ++t) {
    const double ext = ex[t];
    double ua = 0.0, ub = 0.0;
    for (unsigned u = 0U; u <= max_u; ++u) {
      const double eyu = ey[u];
      double va = 0.0, vb = 0.0;
      for (unsigned v = 0U; v <= max_v; ++v) {
        const double rv = r0[t][u][v];
        va += ea[v] * rv;
        vb += eb[v] * rv;
      }
      ua += eyu * va;
      ub += eyu * vb;
    }
    sa += ext * ua;
    sb += ext * ub;
  }
  out_a = sa;
  out_b = sb;
}

}  // namespace detail

inline ST overlap_kinetic(const PairGeometry& pair, unsigned first, unsigned second) {
  if (first >= 20U || second >= 20U) return ST{NAN, NAN};
  const auto& a = detail::kComponentPowers[first];
  const auto& b = detail::kComponentPowers[second];
  const double inv_2p = 0.5 * pair.inverse_p;
  double sx[5][6], sy[5][6], sz[5][6];
  detail::fill_overlap_1d(a[0], b[0] + 2U, pair.pa_x, pair.pb_x, inv_2p, sx);
  detail::fill_overlap_1d(a[1], b[1] + 2U, pair.pa_y, pair.pb_y, inv_2p, sy);
  detail::fill_overlap_1d(a[2], b[2] + 2U, pair.pa_z, pair.pb_z, inv_2p, sz);
  const double ox = sx[a[0]][b[0]];
  const double oy = sy[a[1]][b[1]];
  const double oz = sz[a[2]][b[2]];
  const double tx = detail::kinetic_1d(sx, a[0], b[0], pair.beta);
  const double ty = detail::kinetic_1d(sy, a[1], b[1], pair.beta);
  const double tz = detail::kinetic_1d(sz, a[2], b[2], pair.beta);
  return ST{
      pair.overlap_scale * ox * oy * oz,
      pair.overlap_scale * (tx * oy * oz + ox * ty * oz + ox * oy * tz),
  };
}

inline GradientPair overlap_kinetic_gradient(
    const PairGeometry& pair, unsigned first, unsigned second) {
  GradientPair result{};
  if (first >= 20U || second >= 20U) {
    for (unsigned axis = 0U; axis < 3U; ++axis) {
      result.first[axis] = NAN;
      result.second[axis] = NAN;
    }
    return result;
  }
  const auto& a = detail::kComponentPowers[first];
  const auto& b = detail::kComponentPowers[second];
  const double inv_2p = 0.5 * pair.inverse_p;
  double s[3][5][6];
  detail::fill_overlap_1d(a[0] + 1U, b[0] + 2U, pair.pa_x, pair.pb_x, inv_2p, s[0]);
  detail::fill_overlap_1d(a[1] + 1U, b[1] + 2U, pair.pa_y, pair.pb_y, inv_2p, s[1]);
  detail::fill_overlap_1d(a[2] + 1U, b[2] + 2U, pair.pa_z, pair.pb_z, inv_2p, s[2]);
  double o[3], t[3], do_da[3], dt_da[3];
  const double two_alpha = 2.0 * pair.alpha;
  for (unsigned axis = 0U; axis < 3U; ++axis) {
    const unsigned ai = a[axis];
    const unsigned bi = b[axis];
    o[axis] = s[axis][ai][bi];
    t[axis] = detail::kinetic_1d(s[axis], ai, bi, pair.beta);
    do_da[axis] = two_alpha * s[axis][ai + 1U][bi] -
                  (ai > 0U ? static_cast<double>(ai) * s[axis][ai - 1U][bi] : 0.0);
    dt_da[axis] = two_alpha * detail::kinetic_1d(s[axis], ai + 1U, bi, pair.beta) -
                  (ai > 0U ? static_cast<double>(ai) *
                                 detail::kinetic_1d(s[axis], ai - 1U, bi, pair.beta)
                           : 0.0);
  }
  result.first[0] = pair.overlap_scale * do_da[0] * o[1] * o[2];
  result.first[1] = pair.overlap_scale * o[0] * do_da[1] * o[2];
  result.first[2] = pair.overlap_scale * o[0] * o[1] * do_da[2];
  result.second[0] =
      pair.overlap_scale * (dt_da[0] * o[1] * o[2] + do_da[0] * t[1] * o[2] + do_da[0] * o[1] * t[2]);
  result.second[1] =
      pair.overlap_scale * (t[0] * do_da[1] * o[2] + o[0] * dt_da[1] * o[2] + o[0] * do_da[1] * t[2]);
  result.second[2] =
      pair.overlap_scale * (t[0] * o[1] * do_da[2] + o[0] * t[1] * do_da[2] + o[0] * o[1] * dt_da[2]);
  return result;
}

inline double attraction(const PairGeometry& pair, unsigned first, unsigned second,
                         double c_x, double c_y, double c_z) {
  if (first >= 20U || second >= 20U) return NAN;
  const auto& a = detail::kComponentPowers[first];
  const auto& b = detail::kComponentPowers[second];
  const double inv_2p = 0.5 * pair.inverse_p;
  double ex[5][5][8], ey[5][5][8], ez[5][5][8];
  detail::fill_hermite_1d(a[0], b[0], pair.pa_x, pair.pb_x, inv_2p, ex);
  detail::fill_hermite_1d(a[1], b[1], pair.pa_y, pair.pb_y, inv_2p, ey);
  detail::fill_hermite_1d(a[2], b[2], pair.pa_z, pair.pb_z, inv_2p, ez);
  const unsigned mt = a[0] + b[0];
  const unsigned mu = a[1] + b[1];
  const unsigned mv = a[2] + b[2];
  double r0[8][8][8];
  detail::fill_coulomb_r0(mt, mu, mv, mt + mu + mv, pair.p,
                          pair.a_x + pair.pa_x - c_x, pair.a_y + pair.pa_y - c_y,
                          pair.a_z + pair.pa_z - c_z, r0);
  const double prefactor = -(detail::kTwoPi * pair.inverse_p) * pair.decay;
  return prefactor * detail::contract_hermite(ex[a[0]][b[0]], mt, ey[a[1]][b[1]], mu,
                                              ez[a[2]][b[2]], mv, r0);
}

inline GradientPair attraction_gradient(const PairGeometry& pair, unsigned first,
                                        unsigned second, double c_x, double c_y, double c_z) {
  GradientPair result{};
  if (first >= 20U || second >= 20U) {
    for (unsigned axis = 0U; axis < 3U; ++axis) {
      result.first[axis] = NAN;
      result.second[axis] = NAN;
    }
    return result;
  }
  const auto& a = detail::kComponentPowers[first];
  const auto& b = detail::kComponentPowers[second];
  const double inv_2p = 0.5 * pair.inverse_p;
  double e[3][5][5][8];
  detail::fill_hermite_1d(a[0] + 1U, b[0] + 1U, pair.pa_x, pair.pb_x, inv_2p, e[0]);
  detail::fill_hermite_1d(a[1] + 1U, b[1] + 1U, pair.pa_y, pair.pb_y, inv_2p, e[1]);
  detail::fill_hermite_1d(a[2] + 1U, b[2] + 1U, pair.pa_z, pair.pb_z, inv_2p, e[2]);
  const unsigned mt = a[0] + b[0];
  const unsigned mu = a[1] + b[1];
  const unsigned mv = a[2] + b[2];
  double r0[8][8][8];
  detail::fill_coulomb_r0(mt + 1U, mu + 1U, mv + 1U, mt + mu + mv + 1U, pair.p,
                          pair.a_x + pair.pa_x - c_x, pair.a_y + pair.pa_y - c_y,
                          pair.a_z + pair.pa_z - c_z, r0);

  double dea[3][8], deb[3][8];
  const double two_alpha = 2.0 * pair.alpha;
  const double two_beta = 2.0 * pair.beta;
  for (unsigned axis = 0U; axis < 3U; ++axis) {
    const unsigned ai = a[axis];
    const unsigned bi = b[axis];
    const unsigned ab = ai + bi;
    for (unsigned t = 0U; t <= ab + 1U; ++t) {
      double va = two_alpha * e[axis][ai + 1U][bi][t];
      if (ai > 0U && t <= ab - 1U) {
        va -= static_cast<double>(ai) * e[axis][ai - 1U][bi][t];
      }
      dea[axis][t] = va;
      double vb = two_beta * e[axis][ai][bi + 1U][t];
      if (bi > 0U && t <= ab - 1U) {
        vb -= static_cast<double>(bi) * e[axis][ai][bi - 1U][t];
      }
      deb[axis][t] = vb;
    }
  }

  // Pre-contract z once for both x- and y-gradient pairs, then contract z-pair.
  const double* ex0 = e[0][a[0]][b[0]];
  const double* ey0 = e[1][a[1]][b[1]];
  const double* ez0 = e[2][a[2]][b[2]];
  double gz[8][8];
  for (unsigned t = 0U; t <= mt + 1U; ++t) {
    const unsigned u_end = (t <= mt) ? (mu + 1U) : mu;
    for (unsigned u = 0U; u <= u_end; ++u) {
      double s = 0.0;
      for (unsigned v = 0U; v <= mv; ++v) s += ez0[v] * r0[t][u][v];
      gz[t][u] = s;
    }
  }
  double fax = 0.0, fbx = 0.0;
  for (unsigned t = 0U; t <= mt + 1U; ++t) {
    double su = 0.0;
    for (unsigned u = 0U; u <= mu; ++u) su += ey0[u] * gz[t][u];
    fax += dea[0][t] * su;
    fbx += deb[0][t] * su;
  }
  double fay = 0.0, fby = 0.0;
  for (unsigned t = 0U; t <= mt; ++t) {
    const double ext = ex0[t];
    double ua = 0.0, ub = 0.0;
    for (unsigned u = 0U; u <= mu + 1U; ++u) {
      const double g = gz[t][u];
      ua += dea[1][u] * g;
      ub += deb[1][u] * g;
    }
    fay += ext * ua;
    fby += ext * ub;
  }
  double faz = 0.0, fbz = 0.0;
  detail::contract_hermite_pair_z(ex0, mt, ey0, mu, dea[2], deb[2], mv + 1U, r0, faz, fbz);

  const double prefactor = -(detail::kTwoPi * pair.inverse_p) * pair.decay;
  result.first[0] = prefactor * fax;
  result.second[0] = prefactor * fbx;
  result.first[1] = prefactor * fay;
  result.second[1] = prefactor * fby;
  result.first[2] = prefactor * faz;
  result.second[2] = prefactor * fbz;
  return result;
}
"""


def emit_one_electron_cpu() -> str:
    """Emit the compact s/p/d/f S/T/V value + first-derivative host helper."""
    body = "\n".join(
        (
            _emit_boys_support(7),
            _emit_component_index(),
            _HOST_STV_RECURRENCE,
        )
    )
    return "\n".join(
        (
            "// Generated by tools/generate_one_electron_kernels.py; do not edit.",
            "#ifndef GENERATIVEQC_GENERATED_ONE_ELECTRON_CPU_HPP",
            "#define GENERATIVEQC_GENERATED_ONE_ELECTRON_CPU_HPP",
            "#include <cmath>",
            "namespace generativeqc::integrals::generated_one_electron_cpu {",
            "struct ST { double overlap, kinetic; };",
            "struct GradientPair { double first[3], second[3]; };",
            "struct GradientAxis { double first, second; };",
            _hostify(body),
            "}  // namespace generativeqc::integrals::generated_one_electron_cpu",
            "#endif",
            "",
        )
    )
